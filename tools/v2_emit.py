"""Analyze once, then atomically emit exact manifest-selected AOT variants."""

from __future__ import annotations
from pathlib import Path

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import time


REPO = pathlib.Path(
    os.environ.get("SNESRECOMP_ROOT", pathlib.Path(__file__).resolve().parent.parent)
).resolve()
sys.path.insert(0, str(REPO / "recompiler"))
sys.path.insert(0, str(REPO / "tools"))

from snes65816 import (  # noqa: E402
    clear_reloc_regions,
    detect_rom_mapping,
    load_rom,
    register_reloc_region,
    set_rom_image_size,
    set_rom_mapping,
)
from v2.link_closure import assert_closed  # noqa: E402
from v2.program_analysis import VariantKey  # noqa: E402
from v2.program_emit import (  # noqa: E402
    CACHE_FORMAT_VERSION,
    discover_host_roots,
    discover_authority_roots,
    discover_profile_roots,
    emit_program,
    validate_module_identity,
)
from v2_analyze import (  # noqa: E402
    _load_cfgs,
    _seed_auto_vectors,
    build_manifest_native,
    ensure_native_analyzer,
)
from disassembly_layout import configured_authority  # noqa: E402
from sync_symbols import sync_symbols  # noqa: E402


# Environment switches that change emitted AOT bodies, with the label each
# contributes to the published-output cache key. Every switch the emitter
# reads must be listed here (tests/v2/test_emit_switch_digest.py scans for
# them), so flipping one never reuses code built under the other setting.
# Any non-empty value counts as enabled, matching the codegen guards.
EMIT_SWITCHES = {
    "SNESRECOMP_EMIT_AOT_DENY_GATE": "aot_deny_gate",
}


def _emit_switch_digest() -> str:
    return "\0".join(
        f"{label}={int(bool(os.environ.get(name)))}"
        for name, label in EMIT_SWITCHES.items())


def _tree_digest(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted({pathlib.Path(p).resolve() for p in paths}):
        if path.is_dir():
            files = sorted(
                p for p in path.rglob("*")
                if p.is_file() and p.suffix in (".py", ".rs", ".toml"))
        else:
            files = [path]
        for file in files:
            try:
                identity = str(file.relative_to(REPO)).replace("\\", "/")
            except ValueError:
                identity = f"external/{file.name}"
            digest.update(identity.encode())
            digest.update(b"\0")
            digest.update(file.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def _config_digest(parsed, host_alias_header=None) -> str:
    digest = hashlib.sha256()
    cfg_dirs = set()
    for _bank, path, _cfg in parsed:
        cfg_dirs.add(path.resolve().parent)
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    headers = ([pathlib.Path(host_alias_header)] if host_alias_header
               else [cfg_dir / "funcs.h" for cfg_dir in sorted(cfg_dirs)])
    for header in headers:
        if header.exists():
            digest.update(b"funcs.h\0")
            digest.update(header.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()


def _analysis_input_digest(*, rom: bytes, generator_digest: str,
                           config_digest: str, additional_roots,
                           force_lle,
                           cfg_roots: bool,
                           analysis_backend: str,
                           enable_hle: bool, max_insns: int,
                           max_nodes: int, shard_threshold_bytes: int,
                           shard_pc_span: int,
                           module_id: str = "main",
                           module_prefix: str | None = None,
                           instruction_blocks: bool = False,
                           region_paced: bool = False,
                           aot_resume: bool = False) -> str:
    value = {
        "format": CACHE_FORMAT_VERSION,
        "rom": hashlib.sha256(rom).hexdigest(),
        "generator": generator_digest,
        "config": config_digest,
        "additional_roots": [
            (key.pc24, key.m, key.x) for key in sorted(additional_roots)
        ],
        "force_lle": [int(pc24) for pc24 in sorted(force_lle)],
        "cfg_roots": bool(cfg_roots),
        "analysis_backend": str(analysis_backend),
        "hle": bool(enable_hle),
        "module": [str(module_id), str(module_prefix or "")],
        "max_insns": int(max_insns),
        "max_nodes": int(max_nodes),
        "instruction_blocks": bool(instruction_blocks),
        "region_paced": bool(region_paced),
        "aot_resume": bool(aot_resume),
        "sharding": [int(shard_threshold_bytes), int(shard_pc_span)],
    }
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _verified_cached_stats(out_dir: pathlib.Path,
                           analysis_input_digest: str):
    """Return published-generation stats only after verifying every output.

    A matching input key alone is insufficient: a manually edited, truncated,
    or partially copied generated tree must force normal atomic regeneration.
    """
    out_dir = out_dir.resolve()
    try:
        cache = json.loads(
            (out_dir / ".snesrecomp-cache.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (cache.get("format_version") != CACHE_FORMAT_VERSION
            or cache.get("analysis_input_digest") != analysis_input_digest):
        return None
    outputs = cache.get("outputs")
    stats = cache.get("stats")
    if not isinstance(outputs, dict) or not outputs or not isinstance(stats, dict):
        return None
    for name, expected in sorted(outputs.items()):
        path = (out_dir / name).resolve()
        if out_dir not in path.parents or not path.is_file():
            return None
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            return None
    required_stats = ("roots", "emitted_variants", "lle_variants", "banks")
    if any(not isinstance(stats.get(name), int) for name in required_stats):
        return None
    return stats


def _install_ram_routines(rom: bytes, parsed):
    from snes65816 import get_rom_mapping
    from v2.cfg_loader import RamRoutine
    from v2.wram_copy_discovery import discover_rom_to_wram_copies

    clear_reloc_regions()
    set_rom_image_size(len(rom))
    buf = bytearray(rom)
    roots = []
    existing_spans = []
    for _bank, _path, cfg in parsed:
        for rr in getattr(cfg, "ram_routines", ()):  # noqa: B009
            base = len(buf)
            buf += rr.data
            buf += bytes(8)
            register_reloc_region((rr.pc24 >> 16) & 0xFF, rr.pc24 & 0xFFFF,
                                  len(rr.data), base)
            roots.append(VariantKey(rr.pc24, rr.entry_m, rr.entry_x))
            existing_spans.append((rr.pc24, rr.pc24 + len(rr.data)))
    auto_relocs = []
    for _bank, _path, cfg in parsed:
        for rc in getattr(cfg, "ram_rom_copies", ()):  # noqa: B009
            lo, hi = rc.pc24, rc.pc24 + rc.length
            if any(not (hi <= elo or lo >= ehi) for elo, ehi in existing_spans):
                continue
            blob = rom[rc.rom_off:rc.rom_off + rc.length]
            register_reloc_region((rc.pc24 >> 16) & 0xFF, rc.pc24 & 0xFFFF, len(blob), rc.rom_off)
            existing_spans.append((lo, lo + len(blob)))
            auto_relocs.append((rc.pc24, len(blob), rc.rom_off))
            cfg.ram_routines.append(RamRoutine(pc24=rc.pc24, entry_m=1, entry_x=1, data=blob))
    mapping = get_rom_mapping()
    for reg in discover_rom_to_wram_copies(rom, mapping):
        lo, hi = reg.dst_pc24, reg.dst_pc24 + reg.length
        if any(not (hi <= elo or lo >= ehi) for elo, ehi in existing_spans):
            continue
        register_reloc_region(reg.dst_bank, reg.dst_addr, reg.length, reg.rom_off)
        auto_relocs.append((reg.dst_pc24, reg.length, reg.rom_off))
        existing_spans.append((lo, hi))
        blob = rom[reg.rom_off:reg.rom_off + reg.length]
        if parsed:
            parsed[0][2].ram_routines.append(
                RamRoutine(pc24=reg.dst_pc24, entry_m=1, entry_x=1,
                           data=blob))
        if blob and blob[0] not in (0x00, 0x02, 0x42, 0xDB, 0xFF):
            roots.append(VariantKey(reg.dst_pc24, 1, 1))
            roots.append(VariantKey(reg.dst_pc24, 0, 0))
            roots.append(VariantKey(reg.dst_pc24, 1, 0))
            roots.append(VariantKey(reg.dst_pc24, 0, 1))
    return bytes(buf), tuple(roots), tuple(auto_relocs)


def _emit_secondary_ram_overlays(
    *,
    rom_path: Path,
    rom_bytes: bytes,
    cfg_dir: Path,
    out_dir: Path,
    parsed,
    args,
) -> None:
    import re, shutil, subprocess, tempfile
    primary_spans = []
    primary_rcs = []
    secondary = []
    for bank, _path, cfg in parsed:
        live_ops = sorted(getattr(cfg, "live_operand", ()))
        ov_funcs_all = getattr(cfg, "overlay_funcs", ())
        for rc in getattr(cfg, "ram_rom_copies", ()):
            lo, hi = rc.pc24, rc.pc24 + rc.length
            if any(not (hi <= elo or lo >= ehi) for elo, ehi in primary_spans):
                funcs = [(a, m, x) for (ro, a, m, x) in ov_funcs_all if ro == rc.rom_off]
                if funcs:
                    secondary.append((bank, rc, funcs, live_ops))
            else:
                primary_spans.append((lo, hi))
                primary_rcs.append(rc)
    if not secondary:
        return
    for old_f in out_dir.glob("bank*_ov*_v2.c"):
        old_f.unlink()
    ov_reg_path = out_dir / "overlays_v2.c"
    if ov_reg_path.exists():
        ov_reg_path.unlink()
    all_decls = []
    all_rows = []
    env = dict(os.environ)
    for k, (bank, rc, funcs, live_ops) in enumerate(secondary, start=1):
        ov_lo = rc.pc24 & 0xFFFF
        ov_hi = ov_lo + rc.length
        prefix = f"ov{k}_"
        with tempfile.TemporaryDirectory(prefix=f"snesrecomp-ov{k}-") as td:
            td_cfg = Path(td) / "cfg"
            td_out = Path(td) / "out"
            td_cfg.mkdir()
            for cf in cfg_dir.glob("*.cfg"):
                if cf.name.lower() == f"bank{bank:02x}.cfg":
                    continue
                shutil.copy2(cf, td_cfg / cf.name)
            bcfg_lines = [
                f"bank = {bank:02X}",
                f"ram_rom_copy {rc.pc24:06X} {rc.rom_off:X} {rc.length:X}",
            ]
            # Copy primary-overlay live_operand addresses into secondary overlays
            # only when the overlay covers that WRAM offset AND has the exact same opcode byte.
            prim_rc_lo = next((p for p in primary_rcs if p.pc24 == rc.pc24 and p.rom_off != rc.rom_off), None)
            if prim_rc_lo is not None:
                for lo_a in live_ops:
                    if ov_lo <= lo_a < ov_hi:
                        off = lo_a - ov_lo
                        if off < prim_rc_lo.length and rom_bytes[rc.rom_off + off] == rom_bytes[prim_rc_lo.rom_off + off]:
                            bcfg_lines.append(f"live_operand {lo_a:04X}")
            for a, m, x in funcs:
                bcfg_lines.append(f"func bank_{bank:02X}_{a:04X} {a:04X} entry_mx:{m},{x}")
            (td_cfg / f"bank{bank:02x}.cfg").write_text(chr(10).join(bcfg_lines) + chr(10), encoding="utf-8")
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--rom", str(rom_path),
                "--cfg-roots",
                "--no-secondary-overlays",
                "--no-link-closure-check",
                "--cfg-dir", str(td_cfg),
                "--out-dir", str(td_out),
            ]
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"v2_emit: overlay {k} (rom=0x{rc.rom_off:X}) emit failed: {res.stderr[-300:]}", file=sys.stderr)
                continue
            # Guard on 64 bytes of immutable code at the overlay's first root
            # function (not the entire 16 KB block, which may contain mutable
            # WRAM data tables alongside code — e.g. R-Type III ov1 $7E:D560).
            # Pick a root function whose 64-byte code blob differs from the primary
            # overlay (handles shared-prologue overlays like R-Type III Force engines).
            prim_rc = next((p for p in primary_rcs if p.pc24 == rc.pc24 and p.rom_off != rc.rom_off), None)
            sig_addr = funcs[0][0] & 0xFFFF
            for fa, _m, _x in funcs:
                a16 = fa & 0xFFFF
                off = a16 - ov_lo
                if 0 <= off <= rc.length - 64:
                    b_sec = rom_bytes[rc.rom_off + off : rc.rom_off + off + 64]
                    if prim_rc is None or b_sec != rom_bytes[prim_rc.rom_off + off : prim_rc.rom_off + off + 64]:
                        sig_addr = a16
                        break
            sig_off = sig_addr - ov_lo
            sig_len = min(64, rc.length - sig_off)
            sig_pc24 = (rc.pc24 & 0xFF0000) | sig_addr
            blob = rom_bytes[rc.rom_off + sig_off : rc.rom_off + sig_off + sig_len]
            h = 2166136261
            for byte in blob:
                h ^= byte
                h = (h * 16777619) & 0xFFFFFFFF
            pat_fn = re.compile(r"\b((?:bank_" + f"{bank:02X}" + r"|_grp_" + f"{bank:02X}" + r")_[A-Za-z0-9_]+)\b")
            # Prefix EVERY bank_{bank}_* / _grp_{bank}_* symbol defined in this overlay's bank files
            # so there are zero duplicate symbols with the primary bank7e_v2.c.
            ov_defined = set()
            for bfile in sorted(td_out.glob(f"bank{bank:02x}*_v2.c")):
                for dm in re.finditer(r"RecompReturn\s+((?:bank_" + f"{bank:02X}" + r"|_grp_" + f"{bank:02X}" + r")_[A-Za-z0-9_]+)\s*\(", bfile.read_text(encoding="utf-8")):
                    ov_defined.add(dm.group(1))
            def _repl(m):
                full = m.group(1)
                if full in ov_defined:
                    return f"{prefix}{full}"
                return full
            # Collect extra extern decls from td_out/generated_decls.h for this overlay
            ov_decls = []
            td_decls = td_out / "generated_decls.h"
            if td_decls.exists():
                for dl in td_decls.read_text(encoding="utf-8").splitlines():
                    if dl.startswith("RecompReturn "):
                        ov_decls.append("extern " + pat_fn.sub(_repl, dl))
            decl_hdr = chr(10).join(ov_decls) + chr(10) if ov_decls else ""
            for idx_c, bfile in enumerate(sorted(td_out.glob(f"bank{bank:02x}*_v2.c"))):
                text = bfile.read_text(encoding="utf-8")
                text = pat_fn.sub(_repl, text)
                # Insert extra extern decls right after #include "generated_decls.h"
                text = text.replace('#include "generated_decls.h"', '#include "generated_decls.h"' + chr(10) + decl_hdr, 1)
                def _stub_oob_ov_funcs(src_text: str) -> str:
                    out = []
                    lines = src_text.splitlines(True)
                    i = 0
                    n = len(lines)
                    fn_re = re.compile(r"^RecompReturn\s+ov\d+_bank_" + f"{bank:02X}" + r"_([0-9A-F]{4})_M[01]X[01]\(CpuState \*cpu\)\s*\{")
                    while i < n:
                        m = fn_re.match(lines[i])
                        if m:
                            addr16 = int(m.group(1), 16)
                            if not (ov_lo <= addr16 < ov_hi):
                                hdr = lines[i].rstrip()
                                depth = hdr.count("{") - hdr.count("}")
                                i += 1
                                while i < n and depth > 0:
                                    depth += lines[i].count("{") - lines[i].count("}")
                                    i += 1
                                sig = hdr.split("{", 1)[0].rstrip() + " {"
                                pc24 = ((bank & 0xFF) << 16) | addr16
                                out.append(sig + f" return cpu_dispatch_indirect_tail6(cpu, 0x{pc24:06X}u, 0x{pc24:06X}u, cpu->S, 0, 0); }}\n")
                                continue
                        out.append(lines[i])
                        i += 1
                    # Also rewrite out-of-range goto L_XXXX_M* inside in-range labels
                    # so cross-overlay JMPs (e.g. 7E:C000 -> 7E:2000) dispatch dynamically.
                    out2 = []
                    lbl_re = re.compile(r"^L_([0-9A-F]{4})_M[01]X[01]:")
                    goto_re = re.compile(r"^(\s*)goto L_([0-9A-F]{4})_M[01]X[01];\s*$")
                    cur_lbl = None
                    for ln in out:
                        if not ln.startswith("case "):
                            lm = lbl_re.match(ln)
                            if lm:
                                cur_lbl = int(lm.group(1), 16)
                            elif cur_lbl is not None and (ov_lo <= cur_lbl < ov_hi):
                                gm = goto_re.match(ln)
                                if gm:
                                    ta = int(gm.group(2), 16)
                                    if not (ov_lo <= ta < ov_hi):
                                        t_pc24 = ((bank & 0xFF) << 16) | ta
                                        s_pc24 = ((bank & 0xFF) << 16) | cur_lbl
                                        out2.append(f"{gm.group(1)}{{ cpu->host_return_valid = _hrv; RecompReturn _tc = cpu_dispatch_indirect_tail6(cpu, 0x{t_pc24:06X}u, 0x{s_pc24:06X}u, _entry_s, _hrv, _host_return_pc24); RecompStackPop(); return _tc; }}\n")
                                        continue
                        out2.append(ln)
                    return "".join(out2)
                text = _stub_oob_ov_funcs(text)
                dst_name = f"bank{bank:02x}_ov{k}_p{idx_c}_v2.c"
                (out_dir / dst_name).write_text(text, encoding="utf-8")
            disp_c = (td_out / "dispatch_v2.c").read_text(encoding="utf-8")
            ov_map = {}  # pc24 -> [v0, v1, v2, v3]
            pat_row = re.compile(r"\{\s*0x([0-9A-Fa-f]+)u,\s*\{\s*([^}]+)\s*\}")
            for rm in pat_row.finditer(disp_c):
                pc24 = int(rm.group(1), 16)
                if not (rc.pc24 <= pc24 < rc.pc24 + rc.length):
                    continue
                vtoks = [t.strip() for t in rm.group(2).split(",")]
                if len(vtoks) != 4:
                    continue
                slots = ov_map.setdefault(pc24, ["NULL", "NULL", "NULL", "NULL"])
                for idx_v, vt in enumerate(vtoks):
                    if vt != "NULL":
                        nvt = pat_fn.sub(_repl, vt)
                        all_decls.append(f"extern RecompReturn {nvt}(CpuState *cpu);")
                        slots[idx_v] = nvt
            # Also include every mid-function AOT resume entry so NMI/IRQ RTI resumes natively!
            pat_res = re.compile(r"\{\s*0x([0-9A-Fa-f]+)u,\s*([0-3]),\s*([A-Za-z0-9_]+)\s*\}")
            for rm in pat_res.finditer(disp_c):
                pc24 = int(rm.group(1), 16)
                if not (rc.pc24 <= pc24 < rc.pc24 + rc.length):
                    continue
                mx_i = int(rm.group(2))
                vt = rm.group(3)
                slots = ov_map.setdefault(pc24, ["NULL", "NULL", "NULL", "NULL"])
                if slots[mx_i] == "NULL":
                    nvt = pat_fn.sub(_repl, vt)
                    all_decls.append(f"extern RecompReturn {nvt}(CpuState *cpu);")
                    slots[mx_i] = nvt
            for pc24, slots in sorted(ov_map.items()):
                all_rows.append(f"    {{ 0x{pc24:06X}u, 0x{sig_pc24:06X}u, 0x{sig_len:X}u, 0x{h:08X}u, {{ {', '.join(slots)} }} }},")
            print(f"v2_emit: emitted secondary overlay {k} (0x{rc.pc24:06X} <- rom 0x{rc.rom_off:X}, {len(funcs)} roots, hash=0x{h:08X})")
    if all_rows:
        decls_uniq = sorted(set(all_decls))
        ov_c = [
            '#include "cpu_state.h"',
            '#include "program_module.h"',
            "",
            *decls_uniq,
            "",
            "static const RamOverlayEntry s_ram_overlays[] = {",
            *all_rows,
            "};",
            "",
            "SNES_PROGRAM_MODULE_CONSTRUCTOR(_register_ram_overlays) {",
            "    cpu_register_ram_overlays(s_ram_overlays, (unsigned)(sizeof(s_ram_overlays) / sizeof(s_ram_overlays[0])));",
            "}",
            "",
        ]
        ov_reg_path.write_text(chr(10).join(ov_c), encoding="utf-8")

def main() -> int:
    parser = argparse.ArgumentParser(
        description="manifest-driven LLE-first v2 generation")
    parser.add_argument("--rom", required=True)
    parser.add_argument("--no-secondary-overlays", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cfg-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--source-root", action="append", default=[])
    parser.add_argument(
        "--profile-manifest", action="append", default=[],
        help="tier2 coverage manifest whose clean targets become optional "
             "AOT roots (repeatable)")
    parser.add_argument("--legacy-profile-rom-sha256", help="Explicitly associate legacy profiles with this ROM digest")
    parser.add_argument("--generation-recipe-digest",
                        help="SHA-256 of the SDK's project recipe and hook sources")
    parser.add_argument(
        "--historical-profile-manifest", action="append", default=[],
        help="Retain seeds from a separate historical checkpoint/bundle; "
             "validate each identity independently, never merge its costs")
    parser.add_argument(
        "--cfg-roots", action="store_true",
        help="treat every cfg `func` declaration as an analysis root in "
             "addition to the architectural vectors. This is the static-"
             "coverage policy: the declared surface is materialized as AOT "
             "wherever the analysis proves it; LLE remains the failsafe for "
             "anything unprovable, never the plan of record.")
    parser.add_argument(
        "--module-id", default="main",
        help="program-module id recorded in the generated module_v2.c "
             "descriptor and used by the runtime registry "
             "(runner/src/program_module.h) to select this tree "
             "(default: main)")
    parser.add_argument(
        "--module-prefix", default=None,
        help="prefix every generated symbol as <prefix>_<name> through a "
             "generated module_namespace.h so this module can be linked "
             "beside another generated module (content variants). Requires "
             "a funcs.h beside the cfg files; default: no prefix")
    parser.add_argument("--region-paced", action="store_true",
                        help="opt in to conservative native-mode per-access region timing (requires --instruction-blocks)")
    parser.add_argument("--aot-resume", action=argparse.BooleanOptionalAction, default=True,
                        help="every compiled instruction is also an entry, so code a deadline stopped in "
                             "goes on compiled (requires --region-paced)")
    parser.add_argument("--no-host-root-scan", action="store_true")
    parser.add_argument("--host-alias-header", default=None,
                        help="funcs.h whose alias declarations name host entry "
                             "points (default: funcs.h beside the cfg files). "
                             "Regeneration passes the funcs.h it is about to "
                             "publish, so a first run equals every later one.")
    parser.add_argument("--disassembly-entry-modes", action="store_true",
                        help="probe all M/X modes at byte-authoritative declared entries; "
                             "contradictory paths remain LLE (requires gameplay qualification)")
    parser.add_argument("--no-hle", action="store_true")
    parser.add_argument("--compact-resume", action="store_true", default=False, help="opt-in: emit aot_resume entries only at block leaders and yield sites")
    parser.add_argument("--pure-native", action="store_true", default=False, help="opt-in: emit pure-native AOT table dispatch with zero interp_tier/indirect/bal sites")
    parser.add_argument("--image-overlay", action="append", default=[],
                        help="apply a project IPS overlay to loaded bytes; never writes the original image")
    parser.add_argument("--image-overlay-sha256", action="append", default=[])
    parser.add_argument("--image-original-sha256")
    parser.add_argument("--max-insns", type=int, default=4096)
    parser.add_argument("--max-nodes", type=int, default=None,
                        help="analyzer node cap (default: scales with ROM size, 100k/MB, min 100k)")
    parser.add_argument("--instruction-blocks", action="store_true",
                        help="check host deadlines at every guest instruction boundary")
    parser.add_argument(
        "--analysis-backend", choices=("auto", "native", "python"),
        default="native",
        help="accepted for compatibility: the native analyzer is the only "
             "one; auto means native, and python is an error")
    parser.add_argument(
        "--no-link-closure-check", action="store_true",
        help="skip the post-emit check that every called <Name>_M<m>X<x> "
             "variant is also defined somewhere in the generated tree. The "
             "check exists because an unclosed tree otherwise surfaces as "
             "linker noise long after generation reported success; turn it "
             "off only to inspect a known-broken tree")
    parser.add_argument(
        "--source-reads", action="store_true", default=False,
        help="emit source_reads.json and source_reads_v2.c proof metadata "
             "(disabled by default; unused at runtime in NSO)")
    parser.add_argument(
        "--bank-shard-threshold-kib", type=int, default=2048,
        help="shard generated banks at or above this source size into "
             "stable translation units (default: 512 KiB; 0 shards every "
             "non-empty bank)")
    parser.add_argument(
        "--bank-shard-pc-span", type=lambda value: int(value, 0),
        default=0x2000,
        help="entry-PC range per bank translation unit (default: 0x400; "
             "0 disables sharding)")
    parser.add_argument("--allow-incomplete", action="store_true", help="Do not fail build on unresolved static targets")
    args = parser.parse_args()
    if args.region_paced and not args.instruction_blocks:
        parser.error("--region-paced requires --instruction-blocks")
    # aot_resume works on basic-block leaders (including MVN/MVP yields) as well as --instruction-blocks.
    if args.analysis_backend == "python":
        parser.error("the Python analyzer was retired; the native analyzer "
                     "is the only one (drop --analysis-backend python)")
    try:
        symbols = sync_symbols(pathlib.Path(args.cfg_dir).resolve())
        symbol_roots = tuple(VariantKey(s.pc24, s.entry_m, s.entry_x)
                             for s in symbols if s.emit)
        with configured_authority(args.rom, args.cfg_dir) as (cfg_dir, probe_modes):
            args.disassembly_entry_modes |= probe_modes
            return _generate(args, parser, cfg_dir, symbol_roots=symbol_roots)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


def _generate(args, parser, cfg_dir, *, symbol_roots=()):
    shard_threshold_bytes = max(0, args.bank_shard_threshold_kib) * 1024
    shard_pc_span = max(0, args.bank_shard_pc_span)

    started = time.perf_counter()
    out_dir = pathlib.Path(args.out_dir).resolve()
    overlay_fingerprints = []
    if args.image_overlay:
        if (len(args.image_overlay) != len(args.image_overlay_sha256)
                or not re.fullmatch(r'[0-9a-fA-F]{64}', args.image_original_sha256 or '')
                or any(not re.fullmatch(r'[0-9a-fA-F]{64}', p) for p in args.image_overlay_sha256)):
            raise ValueError('image overlays require original and per-overlay SHA-256 guards')
        original = pathlib.Path(args.rom).read_bytes()
        original_sha256 = hashlib.sha256(original).hexdigest()
        if original_sha256 != args.image_original_sha256.lower():
            raise ValueError('original image identity mismatch at overlay apply boundary')
        rom = original[512:] if len(original) % 1024 == 512 else original
        from image_overlay import verified_overlay_image
        rom, overlay_fingerprints = verified_overlay_image(
            rom, zip(args.image_overlay, args.image_overlay_sha256))
        set_rom_mapping(detect_rom_mapping(rom), len(rom))
    else:
        if args.image_overlay_sha256 or args.image_original_sha256:
            raise ValueError('image identity guards require an overlay')
        rom = load_rom(args.rom)
    analysis_image = rom if args.image_overlay else None
    try:
        validate_module_identity(args.module_id, args.module_prefix)
    except ValueError as exc:
        parser.error(str(exc))
    # The module descriptor names the IMAGE this tree was generated from, so
    # take the digest before ram_routine blobs are materialized into the copy
    # the analyzer sees.
    rom_sha256_hex = hashlib.sha256(rom).hexdigest()
    rom_image_size = len(rom)
    parsed = _load_cfgs(cfg_dir)
    from v2.cfg_loader import verify_expected_bytes
    try:
        verify_expected_bytes(parsed, rom)
    except ValueError as exc:
        parser.error(str(exc))
    # cfg entry_mx_at/manual func overrides remain authoritative when a
    # symbol requests an AOT root at an already configured entry.
    entry_modes = {
        (bank << 16) | entry.start: (entry.entry_m, entry.entry_x)
        for bank, _path, cfg in parsed for entry in cfg.entries
    }
    symbol_roots = tuple(
        VariantKey(key.pc24, *entry_modes.get(key.pc24, (key.m, key.x)))
        for key in symbol_roots)
    # Materialize ram_routine blobs into the ROM image + reloc registry so
    # their WRAM entries decode as ordinary AOT bodies. The native analyzer
    # seeds the same WRAM roots from cfg; passing them as additional roots
    # too keeps the demand explicit.
    rom, ram_routine_roots, auto_relocs = _install_ram_routines(rom, parsed)
    try:
        native_path = ensure_native_analyzer()
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))
    analysis_backend = "native"
    source_roots = [pathlib.Path(p).resolve() for p in args.source_root]
    if not source_roots and not args.no_host_root_scan:
        conventional = pathlib.Path(args.cfg_dir).resolve().parent / "src"
        if conventional.exists():
            source_roots.append(conventional)
    host_alias_header = (pathlib.Path(args.host_alias_header).resolve()
                         if args.host_alias_header else None)
    if host_alias_header is not None and not host_alias_header.is_file():
        parser.error(f"--host-alias-header not found: {host_alias_header}")
    host_roots = () if args.no_host_root_scan else discover_host_roots(
        parsed, source_roots, excluded_roots=(out_dir,),
        host_alias_header=host_alias_header)
    declared_entry_pcs = {
        ((bank & 0xFF) << 16) | (entry.start & 0xFFFF)
        for bank, _path, cfg in parsed for entry in cfg.entries
    }
    try:
        profile_force_lle = set()
        profile_roots = discover_profile_roots(
            args.profile_manifest, declared_entry_pcs, profile_force_lle,
            expected_rom=rom_sha256_hex, expected_module=args.module_id,
            legacy_rom=args.legacy_profile_rom_sha256,
            historical_paths=args.historical_profile_manifest)
    except ValueError as exc:
        parser.error(str(exc))
    if profile_force_lle and parsed:
        # Coverage and promotion are separate contracts. Keep every observed
        # boundary in the exact LLE manifest, but only let the profile's
        # explicitly qualified targets reach AOT eligibility.
        parsed[0][2].force_lle.update(profile_force_lle)
    additional_roots = tuple(sorted(
        set(host_roots) | set(profile_roots) | set(ram_routine_roots) | set(symbol_roots)
        | (set(discover_authority_roots(parsed)) if args.disassembly_entry_modes else set())))

    def generator_digest_for():
        tree_digest = _tree_digest((
            REPO / "recompiler" / "v2", pathlib.Path(__file__).resolve(),
            REPO / "recompiler" / "snes65816.py",
            REPO / "tools" / "v2_analyze.py",
            REPO / "tools" / "image_overlay.py",
            REPO / "tools" / "disassembly_layout.py",
            REPO / "tools" / "sync_symbols.py",
            REPO / "tools" / "ingest_disassembly_authority.py",
            REPO / "recompiler-rs" / "src",
            REPO / "recompiler-rs" / "Cargo.toml",
            REPO / "recompiler-rs" / "Cargo.lock",
            native_path))
        inputs = f"{tree_digest}\0{_emit_switch_digest()}"
        if args.generation_recipe_digest:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", args.generation_recipe_digest):
                raise ValueError("generation recipe digest must be a SHA-256")
            inputs += "\0recipe=" + args.generation_recipe_digest.lower()
        return hashlib.sha256(inputs.encode()).hexdigest()

    effective_max_nodes = (
        args.max_nodes if args.max_nodes is not None
        else max(100_000, ((len(rom) + 1_048_575) // 1_048_576) * 100_000)
    )
    generator_digest = generator_digest_for()
    config_digest = _config_digest(parsed, host_alias_header)
    analysis_input_digest = _analysis_input_digest(
        rom=rom,
        generator_digest=generator_digest,
        config_digest=config_digest,
        additional_roots=additional_roots,
        force_lle=profile_force_lle,
        cfg_roots=args.cfg_roots,
        analysis_backend=analysis_backend,
        enable_hle=not args.no_hle,
        max_insns=args.max_insns,
        max_nodes=effective_max_nodes,
        shard_threshold_bytes=shard_threshold_bytes,
        shard_pc_span=shard_pc_span,
        module_id=args.module_id, module_prefix=args.module_prefix,
        instruction_blocks=args.instruction_blocks,
        region_paced=args.region_paced,
        aot_resume=args.aot_resume,
    )
    cached = _verified_cached_stats(out_dir, analysis_input_digest)
    if cached is not None and not args.no_link_closure_check:
        # Reuse re-publishes an earlier run's verdict. If that tree predates
        # this check (or was produced with it off), reusing it would silently
        # hand the compiler the same unlinkable output again.
        assert_closed(out_dir)
    if cached is not None:
        elapsed = time.perf_counter() - started
        print(
            f"v2_emit: {cached['roots']} roots, "
            f"{cached['emitted_variants']} exact AOT variants, "
            f"{cached['lle_variants']} LLE variants")
        print(
            f"v2_emit: 0 bank(s) emitted, {cached['banks']} reused "
            f"in {elapsed:.2f}s")
        print(f"v2_emit: reused verified published output {out_dir}")
        return 0

    # The emitter's cfg model needs the friendly auto_vectors entries
    # (I_RESET/I_NMI/I_IRQ); the native analyzer seeds its own copy.
    _seed_auto_vectors(parsed, rom)
    try:
        manifest, helpers, inline_args, native_output = build_manifest_native(
            rom_path=args.rom, cfg_dir=cfg_dir, rom_data=analysis_image,
            all_cfg_roots=args.cfg_roots,
            additional_roots=additional_roots,
            force_lle=profile_force_lle,
            reloc_regions=auto_relocs,
            executable=native_path,
            max_insns=args.max_insns,
            max_nodes=effective_max_nodes,
            collect_source_reads=args.source_reads)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(f"native analysis failed: {exc}")
    if native_output:
        print(native_output)
    # Build-time static completeness check: fail with exact missing roots on any
    # unresolved mapped-ROM static target (ignoring 0xFFFF sentinels and unmapped banks).
    missing_static = []
    seen_missing = set()
    _rom_size = len(rom)
    _is_hirom = getattr(rom, "mode", None) == "hirom" or getattr(rom, "is_hirom", False)
    def _is_real_rom_pc(pc24: int) -> bool:
        lo = pc24 & 0xFFFF
        if lo == 0xFFFF:
            return False
        if not _is_hirom and lo < 0x8000:
            return False
        bank = (pc24 >> 16) & 0xFF
        if _is_hirom:
            if bank in (0x7E, 0x7F):
                return False
            off = ((bank & 0x3F) * 0x10000) + lo
            return off < _rom_size
        else:
            if bank in (0x7E, 0x7F):
                return False
            off = ((bank & 0x7F) * 0x8000) + (lo - 0x8000)
            return off < _rom_size

    for node_key, node in manifest.nodes.items():
        pc24 = node_key.pc24 & 0xFFFFFF
        disp_str = str(getattr(node.disposition, "value", node.disposition)).lower()
        reasons_list = list(getattr(node, "reasons", ()))
        # Flag real ROM lle_only nodes that aren't structural data-as-code poison
        _poison_tags = ("empty_decode", "structural_poison", "invalid_opcode", "decode_budget_exhausted")
        if disp_str != "aot_eligible" and _is_real_rom_pc(pc24):
            if not any(any(pt in str(r) for pt in _poison_tags) for r in reasons_list):
                k = (pc24, node_key.m & 1, node_key.x & 1)
                if k not in seen_missing:
                    seen_missing.add(k)
                    missing_static.append((pc24, node_key.m & 1, node_key.x & 1, f"disposition={disp_str} reasons={reasons_list}"))
        for d in getattr(node, "demands", ()):
            dkind = str(getattr(d.kind, "value", d.kind)).lower()
            dres = str(getattr(d.resolution, "value", d.resolution)).lower()
            if dkind in ("direct_call", "direct_tail_call", "direct_jump") and dres != "aot_exact":
                tgt = getattr(d, "target", None)
                if tgt is not None:
                    tpc = tgt.pc24 & 0xFFFFFF
                    if _is_real_rom_pc(tpc):
                        # Only flag if the target node isn't simply poisoned data-as-code
                        tnode = manifest.nodes.get(tgt)
                        treasons = list(getattr(tnode, "reasons", ())) if tnode is not None else []
                        if not any(any(pt in str(r) for pt in _poison_tags) for r in treasons):
                            k = (tpc, tgt.m & 1, tgt.x & 1)
                            if k not in seen_missing:
                                seen_missing.add(k)
                                missing_static.append((tpc, tgt.m & 1, tgt.x & 1, f"from 0x{getattr(d, 'site_pc24', 0):06X} ({dkind}, {dres})"))
    if missing_static and not args.allow_incomplete:
        import sys as _sys
        print(f"v2_emit: ERROR: static completeness check failed ({len(missing_static)} unresolved static target(s)):", file=_sys.stderr)
        for tpc, tm, tx, why in sorted(missing_static):
            print(f"  func bank_{tpc >> 16:02X}_{tpc & 0xFFFF:04X} {tpc & 0xFFFF:04X} entry_mx:{tm},{tx}  # bank 0x{tpc >> 16:02X} ({why})", file=_sys.stderr)
        return 1

    result = emit_program(
        rom=rom,
        parsed=parsed,
        manifest=manifest,
        dispatch_helpers=helpers,
        inline_arg_map=inline_args,
        out_dir=out_dir,
        manifest_text=manifest.to_json(),
        generator_digest=generator_digest,
        config_digest=config_digest,
        analysis_input_digest=analysis_input_digest,
        callee_exit_mx={
            (key.pc24, key.m, key.x): pair
            for key, pair in manifest.exit_modes.items()
        },
        callee_exit_mx_modes={
            (key.pc24, key.m, key.x): frozenset(mode_set)
            for key, mode_set in manifest.exit_mode_sets.items()
        },
        enable_hle=not args.no_hle,
        instruction_blocks=args.instruction_blocks,
        region_paced=args.region_paced,
        aot_resume=args.aot_resume,
        pure_native=args.pure_native,
        compact_resume=args.compact_resume,
        shard_threshold_bytes=shard_threshold_bytes,
        shard_pc_span=shard_pc_span,
        check_link_closure=not args.no_link_closure_check,
        module_id=args.module_id,
        module_prefix=args.module_prefix,
        rom_sha256_hex=rom_sha256_hex,
        rom_size=rom_image_size,
        host_alias_header=host_alias_header,
    )
    if args.image_overlay:
        inputs = dict(original_sha256=original_sha256,
                      loaded_image_sha256=rom_sha256_hex,
                      overlays=overlay_fingerprints)
        inputs['plan_sha256'] = hashlib.sha256(
            json.dumps(inputs, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        (out_dir / '.snesrecomp-image-view.json').write_text(
            json.dumps(inputs, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    elapsed = time.perf_counter() - started
    print(
        f"v2_emit: {len(manifest.roots)} roots, {result.emitted_variants} "
        f"exact AOT variants, {result.lle_variants} LLE variants")
    print(
        f"v2_emit: {result.emitted_banks} bank(s) emitted, "
        f"{result.reused_banks} reused in {elapsed:.2f}s")
    if not args.no_secondary_overlays:
        _emit_secondary_ram_overlays(
            rom_path=Path(args.rom),
            rom_bytes=rom,
            cfg_dir=Path(args.cfg_dir),
            out_dir=out_dir,
            parsed=parsed,
            args=args,
        )
    # Hard guard: verify emitted C/H files contain zero interp_tier_* fallback calls.
    _interp_hits = []
    for _gf in sorted(out_dir.glob("*.[ch]")):
        if "interp_tier_" in _gf.read_text(encoding="utf-8", errors="ignore"):
            _interp_hits.append(_gf.name)
    if _interp_hits:
        import sys as _sys
        print(f"v2_emit: ERROR: emitted files still contain interp_tier_ calls: {_interp_hits}", file=_sys.stderr)
        return 1
    print(f"v2_emit: atomically published {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
