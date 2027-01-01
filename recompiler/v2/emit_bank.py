import re
"""snesrecomp.recompiler.v2.emit_bank

Bank-level emit driver: walks every cfg entry in one bank and emits a
complete C source file containing every function as a separate
`void bank_BB_AAAA(CpuState *cpu)` definition.

Replaces v1's per-bank emit driver (the call-site of `emit_function`
inside `recomp.py`'s top-level `main()`).

Public API:
    emit_bank(rom, bank, entries, *, file_name=None,
              mode_overrides=None) -> str

`entries` is a list of `BankEntry` records describing each function to
emit. The caller (cfg loader, in Phase 6c) is responsible for parsing
the cfg and building this list.
"""

import sys
import pathlib

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_RECOMPILER_DIR = _THIS_DIR.parent
for p in (str(_THIS_DIR), str(_RECOMPILER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dataclasses import dataclass  # noqa: E402
from typing import List, Optional, Tuple  # noqa: E402

from v2.decoder import decode_function, FunctionDecodeGraph
from v2.emit_function import emit_function, _own_inline_skip
_CMT_STR_RE = re.compile(r'("(?:\\.|[^"\\])*")|/\*[\s\S]*?\*/')

def _strip_c_comments(text: str) -> str:
    no_cmt = _CMT_STR_RE.sub(lambda m: m.group(1) if m.group(1) is not None else "", text)
    out = []
    for ln in no_cmt.splitlines():
        s = ln.strip()
        if s:
            out.append(s)
    return "\n".join(out) + "\n"

  # noqa: E402
from v2.naming import (  # noqa: E402
    default_func_name as _default_func_name_local,
    variant_suffix as _variant_suffix,
)


@dataclass
class BankEntry:
    """One function to emit in this bank.

    Attributes:
        name: C function name (e.g. "I_RESET", "ProcessNormalSprites").
            If None, defaults to bank_BB_AAAA based on the start PC.
        start: 16-bit local PC, must be in $8000-$FFFF for LoROM.
        end: optional exclusive end PC. If None, decoder runs until
            terminators.
        entry_m, entry_x: entry mode-state. Default (1, 1) — 65816 reset
            state, which is what most SMW functions are entered with.
        tail_call_pc16: optional 16-bit local PC of a SIBLING fn declared
            elsewhere in this bank that this fn deliberately falls
            through into. cfg directive `tail_call:<hex>` on a func line
            sets this. The boundary edge — formerly an unresolvable
            cross-fn goto — gets emitted as
                `return Sibling_M{m}X{x}(cpu);`
            in the calling fn's C body. Encodes a real ROM idiom (two
            asm entry points sharing a body) the recompiler can't
            otherwise prove from bytes alone.
    """
    name: Optional[str]
    start: int
    end: Optional[int] = None
    entry_m: int = 1
    entry_x: int = 1
    tail_call_pc16: Optional[int] = None
    # entry_s_offset: signed adjustment applied to cpu->S when recording
    # _entry_s at function entry.  Use when the function is only ever
    # tail-called from a sibling that left the stack in a non-standard
    # state (e.g. an unmatched PHB), so the host-return check
    # (_hrv && _ret_s == _entry_s) fires correctly.  Default 0 (no
    # adjustment).  Set via cfg `entry_s_offset:<n>` on a func line.
    entry_s_offset: int = 0



_SOLO_HDR_RE = re.compile(r"^RecompReturn\s+(\w+)_M([01])X([01])\(CpuState\s*\*cpu\)\s*\{$")
_GRP_HDR_RE = re.compile(r"^static\s+RecompReturn\s+(_grp_\w+)_M([01])X([01])\(CpuState\s*\*cpu,\s*uint32\s+_entry\)\s*\{$")
_LBL_LINE_RE = re.compile(r"^\s*L_([0-9A-F]{4})_M([01])X([01]):(\s*;)?\s*$")
_LBL_REF_RE = re.compile(r"\b(L_[0-9A-F]{4})_M[01]X[01]\b")
_CASE_MX_RE = re.compile(r"^(\s*case\s+)0x[0-9A-Fa-f]+u(:\s*goto\s+L_([0-9A-F]{4}))_M[01]X[01];")


def _split_single_mode_fn(src: str):
    """Parse a single-mode solo or _grp_ function into (kind, key_id, mx, prologue, blocks, epilogue, wrappers)."""
    raw_lines = [l for l in _strip_c_comments(src).splitlines() if l.strip()]
    if not raw_lines:
        return None
    lines = raw_lines
    if "recomp_plp(" in src or "recomp_xce(" in src:
        return None
    m_solo = _SOLO_HDR_RE.match(lines[0])
    m_grp = _GRP_HDR_RE.match(lines[0]) if not m_solo else None
    if not m_solo and not m_grp:
        return None
    if m_solo:
        if "(_aot_resume & 0xFFFFu) << 2" in src:
            return None
        kind = "solo"
        base = m_solo.group(1)
        mx = (int(m_solo.group(2)), int(m_solo.group(3)))
        fn_end = len(lines) - 1
        while fn_end > 0 and lines[fn_end].strip() != "}":
            fn_end -= 1
        fn_lines = lines[:fn_end + 1]
        wrappers = lines[fn_end + 1:]
    else:
        kind = "grp"
        base = m_grp.group(1)
        mx = (int(m_grp.group(2)), int(m_grp.group(3)))
        # _grp_ ends at the line right before "RecompReturn _grp_..._r("
        fn_end = len(lines) - 1
        _wrap_re = re.compile(r"^RecompReturn\s+\w+\(CpuState\s*\*cpu\)\s*\{")
        for idx in range(1, len(lines)):
            if _wrap_re.match(lines[idx]):
                fn_end = idx - 1
                break
        while fn_end > 0 and lines[fn_end].strip() != "}":
            fn_end -= 1
        fn_lines = lines[:fn_end + 1]
        wrappers = lines[fn_end + 1:]

    # Find all L_XXXX_MmXx: labels and verify single-mode
    lbl_positions = []
    modes = set()
    for idx, ln in enumerate(fn_lines):
        lm = _LBL_LINE_RE.match(ln)
        if lm:
            lbl_positions.append((idx, lm.group(1), bool(lm.group(4))))
            modes.add((int(lm.group(2)), int(lm.group(3))))
    if not lbl_positions or len(modes) != 1 or next(iter(modes)) != mx:
        return None

    # Exclude trailing epilogue ("RecompStackPop(); return RECOMP_RETURN_NORMAL; }") from last block
    epilogue_start = len(fn_lines) - 1
    while epilogue_start > lbl_positions[-1][0] + 1:
        st = fn_lines[epilogue_start - 1].strip()
        if st in ("return RECOMP_RETURN_NORMAL;", "RecompStackPop();"):
            epilogue_start -= 1
        else:
            break

    prologue = fn_lines[:lbl_positions[0][0]]
    epilogue = fn_lines[epilogue_start:]
    blocks = []
    for bi, (pos, pc16, has_semi) in enumerate(lbl_positions):
        nxt = lbl_positions[bi + 1][0] if bi + 1 < len(lbl_positions) else epilogue_start
        body_lines = [_LBL_REF_RE.sub(r"\1_MX", l) for l in fn_lines[pos + 1:nxt]]
        blocks.append((pc16, has_semi, tuple(body_lines)))
    pcs = tuple(pc for pc, _, _ in blocks)
    return (kind, base, mx, pcs, prologue, blocks, epilogue, wrappers)


_SOLO_ALIAS_RE = re.compile(
    r"^RecompReturn\s+(\w+)_M([01])X([01])\(CpuState\s*\*cpu\)\s*\{\s*return\s+(\w+)_M([01])X([01])\(cpu\);\s*\}$"
)


def _unify_mx_variants(parts: list[str]) -> list[str]:
    """Merge M/X variants sharing the exact same decoded PC sequence into one body
    with runtime cpu->m_flag / cpu->x_flag guards only around width-dependent blocks."""
    parsed = {}
    groups = {}
    solo_aliases = {}
    for idx, src in enumerate(parts):
        am = _SOLO_ALIAS_RE.match(src.strip())
        if am and am.group(1) == am.group(4):
            base = am.group(1)
            alias_mx = (int(am.group(2)), int(am.group(3)))
            canon_mx = (int(am.group(5)), int(am.group(6)))
            solo_aliases.setdefault((base, canon_mx), []).append(alias_mx)
            continue
        info = _split_single_mode_fn(src)
        if info is None:
            continue
        kind, base, mx, pcs = info[0], info[1], info[2], info[3]
        gkey = (kind, base, pcs) if kind == "solo" else (kind, pcs)
        parsed[idx] = info
        groups.setdefault(gkey, []).append(idx)

    replacements = {}
    for gkey, idxs in groups.items():
        if len(idxs) < 2:
            continue
        # Ensure distinct (m, x) modes
        by_mx = {}
        ok = True
        for i in idxs:
            mx = parsed[i][2]
            if mx in by_mx:
                ok = False; break
            by_mx[mx] = i
        if not ok or len(by_mx) < 2:
            continue

        canon_idx = idxs[0]
        kind, c_base, c_mx, pcs, c_pro, c_blks, c_epi, c_wraps = parsed[canon_idx]
        c_sym = f"{c_base}_M{c_mx[0]}X{c_mx[1]}"

        # Build unified prologue (normalize L_XXXX_MmXx -> L_XXXX_MX, and for _grp_ dispatch by PC16)
        out = []
        for ln in c_pro:
            if kind == "grp":
                if "uint32 _go = _aot_resume ?" in ln:
                    out.append("  uint32 _go = _aot_resume ? (_aot_resume & 0xFFFFu) : (_entry >> 2);")
                    continue
                if "uint32 _go = _entry;" in ln:
                    out.append("  uint32 _go = (_entry >> 2);")
                    continue
                cm = _CASE_MX_RE.match(ln)
                if cm:
                    out.append(f"{cm.group(1)}0x{cm.group(3)}u{cm.group(2)}_MX;")
                    continue
            out.append(_LBL_REF_RE.sub(r"\1_MX", ln))

        # Emit unified blocks
        abort_merge = False
        for bi, pc16 in enumerate(pcs):
            has_semi = any(parsed[i][5][bi][1] for i in idxs)
            out.append(f"  L_{pc16}_MX: ;" if has_semi else f"  L_{pc16}_MX:")
            bmap = {}
            for i in idxs:
                mx_i = parsed[i][2]
                blines_i = parsed[i][5][bi][2]
                bmap[mx_i] = blines_i
                if kind == "solo":
                    for alias_mx in solo_aliases.get((c_base, mx_i), ()):
                        bmap[alias_mx] = blines_i
            uniq = set(bmap.values())
            if len(uniq) == 1:
                out.extend(next(iter(uniq)))
                continue
            m0 = {b for (m, _x), b in bmap.items() if m == 0}
            m1 = {b for (m, _x), b in bmap.items() if m == 1}
            x0 = {b for (_m, x), b in bmap.items() if x == 0}
            x1 = {b for (_m, x), b in bmap.items() if x == 1}
            if len(m0) == 1 and len(m1) == 1:
                out.append("  if (cpu->m_flag) {")
                out.extend(next(iter(m1)))
                out.append("  } else {")
                out.extend(next(iter(m0)))
                out.append("  }")
            elif len(x0) == 1 and len(x1) == 1:
                out.append("  if (cpu->x_flag) {")
                out.extend(next(iter(x1)))
                out.append("  } else {")
                out.extend(next(iter(x0)))
                out.append("  }")
            else:
                out.append("  switch (((cpu->m_flag & 1u) << 1) | (cpu->x_flag & 1u)) {")
                for (m, x), blines in sorted(bmap.items()):
                    out.append(f"    case {(m << 1) | x}: {{")
                    out.extend(blines)
                    out.append("    } break;")
                if len(bmap) < 4:
                    abort_merge = True
                    break
                out.append("  }")

        if abort_merge:
            continue
        out.extend(c_epi)
        # Emit wrappers
        if kind == "solo":
            for i in idxs[1:]:
                _, o_base, o_mx, *_ = parsed[i]
                o_sym = f"{o_base}_M{o_mx[0]}X{o_mx[1]}"
                out.append(f"RecompReturn {o_sym}(CpuState *cpu) {{ return {c_sym}(cpu); }}")
        else:
            out.extend(c_wraps)
            for i in idxs[1:]:
                _, o_base, o_mx, _, _, _, _, o_wraps = parsed[i]
                o_sym = f"{o_base}_M{o_mx[0]}X{o_mx[1]}"
                for w in o_wraps:
                    out.append(w.replace(f"{o_sym}(", f"{c_sym}("))

        merged_src = "\n".join(out)
        orig_len = sum(len(parts[i]) for i in idxs)
        if len(merged_src) < orig_len * 0.92:
            replacements[canon_idx] = merged_src
            for i in idxs[1:]:
                replacements[i] = ""

    if not replacements:
        return parts
    return [replacements.get(i, p) for i, p in enumerate(parts) if replacements.get(i, p) != ""]


def emit_bank(rom: bytes, bank: int,
              entries: List[BankEntry],
              *,
              file_header: Optional[str] = None,
              dispatch_helpers=None,
              indirect_call_tables=None,
              indirect_dispatch=None,
              terminal_jsr_sites=None,
              noreturn_jsr_sites=None,
              live_operand_sites=None,
              mod_operand_sites=None,
              entry_hooks=None,
              mod_hooks=None,
              brk_rti_sites=None,
              instruction_blocks: bool = False,
              region_paced: bool = False,
              aot_resume: bool = False,
              compact_resume: bool = False,
              suppressed_collector=None,
              const_z_fold_collector=None,
              dispatch_target_suppressed_collector=None,
              unresolved_indirect_collector=None,
              data_regions=None,
              exclude_ranges: Optional[List[Tuple[int, int]]] = None,
              callee_exit_mx=None,
              callee_exit_mx_modes=None,
              hle_spc_upload=None,
              hle_func=None,
              hle_dispatch=None,
              inline_arg_map=None,
              declared_entry_pcs=None,
              host_alias_entries=None) -> str:
    """Emit one bank's C source.

    Args:
        rom: full LoROM image (bytes).
        bank: 8-bit bank number.
        entries: list of BankEntry records — one per function.
        file_header: optional C header lines (includes, banner). If
            None, a default header is emitted.

    Returns:
        Complete C source file as a string. Caller writes it to disk.
    """
    if file_header is None:
        file_header = _default_file_header(bank)

    parts: List[str] = [file_header, ""]

    # Forward decls for every in-bank entry. Each entry emits at the
    # variant-mangled name (`Foo_M{m}X{x}`); calls to later-defined
    # functions need the suffixed declaration to satisfy C lookup.
    parts.append("/* Forward declarations for in-bank entries. */")
    _mx_seen = {}
    for entry in entries:
        base = entry.name or _default_func_name_local(bank, entry.start)
        suffix = _variant_suffix(entry.entry_m, entry.entry_x)
        parts.append(f"RecompReturn {base}{suffix}(CpuState *cpu);")
    parts.append("")

    # Build a (start_pc16 -> base_name) lookup so a `tail_call:<addr>`
    # directive on one entry can be resolved to the sibling entry's C
    # base name for emission. Mirrors variant_suffix at emit_function
    # call time so the suffix matches the boundary's (m, x).
    by_start: dict = {}
    for e in entries:
        b = e.name or _default_func_name_local(bank, e.start)
        by_start[e.start & 0xFFFF] = b

    # Set of named function entry PCs in THIS bank — passed to the
    # decoder so a cross-end: JUMP that lands on a sibling entry is
    # NOT inline-imported. Without this gate, the decoder pulls the
    # sibling's entire body into the source function's CFG; that's
    # what produced the Zelda intro-loop oscillation (Intro_Init_
    # Continue's BCS to Intro_InitializeMemory_darken inlined darken
    # into Intro_Init_Continue and ran darken's submodule_index++ on
    # the wrong dispatch path). Each entry sees the set minus its own
    # start so back-edges to self stay local.
    # A function boundary remains a boundary even when its exact body was
    # selected for LLE rather than AOT. Using only `entries` here is subtly
    # wrong in the manifest emitter because that list intentionally contains
    # AOT survivors only: an AOT predecessor can then inline straight through
    # an LLE-only sibling and silently change function ownership, stack-unwind
    # watermarks, and P/M/X restoration. Analysis decoded against every cfg
    # declaration, so emission must use the identical boundary set. The
    # missing exact tail target is lowered to authoritative LLE below.
    all_entry_pcs = {
        int(pc) & 0xFFFF for pc in (declared_entry_pcs or ())
    }
    all_entry_pcs.update(e.start & 0xFFFF for e in entries)

    # Tail-call stack imbalance is handled dynamically by emitted tail
    # transfers: they pass the caller's _entry_s/_hrv to the tail target,
    # and the target prologue consumes that context before recording its
    # frame. Do not auto-mutate entry.entry_s_offset here; a fixed per-entry
    # offset is weaker than the runtime context and conflicts across variants.
    # Manual cfg `entry_s_offset:<n>` remains supported for explicit projects.

    _can_group = (
        not instruction_blocks
        and not region_paced
        and not entry_hooks
        and not mod_hooks
    )
    _mod_by_pc24 = {pc24 & 0xFFFFFF: spec
                    for pc24, spec in (mod_hooks or {}).items()
                    if ((pc24 >> 16) & 0xFF) == bank}
    _mod_target_pc24s = {((bank & 0xFF) << 16) | (t & 0xFFFF)
                         for _n, _s, targets in _mod_by_pc24.values()
                         for t in targets}
    _hle_pcs = set(hle_func or ()) | set(hle_spc_upload or ())
    _live_ops = (set(live_operand_sites or ()) | set(mod_operand_sites or ())) or None

    _mx_seen = {}
    _WINDOW = 192

    def _emit_solo(entry, prebuilt=None):
        tail_call_target_name = None
        if entry.tail_call_pc16 is not None:
            tgt = entry.tail_call_pc16 & 0xFFFF
            if tgt not in by_start:
                raise ValueError("missing tail_call sibling")
            tail_call_target_name = by_start[tgt]
        sibling_pcs = {pc for pc in all_entry_pcs if pc != (entry.start & 0xFFFF)}
        if entry.end is not None:
            lo = entry.start & 0xFFFF
            hi = entry.end & 0xFFFF
            sibling_pcs = {pc for pc in sibling_pcs if not (lo < pc < hi)}
        src = emit_function(
            rom=rom, bank=bank, start=entry.start, entry_m=entry.entry_m, entry_x=entry.entry_x,
            end=entry.end, func_name=entry.name,
            dispatch_helpers=dispatch_helpers, indirect_call_tables=indirect_call_tables,
            indirect_dispatch=indirect_dispatch, terminal_jsr_sites=terminal_jsr_sites,
            noreturn_jsr_sites=noreturn_jsr_sites, live_operand_sites=live_operand_sites,
            mod_operand_sites=mod_operand_sites, entry_hooks=entry_hooks, mod_hooks=mod_hooks,
            brk_rti_sites=brk_rti_sites, instruction_blocks=instruction_blocks,
            region_paced=region_paced, aot_resume=aot_resume,
                compact_resume=compact_resume,
            suppressed_collector=suppressed_collector, const_z_fold_collector=const_z_fold_collector,
            dispatch_target_suppressed_collector=dispatch_target_suppressed_collector,
            unresolved_indirect_collector=unresolved_indirect_collector,
            data_regions=data_regions, exclude_ranges=exclude_ranges,
            tail_call_pc16=entry.tail_call_pc16, tail_call_target_name=tail_call_target_name,
            entry_s_offset=entry.entry_s_offset,
            callee_exit_mx=callee_exit_mx, callee_exit_mx_modes=callee_exit_mx_modes,
            sibling_entry_pcs=sibling_pcs, hle_spc_upload=hle_spc_upload, hle_func=hle_func,
            hle_dispatch=hle_dispatch, inline_arg_map=inline_arg_map,
            prebuilt_graph=prebuilt,
        )
        _base = entry.name or _default_func_name_local(bank, entry.start)
        _fn_sym = f"{_base}_M{entry.entry_m & 1}X{entry.entry_x & 1}"
        if "(_aot_resume & 0xFFFFu) << 2" not in src:
            _norm = src.replace(_fn_sym, "__SELF__")
            _norm = re.sub(r"/\*.*?\*/", "", _norm)
            _norm = re.sub(r"\b(L_[0-9A-F]{4})_M[01]X[01]\b", r"\1_MX", _norm)
            _dedup_key = (entry.start & 0xFFFF, _norm)
            _canon = _mx_seen.get(_dedup_key)
            if _canon is not None:
                parts.append(f'RecompReturn {_fn_sym}(CpuState *cpu) {{ return {_canon}(cpu); }}')
                return
            _mx_seen[_dedup_key] = _fn_sym
        parts.append(src)

    if not _can_group or len(entries) <= 1:
        for entry in entries:
            _emit_solo(entry)
    else:
        for _w0 in range(0, len(entries), _WINDOW):
            _w_entries = entries[_w0:_w0 + _WINDOW]
            _graphs = {}
            _eligible = []
            for _li, _e in enumerate(_w_entries):
                _pc24 = ((bank & 0xFF) << 16) | (_e.start & 0xFFFF)
                if (_e.end is not None or _e.tail_call_pc16 is not None
                        or _e.entry_s_offset != 0
                        or (_e.start & 0xFFFF) in _hle_pcs
                        or _own_inline_skip(_pc24, inline_arg_map)):
                    continue
                _sib = {pc for pc in all_entry_pcs if pc != (_e.start & 0xFFFF)}
                _graphs[_li] = decode_function(
                    rom, bank, _e.start, _e.entry_m, _e.entry_x, end=None,
                    dispatch_helpers=dispatch_helpers,
                    indirect_call_tables=indirect_call_tables,
                    indirect_dispatch=indirect_dispatch,
                    hle_dispatch=hle_dispatch,
                    data_regions=data_regions,
                    callee_exit_mx=callee_exit_mx,
                    callee_exit_mx_modes=callee_exit_mx_modes,
                    sibling_entry_pcs=_sib,
                    inline_arg_map=inline_arg_map,
                    terminal_jsr_sites=terminal_jsr_sites,
                    noreturn_jsr_sites=noreturn_jsr_sites,
                    brk_rti_sites=brk_rti_sites,
                    hle_entry_pcs=_hle_pcs,
                    live_operand_sites=_live_ops,
                    mod_hook_sites=set(_mod_by_pc24) or None,
                    mod_hook_target_sites=_mod_target_pc24s or None,
                )
                _eligible.append(_li)
            _parent = {i: i for i in _eligible}
            _gsize = {i: 1 for i in _eligible}
            _ginsns = {i: len(_graphs[i].insns) for i in _eligible}
            def _find(x):
                while _parent[x] != x:
                    _parent[x] = _parent[_parent[x]]
                    x = _parent[x]
                return x
            _key_owner = {}
            for _li in _eligible:
                for _k in _graphs[_li].insns:
                    _prev = _key_owner.get(_k)
                    if _prev is None:
                        _key_owner[_k] = _li
                    else:
                        ra, rb = _find(_prev), _find(_li)
                        if ra != rb and (_gsize[ra] + _gsize[rb] <= 64) and (_ginsns[ra] + _ginsns[rb] <= 2500):
                            _parent[rb] = ra
                            _gsize[ra] += _gsize[rb]
                            _ginsns[ra] += _ginsns[rb]
            _comps = {}
            for _li in _eligible:
                _comps.setdefault(_find(_li), []).append(_li)
            _done = set()
            for _root in sorted(_comps):
                _mems = _comps[_root]
                if len(_mems) < 2:
                    continue
                _merged_insns = {}
                _merged_pmx = {}
                _merged_sup, _merged_czf, _merged_dts, _merged_ui = [], [], [], []
                _accepted = []
                for _li in _mems:
                    _g = _graphs[_li]
                    _conflict = False
                    _local_pmx = {}
                    for _k, _di in _g.insns.items():
                        _pmx = (_k.pc & 0xFFFF, _k.m, _k.x)
                        _prev_k = _merged_pmx.get(_pmx) or _local_pmx.get(_pmx)
                        if _prev_k is not None and _prev_k != _k:
                            _conflict = True
                            break
                        _local_pmx[_pmx] = _k
                        _ex = _merged_insns.get(_k)
                        if _ex is not None and tuple(_ex.successors) != tuple(_di.successors):
                            _conflict = True
                            break
                    if _conflict:
                        continue
                    _merged_pmx.update(_local_pmx)
                    _merged_insns.update(_g.insns)
                    _merged_sup.extend(_g.suppressed_indirect_calls)
                    _merged_czf.extend(_g.const_z_folds)
                    _merged_dts.extend(_g.dispatch_targets_suppressed)
                    _merged_ui.extend(_g.unresolved_indirects)
                    _accepted.append(_li)
                if len(_accepted) < 2:
                    continue
                _e0 = _w_entries[_accepted[0]]
                _g0 = _graphs[_accepted[0]]
                _merged_graph = FunctionDecodeGraph(
                    entry=_g0.entry, insns=_merged_insns,
                    suppressed_indirect_calls=_merged_sup, const_z_folds=_merged_czf,
                    dispatch_targets_suppressed=_merged_dts, unresolved_indirects=_merged_ui,
                )
                _grp_name = f"_grp_{bank:02X}_{_e0.start & 0xFFFF:04X}_M{_e0.entry_m & 1}X{_e0.entry_x & 1}"
                _grp_entries = [
                    (_w_entries[_i].start & 0xFFFF, _w_entries[_i].entry_m & 1, _w_entries[_i].entry_x & 1,
                     f"{_w_entries[_i].name}_M{_w_entries[_i].entry_m & 1}X{_w_entries[_i].entry_x & 1}")
                    for _i in _accepted
                ]
                _grp_pcs = {_w_entries[_i].start & 0xFFFF for _i in _accepted}
                _sib = {pc for pc in all_entry_pcs if pc not in _grp_pcs}
                _src = emit_function(
                    rom=rom, bank=bank, start=_e0.start, entry_m=_e0.entry_m, entry_x=_e0.entry_x,
                    end=None, func_name=_grp_name,
                    dispatch_helpers=dispatch_helpers, indirect_call_tables=indirect_call_tables,
                    indirect_dispatch=indirect_dispatch, terminal_jsr_sites=terminal_jsr_sites,
                    noreturn_jsr_sites=noreturn_jsr_sites, live_operand_sites=live_operand_sites,
                    mod_operand_sites=mod_operand_sites, entry_hooks=entry_hooks, mod_hooks=mod_hooks,
                    brk_rti_sites=brk_rti_sites, instruction_blocks=instruction_blocks,
                    region_paced=region_paced, aot_resume=aot_resume,
                    suppressed_collector=suppressed_collector, const_z_fold_collector=const_z_fold_collector,
                    dispatch_target_suppressed_collector=dispatch_target_suppressed_collector,
                    unresolved_indirect_collector=unresolved_indirect_collector,
                    data_regions=data_regions, exclude_ranges=exclude_ranges,
                    tail_call_pc16=None, tail_call_target_name=None, entry_s_offset=0,
                    callee_exit_mx=callee_exit_mx, callee_exit_mx_modes=callee_exit_mx_modes,
                    sibling_entry_pcs=_sib, hle_spc_upload=hle_spc_upload, hle_func=hle_func,
                    hle_dispatch=hle_dispatch, inline_arg_map=inline_arg_map,
                    prebuilt_graph=_merged_graph, group_entries=_grp_entries,
                )
                parts.append(_src)
                _done.update(_accepted)
                for _i in _accepted:
                    _graphs.pop(_i, None)
            for _li, _e in enumerate(_w_entries):
                if _li not in _done:
                    _emit_solo(_e, _graphs.pop(_li, None))
            _graphs.clear()

    # Aliases for cfg-named entries. Hand-written entry-point shims (e.g.
    # smw_rtl.c calling `I_RESET(&g_cpu)`) bind to these. An unsuffixed host
    # call does not prove a canonical width, so the wrapper selects the exact
    # live M/X body and dispatches an absent slot through authoritative LLE.
    # Aliases stay `void` for ABI compatibility with hand-written
    # callers (smw_rtl.c calls `I_RESET(&g_cpu)` etc.). They abort
    # loudly if a non-NORMAL RecompReturn propagates up to the v2
    # boundary — that would mean a SKIP_N idiom leaked past the v2
    # region into hand-written code, which is a design violation
    # worth crashing on.
    _synthetic_bank_name = re.compile(r'^bank_[0-9A-F]{2}_[0-9A-F]{4}$')
    alias_entries = {}
    for entry in entries:
        if entry.name and not _synthetic_bank_name.match(entry.name):
            spec = alias_entries.setdefault(entry.name, {
                "pc24": ((bank & 0xFF) << 16) | (entry.start & 0xFFFF),
                "modes": set(),
                "interrupt": False,
            })
            spec["modes"].add((entry.entry_m & 1, entry.entry_x & 1))
    # A host ABI alias must exist even when every exact variant tiers to LLE.
    # Otherwise an optional hand-written HLE caller cannot link against the
    # authoritative interpreter fallback. The manifest emitter supplies only
    # aliases for actual roots, so this does not manufacture dead entrypoints.
    for name, raw_spec in (host_alias_entries or {}).items():
        pc24, raw_modes, is_interrupt = raw_spec
        if ((pc24 >> 16) & 0xFF) != (bank & 0xFF):
            continue
        spec = alias_entries.setdefault(name, {
            "pc24": pc24 & 0xFFFFFF,
            "modes": set(),
            "interrupt": False,
        })
        spec["modes"].update(
            (m & 1, x & 1) for m, x in raw_modes)
        spec["interrupt"] = spec["interrupt"] or bool(is_interrupt)
    for name, spec in alias_entries.items():
        modes = spec["modes"]
        pc24 = spec["pc24"]
        tier_dispatch = "cpu_dispatch_pc"
        body = [
            f"void {name}(CpuState *cpu) {{",
            "  RecompReturn _r;",
        ]
        if spec["interrupt"]:
            body.extend([
                "  uint8 _interrupted_hrv = cpu->host_return_valid;",
                "  cpu->host_return_valid = 0;",
                "  cpu_interrupt_context_enter();",
            ])
        body.extend([
            "  switch (((cpu->m_flag & 1) << 1) | (cpu->x_flag & 1)) {",
        ])
        for m in (0, 1):
            for x in (0, 1):
                index = (m << 1) | x
                if (m, x) in modes:
                    body.append(
                        f"    case {index}: _r = {name}_M{m}X{x}(cpu); break;")
                else:
                    body.append(
                        f"    case {index}: _r = {tier_dispatch}(cpu, "
                        f"0x{pc24:06x}u, 0u); break; /* exact M{m}X{x} AOT dispatch */")
        body.extend([
            f"    default: _r = {tier_dispatch}(cpu, "
            f"0x{pc24:06x}u, 0u); break;",
            "  }",
        ])
        if spec["interrupt"]:
            body.extend([
                "  cpu_interrupt_context_leave();",
                "  cpu->host_return_valid = _interrupted_hrv;",
            ])
        body.extend([
            "  if (_r != RECOMP_RETURN_NORMAL) {",
            "    fprintf(stderr,",
            "      \"[recomp] non-local-return SKIP_%d leaked past void alias %s\\n\",",
            f"      (int)_r, \"{name}\");",
            "    abort();",
            "  }",
            "}",
        ])
        parts.append("\n".join(body))
    if alias_entries:
        parts.append("")

    parts = _unify_mx_variants(parts)
    _raw = "\n".join(parts)
    _mk = "/* Forward declarations for in-bank entries. */"
    if _mk in _raw:
        _h, _t = _raw.split(_mk, 1)
        return _strip_c_comments(_h) + _mk + "\n" + _strip_c_comments(_t)
    return _strip_c_comments(_raw)


def _default_file_header(bank: int) -> str:
    return f"""\
/* Auto-generated by snesrecomp v2 emit_bank. Do NOT hand-edit.
 *
 * Bank ${bank:02X}. Each function below mutates the shared CpuState
 * struct via cpu->A / cpu->X / etc. Memory access goes through the
 * cpu_read{{8,16}} / cpu_write{{8,16}} helpers in cpu_state.h.
 */

#include <stdio.h>
#include <stdlib.h>

#define SNESRECOMP_AOT_DMA_CYCLES 1
#include "cpu_state.h"
#include "cpu_trace.h"
#include "common_cpu_infra.h"
#if defined(__has_include) && __has_include("funcs.h")
#include "funcs.h"
#endif
"""
