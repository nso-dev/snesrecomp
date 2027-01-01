"""Stable translation-unit sharding for generated bank sources."""

from __future__ import annotations

import pathlib
import re
from collections.abc import Mapping

from .atomic_output import write_if_changed


_TOP_LEVEL_CPU_FN_RE = re.compile(
    r"^(?:static\s+)?(?:RecompReturn|void)\s+([A-Za-z_]\w*)\s*"
    r"\(CpuState\s*\*cpu(?:,\s*uint32\s+_entry)?\)\s*\{(?!\s*return\s+_grp_)", re.MULTILINE)
_VARIANT_CALL_NAME_RE = re.compile(
    r"\b([A-Za-z_]\w*_M[01]X[01])\s*\(\s*cpu\s*\)")
_VARIANT_SUFFIX_RE = re.compile(r"_M[01]X[01]$")
_SYNTHETIC_BANK_FN_RE = re.compile(
    r"^(?:bank|_grp)_([0-9A-Fa-f]{2})_([0-9A-Fa-f]{4})$")
_FORWARD_DECL_MARKER = "/* Forward declarations for in-bank entries. */"


def _with_referenced_variant_declarations(source: str) -> str:
    """Give a monolithic bank file prototypes for every generated callee.

    ``emit_bank`` knows only about entries owned by the current bank, while
    indirect dispatch tables and cross-bank tail transfers can call generated
    variants owned by another bank.  A block-local ``extern`` at one tail-call
    site does not declare that target for later dispatch calls in the same
    translation unit.  Shards already rebuild their declaration list from all
    call references; apply the same rule to monolithic banks.
    """
    marker = source.find(_FORWARD_DECL_MARKER)
    if marker < 0:
        raise ValueError("emitted source lacks forward declarations")
    first_fn = _TOP_LEVEL_CPU_FN_RE.search(source)
    if first_fn is None:
        return source
    return source[:marker] + '#include "generated_decls.h"\n\n' + source[first_fn.start():]


def split_bank_translation_units(
        source: str, bank: int, symbol_pcs: Mapping[str, int], *,
        threshold_bytes: int, pc_span: int) -> dict[str, str]:
    """Split a large bank source into stable entry-address shards.

    Sharding happens after semantic emission, so analysis still sees the bank
    as one unit. Functions are assigned by ROM PC rather than source size;
    editing one body therefore cannot move unrelated functions between object
    files. Each shard carries only the generated variants its bodies call.
    """
    bank &= 0xFF
    monolithic_name = f"bank{bank:02x}_v2.c"
    if (pc_span <= 0 or threshold_bytes < 0
            or len(source.encode("utf-8")) < min(threshold_bytes, 700_000)):
        return {
            monolithic_name: _with_referenced_variant_declarations(source)
        }

    matches = list(_TOP_LEVEL_CPU_FN_RE.finditer(source))
    if not matches:
        return {monolithic_name: source}

    preamble = source[:matches[0].start()]
    marker = preamble.find(_FORWARD_DECL_MARKER)
    if marker < 0:
        raise ValueError(
            f"bank ${bank:02X}: emitted source lacks forward declarations")
    include_preamble = preamble[:marker].rstrip() + "\n\n"

    entries: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() \
            if index + 1 < len(matches) else len(source)
        body = source[match.start():end].strip() + "\n"
        symbol = match.group(1)
        base = _VARIANT_SUFFIX_RE.sub("", symbol)
        pc = symbol_pcs.get(base)
        if pc is None:
            synthetic = _SYNTHETIC_BANK_FN_RE.match(base)
            if synthetic and int(synthetic.group(1), 16) == bank:
                pc = int(synthetic.group(2), 16)
        if pc is None:
            raise ValueError(
                f"bank ${bank:02X}: cannot assign generated function "
                f"{symbol!r} to a stable PC shard")
        entries.append((int(pc) & 0xFFFF, body))

    # HiROM banks map $0000-$FFFF while LoROM banks map $8000-$FFFF. Keep LoROM
    # shard indices anchored at $8000, and anchor banks with low-half entries
    # at $0000 so $0000-$7FFF functions shard evenly instead of collapsing into
    # part 0.
    # Size-balanced sharding (~700 KB per TU) so no single straggler TU
    # stalls all other cores during parallel clang compilation.
    _MAX_SHARD = 700_000
    chunks: list[tuple[int, int, list[str]]] = []
    cur_bodies: list[str] = []
    cur_bytes = 0
    cur_lo = 0xFFFF
    cur_hi = 0
    for pc16, body in sorted(entries, key=lambda x: x[0]):
        blen = len(body)
        if cur_bodies and cur_bytes + blen > _MAX_SHARD:
            chunks.append((cur_lo, cur_hi, cur_bodies))
            cur_bodies = []
            cur_bytes = 0
            cur_lo = 0xFFFF
            cur_hi = 0
        cur_bodies.append(body)
        cur_bytes += blen
        if pc16 < cur_lo: cur_lo = pc16
        if pc16 > cur_hi: cur_hi = pc16
    if cur_bodies:
        chunks.append((cur_lo, cur_hi, cur_bodies))

    outputs: dict[str, str] = {}
    for part, (lo, hi, bodies) in enumerate(chunks):
        joined = "\n".join(bodies)
        part_header = (
            f"/* Split translation unit: bank ${bank:02X}, part {part:02X}; "
            f"entry PCs ${lo:04X}-${hi:04X}. */\n")
        outputs[f"bank{bank:02x}_part{part:02x}_v2.c"] = (
            include_preamble + '#include "generated_decls.h"\n\n'
            + part_header + "\n" + joined.rstrip() + "\n")
    return outputs


def write_bank_translation_units(
        out_dir: pathlib.Path, bank: int, symbol_pcs: Mapping[str, int],
        source: str, *, threshold_bytes: int,
        pc_span: int) -> tuple[tuple[str, ...], int]:
    """Write one bank's desired shape and remove stale monoliths/shards."""
    outputs = split_bank_translation_units(
        source, bank, symbol_pcs, threshold_bytes=threshold_bytes,
        pc_span=pc_span)
    wanted = set(outputs)
    changed = 0
    for filename, content in outputs.items():
        changed += int(write_if_changed(out_dir / filename, content))
    for old in out_dir.glob(f"bank{bank & 0xFF:02x}*_v2.c"):
        if old.name not in wanted:
            old.unlink()
            changed += 1
    return tuple(sorted(wanted)), changed
