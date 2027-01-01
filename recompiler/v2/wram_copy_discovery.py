"""Generic static discovery of ROM-to-WRAM copied code regions.

Detects standard SNES ROM->WRAM code-copy idioms and keeps only regions that
are actually targeted by a JSL/JML (or JSR/JMP) in the ROM:
  1. MVN copy: LDX #src16 ; (LDY #dst16 | TXY) ; LDA #len-1 ; MVN $7E|$7F, src_bank
  2. CPU indexed copy loop: LDA #src_bank ; PHA ; PLB ; ... LDA #end ; [SEC ; SBC #src16] ;
     [AND #$FFFE] ; TAX ; LDA src16,X ; STA $7E|$7F:dst16,X ; DEX [DEX] ; BPL
  3. WRAM DMA helper / $2181-$2183 copy:
     LDA #dst16 ; STA dp ; LDY #dst_bank ; STY dp+2 ;
     LDA #src16 ; STA dp+3 ; LDY #src_bank ; STY dp+5 ;
     LDA #len16 ; JSL helper   (where helper writes $2181/$2183 and $43x0-$43x6)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class DiscoveredWramRegion:
    dst_bank: int
    dst_addr: int
    length: int
    rom_off: int
    kind: str

    @property
    def dst_pc24(self) -> int:
        return ((self.dst_bank & 0xFF) << 16) | (self.dst_addr & 0xFFFF)


def _rom_offset_for(rom_len: int, mapping: str, bank: int, addr16: int) -> Optional[int]:
    bank &= 0xFF
    addr16 &= 0xFFFF
    if bank in (0x7E, 0x7F):
        return None
    if mapping == "hirom":
        if (bank & 0x7F) >= 0x40:
            off = ((bank & 0x3F) << 16) | addr16
        elif addr16 >= 0x8000:
            off = ((bank & 0x3F) << 16) | addr16
        else:
            return None
    else:
        if (bank & 0x7F) >= 0x40 and addr16 < 0x8000:
            return None
        if addr16 < 0x8000:
            return None
        off = ((bank & 0x7F) * 0x8000) + (addr16 - 0x8000)
    if 0 <= off < rom_len:
        return off
    return None


def _collect_wram_long_targets(rom: bytes, mapping: str = "lorom") -> set[int]:
    """All $7E/$7F 24-bit targets of JSL ($22) or JML ($5C) instructions in ROM,
    plus native/emu interrupt vectors that point into low WRAM ($00:0000-$1FFF)."""
    targets: set[int] = set()
    n = len(rom)
    for i in range(n - 3):
        op = rom[i]
        if op == 0x22 or op == 0x5C:
            bk = rom[i + 3]
            if bk in (0x7E, 0x7F):
                addr = rom[i + 1] | (rom[i + 2] << 8)
                targets.add((bk << 16) | addr)
    vec_base = 0xFFE4 if mapping == "hirom" else 0x7FE4
    if vec_base + 28 <= n:
        for rel in (0x00, 0x02, 0x06, 0x0A, 0x16, 0x1A):
            v = rom[vec_base + rel] | (rom[vec_base + rel + 1] << 8)
            if 0x0040 <= v < 0x2000:
                targets.add(v)
    return targets


def _scan_mvn_copies(rom: bytes, mapping: str) -> List[DiscoveredWramRegion]:
    """Pattern 1: LDX #src16 ; (LDY #dst16 | TXY) ; LDA #len-1 ; MVN dst_bank, src_bank."""
    out: List[DiscoveredWramRegion] = []
    n = len(rom)
    for i in range(12, n - 2):
        if rom[i] != 0x54:
            continue
        dst_bank = rom[i + 1]
        src_bank = rom[i + 2]
        if dst_bank not in (0x7E, 0x7F) or src_bank in (0x7E, 0x7F):
            continue
        # Walk backwards up to 16 bytes for LDX #imm16 (A2), LDY #imm16 (A0) or TXY (9B), LDA #imm16 (A9)
        win_start = max(0, i - 18)
        src16 = dst16 = length = None
        seen_txy = False
        j = win_start
        while j < i:
            b = rom[j]
            if b == 0xA2 and j + 2 < i:
                src16 = rom[j + 1] | (rom[j + 2] << 8)
                j += 3
                continue
            if b == 0xA0 and j + 2 < i:
                dst16 = rom[j + 1] | (rom[j + 2] << 8)
                j += 3
                continue
            if b == 0xA9 and j + 2 < i:
                length = (rom[j + 1] | (rom[j + 2] << 8)) + 1
                j += 3
                continue
            if b == 0x9B:
                seen_txy = True
                j += 1
                continue
            j += 1
        if src16 is None:
            continue
        if dst16 is None and seen_txy:
            dst16 = src16
        if dst16 is None or length is None:
            continue
        if not (0x0010 <= length <= 0x8000):
            continue
        if dst16 + length > 0x10000:
            continue
        off = _rom_offset_for(n, mapping, src_bank, src16)
        if off is not None and off + length <= n:
            out.append(DiscoveredWramRegion(dst_bank, dst16, length, off, "mvn"))
    return out


def _scan_indexed_loop_copies(rom: bytes, mapping: str) -> List[DiscoveredWramRegion]:
    """Pattern 2: LDA #src_bank ; PHA ; PLB ; ... LDA #end ; [SEC ; SBC #src16] ;
    [AND #$FFFE] ; TAX ; LDA src16,X ; STA dst24,X ; DEX [DEX] ; BPL."""
    out: List[DiscoveredWramRegion] = []
    n = len(rom)
    # Search for BD lo hi 9F dlo dhi dbank CA (CA)? 10
    for i in range(16, n - 10):
        if rom[i] != 0xBD or rom[i + 3] != 0x9F:
            continue
        dst_bank = rom[i + 6]
        if dst_bank not in (0x7E, 0x7F):
            continue
        if rom[i + 7] != 0xCA:
            continue
        step = 2 if (rom[i + 8] == 0xCA and rom[i + 9] == 0x10) else (1 if rom[i + 8] == 0x10 else 0)
        if step == 0:
            continue
        src16 = rom[i + 1] | (rom[i + 2] << 8)
        dst16 = rom[i + 4] | (rom[i + 5] << 8)
        # Look back up to 24 bytes for: A9 <src_bank> 48 AB ... A9 <val16> [38 E9 <sub16>] [29 FE FF] AA
        win = rom[max(0, i - 28):i]
        # Must end with TAX (AA)
        if not win or win[-1] != 0xAA:
            continue
        src_bank = None
        for k in range(len(win) - 3):
            if win[k] == 0xA9 and win[k + 2] == 0x48 and win[k + 3] == 0xAB:
                src_bank = win[k + 1]
        if src_bank is None or src_bank in (0x7E, 0x7F):
            continue
        # Extract initial count from LDA #imm16 [SEC SBC #imm16] [AND #$FFFE] TAX
        end_pos = len(win) - 1
        masked_even = False
        if end_pos >= 3 and win[end_pos - 3:end_pos] == bytes([0x29, 0xFE, 0xFF]):
            end_pos -= 3
            masked_even = True
        sub_val = 0
        if end_pos >= 4 and win[end_pos - 4] == 0x38 and win[end_pos - 3] == 0xE9:
            sub_val = win[end_pos - 2] | (win[end_pos - 1] << 8)
            end_pos -= 4
        if end_pos < 3 or win[end_pos - 3] != 0xA9:
            continue
        init_val = win[end_pos - 2] | (win[end_pos - 1] << 8)
        raw_diff = (init_val - sub_val) & 0xFFFF
        if masked_even: raw_diff &= 0xFFFE
        count = raw_diff + step
        if not (0x0010 <= count <= 0x8000) or dst16 + count > 0x10000:
            continue
        off = _rom_offset_for(n, mapping, src_bank, src16)
        if off is not None and off + count <= n:
            out.append(DiscoveredWramRegion(dst_bank, dst16, count, off, "loop"))
    # Also scan LDA long,X (BF lo hi sbank) ; STA dst24,X (9F dlo dhi dbank) ; DEX [DEX] ; BPL
    for i in range(6, n - 11):
        if rom[i] != 0xBF or rom[i + 4] != 0x9F:
            continue
        src_bank = rom[i + 3]
        dst_bank = rom[i + 7]
        if src_bank in (0x7E, 0x7F):
            continue
        dst16_chk = rom[i + 5] | (rom[i + 6] << 8)
        if not (dst_bank in (0x7E, 0x7F) or (dst_bank == 0x00 and dst16_chk < 0x2000)):
            continue
        if rom[i + 8] != 0xCA:
            continue
        step = 2 if (rom[i + 9] == 0xCA and rom[i + 10] == 0x10) else (1 if rom[i + 9] == 0x10 else 0)
        if step == 0:
            continue
        src16 = rom[i + 1] | (rom[i + 2] << 8)
        dst16 = rom[i + 5] | (rom[i + 6] << 8)
        init_val = None
        if i >= 3 and rom[i - 3] == 0xA2:
            init_val = rom[i - 2] | (rom[i - 1] << 8)
        elif i >= 4 and rom[i - 1] == 0xAA and rom[i - 4] == 0xA9:
            init_val = rom[i - 3] | (rom[i - 2] << 8)
        if init_val is None:
            continue
        count = init_val + step
        if not (0x0010 <= count <= 0x8000) or dst16 + count > 0x10000:
            continue
        off = _rom_offset_for(n, mapping, src_bank, src16)
        if off is not None and off + count <= n:
            out.append(DiscoveredWramRegion(dst_bank, dst16, count, off, "loop"))
    return out


def _scan_dma_helper_copies(rom: bytes, mapping: str) -> List[DiscoveredWramRegion]:
    """Pattern 3: DP-parameterized WRAM DMA helper call:
    A9 <dst16> 85 dp  A0 <dst_bank> 84 dp+2
    A9 <src16> 85 dp+3 A0 <src_bank> 84 dp+5
    A9 <len16> 22 <helper24>
    where helper writes to $2181 (WMADDL) and $43x0/$43x2/$43x5."""
    out: List[DiscoveredWramRegion] = []
    n = len(rom)
    # 25-byte exact sequence:
    # 0: A9 dlo dhi  3: 85 dp  5: A0 db  7: 84 dp+2
    # 9: A9 slo shi 12: 85 dp+3 14: A0 sb 16: 84 dp+5
    # 18: A9 llo lhi 21: 22 hlo hhi hbk
    for i in range(n - 25):
        if (rom[i] != 0xA9 or rom[i + 3] != 0x85 or rom[i + 5] != 0xA0 or rom[i + 7] != 0x84
                or rom[i + 9] != 0xA9 or rom[i + 12] != 0x85 or rom[i + 14] != 0xA0
                or rom[i + 16] != 0x84 or rom[i + 18] != 0xA9 or rom[i + 21] != 0x22):
            continue
        dp = rom[i + 4]
        if rom[i + 8] != ((dp + 2) & 0xFF) or rom[i + 13] != ((dp + 3) & 0xFF) or rom[i + 17] != ((dp + 5) & 0xFF):
            continue
        dst_bank = rom[i + 6]
        src_bank = rom[i + 15]
        if dst_bank not in (0x7E, 0x7F) or src_bank in (0x7E, 0x7F):
            continue
        dst16 = rom[i + 1] | (rom[i + 2] << 8)
        src16 = rom[i + 10] | (rom[i + 11] << 8)
        length = rom[i + 19] | (rom[i + 20] << 8)
        if not (0x0010 <= length <= 0x8000) or dst16 + length > 0x10000:
            continue
        # Verify the helper actually writes WMADDL ($2181) within its first 48 bytes
        h_addr = rom[i + 22] | (rom[i + 23] << 8)
        h_bank = rom[i + 24]
        h_off = _rom_offset_for(n, mapping, h_bank, h_addr)
        if h_off is None or bytes([0x81, 0x21]) not in rom[h_off:h_off + 48]:
            continue
        off = _rom_offset_for(n, mapping, src_bank, src16)
        if off is not None and off + length <= n:
            out.append(DiscoveredWramRegion(dst_bank, dst16, length, off, "dma_helper"))
    return out


def discover_rom_to_wram_copies(rom: bytes, mapping: str = "lorom") -> List[DiscoveredWramRegion]:
    """Return deduplicated ROM->WRAM copied code regions actually targeted by JSL/JML."""
    targets = _collect_wram_long_targets(rom, mapping)
    if not targets:
        return []
    candidates = (
        _scan_mvn_copies(rom, mapping)
        + _scan_indexed_loop_copies(rom, mapping)
        + _scan_dma_helper_copies(rom, mapping)
    )
    # Keep only regions that contain at least one JSL/JML target; prefer first-seen per dst_pc24.
    kept_spans: List[Tuple[int, int]] = []
    kept: List[DiscoveredWramRegion] = []
    for reg in candidates:
        lo = reg.dst_pc24
        hi = lo + reg.length
        if not any(lo <= t < hi for t in targets):
            continue
        if any(not (hi <= klo or lo >= khi) for klo, khi in kept_spans):
            continue
        kept_spans.append((lo, hi))
        kept.append(reg)
    return kept
