"""Tests for automatic push-then-RTS / push-then-RTL table dispatch discovery."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "recompiler"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from recompiler.v2.decoder import decode_function


def _make_rom(bank0_writes: dict[int, bytes]) -> bytes:
    rom = bytearray(0x8000)
    for pc, data in bank0_writes.items():
        off = pc - 0x8000
        rom[off:off + len(data)] = data
    return bytes(rom)


def test_pha_rts_word_table_no_dec_preserves_mx():
    # LDA $8100,Y (m=0, x=0) ; PHA ; RTS  (table stores target-1)
    # Handlers at $8020 and $8030
    rom = _make_rom({
        0x8000: bytes([0xB9, 0x00, 0x81, 0x48, 0x60]),
        0x8020: bytes([0xEA, 0x60]),  # NOP ; RTS
        0x8030: bytes([0xEA, 0x60]),  # NOP ; RTS
        0x8100: bytes([0x1F, 0x80, 0x2F, 0x80, 0x00, 0x00]),
    })
    g = decode_function(rom, 0x00, 0x8000, entry_m=0, entry_x=0)
    pha = [di for di in g.insns.values() if di.insn.mnem == 'PHA'][0]
    assert pha.insn.dispatch_terminal is True
    assert pha.insn.dispatch_entries == [0x008020, 0x008030]
    assert pha.insn.dispatch_forced_m == 0
    assert pha.insn.dispatch_forced_x == 0
    assert any(k.pc == 0x008020 and k.m == 0 and k.x == 0 for k in g.insns)
    assert any(k.pc == 0x008030 and k.m == 0 and k.x == 0 for k in g.insns)


def test_pha_rts_word_table_with_dec_and_sep():
    # LDA $8100,X ; DEC A ; PHA ; SEP #$20 ; RTS  (m -> 1, x stays 0)
    rom = _make_rom({
        0x8000: bytes([0xBD, 0x00, 0x81, 0x3A, 0x48, 0xE2, 0x20, 0x60]),
        0x8020: bytes([0xEA, 0x60]),
        0x8030: bytes([0xEA, 0x60]),
        0x8100: bytes([0x20, 0x80, 0x30, 0x80, 0x00, 0x00]),
    })
    g = decode_function(rom, 0x00, 0x8000, entry_m=0, entry_x=0)
    pha = [di for di in g.insns.values() if di.insn.mnem == 'PHA'][0]
    assert pha.insn.dispatch_entries == [0x008020, 0x008030]
    assert pha.insn.dispatch_idx_reg == 'X'
    assert pha.insn.dispatch_forced_m == 1
    assert pha.insn.dispatch_forced_x == 0
    assert any(k.pc == 0x008020 and k.m == 1 and k.x == 0 for k in g.insns)


def test_phk_pha_rtl_word_table():
    # PHK ; LDA $8100,Y ; DEC A ; PHA ; RTL
    rom = _make_rom({
        0x8000: bytes([0x4B, 0xB9, 0x00, 0x81, 0x3A, 0x48, 0x6B]),
        0x8020: bytes([0xEA, 0x6B]),
        0x8030: bytes([0xEA, 0x6B]),
        0x8100: bytes([0x20, 0x80, 0x30, 0x80, 0x00, 0x00]),
    })
    g = decode_function(rom, 0x00, 0x8000, entry_m=0, entry_x=0)
    pha = [di for di in g.insns.values() if di.insn.mnem == 'PHA'][0]
    assert pha.insn.dispatch_kind == 'long'
    assert pha.insn.dispatch_entries == [0x008020, 0x008030]
    assert pha.insn.dispatch_forced_m == 0
    assert pha.insn.dispatch_forced_x == 0


def test_split_hilo_pha_rts():
    # 8-bit A: LDA $8100,X ; PHA ; LDA $8110,X ; PHA ; RTS
    rom = _make_rom({
        0x8000: bytes([0xBD, 0x00, 0x81, 0x48, 0xBD, 0x10, 0x81, 0x48, 0x60]),
        0x8020: bytes([0xEA, 0x60]),
        0x8030: bytes([0xEA, 0x60]),
        0x8100: bytes([0x80, 0x80, 0x00]),
        0x8110: bytes([0x1F, 0x2F, 0x00]),
    })
    g = decode_function(rom, 0x00, 0x8000, entry_m=1, entry_x=1)
    pha = [di for di in g.insns.values() if di.insn.mnem == 'PHA'][0]
    assert pha.insn.dispatch_entries == [0x008020, 0x008030]
    assert pha.insn.dispatch_forced_m == 1
    assert pha.insn.dispatch_forced_x == 1
