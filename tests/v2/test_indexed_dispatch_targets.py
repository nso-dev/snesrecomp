"""Finite indexed target declarations preserve original table selectors."""
import pathlib
import tempfile
from _helpers import make_lorom_bank0
from v2.cfg_loader import load_bank_cfg
from v2.decoder import decode_function, analyze_function_exit_mx_modes
from v2.emit_function import emit_function


def parse(line):
    with tempfile.TemporaryDirectory() as directory:
        path = pathlib.Path(directory) / 'bank00.cfg'
        path.write_text('bank = 00\n' + line + '\n', encoding='ascii')
        return load_bank_cfg(str(path)).indirect_dispatch[0]


def test_explicit_indexed_targets_preserve_null_slot_and_selector():
    site = parse('indirect_dispatch 8005 3 idx:Y targets:009000,000000,009100')
    assert site['idx_reg'] == 'Y'
    assert site['targets'] == [0x9000, 0, 0x9100]
    assert not site['table_bases']
    assert not site.get('pointer_match')


def test_handler_minus_one_pha_keeps_real_handlers_and_inherited_frame():
    rom = make_lorom_bank0({
        0x8000: bytes([0xC2, 0x30, 0xB9, 0x00, 0x81, 0x48, 0xE2, 0x30, 0x60]),
        0x8100: bytes([0xFF, 0x8F, 0xFF, 0x90]),
        0x9000: bytes([0x60]), 0x9100: bytes([0x60]),
    })
    site = parse('indirect_dispatch 8005 2 idx:Y targets:009000,009100')
    dispatch = {0x8005: site}
    graph = decode_function(rom, 0, 0x8000, 1, 1, indirect_dispatch=dispatch)
    assert analyze_function_exit_mx_modes(graph) == {(1, 1)}
    src = emit_function(rom=rom, bank=0, start=0x8000, entry_m=1, entry_x=1,
                        func_name='IndexedPhaTail', indirect_dispatch=dispatch)
    assert '(cpu->Y & 0xFFFF) / 2' in src
    assert 'RTS-stack dispatch terminator' in src
    assert '0x9000u' in src and '0x9100u' in src
    assert '0x8FFFu' not in src and '0x90FFu' not in src


def test_invalid_or_ambiguous_indexed_target_authority_is_rejected():
    for line in (
        'indirect_dispatch 8005 2 idx:Y targets:009000',
        'indirect_dispatch 8005 2 idx:Y targets:',
        'indirect_dispatch 8005 1 idx:Y tables:8100 targets:009000',
    ):
        try:
            parse(line)
        except ValueError:
            continue
        raise AssertionError(line)


def test_existing_rom_table_declaration_remains_unchanged():
    site = parse('indirect_dispatch 8005 2 idx:Y tables:8100')
    assert site['table_bases'] == (0x8100,)
    assert 'targets' not in site

def _auto_indexed_jmp_rom():
    return make_lorom_bank0({
        0x8000: bytes([0x7C, 0x00, 0x81]),  # JMP ($8100,X)
        0x8100: bytes([0x00, 0x90, 0x00, 0x91]),
        0x9000: bytes([0x60]),
        0x9100: bytes([0x60]),
    })


def test_auto_recovered_indexed_jmp_demands_handlers_without_inlining():
    rom = _auto_indexed_jmp_rom()
    graph = decode_function(rom, 0, 0x8000, 1, 1)

    jump_key, = graph.insns
    jump = graph.insns[jump_key]
    assert jump_key.pc == 0x008000
    assert jump.insn.dispatch_entries == [0x009000, 0x009100]
    assert not jump.insn.dispatch_local_goto
    assert not jump.insn.dispatch_call
    assert jump.successors == []
    assert not any((k.pc & 0xFFFF) in (0x9000, 0x9100)
                   for k in graph.insns)
    assert not graph.unresolved_indirects

    src = emit_function(
        rom=rom, bank=0, start=0x8000, entry_m=1, entry_x=1,
        func_name='AutoIndexedDispatch')
    assert 'bank_00_9000_M1X1(cpu)' in src
    assert 'bank_00_9100_M1X1(cpu)' in src
    assert 'interp_tier_dispatch_tail' in src


def test_explicit_indexed_jmp_keeps_cfg_targets_as_local_edges():
    rom = _auto_indexed_jmp_rom()
    dispatch = {
        0x008000: {
            'count': 2,
            'idx_reg': 'X',
            'targets': (0x9000, 0x9100),
        },
    }
    graph = decode_function(
        rom, 0, 0x8000, 1, 1, indirect_dispatch=dispatch)

    jump_key, = (k for k, d in graph.insns.items()
                 if (d.insn.addr & 0xFFFF) == 0x8000)
    jump = graph.insns[jump_key]
    assert jump.insn.dispatch_entries == [0x009000, 0x009100]
    assert [k.pc & 0xFFFF for k in jump.successors] == [0x9000, 0x9100]
    assert any((k.pc & 0xFFFF) == 0x9000 for k in graph.insns)
    assert any((k.pc & 0xFFFF) == 0x9100 for k in graph.insns)


def test_auto_recovered_pea_ptrcall_keeps_continuation_without_handlers():
    rom = make_lorom_bank0({
        0x8000: bytes([
            0xF4, 0x09, 0x80,  # PEA $8009
            0x7C, 0x00, 0x81,  # JMP ($8100,X)
        ]),
        0x8008: bytes([
            0xE6, 0x20,        # INC $20
            0x60,              # RTS: continuation pushed by PEA
        ]),
        0x8100: bytes([0x00, 0x90]),
        0x9000: bytes([0x60]),
    })
    graph = decode_function(rom, 0, 0x8000, 1, 1)

    jump = next(d for d in graph.insns.values()
                if (d.insn.addr & 0xFFFF) == 0x8003)
    assert jump.insn.dispatch_entries == [0x009000]
    assert jump.insn.dispatch_call
    assert jump.insn.dispatch_return_pc == 0x800A
    assert [k.pc & 0xFFFF for k in jump.successors] == [0x800A]
    assert any((k.pc & 0xFFFF) == 0x800A for k in graph.insns)
    assert not any((k.pc & 0xFFFF) == 0x9000 for k in graph.insns)
