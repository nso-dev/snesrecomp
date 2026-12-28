//! Native implementation of the LLE-first whole-program analysis pass.
//!
//! This intentionally emits the Python `ProgramManifest` wire format so the
//! two engines can be compared fact-for-fact while the native backend is
//! brought forward.  It does not emit or publish generated C.

#![allow(clippy::type_complexity)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Map, Value};

use snesrecomp_analyzer::cfg::{load_bank_cfg, BankCfg, BankEntry};
use snesrecomp_analyzer::decoder::{
    analyze_function_exit_mx, analyze_function_exit_mx_modes_with_sets,
    classify_dispatch_helper_with_barrier, decode_function, detect_inline_arg_bytes_with_barrier,
    function_exit_mx_equation, function_return_stack_delta_states, DecodeCache, DecodeEnv,
    FunctionDecodeGraph, IndirectDispatchSite,
};
use snesrecomp_analyzer::insn::Mode;
use snesrecomp_analyzer::source_reads;
#[path = "analyze/source_certificate.rs"]
mod source_certificate;
use snesrecomp_analyzer::rom::{
    addr_to_rom_offset, detect_rom_mapping, execution_mirror_bank as mirror_bank, is_rom_address,
    load_rom, vector_table_offset, RelocRegion, RomMapping,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct VariantKey {
    pc24: u32,
    m: u8,
    x: u8,
}

impl VariantKey {
    fn new(pc24: u32, m: u8, x: u8) -> Self {
        Self {
            pc24: pc24 & 0xFFFFFF,
            m: m & 1,
            x: x & 1,
        }
    }

    fn manifest_key(self) -> String {
        format!("{:06X}:M{}X{}", self.pc24, self.m, self.x)
    }

    fn json(self) -> Value {
        json!({"pc24": self.pc24, "m": self.m, "x": self.x})
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DemandEdge {
    site_pc24: u32,
    kind: &'static str,
    resolution: &'static str,
    target: Option<VariantKey>,
    detail: String,
}

impl DemandEdge {
    fn json(&self) -> Value {
        json!({
            "site_pc24": self.site_pc24,
            "kind": self.kind,
            "resolution": self.resolution,
            "target": self.target.map(VariantKey::json).unwrap_or(Value::Null),
            "detail": self.detail,
        })
    }
}

#[derive(Debug, Clone)]
struct NodeSummary {
    key: VariantKey,
    disposition: &'static str,
    instruction_count: usize,
    min_pc24: u32,
    max_pc24: u32,
    demands: Vec<DemandEdge>,
    reasons: Vec<String>,
}

impl NodeSummary {
    fn json(&self) -> Value {
        json!({
            "key": self.key.json(),
            "disposition": self.disposition,
            "instruction_count": self.instruction_count,
            "min_pc24": self.min_pc24,
            "max_pc24": self.max_pc24,
            "demands": self.demands.iter().map(DemandEdge::json).collect::<Vec<_>>(),
            // Digests are deliberately backend-local cache keys.  The
            // compatibility checker excludes them from semantic comparison.
            "reasons": self.reasons,
            "digest": "native",
        })
    }
}

#[derive(Default)]
struct Inputs {
    rom_image_size: usize,
    cfgs: Vec<BankCfg>,
    roots: BTreeSet<VariantKey>,
    entries: HashMap<u32, BankEntry>,
    sibling_entries: HashMap<u32, BTreeSet<u32>>,
    /// Per bank (and its execution mirror): 16-bit PCs whose bodies are
    /// replaced by `hle_func` / `hle_spc_upload` host implementations.
    hle_entries: HashMap<u32, BTreeSet<u32>>,
    cfg_index: HashMap<u32, usize>,
    authority_bytes: HashMap<u32, Vec<u8>>,
    authority_data: HashMap<u32, Vec<bool>>,
    data_regions: Vec<(u32, u32, u32)>,
    exclude_ranges: HashMap<u32, Vec<(u32, u32)>>,
    force_lle: BTreeSet<u32>,
    indirect_dispatch: HashMap<u32, IndirectDispatchSite>,
    hle_dispatch: HashMap<u32, String>,
    inline_skip: HashMap<u32, i32>,
    stack_args: HashMap<u32, u8>,
    terminal_jsr_sites: BTreeSet<u32>,
    live_operand_sites: BTreeSet<u32>,
    /// cfg `mod_hook` sites / `mod_hook_target` PCs (24-bit, mirrors
    /// included): value barriers (docs/MOD_HOOK.md "Analysis").
    mod_hook_sites: BTreeSet<u32>,
    mod_hook_target_sites: BTreeSet<u32>,
    /// Union of the two, for the callee idiom scanners.
    mod_hook_barrier: BTreeSet<u32>,
    brk_rti_sites: BTreeSet<u32>,
    declared_exit_modes: HashMap<(u32, u8, u8), (u8, u8)>,
    declared_exit_sets: HashMap<(u32, u8, u8), Vec<(u8, u8)>>,
    /// Synthetic reloc regions redirecting WRAM ram_routine entries to blob
    /// bytes appended to the ROM image (plus any cfg `reloc` directives).
    reloc_regions: Vec<RelocRegion>,
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn arg_values(args: &[String], flag: &str) -> Vec<String> {
    args.windows(2)
        .filter(|w| w[0] == flag)
        .map(|w| w[1].clone())
        .collect()
}

fn arg_file_values(args: &[String], flag: &str) -> Vec<String> {
    let mut values = Vec::new();
    for path in arg_values(args, flag) {
        let text =
            fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {flag} {path:?}: {err}"));
        values.extend(
            text.lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(str::to_string),
        );
    }
    values
}

fn has_arg(args: &[String], flag: &str) -> bool {
    args.iter().any(|arg| arg == flag)
}

fn filename_bank(path: &Path) -> Option<u32> {
    let name = path.file_name()?.to_str()?;
    let body = name.strip_prefix("bank")?.strip_suffix(".cfg")?;
    u32::from_str_radix(body, 16).ok()
}

fn mirror_pc24(mapping: RomMapping, pc24: u32) -> Option<u32> {
    mirror_bank(mapping, (pc24 >> 16) & 0xFF).map(|bank| (bank << 16) | (pc24 & 0xFFFF))
}

fn rom_u16(rom: &[u8], offset: usize) -> Option<u32> {
    Some(
        *source_reads::get_byte(rom, offset)? as u32
            | ((*source_reads::get_byte(rom, offset + 1)? as u32) << 8),
    )
}

fn rom_byte(rom: &[u8], mapping: RomMapping, bank: u32, addr: u32) -> Option<u8> {
    if !is_rom_address(mapping, bank, addr) {
        return None;
    }
    source_reads::get_byte(rom, addr_to_rom_offset(mapping, bank, addr, &[])).copied()
}

/// `brk_rti` is sound only where the byte is a BRK and the native BRK vector
/// ($00:FFE6) is a bare RTI. Peer of recompiler/v2/brk_rti.py: same rule,
/// same wording, checked for every declared site whether decoded or not.
fn check_brk_rti_site(rom: &[u8], mapping: RomMapping, site: u32) -> Result<(), String> {
    let site = site & 0xFFFFFF;
    if rom_byte(rom, mapping, site >> 16, site & 0xFFFF) != Some(0x00) {
        return Err(format!("brk_rti at ${site:06X}: not a BRK in ROM"));
    }
    let vector = rom_u16(rom, vector_table_offset(rom) + 6).unwrap_or(0);
    if rom_byte(rom, mapping, 0, vector) != Some(0x40) {
        return Err(format!(
            "brk_rti at ${site:06X}: the native BRK vector ${vector:04X} is not a bare RTI"
        ));
    }
    Ok(())
}

fn is_real_sw_vector(rom: &[u8], mapping: RomMapping, pc: u32) -> bool {
    if pc < 0x8000 || pc == 0xFFFF {
        return false;
    }
    match rom_byte(rom, mapping, 0, pc) {
        Some(b) => !matches!(b, 0x00 | 0xFF | 0xDB),
        None => false,
    }
}

fn rom_has_real_brk_handler(rom: &[u8], mapping: RomMapping) -> bool {
    let vbase = vector_table_offset(rom);
    let Some(vec) = rom_u16(rom, vbase + 6) else { return false };
    if !is_real_sw_vector(rom, mapping, vec) {
        return false;
    }
    match rom_byte(rom, mapping, 0, vec) {
        Some(0x40) => false, // bare RTI is handled by brk_rti
        Some(0x80) if rom_byte(rom, mapping, 0, vec.wrapping_add(1) & 0xFFFF) == Some(0xFE) => false,
        Some(_) => true,
        None => false,
    }
}

fn expand_auto_vectors(cfgs: &mut [BankCfg], rom: &[u8]) {
    let Some(cfg) = cfgs
        .iter_mut()
        .find(|cfg| cfg.bank == 0 && cfg.auto_vectors)
    else {
        return;
    };
    let mut existing: HashSet<u32> = cfg
        .entries
        .iter()
        .map(|entry| entry.start & 0xFFFF)
        .collect();
    let mapping = detect_rom_mapping(rom);
    let vector_base = vector_table_offset(rom);
    let vectors = [
        ("I_RESET", rom_u16(rom, vector_base + 0x1C), false),
        ("I_NMI", rom_u16(rom, vector_base + 0x0A), false),
        ("I_IRQ", rom_u16(rom, vector_base + 0x0E), false),
        ("I_COP", rom_u16(rom, vector_base + 0x04), true),
        ("I_BRK", rom_u16(rom, vector_base + 0x06), true),
    ];
    for (name, pc, is_sw) in vectors {
        let Some(pc) = pc else { continue };
        if pc == 0 || pc == 0xFFFF || existing.contains(&pc) {
            continue;
        }
        if is_sw && !is_real_sw_vector(rom, mapping, pc) {
            continue;
        }
        cfg.entries.push(BankEntry::new(Some(name.to_string()), pc));
        existing.insert(pc);
    }
}

/// Interrupt vectors that point into low WRAM ($0000-$1FFF of a system bank)
/// land on RAM trampolines the game writes at boot, typically
/// `JML target` (Yu Yu Hakusho Final: native NMI $0560, IRQ $0564).
/// Find the ROM code that installs those trampolines and return the 24-bit
/// ROM targets so the handlers become analysis roots.
fn ram_vector_trampoline_targets(rom: &[u8], mapping: RomMapping) -> BTreeSet<u32> {
    let mut found = BTreeSet::new();
    let vector_base = vector_table_offset(rom);
    let mut slots: Vec<u32> = Vec::new();
    // native COP/BRK/NMI/IRQ, emulation COP/NMI/IRQ
    for off in [0x04usize, 0x06, 0x0A, 0x0E, 0x14, 0x1A, 0x1E] {
        if let Some(v) = rom_u16(rom, vector_base + off) {
            if v != 0 && v != 0xFFFF && v < 0x2000 && !slots.contains(&v) {
                slots.push(v);
            }
        }
    }
    if slots.is_empty() {
        return found;
    }
    let n = rom.len();
    let byte = |i: usize| -> Option<u32> { if i < n { Some(rom[i] as u32) } else { None } };
    let word = |i: usize| -> Option<u32> { Some(byte(i)? | (byte(i + 1)? << 8)) };
    for i in 0..n.saturating_sub(5) {
        // LDA #imm (8- or 16-bit immediate holding the JML/JMP opcode)
        if rom[i] != 0xA9 {
            continue;
        }
        for imm_len in [1usize, 2] {
            let opcode = match byte(i + 1) {
                Some(v) => v,
                None => continue,
            };
            if opcode != 0x5C && opcode != 0x4C {
                continue;
            }
            let mut j = i + 1 + imm_len;
            // STA abs / STA long to the vector slot
            let slot = match byte(j) {
                Some(0x8D) => word(j + 1),
                Some(0x8F) => word(j + 1),
                _ => None,
            };
            let slot = match slot {
                Some(s) if slots.contains(&s) => s,
                _ => continue,
            };
            j += if rom[j] == 0x8F { 4 } else { 3 };
            // Straight-line scan: track immediates loaded into A/X/Y and
            // record stores into slot+1 (address) and slot+2/+3 (bank).
            // Immediate lengths depend on M (A) and X (X/Y). Recover the
            // widths from the nearest SEP/REP in the preceding bytes.
            let mut m8: Option<bool> = None;
            let mut x8: Option<bool> = None;
            {
                let lo = i.saturating_sub(24);
                let mut k = lo;
                while k + 1 < i {
                    if rom[k] == 0xE2 || rom[k] == 0xC2 {
                        let set = rom[k] == 0xE2;
                        if rom[k + 1] & 0x20 != 0 { m8 = Some(set); }
                        if rom[k + 1] & 0x10 != 0 { x8 = Some(set); }
                        k += 2;
                    } else {
                        k += 1;
                    }
                }
            }
            let mut imm_a: Option<u32> = None;
            let mut imm_x: Option<u32> = None;
            let mut imm_y: Option<u32> = None;
            let mut addr16: Option<u32> = None;
            let mut bank: Option<u32> = None;
            for _ in 0..12 {
                let op = match byte(j) {
                    Some(v) => v,
                    None => break,
                };
                match op {
                    0xA9 => {
                        imm_a = if m8 == Some(false) { word(j + 1) } else { byte(j + 1) };
                        j += if m8 == Some(false) { 3 } else { 2 };
                    }
                    0xA2 => {
                        imm_x = if x8 == Some(true) { byte(j + 1) } else { word(j + 1) };
                        j += if x8 == Some(true) { 2 } else { 3 };
                    }
                    0xA0 => {
                        imm_y = if x8 == Some(true) { byte(j + 1) } else { word(j + 1) };
                        j += if x8 == Some(true) { 2 } else { 3 };
                    }
                    0xE2 | 0xC2 if true => {
                        let set = op == 0xE2;
                        if byte(j + 1).unwrap_or(0) & 0x20 != 0 { m8 = Some(set); }
                        if byte(j + 1).unwrap_or(0) & 0x10 != 0 { x8 = Some(set); }
                        j += 2;
                    }
                    0x8D | 0x8F | 0x8E | 0x8C => {
                        let len = if op == 0x8F { 4 } else { 3 };
                        let dst = word(j + 1).unwrap_or(0xFFFF);
                        let src = match op {
                            0x8E => imm_x,
                            0x8C => imm_y,
                            _ => imm_a,
                        };
                        if let Some(v) = src {
                            if dst == slot + 1 {
                                addr16 = Some(v & 0xFFFF);
                                if op != 0x8E && op != 0x8C && v > 0xFFFF {
                                    bank = Some(v >> 16);
                                }
                            } else if dst == slot + 2 && opcode == 0x4C {
                                // JMP abs trampoline has no bank byte
                            } else if dst == slot + 3 && opcode == 0x5C {
                                bank = Some(v & 0xFF);
                            } else if dst == slot + 2 && opcode == 0x5C && (op == 0x8E || op == 0x8C || v > 0xFF) {
                                bank = Some((v >> 8) & 0xFF);
                            }
                        }
                        j += len;
                    }
                    0x08 | 0x28 | 0x48 | 0x68 | 0xDA | 0xFA | 0x5A | 0x7A | 0x8B | 0xAB | 0x0B | 0x2B
                    | 0xEA | 0x1B | 0x3B | 0xFB => j += 1, // PHP/PLP/push/pull/PHB/PLB/PHD/PLD/NOP/TCS/TSC/XCE
                    _ => break,
                }
                if addr16.is_some() && (bank.is_some() || opcode == 0x4C) {
                    break;
                }
            }
            if let Some(a) = addr16 {
                let target = if opcode == 0x5C {
                    match bank {
                        Some(b) => (b << 16) | a,
                        None => continue,
                    }
                } else {
                    // JMP abs keeps the executing bank; the trampoline runs in
                    // bank $00, whose upper half mirrors the ROM.
                    a
                };
                if is_rom_address(mapping, target >> 16, target & 0xFFFF) {
                    found.insert(target);
                }
            }
        }
    }
    found
}

fn architectural_roots(rom: &[u8]) -> BTreeSet<VariantKey> {
    let mut roots = BTreeSet::new();
    let vector_base = vector_table_offset(rom);
    if let Some(pc) = rom_u16(rom, vector_base + 0x1C) {
        if pc != 0 && pc != 0xFFFF {
            roots.insert(VariantKey::new(pc, 1, 1));
        }
    }
    let mapping = detect_rom_mapping(rom);
    for (offset, is_sw) in [
        (vector_base + 0x0A, false),
        (vector_base + 0x0E, false),
        (vector_base + 0x04, true),
        (vector_base + 0x06, true),
    ] {
        if let Some(pc) = rom_u16(rom, offset) {
            if pc != 0 && pc != 0xFFFF && (!is_sw || is_real_sw_vector(rom, mapping, pc)) {
                for m in 0..=1 {
                    for x in 0..=1 {
                        roots.insert(VariantKey::new(pc, m, x));
                    }
                }
            }
        }
    }
    for target in ram_vector_trampoline_targets(rom, mapping) {
        for m in 0..=1 {
            for x in 0..=1 {
                roots.insert(VariantKey::new(target, m, x));
            }
        }
    }
    roots
}

fn load_inputs(cfg_dir: &Path, rom: &mut Vec<u8>, all_cfg_roots: bool) -> Result<Inputs, String> {
    let rom_image_size = rom.len();
    let mapping = detect_rom_mapping(rom);
    let mut paths: Vec<PathBuf> = fs::read_dir(cfg_dir)
        .map_err(|e| format!("{}: {e}", cfg_dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| filename_bank(path).is_some())
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(format!("no bank*.cfg under {}", cfg_dir.display()));
    }

    let mut cfgs = Vec::new();
    for path in paths {
        let bank = filename_bank(&path).unwrap();
        let mut cfg = load_bank_cfg(&path)?;
        cfg.bank = bank as i32;
        cfgs.push(cfg);
    }
    if matches!(mapping, RomMapping::HiRom | RomMapping::ExHiRom(_)) {
        cfgs = snesrecomp_analyzer::hirom_cfg::expand_for_mapping(cfgs, mapping);
    }
    expand_auto_vectors(&mut cfgs, rom.as_slice());

    let mut roots = architectural_roots(rom.as_slice());
    let mut entries = HashMap::new();
    let mut sibling_entries: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    let mut hle_entries: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    let mut cfg_index = HashMap::new();
    let mut authority_bytes = HashMap::new();
    let mut authority_data = HashMap::new();
    let mut data_regions = Vec::new();
    let mut exclude_ranges = HashMap::new();
    let mut force_lle = BTreeSet::new();
    let mut indirect_dispatch = HashMap::new();
    let mut hle_dispatch = HashMap::new();
    let mut inline_skip = HashMap::new();
    let mut stack_args: HashMap<u32, u8> = HashMap::new();
    let mut terminal_jsr_sites = BTreeSet::new();
    let mut live_operand_sites = BTreeSet::new();
    let mut mod_hook_sites = BTreeSet::new();
    let mut mod_hook_target_sites = BTreeSet::new();
    let mut brk_rti_sites = BTreeSet::new();
    let mut declared_exit_modes = HashMap::new();
    let mut declared_exit_sets: HashMap<(u32, u8, u8), Vec<(u8, u8)>> = HashMap::new();

    for (index, cfg) in cfgs.iter().enumerate() {
        let bank = cfg.bank as u32 & 0xFF;
        cfg_index.insert(bank, index);
        sibling_entries.insert(bank, cfg.entries.iter().map(|e| e.start & 0xFFFF).collect());
        exclude_ranges.insert(bank, cfg.exclude_ranges.clone());
        if let Some(mirror) = mirror_bank(mapping, bank) {
            exclude_ranges
                .entry(mirror)
                .or_insert_with(|| cfg.exclude_ranges.clone());
        }
        for &pc24 in &cfg.force_lle {
            let pc24 = pc24 & 0xFFFFFF;
            force_lle.insert(pc24);
            if let Some(mirror) = mirror_pc24(mapping, pc24) {
                force_lle.insert(mirror);
            }
        }
        for (&start, raw) in &cfg.authority_insns {
            let mut banks = vec![bank];
            if start >= 0x8000 {
                if let Some(mirror) = mirror_bank(mapping, bank) {
                    banks.push(mirror);
                }
            }
            for mapped_bank in banks {
                for n in 0..raw.len() {
                    let pc = (mapped_bank << 16) | (start + n as u32);
                    let value = if n == 0 { raw.clone() } else { Vec::new() };
                    if authority_bytes.get(&pc).is_some_and(|old| old != &value) {
                        return Err(format!("overlapping instruction authority at {pc:06X}"));
                    }
                    authority_bytes.insert(pc, value);
                }
            }
        }
        for &(start, end) in &cfg.authority_data {
            let mut banks = vec![bank];
            if start >= 0x8000 {
                if let Some(mirror) = mirror_bank(mapping, bank) {
                    banks.push(mirror);
                }
            }
            for mapped_bank in banks {
                let mask = authority_data
                    .entry(mapped_bank)
                    .or_insert_with(|| vec![false; 0x10000]);
                mask[start as usize..end as usize].fill(true);
            }
        }
        for &(region_bank, start, end) in &cfg.data_regions {
            data_regions.push((region_bank & 0xFF, start & 0xFFFF, end));
            if let Some(mirror) = mirror_bank(mapping, region_bank) {
                data_regions.push((mirror, start & 0xFFFF, end));
            }
        }
        for entry in &cfg.entries {
            let pc24 = (bank << 16) | (entry.start & 0xFFFF);
            entries.entry(pc24).or_insert_with(|| entry.clone());
            if all_cfg_roots {
                roots.insert(VariantKey::new(pc24, entry.entry_m, entry.entry_x));
                if let Some(force_variants) = &entry.force_variants {
                    for &(m, x) in force_variants {
                        roots.insert(VariantKey::new(pc24, m, x));
                        if let Some(mirror_pc24) = mirror_pc24(mapping, pc24) {
                            roots.insert(VariantKey::new(mirror_pc24, m, x));
                        }
                    }
                }
            }
            if let Some(skip) = entry.inline_skip {
                inline_skip.insert(pc24, skip);
                if let Some(mirror) = mirror_pc24(mapping, pc24) {
                    inline_skip.insert(mirror, skip);
                }
            }
            if let Some(n) = entry.stack_args {
                stack_args.insert(pc24, n);
                if let Some(mirror) = mirror_pc24(mapping, pc24) {
                    stack_args.insert(mirror, n);
                }
            }
        }
        for &site_pc16 in &cfg.terminal_jsr {
            let site = (bank << 16) | (site_pc16 & 0xFFFF);
            terminal_jsr_sites.insert(site);
            if let Some(mirror) = mirror_pc24(mapping, site) {
                terminal_jsr_sites.insert(mirror);
            }
        }
        // Both contracts suppress lexical fall-through for fixed-point
        // analysis.  Python emission keeps their distinct stack semantics.
        for &site_pc16 in &cfg.noreturn_jsr {
            let site = (bank << 16) | (site_pc16 & 0xFFFF);
            terminal_jsr_sites.insert(site);
            if let Some(mirror) = mirror_pc24(mapping, site) {
                terminal_jsr_sites.insert(mirror);
            }
        }
        for &site_pc16 in cfg.live_operand.union(&cfg.mod_operand) {
            let site = (bank << 16) | (site_pc16 & 0xFFFF);
            live_operand_sites.insert(site);
            if let Some(mirror) = mirror_pc24(mapping, site) {
                live_operand_sites.insert(mirror);
            }
        }
        for &site_pc16 in cfg.mod_hook.keys() {
            let site = (bank << 16) | (site_pc16 & 0xFFFF);
            mod_hook_sites.insert(site);
            if let Some(mirror) = mirror_pc24(mapping, site) {
                mod_hook_sites.insert(mirror);
            }
        }
        for targets in cfg.mod_hook_target.values() {
            for &target_pc16 in targets {
                let site = (bank << 16) | (target_pc16 & 0xFFFF);
                mod_hook_target_sites.insert(site);
                if let Some(mirror) = mirror_pc24(mapping, site) {
                    mod_hook_target_sites.insert(mirror);
                }
            }
        }
        for &site_pc16 in &cfg.brk_rti {
            let site = (bank << 16) | (site_pc16 & 0xFFFF);
            check_brk_rti_site(rom, mapping, site)?;
            brk_rti_sites.insert(site);
            if let Some(mirror) = mirror_pc24(mapping, site) {
                brk_rti_sites.insert(mirror);
            }
        }
        for site in &cfg.indirect_dispatch {
            let pc24 = (bank << 16) | (site.site_pc16 & 0xFFFF);
            let value = IndirectDispatchSite {
                count: site.count,
                idx_reg: site.idx_reg,
                table_bases: site.table_bases.clone(),
                ptr_call: site.ptr_call,
                return_pc: site.return_pc,
                frame_size: site.frame_size,
                pointer_match: site.pointer_match,
                popped_call_frame: site.popped_call_frame,
                rts_stack: site.rts_stack,
                targets: site.targets.clone(),
            };
            indirect_dispatch.insert(pc24, value.clone());
            if let Some(mirror) = mirror_pc24(mapping, pc24) {
                indirect_dispatch.entry(mirror).or_insert(value);
            }
        }
        for (&site, name) in &cfg.hle_dispatch {
            hle_dispatch.insert(site & 0xFFFF, name.clone());
        }
        for &(exit_bank, pc, exit_m, exit_x) in &cfg.exit_mx_at {
            let target = ((exit_bank as u32) << 16) | (pc & 0xFFFF);
            for resolved in [Some(target), mirror_pc24(mapping, target)]
                .into_iter()
                .flatten()
            {
                for m in 0..=1 {
                    for x in 0..=1 {
                        declared_exit_modes.insert((resolved, m, x), (exit_m & 1, exit_x & 1));
                    }
                }
            }
        }
        for &(exit_bank, pc, m, x, exit_m, exit_x) in &cfg.exit_mx_at_per_variant {
            let target = ((exit_bank as u32) << 16) | (pc & 0xFFFF);
            for resolved in [Some(target), mirror_pc24(mapping, target)]
                .into_iter()
                .flatten()
            {
                declared_exit_modes.insert((resolved, m & 1, x & 1), (exit_m & 1, exit_x & 1));
            }
        }
        // Multi-exit callees. Kept out of `declared_exit_modes` deliberately:
        // that map is single-valued, and a set is not a stronger version of an
        // exact fact -- it is a different one. It seeds `active_sets`, which
        // the decoder forks the post-call continuation on.
        for (exit_bank, pc, m, x, exits) in &cfg.exit_mx_set {
            let target = ((*exit_bank as u32) << 16) | (pc & 0xFFFF);
            let modes: Vec<(u8, u8)> = exits.iter().map(|&(em, ex)| (em & 1, ex & 1)).collect();
            for resolved in [Some(target), mirror_pc24(mapping, target)]
                .into_iter()
                .flatten()
            {
                declared_exit_sets.insert((resolved, m & 1, x & 1), modes.clone());
            }
        }
        let mut bank_hle: BTreeSet<u32> = cfg.hle_func.keys().map(|pc| pc & 0xFFFF).collect();
        bank_hle.extend(cfg.hle_spc_upload.iter().map(|pc| pc & 0xFFFF));
        for decode_bank in [Some(bank), mirror_bank(mapping, bank)]
            .into_iter()
            .flatten()
        {
            hle_entries
                .entry(decode_bank)
                .or_default()
                .extend(bank_hle.iter().copied());
        }
        for pc in bank_hle {
            let target = (bank << 16) | (pc & 0xFFFF);
            for resolved in [Some(target), mirror_pc24(mapping, target)]
                .into_iter()
                .flatten()
            {
                for m in 0..=1 {
                    for x in 0..=1 {
                        declared_exit_modes
                            .entry((resolved, m, x))
                            .or_insert((m, x));
                    }
                }
            }
        }
    }

    // Captured WRAM routines follow the headerless image, in the same order
    // and with the same guard bytes as the Python emitter. A capture has a
    // buffer offset, never a cartridge bank.
    let mut reloc_regions: Vec<RelocRegion> = Vec::new();
    for cfg in &cfgs {
        reloc_regions.extend(cfg.reloc_regions.iter().copied());
    }
    for cfg in &cfgs {
        for rr in &cfg.ram_routines {
            let offset = rom.len();
            rom.extend_from_slice(&rr.bytes);
            // Guard pad (outside the reloc region) so a decoder tail over-read
            // near the terminator can't index past the ROM vec.
            rom.extend_from_slice(&[0u8; 8]);
            reloc_regions.push(RelocRegion::capture(rr.pc24, offset, rr.bytes.len()));
            roots.insert(VariantKey::new(rr.pc24, rr.entry_m, rr.entry_x));
        }
    }

    Ok(Inputs {
        rom_image_size,
        cfgs,
        roots,
        entries,
        sibling_entries,
        hle_entries,
        cfg_index,
        authority_bytes,
        authority_data,
        data_regions,
        exclude_ranges,
        force_lle,
        indirect_dispatch,
        hle_dispatch,
        inline_skip,
        stack_args,
        terminal_jsr_sites,
        live_operand_sites,
        mod_hook_barrier: mod_hook_sites
            .union(&mod_hook_target_sites)
            .copied()
            .collect(),
        mod_hook_sites,
        mod_hook_target_sites,
        brk_rti_sites,
        declared_exit_modes,
        declared_exit_sets,
        reloc_regions,
    })
}

fn target_is_code(key: VariantKey, inputs: &Inputs, rom: &[u8], mapping: RomMapping) -> bool {
    if inputs.force_lle.contains(&key.pc24) {
        return false;
    }
    let bank = (key.pc24 >> 16) & 0xFF;
    let pc = key.pc24 & 0xFFFF;
    if !is_rom_address(mapping, bank, pc) {
        return false;
    }
    let offset = addr_to_rom_offset(mapping, bank, pc, &[]);
    if !source_reads::available(rom, offset + 1)
        || !source_reads::original_available(inputs.rom_image_size, offset + 1)
    {
        return false;
    }
    if inputs
        .data_regions
        .iter()
        .any(|&(b, start, end)| b == bank && start <= pc && pc < end)
    {
        return false;
    }
    !inputs
        .exclude_ranges
        .get(&bank)
        .into_iter()
        .flatten()
        .any(|&(start, end)| (start & 0xFFFF) <= pc && pc < (end & 0xFFFF))
}

fn target_key(site: u32, raw: u32, kind: Option<&str>, m: u8, x: u8) -> VariantKey {
    let pc24 = if kind == Some("long") || raw > 0xFFFF {
        raw
    } else {
        (site & 0xFF0000) | (raw & 0xFFFF)
    };
    VariantKey::new(pc24, m, x)
}

fn dispatch_target_key(
    decoded: &snesrecomp_analyzer::decoder::DecodedInsn,
    raw: u32,
) -> VariantKey {
    let insn = &decoded.insn;
    // The decoded PHA tail dispatcher consumes PHA; SEP #$30; RTS as one
    // transfer. Its handlers receive the post-SEP widths, not PHA's widths.
    let (m, x) = if insn.mnem == "PHA" && insn.dispatch_terminal {
        (1, 1)
    } else {
        (insn.m_flag, insn.x_flag)
    };
    target_key(insn.addr, raw, insn.dispatch_kind.as_deref(), m, x)
}

fn has_truncated_call_continuation(graph: &FunctionDecodeGraph) -> bool {
    graph.insns().iter().any(|decoded| {
        // An inline jump-table helper consumes its call frame and tail-
        // dispatches to these decoded destinations. Its following bytes are
        // pointer data, not a missing returning-call continuation. Returning
        // dispatches and unresolved/empty tables retain the ordinary check.
        let tail_dispatch = decoded
            .insn
            .dispatch_entries
            .as_ref()
            .is_some_and(|entries| entries.iter().any(|&target| target != 0))
            && matches!(
                decoded.insn.dispatch_kind.as_deref(),
                Some("short" | "long")
            )
            && !decoded.insn.dispatch_call
            && !decoded.insn.dispatch_local_goto;
        matches!(decoded.insn.mnem, "JSR" | "JSL")
            && !decoded.insn.terminal_jsr
            && !tail_dispatch
            && decoded.successors.is_empty()
    })
}

fn summarize(
    key: VariantKey,
    graph: &FunctionDecodeGraph,
    inputs: &Inputs,
    rom: &[u8],
    mapping: RomMapping,
    poisoned: &HashSet<(u32, u8, u8)>,
    unstable: bool,
) -> NodeSummary {
    let mut edges = BTreeSet::new();
    // Real BRK software-interrupt handlers (e.g. coroutine yield returning via RTI)
    // resume at PC+2 with P (and thus M/X) restored. Demand PC+2 as its own
    // function entry so post-BRK code is lifted without inlining across BRK.
    if rom_has_real_brk_handler(rom, mapping) {
        for decoded in graph.insns() {
            let insn = &decoded.insn;
            if insn.mnem != "BRK"
                || !decoded.successors.is_empty()
                || graph.data_region_exec_pcs.contains(&insn.addr)
            {
                continue;
            }
            let site = insn.addr & 0xFFFFFF;
            let fall = (site & 0xFF0000) | (((site & 0xFFFF) + 2) & 0xFFFF);
            let b0 = rom_byte(rom, mapping, fall >> 16, fall & 0xFFFF).unwrap_or(0);
            let b1 = rom_byte(rom, mapping, fall >> 16, (fall + 1) & 0xFFFF).unwrap_or(0);
            let b2 = rom_byte(rom, mapping, fall >> 16, (fall + 2) & 0xFFFF).unwrap_or(0);
            let b3 = rom_byte(rom, mapping, fall >> 16, (fall + 3) & 0xFFFF).unwrap_or(0);
            if b0 == 0 && b1 == 0 && b2 == 0 && b3 == 0 {
                continue;
            }
            let target = VariantKey::new(fall, insn.m_flag, insn.x_flag);
            if target_is_code(target, inputs, rom, mapping) {
                edges.insert(DemandEdge {
                    site_pc24: site,
                    kind: "direct_tail_call",
                    target: Some(target),
                    resolution: "aot_exact",
                    detail: String::new(),
                });
            }
        }
    }

    // Zero-interpreter runtime: a JSR/JSL whose callee publishes no exit
    // M/X ends the decoded body, and the generated code dispatches the
    // continuation in the live widths, which may differ from the caller's.
    // Demand that continuation in all four M/X modes.
    for decoded in graph.insns() {
        let insn = &decoded.insn;
        if !matches!(insn.mnem, "JSR" | "JSL") || !decoded.successors.is_empty() {
            continue;
        }
        let site = insn.addr & 0xFFFFFF;
        let fall = (site & 0xFF0000) | (((site & 0xFFFF) + insn.length as u32) & 0xFFFF);
        for m in 0..2u8 {
            for x in 0..2u8 {
                let target = VariantKey { pc24: fall, m, x };
                if target_is_code(target, inputs, rom, mapping) {
                    edges.insert(DemandEdge {
                        site_pc24: site,
                        kind: "direct_tail_call",
                        target: Some(target),
                        resolution: "aot_exact",
                        detail: String::new(),
                    });
                }
            }
        }
    }

    let mut reasons = BTreeSet::new();
    let mut pcs = Vec::new();
    let poison_reasons: BTreeSet<String> = BTreeSet::new();

    for decoded in graph.insns() {
        let insn = &decoded.insn;
        let site = insn.addr & 0xFFFFFF;
        pcs.push(site);
        // COP tiers to the interpreter (see lowering::_h_cop) and is M/X-
        // transparent, so it is a modelled call, not poison. BRK is not.
        /* BRK is a terminator, not structural poison (emitted as AOT vector dispatch). */
        if let Some(entries) = &insn.dispatch_entries {
            if !insn.dispatch_local_goto {
                for &raw in entries {
                    if raw == 0 {
                        continue;
                    }
                    let target = dispatch_target_key(decoded, raw);
                    let resolution = if target_is_code(target, inputs, rom, mapping) {
                        "aot_exact"
                    } else {
                        "lle_exact"
                    };
                    edges.insert(DemandEdge {
                        site_pc24: site,
                        kind: "static_dispatch",
                        resolution,
                        target: Some(target),
                        detail: String::new(),
                    });
                }
            }
            continue;
        }
        let direct = if insn.mnem == "JSL" {
            Some((
                "direct_call",
                VariantKey::new(insn.operand, insn.m_flag, insn.x_flag),
            ))
        } else if insn.mnem == "JSR" && insn.mode != Mode::IndirX {
            Some((
                "direct_call",
                VariantKey::new(
                    (site & 0xFF0000) | (insn.operand & 0xFFFF),
                    insn.m_flag,
                    insn.x_flag,
                ),
            ))
        } else if insn.mnem == "JMP" && insn.length == 4 {
            Some((
                "direct_tail_call",
                VariantKey::new(insn.operand, insn.m_flag, insn.x_flag),
            ))
        } else {
            None
        };
        if let Some((kind, target)) = direct {
            let resolution = if target_is_code(target, inputs, rom, mapping) {
                "aot_exact"
            } else {
                "lle_exact"
            };
            edges.insert(DemandEdge {
                site_pc24: site,
                kind,
                resolution,
                target: Some(target),
                detail: String::new(),
            });
        }
        if matches!(insn.mnem, "JMP" | "BRA" | "BRL" | "BCC" | "BCS" | "BEQ" | "BNE" | "BMI" | "BPL" | "BVC" | "BVS") && insn.length != 4 {
            for successor in &decoded.successors {
                if graph.contains(successor) {
                    continue;
                }
                let target = VariantKey::new(successor.pc, successor.m, successor.x);
                let resolution = if target_is_code(target, inputs, rom, mapping) {
                    "aot_exact"
                } else {
                    "lle_exact"
                };
                edges.insert(DemandEdge {
                    site_pc24: site,
                    kind: "direct_tail_call",
                    resolution,
                    target: Some(target),
                    detail: String::new(),
                });
            }
        }
        if insn.dispatch_runtime {
            edges.insert(DemandEdge {
                site_pc24: site,
                kind: "dynamic_dispatch",
                resolution: "lle_dynamic",
                target: None,
                detail: format!("table_base={:04X}", insn.operand & 0xFFFF),
            });
        }
    }

    for &(site, ref target_key) in &graph.boundary_exits {
        let target = VariantKey::new(target_key.pc, target_key.m, target_key.x);
        let resolution = if target_is_code(target, inputs, rom, mapping) {
            "aot_exact"
        } else {
            "lle_exact"
        };
        edges.insert(DemandEdge {
            site_pc24: site & 0xFFFFFF,
            kind: "direct_tail_call",
            resolution,
            target: Some(target),
            detail: "declared_boundary".to_string(),
        });
    }

    for item in &graph.unresolved_indirects {
        edges.insert(DemandEdge {
            site_pc24: item.site_pc24,
            kind: "unresolved_indirect",
            resolution: "lle_dynamic",
            target: None,
            detail: format!(
                "{}:mode={}:operand={:06X}",
                item.mnem,
                item.mode.index(),
                item.operand
            ),
        });
    }
    for item in &graph.suppressed_indirect_calls {
        edges.insert(DemandEdge {
            site_pc24: item.site_pc24,
            kind: "suppressed_indirect_call",
            resolution: "lle_dynamic",
            target: None,
            detail: format!("table_base={:04X}", item.table_base),
        });
    }

    if graph.authority_conflict {
        reasons.extend([
            "authority_conflict".to_string(),
            "structural_poison".to_string(),
        ]);
        let mut sites = graph.authority_conflict_sites.clone();
        sites.sort_unstable();
        sites.dedup();
        for (site, m, x, pred) in sites.into_iter().take(4) {
            reasons.insert(if pred < 0 {
                format!("authority_conflict_at_{site:06X}_m{m}x{x}_entry")
            } else {
                format!(
                    "authority_conflict_at_{site:06X}_m{m}x{x}_from_{:04X}",
                    pred & 0xFFFF
                )
            });
        }
    }
    if graph.is_empty() {
        reasons.extend(["empty_decode".to_string(), "structural_poison".to_string()]);
    }
    if !poison_reasons.is_empty() {
        reasons.insert("structural_poison".to_string());
        reasons.extend(poison_reasons);
    }
    if !graph.unresolved_indirects.is_empty() {
        reasons.insert("has_lle_indirect_edge".to_string());
    }
    if !graph.suppressed_indirect_calls.is_empty() {
        reasons.insert("has_lle_suppressed_call_edge".to_string());
    }
    let unknown: Vec<_> = graph
        .unknown_callee_exit_sites
        .iter()
        .copied()
        .filter(|&(_, target, m, x)| {
            !poisoned.contains(&(target, m, x))
                && mirror_pc24(mapping, target)
                    .map(|p| !poisoned.contains(&(p, m, x)))
                    .unwrap_or(true)
        })
        .collect();
    if !unknown.is_empty() {
        reasons.insert("unproven_callee_exit".to_string());
        for (site, target, m, x) in unknown {
            reasons.insert(format!(
                "unproven_call_at_{site:06X}_to_{target:06X}_m{m}x{x}"
            ));
        }
    }
    if unstable {
        reasons.insert("unstable_exit_fact".to_string());
    }
    if has_truncated_call_continuation(graph) {
        reasons.insert("truncated_call_continuation".to_string());
    }

    // Enqueue post-call continuations of truncated JSR/JSL calls under the
    // caller's (m, x) so pure-AOT execution can dispatch to them if the callee
    // returns, without poisoning the caller as lle_only.
    for decoded in graph.insns() {
        let tail_dispatch = decoded
            .insn
            .dispatch_entries
            .as_ref()
            .is_some_and(|entries| entries.iter().any(|&target| target != 0))
            && matches!(
                decoded.insn.dispatch_kind.as_deref(),
                Some("short" | "long")
            )
            && !decoded.insn.dispatch_call
            && !decoded.insn.dispatch_local_goto;
        if matches!(decoded.insn.mnem, "JSR" | "JSL")
            && !decoded.insn.terminal_jsr
            && !tail_dispatch
            && decoded.successors.is_empty()
        {
            let site = decoded.insn.addr & 0xFFFFFF;
            let fall_pc24 = (site & 0xFF0000) | (((site & 0xFFFF) + decoded.insn.length as u32) & 0xFFFF);
            let target = VariantKey {
                pc24: fall_pc24,
                m: decoded.insn.m_flag,
                x: decoded.insn.x_flag,
            };
            if target_is_code(target, inputs, rom, mapping) {
                edges.insert(DemandEdge {
                    site_pc24: site,
                    kind: "direct_tail_call",
                    target: Some(target),
                    resolution: "aot_exact",
                    detail: String::new(),
                });
            }
        }
    }

    // A PLP can restore any M/X (the matching PHP may have run in another
    // routine or task), and the generated body hands the next instruction to
    // AOT dispatch in the live widths. Demand that instruction in all four
    // M/X modes so pure-AOT execution always finds it.
    for decoded in graph.insns() {
        if decoded.insn.mnem != "PLP" {
            continue;
        }
        let site = decoded.insn.addr & 0xFFFFFF;
        let next_pc24 = (site & 0xFF0000) | (((site & 0xFFFF) + decoded.insn.length as u32) & 0xFFFF);
        for m in 0..2u8 {
            for x in 0..2u8 {
                let target = VariantKey { pc24: next_pc24, m, x };
                if target_is_code(target, inputs, rom, mapping) {
                    edges.insert(DemandEdge {
                        site_pc24: site,
                        kind: "direct_tail_call",
                        target: Some(target),
                        resolution: "aot_exact",
                        detail: String::new(),
                    });
                }
            }
        }
    }

    let disposition = if reasons.contains("structural_poison") {
        "lle_only"
    } else {
        "aot_eligible"
    };
    let demands = if reasons.contains("structural_poison") {
        Vec::new()
    } else {
        edges.into_iter().collect()
    };
    NodeSummary {
        key,
        disposition,
        instruction_count: graph.len(),
        min_pc24: pcs.iter().copied().min().unwrap_or(key.pc24),
        max_pc24: pcs.iter().copied().max().unwrap_or(key.pc24),
        demands,
        reasons: reasons.into_iter().collect(),
    }
}

fn discover_helpers(
    graph: &FunctionDecodeGraph,
    rom: &[u8],
    mapping: RomMapping,
    known: &HashMap<u32, String>,
    barrier: &BTreeSet<u32>,
) -> HashMap<u32, String> {
    let mut result = HashMap::new();
    for decoded in graph.insns() {
        let insn = &decoded.insn;
        if !(insn.mnem == "JSL" || (insn.mnem == "JMP" && insn.length == 4)) {
            continue;
        }
        let target = insn.operand & 0xFFFFFF;
        if known.contains_key(&target) || result.contains_key(&target) {
            continue;
        }
        if let Some(kind) = classify_dispatch_helper_with_barrier(
            rom,
            mapping,
            (target >> 16) & 0xFF,
            target & 0xFFFF,
            Some(barrier),
        ) {
            result.insert(target, kind.to_string());
        }
    }
    result
}

/// Inline-argument counts for every routine the node consumes one for: the
/// targets of its calls, and its own entry, whose dispatch row and host
/// return carry the count. Probing the entry keeps the answer a property of
/// the routine's own bytes; otherwise it would depend on whether some other
/// node happens to call it.
fn discover_inline_args(
    graph: &FunctionDecodeGraph,
    entry_pc24: u32,
    rom: &[u8],
    mapping: RomMapping,
    known: &HashMap<u32, i32>,
    probed: &mut HashSet<u32>,
    barrier: &BTreeSet<u32>,
) -> HashMap<u32, i32> {
    let mut result = HashMap::new();
    let calls = graph.insns().iter().filter_map(|decoded| {
        let insn = &decoded.insn;
        let bank = (insn.addr >> 16) & 0xFF;
        if insn.mnem == "JSL" {
            Some(insn.operand & 0xFFFFFF)
        } else if insn.mnem == "JSR" && insn.length == 3 {
            Some((bank << 16) | (insn.operand & 0xFFFF))
        } else {
            None
        }
    });
    for target in std::iter::once(entry_pc24 & 0xFFFFFF).chain(calls) {
        if known.contains_key(&target) || result.contains_key(&target) || !probed.insert(target) {
            continue;
        }
        let mut counts = BTreeSet::new();
        let mut probe_count = 0;
        for (m, x) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            if let Some(count) = detect_inline_arg_bytes_with_barrier(
                rom,
                mapping,
                (target >> 16) & 0xFF,
                target & 0xFFFF,
                m,
                x,
                Some(barrier),
            ) {
                if count != 0 {
                    counts.insert(count);
                    probe_count += 1;
                }
            }
        }
        if probe_count == 4 && counts.len() == 1 {
            result.insert(target, i32::from(*counts.first().unwrap()));
        }
    }
    result
}

type ExitDependency = (u32, u8, u8);
type ExitAssumption = (ExitDependency, u8, u8);

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ExitEquation {
    local_modes: BTreeSet<(u8, u8)>,
    dependencies: BTreeSet<ExitDependency>,
    assumptions: BTreeSet<ExitAssumption>,
    // A call whose proven empty exit set pruned its continuation. Unlike a
    // tail dependency, its modes must not become the caller's exit modes.
    noreturn_requirements: BTreeSet<ExitDependency>,
}

fn truncated_noreturn_requirements(graph: &FunctionDecodeGraph) -> BTreeSet<ExitDependency> {
    graph
        .insns()
        .iter()
        .filter_map(|decoded| {
            let ins = &decoded.insn;
            if !matches!(ins.mnem, "JSR" | "JSL")
                || ins.terminal_jsr
                || !decoded.successors.is_empty()
                || ins.dispatch_entries.is_some()
                || ins.mode == Mode::IndirX
                || graph
                    .unknown_callee_exit_sites
                    .iter()
                    .any(|&(site, _, _, _)| site == ins.addr)
            {
                return None;
            }
            let target = if ins.mnem == "JSR" {
                (ins.addr & 0xFF0000) | (ins.operand & 0xFFFF)
            } else {
                ins.operand & 0xFFFFFF
            };
            Some((target, ins.m_flag & 1, ins.x_flag & 1))
        })
        .collect()
}

fn equation_target(
    mapping: RomMapping,
    dependency: ExitDependency,
    tuple_to_key: &HashMap<ExitDependency, VariantKey>,
) -> Option<VariantKey> {
    tuple_to_key.get(&dependency).copied().or_else(|| {
        mirror_pc24(mapping, dependency.0).and_then(|pc24| {
            tuple_to_key
                .get(&(pc24, dependency.1, dependency.2))
                .copied()
        })
    })
}

fn known_equation_modes(
    mapping: RomMapping,
    dependency: ExitDependency,
    exact: &HashMap<ExitDependency, (u8, u8)>,
    sets: &HashMap<ExitDependency, Vec<(u8, u8)>>,
    tuple_to_key: &HashMap<ExitDependency, VariantKey>,
    solved: &BTreeMap<VariantKey, BTreeSet<(u8, u8)>>,
) -> Option<BTreeSet<(u8, u8)>> {
    let mirror = mirror_pc24(mapping, dependency.0).map(|pc24| (pc24, dependency.1, dependency.2));
    if let Some(&(m, x)) = exact
        .get(&dependency)
        .or_else(|| mirror.and_then(|key| exact.get(&key)))
    {
        return Some(BTreeSet::from([(m & 1, x & 1)]));
    }
    if let Some(modes) = sets
        .get(&dependency)
        .or_else(|| mirror.and_then(|key| sets.get(&key)))
    {
        return Some(modes.iter().map(|&(m, x)| (m & 1, x & 1)).collect());
    }
    equation_target(mapping, dependency, tuple_to_key)
        .and_then(|target| solved.get(&target).cloned())
}

fn solve_exit_equation_sccs(
    mapping: RomMapping,
    equations: &BTreeMap<VariantKey, ExitEquation>,
    exact: &HashMap<ExitDependency, (u8, u8)>,
    sets: &HashMap<ExitDependency, Vec<(u8, u8)>>,
) -> BTreeMap<VariantKey, BTreeSet<(u8, u8)>> {
    if equations.is_empty() {
        return BTreeMap::new();
    }

    let mut tuple_to_key: HashMap<ExitDependency, VariantKey> = equations
        .keys()
        .map(|&key| ((key.pc24, key.m, key.x), key))
        .collect();
    for &key in equations.keys() {
        if let Some(mirror) = mirror_pc24(mapping, key.pc24) {
            tuple_to_key.entry((mirror, key.m, key.x)).or_insert(key);
        }
    }

    let mut adjacency: BTreeMap<VariantKey, BTreeSet<VariantKey>> = equations
        .keys()
        .map(|&key| (key, BTreeSet::new()))
        .collect();
    let mut mode_adjacency = adjacency.clone();
    for (&key, equation) in equations {
        for &dependency in &equation.dependencies {
            if let Some(target) = equation_target(mapping, dependency, &tuple_to_key) {
                adjacency.get_mut(&key).unwrap().insert(target);
                mode_adjacency.get_mut(&key).unwrap().insert(target);
            }
        }
        for &(dependency, _, _) in &equation.assumptions {
            if let Some(target) = equation_target(mapping, dependency, &tuple_to_key) {
                adjacency.get_mut(&key).unwrap().insert(target);
            }
        }
        for &dependency in &equation.noreturn_requirements {
            if let Some(target) = equation_target(mapping, dependency, &tuple_to_key) {
                adjacency.get_mut(&key).unwrap().insert(target);
            }
        }
    }

    struct Tarjan<'a> {
        adjacency: &'a BTreeMap<VariantKey, BTreeSet<VariantKey>>,
        next_index: usize,
        indices: HashMap<VariantKey, usize>,
        lowlinks: HashMap<VariantKey, usize>,
        stack: Vec<VariantKey>,
        on_stack: HashSet<VariantKey>,
        components: Vec<BTreeSet<VariantKey>>,
    }
    impl Tarjan<'_> {
        fn visit(&mut self, node: VariantKey) {
            let node_index = self.next_index;
            self.next_index += 1;
            self.indices.insert(node, node_index);
            self.lowlinks.insert(node, node_index);
            self.stack.push(node);
            self.on_stack.insert(node);
            let targets: Vec<_> = self.adjacency[&node].iter().copied().collect();
            for target in targets {
                if !self.indices.contains_key(&target) {
                    self.visit(target);
                    let low = self.lowlinks[&node].min(self.lowlinks[&target]);
                    self.lowlinks.insert(node, low);
                } else if self.on_stack.contains(&target) {
                    let low = self.lowlinks[&node].min(self.indices[&target]);
                    self.lowlinks.insert(node, low);
                }
            }
            if self.lowlinks[&node] != self.indices[&node] {
                return;
            }
            let mut component = BTreeSet::new();
            loop {
                let item = self.stack.pop().unwrap();
                self.on_stack.remove(&item);
                component.insert(item);
                if item == node {
                    break;
                }
            }
            self.components.push(component);
        }
    }
    let mut tarjan = Tarjan {
        adjacency: &adjacency,
        next_index: 0,
        indices: HashMap::new(),
        lowlinks: HashMap::new(),
        stack: Vec::new(),
        on_stack: HashSet::new(),
        components: Vec::new(),
    };
    for &key in equations.keys() {
        if !tarjan.indices.contains_key(&key) {
            tarjan.visit(key);
        }
    }

    let mut solved: BTreeMap<VariantKey, BTreeSet<(u8, u8)>> = BTreeMap::new();
    let mut pending = tarjan.components;
    loop {
        let mut next_pending = Vec::new();
        let mut progressed = false;
        for component in pending {
            let mut values: BTreeMap<_, _> = component
                .iter()
                .map(|&key| (key, equations[&key].local_modes.clone()))
                .collect();
            let mut external: BTreeMap<_, BTreeSet<_>> = component
                .iter()
                .map(|&key| (key, BTreeSet::new()))
                .collect();
            let mut complete = true;
            for &key in &component {
                for &dependency in &equations[&key].dependencies {
                    if equation_target(mapping, dependency, &tuple_to_key)
                        .is_some_and(|target| component.contains(&target))
                    {
                        continue;
                    }
                    let Some(modes) = known_equation_modes(
                        mapping,
                        dependency,
                        exact,
                        sets,
                        &tuple_to_key,
                        &solved,
                    ) else {
                        complete = false;
                        break;
                    };
                    external.get_mut(&key).unwrap().extend(modes);
                }
                if !complete {
                    break;
                }
                for dependency in equations[&key]
                    .assumptions
                    .iter()
                    .map(|&(dep, _, _)| dep)
                    .chain(equations[&key].noreturn_requirements.iter().copied())
                {
                    if equation_target(mapping, dependency, &tuple_to_key)
                        .is_some_and(|target| component.contains(&target))
                    {
                        continue;
                    }
                    if known_equation_modes(
                        mapping,
                        dependency,
                        exact,
                        sets,
                        &tuple_to_key,
                        &solved,
                    )
                    .is_none()
                    {
                        complete = false;
                        break;
                    }
                }
                if !complete {
                    break;
                }
            }
            if !complete {
                next_pending.push(component);
                continue;
            }
            for (&key, modes) in &external {
                values.get_mut(&key).unwrap().extend(modes.iter().copied());
            }
            loop {
                let mut changed = false;
                for &key in &component {
                    let targets: Vec<_> = mode_adjacency[&key]
                        .intersection(&component)
                        .copied()
                        .collect();
                    for target in targets {
                        let target_modes = values[&target].clone();
                        let before = values[&key].len();
                        values.get_mut(&key).unwrap().extend(target_modes);
                        changed |= values[&key].len() != before;
                    }
                }
                if !changed {
                    break;
                }
            }
            let assumptions_hold = component.iter().all(|key| {
                equations[key]
                    .assumptions
                    .iter()
                    .all(|&(dependency, m, x)| {
                        let modes = equation_target(mapping, dependency, &tuple_to_key)
                            .filter(|target| component.contains(target))
                            .and_then(|target| values.get(&target).cloned())
                            .or_else(|| {
                                known_equation_modes(
                                    mapping,
                                    dependency,
                                    exact,
                                    sets,
                                    &tuple_to_key,
                                    &solved,
                                )
                            });
                        modes.is_some_and(|modes| {
                            // A proven non-returning call cannot violate a
                            // preservation assumption about its continuation.
                            modes.is_empty() || modes == BTreeSet::from([(m & 1, x & 1)])
                        })
                    })
            });
            let noreturn_requirements_hold = component.iter().all(|key| {
                equations[key]
                    .noreturn_requirements
                    .iter()
                    .all(|&dependency| {
                        equation_target(mapping, dependency, &tuple_to_key)
                            .filter(|target| component.contains(target))
                            .and_then(|target| values.get(&target).cloned())
                            .or_else(|| {
                                known_equation_modes(
                                    mapping,
                                    dependency,
                                    exact,
                                    sets,
                                    &tuple_to_key,
                                    &solved,
                                )
                            })
                            .is_some_and(|modes| modes.is_empty())
                    })
            });
            if !assumptions_hold || !noreturn_requirements_hold {
                continue;
            }
            solved.extend(values);
            progressed = true;
        }
        if !progressed {
            break;
        }
        pending = next_pending;
    }
    solved
}

fn discover_indirect_wram_targets(
    summary_cache: &HashMap<
        VariantKey,
        (
            Arc<FunctionDecodeGraph>,
            Vec<(u32, u32, u8, u8)>,
            bool,
            NodeSummary,
        ),
    >,
    inputs: &Inputs,
    rom: &[u8],
    mapping: RomMapping,
    inline_args: &HashMap<u32, i32>,
    noreturn_inline_ptr24: &mut BTreeSet<u32>,
) -> BTreeSet<VariantKey> {
    let mut found = BTreeSet::new();
    let mut watched: HashMap<u32, Vec<(u32, u8, u8)>> = HashMap::new();
    let mut scratch_watched: HashMap<u32, Vec<(u32, u8, u8)>> = HashMap::new();
    // 24-bit JML [ptr] WRAM slots: ptr -> Vec<(m, x)> (target bank comes from writer bank / ptr+2).
    let mut watched_long: HashMap<u32, Vec<(u8, u8)>> = HashMap::new();
    // Register-argument indirect-call trampolines:
    //   ST{A,X,Y} slot ; LDX #slot ; JSR/JMP ($0000,X)
    let mut reg_trampolines: HashMap<u32, Vec<(char, u32, u8, u8)>> = HashMap::new();
    // Passthrough X-indexed vtable trampolines (e.g. PHB; PHK; PLB; JSR ($disp,X); PLB; RTL):
    let mut x_vtable_trampolines: HashMap<u32, Vec<(u32, u32, u8, u8)>> = HashMap::new();
    // WRAM/DP vtable pointer slots: slot -> Vec<(bank, offset, m, x)>.
    let mut vtable_watched: HashMap<u32, Vec<(u32, u32, u8, u8)>> = HashMap::new();

    // Extract threaded-code VM opcode metadata from already-decoded functions:
    //  - threaded_branch_disps[pc24]: operand offsets disp in {2,4,6,8} where the opcode
    //    executes LDX $disp,Y ; JMP/JSR ($0000,X) (inline script branch/call target).
    //  - threaded_table_op[pc24]: true if the opcode reads a 16-bit table pointer at
    //    LDA $0002,X ; STA dp (inline table of script/handler pointers).
    //  - threaded_inline_step[pc24]: total bytes to advance in the script (2 + max_disp)
    //    when the opcode reads inline words at $0002..$0008,X or ,Y.
    let mut threaded_branch_disps: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut threaded_table_op: HashSet<u32> = HashSet::new();
    let mut threaded_inline_step: HashMap<u32, u32> = HashMap::new();
    for (key, (graph, _, _, _)) in summary_cache.iter() {
        let fn_pc = key.pc24 & 0xFFFFFF;
        let insns = graph.insns();
        let mut saw_txy = false;
        let mut max_inline_disp: u32 = 0;
        for (i, d) in insns.iter().enumerate() {
            let insn = &d.insn;
            if insn.mnem == "TXY" {
                saw_txy = true;
            }
            if insn.mnem == "LDA" && insn.mode == Mode::AbsX && insn.m_flag == 0 {
                let disp = insn.operand & 0xFFFF;
                if matches!(disp, 2 | 4 | 6 | 8) {
                    if disp > max_inline_disp { max_inline_disp = disp; }
                    if disp == 2 && i + 1 < insns.len() {
                        let nxt = &insns[i + 1].insn;
                        if nxt.mnem == "STA" && nxt.mode == Mode::Dp && nxt.m_flag == 0 {
                            threaded_table_op.insert(fn_pc);
                        }
                    }
                }
            }
            if insn.mnem == "LDX" && insn.mode == Mode::AbsY && insn.x_flag == 0 && saw_txy {
                let disp = insn.operand & 0xFFFF;
                if matches!(disp, 2 | 4 | 6 | 8) {
                    if disp > max_inline_disp { max_inline_disp = disp; }
                    if i + 1 < insns.len() {
                        let nxt = &insns[i + 1].insn;
                        if matches!(nxt.mnem, "JMP" | "JSR")
                            && nxt.mode == Mode::IndirX
                            && (nxt.operand & 0xFFFF) == 0
                        {
                            let list = threaded_branch_disps.entry(fn_pc).or_default();
                            if !list.contains(&disp) {
                                list.push(disp);
                            }
                        }
                    }
                }
            }
        }
        if max_inline_disp > 0 {
            let step = 2 + max_inline_disp;
            let cur = threaded_inline_step.entry(fn_pc).or_insert(2);
            if step > *cur { *cur = step; }
        }
    }

    // Helper: walk a contiguous ROM vtable / threaded-code script starting at (bank, start_addr),
    // following inline branch/call/table opcodes recursively with cycle detection.
    let visited_scripts = std::cell::RefCell::new(HashSet::<(u32, u32, u8, u8)>::new());
    let walk_vtable = |bank: u32, start_addr: u32, m: u8, x: u8, found: &mut BTreeSet<VariantKey>| -> bool {
        let mut worklist = vec![start_addr];
        let mut any = false;
        let mut budget = 1024usize;
        while let Some(script_base) = worklist.pop() {
            if budget == 0 { break; }
            if !visited_scripts.borrow_mut().insert((bank, script_base, m, x)) {
                continue;
            }
            budget -= 1;
            let mut off: u32 = 0;
            for _ in 0..32u32 {
                let ptr_addr = script_base.wrapping_add(off) & 0xFFFF;
                let (Some(lo), Some(hi)) = (
                    rom_byte(rom, mapping, bank, ptr_addr),
                    rom_byte(rom, mapping, bank, ptr_addr.wrapping_add(1) & 0xFFFF),
                ) else {
                    break;
                };
                let target16 = ((hi as u32) << 8) | (lo as u32);
                if target16 < 0x8000 {
                    break;
                }
                let pc24 = (bank << 16) | target16;
                let cand = VariantKey::new(pc24, m, x);
                let cand_is_code = target_is_code(cand, inputs, rom, mapping);
                // Linked state-machine descriptor: [+$00: init_fn, +$02: next_desc, (+$04+4k: cond_fn, alt_desc)*]
                // Check at off == 2 even when target16's first bytes happen to decode as valid 65816 ops
                // (e.g. a descriptor whose +$00 word is a JMP trampoline like $FE9F/$FEA8).
                if off == 2 {
                    let desc_word0 = |d: u32| -> Option<u32> {
                        let dlo = rom_byte(rom, mapping, bank, d)?;
                        let dhi = rom_byte(rom, mapping, bank, d.wrapping_add(1) & 0xFFFF)?;
                        Some(((dhi as u32) << 8) | (dlo as u32))
                    };
                    let is_sentinel = |fn_addr: u32| -> bool {
                        let b0 = rom_byte(rom, mapping, bank, fn_addr).unwrap_or(0);
                        let b1 = rom_byte(rom, mapping, bank, fn_addr.wrapping_add(1) & 0xFFFF).unwrap_or(0);
                        if b0 == 0x68 && b1 == 0x68 {
                            return true; // PLA; PLA (pops out of task loop)
                        }
                        for k in 0..16u32 {
                            let b = rom_byte(rom, mapping, bank, fn_addr.wrapping_add(k) & 0xFFFF).unwrap_or(0);
                            if b == 0x1B { return true; } // TCS (coroutine stack switch)
                            if b == 0x60 || b == 0x6B { break; } // RTS/RTL
                        }
                        false
                    };
                    let next_looks_like_desc = desc_word0(target16).is_some_and(|w0| {
                        w0 >= 0x8000 && target_is_code(VariantKey::new((bank << 16) | w0, m, x), inputs, rom, mapping)
                    });
                    let has_sentinel_chain = if next_looks_like_desc {
                        let mut poff = 4u32;
                        let mut saw_sent = false;
                        for _ in 0..16u32 {
                            let Some(cond_fn) = desc_word0(script_base.wrapping_add(poff) & 0xFFFF) else { break };
                            if cond_fn < 0x8000 || !target_is_code(VariantKey::new((bank << 16) | cond_fn, m, x), inputs, rom, mapping) {
                                break;
                            }
                            if is_sentinel(cond_fn) {
                                saw_sent = true;
                                break;
                            }
                            poff += 4;
                        }
                        saw_sent
                    } else {
                        false
                    };
                    if !cand_is_code || has_sentinel_chain {
                        if next_looks_like_desc {
                            worklist.push(target16);
                        }
                        let mut poff = 4u32;
                        for _ in 0..16u32 {
                            let Some(cond_fn) = desc_word0(script_base.wrapping_add(poff) & 0xFFFF) else { break };
                            if cond_fn < 0x8000 { break; }
                            let ccand = VariantKey::new((bank << 16) | cond_fn, m, x);
                            if !target_is_code(ccand, inputs, rom, mapping) { break; }
                            found.insert(ccand);
                            any = true;
                            if is_sentinel(cond_fn) { break; }
                            if let Some(alt_desc) = desc_word0(script_base.wrapping_add(poff + 2) & 0xFFFF) {
                                if alt_desc >= 0x8000 {
                                    if let Some(aw0) = desc_word0(alt_desc) {
                                        if aw0 >= 0x8000 && target_is_code(VariantKey::new((bank << 16) | aw0, m, x), inputs, rom, mapping) {
                                            worklist.push(alt_desc);
                                        }
                                    }
                                }
                            }
                            poff += 4;
                        }
                        break;
                    }
                }
                if !cand_is_code {
                    break;
                }
                found.insert(cand);
                any = true;
                if let Some(disps) = threaded_branch_disps.get(&pc24) {
                    for &disp in disps {
                        let ia = ptr_addr.wrapping_add(disp) & 0xFFFF;
                        if let (Some(dlo), Some(dhi)) = (
                            rom_byte(rom, mapping, bank, ia),
                            rom_byte(rom, mapping, bank, ia.wrapping_add(1) & 0xFFFF),
                        ) {
                            let dest = ((dhi as u32) << 8) | (dlo as u32);
                            if dest >= 0x8000 {
                                worklist.push(dest);
                            }
                        }
                    }
                }
                if threaded_table_op.contains(&pc24) {
                    let ia = ptr_addr.wrapping_add(2) & 0xFFFF;
                    if let (Some(tlo), Some(thi)) = (
                        rom_byte(rom, mapping, bank, ia),
                        rom_byte(rom, mapping, bank, ia.wrapping_add(1) & 0xFFFF),
                    ) {
                        let tbl = ((thi as u32) << 8) | (tlo as u32);
                        if tbl >= 0x8000 {
                            for j in 0..32u32 {
                                let ea = tbl.wrapping_add(j * 2) & 0xFFFF;
                                let (Some(elo), Some(ehi)) = (
                                    rom_byte(rom, mapping, bank, ea),
                                    rom_byte(rom, mapping, bank, ea.wrapping_add(1) & 0xFFFF),
                                ) else {
                                    break;
                                };
                                let dest = ((ehi as u32) << 8) | (elo as u32);
                                if dest < 0x8000 {
                                    break;
                                }
                                worklist.push(dest);
                            }
                        }
                    }
                }
                let step = threaded_inline_step.get(&pc24).copied().unwrap_or(2);
                off = off.wrapping_add(step);
            }
        }
        any
    };

    for (key, (graph, _, _, _)) in summary_cache.iter() {
        let insns = graph.insns();
        let fn_pc = key.pc24 & 0xFFFFFF;
        let mut x_modified = false;
        let mut last_x_imm16: Option<u32> = None;
        // Track 2-level ROM pointer tables:
        //   LDX rom_tbl,Y ; [INX]*k ; JSR/JMP ($disp,X)
        //   LDY rom_tbl,X ; LDX $disp1,Y ; [BEQ/PHY] ; JSR/JMP ($disp2,X)
        let mut last_x_rom_tbl: Option<(u32, u32, u32)> = None; // (bank, tbl, extra_off)
        let mut last_y_rom_tbl: Option<(u32, u32)> = None;      // (bank, tbl)
        let mut last_x_from_y_tbl: Option<(u32, u32, u32)> = None; // (bank, tbl, disp1)
        for (idx, decoded) in insns.iter().enumerate() {
            let insn = &decoded.insn;
            if matches!(insn.mnem, "JMP" | "JML")
                && matches!(insn.mode, Mode::Indir | Mode::IndirX | Mode::IndirL)
                && insn.dispatch_entries.is_none()
            {
                let ptr = insn.operand & 0xFFFF;
                if ptr < 0x2000 {
                    let bank = (insn.addr >> 16) & 0xFF;
                    if insn.mode == Mode::IndirL {
                        let entry = (insn.m_flag & 1, insn.x_flag & 1);
                        let list = watched_long.entry(ptr).or_default();
                        if !list.contains(&entry) {
                            list.push(entry);
                        }
                    } else if insns.len() == 1 && insn.mnem == "JMP" && insn.mode == Mode::Indir && ptr == 0 {
                        scratch_watched.entry(ptr).or_default().push((bank, insn.m_flag & 1, insn.x_flag & 1));
                    } else {
                        watched.entry(ptr).or_default().push((bank, insn.m_flag & 1, insn.x_flag & 1));
                    }
                }
            }
            if matches!(insn.mnem, "JSR" | "JMP")
                && insn.mode == Mode::IndirX
                && insn.dispatch_entries.is_none()
            {
                let disp = insn.operand & 0xFFFF;
                let bank = (insn.addr >> 16) & 0xFF;
                let m = insn.m_flag & 1;
                let x = insn.x_flag & 1;
                if disp < 0x2000 {
                    // Direct immediate ROM pointer / vtable: LDX #imm16 ; [PHY/PHX/PHA/NOP] ; JSR/JMP ($disp,X)
                    if let Some(xval) = last_x_imm16 {
                        if xval >= 0x8000 {
                            walk_vtable(bank, xval.wrapping_add(disp) & 0xFFFF, m, x, &mut found);
                        }
                    }
                    // 2-level ROM pointer table: LDX rom_tbl,Y ; [INX]*k ; JSR/JMP ($disp,X)
                    if let Some((tb, tbl, extra)) = last_x_rom_tbl {
                        for i in 0..64u32 {
                            let ea = tbl.wrapping_add(i * 2) & 0xFFFF;
                            let (Some(lo), Some(hi)) = (
                                rom_byte(rom, mapping, tb, ea),
                                rom_byte(rom, mapping, tb, ea.wrapping_add(1) & 0xFFFF),
                            ) else {
                                break;
                            };
                            let ptr = ((hi as u32) << 8) | (lo as u32);
                            if ptr < 0x8000 {
                                break;
                            }
                            if !walk_vtable(bank, ptr.wrapping_add(extra).wrapping_add(disp) & 0xFFFF, m, x, &mut found) {
                                break;
                            }
                        }
                    }
                    // 3-level ROM pointer table: LDY rom_tbl,X ; LDX $disp1,Y ; [BEQ/PHY] ; JSR/JMP ($disp2,X)
                    if let Some((tb, tbl, disp1)) = last_x_from_y_tbl {
                        for i in 0..64u32 {
                            let ea = tbl.wrapping_add(i * 2) & 0xFFFF;
                            let (Some(lo), Some(hi)) = (
                                rom_byte(rom, mapping, tb, ea),
                                rom_byte(rom, mapping, tb, ea.wrapping_add(1) & 0xFFFF),
                            ) else {
                                break;
                            };
                            let ptr1 = ((hi as u32) << 8) | (lo as u32);
                            if ptr1 < 0x8000 {
                                break;
                            }
                            let p2_addr = ptr1.wrapping_add(disp1) & 0xFFFF;
                            let (Some(lo2), Some(hi2)) = (
                                rom_byte(rom, mapping, tb, p2_addr),
                                rom_byte(rom, mapping, tb, p2_addr.wrapping_add(1) & 0xFFFF),
                            ) else {
                                break;
                            };
                            let ptr2 = ((hi2 as u32) << 8) | (lo2 as u32);
                            if ptr2 < 0x8000 {
                                break;
                            }
                            if !walk_vtable(bank, ptr2.wrapping_add(disp) & 0xFFFF, m, x, &mut found) {
                                break;
                            }
                        }
                    }
                    // Passthrough X-indexed trampoline (X not overwritten before this site)
                    if !x_modified {
                        let entry = (disp, bank, m, x);
                        let list = x_vtable_trampolines.entry(fn_pc).or_default();
                        if !list.contains(&entry) {
                            list.push(entry);
                        }
                    }
                }
                // 2-level function-pointer list table:
                // LDA outer_tbl,X ; TAX ; JSR ($0000,X) ; INX ; INX ; BRA
                if disp == 0 && idx >= 2 && insns[idx].insn.mnem == "JSR" {
                    let i_lda = &insns[idx - 2].insn;
                    let i_tax = &insns[idx - 1].insn;
                    if i_lda.mnem == "LDA"
                        && i_lda.mode == Mode::AbsX
                        && i_lda.m_flag == 0
                        && i_tax.mnem == "TAX"
                        && (i_lda.operand & 0xFFFF) >= 0x8000
                    {
                        let outer_base = i_lda.operand & 0xFFFF;
                        let mut outer_pc = outer_base;
                        let mut min_sub = 0x10000u32;
                        let mut sub_tables: Vec<u32> = Vec::new();
                        while outer_pc < min_sub && sub_tables.len() < 64 {
                            let (Some(lo), Some(hi)) = (
                                rom_byte(rom, mapping, bank, outer_pc),
                                rom_byte(rom, mapping, bank, outer_pc.wrapping_add(1) & 0xFFFF),
                            ) else {
                                break;
                            };
                            let ptr = ((hi as u32) << 8) | (lo as u32);
                            if ptr < 0x8000 {
                                break;
                            }
                            sub_tables.push(ptr);
                            if ptr > outer_pc && ptr < min_sub {
                                min_sub = ptr;
                            }
                            outer_pc += 2;
                        }
                        for sub_pc in sub_tables {
                            let mut p = sub_pc;
                            for _ in 0..64 {
                                let (Some(lo), Some(hi)) = (
                                    rom_byte(rom, mapping, bank, p),
                                    rom_byte(rom, mapping, bank, p.wrapping_add(1) & 0xFFFF),
                                ) else {
                                    break;
                                };
                                let fn_lo = ((hi as u32) << 8) | (lo as u32);
                                if fn_lo < 0x8000 {
                                    break;
                                }
                                let fn_pc24 = (bank << 16) | fn_lo;
                                if let Some(b0) = rom_byte(rom, mapping, bank, fn_lo) {
                                    found.insert(VariantKey { pc24: fn_pc24, m, x });
                                    if matches!(b0, 0xFA | 0x68) {
                                        // PLX/PLA sentinel terminates the pointer list
                                        break;
                                    }
                                } else {
                                    break;
                                }
                                p = p.wrapping_add(2) & 0xFFFF;
                            }
                        }
                    }
                }
                // Register-argument trampoline: ST{A,X,Y} slot ; LDX #slot ; JSR/JMP ($0000,X)
                if disp == 0 && idx >= 2 {
                    let i_st = &insns[idx - 2].insn;
                    let i_ld = &insns[idx - 1].insn;
                    let st_reg = match i_st.mnem {
                        "STA" if i_st.m_flag == 0 => Some('A'),
                        "STX" if i_st.x_flag == 0 => Some('X'),
                        "STY" if i_st.x_flag == 0 => Some('Y'),
                        _ => None,
                    };
                    if let Some(reg) = st_reg {
                        if matches!(i_st.mode, Mode::Dp | Mode::Abs)
                            && i_ld.mnem == "LDX"
                            && i_ld.mode == Mode::Imm
                            && i_ld.x_flag == 0
                            && (i_st.operand & 0xFFFF) < 0x2000
                            && (i_ld.operand & 0xFFFF) == (i_st.operand & 0xFFFF)
                        {
                            let entry = (reg, bank, m, x);
                            let list = reg_trampolines.entry(fn_pc).or_default();
                            if !list.contains(&entry) {
                                list.push(entry);
                            }
                        }
                    }
                }
            }
            // Update tracking state for pass 1
            if insn.mnem == "LDX" && insn.mode == Mode::Imm && insn.x_flag == 0 {
                last_x_imm16 = Some(insn.operand & 0xFFFF);
                last_x_rom_tbl = None;
                last_x_from_y_tbl = None;
                x_modified = true;
            } else if insn.mnem == "LDX" && insn.mode == Mode::AbsY && insn.x_flag == 0 {
                let op = insn.operand & 0xFFFF;
                last_x_imm16 = None;
                if op >= 0x8000 {
                    last_x_rom_tbl = Some(((insn.addr >> 16) & 0xFF, op, 0));
                    last_x_from_y_tbl = None;
                } else if let Some((tb, tbl)) = last_y_rom_tbl {
                    last_x_from_y_tbl = Some((tb, tbl, op));
                    last_x_rom_tbl = None;
                } else {
                    last_x_rom_tbl = None;
                    last_x_from_y_tbl = None;
                }
                x_modified = true;
            } else if insn.mnem == "LDY" && matches!(insn.mode, Mode::AbsX | Mode::AbsY) && insn.x_flag == 0 {
                let op = insn.operand & 0xFFFF;
                last_y_rom_tbl = if op >= 0x8000 { Some(((insn.addr >> 16) & 0xFF, op)) } else { None };
            } else if insn.mnem == "INX" {
                last_x_imm16 = None;
                if let Some((tb, tbl, extra)) = last_x_rom_tbl {
                    last_x_rom_tbl = Some((tb, tbl, extra.saturating_add(1)));
                }
                x_modified = true;
            } else if matches!(insn.mnem, "LDX" | "TAX" | "TYX" | "TSX" | "PLX" | "DEX") {
                last_x_imm16 = None;
                last_x_rom_tbl = None;
                last_x_from_y_tbl = None;
                x_modified = true;
            } else if !matches!(
                insn.mnem,
                "PHY" | "PHX" | "PHA" | "PHP" | "PHB" | "PHK" | "PLB" | "NOP" | "REP" | "SEP" | "BEQ" | "BNE"
            ) {
                last_x_imm16 = None;
                last_x_rom_tbl = None;
                last_x_from_y_tbl = None;
                if matches!(insn.mnem, "LDY" | "TAY" | "TXY" | "PLY" | "INY" | "DEY" | "JSR" | "JSL" | "RTS" | "RTL" | "JMP" | "BRA" | "BRL") {
                    last_y_rom_tbl = None;
                }
            }
        }
    }

    // Second pass: collect WRAM/DP vtable slots loaded into X (or Y->TYX) before JSR/JMP ($disp,X)
    // or before JSR/JSL to a passthrough x_vtable_trampoline.
    for (graph, _, _, _) in summary_cache.values() {
        let mut last_x_slot: Option<(u32, u32)> = None;
        let mut last_y_slot: Option<u32> = None;
        for decoded in graph.insns() {
            let insn = &decoded.insn;
            match (insn.mnem, insn.mode) {
                ("LDX", Mode::Dp | Mode::DpY | Mode::Abs | Mode::AbsY) if insn.x_flag == 0 => {
                    let slot = insn.operand & 0xFFFF;
                    last_x_slot = if slot < 0x2000 { Some((slot, 0)) } else { None };
                }
                ("LDY", Mode::Dp | Mode::DpX | Mode::Abs | Mode::AbsX) if insn.x_flag == 0 => {
                    let slot = insn.operand & 0xFFFF;
                    last_y_slot = if slot < 0x2000 { Some(slot) } else { None };
                }
                ("TYX", _) => {
                    last_x_slot = last_y_slot.map(|s| (s, 0));
                }
                ("INX", _) => {
                    if let Some((slot, off)) = last_x_slot {
                        last_x_slot = Some((slot, off.saturating_add(1)));
                    }
                }
                ("DEX", _) => {
                    if let Some((slot, off)) = last_x_slot {
                        last_x_slot = if off > 0 { Some((slot, off - 1)) } else { None };
                    }
                }
                ("JSR" | "JMP", Mode::IndirX) if insn.dispatch_entries.is_none() => {
                    let disp = insn.operand & 0xFFFF;
                    if disp < 0x2000 {
                        if let Some((slot, off)) = last_x_slot {
                            let bank = (insn.addr >> 16) & 0xFF;
                            let entry = (bank, off.saturating_add(disp), insn.m_flag & 1, insn.x_flag & 1);
                            let list = vtable_watched.entry(slot).or_default();
                            if !list.contains(&entry) {
                                list.push(entry);
                            }
                        }
                    }
                    last_x_slot = None;
                }
                ("JSR" | "JSL", Mode::Abs | Mode::Long) => {
                    if let Some((slot, off)) = last_x_slot {
                        let callee = if insn.mnem == "JSL" {
                            insn.operand & 0xFFFFFF
                        } else {
                            (insn.addr & 0xFF0000) | (insn.operand & 0xFFFF)
                        };
                        if let Some(tramps) = x_vtable_trampolines.get(&callee) {
                            for &(disp, bank, m, x) in tramps {
                                let entry = (bank, off.saturating_add(disp), m, x);
                                let list = vtable_watched.entry(slot).or_default();
                                if !list.contains(&entry) {
                                    list.push(entry);
                                }
                            }
                        }
                    }
                    last_x_slot = None;
                    last_y_slot = None;
                }
                ("LDX" | "TAX" | "TSX" | "PLX" | "RTS" | "RTL" | "RTI" | "JMP" | "BRA" | "BRL", _) => {
                    last_x_slot = None;
                    if !matches!(insn.mnem, "LDX" | "TAX" | "TSX" | "PLX") {
                        last_y_slot = None;
                    }
                }
                ("LDY" | "TAY" | "TXY" | "PLY" | "INY" | "DEY", _) => {
                    last_y_slot = None;
                }
                _ => {}
            }
        }
    }

    // Also watch PHA; RTS trampolines that pop a target address from WRAM/DP
    let mut rts_watched: Vec<(u32, bool, u32, u8, u8, bool)> = Vec::new();
    let mut yield_helpers: HashSet<u32> = HashSet::new();
    let mut rti_pc_slots: BTreeSet<u32> = BTreeSet::new();
    for (key, (graph, _, _, _)) in summary_cache.iter() {
        let insns = graph.insns();
        for w in insns.windows(5) {
            let (i0, i1, i2, i3, i4) = (&w[0].insn, &w[1].insn, &w[2].insn, &w[3].insn, &w[4].insn);
            if i0.mnem == "LDA" && i0.m_flag == 1
                && matches!(i0.mode, Mode::Dp | Mode::Abs)
                && i1.mnem == "PHA"
                && i2.mnem == "LDA" && i2.m_flag == 1
                && matches!(i2.mode, Mode::Dp | Mode::Abs)
                && i3.mnem == "PHA"
                && i4.mnem == "RTS"
            {
                let hi = i0.operand & 0xFFFF;
                let lo = i2.operand & 0xFFFF;
                if lo < 0x2000 && hi == lo + 1 {
                    let bank = (i4.addr >> 16) & 0xFF;
                    let entry = (lo, i2.mode == Mode::Dp, bank, i4.m_flag & 1, i4.x_flag & 1, true);
                    if !rts_watched.contains(&entry) {
                        rts_watched.push(entry);
                    }
                }
            }
            // RTI coroutine-resume trampoline:
            //   LDA dp+2 (16-bit: PB:PC_hi) ; PHA ; LDA dp (16-bit: PC_lo:P) ; PHA ; RTI
            // The 16-bit resume PC lives at dp + 1; writers in any bank store it via STA dp+1.
            if i0.mnem == "LDA" && i0.m_flag == 0
                && matches!(i0.mode, Mode::Dp | Mode::Abs)
                && i1.mnem == "PHA"
                && i2.mnem == "LDA" && i2.m_flag == 0
                && matches!(i2.mode, Mode::Dp | Mode::Abs)
                && i3.mnem == "PHA"
                && i4.mnem == "RTI"
            {
                let hi = i0.operand & 0xFFFF;
                let lo = i2.operand & 0xFFFF;
                if lo < 0x2000 && hi == lo + 2 {
                    let pc_slot = lo + 1;
                    rti_pc_slots.insert(pc_slot);
                    let modes = watched_long.entry(pc_slot).or_default();
                    if !modes.contains(&(1u8, 1u8)) {
                        modes.push((1u8, 1u8));
                    }
                }
            }
            if i0.mnem == "PLA" && i0.m_flag == 1
                && i1.mnem == "STA" && matches!(i1.mode, Mode::Dp | Mode::Abs)
                && i2.mnem == "PLA" && i2.m_flag == 1
                && i3.mnem == "STA" && matches!(i3.mode, Mode::Dp | Mode::Abs)
                && i4.mnem == "RTS"
            {
                let lo = i1.operand & 0xFFFF;
                let hi = i3.operand & 0xFFFF;
                if lo < 0x2000 && hi == lo + 1 {
                    yield_helpers.insert(key.pc24 & 0xFFFFFF);
                }
            }
        }
        for w in insns.windows(3) {
            let (i0, i1, i2) = (&w[0].insn, &w[1].insn, &w[2].insn);
            if i0.mnem == "LDA" && i0.m_flag == 0
                && matches!(i0.mode, Mode::Dp | Mode::Abs)
                && i1.mnem == "PHA"
                && i2.mnem == "RTS"
            {
                let lo = i0.operand & 0xFFFF;
                if lo < 0x2000 {
                    let bank = (i2.addr >> 16) & 0xFF;
                    let entry = (lo, i0.mode == Mode::Dp, bank, i2.m_flag & 1, i2.x_flag & 1, true);
                    if !rts_watched.contains(&entry) {
                        rts_watched.push(entry);
                    }
                }
            }
            if i0.mnem == "PLA" && i0.m_flag == 0
                && i1.mnem == "STA" && matches!(i1.mode, Mode::Dp | Mode::Abs)
                && i2.mnem == "RTS"
            {
                let lo = i1.operand & 0xFFFF;
                if lo < 0x2000 {
                    yield_helpers.insert(key.pc24 & 0xFFFFFF);
                }
            }
            if ((i0.mnem == "PLX" && i1.mnem == "INX" && i2.mnem == "STX")
                || (i0.mnem == "PLY" && i1.mnem == "INY" && i2.mnem == "STY"))
                && i0.x_flag == 0
            {
                yield_helpers.insert(key.pc24 & 0xFFFFFF);
            }
        }
    }

    // Inline-24-bit-pointer JSL coroutine spawners / chainers:
    //   Caller: JSL helper ; .db ... ; .dl target24
    //   Helper: ... TSC ; TCD ; LDY #1 ; ... LDA [$dp],Y (16-bit) ; DEC A ; ... INY ; INY ; LDA [$dp],Y
    // Records (helper_pc24 -> inline byte offset of the 24-bit target after the 4-byte JSL).
    let mut inline_ptr24_trampolines: HashMap<u32, u32> = HashMap::new();
    for (key, (graph, _, _, _)) in summary_cache.iter() {
        let insns = graph.insns();
        let mut saw_tsc = false;
        let mut saw_tsc_tcd = false;
        let mut y_val: Option<u32> = None;
        let mut pending_pc16: Option<(u32, u32)> = None; // (dp, inline_off)
        let mut saw_dec_pc16: Option<(u32, u32)> = None; // (dp, inline_off)
        for decoded in insns {
            let insn = &decoded.insn;
            if insn.mnem == "TSC" {
                saw_tsc = true;
            } else if saw_tsc && insn.mnem == "TCD" {
                saw_tsc_tcd = true;
                saw_tsc = false;
            } else {
                saw_tsc = false;
            }
            if !saw_tsc_tcd {
                continue;
            }
            match (insn.mnem, insn.mode) {
                ("LDY", Mode::Imm) => y_val = Some(insn.operand & 0xFF),
                ("INY", _) => y_val = y_val.map(|v| v + 1),
                ("DEY", _) => y_val = y_val.map(|v| v.saturating_sub(1)),
                ("LDY" | "TAY" | "PLY", _) => y_val = None,
                ("LDA", Mode::IndirLy) if insn.m_flag == 0 => {
                    if let Some(y) = y_val {
                        if y >= 1 {
                            let dp = insn.operand & 0xFF;
                            if let Some((dec_dp, off)) = saw_dec_pc16 {
                                if dp == dec_dp && y == off + 3 {
                                    let pc = key.pc24 & 0xFFFFFF;
                                    inline_ptr24_trampolines.insert(pc, off);
                                    if !inline_args.contains_key(&pc) {
                                        noreturn_inline_ptr24.insert(pc);
                                    }
                                    if let Some(mirror) = mirror_pc24(mapping, pc) {
                                        inline_ptr24_trampolines.insert(mirror, off);
                                        if !inline_args.contains_key(&pc) && !inline_args.contains_key(&mirror) {
                                            noreturn_inline_ptr24.insert(mirror);
                                        }
                                    }
                                    break;
                                }
                            }
                            pending_pc16 = Some((dp, y - 1));
                        }
                    }
                }
                ("DEC", Mode::Acc | Mode::Imp) if insn.m_flag == 0 => {
                    if let Some(p) = pending_pc16.take() {
                        saw_dec_pc16 = Some(p);
                    }
                }
                _ => {
                    if pending_pc16.is_some() {
                        pending_pc16 = None;
                    }
                }
            }
        }
    }

    // Inline-pointer call trampolines:
    //   Caller: JSR tramp ; .dw target16
    //   Tramp:  ... PLX ; ... LDY $0001,X ; STY slot ; ... JSR helper (where helper does JMP (slot))
    //           (or LDA $0001,X ; STA slot)
    let mut inline_ptr_trampolines: HashMap<u32, u32> = HashMap::new();
    for (key, (graph, _, _, _)) in summary_cache.iter() {
        let insns = graph.insns();
        let mut saw_plx = false;
        let mut loaded_inline_reg: Option<char> = None;
        for decoded in insns {
            let insn = &decoded.insn;
            if insn.mnem == "PLX" && insn.x_flag == 0 {
                saw_plx = true;
            } else if saw_plx && insn.mode == Mode::AbsX && (insn.operand & 0xFFFF) == 1 {
                if insn.mnem == "LDY" && insn.x_flag == 0 {
                    loaded_inline_reg = Some('Y');
                } else if insn.mnem == "LDA" && insn.m_flag == 0 {
                    loaded_inline_reg = Some('A');
                }
            } else if let Some(reg) = loaded_inline_reg {
                if matches!(insn.mode, Mode::Dp | Mode::Abs)
                    && ((reg == 'Y' && insn.mnem == "STY" && insn.x_flag == 0)
                        || (reg == 'A' && insn.mnem == "STA" && insn.m_flag == 0))
                {
                    let slot = insn.operand & 0xFFFF;
                    if watched.contains_key(&slot) || scratch_watched.contains_key(&slot) {
                        inline_ptr_trampolines.insert(key.pc24 & 0xFFFFFF, slot);
                    }
                    loaded_inline_reg = None;
                }
            }
        }
    }

        // Propagate WRAM struct base pointers stored into vtable_watched slots:
    // e.g. LDX #$0072; STX $0072 where $0072 is used with JSR ($0002,X) -> watch $0074.
    if !vtable_watched.is_empty() {
        let mut extra_watched: Vec<(u32, (u32, u8, u8))> = Vec::new();
        for (graph, _, _, _) in summary_cache.values() {
            let mut lx: Option<u32> = None;
            let mut ly: Option<u32> = None;
            let mut la: Option<u32> = None;
            for decoded in graph.insns() {
                let insn = &decoded.insn;
                match (insn.mnem, insn.mode) {
                    ("LDX", Mode::Imm) if insn.x_flag == 0 => lx = Some(insn.operand & 0xFFFF),
                    ("LDY", Mode::Imm) if insn.x_flag == 0 => ly = Some(insn.operand & 0xFFFF),
                    ("LDA", Mode::Imm) if insn.m_flag == 0 => la = Some(insn.operand & 0xFFFF),
                    ("STX" | "STY" | "STA", Mode::Dp | Mode::Abs) => {
                        let dst = insn.operand & 0xFFFF;
                        let val_opt = match insn.mnem {
                            "STX" if insn.x_flag == 0 => lx,
                            "STY" if insn.x_flag == 0 => ly,
                            "STA" if insn.m_flag == 0 => la,
                            _ => None,
                        };
                        if let Some(wbase) = val_opt {
                            if wbase < 0x2000 {
                                if let Some(sites) = vtable_watched.get(&dst) {
                                    for &(bank, offset, m, x) in sites {
                                        let slot = wbase.wrapping_add(offset) & 0xFFFF;
                                        if slot < 0x2000 {
                                            extra_watched.push((slot, (bank, m, x)));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    ("JSR" | "JSL" | "RTS" | "RTL" | "RTI" | "JMP" | "BRA" | "BRL", _) => {
                        lx = None; ly = None; la = None;
                    }
                    _ => {}
                }
            }
        }
        for (slot, entry) in extra_watched {
            let list = watched.entry(slot).or_default();
            if !list.contains(&entry) {
                list.push(entry);
            }
        }
    }

    // Propagate RTI DP resume-PC slots across constant TCD object-struct bases
    // (e.g. LDA #$08DB; TCD or LDA #$08; XBA; LDA #$DB; TCD -> watch $08DB + pc_slot).
    if !rti_pc_slots.is_empty() {
        let mut tcd_bases: BTreeSet<u32> = BTreeSet::new();
        for (graph, _, _, _) in summary_cache.values() {
            let insns = graph.insns();
            for w in insns.windows(2) {
                let (i0, i1) = (&w[0].insn, &w[1].insn);
                if i0.mnem == "LDA" && i0.mode == Mode::Imm && i0.m_flag == 0 && i1.mnem == "TCD" {
                    let b = i0.operand & 0xFFFF;
                    if b > 0 && b < 0x2000 {
                        tcd_bases.insert(b);
                    }
                }
            }
            for w in insns.windows(4) {
                let (i0, i1, i2, i3) = (&w[0].insn, &w[1].insn, &w[2].insn, &w[3].insn);
                if i0.mnem == "LDA" && i0.mode == Mode::Imm && i0.m_flag == 1
                    && i1.mnem == "XBA"
                    && i2.mnem == "LDA" && i2.mode == Mode::Imm && i2.m_flag == 1
                    && i3.mnem == "TCD"
                {
                    let b = ((i0.operand & 0xFF) << 8) | (i2.operand & 0xFF);
                    if b > 0 && b < 0x2000 {
                        tcd_bases.insert(b);
                    }
                }
            }
        }
        let mut abs_slots: BTreeSet<u32> = BTreeSet::new();
        for &wbase in &tcd_bases {
            for &pc_slot in &rti_pc_slots {
                let slot = wbase.wrapping_add(pc_slot) & 0xFFFF;
                if slot < 0x2000 {
                    abs_slots.insert(slot);
                }
            }
        }
        if !abs_slots.is_empty() {
            // Collect every bank that writes directly to each abs_slot (16-bit or 8-bit),
            // plus any immediate PB bank byte written to abs_slot + 2 (cross-bank RTI init).
            let mut slot_banks: HashMap<u32, BTreeSet<u32>> = HashMap::new();
            for (graph, _, _, _) in summary_cache.values() {
                let mut imm8: Option<u32> = None;
                for decoded in graph.insns() {
                    let insn = &decoded.insn;
                    if insn.mnem == "LDA" && insn.mode == Mode::Imm && insn.m_flag == 1 {
                        imm8 = Some(insn.operand & 0xFF);
                        continue;
                    }
                    if matches!(insn.mnem, "STA" | "STX" | "STY")
                        && matches!(insn.mode, Mode::Abs | Mode::Dp)
                    {
                        let dst = insn.operand & 0xFFFF;
                        if abs_slots.contains(&dst) {
                            let b = (insn.addr >> 16) & 0xFF;
                            slot_banks.entry(dst).or_default().insert(b);
                        }
                        if insn.mnem == "STA" && insn.m_flag == 1 {
                            if let Some(pb) = imm8 {
                                let base = dst.wrapping_sub(2);
                                if abs_slots.contains(&base) && (pb >= 0x80 || pb < 0x40) {
                                    slot_banks.entry(base).or_default().insert(pb);
                                }
                            }
                        }
                    } else if !matches!(insn.mnem, "REP" | "SEP" | "NOP" | "STZ" | "LDX" | "LDY" | "TAX" | "TAY" | "INX" | "INY" | "DEX" | "DEY") {
                        imm8 = None;
                    }
                }
            }
            for (slot, banks) in slot_banks {
                let list = watched.entry(slot).or_default();
                for b in banks {
                    let entry = (b, 1u8, 1u8);
                    if !list.contains(&entry) {
                        list.push(entry);
                    }
                }
            }
        }
    }

    // 8-bit X/Y coroutine-start helpers:
    //   STX tmp_lo ; STY tmp_hi ; ... LDA tmp_lo ; STA slot(,X) ; LDA tmp_hi ; STA slot+1(,X)
    // where `slot` is an RTI resume-PC slot (dp, or object-struct base + dp).
    // Callers pass the start address as LDX #lo ; LDY #hi before JSR/JSL helper.
    let mut code_banks: BTreeSet<u32> = BTreeSet::new();
    for key in summary_cache.keys() {
        code_banks.insert((key.pc24 >> 16) & 0xFF);
    }
    for &pc in inputs.entries.keys() {
        code_banks.insert((pc >> 16) & 0xFF);
    }
    let mut xy_pair_helpers: HashSet<u32> = HashSet::new();
    if !rti_pc_slots.is_empty() {
        let mut slot_set: BTreeSet<u32> = rti_pc_slots.iter().copied().collect();
        for (graph, _, _, _) in summary_cache.values() {
            let insns = graph.insns();
            for w in insns.windows(2) {
                let (i0, i1) = (&w[0].insn, &w[1].insn);
                if i0.mnem == "LDA" && i0.mode == Mode::Imm && i0.m_flag == 0 && i1.mnem == "TCD" {
                    let b = i0.operand & 0xFFFF;
                    if b > 0 && b < 0x2000 {
                        for &pc_slot in &rti_pc_slots { slot_set.insert(b.wrapping_add(pc_slot) & 0xFFFF); }
                    }
                }
            }
            for w in insns.windows(4) {
                let (i0, i1, i2, i3) = (&w[0].insn, &w[1].insn, &w[2].insn, &w[3].insn);
                if i0.mnem == "LDA" && i0.mode == Mode::Imm && i0.m_flag == 1
                    && i1.mnem == "XBA"
                    && i2.mnem == "LDA" && i2.mode == Mode::Imm && i2.m_flag == 1
                    && i3.mnem == "TCD"
                {
                    let b = ((i0.operand & 0xFF) << 8) | (i2.operand & 0xFF);
                    if b > 0 && b < 0x2000 {
                        for &pc_slot in &rti_pc_slots { slot_set.insert(b.wrapping_add(pc_slot) & 0xFFFF); }
                    }
                }
            }
        }
        for (key, (graph, _, _, _)) in summary_cache.iter() {
            let insns = graph.insns();
            let mut x_tmp: Option<u32> = None;
            let mut y_tmp: Option<u32> = None;
            for decoded in insns {
                let insn = &decoded.insn;
                if insn.mnem == "STX" && insn.x_flag == 1 && matches!(insn.mode, Mode::Dp | Mode::Abs) {
                    x_tmp = Some(insn.operand & 0xFFFF);
                } else if insn.mnem == "STY" && insn.x_flag == 1 && matches!(insn.mode, Mode::Dp | Mode::Abs) {
                    y_tmp = Some(insn.operand & 0xFFFF);
                }
            }
            let (Some(xt), Some(yt)) = (x_tmp, y_tmp) else { continue };
            let mut lo_slot: Option<u32> = None;
            let mut pending_load: Option<u32> = None;
            for decoded in insns {
                let insn = &decoded.insn;
                if insn.mnem == "LDA" && insn.m_flag == 1 && matches!(insn.mode, Mode::Dp | Mode::Abs) {
                    pending_load = Some(insn.operand & 0xFFFF);
                    continue;
                }
                if insn.mnem == "STA" && insn.m_flag == 1
                    && matches!(insn.mode, Mode::Dp | Mode::DpX | Mode::Abs | Mode::AbsX | Mode::AbsY)
                {
                    let dst = insn.operand & 0xFFFF;
                    if pending_load == Some(xt) && slot_set.contains(&dst) {
                        lo_slot = Some(dst);
                        pending_load = None;
                        continue;
                    }
                    if pending_load == Some(yt) && lo_slot.is_some_and(|lo| dst == ((lo + 1) & 0xFFFF)) {
                        xy_pair_helpers.insert(key.pc24 & 0xFFFFFF);
                        if let Some(m) = mirror_pc24(mapping, key.pc24 & 0xFFFFFF) {
                            xy_pair_helpers.insert(m);
                        }
                        break;
                    }
                }
                if !matches!(insn.mnem, "REP" | "SEP" | "NOP" | "LDX" | "LDY" | "TAX" | "TAY") {
                    pending_load = None;
                }
            }
        }
    }

    if watched.is_empty()
        && watched_long.is_empty()
        && vtable_watched.is_empty()
        && reg_trampolines.is_empty()
        && rts_watched.is_empty()
        && yield_helpers.is_empty()
        && inline_ptr24_trampolines.is_empty()
    {
        return found;
    }

    let mut store_helpers: HashMap<u32, Vec<u32>> = HashMap::new();
    for (key, (graph, _, _, _)) in summary_cache.iter() {
        for decoded in graph.insns() {
            let insn = &decoded.insn;
            if insn.mnem == "STA"
                && insn.m_flag == 0
                && matches!(insn.mode, Mode::Dp | Mode::DpX | Mode::DpY | Mode::Abs | Mode::AbsX | Mode::AbsY)
            {
                let dst = insn.operand & 0xFFFF;
                if watched.contains_key(&dst) || watched_long.contains_key(&dst) || vtable_watched.contains_key(&dst) {
                    let list = store_helpers.entry(key.pc24 & 0xFFFFFF).or_default();
                    if !list.contains(&dst) {
                        list.push(dst);
                    }
                }
            }
        }
    }

    let emit_vtable_targets = |dst: u32, val: u32, found: &mut BTreeSet<VariantKey>| -> bool {
        let mut any = false;
        if let Some(sites) = vtable_watched.get(&dst) {
            for &(bank, offset, m, x) in sites {
                if walk_vtable(bank, val.wrapping_add(offset) & 0xFFFF, m, x, found) {
                    any = true;
                }
            }
        }
        any
    };

    let emit_table_into_slot = |dst: u32, tbl_bank: u32, tbl_addr: u32, found: &mut BTreeSet<VariantKey>| {
        let has_vt = vtable_watched.contains_key(&dst);
        let has_w = watched.contains_key(&dst);
        let has_wl = watched_long.contains_key(&dst);
        if !has_vt && !has_w && !has_wl {
            return;
        }
        for i in 0..64u32 {
            let entry_addr = tbl_addr.wrapping_add(i * 2) & 0xFFFF;
            let (Some(lo), Some(hi)) = (
                rom_byte(rom, mapping, tbl_bank, entry_addr),
                rom_byte(rom, mapping, tbl_bank, entry_addr.wrapping_add(1) & 0xFFFF),
            ) else {
                break;
            };
            let val = ((hi as u32) << 8) | (lo as u32);
            if val < 0x8000 {
                break;
            }
            let mut any_valid = false;
            if let Some(sites) = watched.get(&dst) {
                for &(bank, m, x) in sites {
                    let cand = VariantKey::new((bank << 16) | val, m, x);
                    if target_is_code(cand, inputs, rom, mapping) {
                        found.insert(cand);
                        any_valid = true;
                    }
                }
            }
            if let Some(modes) = watched_long.get(&dst) {
                for &(m, x) in modes {
                    let cand = VariantKey::new((tbl_bank << 16) | val, m, x);
                    if target_is_code(cand, inputs, rom, mapping) {
                        found.insert(cand);
                        any_valid = true;
                    }
                }
            }
            if emit_vtable_targets(dst, val, found) {
                any_valid = true;
            }
            if !any_valid {
                break;
            }
        }
    };

    for (graph, _, _, _) in summary_cache.values() {
        let insns = graph.insns();
        let mut last_imm16: Option<u32> = None;
        let mut last_imm8: Option<u32> = None;
        let mut last_rom_table: Option<(u32, u32)> = None;
        let mut last_x_imm16: Option<u32> = None;
        let mut last_y_imm16: Option<u32> = None;
        let mut last_x_imm8: Option<u8> = None;
        let mut last_y_imm8: Option<u8> = None;
        let mut byte_writes: HashMap<u32, u8> = HashMap::new();
        for decoded in insns {
            let insn = &decoded.insn;
            match (insn.mnem, insn.mode) {
                ("JSR" | "JSL", Mode::Abs | Mode::Long) => {
                    let callee = if insn.mnem == "JSL" {
                        insn.operand & 0xFFFFFF
                    } else {
                        (insn.addr & 0xFF0000) | (insn.operand & 0xFFFF)
                    };
                    if insn.mnem == "JSR" && insn.mode == Mode::Abs {
                        if let Some(&slot) = inline_ptr_trampolines.get(&callee) {
                            let bank = (insn.addr >> 16) & 0xFF;
                            let ptr_addr = insn.addr.wrapping_add(3) & 0xFFFF;
                            if let (Some(lo), Some(hi)) = (
                                rom_byte(rom, mapping, bank, ptr_addr),
                                rom_byte(rom, mapping, bank, ptr_addr.wrapping_add(1) & 0xFFFF),
                            ) {
                                let target16 = ((hi as u32) << 8) | (lo as u32);
                                if target16 >= 0x8000 {
                                    for map in [&watched, &scratch_watched] {
                                        if let Some(sites) = map.get(&slot) {
                                            for &(sbank, m, x) in sites {
                                                if sbank == bank {
                                                    let cand = VariantKey::new((bank << 16) | target16, m, x);
                                                    if target_is_code(cand, inputs, rom, mapping) {
                                                        found.insert(cand);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                                        if insn.mnem == "JSL" && insn.mode == Mode::Long {
                        if let Some(&off) = inline_ptr24_trampolines.get(&callee) {
                            let bank = (insn.addr >> 16) & 0xFF;
                            let base = insn.addr.wrapping_add(4 + off) & 0xFFFF;
                            if let (Some(lo), Some(hi), Some(tb)) = (
                                rom_byte(rom, mapping, bank, base),
                                rom_byte(rom, mapping, bank, base.wrapping_add(1) & 0xFFFF),
                                rom_byte(rom, mapping, bank, base.wrapping_add(2) & 0xFFFF),
                            ) {
                                let target24 = ((tb as u32) << 16) | ((hi as u32) << 8) | (lo as u32);
                                if (target24 & 0xFFFF) >= 0x8000 {
                                    for (m, x) in [(1u8, 1u8), (insn.m_flag & 1, insn.x_flag & 1)] {
                                        let cand = VariantKey::new(target24, m, x);
                                        if target_is_code(cand, inputs, rom, mapping) {
                                            found.insert(cand);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if insn.mnem == "JSR" && insn.mode == Mode::Abs && yield_helpers.contains(&callee) {
                        let resume_pc = (insn.addr & 0xFF0000) | (insn.addr.wrapping_add(3) & 0xFFFF);
                        let cand = VariantKey::new(resume_pc, insn.m_flag & 1, insn.x_flag & 1);
                        if target_is_code(cand, inputs, rom, mapping) {
                            found.insert(cand);
                        }
                    }
                    if let Some(val) = last_x_imm16 {
                        if val >= 0x8000 {
                            if let Some(tramps) = x_vtable_trampolines.get(&callee) {
                                for &(disp, bank, m, x) in tramps {
                                    walk_vtable(bank, val.wrapping_add(disp) & 0xFFFF, m, x, &mut found);
                                }
                            }
                        }
                    }
                    if xy_pair_helpers.contains(&callee) {
                        if let (Some(lo), Some(hi)) = (last_x_imm8, last_y_imm8) {
                            let val = ((hi as u32) << 8) | (lo as u32);
                            if val >= 0x8000 {
                                let bank = (insn.addr >> 16) & 0xFF;
                                for (m, x) in [(1u8, 1u8), (insn.m_flag & 1, insn.x_flag & 1)] {
                                    let cand = VariantKey::new((bank << 16) | val, m, x);
                                    if target_is_code(cand, inputs, rom, mapping) {
                                        found.insert(cand);
                                    }
                                    if let Some(mp) = mirror_pc24(mapping, (bank << 16) | val) {
                                        let mc = VariantKey::new(mp, m, x);
                                        if target_is_code(mc, inputs, rom, mapping) {
                                            found.insert(mc);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(tramps) = reg_trampolines.get(&callee) {
                        for &(reg, bank, m, x) in tramps {
                            let val_opt = match reg {
                                'A' => last_imm16,
                                'X' => last_x_imm16,
                                'Y' => last_y_imm16,
                                _ => None,
                            };
                            if let Some(val) = val_opt {
                                if val >= 0x8000 {
                                    let cand = VariantKey::new((bank << 16) | val, m, x);
                                    if target_is_code(cand, inputs, rom, mapping) {
                                        found.insert(cand);
                                    }
                                }
                            }
                        }
                    }
                    if let Some(val) = last_imm16 {
                        if val >= 0x8000 {
                            if let Some(dsts) = store_helpers.get(&callee) {
                                let store_bank = (insn.addr >> 16) & 0xFF;
                                for &dst in dsts {
                                    if let Some(sites) = watched.get(&dst) {
                                        for &(bank, m, x) in sites {
                                            let cand = VariantKey::new((bank << 16) | val, m, x);
                                            if target_is_code(cand, inputs, rom, mapping) {
                                                found.insert(cand);
                                            }
                                        }
                                    }
                                    if let Some(modes) = watched_long.get(&dst) {
                                        for &(m, x) in modes {
                                            let cand = VariantKey::new((store_bank << 16) | val, m, x);
                                            if target_is_code(cand, inputs, rom, mapping) {
                                                found.insert(cand);
                                            }
                                        }
                                    }
                                    emit_vtable_targets(dst, val, &mut found);
                                }
                            }
                        }
                    }
                    if let Some((tb, ta)) = last_rom_table {
                        if let Some(dsts) = store_helpers.get(&callee) {
                            for &dst in dsts {
                                emit_table_into_slot(dst, tb, ta, &mut found);
                            }
                        }
                    }
                    last_imm16 = None;
                    last_imm8 = None;
                    last_rom_table = None;
                    last_x_imm16 = None;
                    last_y_imm16 = None;
                }
                ("LDA", Mode::Imm) => {
                    last_rom_table = None;
                    if insn.m_flag == 0 {
                        last_imm16 = Some(insn.operand & 0xFFFF);
                        last_imm8 = None;
                    } else {
                        last_imm8 = Some(insn.operand & 0xFF);
                        last_imm16 = None;
                    }
                }
                ("LDA", Mode::AbsX | Mode::AbsY) if insn.m_flag == 0 => {
                    let tbl = insn.operand & 0xFFFF;
                    last_imm16 = None;
                    last_imm8 = None;
                    last_rom_table = if tbl >= 0x8000 {
                        Some(((insn.addr >> 16) & 0xFF, tbl))
                    } else {
                        None
                    };
                }
                ("LDX", Mode::Imm) if insn.x_flag == 1 => {
                    last_x_imm8 = Some((insn.operand & 0xFF) as u8);
                }
                ("LDX", Mode::Imm) => {
                    last_x_imm16 = if insn.x_flag == 0 { Some(insn.operand & 0xFFFF) } else { None };
                }
                ("LDX", Mode::Abs) if insn.x_flag == 0 => {
                    let op = insn.operand & 0xFFFF;
                    let bank = (insn.addr >> 16) & 0xFF;
                    last_x_imm16 = if op >= 0x8000 {
                        match (rom_byte(rom, mapping, bank, op), rom_byte(rom, mapping, bank, op.wrapping_add(1) & 0xFFFF)) {
                            (Some(lo), Some(hi)) => Some(((hi as u32) << 8) | (lo as u32)),
                            _ => None,
                        }
                    } else {
                        None
                    };
                }
                ("LDY", Mode::Imm) if insn.x_flag == 1 => {
                    last_y_imm8 = Some((insn.operand & 0xFF) as u8);
                }
                ("LDY", Mode::Imm) => {
                    last_y_imm16 = if insn.x_flag == 0 { Some(insn.operand & 0xFFFF) } else { None };
                }
                ("STX" | "STY", Mode::Dp | Mode::DpX | Mode::DpY | Mode::Abs | Mode::AbsX | Mode::AbsY) if insn.x_flag == 0 => {
                    let dst = insn.operand & 0xFFFF;
                    let val_opt = if insn.mnem == "STX" { last_x_imm16 } else { last_y_imm16 };
                    if let Some(val) = val_opt {
                        if val >= 0x8000 {
                            let store_bank = (insn.addr >> 16) & 0xFF;
                            if let Some(sites) = watched.get(&dst) {
                                for &(bank, m, x) in sites {
                                    let cand = VariantKey::new((bank << 16) | val, m, x);
                                    if target_is_code(cand, inputs, rom, mapping) {
                                        found.insert(cand);
                                    }
                                }
                            }
                            if let Some(modes) = watched_long.get(&dst) {
                                for &(m, x) in modes {
                                    let cand = VariantKey::new((store_bank << 16) | val, m, x);
                                    if target_is_code(cand, inputs, rom, mapping) {
                                        found.insert(cand);
                                    }
                                }
                            }
                            emit_vtable_targets(dst, val, &mut found);
                        }
                    }
                }
                ("STA", Mode::Dp | Mode::DpX | Mode::DpY | Mode::Abs | Mode::AbsX | Mode::AbsY) => {
                    let dst = insn.operand & 0xFFFF;
                    if insn.m_flag == 0 {
                        if let Some((tb, ta)) = last_rom_table {
                            emit_table_into_slot(dst, tb, ta, &mut found);
                        }
                        if let Some(val) = last_imm16 {
                            if val >= 0x8000 {
                                let store_bank = (insn.addr >> 16) & 0xFF;
                                if let Some(sites) = watched.get(&dst) {
                                    for &(bank, m, x) in sites {
                                        let cand = VariantKey::new((bank << 16) | val, m, x);
                                        if target_is_code(cand, inputs, rom, mapping) {
                                            found.insert(cand);
                                        }
                                    }
                                }
                                if let Some(modes) = watched_long.get(&dst) {
                                    for &(m, x) in modes {
                                        let cand = VariantKey::new((store_bank << 16) | val, m, x);
                                        if target_is_code(cand, inputs, rom, mapping) {
                                            found.insert(cand);
                                        }
                                    }
                                }
                                emit_vtable_targets(dst, val, &mut found);
                                for &(slot, is_dp, bank, m, x, add_one) in &rts_watched {
                                    if store_bank == bank
                                        && (dst == slot || (is_dp && slot < 0x10 && dst < 0x2000 && (dst & 0x0F) == slot))
                                    {
                                        let target16 = if add_one { val.wrapping_add(1) & 0xFFFF } else { val };
                                        if target16 >= 0x8000 {
                                            let cand = VariantKey::new((bank << 16) | target16, m, x);
                                            if target_is_code(cand, inputs, rom, mapping) {
                                                found.insert(cand);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else if let Some(val8) = last_imm8 {
                        byte_writes.insert(dst, val8 as u8);
                        for base in [dst, dst.wrapping_sub(1), dst.wrapping_sub(2)] {
                            if let (Some(&lo), Some(&hi)) =
                                (byte_writes.get(&base), byte_writes.get(&(base + 1)))
                            {
                                let val = ((hi as u32) << 8) | (lo as u32);
                                if val >= 0x8000 {
                                    let store_bank = (insn.addr >> 16) & 0xFF;
                                    if let Some(sites) = watched.get(&base) {
                                        for &(bank, m, x) in sites {
                                            let cand = VariantKey::new((bank << 16) | val, m, x);
                                            if target_is_code(cand, inputs, rom, mapping) {
                                                found.insert(cand);
                                            }
                                        }
                                    }
                                    if let Some(modes) = watched_long.get(&base) {
                                        let explicit_pb = byte_writes.get(&(base + 2)).map(|&b| b as u32);
                                        let pb = explicit_pb.unwrap_or(store_bank);
                                        for &(m, x) in modes {
                                            let cand = VariantKey::new((pb << 16) | val, m, x);
                                            if target_is_code(cand, inputs, rom, mapping) {
                                                found.insert(cand);
                                            }
                                            // RTI resume slots carry their own PB byte, which a
                                            // 16-bit PC store need not rewrite. When this store
                                            // does not set the PB, the resume bank can be any
                                            // program bank, so offer the pointer in every ROM bank.
                                            if explicit_pb.is_none() && rti_pc_slots.contains(&base) {
                                                // Only banks that already host lifted code
                                                // (banks owning decoded functions or entries).
                                                for &b in code_banks.iter() {
                                                    if b == pb {
                                                        continue;
                                                    }
                                                    let c2 = VariantKey::new((b << 16) | val, m, x);
                                                    if target_is_code(c2, inputs, rom, mapping) {
                                                        found.insert(c2);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    emit_vtable_targets(base, val, &mut found);
                                    for &(slot, is_dp, bank, m, x, add_one) in &rts_watched {
                                        if store_bank == bank
                                            && (base == slot || (is_dp && slot < 0x10 && base < 0x2000 && (base & 0x0F) == slot))
                                        {
                                            let target16 = if add_one { val.wrapping_add(1) & 0xFFFF } else { val };
                                            if target16 >= 0x8000 {
                                                let cand = VariantKey::new((bank << 16) | target16, m, x);
                                                if target_is_code(cand, inputs, rom, mapping) {
                                                    found.insert(cand);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                ("JSR" | "JSL" | "RTS" | "RTL" | "RTI" | "JMP" | "BRA" | "BRL", _) => {
                    last_imm16 = None;
                    last_imm8 = None;
                    last_rom_table = None;
                    last_x_imm16 = None;
                    last_y_imm16 = None;
                    last_x_imm8 = None;
                    last_y_imm8 = None;
                    byte_writes.clear();
                }
                _ => {
                    if !matches!(insn.mnem, "REP" | "SEP" | "NOP" | "STZ" | "LDX" | "LDY" | "TAX" | "TAY" | "INX" | "INY" | "DEX" | "DEY") {
                        last_imm16 = None;
                        last_imm8 = None;
                        last_rom_table = None;
                    }
                    if matches!(insn.mnem, "LDX" | "TAX" | "TYX" | "TSX" | "PLX" | "INX" | "DEX") {
                        last_x_imm16 = None;
                    }
                    if matches!(insn.mnem, "LDY" | "TAY" | "TXY" | "PLY" | "INY" | "DEY") {
                        last_y_imm16 = None;
                    }
                }
            }
        }
    }
    found
}

#[cfg(test)]
fn analyze(
    inputs: &Inputs,
    rom: &[u8],
    max_insns: usize,
    max_nodes: usize,
) -> Result<
    (
        BTreeMap<VariantKey, NodeSummary>,
        HashMap<(u32, u8, u8), (u8, u8)>,
        HashMap<(u32, u8, u8), Vec<(u8, u8)>>,
        HashMap<u32, String>,
        HashMap<u32, i32>,
    ),
    String,
> {
    analyze_certified(inputs, rom, max_insns, max_nodes, None)
}

fn analyze_certified(
    inputs: &Inputs,
    rom: &[u8],
    max_insns: usize,
    max_nodes: usize,
    certificate_path: Option<&Path>,
) -> Result<
    (
        BTreeMap<VariantKey, NodeSummary>,
        HashMap<(u32, u8, u8), (u8, u8)>,
        HashMap<(u32, u8, u8), Vec<(u8, u8)>>,
        HashMap<u32, String>,
        HashMap<u32, i32>,
    ),
    String,
> {
    let mapping = detect_rom_mapping(&rom[..inputs.rom_image_size]);
    let mut active_exact = inputs.declared_exit_modes.clone();
    let mut active_sets: HashMap<(u32, u8, u8), Vec<(u8, u8)>> = inputs.declared_exit_sets.clone();
    let mut unstable_exact = HashSet::new();
    let mut unstable_sets = HashSet::new();
    let mut poisoned = HashSet::new();
    let mut helpers: HashMap<u32, String> = HashMap::new();
    let mut inline_args = inputs.inline_skip.clone();
    let mut inline_arg_probes = HashSet::new();
    let mut extra_roots: BTreeSet<VariantKey> = BTreeSet::new();
    let mut cache = DecodeCache::new();
    let mut summary_cache: HashMap<
        VariantKey,
        (
            Arc<FunctionDecodeGraph>,
            Vec<(u32, u32, u8, u8)>,
            bool,
            NodeSummary,
        ),
    > = HashMap::new();
    let mut round_log = std::env::var("SNESRECOMP_NATIVE_ROUND_LOG")
        .ok()
        .map(|path| fs::File::create(path).expect("create analysis round log"));
    for _round in 1..=128 {
        let mut pending = inputs.roots.clone();
        pending.extend(extra_roots.iter().copied());
        let mut nodes = BTreeMap::new();
        let mut round_exact = BTreeMap::new();
        let mut round_sets = BTreeMap::new();
        let mut round_equations = BTreeMap::new();
        let before_poisoned = poisoned.clone();
        let before_helpers = helpers.clone();
        let before_inline_args = inline_args.clone();

        while let Some(key) = pending.pop_first() {
            if nodes.contains_key(&key) {
                continue;
            }
            if nodes.len() >= max_nodes {
                return Err(format!("program analysis exceeded max_nodes={max_nodes}"));
            }
            let bank = (key.pc24 >> 16) & 0xFF;
            let pc = key.pc24 & 0xFFFF;
            let mirror = mirror_bank(mapping, bank);
            let cfg = inputs
                .cfg_index
                .get(&bank)
                .or_else(|| mirror.and_then(|m| inputs.cfg_index.get(&m)))
                .map(|&i| &inputs.cfgs[i]);
            let entry = inputs
                .entries
                .get(&key.pc24)
                .or_else(|| mirror_pc24(mapping, key.pc24).and_then(|p| inputs.entries.get(&p)));
            let end = entry.and_then(|entry| entry.end);
            let mut siblings = inputs
                .sibling_entries
                .get(&bank)
                .or_else(|| mirror.and_then(|m| inputs.sibling_entries.get(&m)))
                .cloned()
                .unwrap_or_default();
            siblings.remove(&pc);
            let hle_pcs = inputs
                .hle_entries
                .get(&bank)
                .or_else(|| mirror.and_then(|m| inputs.hle_entries.get(&m)));
            let inline_loops = cfg.map(|cfg| &cfg.inline_dispatch_loops);
            let env = DecodeEnv {
                rom_mapping: mapping,
                rom_image_size: Some(inputs.rom_image_size),
                max_insns: Some(max_insns),
                dispatch_helpers: Some(&helpers),
                indirect_dispatch: Some(&inputs.indirect_dispatch),
                hle_dispatch: Some(&inputs.hle_dispatch),
                authority_bytes: Some(&inputs.authority_bytes),
                authority_data: Some(&inputs.authority_data),
                data_regions: Some(&inputs.data_regions),
                callee_exit_mx: Some(&active_exact),
                callee_exit_mx_modes: Some(&active_sets),
                sibling_entry_pcs: Some(&siblings),
                hle_entry_pcs: hle_pcs,
                callee_inline_skip: Some(&inline_args),
                callee_stack_args: Some(&inputs.stack_args),
                inline_dispatch_loop_pcs: inline_loops,
                terminal_jsr_sites: Some(&inputs.terminal_jsr_sites),
                live_operand_sites: Some(&inputs.live_operand_sites),
                mod_hook_sites: Some(&inputs.mod_hook_sites),
                mod_hook_target_sites: Some(&inputs.mod_hook_target_sites),
                brk_rti_sites: Some(&inputs.brk_rti_sites),
                global_inline_skip: Some(&inline_args),
                stop_on_unknown_callee_exit: true,
                reloc_regions: Some(&inputs.reloc_regions),
                ..Default::default()
            };
            let decoded = catch_unwind(AssertUnwindSafe(|| {
                cache.get_or_decode_local(rom, bank, pc, key.m, key.x, end, &env)
            }));
            let Ok(mut graph) = decoded else {
                nodes.insert(
                    key,
                    NodeSummary {
                        key,
                        disposition: "lle_only",
                        instruction_count: 0,
                        min_pc24: key.pc24,
                        max_pc24: key.pc24,
                        demands: Vec::new(),
                        reasons: vec!["decode_budget_exhausted".to_string()],
                    },
                );
                continue;
            };
            // A directly self-recursive function cannot obtain its own exit
            // fact from the outer rounds.  Bootstrap the SCC locally from
            // concrete non-recursive return paths; the M/X lattice has only
            // four elements, so six iterations is a conservative bound.
            let self_keys: HashSet<(u32, u8, u8)> = [
                Some((key.pc24, key.m, key.x)),
                mirror_pc24(mapping, key.pc24).map(|pc24| (pc24, key.m, key.x)),
            ]
            .into_iter()
            .flatten()
            .collect();
            if !graph.unknown_callee_exit_sites.is_empty()
                && graph
                    .unknown_callee_exit_sites
                    .iter()
                    .all(|&(_, target, m, x)| self_keys.contains(&(target, m, x)))
            {
                let mut overlay_exact = active_exact.clone();
                let mut overlay_sets = active_sets.clone();
                let mut previous: Option<Vec<(u8, u8)>> = None;
                for _ in 0..6 {
                    let Some(mut modes) = analyze_function_exit_mx_modes_with_sets(
                        &graph,
                        Some(&overlay_exact),
                        Some(&overlay_sets),
                    ) else {
                        break;
                    };
                    modes.sort();
                    modes.dedup();
                    if previous.as_ref() == Some(&modes) {
                        break;
                    }
                    previous = Some(modes.clone());
                    for self_key in &self_keys {
                        overlay_exact.remove(self_key);
                        overlay_sets.remove(self_key);
                        if modes.len() == 1 {
                            overlay_exact.insert(*self_key, modes[0]);
                        } else {
                            overlay_sets.insert(*self_key, modes.clone());
                        }
                    }
                    let self_env = DecodeEnv {
                        callee_exit_mx: Some(&overlay_exact),
                        callee_exit_mx_modes: Some(&overlay_sets),
                        ..env.clone()
                    };
                    let candidate = catch_unwind(AssertUnwindSafe(|| {
                        decode_function(rom, bank, pc, key.m, key.x, end, &self_env)
                    }));
                    let Ok(candidate) = candidate else {
                        break;
                    };
                    if candidate
                        .unknown_callee_exit_sites
                        .iter()
                        .any(|&(_, target, m, x)| !self_keys.contains(&(target, m, x)))
                    {
                        break;
                    }
                    graph = Arc::new(candidate);
                }
            }
            let additions =
                discover_helpers(&graph, rom, mapping, &helpers, &inputs.mod_hook_barrier);
            if !additions.is_empty() {
                helpers.extend(additions);
                cache = DecodeCache::new();
                summary_cache.clear();
                pending.insert(key);
                continue;
            }
            let inline_additions = discover_inline_args(
                &graph,
                key.pc24,
                rom,
                mapping,
                &inline_args,
                &mut inline_arg_probes,
                &inputs.mod_hook_barrier,
            );
            if !inline_additions.is_empty() {
                inline_args.extend(inline_additions);
                cache = DecodeCache::new();
                summary_cache.clear();
                pending.insert(key);
                continue;
            }
            let unstable = unstable_exact.contains(&(key.pc24, key.m, key.x));
            let relevant_unknown: Vec<_> = graph
                .unknown_callee_exit_sites
                .iter()
                .copied()
                .filter(|&(_, target, m, x)| {
                    !poisoned.contains(&(target, m, x))
                        && mirror_pc24(mapping, target)
                            .map(|p| !poisoned.contains(&(p, m, x)))
                            .unwrap_or(true)
                })
                .collect();
            let summary = match summary_cache.get(&key) {
                Some((cached_graph, cached_unknown, cached_unstable, summary))
                    if Arc::ptr_eq(cached_graph, &graph)
                        && cached_unknown == &relevant_unknown
                        && *cached_unstable == unstable =>
                {
                    summary.clone()
                }
                _ => {
                    let summary = summarize(key, &graph, inputs, rom, mapping, &poisoned, unstable);
                    summary_cache.insert(
                        key,
                        (
                            graph.clone(),
                            relevant_unknown.clone(),
                            unstable,
                            summary.clone(),
                        ),
                    );
                    summary
                }
            };
            if summary
                .reasons
                .iter()
                .any(|reason| reason == "structural_poison")
            {
                poisoned.insert((key.pc24, key.m, key.x));
            }

            let analysis_unknown = !graph.unknown_callee_exit_sites.is_empty();
            let structural_poison = summary
                .reasons
                .iter()
                .any(|reason| reason == "structural_poison");
            let fact_key = (key.pc24, key.m, key.x);
            let graph_has_poison = false;
            let graph_has_dynamic_unknown = !graph.unresolved_indirects.is_empty()
                || !graph.suppressed_indirect_calls.is_empty();
            if !structural_poison && !graph_has_poison && !graph_has_dynamic_unknown {
                if !analysis_unknown {
                    let (local_modes, dependencies) = function_exit_mx_equation(&graph);
                    round_equations.insert(
                        key,
                        ExitEquation {
                            local_modes: local_modes.into_iter().collect(),
                            dependencies: dependencies.into_iter().collect(),
                            assumptions: BTreeSet::new(),
                            noreturn_requirements: truncated_noreturn_requirements(&graph),
                        },
                    );
                } else {
                    let probe_env = DecodeEnv {
                        stop_on_unknown_callee_exit: false,
                        ..env.clone()
                    };
                    let probe = catch_unwind(AssertUnwindSafe(|| {
                        decode_function(rom, bank, pc, key.m, key.x, end, &probe_env)
                    }));
                    if let Ok(probe) = probe {
                        let probe_has_poison = false;
                        if !probe_has_poison && !probe.authority_conflict {
                            let (local_modes, dependencies) = function_exit_mx_equation(&probe);
                            let assumptions = graph
                                .unknown_callee_exit_sites
                                .iter()
                                .map(|&(_, target, m, x)| {
                                    ((target & 0xFFFFFF, m & 1, x & 1), m & 1, x & 1)
                                })
                                .collect();
                            round_equations.insert(
                                key,
                                ExitEquation {
                                    local_modes: local_modes.into_iter().collect(),
                                    dependencies: dependencies.into_iter().collect(),
                                    assumptions,
                                    noreturn_requirements: truncated_noreturn_requirements(&probe),
                                },
                            );
                        }
                    }
                }
            }
            if !analysis_unknown
                && !structural_poison
                && !unstable_exact.contains(&fact_key)
                && !inputs.declared_exit_modes.contains_key(&fact_key)
            {
                let (m, x) = analyze_function_exit_mx(&graph, Some(&active_exact));
                if let (Some(m), Some(x)) = (m, x) {
                    round_exact.insert(fact_key, (m & 1, x & 1));
                } else if !unstable_sets.contains(&fact_key) {
                    if let Some(mut modes) = analyze_function_exit_mx_modes_with_sets(
                        &graph,
                        Some(&active_exact),
                        Some(&active_sets),
                    ) {
                        modes.sort();
                        modes.dedup();
                        if modes.len() != 1 {
                            round_sets.insert(fact_key, modes);
                        }
                    }
                }
            }
            for edge in &summary.demands {
                if edge.resolution == "aot_exact" {
                    if let Some(target) = edge.target {
                        if !nodes.contains_key(&target) {
                            pending.insert(target);
                        }
                    }
                }
            }
            nodes.insert(key, summary);
        }

        let recursive_solutions =
            solve_exit_equation_sccs(mapping, &round_equations, &active_exact, &active_sets);
        let mut recursive_solution_keys = HashSet::new();
        for (key, modes) in recursive_solutions {
            let fact_key = (key.pc24, key.m, key.x);
            if inputs.declared_exit_modes.contains_key(&fact_key)
                || unstable_exact.contains(&fact_key)
                || unstable_sets.contains(&fact_key)
            {
                continue;
            }
            recursive_solution_keys.insert(fact_key);
            if modes.len() == 1 {
                round_exact
                    .entry(fact_key)
                    .or_insert(*modes.first().unwrap());
            } else {
                round_sets
                    .entry(fact_key)
                    .or_insert_with(|| modes.into_iter().collect());
            }
        }

        let mut next_exact = active_exact.clone();
        let mut next_sets = active_sets.clone();
        for (key, pair) in round_exact {
            if unstable_exact.contains(&key) {
                continue;
            }
            match next_exact.get(&key).copied() {
                None => {
                    // A cfg-declared set is authoritative; an inferred exact
                    // fact must not silently replace it, or the extra proven
                    // continuation is lost.
                    if inputs.declared_exit_sets.contains_key(&key) {
                        continue;
                    }
                    next_exact.insert(key, pair);
                    next_sets.remove(&key);
                }
                Some(old) if old != pair => {
                    unstable_exact.insert(key);
                    next_exact.remove(&key);
                }
                _ => {}
            }
        }
        for (key, modes) in round_sets {
            if unstable_sets.contains(&key)
                || inputs.declared_exit_modes.contains_key(&key)
                || inputs.declared_exit_sets.contains_key(&key)
            {
                continue;
            }
            // New callee facts can expose an additional return path that was
            // truncated in an earlier round. A complete multi-mode proof is
            // therefore stronger than a previously published inferred exact
            // fact; replace the stale singleton instead of letting it prune
            // one of the now-proven continuations forever.
            next_exact.remove(&key);
            match next_sets.get(&key) {
                None => {
                    next_sets.insert(key, modes);
                }
                Some(old) if old != &modes => {
                    unstable_sets.insert(key);
                    next_sets.remove(&key);
                }
                _ => {}
            }
        }

        // LoROM mirror banks execute the same physical bytes with the same
        // decode environment. If one reachable mirror proves multiple exit
        // modes after its counterpart prematurely published a single mode,
        // retain the stronger multi-mode proof for both variants. Python's
        // solver exposes the same invariant; keeping an exact fact on only
        // one mirror would incorrectly prune a caller continuation.
        let proven_sets: Vec<_> = next_sets
            .iter()
            .map(|(&key, modes)| (key, modes.clone()))
            .collect();
        for ((pc24, m, x), modes) in proven_sets {
            let Some(mirror_pc) = mirror_pc24(mapping, pc24) else {
                continue;
            };
            let mirror_key = (mirror_pc, m, x);
            let mirror_node = VariantKey::new(mirror_pc, m, x);
            if nodes.contains_key(&mirror_node)
                && !inputs.declared_exit_modes.contains_key(&mirror_key)
            {
                next_exact.remove(&mirror_key);
                next_sets.insert(mirror_key, modes);
            }
        }
        // A later round may expose an unresolved call beyond a continuation
        // that was previously truncated. Any inferred exit fact from that
        // shorter graph is no longer proven; declared cfg/HLE ABI facts remain
        // authoritative and are intentionally retained.
        for (node_key, node) in &nodes {
            let fact_key = (node_key.pc24, node_key.m, node_key.x);
            let truncated = node
                .reasons
                .iter()
                .any(|reason| reason == "truncated_call_continuation");
            let unresolved = node
                .reasons
                .iter()
                .any(|reason| reason == "unproven_callee_exit" || reason == "structural_poison");
            // A cfg-declared exit -- exact or set -- is an assertion by the
            // author and outranks the analyzer's own inability to see the
            // body. Without the `declared_exit_sets` arm a declared set is
            // dropped for exactly the callees it exists to describe: ones the
            // solver truncated and therefore could never derive an exit for.
            if !inputs.declared_exit_modes.contains_key(&fact_key)
                && !inputs.declared_exit_sets.contains_key(&fact_key)
                && ((truncated && !recursive_solution_keys.contains(&fact_key))
                    || (unresolved && !recursive_solution_keys.contains(&fact_key)))
            {
                next_exact.remove(&fact_key);
                next_sets.remove(&fact_key);
            }
        }
        let before_extra_roots_len = extra_roots.len();
        let mut noreturn_inline_ptr24: BTreeSet<u32> = BTreeSet::new();
        let discovered_wram = discover_indirect_wram_targets(
            &summary_cache,
            inputs,
            rom,
            mapping,
            &inline_args,
            &mut noreturn_inline_ptr24,
        );
        extra_roots.extend(discovered_wram);
        for &pc in &noreturn_inline_ptr24 {
            for (m, x) in [(0u8, 0u8), (0, 1), (1, 0), (1, 1)] {
                let fact_key = (pc, m, x);
                if !inputs.declared_exit_modes.contains_key(&fact_key)
                    && !inputs.declared_exit_sets.contains_key(&fact_key)
                {
                    next_exact.remove(&fact_key);
                    next_sets.insert(fact_key, Vec::new());
                }
            }
        }
        let entry_pcs: HashSet<u32> = summary_cache.keys().map(|k| k.pc24 & 0xFFFFFF).collect();
        for (fn_key, (graph, _, _, _)) in &summary_cache {
            let fn_pc = fn_key.pc24 & 0xFFFFFF;
            for decoded in graph.insns() {
                let dpc = decoded.key.pc & 0xFFFFFF;
                if dpc != fn_pc && entry_pcs.contains(&dpc) {
                    let cand = VariantKey::new(dpc, decoded.key.m & 1, decoded.key.x & 1);
                    if !nodes.contains_key(&cand) && target_is_code(cand, inputs, rom, mapping) {
                        extra_roots.insert(cand);
                    }
                }
                for succ in &decoded.successors {
                    let spc = succ.pc & 0xFFFFFF;
                    if spc != fn_pc && entry_pcs.contains(&spc) {
                        let cand = VariantKey::new(spc, succ.m & 1, succ.x & 1);
                        if !nodes.contains_key(&cand) && target_is_code(cand, inputs, rom, mapping) {
                            extra_roots.insert(cand);
                        }
                    }
                }
            }
        }
        let stable = next_exact == active_exact
            && next_sets == active_sets
            && before_poisoned == poisoned
            && before_helpers == helpers
            && before_inline_args == inline_args
            && before_extra_roots_len == extra_roots.len();
        if let Some(log) = round_log.as_mut() {
            let keys: BTreeSet<_> = active_exact
                .keys()
                .chain(next_exact.keys())
                .chain(active_sets.keys())
                .chain(next_sets.keys())
                .copied()
                .collect();
            let changes: Vec<_> = keys.into_iter().filter(|key|
                active_exact.get(key) != next_exact.get(key) || active_sets.get(key) != next_sets.get(key))
                .map(|key| {
                    let variant = VariantKey::new(key.0, key.1, key.2);
                    json!({"key": variant.manifest_key(), "old_exact": active_exact.get(&key),
                        "new_exact": next_exact.get(&key), "old_set": active_sets.get(&key),
                        "new_set": next_sets.get(&key), "node": nodes.get(&variant).map(NodeSummary::json),
                        "equation": round_equations.get(&variant).map(|e| json!({
                            "local_modes": e.local_modes, "dependencies": e.dependencies,
                            "assumptions": e.assumptions,
                            "noreturn_requirements": e.noreturn_requirements}))})
                }).collect();
            writeln!(
                log,
                "{}",
                json!({"round": _round, "stable": stable,
                "nodes": nodes.len(), "poisoned": poisoned.len(), "helpers": helpers.len(),
                "inline_args": inline_args.len(), "changes": changes})
            )
            .expect("write analysis round log");
        }
        active_exact = next_exact;
        active_sets = next_sets;
        if stable {
            if let (Ok(path), Ok(target_text)) = (
                std::env::var("SNESRECOMP_NATIVE_ANALYSIS_SNAPSHOT"),
                std::env::var("SNESRECOMP_NATIVE_ANALYSIS_SNAPSHOT_TARGET"),
            ) {
                if let Ok(target) = parse_root(&target_text) {
                    let solved = solve_exit_equation_sccs(
                        mapping,
                        &round_equations,
                        &active_exact,
                        &active_sets,
                    );
                    let equation = round_equations.get(&target);
                    let dependencies = equation
                        .map(|equation| {
                            equation
                                .dependencies
                                .iter()
                                .map(|&(pc24, m, x)| {
                                    let key = VariantKey::new(pc24, m, x);
                                    json!({
                                        "key": key.manifest_key(),
                                        "exact": active_exact.get(&(pc24, m, x)),
                                        "set": active_sets.get(&(pc24, m, x)),
                                    })
                                })
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    let snapshot = json!({
                        "target": target.manifest_key(),
                        "equation": equation.map(|equation| json!({
                            "local_modes": equation.local_modes,
                            "dependencies": dependencies,
                            "assumptions": equation.assumptions,
                        })),
                        "active_exact": active_exact.get(&(target.pc24, target.m, target.x)),
                        "active_set": active_sets.get(&(target.pc24, target.m, target.x)),
                        "solver_result": solved.get(&target),
                        "boundary_exits": summary_cache.get(&target).map(
                            |(graph, _, _, _)| graph.boundary_exits.iter()
                                .map(|(site, successor)| json!({
                                    "site": format!("{site:06X}"),
                                    "target": format!("{:06X}", successor.pc & 0xFFFFFF),
                                    "m": successor.m,
                                    "x": successor.x,
                                }))
                                .collect::<Vec<_>>()
                        ),
                        "return_stack_deltas": summary_cache.get(&target).map(
                            |(graph, _, _, _)| function_return_stack_delta_states(graph)
                                .into_iter()
                                .map(|(pc24, states)| (format!("{pc24:06X}"), states))
                                .collect::<BTreeMap<_, _>>()
                        ),
                    });
                    let _ = fs::write(
                        path,
                        serde_json::to_string_pretty(&snapshot).unwrap() + "\n",
                    );
                }
            }
            if let Some(path) = certificate_path {
                let graphs = summary_cache
                    .iter()
                    .map(|(&key, row)| (key, row.0.clone()))
                    .collect();
                let certificate = source_certificate::certify(
                    inputs,
                    rom,
                    max_insns,
                    &nodes,
                    &graphs,
                    source_certificate::FinalFacts {
                        exact: &active_exact,
                        sets: &active_sets,
                        helpers: &helpers,
                        inline_args: &inline_args,
                    },
                )?;
                fs::write(
                    path,
                    serde_json::to_string_pretty(&certificate).map_err(|e| e.to_string())? + "\n",
                )
                .map_err(|e| format!("write source certificate: {e}"))?;
            }
            return Ok((nodes, active_exact, active_sets, helpers, inline_args));
        }
    }
    Err("program analysis failed to converge within 128 rounds".to_string())
}

fn manifest_json(
    inputs: &Inputs,
    nodes: &BTreeMap<VariantKey, NodeSummary>,
    exact: &HashMap<(u32, u8, u8), (u8, u8)>,
    sets: &HashMap<(u32, u8, u8), Vec<(u8, u8)>>,
    helpers: &HashMap<u32, String>,
    inline_args: &HashMap<u32, i32>,
) -> Value {
    let mut node_map = Map::new();
    for (key, node) in nodes {
        node_map.insert(key.manifest_key(), node.json());
    }
    let mut exit_map = Map::new();
    let mut exact_rows: Vec<_> = exact.iter().collect();
    exact_rows.sort_by_key(|(k, _)| **k);
    for (&(pc24, m, x), &(exit_m, exit_x)) in exact_rows {
        exit_map.insert(
            VariantKey::new(pc24, m, x).manifest_key(),
            json!({"m": exit_m, "x": exit_x}),
        );
    }
    let mut set_map = Map::new();
    let mut set_rows: Vec<_> = sets.iter().collect();
    set_rows.sort_by_key(|(k, _)| **k);
    for (&(pc24, m, x), modes) in set_rows {
        set_map.insert(
            VariantKey::new(pc24, m, x).manifest_key(),
            Value::Array(
                modes
                    .iter()
                    .map(|&(m, x)| json!({"m": m, "x": x}))
                    .collect(),
            ),
        );
    }
    json!({
        "format_version": 3,
        "roots": inputs.roots.iter().copied().map(VariantKey::json).collect::<Vec<_>>(),
        "exit_modes": exit_map,
        "exit_mode_sets": set_map,
        "nodes": node_map,
        "native_analysis": {
            "dispatch_helpers": helpers.iter().map(
                |(pc24, kind)| (format!("{pc24:06X}"), kind.clone()),
            ).collect::<BTreeMap<_, _>>(),
            "inline_args": inline_args.iter().map(
                |(pc24, count)| (format!("{pc24:06X}"), *count),
            ).collect::<BTreeMap<_, _>>(),
        },
    })
}

fn parse_root(value: &str) -> Result<VariantKey, String> {
    let parts: Vec<_> = value.split(':').collect();
    if parts.len() != 3 {
        return Err(format!("invalid --root {value:?}; expected PC24:M:X"));
    }
    let pc = parts[0].strip_prefix("0x").unwrap_or(parts[0]);
    let pc24 = u32::from_str_radix(pc, 16).map_err(|_| format!("invalid root PC {pc:?}"))?;
    let m: u8 = parts[1]
        .parse()
        .map_err(|_| format!("invalid root M {:?}", parts[1]))?;
    let x: u8 = parts[2]
        .parse()
        .map_err(|_| format!("invalid root X {:?}", parts[2]))?;
    if m > 1 || x > 1 {
        return Err(format!("root M/X must be 0 or 1: {value:?}"));
    }
    Ok(VariantKey::new(pc24, m, x))
}

fn parse_pc24(value: &str, flag: &str) -> Result<u32, String> {
    let pc = value.strip_prefix("0x").unwrap_or(value);
    u32::from_str_radix(pc, 16)
        .map(|value| value & 0xFFFFFF)
        .map_err(|_| format!("invalid {flag} PC {value:?}"))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rom_path = arg_value(&args, "--rom").expect("--rom required");
    let cfg_dir = arg_value(&args, "--cfg-dir").expect("--cfg-dir required");
    let manifest_path = arg_value(&args, "--manifest").expect("--manifest required");
    let max_insns = arg_value(&args, "--max-insns")
        .map(|value| value.parse::<usize>().expect("invalid --max-insns"))
        .unwrap_or(4096);
    let max_nodes = arg_value(&args, "--max-nodes")
        .map(|value| value.parse::<usize>().expect("invalid --max-nodes"))
        .unwrap_or(100_000);
    let started = Instant::now();
    // The caller keeps --rom as the original input identity. A verified
    // project overlay can supply its loaded view without a patched disk file.
    let mut rom = if has_arg(&args, "--rom-stdin") {
        let mut image = Vec::new();
        std::io::stdin()
            .take(16 * 1024 * 1024 + 1)
            .read_to_end(&mut image)
            .expect("read image view");
        assert!(
            (32768..=16 * 1024 * 1024).contains(&image.len()),
            "invalid image view size"
        );
        image
    } else {
        load_rom(&rom_path).expect("load rom")
    };
    let mapping = detect_rom_mapping(&rom);
    let mut inputs = load_inputs(
        Path::new(&cfg_dir),
        &mut rom,
        has_arg(&args, "--all-cfg-roots"),
    )
    .expect("load cfgs");
    for value in arg_values(&args, "--root")
        .into_iter()
        .chain(arg_file_values(&args, "--roots-file"))
    {
        inputs
            .roots
            .insert(parse_root(&value).expect("parse --root"));
    }
    for value in arg_values(&args, "--force-lle")
        .into_iter()
        .chain(arg_file_values(&args, "--force-lle-file"))
    {
        let pc24 = parse_pc24(&value, "--force-lle").expect("parse --force-lle");
        inputs.force_lle.insert(pc24);
        if let Some(mirror) = mirror_pc24(mapping, pc24) {
            inputs.force_lle.insert(mirror);
        }
    }
    inputs
        .roots
        .retain(|key| !inputs.force_lle.contains(&key.pc24));
    let certificate_path = arg_value(&args, "--source-reads-out").map(PathBuf::from);
    let (nodes, exact, sets, helpers, inline_args) = analyze_certified(
        &inputs,
        &rom,
        max_insns,
        max_nodes,
        certificate_path.as_deref(),
    )
    .expect("native analysis");
    let manifest = manifest_json(&inputs, &nodes, &exact, &sets, &helpers, &inline_args);
    let text = serde_json::to_string_pretty(&manifest).expect("serialize manifest") + "\n";
    fs::write(&manifest_path, text).expect("write manifest");
    let edge_count: usize = nodes.values().map(|node| node.demands.len()).sum();
    let lle = nodes
        .values()
        .filter(|node| node.disposition == "lle_only")
        .count();
    println!(
        "analysis: {} roots -> {} exact variants, {} edges",
        inputs.roots.len(),
        nodes.len(),
        edge_count
    );
    println!(
        "analysis: {} AOT-eligible, {} LLE-only",
        nodes.len() - lle,
        lle
    );
    println!(
        "analysis: wrote {} in {:.3}s",
        Path::new(&manifest_path).display(),
        started.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonterminal_call_leaf_is_not_aot_safe() {
        let mut rom = vec![0u8; 0x8000];
        rom[..4].copy_from_slice(&[0x20, 0x00, 0x90, 0x00]);
        let exit_sets = HashMap::from([((0x009000, 1, 1), Vec::new())]);
        let env = DecodeEnv {
            callee_exit_mx_modes: Some(&exit_sets),
            stop_on_unknown_callee_exit: true,
            ..DecodeEnv::default()
        };
        let graph = decode_function(&rom, 0, 0x8000, 1, 1, None, &env);
        assert!(has_truncated_call_continuation(&graph));
    }

    #[test]
    fn declared_terminal_call_is_not_a_truncated_continuation() {
        let mut rom = vec![0u8; 0x8000];
        rom[..4].copy_from_slice(&[0x20, 0x00, 0x90, 0x00]);
        let terminal_sites = BTreeSet::from([0x008000]);
        let env = DecodeEnv {
            terminal_jsr_sites: Some(&terminal_sites),
            stop_on_unknown_callee_exit: true,
            ..DecodeEnv::default()
        };
        let graph = decode_function(&rom, 0, 0x8000, 1, 1, None, &env);
        assert!(!has_truncated_call_continuation(&graph));
    }

    #[test]
    fn inline_tail_dispatch_has_no_return_into_pointer_data() {
        for (kind, stride) in [("short", 2usize), ("long", 3usize)] {
            let mut rom = vec![0u8; 0x8000];
            rom[..4].copy_from_slice(&[0x22, 0x00, 0xE0, 0x00]);
            rom[4..4 + stride].copy_from_slice(&0x009000u32.to_le_bytes()[..stride]);
            rom[0x1000] = 0x6B;
            let helpers = HashMap::from([(0x00E000, kind.to_string())]);
            let regions = [(0, 0x8004, 0x8004 + stride as u32)];
            let env = DecodeEnv {
                dispatch_helpers: Some(&helpers),
                data_regions: Some(&regions),
                stop_on_unknown_callee_exit: true,
                ..DecodeEnv::default()
            };
            let graph = decode_function(&rom, 0, 0x8000, 1, 1, None, &env);
            let mut call = graph.insns()[0].clone();
            assert_eq!(call.insn.mnem, "JSL");
            assert_eq!(call.insn.dispatch_entries.as_deref(), Some(&[0x009000][..]));
            assert!(call.successors.is_empty());
            assert!(!has_truncated_call_continuation(&graph), "{kind}");

            // A returning table call still needs a continuation. Decoded
            // destinations alone do not establish the helper's tail ABI.
            let mut returning = graph.clone();
            call.insn.dispatch_call = true;
            returning.insert(call.clone());
            assert!(has_truncated_call_continuation(&returning), "{kind}");

            // Neither a local dispatch with missing successors nor an empty
            // target set may authorize an ordinary call leaf.
            let mut local = graph.clone();
            call.insn.dispatch_call = false;
            call.insn.dispatch_local_goto = true;
            local.insert(call.clone());
            assert!(has_truncated_call_continuation(&local), "{kind}");
            let mut empty = graph.clone();
            call.insn.dispatch_local_goto = false;
            call.insn.dispatch_entries = Some(Vec::new());
            empty.insert(call.clone());
            assert!(has_truncated_call_continuation(&empty), "{kind}");
            let mut null_slots = graph.clone();
            call.insn.dispatch_entries = Some(vec![0, 0]);
            null_slots.insert(call);
            assert!(has_truncated_call_continuation(&null_slots), "{kind}");
        }
    }

    #[test]
    fn pha_tail_dispatch_demands_post_sep_widths() {
        let mut rom = vec![0u8; 0x8000];
        // REP #$30; LDA $9000,Y; DEC A; PHA; SEP #$30; RTS.
        rom[..10].copy_from_slice(&[0xC2, 0x30, 0xB9, 0x00, 0x90, 0x3A, 0x48, 0xE2, 0x30, 0x60]);
        rom[0x1000] = 0x60;
        let sites = HashMap::from([(
            0x008006,
            IndirectDispatchSite {
                count: 1,
                idx_reg: 'Y',
                table_bases: vec![],
                ptr_call: false,
                return_pc: None,
                frame_size: None,
                pointer_match: false,
                popped_call_frame: false,
                rts_stack: false,
                targets: vec![0x9000],
            },
        )]);
        let env = DecodeEnv {
            indirect_dispatch: Some(&sites),
            ..DecodeEnv::default()
        };
        let graph = decode_function(&rom, 0, 0x8000, 1, 1, None, &env);
        let pha = graph.insns().iter().find(|d| d.insn.mnem == "PHA").unwrap();
        assert_eq!((pha.insn.m_flag, pha.insn.x_flag), (0, 0));
        assert!(pha.insn.dispatch_terminal);
        assert_eq!(
            dispatch_target_key(pha, 0x9000),
            VariantKey::new(0x009000, 1, 1)
        );
        assert!(pha
            .successors
            .iter()
            .any(|k| k.pc == 0x009000 && k.m == 1 && k.x == 1));
        assert_eq!(analyze_function_exit_mx(&graph, None), (Some(1), Some(1)));
        let returns = function_return_stack_delta_states(&graph);
        assert_eq!(returns.get(&0x009000), Some(&vec![Some(0)]));
        let mut literal_push = graph.clone();
        let mut literal_pha = pha.clone();
        literal_pha.insn.dispatch_terminal = false;
        literal_pha.insn.dispatch_entries = None;
        literal_push.insert(literal_pha);
        assert_eq!(analyze_function_exit_mx(&literal_push, None), (None, None));
        // Ordinary dispatches preserve the live widths. Merely being terminal
        // or carrying a target table does not imply SEP #$30.
        let mut ordinary = pha.clone();
        ordinary.insn.mnem = "JMP";
        assert_eq!(
            dispatch_target_key(&ordinary, 0x9000),
            VariantKey::new(0x009000, 0, 0)
        );
        ordinary.insn.mnem = "PHA";
        ordinary.insn.dispatch_terminal = false;
        assert_eq!(
            dispatch_target_key(&ordinary, 0x9000),
            VariantKey::new(0x009000, 0, 0)
        );
    }

    fn equation(
        local: &[(u8, u8)],
        deps: &[ExitDependency],
        assumptions: &[ExitAssumption],
    ) -> ExitEquation {
        ExitEquation {
            local_modes: local.iter().copied().collect(),
            dependencies: deps.iter().copied().collect(),
            assumptions: assumptions.iter().copied().collect(),
            noreturn_requirements: BTreeSet::new(),
        }
    }

    fn solve(
        equations: Vec<(VariantKey, ExitEquation)>,
    ) -> BTreeMap<VariantKey, BTreeSet<(u8, u8)>> {
        let equations: BTreeMap<_, _> = equations.into_iter().collect();
        solve_exit_equation_sccs(
            RomMapping::LoRom,
            &equations,
            &HashMap::new(),
            &HashMap::new(),
        )
    }

    #[test]
    fn exit_equation_solver_bootstraps_closed_recursive_component() {
        let first = VariantKey::new(0xB98000, 0, 0);
        let second = VariantKey::new(0xB98100, 0, 0);
        let blocked = VariantKey::new(0xB98200, 0, 0);
        let solved = solve(vec![
            (first, equation(&[(0, 0)], &[(second.pc24, 0, 0)], &[])),
            (second, equation(&[], &[(first.pc24, 0, 0)], &[])),
            (blocked, equation(&[], &[(0xB9F000, 0, 0)], &[])),
        ]);
        assert_eq!(solved[&first], BTreeSet::from([(0, 0)]));
        assert_eq!(solved[&second], BTreeSet::from([(0, 0)]));
        assert!(!solved.contains_key(&blocked));
    }

    #[test]
    fn exit_equation_solver_rejects_false_preservation_probe() {
        let caller = VariantKey::new(0xB98000, 0, 0);
        let callee = VariantKey::new(0xB98100, 0, 0);
        let callee_dep = (callee.pc24, 0, 0);
        let solved = solve(vec![
            (
                caller,
                equation(&[(0, 0)], &[callee_dep], &[(callee_dep, 0, 0)]),
            ),
            (callee, equation(&[(1, 0)], &[(caller.pc24, 0, 0)], &[])),
        ]);
        assert!(solved.is_empty());
    }

    #[test]
    fn exit_equation_solver_preserves_closed_noreturn_fact() {
        let looping = VariantKey::new(0xB98000, 0, 0);
        let solved = solve(vec![(looping, equation(&[], &[], &[]))]);
        assert_eq!(solved[&looping], BTreeSet::new());
    }

    #[test]
    fn exit_equation_solver_accepts_noreturn_in_preservation_cycle() {
        let dispatcher = VariantKey::new(0x008100, 1, 0);
        let looping = VariantKey::new(0x008400, 1, 0);
        let solved = solve(vec![
            (
                dispatcher,
                equation(&[(1, 0)], &[], &[((looping.pc24, 1, 0), 1, 0)]),
            ),
            (
                looping,
                equation(&[], &[], &[((dispatcher.pc24, 1, 0), 1, 0)]),
            ),
        ]);
        assert_eq!(solved[&dispatcher], BTreeSet::from([(1, 0)]));
        assert_eq!(solved[&looping], BTreeSet::new());
    }

    #[test]
    fn probe_requirement_does_not_become_caller_exit() {
        let caller = VariantKey::new(0xB98000, 0, 0);
        let helper = VariantKey::new(0xB98100, 0, 0);
        let helper_dep = (helper.pc24, 0, 0);
        let solved = solve(vec![
            (caller, equation(&[], &[], &[(helper_dep, 0, 0)])),
            (helper, equation(&[(0, 0)], &[], &[])),
        ]);
        assert_eq!(solved[&caller], BTreeSet::new());
        assert_eq!(solved[&helper], BTreeSet::from([(0, 0)]));
    }

    #[test]
    fn noreturn_requirement_rejects_a_returning_callee() {
        let caller = VariantKey::new(0x008000, 0, 0);
        let callee = VariantKey::new(0x008100, 0, 0);
        let mut caller_eq = equation(&[], &[], &[]);
        caller_eq.noreturn_requirements.insert((callee.pc24, 0, 0));
        let solved = solve(vec![
            (caller, caller_eq),
            (callee, equation(&[(0, 0)], &[], &[])),
        ]);
        assert!(!solved.contains_key(&caller));
        assert_eq!(solved[&callee], BTreeSet::from([(0, 0)]));
    }

    fn check_recursive_noreturn_convergence(indirect: bool) {
        // Entirely synthetic LoROM. A calls B then loops; B calls A then
        // returns. Neither can reach an architectural return from the root.
        // Before the fix, exact(B) and empty(A) were repeatedly published and
        // invalidated, and this nine-byte program exhausted all 128 rounds.
        let mut rom = vec![0u8; 0x8000];
        rom[..5].copy_from_slice(&[0x20, 0x00, 0x81, 0x80, 0xFB]);
        rom[0x100..0x104].copy_from_slice(&[0x20, 0x00, 0x80, 0x60]);
        let mut inputs = Inputs {
            rom_image_size: rom.len(),
            roots: BTreeSet::from([VariantKey::new(0x008000, 0, 0)]),
            ..Inputs::default()
        };
        if indirect {
            rom[..3].copy_from_slice(&[0xFC, 0x20, 0x80]);
            inputs.indirect_dispatch.insert(
                0x008000,
                IndirectDispatchSite {
                    count: 1,
                    idx_reg: 'X',
                    table_bases: vec![],
                    ptr_call: false,
                    return_pc: None,
                    frame_size: None,
                    pointer_match: false,
                    popped_call_frame: false,
                    rts_stack: false,
                    targets: vec![0x8100],
                },
            );
        }
        let (nodes, exact, sets, _, _) = analyze(&inputs, &rom, 32, 32)
            .expect("closed recursive no-return component must converge");
        assert!(nodes.contains_key(&VariantKey::new(0x008100, 0, 0)));
        assert!(!exact.contains_key(&(0x008000, 0, 0)));
        assert_eq!(sets.get(&(0x008000, 0, 0)), Some(&vec![]));
        assert_eq!(sets.get(&(0x008100, 0, 0)), Some(&vec![]));
        // Any call leaf still rejected by lowering stays in the interpreter;
        // proving its exit contract must not override AOT safety checks.
        assert_eq!(
            nodes[&VariantKey::new(0x008100, 0, 0)].disposition,
            "lle_only"
        );
    }

    #[test]
    fn recursive_noreturn_direct_call_converges() {
        check_recursive_noreturn_convergence(false);
    }

    #[test]
    fn recursive_noreturn_indirect_dispatch_converges() {
        check_recursive_noreturn_convergence(true);
    }

    #[test]
    fn recursive_component_with_reachable_return_keeps_exact_exit() {
        let mut rom = vec![0u8; 0x8000];
        // A has an architectural return in addition to the call/loop path.
        rom[..8].copy_from_slice(&[0xD0, 0x05, 0x20, 0x00, 0x81, 0x80, 0xF9, 0x60]);
        rom[0x100..0x104].copy_from_slice(&[0x20, 0x00, 0x80, 0x60]);
        let inputs = Inputs {
            rom_image_size: rom.len(),
            roots: BTreeSet::from([VariantKey::new(0x008000, 0, 0)]),
            ..Inputs::default()
        };
        let (_, exact, sets, _, _) = analyze(&inputs, &rom, 32, 32).expect("returning SCC");
        for pc in [0x008000, 0x008100] {
            assert_eq!(exact.get(&(pc, 0, 0)), Some(&(0, 0)));
            assert!(!sets.contains_key(&(pc, 0, 0)));
        }
    }

    #[test]
    fn unknown_call_leaf_is_not_a_noreturn_requirement() {
        let mut rom = vec![0u8; 0x8000];
        rom[..4].copy_from_slice(&[0x20, 0x00, 0x90, 0x60]);
        let env = DecodeEnv {
            stop_on_unknown_callee_exit: true,
            ..DecodeEnv::default()
        };
        let graph = decode_function(&rom, 0, 0x8000, 0, 0, None, &env);
        assert!(has_truncated_call_continuation(&graph));
        assert!(truncated_noreturn_requirements(&graph).is_empty());
        let exit_sets = HashMap::from([((0x009000, 0, 0), vec![])]);
        let env = DecodeEnv {
            callee_exit_mx_modes: Some(&exit_sets),
            ..env
        };
        let graph = decode_function(&rom, 0, 0x8000, 0, 0, None, &env);
        assert_eq!(
            truncated_noreturn_requirements(&graph),
            BTreeSet::from([(0x009000, 0, 0)])
        );
    }
}
