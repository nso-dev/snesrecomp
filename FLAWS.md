# SNES recompiler flaws

Snapshot: 2027-01-02. Per-game overrides are in `systems/snes/repos/<game>/recomp/` in the NSO repository. Flaws that are worked around per game are listed under Open because the root cause remains.

## Open

### Missed targets of jump tables, RAM pointers and coroutines

- **Symptom:** Unlifted targets and dispatch misses; games crash, freeze or show a black screen.
- **Root cause:** Indirect targets come from ROM tables, pointers stored in RAM, RTS/RTL dispatch and coroutine or thread tables. Analysis recognizes many of these patterns but still misses some. Some Aladdin and Contra III continuations also had to be added by hand.
- **Affected games:** Star Fox 2 (6 unlifted targets, black screen), International Superstar Soccer Deluxe (9 unlifted targets, black screen), Final Fight 2 (3 unlifted targets), Final Fight Guy (seed `$01A3DD` m1x0, an indirect tail target from `$01:A3A2`), and many others. The per-game configs contain about 12,000 `func` entries and 649 `indirect_dispatch` entries; some of these came from imported disassemblies.
- **Status:** Open. Improved in `2a80de58` and `e7723a96`; remaining cases are worked around per game with seed/cfg entries.
- **Suggested root fix:** Follow pointer writes and table reads in one shared build-time analysis, and report every unresolved indirect jump at build time.

### SA-1 and Super FX code is not lifted

- **Symptom:** The game waits on coprocessor code and stays on a black screen.
- **Root cause:** The recompiler mainly translates the main S-CPU. Code for cartridge coprocessors is not fully translated ahead of time.
- **Affected games:** Super R-Type (waiting at `$001E00` on unlifted SA-1 code; black screen and silent audio), Super Mario RPG (SA-1 runs about half of its game logic), and Super FX games such as Star Fox and Star Fox 2. Star Fox 2 is also black, with 6 unlifted targets. Earlier SA-1 cartridge dumps of Gradius III and Mega Man X also logged no known SA-1 runtime.
- **Status:** Open. Super R-Type has partial manual SA-1 entries in its config. `nso-snes` `63038d2` fixed a separate SA-1 memory crash but did not lift the missing code. Work on Super R-Type and Star Fox 2 is in progress.
- **Suggested root fix:** Recompile SA-1 code from the SA-1 vectors with the shared 65816 recompiler, and add static translation of Super FX code.

### M/X flag mode tracking

- **Symptom:** A game reaches an address in an 8-bit/16-bit mode that was not compiled, skips code, or resumes the wrong variant.
- **Root cause:** `PLP`, `RTI`, indirect calls and task switches can change or hide the M and X widths. Earlier merged code skipped whole blocks when the current mode was not listed, and resuming could pick the wrong variant.
- **Affected games:** Goof Troop, Batman Returns, Super R-Type, Donkey Kong Country 1 and 3, Magical Adventure 3, SWAT Kats, Top Gear 2, X-Men: Mutant Apocalypse, Sonic Wings, Mega Man 7, Mega Man X2 and X3, Super Mario Kart and Rockman & Forte.
- **Status:** Open. Improved in upstream `c33193f7` and in `2a80de58` and `e7723a96`. Still worked around with manual `entry_mx`, `force_variants`, `exit_mx_at` and `exit_mx_variant` entries (over 1,900 exit-mode entries).
- **Suggested root fix:** Track M/X across calls, interrupts and restored status flags in one shared analysis, and emit each reachable mode only once.

### Code copied to RAM, RAM overlays and self-modifying code

- **Symptom:** Stages stay black, or the game runs an old version of code that it rewrote in RAM.
- **Root cause:** Games copy code into WRAM, swap different code into the same RAM per stage, or rewrite instruction operands. Earlier generated code missed these RAM entries or used the original bytes.
- **Affected games:** R-Type III (38 `ram_rom_copy`, 1,634 `ram_overlay_func` and 11 `live_operand` entries), Power Rangers: The Movie and Super R-Type (`ram_routine`), Star Fox 2 (entries for bank `$7F`), Batman Returns, TMNT: Turtles in Time.
- **Status:** Open. Common copies are discovered in `e7723a96` (`recompiler/v2/wram_copy_discovery.py`); other cases use per-game configs. R-Type III stage 2 was still on the task list on 2027-01-01.
- **Suggested root fix:** Detect copy, decompression and overlay patterns at build time, and automatically read operands from memory where the game modifies them.

### Inline data after calls

- **Symptom:** The recompiler disassembles data as code, or stops before the real continuation.
- **Root cause:** Some helper routines consume argument bytes placed right after the call and adjust the return address. Calls to non-returning routines could also fall through into inline data.
- **Affected games:** Marvel Super Heroes (the same cause was suspected in Castlevania: Dracula X, Batman Returns and Super Ghouls 'n Ghosts), Aladdin. Donkey Kong Country 1 and 3 and Magical Adventure 3 mark data manually with `data_region`; Batman Returns uses `authority_data`.
- **Status:** Open for unrecognized helpers, worked around per game. Improved in upstream `fec9c77a`, `2a80de58` and `e7723a96`.
- **Suggested root fix:** Infer from each callee whether it reads and skips bytes after its return address, instead of matching known helper patterns.

### Leftover generated sets in one game folder

- **Symptom:** 31 hidden `core/.generated.snesrecomp-staging-*` folders sit beside the active `core/generated/` folder. Many files are hard links, but some are extra copies.
- **Root cause:** `recompiler/v2/atomic_output.py` removes staging folders at normal exit through `atexit`. The next run recovers interrupted publishes but does not remove leftover staging folders.
- **Affected games:** Aladdin, Axelay, Donkey Kong Country 2 and 3, International Superstar Soccer Deluxe, Magical Adventure 3, Mega Man X3, Super Castlevania IV, Super Ghouls 'n Ghosts, SWAT Kats, TMNT: Turtles in Time, X-Men: Mutant Apocalypse.
- **Status:** Open.
- **Suggested root fix:** Remove stale staging folders at the start of the next generation run, without removing one used by a concurrent run.

### Large and duplicated generated code

- **Symptom:** Large generated C and game files, slow builds, and analysis sometimes stopping at its limits.
- **Root cause:** Duplicate HiROM mirror banks, overlapping entry points, many M/X variants, unused wrappers, copies of helpers in every block, and analysis exploring excess paths.
- **Affected games:** All recompiled SNES games. Earlier examples: Goof Troop (463 MB of generated C), X-Men: Mutant Apocalypse (duplicate HiROM mirror banks alone made its file 270 MB), Aladdin, International Superstar Soccer Deluxe. Current large folders include Magical Adventure 3 (388 MB), Super Ghouls 'n Ghosts (86 MB) and Super Castlevania IV (67 MB).
- **Status:** Open, partly fixed. Size was reduced by changes saved in `2a80de58` and `e7723a96`; `e7723a96` also narrows unnecessary M/X variants. Large output remains.
- **Suggested root fix:** Emit each basic block once and share it across entry points, mirror banks and M/X modes, using shared helpers.

## Fixed

### COP/BRK software interrupts

- **Symptom:** Stack corruption right after the first intro screen; black screens.
- **Root cause:** `COP`/`BRK` vectors were not analysis roots, `BRK` dispatch was skipped, and the address after `BRK` (`PC+2`) was not lifted.
- **Affected games:** Aladdin and 16 earlier builds identified on 2026-12-28, including Demon's Crest and Street Fighter II.
- **Status:** Fixed in `2a80de58`.

### Interrupt vectors pointing to RAM trampolines

- **Symptom:** Interrupt handlers reached through a jump installed in low WRAM were not found.
- **Root cause:** Analysis did not follow the trampoline that the game writes at boot.
- **Affected games:** Yu Yu Hakusho and other games using RAM interrupt trampolines.
- **Status:** Fixed in `2a80de58`.

### Skipped calls through ROM jump tables

- **Symptom:** Crashes with leftover data on the stack.
- **Root cause:** Some calls made through ROM jump tables were skipped.
- **Affected games:** Biker Mice from Mars, Castlevania: Dracula X.
- **Status:** Fixed in the shared recompiler and runtime on 2026-12-30, before the `e7723a96` snapshot. No separate commit identifies this fix.

### Tail calls lost the return address or popped twice

- **Symptom:** Unlifted tail jumps, or the call stack popped twice.
- **Root cause:** Early code did not carry the original return address across tail calls. A later tail-call bug popped the call stack twice.
- **Affected games:** Aladdin; later Mega Man 7, Rockman & Forte and other recompiled games.
- **Status:** Fixed on 2026-12-28 and 2026-12-30. No separate commit identifies these fixes.

### Indirect jump target read from the wrong bank

- **Symptom:** Marvel Super Heroes crashed at boot.
- **Root cause:** The generated indirect jump read its target address from the wrong memory bank.
- **Affected games:** Marvel Super Heroes.
- **Status:** Fixed by regenerating with the corrected recompiler on 2026-12-30. No separate commit identifies this fix.

### Reset entry not lifted

- **Symptom:** Games stopped immediately at reset with an unlifted target.
- **Root cause:** Earlier builds did not always add the reset vector as an analysis root.
- **Affected games:** 14 games identified on 2026-12-28, including Demon's Crest.
- **Status:** Fixed in the current analyzer: `architectural_roots` in `recompiler-rs/src/bin/analyze.rs` always adds the reset vector. No specific fix commit was identified.

### Push-then-RTS/RTL table dispatch auto-discovery

- **Symptom:** Games dispatching through `LDA table,X/Y ; [DEC A] ; PHA ; [SEP/REP] ; RTS/RTL` or split hi/lo byte tables left targets unlifted or forced the wrong M/X variant (`M1X1` hardcoded).
- **Root cause:** `decoder.py` and `recompiler-rs/src/decoder.rs` only handled `PHA` dispatches when manually listed in `indirect_dispatch`, and `analyze.rs` / `codegen.py` hardcoded `SEP #$30` (`M1X1`).
- **Status:** Fixed in `recompiler/v2/decoder.py`, `recompiler/v2/codegen.py`, `recompiler-rs/src/decoder.rs`, `recompiler-rs/src/insn.rs`, and `recompiler-rs/src/bin/analyze.rs` (auto-discovers 16-bit and split hi/lo/bank push-then-RTS/RTL tables with exact post-SEP/REP M/X state).
