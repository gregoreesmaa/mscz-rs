# Changelog

All notable changes to `mscz` (`mscz-rs`) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **4-Layer `bekern-full` (`--full` / `<schema:full>`) & `bekern+v2` (`--v2`) codecs**:
  - Full multi-part/multi-staff encoding & decoding with `<part_name>`, mid-bar `<transpose>` doubling swaps, native `<print new-system="yes"/>` on `<sys>` breaks, `<empty>` score decoding, rational tuplets, percussion/TAB, and end-of-system anchored Layer-3 lyrics, tempo/rehearsal/expression text, and harmony spans.
  - Lenient recovery decoders (`decode_bekern_lenient`, `decode_bekern_unmerged_lenient`, CLI `--lenient`) for OMR token streams.
  - Standard piano damper pedal (`<pedal type="start|change|stop"/>`) decode and MusicXML/MSCX export.
- **Native MuseScore 3/4 `.mscx` importer (`src/mscx_import.rs`)**: Pure-Rust std-only parser extracting parts, staves, measures, voices, clefs, key/time signatures, chords/notes/rests, tuplets, spanners, dynamics, lyrics, harmony, tempo, and voltas into `ScoreInput`.
- **Conductor-score instrument registry & transposition (`src/instrument.rs`)**: Multilingual instrument alias matching, `TransposeSpec` written-to-sounding transposition, and opt-in concert-pitch guard (`--part-names`, `--concert-pitch-hint`, `--infer-instruments`).
- **Zero-bundler WebAssembly FFI (`--features wasm`, `src/wasm.rs`)**: Raw C-ABI entrypoints (`wasm_alloc`, `wasm_free`, `wasm_clear`, `bekern_to_mscz`, `bekern_to_mscz_with_meta`, `bekern_to_musicxml`, `bekern_to_mscz_and_musicxml`, `validate_bekern_syntax`, `stitch_pages_bekern`).
- **Expanded verification suite**: Added `tests/bekern_full.rs`, `tests/parity_suite.rs`, and `tests/edge_cases.rs`, bringing the suite to 280 tests (266 unit/integration + 14 doctests under `cargo test --all-features`).

### Changed & Fixed

- **DoS & numerical safety**:
  - Added `Score::MAX_MEASURES = 100_000` OOM DoS guard in `parse_score`.
  - Replaced all `.partial_cmp().unwrap()` calls with `f64::total_cmp` to prevent NaN panics.
  - Linearized `layout_part` to `O(M*V + N)` and optimized `measure_attr` lookup to `O(log M)`.
- **`bekern` decoder hardening**:
  - Added `PendingTie` backpatching for Layer-3 `@i` tied-note anchors.
  - Added unclosed `<part_name>` and Layer-3 stop guards, per-number lenient slur tracking, and enharmonic chord tie-breaking.
  - Stripped `U+26A0` (`⚠`), `U+FFFD` (`\uFFFD`), and empty Layer-3 spans during decode.
  - Fixed per-staff `mrep-1/2/4` repeats, slash notation (`nh-slash`), swing tempo words, `U+2206` delta chords, and cutaway/multi-staff alignment.
- **MuseScore 4 `.mscx` & `.mscz` compatibility & container safety**:
  - Emits `<Measure len="N/D">` + `<irregular>1</irregular>` for pickup and irregular measures, transposing `<actualKey>` / `<tpc2>`, explicit `<Staff id="N">`, `group="percussion"`, and key-signature + in-bar accidental suppression.
  - Added `META-INF/container.xml` path-traversal guard, `MAX_MSCZ_ENTRY_BYTES` cap, and structural `validate_mscz` checks.
- **MusicXML 3.1 fidelity**:
  - Added visual `<time-modification>` / `<tuplet>` emission, multi-staff grand-staff `<staves>2</staves>`, `<unpitched>` percussion notes, `<sign>TAB</sign>` clefs, structured `<harmony>`, and damper `<pedal>` export.
- **WASM allocator hardening**: Switched `wasm_alloc` / `wasm_free` to `std::alloc::Layout`-based allocation and added `wasm_clear()` to reset module state between calls.
- **CI matrix**: Added `--no-default-features` clippy/test, `--features wasm` target check on `wasm32-unknown-unknown`, and `cargo publish --dry-run --locked`.

## [0.1.0] - 2026-11-24

Initial public release of `mscz` (`mscz-rs`), a pure-Rust, zero-GPL symbolic music notation serialization, decoding, and validation library and CLI.

### Added

- **480-tick Score IR (`parse_score`) & Fluent Builders (`ScoreBuilder`, `PartBuilder`)**: Deterministic integer-tick score assembly supporting multi-part, multi-voice notation, simultaneous chord grouping, automatic barline-crossing tie splitting, voice-gap rest insertion, and mid-stream clef/key/time signature changes via `MeasureAttr`.
- **Native MuseScore 4 `.mscx` & `.mscz` writer & reader (`to_mscx`, `pack_mscz`, `pack_mscz_bytes`, `read_mscz`)**:
  - Generates MuseScore 4 (`version="4.20"`) `.mscx` with `<Part>`, `<Instrument>`, `<Staff>`, `<Clef>`, `<KeySig>` (`<concertKey>`), `<TimeSig>`, `<Chord>`/`<Note>` with exact Tonal Pitch Class (`<tpc>`), `<Rest>` (including full-measure rests), `<appoggiatura/>` grace chords, `<Dynamic>`, `<Articulation>`, `<Fermata>`, `<Lyrics>`, and `<BarLine>` / repeats.
  - Pairs cross-measure and cross-voice `Tie`, `Slur`, and `HairPin` spanners using GCD-reduced `<location>` fractions.
  - Packs and inspects in-memory deflated `.mscz` archives containing `META-INF/container.xml`, `<stem>.mscx`, and `score_style.mss`.
  - Live-verified against MuseScore 4.7.5.
- **MusicXML 3.1-first / 4.0 opt-in serializer (`to_musicxml`, `to_musicxml_version`)**: Generates `<score-partwise version="3.1">` (or `4.0`) with exact tick `<duration>`, multi-voice `<backup>` layout, ties, slurs, articulations, fermatas, dynamics, hairpins, lyrics, grace notes, and barlines.
- **Transparent `LossTable`**: Structured `loss` / `info` audit log recording microtone rounding (`pitch-microtone-rounded`), voice overlap resolution (`overlap-clamped`, `note-dropped-overlap`), display type approximation (`note-type-approximated`), and gap rest insertion (`rest-inserted`), with `LossTable::is_lossless()` and `LossTable::loss_count()`.
- **Three-stage validators**: `validate_notes`, `validate_musicxml` (full per-measure tick-sum simulation), and `validate_mscz` (ZIP + container + `.mscx` integrity checks).
- **MusicXML 3.1 importer (`musicxml_import`)**: Imports whole scores or paginated pages (`<print new-page="yes">`) into canonical `ScoreInput`, extracts engraved `system_breaks`, and splits scores into N-measure chunks with carried headers (`split_measures`).
- **Canonical `bekern+` codec (`bekern`, `decode`)**: Bidirectional MusicXML ↔ `bekern+` encoding/decoding with merged and link-faithful tie modes, authoritative `<time-modification>` tuplet scaling, grace notes, dynamics, hairpins, articulations, and barlines.
- **OMR evaluation & review helpers**: Symbol Error Rate (`ser_for_inputs`, `ser_for_symbols`, `levenshtein`) and measure-atomic top-2 candidate lattice sidecar ranking (`lattice`).
- **CLI (`mscz`)**: 12 subcommands (`example`, `serialize`, `mscz`, `pack`, `validate`, `import`, `bekern`, `bekern-decode`, `bekern2musicxml`, `split`, `system-breaks`, `ser`).
- **Dual permissive license**: `MIT OR Apache-2.0` with zero GPL dependencies.
