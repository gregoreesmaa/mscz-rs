# Architecture - `mscz` (`mscz-rs`)

`mscz` is a pure-Rust, zero-GPL symbolic music notation engine. Every format - JSON note lists, MusicXML 3.1/4.0, native MuseScore 4 `.mscx`/`.mscz`, and `bekern+` token streams - converges on a single deterministic **480-tick intermediate representation (`Score`)** accompanied by an explicit **`LossTable`** and three-stage validators.

---

## Dataflow Overview

```mermaid
flowchart LR
    subgraph Inputs["Inputs"]
        SI["ScoreInput JSON / ScoreBuilder"]
        MXML_IN["MusicXML 3.1 Partwise"]
        MSCX_IN["MuseScore 3/4 .mscx"]
        BK_IN["bekern+ / bekern-full Token Stream"]
    end

    subgraph Decoders["Ingest, Resolution & Normalization"]
        IMP["musicxml_import.rs"]
        MIMP["mscx_import.rs"]
        DEC["decode.rs (merged / unmerged / lenient)"]
        INST["instrument.rs (opt-in registry & transpose)"]
        PARSE["parse_score() (MAX_MEASURES guard)"]
    end

    IR["480-Tick Score IR (Score / Part / ChordGroup / MeasureAttr)"]

    subgraph Outputs["Renderers, WASM & Diagnostics"]
        MXML_OUT["MusicXML 3.1 / 4.0 (to_musicxml)"]
        MSCX_OUT["Native MS4 .mscx 4.20 (to_mscx)"]
        MSCZ_OUT[".mscz Deflate Zip (pack_mscz)"]
        BK_OUT["Canonical bekern+ / bekern-full (bekern.rs)"]
        WASM["WASM C-ABI (wasm.rs)"]
        LOSS["LossTable (loss / info)"]
        VAL["Validators (notes / musicxml / mscz)"]
    end

    SI --> PARSE
    MXML_IN --> IMP --> PARSE
    MSCX_IN --> MIMP --> PARSE
    MXML_IN --> BK_OUT
    BK_IN --> DEC --> INST --> PARSE
    BK_IN -.-> WASM
    PARSE --> IR
    PARSE --> LOSS
    IR --> MXML_OUT
    IR --> MSCX_OUT --> MSCZ_OUT
    MXML_OUT --> LOSS
    MSCX_OUT --> LOSS
    SI --> VAL
    MXML_OUT --> VAL
    MSCZ_OUT --> VAL
```

---

## Core Design Pillars

### 1. The 480-Tick Integer Grid (`SCORE_DIVISIONS = 480`)

Floating-point beat arithmetic accumulates drift across long scores, multi-voice `<backup>` offsets, and barline splits. `mscz` resolves all incoming onsets and durations to integer ticks immediately in [`parse_score`](src/lib.rs):

```text
start_ticks = round(onset_beats * divisions)
dur_ticks   = round(dur_beats   * divisions)
```

- **Why 480?** `480 = 2^5 × 3 × 5` divides cleanly by whole, half, quarter, eighth, 16th, 32nd, triplets, quintuplets, and sextuplets, and matches MuseScore's native `<Division>480</Division>`.
- **DoS & NaN safety**: `parse_score` enforces `Score::MAX_MEASURES = 100_000` to prevent OOM DoS on pathological onsets, and all floating-point comparisons use `f64::total_cmp` (zero `.partial_cmp().unwrap()` panics).
- **Measure windows (`Score::measure_windows`)**: Walks from tick `0` to `end_ticks`, consulting `MeasureAttr::time` via `O(log M)` binary search at each 1-based measure so mid-stream meter changes (e.g., 4/4 → 3/4 → 6/8) and irregular/pickup bars (`<Measure len="N/D">` + `<irregular>1</irregular>`) produce exact `[m0, m1)` boundaries.
- **Deterministic `O(M*V + N)` chord & voice layout (`layout_part`)**:
  - Notes are stably sorted by `(start_ticks, voice, !grace, midi)` so grace notes always precede their anchor note.
  - Simultaneous same-voice notes with matching duration merge into a `ChordGroup` (with enharmonic chord tie-breaking).
  - Overlaps within a voice never panic: partially covered notes are clamped (`overlap-clamped` loss), fully covered notes are dropped (`note-dropped-overlap` loss).
  - Notes crossing a barline split into per-measure segments with automatic `tie_out` / `tie_in` flags (lossless).
  - Gaps before, between, or after notes in any voice are filled with explicit rests (`rest-inserted` info) so every voice sums to the exact measure duration.

### 2. Tonal Pitch Class (`tpc`) Pitch Spelling

MuseScore stores every `<Note>` with both its sounding `<pitch>` (MIDI 0–127) and its enharmonic spelling `<tpc>` (Tonal Pitch Class) on the line of fifths, centered at `C = 14`:

```text
F = 13,  C = 14,  G = 15,  D = 16,  A = 17,  E = 18,  B = 19
tpc(step, alter) = base(step) + alter * 7
```

Examples:
- `C4` → `midi = 60`, `tpc = 14`
- `F#4` → `midi = 66`, `tpc = 13 + 7 = 20`
- `Gb4` → `midi = 66`, `tpc = 15 - 7 = 8`
- `Fx4` (double sharp) → `midi = 67`, `tpc = 13 + 14 = 27`

Because `parse_pitch` preserves `(step, alter, octave)` separately from `midi`, enharmonic spelling survives round-trips intact in both MusicXML (`<step>`, `<alter>`, `<accidental>`) and native MS4 `.mscx` (`<pitch>`, `<tpc>`, plus transposing `<actualKey>` / `<tpc2>` and key-signature + in-bar accidental suppression). Only microtones (`+NNc` / `-NNc`) lose spelling precision, and they emit a `pitch-microtone-rounded` entry in the `LossTable`.

### 3. GCD-Reduced MuseScore 4 `<location>` Spanners

In MuseScore 4 `.mscx` (`version="4.20"`), cross-note and cross-bar spanners (`Tie`, `Slur`, `HairPin`) are stored as paired `<Spanner>` elements: the start endpoint carries `<next><location>...</location></next>` and the stop endpoint carries `<prev><location>...</location></prev>`.

`to_mscx` pairs spanners in a pre-pass over grouped voice items (`MscxItem`):
- **Ties**: paired per `(voice, midi)` across measures, honoring both barline-split ties and explicit `tie_start` / `tie_stop` links.
- **Slurs**: paired per `voice` across measures (`slur_start` → `slur_stop`).
- **Hairpins**: paired across measures on voice 0 (`cresc` / `dim` → `stop` or next hairpin or score end).

Each endpoint delta `(dm, df_ticks)` is serialized by `mscx_location_xml`:
- `<measures>{dm}</measures>` is emitted whenever `dm != 0`.
- `<fractions>{num}/{den}</fractions>` expresses `df_ticks` relative to one whole note (`whole = 4 * divisions`), reduced by `g = gcd(|df_ticks|, whole)` so MuseScore reads clean canonical fractions (e.g., `1/4`, `-3/4`) instead of unreduced tick ratios like `480/1920`.

### 4. `.mscz` Archive Packaging

`pack_mscz` builds a standard deflated ZIP archive entirely in memory (`Cursor<Vec<u8>>`):

```text
<score>.mscz
├── META-INF/container.xml   # points to <stem>.mscx and score_style.mss
├── <stem>.mscx              # MuseScore 4.20 XML document
└── score_style.mss          # Minimal MS4 style header (Spatium 1.74978)
```

Zero temporary files are created on disk, making the exact same code path work natively on desktop, servers, and `wasm32-unknown-unknown`.

### 5. Three-Stage Validators & `LossTable`

Every stage has an independent validator returning `Vec<Issue>` (`severity`: `"error"` | `"warning"`, stable `code`, human-readable `message`):

1. **`validate_notes(&ScoreInput)`**: checks divisions, time signature, finite non-negative onsets, positive durations, voice ≥ 1, pitch syntax/MIDI range, plus warnings for unsorted onsets, microtones, and onset gaps.
2. **`validate_musicxml(&str)`**: verifies XML declaration, `<score-partwise version="3.1">`, entity escaping, and runs a full per-measure tick accumulator honoring `<backup>`, `<forward>`, `<chord/>` (zero advance), and `<grace/>` (zero duration).
3. **`validate_mscz(&[u8])`**: opens the ZIP archive, enforces `MAX_MSCZ_ENTRY_BYTES` and `META-INF/container.xml` path-traversal guards (rejecting `..`, leading slashes, and drive-prefixed paths), verifies rootfiles exist inside the archive, and structurally checks that the `.mscx` entry contains `<museScore`, `<Score>`, `<Part>`, `<Staff id="N">`, and at least one `<Measure>`.

### 6. `bekern-full` 4-Layer Decoding & Dual-Target C-ABI v2 (`wasm` / `ffi`)

- **`bekern` / `decode`**: Supports `bekern+`, `bekern+v2`, and 4-layer `bekern-full` (`<schema:full>`). The decoder maintains `PendingTie` backpatching for Layer-3 `@i` tied-note anchors, unclosed `<part_name>` and Layer-3 stop guards, per-number lenient slur tracking, enharmonic chord tie-breaking, `U+26A0`/`\uFFFD` and empty-span stripping, and standard piano damper `<pedal type="start|change|stop"/>` decode/export.
- **Dual-Target C-ABI v2 (`src/wasm.rs`, `mscz_abi_version() == 2`)**: One Rust `#[no_mangle] extern "C"` surface serves both browser WebAssembly (`--no-default-features --features wasm --target wasm32-unknown-unknown` -> `mscz_wasm.wasm`, built with `[profile.wasm-release]`) and native shared libraries (`--no-default-features --features ffi` -> `mscz.dll` / `libmscz.so` for Python/C callers):
  - **Memory & Result Framing**: Inputs are copied into buffers allocated via `std::alloc::Layout`-based `wasm_alloc` / `wasm_free`; outputs and errors are read via `wasm_result_ptr` / `wasm_result_len` and `wasm_error_ptr` / `wasm_error_len` (stored in `thread_local!` `LAST_RESULT` / `LAST_ERROR`, reset deterministically via `wasm_clear()`).
  - **Target-Adaptive Arenas & Vocab Caching**: On `wasm32`, `FsaArena`, `MonitorArena`, and content-hashed (FNV-1a) `VOCAB_INDEX_CACHE` / `VOCAB_META_CACHE` live in `thread_local!` `RefCell`s; on native `ffi` targets, they are wrapped in `OnceLock<Mutex<...>>` so concurrent host threads share immutable `Arc<VocabIndex>` / `Arc<VocabMeta>` tables behind generational `u32` handles.
  - **ABI v2 Entrypoints**: Covers `bekern+` / MusicXML -> `.mscz` & MusicXML compilers (including `bekern_to_mscz_and_musicxml_with_metadata_v2`, `validate_bekern_syntax`, `stitch_pages_bekern`), `fsa_*` constrained decoding (`fsa_allow_mask`, `fsa_select_next_token[_with_stats]`, `#[repr(C)] FsaStateSummary`), `monitor_*` / `guard_*`, `ocr_*`, `bekern_*` sanitization, `prose_decode_regions_json`, and `geom_plan_page_geometry_json`.

---

## Module Map

| Module | Responsibility |
|---|---|
| [`src/lib.rs`](src/lib.rs) | Core IR (`ScoreInput`, `Score`, `MeasureAttr`, `Score::MAX_MEASURES`), `parse_score`, `LossTable`, `to_musicxml` / `to_musicxml_version` (3.1/4.0), `to_mscx` (MS4 4.20 with `<actualKey>`/`<tpc2>`, `<Measure len>`/`<irregular>`, `<Staff id>`, `group="percussion"`), `pack_mscz` / `pack_mscz_bytes`, `read_mscz`, validators, and Symbol Error Rate (`levenshtein`, `ser_for_inputs`) |
| [`src/builder.rs`](src/builder.rs) | Fluent `ScoreBuilder` and `PartBuilder` APIs for ergonomic Rust score construction |
| [`src/pitch.rs`](src/pitch.rs) | Scientific pitch parser, enharmonic step/alter representation, microtone cents rounding, and TPC helpers |
| [`src/instrument.rs`](src/instrument.rs) | Conductor-score instrument registry, multilingual alias matching, `TransposeSpec`, and opt-in concert-pitch guard |
| [`src/musicxml_import.rs`](src/musicxml_import.rs) | MusicXML 3.1 parser → `ScoreInput` (whole score or paginated via `<print new-page="yes">`), `bekern_events`, `system_breaks`, `page_breaks`, `staff_headers*`, and `split_measures` |
| [`src/mscx_import.rs`](src/mscx_import.rs) | Native MuseScore 3/4 `.mscx` XML → `ScoreInput` std-only importer |
| [`src/bekern.rs`](src/bekern.rs) | Canonical `bekern+`, `bekern+v2`, and 4-layer `bekern-full` encoders (`to_bekern`, `to_bekern_v2`, `to_bekern_full`) |
| [`src/decode.rs`](src/decode.rs) | `bekern+` / `bekern-full` decoders (`decode_bekern`, `decode_bekern_unmerged`, `decode_bekern_lenient`, `decode_bekern_unmerged_lenient`) with `PendingTie` backpatching, stop guards, per-number slur tracking, and damper pedal support |
| [`src/token_class.rs`](src/token_class.rs) | Shared pure-`std` `bekern+` (v1–v5) token predicates and 29-bit `CLS_*` bitmask table consumed by `fsa`, `sanitize`, and `wasm` |
| [`src/sanitize.rs`](src/sanitize.rs) | Shared post-decode `bekern+` sanitization, cross-page header carryover, and measure-by-measure compile fallback candidate builder |
| [`src/fsa.rs`](src/fsa.rs) | Shared v3/v4/v5 syntax & rational bar-duration grammar (`BekernFsa`, `Arc<VocabIndex>`, `#[repr(C)] FsaStateSummary`, generational `FsaArena`) with `<harm-open>`/`<tempo-open>`, `<sys_lyr>` Always-OCR spans, and lazy-softmax token selection |
| [`src/ocr_metadata.rs`](src/ocr_metadata.rs) | Shared zero-regex OCR lexicons, tag validators, multi-chord splitting, page metadata extraction/merging, and MusicXML metadata injection |
| [`src/decode_guards.rs`](src/decode_guards.rs) | Shared `VocabMeta` bitflags, dynamic bar-token caps, early-EOS suppression, repetition-loop detection, rewind-gate evaluation, and `BarAnchorMonitor` (`MonitorArena`) |
| [`src/ocr_regions.rs`](src/ocr_regions.rs) | Shared 12-class `ProseLayoutHead` (`ProseV6`) heatmap box decoder, orientation decoding, and class/class-agnostic NMS |
| [`src/geometry.rs`](src/geometry.rs) | Shared Two-Gear resolution planner, effective staff-space (`compute_effective_sp`), Mode-A/Mode-B Band-Tiler, and O(1)-RAM stem-tile geometry planner |
| [`src/lattice.rs`](src/lattice.rs) | Measure-atomic top-2 candidate lattice sidecar validator & ranker (`cluster_size * (1.0 - confidence)`) for OMR human-in-the-loop review |
| [`src/wasm.rs`](src/wasm.rs) | Dual-target (`wasm` / `ffi`) C-ABI v2 layer (`wasm_alloc`/`wasm_free`, `wasm_clear`, `mscz_abi_version`, compilers, `fsa_*`, `monitor_*`, `guard_*`, `ocr_*`, `bekern_*`, `prose_*`, `geom_*`) |
| [`src/main.rs`](src/main.rs) | Thin `clap` CLI wiring all 12 subcommands onto the library API |

---

## Zero-GPL & WASM Design

- **Permissive dependency tree**: `serde`, pure-Rust `flate2` (`rust_backend`) + `zip` (`deflate-flate2`), plus optional `serde_json` (`lattice`/`cli`) and `clap` (`cli`). No MuseScore binary, no Qt, no Ghostscript, no C/C++ FFI, no GPL/AGPL crates.
- **No hidden I/O in library core**: all core parsing, rendering, packing, and validation functions accept `&str` / `&[u8]` and return `String` / `Vec<u8>`, so browser apps can run `mscz` directly inside a Web Worker or WASM module.
