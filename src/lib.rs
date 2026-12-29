//! `mscz`: flat note list -> MusicXML 3.1/4.0 + loss table +
//! validators -> `.mscz` (MuseScore 4) zip, plus MusicXML import, `.mscz`
//! inspection, and `bekern+` encoding/decoding.
//!
//! Pipeline:
//! 1. [`parse_score`] turns a [`ScoreInput`] (JSON note list) into a tick-based
//!    [`Score`]. Anything that cannot be represented exactly is kept going
//!    with a nearest approximation and recorded in the [`LossTable`].
//! 2. [`to_musicxml`] (3.1 default) or [`to_musicxml_version`] (3.1 or 4.0)
//!    renders MusicXML partwise (lossless except for the entries already in the
//!    loss table; barline crossings become ties).
//! 3. [`to_mscx`] renders a MuseScore 4 native `.mscx` (`version="4.20"`)
//!    with parts, instruments, clefs, key/time signatures, multi-voice layout,
//!    chords, rests, grace notes, ties, slurs, hairpins, dynamics,
//!    articulations, fermatas, lyrics, and barlines.
//! 4. [`pack_mscz`] / [`pack_mscz_bytes`] zips `META-INF/container.xml`,
//!    `<stem>.mscx`, and `score_style.mss` into `.mscz`; [`read_mscz`] unpacks
//!    and inspects an existing `.mscz` archive.
//! 5. [`validate_notes`], [`validate_musicxml`], [`validate_mscz`] check each
//!    stage; [`Issue`] lists use `error` / `warning` severities.
//!
//! All durations are integer ticks: `ticks = round(beats * divisions)` with
//! `divisions` (default 480) quarter-note ticks per quarter note.
//!
//! # Quick start
//!
//! ```
//! use mscz::{
//!     has_errors, pack_mscz_bytes, parse_score, read_mscz, to_musicxml,
//!     validate_mscz, validate_musicxml, LossTable, NoteInput, ScoreInput,
//! };
//!
//! let input = ScoreInput {
//!     title: Some("Mini Etude".into()),
//!     composer: Some("Example".into()),
//!     notes: vec![
//!         NoteInput::note("C4", 0.0, 1.0),
//!         NoteInput::note("E4", 1.0, 1.0),
//!         NoteInput::note("G4", 2.0, 2.0),
//!     ],
//!     ..Default::default()
//! };
//! let (score, mut losses) = parse_score(&input).unwrap();
//! let xml = to_musicxml(&score, &mut losses);
//! assert!(!has_errors(&validate_musicxml(&xml)));
//!
//! let bytes = pack_mscz_bytes(&score, &mut losses).unwrap();
//! assert!(!has_errors(&validate_mscz(&bytes)));
//! let contents = read_mscz(&bytes).unwrap();
//! assert!(contents.mscx.contains("<museScore version=\"4.20\">"));
//! ```

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::io::{Cursor, Read, Write};

use serde::{Deserialize, Serialize};

#[cfg(feature = "bekern")]
pub mod bekern;
pub mod builder;
#[cfg(feature = "bekern")]
pub mod decode;
#[cfg(feature = "bekern")]
pub mod decode_guards;
#[cfg(feature = "bekern")]
pub mod fsa;
pub mod geometry;
pub mod instrument;
#[cfg(feature = "lattice")]
pub mod lattice;
pub mod mscx_import;
pub mod musicxml_import;
pub mod ocr_metadata;
pub mod ocr_regions;
pub mod pitch;
#[cfg(feature = "bekern")]
pub mod sanitize;
#[cfg(feature = "bekern")]
pub mod token_class;
pub mod v5_canon;
#[cfg(any(feature = "wasm", feature = "ffi"))]
pub mod wasm;

pub use builder::{PartBuilder, ScoreBuilder};

// ---------------------------------------------------------------------------
// Input model (JSON note list)
// ---------------------------------------------------------------------------

/// House tick grid: every [`ScoreInput`] producer (mapper, MusicXML import)
/// emits this, so SER tick symbols compare across pipelines. Matches
/// MuseScore's native divisions.
pub const SCORE_DIVISIONS: u32 = 480;

fn default_divisions() -> u32 {
    SCORE_DIVISIONS
}

fn default_voice() -> u32 {
    1
}

/// Time signature, e.g. `{"beats": 6, "beat_type": 8}` for 6/8.
/// Defaults to 4/4.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSig {
    #[serde(default = "default_beats")]
    pub beats: u32,
    #[serde(default = "default_beat_type")]
    pub beat_type: u32,
}

impl Default for TimeSig {
    fn default() -> Self {
        Self {
            beats: default_beats(),
            beat_type: default_beat_type(),
        }
    }
}

fn default_beats() -> u32 {
    4
}
fn default_beat_type() -> u32 {
    4
}

/// Optional `bekern-full` (4-layer) note-level extensions (microtones,
/// stems, beams, unpitched noteheads, guitar TAB, slashed grace, numbered
/// slurs, explicit natural/cautionary/parenthesized accidentals, multi-verse
/// lyrics). `None` for legacy `v1` and `v2` inputs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FullNoteExt {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub grace_slash: bool,
    /// Quarter-tone microtone token (`"q#"`, `"qb"`, `"3q#"`, `"3qb"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub microtone: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub explicit_natural: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub acc_cautionary: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub acc_parentheses: bool,
    /// Stem direction (`"up"` | `"down"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stem: Option<String>,
    /// Primary beam state (`"begin"` | `"continue"` | `"end"` | `"backward hook"` | `"forward hook"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beam: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unpitched: bool,
    /// Notehead shape (`"x"`, `"diamond"`, `"slash"`, `"triangle"`, `"circle-x"`, `"square"`,
    /// `"slashed"`, `"circled"`, `"cross"`, `"inverted triangle"`, `"cluster"`, `"none"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notehead: Option<String>,
    /// Parenthesized notehead (`<notehead parentheses="yes">`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub notehead_paren: bool,
    /// Notehead filled override (`Some(true)` = `filled="yes"`, `Some(false)` = `filled="no"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notehead_filled: Option<bool>,
    /// Bracketed editorial accidental (`<accidental bracket="yes">`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub acc_bracket: bool,
    /// Compound accidental (`"natural-sharp"` | `"natural-flat"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acc_compound: Option<String>,
    /// Invisible polyphonic spacer rest (`<rest print-object="no"/>`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden_rest: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tab_string: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tab_fret: Option<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tab_bend: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub tab_hopo: bool,
    /// Absolute 1-based cross-staff target (`xstaff-N`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xstaff_abs: Option<u32>,
    /// Numbered slur starts (`slur-1..4-open`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slur_starts: Vec<u8>,
    /// Numbered slur stops (`slur-1..4-close`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slur_stops: Vec<u8>,
    /// Explicit unnumbered `slur-start` alongside numbered `slur_starts`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slur_start_unnum: bool,
    /// Explicit unnumbered `slur-stop` alongside numbered `slur_stops`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slur_stop_unnum: bool,
    /// Multi-verse lyrics: `(verse, syllabic, text, extend)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lyrics: Vec<(u32, Option<String>, String, bool)>,
    /// True when this rest originated from a whole-measure rest (`bar-rest` / `<rest measure="yes"/>`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub measure_rest: bool,
    /// Engraved pitch position `(step, octave)` for a positioned rest (`<rest><display-step>...</display-step><display-octave>...</display-octave></rest>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest_display: Option<(char, i32)>,
}

/// Optional `bekern-full` (Layer 0) part/staff extensions.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullPartExt {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub part_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staff_lines: Option<u32>,
    /// Staff-group symbol (`"brace"`, `"bracket"`, `"barline"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_symbol: Option<String>,
    /// Explicit `<part-group type="stop"/>` after this part (`<group-stop>`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub group_stop: bool,
    /// Transposition `(diatonic, chromatic)` (written-to-sounding).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transpose: Option<(i32, i32)>,
    /// Abbreviated part name (`<part-abbreviation>` / `<shortName>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_name: Option<String>,
    /// MusicXML `<instrument-sound>` / MuseScore `<instrumentId>`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instrument_sound: Option<String>,
    /// 1-based General MIDI program number (`1..=128`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub midi_program: Option<u8>,
    /// MusicXML `<octave-change>` inside `<transpose>` (e.g. `-1` for Tenor Sax / Contrabass, `+1` for Piccolo).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transpose_octave: Option<i32>,
    /// Named TAB staff tuning (`"tuning-guitar-std"` or `"tuning-lute-ren"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staff_tuning: Option<String>,
}

/// Optional `bekern-full` (Layer 0) measure-level extensions.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FullMeasureExt {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pickup: bool,
    /// Actual duration in beats of a `<pickup>` measure (when shorter than the
    /// nominal time-signature bar length) so MusicXML round-trip avoids padding
    /// the pickup bar with trailing rests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pickup_beats: Option<f64>,
    /// Exact printed duration in beats of an irregular (errata/cadenza) measure
    /// when `!pickup && |actual - nominal| > 1e-6`, isolating the measure
    /// without shifting downstream measure numbers or barlines.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_beats: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multirest: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measure_repeat: Option<u32>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub inst_change: bool,
    /// Target instrument name for mid-piece instrument change / doubling (e.g. `"Flute"`, `"English Horn"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inst_change_name: Option<String>,
    /// Mid-piece transposition change `(diatonic, chromatic)` (written-to-sounding; total or within-octave).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transpose: Option<(i32, i32)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub navigation: Vec<String>,
    /// Cutaway hidden staff in this measure (`<staff-details print-object="no"/>`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub staff_hidden: bool,
    /// Slash notation transition (`Some(true)` = `<slash-start>`, `Some(false)` = `<slash-stop>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slash_style: Option<bool>,
    /// Stemmed rhythmic-slash notation (`use-stems="yes"` on `<slash type="start"/>`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slash_use_stems: bool,
    /// Intra-bar beat repeat (`Some(1)` = `brep-1`, `Some(2)` = `brep-2`, `Some(0)` = `brep-stop`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beat_repeat: Option<u8>,
    /// Explicit closing volta edge (`"stop"` or `"discontinue"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volta_stop: Option<String>,
    /// Time signature symbol (`"common"`, `"cut"`, `"senza-misura"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_symbol: Option<String>,
    /// Additive `<beats>` expression (e.g. `"3+2+2"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_beats_expr: Option<String>,
}

/// One note (or rest) of the input list.
///
/// * `pitch`: scientific pitch like `"C4"`, `"F#5"`, `"Bb3"`, `"Gx2"`
///   (`x` = double sharp). A trailing `+NNc`/`-NNc` cents suffix
///   (e.g. `"A4+30c"`) is rounded to the nearest semitone and logged as loss.
/// * `rest: true` (or missing pitch with `rest: true`) marks a rest.
/// * `onset` / `dur` are in beats (quarter-note units).
/// * `voice` is 1-based; simultaneous same-voice onsets become chords.
/// * `grace`: a grace note (occupies no time; `dur` is the engraved
///   display value used for `<type>`). Renders with `<grace/>` and no
///   `<duration>`, so it scores as a zero-duration event.
/// * `slur_start` / `slur_stop`: slur spanner endpoints on this note.
/// * `articulations`: closed subset (`"stacc"`, `"accent"`, `"tenuto"`,
///   `"fermata"`), rendered into `<notations>`.
/// * `tie_start` / `tie_stop`: tie links (rendered as `<tie>`/`<tied>`;
///   link-faithful, never merged here — merging is the caller's choice).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteInput {
    #[serde(default)]
    pub pitch: Option<String>,
    #[serde(default)]
    pub rest: bool,
    pub onset: f64,
    pub dur: f64,
    #[serde(default = "default_voice")]
    pub voice: u32,
    #[serde(default)]
    pub lyric: Option<String>,
    #[serde(default)]
    pub grace: bool,
    /// Optional grace-group ID distinguishing sequential grace notes (distinct
    /// `Some(id)` values) from simultaneous grace-chord tones (matching
    /// `Some(id)`). `None` preserves legacy same-onset grace-chord merging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grace_group: Option<u32>,
    #[serde(default)]
    pub slur_start: bool,
    #[serde(default)]
    pub slur_stop: bool,
    #[serde(default)]
    pub articulations: Vec<String>,
    #[serde(default)]
    pub tie_start: bool,
    #[serde(default)]
    pub tie_stop: bool,
    /// Explicit rational tuplet `(actual_notes, normal_notes)` (e.g. `(3, 2)`,
    /// `(6, 4)`, `(11, 8)`). When present, MusicXML rendering emits exact
    /// `<time-modification>` and written `<type>` instead of guessing from ticks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuplet: Option<(u32, u32)>,
    /// Cue-sized note (`<cue/>`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cue: bool,
    /// Relative cross-staff shift (`-1` = `xstaff-up`, `+1` = `xstaff-down`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xstaff: Option<i8>,
    /// Optional `bekern-full` 4-layer note extensions (`None` for legacy v1/v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full: Option<Box<FullNoteExt>>,
}

impl Default for NoteInput {
    fn default() -> Self {
        Self {
            pitch: None,
            rest: false,
            onset: 0.0,
            dur: 1.0,
            voice: default_voice(),
            lyric: None,
            grace: false,
            grace_group: None,
            slur_start: false,
            slur_stop: false,
            articulations: Vec::new(),
            tie_start: false,
            tie_stop: false,
            tuplet: None,
            cue: false,
            xstaff: None,
            full: None,
        }
    }
}

impl NoteInput {
    /// Construct a pitched note in voice 1 at `onset` beats with duration `dur` beats.
    pub fn note(pitch: impl Into<String>, onset: f64, dur: f64) -> Self {
        Self {
            pitch: Some(pitch.into()),
            onset,
            dur,
            ..Self::default()
        }
    }

    /// Construct an explicit rest in voice 1 at `onset` beats with duration `dur` beats.
    pub fn rest(onset: f64, dur: f64) -> Self {
        Self {
            rest: true,
            onset,
            dur,
            ..Self::default()
        }
    }

    /// Set the 1-based voice number on this note.
    pub fn with_voice(mut self, voice: u32) -> Self {
        self.voice = voice;
        self
    }
}

/// One named part (staff system) holding an unordered note list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartInput {
    #[serde(default = "default_part_name")]
    pub name: String,
    #[serde(default)]
    pub notes: Vec<NoteInput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clef_sign: Option<char>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clef_line: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clef_octave_change: Option<i32>,
    /// Optional per-part initial key signature in fifths (overrides `ScoreInput.key_fifths`
    /// for transposing instruments such as Bb clarinet + piano).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_fifths: Option<i32>,
    /// Part/staff-scoped measure overrides (mid-piece clefs, dynamics, hairpins).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub measure_attrs: Vec<MeasureAttr>,
    /// Optional `bekern-full` Layer 0 part extensions (`None` for legacy v1/v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full: Option<Box<FullPartExt>>,
}

impl Default for PartInput {
    fn default() -> Self {
        Self {
            name: default_part_name(),
            notes: Vec::new(),
            clef_sign: None,
            clef_line: None,
            clef_octave_change: None,
            key_fifths: None,
            measure_attrs: Vec::new(),
            full: None,
        }
    }
}

fn default_part_name() -> String {
    "Part 1".to_string()
}

/// Cursor-anchored event within a measure (`bekern+v2` inline dynamics,
/// hairpins, ottava shifts, and mid-bar clef/key/time changes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimedEvent {
    /// Beat offset within the measure (`0.0` = beat 0 / measure start).
    pub onset_beats: f64,
    /// Event kind: `"dynamic"`, `"hairpin"`, `"ottava"`, `"clef"`, `"key"`, `"time"`.
    pub kind: String,
    /// Event payload (e.g. `"f"`, `"cresc"`, `"dim"`, `"stop"`, `"8va"`, `"8vb"`,
    /// `"G-2"`, `"F-4-8vb"`, `"+2"`, `"3-4"`).
    pub value: String,
}

/// Measure-scoped notation state changes (bekern+ mid-stream headers,
/// dynamics, hairpins, barlines, voltas, and cursor-anchored inline events).
/// `measure` is 1-based.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MeasureAttr {
    pub measure: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clef_sign: Option<char>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clef_line: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clef_octave_change: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_fifths: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time: Option<TimeSig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic: Option<String>,
    /// Additional dynamics in order when a measure contains more than one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dynamics: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hairpin: Option<String>,
    /// Additional hairpin events in order when a measure contains more than one
    /// (e.g. `cresc` followed by `stop` in the same measure).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hairpins: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub barline_left: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub barline_right: Option<String>,
    /// Volta / ending bracket number at measure start (e.g. `"1"`, `"2"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volta: Option<String>,
    /// Cursor-anchored inline events (dynamics, hairpins, ottavas, mid-bar
    /// clef/key/time changes) placed at their exact beat offset within the measure.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub timed_events: Vec<TimedEvent>,
    /// Optional `bekern-full` Layer 0 measure extensions (`None` for legacy v1/v2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full: Option<Box<FullMeasureExt>>,
    /// True when this measure starts a new engraved system (`<sys>` in bekern),
    /// emitted as `<print new-system="yes"/>` at the top of `<measure>`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub new_system: bool,
    /// True when this measure starts a new engraved page (`<page>` in bekern),
    /// emitted as `<print new-page="yes"/>` in MusicXML and `<LayoutBreak><subtype>page</subtype></LayoutBreak>` in `.mscx`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub new_page: bool,
}

impl MeasureAttr {
    /// Append a dynamic mark without overwriting an earlier dynamic in the same measure.
    pub fn push_dynamic(&mut self, dyn_name: impl Into<String>) {
        let d = dyn_name.into();
        if self.dynamic.is_none() {
            self.dynamic = Some(d);
        } else {
            self.dynamics.push(d);
        }
    }

    /// All dynamic marks in this measure in order (`dynamic` followed by `dynamics`).
    pub fn all_dynamics(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(usize::from(self.dynamic.is_some()) + self.dynamics.len());
        if let Some(d) = self.dynamic.as_deref() {
            out.push(d);
        }
        out.extend(self.dynamics.iter().map(String::as_str));
        out
    }

    /// Append a hairpin event without overwriting an earlier hairpin in the same measure.
    pub fn push_hairpin(&mut self, hp: impl Into<String>) {
        let h = hp.into();
        if self.hairpin.is_none() {
            self.hairpin = Some(h);
        } else {
            self.hairpins.push(h);
        }
    }

    /// All hairpin events in this measure in order (`hairpin` followed by `hairpins`).
    pub fn all_hairpins(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(usize::from(self.hairpin.is_some()) + self.hairpins.len());
        if let Some(h) = self.hairpin.as_deref() {
            out.push(h);
        }
        out.extend(self.hairpins.iter().map(String::as_str));
        out
    }
}

/// Top-level JSON document. Either `parts` or the flat `notes` shorthand
/// (which becomes one part named `part_name`) must be non-empty.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreInput {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    #[serde(default)]
    pub composer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyricist: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arranger: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copyright: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page_number: Option<String>,
    #[serde(default = "default_divisions")]
    pub divisions: u32,
    #[serde(default)]
    pub time: Option<TimeSig>,
    /// Key signature in fifths: 0 = C major, 1 = G, -1 = F, ...
    #[serde(default)]
    pub key_fifths: i32,
    #[serde(default)]
    pub parts: Vec<PartInput>,
    #[serde(default)]
    pub notes: Vec<NoteInput>,
    #[serde(default)]
    pub part_name: Option<String>,
    /// Measure-scoped overrides (see [`MeasureAttr`]); empty when the
    /// score carries none.
    #[serde(default)]
    pub measure_attrs: Vec<MeasureAttr>,
    /// When true, bypasses post-hoc model-masking heuristics during serialization
    /// (set from `DecodeOptions::learned_first_v47`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub learned_first_v47: bool,
}

impl Default for ScoreInput {
    fn default() -> Self {
        Self {
            title: None,
            subtitle: None,
            composer: None,
            lyricist: None,
            arranger: None,
            copyright: None,
            page_number: None,
            divisions: SCORE_DIVISIONS,
            time: None,
            key_fifths: 0,
            parts: Vec::new(),
            notes: Vec::new(),
            part_name: None,
            measure_attrs: Vec::new(),
            learned_first_v47: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Internal model (integer ticks)
// ---------------------------------------------------------------------------

/// A pitch or rest with absolute tick positions.
///
/// `grace` notes are zero-width (they occupy no time): `dur_ticks`
/// carries the engraved display value for `<type>` only, and layout
/// never advances the cursor for them.
#[derive(Debug, Clone)]
pub struct ScoreNote {
    pub step: char,
    pub alter: i32,
    pub octave: i32,
    pub midi: i32,
    pub start_ticks: i64,
    pub dur_ticks: i64,
    pub voice: u32,
    pub rest: bool,
    pub measure_rest: bool,
    pub lyric: Option<String>,
    pub grace: bool,
    pub grace_group: Option<u32>,
    pub slur_start: bool,
    pub slur_stop: bool,
    pub articulations: Vec<String>,
    pub tie_start: bool,
    pub tie_stop: bool,
    pub tuplet: Option<(u32, u32)>,
    pub cue: bool,
    pub xstaff: Option<i8>,
    pub full: Option<Box<FullNoteExt>>,
}

/// Simultaneous same-voice notes sharing one onset/duration.
#[derive(Debug, Clone)]
pub struct ChordGroup {
    pub start_ticks: i64,
    pub dur_ticks: i64,
    pub voice: u32,
    pub members: Vec<ScoreNote>,
}

#[derive(Debug, Clone)]
pub struct Part {
    pub name: String,
    pub groups: Vec<ChordGroup>,
    pub voices: Vec<u32>,
    pub end_ticks: i64,
    pub clef_sign: Option<char>,
    pub clef_line: Option<u32>,
    pub clef_octave_change: Option<i32>,
    pub key_fifths: Option<i32>,
    pub measure_attrs: Vec<MeasureAttr>,
    pub full: Option<Box<FullPartExt>>,
}

/// Fully resolved score plus the loss table accumulated while building it.
#[derive(Debug, Clone)]
pub struct Score {
    pub title: String,
    pub subtitle: Option<String>,
    pub composer: Option<String>,
    pub lyricist: Option<String>,
    pub arranger: Option<String>,
    pub copyright: Option<String>,
    pub page_number: Option<String>,
    pub divisions: u32,
    pub beats: u32,
    pub beat_type: u32,
    pub key_fifths: i32,
    pub parts: Vec<Part>,
    pub measure_attrs: Vec<MeasureAttr>,
    pub learned_first_v47: bool,
}

impl Default for Score {
    fn default() -> Self {
        Self {
            title: "Untitled".to_string(),
            subtitle: None,
            composer: None,
            lyricist: None,
            arranger: None,
            copyright: None,
            page_number: None,
            divisions: SCORE_DIVISIONS,
            beats: 4,
            beat_type: 4,
            key_fifths: 0,
            parts: Vec::new(),
            measure_attrs: Vec::new(),
            learned_first_v47: false,
        }
    }
}

/// Canonical rational tick-grid snap (`8_168_160 = 480_480 * 17`) shared across
/// `decode.rs`, `Score::measure_windows()`, and `musicxml_import.rs`.
pub(crate) const RATIONAL_SNAP_GRID: f64 = 8_168_160.0;

pub(crate) fn snap_actual_beats(beats: f64) -> f64 {
    (beats * RATIONAL_SNAP_GRID).round() / RATIONAL_SNAP_GRID
}

impl Score {
    pub fn measure_ticks(&self) -> i64 {
        let num = self.beats as i128 * self.divisions as i128 * 4;
        let den = self.beat_type.max(1) as i128;
        (num / den).clamp(1, i64::MAX as i128) as i64
    }

    /// Maximum number of measures allowed in a single [`Score`] to prevent
    /// adversarial OOM (e.g. a single note at `onset: 1e7` in `1/32` time).
    pub const MAX_MEASURES: usize = 100_000;

    /// Count measures without allocating the full window vector, returning
    /// `Err(limit + 1)` immediately if the score exceeds `limit`.
    pub fn measure_count_bounded(&self, limit: usize) -> Result<usize, usize> {
        let end = self
            .parts
            .iter()
            .map(|p| p.end_ticks)
            .max()
            .unwrap_or(0)
            .max(1);
        let mut count = 0usize;
        let mut cur = 0i64;
        let mut beats = self.beats;
        let mut beat_type = self.beat_type;
        let mut m = 1u32;
        while cur < end {
            count += 1;
            if count > limit {
                return Err(count);
            }
            if let Some(t) = measure_attr(self, m).and_then(|a| a.time).or_else(|| {
                self.parts
                    .iter()
                    .find_map(|p| part_measure_attr(p, m).and_then(|a| a.time))
            }) {
                beats = t.beats;
                beat_type = t.beat_type;
            }
            let nominal_128 =
                (beats as i128 * self.divisions as i128 * 4 / beat_type.max(1) as i128).max(1);
            let nominal = nominal_128.min(i64::MAX as i128) as i64;
            let full_ext = measure_attr(self, m)
                .and_then(|a| a.full.as_deref())
                .or_else(|| {
                    self.parts
                        .iter()
                        .find_map(|p| part_measure_attr(p, m).and_then(|a| a.full.as_deref()))
                });
            let step_ticks = match full_ext {
                Some(f) => match f.actual_beats {
                    Some(ab) if ab > 1e-6 => {
                        let ab_s = snap_actual_beats(ab);
                        ((ab_s * self.divisions as f64).round() as i64).max(1)
                    }
                    _ => nominal,
                },
                None => nominal,
            };
            let next_cur = cur as i128 + step_ticks as i128;
            if next_cur >= end as i128 || next_cur > i64::MAX as i128 {
                break;
            }
            cur = next_cur as i64;
            m = m.saturating_add(1);
        }
        Ok(count)
    }

    /// Per-measure `[start_ticks, end_ticks)` windows respecting any
    /// mid-stream time-signature changes, pickups, and isolated `actual_beats`
    /// errata measures in `measure_attrs`.
    pub fn measure_windows(&self) -> Vec<(i64, i64)> {
        let end = self
            .parts
            .iter()
            .map(|p| p.end_ticks)
            .max()
            .unwrap_or(0)
            .max(1);
        let mut windows = Vec::new();
        let mut cur = 0i64;
        let mut beats = self.beats;
        let mut beat_type = self.beat_type;
        let mut m = 1u32;
        while cur < end && windows.len() < Self::MAX_MEASURES {
            if let Some(t) = measure_attr(self, m).and_then(|a| a.time).or_else(|| {
                self.parts
                    .iter()
                    .find_map(|p| part_measure_attr(p, m).and_then(|a| a.time))
            }) {
                beats = t.beats;
                beat_type = t.beat_type;
            }
            let nominal_128 =
                (beats as i128 * self.divisions as i128 * 4 / beat_type.max(1) as i128).max(1);
            let nominal = nominal_128.min(i64::MAX as i128) as i64;
            let full_ext = measure_attr(self, m)
                .and_then(|a| a.full.as_deref())
                .or_else(|| {
                    self.parts
                        .iter()
                        .find_map(|p| part_measure_attr(p, m).and_then(|a| a.full.as_deref()))
                });
            let (mlen, advance) = match full_ext {
                Some(f) if f.pickup => {
                    let ml = match f.pickup_beats {
                        Some(pb) if pb > 1e-6 => {
                            let pb_s = snap_actual_beats(pb);
                            ((pb_s * self.divisions as f64).round() as i64).clamp(1, nominal)
                        }
                        _ => nominal,
                    };
                    let adv = match f.actual_beats {
                        Some(ab) if ab > 1e-6 => {
                            let ab_s = snap_actual_beats(ab);
                            ((ab_s * self.divisions as f64).round() as i64).max(1)
                        }
                        _ => nominal,
                    };
                    (ml, adv)
                }
                Some(f) => match f.actual_beats {
                    Some(ab) if ab > 1e-6 => {
                        let ab_s = snap_actual_beats(ab);
                        let ml = ((ab_s * self.divisions as f64).round() as i64).max(1);
                        (ml, ml)
                    }
                    _ => (nominal, nominal),
                },
                None => (nominal, nominal),
            };
            let end_w = (cur as i128 + mlen as i128).min(i64::MAX as i128) as i64;
            windows.push((cur, end_w));
            let next_cur = cur as i128 + advance as i128;
            if next_cur >= end as i128 || next_cur > i64::MAX as i128 {
                break;
            }
            cur = next_cur as i64;
            m = m.saturating_add(1);
        }
        windows
    }

    pub fn measure_count(&self) -> usize {
        self.measure_windows().len()
    }
}

// ---------------------------------------------------------------------------
// Loss table
// ---------------------------------------------------------------------------

/// One lossy (or informational) approximation. `severity` is `"loss"` when
/// the output no longer encodes the input exactly, `"info"` for lossless
/// normalisation (gap rests, sorting) worth knowing about.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LossEntry {
    pub severity: String,
    pub kind: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub part: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note_index: Option<usize>,
}

/// Ordered loss/info log for one conversion run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LossTable {
    pub entries: Vec<LossEntry>,
}

impl LossTable {
    fn push(
        &mut self,
        severity: &str,
        kind: &str,
        message: String,
        part: Option<String>,
        note_index: Option<usize>,
    ) {
        self.entries.push(LossEntry {
            severity: severity.to_string(),
            kind: kind.to_string(),
            message,
            part,
            note_index,
        });
    }

    pub fn loss_count(&self) -> usize {
        self.entries.iter().filter(|e| e.severity == "loss").count()
    }

    pub fn is_lossless(&self) -> bool {
        self.loss_count() == 0
    }

    /// Count of entries grouped by `kind` (sorted deterministically).
    pub fn counts_by_kind(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for e in &self.entries {
            *counts.entry(e.kind.clone()).or_insert(0) += 1;
        }
        counts
    }

    /// Compact one-line summary of losses and informational entries.
    pub fn summary(&self) -> String {
        if self.entries.is_empty() {
            return "lossless (0 entries)".to_string();
        }
        let losses = self.loss_count();
        let infos = self.entries.len() - losses;
        let by_kind: Vec<String> = self
            .counts_by_kind()
            .into_iter()
            .map(|(k, n)| format!("{k}={n}"))
            .collect();
        format!("{losses} loss(es), {infos} info ({})", by_kind.join(", "))
    }
}

impl fmt::Display for LossTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.summary())?;
        for e in &self.entries {
            write!(f, "\n  [{}] {}: {}", e.severity, e.kind, e.message)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Validation issues
// ---------------------------------------------------------------------------

/// One validator finding; `severity` is `"error"` or `"warning"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Issue {
    pub severity: String,
    pub code: String,
    pub message: String,
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}: {}", self.severity, self.code, self.message)
    }
}

fn error(code: &str, message: String) -> Issue {
    Issue {
        severity: "error".to_string(),
        code: code.to_string(),
        message,
    }
}

fn warning(code: &str, message: String) -> Issue {
    Issue {
        severity: "warning".to_string(),
        code: code.to_string(),
        message,
    }
}

pub fn has_errors(issues: &[Issue]) -> bool {
    issues.iter().any(|i| i.severity == "error")
}

// ---------------------------------------------------------------------------
// Pitch parsing (delegates to `crate::pitch`)
// ---------------------------------------------------------------------------

/// Parse `"F#5"`, `"Bb3"`, `"Gx2"`, `"A4+30c"`.
/// Returns `(step, alter, octave, midi, cents_rounded: Option<i32>)`.
///
/// Only re-spells `(step, alter, octave)` when microtonal rounding shifts the
/// MIDI note number, so e.g. `"Bb4+10c"` preserves its flat spelling.
fn parse_pitch(s: &str) -> Result<(char, i32, i32, i32, Option<i32>), String> {
    let parsed = crate::pitch::parse_pitch(s)?;
    let base_midi = crate::pitch::pitch_to_midi(parsed.step, parsed.alter, parsed.octave);
    let rounded_midi = ((base_midi as f64) + parsed.cents / 100.0).round() as i32;
    let cents_rounded = if parsed.cents != 0.0 {
        Some(parsed.cents.round() as i32)
    } else {
        None
    };
    if rounded_midi != base_midi {
        let (st, al, oct) = crate::pitch::midi_to_pitch(rounded_midi as u8, false);
        Ok((st, al, oct, rounded_midi, cents_rounded))
    } else {
        Ok((
            parsed.step,
            parsed.alter,
            parsed.octave,
            rounded_midi,
            cents_rounded,
        ))
    }
}

// ---------------------------------------------------------------------------
// Duration -> MusicXML type + dots
// ---------------------------------------------------------------------------

/// Map tick duration to `(type name, dots, actual ticks)`.
/// `actual != ticks` means the caller must log `duration-quantized` loss.
///
/// A base of `divisions / 2^k` ticks is only exact when `divisions` is a
/// multiple of `2^k`; otherwise that type (and shorter ones) cannot be
/// written exactly and is skipped, so quantisation records real loss.
pub fn quantize_duration(ticks: i64, divisions: u32) -> (&'static str, u8, i64) {
    // (type name, divisor of divisions for one base unit; negative = multiply)
    const BASES: [(&str, i64); 12] = [
        ("maxima", -32),
        ("long", -16),
        ("breve", -8),
        ("whole", -4),
        ("half", -2),
        ("quarter", 1),
        ("eighth", 2),
        ("16th", 4),
        ("32nd", 8),
        ("64th", 16),
        ("128th", 32),
        ("256th", 64),
    ];
    let d = divisions as i64;
    let mut best: Option<(&'static str, u8, i64)> = None;
    let mut best_dist = i64::MAX;
    let mut best_dots = u8::MAX;
    for (name, unit) in BASES {
        let base = if unit < 0 {
            d * -unit
        } else if d % unit == 0 {
            d / unit
        } else if name == "256th" && d >= 64 {
            (d + unit / 2) / unit
        } else {
            continue;
        };
        if base <= 0 {
            continue;
        }
        let max_dots = if name == "256th" && d % unit != 0 {
            0
        } else {
            3
        };
        for dots in 0u8..=max_dots {
            // value = base * (2 - 2^-dots)
            let num = base * ((1 << (dots + 1)) - 1);
            let den = 1 << dots;
            if num % den != 0 {
                continue;
            }
            let value = num / den;
            if value <= 0 {
                continue;
            }
            let dist = (value - ticks).abs();
            if dist < best_dist || (dist == best_dist && dots < best_dots) {
                best_dist = dist;
                best_dots = dots;
                best = Some((name, dots, value));
            }
        }
    }
    best.unwrap_or(("64th", 0, d / 16))
}

// ---------------------------------------------------------------------------
// Score assembly
// ---------------------------------------------------------------------------

/// True when the input carries no notes at all (mirrors [`parse_score`]'s
/// `"score has no notes"` gate, without string-matching it): either `parts`
/// is non-empty-but-all-empty, or the flat `notes` shorthand is empty.
/// Scoring CLIs use this to route empty references to the exact-match
/// column instead of erroring.
pub fn is_empty_score_input(input: &ScoreInput) -> bool {
    if !input.parts.is_empty() {
        input.parts.iter().all(|p| p.notes.is_empty())
    } else {
        input.notes.is_empty()
    }
}

/// Count pitched (non-rest) chord members across all parts. Empty
/// references (zero here) score through the exact-match column, never a
/// bare F1 float; a zero here with a non-empty reference stays an
/// included F1 = 0.0.
pub fn score_pitched_count(score: &Score) -> usize {
    score
        .parts
        .iter()
        .flat_map(|p| p.groups.iter())
        .flat_map(|g| g.members.iter())
        .filter(|m| !m.rest)
        .count()
}

/// Build a [`Score`] + [`LossTable`] from validated-or-raw input.
///
/// Hard errors (`Err`): non-positive divisions/time, negative onsets,
/// non-positive durations, unparseable or out-of-range pitches, empty score.
/// Approximations (`LossTable`): microtone rounding, duration quantisation,
/// overlap clamping/drops, inserted gap rests.
pub fn parse_score(input: &ScoreInput) -> Result<(Score, LossTable), String> {
    const MAX_DIVISIONS: u32 = 8_168_160;
    const MAX_TIME_BEATS: u32 = 256;
    if input.divisions == 0 || input.divisions > MAX_DIVISIONS {
        return Err(format!(
            "divisions {} out of range (must be in 1..={MAX_DIVISIONS})",
            input.divisions
        ));
    }
    let beats = input.time.map(|t| t.beats).unwrap_or(4);
    let beat_type = input.time.map(|t| t.beat_type).unwrap_or(4);
    if beats == 0 || beats > MAX_TIME_BEATS || beat_type == 0 {
        return Err(format!(
            "time beats {beats} / beat_type {beat_type} out of range (beats must be in 1..={MAX_TIME_BEATS})"
        ));
    }
    if !matches!(beat_type, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
        return Err(format!("unsupported beat_type {beat_type}"));
    }
    let validate_attr_time = |t: TimeSig| -> Result<(), String> {
        if t.beats == 0 || t.beats > MAX_TIME_BEATS {
            return Err(format!(
                "measure_attrs time beats {} out of range (must be in 1..={MAX_TIME_BEATS})",
                t.beats
            ));
        }
        if !matches!(t.beat_type, 1 | 2 | 4 | 8 | 16 | 32 | 64) {
            return Err(format!(
                "measure_attrs unsupported beat_type {}",
                t.beat_type
            ));
        }
        Ok(())
    };
    for ma in &input.measure_attrs {
        if let Some(t) = ma.time {
            validate_attr_time(t)?;
        }
    }
    for p in &input.parts {
        for ma in &p.measure_attrs {
            if let Some(t) = ma.time {
                validate_attr_time(t)?;
            }
        }
    }

    type RawPart<'a> = (
        String,
        &'a [NoteInput],
        Option<char>,
        Option<u32>,
        Option<i32>,
        Option<i32>,
        &'a [MeasureAttr],
        Option<&'a FullPartExt>,
    );
    let raw_parts: Vec<RawPart<'_>> = if !input.parts.is_empty() {
        input
            .parts
            .iter()
            .map(|p| {
                (
                    if p.name.is_empty() {
                        "Part 1".to_string()
                    } else {
                        p.name.clone()
                    },
                    p.notes.as_slice(),
                    p.clef_sign,
                    p.clef_line,
                    p.clef_octave_change,
                    p.key_fifths,
                    p.measure_attrs.as_slice(),
                    p.full.as_deref(),
                )
            })
            .collect()
    } else {
        vec![(
            input
                .part_name
                .clone()
                .unwrap_or_else(|| "Part 1".to_string()),
            input.notes.as_slice(),
            None,
            None,
            None,
            None,
            &[],
            None,
        )]
    };
    if raw_parts
        .iter()
        .all(|(_, n, _, _, _, _, _, _)| n.is_empty())
    {
        return Err("score has no notes".to_string());
    }

    let mut losses = LossTable::default();
    let mut parts = Vec::new();
    for (
        pname,
        notes,
        clef_sign,
        clef_line,
        clef_octave_change,
        part_key_fifths,
        part_attrs,
        part_full,
    ) in &raw_parts
    {
        if notes.is_empty() {
            continue;
        }
        // Materialise tick notes.
        let mut tick_notes: Vec<(usize, ScoreNote)> = Vec::new();
        for (i, n) in notes.iter().enumerate() {
            if !n.onset.is_finite() || !n.dur.is_finite() {
                return Err(format!("part {pname:?} note {i}: onset/dur must be finite"));
            }
            const MAX_BEATS: f64 = 1e7;
            if n.onset < 0.0 || n.onset > MAX_BEATS {
                return Err(format!(
                    "part {pname:?} note {i}: onset {} out of range (must be in 0..={MAX_BEATS})",
                    n.onset
                ));
            }
            if n.dur <= 0.0 || n.dur > MAX_BEATS {
                return Err(format!(
                    "part {pname:?} note {i}: dur {} out of range (must be in (0, {MAX_BEATS}])",
                    n.dur
                ));
            }
            if n.voice == 0 {
                return Err(format!("part {pname:?} note {i}: voice must be >= 1"));
            }
            let start = (n.onset * input.divisions as f64).round() as i64;
            let dur = (n.dur * input.divisions as f64).round() as i64;
            if dur <= 0 {
                return Err(format!(
                    "part {pname:?} note {i}: duration {} beats rounds to zero ticks at divisions {}",
                    n.dur, input.divisions
                ));
            }
            let is_rest = n.rest
                || n.pitch
                    .as_ref()
                    .map(|p| p.trim().is_empty())
                    .unwrap_or(true);
            if is_rest {
                tick_notes.push((
                    i,
                    ScoreNote {
                        step: 'C',
                        alter: 0,
                        octave: 4,
                        midi: 60,
                        start_ticks: start,
                        dur_ticks: dur,
                        voice: n.voice,
                        rest: true,
                        measure_rest: n.full.as_deref().is_some_and(|f| f.measure_rest),
                        lyric: n.lyric.clone(),
                        grace: n.grace,
                        grace_group: n.grace_group,
                        slur_start: n.slur_start,
                        slur_stop: n.slur_stop,
                        articulations: n.articulations.clone(),
                        tie_start: n.tie_start,
                        tie_stop: n.tie_stop,
                        tuplet: n.tuplet,
                        cue: n.cue,
                        xstaff: n.xstaff,
                        full: n.full.clone(),
                    },
                ));
                continue;
            }
            let pitch = n.pitch.clone().unwrap();
            let (step, alter, octave, midi, cents) =
                parse_pitch(&pitch).map_err(|e| format!("part {pname:?} note {i}: {e}"))?;
            if let Some(c) = cents {
                losses.push(
                    "loss",
                    "pitch-microtone-rounded",
                    format!("pitch {pitch:?} carries {c:+} cents; rounded to MIDI {midi}"),
                    Some(pname.clone()),
                    Some(i),
                );
            }
            // Note: `dur` stays exact in ticks. Only the displayed
            // MusicXML <type> is approximated at render time (logged there);
            // <duration> always carries the exact tick count, so measure
            // sums hold exactly.
            tick_notes.push((
                i,
                ScoreNote {
                    step,
                    alter,
                    octave,
                    midi,
                    start_ticks: start,
                    dur_ticks: dur,
                    voice: n.voice,
                    rest: false,
                    measure_rest: false,
                    lyric: n.lyric.clone(),
                    grace: n.grace,
                    grace_group: n.grace_group,
                    slur_start: n.slur_start,
                    slur_stop: n.slur_stop,
                    articulations: n.articulations.clone(),
                    tie_start: n.tie_start,
                    tie_stop: n.tie_stop,
                    tuplet: n.tuplet,
                    cue: n.cue,
                    xstaff: n.xstaff,
                    full: n.full.clone(),
                },
            ));
        }

        // Sort by (start, voice, grace-first, midi); input order need
        // not be sorted. Grace leads its onset so the scorer reads it
        // at the pre-note cursor, matching document order on the way
        // in (a grace sorted after its note would read a full note
        // later). `sort_by_key` is stable, so remaining ties keep
        // input order.
        tick_notes.sort_by_key(|(_, n)| {
            (
                n.start_ticks,
                n.voice,
                !n.grace,
                n.grace_group.unwrap_or(0),
                n.midi,
            )
        });

        // Group simultaneous same-voice notes into chords; resolve overlaps.
        // Grace notes are zero-width: they never clamp, drop, or advance
        // the voice cursor, and chord-merge only with matching grace-ness
        // and grace_group (sequential grace notes carry distinct `Some(id)`
        // groups; legacy `None` merges by onset+duration as before).
        let mut groups: Vec<ChordGroup> = Vec::new();
        let mut cursor: BTreeMap<u32, i64> = BTreeMap::new();
        let mut max_voice: u32 = tick_notes.iter().map(|(_, n)| n.voice).max().unwrap_or(1);
        let mut auto_split_voices: Vec<u32> = Vec::new();
        const MAX_AUTO_SPLIT_VOICES: usize = 64;
        for (idx, mut n) in tick_notes {
            if n.grace {
                let merge = match groups.last() {
                    Some(g) => {
                        !g.members.is_empty()
                            && g.members[0].grace
                            && g.voice == n.voice
                            && g.start_ticks == n.start_ticks
                            && g.members[0].dur_ticks == n.dur_ticks
                            && g.members[0].grace_group == n.grace_group
                    }
                    None => false,
                };
                if merge {
                    groups.last_mut().unwrap().members.push(n);
                } else {
                    groups.push(ChordGroup {
                        start_ticks: n.start_ticks,
                        dur_ticks: 0,
                        voice: n.voice,
                        members: vec![n],
                    });
                }
                continue;
            }
            // Chord check first: a note starting at the same onset and duration
            // as an existing group in the same voice extends that chord, it is
            // not an overlap. Scan backward across the current onset so an
            // interleaved shorter auto-split note does not block chord merging.
            if !n.rest {
                if let Some(g) = groups
                    .iter_mut()
                    .rev()
                    .take_while(|g| g.start_ticks == n.start_ticks)
                    .find(|g| {
                        !g.members[0].rest
                            && !g.members[0].grace
                            && g.voice == n.voice
                            && g.dur_ticks == n.dur_ticks
                    })
                {
                    g.members.push(n);
                    continue;
                }
            }
            let cur = *cursor.get(&n.voice).unwrap_or(&0);
            if n.start_ticks < cur {
                let shift = cur - n.start_ticks;
                if n.dur_ticks <= shift {
                    if !n.rest {
                        let orig_voice = n.voice;
                        // 1. Reuse an existing auto-split voice chord at the same onset+duration.
                        if let Some(g) = groups
                            .iter_mut()
                            .rev()
                            .take_while(|g| g.start_ticks == n.start_ticks)
                            .find(|g| {
                                !g.members[0].rest
                                    && !g.members[0].grace
                                    && auto_split_voices.contains(&g.voice)
                                    && g.dur_ticks == n.dur_ticks
                            })
                        {
                            n.voice = g.voice;
                            losses.push(
                                "info",
                                "voice-auto-split",
                                format!(
                                    "note overlapping voice-{orig_voice} routed to voice-{}",
                                    n.voice
                                ),
                                Some(pname.clone()),
                                Some(idx),
                            );
                            g.members.push(n);
                            continue;
                        }
                        // 2. Reuse the first auto-split voice whose cursor is free at `n.start_ticks`,
                        //    or allocate a fresh voice ID above all declared voices.
                        let free_voice = auto_split_voices
                            .iter()
                            .copied()
                            .find(|&v| *cursor.get(&v).unwrap_or(&0) <= n.start_ticks)
                            .or_else(|| {
                                if auto_split_voices.len() < MAX_AUTO_SPLIT_VOICES
                                    && max_voice < u32::MAX
                                {
                                    max_voice += 1;
                                    auto_split_voices.push(max_voice);
                                    Some(max_voice)
                                } else {
                                    None
                                }
                            });
                        if let Some(target_v) = free_voice {
                            n.voice = target_v;
                            losses.push(
                                "info",
                                "voice-auto-split",
                                format!(
                                    "note overlapping voice-{orig_voice} routed to voice-{target_v}"
                                ),
                                Some(pname.clone()),
                                Some(idx),
                            );
                        } else {
                            losses.push(
                                "loss",
                                "note-dropped-overlap",
                                format!(
                                    "note fully covered by an earlier voice-{} note; dropped",
                                    n.voice
                                ),
                                Some(pname.clone()),
                                Some(idx),
                            );
                            continue;
                        }
                    } else {
                        losses.push(
                            "loss",
                            "note-dropped-overlap",
                            format!(
                                "rest fully covered by an earlier voice-{} note; dropped",
                                n.voice
                            ),
                            Some(pname.clone()),
                            Some(idx),
                        );
                        continue;
                    }
                } else {
                    losses.push(
                        "loss",
                        "overlap-clamped",
                        format!(
                            "onset moved +{shift} ticks to resolve voice-{} overlap",
                            n.voice
                        ),
                        Some(pname.clone()),
                        Some(idx),
                    );
                    n.start_ticks = cur;
                    n.dur_ticks -= shift;
                }
            }
            let end = n.start_ticks + n.dur_ticks;
            cursor.insert(n.voice, end);
            groups.push(ChordGroup {
                start_ticks: n.start_ticks,
                dur_ticks: n.dur_ticks,
                voice: n.voice,
                members: vec![n],
            });
        }

        let end_ticks = groups
            .iter()
            .map(|g| g.start_ticks + g.dur_ticks)
            .max()
            .unwrap_or(0);
        let mut voices: Vec<u32> = groups.iter().map(|g| g.voice).collect();
        voices.sort();
        voices.dedup();
        let mut p_measure_attrs = part_attrs.to_vec();
        if !p_measure_attrs.is_sorted_by_key(|a| a.measure) {
            p_measure_attrs.sort_by_key(|a| a.measure);
        }
        parts.push(Part {
            name: pname.clone(),
            groups,
            voices,
            end_ticks,
            clef_sign: *clef_sign,
            clef_line: *clef_line,
            clef_octave_change: *clef_octave_change,
            key_fifths: *part_key_fifths,
            measure_attrs: p_measure_attrs,
            full: part_full.map(|f| Box::new(f.clone())),
        });
    }

    let mut measure_attrs = input.measure_attrs.clone();
    if !measure_attrs.is_sorted_by_key(|a| a.measure) {
        measure_attrs.sort_by_key(|a| a.measure);
    }

    let score = Score {
        title: input
            .title
            .clone()
            .unwrap_or_else(|| "Untitled".to_string()),
        subtitle: input.subtitle.clone(),
        composer: input.composer.clone(),
        lyricist: input.lyricist.clone(),
        arranger: input.arranger.clone(),
        copyright: input.copyright.clone(),
        page_number: input.page_number.clone(),
        divisions: input.divisions,
        beats,
        beat_type,
        key_fifths: input.key_fifths,
        parts,
        measure_attrs,
        learned_first_v47: input.learned_first_v47,
    };
    if score.measure_count_bounded(Score::MAX_MEASURES).is_err() {
        return Err(format!(
            "score exceeds maximum of {} measures",
            Score::MAX_MEASURES
        ));
    }
    Ok((score, losses))
}

// ---------------------------------------------------------------------------
// MusicXML 3.1 rendering
// ---------------------------------------------------------------------------

/// XML-escape text content.
pub fn escape_xml(s: &str) -> String {
    if !s
        .bytes()
        .any(|b| matches!(b, b'&' | b'<' | b'>' | b'"' | b'\''))
    {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + 8);
    write_escaped_xml(&mut out, s);
    out
}

fn write_escaped_xml(out: &mut String, s: &str) {
    if !s
        .bytes()
        .any(|b| matches!(b, b'&' | b'<' | b'>' | b'"' | b'\''))
    {
        out.push_str(s);
        return;
    }
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
}

fn accidental_name(alter: i32) -> Option<&'static str> {
    match alter {
        1 => Some("sharp"),
        2 => Some("double-sharp"),
        -1 => Some("flat"),
        -2 => Some("flat-flat"),
        0 => None,
        _ => None,
    }
}

/// One rendered note/rest segment inside a measure.
struct Segment {
    note: ScoreNote,
    chord: bool, // <chord/> marker (non-first chord member)
    dur_ticks: i64,
    tie_in: bool,  // continues a previous segment -> <tie type="stop"/>
    tie_out: bool, // continues into the next segment -> <tie type="start"/>
    /// True for implicit gap padding inserted in secondary polyphonic voices
    /// (`vi > 0`): emitted as hidden `<forward>` in MusicXML instead of a
    /// visible `<rest>` so sparse inner voices do not inflate rest counts.
    forward: bool,
}

/// Split a part's chord groups into per-measure, per-voice segments.
/// Groups crossing a barline are split with ties (lossless). Gaps are
/// filled with rests in the primary voice and hidden `<forward>` skips
/// in secondary polyphonic voices; every emitted voice sums to `measure_ticks`.
fn layout_part(
    score: &Score,
    part: &Part,
    windows: &[(i64, i64)],
    losses: &mut LossTable,
) -> Vec<Vec<(u32, Vec<Segment>)>> {
    // Pre-partition groups by voice index (matching `part.voices`) so measure
    // layout runs in O(M * V + N) instead of rescanning all groups per measure.
    let mut by_voice: Vec<Vec<&ChordGroup>> = vec![Vec::new(); part.voices.len()];
    for g in &part.groups {
        if let Ok(vi) = part.voices.binary_search(&g.voice) {
            by_voice[vi].push(g);
        }
    }
    for vg in &mut by_voice {
        if !vg.is_sorted_by_key(|g| g.start_ticks) {
            vg.sort_by_key(|g| g.start_ticks);
        }
    }
    let mut voice_head: Vec<usize> = vec![0; part.voices.len()];

    let mut result: Vec<Vec<(u32, Vec<Segment>)>> = Vec::with_capacity(windows.len());
    let mut cur_beats = score.beats;
    let mut cur_beat_type = score.beat_type;
    for (m, &(m0, m1)) in windows.iter().enumerate() {
        if let Some(t) = measure_attr(score, m as u32 + 1)
            .and_then(|a| a.time)
            .or_else(|| part_measure_attr(part, m as u32 + 1).and_then(|a| a.time))
        {
            cur_beats = t.beats;
            cur_beat_type = t.beat_type;
        }
        let nominal = ((cur_beats as i128 * score.divisions as i128 * 4
            / cur_beat_type.max(1) as i128)
            .max(1)
            .min(i64::MAX as i128)) as i64;
        let mut voices: Vec<(u32, Vec<Segment>)> = Vec::new();
        for (vi, v) in part.voices.iter().enumerate() {
            let vg = &by_voice[vi];
            let head = &mut voice_head[vi];
            while *head < vg.len() {
                let g = vg[*head];
                let is_grace = g.members.first().is_some_and(|mem| mem.grace);
                let finished = if is_grace {
                    g.start_ticks < m0
                } else {
                    g.start_ticks + g.dur_ticks <= m0
                };
                if finished {
                    *head += 1;
                } else {
                    break;
                }
            }
            let mut segs: Vec<Segment> = Vec::new();
            for &g in &vg[*head..] {
                if g.start_ticks >= m1 {
                    break;
                }
                // Grace groups are zero-width: they render in the one
                // bar window containing their onset (a grace exactly on
                // a barline belongs to the following measure) and never
                // split.
                let is_grace = g.members.first().is_some_and(|m| m.grace);
                if is_grace && (g.start_ticks < m0 || g.start_ticks >= m1) {
                    continue;
                }
                let gs = g.start_ticks.max(m0);
                let ge = if is_grace {
                    gs
                } else {
                    (g.start_ticks + g.dur_ticks).min(m1)
                };
                if ge <= gs && !is_grace {
                    continue;
                }
                let total = g.start_ticks + g.dur_ticks;
                for (mi, member) in g.members.iter().enumerate() {
                    segs.push(Segment {
                        note: member.clone(),
                        chord: mi > 0,
                        dur_ticks: ge - gs,
                        tie_in: gs > g.start_ticks,
                        tie_out: ge < total,
                        forward: false,
                    });
                }
            }
            // Sparse secondary polyphonic voices with no events in this measure
            // are omitted rather than padded with spurious full-bar visible rests.
            if vi > 0 && segs.is_empty() {
                continue;
            }
            segs.sort_by_key(|s| {
                (
                    s.note.start_ticks.max(m0),
                    !s.note.grace,
                    s.note.grace_group.unwrap_or(0),
                    s.chord,
                )
            });
            // Fill gaps with rests (primary voice) or hidden `<forward>` skips
            // (secondary polyphonic voices) so every emitted voice sums to mlen.
            let is_secondary = vi > 0;
            let mut filled: Vec<Segment> = Vec::new();
            let mut cursor = m0;
            let mut rest_inserted = false;
            for s in segs {
                let ss = s.note.start_ticks.max(m0);
                if ss > cursor {
                    filled.push(Segment {
                        note: ScoreNote {
                            step: 'C',
                            alter: 0,
                            octave: 4,
                            midi: 60,
                            start_ticks: cursor,
                            dur_ticks: ss - cursor,
                            voice: *v,
                            rest: true,
                            measure_rest: false,
                            lyric: None,
                            grace: false,
                            grace_group: None,
                            slur_start: false,
                            slur_stop: false,
                            articulations: Vec::new(),
                            tie_start: false,
                            tie_stop: false,
                            tuplet: None,
                            cue: false,
                            xstaff: None,
                            full: None,
                        },
                        chord: false,
                        dur_ticks: ss - cursor,
                        tie_in: false,
                        tie_out: false,
                        forward: is_secondary,
                    });
                    if !is_secondary {
                        rest_inserted = true;
                    }
                }
                cursor = cursor.max(ss + s.dur_ticks);
                filled.push(s);
            }
            if cursor < m1 {
                let nom_end = m0.saturating_add(nominal);
                let make_pad = |start_t: i64, dur_t: i64, is_fwd: bool, is_mr: bool| Segment {
                    note: ScoreNote {
                        step: 'C',
                        alter: 0,
                        octave: 4,
                        midi: 60,
                        start_ticks: start_t,
                        dur_ticks: dur_t,
                        voice: *v,
                        rest: true,
                        measure_rest: is_mr,
                        lyric: None,
                        grace: false,
                        grace_group: None,
                        slur_start: false,
                        slur_stop: false,
                        articulations: Vec::new(),
                        tie_start: false,
                        tie_stop: false,
                        tuplet: None,
                        cue: false,
                        xstaff: None,
                        full: None,
                    },
                    chord: false,
                    dur_ticks: dur_t,
                    tie_in: false,
                    tie_out: false,
                    forward: is_fwd,
                };
                if !is_secondary && m1 > nom_end && cursor < nom_end {
                    // Overfull errata bar where this sibling staff is underfilled:
                    // visible rest up to `m0 + nominal`, hidden `<forward>` pad to `m1`.
                    filled.push(make_pad(cursor, nom_end - cursor, false, cursor == m0));
                    filled.push(make_pad(nom_end, m1 - nom_end, true, false));
                    rest_inserted = true;
                } else if !is_secondary && m1 > nom_end && cursor >= nom_end {
                    // Sibling staff already reached nominal bar length: hidden pad to `m1`.
                    filled.push(make_pad(cursor, m1 - cursor, true, false));
                } else {
                    filled.push(make_pad(
                        cursor,
                        m1 - cursor,
                        is_secondary,
                        !is_secondary && cursor == m0,
                    ));
                    if !is_secondary {
                        rest_inserted = true;
                    }
                }
            }
            if rest_inserted {
                losses.push(
                    "info",
                    "rest-inserted",
                    format!("voice {v} measure {}: gap filled with rests", m + 1),
                    Some(part.name.clone()),
                    None,
                );
            }
            voices.push((*v, filled));
        }
        result.push(voices);
    }
    result
}

/// `<tie>` elements for one segment: barline-split articulation wins;
/// note-level tie flags render only when the segment is unsplit (a
/// split link already carries its own ties; doubling them would fake
/// extra segments to the scorer).
fn tie_elements(seg: &Segment) -> (bool, bool) {
    (
        seg.tie_out || seg.note.tie_start,
        seg.tie_in || seg.note.tie_stop,
    )
}

fn collect_used_num_slurs(parts: &[Part]) -> Vec<u8> {
    let mut used: Vec<u8> = Vec::new();
    for p in parts {
        for g in &p.groups {
            for n in &g.members {
                if let Some(f) = n.full.as_deref() {
                    for &k in f.slur_starts.iter().chain(f.slur_stops.iter()) {
                        if !used.contains(&k) {
                            used.push(k);
                        }
                    }
                }
            }
        }
    }
    used
}

/// Write `<notations>` block for one segment directly into `out`: tied +
/// slurs + articulations + fermata. Emits nothing when the segment carries
/// none. Rests only ever carry fermatas (the corpus has no slurred/articulated
/// rests), but the rendering is uniform.
#[allow(clippy::too_many_arguments)]
fn write_notations_xml(
    out: &mut String,
    seg: &Segment,
    voice_num: u32,
    staff_num: Option<u32>,
    tremolo_2n_open: &mut bool,
    tuplet_edge: (bool, bool),
    open_unnum_slurs: &mut BTreeMap<(u32, u32), Vec<u8>>,
    used_num_slurs: &[u8],
) {
    let (tie_start, tie_stop) = tie_elements(seg);
    let (tuplet_start, tuplet_stop) = tuplet_edge;
    let full = seg.note.full.as_deref();
    let has_num_starts = full.is_some_and(|f| !f.slur_starts.is_empty());
    let has_num_stops = full.is_some_and(|f| !f.slur_stops.is_empty());
    let has_num_slurs = has_num_starts || has_num_stops;
    let has_art = seg.note.articulations.iter().any(|a| {
        matches!(
            a.as_str(),
            "stacc"
                | "accent"
                | "tenuto"
                | "art-staccatissimo"
                | "art-soft-accent"
                | "art-detached-legato"
                | "art-spiccato"
                | "art-scoop"
                | "art-plop"
                | "art-doit"
                | "art-falloff"
                | "art-espressivo"
                | "marcato"
                | "breath"
                | "breath-tick"
                | "caesura"
        )
    });
    let has_orn = seg.note.articulations.iter().any(|a| {
        a.starts_with("orn-acc-")
            || matches!(
                a.as_str(),
                "art-trill"
                    | "art-tremolo"
                    | "art-mordent"
                    | "art-turn"
                    | "mordent-up"
                    | "mordent-lo"
                    | "turn"
                    | "turn-inv"
                    | "orn-shake"
                    | "orn-turn-delayed"
                    | "orn-turn-delayed-inv"
                    | "orn-schleifer"
                    | "tremolo-1"
                    | "tremolo-2"
                    | "tremolo-3"
                    | "tremolo-4"
                    | "tremolo-unmeasured"
                    | "tremolo-2n"
                    | "tremolo-2n-1"
                    | "tremolo-2n-2"
                    | "tremolo-2n-3"
                    | "tremolo-2n-4"
                    | "tremolo-2n-unmeasured"
                    | "tremolo-buzz"
                    | "trill-line-open"
                    | "trill-line-close"
            )
    });
    let has_tab_tech = full.is_some_and(|f| {
        f.tab_string.is_some() || f.tab_fret.is_some() || f.tab_bend || f.tab_hopo
    });
    let has_tech = has_tab_tech
        || seg.note.articulations.iter().any(|a| {
            a.starts_with("bend-")
                || a.starts_with("capo-")
                || a.starts_with("pstr-")
                || matches!(
                    a.as_str(),
                    "art-up-bow"
                        | "art-down-bow"
                        | "fing-0"
                        | "fing-1"
                        | "fing-2"
                        | "fing-3"
                        | "fing-4"
                        | "fing-5"
                        | "fing-sub"
                        | "fing-alt"
                        | "harmonics"
                        | "harm-natural"
                        | "harm-artificial"
                        | "harm-touching"
                        | "jazz-flip"
                        | "jazz-smear"
                        | "jazz-bend"
                        | "tech-stopped"
                        | "tech-open"
                        | "tech-half-muted"
                        | "tech-snap-pizz"
                        | "tech-thumb"
                        | "tech-open-string"
                        | "tech-heel"
                        | "tech-toe"
                        | "tech-double-tongue"
                        | "tech-triple-tongue"
                        | "tech-harmon-closed"
                        | "tech-harmon-open"
                        | "tech-harmon-half"
                        | "strum-down"
                        | "strum-up"
                        | "pluck-p"
                        | "pluck-i"
                        | "pluck-m"
                        | "pluck-a"
                        | "ho-open"
                        | "ho-close"
                        | "po-open"
                        | "po-close"
                        | "fret-x"
                        | "barre-open"
                        | "barre-close"
                )
        });
    let has_fermata = seg.note.articulations.iter().any(|a| {
        matches!(
            a.as_str(),
            "fermata"
                | "fermata-inv"
                | "fermata-angled"
                | "fermata-square"
                | "fermata-angled-inv"
                | "fermata-square-inv"
        )
    });
    let arpeggiate = seg.note.articulations.iter().any(|a| {
        matches!(
            a.as_str(),
            "art-arpeggiate"
                | "arp-up"
                | "arp-down"
                | "arp-non"
                | "arp-non-top"
                | "arp-non-bot"
                | "arp-xstaff"
        )
    });
    let has_gliss = seg
        .note
        .articulations
        .iter()
        .any(|a| matches!(a.as_str(), "gliss-open" | "gliss-close"));
    let has_slide = seg
        .note
        .articulations
        .iter()
        .any(|a| matches!(a.as_str(), "slide-open" | "slide-close"));
    let has_tie_lv = seg.note.articulations.iter().any(|a| a == "tie-lv");
    let has_tie_dashed = seg.note.articulations.iter().any(|a| a == "tie-dashed");
    let has_tie_dotted = seg.note.articulations.iter().any(|a| a == "tie-dotted");
    let has_tie_repeat = seg
        .note
        .articulations
        .iter()
        .any(|a| matches!(a.as_str(), "tie-repeat" | "tie-in"));
    let has_tie_out = seg.note.articulations.iter().any(|a| a == "tie-out");
    let has_slur_dashed = seg.note.articulations.iter().any(|a| a == "slur-dashed");
    let has_slur_dotted = seg.note.articulations.iter().any(|a| a == "slur-dotted");
    let has_slur_in = seg.note.articulations.iter().any(|a| a == "slur-in");
    let has_slur_out = seg.note.articulations.iter().any(|a| a == "slur-out");
    if !tie_start
        && !tie_stop
        && !has_tie_lv
        && !has_tie_dashed
        && !has_tie_dotted
        && !has_tie_repeat
        && !has_tie_out
        && !tuplet_start
        && !tuplet_stop
        && !seg.note.slur_start
        && !seg.note.slur_stop
        && !has_slur_in
        && !has_slur_out
        && !has_num_slurs
        && !has_art
        && !has_orn
        && !has_tech
        && !has_fermata
        && !arpeggiate
        && !has_gliss
        && !has_slide
    {
        return;
    }
    out.push_str("        <notations>");
    let tie_ltype = if has_tie_dotted {
        " line-type=\"dotted\""
    } else if has_tie_dashed {
        " line-type=\"dashed\""
    } else {
        ""
    };
    if tie_start || has_tie_dashed || has_tie_dotted || has_tie_out {
        let _ = write!(out, "<tied type=\"start\"{tie_ltype}/>");
    }
    if tie_stop || has_tie_repeat {
        out.push_str("<tied type=\"stop\"/>");
    }
    if has_tie_lv {
        out.push_str("<tied type=\"let-ring\"/>");
    }
    if tuplet_start {
        out.push_str("<tuplet type=\"start\"/>");
    }
    if tuplet_stop {
        out.push_str("<tuplet type=\"stop\"/>");
    }
    let slur_ltype = if has_slur_dotted {
        " line-type=\"dotted\""
    } else if has_slur_dashed {
        " line-type=\"dashed\""
    } else {
        ""
    };
    {
        let num_starts: &[u8] = full.map_or(&[], |f| f.slur_starts.as_slice());
        let num_stops: &[u8] = full.map_or(&[], |f| f.slur_stops.as_slice());
        let need_unnum_start = has_slur_out
            || full.is_some_and(|f| f.slur_start_unnum)
            || (seg.note.slur_start && !has_num_starts);
        let need_unnum_stop = has_slur_in
            || full.is_some_and(|f| f.slur_stop_unnum)
            || (seg.note.slur_stop && !has_num_stops);
        let key = (voice_num, staff_num.unwrap_or(0));
        let pick_unused = |slurs: &BTreeMap<(u32, u32), Vec<u8>>, avoid: Option<u8>| -> u8 {
            let is_active = |k: &u8| slurs.values().any(|v| v.contains(k));
            (1u8..=6)
                .find(|k| {
                    !used_num_slurs.contains(k)
                        && !num_starts.contains(k)
                        && !num_stops.contains(k)
                        && !is_active(k)
                        && avoid != Some(*k)
                })
                .unwrap_or_else(|| {
                    (1u8..=16)
                        .find(|k| {
                            !used_num_slurs.contains(k)
                                && !num_starts.contains(k)
                                && !num_stops.contains(k)
                                && !is_active(k)
                                && avoid != Some(*k)
                        })
                        .unwrap_or(7)
                })
        };
        let stop_k = if need_unnum_stop {
            let popped = open_unnum_slurs.get_mut(&key).and_then(Vec::pop);
            if let Some(k) = popped {
                Some(k)
            } else {
                Some(pick_unused(open_unnum_slurs, None))
            }
        } else {
            None
        };
        let start_k = if need_unnum_start {
            let k = pick_unused(open_unnum_slurs, stop_k);
            open_unnum_slurs.entry(key).or_default().push(k);
            Some(k)
        } else {
            None
        };
        for &n in num_starts {
            let _ = write!(out, "<slur type=\"start\" number=\"{n}\"{slur_ltype}/>");
        }
        if let Some(k) = start_k {
            let _ = write!(out, "<slur type=\"start\" number=\"{k}\"{slur_ltype}/>");
        }
        for &n in num_stops {
            let _ = write!(out, "<slur type=\"stop\" number=\"{n}\"/>");
        }
        if let Some(k) = stop_k {
            let _ = write!(out, "<slur type=\"stop\" number=\"{k}\"/>");
        }
    }
    if has_art {
        let has_stacc = seg.note.articulations.iter().any(|a| a == "stacc");
        let has_tenuto = seg.note.articulations.iter().any(|a| a == "tenuto");
        let canonical_detached_legato = has_stacc && has_tenuto;
        let mut emitted_detached_legato = false;
        out.push_str("<articulations>");
        for a in &seg.note.articulations {
            match a.as_str() {
                "stacc" | "tenuto" if canonical_detached_legato => {
                    if !emitted_detached_legato {
                        out.push_str("<detached-legato/>");
                        emitted_detached_legato = true;
                    }
                }
                "stacc" => out.push_str("<staccato/>"),
                "accent" => out.push_str("<accent/>"),
                "marcato" => out.push_str("<strong-accent/>"),
                "tenuto" => out.push_str("<tenuto/>"),
                "art-staccatissimo" => out.push_str("<staccatissimo/>"),
                "art-soft-accent" => out.push_str("<soft-accent/>"),
                "art-detached-legato" => {
                    if !emitted_detached_legato {
                        out.push_str("<detached-legato/>");
                        emitted_detached_legato = true;
                    }
                }
                "art-spiccato" => out.push_str("<spiccato/>"),
                "art-scoop" => out.push_str("<scoop/>"),
                "art-plop" => out.push_str("<plop/>"),
                "art-doit" => out.push_str("<doit/>"),
                "art-falloff" => out.push_str("<falloff/>"),
                "art-espressivo" => {
                    out.push_str("<other-articulation>espressivo</other-articulation>")
                }
                "breath" => out.push_str("<breath-mark/>"),
                "breath-tick" => out.push_str("<breath-mark>tick</breath-mark>"),
                "caesura" => out.push_str("<caesura/>"),
                _ => {}
            }
        }
        out.push_str("</articulations>");
    }
    if has_orn {
        out.push_str("<ornaments>");
        for a in &seg.note.articulations {
            match a.as_str() {
                "art-trill" => out.push_str("<trill-mark/>"),
                "art-tremolo" => out.push_str("<tremolo>3</tremolo>"),
                "tremolo-1" => out.push_str("<tremolo type=\"single\">1</tremolo>"),
                "tremolo-2" => out.push_str("<tremolo type=\"single\">2</tremolo>"),
                "tremolo-3" => out.push_str("<tremolo type=\"single\">3</tremolo>"),
                "tremolo-4" => out.push_str("<tremolo type=\"single\">4</tremolo>"),
                "tremolo-unmeasured" | "tremolo-buzz" => {
                    out.push_str("<tremolo type=\"unmeasured\">0</tremolo>")
                }
                "tremolo-2n" | "tremolo-2n-3" => {
                    let tt = if *tremolo_2n_open { "stop" } else { "start" };
                    *tremolo_2n_open = !*tremolo_2n_open;
                    let _ = write!(out, "<tremolo type=\"{tt}\">3</tremolo>");
                }
                "tremolo-2n-1" => {
                    let tt = if *tremolo_2n_open { "stop" } else { "start" };
                    *tremolo_2n_open = !*tremolo_2n_open;
                    let _ = write!(out, "<tremolo type=\"{tt}\">1</tremolo>");
                }
                "tremolo-2n-2" => {
                    let tt = if *tremolo_2n_open { "stop" } else { "start" };
                    *tremolo_2n_open = !*tremolo_2n_open;
                    let _ = write!(out, "<tremolo type=\"{tt}\">2</tremolo>");
                }
                "tremolo-2n-4" => {
                    let tt = if *tremolo_2n_open { "stop" } else { "start" };
                    *tremolo_2n_open = !*tremolo_2n_open;
                    let _ = write!(out, "<tremolo type=\"{tt}\">4</tremolo>");
                }
                "tremolo-2n-unmeasured" => {
                    let tt = if *tremolo_2n_open { "stop" } else { "start" };
                    *tremolo_2n_open = !*tremolo_2n_open;
                    let _ = write!(out, "<tremolo type=\"{tt}\">0</tremolo>");
                }
                "art-mordent" | "mordent-up" => out.push_str("<inverted-mordent/>"),
                "mordent-lo" => out.push_str("<mordent/>"),
                "art-turn" | "turn" => out.push_str("<turn/>"),
                "turn-inv" => out.push_str("<inverted-turn/>"),
                "orn-shake" => out.push_str("<shake/>"),
                "orn-turn-delayed" => out.push_str("<delayed-turn/>"),
                "orn-turn-delayed-inv" => out.push_str("<delayed-inverted-turn/>"),
                "orn-schleifer" => out.push_str("<schleifer/>"),
                "trill-line-open" => out.push_str("<wavy-line type=\"start\"/>"),
                "trill-line-close" => out.push_str("<wavy-line type=\"stop\"/>"),
                "orn-acc-up-#" => {
                    out.push_str("<accidental-mark placement=\"above\">sharp</accidental-mark>")
                }
                "orn-acc-up-b" => {
                    out.push_str("<accidental-mark placement=\"above\">flat</accidental-mark>")
                }
                "orn-acc-up-0" => {
                    out.push_str("<accidental-mark placement=\"above\">natural</accidental-mark>")
                }
                "orn-acc-up-##" => out.push_str(
                    "<accidental-mark placement=\"above\">double-sharp</accidental-mark>",
                ),
                "orn-acc-up-bb" => {
                    out.push_str("<accidental-mark placement=\"above\">flat-flat</accidental-mark>")
                }
                "orn-acc-lo-#" => {
                    out.push_str("<accidental-mark placement=\"below\">sharp</accidental-mark>")
                }
                "orn-acc-lo-b" => {
                    out.push_str("<accidental-mark placement=\"below\">flat</accidental-mark>")
                }
                "orn-acc-lo-0" => {
                    out.push_str("<accidental-mark placement=\"below\">natural</accidental-mark>")
                }
                "orn-acc-lo-##" => out.push_str(
                    "<accidental-mark placement=\"below\">double-sharp</accidental-mark>",
                ),
                "orn-acc-lo-bb" => {
                    out.push_str("<accidental-mark placement=\"below\">flat-flat</accidental-mark>")
                }
                _ => {}
            }
        }
        out.push_str("</ornaments>");
    }
    if has_tech {
        out.push_str("<technical>");
        let has_typed_harm = seg.note.articulations.iter().any(|a| {
            matches!(
                a.as_str(),
                "harm-natural" | "harm-artificial" | "harm-touching"
            )
        });
        let mut has_bend_tok = false;
        let mut bend_pre = false;
        let mut bend_rel = false;
        let mut bend_alter: Option<&str> = None;
        for a in &seg.note.articulations {
            match a.as_str() {
                "art-up-bow" => out.push_str("<up-bow/>"),
                "art-down-bow" => out.push_str("<down-bow/>"),
                "fing-0" => out.push_str("<fingering>0</fingering>"),
                "fing-1" => out.push_str("<fingering>1</fingering>"),
                "fing-2" => out.push_str("<fingering>2</fingering>"),
                "fing-3" => out.push_str("<fingering>3</fingering>"),
                "fing-4" => out.push_str("<fingering>4</fingering>"),
                "fing-5" => out.push_str("<fingering>5</fingering>"),
                "fing-sub" => out.push_str("<fingering substitution=\"yes\"/>"),
                "fing-alt" => out.push_str("<fingering alternate=\"yes\"/>"),
                "harmonics" if !has_typed_harm => out.push_str("<harmonic/>"),
                "harm-natural" => out.push_str("<harmonic><natural/></harmonic>"),
                "harm-artificial" => out.push_str("<harmonic><artificial/></harmonic>"),
                "harm-touching" => out.push_str("<harmonic><touching-pitch/></harmonic>"),
                "jazz-flip" => out.push_str("<flip/>"),
                "jazz-smear" => out.push_str("<smear/>"),
                "jazz-bend" => out.push_str("<brass-bend/>"),
                "tech-stopped" => out.push_str("<stopped/>"),
                "tech-open" => out.push_str("<open/>"),
                "tech-half-muted" => out.push_str("<half-muted/>"),
                "tech-snap-pizz" => out.push_str("<snap-pizzicato/>"),
                "tech-thumb" => out.push_str("<thumb-position/>"),
                "tech-open-string" => out.push_str("<open-string/>"),
                "tech-heel" => out.push_str("<heel/>"),
                "tech-toe" => out.push_str("<toe/>"),
                "tech-double-tongue" => out.push_str("<double-tongue/>"),
                "tech-triple-tongue" => out.push_str("<triple-tongue/>"),
                "tech-harmon-closed" => {
                    out.push_str("<harmon-mute><harmon-closed>yes</harmon-closed></harmon-mute>")
                }
                "tech-harmon-open" => {
                    out.push_str("<harmon-mute><harmon-closed>no</harmon-closed></harmon-mute>")
                }
                "tech-harmon-half" => {
                    out.push_str("<harmon-mute><harmon-closed>half</harmon-closed></harmon-mute>")
                }
                "strum-down" => {
                    out.push_str("<arrow><arrow-direction>down</arrow-direction></arrow>")
                }
                "strum-up" => out.push_str("<arrow><arrow-direction>up</arrow-direction></arrow>"),
                "pluck-p" => out.push_str("<pluck>p</pluck>"),
                "pluck-i" => out.push_str("<pluck>i</pluck>"),
                "pluck-m" => out.push_str("<pluck>m</pluck>"),
                "pluck-a" => out.push_str("<pluck>a</pluck>"),
                "ho-open" => out.push_str("<hammer-on number=\"1\" type=\"start\">H</hammer-on>"),
                "ho-close" => out.push_str("<hammer-on number=\"1\" type=\"stop\"/>"),
                "po-open" => out.push_str("<pull-off number=\"1\" type=\"start\">P</pull-off>"),
                "po-close" => out.push_str("<pull-off number=\"1\" type=\"stop\"/>"),
                "fret-x" => out.push_str("<other-technical>fret-x</other-technical>"),
                "barre-open" => out.push_str("<other-technical>barre-start</other-technical>"),
                "barre-close" => out.push_str("<other-technical>barre-stop</other-technical>"),
                s if s.starts_with("capo-") => {
                    if let Some(n) = s.strip_prefix("capo-") {
                        out.push_str("<other-technical>capo-");
                        write_escaped_xml(out, n);
                        out.push_str("</other-technical>");
                    }
                }
                s if s.starts_with("pstr-") => {
                    if let Some(n) = s.strip_prefix("pstr-") {
                        out.push_str("<string>");
                        write_escaped_xml(out, n);
                        out.push_str("</string>");
                    }
                }
                "bend-pre" => {
                    has_bend_tok = true;
                    bend_pre = true;
                }
                "bend-release" => {
                    has_bend_tok = true;
                    bend_rel = true;
                }
                "bend-hold" => {
                    has_bend_tok = true;
                }
                "bend-qtr" => {
                    has_bend_tok = true;
                    bend_alter = Some("0.5");
                }
                "bend-half" => {
                    has_bend_tok = true;
                    bend_alter = Some("1");
                }
                "bend-full" => {
                    has_bend_tok = true;
                    bend_alter = Some("2");
                }
                "bend-1.5" => {
                    has_bend_tok = true;
                    bend_alter = Some("3");
                }
                "bend-2" => {
                    has_bend_tok = true;
                    bend_alter = Some("4");
                }
                _ => {}
            }
        }
        if let Some(f) = full {
            if let Some(s) = f.tab_string {
                let _ = write!(out, "<string>{s}</string>");
            }
            if let Some(fr) = f.tab_fret {
                let _ = write!(out, "<fret>{fr}</fret>");
            }
            if f.tab_bend || has_bend_tok {
                out.push_str("<bend>");
                let alt = bend_alter.unwrap_or("2");
                let _ = write!(out, "<bend-alter>{alt}</bend-alter>");
                if bend_pre {
                    out.push_str("<pre-bend/>");
                }
                if bend_rel {
                    out.push_str("<release/>");
                }
                out.push_str("</bend>");
            }
            if f.tab_hopo {
                out.push_str("<hammer-on number=\"1\" type=\"start\">H</hammer-on><hammer-on number=\"1\" type=\"stop\"/>");
            }
        } else if has_bend_tok {
            out.push_str("<bend>");
            let alt = bend_alter.unwrap_or("2");
            let _ = write!(out, "<bend-alter>{alt}</bend-alter>");
            if bend_pre {
                out.push_str("<pre-bend/>");
            }
            if bend_rel {
                out.push_str("<release/>");
            }
            out.push_str("</bend>");
        }
        out.push_str("</technical>");
    }
    if has_fermata {
        for a in &seg.note.articulations {
            match a.as_str() {
                "fermata" => out.push_str("<fermata/>"),
                "fermata-inv" => out.push_str("<fermata type=\"inverted\"/>"),
                "fermata-angled" => out.push_str("<fermata>angled</fermata>"),
                "fermata-square" => out.push_str("<fermata>square</fermata>"),
                "fermata-angled-inv" => out.push_str("<fermata type=\"inverted\">angled</fermata>"),
                "fermata-square-inv" => out.push_str("<fermata type=\"inverted\">square</fermata>"),
                _ => {}
            }
        }
    }
    if arpeggiate {
        for a in &seg.note.articulations {
            match a.as_str() {
                "art-arpeggiate" | "arp-xstaff" => out.push_str("<arpeggiate/>"),
                "arp-up" => out.push_str("<arpeggiate direction=\"up\"/>"),
                "arp-down" => out.push_str("<arpeggiate direction=\"down\"/>"),
                "arp-non" | "arp-non-bot" => out.push_str("<non-arpeggiate type=\"bottom\"/>"),
                "arp-non-top" => out.push_str("<non-arpeggiate type=\"top\"/>"),
                _ => {}
            }
        }
    }
    if has_gliss {
        for a in &seg.note.articulations {
            match a.as_str() {
                "gliss-open" => out.push_str("<glissando type=\"start\" line-type=\"wavy\"/>"),
                "gliss-close" => out.push_str("<glissando type=\"stop\"/>"),
                _ => {}
            }
        }
    }
    if has_slide {
        for a in &seg.note.articulations {
            match a.as_str() {
                "slide-open" => out.push_str("<slide type=\"start\"/>"),
                "slide-close" => out.push_str("<slide type=\"stop\"/>"),
                _ => {}
            }
        }
    }
    out.push_str("</notations>\n");
}

fn push_forward_xml(out: &mut String, dur_ticks: i64, voice_num: u32, staff_num: Option<u32>) {
    let _ = write!(
        out,
        "      <forward><duration>{dur_ticks}</duration><voice>{voice_num}</voice>"
    );
    if let Some(st) = staff_num {
        let _ = write!(out, "<staff>{st}</staff>");
    }
    out.push_str("</forward>\n");
}

struct MeasureAccState {
    key_fifths: i32,
    active: BTreeMap<(char, i32), i32>,
    tied_alters: BTreeMap<(char, i32), i32>,
}

impl MeasureAccState {
    fn new(key_fifths: i32) -> Self {
        Self {
            key_fifths,
            active: BTreeMap::new(),
            tied_alters: BTreeMap::new(),
        }
    }

    fn reset_for_measure(&mut self, key_fifths: i32) {
        self.key_fifths = key_fifths;
        self.active.clear();
        self.tied_alters.clear();
    }

    fn set_key(&mut self, key_fifths: i32) {
        self.key_fifths = key_fifths;
        self.active.clear();
        self.tied_alters.clear();
    }

    fn key_default_alter(key_fifths: i32, step: char) -> i32 {
        const SHARPS: [char; 7] = ['F', 'C', 'G', 'D', 'A', 'E', 'B'];
        const FLATS: [char; 7] = ['B', 'E', 'A', 'D', 'G', 'C', 'F'];
        let k = key_fifths.clamp(-7, 7);
        if k > 0 && SHARPS[..k as usize].contains(&step) {
            1
        } else if k < 0 && FLATS[..(-k) as usize].contains(&step) {
            -1
        } else {
            0
        }
    }

    fn current_alter(&self, step: char, octave: i32) -> i32 {
        self.active
            .get(&(step, octave))
            .copied()
            .unwrap_or_else(|| Self::key_default_alter(self.key_fifths, step))
    }

    fn tied_alter(&self, step: char, octave: i32) -> Option<i32> {
        self.tied_alters.get(&(step, octave)).copied()
    }

    fn record(&mut self, step: char, octave: i32, alter: i32) {
        self.active.insert((step, octave), alter);
        self.tied_alters.remove(&(step, octave));
    }

    fn record_tied(&mut self, step: char, octave: i32, alter: i32) {
        self.tied_alters.insert((step, octave), alter);
    }
}

fn write_note_accidental_xml(out: &mut String, seg: &Segment, acc_state: &mut MeasureAccState) {
    let full = seg.note.full.as_deref();
    let micro_acc = full.and_then(|f| match f.microtone.as_deref() {
        Some("q#") => Some("quarter-sharp"),
        Some("qb") => Some("quarter-flat"),
        Some("3q#") => Some("three-quarters-sharp"),
        Some("3qb") => Some("three-quarters-flat"),
        Some("a1-up") => Some("sharp-up"),
        Some("a1-dn") => Some("sharp-down"),
        Some("a-1-up") => Some("flat-up"),
        Some("a-1-dn") => Some("flat-down"),
        Some("a0-up") => Some("natural-up"),
        Some("a0-dn") => Some("natural-down"),
        Some("a2-up") => Some("double-sharp-up"),
        Some("a2-dn") => Some("double-sharp-down"),
        Some("a-2-up") => Some("flat-flat-up"),
        Some("a-2-dn") => Some("flat-flat-down"),
        _ => None,
    });
    let compound_acc = full.and_then(|f| match f.acc_compound.as_deref() {
        Some("natural-sharp" | "a0#") => Some("natural-sharp"),
        Some("natural-flat" | "a0b") => Some("natural-flat"),
        _ => None,
    });
    let caut = full.is_some_and(|f| f.acc_cautionary);
    let paren = full.is_some_and(|f| f.acc_parentheses);
    let bracket = full.is_some_and(|f| f.acc_bracket);
    let editorial = seg
        .note
        .articulations
        .iter()
        .any(|a| a == "acc-edit" || a == "acc-ficta");
    let exp_nat = full.is_some_and(|f| f.explicit_natural);
    let is_tied_cont = seg.tie_in || seg.note.tie_stop;
    let expected = acc_state.current_alter(seg.note.step, seg.note.octave);
    let tied_prev = acc_state.tied_alter(seg.note.step, seg.note.octave);
    let needs_courtesy_after_tie =
        !is_tied_cont && tied_prev.is_some_and(|ta| ta != seg.note.alter);
    let acc_name = compound_acc.or(micro_acc).or_else(|| {
        if exp_nat && seg.note.alter == 0 {
            Some("natural")
        } else if caut
            || paren
            || bracket
            || editorial
            || needs_courtesy_after_tie
            || (seg.note.alter != expected && !is_tied_cont)
        {
            if seg.note.alter == 0 {
                Some("natural")
            } else {
                accidental_name(seg.note.alter)
            }
        } else {
            None
        }
    });
    if !is_tied_cont || acc_name.is_some() {
        acc_state.record(seg.note.step, seg.note.octave, seg.note.alter);
    } else {
        acc_state.record_tied(seg.note.step, seg.note.octave, seg.note.alter);
    }
    if let Some(acc) = acc_name {
        out.push_str("        <accidental");
        if caut {
            out.push_str(" cautionary=\"yes\"");
        }
        if paren {
            out.push_str(" parentheses=\"yes\"");
        }
        if bracket {
            out.push_str(" bracket=\"yes\"");
        }
        if editorial {
            out.push_str(" editorial=\"yes\"");
        }
        let _ = writeln!(out, ">{acc}</accidental>");
    }
}

fn write_notehead_xml(out: &mut String, full: Option<&FullNoteExt>) {
    let Some(f) = full else { return };
    if f.notehead.is_none() && !f.notehead_paren && f.notehead_filled.is_none() {
        return;
    }
    out.push_str("        <notehead");
    if let Some(filled) = f.notehead_filled {
        out.push_str(if filled {
            " filled=\"yes\""
        } else {
            " filled=\"no\""
        });
    }
    if f.notehead_paren {
        out.push_str(" parentheses=\"yes\"");
    }
    out.push('>');
    let nh = f.notehead.as_deref().unwrap_or("normal");
    write_escaped_xml(out, nh);
    out.push_str("</notehead>\n");
}

fn is_percussion_clef(sign: char) -> bool {
    matches!(sign, 'p' | 'P' | 'X')
}

fn write_note_pitch_xml(out: &mut String, seg: &Segment, staff_unpitched: bool) {
    let full = seg.note.full.as_deref();
    if staff_unpitched || full.is_some_and(|f| f.unpitched) {
        let _ = writeln!(
            out,
            "        <unpitched><display-step>{}</display-step><display-octave>{}</display-octave></unpitched>",
            seg.note.step, seg.note.octave
        );
        return;
    }
    let _ = write!(out, "        <pitch><step>{}</step>", seg.note.step);
    let micro_alter = full.and_then(|f| match f.microtone.as_deref() {
        Some("q#") => Some("0.5"),
        Some("qb") => Some("-0.5"),
        Some("3q#") => Some("1.5"),
        Some("3qb") => Some("-1.5"),
        _ => None,
    });
    if let Some(ma) = micro_alter {
        let _ = write!(out, "<alter>{ma}</alter>");
    } else if seg.note.alter != 0 {
        let _ = write!(out, "<alter>{}</alter>", seg.note.alter);
    }
    let _ = writeln!(out, "<octave>{}</octave></pitch>", seg.note.octave);
}

fn seg_tuplet_info(seg: &Segment, divisions: u32) -> Option<(u32, u32, i64)> {
    if seg.chord || seg.forward || seg.note.grace {
        return None;
    }
    if let Some((actual, normal)) = seg.note.tuplet {
        if actual > 0 && normal > 0 {
            let written_est = ((seg.dur_ticks as i128 * actual as i128 + normal as i128 / 2)
                / normal as i128)
                .clamp(0, i64::MAX as i128) as i64;
            let (_, _, base_ticks) = quantize_duration(written_est, divisions);
            return Some((actual, normal, base_ticks));
        }
    }
    None
}

/// Compute `(tuplet_start, tuplet_stop)` notation edges for each segment in a voice measure.
fn compute_tuplet_edges(segs: &[Segment], divisions: u32) -> Vec<(bool, bool)> {
    let mut edges = vec![(false, false); segs.len()];
    let mut active: Option<(u32, u32, i64, i64, usize, usize)> = None;
    for (i, seg) in segs.iter().enumerate() {
        if seg.chord || seg.forward || seg.note.grace {
            continue;
        }
        if let Some((a, n, base_ticks)) = seg_tuplet_info(seg, divisions) {
            if let Some((pa, pn, _, _, _, last_idx)) = active {
                if (pa, pn) != (a, n) {
                    edges[last_idx].1 = true;
                    active = None;
                }
            }
            if let Some((_, _, accum, min_base, count, last_idx)) = active.as_mut() {
                *accum = accum.saturating_add(seg.dur_ticks);
                *min_base = (*min_base).min(base_ticks);
                *count += 1;
                *last_idx = i;
            } else {
                edges[i].0 = true;
                active = Some((a, n, seg.dur_ticks, base_ticks, 1, i));
            }
            if let Some((_, pn, accum, min_base, count, _)) = active {
                if count >= 2 && (accum as i128) >= (pn as i128) * (min_base as i128) {
                    let (_, dots, shown) = quantize_duration(accum, divisions);
                    if dots == 0 && shown == accum {
                        edges[i].1 = true;
                        active = None;
                    }
                }
            }
        } else if let Some((_, _, _, _, _, last_idx)) = active.take() {
            edges[last_idx].1 = true;
        }
    }
    if let Some((_, _, _, _, _, last_idx)) = active {
        edges[last_idx].1 = true;
    }
    edges
}

fn write_note_stem_xml(out: &mut String, full: Option<&FullNoteExt>, articulations: &[String]) {
    if let Some(stem) = full.and_then(|f| f.stem.as_deref()) {
        out.push_str("        <stem>");
        match stem {
            "stem-sprech" | "sprech" | "sprechgesang" | "stem-up" => out.push_str("up"),
            "stem-down" => out.push_str("down"),
            "stem-double" => out.push_str("double"),
            "stem-none" => out.push_str("none"),
            other => write_escaped_xml(out, other),
        }
        out.push_str("</stem>\n");
    } else if articulations.iter().any(|a| a == "stem-sprech") {
        out.push_str("        <stem>up</stem>\n");
    }
}

fn write_note_beams_xml(out: &mut String, full: Option<&FullNoteExt>, articulations: &[String]) {
    let fan_attr = if articulations.iter().any(|a| a == "beam-feather-accel") {
        " fan=\"accel\""
    } else if articulations.iter().any(|a| a == "beam-feather-rit") {
        " fan=\"rit\""
    } else {
        ""
    };
    if let Some(bm) = full.and_then(|f| f.beam.as_deref()) {
        let _ = write!(out, "        <beam number=\"1\"{fan_attr}>");
        write_escaped_xml(out, bm);
        out.push_str("</beam>\n");
    } else if !fan_attr.is_empty() {
        let _ = writeln!(out, "        <beam number=\"1\"{fan_attr}>begin</beam>");
    }
    if articulations.iter().any(|a| a == "beam-break-1") {
        out.push_str("        <beam number=\"2\">begin</beam>\n");
    }
    if articulations.iter().any(|a| a == "beam-break-2") {
        out.push_str("        <beam number=\"3\">begin</beam>\n");
    }
}

#[allow(clippy::too_many_arguments)]
fn push_note_xml(
    out: &mut String,
    seg: &Segment,
    divisions: u32,
    losses: &mut LossTable,
    part_name: &str,
    voice_override: Option<u32>,
    staff_num: Option<u32>,
    tremolo_2n_open: &mut bool,
    tuplet_edge: (bool, bool),
    staff_unpitched: bool,
    acc_state: &mut MeasureAccState,
    open_unnum_slurs: &mut BTreeMap<(u32, u32), Vec<u8>>,
    used_num_slurs: &[u8],
) {
    let full = seg.note.full.as_deref();
    let voice_num = voice_override.unwrap_or(seg.note.voice);
    let effective_staff = staff_num.map(|st| {
        if let Some(abs_st) = full.and_then(|f| f.xstaff_abs) {
            abs_st
        } else {
            match seg.note.xstaff {
                Some(delta) => (st as i32 + delta as i32).max(1) as u32,
                None => st,
            }
        }
    });
    // Grace notes occupy no time: `<grace/>` plus the engraved `<type>`
    // for display, and no `<duration>` (which is also what the scorer
    // reads, so grace round-trips as zero-duration events).
    if seg.note.grace {
        out.push_str("      <note>\n");
        let is_grace_after = seg
            .note
            .articulations
            .iter()
            .any(|a| a == "grace-after" || a == "grace-after-slash");
        let is_grace_slash = full.is_some_and(|f| f.grace_slash)
            || seg
                .note
                .articulations
                .iter()
                .any(|a| a == "grace-after-slash");
        if is_grace_after {
            if is_grace_slash {
                out.push_str("        <grace steal-time-previous=\"50\" slash=\"yes\"/>\n");
            } else {
                out.push_str("        <grace steal-time-previous=\"50\"/>\n");
            }
        } else if is_grace_slash {
            out.push_str("        <grace slash=\"yes\"/>\n");
        } else {
            out.push_str("        <grace/>\n");
        }
        if seg.note.cue {
            out.push_str("        <cue/>\n");
        }
        if seg.chord {
            out.push_str("        <chord/>\n");
        }
        if seg.note.rest {
            if let Some((ds, doct)) = full.and_then(|f| f.rest_display) {
                let _ = writeln!(
                    out,
                    "        <rest><display-step>{ds}</display-step><display-octave>{doct}</display-octave></rest>"
                );
            } else {
                out.push_str("        <rest/>\n");
            }
        } else {
            write_note_pitch_xml(out, seg, staff_unpitched);
        }
        let (typename, dots, shown) = quantize_duration(seg.note.dur_ticks, divisions);
        if shown != seg.note.dur_ticks {
            losses.push(
                "loss",
                "note-type-approximated",
                format!(
                    "{} ticks shown as {typename}{} ({} ticks)",
                    seg.note.dur_ticks,
                    ".".repeat(dots as usize),
                    shown
                ),
                Some(part_name.to_string()),
                None,
            );
        }
        let _ = writeln!(out, "        <voice>{voice_num}</voice>");
        let _ = writeln!(out, "        <type>{typename}</type>");
        for _ in 0..dots {
            out.push_str("        <dot/>\n");
        }
        if !seg.note.rest {
            write_note_accidental_xml(out, seg, acc_state);
        }
        write_note_stem_xml(out, full, &seg.note.articulations);
        write_notehead_xml(out, full);
        if let Some(st) = effective_staff {
            let _ = writeln!(out, "        <staff>{st}</staff>");
        }
        write_note_beams_xml(out, full, &seg.note.articulations);
        write_notations_xml(
            out,
            seg,
            voice_num,
            staff_num,
            tremolo_2n_open,
            (false, false),
            open_unnum_slurs,
            used_num_slurs,
        );
        out.push_str("      </note>\n");
        return;
    }
    // `<duration>` carries the exact tick count (timing is lossless).
    // Only emit `<time-modification>` when explicit `seg.note.tuplet` metadata
    // is present; non-tuplet irregular/summed durations must never invent
    // phantom `<time-modification>` tags.
    let tuplet_mod = seg.note.tuplet.and_then(|(actual, normal)| {
        (actual > 0 && normal > 0).then(|| {
            let written_est = ((seg.dur_ticks as i128 * actual as i128 + normal as i128 / 2)
                / normal as i128)
                .clamp(0, i64::MAX as i128) as i64;
            let (name, dots, base_ticks) = quantize_duration(written_est, divisions);
            (name, dots, base_ticks, actual, normal)
        })
    });
    let (typename, dots) = if let Some((tn, td, _, _, _)) = tuplet_mod {
        (tn, td)
    } else {
        let (tn, td, shown) = quantize_duration(seg.dur_ticks, divisions);
        if shown != seg.dur_ticks {
            losses.push(
                "loss",
                "note-type-approximated",
                format!(
                    "{} ticks shown as {tn}{} ({shown} ticks)",
                    seg.dur_ticks,
                    ".".repeat(td as usize),
                ),
                Some(part_name.to_string()),
                None,
            );
        }
        (tn, td)
    };
    let dur = seg.dur_ticks;
    let is_hidden_rest = seg.note.rest && full.is_some_and(|f| f.hidden_rest);
    if is_hidden_rest {
        out.push_str("      <note print-object=\"no\" print-spacing=\"yes\">\n");
    } else {
        out.push_str("      <note>\n");
    }
    if seg.note.cue {
        out.push_str("        <cue/>\n");
    }
    if seg.chord {
        out.push_str("        <chord/>\n");
    }
    if seg.note.rest {
        if seg.note.measure_rest {
            out.push_str("        <rest measure=\"yes\"/>\n");
        } else if let Some((ds, doct)) = full.and_then(|f| f.rest_display) {
            let _ = writeln!(
                out,
                "        <rest><display-step>{ds}</display-step><display-octave>{doct}</display-octave></rest>"
            );
        } else {
            out.push_str("        <rest/>\n");
        }
    } else {
        write_note_pitch_xml(out, seg, staff_unpitched);
    }
    let _ = writeln!(out, "        <duration>{dur}</duration>");
    let (tie_start, tie_stop) = tie_elements(seg);
    if tie_start {
        out.push_str("        <tie type=\"start\"/>\n");
    }
    if tie_stop {
        out.push_str("        <tie type=\"stop\"/>\n");
    }
    let _ = writeln!(out, "        <voice>{voice_num}</voice>");
    let _ = writeln!(out, "        <type>{typename}</type>");
    for _ in 0..dots {
        out.push_str("        <dot/>\n");
    }
    if !seg.note.rest {
        write_note_accidental_xml(out, seg, acc_state);
    }
    if let Some((_, _, _, actual, normal)) = tuplet_mod {
        let _ = writeln!(
            out,
            "        <time-modification><actual-notes>{actual}</actual-notes><normal-notes>{normal}</normal-notes></time-modification>"
        );
    }
    write_note_stem_xml(out, full, &seg.note.articulations);
    write_notehead_xml(out, full);
    if let Some(st) = effective_staff {
        let _ = writeln!(out, "        <staff>{st}</staff>");
    }
    write_note_beams_xml(out, full, &seg.note.articulations);
    if !seg.note.rest {
        write_notations_xml(
            out,
            seg,
            voice_num,
            staff_num,
            tremolo_2n_open,
            tuplet_edge,
            open_unnum_slurs,
            used_num_slurs,
        );
        if let Some(f) = full.filter(|f| !f.lyrics.is_empty()) {
            let mut seen_lyrics: Vec<(u32, &str)> = Vec::new();
            for (verse, syl, text, ext) in &f.lyrics {
                if seen_lyrics
                    .iter()
                    .any(|&(v, t)| v == *verse && t == text.as_str())
                {
                    continue;
                }
                seen_lyrics.push((*verse, text.as_str()));
                let _ = write!(out, "        <lyric number=\"{verse}\">");
                if let Some(s) = syl {
                    out.push_str("<syllabic>");
                    write_escaped_xml(out, s);
                    out.push_str("</syllabic>");
                }
                out.push_str("<text>");
                write_escaped_xml(out, text);
                out.push_str("</text>");
                if *ext {
                    out.push_str("<extend/>");
                }
                out.push_str("</lyric>\n");
            }
        } else if let Some(ly) = &seg.note.lyric {
            out.push_str("        <lyric><text>");
            write_escaped_xml(out, ly);
            out.push_str("</text></lyric>\n");
        }
    } else {
        write_notations_xml(
            out,
            seg,
            voice_num,
            staff_num,
            tremolo_2n_open,
            tuplet_edge,
            open_unnum_slurs,
            used_num_slurs,
        );
    }
    out.push_str("      </note>\n");
}

/// Write `<clef>` element for a recorded sign/line directly into `out`.
/// The token spelling for a percussion clef is `p` (single char; also accepts
/// `P`/`X`), and for a TAB clef is `T`; MusicXML spells them `percussion` and
/// `TAB`, and both re-parse to the same tokens.
fn write_clef_xml(
    out: &mut String,
    sign: char,
    line: u32,
    octave_change: Option<i32>,
    number: Option<u32>,
) {
    if let Some(n) = number {
        let _ = write!(out, "        <clef number=\"{n}\"><sign>");
    } else {
        out.push_str("        <clef><sign>");
    }
    match sign {
        'N' => {
            out.push_str("none</sign></clef>\n");
            return;
        }
        'p' | 'P' | 'X' => out.push_str("percussion"),
        'T' => out.push_str("TAB"),
        _ => out.push(sign),
    }
    // Canonical MusicXML 3.1 TAB clef line is 5 (`<staff-details><staff-lines>`
    // carries the physical line count separately).
    let eff_line = if sign == 'T' { 5 } else { line };
    let _ = write!(out, "</sign><line>{eff_line}</line>");
    if let Some(oct) = octave_change {
        if oct != 0 {
            let _ = write!(out, "<clef-octave-change>{oct}</clef-octave-change>");
        }
    }
    out.push_str("</clef>\n");
}

pub(crate) fn parse_custom_staff_tuning(s: &str) -> Option<Vec<(char, i32, u32)>> {
    let rest = s.strip_prefix("tuning-custom:")?;
    let mut out = Vec::new();
    for tok in rest.split_whitespace() {
        let p = crate::pitch::parse_pitch(tok).ok()?;
        if p.octave < 0 {
            return None;
        }
        out.push((p.step, p.alter, p.octave as u32));
    }
    (!out.is_empty()).then_some(out)
}

/// Write `<staff-details>` for `staff_lines` and/or named or custom TAB `staff_tuning`.
fn write_staff_details_xml(
    out: &mut String,
    staff_lines: Option<u32>,
    staff_tuning: Option<&str>,
    number: Option<u32>,
) {
    if staff_lines.is_none() && staff_tuning.is_none() {
        return;
    }
    let custom_tuning = staff_tuning.and_then(parse_custom_staff_tuning);
    if let Some(n) = number {
        let _ = write!(out, "        <staff-details number=\"{n}\">");
    } else {
        out.push_str("        <staff-details>");
    }
    if let Some(lines) = staff_lines {
        let _ = write!(out, "<staff-lines>{lines}</staff-lines>");
    } else if let Some(def_lines) = custom_tuning
        .as_ref()
        .map(|v| v.len() as u32)
        .or_else(|| match staff_tuning {
            Some("tuning-guitar-std" | "tuning-lute-ren" | "tuning-dropd") => Some(6),
            Some("tuning-bass-5") => Some(5),
            Some("tuning-bass-4" | "tuning-ukulele") => Some(4),
            _ => None,
        })
    {
        let _ = write!(out, "<staff-lines>{def_lines}</staff-lines>");
    }
    let tuning_spec: Option<&[(char, u32)]> = match staff_tuning {
        Some("tuning-guitar-std") => {
            Some(&[('E', 2), ('A', 2), ('D', 3), ('G', 3), ('B', 3), ('E', 4)])
        }
        Some("tuning-lute-ren") => {
            Some(&[('G', 2), ('C', 3), ('F', 3), ('A', 3), ('D', 4), ('G', 4)])
        }
        Some("tuning-bass-4") => Some(&[('E', 1), ('A', 1), ('D', 2), ('G', 2)]),
        Some("tuning-bass-5") => Some(&[('B', 0), ('E', 1), ('A', 1), ('D', 2), ('G', 2)]),
        Some("tuning-dropd") => Some(&[('D', 2), ('A', 2), ('D', 3), ('G', 3), ('B', 3), ('E', 4)]),
        Some("tuning-ukulele") => Some(&[('G', 4), ('C', 4), ('E', 4), ('A', 4)]),
        _ => None,
    };
    if let Some(strings) = custom_tuning.as_deref() {
        for (idx, &(step, alter, oct)) in strings.iter().enumerate() {
            let line = idx + 1;
            if alter != 0 {
                let _ = write!(
                    out,
                    "<staff-tuning line=\"{line}\"><tuning-step>{step}</tuning-step><tuning-alter>{alter}</tuning-alter><tuning-octave>{oct}</tuning-octave></staff-tuning>"
                );
            } else {
                let _ = write!(
                    out,
                    "<staff-tuning line=\"{line}\"><tuning-step>{step}</tuning-step><tuning-octave>{oct}</tuning-octave></staff-tuning>"
                );
            }
        }
    } else if let Some(strings) = tuning_spec {
        for (idx, &(step, oct)) in strings.iter().enumerate() {
            let line = idx + 1;
            let _ = write!(
                out,
                "<staff-tuning line=\"{line}\"><tuning-step>{step}</tuning-step><tuning-octave>{oct}</tuning-octave></staff-tuning>"
            );
        }
    }
    out.push_str("</staff-details>\n");
}

/// Measure-scoped override for one 1-based measure number in a sorted slice (last-wins).
fn measure_attr_in(attrs: &[MeasureAttr], measure: u32) -> Option<&MeasureAttr> {
    if attrs.is_empty() {
        return None;
    }
    let idx = attrs.partition_point(|a| a.measure <= measure);
    if idx > 0 && attrs[idx - 1].measure == measure {
        Some(&attrs[idx - 1])
    } else {
        None
    }
}

/// Measure-scoped override for one 1-based measure number, if any (last-wins).
fn measure_attr(score: &Score, measure: u32) -> Option<&MeasureAttr> {
    measure_attr_in(&score.measure_attrs, measure)
}

/// Part-scoped measure override for one 1-based measure number, if any (last-wins).
fn part_measure_attr(part: &Part, measure: u32) -> Option<&MeasureAttr> {
    measure_attr_in(&part.measure_attrs, measure)
}

/// True when the last two parts form a standard piano grand-staff pair
/// (`clef-G-2` followed by `clef-F-4`, neither octave-transposing) so MusicXML
/// emits them as one `<part>` with `<staves>2</staves>` without breaking
/// string quartets `(G2, G2, C3, F4)`.
fn has_trailing_grand_staff(parts: &[Part]) -> bool {
    if parts.len() < 2 {
        return false;
    }
    let hi = &parts[parts.len() - 2];
    let lo = &parts[parts.len() - 1];
    let hi_pi = hi.full.as_deref().and_then(|f| f.part_index);
    let lo_pi = lo.full.as_deref().and_then(|f| f.part_index);
    if let (Some(a), Some(b)) = (hi_pi, lo_pi) {
        if a != b {
            return false;
        }
    }
    hi.clef_sign == Some('G')
        && hi.clef_line.unwrap_or(2) == 2
        && hi.clef_octave_change.is_none()
        && lo.clef_sign == Some('F')
        && lo.clef_line.unwrap_or(4) == 4
        && lo.clef_octave_change.is_none()
}

/// Partition `score.parts` into contiguous `(start_idx, staff_count)` MusicXML `<part>` groups.
///
/// 1. When Layer-0 `<part>` metadata assigns the same `part_index` to >=2 contiguous staves
///    (e.g. 2-piano 4-staff `[0,0,1,1]`, 3-staff organ `[0,0,0]`, vocal+piano `[0,1,1]`),
///    group all contiguous staves sharing that `part_index` into one multi-staff `<part>`.
/// 2. Otherwise fall back to legacy `has_trailing_grand_staff` (keeps v1/v2 bit-identical).
fn group_musicxml_parts(parts: &[Part]) -> Vec<(usize, usize)> {
    let has_explicit_multi = parts.windows(2).any(|w| {
        matches!(
            (
                w[0].full.as_deref().and_then(|f| f.part_index),
                w[1].full.as_deref().and_then(|f| f.part_index),
            ),
            (Some(a), Some(b)) if a == b
        )
    });
    if has_explicit_multi {
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < parts.len() {
            let pi = parts[i].full.as_deref().and_then(|f| f.part_index);
            let mut len = 1usize;
            if let Some(target_pi) = pi {
                while i + len < parts.len()
                    && parts[i + len].full.as_deref().and_then(|f| f.part_index) == Some(target_pi)
                {
                    len += 1;
                }
            }
            groups.push((i, len));
            i += len;
        }
        return groups;
    }
    if has_trailing_grand_staff(parts) {
        let single_count = parts.len() - 2;
        let mut groups: Vec<(usize, usize)> = (0..single_count).map(|i| (i, 1)).collect();
        groups.push((single_count, 2));
        groups
    } else {
        (0..parts.len()).map(|i| (i, 1)).collect()
    }
}

/// Map each 0-based `score.parts` staff index to its 0-based MusicXML `<part>`
/// ordinal according to `group_musicxml_parts`.
///
/// Properly accounts for explicit multi-staff `<part>` grouping and legacy
/// `has_trailing_grand_staff`.
pub fn staff_to_xml_part(parts: &[Part]) -> Vec<usize> {
    let groups = group_musicxml_parts(parts);
    let mut out = vec![0usize; parts.len()];
    for (xml_part_idx, &(start, len)) in groups.iter().enumerate() {
        for slot in &mut out[start..start + len] {
            *slot = xml_part_idx;
        }
    }
    out
}

/// Write `<direction>` carrying one dynamic mark, with optional tick `<offset>`.
fn write_dyn_direction_xml(out: &mut String, dynamic: &str, staff_num: Option<u32>) {
    write_dyn_direction_xml_offset(out, dynamic, staff_num, None);
}

fn is_standard_musicxml_dynamic(dynamic: &str) -> bool {
    matches!(
        dynamic,
        "p" | "pp"
            | "ppp"
            | "pppp"
            | "ppppp"
            | "pppppp"
            | "f"
            | "ff"
            | "fff"
            | "ffff"
            | "fffff"
            | "ffffff"
            | "mp"
            | "mf"
            | "sf"
            | "sfp"
            | "sfpp"
            | "fp"
            | "rf"
            | "rfz"
            | "sfz"
            | "sffz"
            | "fz"
            | "n"
            | "pf"
            | "sfzp"
    )
}

fn write_dyn_direction_xml_offset(
    out: &mut String,
    dynamic: &str,
    staff_num: Option<u32>,
    offset_ticks: Option<i64>,
) {
    if is_standard_musicxml_dynamic(dynamic) {
        out.push_str("      <direction placement=\"below\"><direction-type><dynamics><");
        out.push_str(dynamic);
        out.push_str("/></dynamics></direction-type>");
    } else {
        out.push_str(
            "      <direction placement=\"below\"><direction-type><dynamics><other-dynamics>",
        );
        write_escaped_xml(out, dynamic);
        out.push_str("</other-dynamics></dynamics></direction-type>");
    }
    if let Some(off) = offset_ticks {
        if off != 0 {
            let _ = write!(out, "<offset>{off}</offset>");
        }
    }
    if let Some(st) = staff_num {
        let _ = write!(out, "<staff>{st}</staff>");
    }
    out.push_str("</direction>\n");
}

/// Write `<direction>` carrying one hairpin wedge event, with optional tick `<offset>`.
fn write_hairpin_direction_xml(out: &mut String, hairpin: &str, staff_num: Option<u32>) {
    write_hairpin_direction_xml_offset(out, hairpin, staff_num, None);
}

fn parse_hairpin_spec(hairpin: &str) -> (&'static str, bool, Option<&'static str>) {
    let niente = hairpin.contains("-niente");
    let line_type = if hairpin.contains("-dashed") {
        Some("dashed")
    } else if hairpin.contains("-dotted") {
        Some("dotted")
    } else {
        None
    };
    let wedge = if hairpin.starts_with("cresc") || hairpin == "in" || hairpin.starts_with("in-") {
        "crescendo"
    } else if hairpin.starts_with("dim") || hairpin == "out" || hairpin.starts_with("out-") {
        "diminuendo"
    } else {
        "stop"
    };
    (wedge, niente, line_type)
}

fn write_dir_tail_xml(out: &mut String, offset_ticks: Option<i64>, staff_num: Option<u32>) {
    if let Some(off) = offset_ticks.filter(|&o| o != 0) {
        let _ = write!(out, "<offset>{off}</offset>");
    }
    if let Some(st) = staff_num {
        let _ = write!(out, "<staff>{st}</staff>");
    }
    out.push_str("</direction>\n");
}

fn write_hairpin_direction_xml_offset(
    out: &mut String,
    hairpin: &str,
    staff_num: Option<u32>,
    offset_ticks: Option<i64>,
) {
    let (wedge, niente, line_type) = parse_hairpin_spec(hairpin);
    let niente_attr = if niente { " niente=\"yes\"" } else { "" };
    let ltype_attr = match line_type {
        Some(lt) => format!(" line-type=\"{lt}\""),
        None => String::new(),
    };
    let _ = write!(
        out,
        "      <direction placement=\"below\"><direction-type><wedge type=\"{wedge}\"{niente_attr}{ltype_attr}/></direction-type>"
    );
    write_dir_tail_xml(out, offset_ticks, staff_num);
}

/// Write `<direction>` carrying an `<octave-shift>` (`8va` = down, `8vb` = up, `stop`).
fn write_ottava_direction_xml(
    out: &mut String,
    ottava: &str,
    staff_num: Option<u32>,
    offset_ticks: Option<i64>,
) {
    let (otype, placement, size) = match ottava {
        "8va" => ("down", "above", "8"),
        "8vb" => ("up", "below", "8"),
        "15ma" => ("down", "above", "15"),
        "15mb" => ("up", "below", "15"),
        _ => ("stop", "above", "8"),
    };
    let _ = write!(
        out,
        "      <direction placement=\"{placement}\"><direction-type><octave-shift type=\"{otype}\" size=\"{size}\"/></direction-type>"
    );
    if let Some(off) = offset_ticks {
        if off != 0 {
            let _ = write!(out, "<offset>{off}</offset>");
        }
    }
    if let Some(st) = staff_num {
        let _ = write!(out, "<staff>{st}</staff>");
    }
    out.push_str("</direction>\n");
}

fn write_time_xml(
    out: &mut String,
    beats: u32,
    beat_type: u32,
    time_symbol: Option<&str>,
    time_beats_expr: Option<&str>,
) {
    if time_symbol == Some("senza-misura") {
        out.push_str("        <time><senza-misura/></time>\n");
        return;
    }
    let time_attr = match time_symbol {
        Some(sym @ ("common" | "cut" | "single-number" | "note" | "dotted-note")) => {
            format!(" symbol=\"{sym}\"")
        }
        Some("hidden") => " print-object=\"no\"".to_string(),
        _ => String::new(),
    };
    if let Some(expr) = time_beats_expr.filter(|s| !s.is_empty()) {
        if expr.contains('/') {
            let _ = write!(out, "        <time{time_attr}>");
            for grp in expr.split('+').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((num_s, den_s)) = grp.split_once('/') {
                    out.push_str("<beats>");
                    write_escaped_xml(out, num_s.trim());
                    out.push_str("</beats><beat-type>");
                    write_escaped_xml(out, den_s.trim());
                    out.push_str("</beat-type>");
                }
            }
            out.push_str("</time>\n");
        } else {
            let _ = write!(out, "        <time{time_attr}><beats>");
            write_escaped_xml(out, expr);
            let _ = writeln!(out, "</beats><beat-type>{beat_type}</beat-type></time>");
        }
    } else {
        let _ = writeln!(
            out,
            "        <time{time_attr}><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>"
        );
    }
}

fn write_navigation_xml(out: &mut String, nav: &str) {
    match nav {
        "Segno" => out.push_str("      <direction placement=\"above\"><direction-type><segno/></direction-type></direction>\n"),
        "segno-double" => out.push_str("      <direction placement=\"above\"><direction-type><segno smufl=\"segnoSerpent2\"/></direction-type></direction>\n"),
        "Coda" => out.push_str("      <direction placement=\"above\"><direction-type><coda/></direction-type></direction>\n"),
        "coda-double" => out.push_str("      <direction placement=\"above\"><direction-type><coda smufl=\"codaSquare\"/></direction-type></direction>\n"),
        "D.C." => out.push_str("      <direction placement=\"above\"><direction-type><words>D.C.</words></direction-type><sound dacapo=\"yes\"/></direction>\n"),
        "D.S." => out.push_str("      <direction placement=\"above\"><direction-type><words>D.S.</words></direction-type><sound dalsegno=\"yes\"/></direction>\n"),
        "Fine" => out.push_str("      <direction placement=\"above\"><direction-type><words>Fine</words></direction-type><sound fine=\"yes\"/></direction>\n"),
        "nav-dc-al-fine" => out.push_str("      <direction placement=\"above\"><direction-type><words>D.C. al Fine</words></direction-type><sound dacapo=\"yes\" fine=\"yes\"/></direction>\n"),
        "nav-dc-al-coda" => out.push_str("      <direction placement=\"above\"><direction-type><words>D.C. al Coda</words></direction-type><sound dacapo=\"yes\" tocoda=\"yes\"/></direction>\n"),
        "nav-ds-al-fine" => out.push_str("      <direction placement=\"above\"><direction-type><words>D.S. al Fine</words></direction-type><sound dalsegno=\"yes\" fine=\"yes\"/></direction>\n"),
        "nav-ds-al-coda" => out.push_str("      <direction placement=\"above\"><direction-type><words>D.S. al Coda</words></direction-type><sound dalsegno=\"yes\" tocoda=\"yes\"/></direction>\n"),
        "nav-dss-al-fine" => out.push_str("      <direction placement=\"above\"><direction-type><words>D.S.S. al Fine</words></direction-type><sound dalsegno=\"yes\" fine=\"yes\"/></direction>\n"),
        "nav-dss-al-coda" => out.push_str("      <direction placement=\"above\"><direction-type><words>D.S.S. al Coda</words></direction-type><sound dalsegno=\"yes\" tocoda=\"yes\"/></direction>\n"),
        "nav-ds-al-double-coda" => out.push_str("      <direction placement=\"above\"><direction-type><words>D.S. al Double Coda</words></direction-type><sound dalsegno=\"yes\" tocoda=\"double-coda\"/></direction>\n"),
        "nav-to-coda" => out.push_str("      <direction placement=\"above\"><direction-type><words>To Coda</words></direction-type><sound tocoda=\"yes\"/></direction>\n"),
        "nav-to-double-coda" => out.push_str("      <direction placement=\"above\"><direction-type><words>To Double Coda</words></direction-type><sound tocoda=\"double-coda\"/></direction>\n"),
        _ => {}
    }
}

fn write_measure_style_xml(out: &mut String, mf: &FullMeasureExt, measure_repeat_open: &mut bool) {
    if let Some(mr) = mf.multirest {
        let _ = writeln!(
            out,
            "        <measure-style><multiple-rest>{mr}</multiple-rest></measure-style>"
        );
    } else if let Some(mrep) = mf.measure_repeat {
        if mrep == 0 {
            out.push_str(
                "        <measure-style><measure-repeat type=\"stop\"/></measure-style>\n",
            );
            *measure_repeat_open = false;
        } else {
            let _ = writeln!(
                out,
                "        <measure-style><measure-repeat type=\"start\">{mrep}</measure-repeat></measure-style>"
            );
            *measure_repeat_open = true;
        }
    }
    if let Some(sl) = mf.slash_style {
        if sl && mf.slash_use_stems {
            out.push_str("        <measure-style><slash type=\"start\" use-stems=\"yes\"/></measure-style>\n");
        } else {
            let stype = if sl { "start" } else { "stop" };
            let _ = writeln!(
                out,
                "        <measure-style><slash type=\"{stype}\"/></measure-style>"
            );
        }
    }
    if let Some(brep) = mf.beat_repeat {
        if brep == 0 {
            out.push_str("        <measure-style><beat-repeat type=\"stop\"/></measure-style>\n");
        } else {
            let _ = writeln!(
                out,
                "        <measure-style><beat-repeat type=\"start\" slashes=\"{brep}\"/></measure-style>"
            );
        }
    }
}

/// Write a mid-bar `<attributes>` element for a cursor-anchored clef/key/time change.
fn write_midbar_attr_xml(out: &mut String, kind: &str, value: &str, staff_num: Option<u32>) {
    match kind {
        "clef" => {
            if value == "none" || value == "N" {
                out.push_str("      <attributes>\n");
                write_clef_xml(out, 'N', 0, None, staff_num);
                out.push_str("      </attributes>\n");
                return;
            }
            let mut parts = value.split('-');
            let sign = parts.next().and_then(|s| s.chars().next()).unwrap_or('G');
            let line: u32 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(2);
            let oct = match parts.next() {
                Some("15mb") => Some(-2),
                Some("8vb") => Some(-1),
                Some("8va") => Some(1),
                Some("15ma") => Some(2),
                _ => None,
            };
            out.push_str("      <attributes>\n");
            write_clef_xml(out, sign, line, oct, staff_num);
            out.push_str("      </attributes>\n");
        }
        "key" => {
            if let Ok(k) = value.parse::<i32>() {
                out.push_str("      <attributes>\n");
                let _ = writeln!(out, "        <key><fifths>{k}</fifths></key>");
                out.push_str("      </attributes>\n");
            }
        }
        "time" => {
            if matches!(
                value,
                "common"
                    | "cut"
                    | "senza-misura"
                    | "single-number"
                    | "note"
                    | "dotted-note"
                    | "hidden"
            ) {
                let (b, bt) = if value == "cut" { (2, 2) } else { (4, 4) };
                out.push_str("      <attributes>\n");
                write_time_xml(out, b, bt, Some(value), None);
                out.push_str("      </attributes>\n");
            } else if value.contains('/') {
                out.push_str("      <attributes>\n");
                write_time_xml(out, 4, 4, None, Some(value));
                out.push_str("      </attributes>\n");
            } else if let Some((b_str, t_str)) = value.split_once('-') {
                if let Ok(t) = t_str.parse::<u32>() {
                    out.push_str("      <attributes>\n");
                    if b_str.contains('+') {
                        write_time_xml(out, 4, t, None, Some(b_str));
                    } else if let Ok(b) = b_str.parse::<u32>() {
                        write_time_xml(out, b, t, None, None);
                    }
                    out.push_str("      </attributes>\n");
                }
            }
        }
        "transpose" => {
            if let Some((d_s, c_s)) = value.split_once(':') {
                if let (Ok(dia), Ok(chr)) = (d_s.parse::<i32>(), c_s.parse::<i32>()) {
                    let (rem_dia, rem_chr, oct, _, _) =
                        resolve_transpose_components(Some((dia, chr)), None)
                            .unwrap_or((0, 0, None, 0, 0));
                    out.push_str("      <attributes>\n");
                    write_transpose_xml(out, rem_dia, rem_chr, oct, staff_num);
                    out.push_str("      </attributes>\n");
                }
            }
        }
        _ => {}
    }
}

/// Parsed components of a chord symbol such as `"Bbm7/F"`, `"F#maj7"`, or `"C"`.
struct ParsedHarmony<'a> {
    root_step: char,
    root_alter: i32,
    suffix: std::borrow::Cow<'a, str>,
    kind_enum: &'static str,
    bass: Option<(char, i32)>,
    no_chord: bool,
}

fn normalize_chord_suffix_ascii(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains(['\u{2212}', '\u{2013}', '\u{2014}', '♭', '♯', '♮']) {
        std::borrow::Cow::Borrowed(s)
    } else {
        std::borrow::Cow::Owned(
            s.replace(['\u{2212}', '\u{2013}', '\u{2014}'], "-")
                .replace('♭', "b")
                .replace('♯', "#")
                .replace('♮', "n"),
        )
    }
}

fn parse_alter_prefix(s: &str) -> (i32, &str) {
    if let Some(rest) = s
        .strip_prefix("##")
        .or_else(|| s.strip_prefix("♯♯"))
        .or_else(|| s.strip_prefix('𝄪'))
    {
        (2, rest)
    } else if let Some(rest) = s
        .strip_prefix("bb")
        .or_else(|| s.strip_prefix("♭♭"))
        .or_else(|| s.strip_prefix('𝄫'))
    {
        (-2, rest)
    } else if let Some(rest) = s.strip_prefix('#').or_else(|| s.strip_prefix('♯')) {
        (1, rest)
    } else if let Some(rest) = s.strip_prefix('b').or_else(|| s.strip_prefix('♭')) {
        (-1, rest)
    } else {
        (0, s)
    }
}

fn parse_exact_pitch_class(s: &str) -> Option<(char, i32)> {
    let mut chars = s.chars();
    let first = chars.next()?;
    let step = first.to_ascii_uppercase();
    if !matches!(step, 'A'..='G') {
        return None;
    }
    let (alter, rem) = parse_alter_prefix(chars.as_str());
    if rem.is_empty() {
        Some((step, alter))
    } else {
        None
    }
}

fn chord_suffix_to_kind_enum(suffix: &str) -> &'static str {
    let norm: std::borrow::Cow<'_, str> = if suffix.contains("Maj") || suffix.contains('^') {
        let mut s = suffix.replace("Maj", "maj");
        if s.contains('^') {
            let mut out = String::with_capacity(s.len() + 4);
            let bytes = s.as_bytes();
            for (idx, ch) in s.char_indices() {
                if ch == '^' {
                    let next = bytes.get(idx + 1).copied();
                    if next.is_some_and(|b| b.is_ascii_digit()) {
                        out.push_str("maj");
                    } else {
                        out.push_str("maj7");
                    }
                } else {
                    out.push(ch);
                }
            }
            s = out;
        }
        std::borrow::Cow::Owned(s)
    } else {
        std::borrow::Cow::Borrowed(suffix)
    };
    match norm.as_ref() {
        "" | "maj" | "M" | "(maj)" => "major",
        "m" | "min" | "-" => "minor",
        "7" => "dominant",
        "maj7" | "M7" | "Δ7" | "Δ" | "\u{2206}7" | "\u{2206}" => "major-seventh",
        "m7" | "min7" | "-7" => "minor-seventh",
        "dim" | "°" | "º" | "o" => "diminished",
        "dim7" | "°7" | "º7" | "o7" => "diminished-seventh",
        "m7b5" | "m7(b5)" | "m7♭5" | "m7(♭5)" | "ø" | "ø7" | "Ø" | "Ø7" | "-7b5" | "-7(b5)"
        | "-(b5)" | "-ø7" => "half-diminished",
        "aug" | "+" => "augmented",
        "aug7" | "+7" | "7+" | "7#5" => "augmented-seventh",
        "6" | "6/9" | "69" => "major-sixth",
        "m6" | "min6" | "-6" | "m6/9" | "min6/9" | "-6/9" | "-69" => "minor-sixth",
        "9" => "dominant-ninth",
        "maj9" | "M9" | "Δ9" | "\u{2206}9" => "major-ninth",
        "m9" | "min9" | "-9" => "minor-ninth",
        "11" => "dominant-11th",
        "maj11" | "M11" => "major-11th",
        "m11" | "min11" | "-11" => "minor-11th",
        "13" => "dominant-13th",
        "maj13" | "M13" => "major-13th",
        "m13" | "min13" | "-13" => "minor-13th",
        "sus2" | "7sus2" | "9sus2" | "13sus2" | "maj7sus2" => "suspended-second",
        "sus4" | "sus" | "7sus4" | "7sus" | "9sus4" | "9sus" | "13sus4" | "13sus" | "maj7sus4" => {
            "suspended-fourth"
        }
        "5" => "power",
        "m(maj7)" | "mmaj7" | "mM7" | "m(Δ7)" | "m(\u{2206}7)" | "mΔ7" | "m\u{2206}7"
        | "-(maj7)" | "-maj7" | "-M7" | "-(Δ7)" | "-(\u{2206}7)" | "-Δ7" | "-\u{2206}7" => {
            "major-minor"
        }
        "ped" => "pedal",
        s => {
            // Check sus2/sus4 before 7/9/13/maj7 so e.g. `13sus4`, `7sus2`, `maj7sus4` map cleanly.
            if s.contains("sus2") {
                "suspended-second"
            } else if s.contains("sus4")
                || s.starts_with("sus")
                || s.ends_with("sus")
                || s.contains("7sus")
                || s.contains("9sus")
                || s.contains("13sus")
            {
                "suspended-fourth"
            } else if s.starts_with("m7b5")
                || s.starts_with("m7(b5)")
                || s.starts_with("ø")
                || s.starts_with('Ø')
                || s.starts_with("-7b5")
                || s.starts_with("-7(b5)")
                || s.starts_with("-(b5)")
            {
                "half-diminished"
            } else if s.starts_with("maj13") || s.starts_with("M13") {
                "major-13th"
            } else if s.starts_with("maj11") || s.starts_with("M11") {
                "major-11th"
            } else if s.starts_with("maj9")
                || s.starts_with("M9")
                || s.starts_with("Δ9")
                || s.starts_with("\u{2206}9")
            {
                "major-ninth"
            } else if s.starts_with("m(maj7)")
                || s.starts_with("mmaj7")
                || s.starts_with("mM7")
                || s.starts_with("m(Δ7)")
                || s.starts_with("m(\u{2206}7)")
                || s.starts_with("mΔ7")
                || s.starts_with("m\u{2206}7")
                || s.starts_with("-(maj7)")
                || s.starts_with("-maj7")
                || s.starts_with("-M7")
                || s.starts_with("-(Δ7)")
                || s.starts_with("-(\u{2206}7)")
                || s.starts_with("-Δ7")
                || s.starts_with("-\u{2206}7")
            {
                "major-minor"
            } else if s.starts_with("maj7")
                || s.starts_with("M7")
                || s.starts_with("Δ7")
                || s.starts_with('Δ')
                || s.starts_with("\u{2206}7")
                || s.starts_with('\u{2206}')
            {
                "major-seventh"
            } else if s.starts_with("m(add")
                || s.starts_with("min(add")
                || s.starts_with("madd")
                || s.starts_with("-(add")
                || s.starts_with("-add")
            {
                "minor"
            } else if s.starts_with("add") || s.starts_with("(add") {
                "major"
            } else if s.starts_with("m13") || s.starts_with("min13") || s.starts_with("-13") {
                "minor-13th"
            } else if s.starts_with("m11") || s.starts_with("min11") || s.starts_with("-11") {
                "minor-11th"
            } else if s.starts_with("m9") || s.starts_with("min9") || s.starts_with("-9") {
                "minor-ninth"
            } else if s.starts_with("m7") || s.starts_with("min7") || s.starts_with("-7") {
                "minor-seventh"
            } else if s.starts_with("m6") || s.starts_with("min6") || s.starts_with("-6") {
                "minor-sixth"
            } else if s.starts_with("dim7")
                || s.starts_with("°7")
                || s.starts_with("º7")
                || s.starts_with("o7")
            {
                "diminished-seventh"
            } else if s.starts_with("dim")
                || s.starts_with('°')
                || s.starts_with('º')
                || s.starts_with('o')
            {
                "diminished"
            } else if s.starts_with("aug7")
                || s.starts_with("+7")
                || s.starts_with("7+")
                || s.starts_with("7#5")
            {
                "augmented-seventh"
            } else if s.starts_with("aug") || s.starts_with('+') {
                "augmented"
            } else if s.starts_with("13") {
                "dominant-13th"
            } else if s.starts_with("11") {
                "dominant-11th"
            } else if s.starts_with('9') {
                "dominant-ninth"
            } else if s.starts_with('7') {
                "dominant"
            } else if s.starts_with('6') {
                "major-sixth"
            } else if s.starts_with("m(") || s.starts_with("min") || s.starts_with("-(") {
                "minor"
            } else {
                "other"
            }
        }
    }
}

fn parse_chord_symbol(raw: &str) -> Option<ParsedHarmony<'_>> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("N.C.") || s.eq_ignore_ascii_case("NC") {
        return Some(ParsedHarmony {
            root_step: 'C',
            root_alter: 0,
            suffix: std::borrow::Cow::Borrowed("N.C."),
            kind_enum: "none",
            bass: None,
            no_chord: true,
        });
    }
    let mut chars = s.chars();
    let first = chars.next()?;
    let root_step = first.to_ascii_uppercase();
    if !matches!(root_step, 'A'..='G') {
        return None;
    }
    let (root_alter, rest) = parse_alter_prefix(chars.as_str());
    let (raw_suffix, bass) = if let Some(slash_idx) = rest.rfind('/') {
        let bass_cand = rest[slash_idx + 1..].trim();
        if let Some(parsed_bass) = parse_exact_pitch_class(bass_cand) {
            (rest[..slash_idx].trim(), Some(parsed_bass))
        } else {
            (rest.trim(), None)
        }
    } else {
        (rest.trim(), None)
    };
    let suffix = normalize_chord_suffix_ascii(raw_suffix);
    let kind_enum = chord_suffix_to_kind_enum(suffix.as_ref());
    Some(ParsedHarmony {
        root_step,
        root_alter,
        suffix,
        kind_enum,
        bass,
        no_chord: false,
    })
}

fn write_mscx_harmony_event(out: &mut String, kind: &str, raw: &str) {
    if kind == "harm_v5" {
        let toks: Vec<&str> = raw.split_whitespace().collect();
        if let Ok(parsed) = v5_canon::parse_harm_v5_tokens(&toks, true) {
            v5_canon::write_harm_v5_mscx(out, &parsed);
        }
    } else {
        write_mscx_harmony_xml(out, raw);
    }
}

/// Write a MuseScore 4 `<Harmony>` element using tonal pitch classes (`<root>`,
/// optional `<name>`, optional `<base>`).
fn write_mscx_harmony_xml(out: &mut String, raw: &str) {
    let Some(parsed) = parse_chord_symbol(raw) else {
        return;
    };
    out.push_str("          <Harmony>\n");
    if parsed.no_chord {
        out.push_str("            <name>N.C.</name>\n");
        out.push_str("            </Harmony>\n");
        return;
    }
    let _ = writeln!(
        out,
        "            <root>{}</root>",
        tpc(parsed.root_step, parsed.root_alter)
    );
    if !parsed.suffix.is_empty() {
        out.push_str("            <name>");
        write_escaped_xml(out, parsed.suffix.as_ref());
        out.push_str("</name>\n");
    }
    if let Some((b_step, b_alter)) = parsed.bass {
        let _ = writeln!(out, "            <base>{}</base>", tpc(b_step, b_alter));
    }
    out.push_str("            </Harmony>\n");
}

fn parse_metronome_bpm_str(pm_part: &str) -> Option<f64> {
    if pm_part.is_empty()
        || !pm_part.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        || pm_part.bytes().filter(|&b| b == b'.').count() > 1
    {
        return None;
    }
    let pm: f64 = pm_part.parse().ok()?;
    (pm.is_finite() && (10.0..=500.0).contains(&pm)).then_some(pm)
}

fn parse_metronome_tempo(val: &str) -> Option<(&'static str, usize, &str, f64, Option<&str>)> {
    let trimmed = val.trim();
    if let Some((lhs, rhs)) = trimmed.split_once('=') {
        let lhs = lhs.trim();
        let rhs = rhs.trim();
        let raw_unit = lhs.trim_end_matches('.');
        let dots = lhs.len() - raw_unit.len();
        if dots > 2 {
            return None;
        }
        let (unit, unit_mult): (&'static str, f64) = match raw_unit {
            "long" => ("long", 16.0),
            "breve" => ("breve", 8.0),
            "whole" | "w" | "1" => ("whole", 4.0),
            "half" | "h" | "2" => ("half", 2.0),
            "quarter" | "q" | "4" => ("quarter", 1.0),
            "eighth" | "e" | "8" => ("eighth", 0.5),
            "16th" | "s" | "16" => ("16th", 0.25),
            "32nd" | "32" => ("32nd", 0.125),
            "64th" | "64" => ("64th", 0.0625),
            "128th" | "128" => ("128th", 0.03125),
            "" if dots == 0 => ("quarter", 1.0),
            _ => return None,
        };
        let (pm_part, trailing) = match rhs.find(char::is_whitespace) {
            Some(pos) => {
                let rest = rhs[pos..].trim();
                (&rhs[..pos], (!rest.is_empty()).then_some(rest))
            }
            None => (rhs, None),
        };
        let pm = parse_metronome_bpm_str(pm_part)?;
        if raw_unit.is_empty() && !(20.0..=300.0).contains(&pm) {
            return None;
        }
        let dot_mult = 2.0 - 0.5_f64.powi(dots as i32);
        return Some((unit, dots, pm_part, pm * unit_mult * dot_mult, trailing));
    }
    // Support `"Allegro (120)"`, `"Andante (q=72)"`, `"Moderato (quarter.=60)"`.
    if let Some(stripped) = trimmed.strip_suffix(')') {
        if let Some(open_idx) = stripped.rfind('(') {
            let before = stripped[..open_idx].trim();
            let inside = stripped[open_idx + 1..].trim();
            if inside.contains('=') {
                if let Some((unit, dots, pm_part, q_bpm, inner_tr)) = parse_metronome_tempo(inside)
                {
                    let tr = inner_tr.or((!before.is_empty()).then_some(before));
                    return Some((unit, dots, pm_part, q_bpm, tr));
                }
            } else if let Some(pm) = parse_metronome_bpm_str(inside) {
                return Some((
                    "quarter",
                    0,
                    inside,
                    pm,
                    (!before.is_empty()).then_some(before),
                ));
            }
        }
    }
    None
}

fn format_tempo_bpm(bpm: f64) -> String {
    if (bpm - bpm.round()).abs() < 1e-6 {
        format!("{}", bpm.round() as i64)
    } else {
        let s = format!("{bpm:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn write_figured_bass_xml(out: &mut String, raw: &str, staff_num: Option<u32>) {
    let mut figs: Vec<(Option<&'static str>, String, Option<&'static str>)> = Vec::new();
    for part in raw.split('/') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            // An empty segment immediately after a figure represents a trailing `/` slash suffix
            // (e.g. `6//4` -> figure `6/` then `4`, or `6/` -> figure `6/`).
            if let Some(last) = figs.last_mut() {
                if last.2.is_none() {
                    last.2 = Some("slash");
                }
            }
            continue;
        }
        let (prefix, rest) = if matches!(trimmed, "backslash" | "back-slash") {
            (None, trimmed)
        } else if let Some(r) = trimmed.strip_prefix("##") {
            (Some("double-sharp"), r)
        } else if let Some(r) = trimmed.strip_prefix("bb") {
            (Some("flat-flat"), r)
        } else if let Some(r) = trimmed.strip_prefix('#') {
            (Some("sharp"), r)
        } else if let Some(r) = trimmed.strip_prefix('b') {
            (Some("flat"), r)
        } else if let Some(r) = trimmed.strip_prefix('n') {
            (Some("natural"), r)
        } else {
            (None, trimmed)
        };
        let (num_part, suffix) = if let Some(r) = rest.strip_suffix('+') {
            (r, Some("cross"))
        } else if let Some(r) = rest
            .strip_suffix('\\')
            .or_else(|| rest.strip_suffix("backslash"))
            .or_else(|| rest.strip_suffix("back-slash"))
        {
            (r, Some("back-slash"))
        } else if let Some(r) = rest.strip_suffix("##").filter(|r| !r.is_empty()) {
            (r, Some("double-sharp"))
        } else if let Some(r) = rest.strip_suffix("bb").filter(|r| !r.is_empty()) {
            (r, Some("flat-flat"))
        } else if let Some(r) = rest.strip_suffix('#').filter(|r| !r.is_empty()) {
            (r, Some("sharp"))
        } else if let Some(r) = rest.strip_suffix('b').filter(|r| !r.is_empty()) {
            (r, Some("flat"))
        } else if let Some(r) = rest.strip_suffix('n').filter(|r| !r.is_empty()) {
            (r, Some("natural"))
        } else {
            (rest, None)
        };
        figs.push((prefix, num_part.to_string(), suffix));
    }
    out.push_str("      <figured-bass>");
    for (prefix, num, suffix) in figs {
        if prefix.is_none() && num.is_empty() && suffix.is_none() {
            continue;
        }
        out.push_str("<figure>");
        if let Some(p) = prefix {
            let _ = write!(out, "<prefix>{p}</prefix>");
        }
        if !num.is_empty() {
            out.push_str("<figure-number>");
            write_escaped_xml(out, &num);
            out.push_str("</figure-number>");
        }
        if let Some(sf) = suffix {
            let _ = write!(out, "<suffix>{sf}</suffix>");
        }
        out.push_str("</figure>");
    }
    if let Some(st) = staff_num.filter(|&s| s > 1) {
        let _ = write!(out, "<staff>{st}</staff>");
    }
    out.push_str("</figured-bass>\n");
}

/// Write one [`TimedEvent`] at the current cursor (with optional `<offset>` for directions).
fn write_timed_event_xml(
    out: &mut String,
    ev: &TimedEvent,
    staff_num: Option<u32>,
    offset_ticks: Option<i64>,
) {
    match ev.kind.as_str() {
        "dynamic" => write_dyn_direction_xml_offset(out, &ev.value, staff_num, offset_ticks),
        "hairpin" => write_hairpin_direction_xml_offset(out, &ev.value, staff_num, offset_ticks),
        "hairpin-num" => {
            if let Some((num, kind)) = ev.value.split_once(':') {
                if let Some(n) = num.trim().parse::<u32>().ok().filter(|&n| n >= 1) {
                    let (wedge, niente, line_type) = parse_hairpin_spec(kind);
                    let niente_attr = if niente { " niente=\"yes\"" } else { "" };
                    let ltype_attr = match line_type {
                        Some(lt) => format!(" line-type=\"{lt}\""),
                        None => String::new(),
                    };
                    let _ = write!(
                        out,
                        "      <direction placement=\"below\"><direction-type><wedge type=\"{wedge}\" number=\"{n}\"{niente_attr}{ltype_attr}/></direction-type>"
                    );
                    write_dir_tail_xml(out, offset_ticks, staff_num);
                }
            }
        }
        "dashes" => {
            let dtype = if ev.value == "start" { "start" } else { "stop" };
            let _ = write!(
                out,
                "      <direction placement=\"below\"><direction-type><dashes type=\"{dtype}\"/></direction-type>"
            );
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</direction>\n");
        }
        "damp" => {
            out.push_str("      <direction placement=\"above\"><direction-type><damp/></direction-type>");
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</direction>\n");
        }
        "damp-all" => {
            out.push_str("      <direction placement=\"above\"><direction-type><damp-all/></direction-type>");
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</direction>\n");
        }
        "ottava" => write_ottava_direction_xml(out, &ev.value, staff_num, offset_ticks),
        "ottava-15" => {
            let (otype, placement) = match ev.value.as_str() {
                "15ma" => ("down", "above"),
                "15mb" => ("up", "below"),
                _ => ("stop", "above"),
            };
            let _ = write!(
                out,
                "      <direction placement=\"{placement}\"><direction-type><octave-shift type=\"{otype}\" size=\"15\"/></direction-type>"
            );
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</direction>\n");
        }
        "pedal" => {
            match ev.value.as_str() {
                "start" | "open" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"start\" sign=\"yes\"/></direction-type>");
                }
                "change" | "half" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"change\" sign=\"yes\"/></direction-type>");
                }
                "uc-open" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><words>una corda</words></direction-type>");
                }
                "uc-close" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><words>tre corde</words></direction-type>");
                }
                "sost-open" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"sostenuto\"/></direction-type>");
                }
                "sost-close" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"stop\" sostenuto=\"yes\"/></direction-type>");
                }
                "line-start" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"start\" line=\"yes\" sign=\"no\"/></direction-type>");
                }
                "line-change" | "line-half" | "bounce" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"change\" line=\"yes\" sign=\"no\"/></direction-type>");
                }
                "line-stop" => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"stop\" line=\"yes\" sign=\"no\"/></direction-type>");
                }
                _ => {
                    out.push_str("      <direction placement=\"below\"><direction-type><pedal type=\"stop\" sign=\"yes\"/></direction-type>");
                }
            }
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</direction>\n");
        }
        "harm" | "harmony" => {
            let Some(parsed) = parse_chord_symbol(&ev.value) else {
                return;
            };
            if parsed.no_chord {
                out.push_str("      <harmony><root><root-step text=\"\">C</root-step></root><kind text=\"N.C.\">none</kind>");
            } else {
                out.push_str("      <harmony><root><root-step>");
                out.push(parsed.root_step);
                out.push_str("</root-step>");
                if parsed.root_alter != 0 {
                    let _ = write!(out, "<root-alter>{}</root-alter>", parsed.root_alter);
                }
                out.push_str("</root><kind text=\"");
                write_escaped_xml(out, parsed.suffix.as_ref());
                let _ = write!(out, "\">{}</kind>", parsed.kind_enum);
                if let Some((b_step, b_alter)) = parsed.bass {
                    out.push_str("<bass><bass-step>");
                    out.push(b_step);
                    out.push_str("</bass-step>");
                    if b_alter != 0 {
                        let _ = write!(out, "<bass-alter>{b_alter}</bass-alter>");
                    }
                    out.push_str("</bass>");
                }
            }
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</harmony>\n");
        }
        "harm_v5" => {
            let toks: Vec<&str> = ev.value.split_whitespace().collect();
            if let Ok(parsed) = v5_canon::parse_harm_v5_tokens(&toks, true) {
                v5_canon::write_harm_v5_musicxml(out, &parsed, offset_ticks, staff_num);
            }
        }
        "tempo" => {
            if let Some((unit, dots, pm_str, q_bpm, trailing)) = parse_metronome_tempo(&ev.value) {
                let _ = write!(
                    out,
                    "      <direction placement=\"above\"><direction-type><metronome><beat-unit>{unit}</beat-unit>"
                );
                for _ in 0..dots {
                    out.push_str("<beat-unit-dot/>");
                }
                out.push_str("<per-minute>");
                write_escaped_xml(out, pm_str);
                out.push_str("</per-minute></metronome></direction-type>");
                if let Some(style_txt) = trailing {
                    out.push_str("<direction-type><words>");
                    write_escaped_xml(out, style_txt);
                    out.push_str("</words></direction-type>");
                }
                if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                    let _ = write!(out, "<offset>{off}</offset>");
                }
                if let Some(st) = staff_num {
                    let _ = write!(out, "<staff>{st}</staff>");
                }
                let _ = write!(out, "<sound tempo=\"{}\"/>", format_tempo_bpm(q_bpm));
                out.push_str("</direction>\n");
            } else {
                out.push_str("      <direction placement=\"above\"><direction-type><words>");
                write_escaped_xml(out, &ev.value);
                out.push_str("</words></direction-type>");
                if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                    let _ = write!(out, "<offset>{off}</offset>");
                }
                if let Some(st) = staff_num {
                    let _ = write!(out, "<staff>{st}</staff>");
                }
                out.push_str("</direction>\n");
            }
        }
        "tempo_v5" => {
            let toks: Vec<&str> = ev.value.split_whitespace().collect();
            if let Ok(parsed) = v5_canon::parse_tempo_v5_tokens(&toks, true) {
                v5_canon::write_tempo_v5_musicxml(out, &parsed, offset_ticks, staff_num);
            }
        }
        "dir" => {
            out.push_str("      <direction placement=\"below\"><direction-type><words>");
            write_escaped_xml(out, &ev.value);
            out.push_str("</words></direction-type>");
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</direction>\n");
        }
        "reh" => {
            let (enc_attr, text) = if let Some(t) = ev.value.strip_prefix("box:") {
                (" enclosure=\"square\"", t)
            } else if let Some(t) = ev.value.strip_prefix("circle:") {
                (" enclosure=\"circle\"", t)
            } else if let Some(t) = ev.value.strip_prefix("bracket:") {
                (" enclosure=\"bracket\"", t)
            } else {
                ("", ev.value.as_str())
            };
            let _ = write!(
                out,
                "      <direction placement=\"above\"><direction-type><rehearsal{enc_attr}>"
            );
            write_escaped_xml(out, text);
            out.push_str("</rehearsal></direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "bar-mid" => {
            let bstyle = match ev.value.as_str() {
                "single" => "regular",
                "double" => "light-light",
                other => other,
            };
            out.push_str("      <barline location=\"middle\"><bar-style>");
            write_escaped_xml(out, bstyle);
            out.push_str("</bar-style></barline>\n");
        }
        "harp-pedal" => {
            const STEPS: [char; 7] = ['D', 'C', 'B', 'E', 'F', 'G', 'A'];
            out.push_str("      <direction placement=\"below\"><direction-type><harp-pedals>");
            for (idx, step) in STEPS.iter().enumerate() {
                let alter = match ev.value.as_bytes().get(idx).copied() {
                    Some(b'b' | b'B') => -1,
                    Some(b'#') => 1,
                    _ => 0,
                };
                let _ = write!(
                    out,
                    "<pedal-tuning><pedal-step>{step}</pedal-step><pedal-alter>{alter}</pedal-alter></pedal-tuning>"
                );
            }
            out.push_str("</harp-pedals></direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "fret-grid" => {
            let toks: Vec<&str> = ev.value.split_whitespace().collect();
            let n_strings = toks
                .iter()
                .filter(|&&t| matches!(t, "fg-mute" | "fg-open" | "fg-dot"))
                .count()
                .clamp(1, 12);
            let mut first_fret: Option<u32> = None;
            let mut notes: Vec<(usize, u32, bool, bool)> = Vec::new();
            let mut cur_str = n_strings;
            let mut barre_start = false;
            let mut ti = 0;
            while ti < toks.len() {
                match toks[ti] {
                    "fg-first" => {
                        if let Some(ff) = toks.get(ti + 1).and_then(|s| s.parse::<u32>().ok()) {
                            first_fret = Some(ff);
                            ti += 2;
                            continue;
                        }
                    }
                    "fg-barre-open" => barre_start = true,
                    "fg-barre-close" => {
                        if let Some(last) = notes.last_mut() {
                            last.3 = true;
                        }
                    }
                    "fg-mute" => cur_str = cur_str.saturating_sub(1),
                    "fg-open" => {
                        if cur_str >= 1 {
                            notes.push((cur_str, 0, barre_start, false));
                            cur_str -= 1;
                        }
                        barre_start = false;
                    }
                    "fg-dot" => {
                        let fret = toks
                            .get(ti + 1)
                            .and_then(|s| s.parse::<u32>().ok())
                            .unwrap_or(1);
                        if cur_str >= 1 {
                            notes.push((cur_str, fret, barre_start, false));
                            cur_str -= 1;
                        }
                        barre_start = false;
                        if toks.get(ti + 1).and_then(|s| s.parse::<u32>().ok()).is_some() {
                            ti += 2;
                            continue;
                        }
                    }
                    _ => {}
                }
                ti += 1;
            }
            out.push_str("      <harmony><root><root-step text=\"\">C</root-step></root><kind text=\"\">none</kind><frame>");
            let _ = write!(out, "<frame-strings>{n_strings}</frame-strings><frame-frets>4</frame-frets>");
            if let Some(ff) = first_fret {
                let _ = write!(out, "<first-fret>{ff}</first-fret>");
            }
            for (st, fr, b_start, b_stop) in notes {
                let _ = write!(out, "<frame-note><string>{st}</string><fret>{fr}</fret>");
                if b_start {
                    out.push_str("<barre type=\"start\"/>");
                }
                if b_stop {
                    out.push_str("<barre type=\"stop\"/>");
                }
                out.push_str("</frame-note>");
            }
            out.push_str("</frame>");
            if let Some(off) = offset_ticks.filter(|&o| o != 0) {
                let _ = write!(out, "<offset>{off}</offset>");
            }
            if let Some(st) = staff_num {
                let _ = write!(out, "<staff>{st}</staff>");
            }
            out.push_str("</harmony>\n");
        }
        "tempo-eq" => {
            let toks: Vec<&str> = ev.value.split_whitespace().collect();
            #[derive(Clone)]
            enum EqItem<'a> {
                Note { typ: &'a str, dots: usize, tup_start: bool, tup_stop: bool },
                Rel(&'static str),
            }
            let mut items: Vec<EqItem<'_>> = Vec::new();
            let mut pending_tup_start = false;
            for tok in toks {
                match tok {
                    "tup-open" => pending_tup_start = true,
                    "tup-close" => {
                        if let Some(EqItem::Note { tup_stop, .. }) = items.last_mut() {
                            *tup_stop = true;
                        }
                    }
                    "eq-equals" => items.push(EqItem::Rel("equals")),
                    "eq-approx" => items.push(EqItem::Rel("approximately")),
                    "eq-range" => items.push(EqItem::Rel("range")),
                    "dot" => {
                        if let Some(EqItem::Note { dots, .. }) = items.last_mut() {
                            *dots += 1;
                        }
                    }
                    other => {
                        items.push(EqItem::Note {
                            typ: other,
                            dots: 0,
                            tup_start: std::mem::take(&mut pending_tup_start),
                            tup_stop: false,
                        });
                    }
                }
            }
            out.push_str("      <direction placement=\"above\"><direction-type><metronome>");
            for item in items {
                match item {
                    EqItem::Rel(rel) => {
                        let _ = write!(out, "<metronome-relation>{rel}</metronome-relation>");
                    }
                    EqItem::Note { typ, dots, tup_start, tup_stop } => {
                        out.push_str("<metronome-note><metronome-type>");
                        write_escaped_xml(out, typ);
                        out.push_str("</metronome-type>");
                        for _ in 0..dots {
                            out.push_str("<metronome-dot/>");
                        }
                        if tup_start {
                            out.push_str("<metronome-tuplet type=\"start\"/>");
                        }
                        if tup_stop {
                            out.push_str("<metronome-tuplet type=\"stop\"/>");
                        }
                        out.push_str("</metronome-note>");
                    }
                }
            }
            out.push_str("</metronome></direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "tempo-feel" => {
            let txt = match ev.value.as_str() {
                "feel-swing" => "Swing",
                "feel-straight" => "Straight",
                "feel-double-time" => "Double time",
                "feel-half-time" => "Half time",
                other => other,
            };
            out.push_str("      <direction placement=\"above\"><direction-type><words>");
            write_escaped_xml(out, txt);
            out.push_str("</words></direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "pvoice" => {
            out.push_str("      <direction placement=\"above\"><direction-type>");
            match ev.value.as_str() {
                "H" => out.push_str("<principal-voice type=\"start\" symbol=\"Hauptstimme\"/>"),
                "N" => out.push_str("<principal-voice type=\"start\" symbol=\"Nebenstimme\"/>"),
                "plain" => out.push_str("<principal-voice type=\"start\" symbol=\"plain\"/>"),
                _ => out.push_str("<principal-voice type=\"stop\" symbol=\"none\"/>"),
            }
            out.push_str("</direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "bracket" => {
            let (btype, lend) = match ev.value.as_str() {
                "open-up" => ("start", "up"),
                "open-down" => ("start", "down"),
                "close-up" => ("stop", "up"),
                _ => ("stop", "down"),
            };
            let _ = write!(
                out,
                "      <direction placement=\"above\"><direction-type><bracket type=\"{btype}\" line-end=\"{lend}\"/></direction-type>"
            );
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "staff-div" => match ev.value.as_str() {
            "up" => out.push_str("      <attributes><staff-divide type=\"up\"/></attributes>\n"),
            "down" => out.push_str("      <attributes><staff-divide type=\"down\"/></attributes>\n"),
            "updown" => {
                out.push_str("      <attributes><staff-divide type=\"up-down\"/></attributes>\n")
            }
            other => {
                out.push_str("      <direction><direction-type><other-direction print-object=\"no\">staff-div-");
                write_escaped_xml(out, other);
                out.push_str("</other-direction></direction-type>");
                write_dir_tail_xml(out, offset_ticks, staff_num);
            }
        },
        "key-cancel" => {
            out.push_str("      <attributes><key><cancel>0</cancel><fifths>0</fifths></key></attributes>\n");
        }
        "key-custom" => {
            out.push_str("      <attributes><key>");
            for pair in ev.value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some((step, alt)) = pair.split_once(':') {
                    out.push_str("<key-step>");
                    write_escaped_xml(out, step.trim());
                    out.push_str("</key-step><key-alter>");
                    write_escaped_xml(out, alt.trim());
                    out.push_str("</key-alter>");
                }
            }
            out.push_str("</key></attributes>\n");
        }
        "key-attr" => match ev.value.as_str() {
            "atonal" => out.push_str("      <attributes><key><mode>none</mode></key></attributes>\n"),
            "hidden" => {
                out.push_str("      <attributes><key print-object=\"no\"><fifths>0</fifths></key></attributes>\n")
            }
            _ => {}
        },
        "numeral" => {
            out.push_str("      <direction placement=\"below\"><direction-type><words>");
            write_escaped_xml(out, &ev.value);
            out.push_str("</words></direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "caut" | "clef-mod" | "time-attr" | "time-rel" | "ossia" | "kicks"
        | "cadenza" | "textline" | "tempo-span" | "fb-ext" | "palm-mute" | "let-ring"
        | "custos" | "mensur" | "bar-fermata" | "slash-except-voice" | "brep-except-voice" => {
            out.push_str("      <direction><direction-type><other-direction print-object=\"no\">");
            write_escaped_xml(out, &ev.kind);
            out.push(':');
            write_escaped_xml(out, &ev.value);
            out.push_str("</other-direction></direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "fb" => {
            write_figured_bass_xml(out, &ev.value, staff_num);
        }
        "inst-change" => {
            out.push_str("      <direction placement=\"above\"><direction-type><other-direction print-object=\"no\">inst-change</other-direction></direction-type>");
            write_dir_tail_xml(out, offset_ticks, staff_num);
        }
        "clef" | "key" | "time" | "transpose" => {
            write_midbar_attr_xml(out, &ev.kind, &ev.value, staff_num);
        }
        _ => {}
    }
}

/// Deduplicate identical Layer-3 / direction events at the same `(tick, kind, normalized_value)`
/// Within a single `(measure, staff)` bucket, preserving first-seen order.
fn dedup_timed_events(timed: &mut Vec<(i64, &TimedEvent)>) {
    let mut seen: std::collections::HashSet<(i64, &'static str, String)> =
        std::collections::HashSet::new();
    timed.retain(|&(tick, te)| {
        let canon_kind: Option<&'static str> = match te.kind.as_str() {
            "tempo" | "tempo_v5" => Some("tempo"),
            "dir" => Some("dir"),
            "reh" => Some("reh"),
            "harm" | "harmony" | "harm_v5" => Some("harm"),
            "fret-grid" => Some("fret-grid"),
            "harp-pedal" => Some("harp-pedal"),
            "tempo-eq" => Some("tempo-eq"),
            "fb" => Some("fb"),
            "dynamic" => Some("dynamic"),
            _ => None,
        };
        if let Some(ck) = canon_kind {
            let norm = te.value.split_whitespace().collect::<Vec<_>>().join(" ");
            seen.insert((tick, ck, norm))
        } else {
            true
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenOttavaSize {
    Size8,
    Size15,
}

#[derive(Default)]
struct CrossStaffOttavaResolution {
    skip_s_attr_events: std::collections::BTreeSet<(usize, usize)>,
    skip_p_attr_events: std::collections::BTreeSet<(usize, usize, usize)>,
    injected_stops_pre: BTreeMap<(usize, usize), Vec<TimedEvent>>,
    injected_stops_post: BTreeMap<(usize, usize), Vec<TimedEvent>>,
}

/// Resolve cross-staff octave-shift (`ottava` / `ottava-15`) stops within one multi-staff
/// `<part>` group (`group_parts.len() >= 2`).
///
/// When a stop arrives on a staff that has NO open octave-shift spanner AND **exactly one**
/// sibling staff in the same multi-staff `<part>` currently has an open octave-shift spanner,
/// the orphan stop is retargeted to that sole open sibling staff so it closes cleanly instead
/// of leaking `ottava` across the remainder of the piece. Normal same-staff stops and
/// ambiguous multi-open-staff cases are left untouched.
fn resolve_group_cross_staff_ottava_stops(
    score: &Score,
    group_parts: &[Part],
    n_measures: usize,
    include_score_attrs_on_staff0: bool,
    losses: &mut LossTable,
) -> CrossStaffOttavaResolution {
    let mut res = CrossStaffOttavaResolution::default();
    let len = group_parts.len();
    if score.learned_first_v47 || len < 2 || n_measures == 0 {
        return res;
    }

    #[derive(Clone)]
    struct OttavaEvRef {
        si: usize,
        is_s_attr: bool,
        te_idx: usize,
        onset_beats: f64,
        is_start: bool,
        size: OpenOttavaSize,
    }

    let mut open: Vec<Option<OpenOttavaSize>> = vec![None; len];

    for m in 0..n_measures {
        let m1 = m as u32 + 1;
        let mut by_tick: BTreeMap<i64, Vec<OttavaEvRef>> = BTreeMap::new();

        if include_score_attrs_on_staff0 {
            if let Some(a) = measure_attr(score, m1) {
                for (te_idx, te) in a.timed_events.iter().enumerate() {
                    if matches!(te.kind.as_str(), "ottava" | "ottava-15") {
                        let tick =
                            ((te.onset_beats * score.divisions as f64).round() as i64).max(0);
                        let is_start = matches!(te.value.as_str(), "8va" | "8vb" | "15ma" | "15mb");
                        let size = if te.kind == "ottava-15"
                            || matches!(te.value.as_str(), "15ma" | "15mb")
                        {
                            OpenOttavaSize::Size15
                        } else {
                            OpenOttavaSize::Size8
                        };
                        by_tick.entry(tick).or_default().push(OttavaEvRef {
                            si: 0,
                            is_s_attr: true,
                            te_idx,
                            onset_beats: te.onset_beats,
                            is_start,
                            size,
                        });
                    }
                }
            }
        }

        for (si, sp) in group_parts.iter().enumerate() {
            if let Some(a) = part_measure_attr(sp, m1) {
                for (te_idx, te) in a.timed_events.iter().enumerate() {
                    if matches!(te.kind.as_str(), "ottava" | "ottava-15") {
                        let tick =
                            ((te.onset_beats * score.divisions as f64).round() as i64).max(0);
                        let is_start = matches!(te.value.as_str(), "8va" | "8vb" | "15ma" | "15mb");
                        let size = if te.kind == "ottava-15"
                            || matches!(te.value.as_str(), "15ma" | "15mb")
                        {
                            OpenOttavaSize::Size15
                        } else {
                            OpenOttavaSize::Size8
                        };
                        by_tick.entry(tick).or_default().push(OttavaEvRef {
                            si,
                            is_s_attr: false,
                            te_idx,
                            onset_beats: te.onset_beats,
                            is_start,
                            size,
                        });
                    }
                }
            }
        }

        for (_tick, evs) in by_tick {
            let mut handled = vec![false; evs.len()];

            // Phase 1a: Same-staff stops close an already-open spanner on the same staff.
            for (ei, ev) in evs.iter().enumerate() {
                if !ev.is_start && open[ev.si].is_some() {
                    open[ev.si] = None;
                    handled[ei] = true;
                }
            }

            // Phase 1b: Cross-staff stops closing a sibling already open BEFORE this tick
            // (so the retargeted stop precedes any new start at this same tick).
            for (ei, ev) in evs.iter().enumerate() {
                if handled[ei] || ev.is_start || open[ev.si].is_some() {
                    continue;
                }
                let mut sole_target: Option<usize> = None;
                let mut open_count = 0usize;
                for (other, st) in open.iter().enumerate() {
                    if other != ev.si && st.is_some() {
                        sole_target = Some(other);
                        open_count += 1;
                    }
                }
                if open_count == 1 {
                    let target_si = sole_target.unwrap();
                    let open_size = open[target_si].take().unwrap();
                    let stop_kind = match open_size {
                        OpenOttavaSize::Size8 => "ottava",
                        OpenOttavaSize::Size15 => "ottava-15",
                    };
                    if ev.is_s_attr {
                        res.skip_s_attr_events.insert((m, ev.te_idx));
                    } else {
                        res.skip_p_attr_events.insert((m, ev.si, ev.te_idx));
                    }
                    res.injected_stops_pre
                        .entry((m, target_si))
                        .or_default()
                        .push(TimedEvent {
                            onset_beats: ev.onset_beats,
                            kind: stop_kind.to_string(),
                            value: "stop".to_string(),
                        });
                    losses.push(
                        "info",
                        "cross-staff-ottava-stop-retargeted",
                        format!(
                            "measure {}: retargeted orphan {} stop from staff {} to open sibling staff {}",
                            m + 1,
                            stop_kind,
                            ev.si + 1,
                            target_si + 1
                        ),
                        Some(group_parts[target_si].name.clone()),
                        None,
                    );
                    handled[ei] = true;
                }
            }

            // Phase 2: Process starts at this tick.
            for (ei, ev) in evs.iter().enumerate() {
                if ev.is_start {
                    open[ev.si] = Some(ev.size);
                    handled[ei] = true;
                }
            }

            // Phase 3: Remaining stops at this tick (same-staff zero-span stop, or cross-staff
            // stop closing a sole sibling that opened at this same tick).
            for (ei, ev) in evs.iter().enumerate() {
                if handled[ei] || ev.is_start {
                    continue;
                }
                if open[ev.si].is_some() {
                    open[ev.si] = None;
                    continue;
                }
                let mut sole_target: Option<usize> = None;
                let mut open_count = 0usize;
                for (other, st) in open.iter().enumerate() {
                    if other != ev.si && st.is_some() {
                        sole_target = Some(other);
                        open_count += 1;
                    }
                }
                if open_count == 1 {
                    let target_si = sole_target.unwrap();
                    let open_size = open[target_si].take().unwrap();
                    let stop_kind = match open_size {
                        OpenOttavaSize::Size8 => "ottava",
                        OpenOttavaSize::Size15 => "ottava-15",
                    };
                    if ev.is_s_attr {
                        res.skip_s_attr_events.insert((m, ev.te_idx));
                    } else {
                        res.skip_p_attr_events.insert((m, ev.si, ev.te_idx));
                    }
                    res.injected_stops_post
                        .entry((m, target_si))
                        .or_default()
                        .push(TimedEvent {
                            onset_beats: ev.onset_beats,
                            kind: stop_kind.to_string(),
                            value: "stop".to_string(),
                        });
                    losses.push(
                        "info",
                        "cross-staff-ottava-stop-retargeted",
                        format!(
                            "measure {}: retargeted orphan {} stop from staff {} to open sibling staff {}",
                            m + 1,
                            stop_kind,
                            ev.si + 1,
                            target_si + 1
                        ),
                        Some(group_parts[target_si].name.clone()),
                        None,
                    );
                }
            }
        }
    }

    res
}

/// Collect cursor-anchored `TimedEvent`s for one staff `si` in measure `m`, applying
/// any cross-staff octave-shift overrides and deduplication.
fn collect_staff_timed_events<'a>(
    divisions: u32,
    m: usize,
    si: usize,
    s_attrs: Option<&'a MeasureAttr>,
    p_attrs: Option<&'a MeasureAttr>,
    ottava_res: Option<&'a CrossStaffOttavaResolution>,
) -> (Vec<(i64, &'a TimedEvent)>, bool, bool, bool, bool) {
    let mut timed: Vec<(i64, &'a TimedEvent)> = Vec::new();
    let mut s_has_timed_dyn = false;
    let mut s_has_timed_hp = false;
    let mut p_has_timed_dyn = false;
    let mut p_has_timed_hp = false;

    if let Some(res) = ottava_res {
        if let Some(pre) = res.injected_stops_pre.get(&(m, si)) {
            for te in pre {
                let tick = (te.onset_beats * divisions as f64).round() as i64;
                timed.push((tick.max(0), te));
            }
        }
    }
    if si == 0 {
        if let Some(a) = s_attrs {
            for (te_idx, te) in a.timed_events.iter().enumerate() {
                if te.kind == "dynamic" {
                    s_has_timed_dyn = true;
                } else if matches!(te.kind.as_str(), "hairpin" | "hairpin-num") {
                    s_has_timed_hp = true;
                }
                if ottava_res.is_some_and(|r| r.skip_s_attr_events.contains(&(m, te_idx))) {
                    continue;
                }
                let tick = (te.onset_beats * divisions as f64).round() as i64;
                timed.push((tick.max(0), te));
            }
        }
    }
    if let Some(a) = p_attrs {
        for (te_idx, te) in a.timed_events.iter().enumerate() {
            if te.kind == "dynamic" {
                p_has_timed_dyn = true;
            } else if matches!(te.kind.as_str(), "hairpin" | "hairpin-num") {
                p_has_timed_hp = true;
            }
            if ottava_res.is_some_and(|r| r.skip_p_attr_events.contains(&(m, si, te_idx))) {
                continue;
            }
            let tick = (te.onset_beats * divisions as f64).round() as i64;
            timed.push((tick.max(0), te));
        }
    }
    if let Some(res) = ottava_res {
        if let Some(post) = res.injected_stops_post.get(&(m, si)) {
            for te in post {
                let tick = (te.onset_beats * divisions as f64).round() as i64;
                timed.push((tick.max(0), te));
            }
        }
    }
    timed.sort_by_key(|(tick, _)| *tick);
    dedup_timed_events(&mut timed);
    (
        timed,
        s_has_timed_dyn,
        s_has_timed_hp,
        p_has_timed_dyn,
        p_has_timed_hp,
    )
}

/// Emit a voice's segments while interleaving cursor-anchored `timed_events` at their
/// exact tick positions (using `<offset>` when an event falls strictly inside a note).
#[allow(clippy::too_many_arguments)]
fn push_voice_with_timed_events(
    out: &mut String,
    segs: &[Segment],
    m0: i64,
    divisions: u32,
    losses: &mut LossTable,
    part_name: &str,
    staff_num: Option<u32>,
    timed: &[(i64, &TimedEvent)],
    active_clef_sign: &mut char,
    acc_state: &mut MeasureAccState,
    learned_first_v47: bool,
    open_unnum_slurs: &mut BTreeMap<(u32, u32), Vec<u8>>,
    used_num_slurs: &[u8],
) {
    let mut ti = 0usize;
    let mut cur_off = 0i64;
    let mut tremolo_2n_open = false;
    let tuplet_edges = compute_tuplet_edges(segs, divisions);
    for (si, s) in segs.iter().enumerate() {
        let seg_off = s.note.start_ticks.max(m0) - m0;
        if !s.chord {
            // Flush events at or before this note's onset right at `cur_off`.
            while ti < timed.len() && timed[ti].0 <= seg_off {
                if !(!learned_first_v47
                    && is_percussion_clef(*active_clef_sign)
                    && matches!(timed[ti].1.kind.as_str(), "harm" | "harmony" | "harm_v5"))
                {
                    let delta = timed[ti].0 - cur_off;
                    let off = if delta > 0 { Some(delta) } else { None };
                    write_timed_event_xml(out, timed[ti].1, staff_num, off);
                }
                if timed[ti].1.kind == "clef" {
                    if let Some(sign) = timed[ti]
                        .1
                        .value
                        .split('-')
                        .next()
                        .and_then(|s| s.chars().next())
                    {
                        *active_clef_sign = sign;
                    }
                } else if timed[ti].1.kind == "key" {
                    if let Ok(k) = timed[ti].1.value.parse::<i32>() {
                        acc_state.set_key(k);
                    }
                }
                ti += 1;
            }
            // Also flush direction events falling strictly inside this note's span
            // using `<offset>` relative to `cur_off`, so onset stays exact even if
            // voice 1 holds a longer note than the voice carrying the dynamic.
            let seg_end = seg_off + if s.note.grace { 0 } else { s.dur_ticks };
            while ti < timed.len()
                && timed[ti].0 < seg_end
                && matches!(
                    timed[ti].1.kind.as_str(),
                    "dynamic"
                        | "hairpin"
                        | "hairpin-num"
                        | "ottava"
                        | "ottava-15"
                        | "pedal"
                        | "harm"
                        | "harmony"
                        | "harm_v5"
                        | "fret-grid"
                        | "harp-pedal"
                        | "tempo"
                        | "tempo_v5"
                        | "tempo-eq"
                        | "tempo-feel"
                        | "pvoice"
                        | "bracket"
                        | "dir"
                        | "reh"
                        | "numeral"
                        | "fb"
                )
            {
                if !(!learned_first_v47
                    && is_percussion_clef(*active_clef_sign)
                    && matches!(timed[ti].1.kind.as_str(), "harm" | "harmony" | "harm_v5"))
                {
                    let delta = timed[ti].0 - cur_off;
                    let off = if delta > 0 { Some(delta) } else { None };
                    write_timed_event_xml(out, timed[ti].1, staff_num, off);
                }
                ti += 1;
            }
        }
        if s.forward {
            push_forward_xml(out, s.dur_ticks, s.note.voice, staff_num);
        } else {
            push_note_xml(
                out,
                s,
                divisions,
                losses,
                part_name,
                None,
                staff_num,
                &mut tremolo_2n_open,
                tuplet_edges[si],
                is_percussion_clef(*active_clef_sign),
                acc_state,
                open_unnum_slurs,
                used_num_slurs,
            );
        }
        if !s.chord && !s.note.grace {
            cur_off = cur_off.max(seg_off + s.dur_ticks);
        }
    }
    while ti < timed.len() {
        if !(!learned_first_v47
            && is_percussion_clef(*active_clef_sign)
            && matches!(timed[ti].1.kind.as_str(), "harm" | "harmony" | "harm_v5"))
        {
            write_timed_event_xml(out, timed[ti].1, staff_num, None);
        }
        if timed[ti].1.kind == "clef" {
            if let Some(sign) = timed[ti]
                .1
                .value
                .split('-')
                .next()
                .and_then(|s| s.chars().next())
            {
                *active_clef_sign = sign;
            }
        } else if timed[ti].1.kind == "key" {
            if let Ok(k) = timed[ti].1.value.parse::<i32>() {
                acc_state.set_key(k);
            }
        }
        ti += 1;
    }
}

/// Write a left `<barline>` carrying an optional forward repeat and/or volta ending
/// in MusicXML 3.1 DTD order (`<bar-style>`, `<ending>`, `<repeat>`).
fn write_left_barline_xml(out: &mut String, barline_left: Option<&str>, volta: Option<&str>) {
    if barline_left.is_none() && volta.is_none() {
        return;
    }
    out.push_str("      <barline location=\"left\">");
    if barline_left == Some("repeat-left") {
        out.push_str("<bar-style>heavy-light</bar-style>");
    }
    if let Some(v) = volta {
        out.push_str("<ending number=\"");
        write_escaped_xml(out, v);
        out.push_str("\" type=\"start\"/>");
    }
    if barline_left == Some("repeat-left") {
        out.push_str("<repeat direction=\"forward\"/>");
    }
    out.push_str("</barline>\n");
}

fn repeat_count_for_measure(score: &Score, parts: &[&Part], m1: u32) -> Option<u32> {
    let from_attr = |a: &MeasureAttr| -> Option<u32> {
        a.timed_events.iter().rev().find_map(|te| {
            if te.kind == "rep-count" {
                te.value.trim().parse::<u32>().ok().filter(|&n| n > 0)
            } else {
                None
            }
        })
    };
    parts
        .iter()
        .find_map(|p| part_measure_attr(p, m1).and_then(from_attr))
        .or_else(|| measure_attr(score, m1).and_then(from_attr))
}

/// Write a right `<barline>` carrying an optional bar style, closing volta `<ending>`,
/// and/or backward `<repeat>` in MusicXML 3.1 DTD order (`<bar-style>`, `<ending>`, `<repeat>`).
fn write_right_barline_xml(
    out: &mut String,
    style: Option<&str>,
    closing_volta: Option<(&str, &str)>,
    repeat_times: Option<u32>,
) {
    let has_known_style = matches!(
        style,
        Some(
            "repeat-left"
                | "repeat-right"
                | "repeat-both"
                | "light-heavy"
                | "double"
                | "dashed"
                | "dotted"
                | "none"
                | "tick"
                | "short"
                | "heavy"
                | "heavy-light"
                | "heavy-heavy"
        )
    );
    if !has_known_style && closing_volta.is_none() {
        return;
    }
    out.push_str("      <barline location=\"right\">");
    match style {
        Some("repeat-left" | "heavy-light") => out.push_str("<bar-style>heavy-light</bar-style>"),
        Some("repeat-right" | "light-heavy") => out.push_str("<bar-style>light-heavy</bar-style>"),
        Some("repeat-both" | "heavy-heavy") => out.push_str("<bar-style>heavy-heavy</bar-style>"),
        Some("double") => out.push_str("<bar-style>light-light</bar-style>"),
        Some("dashed") => out.push_str("<bar-style>dashed</bar-style>"),
        Some("dotted") => out.push_str("<bar-style>dotted</bar-style>"),
        Some("none") => out.push_str("<bar-style>none</bar-style>"),
        Some("tick") => out.push_str("<bar-style>tick</bar-style>"),
        Some("short") => out.push_str("<bar-style>short</bar-style>"),
        Some("heavy") => out.push_str("<bar-style>heavy</bar-style>"),
        _ => {}
    }
    if let Some((num, etype)) = closing_volta {
        let safe_type = match etype {
            "stop" | "discontinue" | "start" => etype,
            _ => "stop",
        };
        out.push_str("<ending number=\"");
        write_escaped_xml(out, num);
        let _ = write!(out, "\" type=\"{safe_type}\"/>");
    }
    match style {
        Some("repeat-left") => out.push_str("<repeat direction=\"forward\"/>"),
        Some("repeat-right") => {
            if let Some(times) = repeat_times {
                let _ = write!(out, "<repeat direction=\"backward\" times=\"{times}\"/>");
            } else {
                out.push_str("<repeat direction=\"backward\"/>");
            }
        }
        Some("repeat-both") => {
            if let Some(times) = repeat_times {
                let _ = write!(
                    out,
                    "<repeat direction=\"backward\" times=\"{times}\"/><repeat direction=\"forward\"/>"
                );
            } else {
                out.push_str("<repeat direction=\"backward\"/><repeat direction=\"forward\"/>");
            }
        }
        _ => {}
    }
    out.push_str("</barline>\n");
}

/// MusicXML schema version to emit.
///
/// [`MusicXmlVersion::V31`] is the default for maximum interoperability across
/// engraving tools; [`MusicXmlVersion::V40`] is opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MusicXmlVersion {
    #[default]
    V31,
    V40,
}

/// Render the score as MusicXML 3.1 partwise (delegates to
/// [`to_musicxml_version`] with [`MusicXmlVersion::V31`]).
///
/// The output starts with the XML declaration and
/// `<score-partwise version="3.1">`. One `<part>` per input part, one
/// `<measure>` per bar, first voice written straight, further voices after
/// `<backup>`, each voice rest-filled to the full bar. Measure-scoped
/// overrides ([`MeasureAttr`]: mid-stream clef/key/time changes,
/// dynamics, hairpins, barlines) render as `<attributes>`,
/// `<direction>` and `<barline>` elements at their measure.
pub fn to_musicxml(score: &Score, losses: &mut LossTable) -> String {
    to_musicxml_version(score, MusicXmlVersion::V31, losses)
}

struct DocMeta<'a> {
    title: &'a str,
    subtitle: Option<&'a str>,
    composer: Option<&'a str>,
    lyricist: Option<&'a str>,
    arranger: Option<&'a str>,
    copyright: Option<&'a str>,
    page_number: Option<&'a str>,
}

impl<'a> DocMeta<'a> {
    fn from_fields(
        title: &'a str,
        subtitle: &'a Option<String>,
        composer: &'a Option<String>,
        lyricist: &'a Option<String>,
        arranger: &'a Option<String>,
        copyright: &'a Option<String>,
        page_number: &'a Option<String>,
    ) -> Self {
        Self {
            title,
            subtitle: non_empty_meta(subtitle),
            composer: non_empty_meta(composer),
            lyricist: non_empty_meta(lyricist),
            arranger: non_empty_meta(arranger),
            copyright: non_empty_meta(copyright),
            page_number: non_empty_meta(page_number),
        }
    }
}

fn write_musicxml_doc_metadata(out: &mut String, meta: &DocMeta<'_>) {
    out.push_str("  <work><work-title>");
    write_escaped_xml(out, meta.title);
    out.push_str("</work-title></work>\n");
    let has_explicit_title = !meta.title.trim().is_empty() && meta.title != "Untitled";
    if has_explicit_title {
        out.push_str("  <movement-title>");
        write_escaped_xml(out, meta.title);
        out.push_str("</movement-title>\n");
    }
    if meta.composer.is_some()
        || meta.lyricist.is_some()
        || meta.arranger.is_some()
        || meta.copyright.is_some()
    {
        out.push_str("  <identification>\n");
        if let Some(c) = meta.composer {
            out.push_str("    <creator type=\"composer\">");
            write_escaped_xml(out, c);
            out.push_str("</creator>\n");
        }
        if let Some(l) = meta.lyricist {
            out.push_str("    <creator type=\"lyricist\">");
            write_escaped_xml(out, l);
            out.push_str("</creator>\n");
        }
        if let Some(a) = meta.arranger {
            out.push_str("    <creator type=\"arranger\">");
            write_escaped_xml(out, a);
            out.push_str("</creator>\n");
        }
        if let Some(r) = meta.copyright {
            out.push_str("    <rights>");
            write_escaped_xml(out, r);
            out.push_str("</rights>\n");
        }
        out.push_str("  </identification>\n");
    }
    if has_explicit_title {
        write_musicxml_credit(out, 1, "title", meta.title);
    }
    if let Some(sub) = meta.subtitle {
        write_musicxml_credit(out, 1, "subtitle", sub);
    }
    if let Some(c) = meta.composer {
        write_musicxml_credit(out, 1, "composer", c);
    }
    if let Some(l) = meta.lyricist {
        write_musicxml_credit(out, 1, "lyricist", l);
    }
    if let Some(a) = meta.arranger {
        write_musicxml_credit(out, 1, "arranger", a);
    }
    if let Some(r) = meta.copyright {
        write_musicxml_credit(out, 1, "rights", r);
    }
    if let Some(pn) = meta.page_number {
        write_musicxml_credit(out, 1, "page number", pn);
    }
}

fn write_mscx_style_block(
    out: &mut String,
    copyright: Option<&str>,
    page_number: Option<&str>,
    hide_empty_staves: bool,
) {
    if copyright.is_some() || page_number.is_some() || hide_empty_staves {
        out.push_str("    <Style>\n");
        if hide_empty_staves {
            out.push_str("      <hideEmptyStaves>1</hideEmptyStaves>\n");
        }
        if copyright.is_some() {
            out.push_str("      <showFooter>1</showFooter>\n");
            out.push_str("      <oddFooterC>$C</oddFooterC>\n");
            out.push_str("      <evenFooterC>$C</evenFooterC>\n");
        }
        if let Some(pn) = page_number {
            out.push_str("      <showHeader>1</showHeader>\n");
            if let Some(n) = pn.trim().parse::<u32>().ok().filter(|&n| n >= 1) {
                let _ = writeln!(out, "      <pageNumberOffset>{}</pageNumberOffset>", n - 1);
                out.push_str("      <oddHeaderR>$p</oddHeaderR>\n");
                out.push_str("      <evenHeaderL>$p</evenHeaderL>\n");
            } else {
                out.push_str("      <oddHeaderR>");
                write_escaped_xml(out, pn);
                out.push_str("</oddHeaderR>\n");
                out.push_str("      <evenHeaderL>");
                write_escaped_xml(out, pn);
                out.push_str("</evenHeaderL>\n");
            }
        }
        out.push_str("      </Style>\n");
    }
}

fn write_mscx_meta_tags(out: &mut String, meta: &DocMeta<'_>) {
    write_mscx_meta_tag(out, "workTitle", meta.title);
    if let Some(sub) = meta.subtitle {
        write_mscx_meta_tag(out, "subtitle", sub);
    }
    if let Some(c) = meta.composer {
        write_mscx_meta_tag(out, "composer", c);
    }
    if let Some(l) = meta.lyricist {
        write_mscx_meta_tag(out, "lyricist", l);
    }
    if let Some(a) = meta.arranger {
        write_mscx_meta_tag(out, "arranger", a);
    }
    if let Some(r) = meta.copyright {
        write_mscx_meta_tag(out, "copyright", r);
    }
    if let Some(pn) = meta.page_number {
        write_mscx_meta_tag(out, "pageNumber", pn);
    }
}

/// Render a clean empty 0-measure MusicXML 3.1 `<score-partwise>` document
/// (used when a page has 0 pitched notes and abstains, e.g. blank-staff or
/// text-only negative controls).
pub fn to_empty_musicxml(title: &str) -> String {
    to_empty_musicxml_with_meta(title, &ScoreInput::default())
}

/// Render a clean empty 0-measure MusicXML 3.1 `<score-partwise>` document
/// preserving all bibliographic metadata fields from `meta`.
pub fn to_empty_musicxml_with_meta(title: &str, meta: &ScoreInput) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 3.1 Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">\n");
    out.push_str("<score-partwise version=\"3.1\">\n");
    let doc_meta = DocMeta::from_fields(
        title,
        &meta.subtitle,
        &meta.composer,
        &meta.lyricist,
        &meta.arranger,
        &meta.copyright,
        &meta.page_number,
    );
    write_musicxml_doc_metadata(&mut out, &doc_meta);
    out.push_str("  <part-list>\n");
    out.push_str("    <score-part id=\"P1\"><part-name>Part 1</part-name></score-part>\n");
    out.push_str("  </part-list>\n");
    out.push_str("  <part id=\"P1\">\n");
    out.push_str("  </part>\n");
    out.push_str("</score-partwise>\n");
    out
}

/// Render a clean empty 0-measure MuseScore 4 `.mscx` document for abstained
/// zero-note pages.
pub fn to_empty_mscx(title: &str) -> String {
    to_empty_mscx_with_meta(title, &ScoreInput::default())
}

/// Render a clean empty 0-measure MuseScore 4 `.mscx` document preserving all
/// bibliographic metadata fields from `meta`.
pub fn to_empty_mscx_with_meta(title: &str, meta: &ScoreInput) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<museScore version=\"4.20\">\n");
    out.push_str("  <programVersion>4.2.0</programVersion>\n");
    out.push_str("  <Score>\n");
    let _ = writeln!(out, "    <Division>{SCORE_DIVISIONS}</Division>");
    let doc_meta = DocMeta::from_fields(
        title,
        &meta.subtitle,
        &meta.composer,
        &meta.lyricist,
        &meta.arranger,
        &meta.copyright,
        &meta.page_number,
    );
    write_mscx_style_block(&mut out, doc_meta.copyright, doc_meta.page_number, false);
    write_mscx_meta_tags(&mut out, &doc_meta);
    out.push_str("    <Part id=\"1\">\n");
    out.push_str("      <Staff>\n");
    out.push_str("        <StaffType group=\"pitched\">\n");
    out.push_str("          <name>stdNormal</name>\n");
    out.push_str("          </StaffType>\n");
    out.push_str("        </Staff>\n");
    out.push_str("      <trackName>Part 1</trackName>\n");
    out.push_str("      <Instrument>\n");
    out.push_str("        <longName>Part 1</longName>\n");
    out.push_str("        <trackName>Part 1</trackName>\n");
    out.push_str("        </Instrument>\n");
    out.push_str("      </Part>\n");
    out.push_str("    <Staff id=\"1\">\n");
    out.push_str("      </Staff>\n");
    out.push_str("    </Score>\n");
    out.push_str("  </museScore>\n");
    out
}

/// Resolve `(xml_diatonic, xml_chromatic, xml_octave_change, total_diatonic, total_chromatic)`
/// from a `(transpose, transpose_octave)` pair, handling both split `(dia, chr) + oct` and
/// combined total `(total_dia, total_chr)` forms (e.g. `bekern-full` `<transpose> -8 -14`).
pub(crate) fn resolve_transpose_components(
    transpose: Option<(i32, i32)>,
    transpose_octave: Option<i32>,
) -> Option<(i32, i32, Option<i32>, i32, i32)> {
    match (transpose, transpose_octave) {
        (Some((dia, chr)), Some(oct)) => {
            let total_dia = dia + 7 * oct;
            let total_chr = chr + 12 * oct;
            if total_dia == 0 && total_chr == 0 {
                return None;
            }
            Some((dia, chr, (oct != 0).then_some(oct), total_dia, total_chr))
        }
        (Some((dia, chr)), None) => {
            if dia == 0 && chr == 0 {
                return None;
            }
            if chr.abs() >= 12 {
                let oct = chr / 12;
                let rem_chr = chr - 12 * oct;
                let rem_dia = dia - 7 * oct;
                Some((rem_dia, rem_chr, Some(oct), dia, chr))
            } else {
                Some((dia, chr, None, dia, chr))
            }
        }
        (None, Some(oct)) if oct != 0 => Some((0, 0, Some(oct), 7 * oct, 12 * oct)),
        _ => None,
    }
}

fn effective_part_transpose(pf: &FullPartExt) -> Option<(i32, i32, Option<i32>, i32, i32)> {
    resolve_transpose_components(pf.transpose, pf.transpose_octave)
}

fn write_transpose_xml(
    out: &mut String,
    dia: i32,
    chr: i32,
    oct: Option<i32>,
    staff_num: Option<u32>,
) {
    if let Some(st) = staff_num {
        let _ = write!(
            out,
            "        <transpose number=\"{st}\"><diatonic>{dia}</diatonic><chromatic>{chr}</chromatic>"
        );
    } else {
        let _ = write!(
            out,
            "        <transpose><diatonic>{dia}</diatonic><chromatic>{chr}</chromatic>"
        );
    }
    if let Some(o) = oct.filter(|&o| o != 0) {
        let _ = write!(out, "<octave-change>{o}</octave-change>");
    }
    out.push_str("</transpose>\n");
}

struct GmDrumSpec {
    pitch: u8,
    name: &'static str,
    head: &'static str,
    line: i32,
    voice: u8,
    stem: u8,
}

const STANDARD_GM_DRUMSET: &[GmDrumSpec] = &[
    GmDrumSpec {
        pitch: 36,
        name: "Bass Drum 1",
        head: "normal",
        line: 7,
        voice: 1,
        stem: 2,
    },
    GmDrumSpec {
        pitch: 37,
        name: "Side Stick",
        head: "cross",
        line: 3,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 38,
        name: "Acoustic Snare",
        head: "normal",
        line: 3,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 42,
        name: "Closed Hi-Hat",
        head: "cross",
        line: -1,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 44,
        name: "Pedal Hi-Hat",
        head: "cross",
        line: 9,
        voice: 1,
        stem: 2,
    },
    GmDrumSpec {
        pitch: 45,
        name: "Low Tom",
        head: "normal",
        line: 5,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 46,
        name: "Open Hi-Hat",
        head: "cross",
        line: -1,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 47,
        name: "Low-Mid Tom",
        head: "normal",
        line: 2,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 48,
        name: "Hi-Mid Tom",
        head: "normal",
        line: 1,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 49,
        name: "Crash Cymbal 1",
        head: "cross",
        line: -2,
        voice: 0,
        stem: 1,
    },
    GmDrumSpec {
        pitch: 51,
        name: "Ride Cymbal 1",
        head: "cross",
        line: 0,
        voice: 0,
        stem: 1,
    },
];

fn is_perc5line_part(score: &Score, part: &Part) -> bool {
    let init_clef = part
        .clef_sign
        .or_else(|| part_measure_attr(part, 1).and_then(|a| a.clef_sign))
        .or_else(|| measure_attr(score, 1).and_then(|a| a.clef_sign));
    let staff_tuning = part.full.as_deref().and_then(|f| f.staff_tuning.as_deref());
    let is_tab = init_clef == Some('T') || staff_tuning.is_some();
    let is_perc = !is_tab && init_clef.is_some_and(is_percussion_clef);
    let staff_lines = part.full.as_deref().and_then(|f| f.staff_lines);
    is_perc && !matches!(staff_lines, Some(1 | 3))
}

fn score_has_hidden_staff(score: &Score) -> bool {
    score
        .measure_attrs
        .iter()
        .chain(score.parts.iter().flat_map(|p| p.measure_attrs.iter()))
        .any(|a| a.full.as_deref().is_some_and(|f| f.staff_hidden))
}

fn write_score_part_xml(
    out: &mut String,
    part_id: &str,
    name: &str,
    full: Option<&FullPartExt>,
    is_perc5line: bool,
) {
    let _ = write!(out, "    <score-part id=\"{part_id}\"><part-name>");
    write_escaped_xml(out, name);
    out.push_str("</part-name>");
    if let Some(pf) = full {
        if let Some(short) = pf.short_name.as_deref().filter(|s| !s.is_empty()) {
            out.push_str("<part-abbreviation>");
            write_escaped_xml(out, short);
            out.push_str("</part-abbreviation>");
        }
    }
    if is_perc5line {
        for d in STANDARD_GM_DRUMSET {
            let _ = write!(
                out,
                "<score-instrument id=\"{part_id}-I{}\"><instrument-name>{}</instrument-name></score-instrument>",
                d.pitch, d.name
            );
        }
        for d in STANDARD_GM_DRUMSET {
            let unpitched_1based = u16::from(d.pitch) + 1;
            let _ = write!(
                out,
                "<midi-instrument id=\"{part_id}-I{}\"><midi-channel>10</midi-channel><midi-program>1</midi-program><midi-unpitched>{}</midi-unpitched></midi-instrument>",
                d.pitch, unpitched_1based
            );
        }
    } else if let Some(pf) = full {
        if pf.instrument_sound.is_some() || pf.midi_program.is_some() {
            let inst_id = format!("{part_id}-I1");
            let _ = write!(out, "<score-instrument id=\"{inst_id}\"><instrument-name>");
            write_escaped_xml(out, name);
            out.push_str("</instrument-name>");
            if let Some(sound) = pf.instrument_sound.as_deref().filter(|s| !s.is_empty()) {
                out.push_str("<instrument-sound>");
                write_escaped_xml(out, sound);
                out.push_str("</instrument-sound>");
            }
            out.push_str("</score-instrument>");
            if let Some(prog) = pf.midi_program {
                let p = prog.clamp(1, 128);
                let _ = write!(
                    out,
                    "<midi-instrument id=\"{inst_id}\"><midi-program>{p}</midi-program></midi-instrument>"
                );
            }
        }
    }
    out.push_str("</score-part>\n");
}

fn non_empty_meta(opt: &Option<String>) -> Option<&str> {
    opt.as_deref().filter(|s| !s.trim().is_empty())
}

fn write_musicxml_credit(out: &mut String, page: u32, credit_type: &str, text: &str) {
    let _ = writeln!(out, "  <credit page=\"{page}\">");
    let _ = writeln!(out, "    <credit-type>{credit_type}</credit-type>");
    out.push_str("    <credit-words>");
    write_escaped_xml(out, text);
    out.push_str("</credit-words>\n");
    out.push_str("  </credit>\n");
}

fn write_measure_open_xml(
    out: &mut String,
    m: usize,
    is_pickup: bool,
    display_num: &mut usize,
    implicit_seq: &mut usize,
) {
    if is_pickup {
        if m == 0 {
            out.push_str("    <measure number=\"0\" implicit=\"yes\">\n");
            *implicit_seq = 0;
        } else {
            let seq = *implicit_seq;
            *implicit_seq += 1;
            if seq < 26 {
                let suffix = (b'a' + seq as u8) as char;
                let _ = writeln!(
                    out,
                    "    <measure number=\"{}{}\" implicit=\"yes\">",
                    *display_num, suffix
                );
            } else {
                let _ = writeln!(
                    out,
                    "    <measure number=\"{}X{}\" implicit=\"yes\">",
                    *display_num,
                    seq - 25
                );
            }
        }
    } else {
        *display_num += 1;
        *implicit_seq = 0;
        let _ = writeln!(out, "    <measure number=\"{}\">", *display_num);
    }
}

/// Render the score as MusicXML partwise at the requested [`MusicXmlVersion`]
/// (`3.1` or `4.0`).
pub fn to_musicxml_version(
    score: &Score,
    version: MusicXmlVersion,
    losses: &mut LossTable,
) -> String {
    let ver_str = match version {
        MusicXmlVersion::V31 => "3.1",
        MusicXmlVersion::V40 => "4.0",
    };
    let note_count: usize = score
        .parts
        .iter()
        .map(|p| p.groups.iter().map(|g| g.members.len()).sum::<usize>())
        .sum();
    let mut out = String::with_capacity(note_count * 220 + 1024);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    let _ = writeln!(
        out,
        "<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML {ver_str} Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">"
    );
    let _ = writeln!(out, "<score-partwise version=\"{ver_str}\">");
    let doc_meta = DocMeta::from_fields(
        &score.title,
        &score.subtitle,
        &score.composer,
        &score.lyricist,
        &score.arranger,
        &score.copyright,
        &score.page_number,
    );
    write_musicxml_doc_metadata(&mut out, &doc_meta);

    let part_groups = group_musicxml_parts(&score.parts);

    out.push_str("  <part-list>\n");
    let mut group_num = 0u32;
    let mut group_open = false;
    for (g_idx, &(start, len)) in part_groups.iter().enumerate() {
        let lead_part = &score.parts[start];
        if let Some(sym) = lead_part
            .full
            .as_deref()
            .and_then(|f| f.group_symbol.as_deref())
        {
            if group_open {
                let _ = writeln!(
                    out,
                    "    <part-group type=\"stop\" number=\"{group_num}\"/>"
                );
            }
            group_num += 1;
            group_open = true;
            let _ = write!(
                out,
                "    <part-group type=\"start\" number=\"{group_num}\"><group-symbol>"
            );
            write_escaped_xml(&mut out, sym);
            out.push_str("</group-symbol></part-group>\n");
        }
        let pname = if len == 2 && lead_part.name.starts_with("Staff ") {
            "Piano"
        } else if len == 3 && lead_part.name.starts_with("Staff ") {
            "Organ"
        } else {
            lead_part.name.as_str()
        };
        let pid = format!("P{}", g_idx + 1);
        let is_perc5line = score.parts[start..start + len]
            .iter()
            .any(|p| is_perc5line_part(score, p));
        write_score_part_xml(
            &mut out,
            &pid,
            pname,
            lead_part.full.as_deref(),
            is_perc5line,
        );
        let has_group_stop = score.parts[start..start + len]
            .iter()
            .any(|p| p.full.as_deref().is_some_and(|f| f.group_stop));
        if has_group_stop && group_open {
            let _ = writeln!(
                out,
                "    <part-group type=\"stop\" number=\"{group_num}\"/>"
            );
            group_open = false;
        }
    }
    if group_open {
        let _ = writeln!(
            out,
            "    <part-group type=\"stop\" number=\"{group_num}\"/>"
        );
    }
    out.push_str("  </part-list>\n");

    let windows = score.measure_windows();
    for (g_idx, &(start, len)) in part_groups.iter().enumerate() {
        let p_id = g_idx + 1;
        if len == 1 {
            let part = &score.parts[start];
            let _ = writeln!(out, "  <part id=\"P{p_id}\">");
            let layout = layout_part(score, part, &windows, losses);
            let mut measure_repeat_open = false;
            let mut open_volta: Option<String> = None;
            let mut active_clef_sign = part.clef_sign.unwrap_or('G');
            let mut active_key = part.key_fifths.unwrap_or(score.key_fifths);
            let mut active_beats = score.beats;
            let mut active_beat_type = score.beat_type;
            let mut acc_state = MeasureAccState::new(active_key);
            let mut open_unnum_slurs: BTreeMap<(u32, u32), Vec<u8>> = BTreeMap::new();
            let used_num_slurs = collect_used_num_slurs(&score.parts[start..start + 1]);
            let mut display_num = 0usize;
            let mut implicit_seq = 0usize;
            for (m, voices) in layout.iter().enumerate() {
                let mlen = windows
                    .get(m)
                    .map(|&(a, b)| b - a)
                    .unwrap_or_else(|| score.measure_ticks());
                let m1 = m as u32 + 1;
                let s_attrs = measure_attr(score, m1);
                let p_attrs = part_measure_attr(part, m1);
                if let Some(t) = p_attrs
                    .and_then(|a| a.time)
                    .or_else(|| s_attrs.and_then(|a| a.time))
                {
                    active_beats = t.beats;
                    active_beat_type = t.beat_type;
                }
                let nominal_ticks = ((active_beats as i128 * score.divisions as i128 * 4
                    / active_beat_type.max(1) as i128)
                    .max(1)
                    .min(i64::MAX as i128)) as i64;
                if let Some(k) = p_attrs
                    .and_then(|a| a.key_fifths)
                    .or_else(|| s_attrs.and_then(|a| a.key_fifths))
                {
                    active_key = k;
                }
                acc_state.reset_for_measure(active_key);
                let m_full = p_attrs
                    .and_then(|a| a.full.as_deref())
                    .or_else(|| s_attrs.and_then(|a| a.full.as_deref()));
                let is_pickup = m_full.is_some_and(|f| f.pickup);
                write_measure_open_xml(&mut out, m, is_pickup, &mut display_num, &mut implicit_seq);
                if m > 0 {
                    let is_new_page =
                        s_attrs.is_some_and(|a| a.new_page) || p_attrs.is_some_and(|a| a.new_page);
                    let is_new_sys = s_attrs.is_some_and(|a| a.new_system)
                        || p_attrs.is_some_and(|a| a.new_system);
                    if is_new_page {
                        out.push_str("      <print new-page=\"yes\"/>\n");
                    } else if is_new_sys {
                        out.push_str("      <print new-system=\"yes\"/>\n");
                    }
                }
                if m == 0 {
                    let (clef_s, clef_l, clef_oct) = if let Some(s) = part.clef_sign {
                        (s, part.clef_line.unwrap_or(2), part.clef_octave_change)
                    } else {
                        match p_attrs.or(s_attrs) {
                            Some(a) => (
                                a.clef_sign.unwrap_or('G'),
                                a.clef_line.unwrap_or(2),
                                a.clef_octave_change,
                            ),
                            None => ('G', 2, None),
                        }
                    };
                    let key = p_attrs
                        .and_then(|a| a.key_fifths)
                        .or(part.key_fifths)
                        .or_else(|| s_attrs.and_then(|a| a.key_fifths))
                        .unwrap_or(score.key_fifths);
                    let (beats, beat_type) = match p_attrs
                        .and_then(|a| a.time)
                        .or_else(|| s_attrs.and_then(|a| a.time))
                    {
                        Some(t) => (t.beats, t.beat_type),
                        None => (score.beats, score.beat_type),
                    };
                    out.push_str("      <attributes>\n");
                    let _ = writeln!(out, "        <divisions>{}</divisions>", score.divisions);
                    let _ = writeln!(out, "        <key><fifths>{key}</fifths></key>");
                    write_time_xml(
                        &mut out,
                        beats,
                        beat_type,
                        m_full.and_then(|f| f.time_symbol.as_deref()),
                        m_full.and_then(|f| f.time_beats_expr.as_deref()),
                    );
                    write_clef_xml(&mut out, clef_s, clef_l, clef_oct, None);
                    active_clef_sign = clef_s;
                    if let Some(pf) = part.full.as_deref() {
                        write_staff_details_xml(
                            &mut out,
                            pf.staff_lines,
                            pf.staff_tuning.as_deref(),
                            None,
                        );
                        if let Some((dia, chr, oct, _, _)) = effective_part_transpose(pf) {
                            write_transpose_xml(&mut out, dia, chr, oct, None);
                        }
                    }
                    if let Some(mf) = m_full {
                        if mf.staff_hidden {
                            out.push_str("        <staff-details print-object=\"no\"/>\n");
                        }
                        write_measure_style_xml(&mut out, mf, &mut measure_repeat_open);
                    }
                    out.push_str("      </attributes>\n");
                } else {
                    let p_has_clef = p_attrs.is_some_and(|a| {
                        a.clef_sign.is_some()
                            || a.clef_line.is_some()
                            || a.clef_octave_change.is_some()
                    });
                    let s_has_clef = s_attrs.is_some_and(|a| {
                        a.clef_sign.is_some()
                            || a.clef_line.is_some()
                            || a.clef_octave_change.is_some()
                    });
                    let clef_src = if p_has_clef {
                        p_attrs
                    } else if s_has_clef {
                        s_attrs
                    } else {
                        None
                    };
                    let key_change = p_attrs
                        .and_then(|a| a.key_fifths)
                        .or_else(|| s_attrs.and_then(|a| a.key_fifths));
                    let time_change = p_attrs
                        .and_then(|a| a.time)
                        .or_else(|| s_attrs.and_then(|a| a.time));
                    let cur_mrep = m_full.and_then(|f| f.measure_repeat);
                    let stop_mrep = measure_repeat_open && cur_mrep.is_none();
                    let mid_transpose = m_full.and_then(|f| f.transpose).map(|t| {
                        resolve_transpose_components(Some(t), None).unwrap_or((0, 0, None, 0, 0))
                    });
                    let has_staff_hidden = m_full.is_some_and(|f| f.staff_hidden);
                    let cur_slash = m_full.and_then(|f| f.slash_style);
                    let cur_brep = m_full.and_then(|f| f.beat_repeat);
                    let has_time_v4 = m_full
                        .is_some_and(|f| f.time_symbol.is_some() || f.time_beats_expr.is_some());
                    let has_mstyle = m_full.is_some_and(|f| f.multirest.is_some())
                        || cur_mrep.is_some()
                        || stop_mrep
                        || cur_slash.is_some()
                        || cur_brep.is_some();
                    if clef_src.is_some()
                        || key_change.is_some()
                        || time_change.is_some()
                        || has_time_v4
                        || mid_transpose.is_some()
                        || has_staff_hidden
                        || has_mstyle
                    {
                        out.push_str("      <attributes>\n");
                        if let Some(k) = key_change {
                            let _ = writeln!(out, "        <key><fifths>{k}</fifths></key>");
                        }
                        if time_change.is_some() || has_time_v4 {
                            let (tb, tbt) = time_change
                                .map(|t| (t.beats, t.beat_type))
                                .unwrap_or((active_beats, active_beat_type));
                            write_time_xml(
                                &mut out,
                                tb,
                                tbt,
                                m_full.and_then(|f| f.time_symbol.as_deref()),
                                m_full.and_then(|f| f.time_beats_expr.as_deref()),
                            );
                        }
                        if let Some(a) = clef_src {
                            let new_sign = a.clef_sign.unwrap_or('G');
                            write_clef_xml(
                                &mut out,
                                new_sign,
                                a.clef_line.unwrap_or(2),
                                a.clef_octave_change,
                                None,
                            );
                            active_clef_sign = new_sign;
                        }
                        if has_staff_hidden {
                            out.push_str("        <staff-details print-object=\"no\"/>\n");
                        }
                        if let Some((dia, chr, oct, _, _)) = mid_transpose {
                            write_transpose_xml(&mut out, dia, chr, oct, None);
                        }
                        if stop_mrep {
                            out.push_str("        <measure-style><measure-repeat type=\"stop\"/></measure-style>\n");
                            measure_repeat_open = false;
                        }
                        if let Some(mf) = m_full {
                            write_measure_style_xml(&mut out, mf, &mut measure_repeat_open);
                        }
                        out.push_str("      </attributes>\n");
                    }
                }
                if !is_pickup && mlen != nominal_ticks {
                    out.push_str("      <direction><direction-type><other-direction print-object=\"no\">printed_meter_mismatch</other-direction></direction-type></direction>\n");
                }
                if let Some(mf) = m_full {
                    if mf.inst_change {
                        out.push_str("      <direction placement=\"above\"><direction-type><other-direction print-object=\"no\">inst-change</other-direction></direction-type></direction>\n");
                    }
                    for nav in &mf.navigation {
                        write_navigation_xml(&mut out, nav);
                    }
                }
                let barline_left = p_attrs
                    .and_then(|a| a.barline_left.as_deref())
                    .or_else(|| s_attrs.and_then(|a| a.barline_left.as_deref()));
                let volta = p_attrs
                    .and_then(|a| a.volta.as_deref())
                    .or_else(|| s_attrs.and_then(|a| a.volta.as_deref()));
                let left_volta = match (volta, open_volta.as_deref()) {
                    (Some(v), Some(ov)) if v == ov => None,
                    (v, _) => v,
                };
                if let Some(v) = left_volta {
                    open_volta = Some(v.to_string());
                }
                write_left_barline_xml(&mut out, barline_left, left_volta);
                let mut timed: Vec<(i64, &TimedEvent)> = Vec::new();
                let mut s_has_timed_dyn = false;
                let mut s_has_timed_hp = false;
                let mut p_has_timed_dyn = false;
                let mut p_has_timed_hp = false;
                if let Some(a) = s_attrs {
                    for te in &a.timed_events {
                        if te.kind == "dynamic" {
                            s_has_timed_dyn = true;
                        } else if matches!(te.kind.as_str(), "hairpin" | "hairpin-num") {
                            s_has_timed_hp = true;
                        }
                        let tick = (te.onset_beats * score.divisions as f64).round() as i64;
                        timed.push((tick.max(0), te));
                    }
                }
                if let Some(a) = p_attrs {
                    for te in &a.timed_events {
                        if te.kind == "dynamic" {
                            p_has_timed_dyn = true;
                        } else if matches!(te.kind.as_str(), "hairpin" | "hairpin-num") {
                            p_has_timed_hp = true;
                        }
                        let tick = (te.onset_beats * score.divisions as f64).round() as i64;
                        timed.push((tick.max(0), te));
                    }
                }
                timed.sort_by_key(|(tick, _)| *tick);
                dedup_timed_events(&mut timed);
                if let Some(a) = s_attrs {
                    if !s_has_timed_dyn {
                        for d in a.all_dynamics() {
                            write_dyn_direction_xml(&mut out, d, None);
                        }
                    }
                    if !s_has_timed_hp {
                        for h in a.all_hairpins() {
                            write_hairpin_direction_xml(&mut out, h, None);
                        }
                    }
                }
                if let Some(a) = p_attrs {
                    if !p_has_timed_dyn {
                        for d in a.all_dynamics() {
                            write_dyn_direction_xml(&mut out, d, None);
                        }
                    }
                    if !p_has_timed_hp {
                        for h in a.all_hairpins() {
                            write_hairpin_direction_xml(&mut out, h, None);
                        }
                    }
                }
                let m0 = windows.get(m).map(|&(a, _)| a).unwrap_or(0);
                let measure_start_clef = active_clef_sign;
                let measure_start_key = active_key;
                if voices.is_empty() {
                    let is_perc_staff_lines =
                        part.full.as_deref().and_then(|f| f.staff_lines) == Some(1);
                    for &(_, te) in &timed {
                        let suppress_harm = !score.learned_first_v47
                            && (is_percussion_clef(active_clef_sign) || is_perc_staff_lines)
                            && matches!(te.kind.as_str(), "harm" | "harmony" | "harm_v5");
                        if !suppress_harm {
                            write_timed_event_xml(&mut out, te, None, None);
                        }
                        if te.kind == "clef" {
                            if let Some(sign) =
                                te.value.split('-').next().and_then(|s| s.chars().next())
                            {
                                active_clef_sign = sign;
                            }
                        } else if te.kind == "key" {
                            if let Ok(k) = te.value.parse::<i32>() {
                                active_key = k;
                            }
                        }
                    }
                } else {
                    for (vi, (_voice, segs)) in voices.iter().enumerate() {
                        if vi > 0 {
                            let _ =
                                writeln!(out, "      <backup><duration>{mlen}</duration></backup>");
                            let mut tremolo_2n_open = false;
                            let mut voice_acc = MeasureAccState::new(measure_start_key);
                            let tuplet_edges = compute_tuplet_edges(segs, score.divisions);
                            for (si, s) in segs.iter().enumerate() {
                                if s.forward {
                                    push_forward_xml(&mut out, s.dur_ticks, s.note.voice, None);
                                } else {
                                    push_note_xml(
                                        &mut out,
                                        s,
                                        score.divisions,
                                        losses,
                                        &part.name,
                                        None,
                                        None,
                                        &mut tremolo_2n_open,
                                        tuplet_edges[si],
                                        is_percussion_clef(measure_start_clef),
                                        &mut voice_acc,
                                        &mut open_unnum_slurs,
                                        &used_num_slurs,
                                    );
                                }
                            }
                        } else {
                            push_voice_with_timed_events(
                                &mut out,
                                segs,
                                m0,
                                score.divisions,
                                losses,
                                &part.name,
                                None,
                                &timed,
                                &mut active_clef_sign,
                                &mut acc_state,
                                score.learned_first_v47,
                                &mut open_unnum_slurs,
                                &used_num_slurs,
                            );
                            active_key = acc_state.key_fifths;
                        }
                    }
                }
                let barline_right = p_attrs
                    .and_then(|a| a.barline_right.as_deref())
                    .or_else(|| s_attrs.and_then(|a| a.barline_right.as_deref()));
                let next_volta = if m + 1 < layout.len() {
                    let nm1 = (m + 2) as u32;
                    part_measure_attr(part, nm1)
                        .and_then(|a| a.volta.as_deref())
                        .or_else(|| measure_attr(score, nm1).and_then(|a| a.volta.as_deref()))
                } else {
                    None
                };
                let next_has_distinct_volta =
                    next_volta.is_some() && next_volta != open_volta.as_deref();
                let explicit_volta_stop = m_full.and_then(|f| f.volta_stop.as_deref());
                let closing_volta = if let Some(vstop) = explicit_volta_stop {
                    let vnum = open_volta.take().unwrap_or_else(|| "1".to_string());
                    Some((vnum, vstop))
                } else if open_volta.is_some() {
                    if matches!(barline_right, Some("repeat-right" | "repeat-both")) {
                        open_volta.take().map(|v| (v, "stop"))
                    } else if m + 1 == layout.len()
                        || next_has_distinct_volta
                        || matches!(barline_right, Some("light-heavy" | "double"))
                    {
                        open_volta.take().map(|v| (v, "discontinue"))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let rep_times = repeat_count_for_measure(score, &[part], m1);
                write_right_barline_xml(
                    &mut out,
                    barline_right,
                    closing_volta.as_ref().map(|(v, t)| (v.as_str(), *t)),
                    rep_times,
                );
                out.push_str("    </measure>\n");
            }
            out.push_str("  </part>\n");
        } else if len == 2 {
            let part_hi = &score.parts[start];
            let part_lo = &score.parts[start + 1];
            let layout_hi = layout_part(score, part_hi, &windows, losses);
            let layout_lo = layout_part(score, part_lo, &windows, losses);
            let n_measures = layout_hi.len().max(layout_lo.len());
            let ottava_res = if score.learned_first_v47 {
                CrossStaffOttavaResolution::default()
            } else {
                resolve_group_cross_staff_ottava_stops(
                    score,
                    &score.parts[start..start + 2],
                    n_measures,
                    true,
                    losses,
                )
            };

            let _ = writeln!(out, "  <part id=\"P{p_id}\">");
            let mut measure_repeat_open = false;
            let mut open_volta: Option<String> = None;
            let mut active_clef_hi = part_hi.clef_sign.unwrap_or('G');
            let mut active_clef_lo = part_lo.clef_sign.unwrap_or('F');
            let mut active_key_hi = part_hi
                .key_fifths
                .or(part_lo.key_fifths)
                .unwrap_or(score.key_fifths);
            let mut active_key_lo = part_lo
                .key_fifths
                .or(part_hi.key_fifths)
                .unwrap_or(score.key_fifths);
            let mut acc_state_hi = MeasureAccState::new(active_key_hi);
            let mut acc_state_lo = MeasureAccState::new(active_key_lo);
            let mut open_unnum_slurs: BTreeMap<(u32, u32), Vec<u8>> = BTreeMap::new();
            let used_num_slurs = collect_used_num_slurs(&score.parts[start..start + 2]);
            let mut active_beats = score.beats;
            let mut active_beat_type = score.beat_type;
            let mut display_num = 0usize;
            let mut implicit_seq = 0usize;
            for m in 0..n_measures {
                let mlen = windows
                    .get(m)
                    .map(|&(a, b)| b - a)
                    .unwrap_or_else(|| score.measure_ticks());
                let m1 = m as u32 + 1;
                let s_attrs = measure_attr(score, m1);
                let p1_attrs = part_measure_attr(part_hi, m1);
                let p2_attrs = part_measure_attr(part_lo, m1);
                if let Some(t) = p1_attrs
                    .and_then(|a| a.time)
                    .or_else(|| p2_attrs.and_then(|a| a.time))
                    .or_else(|| s_attrs.and_then(|a| a.time))
                {
                    active_beats = t.beats;
                    active_beat_type = t.beat_type;
                }
                let nominal_ticks = ((active_beats as i128 * score.divisions as i128 * 4
                    / active_beat_type.max(1) as i128)
                    .max(1)
                    .min(i64::MAX as i128)) as i64;
                if let Some(k) = p1_attrs
                    .and_then(|a| a.key_fifths)
                    .or_else(|| s_attrs.and_then(|a| a.key_fifths))
                {
                    active_key_hi = k;
                }
                if let Some(k) = p2_attrs
                    .and_then(|a| a.key_fifths)
                    .or_else(|| s_attrs.and_then(|a| a.key_fifths))
                {
                    active_key_lo = k;
                }
                acc_state_hi.reset_for_measure(active_key_hi);
                acc_state_lo.reset_for_measure(active_key_lo);
                let m_full = p1_attrs
                    .and_then(|a| a.full.as_deref())
                    .or_else(|| p2_attrs.and_then(|a| a.full.as_deref()))
                    .or_else(|| s_attrs.and_then(|a| a.full.as_deref()));
                let is_pickup = m_full.is_some_and(|f| f.pickup);
                write_measure_open_xml(&mut out, m, is_pickup, &mut display_num, &mut implicit_seq);
                if m > 0 {
                    let is_new_page = s_attrs.is_some_and(|a| a.new_page)
                        || p1_attrs.is_some_and(|a| a.new_page)
                        || p2_attrs.is_some_and(|a| a.new_page);
                    let is_new_sys = s_attrs.is_some_and(|a| a.new_system)
                        || p1_attrs.is_some_and(|a| a.new_system)
                        || p2_attrs.is_some_and(|a| a.new_system);
                    if is_new_page {
                        out.push_str("      <print new-page=\"yes\"/>\n");
                    } else if is_new_sys {
                        out.push_str("      <print new-system=\"yes\"/>\n");
                    }
                }
                if m == 0 {
                    let key = p1_attrs
                        .and_then(|a| a.key_fifths)
                        .or(part_hi.key_fifths)
                        .or(part_lo.key_fifths)
                        .or_else(|| s_attrs.and_then(|a| a.key_fifths))
                        .unwrap_or(score.key_fifths);
                    let (beats, beat_type) = match p1_attrs
                        .and_then(|a| a.time)
                        .or_else(|| p2_attrs.and_then(|a| a.time))
                        .or_else(|| s_attrs.and_then(|a| a.time))
                    {
                        Some(t) => (t.beats, t.beat_type),
                        None => (score.beats, score.beat_type),
                    };
                    out.push_str("      <attributes>\n");
                    let _ = writeln!(out, "        <divisions>{}</divisions>", score.divisions);
                    let _ = writeln!(out, "        <key><fifths>{key}</fifths></key>");
                    write_time_xml(
                        &mut out,
                        beats,
                        beat_type,
                        m_full.and_then(|f| f.time_symbol.as_deref()),
                        m_full.and_then(|f| f.time_beats_expr.as_deref()),
                    );
                    out.push_str("        <staves>2</staves>\n");
                    write_clef_xml(
                        &mut out,
                        part_hi.clef_sign.unwrap_or('G'),
                        part_hi.clef_line.unwrap_or(2),
                        part_hi.clef_octave_change,
                        Some(1),
                    );
                    write_clef_xml(
                        &mut out,
                        part_lo.clef_sign.unwrap_or('F'),
                        part_lo.clef_line.unwrap_or(4),
                        part_lo.clef_octave_change,
                        Some(2),
                    );
                    write_staff_details_xml(
                        &mut out,
                        part_hi.full.as_deref().and_then(|f| f.staff_lines),
                        part_hi
                            .full
                            .as_deref()
                            .and_then(|f| f.staff_tuning.as_deref()),
                        Some(1),
                    );
                    write_staff_details_xml(
                        &mut out,
                        part_lo.full.as_deref().and_then(|f| f.staff_lines),
                        part_lo
                            .full
                            .as_deref()
                            .and_then(|f| f.staff_tuning.as_deref()),
                        Some(2),
                    );
                    if p1_attrs
                        .and_then(|a| a.full.as_deref())
                        .is_some_and(|f| f.staff_hidden)
                    {
                        out.push_str("        <staff-details number=\"1\" print-object=\"no\"/>\n");
                    }
                    if p2_attrs
                        .and_then(|a| a.full.as_deref())
                        .is_some_and(|f| f.staff_hidden)
                    {
                        out.push_str("        <staff-details number=\"2\" print-object=\"no\"/>\n");
                    }
                    if let Some((dia, chr, oct, _, _)) = part_hi
                        .full
                        .as_deref()
                        .and_then(effective_part_transpose)
                        .or_else(|| part_lo.full.as_deref().and_then(effective_part_transpose))
                    {
                        write_transpose_xml(&mut out, dia, chr, oct, None);
                    }
                    if let Some(mf) = m_full {
                        write_measure_style_xml(&mut out, mf, &mut measure_repeat_open);
                    }
                    out.push_str("      </attributes>\n");
                } else {
                    let p1_clef = p1_attrs.filter(|a| {
                        a.clef_sign.is_some()
                            || a.clef_line.is_some()
                            || a.clef_octave_change.is_some()
                    });
                    let p2_clef = p2_attrs.filter(|a| {
                        a.clef_sign.is_some()
                            || a.clef_line.is_some()
                            || a.clef_octave_change.is_some()
                    });
                    let key_change = p1_attrs
                        .and_then(|a| a.key_fifths)
                        .or_else(|| p2_attrs.and_then(|a| a.key_fifths))
                        .or_else(|| s_attrs.and_then(|a| a.key_fifths));
                    let time_change = p1_attrs
                        .and_then(|a| a.time)
                        .or_else(|| p2_attrs.and_then(|a| a.time))
                        .or_else(|| s_attrs.and_then(|a| a.time));
                    let cur_mrep = m_full.and_then(|f| f.measure_repeat);
                    let stop_mrep = measure_repeat_open && cur_mrep.is_none();
                    let mid_transpose = m_full.and_then(|f| f.transpose).map(|t| {
                        resolve_transpose_components(Some(t), None).unwrap_or((0, 0, None, 0, 0))
                    });
                    let p1_hidden = p1_attrs
                        .and_then(|a| a.full.as_deref())
                        .is_some_and(|f| f.staff_hidden);
                    let p2_hidden = p2_attrs
                        .and_then(|a| a.full.as_deref())
                        .is_some_and(|f| f.staff_hidden);
                    let cur_slash = m_full.and_then(|f| f.slash_style);
                    let cur_brep = m_full.and_then(|f| f.beat_repeat);
                    let has_time_v4 = m_full
                        .is_some_and(|f| f.time_symbol.is_some() || f.time_beats_expr.is_some());
                    let has_mstyle = m_full.is_some_and(|f| f.multirest.is_some())
                        || cur_mrep.is_some()
                        || stop_mrep
                        || cur_slash.is_some()
                        || cur_brep.is_some();
                    if p1_clef.is_some()
                        || p2_clef.is_some()
                        || key_change.is_some()
                        || time_change.is_some()
                        || has_time_v4
                        || mid_transpose.is_some()
                        || p1_hidden
                        || p2_hidden
                        || has_mstyle
                    {
                        out.push_str("      <attributes>\n");
                        if let Some(k) = key_change {
                            let _ = writeln!(out, "        <key><fifths>{k}</fifths></key>");
                        }
                        if time_change.is_some() || has_time_v4 {
                            let (tb, tbt) = time_change
                                .map(|t| (t.beats, t.beat_type))
                                .unwrap_or((active_beats, active_beat_type));
                            write_time_xml(
                                &mut out,
                                tb,
                                tbt,
                                m_full.and_then(|f| f.time_symbol.as_deref()),
                                m_full.and_then(|f| f.time_beats_expr.as_deref()),
                            );
                        }
                        if let Some(a) = p1_clef {
                            let new_sign = a.clef_sign.unwrap_or('G');
                            write_clef_xml(
                                &mut out,
                                new_sign,
                                a.clef_line.unwrap_or(2),
                                a.clef_octave_change,
                                Some(1),
                            );
                            active_clef_hi = new_sign;
                        }
                        if let Some(a) = p2_clef {
                            let new_sign = a.clef_sign.unwrap_or('F');
                            write_clef_xml(
                                &mut out,
                                new_sign,
                                a.clef_line.unwrap_or(4),
                                a.clef_octave_change,
                                Some(2),
                            );
                            active_clef_lo = new_sign;
                        }
                        if p1_hidden {
                            out.push_str(
                                "        <staff-details number=\"1\" print-object=\"no\"/>\n",
                            );
                        }
                        if p2_hidden {
                            out.push_str(
                                "        <staff-details number=\"2\" print-object=\"no\"/>\n",
                            );
                        }
                        if let Some((dia, chr, oct, _, _)) = mid_transpose {
                            write_transpose_xml(&mut out, dia, chr, oct, None);
                        }
                        if stop_mrep {
                            out.push_str("        <measure-style><measure-repeat type=\"stop\"/></measure-style>\n");
                            measure_repeat_open = false;
                        }
                        if let Some(mf) = m_full {
                            write_measure_style_xml(&mut out, mf, &mut measure_repeat_open);
                        }
                        out.push_str("      </attributes>\n");
                    }
                }
                if !is_pickup && mlen != nominal_ticks {
                    out.push_str("      <direction><direction-type><other-direction print-object=\"no\">printed_meter_mismatch</other-direction></direction-type></direction>\n");
                }
                if let Some(mf) = m_full {
                    if mf.inst_change {
                        out.push_str("      <direction placement=\"above\"><direction-type><other-direction print-object=\"no\">inst-change</other-direction></direction-type></direction>\n");
                    }
                    for nav in &mf.navigation {
                        write_navigation_xml(&mut out, nav);
                    }
                }
                let barline_left = p1_attrs
                    .and_then(|a| a.barline_left.as_deref())
                    .or_else(|| p2_attrs.and_then(|a| a.barline_left.as_deref()))
                    .or_else(|| s_attrs.and_then(|a| a.barline_left.as_deref()));
                let volta = p1_attrs
                    .and_then(|a| a.volta.as_deref())
                    .or_else(|| p2_attrs.and_then(|a| a.volta.as_deref()))
                    .or_else(|| s_attrs.and_then(|a| a.volta.as_deref()));
                let left_volta = match (volta, open_volta.as_deref()) {
                    (Some(v), Some(ov)) if v == ov => None,
                    (v, _) => v,
                };
                if let Some(v) = left_volta {
                    open_volta = Some(v.to_string());
                }
                write_left_barline_xml(&mut out, barline_left, left_volta);
                let m0 = windows.get(m).map(|&(a, _)| a).unwrap_or(0);
                let (timed1, s_has_timed_dyn, s_has_timed_hp, p1_has_timed_dyn, p1_has_timed_hp) =
                    collect_staff_timed_events(
                        score.divisions,
                        m,
                        0,
                        s_attrs,
                        p1_attrs,
                        Some(&ottava_res),
                    );
                if let Some(a) = s_attrs {
                    if !s_has_timed_dyn {
                        for d in a.all_dynamics() {
                            write_dyn_direction_xml(&mut out, d, Some(1));
                        }
                    }
                    if !s_has_timed_hp {
                        for h in a.all_hairpins() {
                            write_hairpin_direction_xml(&mut out, h, Some(1));
                        }
                    }
                }
                if let Some(a) = p1_attrs {
                    if !p1_has_timed_dyn {
                        for d in a.all_dynamics() {
                            write_dyn_direction_xml(&mut out, d, Some(1));
                        }
                    }
                    if !p1_has_timed_hp {
                        for h in a.all_hairpins() {
                            write_hairpin_direction_xml(&mut out, h, Some(1));
                        }
                    }
                }
                let voices1 = layout_hi.get(m).map(Vec::as_slice).unwrap_or(&[]);
                let measure_start_clef_hi = active_clef_hi;
                let measure_start_key_hi = active_key_hi;
                if voices1.is_empty() {
                    let is_perc_hi_lines =
                        part_hi.full.as_deref().and_then(|f| f.staff_lines) == Some(1);
                    for &(_, te) in &timed1 {
                        let suppress_harm = !score.learned_first_v47
                            && (is_percussion_clef(active_clef_hi) || is_perc_hi_lines)
                            && matches!(te.kind.as_str(), "harm" | "harmony" | "harm_v5");
                        if !suppress_harm {
                            write_timed_event_xml(&mut out, te, Some(1), None);
                        }
                        if te.kind == "clef" {
                            if let Some(sign) =
                                te.value.split('-').next().and_then(|s| s.chars().next())
                            {
                                active_clef_hi = sign;
                            }
                        } else if te.kind == "key" {
                            if let Ok(k) = te.value.parse::<i32>() {
                                active_key_hi = k;
                            }
                        }
                    }
                } else {
                    for (vi, (_voice, segs)) in voices1.iter().enumerate() {
                        if vi > 0 {
                            let _ =
                                writeln!(out, "      <backup><duration>{mlen}</duration></backup>");
                            let mut tremolo_2n_open = false;
                            let mut voice_acc = MeasureAccState::new(measure_start_key_hi);
                            let tuplet_edges = compute_tuplet_edges(segs, score.divisions);
                            for (si, s) in segs.iter().enumerate() {
                                if s.forward {
                                    push_forward_xml(&mut out, s.dur_ticks, s.note.voice, Some(1));
                                } else {
                                    push_note_xml(
                                        &mut out,
                                        s,
                                        score.divisions,
                                        losses,
                                        &part_hi.name,
                                        None,
                                        Some(1),
                                        &mut tremolo_2n_open,
                                        tuplet_edges[si],
                                        is_percussion_clef(measure_start_clef_hi),
                                        &mut voice_acc,
                                        &mut open_unnum_slurs,
                                        &used_num_slurs,
                                    );
                                }
                            }
                        } else {
                            push_voice_with_timed_events(
                                &mut out,
                                segs,
                                m0,
                                score.divisions,
                                losses,
                                &part_hi.name,
                                Some(1),
                                &timed1,
                                &mut active_clef_hi,
                                &mut acc_state_hi,
                                score.learned_first_v47,
                                &mut open_unnum_slurs,
                                &used_num_slurs,
                            );
                            active_key_hi = acc_state_hi.key_fifths;
                        }
                    }
                }
                let voices2 = layout_lo.get(m).map(Vec::as_slice).unwrap_or(&[]);
                if !voices1.is_empty() && !voices2.is_empty() {
                    let _ = writeln!(out, "      <backup><duration>{mlen}</duration></backup>");
                }
                let (timed2, _, _, p2_has_timed_dyn, p2_has_timed_hp) = collect_staff_timed_events(
                    score.divisions,
                    m,
                    1,
                    None,
                    p2_attrs,
                    Some(&ottava_res),
                );
                if let Some(a) = p2_attrs {
                    if !p2_has_timed_dyn {
                        for d in a.all_dynamics() {
                            write_dyn_direction_xml(&mut out, d, Some(2));
                        }
                    }
                    if !p2_has_timed_hp {
                        for h in a.all_hairpins() {
                            write_hairpin_direction_xml(&mut out, h, Some(2));
                        }
                    }
                }
                let measure_start_clef_lo = active_clef_lo;
                let measure_start_key_lo = active_key_lo;
                if voices2.is_empty() {
                    let is_perc_lo_lines =
                        part_lo.full.as_deref().and_then(|f| f.staff_lines) == Some(1);
                    for &(_, te) in &timed2 {
                        let suppress_harm = !score.learned_first_v47
                            && (is_percussion_clef(active_clef_lo) || is_perc_lo_lines)
                            && matches!(te.kind.as_str(), "harm" | "harmony" | "harm_v5");
                        if !suppress_harm {
                            write_timed_event_xml(&mut out, te, Some(2), None);
                        }
                        if te.kind == "clef" {
                            if let Some(sign) =
                                te.value.split('-').next().and_then(|s| s.chars().next())
                            {
                                active_clef_lo = sign;
                            }
                        } else if te.kind == "key" {
                            if let Ok(k) = te.value.parse::<i32>() {
                                active_key_lo = k;
                            }
                        }
                    }
                } else {
                    for (vi, (_voice, segs)) in voices2.iter().enumerate() {
                        if vi > 0 {
                            let _ =
                                writeln!(out, "      <backup><duration>{mlen}</duration></backup>");
                            let mut tremolo_2n_open = false;
                            let mut voice_acc = MeasureAccState::new(measure_start_key_lo);
                            let tuplet_edges = compute_tuplet_edges(segs, score.divisions);
                            for (si, s) in segs.iter().enumerate() {
                                if s.forward {
                                    push_forward_xml(&mut out, s.dur_ticks, s.note.voice, Some(2));
                                } else {
                                    push_note_xml(
                                        &mut out,
                                        s,
                                        score.divisions,
                                        losses,
                                        &part_lo.name,
                                        None,
                                        Some(2),
                                        &mut tremolo_2n_open,
                                        tuplet_edges[si],
                                        is_percussion_clef(measure_start_clef_lo),
                                        &mut voice_acc,
                                        &mut open_unnum_slurs,
                                        &used_num_slurs,
                                    );
                                }
                            }
                        } else {
                            push_voice_with_timed_events(
                                &mut out,
                                segs,
                                m0,
                                score.divisions,
                                losses,
                                &part_lo.name,
                                Some(2),
                                &timed2,
                                &mut active_clef_lo,
                                &mut acc_state_lo,
                                score.learned_first_v47,
                                &mut open_unnum_slurs,
                                &used_num_slurs,
                            );
                            active_key_lo = acc_state_lo.key_fifths;
                        }
                    }
                }
                let barline_right = p1_attrs
                    .and_then(|a| a.barline_right.as_deref())
                    .or_else(|| p2_attrs.and_then(|a| a.barline_right.as_deref()))
                    .or_else(|| s_attrs.and_then(|a| a.barline_right.as_deref()));
                let next_volta = if m + 1 < n_measures {
                    let nm1 = (m + 2) as u32;
                    part_measure_attr(part_hi, nm1)
                        .and_then(|a| a.volta.as_deref())
                        .or_else(|| {
                            part_measure_attr(part_lo, nm1).and_then(|a| a.volta.as_deref())
                        })
                        .or_else(|| measure_attr(score, nm1).and_then(|a| a.volta.as_deref()))
                } else {
                    None
                };
                let next_has_distinct_volta =
                    next_volta.is_some() && next_volta != open_volta.as_deref();
                let explicit_volta_stop = m_full.and_then(|f| f.volta_stop.as_deref());
                let closing_volta = if let Some(vstop) = explicit_volta_stop {
                    let vnum = open_volta.take().unwrap_or_else(|| "1".to_string());
                    Some((vnum, vstop))
                } else if open_volta.is_some() {
                    if matches!(barline_right, Some("repeat-right" | "repeat-both")) {
                        open_volta.take().map(|v| (v, "stop"))
                    } else if m + 1 == n_measures
                        || next_has_distinct_volta
                        || matches!(barline_right, Some("light-heavy" | "double"))
                    {
                        open_volta.take().map(|v| (v, "discontinue"))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let rep_times = repeat_count_for_measure(score, &[part_hi, part_lo], m1);
                write_right_barline_xml(
                    &mut out,
                    barline_right,
                    closing_volta.as_ref().map(|(v, t)| (v.as_str(), *t)),
                    rep_times,
                );
                out.push_str("    </measure>\n");
            }
            out.push_str("  </part>\n");
        } else {
            // Generalized >=3-staff part (e.g. 3-staff Organ: Great, Swell, Pedal)
            let group_parts = &score.parts[start..start + len];
            type StaffMeasureLayout = Vec<Vec<(u32, Vec<Segment>)>>;
            let layouts: Vec<StaffMeasureLayout> = group_parts
                .iter()
                .map(|p| layout_part(score, p, &windows, losses))
                .collect();
            let n_measures = layouts.iter().map(Vec::len).max().unwrap_or(0);
            let ottava_res = if score.learned_first_v47 {
                CrossStaffOttavaResolution::default()
            } else {
                resolve_group_cross_staff_ottava_stops(
                    score,
                    group_parts,
                    n_measures,
                    true,
                    losses,
                )
            };
            let _ = writeln!(out, "  <part id=\"P{p_id}\">");
            let mut active_clefs: Vec<char> = group_parts
                .iter()
                .map(|p| p.clef_sign.unwrap_or('G'))
                .collect();
            let mut active_keys: Vec<i32> = group_parts
                .iter()
                .map(|p| p.key_fifths.unwrap_or(score.key_fifths))
                .collect();
            let mut active_beats = score.beats;
            let mut active_beat_type = score.beat_type;
            let mut acc_states: Vec<MeasureAccState> = active_keys
                .iter()
                .map(|&k| MeasureAccState::new(k))
                .collect();
            let mut open_unnum_slurs: BTreeMap<(u32, u32), Vec<u8>> = BTreeMap::new();
            let used_num_slurs = collect_used_num_slurs(group_parts);
            let mut measure_repeat_open = false;
            let mut open_volta: Option<String> = None;
            let mut display_num = 0usize;
            let mut implicit_seq = 0usize;
            for m in 0..n_measures {
                let m0 = windows.get(m).map(|&(a, _)| a).unwrap_or(0);
                let mlen = windows
                    .get(m)
                    .map(|&(a, b)| b - a)
                    .unwrap_or_else(|| score.measure_ticks());
                let m1 = m as u32 + 1;
                let s_attrs = measure_attr(score, m1);
                if let Some(t) = group_parts
                    .iter()
                    .find_map(|sp| part_measure_attr(sp, m1).and_then(|a| a.time))
                    .or_else(|| s_attrs.and_then(|a| a.time))
                {
                    active_beats = t.beats;
                    active_beat_type = t.beat_type;
                }
                let nominal_ticks = ((active_beats as i128 * score.divisions as i128 * 4
                    / active_beat_type.max(1) as i128)
                    .max(1)
                    .min(i64::MAX as i128)) as i64;
                let m_full = group_parts
                    .iter()
                    .find_map(|sp| part_measure_attr(sp, m1).and_then(|a| a.full.as_deref()))
                    .or_else(|| s_attrs.and_then(|a| a.full.as_deref()));
                let is_pickup = m_full.is_some_and(|f| f.pickup);
                write_measure_open_xml(&mut out, m, is_pickup, &mut display_num, &mut implicit_seq);
                if m > 0 {
                    let is_new_page = s_attrs.is_some_and(|a| a.new_page)
                        || group_parts
                            .iter()
                            .any(|sp| part_measure_attr(sp, m1).is_some_and(|a| a.new_page));
                    let is_new_sys = s_attrs.is_some_and(|a| a.new_system)
                        || group_parts
                            .iter()
                            .any(|sp| part_measure_attr(sp, m1).is_some_and(|a| a.new_system));
                    if is_new_page {
                        out.push_str("      <print new-page=\"yes\"/>\n");
                    } else if is_new_sys {
                        out.push_str("      <print new-system=\"yes\"/>\n");
                    }
                }
                if m == 0 {
                    let key = group_parts
                        .iter()
                        .find_map(|sp| part_measure_attr(sp, m1).and_then(|a| a.key_fifths))
                        .or_else(|| group_parts.iter().find_map(|sp| sp.key_fifths))
                        .or_else(|| s_attrs.and_then(|a| a.key_fifths))
                        .unwrap_or(active_keys[0]);
                    out.push_str("      <attributes>\n");
                    let _ = writeln!(out, "        <divisions>{}</divisions>", score.divisions);
                    let _ = writeln!(out, "        <key><fifths>{key}</fifths></key>");
                    let (beats, beat_type) = group_parts
                        .iter()
                        .find_map(|sp| part_measure_attr(sp, m1).and_then(|a| a.time))
                        .or_else(|| s_attrs.and_then(|a| a.time))
                        .map(|t| (t.beats, t.beat_type))
                        .unwrap_or((score.beats, score.beat_type));
                    write_time_xml(
                        &mut out,
                        beats,
                        beat_type,
                        m_full.and_then(|f| f.time_symbol.as_deref()),
                        m_full.and_then(|f| f.time_beats_expr.as_deref()),
                    );
                    let _ = writeln!(out, "        <staves>{len}</staves>");
                    for (si, sp) in group_parts.iter().enumerate() {
                        let cs = sp
                            .clef_sign
                            .unwrap_or(if si + 1 == len { 'F' } else { 'G' });
                        let cl = sp.clef_line.unwrap_or(if cs == 'F' { 4 } else { 2 });
                        write_clef_xml(
                            &mut out,
                            cs,
                            cl,
                            sp.clef_octave_change,
                            Some((si + 1) as u32),
                        );
                        active_clefs[si] = cs;
                    }
                    for (si, sp) in group_parts.iter().enumerate() {
                        write_staff_details_xml(
                            &mut out,
                            sp.full.as_deref().and_then(|f| f.staff_lines),
                            sp.full.as_deref().and_then(|f| f.staff_tuning.as_deref()),
                            Some((si + 1) as u32),
                        );
                        if part_measure_attr(sp, m1)
                            .and_then(|a| a.full.as_deref())
                            .is_some_and(|f| f.staff_hidden)
                        {
                            let _ = writeln!(
                                out,
                                "        <staff-details number=\"{}\" print-object=\"no\"/>",
                                si + 1
                            );
                        }
                    }
                    if let Some((dia, chr, oct, _, _)) = group_parts
                        .iter()
                        .find_map(|sp| sp.full.as_deref().and_then(effective_part_transpose))
                    {
                        write_transpose_xml(&mut out, dia, chr, oct, None);
                    }
                    if let Some(mf) = m_full {
                        write_measure_style_xml(&mut out, mf, &mut measure_repeat_open);
                    }
                    out.push_str("      </attributes>\n");
                } else {
                    let key_change = group_parts
                        .iter()
                        .find_map(|sp| part_measure_attr(sp, m1).and_then(|a| a.key_fifths))
                        .or_else(|| s_attrs.and_then(|a| a.key_fifths));
                    let time_change = group_parts
                        .iter()
                        .find_map(|sp| part_measure_attr(sp, m1).and_then(|a| a.time))
                        .or_else(|| s_attrs.and_then(|a| a.time));
                    let clef_changes: Vec<(usize, &MeasureAttr)> = group_parts
                        .iter()
                        .enumerate()
                        .filter_map(|(si, sp)| {
                            part_measure_attr(sp, m1)
                                .filter(|a| {
                                    a.clef_sign.is_some()
                                        || a.clef_line.is_some()
                                        || a.clef_octave_change.is_some()
                                })
                                .map(|a| (si, a))
                        })
                        .collect();
                    let hidden_staves: Vec<usize> = group_parts
                        .iter()
                        .enumerate()
                        .filter_map(|(si, sp)| {
                            part_measure_attr(sp, m1)
                                .and_then(|a| a.full.as_deref())
                                .filter(|f| f.staff_hidden)
                                .map(|_| si)
                        })
                        .collect();
                    let cur_mrep = m_full.and_then(|f| f.measure_repeat);
                    let stop_mrep = measure_repeat_open && cur_mrep.is_none();
                    let mid_transpose = m_full.and_then(|f| f.transpose).map(|t| {
                        resolve_transpose_components(Some(t), None).unwrap_or((0, 0, None, 0, 0))
                    });
                    let cur_slash = m_full.and_then(|f| f.slash_style);
                    let cur_brep = m_full.and_then(|f| f.beat_repeat);
                    let has_time_v4 = m_full
                        .is_some_and(|f| f.time_symbol.is_some() || f.time_beats_expr.is_some());
                    let has_mr = m_full.is_some_and(|f| f.multirest.is_some())
                        || cur_mrep.is_some()
                        || stop_mrep
                        || cur_slash.is_some()
                        || cur_brep.is_some();
                    if key_change.is_some()
                        || time_change.is_some()
                        || has_time_v4
                        || !clef_changes.is_empty()
                        || !hidden_staves.is_empty()
                        || mid_transpose.is_some()
                        || has_mr
                    {
                        out.push_str("      <attributes>\n");
                        if let Some(k) = key_change {
                            let _ = writeln!(out, "        <key><fifths>{k}</fifths></key>");
                        }
                        if time_change.is_some() || has_time_v4 {
                            let (tb, tbt) = time_change
                                .map(|t| (t.beats, t.beat_type))
                                .unwrap_or((active_beats, active_beat_type));
                            write_time_xml(
                                &mut out,
                                tb,
                                tbt,
                                m_full.and_then(|f| f.time_symbol.as_deref()),
                                m_full.and_then(|f| f.time_beats_expr.as_deref()),
                            );
                        }
                        for (si, a) in clef_changes {
                            let cs = a.clef_sign.unwrap_or(active_clefs[si]);
                            let cl = a.clef_line.unwrap_or(if cs == 'F' { 4 } else { 2 });
                            write_clef_xml(
                                &mut out,
                                cs,
                                cl,
                                a.clef_octave_change,
                                Some((si + 1) as u32),
                            );
                            active_clefs[si] = cs;
                        }
                        for si in hidden_staves {
                            let _ = writeln!(
                                out,
                                "        <staff-details number=\"{}\" print-object=\"no\"/>",
                                si + 1
                            );
                        }
                        if let Some((dia, chr, oct, _, _)) = mid_transpose {
                            write_transpose_xml(&mut out, dia, chr, oct, None);
                        }
                        if stop_mrep {
                            out.push_str("        <measure-style><measure-repeat type=\"stop\"/></measure-style>\n");
                            measure_repeat_open = false;
                        }
                        if let Some(mf) = m_full {
                            write_measure_style_xml(&mut out, mf, &mut measure_repeat_open);
                        }
                        out.push_str("      </attributes>\n");
                    }
                }
                if let Some(mf) = m_full {
                    if mf.inst_change {
                        out.push_str("      <direction placement=\"above\"><direction-type><other-direction print-object=\"no\">inst-change</other-direction></direction-type></direction>\n");
                    }
                    for nav in &mf.navigation {
                        write_navigation_xml(&mut out, nav);
                    }
                }
                let barline_left = group_parts
                    .iter()
                    .find_map(|sp| {
                        part_measure_attr(sp, m1).and_then(|a| a.barline_left.as_deref())
                    })
                    .or_else(|| s_attrs.and_then(|a| a.barline_left.as_deref()));
                let volta = group_parts
                    .iter()
                    .find_map(|sp| part_measure_attr(sp, m1).and_then(|a| a.volta.as_deref()))
                    .or_else(|| s_attrs.and_then(|a| a.volta.as_deref()));
                let left_volta = match (volta, open_volta.as_deref()) {
                    (Some(v), Some(ov)) if v == ov => None,
                    (v, _) => v,
                };
                if let Some(v) = left_volta {
                    open_volta = Some(v.to_string());
                }
                write_left_barline_xml(&mut out, barline_left, left_volta);
                if !is_pickup && mlen != nominal_ticks {
                    out.push_str("      <direction><direction-type><other-direction print-object=\"no\">printed_meter_mismatch</other-direction></direction-type></direction>\n");
                }
                let mut emitted_any_staff = false;
                for (si, sp) in group_parts.iter().enumerate() {
                    let st_num = (si + 1) as u32;
                    let p_attrs = part_measure_attr(sp, m1);
                    if let Some(k) = p_attrs
                        .and_then(|a| a.key_fifths)
                        .or_else(|| s_attrs.and_then(|a| a.key_fifths))
                    {
                        active_keys[si] = k;
                    }
                    acc_states[si].reset_for_measure(active_keys[si]);
                    let (
                        timed_si,
                        s_has_timed_dyn,
                        s_has_timed_hp,
                        p_has_timed_dyn,
                        p_has_timed_hp,
                    ) = collect_staff_timed_events(
                        score.divisions,
                        m,
                        si,
                        s_attrs,
                        p_attrs,
                        Some(&ottava_res),
                    );
                    let voices = layouts[si].get(m).map(Vec::as_slice).unwrap_or(&[]);
                    if emitted_any_staff && !voices.is_empty() {
                        let _ = writeln!(out, "      <backup><duration>{mlen}</duration></backup>");
                    }
                    if si == 0 {
                        if let Some(a) = s_attrs {
                            if !s_has_timed_dyn {
                                for d in a.all_dynamics() {
                                    write_dyn_direction_xml(&mut out, d, Some(st_num));
                                }
                            }
                            if !s_has_timed_hp {
                                for h in a.all_hairpins() {
                                    write_hairpin_direction_xml(&mut out, h, Some(st_num));
                                }
                            }
                        }
                    }
                    if let Some(a) = p_attrs {
                        if !p_has_timed_dyn {
                            for d in a.all_dynamics() {
                                write_dyn_direction_xml(&mut out, d, Some(st_num));
                            }
                        }
                        if !p_has_timed_hp {
                            for h in a.all_hairpins() {
                                write_hairpin_direction_xml(&mut out, h, Some(st_num));
                            }
                        }
                    }
                    let measure_start_key_si = active_keys[si];
                    if voices.is_empty() {
                        let is_perc_si_lines =
                            sp.full.as_deref().and_then(|f| f.staff_lines) == Some(1);
                        for &(_, te) in &timed_si {
                            let suppress_harm = !score.learned_first_v47
                                && (is_percussion_clef(active_clefs[si]) || is_perc_si_lines)
                                && matches!(te.kind.as_str(), "harm" | "harmony" | "harm_v5");
                            if !suppress_harm {
                                write_timed_event_xml(&mut out, te, Some(st_num), None);
                            }
                            if te.kind == "clef" {
                                if let Some(sign) =
                                    te.value.split('-').next().and_then(|s| s.chars().next())
                                {
                                    active_clefs[si] = sign;
                                }
                            } else if te.kind == "key" {
                                if let Ok(k) = te.value.parse::<i32>() {
                                    active_keys[si] = k;
                                }
                            }
                        }
                        continue;
                    }
                    emitted_any_staff = true;
                    let measure_start_clef_si = active_clefs[si];
                    for (vi, (_vnum, segs)) in voices.iter().enumerate() {
                        if vi > 0 {
                            let _ =
                                writeln!(out, "      <backup><duration>{mlen}</duration></backup>");
                            let mut tremolo_2n_open = false;
                            let mut voice_acc = MeasureAccState::new(measure_start_key_si);
                            let tuplet_edges = compute_tuplet_edges(segs, score.divisions);
                            for (s_i, s) in segs.iter().enumerate() {
                                if s.forward {
                                    push_forward_xml(
                                        &mut out,
                                        s.dur_ticks,
                                        s.note.voice,
                                        Some(st_num),
                                    );
                                } else {
                                    push_note_xml(
                                        &mut out,
                                        s,
                                        score.divisions,
                                        losses,
                                        &sp.name,
                                        None,
                                        Some(st_num),
                                        &mut tremolo_2n_open,
                                        tuplet_edges[s_i],
                                        is_percussion_clef(measure_start_clef_si),
                                        &mut voice_acc,
                                        &mut open_unnum_slurs,
                                        &used_num_slurs,
                                    );
                                }
                            }
                        } else {
                            push_voice_with_timed_events(
                                &mut out,
                                segs,
                                m0,
                                score.divisions,
                                losses,
                                &sp.name,
                                Some(st_num),
                                &timed_si,
                                &mut active_clefs[si],
                                &mut acc_states[si],
                                score.learned_first_v47,
                                &mut open_unnum_slurs,
                                &used_num_slurs,
                            );
                            active_keys[si] = acc_states[si].key_fifths;
                        }
                    }
                }
                let barline_right = group_parts
                    .iter()
                    .find_map(|sp| {
                        part_measure_attr(sp, m1).and_then(|a| a.barline_right.as_deref())
                    })
                    .or_else(|| s_attrs.and_then(|a| a.barline_right.as_deref()));
                let next_volta = if m + 1 < n_measures {
                    let nm1 = (m + 2) as u32;
                    group_parts
                        .iter()
                        .find_map(|sp| {
                            part_measure_attr(sp, nm1).and_then(|a| a.volta.as_deref())
                        })
                        .or_else(|| measure_attr(score, nm1).and_then(|a| a.volta.as_deref()))
                } else {
                    None
                };
                let next_has_distinct_volta =
                    next_volta.is_some() && next_volta != open_volta.as_deref();
                let explicit_volta_stop = m_full.and_then(|f| f.volta_stop.as_deref());
                let closing_volta = if let Some(vstop) = explicit_volta_stop {
                    let vnum = open_volta.take().unwrap_or_else(|| "1".to_string());
                    Some((vnum, vstop))
                } else if open_volta.is_some() {
                    if matches!(barline_right, Some("repeat-right" | "repeat-both")) {
                        open_volta.take().map(|v| (v, "stop"))
                    } else if m + 1 == n_measures
                        || next_has_distinct_volta
                        || matches!(barline_right, Some("light-heavy" | "double"))
                    {
                        open_volta.take().map(|v| (v, "discontinue"))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let gp_refs: Vec<&Part> = group_parts.iter().collect();
                let rep_times = repeat_count_for_measure(score, &gp_refs, m1);
                write_right_barline_xml(
                    &mut out,
                    barline_right,
                    closing_volta.as_ref().map(|(v, t)| (v.as_str(), *t)),
                    rep_times,
                );
                out.push_str("    </measure>\n");
            }
            out.push_str("  </part>\n");
        }
    }

    out.push_str("</score-partwise>\n");
    out
}

// ---------------------------------------------------------------------------
// MuseScore 4 (.mscx) rendering + .mscz packing
// ---------------------------------------------------------------------------

/// Tonal pitch class for MuseScore: C=14 in the line of fifths.
fn tpc(step: char, alter: i32) -> i32 {
    crate::pitch::tonal_pitch_class(step, alter)
}

/// Exact circle-of-fifths shift for a `(diatonic, chromatic)` transposition
/// interval (`written -> concert`): since `(4, 7)` is +1 fifth and `(7, 12)`
/// is +1 octave (0 fifths), `7 * chr - 12 * dia` is exact for all intervals.
fn transpose_delta_fifths(dia: i32, chr: i32) -> i32 {
    7 * chr - 12 * dia
}

fn wrap_key_fifths(mut k: i32) -> i32 {
    while k > 7 {
        k -= 12;
    }
    while k < -7 {
        k += 12;
    }
    k
}

fn shift_tpc(tpc_val: i32, delta_fifths: i32) -> i32 {
    let mut v = tpc_val + delta_fifths;
    while v > 33 {
        v -= 12;
    }
    while v < -1 {
        v += 12;
    }
    v
}

fn mscx_duration_type(dur_ticks: i64, divisions: u32) -> (&'static str, u8) {
    let (name, dots, _) = quantize_duration(dur_ticks, divisions);
    (name, dots)
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

pub(crate) fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

pub(crate) fn rat_reduce(num: u128, den: u128) -> (u128, u128) {
    if num == 0 || den == 0 {
        return (0, 1);
    }
    let g = gcd_u128(num, den);
    (num / g, den / g)
}

pub(crate) fn rat_add(a: (u128, u128), b: (u128, u128)) -> (u128, u128) {
    if a.0 == 0 {
        return rat_reduce(b.0, b.1);
    }
    if b.0 == 0 {
        return rat_reduce(a.0, a.1);
    }
    let g = gcd_u128(a.1, b.1);
    let b_scale = b.1 / g;
    let a_scale = a.1 / g;
    let (Some(n1), Some(n2), Some(den)) = (
        a.0.checked_mul(b_scale),
        b.0.checked_mul(a_scale),
        a.1.checked_mul(b_scale),
    ) else {
        return a;
    };
    match n1.checked_add(n2) {
        Some(num) => rat_reduce(num, den),
        None => a,
    }
}

pub(crate) fn rat_sub_sat(a: (u128, u128), b: (u128, u128)) -> (u128, u128) {
    if b.0 == 0 || a.0 == 0 {
        return a;
    }
    let g = gcd_u128(a.1, b.1);
    let b_scale = b.1 / g;
    let a_scale = a.1 / g;
    let (Some(n1), Some(n2), Some(den)) = (
        a.0.checked_mul(b_scale),
        b.0.checked_mul(a_scale),
        a.1.checked_mul(b_scale),
    ) else {
        return (0, 1);
    };
    if n1 <= n2 {
        (0, 1)
    } else {
        rat_reduce(n1 - n2, den)
    }
}

pub(crate) fn rat_gt(a: (u128, u128), b: (u128, u128)) -> bool {
    let g = gcd_u128(a.1, b.1);
    let lhs = a.0.checked_mul(b.1 / g);
    let rhs = b.0.checked_mul(a.1 / g);
    match (lhs, rhs) {
        (Some(l), Some(r)) => l > r,
        _ => (a.0 as f64 / a.1.max(1) as f64) > (b.0 as f64 / b.1.max(1) as f64),
    }
}

fn is_standard_single_bar_meter(beats: u32, beat_type: u32) -> bool {
    matches!(beat_type, 2 | 4 | 8 | 16) && (2..=12).contains(&beats)
}

/// Derive a canonical [`TimeSig`] from chronological positive measure durations
/// expressed as exact rational whole notes (`quarter_beats / 4`).
///
/// Requires genuine modal agreement across `>= 2` measures (ignoring a single
/// leading anacrusis/pickup bar when `>= 2` remaining measures agree on a larger
/// duration, or when exactly 2 measures form `[pickup, standard full bar]`).
/// When only 1 active measure exists (or `[pickup, standard full bar]`), restricts
/// strictly to standard dyadic meters (`beat_type in {2, 4, 8, 16}` and
/// `beats in 2..=12`) so 1-beat anacrusis fragments (e.g. `1/4`, `1/8`, `1/16`)
/// and free-cadenza durations (e.g. `20/4`, `17/16`) are never promoted. Scales
/// denominators `< 4` up to `beat_type = 4`. Returns `None` if no valid meter
/// can be derived with `beat_type in {1, 2, 4, 8, 16, 32}` and `beats in 1..=32`.
pub(crate) fn modal_measure_time_sig(raw_measures: &[(u128, u128)]) -> Option<TimeSig> {
    let measures: Vec<(u128, u128)> = raw_measures
        .iter()
        .filter_map(|&(n, d)| {
            let r = rat_reduce(n, d);
            (r.0 > 0).then_some(r)
        })
        .collect();
    if measures.is_empty() {
        return None;
    }
    let to_time_sig = |(win_num, win_den): (u128, u128)| -> Option<TimeSig> {
        if !matches!(win_den, 1 | 2 | 4 | 8 | 16 | 32) {
            return None;
        }
        let (beats, beat_type) = if win_den < 4 {
            let scale = 4 / win_den;
            (win_num.checked_mul(scale)?, 4u32)
        } else {
            (win_num, win_den as u32)
        };
        if beats == 0 || beats > 32 {
            return None;
        }
        Some(TimeSig {
            beats: beats as u32,
            beat_type,
        })
    };
    let mode_of = |slice: &[(u128, u128)]| -> Option<((u128, u128), usize)> {
        let mut counts: Vec<((u128, u128), usize, usize)> = Vec::new();
        for (idx, &dur) in slice.iter().enumerate() {
            if let Some(entry) = counts.iter_mut().find(|e| e.0 == dur) {
                entry.1 += 1;
            } else {
                counts.push((dur, 1, idx));
            }
        }
        counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)))
            .map(|(dur, cnt, _)| (dur, cnt))
    };
    if measures.len() == 1 {
        let ts = to_time_sig(measures[0])?;
        return is_standard_single_bar_meter(ts.beats, ts.beat_type).then_some(ts);
    }
    if measures.len() == 2 {
        if measures[0] == measures[1] {
            return to_time_sig(measures[0]);
        }
        if rat_gt(measures[1], measures[0]) {
            let ts = to_time_sig(measures[1])?;
            return is_standard_single_bar_meter(ts.beats, ts.beat_type).then_some(ts);
        }
        return None;
    }
    let winner = if measures[0] != measures[1] {
        let (rest_dur, rest_cnt) = mode_of(&measures[1..])?;
        if rest_cnt >= 2 && rat_gt(rest_dur, measures[0]) {
            rest_dur
        } else {
            let (d, cnt) = mode_of(&measures)?;
            if cnt < 2 {
                return None;
            }
            d
        }
    } else {
        let (d, cnt) = mode_of(&measures)?;
        if cnt < 2 {
            return None;
        }
        d
    };
    to_time_sig(winner)
}

/// Exact reduced rational fraction of a whole note (`1/1` = whole, `1/4` = quarter).
/// Used by `to_mscx()` to enforce MuseScore 4's exact measure-tick invariant
/// (`Score::sanityCheckLocal()`, error `[2009] Incomplete measure`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MscxFrac {
    num: i128,
    den: i128,
}

impl MscxFrac {
    const ZERO: Self = Self { num: 0, den: 1 };

    fn new(mut num: i128, mut den: i128) -> Self {
        if den == 0 {
            return Self::ZERO;
        }
        if den < 0 {
            num = -num;
            den = -den;
        }
        if num == 0 {
            return Self::ZERO;
        }
        let g = gcd_i128(num, den);
        Self {
            num: num / g,
            den: den / g,
        }
    }

    fn is_zero(self) -> bool {
        self.num == 0
    }

    fn is_positive(self) -> bool {
        self.num > 0
    }

    fn add(self, other: Self) -> Self {
        Self::new(
            self.num
                .saturating_mul(other.den)
                .saturating_add(other.num.saturating_mul(self.den)),
            self.den.saturating_mul(other.den),
        )
    }

    fn sub(self, other: Self) -> Self {
        Self::new(
            self.num
                .saturating_mul(other.den)
                .saturating_sub(other.num.saturating_mul(self.den)),
            self.den.saturating_mul(other.den),
        )
    }

    fn mul_u32(self, k: u32) -> Self {
        Self::new(self.num.saturating_mul(k as i128), self.den)
    }

    fn div_u32(self, k: u32) -> Self {
        if k == 0 {
            return Self::ZERO;
        }
        Self::new(self.num, self.den.saturating_mul(k as i128))
    }

    /// True when `den` is a power of two `<= 128` (exact MuseScore standard rest grid).
    fn is_dyadic_le_128(self) -> bool {
        self.den > 0 && self.den <= 128 && (self.den & (self.den - 1)) == 0
    }
}

impl Ord for MscxFrac {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let lhs = self.num.saturating_mul(other.den);
        let rhs = other.num.saturating_mul(self.den);
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for MscxFrac {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact whole-note fraction of a MuseScore `<durationType>` + `<dots>`.
fn mscx_type_frac(name: &str, dots: u8) -> MscxFrac {
    let (bnum, bden): (i128, i128) = match name {
        "maxima" => (8, 1),
        "long" => (4, 1),
        "breve" => (2, 1),
        "whole" => (1, 1),
        "half" => (1, 2),
        "quarter" => (1, 4),
        "eighth" => (1, 8),
        "16th" => (1, 16),
        "32nd" => (1, 32),
        "64th" => (1, 64),
        "128th" => (1, 128),
        "256th" => (1, 256),
        _ => (1, 64),
    };
    let d = dots.min(3);
    let mult_num = (1i128 << (d + 1)) - 1;
    let mult_den = 1i128 << d;
    MscxFrac::new(bnum * mult_num, bden * mult_den)
}

/// Ensure a `(durationType, dots)` pair stays on the exact `1/128` dyadic grid
/// so any remaining measure space is always decomposable into standard rests.
fn mscx_clamp_dots_grid(name: &'static str, mut dots: u8) -> (&'static str, u8, MscxFrac) {
    dots = dots.min(3);
    while dots > 0 && !mscx_type_frac(name, dots).is_dyadic_le_128() {
        dots -= 1;
    }
    let f = mscx_type_frac(name, dots);
    if f.is_dyadic_le_128() {
        (name, dots, f)
    } else {
        ("128th", 0, MscxFrac::new(1, 128))
    }
}

/// Exact undotted MuseScore `<baseNote>` name for a whole-note fraction, if any.
fn mscx_undotted_base_from_frac(f: MscxFrac) -> Option<&'static str> {
    match (f.num, f.den) {
        (8, 1) => Some("maxima"),
        (4, 1) => Some("long"),
        (2, 1) => Some("breve"),
        (1, 1) => Some("whole"),
        (1, 2) => Some("half"),
        (1, 4) => Some("quarter"),
        (1, 8) => Some("eighth"),
        (1, 16) => Some("16th"),
        (1, 32) => Some("32nd"),
        (1, 64) => Some("64th"),
        (1, 128) => Some("128th"),
        _ => None,
    }
}

/// Snap a positive fraction to the nearest positive multiple of `1/128`
/// (only used for irregular `<Measure len="N/D">` whose denominator is non-dyadic).
fn mscx_snap_dyadic_128(f: MscxFrac) -> MscxFrac {
    if f.is_dyadic_le_128() && f.is_positive() {
        return f;
    }
    let units = ((f.num.saturating_mul(128) + f.den / 2) / f.den.max(1)).max(1);
    MscxFrac::new(units, 128)
}

/// Largest standard MuseScore `(durationType, dots, frac)` with `frac <= max_frac`
/// on the `1/128` grid (for clamping overflowing trailing events inside a measure).
fn mscx_largest_fit_duration(max_frac: MscxFrac) -> Option<(&'static str, u8, MscxFrac)> {
    const NAMES: [&str; 11] = [
        "maxima", "long", "breve", "whole", "half", "quarter", "eighth", "16th", "32nd", "64th",
        "128th",
    ];
    let mut best: Option<(&'static str, u8, MscxFrac)> = None;
    for name in NAMES {
        for dots in 0u8..=3 {
            let f = mscx_type_frac(name, dots);
            if !f.is_dyadic_le_128() || f > max_frac {
                continue;
            }
            match best {
                None => best = Some((name, dots, f)),
                Some((_, bd, bf)) => {
                    if f > bf || (f == bf && dots < bd) {
                        best = Some((name, dots, f));
                    }
                }
            }
        }
    }
    best
}

/// Decompose a positive dyadic fraction (`den <= 128`) into standard MuseScore
/// `<Rest>` durations summing **exactly** to `rem`.
fn mscx_decompose_rests(mut rem: MscxFrac) -> Vec<(&'static str, u8)> {
    const TABLE: [(&str, u8); 12] = [
        ("breve", 0),
        ("whole", 0),
        ("half", 1),
        ("half", 0),
        ("quarter", 1),
        ("quarter", 0),
        ("eighth", 1),
        ("eighth", 0),
        ("16th", 0),
        ("32nd", 0),
        ("64th", 0),
        ("128th", 0),
    ];
    let mut out = Vec::new();
    let mut guard = 0usize;
    while rem.is_positive() && guard < 32 {
        guard += 1;
        let mut matched = false;
        for &(name, dots) in &TABLE {
            let f = mscx_type_frac(name, dots);
            if f <= rem {
                out.push((name, dots));
                rem = rem.sub(f);
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
    out
}

/// A mathematically complete `<Tuplet>` span verified before emission:
/// `sum(written_fracs) == actual * base_frac`, so its musical duration
/// `actual_frac == normal * base_frac` is guaranteed dyadic.
#[derive(Debug, Clone, Copy)]
struct PlannedMscxTuplet {
    end_idx: usize,
    actual: u32,
    normal: u32,
    base_name: &'static str,
    actual_frac: MscxFrac,
}

/// Pre-plan valid `<Tuplet>` spans across a voice's items in one measure.
/// Any incomplete/degenerate tuplet run whose written durations do not sum to
/// an exact `actual * baseNote` is intentionally NOT planned (so its items are
/// emitted as plain notes/rests, never triggering MuseScore 4 `[2009]` errors).
fn plan_mscx_tuplets(
    items: &[MscxItem<'_>],
    divisions: u32,
    mlen: i64,
) -> std::collections::BTreeMap<usize, PlannedMscxTuplet> {
    let mut planned = std::collections::BTreeMap::new();
    let mut ii = 0usize;
    while ii < items.len() {
        let item = &items[ii];
        let is_measure_rest =
            item.is_rest && !item.grace && items.len() == 1 && item.dur_ticks == mlen;
        if item.grace || is_measure_rest {
            ii += 1;
            continue;
        }
        let Some((_, _, _, actual, normal)) = resolve_mscx_tuplet(item, divisions) else {
            ii += 1;
            continue;
        };
        if actual == 0 || normal == 0 {
            ii += 1;
            continue;
        }
        let mut acc_frac = MscxFrac::ZERO;
        let mut min_note_frac: Option<MscxFrac> = None;
        let mut count = 0usize;
        let mut matched: Option<(usize, &'static str, MscxFrac)> = None;
        for (j, next_item) in items.iter().enumerate().skip(ii) {
            if next_item.grace {
                continue;
            }
            let Some((nn_name, nn_dots, _, na, nn)) = resolve_mscx_tuplet(next_item, divisions)
            else {
                break;
            };
            if (na, nn) != (actual, normal) {
                break;
            }
            let (_, _, wf) = mscx_clamp_dots_grid(nn_name, nn_dots);
            acc_frac = acc_frac.add(wf);
            min_note_frac = Some(match min_note_frac {
                Some(m) if wf >= m => m,
                _ => wf,
            });
            count += 1;
            let cand_unit = acc_frac.div_u32(actual);
            if let Some(base_name) = mscx_undotted_base_from_frac(cand_unit) {
                let actual_frac = cand_unit.mul_u32(normal);
                if actual_frac.is_dyadic_le_128() && actual_frac.is_positive() {
                    let is_subdivision_only =
                        count < actual as usize && min_note_frac.is_some_and(|m| cand_unit < m);
                    if count >= 2 && !is_subdivision_only {
                        matched = Some((j, base_name, actual_frac));
                        break;
                    } else {
                        // Keep scanning in case a full multi-note tuplet follows
                        // (e.g. 4:3, 6:4, 8:6), while retaining this valid span as fallback.
                        matched = Some((j, base_name, actual_frac));
                    }
                }
            }
        }
        if let Some((end_idx, base_name, actual_frac)) = matched {
            planned.insert(
                ii,
                PlannedMscxTuplet {
                    end_idx,
                    actual,
                    normal,
                    base_name,
                    actual_frac,
                },
            );
            ii = end_idx + 1;
        } else {
            // Incomplete / degenerate tuplet: unwrap `items[ii]` as plain event.
            ii += 1;
        }
    }
    planned
}

/// Write a MuseScore 4 `<location>` element from a measure delta and a
/// tick offset delta directly into `out` (fractions are relative to one whole
/// note = 4 * divisions).
fn write_mscx_location_xml(out: &mut String, indent: &str, dm: i64, df_ticks: i64, divisions: u32) {
    let _ = writeln!(out, "{indent}<location>");
    if dm != 0 {
        let _ = writeln!(out, "{indent}  <measures>{dm}</measures>");
    }
    if df_ticks != 0 {
        let whole = (divisions as i64 * 4).max(1);
        let g = gcd_i64(df_ticks, whole);
        let num = df_ticks / g;
        let den = whole / g;
        let _ = writeln!(out, "{indent}  <fractions>{num}/{den}</fractions>");
    }
    let _ = writeln!(out, "{indent}  </location>");
}

/// Map MusicXML-style `(sign, line, octave_change)` to a MuseScore 4 clef type.
fn mscx_clef_type(sign: char, line: u32, octave_change: Option<i32>) -> &'static str {
    match (sign, line, octave_change.unwrap_or(0)) {
        ('G', 2, -1) => "G8vb",
        ('G', 2, 1) => "G8va",
        ('G', 2, -2) => "G15mb",
        ('G', 2, 2) => "G15ma",
        ('G', 1, _) => "G1",
        ('G', _, _) => "G",
        ('F', 4, -1) => "F8vb",
        ('F', 4, 1) => "F8va",
        ('F', 4, -2) => "F15mb",
        ('F', 4, 2) => "F15ma",
        ('F', 3, _) => "F3",
        ('F', 5, _) => "F5",
        ('F', _, _) => "F",
        ('C', 1, _) => "C1",
        ('C', 2, _) => "C2",
        ('C', 3, _) => "C3",
        ('C', 4, _) => "C4",
        ('C', 5, _) => "C5",
        ('C', _, _) => "C3",
        ('p' | 'P' | 'X', _, _) => "PERC",
        ('T', _, _) => "TAB",
        _ => "G",
    }
}

/// One grouped voice item (a rest or a chord of 1+ simultaneous notes) in a
/// measure, with its tick offset from the start of that measure.
struct MscxItem<'a> {
    off_ticks: i64,
    dur_ticks: i64,
    is_rest: bool,
    grace: bool,
    forward: bool,
    members: Vec<&'a Segment>,
}

fn group_voice_items(segs: &[Segment]) -> Vec<MscxItem<'_>> {
    let mut items = Vec::new();
    let mut off = 0i64;
    let mut k = 0;
    while k < segs.len() {
        let head = &segs[k];
        if head.note.rest {
            let dur = if head.note.grace { 0 } else { head.dur_ticks };
            items.push(MscxItem {
                off_ticks: off,
                dur_ticks: if head.note.grace {
                    head.note.dur_ticks
                } else {
                    head.dur_ticks
                },
                is_rest: true,
                grace: head.note.grace,
                forward: head.forward,
                members: vec![head],
            });
            off += dur;
            k += 1;
            continue;
        }
        let mut run: Vec<&Segment> = vec![head];
        while k + run.len() < segs.len() && segs[k + run.len()].chord {
            run.push(&segs[k + run.len()]);
        }
        let is_grace = run.iter().any(|s| s.note.grace);
        let dur_display = if is_grace {
            head.note.dur_ticks
        } else {
            head.dur_ticks
        };
        let advance = if is_grace { 0 } else { head.dur_ticks };
        items.push(MscxItem {
            off_ticks: off,
            dur_ticks: dur_display,
            is_rest: false,
            grace: is_grace,
            forward: false,
            members: run,
        });
        off += advance;
        k += items.last().unwrap().members.len();
    }
    items
}

/// Resolve the tuplet ratio and written base duration for one `MscxItem`
/// strictly from explicit `NoteInput.tuplet` metadata (`None` otherwise).
fn resolve_mscx_tuplet(
    item: &MscxItem<'_>,
    divisions: u32,
) -> Option<(&'static str, u8, i64, u32, u32)> {
    if let Some((actual, normal)) = item.members.iter().find_map(|s| s.note.tuplet) {
        if actual > 0 && normal > 0 {
            let written_est = ((item.dur_ticks as i128 * actual as i128 + normal as i128 / 2)
                / normal as i128)
                .clamp(0, i64::MAX as i128) as i64;
            let (name, dots, base_ticks) = quantize_duration(written_est, divisions);
            return Some((name, dots, base_ticks, actual, normal));
        }
    }
    None
}

/// Render a MuseScore 4 native `.mscx` document (`version="4.20"`).
///
/// One `<Part id="N">` + `<Staff id="N">` per part, one `<Measure>` per bar,
/// one `<voice>` per voice. Emits `<Instrument>`, `<Clef>`, `<KeySig>`
/// (`<concertKey>`), `<TimeSig>`, `<Chord>`/`<Note>`/`<pitch>`/`<tpc>`,
/// `<Rest>`, `<appoggiatura/>` grace chords, `<Spanner type="Tie">`,
/// `<Spanner type="Slur">`, `<Spanner type="HairPin">`, `<Dynamic>`,
/// `<Articulation>`, `<Fermata>`, `<Lyrics>`, and `<BarLine>` /
/// `<startRepeat/>` / `<endRepeat>`.
fn write_mscx_instrument_change_xml(
    out: &mut String,
    part_name: &str,
    inst_change_name: Option<&str>,
    transpose: Option<(i32, i32)>,
) {
    let spec_opt = inst_change_name.and_then(instrument::match_instrument);
    let inst_name = inst_change_name
        .or_else(|| spec_opt.map(|s| s.canonical_name))
        .unwrap_or(part_name);
    let tr = transpose
        .map(|t| resolve_transpose_components(Some(t), None).unwrap_or((0, 0, None, 0, 0)))
        .or_else(|| {
            spec_opt.and_then(|s| {
                resolve_transpose_components(
                    Some((s.transpose.diatonic, s.transpose.chromatic)),
                    (s.transpose.octave_change != 0).then_some(s.transpose.octave_change),
                )
            })
        });
    out.push_str("          <InstrumentChange>\n");
    out.push_str("            <Instrument>\n");
    out.push_str("              <longName>");
    write_escaped_xml(out, inst_name);
    out.push_str("</longName>\n");
    if let Some(s) = spec_opt {
        out.push_str("              <shortName>");
        write_escaped_xml(out, s.short_name);
        out.push_str("</shortName>\n");
        out.push_str("              <instrumentId>");
        write_escaped_xml(out, s.musicxml_sound);
        out.push_str("</instrumentId>\n");
    }
    if let Some((_, _, _, total_dia, total_chr)) = tr {
        let _ = writeln!(
            out,
            "              <transposeDiatonic>{total_dia}</transposeDiatonic>"
        );
        let _ = writeln!(
            out,
            "              <transposeChromatic>{total_chr}</transposeChromatic>"
        );
    }
    let prog0 = spec_opt
        .filter(|s| !s.is_unpitched)
        .map(|s| s.midi_program.saturating_sub(1).min(127))
        .unwrap_or(0);
    out.push_str("              <Channel>\n");
    let _ = writeln!(out, "                <program value=\"{prog0}\"/>");
    out.push_str("                <synti>Fluid</synti>\n");
    out.push_str("                </Channel>\n");
    out.push_str("              </Instrument>\n");
    out.push_str("            <text>To ");
    write_escaped_xml(out, inst_name);
    out.push_str("</text>\n");
    out.push_str("            </InstrumentChange>\n");
}

fn write_mscx_meta_tag(out: &mut String, name: &str, value: &str) {
    let _ = write!(out, "    <metaTag name=\"{name}\">");
    write_escaped_xml(out, value);
    out.push_str("</metaTag>\n");
}

fn write_mscx_vbox_text(out: &mut String, style: &str, value: &str) {
    out.push_str("        <Text>\n");
    let _ = writeln!(out, "          <style>{style}</style>");
    out.push_str("          <text>");
    write_escaped_xml(out, value);
    out.push_str("</text>\n");
    out.push_str("          </Text>\n");
}

fn write_mscx_timesig_xml(out: &mut String, sig: (u32, u32), m_full: Option<&FullMeasureExt>) {
    out.push_str("          <TimeSig>\n");
    if let Some(mf) = m_full {
        match mf.time_symbol.as_deref() {
            Some("common") => out.push_str("            <subtype>1</subtype>\n"),
            Some("cut") => out.push_str("            <subtype>2</subtype>\n"),
            Some("hidden") => out.push_str("            <visible>0</visible>\n"),
            _ => {}
        }
        if let Some(expr) = mf.time_beats_expr.as_deref().filter(|s| !s.is_empty()) {
            out.push_str("            <textN>");
            write_escaped_xml(out, expr);
            out.push_str("</textN>\n");
        }
    }
    let _ = writeln!(out, "            <sigN>{}</sigN>", sig.0);
    let _ = writeln!(out, "            <sigD>{}</sigD>", sig.1);
    out.push_str("            </TimeSig>\n");
}

fn write_mscx_navigation_xml(out: &mut String, nav: &str) {
    enum Nav<'a> {
        Marker {
            subtype: &'a str,
            style: &'a str,
            text: &'a str,
            label: &'a str,
        },
        Jump {
            subtype: &'a str,
            text: &'a str,
            jump_to: &'a str,
            play_until: &'a str,
            continue_at: Option<&'a str>,
        },
    }
    let item = match nav {
        "Segno" => Nav::Marker {
            subtype: "segno",
            style: "Repeat Text Left",
            text: "<sym>segno</sym>",
            label: "segno",
        },
        "segno-double" => Nav::Marker {
            subtype: "varsegno",
            style: "Repeat Text Left",
            text: "<sym>segnoSerpent2</sym>",
            label: "varsegno",
        },
        "Coda" => Nav::Marker {
            subtype: "coda",
            style: "Repeat Text Left",
            text: "<sym>coda</sym>",
            label: "coda",
        },
        "coda-double" => Nav::Marker {
            subtype: "varcoda",
            style: "Repeat Text Left",
            text: "<sym>codaSquare</sym>",
            label: "varcoda",
        },
        "Fine" => Nav::Marker {
            subtype: "fine",
            style: "Repeat Text Right",
            text: "Fine",
            label: "fine",
        },
        "nav-to-coda" => Nav::Marker {
            subtype: "codab",
            style: "Repeat Text Right",
            text: "To Coda",
            label: "codab",
        },
        "nav-to-double-coda" => Nav::Marker {
            subtype: "varcoda",
            style: "Repeat Text Right",
            text: "To Double Coda",
            label: "varcoda",
        },
        "D.C." => Nav::Jump {
            subtype: "dc",
            text: "D.C.",
            jump_to: "start",
            play_until: "end",
            continue_at: None,
        },
        "D.S." => Nav::Jump {
            subtype: "ds",
            text: "D.S.",
            jump_to: "segno",
            play_until: "end",
            continue_at: None,
        },
        "nav-dc-al-fine" => Nav::Jump {
            subtype: "dcAlFine",
            text: "D.C. al Fine",
            jump_to: "start",
            play_until: "fine",
            continue_at: None,
        },
        "nav-dc-al-coda" => Nav::Jump {
            subtype: "dcAlCoda",
            text: "D.C. al Coda",
            jump_to: "start",
            play_until: "coda",
            continue_at: Some("codab"),
        },
        "nav-ds-al-fine" => Nav::Jump {
            subtype: "dsAlFine",
            text: "D.S. al Fine",
            jump_to: "segno",
            play_until: "fine",
            continue_at: None,
        },
        "nav-ds-al-coda" => Nav::Jump {
            subtype: "dsAlCoda",
            text: "D.S. al Coda",
            jump_to: "segno",
            play_until: "coda",
            continue_at: Some("codab"),
        },
        "nav-dss-al-fine" => Nav::Jump {
            subtype: "dsAlFine",
            text: "D.S.S. al Fine",
            jump_to: "varsegno",
            play_until: "fine",
            continue_at: None,
        },
        "nav-dss-al-coda" => Nav::Jump {
            subtype: "dsAlCoda",
            text: "D.S.S. al Coda",
            jump_to: "varsegno",
            play_until: "coda",
            continue_at: Some("codab"),
        },
        "nav-ds-al-double-coda" => Nav::Jump {
            subtype: "dsAlCoda",
            text: "D.S. al Double Coda",
            jump_to: "segno",
            play_until: "varcoda",
            continue_at: Some("varcoda"),
        },
        _ => return,
    };
    match item {
        Nav::Marker {
            subtype,
            style,
            text,
            label,
        } => {
            out.push_str("        <Marker>\n");
            let _ = writeln!(out, "          <subtype>{subtype}</subtype>");
            let _ = writeln!(out, "          <style>{style}</style>");
            let _ = writeln!(out, "          <text>{text}</text>");
            let _ = writeln!(out, "          <label>{label}</label>");
            out.push_str("          </Marker>\n");
        }
        Nav::Jump {
            subtype,
            text,
            jump_to,
            play_until,
            continue_at,
        } => {
            out.push_str("        <Jump>\n");
            let _ = writeln!(out, "          <subtype>{subtype}</subtype>");
            out.push_str("          <style>Repeat Text Right</style>\n");
            out.push_str("          <text>");
            write_escaped_xml(out, text);
            out.push_str("</text>\n");
            let _ = writeln!(out, "          <jumpTo>{jump_to}</jumpTo>");
            let _ = writeln!(out, "          <playUntil>{play_until}</playUntil>");
            if let Some(ca) = continue_at {
                let _ = writeln!(out, "          <continueAt>{ca}</continueAt>");
            }
            out.push_str("          </Jump>\n");
        }
    }
}

fn mscx_notehead_group(raw: &str) -> Option<&str> {
    let s = raw.strip_prefix("nh-").unwrap_or(raw);
    match s {
        "" | "normal" => None,
        "none" => Some("__none__"),
        "x" | "cross" => Some("cross"),
        "slash" => Some("slash"),
        "diamond" => Some("diamond"),
        "triangle" => Some("triangle-up"),
        "inverted triangle" | "inv-triangle" => Some("triangle-down"),
        "circle-x" => Some("xcircle"),
        "slashed" => Some("slashed1"),
        "circled" => Some("circled"),
        "square" => Some("do"),
        "plus" | "mi" | "fa" | "la" | "ti" | "do" | "re" | "sol" => Some(s),
        other => Some(other),
    }
}

fn mscx_tremolo_subtype(art: &str) -> Option<&'static str> {
    match art {
        "tremolo-1" => Some("r8"),
        "tremolo-2" => Some("r16"),
        "tremolo-3" | "art-tremolo" => Some("r32"),
        "tremolo-4" => Some("r64"),
        "tremolo-unmeasured" | "tremolo-buzz" => Some("buzzroll"),
        "tremolo-2n-1" => Some("c8"),
        "tremolo-2n-2" => Some("c16"),
        "tremolo-2n" | "tremolo-2n-3" => Some("c32"),
        "tremolo-2n-4" => Some("c64"),
        "tremolo-2n-unmeasured" => Some("buzzroll"),
        _ => None,
    }
}

fn mscx_arpeggio_subtype(art: &str) -> Option<u8> {
    match art {
        "art-arpeggiate" | "arp-xstaff" => Some(0),
        "arp-up" => Some(1),
        "arp-down" => Some(2),
        "arp-non" | "arp-non-top" | "arp-non-bot" => Some(3),
        _ => None,
    }
}

fn mscx_fermata_subtype(art: &str) -> Option<&'static str> {
    match art {
        "fermata" => Some("fermataAbove"),
        "fermata-inv" => Some("fermataBelow"),
        "fermata-angled" => Some("fermataShortAbove"),
        "fermata-angled-inv" => Some("fermataShortBelow"),
        "fermata-square" => Some("fermataLongAbove"),
        "fermata-square-inv" => Some("fermataLongBelow"),
        _ => None,
    }
}

fn write_mscx_note_accidental_xml(
    out: &mut String,
    seg: &Segment,
    acc_state: &mut MeasureAccState,
    staff_unpitched: bool,
) {
    let full = seg.note.full.as_deref();
    let micro_acc = full.and_then(|f| match f.microtone.as_deref() {
        Some("q#") => Some("accidentalQuarterToneSharpStein"),
        Some("qb") => Some("accidentalQuarterToneFlatStein"),
        Some("3q#") => Some("accidentalThreeQuarterTonesSharpStein"),
        Some("3qb") => Some("accidentalThreeQuarterTonesFlatZimmermann"),
        Some("a1-up") => Some("accidentalSharpOneArrowUp"),
        Some("a1-dn") => Some("accidentalSharpOneArrowDown"),
        Some("a-1-up") => Some("accidentalFlatOneArrowUp"),
        Some("a-1-dn") => Some("accidentalFlatOneArrowDown"),
        Some("a0-up") => Some("accidentalNaturalOneArrowUp"),
        Some("a0-dn") => Some("accidentalNaturalOneArrowDown"),
        Some("a2-up") => Some("accidentalDoubleSharpOneArrowUp"),
        Some("a2-dn") => Some("accidentalDoubleSharpOneArrowDown"),
        Some("a-2-up") => Some("accidentalDoubleFlatOneArrowUp"),
        Some("a-2-dn") => Some("accidentalDoubleFlatOneArrowDown"),
        _ => None,
    });
    let compound_acc = full.and_then(|f| match f.acc_compound.as_deref() {
        Some("natural-sharp" | "a0#") => Some("accidentalNaturalSharp"),
        Some("natural-flat" | "a0b") => Some("accidentalNaturalFlat"),
        _ => None,
    });
    let caut = full.is_some_and(|f| f.acc_cautionary);
    let paren = full.is_some_and(|f| f.acc_parentheses);
    let bracket = full.is_some_and(|f| f.acc_bracket);
    let editorial = seg
        .note
        .articulations
        .iter()
        .any(|a| a == "acc-edit" || a == "acc-ficta");
    let exp_nat = full.is_some_and(|f| f.explicit_natural);
    let is_tied_cont = seg.tie_in || seg.note.tie_stop;
    let has_explicit = caut
        || paren
        || bracket
        || editorial
        || exp_nat
        || compound_acc.is_some()
        || micro_acc.is_some();
    let expected = acc_state.current_alter(seg.note.step, seg.note.octave);
    let acc_sub = if staff_unpitched && !has_explicit {
        None
    } else {
        compound_acc.or(micro_acc).or({
            if exp_nat && seg.note.alter == 0 {
                Some("accidentalNatural")
            } else if caut
                || paren
                || bracket
                || editorial
                || (seg.note.alter != expected && !is_tied_cont)
            {
                match seg.note.alter {
                    0 => Some("accidentalNatural"),
                    1 => Some("accidentalSharp"),
                    -1 => Some("accidentalFlat"),
                    2 => Some("accidentalDoubleSharp"),
                    -2 => Some("accidentalDoubleFlat"),
                    _ => None,
                }
            } else {
                None
            }
        })
    };
    acc_state.record(seg.note.step, seg.note.octave, seg.note.alter);
    if let Some(sub) = acc_sub {
        out.push_str("              <Accidental>\n");
        if bracket {
            out.push_str("                <bracket>1</bracket>\n");
        } else if paren {
            out.push_str("                <bracket>2</bracket>\n");
        }
        if caut {
            out.push_str("                <role>1</role>\n");
        }
        let _ = writeln!(out, "                <subtype>{sub}</subtype>");
        out.push_str("                </Accidental>\n");
    }
}

#[derive(Clone)]
enum MscxSpannerKind {
    HairPinStart {
        subtype: u8,
        niente: bool,
        line_type: Option<&'static str>,
    },
    HairPinStop,
    OttavaStart {
        subtype: String,
    },
    OttavaStop,
    PedalStart {
        is_line: bool,
        is_half: bool,
    },
    PedalStop,
}

fn write_mscx_spanner_event(
    out: &mut String,
    kind: &MscxSpannerKind,
    dm: i64,
    df: i64,
    divisions: u32,
) {
    match kind {
        MscxSpannerKind::HairPinStart {
            subtype,
            niente,
            line_type,
        } => {
            out.push_str("          <Spanner type=\"HairPin\">\n");
            out.push_str("            <HairPin>\n");
            let _ = writeln!(out, "              <subtype>{subtype}</subtype>");
            if *niente {
                out.push_str("              <niente>1</niente>\n");
            }
            if let Some(lt) = line_type {
                let _ = writeln!(out, "              <lineStyle>{lt}</lineStyle>");
            }
            out.push_str("              </HairPin>\n");
            out.push_str("            <next>\n");
            write_mscx_location_xml(out, "              ", dm, df, divisions);
            out.push_str("              </next>\n");
            out.push_str("            </Spanner>\n");
        }
        MscxSpannerKind::HairPinStop => {
            out.push_str("          <Spanner type=\"HairPin\">\n");
            out.push_str("            <prev>\n");
            write_mscx_location_xml(out, "              ", dm, df, divisions);
            out.push_str("              </prev>\n");
            out.push_str("            </Spanner>\n");
        }
        MscxSpannerKind::OttavaStart { subtype } => {
            out.push_str("          <Spanner type=\"Ottava\">\n");
            out.push_str("            <Ottava>\n");
            out.push_str("              <subtype>");
            write_escaped_xml(out, subtype);
            out.push_str("</subtype>\n");
            out.push_str("              </Ottava>\n");
            out.push_str("            <next>\n");
            write_mscx_location_xml(out, "              ", dm, df, divisions);
            out.push_str("              </next>\n");
            out.push_str("            </Spanner>\n");
        }
        MscxSpannerKind::OttavaStop => {
            out.push_str("          <Spanner type=\"Ottava\">\n");
            out.push_str("            <prev>\n");
            write_mscx_location_xml(out, "              ", dm, df, divisions);
            out.push_str("              </prev>\n");
            out.push_str("            </Spanner>\n");
        }
        MscxSpannerKind::PedalStart { is_line, is_half } => {
            out.push_str("          <Spanner type=\"Pedal\">\n");
            out.push_str("            <Pedal>\n");
            out.push_str("              <endHookType>1</endHookType>\n");
            if *is_line {
                out.push_str("              <beginHookType>1</beginHookType>\n");
                out.push_str("              <lineVisible>1</lineVisible>\n");
            } else {
                if *is_half {
                    out.push_str("              <beginText>½&lt;sym&gt;keyboardPedalPed&lt;/sym&gt;</beginText>\n");
                } else {
                    out.push_str("              <beginText>&lt;sym&gt;keyboardPedalPed&lt;/sym&gt;</beginText>\n");
                }
                out.push_str("              <continueText>(&lt;sym&gt;keyboardPedalPed&lt;/sym&gt;)</continueText>\n");
                out.push_str(
                    "              <endText>&lt;sym&gt;keyboardPedalUp&lt;/sym&gt;</endText>\n",
                );
            }
            out.push_str("              </Pedal>\n");
            out.push_str("            <next>\n");
            write_mscx_location_xml(out, "              ", dm, df, divisions);
            out.push_str("              </next>\n");
            out.push_str("            </Spanner>\n");
        }
        MscxSpannerKind::PedalStop => {
            out.push_str("          <Spanner type=\"Pedal\">\n");
            out.push_str("            <prev>\n");
            write_mscx_location_xml(out, "              ", dm, df, divisions);
            out.push_str("              </prev>\n");
            out.push_str("            </Spanner>\n");
        }
    }
}

fn write_mscx_extra_event(out: &mut String, kind: &str, val: &str) {
    match kind {
        "tempo_v5" => {
            let toks: Vec<&str> = val.split_whitespace().collect();
            if let Ok(parsed) = v5_canon::parse_tempo_v5_tokens(&toks, true) {
                v5_canon::write_tempo_v5_mscx(out, &parsed);
            }
        }
        "tempo" => {
            if let Some((unit, dots, pm_str, q_bpm, trailing)) = parse_metronome_tempo(val) {
                let bps = q_bpm / 60.0;
                let bps_raw = format!("{bps:.5}");
                let bps_str = bps_raw.trim_end_matches('0').trim_end_matches('.');
                let met_sym = match unit {
                    "long" | "breve" => "metNoteDoubleWhole",
                    "whole" => "metNoteWhole",
                    "half" => "metNoteHalfUp",
                    "quarter" => "metNoteQuarterUp",
                    "eighth" => "metNote8thUp",
                    "16th" => "metNote16thUp",
                    "32nd" => "metNote32ndUp",
                    "64th" => "metNote64thUp",
                    "128th" => "metNote128thUp",
                    _ => "metNoteQuarterUp",
                };
                out.push_str("          <Tempo>\n");
                let _ = writeln!(out, "            <tempo>{bps_str}</tempo>");
                out.push_str("            <followText>1</followText>\n");
                out.push_str("            <text>");
                if let Some(tr) = trailing {
                    write_escaped_xml(out, tr);
                    out.push(' ');
                }
                let _ = write!(out, "<sym>{met_sym}</sym>");
                for _ in 0..dots {
                    out.push_str("<sym>metAugmentationDot</sym>");
                }
                out.push_str(" = ");
                write_escaped_xml(out, pm_str);
                out.push_str("</text>\n            </Tempo>\n");
            } else {
                out.push_str("          <Tempo>\n            <text>");
                write_escaped_xml(out, val);
                out.push_str("</text>\n            </Tempo>\n");
            }
        }
        "reh" => {
            let (frame_type, text) = if let Some(t) = val.strip_prefix("box:") {
                (Some(1), t)
            } else if let Some(t) = val.strip_prefix("circle:") {
                (Some(2), t)
            } else if let Some(t) = val.strip_prefix("bracket:") {
                (Some(1), t)
            } else {
                (None, val)
            };
            out.push_str("          <RehearsalMark>\n");
            if let Some(ft) = frame_type {
                let _ = writeln!(out, "            <frameType>{ft}</frameType>");
            }
            out.push_str("            <text>");
            write_escaped_xml(out, text);
            out.push_str("</text>\n            </RehearsalMark>\n");
        }
        "dynamic" => {
            let sub = val.strip_prefix("dyn-").unwrap_or(val);
            out.push_str("          <Dynamic>\n            <subtype>");
            write_escaped_xml(out, sub);
            out.push_str("</subtype>\n            </Dynamic>\n");
        }
        "dir" => {
            out.push_str("          <StaffText>\n            <text>");
            write_escaped_xml(out, val);
            out.push_str("</text>\n            </StaffText>\n");
        }
        _ => {}
    }
}

/// Opt-in visual uncertainty level for annotated `.mscx` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UncertaintyLevel {
    Amber,
    Red,
}

impl UncertaintyLevel {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "amber" => Some(Self::Amber),
            "red" => Some(Self::Red),
            _ => None,
        }
    }

    pub fn rgb(self) -> (u8, u8, u8) {
        match self {
            Self::Amber => (217, 119, 6), // #D97706
            Self::Red => (234, 88, 12),   // #EA580C
        }
    }
}

/// One opt-in measure uncertainty annotation targeting `(part_index, measure_list_index)`.
///
/// For [`to_mscx_annotated`], `part_index` is the 0-based `score.parts` staff index.
/// For `wasm::compile_musicxml_to_mscz_annotated`, `part_index` is the 0-based
/// MusicXML `<part>` ordinal (`flatPartIndex`), expanded to every matching staff.
/// `measure_list_index` is the 0-based [`Score::measure_windows`] slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasureUncertaintyAnnotation {
    pub part_index: usize,
    pub measure_list_index: usize,
    pub level: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub note_hints: Vec<String>,
}

/// Opt-in uncertainty overlay applied solely by [`to_mscx_annotated`] (never by
/// default [`to_mscx`]).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UncertaintyOverlay {
    #[serde(default)]
    pub annotations: Vec<MeasureUncertaintyAnnotation>,
}

struct ResolvedMeasureUncertainty {
    level: UncertaintyLevel,
    text: String,
}

fn format_uncertainty_label(ann: &MeasureUncertaintyAnnotation) -> String {
    if let Some(lbl) = ann
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if lbl.starts_with('?') {
            lbl.to_string()
        } else {
            format!("? {lbl}")
        }
    } else if !ann.note_hints.is_empty() {
        let joined: Vec<&str> = ann
            .note_hints
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .take(3)
            .collect();
        if joined.is_empty() {
            "? Kahtlus".to_string()
        } else {
            format!("? {}", joined.join(" / "))
        }
    } else {
        "? Kahtlus".to_string()
    }
}

fn resolve_overlay_map(
    overlay: Option<&UncertaintyOverlay>,
) -> BTreeMap<(usize, usize), ResolvedMeasureUncertainty> {
    let mut map: BTreeMap<(usize, usize), ResolvedMeasureUncertainty> = BTreeMap::new();
    let Some(ov) = overlay else {
        return map;
    };
    for ann in &ov.annotations {
        let Some(level) = UncertaintyLevel::parse(&ann.level) else {
            continue;
        };
        let text = format_uncertainty_label(ann);
        let key = (ann.part_index, ann.measure_list_index);
        match map.get_mut(&key) {
            Some(existing) => {
                if level > existing.level {
                    existing.level = level;
                    if text != "? Kahtlus" || existing.text == "? Kahtlus" {
                        existing.text = text;
                    }
                } else if existing.text == "? Kahtlus" && text != "? Kahtlus" {
                    existing.text = text;
                }
            }
            None => {
                map.insert(key, ResolvedMeasureUncertainty { level, text });
            }
        }
    }
    map
}

fn write_mscx_color_xml(out: &mut String, indent: &str, level: UncertaintyLevel) {
    let (r, g, b) = level.rgb();
    let _ = writeln!(
        out,
        "{indent}<color r=\"{r}\" g=\"{g}\" b=\"{b}\" a=\"255\"/>"
    );
}

fn validate_mscx_color_tag(tag_src: &str) -> Result<(), String> {
    for attr in ["r", "g", "b", "a"] {
        let Some(val) = musicxml_import::attr_value(tag_src, attr) else {
            return Err(format!("<color> missing required attribute {attr:?}"));
        };
        if val.parse::<u8>().is_err() {
            return Err(format!(
                "<color> attribute {attr:?} has invalid u8 value {val:?}"
            ));
        }
    }
    Ok(())
}

pub fn to_mscx(score: &Score, losses: &mut LossTable) -> String {
    to_mscx_inner(score, losses, None)
}

/// Render a MuseScore 4 `.mscx` (`version="4.20"`) with an opt-in uncertainty overlay.
///
/// Passing `None` (or an empty overlay) produces output byte-identical to [`to_mscx`].
pub fn to_mscx_annotated(
    score: &Score,
    losses: &mut LossTable,
    overlay: Option<&UncertaintyOverlay>,
) -> String {
    to_mscx_inner(score, losses, overlay)
}

fn to_mscx_inner(
    score: &Score,
    losses: &mut LossTable,
    overlay: Option<&UncertaintyOverlay>,
) -> String {
    let overlay_map = resolve_overlay_map(overlay);
    let note_count: usize = score
        .parts
        .iter()
        .map(|p| p.groups.iter().map(|g| g.members.len()).sum::<usize>())
        .sum();
    let mut out = String::with_capacity(note_count * 220 + 2048);
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<museScore version=\"4.20\">\n");
    out.push_str("  <programVersion>4.2.0</programVersion>\n");
    out.push_str("  <Score>\n");
    let _ = writeln!(out, "    <Division>{}</Division>", score.divisions);
    let doc_meta = DocMeta::from_fields(
        &score.title,
        &score.subtitle,
        &score.composer,
        &score.lyricist,
        &score.arranger,
        &score.copyright,
        &score.page_number,
    );
    write_mscx_style_block(
        &mut out,
        doc_meta.copyright,
        doc_meta.page_number,
        score_has_hidden_staff(score),
    );
    out.push_str("    <showInvisible>1</showInvisible>\n");
    out.push_str("    <showUnprintable>1</showUnprintable>\n");
    out.push_str("    <showFrames>1</showFrames>\n");
    out.push_str("    <showMargins>0</showMargins>\n");
    write_mscx_meta_tags(&mut out, &doc_meta);
    let part_groups = group_musicxml_parts(&score.parts);
    let mut staff_group_start = vec![0usize; score.parts.len()];
    let mut staff_group_idx = vec![0usize; score.parts.len()];
    for (g_idx, &(start, len)) in part_groups.iter().enumerate() {
        for off in 0..len {
            if start + off < staff_group_start.len() {
                staff_group_start[start + off] = start;
                staff_group_idx[start + off] = g_idx;
            }
        }
        let lead_part = &score.parts[start];
        let pname = if len == 2 && lead_part.name.starts_with("Staff ") {
            "Piano"
        } else if len == 3 && lead_part.name.starts_with("Staff ") {
            "Organ"
        } else {
            lead_part.name.as_str()
        };
        let _ = writeln!(out, "    <Part id=\"{}\">", g_idx + 1);
        let group_span_multi_part = if len == 1
            && lead_part
                .full
                .as_deref()
                .and_then(|f| f.group_symbol.as_deref())
                .is_some()
        {
            let mut span = 0usize;
            for &(gs, gl) in &part_groups[g_idx..] {
                if gs > start
                    && score.parts[gs]
                        .full
                        .as_deref()
                        .and_then(|f| f.group_symbol.as_deref())
                        .is_some()
                {
                    break;
                }
                span += gl;
                if score.parts[gs..gs + gl]
                    .iter()
                    .any(|p| p.full.as_deref().is_some_and(|f| f.group_stop))
                {
                    break;
                }
            }
            span
        } else {
            1
        };
        for si in 0..len {
            let part_idx = start + si;
            let part = &score.parts[part_idx];
            let init_clef = part
                .clef_sign
                .or_else(|| part_measure_attr(part, 1).and_then(|a| a.clef_sign))
                .or_else(|| measure_attr(score, 1).and_then(|a| a.clef_sign));
            let staff_tuning = part.full.as_deref().and_then(|f| f.staff_tuning.as_deref());
            let is_tab = init_clef == Some('T') || staff_tuning.is_some();
            let is_perc = !is_tab && init_clef.is_some_and(is_percussion_clef);
            let _ = writeln!(out, "      <Staff id=\"{}\">", part_idx + 1);
            let staff_lines = part.full.as_deref().and_then(|f| f.staff_lines);
            if is_tab {
                let tab_lines = staff_lines.unwrap_or_else(|| {
                    staff_tuning
                        .and_then(parse_custom_staff_tuning)
                        .map(|v| v.len() as u32)
                        .unwrap_or(match staff_tuning {
                            Some("tuning-bass-4" | "tuning-ukulele") => 4,
                            Some("tuning-bass-5") => 5,
                            _ => 6,
                        })
                });
                let st_name = match tab_lines {
                    4 => "tab4StrCommon",
                    5 => "tab5StrCommon",
                    _ => "tab6StrCommon",
                };
                out.push_str("        <StaffType group=\"tablature\">\n");
                let _ = writeln!(out, "          <name>{st_name}</name>");
                let _ = writeln!(out, "          <lines>{tab_lines}</lines>");
                out.push_str("          </StaffType>\n");
            } else if is_perc {
                let (st_name, emit_lines) = match staff_lines {
                    Some(1) => ("perc1Line", Some(1)),
                    Some(3) => ("perc3Line", Some(3)),
                    Some(n) if n != 5 => ("perc5Line", Some(n)),
                    _ => ("perc5Line", None),
                };
                out.push_str("        <StaffType group=\"percussion\">\n");
                let _ = writeln!(out, "          <name>{st_name}</name>");
                if let Some(n) = emit_lines {
                    let _ = writeln!(out, "          <lines>{n}</lines>");
                }
                out.push_str("          </StaffType>\n");
            } else {
                out.push_str("        <StaffType group=\"pitched\">\n");
                out.push_str("          <name>stdNormal</name>\n");
                if let Some(n) = staff_lines.filter(|&n| n != 5) {
                    let _ = writeln!(out, "          <lines>{n}</lines>");
                }
                out.push_str("          </StaffType>\n");
            }
            if si == 0 && len > 1 {
                let btype = match lead_part
                    .full
                    .as_deref()
                    .and_then(|f| f.group_symbol.as_deref())
                {
                    Some("bracket") => Some(0),
                    Some("square") => Some(2),
                    Some("line") => Some(3),
                    Some("group-none") => None,
                    _ => Some(1),
                };
                if let Some(bt) = btype {
                    let _ = writeln!(
                        out,
                        "        <Bracket type=\"{bt}\" span=\"{len}\" col=\"0\"/>"
                    );
                }
                out.push_str("        <barLineSpan>1</barLineSpan>\n");
            } else if si + 1 < len {
                out.push_str("        <barLineSpan>1</barLineSpan>\n");
            } else if si == 0 && group_span_multi_part > 1 {
                let btype = match lead_part
                    .full
                    .as_deref()
                    .and_then(|f| f.group_symbol.as_deref())
                {
                    Some("brace") => Some(1),
                    Some("square") => Some(2),
                    Some("line") => Some(3),
                    Some("group-none") => None,
                    _ => Some(0),
                };
                if let Some(bt) = btype {
                    let _ = writeln!(
                        out,
                        "        <Bracket type=\"{bt}\" span=\"{group_span_multi_part}\" col=\"0\"/>"
                    );
                }
                out.push_str("        <barLineSpan>1</barLineSpan>\n");
            }
            out.push_str("        </Staff>\n");
        }
        out.push_str("      <trackName>");
        write_escaped_xml(&mut out, pname);
        out.push_str("</trackName>\n");
        out.push_str("      <Instrument>\n");
        out.push_str("        <longName>");
        write_escaped_xml(&mut out, pname);
        out.push_str("</longName>\n");
        if let Some(short) = lead_part
            .full
            .as_deref()
            .and_then(|f| f.short_name.as_deref())
            .filter(|s| !s.is_empty())
        {
            out.push_str("        <shortName>");
            write_escaped_xml(&mut out, short);
            out.push_str("</shortName>\n");
        }
        out.push_str("        <trackName>");
        write_escaped_xml(&mut out, pname);
        out.push_str("</trackName>\n");
        if let Some(sound) = lead_part
            .full
            .as_deref()
            .and_then(|f| f.instrument_sound.as_deref())
            .filter(|s| !s.is_empty())
        {
            out.push_str("        <instrumentId>");
            write_escaped_xml(&mut out, sound);
            out.push_str("</instrumentId>\n");
        }
        if let Some((_, _, _, total_dia, total_chr)) = score.parts[start..start + len]
            .iter()
            .find_map(|p| p.full.as_deref().and_then(effective_part_transpose))
        {
            let _ = writeln!(
                out,
                "        <transposeDiatonic>{total_dia}</transposeDiatonic>"
            );
            let _ = writeln!(
                out,
                "        <transposeChromatic>{total_chr}</transposeChromatic>"
            );
        }
        let has_perc5line = score.parts[start..start + len]
            .iter()
            .any(|p| is_perc5line_part(score, p));
        if has_perc5line {
            out.push_str("        <useDrumset>1</useDrumset>\n");
            for d in STANDARD_GM_DRUMSET {
                let _ = writeln!(out, "        <Drum pitch=\"{}\">", d.pitch);
                let _ = writeln!(out, "          <head>{}</head>", d.head);
                let _ = writeln!(out, "          <line>{}</line>", d.line);
                let _ = writeln!(out, "          <voice>{}</voice>", d.voice);
                let _ = writeln!(out, "          <name>{}</name>", d.name);
                let _ = writeln!(out, "          <stem>{}</stem>", d.stem);
                out.push_str("          </Drum>\n");
            }
        }
        let midi_prog_0 = lead_part
            .full
            .as_deref()
            .and_then(|f| f.midi_program)
            .map(|p| p.saturating_sub(1).min(127))
            .unwrap_or(0);
        out.push_str("        <Channel>\n");
        let _ = writeln!(out, "          <program value=\"{midi_prog_0}\"/>");
        out.push_str("          <synti>Fluid</synti>\n");
        out.push_str("          </Channel>\n");
        out.push_str("        </Instrument>\n");
        out.push_str("      </Part>\n");
    }

    let windows = score.measure_windows();
    let group_ottava_resolutions: Vec<Option<CrossStaffOttavaResolution>> = part_groups
        .iter()
        .map(|&(start, len)| {
            (len >= 2 && !score.learned_first_v47).then(|| {
                resolve_group_cross_staff_ottava_stops(
                    score,
                    &score.parts[start..start + len],
                    windows.len(),
                    false,
                    losses,
                )
            })
        })
        .collect();

    for (i, part) in score.parts.iter().enumerate() {
        let local_staff_num = (i - staff_group_start[i] + 1) as i32;
        let group_si = i - staff_group_start[i];
        let ottava_res = group_ottava_resolutions[staff_group_idx[i]].as_ref();
        let _ = writeln!(out, "    <Staff id=\"{}\">", i + 1);
        if i == 0 {
            let has_explicit_title = !score.title.trim().is_empty() && score.title != "Untitled";
            let sub = non_empty_meta(&score.subtitle);
            let comp = non_empty_meta(&score.composer);
            let lyr = non_empty_meta(&score.lyricist);
            if has_explicit_title || sub.is_some() || comp.is_some() || lyr.is_some() {
                out.push_str("      <VBox>\n");
                out.push_str("        <height>10</height>\n");
                if has_explicit_title {
                    write_mscx_vbox_text(&mut out, "title", &score.title);
                }
                if let Some(sub) = sub {
                    write_mscx_vbox_text(&mut out, "subtitle", sub);
                }
                if let Some(c) = comp {
                    write_mscx_vbox_text(&mut out, "composer", c);
                }
                if let Some(l) = lyr {
                    write_mscx_vbox_text(&mut out, "lyricist", l);
                }
                out.push_str("        </VBox>\n");
            }
        }

        let layout = layout_part(score, part, &windows, losses);
        let n_measures = layout.len();

        // Group each (measure, voice) into MscxItems for spanner pairing.
        let grouped: Vec<Vec<(u32, Vec<MscxItem<'_>>)>> = layout
            .iter()
            .map(|voices| {
                voices
                    .iter()
                    .map(|(v, segs)| (*v, group_voice_items(segs)))
                    .collect()
            })
            .collect();

        // Pair ties per (voice_id, step, alter, octave) and slurs per (voice_id, slur_num) across measures.
        // Keying ties by `(step, alter, octave)` instead of raw MIDI avoids enharmonic collisions
        // (e.g. C#4 and Db4 tied independently in the same voice).
        // Keys: (measure_idx, voice_id, item_idx, note_idx) -> (dm, df_ticks)
        let mut tie_next: BTreeMap<(usize, u32, usize, usize), (i64, i64)> = BTreeMap::new();
        let mut tie_prev: BTreeMap<(usize, u32, usize, usize), (i64, i64)> = BTreeMap::new();
        // Keys: (measure_idx, voice_id, item_idx) -> Vec<(dm, df_ticks)>
        let mut slur_next: BTreeMap<(usize, u32, usize), Vec<(i64, i64)>> = BTreeMap::new();
        let mut slur_prev: BTreeMap<(usize, u32, usize), Vec<(i64, i64)>> = BTreeMap::new();

        type OpenTieAnchor = (usize, usize, usize, i64);
        let mut open_ties: BTreeMap<(u32, char, i32, i32), OpenTieAnchor> = BTreeMap::new();
        let mut open_slurs: BTreeMap<(u32, u8), (usize, usize, i64)> = BTreeMap::new();
        for (m, voices) in grouped.iter().enumerate() {
            for &(voice_id, ref items) in voices {
                for (ii, item) in items.iter().enumerate() {
                    if item.is_rest {
                        continue;
                    }
                    let mut stop_nums: Vec<u8> = Vec::new();
                    let mut start_nums: Vec<u8> = Vec::new();
                    for s in &item.members {
                        if let Some(f) = s.note.full.as_deref() {
                            for &n in &f.slur_stops {
                                if !stop_nums.contains(&n) {
                                    stop_nums.push(n);
                                }
                            }
                            for &n in &f.slur_starts {
                                if !start_nums.contains(&n) {
                                    start_nums.push(n);
                                }
                            }
                        }
                    }
                    if !stop_nums.contains(&0)
                        && item.members.iter().any(|s| match s.note.full.as_deref() {
                            Some(f) => {
                                f.slur_stop_unnum || (s.note.slur_stop && f.slur_stops.is_empty())
                            }
                            None => s.note.slur_stop,
                        })
                    {
                        stop_nums.push(0);
                    }
                    if !start_nums.contains(&0)
                        && item.members.iter().any(|s| match s.note.full.as_deref() {
                            Some(f) => {
                                f.slur_start_unnum
                                    || (s.note.slur_start && f.slur_starts.is_empty())
                            }
                            None => s.note.slur_start,
                        })
                    {
                        start_nums.push(0);
                    }
                    for snum in stop_nums {
                        if let Some((sm, si, soff)) = open_slurs.remove(&(voice_id, snum)) {
                            let dm = m as i64 - sm as i64;
                            let df = item.off_ticks - soff;
                            slur_next
                                .entry((sm, voice_id, si))
                                .or_default()
                                .push((dm, df));
                            slur_prev
                                .entry((m, voice_id, ii))
                                .or_default()
                                .push((-dm, -df));
                        }
                    }
                    for snum in start_nums {
                        open_slurs.insert((voice_id, snum), (m, ii, item.off_ticks));
                    }
                    for (ni, seg) in item.members.iter().enumerate() {
                        let (t_start, t_stop) = tie_elements(seg);
                        let tie_key = (voice_id, seg.note.step, seg.note.alter, seg.note.octave);
                        if t_stop {
                            if let Some((sm, si, sn, soff)) = open_ties.remove(&tie_key) {
                                let dm = m as i64 - sm as i64;
                                let df = item.off_ticks - soff;
                                tie_next.insert((sm, voice_id, si, sn), (dm, df));
                                tie_prev.insert((m, voice_id, ii, ni), (-dm, -df));
                            }
                        }
                        if t_start {
                            open_ties.insert(tie_key, (m, ii, ni, item.off_ticks));
                        }
                    }
                }
            }
        }

        // Pair HairPin, Ottava, and Pedal spanners across measures (on voice 0) with exact tick anchors.
        // Key: measure_idx -> Vec<(tick, is_stop, kind, dm, df)>
        type MscxSpannerEvent = (i64, bool, MscxSpannerKind, i64, i64);
        let mut spanner_events: BTreeMap<usize, Vec<MscxSpannerEvent>> = BTreeMap::new();
        let mut push_spanner_pair =
            |sm: usize,
             stick: i64,
             em: usize,
             etick: i64,
             start_kind: MscxSpannerKind,
             stop_kind: MscxSpannerKind| {
                let dm = em as i64 - sm as i64;
                let df = etick - stick;
                spanner_events
                    .entry(sm)
                    .or_default()
                    .push((stick, false, start_kind, dm, df));
                spanner_events
                    .entry(em)
                    .or_default()
                    .push((etick, true, stop_kind, -dm, -df));
            };

        let mut open_hps: BTreeMap<u32, (usize, i64, u8, bool, Option<&'static str>)> =
            BTreeMap::new();
        let mut open_ott: Option<(usize, i64, String)> = None;
        let mut open_ped: Option<(usize, i64, bool, bool)> = None;

        for m in 0..n_measures {
            let m1 = m as u32 + 1;
            let mlen = windows
                .get(m)
                .map(|&(a, b)| b - a)
                .unwrap_or_else(|| score.measure_ticks());
            let s_attrs = measure_attr(score, m1);
            let p_attrs = part_measure_attr(part, m1);

            let s_has_timed_hp = s_attrs.is_some_and(|a| {
                a.timed_events
                    .iter()
                    .any(|te| matches!(te.kind.as_str(), "hairpin" | "hairpin-num"))
            });
            let p_has_timed_hp = p_attrs.is_some_and(|a| {
                a.timed_events
                    .iter()
                    .any(|te| matches!(te.kind.as_str(), "hairpin" | "hairpin-num"))
            });
            let mut m_hps: Vec<(i64, u32, &str)> = Vec::new();
            let mut m_otts: Vec<(i64, &str)> = Vec::new();
            let mut m_peds: Vec<(i64, &str)> = Vec::new();
            if let Some(res) = ottava_res {
                if let Some(pre) = res.injected_stops_pre.get(&(m, group_si)) {
                    for te in pre {
                        let tick =
                            ((te.onset_beats * score.divisions as f64).round() as i64).max(0);
                        m_otts.push((tick, te.value.as_str()));
                    }
                }
            }
            if let Some(a) = s_attrs {
                if !s_has_timed_hp {
                    for h in a.all_hairpins() {
                        m_hps.push((0, 0, h));
                    }
                }
                for te in &a.timed_events {
                    let tick = ((te.onset_beats * score.divisions as f64).round() as i64).max(0);
                    match te.kind.as_str() {
                        "hairpin" => m_hps.push((tick, 0, te.value.as_str())),
                        "hairpin-num" => {
                            if let Some((num_s, spec)) = te.value.split_once(':') {
                                let n = num_s.trim().parse::<u32>().unwrap_or(0);
                                m_hps.push((tick, n, spec));
                            }
                        }
                        "ottava" | "ottava-15" => m_otts.push((tick, te.value.as_str())),
                        "pedal" => m_peds.push((tick, te.value.as_str())),
                        _ => {}
                    }
                }
            }
            if let Some(a) = p_attrs {
                if !p_has_timed_hp {
                    for h in a.all_hairpins() {
                        m_hps.push((0, 0, h));
                    }
                }
                for (te_idx, te) in a.timed_events.iter().enumerate() {
                    let tick = ((te.onset_beats * score.divisions as f64).round() as i64).max(0);
                    match te.kind.as_str() {
                        "hairpin" => m_hps.push((tick, 0, te.value.as_str())),
                        "hairpin-num" => {
                            if let Some((num_s, spec)) = te.value.split_once(':') {
                                let n = num_s.trim().parse::<u32>().unwrap_or(0);
                                m_hps.push((tick, n, spec));
                            }
                        }
                        "ottava" | "ottava-15" => {
                            if ottava_res.is_none_or(|r| {
                                !r.skip_p_attr_events.contains(&(m, group_si, te_idx))
                            }) {
                                m_otts.push((tick, te.value.as_str()));
                            }
                        }
                        "pedal" => m_peds.push((tick, te.value.as_str())),
                        _ => {}
                    }
                }
            }
            if let Some(res) = ottava_res {
                if let Some(post) = res.injected_stops_post.get(&(m, group_si)) {
                    for te in post {
                        let tick =
                            ((te.onset_beats * score.divisions as f64).round() as i64).max(0);
                        m_otts.push((tick, te.value.as_str()));
                    }
                }
            }
            m_hps.sort_by_key(|&(t, _, _)| t);
            {
                let mut seen = std::collections::HashSet::new();
                m_hps.retain(|&x| seen.insert(x));
            }
            for (tick, num, spec) in m_hps {
                let (wedge, niente, line_type) = parse_hairpin_spec(spec);
                if wedge == "stop" {
                    if let Some((sm, stick, sub, ni, lt)) = open_hps.remove(&num) {
                        let etick = if m == sm && tick <= stick { mlen } else { tick };
                        push_spanner_pair(
                            sm,
                            stick,
                            m,
                            etick,
                            MscxSpannerKind::HairPinStart {
                                subtype: sub,
                                niente: ni,
                                line_type: lt,
                            },
                            MscxSpannerKind::HairPinStop,
                        );
                    }
                } else {
                    if let Some((sm, stick, sub, ni, lt)) = open_hps.remove(&num) {
                        let etick = if m == sm && tick <= stick { mlen } else { tick };
                        push_spanner_pair(
                            sm,
                            stick,
                            m,
                            etick,
                            MscxSpannerKind::HairPinStart {
                                subtype: sub,
                                niente: ni,
                                line_type: lt,
                            },
                            MscxSpannerKind::HairPinStop,
                        );
                    }
                    let sub = if wedge == "crescendo" { 0 } else { 1 };
                    open_hps.insert(num, (m, tick, sub, niente, line_type));
                }
            }

            m_otts.sort_by_key(|&(t, _)| t);
            {
                let mut seen = std::collections::HashSet::new();
                m_otts.retain(|&x| seen.insert(x));
            }
            for (tick, o) in m_otts {
                match o {
                    "8va" | "8vb" | "15ma" | "15mb" => {
                        if let Some((sm, stick, sub)) = open_ott.take() {
                            let etick = if m == sm && tick <= stick { mlen } else { tick };
                            push_spanner_pair(
                                sm,
                                stick,
                                m,
                                etick,
                                MscxSpannerKind::OttavaStart { subtype: sub },
                                MscxSpannerKind::OttavaStop,
                            );
                        }
                        open_ott = Some((m, tick, o.to_string()));
                    }
                    _ => {
                        if let Some((sm, stick, sub)) = open_ott.take() {
                            let etick = if m == sm && tick <= stick { mlen } else { tick };
                            push_spanner_pair(
                                sm,
                                stick,
                                m,
                                etick,
                                MscxSpannerKind::OttavaStart { subtype: sub },
                                MscxSpannerKind::OttavaStop,
                            );
                        }
                    }
                }
            }

            m_peds.sort_by_key(|&(t, _)| t);
            {
                let mut seen = std::collections::HashSet::new();
                m_peds.retain(|&x| seen.insert(x));
            }
            for (tick, ped) in m_peds {
                match ped {
                    "start" | "open" | "line-start" | "sost-open" => {
                        if let Some((sm, stick, is_line, is_half)) = open_ped.take() {
                            let etick = if m == sm && tick <= stick { mlen } else { tick };
                            push_spanner_pair(
                                sm,
                                stick,
                                m,
                                etick,
                                MscxSpannerKind::PedalStart { is_line, is_half },
                                MscxSpannerKind::PedalStop,
                            );
                        }
                        open_ped = Some((m, tick, ped == "line-start", false));
                    }
                    "half" | "line-half" => {
                        if let Some((sm, stick, is_line, is_half)) = open_ped.take() {
                            let etick = if m == sm && tick <= stick { mlen } else { tick };
                            push_spanner_pair(
                                sm,
                                stick,
                                m,
                                etick,
                                MscxSpannerKind::PedalStart { is_line, is_half },
                                MscxSpannerKind::PedalStop,
                            );
                        }
                        open_ped = Some((m, tick, ped == "line-half", true));
                    }
                    "change" | "line-change" | "bounce" => {
                        if let Some((sm, stick, is_line, is_half)) = open_ped.take() {
                            let etick = if m == sm && tick <= stick { mlen } else { tick };
                            push_spanner_pair(
                                sm,
                                stick,
                                m,
                                etick,
                                MscxSpannerKind::PedalStart { is_line, is_half },
                                MscxSpannerKind::PedalStop,
                            );
                        }
                        open_ped = Some((m, tick, ped == "line-change", false));
                    }
                    "uc-open" | "uc-close" => {}
                    _ => {
                        if let Some((sm, stick, is_line, is_half)) = open_ped.take() {
                            let etick = if m == sm && tick <= stick { mlen } else { tick };
                            push_spanner_pair(
                                sm,
                                stick,
                                m,
                                etick,
                                MscxSpannerKind::PedalStart { is_line, is_half },
                                MscxSpannerKind::PedalStop,
                            );
                        }
                    }
                }
            }
        }
        if n_measures > 0 {
            let last = n_measures - 1;
            let last_mlen = windows
                .get(last)
                .map(|&(a, b)| b - a)
                .unwrap_or_else(|| score.measure_ticks());
            for (_, (sm, stick, sub, ni, lt)) in open_hps {
                push_spanner_pair(
                    sm,
                    stick,
                    last,
                    last_mlen,
                    MscxSpannerKind::HairPinStart {
                        subtype: sub,
                        niente: ni,
                        line_type: lt,
                    },
                    MscxSpannerKind::HairPinStop,
                );
            }
            if let Some((sm, stick, sub)) = open_ott.take() {
                push_spanner_pair(
                    sm,
                    stick,
                    last,
                    last_mlen,
                    MscxSpannerKind::OttavaStart { subtype: sub },
                    MscxSpannerKind::OttavaStop,
                );
            }
            if let Some((sm, stick, is_line, is_half)) = open_ped.take() {
                push_spanner_pair(
                    sm,
                    stick,
                    last,
                    last_mlen,
                    MscxSpannerKind::PedalStart { is_line, is_half },
                    MscxSpannerKind::PedalStop,
                );
            }
        }
        for evs in spanner_events.values_mut() {
            // Sort by (tick, !is_stop) so closing <prev> precedes opening <next> at the same tick.
            evs.sort_by_key(|&(tick, is_stop, _, _, _)| (tick, !is_stop));
        }

        // Pair volta / ending brackets across measures (on i == 0, voice 0 only),
        // tracking multi-measure spans and explicit volta_stop / repeat-barline hooks.
        let mut volta_start: BTreeMap<usize, Vec<(String, u8, i64, i64)>> = BTreeMap::new();
        let mut volta_stop_start: BTreeMap<usize, Vec<(i64, i64)>> = BTreeMap::new();
        let mut volta_stop_end: BTreeMap<usize, Vec<(i64, i64)>> = BTreeMap::new();
        if i == 0 {
            let mut open_volta: Option<(usize, String)> = None;
            for m in 0..n_measures {
                let m1 = m as u32 + 1;
                let s_a = measure_attr(score, m1);
                let p_a = part_measure_attr(part, m1);
                let v_opt = p_a
                    .and_then(|a| a.volta.as_deref())
                    .or_else(|| s_a.and_then(|a| a.volta.as_deref()));
                if let Some(v) = v_opt {
                    if open_volta.as_ref().map(|(_, sv)| sv.as_str()) != Some(v) {
                        if let Some((sm, sv)) = open_volta.take() {
                            let dm = m as i64 - sm as i64;
                            volta_start.entry(sm).or_default().push((sv, 0, dm, 0));
                            volta_stop_start.entry(m).or_default().push((-dm, 0));
                        }
                        open_volta = Some((m, v.to_string()));
                    }
                }
                let mf = p_a
                    .and_then(|a| a.full.as_deref())
                    .or_else(|| s_a.and_then(|a| a.full.as_deref()));
                let br = p_a
                    .and_then(|a| a.barline_right.as_deref())
                    .or_else(|| s_a.and_then(|a| a.barline_right.as_deref()));
                let explicit_stop = mf.and_then(|f| f.volta_stop.as_deref());
                let should_close = explicit_stop.is_some()
                    || matches!(
                        br,
                        Some("repeat-right" | "repeat-both" | "light-heavy" | "double")
                    )
                    || m + 1 == n_measures;
                if should_close {
                    if let Some((sm, sv)) = open_volta.take() {
                        let hook: u8 = if explicit_stop == Some("stop")
                            || matches!(br, Some("repeat-right" | "repeat-both"))
                        {
                            1
                        } else {
                            0
                        };
                        if m + 1 < n_measures {
                            let dm = (m + 1) as i64 - sm as i64;
                            volta_start.entry(sm).or_default().push((sv, hook, dm, 0));
                            volta_stop_start.entry(m + 1).or_default().push((-dm, 0));
                        } else {
                            let mlen = windows
                                .get(m)
                                .map(|&(a, b)| b - a)
                                .unwrap_or_else(|| score.measure_ticks());
                            let dm = m as i64 - sm as i64;
                            volta_start
                                .entry(sm)
                                .or_default()
                                .push((sv, hook, dm, mlen));
                            volta_stop_end.entry(m).or_default().push((-dm, -mlen));
                        }
                    }
                }
            }
        }

        let mut cur_sig = (score.beats, score.beat_type);
        let mut cur_key = part.key_fifths.unwrap_or(score.key_fifths);
        let mut cur_clef_sign = part.clef_sign.unwrap_or('G');
        let mut acc_state = MeasureAccState::new(cur_key);
        let mut active_slash_use_stems = false;

        for (m, voices) in grouped.iter().enumerate() {
            let m1 = m as u32 + 1;
            let attrs = measure_attr(score, m1);
            let p_attrs = part_measure_attr(part, m1);
            if let Some(t) = p_attrs
                .and_then(|a| a.time)
                .or_else(|| attrs.and_then(|a| a.time))
            {
                cur_sig = (t.beats, t.beat_type);
            }
            if let Some(k) = p_attrs
                .and_then(|a| a.key_fifths)
                .or_else(|| attrs.and_then(|a| a.key_fifths))
            {
                cur_key = k;
            }
            acc_state.reset_for_measure(cur_key);
            let m_full = p_attrs
                .and_then(|a| a.full.as_deref())
                .or_else(|| attrs.and_then(|a| a.full.as_deref()));
            if let Some(sl) = m_full.and_then(|f| f.slash_style) {
                active_slash_use_stems = sl && m_full.is_some_and(|f| f.slash_use_stems);
            }
            let cur_slash_use_stems =
                active_slash_use_stems || m_full.is_some_and(|f| f.slash_use_stems);

            let part_transpose = part
                .full
                .as_deref()
                .and_then(effective_part_transpose)
                .map(|(_, _, _, dia, chr)| (dia, chr))
                .filter(|&(d, c)| d != 0 || c != 0);
            let mlen = windows
                .get(m)
                .map(|&(a, b)| b - a)
                .unwrap_or_else(|| score.measure_ticks());
            let sig_ticks = ((cur_sig.0 as i128 * score.divisions as i128 * 4)
                / cur_sig.1.max(1) as i128)
                .max(1) as i64;
            let whole_ticks = (score.divisions as i64).saturating_mul(4).max(1);
            let sig_frac = MscxFrac::new(cur_sig.0 as i128, cur_sig.1.max(1) as i128);
            let measure_len_frac = if mlen != sig_ticks {
                mscx_snap_dyadic_128(MscxFrac::new(mlen.max(1) as i128, whole_ticks as i128))
            } else {
                sig_frac
            };
            let is_irregular_measure = measure_len_frac != sig_frac;
            let mlen_num = measure_len_frac.num;
            let mlen_den = measure_len_frac.den;

            let is_pickup = m_full.is_some_and(|f| f.pickup);
            if is_irregular_measure {
                let _ = writeln!(out, "      <Measure len=\"{mlen_num}/{mlen_den}\">");
                if is_pickup {
                    out.push_str("        <irregular>1</irregular>\n");
                }
            } else {
                out.push_str("      <Measure>\n");
            }
            let barline_left = p_attrs
                .and_then(|a| a.barline_left.as_deref())
                .or_else(|| attrs.and_then(|a| a.barline_left.as_deref()));
            let barline_right = p_attrs
                .and_then(|a| a.barline_right.as_deref())
                .or_else(|| attrs.and_then(|a| a.barline_right.as_deref()));
            let prev_repeat_both = m > 0
                && (part_measure_attr(part, m as u32).and_then(|a| a.barline_right.as_deref())
                    == Some("repeat-both")
                    || measure_attr(score, m as u32).and_then(|a| a.barline_right.as_deref())
                        == Some("repeat-both"));
            if barline_left == Some("repeat-left") || prev_repeat_both {
                out.push_str("        <startRepeat/>\n");
            }
            if matches!(barline_right, Some("repeat-right" | "repeat-both")) {
                let times = repeat_count_for_measure(score, &[part], m1).unwrap_or(2);
                let _ = writeln!(out, "        <endRepeat>{times}</endRepeat>");
            }
            if i == 0 {
                if let Some(mf) = m_full {
                    for nav in &mf.navigation {
                        write_mscx_navigation_xml(&mut out, nav);
                    }
                }
            }

            let measure_unc = overlay_map
                .get(&(i, m))
                .map(|ann| (ann.level, ann.text.as_str()));

            // MuseScore 4 enforces a hard maximum of 4 voices per Staff;
            // emitting a 5th <voice> overflows its internal track array.
            for (vi, (voice_id, items)) in voices.iter().take(4).enumerate() {
                out.push_str("        <voice>\n");
                if vi == 0 {
                    // Opening or mid-stream Clef, KeySig, TimeSig belong inside voice 0.
                    if m == 0 {
                        let (clef_s, clef_l, clef_oct) = if let Some(s) = part.clef_sign {
                            (s, part.clef_line.unwrap_or(2), part.clef_octave_change)
                        } else {
                            match p_attrs.or(attrs) {
                                Some(a) => (
                                    a.clef_sign.unwrap_or('G'),
                                    a.clef_line.unwrap_or(2),
                                    a.clef_octave_change,
                                ),
                                None => ('G', 2, None),
                            }
                        };
                        cur_clef_sign = clef_s;
                        let ct = mscx_clef_type(clef_s, clef_l, clef_oct);
                        out.push_str("          <Clef>\n");
                        let _ =
                            writeln!(out, "            <concertClefType>{ct}</concertClefType>");
                        let _ = writeln!(
                            out,
                            "            <transposingClefType>{ct}</transposingClefType>"
                        );
                        out.push_str("            <isHeader>1</isHeader>\n");
                        out.push_str("            </Clef>\n");
                        out.push_str("          <KeySig>\n");
                        if let Some((dia, chr)) = part_transpose {
                            let ck = wrap_key_fifths(cur_key + transpose_delta_fifths(dia, chr));
                            let _ = writeln!(out, "            <concertKey>{ck}</concertKey>");
                            let _ = writeln!(out, "            <actualKey>{cur_key}</actualKey>");
                        } else {
                            let _ = writeln!(out, "            <concertKey>{cur_key}</concertKey>");
                        }
                        out.push_str("            </KeySig>\n");
                        write_mscx_timesig_xml(&mut out, cur_sig, m_full);
                    } else {
                        let clef_src = p_attrs
                            .filter(|a| {
                                a.clef_sign.is_some()
                                    || a.clef_line.is_some()
                                    || a.clef_octave_change.is_some()
                            })
                            .or_else(|| {
                                attrs.filter(|a| {
                                    a.clef_sign.is_some()
                                        || a.clef_line.is_some()
                                        || a.clef_octave_change.is_some()
                                })
                            });
                        if let Some(a) = clef_src {
                            let new_s = a.clef_sign.unwrap_or(cur_clef_sign);
                            cur_clef_sign = new_s;
                            let ct = mscx_clef_type(
                                new_s,
                                a.clef_line.unwrap_or(2),
                                a.clef_octave_change,
                            );
                            out.push_str("          <Clef>\n");
                            let _ = writeln!(
                                out,
                                "            <concertClefType>{ct}</concertClefType>"
                            );
                            let _ = writeln!(
                                out,
                                "            <transposingClefType>{ct}</transposingClefType>"
                            );
                            out.push_str("            </Clef>\n");
                        }
                        if p_attrs.is_some_and(|a| a.key_fifths.is_some())
                            || attrs.is_some_and(|a| a.key_fifths.is_some())
                        {
                            out.push_str("          <KeySig>\n");
                            if let Some((dia, chr)) = part_transpose {
                                let ck =
                                    wrap_key_fifths(cur_key + transpose_delta_fifths(dia, chr));
                                let _ = writeln!(out, "            <concertKey>{ck}</concertKey>");
                                let _ =
                                    writeln!(out, "            <actualKey>{cur_key}</actualKey>");
                            } else {
                                let _ =
                                    writeln!(out, "            <concertKey>{cur_key}</concertKey>");
                            }
                            out.push_str("            </KeySig>\n");
                        }
                        if p_attrs.is_some_and(|a| a.time.is_some())
                            || attrs.is_some_and(|a| a.time.is_some())
                            || m_full.is_some_and(|f| {
                                f.time_symbol.is_some() || f.time_beats_expr.is_some()
                            })
                        {
                            write_mscx_timesig_xml(&mut out, cur_sig, m_full);
                        }
                        if let Some(mf) = m_full {
                            if mf.transpose.is_some()
                                || (mf.inst_change && mf.inst_change_name.is_some())
                            {
                                write_mscx_instrument_change_xml(
                                    &mut out,
                                    &part.name,
                                    mf.inst_change_name.as_deref(),
                                    mf.transpose,
                                );
                            }
                        }
                    }

                    if let Some(stops) = volta_stop_start.get(&m) {
                        for &(dm, df) in stops {
                            out.push_str("          <Spanner type=\"Volta\">\n");
                            out.push_str("            <prev>\n");
                            write_mscx_location_xml(
                                &mut out,
                                "              ",
                                dm,
                                df,
                                score.divisions,
                            );
                            out.push_str("              </prev>\n");
                            out.push_str("            </Spanner>\n");
                        }
                    }
                    if let Some(starts) = volta_start.get(&m) {
                        for (v, hook, dm, df) in starts {
                            out.push_str("          <Spanner type=\"Volta\">\n");
                            out.push_str("            <Volta>\n");
                            let _ =
                                writeln!(out, "              <endHookType>{hook}</endHookType>");
                            out.push_str("              <beginText>");
                            write_escaped_xml(&mut out, v);
                            out.push_str(".</beginText>\n");
                            out.push_str("              <endings>");
                            write_escaped_xml(&mut out, v);
                            out.push_str("</endings>\n");
                            out.push_str("              </Volta>\n");
                            out.push_str("            <next>\n");
                            write_mscx_location_xml(
                                &mut out,
                                "              ",
                                *dm,
                                *df,
                                score.divisions,
                            );
                            out.push_str("              </next>\n");
                            out.push_str("            </Spanner>\n");
                        }
                    }
                    // Opt-in uncertainty annotation via dedicated channel on voice 0 only
                    // (never through `m_extra_events`, preserving vi==0 gating on dynamics/tempo/reh/dir).
                    if let Some((_, unc_text)) = measure_unc {
                        out.push_str("          <StaffText>\n            <text>");
                        write_escaped_xml(&mut out, unc_text);
                        out.push_str("</text>\n            </StaffText>\n");
                    }
                }

                // Collect measure-scoped harmony symbols, mid-bar instrument/transpose
                // changes, deduplicated dynamics, and expressive/text timed events for voice 0.
                let mut m_harms: Vec<(i64, &str, &str)> = Vec::new();
                type InstChangeEntry<'a> = (i64, Option<&'a str>, Option<(i32, i32)>);
                let mut m_inst_changes: Vec<InstChangeEntry<'_>> = Vec::new();
                let mut m_extra_events: Vec<(i64, &str, &str)> = Vec::new();
                if vi == 0 {
                    fn push_ic<'a>(
                        list: &mut Vec<InstChangeEntry<'a>>,
                        tick: i64,
                        name: Option<&'a str>,
                        tr: Option<(i32, i32)>,
                    ) {
                        if let Some(existing) = list.iter_mut().find(|(t, _, _)| *t == tick) {
                            if existing.1.is_none() && name.is_some() {
                                existing.1 = name;
                            }
                            if tr.is_some() {
                                existing.2 = tr;
                            }
                        } else {
                            list.push((tick, name, tr));
                        }
                    }
                    let s_has_timed_dyn =
                        attrs.is_some_and(|a| a.timed_events.iter().any(|te| te.kind == "dynamic"));
                    let p_has_timed_dyn = p_attrs
                        .is_some_and(|a| a.timed_events.iter().any(|te| te.kind == "dynamic"));
                    if let Some(a) = attrs {
                        if !s_has_timed_dyn {
                            for d in a.all_dynamics() {
                                let norm_d = d.strip_prefix("dyn-").unwrap_or(d);
                                if !norm_d.trim().is_empty() {
                                    m_extra_events.push((0, "dynamic", norm_d));
                                }
                            }
                        }
                    }
                    if let Some(a) = p_attrs {
                        if !p_has_timed_dyn {
                            for d in a.all_dynamics() {
                                let norm_d = d.strip_prefix("dyn-").unwrap_or(d);
                                if !norm_d.trim().is_empty() {
                                    m_extra_events.push((0, "dynamic", norm_d));
                                }
                            }
                        }
                    }
                    for a in attrs.into_iter().chain(p_attrs) {
                        for te in &a.timed_events {
                            let tick = (te.onset_beats * score.divisions as f64).round() as i64;
                            match te.kind.as_str() {
                                "harm" | "harmony" | "harm_v5" => {
                                    if score.learned_first_v47
                                        || (!is_percussion_clef(cur_clef_sign)
                                            && part.full.as_deref().and_then(|f| f.staff_lines)
                                                != Some(1))
                                    {
                                        m_harms.push((tick, te.kind.as_str(), te.value.as_str()));
                                    }
                                }
                                "inst-change" => {
                                    let nm = (!te.value.is_empty() && te.value != "inst-change")
                                        .then_some(te.value.as_str());
                                    push_ic(&mut m_inst_changes, tick, nm, None);
                                }
                                "transpose" => {
                                    if let Some((d, c)) = te.value.split_once(':') {
                                        if let (Ok(dia), Ok(chr)) =
                                            (d.trim().parse::<i32>(), c.trim().parse::<i32>())
                                        {
                                            push_ic(
                                                &mut m_inst_changes,
                                                tick,
                                                None,
                                                Some((dia, chr)),
                                            );
                                        }
                                    }
                                }
                                "dynamic" => {
                                    let sub =
                                        te.value.strip_prefix("dyn-").unwrap_or(te.value.as_str());
                                    if !sub.trim().is_empty() {
                                        m_extra_events.push((tick, "dynamic", sub));
                                    }
                                }
                                "pedal" => match te.value.as_str() {
                                    "uc-open" => m_extra_events.push((tick, "dir", "una corda")),
                                    "uc-close" => m_extra_events.push((tick, "dir", "tre corde")),
                                    _ => {}
                                },
                                "tempo" | "tempo_v5" | "dir" | "reh"
                                    if !te.value.trim().is_empty() =>
                                {
                                    m_extra_events.push((
                                        tick,
                                        te.kind.as_str(),
                                        te.value.as_str(),
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                    m_harms.sort_by_key(|&(off, _, _)| off);
                    {
                        let mut seen_h: std::collections::HashSet<(i64, &str, String)> =
                            std::collections::HashSet::new();
                        m_harms.retain(|&(off, kind, val)| {
                            let norm = val.split_whitespace().collect::<Vec<_>>().join(" ");
                            seen_h.insert((off, kind, norm))
                        });
                    }
                    m_inst_changes.sort_by_key(|&(off, _, _)| off);
                    m_extra_events.sort_by_key(|&(off, _, _)| off);
                    {
                        let mut seen_e: std::collections::HashSet<(i64, &str, &str)> =
                            std::collections::HashSet::new();
                        m_extra_events.retain(|&ev| seen_e.insert(ev));
                    }
                }
                let mut hi = 0usize;
                let mut ici = 0usize;
                let mut exi = 0usize;
                let m_spanners = spanner_events.get(&m).map(Vec::as_slice).unwrap_or(&[]);
                let mut spi = 0usize;

                // Pre-plan only mathematically complete `<Tuplet>` spans so incomplete /
                // degenerate tuplets never desync MuseScore 4's measure tick counter
                // (`[2009] Incomplete measure`).
                let planned_tuplets = plan_mscx_tuplets(items, score.divisions, mlen);
                let mut active_tuplet_end: Option<usize> = None;
                let mut emitted_frac = MscxFrac::ZERO;
                let mut tuplet_cursor_frac = MscxFrac::ZERO;
                let mut active_tuplet_ratio: Option<(u32, u32)> = None;

                let is_mrep_bar = vi == 0
                    && m_full
                        .and_then(|f| f.measure_repeat)
                        .is_some_and(|n| n >= 1)
                    && items.iter().all(|it| it.is_rest);
                if is_mrep_bar {
                    while hi < m_harms.len() && m_harms[hi].0 <= 0 {
                        write_mscx_harmony_event(&mut out, m_harms[hi].1, m_harms[hi].2);
                        hi += 1;
                    }
                    while ici < m_inst_changes.len() && m_inst_changes[ici].0 <= 0 {
                        let (_, nm, tr) = m_inst_changes[ici];
                        write_mscx_instrument_change_xml(&mut out, &part.name, nm, tr);
                        ici += 1;
                    }
                    while exi < m_extra_events.len() && m_extra_events[exi].0 <= 0 {
                        let (_, ek, ev) = m_extra_events[exi];
                        write_mscx_extra_event(&mut out, ek, ev);
                        exi += 1;
                    }
                    while spi < m_spanners.len() && m_spanners[spi].0 <= 0 {
                        let (_, _, ref sk, dm, df) = m_spanners[spi];
                        write_mscx_spanner_event(&mut out, sk, dm, df, score.divisions);
                        spi += 1;
                    }
                    let mrep = m_full.and_then(|f| f.measure_repeat).unwrap_or(1);
                    out.push_str("          <MeasureRepeat>\n");
                    let _ = writeln!(out, "            <subtype>{mrep}</subtype>");
                    out.push_str("            <durationType>measure</durationType>\n");
                    if is_irregular_measure {
                        let _ = writeln!(
                            out,
                            "            <duration>{mlen_num}/{mlen_den}</duration>"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "            <duration>{}/{}</duration>",
                            cur_sig.0, cur_sig.1
                        );
                    }
                    out.push_str("            </MeasureRepeat>\n");
                    emitted_frac = measure_len_frac;
                }

                for (ii, item) in items.iter().enumerate() {
                    if is_mrep_bar {
                        break;
                    }
                    let rem = measure_len_frac.sub(emitted_frac);
                    let was_in_tuplet = active_tuplet_end.is_some();
                    let open_tuplet = if active_tuplet_end.is_none() {
                        planned_tuplets.get(&ii).filter(|pt| pt.actual_frac <= rem)
                    } else {
                        None
                    };
                    let in_tuplet = was_in_tuplet || open_tuplet.is_some();
                    let is_measure_rest = !in_tuplet
                        && emitted_frac.is_zero()
                        && item.is_rest
                        && !item.grace
                        && !item.forward
                        && ((items.len() == 1 && item.dur_ticks == mlen)
                            || (vi == 0
                                && items.len() == 2
                                && items[0]
                                    .members
                                    .first()
                                    .is_some_and(|s| s.note.measure_rest)
                                && items[1].forward));
                    let item_will_drop = (item.grace && item.is_rest)
                        || (!in_tuplet && !is_measure_rest && !rem.is_positive());

                    if vi == 0 {
                        if !item_will_drop {
                            let cursor_frac = if was_in_tuplet {
                                tuplet_cursor_frac
                            } else {
                                emitted_frac
                            };
                            let actual_cursor = ((cursor_frac.num * (score.divisions as i128 * 4))
                                / cursor_frac.den.max(1))
                                as i64;
                            let mut harm_cursor = actual_cursor;
                            while hi < m_harms.len() && m_harms[hi].0 <= item.off_ticks {
                                let target_tick = m_harms[hi].0.max(0);
                                let df = target_tick - harm_cursor;
                                if df != 0 {
                                    write_mscx_location_xml(
                                        &mut out,
                                        "          ",
                                        0,
                                        df,
                                        score.divisions,
                                    );
                                    harm_cursor = target_tick;
                                }
                                write_mscx_harmony_event(&mut out, m_harms[hi].1, m_harms[hi].2);
                                hi += 1;
                            }
                            if harm_cursor != actual_cursor {
                                write_mscx_location_xml(
                                    &mut out,
                                    "          ",
                                    0,
                                    actual_cursor - harm_cursor,
                                    score.divisions,
                                );
                            }
                        }
                        while ici < m_inst_changes.len() && m_inst_changes[ici].0 <= item.off_ticks
                        {
                            let (_, nm, tr) = m_inst_changes[ici];
                            write_mscx_instrument_change_xml(&mut out, &part.name, nm, tr);
                            ici += 1;
                        }
                        while exi < m_extra_events.len() && m_extra_events[exi].0 <= item.off_ticks
                        {
                            let (_, ek, ev) = m_extra_events[exi];
                            write_mscx_extra_event(&mut out, ek, ev);
                            exi += 1;
                        }
                        while spi < m_spanners.len() && m_spanners[spi].0 <= item.off_ticks {
                            let (_, _, ref sk, dm, df) = m_spanners[spi];
                            write_mscx_spanner_event(&mut out, sk, dm, df, score.divisions);
                            spi += 1;
                        }
                    }

                    // Open a pre-validated `<Tuplet>` only if its full musical duration fits
                    // cleanly within the remaining measure budget.
                    if let Some(pt) = open_tuplet {
                        out.push_str("          <Tuplet>\n");
                        let _ =
                            writeln!(out, "            <normalNotes>{}</normalNotes>", pt.normal);
                        let _ =
                            writeln!(out, "            <actualNotes>{}</actualNotes>", pt.actual);
                        let _ = writeln!(out, "            <baseNote>{}</baseNote>", pt.base_name);
                        out.push_str("            </Tuplet>\n");
                        active_tuplet_end = Some(pt.end_idx);
                        tuplet_cursor_frac = emitted_frac;
                        active_tuplet_ratio = Some((pt.normal, pt.actual));
                        emitted_frac = emitted_frac.add(pt.actual_frac);
                    }

                    if item.grace {
                        if item.is_rest {
                            // MuseScore does not support grace rests; skip.
                            continue;
                        }
                        if !in_tuplet && !rem.is_positive() {
                            // Do not emit orphan grace notes after a measure is already full.
                            continue;
                        }
                    } else if !in_tuplet && !is_measure_rest && !rem.is_positive() {
                        // Measure is already full; drop excess trailing events rather than
                        // overflowing MuseScore 4's measure capacity.
                        continue;
                    }

                    // Explicit hidden forward segment: decompose `item.dur_ticks` snapped
                    // to `1/128` capped by `rem` with `<visible>0</visible>` (never
                    // consuming full `rem` mid-bar in `vi > 0`).
                    if !in_tuplet && !is_measure_rest && item.is_rest && item.forward {
                        let raw_fwd = mscx_snap_dyadic_128(MscxFrac::new(
                            item.dur_ticks.max(1) as i128,
                            whole_ticks as i128,
                        ));
                        let fwd_frac = if raw_fwd <= rem { raw_fwd } else { rem };
                        if fwd_frac.is_positive() {
                            for (rdt, rdots) in mscx_decompose_rests(fwd_frac) {
                                out.push_str("          <Rest>\n");
                                out.push_str("            <visible>0</visible>\n");
                                if rdots > 0 {
                                    let _ = writeln!(out, "            <dots>{rdots}</dots>");
                                }
                                let _ =
                                    writeln!(out, "            <durationType>{rdt}</durationType>");
                                out.push_str("            </Rest>\n");
                            }
                            emitted_frac = emitted_frac.add(fwd_frac);
                        }
                        continue;
                    }

                    // Determine exact `(dtype, dots)` for this item (and advance `emitted_frac`
                    // for non-tuplet non-grace items, clamping to `rem` if needed).
                    let (dtype, dots) = if item.grace {
                        let (raw_dt, raw_dots) =
                            mscx_duration_type(item.dur_ticks, score.divisions);
                        let (dt, ds, _) = mscx_clamp_dots_grid(raw_dt, raw_dots);
                        (dt, ds)
                    } else if is_measure_rest {
                        emitted_frac = measure_len_frac;
                        ("measure", 0)
                    } else if in_tuplet {
                        let (tn, td) = resolve_mscx_tuplet(item, score.divisions)
                            .map(|(n, d, _, _, _)| (n, d))
                            .unwrap_or_else(|| mscx_duration_type(item.dur_ticks, score.divisions));
                        let (dt, ds, _) = mscx_clamp_dots_grid(tn, td);
                        (dt, ds)
                    } else {
                        let (raw_dt, raw_dots) =
                            mscx_duration_type(item.dur_ticks, score.divisions);
                        let (dt, ds, item_frac) = mscx_clamp_dots_grid(raw_dt, raw_dots);
                        if item_frac <= rem {
                            emitted_frac = emitted_frac.add(item_frac);
                            (dt, ds)
                        } else if item.is_rest {
                            // Split overflowing rest cleanly into exact remaining rests.
                            if let Some(fsub) = item
                                .members
                                .iter()
                                .flat_map(|s| s.note.articulations.iter())
                                .find_map(|a| mscx_fermata_subtype(a))
                            {
                                out.push_str("          <Fermata>\n");
                                let _ = writeln!(out, "            <subtype>{fsub}</subtype>");
                                out.push_str("            </Fermata>\n");
                            }
                            for (rdt, rdots) in mscx_decompose_rests(rem) {
                                out.push_str("          <Rest>\n");
                                if let Some((unc_lvl, _)) = measure_unc {
                                    write_mscx_color_xml(&mut out, "            ", unc_lvl);
                                }
                                if rdots > 0 {
                                    let _ = writeln!(out, "            <dots>{rdots}</dots>");
                                }
                                let _ =
                                    writeln!(out, "            <durationType>{rdt}</durationType>");
                                out.push_str("            </Rest>\n");
                            }
                            emitted_frac = measure_len_frac;
                            continue;
                        } else if let Some((fit_dt, fit_dots, fit_frac)) =
                            mscx_largest_fit_duration(rem)
                        {
                            emitted_frac = emitted_frac.add(fit_frac);
                            (fit_dt, fit_dots)
                        } else {
                            continue;
                        }
                    };

                    if let Some(fsub) = item
                        .members
                        .iter()
                        .flat_map(|s| s.note.articulations.iter())
                        .find_map(|a| mscx_fermata_subtype(a))
                    {
                        out.push_str("          <Fermata>\n");
                        let _ = writeln!(out, "            <subtype>{fsub}</subtype>");
                        out.push_str("            </Fermata>\n");
                    }

                    if item.is_rest {
                        out.push_str("          <Rest>\n");
                        if let Some((unc_lvl, _)) = measure_unc {
                            write_mscx_color_xml(&mut out, "            ", unc_lvl);
                        }
                        if is_measure_rest {
                            out.push_str("            <durationType>measure</durationType>\n");
                            if is_irregular_measure {
                                let _ = writeln!(
                                    out,
                                    "            <duration>{mlen_num}/{mlen_den}</duration>"
                                );
                            } else {
                                let _ = writeln!(
                                    out,
                                    "            <duration>{}/{}</duration>",
                                    cur_sig.0, cur_sig.1
                                );
                            }
                        } else {
                            if dots > 0 {
                                let _ = writeln!(out, "            <dots>{dots}</dots>");
                            }
                            let _ =
                                writeln!(out, "            <durationType>{dtype}</durationType>");
                        }
                        out.push_str("            </Rest>\n");
                        if !item.grace {
                            if let Some((tn, ta)) = active_tuplet_ratio {
                                tuplet_cursor_frac = tuplet_cursor_frac
                                    .add(mscx_type_frac(dtype, dots).mul_u32(tn).div_u32(ta));
                            }
                        }
                        if active_tuplet_end == Some(ii) {
                            out.push_str("          <endTuplet/>\n");
                            active_tuplet_end = None;
                            active_tuplet_ratio = None;
                        }
                        continue;
                    }

                    out.push_str("          <Chord>\n");
                    if dots > 0 {
                        let _ = writeln!(out, "            <dots>{dots}</dots>");
                    }
                    let _ = writeln!(out, "            <durationType>{dtype}</durationType>");
                    let is_slash_chord = item.members.iter().any(|s| {
                        s.note
                            .full
                            .as_deref()
                            .and_then(|f| f.notehead.as_deref())
                            .is_some_and(|nh| nh.strip_prefix("nh-").unwrap_or(nh) == "slash")
                    });
                    let has_no_stem = item.members.iter().any(|s| {
                        s.note
                            .full
                            .as_deref()
                            .and_then(|f| f.stem.as_deref())
                            .is_some_and(|st| matches!(st, "stem-none" | "none"))
                    });
                    if (is_slash_chord && !cur_slash_use_stems) || has_no_stem {
                        out.push_str("            <noStem>1</noStem>\n");
                    }
                    if item.members.iter().all(|s| s.note.cue) {
                        out.push_str("            <small>1</small>\n");
                    }
                    let xstaff_shift = item
                        .members
                        .iter()
                        .find_map(|s| {
                            s.note
                                .full
                                .as_deref()
                                .and_then(|f| f.xstaff_abs)
                                .map(|abs| abs as i32 - local_staff_num)
                                .or_else(|| s.note.xstaff.map(|d| d as i32))
                        })
                        .filter(|&d| d != 0);
                    if let Some(shift) = xstaff_shift {
                        let _ = writeln!(out, "            <staffMove>{shift}</staffMove>");
                    }
                    if item.grace {
                        let is_acciaccatura = item
                            .members
                            .iter()
                            .any(|s| s.note.full.as_deref().is_some_and(|f| f.grace_slash));
                        if is_acciaccatura {
                            out.push_str("            <acciaccatura/>\n");
                        } else {
                            out.push_str("            <appoggiatura/>\n");
                        }
                    }
                    let mut full_lyrics: Vec<(u32, &str)> = Vec::new();
                    for s in &item.members {
                        if let Some(f) = s.note.full.as_deref().filter(|f| !f.lyrics.is_empty()) {
                            for (v, _, txt, _) in &f.lyrics {
                                if !full_lyrics
                                    .iter()
                                    .any(|&(sv, st)| sv == *v && st == txt.as_str())
                                {
                                    full_lyrics.push((*v, txt.as_str()));
                                }
                            }
                            break;
                        }
                    }
                    if !full_lyrics.is_empty() {
                        for (verse, txt) in full_lyrics {
                            out.push_str("            <Lyrics>\n");
                            if verse > 1 {
                                let _ = writeln!(out, "              <no>{}</no>", verse - 1);
                            }
                            out.push_str("              <text>");
                            write_escaped_xml(&mut out, txt);
                            out.push_str("</text>\n              </Lyrics>\n");
                        }
                    } else if let Some(ly) =
                        item.members.iter().find_map(|s| s.note.lyric.as_deref())
                    {
                        out.push_str("            <Lyrics>\n              <text>");
                        write_escaped_xml(&mut out, ly);
                        out.push_str("</text>\n              </Lyrics>\n");
                    }
                    if let Some(prevs) = slur_prev.get(&(m, *voice_id, ii)) {
                        for &(dm, df) in prevs {
                            out.push_str("            <Spanner type=\"Slur\">\n");
                            out.push_str("              <prev>\n");
                            write_mscx_location_xml(
                                &mut out,
                                "                ",
                                dm,
                                df,
                                score.divisions,
                            );
                            out.push_str("                </prev>\n");
                            out.push_str("              </Spanner>\n");
                        }
                    }
                    if let Some(nexts) = slur_next.get(&(m, *voice_id, ii)) {
                        for &(dm, df) in nexts {
                            out.push_str("            <Spanner type=\"Slur\">\n");
                            out.push_str("              <Slur>\n");
                            out.push_str("                </Slur>\n");
                            out.push_str("              <next>\n");
                            write_mscx_location_xml(
                                &mut out,
                                "                ",
                                dm,
                                df,
                                score.divisions,
                            );
                            out.push_str("                </next>\n");
                            out.push_str("              </Spanner>\n");
                        }
                    }
                    let mut emitted_arts = 0u32;
                    let mut emitted_tremolo = false;
                    let mut emitted_arpeggio = false;
                    for s in &item.members {
                        for a in &s.note.articulations {
                            if !emitted_tremolo {
                                if let Some(tsub) = mscx_tremolo_subtype(a) {
                                    emitted_tremolo = true;
                                    out.push_str("            <Tremolo>\n");
                                    let _ =
                                        writeln!(out, "              <subtype>{tsub}</subtype>");
                                    out.push_str("              </Tremolo>\n");
                                    continue;
                                }
                            }
                            if !emitted_arpeggio {
                                if let Some(asub) = mscx_arpeggio_subtype(a) {
                                    emitted_arpeggio = true;
                                    out.push_str("            <Arpeggio>\n");
                                    let _ =
                                        writeln!(out, "              <subtype>{asub}</subtype>");
                                    out.push_str("              </Arpeggio>\n");
                                    continue;
                                }
                            }
                            let (bit, sub) = match a.as_str() {
                                "stacc" => (1u32 << 0, "articStaccatoAbove"),
                                "accent" => (1u32 << 1, "articAccentAbove"),
                                "tenuto" => (1u32 << 2, "articTenutoAbove"),
                                "marcato" | "art-marcato" | "art-strong-accent" => {
                                    (1u32 << 3, "articMarcatoAbove")
                                }
                                "staccatissimo" | "art-staccatissimo" => {
                                    (1u32 << 4, "articStaccatissimoAbove")
                                }
                                "trill" | "art-trill" => (1u32 << 5, "ornamentTrill"),
                                "mordent" | "art-mordent" | "mordent-up" | "mordent-lo" => {
                                    (1u32 << 6, "ornamentMordent")
                                }
                                "turn" | "art-turn" => (1u32 << 7, "ornamentTurn"),
                                "art-soft-accent" => (1u32 << 8, "articSoftAccentAbove"),
                                "art-detached-legato" => (1u32 << 9, "articTenutoStaccatoAbove"),
                                "art-spiccato" => (1u32 << 10, "articStaccatissimoWedgeAbove"),
                                _ => continue,
                            };
                            if emitted_arts & bit == 0 {
                                emitted_arts |= bit;
                                out.push_str("            <Articulation>\n              <subtype>");
                                out.push_str(sub);
                                out.push_str("</subtype>\n              </Articulation>\n");
                            }
                        }
                    }
                    for (ni, s) in item.members.iter().enumerate() {
                        out.push_str("            <Note>\n");
                        if let Some(&(dm, df)) = tie_prev.get(&(m, *voice_id, ii, ni)) {
                            out.push_str("              <Spanner type=\"Tie\">\n");
                            out.push_str("                <prev>\n");
                            write_mscx_location_xml(
                                &mut out,
                                "                  ",
                                dm,
                                df,
                                score.divisions,
                            );
                            out.push_str("                  </prev>\n");
                            out.push_str("                </Spanner>\n");
                        }
                        if let Some(&(dm, df)) = tie_next.get(&(m, *voice_id, ii, ni)) {
                            out.push_str("              <Spanner type=\"Tie\">\n");
                            out.push_str("                <Tie>\n");
                            out.push_str("                  </Tie>\n");
                            out.push_str("                <next>\n");
                            write_mscx_location_xml(
                                &mut out,
                                "                  ",
                                dm,
                                df,
                                score.divisions,
                            );
                            out.push_str("                  </next>\n");
                            out.push_str("                </Spanner>\n");
                        }
                        let note_is_hidden = s
                            .note
                            .full
                            .as_deref()
                            .and_then(|f| f.notehead.as_deref())
                            .and_then(mscx_notehead_group)
                            == Some("__none__");
                        if !note_is_hidden {
                            if let Some((unc_lvl, _)) = measure_unc {
                                write_mscx_color_xml(&mut out, "              ", unc_lvl);
                            }
                        }
                        let tpc_written = tpc(s.note.step, s.note.alter);
                        write_mscx_note_accidental_xml(
                            &mut out,
                            s,
                            &mut acc_state,
                            is_percussion_clef(cur_clef_sign),
                        );
                        if let Some((dia, chr)) = part_transpose {
                            let concert_midi = (s.note.midi + chr).clamp(0, 127);
                            let tpc_concert =
                                shift_tpc(tpc_written, transpose_delta_fifths(dia, chr));
                            let _ = writeln!(out, "              <pitch>{concert_midi}</pitch>");
                            let _ = writeln!(out, "              <tpc>{tpc_concert}</tpc>");
                            let _ = writeln!(out, "              <tpc2>{tpc_written}</tpc2>");
                        } else {
                            let _ = writeln!(out, "              <pitch>{}</pitch>", s.note.midi);
                            let _ = writeln!(out, "              <tpc>{tpc_written}</tpc>");
                        }
                        if let Some(f) = s.note.full.as_deref() {
                            if let Some(nh_raw) = f.notehead.as_deref() {
                                if let Some(head_grp) = mscx_notehead_group(nh_raw) {
                                    if head_grp == "__none__" {
                                        out.push_str("              <visible>0</visible>\n");
                                    } else {
                                        out.push_str("              <head>");
                                        write_escaped_xml(&mut out, head_grp);
                                        out.push_str("</head>\n");
                                    }
                                }
                            }
                            if f.notehead_paren {
                                out.push_str("              <ghost>1</ghost>\n");
                            }
                            if let Some(ts) = f.tab_string {
                                let _ = writeln!(
                                    out,
                                    "              <string>{}</string>",
                                    ts.saturating_sub(1)
                                );
                            }
                            if let Some(fr) = f.tab_fret {
                                let _ = writeln!(out, "              <fret>{fr}</fret>");
                            }
                        }
                        if s.note.cue {
                            out.push_str("              <small>1</small>\n");
                        }
                        out.push_str("              </Note>\n");
                    }
                    out.push_str("            </Chord>\n");
                    if !item.grace {
                        if let Some((tn, ta)) = active_tuplet_ratio {
                            tuplet_cursor_frac = tuplet_cursor_frac
                                .add(mscx_type_frac(dtype, dots).mul_u32(tn).div_u32(ta));
                        }
                    }
                    if active_tuplet_end == Some(ii) {
                        out.push_str("          <endTuplet/>\n");
                        active_tuplet_end = None;
                        active_tuplet_ratio = None;
                    }
                    let mut emitted_breath = false;
                    let mut emitted_caesura = false;
                    for s in &item.members {
                        for a in &s.note.articulations {
                            match a.as_str() {
                                "breath" if !emitted_breath => {
                                    emitted_breath = true;
                                    out.push_str("          <Breath>\n            <symbol>breathMarkComma</symbol>\n            </Breath>\n");
                                }
                                "breath-tick" if !emitted_breath => {
                                    emitted_breath = true;
                                    out.push_str("          <Breath>\n            <symbol>breathMarkTick</symbol>\n            </Breath>\n");
                                }
                                "caesura" if !emitted_caesura => {
                                    emitted_caesura = true;
                                    out.push_str("          <Breath>\n            <symbol>caesura</symbol>\n            </Breath>\n");
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if active_tuplet_end.take().is_some() {
                    out.push_str("          <endTuplet/>\n");
                    let _ = active_tuplet_ratio.take();
                }
                if vi == 0 || !items.is_empty() {
                    let rem = measure_len_frac.sub(emitted_frac);
                    if rem.is_positive() {
                        if vi == 0 && emitted_frac.is_zero() {
                            out.push_str("          <Rest>\n");
                            if let Some((unc_lvl, _)) = measure_unc {
                                write_mscx_color_xml(&mut out, "            ", unc_lvl);
                            }
                            out.push_str("            <durationType>measure</durationType>\n");
                            if is_irregular_measure {
                                let _ = writeln!(
                                    out,
                                    "            <duration>{mlen_num}/{mlen_den}</duration>"
                                );
                            } else {
                                let _ = writeln!(
                                    out,
                                    "            <duration>{}/{}</duration>",
                                    cur_sig.0, cur_sig.1
                                );
                            }
                            out.push_str("            </Rest>\n");
                        } else {
                            for (rdt, rdots) in mscx_decompose_rests(rem) {
                                out.push_str("          <Rest>\n");
                                out.push_str("            <visible>0</visible>\n");
                                if rdots > 0 {
                                    let _ = writeln!(out, "            <dots>{rdots}</dots>");
                                }
                                let _ =
                                    writeln!(out, "            <durationType>{rdt}</durationType>");
                                out.push_str("            </Rest>\n");
                            }
                        }
                    }
                }

                if vi == 0 {
                    if hi < m_harms.len() {
                        let end_frac = emitted_frac.max(measure_len_frac);
                        let end_ticks = ((end_frac.num * (score.divisions as i128 * 4))
                            / end_frac.den.max(1)) as i64;
                        let mut harm_cursor = end_ticks;
                        while hi < m_harms.len() {
                            let target_tick = m_harms[hi].0.clamp(0, end_ticks);
                            let df = target_tick - harm_cursor;
                            if df != 0 {
                                write_mscx_location_xml(
                                    &mut out,
                                    "          ",
                                    0,
                                    df,
                                    score.divisions,
                                );
                                harm_cursor = target_tick;
                            }
                            write_mscx_harmony_event(&mut out, m_harms[hi].1, m_harms[hi].2);
                            hi += 1;
                        }
                        if harm_cursor != end_ticks {
                            write_mscx_location_xml(
                                &mut out,
                                "          ",
                                0,
                                end_ticks - harm_cursor,
                                score.divisions,
                            );
                        }
                    }
                    while ici < m_inst_changes.len() {
                        let (_, nm, tr) = m_inst_changes[ici];
                        write_mscx_instrument_change_xml(&mut out, &part.name, nm, tr);
                        ici += 1;
                    }
                    while exi < m_extra_events.len() {
                        let (_, ek, ev) = m_extra_events[exi];
                        write_mscx_extra_event(&mut out, ek, ev);
                        exi += 1;
                    }
                    while spi < m_spanners.len() {
                        let (_, _, ref sk, dm, df) = m_spanners[spi];
                        write_mscx_spanner_event(&mut out, sk, dm, df, score.divisions);
                        spi += 1;
                    }
                    if let Some(stops) = volta_stop_end.get(&m) {
                        for &(dm, df) in stops {
                            out.push_str("          <Spanner type=\"Volta\">\n");
                            out.push_str("            <prev>\n");
                            write_mscx_location_xml(
                                &mut out,
                                "              ",
                                dm,
                                df,
                                score.divisions,
                            );
                            out.push_str("              </prev>\n");
                            out.push_str("            </Spanner>\n");
                        }
                    }
                    match barline_right {
                        Some("light-heavy") => {
                            out.push_str("          <BarLine>\n");
                            out.push_str("            <subtype>end</subtype>\n");
                            out.push_str("            </BarLine>\n");
                        }
                        Some("double") => {
                            out.push_str("          <BarLine>\n");
                            out.push_str("            <subtype>double</subtype>\n");
                            out.push_str("            </BarLine>\n");
                        }
                        Some("dashed") => {
                            out.push_str("          <BarLine>\n");
                            out.push_str("            <subtype>dashed</subtype>\n");
                            out.push_str("            </BarLine>\n");
                        }
                        Some("dotted") => {
                            out.push_str("          <BarLine>\n");
                            out.push_str("            <subtype>dotted</subtype>\n");
                            out.push_str("            </BarLine>\n");
                        }
                        Some("heavy") => {
                            out.push_str("          <BarLine>\n");
                            out.push_str("            <subtype>heavy</subtype>\n");
                            out.push_str("            </BarLine>\n");
                        }
                        _ => {}
                    }
                }
                out.push_str("          </voice>\n");
            }
            if i == 0 {
                let nm1 = (m + 2) as u32;
                let next_attr = measure_attr(score, nm1);
                let next_new_page = next_attr.is_some_and(|a| a.new_page)
                    || score
                        .parts
                        .iter()
                        .any(|sp| part_measure_attr(sp, nm1).is_some_and(|a| a.new_page));
                let next_new_sys = next_attr.is_some_and(|a| a.new_system)
                    || score
                        .parts
                        .iter()
                        .any(|sp| part_measure_attr(sp, nm1).is_some_and(|a| a.new_system));
                if next_new_page {
                    out.push_str("        <LayoutBreak>\n          <subtype>page</subtype>\n          </LayoutBreak>\n");
                } else if next_new_sys {
                    out.push_str("        <LayoutBreak>\n          <subtype>line</subtype>\n          </LayoutBreak>\n");
                }
            }
            out.push_str("        </Measure>\n");
        }
        out.push_str("      </Staff>\n");
    }
    out.push_str("    </Score>\n");
    out.push_str("  </museScore>\n");
    out
}

/// File stem for the score inside `.mscz`: ASCII alphanumerics, `-`, `_`,
/// capped to at most 64 characters.
pub fn score_stem(title: &str) -> String {
    let mut s: String = title
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    if s.len() > 64 {
        s.truncate(64);
        s = s.trim_end_matches('-').to_string();
    }
    if s.is_empty() {
        s = "score".to_string();
    }
    s
}

fn container_xml(mscx_name: &str) -> String {
    let escaped = escape_xml(mscx_name);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<container>\n  <rootfiles>\n    <rootfile full-path=\"{escaped}\"/>\n    <rootfile full-path=\"score_style.mss\"/>\n  </rootfiles>\n</container>\n"
    )
}

/// Extract `full-path="..."` entries from `META-INF/container.xml`, rejecting
/// absolute paths and `..` directory traversal segments.
fn parse_container_rootfiles(container: &str) -> Result<Vec<String>, String> {
    let mut rootfiles = Vec::new();
    let mut search = 0usize;
    while let Some(rel) = container[search..].find("full-path=\"") {
        let s = search + rel + "full-path=\"".len();
        let Some(q) = container[s..].find('"') else {
            return Err("unterminated full-path attribute in container.xml".to_string());
        };
        let e = s + q;
        let path = &container[s..e];
        if path.is_empty()
            || path.starts_with('/')
            || path.starts_with('\\')
            || path.split(['/', '\\']).any(|seg| seg == "..")
        {
            return Err(format!(
                "unsafe rootfile full-path {path:?} in container.xml"
            ));
        }
        rootfiles.push(path.to_string());
        search = (e + 1).min(container.len());
    }
    Ok(rootfiles)
}

/// Lightweight XML well-formedness & `<Part>`/`<Staff>` parity check for `.mscx`.
fn check_mscx_structure(xml: &str) -> Result<(usize, usize), String> {
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    let mut stack: Vec<String> = Vec::new();
    let mut part_count = 0usize;
    let mut top_staff_count = 0usize;
    let mut root_count = 0usize;
    while i < bytes.len() {
        let Some(rel) = xml[i..].find('<') else {
            break;
        };
        i += rel;
        if xml[i..].starts_with("<!--") {
            let Some(end) = xml[i + 4..].find("-->") else {
                return Err("unclosed XML comment".to_string());
            };
            i += 4 + end + 3;
            continue;
        }
        if xml[i..].starts_with("<![CDATA[") {
            let Some(end) = xml[i + 9..].find("]]>") else {
                return Err("unclosed CDATA section".to_string());
            };
            i += 9 + end + 3;
            continue;
        }
        if xml[i..].starts_with("<?") {
            let Some(end) = xml[i + 2..].find("?>") else {
                return Err("unclosed XML processing instruction".to_string());
            };
            i += 2 + end + 2;
            continue;
        }
        if xml[i..].starts_with("<!") {
            let Some(end) = xml[i + 2..].find('>') else {
                return Err("unclosed XML declaration".to_string());
            };
            i += 2 + end + 1;
            continue;
        }
        let Some(gt_rel) = xml[i..].find('>') else {
            return Err("unclosed XML tag".to_string());
        };
        let tag_inner = &xml[i + 1..i + gt_rel];
        i += gt_rel + 1;
        let trimmed = tag_inner.trim();
        if trimmed.is_empty() {
            return Err("empty XML tag <>".to_string());
        }
        if let Some(rest) = trimmed.strip_prefix('/') {
            let name = rest.split_whitespace().next().unwrap_or("");
            match stack.pop() {
                Some(open) if open == name => {}
                Some(open) => {
                    return Err(format!("mismatched closing tag </{name}> for <{open}>"));
                }
                None => {
                    return Err(format!("unexpected closing tag </{name}>"));
                }
            }
        } else {
            let self_closing = trimmed.ends_with('/');
            let name_src = trimmed.trim_end_matches('/');
            let name = name_src
                .split(|c: char| c.is_whitespace() || c == '/')
                .next()
                .unwrap_or("");
            if name.is_empty() {
                return Err("malformed XML opening tag".to_string());
            }
            if stack.is_empty() {
                root_count += 1;
            }
            if stack.last().map(String::as_str) == Some("Part") && name == "Staff" {
                part_count += 1;
            } else if stack.last().map(String::as_str) == Some("Score") && name == "Staff" {
                top_staff_count += 1;
            }
            if name == "color" {
                validate_mscx_color_tag(name_src)?;
            }
            if !self_closing {
                stack.push(name.to_string());
            }
        }
    }
    if !stack.is_empty() {
        return Err(format!("unclosed XML tag(s): {}", stack.join(", ")));
    }
    if root_count != 1 {
        return Err(format!("expected 1 XML root element, found {root_count}"));
    }
    Ok((part_count, top_staff_count))
}

fn score_style_mss(has_multirest: bool, hide_empty_staves: bool) -> String {
    let mut out = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<museScore version=\"4.20\">\n  <Style>\n",
    );
    if has_multirest {
        out.push_str("    <createMultiMeasureRests>1</createMultiMeasureRests>\n");
    }
    if hide_empty_staves {
        out.push_str("    <hideEmptyStaves>1</hideEmptyStaves>\n");
    }
    out.push_str("    <Spatium>1.74978</Spatium>\n  </Style>\n</museScore>\n");
    out
}

// ---------------------------------------------------------------------------
// SER (Symbol Error Rate)
// ---------------------------------------------------------------------------

/// Symbol Error Rate report: Levenshtein distance over symbol sequences,
/// normalised by the reference length (`ser = distance / ref_len`).
///
/// A symbol is one note/rest event rendered as
/// `"p{part}:R|m{midi}:d{dur_ticks}:v{voice}"`, in score order (parts in
/// input order, then `(start_ticks, voice, midi)`). Rests count as symbols,
/// so a dropped rest is one deletion. Values above 1.0 are possible when
/// the hypothesis inserts more symbols than the reference holds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SerReport {
    pub distance: usize,
    pub ref_len: usize,
    pub hyp_len: usize,
    pub ser: f64,
}

/// Levenshtein edit distance over symbol sequences (insert/delete/substitute
/// cost 1). Time O(a*b), memory O(min(a,b)).
pub fn levenshtein(a: &[String], b: &[String]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    // Keep the shorter sequence on the inner axis.
    let (short, long) = if b.len() < a.len() { (b, a) } else { (a, b) };
    let mut prev: Vec<usize> = (0..=short.len()).collect();
    let mut curr = vec![0usize; short.len() + 1];
    for (i, l) in long.iter().enumerate() {
        curr[0] = i + 1;
        for (j, s) in short.iter().enumerate() {
            let sub = prev[j] + usize::from(l != s);
            let ins = curr[j] + 1;
            let del = prev[j + 1] + 1;
            curr[j + 1] = sub.min(ins).min(del);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[short.len()]
}

/// Canonical symbol sequence for a parsed [`Score`].
pub fn score_symbols(score: &Score) -> Vec<String> {
    let mut out = Vec::new();
    for (pi, part) in score.parts.iter().enumerate() {
        for g in &part.groups {
            for m in &g.members {
                if m.rest {
                    out.push(format!("p{pi}:R:d{}:v{}", g.dur_ticks, g.voice));
                } else {
                    out.push(format!("p{pi}:m{}:d{}:v{}", m.midi, g.dur_ticks, g.voice));
                }
            }
        }
    }
    out
}

/// SER over two symbol sequences.
pub fn ser_for_symbols(reference: &[String], hypothesis: &[String]) -> SerReport {
    let distance = levenshtein(reference, hypothesis);
    let ser = if reference.is_empty() {
        if hypothesis.is_empty() {
            0.0
        } else {
            hypothesis.len() as f64
        }
    } else {
        distance as f64 / reference.len() as f64
    };
    SerReport {
        distance,
        ref_len: reference.len(),
        hyp_len: hypothesis.len(),
        ser,
    }
}

/// Parse both inputs with [`parse_score`] (canonical tick order) and report
/// SER of hypothesis against reference, with the two symbol sequences.
pub fn ser_for_inputs(
    reference: &ScoreInput,
    hypothesis: &ScoreInput,
) -> Result<(SerReport, Vec<String>, Vec<String>), String> {
    let (ref_score, _) = parse_score(reference).map_err(|e| format!("reference: {e}"))?;
    let (hyp_score, _) = parse_score(hypothesis).map_err(|e| format!("hypothesis: {e}"))?;
    let ref_syms = score_symbols(&ref_score);
    let hyp_syms = score_symbols(&hyp_score);
    let report = ser_for_symbols(&ref_syms, &hyp_syms);
    Ok((report, ref_syms, hyp_syms))
}

fn pack_mscz_with_style(
    title: &str,
    mscx: &str,
    has_multirest: bool,
    hide_empty_staves: bool,
) -> Result<Vec<u8>, String> {
    let stem = score_stem(title);
    let mscx_name = format!("{stem}.mscx");
    let mut buf = Cursor::new(Vec::with_capacity(mscx.len() / 4 + 512));
    {
        let mut zip = zip::ZipWriter::new(&mut buf);
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        let deflated = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .compression_level(Some(1));
        zip.start_file("META-INF/container.xml", stored)
            .map_err(|e| format!("zip container.xml: {e}"))?;
        zip.write_all(container_xml(&mscx_name).as_bytes())
            .map_err(|e| format!("zip container.xml: {e}"))?;
        zip.start_file(mscx_name, deflated)
            .map_err(|e| format!("zip score: {e}"))?;
        zip.write_all(mscx.as_bytes())
            .map_err(|e| format!("zip score: {e}"))?;
        zip.start_file("score_style.mss", stored)
            .map_err(|e| format!("zip score_style.mss: {e}"))?;
        zip.write_all(score_style_mss(has_multirest, hide_empty_staves).as_bytes())
            .map_err(|e| format!("zip score_style.mss: {e}"))?;
        zip.finish().map_err(|e| format!("zip finish: {e}"))?;
    }
    Ok(buf.into_inner())
}

/// Pack rendered `.mscx` into `.mscz` bytes using an explicit title stem.
pub fn pack_mscz_for_title(title: &str, mscx: &str) -> Result<Vec<u8>, String> {
    pack_mscz_with_style(title, mscx, false, false)
}

/// Pack rendered `.mscx` into `.mscz` bytes (deflated zip with
/// `META-INF/container.xml`, `<stem>.mscx`, and `score_style.mss`).
pub fn pack_mscz(score: &Score, mscx: &str) -> Result<Vec<u8>, String> {
    let has_multirest = score
        .measure_attrs
        .iter()
        .chain(score.parts.iter().flat_map(|p| p.measure_attrs.iter()))
        .any(|a| a.full.as_deref().and_then(|f| f.multirest).is_some());
    let hide_empty_staves = score_has_hidden_staff(score);
    pack_mscz_with_style(&score.title, mscx, has_multirest, hide_empty_staves)
}

/// Render a [`Score`] to `.mscx` and pack it directly into `.mscz` bytes in
/// one call.
pub fn pack_mscz_bytes(score: &Score, losses: &mut LossTable) -> Result<Vec<u8>, String> {
    let mscx = to_mscx(score, losses);
    pack_mscz(score, &mscx)
}

/// Extracted contents of an `.mscz` archive returned by [`read_mscz`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MsczContents {
    pub root_mscx_path: String,
    pub mscx: String,
    pub style_mss: Option<String>,
    pub entries: Vec<String>,
}

/// Maximum uncompressed size (64 MiB) allowed when reading an entry from an
/// `.mscz` archive. Protects untrusted callers (including web/WASM) against
/// zip-bomb OOMs.
pub const MAX_MSCZ_ENTRY_BYTES: u64 = 64 * 1024 * 1024;

/// Read a zip entry into a UTF-8 `String`, refusing entries whose declared or
/// actual decompressed size exceeds `max_bytes` before allocating unboundedly.
fn read_bounded_utf8<R: Read>(
    reader: R,
    declared_size: u64,
    name: &str,
    max_bytes: u64,
) -> Result<String, String> {
    if declared_size > max_bytes {
        return Err(format!(
            "{name:?} exceeds maximum uncompressed size ({declared_size} > {max_bytes} bytes)"
        ));
    }
    let mut buf = Vec::with_capacity(declared_size.min(1024 * 1024) as usize);
    reader
        .take(max_bytes + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("cannot read {name:?}: {e}"))?;
    if buf.len() as u64 > max_bytes {
        return Err(format!(
            "{name:?} exceeds maximum uncompressed size ({max_bytes} bytes)"
        ));
    }
    String::from_utf8(buf).map_err(|e| format!("cannot read {name:?}: {e}"))
}

/// Inspect and extract the root `.mscx` score, optional `.mss` style sheet,
/// and archive entry list from `.mscz` zip bytes.
pub fn read_mscz(bytes: &[u8]) -> Result<MsczContents, String> {
    let mut zip =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("not a readable zip: {e}"))?;
    let entries: Vec<String> = zip.file_names().map(str::to_string).collect();

    let container = {
        let f = zip
            .by_name("META-INF/container.xml")
            .map_err(|_| "missing META-INF/container.xml".to_string())?;
        let sz = f.size();
        read_bounded_utf8(f, sz, "META-INF/container.xml", MAX_MSCZ_ENTRY_BYTES)?
    };

    let rootfiles = parse_container_rootfiles(&container)?;

    let root_mscx_path = rootfiles
        .iter()
        .find(|p| p.ends_with(".mscx"))
        .cloned()
        .ok_or_else(|| format!("container.xml has no .mscx rootfile (found {rootfiles:?})"))?;

    let mscx = {
        let f = zip
            .by_name(&root_mscx_path)
            .map_err(|_| format!("rootfile {root_mscx_path:?} missing from zip"))?;
        let sz = f.size();
        read_bounded_utf8(f, sz, &root_mscx_path, MAX_MSCZ_ENTRY_BYTES)?
    };

    let style_path = rootfiles
        .iter()
        .find(|p| p.ends_with(".mss"))
        .cloned()
        .or_else(|| {
            entries
                .iter()
                .find(|p| p.as_str() == "score_style.mss" || p.ends_with(".mss"))
                .cloned()
        });

    let style_mss = match style_path {
        Some(path) => match zip.by_name(&path) {
            Ok(f) => {
                let sz = f.size();
                Some(read_bounded_utf8(f, sz, &path, MAX_MSCZ_ENTRY_BYTES)?)
            }
            Err(_) => None,
        },
        None => None,
    };

    Ok(MsczContents {
        root_mscx_path,
        mscx,
        style_mss,
        entries,
    })
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

/// Validate a raw [`ScoreInput`] before conversion.
/// Errors: structural problems that make conversion fail; warnings: things
/// conversion will normalise (unsorted onsets, explicit rests, gaps).
pub fn validate_notes(input: &ScoreInput) -> Vec<Issue> {
    let mut out = Vec::new();
    if input.divisions == 0 {
        out.push(error(
            "notes-divisions",
            "divisions must be positive".to_string(),
        ));
    }
    let beats = input.time.map(|t| t.beats).unwrap_or(4);
    let beat_type = input.time.map(|t| t.beat_type).unwrap_or(4);
    if beats == 0 || beat_type == 0 {
        out.push(error(
            "notes-time",
            "time beats and beat_type must be positive".to_string(),
        ));
    } else if !matches!(beat_type, 1 | 2 | 4 | 8 | 16 | 32) {
        out.push(error(
            "notes-time",
            format!("unsupported beat_type {beat_type}"),
        ));
    }
    let parts: Vec<(&str, &[NoteInput])> = if !input.parts.is_empty() {
        input
            .parts
            .iter()
            .map(|p| (p.name.as_str(), p.notes.as_slice()))
            .collect()
    } else {
        vec![(
            input.part_name.as_deref().unwrap_or("Part 1"),
            input.notes.as_slice(),
        )]
    };
    if parts.iter().all(|(_, n)| n.is_empty()) {
        out.push(error("notes-empty", "score has no notes".to_string()));
        return out;
    }
    for (pname, notes) in &parts {
        let mut prev_onset = -1.0f64;
        let mut seen_gap = false;
        let mut cursor = 0.0f64;
        for (i, n) in notes.iter().enumerate() {
            let here = format!("part {pname:?} note {i}");
            if !n.onset.is_finite() || !n.dur.is_finite() {
                out.push(error(
                    "notes-finite",
                    format!("{here}: onset/dur must be finite"),
                ));
                continue;
            }
            if n.onset < 0.0 {
                out.push(error(
                    "notes-onset",
                    format!("{here}: negative onset {}", n.onset),
                ));
            }
            if n.dur <= 0.0 {
                out.push(error(
                    "notes-duration",
                    format!("{here}: non-positive dur {}", n.dur),
                ));
            }
            if n.voice == 0 {
                out.push(error("notes-voice", format!("{here}: voice must be >= 1")));
            }
            if n.onset < prev_onset {
                out.push(warning(
                    "notes-unsorted",
                    format!("{here}: onsets not in order (converter sorts)"),
                ));
            }
            prev_onset = n.onset;
            if n.onset > cursor + 1e-9 {
                seen_gap = true;
            }
            cursor = cursor.max(n.onset + n.dur.max(0.0));
            let is_rest = n.rest
                || n.pitch
                    .as_ref()
                    .map(|p| p.trim().is_empty())
                    .unwrap_or(true);
            if !is_rest {
                match parse_pitch(n.pitch.as_ref().unwrap()) {
                    Ok((_, _, _, midi, cents)) => {
                        if !(0..=127).contains(&midi) {
                            out.push(error("notes-range", format!("{here}: out of MIDI range")));
                        }
                        if cents.is_some() {
                            out.push(warning(
                                "notes-microtone",
                                format!("{here}: cents suffix will be rounded to MIDI {midi}"),
                            ));
                        }
                    }
                    Err(e) => out.push(error("notes-pitch", format!("{here}: {e}"))),
                }
            }
        }
        if seen_gap {
            out.push(warning(
                "notes-gaps",
                format!("part {pname:?}: onset gaps will be filled with rests"),
            ));
        }
    }
    out
}

fn read_tag_value(xml: &str, start: usize, tag: &str) -> Option<(i64, usize)> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let s = xml[start..].find(&open)? + start + open.len();
    let e = xml[s..].find(&close)? + s;
    let v = xml[s..e].trim().parse::<i64>().ok()?;
    Some((v, e + close.len()))
}

fn read_beats_value(xml: &str, start: usize) -> Option<(i64, usize)> {
    let open = "<beats>";
    let close = "</beats>";
    let s = xml[start..].find(open)? + start + open.len();
    let e = xml[s..].find(close)? + s;
    let raw = xml[s..e].trim();
    let v = if raw.contains('+') {
        let mut sum = 0i64;
        for part in raw.split('+') {
            sum = sum.checked_add(part.trim().parse::<i64>().ok()?)?;
        }
        sum
    } else {
        raw.parse::<i64>().ok()?
    };
    Some((v, e + close.len()))
}

fn read_time_pairs(xml: &str) -> Option<Vec<(i64, i64)>> {
    let tb_start = find_open_tag(xml, "time")?;
    let tb_end = xml[tb_start..].find("</time>").map(|e| tb_start + e)?;
    let tb = &xml[tb_start..tb_end];
    // Ignore <interchangeable>...</interchangeable> alternate meters when computing measure capacity.
    let active_tb = if let Some(ic_start) = find_open_tag(tb, "interchangeable") {
        if let Some(ic_end) = tb[ic_start..].find("</interchangeable>") {
            format!(
                "{}{}",
                &tb[..ic_start],
                &tb[ic_start + ic_end + "</interchangeable>".len()..]
            )
        } else {
            tb[..ic_start].to_string()
        }
    } else {
        tb.to_string()
    };
    let mut beats_list = Vec::new();
    let mut pos = 0;
    while let Some((b, next)) = read_beats_value(&active_tb, pos) {
        beats_list.push(b);
        pos = next;
    }
    let mut btype_list = Vec::new();
    let mut pos = 0;
    while let Some((bt, next)) = read_tag_value(&active_tb, pos, "beat-type") {
        btype_list.push(bt);
        pos = next;
    }
    if beats_list.is_empty() || btype_list.is_empty() {
        return None;
    }
    let pairs: Vec<(i64, i64)> = beats_list.into_iter().zip(btype_list).collect();
    Some(pairs)
}

fn expected_ticks_for_time_pairs(pairs: &[(i64, i64)], divisions: i64) -> i128 {
    let mut acc = MscxFrac::ZERO;
    for &(b, bt) in pairs {
        if b > 0 && bt > 0 {
            acc = acc.add(MscxFrac::new(b as i128 * 4, bt as i128));
        }
    }
    if acc.is_zero() {
        return divisions as i128 * 4;
    }
    (acc.num.saturating_mul(divisions as i128) / acc.den.max(1)).max(1)
}

/// Return the largest UTF-8 char boundary in `s` at or before `idx`.
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Find the byte offset of the next `<tag>` or `<tag ...>` opening tag in `s`.
fn find_open_tag(s: &str, tag: &str) -> Option<usize> {
    let needle = format!("<{tag}");
    let mut off = 0;
    while let Some(rel) = s[off..].find(&needle) {
        let pos = off + rel;
        let after = pos + needle.len();
        if let Some(&b) = s.as_bytes().get(after) {
            if b == b'>' || b.is_ascii_whitespace() {
                return Some(pos);
            }
        }
        off = after;
    }
    None
}

fn is_valid_xml_entity_or_char_ref(tail: &str) -> bool {
    if tail.starts_with("&amp;")
        || tail.starts_with("&lt;")
        || tail.starts_with("&gt;")
        || tail.starts_with("&quot;")
        || tail.starts_with("&apos;")
    {
        return true;
    }
    let Some(rest) = tail.strip_prefix("&#") else {
        return false;
    };
    let bytes = rest.as_bytes();
    if let Some((&first, after_prefix)) = bytes.split_first() {
        if first == b'x' || first == b'X' {
            let n = after_prefix
                .iter()
                .take_while(|b| b.is_ascii_hexdigit())
                .count();
            return n > 0 && after_prefix.get(n) == Some(&b';');
        }
    }
    let n = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    n > 0 && bytes.get(n) == Some(&b';')
}

/// Validate a MusicXML document (ours or foreign):
/// declaration, `score-partwise version="3.1"` or `"4.0"`, per-measure
/// duration sums honouring `<backup>`/`<forward>`, positive durations, pitched
/// notes with step+octave, and no unescaped `&` in text.
pub fn validate_musicxml(xml: &str) -> Vec<Issue> {
    let mut out = Vec::new();
    if !xml.starts_with("<?xml") {
        out.push(error(
            "xml-declaration",
            "missing <?xml declaration".to_string(),
        ));
    }
    match xml.find("<score-partwise") {
        None => {
            out.push(error(
                "xml-root",
                "missing <score-partwise> root".to_string(),
            ));
            return out;
        }
        Some(p) => {
            let head_end = floor_char_boundary(xml, p + 200);
            let head = &xml[p..head_end];
            if !head.contains("version=\"3.1\"") && !head.contains("version=\"4.0\"") {
                out.push(error(
                    "xml-version",
                    "score-partwise version must be \"3.1\" or \"4.0\" for this pipeline"
                        .to_string(),
                ));
            }
        }
    }
    // Unescaped-& scan: every '&' must start a predefined XML entity or numeric character reference.
    let bytes = xml.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' && !is_valid_xml_entity_or_char_ref(&xml[i..]) {
            out.push(error("xml-escape", format!("unescaped '&' at byte {i}")));
            break;
        }
        i += 1;
    }
    // Per-measure duration simulation.
    let mut divisions = read_tag_value(xml, 0, "divisions")
        .map(|(v, _)| v)
        .unwrap_or(1);
    if divisions <= 0 {
        out.push(error(
            "xml-divisions",
            "divisions must be positive".to_string(),
        ));
        return out;
    }
    let mut time_pairs = read_time_pairs(xml).unwrap_or_else(|| vec![(4, 4)]);
    if time_pairs.iter().any(|&(b, bt)| b <= 0 || bt <= 0) {
        out.push(error(
            "xml-time",
            "time beats/beat-type must be positive".to_string(),
        ));
        return out;
    }
    let init_divisions = divisions;
    let init_time_pairs = time_pairs.clone();
    let mut expected = expected_ticks_for_time_pairs(&time_pairs, divisions);
    let mut senza_misura = false;
    let mut pos = 0;
    let mut mnum = 0;
    let mut note_count = 0;
    while let Some(mp) = xml[pos..].find("<measure") {
        mnum += 1;
        let mstart = pos + mp;
        if xml[pos..mstart].contains("<part ") {
            divisions = init_divisions;
            time_pairs = init_time_pairs.clone();
            expected = expected_ticks_for_time_pairs(&time_pairs, divisions);
            senza_misura = false;
        }
        let mend = match xml[mstart..].find("</measure>") {
            Some(e) => mstart + e,
            None => {
                out.push(error(
                    "xml-measure",
                    format!("measure {mnum}: missing </measure>"),
                ));
                break;
            }
        };
        let body = &xml[mstart..mend];
        let is_implicit = body
            .find('>')
            .is_some_and(|e| body[..e].contains("implicit=\"yes\""));
        if let Some((md, _)) = read_tag_value(body, 0, "divisions") {
            if md > 0 {
                divisions = md;
                expected = expected_ticks_for_time_pairs(&time_pairs, divisions);
            } else {
                out.push(error(
                    "xml-divisions",
                    format!("measure {mnum}: divisions must be positive (got {md})"),
                ));
            }
        }
        if body.contains("<senza-misura") {
            senza_misura = true;
        } else if let Some(pairs) = read_time_pairs(body) {
            if pairs.iter().all(|&(b, bt)| b > 0 && bt > 0) {
                time_pairs = pairs;
                expected = expected_ticks_for_time_pairs(&time_pairs, divisions);
                senza_misura = false;
            }
        }
        let mut t = 0i128;
        let mut k = 0;
        let mut ctx = 0u8; // 0 none, 1 note, 2 backup, 3 forward, 4 attributes(skip)
        let mut chord_tone = false;
        while k < body.len() {
            if body.as_bytes()[k] != b'<' {
                match body[k..].find('<') {
                    Some(rel) => k += rel,
                    None => break,
                }
                continue;
            }
            if body[k..].starts_with("<note>") || body[k..].starts_with("<note ") {
                ctx = 1;
                chord_tone = false;
                k += 6;
            } else if body[k..].starts_with("<chord") && ctx == 1 {
                // A chord tone shares the previous note's onset: per the
                // MusicXML spec its duration does not advance time.
                chord_tone = true;
                k += 6;
            } else if body[k..].starts_with("<backup>") {
                ctx = 2;
                k += 8;
            } else if body[k..].starts_with("<forward>") {
                ctx = 3;
                k += 9;
            } else if body[k..].starts_with("<attributes>") {
                ctx = 4;
                k += 12;
            } else if body[k..].starts_with("</note>")
                || body[k..].starts_with("</backup>")
                || body[k..].starts_with("</forward>")
                || body[k..].starts_with("</attributes>")
            {
                ctx = 0;
                k += 1;
            } else if body[k..].starts_with("<divisions>") && ctx == 4 {
                if let Some((md, next)) = read_tag_value(body, k, "divisions") {
                    if md > 0 {
                        divisions = md;
                        expected = expected_ticks_for_time_pairs(&time_pairs, divisions);
                    }
                    k = next;
                } else {
                    k += 1;
                }
            } else if body[k..].starts_with("<duration>") {
                match read_tag_value(body, k, "duration") {
                    Some((v, next)) => {
                        if ctx == 4 {
                            // divisions inside attributes: not a time advance.
                        } else if v <= 0 {
                            out.push(error(
                                "xml-duration",
                                format!("measure {mnum}: non-positive duration {v}"),
                            ));
                        } else if ctx == 2 {
                            t = t.saturating_sub(v as i128);
                        } else if ctx == 1 && chord_tone {
                            // Chord tone: shares onset, no time advance.
                        } else {
                            t = t.saturating_add(v as i128);
                        }
                        k = next;
                    }
                    None => {
                        out.push(error(
                            "xml-duration",
                            format!("measure {mnum}: bad <duration>"),
                        ));
                        k += 1;
                    }
                }
            } else {
                k += 1;
            }
        }
        let has_meter_mismatch = body.contains("printed_meter_mismatch");
        if is_implicit {
            if t <= 0 || (!senza_misura && t > expected) {
                out.push(error(
                    "xml-measure-sum",
                    format!("measure {mnum}: implicit pickup durations sum to {t} ticks, expected 1..={expected}"),
                ));
            }
        } else if senza_misura {
            if t <= 0 {
                out.push(error(
                    "xml-measure-sum",
                    format!(
                        "measure {mnum}: senza-misura durations sum to {t} ticks, expected > 0"
                    ),
                ));
            }
        } else if t != expected {
            if has_meter_mismatch {
                out.push(Issue {
                    severity: "warning".to_string(),
                    code: "xml-measure-sum".to_string(),
                    message: format!("measure {mnum}: printed_meter_mismatch durations sum to {t} ticks, expected {expected}"),
                });
            } else {
                out.push(error(
                    "xml-measure-sum",
                    format!("measure {mnum}: durations sum to {t} ticks, expected {expected}"),
                ));
            }
        }
        // Pitched-note completeness within this measure.
        let mut n = 0;
        let mut nn = 0;
        while let Some(p) = find_open_tag(&body[nn..], "note") {
            n += 1;
            let ns = nn + p;
            let ne = body[ns..]
                .find("</note>")
                .map(|e| ns + e)
                .unwrap_or(body.len());
            let nb = &body[ns..ne];
            note_count += 1;
            if !nb.contains("<rest") && !nb.contains("<rest/>") {
                if !(nb.contains("<step>") && nb.contains("<octave>"))
                    && !(nb.contains("<display-step>") && nb.contains("<display-octave>"))
                {
                    out.push(error(
                        "xml-pitch",
                        format!("measure {mnum}: pitched note without step+octave"),
                    ));
                }
                // Grace notes correctly carry no `<duration>` (they steal
                // no time); requiring one would reject valid notation.
                if !nb.contains("<grace") && !nb.contains("<duration>") {
                    out.push(error(
                        "xml-duration",
                        format!("measure {mnum}: note without duration"),
                    ));
                }
            }
            if ne >= body.len() {
                break;
            }
            nn = ne + "</note>".len();
        }
        if n == 0 {
            out.push(warning(
                "xml-empty-measure",
                format!("measure {mnum}: no notes"),
            ));
        }
        pos = mend + "</measure>".len();
    }
    if mnum == 0 {
        out.push(error(
            "xml-nomeasures",
            "no <measure> elements found".to_string(),
        ));
    }
    if note_count == 0 {
        out.push(warning(
            "xml-nonotes",
            "no <note> elements found".to_string(),
        ));
    }
    out
}

/// Validate `.mscz` bytes: readable zip, `META-INF/container.xml` present,
/// rootfile entry present and ending in `.mscx`, score entry parseable with
/// `<museScore>` root and at least one `<Measure>`.
pub fn validate_mscz(data: &[u8]) -> Vec<Issue> {
    let mut out = Vec::new();
    let mut zip = match zip::ZipArchive::new(Cursor::new(data)) {
        Ok(z) => z,
        Err(e) => {
            out.push(error("mscz-zip", format!("not a readable zip: {e}")));
            return out;
        }
    };
    let container = match zip.by_name("META-INF/container.xml") {
        Ok(f) => {
            let sz = f.size();
            match read_bounded_utf8(f, sz, "META-INF/container.xml", MAX_MSCZ_ENTRY_BYTES) {
                Ok(s) => s,
                Err(e) => {
                    out.push(error("mscz-container", e));
                    String::new()
                }
            }
        }
        Err(_) => {
            out.push(error(
                "mscz-container",
                "missing META-INF/container.xml".to_string(),
            ));
            String::new()
        }
    };
    if !container.is_empty() {
        let rootfiles = match parse_container_rootfiles(&container) {
            Ok(r) => r,
            Err(e) => {
                out.push(error("mscz-container", e));
                return out;
            }
        };
        if rootfiles.is_empty() {
            out.push(error(
                "mscz-container",
                "container.xml has no rootfile full-path".to_string(),
            ));
        } else {
            let mscx_target = rootfiles.iter().find(|p| p.ends_with(".mscx")).cloned();
            for rf in &rootfiles {
                if zip.index_for_name(rf).is_none() {
                    out.push(error(
                        "mscz-score",
                        format!("container points at {rf:?} but it is not in the zip"),
                    ));
                } else if rf.ends_with(".mss") {
                    if let Ok(f) = zip.by_name(rf) {
                        let sz = f.size();
                        if let Err(e) = read_bounded_utf8(f, sz, rf, MAX_MSCZ_ENTRY_BYTES) {
                            out.push(error("mscz-style", e));
                        }
                    }
                }
            }
            match mscx_target {
                None => out.push(error(
                    "mscz-container",
                    format!("container.xml has no .mscx rootfile (found {rootfiles:?})"),
                )),
                Some(target) => {
                    if let Ok(f) = zip.by_name(&target) {
                        let sz = f.size();
                        match read_bounded_utf8(f, sz, &target, MAX_MSCZ_ENTRY_BYTES) {
                            Err(e) => {
                                out.push(error("mscz-score", e));
                            }
                            Ok(s) => {
                                if !s.contains("<museScore") {
                                    out.push(error(
                                        "mscz-score",
                                        format!("{target}: missing <museScore> root"),
                                    ));
                                }
                                if !s.contains("<Measure>") && !s.contains("<Measure ") {
                                    out.push(error(
                                        "mscz-score",
                                        format!("{target}: no <Measure> found"),
                                    ));
                                }
                                match check_mscx_structure(&s) {
                                    Err(e) => {
                                        out.push(error("mscz-score", format!("{target}: {e}")));
                                    }
                                    Ok((parts_n, staves_n)) => {
                                        if parts_n > 0 && staves_n > 0 && parts_n != staves_n {
                                            out.push(error(
                                                "mscz-score",
                                                format!(
                                                    "{target}: <Part> count ({parts_n}) != top-level <Staff> count ({staves_n})"
                                                ),
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Example + tests
// ---------------------------------------------------------------------------

/// Small two-bar example input (also used by the `example` CLI subcommand).
pub fn example_input() -> ScoreInput {
    ScoreInput {
        title: Some("Two-Voice Prelude".to_string()),
        composer: Some("Example".to_string()),
        divisions: SCORE_DIVISIONS,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        key_fifths: 0,
        parts: vec![PartInput {
            name: "Piano".to_string(),
            notes: vec![
                NoteInput::note("C4", 0.0, 1.0),
                NoteInput::note("E4", 1.0, 1.0),
                NoteInput::note("G4", 2.0, 1.0),
                NoteInput::note("C5", 3.0, 1.0),
                NoteInput::note("G4", 4.0, 1.5),
                NoteInput::note("E4", 5.5, 0.5),
                NoteInput::note("D4", 6.0, 1.0),
                NoteInput::note("C4", 7.0, 1.0),
            ],
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simple_score() -> (Score, LossTable) {
        parse_score(&example_input()).expect("example parses")
    }

    #[test]
    fn pitch_shapes() {
        assert!(parse_pitch("C4").is_ok());
        assert!(parse_pitch("F#5").is_ok());
        assert!(parse_pitch("Bb3").is_ok());
        assert!(parse_pitch("Gx2").is_ok());
        assert!(parse_pitch("H4").is_err());
        assert!(parse_pitch("C").is_err());
        assert!(parse_pitch("C###4").is_err());
        let (_, _, _, midi, cents) = parse_pitch("A4+80c").unwrap();
        assert_eq!(cents, Some(80));
        assert_eq!(midi, 70); // A#4
    }

    #[test]
    fn quantize_common_values() {
        assert_eq!(quantize_duration(480, 480), ("quarter", 0, 480));
        assert_eq!(quantize_duration(720, 480), ("quarter", 1, 720));
        assert_eq!(quantize_duration(1920, 480), ("whole", 0, 1920));
    }

    #[test]
    fn musicxml_roundtrip_validates() {
        let (score, _) = simple_score();
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert!(xml.contains("<score-partwise version=\"3.1\">"));
        let issues = validate_musicxml(&xml);
        let errs: Vec<_> = issues.iter().filter(|i| i.severity == "error").collect();
        assert!(errs.is_empty(), "errors: {errs:?}");
    }

    #[test]
    fn simultaneous_notes_form_chord() {
        let input: ScoreInput = serde_json::from_value(serde_json::json!({
            "notes": [
                {"pitch": "C4", "onset": 0.0, "dur": 1.0},
                {"pitch": "E4", "onset": 0.0, "dur": 1.0}
            ]
        }))
        .unwrap();
        let (score, losses) = parse_score(&input).unwrap();
        assert_eq!(score.parts[0].groups.len(), 1);
        assert_eq!(score.parts[0].groups[0].members.len(), 2);
        assert!(losses.is_lossless());
        let mut l2 = LossTable::default();
        let xml = to_musicxml(&score, &mut l2);
        assert!(xml.contains("<chord/>"));
        assert!(!has_errors(&validate_musicxml(&xml)));
    }

    #[test]
    fn ties_span_barlines() {
        let input: ScoreInput = serde_json::from_value(serde_json::json!({
            "notes": [{"pitch": "C4", "onset": 3.0, "dur": 2.0}]
        }))
        .unwrap();
        let (score, _) = parse_score(&input).unwrap();
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert!(xml.contains("<tie type=\"start\"/>"));
        assert!(xml.contains("<tie type=\"stop\"/>"));
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "{issues:?}");
    }

    #[test]
    fn loss_table_records_microtone_and_clamp() {
        let input: ScoreInput = serde_json::from_value(serde_json::json!({
            "notes": [
                {"pitch": "A4+30c", "onset": 0.0, "dur": 1.0},
                {"pitch": "C4", "onset": 0.5, "dur": 1.0}
            ]
        }))
        .unwrap();
        let (_, losses) = parse_score(&input).unwrap();
        assert!(losses
            .entries
            .iter()
            .any(|e| e.kind == "pitch-microtone-rounded"));
        assert!(losses.entries.iter().any(|e| e.kind == "overlap-clamped"));
    }

    #[test]
    fn mscz_roundtrip_validates() {
        let (score, _) = simple_score();
        let mut losses = LossTable::default();
        let mscx = to_mscx(&score, &mut losses);
        let data = pack_mscz(&score, &mscx).expect("pack");
        let issues = validate_mscz(&data);
        assert!(!has_errors(&issues), "{issues:?}");
    }

    #[test]
    fn validators_catch_bad_input() {
        let bad: ScoreInput = serde_json::from_value(serde_json::json!({
            "notes": [{"pitch": "H9", "onset": -1.0, "dur": 0.0}]
        }))
        .unwrap();
        let issues = validate_notes(&bad);
        assert!(has_errors(&issues));
        assert!(validate_musicxml("<plumbing/>")
            .iter()
            .any(|i| i.severity == "error"));
        assert!(validate_mscz(b"nope").iter().any(|i| i.severity == "error"));
    }

    fn syms(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn ser_identical_is_zero() {
        let (score, _) = simple_score();
        let s = score_symbols(&score);
        let r = ser_for_symbols(&s, &s);
        assert_eq!(r.distance, 0);
        assert_eq!(r.ref_len, s.len());
        assert_eq!(r.ser, 0.0);
    }

    #[test]
    fn ser_counts_substitution_insertion_deletion() {
        let r = ser_for_symbols(&syms(&["a", "b", "c"]), &syms(&["a", "x", "c"]));
        assert_eq!(r.distance, 1);
        assert!((r.ser - 1.0 / 3.0).abs() < 1e-12);
        let ins = ser_for_symbols(&syms(&["a", "b"]), &syms(&["a", "x", "b"]));
        assert_eq!(ins.distance, 1);
        assert!((ins.ser - 0.5).abs() < 1e-12);
        let del = ser_for_symbols(&syms(&["a", "x", "b"]), &syms(&["a", "b"]));
        assert_eq!(del.distance, 1);
        assert!((del.ser - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn ser_empty_reference_edge() {
        let both = ser_for_symbols(&[], &[]);
        assert_eq!(both.ser, 0.0);
        let hyp_only = ser_for_symbols(&[], &syms(&["a", "b"]));
        assert_eq!(hyp_only.distance, 2);
        assert_eq!(hyp_only.ser, 2.0);
    }

    #[test]
    fn ser_for_inputs_uses_canonical_ticks() {
        // 0.0001 beats rounds to the same tick as 0.0, so SER is 0.
        let reference: ScoreInput = serde_json::from_value(serde_json::json!({
            "notes": [{"pitch": "C4", "onset": 0.0, "dur": 1.0}]
        }))
        .unwrap();
        let hypothesis: ScoreInput = serde_json::from_value(serde_json::json!({
            "notes": [{"pitch": "C4", "onset": 0.0001, "dur": 1.0}]
        }))
        .unwrap();
        let (report, _, _) = ser_for_inputs(&reference, &hypothesis).unwrap();
        assert_eq!(report.ser, 0.0);
        let wrong: ScoreInput = serde_json::from_value(serde_json::json!({
            "notes": [{"pitch": "D4", "onset": 0.0, "dur": 1.0}]
        }))
        .unwrap();
        let (report, _, _) = ser_for_inputs(&reference, &wrong).unwrap();
        assert_eq!(report.distance, 1);
        assert_eq!(report.ser, 1.0);
    }

    #[test]
    fn ms4_xml_structure_and_mscz_container() {
        let (score, _) = simple_score();
        let mut losses = LossTable::default();
        let mscx = to_mscx(&score, &mut losses);
        assert!(mscx.contains("<museScore version=\"4.20\">"));
        assert!(mscx.contains("<programVersion>4.2.0</programVersion>"));
        assert!(mscx.contains("<Part id=\"1\">"));
        assert!(mscx.contains("<Instrument>"));
        assert!(mscx.contains("<Staff id=\"1\">"));
        assert!(mscx.contains("<concertKey>0</concertKey>"));
        assert!(mscx.contains("<concertClefType>G</concertClefType>"));
        assert!(mscx.contains("<isHeader>1</isHeader>"));
        assert!(mscx.contains("<sigN>4</sigN>"));
        assert!(mscx.contains("<sigD>4</sigD>"));

        let data = pack_mscz(&score, &mscx).expect("pack");
        let issues = validate_mscz(&data);
        assert!(!has_errors(&issues), "{issues:?}");

        let mut zip = zip::ZipArchive::new(Cursor::new(&data)).expect("zip");
        assert!(zip.by_name("META-INF/container.xml").is_ok());
        assert!(zip.by_name("Two-Voice-Prelude.mscx").is_ok());
        assert!(zip.by_name("score_style.mss").is_ok());
        let mut container = String::new();
        std::io::Read::read_to_string(
            &mut zip.by_name("META-INF/container.xml").unwrap(),
            &mut container,
        )
        .unwrap();
        assert!(container.contains("full-path=\"Two-Voice-Prelude.mscx\""));
        assert!(container.contains("full-path=\"score_style.mss\""));
    }

    #[test]
    fn ms4_multivoice_clefs_keys_timesigs() {
        let input: ScoreInput = serde_json::from_value(serde_json::json!({
            "title": "Multi Voice",
            "divisions": 480,
            "time": {"beats": 4, "beat_type": 4},
            "key_fifths": 2,
            "parts": [{
                "name": "Piano",
                "notes": [
                    {"pitch": "C5", "onset": 0.0, "dur": 4.0, "voice": 1},
                    {"pitch": "C3", "onset": 0.0, "dur": 2.0, "voice": 2},
                    {"pitch": "G3", "onset": 2.0, "dur": 2.0, "voice": 2},
                    {"pitch": "D5", "onset": 4.0, "dur": 3.0, "voice": 1},
                    {"rest": true, "onset": 4.0, "dur": 3.0, "voice": 2}
                ]
            }],
            "measure_attrs": [
                {"measure": 1, "clef_sign": "G", "clef_line": 2, "clef_octave_change": -1},
                {"measure": 2, "clef_sign": "F", "clef_line": 4, "key_fifths": -1, "time": {"beats": 3, "beat_type": 4}}
            ]
        }))
        .unwrap();
        let (score, _) = parse_score(&input).unwrap();
        let mut losses = LossTable::default();
        let mscx = to_mscx(&score, &mut losses);

        // Two voices per measure -> 4 <voice> blocks across 2 measures.
        assert_eq!(mscx.matches("<voice>").count(), 4);
        // Header clef G8vb in m1, mid-stream clef F in m2 (only in voice 0).
        assert_eq!(mscx.matches("<Clef>").count(), 2);
        assert!(mscx.contains("<concertClefType>G8vb</concertClefType>"));
        assert!(mscx.contains("<concertClefType>F</concertClefType>"));
        // Opening key +2 and mid-stream key -1 (only in voice 0).
        assert_eq!(mscx.matches("<KeySig>").count(), 2);
        assert!(mscx.contains("<concertKey>2</concertKey>"));
        assert!(mscx.contains("<concertKey>-1</concertKey>"));
        // Opening 4/4 and mid-stream 3/4 (only in voice 0).
        assert_eq!(mscx.matches("<TimeSig>").count(), 2);
        assert!(mscx.contains("<sigN>3</sigN>"));
        // Voice 2 in measure 2 is a full-measure rest in 3/4.
        assert!(mscx.contains("<durationType>measure</durationType>"));
        assert!(mscx.contains("<duration>3/4</duration>"));

        let data = pack_mscz(&score, &mscx).expect("pack");
        assert!(!has_errors(&validate_mscz(&data)));
    }

    #[test]
    fn ms4_ties_slurs_dynamics_articulations_barlines() {
        let input: ScoreInput = serde_json::from_value(serde_json::json!({
            "title": "Rich Notation",
            "composer": "Test Suite",
            "divisions": 480,
            "time": {"beats": 4, "beat_type": 4},
            "key_fifths": 0,
            "parts": [{
                "name": "Violin",
                "notes": [
                    {"pitch": "B3", "onset": 0.0, "dur": 0.5, "grace": true},
                    {"pitch": "C4", "onset": 0.0, "dur": 1.0, "slur_start": true, "articulations": ["stacc", "accent", "tenuto", "fermata"], "lyric": "la"},
                    {"pitch": "D4", "onset": 1.0, "dur": 1.75, "slur_stop": true},
                    {"pitch": "E4", "onset": 2.75, "dur": 0.25},
                    {"pitch": "F#4", "onset": 3.0, "dur": 2.0}
                ]
            }],
            "measure_attrs": [
                {"measure": 1, "dynamic": "mf", "hairpin": "cresc", "barline_left": "repeat-left", "barline_right": "double"},
                {"measure": 2, "hairpin": "stop", "barline_right": "light-heavy"}
            ]
        }))
        .unwrap();
        let (score, _) = parse_score(&input).unwrap();
        let mut losses = LossTable::default();
        let mscx = to_mscx(&score, &mut losses);

        // Grace note, double-dotted quarter, lyrics, articulations, fermata.
        assert!(mscx.contains("<appoggiatura/>"));
        assert!(mscx.contains("<dots>2</dots>"));
        assert!(mscx.contains("<Lyrics>"));
        assert!(mscx.contains("<text>la</text>"));
        assert!(mscx.contains("<subtype>articStaccatoAbove</subtype>"));
        assert!(mscx.contains("<subtype>articAccentAbove</subtype>"));
        assert!(mscx.contains("<subtype>articTenutoAbove</subtype>"));
        assert!(mscx.contains("<Fermata>"));
        // Dynamic + HairPin spanner.
        assert!(mscx.contains("<Dynamic>"));
        assert!(mscx.contains("<subtype>mf</subtype>"));
        assert!(mscx.contains("<Spanner type=\"HairPin\">"));
        // Slur spanner (start at 0, stop at +1/4).
        assert!(mscx.contains("<Spanner type=\"Slur\">"));
        assert!(mscx.contains("<fractions>1/4</fractions>"));
        assert!(mscx.contains("<fractions>-1/4</fractions>"));
        // Cross-bar tie on F#4 (m1 off 3/4 -> m2 off 0): dm=1, df=-3/4 and dm=-1, df=3/4.
        assert!(mscx.contains("<Spanner type=\"Tie\">"));
        assert!(mscx.contains("<measures>1</measures>"));
        assert!(mscx.contains("<fractions>-3/4</fractions>"));
        assert!(mscx.contains("<measures>-1</measures>"));
        assert!(mscx.contains("<fractions>3/4</fractions>"));
        // Barlines.
        assert!(mscx.contains("<startRepeat/>"));
        assert!(mscx.contains("<subtype>double</subtype>"));
        assert!(mscx.contains("<subtype>end</subtype>"));
        // Zero tie/clef/dynamic/barline/lyric/grace losses in MS4!
        assert_eq!(
            losses.loss_count(),
            0,
            "unexpected losses: {:?}",
            losses.entries
        );
    }

    #[test]
    fn musicxml_dtd_identification_wraps_creator() {
        let (score, _) = simple_score();
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("<identification>\n    <creator type=\"composer\">Example</creator>\n  </identification>"),
            "expected <creator> wrapped in <identification>, got:\n{xml}"
        );
        assert!(!has_errors(&validate_musicxml(&xml)));
    }

    #[test]
    fn musicxml_dtd_grace_before_chord() {
        let input = ScoreInput {
            title: Some("Grace Chord".into()),
            notes: vec![
                NoteInput {
                    grace: true,
                    ..NoteInput::note("E4", 0.0, 0.5)
                },
                NoteInput {
                    grace: true,
                    ..NoteInput::note("G4", 0.0, 0.5)
                },
                NoteInput::note("C4", 0.0, 4.0),
            ],
            ..Default::default()
        };
        let (score, _) = parse_score(&input).unwrap();
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        let chord_pos = xml
            .find("<chord/>")
            .expect("grace chord should emit <chord/>");
        let note_start = xml[..chord_pos]
            .rfind("<note>")
            .expect("chord must be inside <note>");
        let grace_pos = xml[note_start..chord_pos]
            .find("<grace/>")
            .expect("<grace/> must appear before <chord/> inside the grace chord <note>");
        assert!(note_start + grace_pos < chord_pos);
        assert!(!has_errors(&validate_musicxml(&xml)));
    }

    #[test]
    fn musicxml_version_40_emits_and_validates() {
        let (score, _) = simple_score();
        let mut losses = LossTable::default();
        let xml40 = to_musicxml_version(&score, MusicXmlVersion::V40, &mut losses);
        assert!(xml40.contains("MusicXML 4.0 Partwise"));
        assert!(xml40.contains("<score-partwise version=\"4.0\">"));
        let issues = validate_musicxml(&xml40);
        assert!(!has_errors(&issues), "v4.0 validation errors: {issues:?}");

        let xml31 = to_musicxml_version(&score, MusicXmlVersion::V31, &mut losses);
        assert!(xml31.contains("MusicXML 3.1 Partwise"));
        assert!(xml31.contains("<score-partwise version=\"3.1\">"));
        assert!(!has_errors(&validate_musicxml(&xml31)));
    }

    #[test]
    fn pack_mscz_bytes_and_read_mscz_roundtrip() {
        let (score, _) = simple_score();
        let mut losses = LossTable::default();
        let bytes = pack_mscz_bytes(&score, &mut losses).expect("pack_mscz_bytes");
        assert!(!has_errors(&validate_mscz(&bytes)));

        let contents = read_mscz(&bytes).expect("read_mscz");
        assert_eq!(contents.root_mscx_path, "Two-Voice-Prelude.mscx");
        assert!(contents.mscx.contains("<museScore version=\"4.20\">"));
        assert!(contents.mscx.contains("name=\"workTitle\""));
        assert!(contents
            .style_mss
            .as_deref()
            .is_some_and(|s| s.contains("<Style>")));
        assert!(contents
            .entries
            .contains(&"META-INF/container.xml".to_string()));
        assert!(contents
            .entries
            .contains(&"Two-Voice-Prelude.mscx".to_string()));
        assert!(contents.entries.contains(&"score_style.mss".to_string()));

        assert!(read_mscz(b"not a zip").is_err());
    }

    #[test]
    fn validate_musicxml_handles_utf8_note_attrs_unclosed_and_dynamic_divisions() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Frühlingslied — Café &amp; naïve</work-title></work>
  <part-list><score-part id="P1"><part-name>Gesang</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
      <note default-x="12.5"><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><lyric><text>Schön</text></lyric></note>
    </measure>
    <measure number="2">
      <attributes><divisions>4</divisions></attributes>
      <note default-x="10.0"><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration></note>
    </measure>
  </part>
</score-partwise>"#;
        let issues = validate_musicxml(xml);
        assert!(!has_errors(&issues), "unexpected errors: {issues:?}");

        // Unclosed <note> must not panic
        let unclosed = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part id="P1"><measure number="1">
<attributes><divisions>1</divisions><time><beats>1</beats><beat-type>4</beat-type></time></attributes>
<note default-x="1"><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration></measure></part></score-partwise>"#;
        let _ = validate_musicxml(unclosed);
    }

    #[test]
    fn microtone_preserves_enharmonic_spelling_when_midi_unchanged() {
        let (step, alter, octave, midi, cents) = parse_pitch("Bb4+10c").unwrap();
        assert_eq!(
            (step, alter, octave, midi, cents),
            ('B', -1, 4, 70, Some(10))
        );
    }

    #[test]
    fn measure_attr_is_last_wins_and_huge_onset_rejected() {
        let (score, _) = ScoreBuilder::new("Last Wins")
            .time(4, 4)
            .measure_attr(
                1,
                MeasureAttr {
                    dynamic: Some("p".to_string()),
                    ..Default::default()
                },
            )
            .measure_attr(
                1,
                MeasureAttr {
                    dynamic: Some("ff".to_string()),
                    ..Default::default()
                },
            )
            .part("Piano", |p| p.note("C4", 0.0, 4.0))
            .build()
            .unwrap();
        assert_eq!(
            measure_attr(&score, 1).and_then(|a| a.dynamic.as_deref()),
            Some("ff")
        );

        let huge = ScoreInput {
            notes: vec![NoteInput::note("C4", 1e9, 1.0)],
            ..Default::default()
        };
        assert!(parse_score(&huge).is_err());
    }

    #[test]
    fn loss_table_summary_counts_and_display() {
        let empty = LossTable::default();
        assert_eq!(empty.summary(), "lossless (0 entries)");
        assert_eq!(format!("{empty}"), "lossless (0 entries)");
        assert!(empty.counts_by_kind().is_empty());

        let input = ScoreInput {
            notes: vec![
                NoteInput::note("A4+30c", 0.0, 1.0),
                NoteInput::note("C4", 0.5, 1.0),
            ],
            ..Default::default()
        };
        let (_, losses) = parse_score(&input).unwrap();
        let counts = losses.counts_by_kind();
        assert_eq!(counts.get("pitch-microtone-rounded"), Some(&1));
        assert_eq!(counts.get("overlap-clamped"), Some(&1));
        let summary = losses.summary();
        assert!(summary.contains("2 loss(es)"));
        assert!(summary.contains("pitch-microtone-rounded=1"));
        assert!(summary.contains("overlap-clamped=1"));
        let rendered = format!("{losses}");
        assert!(rendered.starts_with(&summary));
        assert!(rendered.contains("[loss] pitch-microtone-rounded:"));

        let issue = error("test-code", "bad thing".to_string());
        assert_eq!(format!("{issue}"), "[error] test-code: bad thing");
    }

    #[test]
    fn input_defaults_and_note_helpers() {
        let ts = TimeSig::default();
        assert_eq!(
            ts,
            TimeSig {
                beats: 4,
                beat_type: 4
            }
        );
        let p = PartInput::default();
        assert_eq!(p.name, "Part 1");
        let n = NoteInput::note("D4", 1.0, 0.5).with_voice(2);
        assert_eq!(n.pitch.as_deref(), Some("D4"));
        assert_eq!(n.voice, 2);
        assert!(!n.rest);
        let r = NoteInput::rest(2.0, 1.0);
        assert!(r.rest);
        let s = ScoreInput {
            notes: vec![NoteInput::note("C4", 0.0, 4.0)],
            ..Default::default()
        };
        assert_eq!(s.divisions, SCORE_DIVISIONS);
        assert!(parse_score(&s).is_ok());
    }

    #[test]
    fn to_mscx_preserves_ottava_volta_cue_xstaff_explicit_tuplet_and_enharmonic_ties() {
        // Measure 1: C#4 and Db4 (same MIDI 61!) tied independently in voice 1,
        // plus volta-1 and ottava 8va, plus a cue + xstaff-up note.
        let mut csharp_start = NoteInput::note("C#4", 0.0, 1.0);
        csharp_start.tie_start = true;
        let mut dflat_start = NoteInput::note("Db4", 0.0, 1.0);
        dflat_start.tie_start = true;

        let mut csharp_stop = NoteInput::note("C#4", 1.0, 1.0);
        csharp_stop.tie_stop = true;
        let mut dflat_stop = NoteInput::note("Db4", 1.0, 1.0);
        dflat_stop.tie_stop = true;

        let mut cue_xstaff = NoteInput::note("G5", 2.0, 2.0);
        cue_xstaff.cue = true;
        cue_xstaff.xstaff = Some(-1);

        // Measure 2: explicit 6:4 tuplet (not in the tick-guessing RATIOS table!)
        // + ottava stop + volta-2.
        let mut notes = vec![
            csharp_start,
            dflat_start,
            csharp_stop,
            dflat_stop,
            cue_xstaff,
        ];
        for k in 0..6 {
            let mut n = NoteInput::note("E4", 4.0 + (k as f64) * (2.0 / 3.0), 2.0 / 3.0);
            n.tuplet = Some((6, 4));
            notes.push(n);
        }

        let input = ScoreInput {
            title: Some("Parity Check".to_string()),
            divisions: SCORE_DIVISIONS,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Piano".to_string(),
                notes,
                clef_sign: Some('G'),
                clef_line: Some(2),
                ..Default::default()
            }],
            measure_attrs: vec![
                MeasureAttr {
                    measure: 1,
                    volta: Some("1".to_string()),
                    timed_events: vec![TimedEvent {
                        onset_beats: 0.0,
                        kind: "ottava".to_string(),
                        value: "8va".to_string(),
                    }],
                    ..Default::default()
                },
                MeasureAttr {
                    measure: 2,
                    volta: Some("2".to_string()),
                    timed_events: vec![TimedEvent {
                        onset_beats: 0.0,
                        kind: "ottava".to_string(),
                        value: "stop".to_string(),
                    }],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let (score, mut losses) = parse_score(&input).unwrap();
        let mscx = to_mscx(&score, &mut losses);

        // Enharmonic ties: BOTH C#4 (tpc=21) and Db4 (tpc=9) must have paired Tie spanners!
        assert_eq!(
            mscx.matches("<Spanner type=\"Tie\">").count(),
            4,
            "both C#4 and Db4 ties must pair without colliding on MIDI 61:\n{mscx}"
        );
        // Ottava 8va + stop
        assert!(mscx.contains("<Spanner type=\"Ottava\">"));
        assert!(mscx.contains("<subtype>8va</subtype>"));
        // Volta 1 and Volta 2
        assert!(mscx.contains("<Spanner type=\"Volta\">"));
        assert!(mscx.contains("<endings>1</endings>"));
        assert!(mscx.contains("<endings>2</endings>"));
        // Cue + xstaff
        assert!(mscx.contains("<small>1</small>"));
        assert!(mscx.contains("<staffMove>-1</staffMove>"));
        // Explicit 6:4 tuplet preserved directly from NoteInput.tuplet
        assert!(mscx.contains("<actualNotes>6</actualNotes>"));
        assert!(mscx.contains("<normalNotes>4</normalNotes>"));

        // And round-trip back through import_mscx!
        let reimported = crate::mscx_import::import_mscx(&mscx).unwrap();
        let p0 = &reimported.parts[0];
        let tied_starts: Vec<_> = p0
            .notes
            .iter()
            .filter(|n| n.tie_start)
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        let tied_stops: Vec<_> = p0
            .notes
            .iter()
            .filter(|n| n.tie_stop)
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(tied_starts, vec!["C#4", "Db4"]);
        assert_eq!(tied_stops, vec!["C#4", "Db4"]);
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn harmony_structured_musicxml_and_mscx_roundtrip() {
        // Test C, Bbm7/F, F#maj7, Dm7b5/A, Gsus4, C6/9, Bbm7/F# across bekern -> MusicXML & MSCX.
        let chords = [
            "C", "Bbm7/F", "F#maj7", "Dm7b5/A", "Gsus4", "C6/9", "Bbm7/F#",
        ];
        let mut bk = String::from("clef-G-2 key+0 time-4-4 voice-1");
        for _ in &chords {
            bk.push_str(" whole C 4 bar");
        }
        bk.push_str(" <harm>");
        for (idx, c) in chords.iter().enumerate() {
            bk.push_str(&format!(" @{idx} {c}"));
        }
        bk.push_str(" </text_span>");

        let decoded = crate::decode::decode_bekern(&bk).unwrap();
        let (score, mut losses) = parse_score(&decoded).unwrap();
        let xml = to_musicxml(&score, &mut losses);

        // Verify exact structured MusicXML tags (no doubled root in kind/@text!).
        assert!(
            xml.contains("<harmony><root><root-step>C</root-step></root><kind text=\"\">major</kind></harmony>"),
            "missing structured C:\n{xml}"
        );
        assert!(
            xml.contains("<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text=\"m7\">minor-seventh</kind><bass><bass-step>F</bass-step></bass></harmony>"),
            "missing structured Bbm7/F:\n{xml}"
        );
        assert!(
            xml.contains("<harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text=\"maj7\">major-seventh</kind></harmony>"),
            "missing structured F#maj7:\n{xml}"
        );
        assert!(
            xml.contains("<harmony><root><root-step>D</root-step></root><kind text=\"m7b5\">half-diminished</kind><bass><bass-step>A</bass-step></bass></harmony>"),
            "missing structured Dm7b5/A:\n{xml}"
        );
        assert!(
            xml.contains("<harmony><root><root-step>G</root-step></root><kind text=\"sus4\">suspended-fourth</kind></harmony>"),
            "missing structured Gsus4:\n{xml}"
        );
        assert!(
            xml.contains("<harmony><root><root-step>C</root-step></root><kind text=\"6/9\">major-sixth</kind></harmony>"),
            "C6/9 must not misparse /9 as bass:\n{xml}"
        );
        assert!(
            xml.contains("<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text=\"m7\">minor-seventh</kind><bass><bass-step>F</bass-step><bass-alter>1</bass-alter></bass></harmony>"),
            "missing structured Bbm7/F#:\n{xml}"
        );
        assert!(
            !xml.contains("text=\"Bbm7/F\""),
            "root/bass must never be duplicated in kind/@text:\n{xml}"
        );

        // Round-trip MusicXML -> bekern via musicxml_import::bekern_events + bekern::to_bekern_full.
        let events = crate::musicxml_import::bekern_events(&xml).unwrap();
        let re_harms: Vec<String> = events
            .iter()
            .filter_map(|ev| ev.full.as_ref())
            .flat_map(|f| {
                f.text_spans
                    .iter()
                    .filter(|(k, _)| k == "<harm>")
                    .map(|(_, v)| v.clone())
            })
            .collect();
        assert_eq!(
            re_harms,
            chords.iter().map(|s| s.to_string()).collect::<Vec<_>>()
        );
        let headers = crate::musicxml_import::staff_headers(&xml).unwrap();
        let (re_toks, _) = crate::bekern::to_bekern_full(&events, &headers).unwrap();
        let re_bk = re_toks.join(" ");
        for c in &chords {
            assert!(
                re_bk.contains(c),
                "round-trip bekern_full missing {c}:\n{re_bk}"
            );
        }

        // Also verify structured MuseScore 4 <Harmony> emission and import_mscx round-trip!
        let mut mscx_losses = LossTable::default();
        let mscx = to_mscx(&score, &mut mscx_losses);
        assert!(
            mscx.contains("<Harmony>\n            <root>12</root>\n            <name>m7</name>\n            <base>13</base>"),
            "missing structured MSCX <Harmony> for Bbm7/F:\n{mscx}"
        );
        let re_mscx = crate::mscx_import::import_mscx(&mscx).unwrap();
        let mscx_harms: Vec<String> = re_mscx.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|ma| ma.timed_events.iter())
            .filter(|te| te.kind == "harmony")
            .map(|te| te.value.clone())
            .collect();
        assert_eq!(
            mscx_harms,
            chords.iter().map(|s| s.to_string()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn mega_hardening_export_metronome_fb_pedal_inst_harmony_barline_mrep_tuplet() {
        let mut ma1 = MeasureAttr {
            measure: 1,
            volta: Some("1".to_string()),
            barline_left: Some("repeat-left".to_string()),
            barline_right: Some("repeat-right".to_string()),
            timed_events: vec![
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "tempo".to_string(),
                    value: "quarter.=60".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "fb".to_string(),
                    value: "#6/4+".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "pedal".to_string(),
                    value: "sost-open".to_string(),
                },
                TimedEvent {
                    onset_beats: 1.0,
                    kind: "pedal".to_string(),
                    value: "uc-open".to_string(),
                },
                TimedEvent {
                    onset_beats: 2.0,
                    kind: "pedal".to_string(),
                    value: "uc-close".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "harm".to_string(),
                    value: "N.C.".to_string(),
                },
                TimedEvent {
                    onset_beats: 1.0,
                    kind: "harm".to_string(),
                    value: "G7b9".to_string(),
                },
                TimedEvent {
                    onset_beats: 2.0,
                    kind: "harm".to_string(),
                    value: "Cmaj7#11".to_string(),
                },
                TimedEvent {
                    onset_beats: 3.0,
                    kind: "harm".to_string(),
                    value: "Am(add9)".to_string(),
                },
            ],
            full: Some(Box::new(FullMeasureExt {
                inst_change: true,
                measure_repeat: Some(1),
                ..Default::default()
            })),
            ..Default::default()
        };
        let ma2 = MeasureAttr {
            measure: 2,
            volta: Some("2".to_string()),
            timed_events: vec![
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "tempo".to_string(),
                    value: "Allegro".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "harm".to_string(),
                    value: "D7sus4".to_string(),
                },
                TimedEvent {
                    onset_beats: 2.0,
                    kind: "harm".to_string(),
                    value: "Cadd9".to_string(),
                },
            ],
            ..Default::default()
        };
        ma1.measure = 1;
        let input = ScoreInput {
            title: Some("Hardening".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Piano".to_string(),
                notes: vec![
                    // Measure 1: 3 triplet eighths (= 1 beat) + 3 quarters
                    NoteInput {
                        pitch: Some("C4".into()),
                        onset: 0.0,
                        dur: 1.0 / 3.0,
                        tuplet: Some((3, 2)),
                        ..Default::default()
                    },
                    NoteInput {
                        pitch: Some("D4".into()),
                        onset: 1.0 / 3.0,
                        dur: 1.0 / 3.0,
                        tuplet: Some((3, 2)),
                        ..Default::default()
                    },
                    NoteInput {
                        pitch: Some("E4".into()),
                        onset: 2.0 / 3.0,
                        dur: 1.0 / 3.0,
                        tuplet: Some((3, 2)),
                        ..Default::default()
                    },
                    NoteInput {
                        pitch: Some("G4".into()),
                        onset: 1.0,
                        dur: 3.0,
                        ..Default::default()
                    },
                    // Measure 2: whole note
                    NoteInput {
                        pitch: Some("C5".into()),
                        onset: 4.0,
                        dur: 4.0,
                        ..Default::default()
                    },
                ],
                measure_attrs: vec![ma1, ma2],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (score, mut losses) = parse_score(&input).expect("parse score");
        let xml = to_musicxml(&score, &mut losses);

        // 1. Real <metronome> + <sound tempo="90"/> for quarter.=60, prose <words> for Allegro.
        assert!(
            xml.contains("<metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>60</per-minute></metronome>"),
            "missing real <metronome>:\n{xml}"
        );
        assert!(
            xml.contains("<sound tempo=\"90\"/>"),
            "missing scaled quarter BPM:\n{xml}"
        );
        assert!(
            xml.contains("<words>Allegro</words>"),
            "missing prose tempo:\n{xml}"
        );

        // 2. <figured-bass> has <prefix>/<suffix> and NO illegal <offset>/<staff>.
        assert!(
            xml.contains("<figured-bass><figure><prefix>sharp</prefix><figure-number>6</figure-number></figure><figure><figure-number>4</figure-number><suffix>cross</suffix></figure></figured-bass>"),
            "figured-bass prefix/suffix mismatch:\n{xml}"
        );

        // 3. <pedal type="sostenuto"/> and una corda / tre corde <words>.
        assert!(xml.contains("<pedal type=\"sostenuto\"/>"));
        assert!(xml.contains("<words>una corda</words>"));
        assert!(xml.contains("<words>tre corde</words>"));
        assert!(!xml.contains("type=\"sost\""));

        // 4. <inst-change> uses <other-direction print-object="no"> (never pollutes <words>).
        assert!(xml.contains("<other-direction print-object=\"no\">inst-change</other-direction>"));
        assert!(!xml.contains("<words print-object=\"no\">inst-change</words>"));

        // 5. Harmonies: N.C. + base quality prefixes (not "other").
        assert!(xml.contains("<harmony><root><root-step text=\"\">C</root-step></root><kind text=\"N.C.\">none</kind></harmony>"));
        assert!(xml.contains("<kind text=\"7b9\">dominant</kind>"));
        assert!(xml.contains("<kind text=\"maj7#11\">major-seventh</kind>"));
        assert!(xml.contains("<kind text=\"m(add9)\">minor</kind>"));
        assert!(xml.contains("<kind text=\"7sus4\">suspended-fourth</kind>"));
        assert!(xml.contains("<kind text=\"add9\">major</kind>"));

        // 6. <barline> DTD order (<ending> before <repeat>) + closing <ending> stop & discontinue.
        assert!(
            xml.contains("<barline location=\"left\"><bar-style>heavy-light</bar-style><ending number=\"1\" type=\"start\"/><repeat direction=\"forward\"/></barline>"),
            "left barline DTD order broken:\n{xml}"
        );
        assert!(
            xml.contains("<barline location=\"right\"><bar-style>light-heavy</bar-style><ending number=\"1\" type=\"stop\"/><repeat direction=\"backward\"/></barline>"),
            "right barline DTD order or closing ending broken:\n{xml}"
        );
        assert!(
            xml.contains(
                "<barline location=\"right\"><ending number=\"2\" type=\"discontinue\"/></barline>"
            ),
            "missing discontinue ending at end of score:\n{xml}"
        );

        // 7. <measure-repeat type="stop"/> on measure 2.
        assert!(
            xml.contains("<measure-style><measure-repeat type=\"stop\"/></measure-style>"),
            "missing measure-repeat stop:\n{xml}"
        );

        // 8. <tuplet type="start"/> and <tuplet type="stop"/> on triplet endpoints.
        assert!(
            xml.contains("<tuplet type=\"start\"/>"),
            "missing tuplet start:\n{xml}"
        );
        assert!(
            xml.contains("<tuplet type=\"stop\"/>"),
            "missing tuplet stop:\n{xml}"
        );

        // 9. MSCX N.C. harmony omits <root>.
        let mut mscx_losses = LossTable::default();
        let mscx = to_mscx(&score, &mut mscx_losses);
        assert!(
            mscx.contains("<Harmony>\n            <name>N.C.</name>\n            </Harmony>"),
            "MSCX N.C. must omit <root>:\n{mscx}"
        );

        // 10. Validate MusicXML has zero errors.
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
    }

    #[test]
    fn mscx_flushes_trailing_instrument_change_after_last_item() {
        let input = ScoreInput {
            title: Some("Trailing Inst Change".to_string()),
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            key_fifths: 0,
            notes: vec![NoteInput {
                pitch: Some("C4".to_string()),
                onset: 0.0,
                dur: 4.0,
                voice: 1,
                ..Default::default()
            }],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![
                    TimedEvent {
                        onset_beats: 3.0,
                        kind: "inst-change".to_string(),
                        value: "Piccolo".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 3.0,
                        kind: "transpose".to_string(),
                        value: "7:12".to_string(),
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (score, _) = parse_score(&input).expect("parse trailing inst-change score");
        let mut losses = LossTable::default();
        let mscx = to_mscx(&score, &mut losses);
        assert!(
            mscx.contains("<InstrumentChange>"),
            "trailing <InstrumentChange> was dropped:\n{mscx}"
        );
        assert!(
            mscx.contains("<transposeChromatic>12</transposeChromatic>"),
            "trailing transpose on InstrumentChange was dropped:\n{mscx}"
        );
    }

    #[test]
    fn musicxml_deduplicates_identical_layer3_directions_at_same_onset() {
        let input = ScoreInput {
            title: Some("Layer-3 Dedup".to_string()),
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            key_fifths: 0,
            notes: vec![
                NoteInput {
                    pitch: Some("C4".to_string()),
                    onset: 0.0,
                    dur: 2.0,
                    voice: 1,
                    ..Default::default()
                },
                NoteInput {
                    pitch: Some("D4".to_string()),
                    onset: 2.0,
                    dur: 2.0,
                    voice: 1,
                    ..Default::default()
                },
            ],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "dir".to_string(),
                        value: "cresc.".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "dir".to_string(),
                        value: "  cresc. ".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "dir".to_string(),
                        value: "cresc.".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "harm".to_string(),
                        value: "A".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "harmony".to_string(),
                        value: " A ".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "harm".to_string(),
                        value: "A".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "tempo".to_string(),
                        value: "Allegro".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "tempo".to_string(),
                        value: "Allegro".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "reh".to_string(),
                        value: "B".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "reh".to_string(),
                        value: "B".to_string(),
                    },
                    // Same direction at a DIFFERENT onset must be kept.
                    TimedEvent {
                        onset_beats: 2.0,
                        kind: "dir".to_string(),
                        value: "cresc.".to_string(),
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (score, _) = parse_score(&input).expect("parse dedup score");
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert_eq!(
            xml.matches("<words>cresc.</words>").count(),
            2,
            "expected 1 cresc. at beat 0 and 1 at beat 2:\n{xml}"
        );
        assert_eq!(
            xml.matches("<harmony>").count(),
            1,
            "expected triple-stacked harmony to deduplicate to 1:\n{xml}"
        );
        assert_eq!(
            xml.matches("<words>Allegro</words>").count(),
            1,
            "expected duplicate tempo to deduplicate to 1:\n{xml}"
        );
        assert_eq!(
            xml.matches("<rehearsal>B</rehearsal>").count(),
            1,
            "expected duplicate rehearsal mark to deduplicate to 1:\n{xml}"
        );
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
    }

    #[test]
    fn musicxml_validates_metronome_tempo_unit_and_bpm_range() {
        // Valid metronome tempos parse cleanly.
        assert!(parse_metronome_tempo("quarter=120").is_some());
        assert!(parse_metronome_tempo("quarter.=60").is_some());
        assert!(parse_metronome_tempo("eighth=10").is_some());
        assert!(parse_metronome_tempo("half=400").is_some());
        assert!(parse_metronome_tempo("eighth=480").is_some());
        assert!(parse_metronome_tempo("half=500").is_some());

        // Invalid beat-unit, out-of-range BPM, excessive dots, or scientific notation must fail.
        assert!(parse_metronome_tempo("qiarter=120").is_none());
        assert!(parse_metronome_tempo("quarter=9").is_none());
        assert!(parse_metronome_tempo("quarter=501").is_none());
        assert!(parse_metronome_tempo("quarter=0").is_none());
        assert!(parse_metronome_tempo("quarter=-60").is_none());
        assert!(parse_metronome_tempo("quarter=1e2").is_none());
        assert!(parse_metronome_tempo("quarter...=120").is_none());

        // End-to-end MusicXML: malformed tempo emits plain <words>, never broken <metronome>.
        let input = ScoreInput {
            title: Some("Tempo Validation".to_string()),
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            key_fifths: 0,
            notes: vec![NoteInput {
                pitch: Some("C4".to_string()),
                onset: 0.0,
                dur: 4.0,
                voice: 1,
                ..Default::default()
            }],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "tempo".to_string(),
                        value: "qiarter=120".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 1.0,
                        kind: "tempo".to_string(),
                        value: "quarter=999".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 2.0,
                        kind: "tempo".to_string(),
                        value: "quarter=120".to_string(),
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (score, _) = parse_score(&input).expect("parse tempo validation score");
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert_eq!(
            xml.matches("<metronome>").count(),
            1,
            "only the valid quarter=120 should emit <metronome>:\n{xml}"
        );
        assert!(
            xml.contains(
                "<metronome><beat-unit>quarter</beat-unit><per-minute>120</per-minute></metronome>"
            ),
            "valid metronome missing:\n{xml}"
        );
        assert!(
            xml.contains("<words>qiarter=120</words>"),
            "malformed beat-unit should fall back to <words>:\n{xml}"
        );
        assert!(
            xml.contains("<words>quarter=999</words>"),
            "out-of-range BPM should fall back to <words>:\n{xml}"
        );
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn percussion_clef_exports_unpitched_notes_without_explicit_modifier() {
        for clef_tok in ["clef-p-2", "clef-percussion-2", "clef-X-2"] {
            let stream = format!(
                "{clef_tok} key+0 time-4-4 voice-1 quarter F 4 quarter C 5 quarter G 5 rest quarter bar"
            );
            let input = crate::decode::decode_bekern(&stream).expect("decode percussion stream");
            let (score, _) = parse_score(&input).expect("parse percussion score");
            let mut losses = LossTable::default();
            let xml = to_musicxml(&score, &mut losses);
            assert!(
                xml.contains("<clef><sign>percussion</sign><line>2</line></clef>"),
                "{clef_tok}: missing percussion clef:\n{xml}"
            );
            assert!(
                xml.contains("<unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>"),
                "{clef_tok}: missing F4 unpitched:\n{xml}"
            );
            assert!(
                xml.contains("<unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>"),
                "{clef_tok}: missing C5 unpitched:\n{xml}"
            );
            assert!(
                xml.contains("<unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched>"),
                "{clef_tok}: missing G5 unpitched:\n{xml}"
            );
            assert!(
                !xml.contains("<pitch>"),
                "{clef_tok}: percussion staff must not emit <pitch>:\n{xml}"
            );
            let issues = validate_musicxml(&xml);
            assert!(
                !has_errors(&issues),
                "{clef_tok}: MusicXML errors: {issues:?}"
            );
        }
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn midpiece_clef_change_toggles_unpitched_percussion_export() {
        let stream = "clef-G-2 key+0 time-4-4 voice-1 whole C 4 bar clef-p-2 voice-1 whole F 4 bar clef-G-2 voice-1 whole E 4 bar";
        let input = crate::decode::decode_bekern(stream).expect("decode clef-toggle stream");
        let (score, _) = parse_score(&input).expect("parse clef-toggle score");
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("<pitch><step>C</step><octave>4</octave></pitch>"),
            "measure 1 treble note should be <pitch>:\n{xml}"
        );
        assert!(
            xml.contains("<unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>"),
            "measure 2 percussion note should be <unpitched>:\n{xml}"
        );
        assert!(
            xml.contains("<pitch><step>E</step><octave>4</octave></pitch>"),
            "measure 3 treble note should return to <pitch>:\n{xml}"
        );
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn tab_clef_exports_valid_tab_sign_tag() {
        for clef_tok in ["clef-T-5", "clef-TAB-5"] {
            let stream =
                format!("{clef_tok} key+0 time-4-4 voice-1 quarter E 4 quarter A 4 half D 5 bar");
            let input = crate::decode::decode_bekern(&stream).expect("decode TAB stream");
            let (score, _) = parse_score(&input).expect("parse TAB score");
            let mut losses = LossTable::default();
            let xml = to_musicxml(&score, &mut losses);
            assert!(
                xml.contains("<clef><sign>TAB</sign><line>5</line></clef>"),
                "{clef_tok}: missing <sign>TAB</sign>:\n{xml}"
            );
            assert!(
                !xml.contains("<sign>T</sign>"),
                "{clef_tok}: must not emit invalid <sign>T</sign>:\n{xml}"
            );
            assert!(
                xml.contains("<pitch><step>E</step><octave>4</octave></pitch>"),
                "{clef_tok}: TAB notes should remain <pitch>:\n{xml}"
            );
            let issues = validate_musicxml(&xml);
            assert!(
                !has_errors(&issues),
                "{clef_tok}: MusicXML errors: {issues:?}"
            );
        }
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn tab_clef_line_canonicalizes_bogus_line2_to_line5_and_preserves_explicit_4_and_5() {
        for clef_tok in ["clef-T-2", "clef-TAB-2"] {
            let stream = format!(
                "<schema:full> <part> <staff-def> lines-6 {clef_tok} key+0 time-4-4 voice-1 quarter E 4 bar"
            );
            let input = crate::decode::decode_bekern(&stream).expect("decode TAB-2 stream");
            let (score, _) = parse_score(&input).expect("parse TAB-2 score");
            let mut losses = LossTable::default();
            let xml = to_musicxml(&score, &mut losses);
            assert!(
                xml.contains("<clef><sign>TAB</sign><line>5</line></clef>"),
                "{clef_tok}: expected canonical <line>5</line>:\n{xml}"
            );
            assert!(
                !xml.contains("<sign>TAB</sign><line>2</line>"),
                "{clef_tok}: must not emit bogus <line>2</line> for TAB:\n{xml}"
            );
            let issues = validate_musicxml(&xml);
            assert!(
                !has_errors(&issues),
                "{clef_tok}: MusicXML errors: {issues:?}"
            );
        }

        // All TAB clef exports canonicalize to `<line>5</line>` in MusicXML 3.1,
        // while `<staff-details><staff-lines>` preserves physical line count (e.g. 4).
        let bass_stream = "<schema:full> <part> <staff-def> lines-4 clef-T-4 key+0 time-4-4 voice-1 quarter E 2 bar";
        let bass_input = crate::decode::decode_bekern(bass_stream).expect("decode TAB-4 stream");
        let (bass_score, _) = parse_score(&bass_input).expect("parse TAB-4 score");
        let bass_xml = to_musicxml(&bass_score, &mut LossTable::default());
        assert!(
            bass_xml.contains("<clef><sign>TAB</sign><line>5</line></clef>"),
            "clef-T-4 must export canonical <line>5</line>:\n{bass_xml}"
        );
        assert!(
            bass_xml.contains("<staff-lines>4</staff-lines>"),
            "clef-T-4 must keep <staff-lines>4</staff-lines> untouched:\n{bass_xml}"
        );

        // `clef-T-6` also exports canonical `<line>5</line>` with `<staff-lines>6</staff-lines>`.
        let six_stream = "<schema:full> <part> <staff-def> lines-6 clef-T-6 key+0 time-4-4 voice-1 quarter E 4 bar";
        let six_input = crate::decode::decode_bekern(six_stream).expect("decode TAB-6 stream");
        let (six_score, _) = parse_score(&six_input).expect("parse TAB-6 score");
        let six_xml = to_musicxml(&six_score, &mut LossTable::default());
        assert!(
            six_xml.contains("<clef><sign>TAB</sign><line>5</line></clef>"),
            "clef-T-6 must export canonical <line>5</line>:\n{six_xml}"
        );
        assert!(
            six_xml.contains("<staff-lines>6</staff-lines>"),
            "clef-T-6 must keep <staff-lines>6</staff-lines> untouched:\n{six_xml}"
        );
        assert!(
            !six_xml.contains("<sign>TAB</sign><line>6</line>"),
            "must not emit non-canonical <line>6</line> for TAB:\n{six_xml}"
        );

        // MusicXML import of `<clef><sign>TAB</sign></clef>` without `<line>` defaults to line 5.
        let tab_no_line_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>TAB</sign></clef>
        <staff-details><staff-lines>6</staff-lines></staff-details>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers =
            crate::musicxml_import::staff_headers(tab_no_line_xml).expect("parse TAB headers");
        assert_eq!((headers[0].clef_sign, headers[0].clef_line), ('T', 5));
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn per_staff_measure_repeat_persists_until_stop_and_does_not_broadcast() {
        // 2 parts: Part 1 (Horn) plays normal notes in bars 1-4; Part 2 (Drums) has
        // <measure-repeat type="start">1</measure-repeat> in bar 2, continues in bar 3,
        // and stops in bar 4.
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Trumpet</part-name></score-part>
    <score-part id="P2"><part-name>Drums</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
    <measure number="2"><note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><type>whole</type></note></measure>
    <measure number="3"><note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><type>whole</type></note></measure>
    <measure number="4"><note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><type>whole</type></note></measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>percussion</sign><line>2</line></clef></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><type>whole</type></note>
    </measure>
    <measure number="2">
      <attributes><measure-style><measure-repeat type="start">1</measure-repeat></measure-style></attributes>
      <note><rest measure="yes"/><duration>4</duration></note>
    </measure>
    <measure number="3">
      <note><rest measure="yes"/><duration>4</duration></note>
    </measure>
    <measure number="4">
      <attributes><measure-style><measure-repeat type="stop"/></measure-style></attributes>
      <note><unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let events = crate::musicxml_import::bekern_events(xml).expect("import mrep xml");
        let headers = crate::musicxml_import::staff_headers(xml).expect("mrep headers");
        let (toks, _) = crate::bekern::to_bekern_full(&events, &headers).expect("to_bekern_full");
        let joined = toks.join(" ");
        // mrep-1 must appear twice (bars 2 and 3) and ONLY after <staff> (staff 2), never before <staff>.
        assert_eq!(
            toks.iter().filter(|t| t.as_str() == "mrep-1").count(),
            2,
            "expected mrep-1 on bars 2 and 3 only:\n{joined}"
        );
        let decoded = crate::decode::decode_bekern(&joined).expect("decode per-staff mrep");
        assert_eq!(decoded.parts.len(), 2);
        // Part 0 (Trumpet) must have ZERO measure_repeat attributes!
        for ma in &decoded.parts[0].measure_attrs {
            assert!(
                ma.full.as_deref().and_then(|f| f.measure_repeat).is_none(),
                "Trumpet part must not inherit Drums mrep-1: {ma:?}"
            );
        }
        // Part 1 (Drums) must have measure_repeat=Some(1) on measures 2 and 3, and None on 1 and 4.
        let drum_mreps: Vec<u32> = decoded.parts[1]
            .measure_attrs
            .iter()
            .filter(|ma| ma.full.as_deref().and_then(|f| f.measure_repeat) == Some(1))
            .map(|ma| ma.measure)
            .collect();
        assert_eq!(
            drum_mreps,
            vec![2, 3],
            "Drums mrep measures: {drum_mreps:?}"
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn measure_style_slash_synthesizes_nh_slash_beats_zero_vocab_change() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><slash type="start" use-stems="no"/></measure-style>
      </attributes>
      <harmony><root><root-step>C</root-step></root><kind>major-seventh</kind></harmony>
      <note><rest measure="yes"/><duration>4</duration></note>
    </measure>
    <measure number="2">
      <attributes><measure-style><slash type="stop"/></measure-style></attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let events = crate::musicxml_import::bekern_events(xml).expect("import slash xml");
        let headers = crate::musicxml_import::staff_headers(xml).expect("slash headers");
        let (toks, _) = crate::bekern::to_bekern_full(&events, &headers).expect("to_bekern_full");
        let joined = toks.join(" ");
        assert_eq!(
            toks.iter().filter(|t| t.as_str() == "nh-slash").count(),
            4,
            "expected 4 quarter nh-slash beats in 4/4:\n{joined}"
        );
        assert!(
            joined.contains("<harm>"),
            "harmony chord symbol must be preserved on slash bar:\n{joined}"
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn swing_tempo_and_math_increment_chord_symbol_export_cleanly() {
        assert_eq!(chord_suffix_to_kind_enum("\u{2206}"), "major-seventh");
        assert_eq!(chord_suffix_to_kind_enum("\u{2206}7"), "major-seventh");
        assert_eq!(chord_suffix_to_kind_enum("\u{2206}7#11"), "major-seventh");
        assert_eq!(chord_suffix_to_kind_enum("Δ7"), "major-seventh");
        assert_eq!(chord_suffix_to_kind_enum("Δ9"), "major-ninth");
        assert_eq!(chord_suffix_to_kind_enum("\u{2206}9"), "major-ninth");
        assert_eq!(chord_suffix_to_kind_enum("\u{2206}9#11"), "major-ninth");
        assert_eq!(chord_suffix_to_kind_enum("m(Δ7)"), "major-minor");
        assert_eq!(chord_suffix_to_kind_enum("m(\u{2206}7)"), "major-minor");
        assert_eq!(chord_suffix_to_kind_enum("mΔ7"), "major-minor");
        assert_eq!(chord_suffix_to_kind_enum("m\u{2206}7"), "major-minor");

        let parsed = parse_metronome_tempo("quarter=80 SWING");
        assert_eq!(parsed, Some(("quarter", 0, "80", 80.0, Some("SWING"))));

        let stream = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 <tempo> quarter=80 SWING </text_span> \
            <harm> C\u{2206}7 </text_span> whole C 4 bar";
        let input = crate::decode::decode_bekern(stream).expect("decode swing+delta");
        let (score, _) = parse_score(&input).expect("parse swing+delta");
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("<per-minute>80</per-minute>"),
            "missing metronome:\n{xml}"
        );
        assert!(
            xml.contains("<sound tempo=\"80\"/>"),
            "missing sound tempo:\n{xml}"
        );
        assert!(
            xml.contains("<words>SWING</words>"),
            "missing SWING words:\n{xml}"
        );
        assert!(
            xml.contains("<kind>major-seventh</kind>") || xml.contains("major-seventh"),
            "missing major-seventh kind:\n{xml}"
        );
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
    }

    #[test]
    fn inst_change_uses_other_direction_and_roundtrips_without_words_pollution() {
        let input = ScoreInput {
            title: Some("InstChange OtherDirection".to_string()),
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            key_fifths: 0,
            notes: vec![
                NoteInput {
                    pitch: Some("C4".to_string()),
                    onset: 0.0,
                    dur: 2.0,
                    voice: 1,
                    ..Default::default()
                },
                NoteInput {
                    pitch: Some("D4".to_string()),
                    onset: 2.0,
                    dur: 2.0,
                    voice: 1,
                    ..Default::default()
                },
                NoteInput {
                    pitch: Some("E4".to_string()),
                    onset: 4.0,
                    dur: 4.0,
                    voice: 1,
                    ..Default::default()
                },
            ],
            measure_attrs: vec![
                MeasureAttr {
                    measure: 1,
                    timed_events: vec![TimedEvent {
                        onset_beats: 2.0,
                        kind: "inst-change".to_string(),
                        value: "inst-change".to_string(),
                    }],
                    ..Default::default()
                },
                MeasureAttr {
                    measure: 2,
                    full: Some(Box::new(FullMeasureExt {
                        inst_change: true,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (score, _) = parse_score(&input).expect("parse inst-change score");
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);
        assert_eq!(
            xml.matches("<other-direction print-object=\"no\">inst-change</other-direction>")
                .count(),
            2,
            "expected both timed and bar-head inst-change as <other-direction>:\n{xml}"
        );
        assert!(
            !xml.contains("<words"),
            "inst-change must never emit <words>:\n{xml}"
        );

        #[cfg(feature = "bekern")]
        {
            let events =
                crate::musicxml_import::bekern_events(&xml).expect("import inst-change xml");
            let headers = crate::musicxml_import::staff_headers(&xml).expect("headers");
            let (toks, _) = crate::bekern::to_bekern_full(&events, &headers).expect("bekern");
            assert_eq!(
                toks.iter()
                    .filter(|t| t.as_str() == "<inst-change>")
                    .count(),
                2,
                "expected 2 round-tripped <inst-change> tokens: {toks:?}"
            );
            assert!(
                !toks.iter().any(|t| t.as_str() == "<dir>"),
                "inst-change must not round-trip as <dir>: {toks:?}"
            );
        }
    }

    #[test]
    fn multistaff_midbar_transpose_and_figured_bass_preserve_staff_scoping() {
        let input = ScoreInput {
            title: Some("Multi-Staff Scoping".to_string()),
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            key_fifths: 0,
            parts: vec![
                PartInput {
                    name: "Piano".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![
                        NoteInput::note("C5", 0.0, 2.0),
                        NoteInput::note("D5", 2.0, 2.0),
                    ],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 0.0,
                            kind: "fb".to_string(),
                            value: "6/4".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Piano".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![
                        NoteInput::note("C3", 0.0, 2.0),
                        NoteInput::note("G2", 2.0, 2.0),
                    ],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![
                            TimedEvent {
                                onset_beats: 0.0,
                                kind: "fb".to_string(),
                                value: "#6/4".to_string(),
                            },
                            TimedEvent {
                                onset_beats: 2.0,
                                kind: "transpose".to_string(),
                                value: "-1:-2".to_string(),
                            },
                        ],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (score, _) = parse_score(&input).expect("parse grand staff");
        let mut losses = LossTable::default();
        let xml = to_musicxml(&score, &mut losses);

        // Staff-2 mid-bar transpose carries number="2".
        assert!(
            xml.contains("<transpose number=\"2\"><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>"),
            "missing staff-scoped mid-bar <transpose number=\"2\">:\n{xml}"
        );
        // Staff-1 figured-bass omits <staff>; Staff-2 figured-bass emits <staff>2</staff>.
        assert!(
            xml.contains("<figured-bass><figure><figure-number>6</figure-number></figure><figure><figure-number>4</figure-number></figure></figured-bass>"),
            "staff-1 figured-bass should omit <staff>:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><prefix>sharp</prefix><figure-number>6</figure-number></figure><figure><figure-number>4</figure-number></figure><staff>2</staff></figured-bass>"),
            "staff-2 figured-bass missing <staff>2</staff>:\n{xml}"
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn non_tuplet_irregular_duration_emits_no_time_modification() {
        // 1. Direct NoteInput with 600 ticks (1.25 beats at divisions=480) and tuplet=None
        //    must NOT invent `<time-modification>` or `<tuplet>` or MSCX `<Tuplet>`.
        let input = ScoreInput {
            title: Some("No Phantom Tuplet".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![
                NoteInput::note("C4", 0.0, 1.25),
                NoteInput::note("D4", 1.25, 2.75),
            ],
            ..Default::default()
        };
        let (score, mut losses) = parse_score(&input).expect("parse 600-tick non-tuplet");
        let xml = to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("<duration>600</duration>"),
            "expected exact 600-tick duration:\n{xml}"
        );
        assert!(
            !xml.contains("<time-modification>"),
            "non-tuplet 600-tick note must NOT emit phantom <time-modification>:\n{xml}"
        );
        assert!(
            !xml.contains("<tuplet "),
            "non-tuplet 600-tick note must NOT emit phantom <tuplet>:\n{xml}"
        );
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");

        let mscx = to_mscx(&score, &mut LossTable::default());
        assert!(
            !mscx.contains("<Tuplet>"),
            "non-tuplet 600-tick note must NOT emit phantom MSCX <Tuplet>:\n{mscx}"
        );

        // 2. Merged tie chain from bekern with ZERO tup-* tokens summing to 600 ticks
        //    (quarter + 16th = 1.25 beats = 600 ticks, e.g. prelude-in-g-minor).
        let bekern = "clef-G-2 key-2 time-4-4 \
            voice-1 quarter C 4 tie-start 16th C 4 tie-stop \
            half D 4 quarter E 4 16th F 4 bar";
        let dec = crate::decode::decode_bekern(bekern).expect("decode merged tie chain");
        let (sc_bk, mut l_bk) = parse_score(&dec).expect("parse merged tie chain");
        let xml_bk = to_musicxml(&sc_bk, &mut l_bk);
        assert!(
            !xml_bk.contains("<time-modification>"),
            "0-tup-* bekern stream must emit ZERO <time-modification>:\n{xml_bk}"
        );
        assert!(
            !xml_bk.contains("<tuplet "),
            "0-tup-* bekern stream must emit ZERO <tuplet>:\n{xml_bk}"
        );
        assert!(!has_errors(&validate_musicxml(&xml_bk)));
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn three_staff_part_exports_left_right_barlines_voltas_and_repeat_times() {
        let stream = "<schema:full> <part> <part_name> Organ </text_span> \
            <staff-def> clef-G-2 key+0 time-4-4 \
            <staff-def> clef-G-2 key+0 \
            <staff-def> clef-F-4 key+0 \
            bar-repeat-left volta-1 rep-count 3 \
            voice-1 whole C 5 <staff> voice-1 whole E 4 <staff> voice-1 whole C 3 bar-repeat-right \
            volta-2 voice-1 whole D 5 <staff> voice-1 whole F 4 <staff> voice-1 whole D 3 bar-light-heavy";
        let dec = crate::decode::decode_bekern(stream).expect("decode 3-staff organ");
        let (sc, mut losses) = parse_score(&dec).expect("parse 3-staff organ");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            xml.contains("<barline location=\"left\"><bar-style>heavy-light</bar-style><ending number=\"1\" type=\"start\"/><repeat direction=\"forward\"/></barline>"),
            "missing left barline + volta-1 start on >=3-staff part:\n{xml}"
        );
        assert!(
            xml.contains("<barline location=\"right\"><bar-style>light-heavy</bar-style><ending number=\"1\" type=\"stop\"/><repeat direction=\"backward\" times=\"3\"/></barline>"),
            "missing closing volta-1 stop or times=\"3\" on >=3-staff part:\n{xml}"
        );
        assert!(
            xml.contains(
                "<barline location=\"left\"><ending number=\"2\" type=\"start\"/></barline>"
            ),
            "missing volta-2 start on >=3-staff part:\n{xml}"
        );
        assert!(
            xml.contains("<barline location=\"right\"><bar-style>light-heavy</bar-style><ending number=\"2\" type=\"discontinue\"/></barline>"),
            "missing volta-2 discontinue on >=3-staff part:\n{xml}"
        );
        assert!(!has_errors(&validate_musicxml(&xml)));

        let mscx = to_mscx(&sc, &mut LossTable::default());
        assert!(
            mscx.contains("<endRepeat>3</endRepeat>"),
            "MSCX must emit <endRepeat>3</endRepeat> when rep-count 3 is present:\n{mscx}"
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn single_and_two_staff_repeat_times_export_musicxml_and_mscx() {
        let bekern_1 =
            "<schema:full> clef-G-2 key+0 time-4-4 rep-count 4 voice-1 whole C 5 bar-repeat-right \
            voice-1 whole D 5 bar-repeat-right";
        let dec1 = crate::decode::decode_bekern(bekern_1).expect("decode 1-staff rep-count");
        let (sc1, mut l1) = parse_score(&dec1).expect("parse 1-staff rep-count");
        let xml1 = to_musicxml(&sc1, &mut l1);
        assert!(
            xml1.contains("<repeat direction=\"backward\" times=\"4\"/>"),
            "1-staff xml:\n{xml1}"
        );
        let mscx1 = to_mscx(&sc1, &mut LossTable::default());
        assert!(
            mscx1.contains("<endRepeat>4</endRepeat>"),
            "1-staff mscx:\n{mscx1}"
        );
        assert!(
            mscx1.contains("<endRepeat>2</endRepeat>"),
            "default mscx:\n{mscx1}"
        );

        let bekern_2 = "<schema:full> <group> brace <part> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 \
            rep-count 5 voice-1 whole C 5 <staff> voice-1 whole C 3 bar-repeat-right";
        let dec2 = crate::decode::decode_bekern(bekern_2).expect("decode 2-staff rep-count");
        let (sc2, mut l2) = parse_score(&dec2).expect("parse 2-staff rep-count");
        let xml2 = to_musicxml(&sc2, &mut l2);
        assert!(
            xml2.contains("<repeat direction=\"backward\" times=\"5\"/>"),
            "2-staff xml:\n{xml2}"
        );
        let mscx2 = to_mscx(&sc2, &mut LossTable::default());
        assert!(
            mscx2.contains("<endRepeat>5</endRepeat>"),
            "2-staff mscx:\n{mscx2}"
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn realbook_autumn_leaves_chords_roundtrip_and_2_per_bar() {
        // Test all Real Book chord syntaxes (ASCII + Unicode minus/flat), 2 chords in 1 bar,
        // pickup before repeat, and volta-1 / volta-2 end-to-end through bekern -> MusicXML + MSCX.
        for (raw, exp_step, exp_alter, exp_suffix, exp_kind) in [
            ("A-7", 'A', 0, "-7", "minor-seventh"),
            ("A\u{2212}7", 'A', 0, "-7", "minor-seventh"),
            ("D7", 'D', 0, "7", "dominant"),
            ("Gmaj7", 'G', 0, "maj7", "major-seventh"),
            ("Cmaj7", 'C', 0, "maj7", "major-seventh"),
            ("F#-7b5", 'F', 1, "-7b5", "half-diminished"),
            ("F#\u{2212}7\u{266d}5", 'F', 1, "-7b5", "half-diminished"),
            ("F#-7(b5)", 'F', 1, "-7(b5)", "half-diminished"),
            ("B7", 'B', 0, "7", "dominant"),
            ("B7b9", 'B', 0, "7b9", "dominant"),
            ("B7\u{266d}9", 'B', 0, "7b9", "dominant"),
            ("E-", 'E', 0, "-", "minor"),
            ("E\u{2212}", 'E', 0, "-", "minor"),
            ("E-7", 'E', 0, "-7", "minor-seventh"),
            ("D-7", 'D', 0, "-7", "minor-seventh"),
            ("C-(maj7)", 'C', 0, "-(maj7)", "major-minor"),
            ("G7", 'G', 0, "7", "dominant"),
        ] {
            let p = parse_chord_symbol(raw).unwrap();
            assert_eq!(p.root_step, exp_step, "raw={raw}");
            assert_eq!(p.root_alter, exp_alter, "raw={raw}");
            assert_eq!(p.suffix.as_ref(), exp_suffix, "raw={raw}");
            assert_eq!(p.kind_enum, exp_kind, "raw={raw}");
        }

        let stream = "<schema:full> <part> <staff-def> clef-G-2 key+1 time-4-4 \
            voice-1 quarter E 4 quarter F 4 a1 quarter G 4 bar \
            bar-repeat-left voice-1 whole C 5 tie-start bar \
            volta-1 voice-1 quarter C 5 tie-stop quarter B 3 quarter C 4 a1 quarter D 4 a1 bar-repeat-right \
            volta-2 voice-1 half E 4 half A 4 bar \
            voice-1 half D 4 half G 4 bar-light-heavy \
            <harm> @3 A-7 </text_span> \
            <harm> @4 F#\u{2212}7\u{266d}5 </text_span> \
            <harm> @8 E-7 </text_span> \
            <harm> @9 A7 </text_span> \
            <harm> @10 D-7 </text_span> \
            <harm> @11 G7 </text_span>";
        let dec = crate::decode::decode_bekern(stream).expect("decode Real Book Autumn Leaves");
        let (sc, mut losses) = parse_score(&dec).expect("parse Real Book Autumn Leaves");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            xml.contains("<ending number=\"1\" type=\"start\"/>"),
            "missing volta-1:\n{xml}"
        );
        assert!(
            xml.contains("<ending number=\"2\" type=\"start\"/>"),
            "missing volta-2:\n{xml}"
        );
        assert!(
            xml.contains("<kind text=\"-7\">minor-seventh</kind>"),
            "missing -7:\n{xml}"
        );
        assert!(xml.contains("<root-step>F</root-step><root-alter>1</root-alter></root><kind text=\"-7b5\">half-diminished</kind>"), "missing F#-7b5:\n{xml}");
        assert!(
            xml.contains("<kind text=\"7\">dominant</kind>"),
            "missing A7/G7:\n{xml}"
        );
        assert!(
            !has_errors(&validate_musicxml(&xml)),
            "validation errors:\n{xml}"
        );

        let mscx = to_mscx(&sc, &mut LossTable::default());
        assert!(mscx.contains("<name>-7</name>"), "mscx missing -7:\n{mscx}");
        assert!(
            mscx.contains("<name>-7b5</name>"),
            "mscx missing -7b5:\n{mscx}"
        );
    }

    #[test]
    fn to_mscx_rhythm_slashes_noteheads_ghost_and_measure_repeat() {
        let mut slash_note = NoteInput::note("B4", 0.0, 1.0);
        slash_note.full = Some(Box::new(FullNoteExt {
            notehead: Some("slash".to_string()),
            ..Default::default()
        }));
        let mut paren_x = NoteInput::note("C5", 1.0, 1.0);
        paren_x.full = Some(Box::new(FullNoteExt {
            notehead: Some("x".to_string()),
            notehead_paren: true,
            ..Default::default()
        }));
        let mut dia_note = NoteInput::note("D5", 2.0, 1.0);
        dia_note.full = Some(Box::new(FullNoteExt {
            notehead: Some("diamond".to_string()),
            stem: Some("stem-none".to_string()),
            ..Default::default()
        }));
        let mut tri_note = NoteInput::note("E5", 3.0, 1.0);
        tri_note.full = Some(Box::new(FullNoteExt {
            notehead: Some("triangle".to_string()),
            ..Default::default()
        }));
        // Bar 2: mrep-1 measure repeat (empty or bar rest).
        let input = ScoreInput {
            title: Some("Untitled".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Rhythm".to_string(),
                notes: vec![
                    slash_note,
                    paren_x,
                    dia_note,
                    tri_note,
                    NoteInput::rest(4.0, 4.0),
                ],
                ..Default::default()
            }],
            measure_attrs: vec![MeasureAttr {
                measure: 2,
                full: Some(Box::new(FullMeasureExt {
                    measure_repeat: Some(1),
                    ..Default::default()
                })),
                ..Default::default()
            }],
            ..Default::default()
        };
        let (score, mut losses) = parse_score(&input).expect("parse slash+mrep score");
        let mscx = to_mscx(&score, &mut losses);

        assert!(
            mscx.contains("<head>slash</head>"),
            "missing <head>slash</head>:\n{mscx}"
        );
        assert!(
            mscx.contains("<head>cross</head>"),
            "missing <head>cross</head>:\n{mscx}"
        );
        assert!(
            mscx.contains("<head>diamond</head>"),
            "missing <head>diamond</head>:\n{mscx}"
        );
        assert!(
            mscx.contains("<head>triangle-up</head>"),
            "missing <head>triangle-up</head>:\n{mscx}"
        );
        assert!(
            mscx.contains("<ghost>1</ghost>"),
            "missing <ghost>1</ghost>:\n{mscx}"
        );
        assert_eq!(
            mscx.matches("<noStem>1</noStem>").count(),
            2,
            "expected 2 <noStem>1</noStem>:\n{mscx}"
        );
        assert!(
            mscx.contains("<MeasureRepeat>\n            <subtype>1</subtype>"),
            "missing <MeasureRepeat><subtype>1</subtype>:\n{mscx}"
        );
        // Untitled must not emit a visible <VBox> title.
        assert!(
            !mscx.contains("<VBox>"),
            "Untitled should suppress visible <VBox>:\n{mscx}"
        );
        assert!(check_mscx_structure(&mscx).is_ok());

        // With slash_use_stems = true, nh-slash keeps its stem.
        let mut stemmed_slash = NoteInput::note("B4", 0.0, 4.0);
        stemmed_slash.full = Some(Box::new(FullNoteExt {
            notehead: Some("slash".to_string()),
            ..Default::default()
        }));
        let stemmed_in = ScoreInput {
            title: Some("Stemmed Slash".to_string()),
            divisions: 480,
            parts: vec![PartInput {
                name: "Guitar".to_string(),
                notes: vec![stemmed_slash],
                ..Default::default()
            }],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                full: Some(Box::new(FullMeasureExt {
                    slash_style: Some(true),
                    slash_use_stems: true,
                    ..Default::default()
                })),
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_st, mut l_st) = parse_score(&stemmed_in).unwrap();
        let mscx_st = to_mscx(&sc_st, &mut l_st);
        assert!(mscx_st.contains("<head>slash</head>"));
        assert!(
            !mscx_st.contains("<noStem>1</noStem>"),
            "slash_use_stems must keep stem:\n{mscx_st}"
        );
    }

    #[test]
    fn to_mscx_dedups_dynamics_no_bogus_stafftext_and_spanners_markers_jumps_volta_tempo_reh() {
        let mut ma1 = MeasureAttr {
            measure: 1,
            volta: Some("1".to_string()),
            timed_events: vec![
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "dynamic".to_string(),
                    value: "mf".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "hairpin".to_string(),
                    value: "cresc-niente".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "ottava".to_string(),
                    value: "8va".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "pedal".to_string(),
                    value: "start".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "tempo".to_string(),
                    value: "quarter=120".to_string(),
                },
                TimedEvent {
                    onset_beats: 0.0,
                    kind: "reh".to_string(),
                    value: "box:A".to_string(),
                },
            ],
            full: Some(Box::new(FullMeasureExt {
                navigation: vec!["Segno".to_string()],
                ..Default::default()
            })),
            ..Default::default()
        };
        ma1.push_dynamic("mf");
        ma1.push_hairpin("cresc-niente");

        let ma2 = MeasureAttr {
            measure: 2,
            barline_right: Some("repeat-right".to_string()),
            timed_events: vec![
                TimedEvent {
                    onset_beats: 2.0,
                    kind: "hairpin".to_string(),
                    value: "stop".to_string(),
                },
                TimedEvent {
                    onset_beats: 4.0,
                    kind: "ottava".to_string(),
                    value: "stop".to_string(),
                },
                TimedEvent {
                    onset_beats: 4.0,
                    kind: "pedal".to_string(),
                    value: "stop".to_string(),
                },
            ],
            full: Some(Box::new(FullMeasureExt {
                volta_stop: Some("stop".to_string()),
                navigation: vec!["Fine".to_string(), "nav-ds-al-fine".to_string()],
                ..Default::default()
            })),
            ..Default::default()
        };

        let input = ScoreInput {
            title: Some("Spanner Parity".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![
                PartInput {
                    name: "Piano RH".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![
                        NoteInput::note("C5", 0.0, 4.0),
                        NoteInput::note("D5", 4.0, 4.0),
                    ],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        group_symbol: Some("brace".to_string()),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Piano LH".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![
                        NoteInput::note("C3", 0.0, 4.0),
                        NoteInput::note("G2", 4.0, 4.0),
                    ],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            measure_attrs: vec![ma1, ma2],
            ..Default::default()
        };
        let (score, mut losses) = parse_score(&input).expect("parse parity score");
        let mscx = to_mscx(&score, &mut losses);

        // No duplicate <Dynamic> on Staff 1 (only 1 per staff -> 2 total across 2 staves, not 4!).
        assert_eq!(
            mscx.matches("<subtype>mf</subtype>").count(),
            2,
            "duplicate <Dynamic> detected:\n{mscx}"
        );
        // No bogus <StaffText> leaking cresc / 8va / start / stop!
        assert!(
            !mscx.contains("<StaffText>"),
            "bogus <StaffText> leaked:\n{mscx}"
        );
        // HairPin, Ottava, Pedal spanners present
        assert!(
            mscx.contains("<Spanner type=\"HairPin\">"),
            "missing HairPin:\n{mscx}"
        );
        assert!(
            mscx.contains("<niente>1</niente>"),
            "missing niente:\n{mscx}"
        );
        assert!(
            mscx.contains("<Spanner type=\"Ottava\">"),
            "missing Ottava:\n{mscx}"
        );
        assert!(
            mscx.contains("<Spanner type=\"Pedal\">"),
            "missing Pedal:\n{mscx}"
        );
        // Multi-bar Volta: m1..=m2 (2 measures, ending on repeat-right -> endHookType=1, dm=1, df=mlen since last bar), only on i == 0!
        assert_eq!(
            mscx.matches("<Volta>").count(),
            1,
            "Volta must emit only on i==0:\n{mscx}"
        );
        assert!(
            mscx.contains("<endHookType>1</endHookType>"),
            "missing closed volta endHookType=1:\n{mscx}"
        );
        // Markers & Jumps only on i == 0
        assert_eq!(
            mscx.matches("<Marker>").count(),
            2,
            "expected Segno + Fine markers on i==0 only:\n{mscx}"
        );
        assert!(mscx.contains("<subtype>segno</subtype>"));
        assert!(mscx.contains("<subtype>fine</subtype>"));
        assert_eq!(
            mscx.matches("<Jump>").count(),
            1,
            "expected 1 Jump on i==0 only:\n{mscx}"
        );
        assert!(mscx.contains("<subtype>dsAlFine</subtype>"));
        // Tempo BPS (120 BPM = 2 BPS) + metNoteQuarterUp
        assert!(
            mscx.contains("<tempo>2</tempo>"),
            "missing <tempo>2</tempo>:\n{mscx}"
        );
        assert!(
            mscx.contains("<sym>metNoteQuarterUp</sym>"),
            "missing metNoteQuarterUp:\n{mscx}"
        );
        // RehearsalMark box:A -> frameType 1, stripped text A
        assert!(
            mscx.contains("<frameType>1</frameType>"),
            "missing <frameType>1</frameType>:\n{mscx}"
        );
        assert!(
            mscx.contains("<text>A</text>"),
            "missing stripped rehearsal text A:\n{mscx}"
        );
        assert!(
            !mscx.contains("box:A"),
            "box: prefix was not stripped:\n{mscx}"
        );
        // Grouped multi-staff <Part> with <Bracket> and <barLineSpan>, passing check_mscx_structure!
        assert_eq!(
            mscx.matches("<Part id=").count(),
            1,
            "expected 1 grouped <Part>:\n{mscx}"
        );
        assert!(
            mscx.contains("<Bracket type=\"1\" span=\"2\" col=\"0\"/>"),
            "missing <Bracket>:\n{mscx}"
        );
        assert!(
            mscx.contains("<barLineSpan>1</barLineSpan>"),
            "missing <barLineSpan>:\n{mscx}"
        );
        let (p_staves, top_staves) = check_mscx_structure(&mscx).expect("check_mscx_structure");
        assert_eq!((p_staves, top_staves), (2, 2));
    }

    #[test]
    fn mscx_type_frac_long_maxima_and_midpiece_split_bar_numbering() {
        assert_eq!(mscx_type_frac("long", 0), MscxFrac::new(4, 1));
        assert_eq!(mscx_type_frac("maxima", 0), MscxFrac::new(8, 1));
        assert_eq!(mscx_type_frac("quarter", 3), MscxFrac::new(15, 32));

        // Mid-piece split bar (m > 0 && is_pickup) must emit number="1a" implicit="yes", never number="0".
        let input = ScoreInput {
            title: Some("Midpiece Split".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![
                NoteInput::note("C4", 0.0, 4.0),
                NoteInput::note("D4", 4.0, 2.0),
                NoteInput::note("E4", 6.0, 2.0),
            ],
            measure_attrs: vec![
                MeasureAttr {
                    measure: 2,
                    full: Some(Box::new(FullMeasureExt {
                        pickup: true,
                        pickup_beats: Some(2.0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                MeasureAttr {
                    measure: 3,
                    full: Some(Box::new(FullMeasureExt {
                        pickup: true,
                        pickup_beats: Some(2.0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (score, mut losses) = parse_score(&input).expect("parse split bar score");
        let xml = to_musicxml(&score, &mut losses);
        assert!(xml.contains("<measure number=\"1\">"), "missing m1:\n{xml}");
        assert!(
            xml.contains("<measure number=\"1a\" implicit=\"yes\">"),
            "mid-piece split bar must use number=\"1a\" implicit=\"yes\":\n{xml}"
        );
        assert!(
            !xml.contains("<measure number=\"0\""),
            "mid-piece split bar must NOT emit number=\"0\":\n{xml}"
        );
    }

    #[test]
    fn musicxml_p0_tied_barline_natural_ties_chord_kinds_and_shorthand_tempo() {
        // 1. Tied-across-barline accidental records in MeasureAccState so following untied natural emits <accidental>natural</accidental>.
        let mut fsharp_1 = NoteInput::note("F#4", 2.0, 2.0);
        fsharp_1.tie_start = true;
        let mut fsharp_2 = NoteInput::note("F#4", 4.0, 2.0);
        fsharp_2.tie_stop = true;
        let fnat_2 = NoteInput::note("F4", 6.0, 2.0);
        let input = ScoreInput {
            title: Some("Tied Barline Nat".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![NoteInput::note("C4", 0.0, 2.0), fsharp_1, fsharp_2, fnat_2],
            ..Default::default()
        };
        let (sc, mut losses) = parse_score(&input).unwrap();
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            xml.contains("<accidental>natural</accidental>"),
            "untied natural after tied-across-barline F#4 must emit <accidental>natural</accidental>:\n{xml}"
        );

        // 2. Chord kind enum edge cases: Maj, ^, sus4/sus2 before 7/9/13/maj7, o/º, 7+.
        assert_eq!(chord_suffix_to_kind_enum("Maj7"), "major-seventh");
        assert_eq!(chord_suffix_to_kind_enum("Maj"), "major");
        assert_eq!(chord_suffix_to_kind_enum("^7"), "major-seventh");
        assert_eq!(chord_suffix_to_kind_enum("^9"), "major-ninth");
        assert_eq!(chord_suffix_to_kind_enum("13sus4"), "suspended-fourth");
        assert_eq!(chord_suffix_to_kind_enum("maj7sus4"), "suspended-fourth");
        assert_eq!(chord_suffix_to_kind_enum("7sus2"), "suspended-second");
        assert_eq!(chord_suffix_to_kind_enum("o7(b9)"), "diminished-seventh");
        assert_eq!(chord_suffix_to_kind_enum("º7"), "diminished-seventh");
        assert_eq!(chord_suffix_to_kind_enum("º"), "diminished");
        assert_eq!(chord_suffix_to_kind_enum("7+"), "augmented-seventh");

        // 3. Shorthand tempos: q=120 and Allegro (120).
        assert_eq!(
            parse_metronome_tempo("q=120"),
            Some(("quarter", 0, "120", 120.0, None))
        );
        assert_eq!(
            parse_metronome_tempo("Allegro (120)"),
            Some(("quarter", 0, "120", 120.0, Some("Allegro")))
        );
    }

    #[test]
    fn figured_bass_suffix_accidentals_roundtrip_symmetrically() {
        let cases = ["6n", "6#", "6b", "6##", "6bb", "#3", "6/5", "4/3"];
        let mut ma_events = Vec::new();
        let mut notes = Vec::new();
        for (idx, fb) in cases.iter().enumerate() {
            let m = idx as u32 + 1;
            let onset = idx as f64 * 4.0;
            notes.push(NoteInput::note("C4", onset, 4.0));
            ma_events.push(MeasureAttr {
                measure: m,
                timed_events: vec![TimedEvent {
                    onset_beats: 0.0,
                    kind: "fb".to_string(),
                    value: (*fb).to_string(),
                }],
                ..Default::default()
            });
        }
        let input = ScoreInput {
            title: Some("Figured Bass Suffixes".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes,
            measure_attrs: ma_events,
            ..Default::default()
        };
        let (sc, mut losses) = parse_score(&input).expect("parse fb score");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            xml.contains("<figured-bass><figure><figure-number>6</figure-number><suffix>natural</suffix></figure></figured-bass>"),
            "6n must emit <figure-number>6</figure-number><suffix>natural</suffix>:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><figure-number>6</figure-number><suffix>sharp</suffix></figure></figured-bass>"),
            "6# missing:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><figure-number>6</figure-number><suffix>flat</suffix></figure></figured-bass>"),
            "6b missing:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><figure-number>6</figure-number><suffix>double-sharp</suffix></figure></figured-bass>"),
            "6## missing:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><figure-number>6</figure-number><suffix>flat-flat</suffix></figure></figured-bass>"),
            "6bb missing:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><prefix>sharp</prefix><figure-number>3</figure-number></figure></figured-bass>"),
            "#3 missing:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><figure-number>6</figure-number></figure><figure><figure-number>5</figure-number></figure></figured-bass>"),
            "6/5 missing:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><figure-number>4</figure-number></figure><figure><figure-number>3</figure-number></figure></figured-bass>"),
            "4/3 missing:\n{xml}"
        );

        let re_evs = crate::musicxml_import::bekern_events(&xml).expect("reimport fb xml");
        let re_fbs: Vec<String> = re_evs
            .iter()
            .filter_map(|ev| ev.full.as_deref())
            .flat_map(|f| {
                f.text_spans
                    .iter()
                    .filter(|(k, _)| k == "<fb>")
                    .map(|(_, v)| v.clone())
            })
            .collect();
        assert_eq!(
            re_fbs,
            cases.iter().map(|s| s.to_string()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn figured_bass_backslash_suffix_export_and_roundtrip() {
        let cases = ["6\\", "6backslash", "6back-slash", "#6backslash", "backslash"];
        let mut ma_events = Vec::new();
        let mut notes = Vec::new();
        for (idx, fb) in cases.iter().enumerate() {
            let m = idx as u32 + 1;
            let onset = idx as f64 * 4.0;
            notes.push(NoteInput::note("C3", onset, 4.0));
            ma_events.push(MeasureAttr {
                measure: m,
                timed_events: vec![TimedEvent {
                    onset_beats: 0.0,
                    kind: "fb".to_string(),
                    value: (*fb).to_string(),
                }],
                ..Default::default()
            });
        }
        let input = ScoreInput {
            title: Some("Figured Bass Backslash".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes,
            measure_attrs: ma_events,
            ..Default::default()
        };
        let (sc, mut losses) = parse_score(&input).expect("parse backslash fb score");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            !has_errors(&validate_musicxml(&xml)),
            "validate_musicxml errors:\n{xml}"
        );
        assert_eq!(
            xml.matches("<figured-bass><figure><figure-number>6</figure-number><suffix>back-slash</suffix></figure></figured-bass>").count(),
            3,
            "6\\\\, 6backslash, and 6back-slash must all emit <figure-number>6</figure-number><suffix>back-slash</suffix>:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><prefix>sharp</prefix><figure-number>6</figure-number><suffix>back-slash</suffix></figure></figured-bass>"),
            "#6backslash must emit <prefix>sharp</prefix><figure-number>6</figure-number><suffix>back-slash</suffix>:\n{xml}"
        );
        assert!(
            xml.contains("<figured-bass><figure><suffix>back-slash</suffix></figure></figured-bass>"),
            "standalone backslash must emit <suffix>back-slash</suffix> without flat prefix:\n{xml}"
        );
        assert!(
            !xml.contains("6backslash") && !xml.contains("6back-slash"),
            "must not emit literal backslash strings in figure-number:\n{xml}"
        );

        let re_evs = crate::musicxml_import::bekern_events(&xml).expect("reimport fb xml");
        let re_fbs: Vec<String> = re_evs
            .iter()
            .filter_map(|ev| ev.full.as_deref())
            .flat_map(|f| {
                f.text_spans
                    .iter()
                    .filter(|(k, _)| k == "<fb>")
                    .map(|(_, v)| v.clone())
            })
            .collect();
        assert_eq!(re_fbs, vec!["6\\", "6\\", "6\\", "#6\\", "\\"]);
    }

    #[test]
    fn parse_chord_symbol_rejects_non_chord_sticking_and_preserves_valid_chords() {
        assert!(
            parse_chord_symbol("R").is_none(),
            "snare sticking R must return None"
        );
        assert!(
            parse_chord_symbol("L").is_none(),
            "snare sticking L must return None"
        );
        assert!(
            parse_chord_symbol("").is_none(),
            "empty chord must return None"
        );
        assert!(
            parse_chord_symbol("   ").is_none(),
            "whitespace must return None"
        );

        let c = parse_chord_symbol("C").expect("C");
        assert_eq!(
            (
                c.root_step,
                c.root_alter,
                c.suffix.as_ref(),
                c.kind_enum,
                c.bass,
                c.no_chord
            ),
            ('C', 0, "", "major", None, false)
        );

        let dm7 = parse_chord_symbol("Dm7").expect("Dm7");
        assert_eq!(
            (
                dm7.root_step,
                dm7.root_alter,
                dm7.suffix.as_ref(),
                dm7.kind_enum,
                dm7.bass,
                dm7.no_chord
            ),
            ('D', 0, "m7", "minor-seventh", None, false)
        );

        let fshm7b5 = parse_chord_symbol("F#m7b5").expect("F#m7b5");
        assert_eq!(
            (
                fshm7b5.root_step,
                fshm7b5.root_alter,
                fshm7b5.suffix.as_ref(),
                fshm7b5.kind_enum,
                fshm7b5.bass,
                fshm7b5.no_chord
            ),
            ('F', 1, "m7b5", "half-diminished", None, false)
        );

        let g7_b = parse_chord_symbol("G7/B").expect("G7/B");
        assert_eq!(
            (
                g7_b.root_step,
                g7_b.root_alter,
                g7_b.suffix.as_ref(),
                g7_b.kind_enum,
                g7_b.bass,
                g7_b.no_chord
            ),
            ('G', 0, "7", "dominant", Some(('B', 0)), false)
        );

        let bb13s11 = parse_chord_symbol("Bb13#11").expect("Bb13#11");
        assert_eq!(
            (
                bb13s11.root_step,
                bb13s11.root_alter,
                bb13s11.suffix.as_ref(),
                bb13s11.kind_enum,
                bb13s11.bass,
                bb13s11.no_chord
            ),
            ('B', -1, "13#11", "dominant-13th", None, false)
        );

        let nc = parse_chord_symbol("N.C.").expect("N.C.");
        assert!(nc.no_chord);
        assert_eq!(nc.kind_enum, "none");

        // Exporting invalid harmony strings via MusicXML or MSCX must emit zero <harmony>/<Harmony>.
        let input = ScoreInput {
            title: Some("Snare Sticking No Harm".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![NoteInput::note("C4", 0.0, 4.0)],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![
                    TimedEvent {
                        onset_beats: 0.0,
                        kind: "harm".to_string(),
                        value: "R".to_string(),
                    },
                    TimedEvent {
                        onset_beats: 1.0,
                        kind: "harm".to_string(),
                        value: "L".to_string(),
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc, mut losses) = parse_score(&input).expect("parse");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            !xml.contains("<harmony"),
            "R/L must not fabricate <harmony>:\n{xml}"
        );
        let mscx = to_mscx(&sc, &mut LossTable::default());
        assert!(
            !mscx.contains("<Harmony>"),
            "R/L must not fabricate <Harmony>:\n{mscx}"
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn portato_staccato_tenuto_canonicalizes_to_detached_legato_in_musicxml() {
        // 1. Co-occurring stacc + tenuto on the same note emits `<detached-legato/>`
        //    instead of `<staccato/><tenuto/>`, while preserving other articulations
        //    and leaving solo stacc / solo tenuto unchanged.
        let mut n_portato = NoteInput::note("C4", 0.0, 1.0);
        n_portato.articulations = vec!["stacc".to_string(), "tenuto".to_string()];
        let mut n_portato_accent = NoteInput::note("D4", 1.0, 1.0);
        n_portato_accent.articulations = vec![
            "tenuto".to_string(),
            "accent".to_string(),
            "stacc".to_string(),
            "art-detached-legato".to_string(),
        ];
        let mut n_stacc = NoteInput::note("E4", 2.0, 1.0);
        n_stacc.articulations = vec!["stacc".to_string()];
        let mut n_tenuto = NoteInput::note("F4", 3.0, 1.0);
        n_tenuto.articulations = vec!["tenuto".to_string()];

        let input = ScoreInput {
            title: Some("Portato Canonicalization".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![n_portato, n_portato_accent, n_stacc, n_tenuto],
            ..Default::default()
        };
        let (sc, mut losses) = parse_score(&input).expect("parse portato score");
        let xml = to_musicxml(&sc, &mut losses);
        assert_eq!(
            xml.matches("<detached-legato/>").count(),
            2,
            "expected 2 <detached-legato/>:\n{xml}"
        );
        assert_eq!(
            xml.matches("<staccato/>").count(),
            1,
            "only E4 should emit <staccato/>:\n{xml}"
        );
        assert_eq!(
            xml.matches("<tenuto/>").count(),
            1,
            "only F4 should emit <tenuto/>:\n{xml}"
        );
        assert_eq!(
            xml.matches("<accent/>").count(),
            1,
            "D4 accent must survive:\n{xml}"
        );
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");

        // 2. Round-trip `musicxml -> bekern_v4 -> decode -> musicxml` preserves `<detached-legato/>`.
        let evs = crate::musicxml_import::bekern_events(&xml).expect("reimport portato xml");
        let hdrs = crate::musicxml_import::staff_headers(&xml).expect("reimport headers");
        let (v4_toks, _) = crate::bekern::to_bekern_v4(&evs, &hdrs).expect("to_bekern_v4");
        assert!(
            v4_toks.iter().any(|t| t == "art-detached-legato"),
            "expected art-detached-legato in v4 tokens: {v4_toks:?}"
        );
        let dec = crate::decode::decode_bekern_unmerged(&v4_toks.join(" ")).expect("decode v4");
        let (sc2, mut l2) = parse_score(&dec).expect("parse roundtrip");
        let xml2 = to_musicxml(&sc2, &mut l2);
        assert_eq!(
            xml2.matches("<detached-legato/>").count(),
            2,
            "roundtrip <detached-legato/>:\n{xml2}"
        );
        assert_eq!(
            xml2.matches("<staccato/>").count(),
            1,
            "roundtrip <staccato/>:\n{xml2}"
        );
        assert_eq!(
            xml2.matches("<tenuto/>").count(),
            1,
            "roundtrip <tenuto/>:\n{xml2}"
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn metronome_tempo_missing_beat_unit_defaults_to_quarter_in_20_300_range() {
        assert_eq!(
            parse_metronome_tempo("=189"),
            Some(("quarter", 0, "189", 189.0, None))
        );
        assert_eq!(
            parse_metronome_tempo("= 20"),
            Some(("quarter", 0, "20", 20.0, None))
        );
        assert_eq!(
            parse_metronome_tempo("=300"),
            Some(("quarter", 0, "300", 300.0, None))
        );
        assert_eq!(
            parse_metronome_tempo("=120 Vivace"),
            Some(("quarter", 0, "120", 120.0, Some("Vivace")))
        );
        assert!(parse_metronome_tempo("=19").is_none());
        assert!(parse_metronome_tempo("=301").is_none());
        assert!(parse_metronome_tempo(".=120").is_none());

        let bek = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-3-4 \
            voice-1 quarter C 4 quarter D 4 quarter E 4 bar <tempo> @0 =189 </text_span>";
        let (dec, _) =
            crate::decode::decode_bekern_unmerged_lenient(bek).expect("decode tempo =189");
        let (sc, mut losses) = parse_score(&dec).expect("parse tempo =189");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            xml.contains(
                "<metronome><beat-unit>quarter</beat-unit><per-minute>189</per-minute></metronome>"
            ),
            "expected <metronome> for =189:\n{xml}"
        );
        assert!(
            xml.contains("<sound tempo=\"189\"/>"),
            "expected <sound tempo=\"189\"/>:\n{xml}"
        );
        assert!(
            !xml.contains("<words>=189</words>"),
            "must not fall back to <words>=189</words>:\n{xml}"
        );
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
    }

    #[test]
    fn cross_staff_ottava_stop_closes_sole_open_sibling_and_preserves_normal_and_multi_open() {
        // 1. Cross-staff stop in P2 (2-staff Piano): P2 m1 emits 8va on staff=1 and stop on staff=2.
        //    Must retarget stop to staff=1 so staff=1 closes in m1 and remains ottava=0 in m2..m3.
        let input_cross = ScoreInput {
            title: Some("Cross-Staff 8va Stop".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![
                PartInput {
                    name: "Violin".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![
                        NoteInput::note("A4", 0.0, 4.0),
                        NoteInput::note("B4", 4.0, 4.0),
                        NoteInput::note("C5", 8.0, 4.0),
                    ],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Piano RH".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![
                        NoteInput::note("C5", 0.0, 2.0),
                        NoteInput::note("D5", 2.0, 2.0),
                        NoteInput::note("E5", 4.0, 4.0),
                        NoteInput::note("F5", 8.0, 4.0),
                    ],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 0.0,
                            kind: "ottava".to_string(),
                            value: "8va".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(1),
                        group_symbol: Some("brace".to_string()),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Piano LH".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![
                        NoteInput::note("C3", 0.0, 2.0),
                        NoteInput::note("G3", 2.0, 2.0),
                        NoteInput::note("A3", 4.0, 4.0),
                        NoteInput::note("B3", 8.0, 4.0),
                    ],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 2.0,
                            kind: "ottava".to_string(),
                            value: "stop".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(1),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (sc_cross, mut l_cross) = parse_score(&input_cross).expect("parse cross-staff");
        let xml_cross = to_musicxml(&sc_cross, &mut l_cross);
        assert!(
            l_cross.is_lossless(),
            "retargeting must remain lossless: {l_cross:?}"
        );
        assert!(!has_errors(&validate_musicxml(&xml_cross)));
        let p2_start = xml_cross.find("<part id=\"P2\">").expect("P2 present");
        let p2_xml = &xml_cross[p2_start..];
        let p2_m2_start = p2_xml
            .find("<measure number=\"2\">")
            .expect("P2 m2 present");
        let p2_m1 = &p2_xml[..p2_m2_start];
        let p2_m2_m3 = &p2_xml[p2_m2_start..];
        assert!(
            p2_m1.contains(
                "<octave-shift type=\"down\" size=\"8\"/></direction-type><staff>1</staff>"
            ),
            "expected 8va start on staff 1 in P2 m1:\n{p2_m1}"
        );
        assert!(
            p2_m1.contains(
                "<octave-shift type=\"stop\" size=\"8\"/></direction-type><staff>1</staff>"
            ),
            "expected retargeted 8va stop on staff 1 in P2 m1:\n{p2_m1}"
        );
        let pos_c5 = p2_m1.find("<step>C</step><octave>5</octave>").unwrap();
        let pos_stop = p2_m1
            .find("<octave-shift type=\"stop\" size=\"8\"/></direction-type><staff>1</staff>")
            .unwrap();
        let pos_d5 = p2_m1.find("<step>D</step><octave>5</octave>").unwrap();
        assert!(
            pos_c5 < pos_stop && pos_stop < pos_d5,
            "stop must sit between C5 and D5:\n{p2_m1}"
        );
        assert!(
            !p2_m1.contains(
                "<octave-shift type=\"stop\" size=\"8\"/></direction-type><staff>2</staff>"
            ),
            "orphan stop must not remain on staff 2:\n{p2_m1}"
        );
        assert!(
            !p2_m2_m3.contains("<octave-shift"),
            "subsequent measures must have no lingering octave-shift (ottava=0):\n{p2_m2_m3}"
        );

        // Verify .mscx export also pairs and closes the Ottava spanner inside m1 (dm=0, not leaked to m3).
        let mut l_mscx = LossTable::default();
        let mscx_cross = to_mscx(&sc_cross, &mut l_mscx);
        assert_eq!(mscx_cross.matches("<Spanner type=\"Ottava\">").count(), 2);
        assert!(
            !mscx_cross.contains("<measures>2</measures>"),
            "Ottava must not leak to m3:\n{mscx_cross}"
        );

        // 2. Normal same-staff 8va-start / 8va-stop behaves unchanged.
        let input_same = ScoreInput {
            title: Some("Same-Staff 8va Stop".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![
                PartInput {
                    name: "Piano RH".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![
                        NoteInput::note("C5", 0.0, 4.0),
                        NoteInput::note("D5", 4.0, 4.0),
                    ],
                    measure_attrs: vec![
                        MeasureAttr {
                            measure: 1,
                            timed_events: vec![TimedEvent {
                                onset_beats: 0.0,
                                kind: "ottava".to_string(),
                                value: "8va".to_string(),
                            }],
                            ..Default::default()
                        },
                        MeasureAttr {
                            measure: 2,
                            timed_events: vec![TimedEvent {
                                onset_beats: 2.0,
                                kind: "ottava".to_string(),
                                value: "stop".to_string(),
                            }],
                            ..Default::default()
                        },
                    ],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Piano LH".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![
                        NoteInput::note("C3", 0.0, 4.0),
                        NoteInput::note("G2", 4.0, 4.0),
                    ],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (sc_same, mut l_same) = parse_score(&input_same).expect("parse same-staff");
        let xml_same = to_musicxml(&sc_same, &mut l_same);
        assert!(
            l_same.entries.is_empty(),
            "same-staff must emit no retarget info: {l_same:?}"
        );
        assert!(xml_same
            .contains("<octave-shift type=\"down\" size=\"8\"/></direction-type><staff>1</staff>"));
        assert!(xml_same.contains("<octave-shift type=\"stop\" size=\"8\"/></direction-type><offset>960</offset><staff>1</staff>"));

        // 3. Multi-open-staff case (3-staff <part> with staff=1 8va AND staff=2 8vb open when staff=3 stops):
        //    ambiguous -> must NOT retarget to either sibling!
        let input_multi = ScoreInput {
            title: Some("Multi-Open-Staff Ambiguous".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![
                PartInput {
                    name: "Organ 1".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 0.0,
                            kind: "ottava".to_string(),
                            value: "8va".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Organ 2".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![NoteInput::note("C4", 0.0, 4.0)],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 0.0,
                            kind: "ottava".to_string(),
                            value: "8vb".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Organ Ped".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![NoteInput::note("C2", 0.0, 4.0)],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 2.0,
                            kind: "ottava".to_string(),
                            value: "stop".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (sc_multi, mut l_multi) = parse_score(&input_multi).expect("parse multi-open");
        let xml_multi = to_musicxml(&sc_multi, &mut l_multi);
        assert!(
            l_multi.entries.is_empty(),
            "ambiguous multi-open must not retarget: {l_multi:?}"
        );
        assert!(
            xml_multi.contains("<octave-shift type=\"stop\" size=\"8\"/></direction-type><offset>960</offset><staff>3</staff>"),
            "stop must remain on staff 3 when 2 siblings are open:\n{xml_multi}"
        );

        // 4. End-to-end bekern-full decode -> MusicXML export with cross-staff ottava-stop.
        #[cfg(feature = "bekern")]
        {
            let bek = "<schema:full> <part> <staff-def> lines-5 clef-G-2 key+2 time-4-4 \
                <staff-def> lines-5 clef-F-4 key+2 time-4-4 \
                ottava-8va half C# 5 half D 5 <staff> half C# 3 ottava-stop half D 3 bar \
                whole E 5 <staff> whole E 3 bar";
            let (dec, _) =
                crate::decode::decode_bekern_unmerged_lenient(bek).expect("decode bekern");
            let (sc_bek, mut l_bek) = parse_score(&dec).expect("parse bekern");
            let xml_bek = to_musicxml(&sc_bek, &mut l_bek);
            let m2_pos = xml_bek.find("<measure number=\"2\">").expect("m2");
            assert!(
                xml_bek[..m2_pos].contains(
                    "<octave-shift type=\"stop\" size=\"8\"/></direction-type><staff>1</staff>"
                ),
                "expected bekern cross-staff ottava-stop retargeted to staff 1 in m1:\n{xml_bek}"
            );
            assert!(
                !xml_bek[m2_pos..].contains("<octave-shift"),
                "m2 must have no leaked octave-shift:\n{xml_bek}"
            );
        }
    }

    #[test]
    fn mscx_harmony_locations_stay_aligned_across_snapped_durations_and_dropped_overflow() {
        // 1. Snapped duration: Note 1 has irregular 1.25-beat duration (600 ticks at div=480),
        //    which to_mscx snaps to quarter (480 ticks). Note 2 starts at off_ticks=600,
        //    while MuseScore's actual voice cursor is 480. A harmony at 1.25 beats (600 ticks)
        //    must emit +1/16 before <Harmony> and -1/16 after <Harmony> so round-trip onset is 1.25.
        let snapped_input = ScoreInput {
            title: Some("Snapped Harmony Cursor".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![
                NoteInput::note("C4", 0.0, 1.25),
                NoteInput::note("D4", 1.25, 3.0),
            ],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![TimedEvent {
                    onset_beats: 1.25,
                    kind: "harmony".to_string(),
                    value: "Am7".to_string(),
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_snap, _) = parse_score(&snapped_input).expect("parse snapped");
        let mut l_snap = LossTable::default();
        let mscx_snap = to_mscx(&sc_snap, &mut l_snap);
        assert!(
            mscx_snap.contains("<location>\n            <fractions>1/16</fractions>\n            </location>\n          <Harmony>"),
            "expected +1/16 location before Am7 at 600 ticks when voice cursor is 480:\n{mscx_snap}"
        );
        assert!(
            mscx_snap.contains("</Harmony>\n          <location>\n            <fractions>-1/16</fractions>\n            </location>"),
            "expected -1/16 restore location after Am7:\n{mscx_snap}"
        );
        let re_snap = crate::mscx_import::import_mscx(&mscx_snap).expect("import snapped mscx");
        let am7_onset = re_snap.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|ma| ma.timed_events.iter())
            .find(|te| te.kind == "harmony" && te.value == "Am7")
            .expect("Am7 preserved")
            .onset_beats;
        assert!(
            (am7_onset - 1.25).abs() < 1e-3,
            "expected Am7 at onset 1.25 beats after round-trip, got {am7_onset}"
        );

        // 2. Overflowing trailing item: measure 1 is already full (4/4 = 1920 ticks) before
        //    the trailing note at 3.5 beats (1680 ticks), which to_mscx drops. A harmony at
        //    3.5 beats must NOT flush relative to the dropped item's off_ticks (df=0 at cursor 1920);
        //    instead it must defer to end-of-measure flush and emit -1/8 from 1920 to 1680.
        let overflow_input = ScoreInput {
            title: Some("Overflow Harmony Cursor".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![
                NoteInput::note("C4", 0.0, 1.0),
                NoteInput::note("D4", 1.0, 1.0),
                NoteInput::note("E4", 2.0, 2.0),
                NoteInput::note("F4", 3.5, 0.5),
            ],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![TimedEvent {
                    onset_beats: 3.5,
                    kind: "harmony".to_string(),
                    value: "G7".to_string(),
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_ov, _) = parse_score(&overflow_input).expect("parse overflow");
        let mut l_ov = LossTable::default();
        let mscx_ov = to_mscx(&sc_ov, &mut l_ov);
        assert!(
            mscx_ov.contains("<location>\n            <fractions>-1/8</fractions>\n            </location>\n          <Harmony>"),
            "expected -1/8 location before G7 in end-of-measure flush:\n{mscx_ov}"
        );
        assert!(
            mscx_ov.contains("</Harmony>\n          <location>\n            <fractions>1/8</fractions>\n            </location>"),
            "expected +1/8 restore location after G7:\n{mscx_ov}"
        );
        let re_ov = crate::mscx_import::import_mscx(&mscx_ov).expect("import overflow mscx");
        let g7_onset = re_ov.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|ma| ma.timed_events.iter())
            .find(|te| te.kind == "harmony" && te.value == "G7")
            .expect("G7 preserved")
            .onset_beats;
        assert!(
            (g7_onset - 3.5).abs() < 1e-3,
            "expected G7 at onset 3.5 beats after round-trip, got {g7_onset}"
        );
    }

    #[test]
    fn mscx_tuplet_harmony_location_tracks_actual_cursor_after_snapped_prefix() {
        // Note 0 has irregular 1.25-beat duration (600 ticks at div=480), snapped to
        // quarter (480 ticks). A (3,2) eighth triplet follows at 1.25 beats, so in
        // MuseScore's voice stream the triplet starts at 480 ticks and its 2nd note
        // starts at 480 + 160 = 640 ticks (not item.off_ticks = 760).
        // Harmony "Am" at 1.5 beats (720 ticks) must emit relative to 640 (+80 = +1/24),
        // so import_mscx round-trips "Am" at 1.5 beats (not 1.25 beats).
        let mut t1 = NoteInput::note("D4", 1.25, 1.0 / 3.0);
        t1.tuplet = Some((3, 2));
        let mut t2 = NoteInput::note("E4", 1.25 + 1.0 / 3.0, 1.0 / 3.0);
        t2.tuplet = Some((3, 2));
        let mut t3 = NoteInput::note("F4", 1.25 + 2.0 / 3.0, 1.0 / 3.0);
        t3.tuplet = Some((3, 2));
        let input = ScoreInput {
            title: Some("Snapped Prefix Tuplet Harmony".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            notes: vec![
                NoteInput::note("C4", 0.0, 1.25),
                t1,
                t2,
                t3,
                NoteInput::note("G4", 2.25, 1.75),
            ],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![TimedEvent {
                    onset_beats: 1.5,
                    kind: "harmony".to_string(),
                    value: "Am".to_string(),
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc, _) = parse_score(&input).expect("parse score");
        let mut loss = LossTable::default();
        let mscx = to_mscx(&sc, &mut loss);
        assert!(
            mscx.contains(
                "<fractions>1/24</fractions>\n            </location>\n          <Harmony>"
            ),
            "expected +1/24 location before Am inside triplet after snapped prefix:\n{mscx}"
        );
        let re = crate::mscx_import::import_mscx(&mscx).expect("import mscx");
        let am_onset = re.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|ma| ma.timed_events.iter())
            .find(|te| te.kind == "harmony" && te.value == "Am")
            .expect("Am preserved")
            .onset_beats;
        assert!(
            (am_onset - 1.5).abs() < 1e-3,
            "expected Am at onset 1.5 beats after round-trip, got {am_onset}"
        );
    }

    #[test]
    fn to_mscx_default_clean_and_opt_in_uncertainty_overlay() {
        let mut hidden_note = NoteInput::note("D5", 0.0, 1.0);
        hidden_note.voice = 2;
        hidden_note.full = Some(Box::new(FullNoteExt {
            notehead: Some("none".to_string()),
            ..Default::default()
        }));

        let input = ScoreInput {
            title: Some("Uncertainty Overlay Test".to_string()),
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    // Measure 0: voice 1 has F#4 + quarter rest + half rest; voice 2 has hidden note (leaves hidden spacer rests)
                    NoteInput::note("F#4", 0.0, 1.0),
                    NoteInput::rest(1.0, 1.0),
                    NoteInput::rest(2.0, 2.0),
                    hidden_note,
                    // Measure 1: empty-style whole measure rest in voice 1 + note in voice 2
                    NoteInput::note("G4", 4.0, 2.0).with_voice(2),
                    // Measure 2: unannotated clean measure
                    NoteInput::note("C5", 8.0, 4.0),
                ],
                measure_attrs: vec![MeasureAttr {
                    measure: 1,
                    dynamic: Some("mf".to_string()),
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (score, _) = parse_score(&input).expect("parse score");

        // 1. Default `to_mscx` MUST remain 100% unannotated.
        let mut clean_losses = LossTable::default();
        let clean_mscx = to_mscx(&score, &mut clean_losses);
        assert!(!clean_mscx.contains("<color "));
        assert!(!clean_mscx.contains("<StaffText>"));
        assert_eq!(clean_mscx.matches("<subtype>mf</subtype>").count(), 1);

        // Passing empty overlay is byte-identical to `to_mscx`.
        let mut empty_ov_losses = LossTable::default();
        let empty_ov_mscx = to_mscx_annotated(
            &score,
            &mut empty_ov_losses,
            Some(&UncertaintyOverlay::default()),
        );
        assert_eq!(clean_mscx, empty_ov_mscx);

        // 2. Opt-in overlay: amber on measure 0, red on measure 1.
        let overlay = UncertaintyOverlay {
            annotations: vec![
                MeasureUncertaintyAnnotation {
                    part_index: 0,
                    measure_list_index: 0,
                    level: "amber".to_string(),
                    label: None,
                    note_hints: vec!["F#4".to_string(), "G4".to_string()],
                },
                MeasureUncertaintyAnnotation {
                    part_index: 0,
                    measure_list_index: 1,
                    level: "red".to_string(),
                    label: Some("? Kahtlus".to_string()),
                    note_hints: vec![],
                },
            ],
        };
        let mut ann_losses = LossTable::default();
        let ann_mscx = to_mscx_annotated(&score, &mut ann_losses, Some(&overlay));
        assert!(ann_mscx.contains("<color r=\"217\" g=\"119\" b=\"6\" a=\"255\"/>"));
        assert!(ann_mscx.contains("<color r=\"234\" g=\"88\" b=\"12\" a=\"255\"/>"));
        // Dynamic must NOT be duplicated across voice 2!
        assert_eq!(ann_mscx.matches("<subtype>mf</subtype>").count(), 1);
        // StaffText emitted strictly once per annotated measure (voice 0 only).
        assert_eq!(ann_mscx.matches("<StaffText>").count(), 2);
        assert!(ann_mscx.contains("<text>? F#4 / G4</text>"));
        assert!(ann_mscx.contains("<text>? Kahtlus</text>"));

        // Verify <color> appears BEFORE <Accidental>/<pitch> on visible <Note>.
        let fsharp_note_pos = ann_mscx.find("<Note>\n              <color r=\"217\" g=\"119\" b=\"6\" a=\"255\"/>\n              <Accidental>").expect("color before Accidental");
        let pitch_pos = ann_mscx[fsharp_note_pos..]
            .find("<pitch>")
            .expect("pitch after color");
        assert!(pitch_pos > 0);

        // Verify NO <color> inside any hidden <visible>0</visible> <Rest> or hidden <Note>.
        for seg in ann_mscx.split("<Rest>").skip(1) {
            let body = seg.split("</Rest>").next().unwrap();
            if body.contains("<visible>0</visible>") {
                assert!(
                    !body.contains("<color "),
                    "hidden spacer rest must not have <color>: {body}"
                );
            }
        }
        for seg in ann_mscx.split("<Note>").skip(1) {
            let body = seg.split("</Note>").next().unwrap();
            if body.contains("<visible>0</visible>") {
                assert!(
                    !body.contains("<color "),
                    "hidden note must not have <color>: {body}"
                );
            }
        }

        // Verify every <StaffText> is a direct child of <voice> and appears only on vi == 0.
        let mut stack: Vec<String> = Vec::new();
        let mut cur_measure_voice_idx: usize = 0;
        let mut i = 0usize;
        let bytes = ann_mscx.as_bytes();
        while i < bytes.len() {
            let Some(rel) = ann_mscx[i..].find('<') else {
                break;
            };
            i += rel;
            let Some(gt_rel) = ann_mscx[i..].find('>') else {
                break;
            };
            let inner = ann_mscx[i + 1..i + gt_rel].trim();
            i += gt_rel + 1;
            if inner.starts_with('?') || inner.starts_with('!') {
                continue;
            }
            if let Some(rest) = inner.strip_prefix('/') {
                let name = rest.split_whitespace().next().unwrap_or("");
                stack.pop();
                if name == "voice" {
                    cur_measure_voice_idx += 1;
                }
            } else {
                let self_closing = inner.ends_with('/');
                let name = inner
                    .trim_end_matches('/')
                    .split(|c: char| c.is_whitespace())
                    .next()
                    .unwrap_or("");
                if name == "Measure" {
                    cur_measure_voice_idx = 0;
                }
                if name == "StaffText" {
                    assert_eq!(
                        stack.last().map(String::as_str),
                        Some("voice"),
                        "<StaffText> must be child of <voice>, stack={stack:?}"
                    );
                    assert_eq!(
                        cur_measure_voice_idx, 0,
                        "<StaffText> must only appear in voice 0"
                    );
                }
                if !self_closing {
                    stack.push(name.to_string());
                }
            }
        }

        // Verify valid annotated .mscz passes validator with 0 errors.
        let mscz_bytes = pack_mscz(&score, &ann_mscx).expect("pack annotated mscz");
        let issues = validate_mscz(&mscz_bytes);
        assert!(
            !has_errors(&issues),
            "annotated mscz should have 0 errors: {issues:?}"
        );

        // Verify malformed <color> attributes fail check_mscx_structure.
        let bad_range = ann_mscx.replace("r=\"217\"", "r=\"999\"");
        assert!(
            check_mscx_structure(&bad_range).is_err(),
            "out-of-range r must fail"
        );
        let bad_missing = ann_mscx.replace(" a=\"255\"", "");
        assert!(
            check_mscx_structure(&bad_missing).is_err(),
            "missing a must fail"
        );
        let bad_neg = ann_mscx.replace("g=\"119\"", "g=\"-1\"");
        assert!(
            check_mscx_structure(&bad_neg).is_err(),
            "negative g must fail"
        );
    }

    #[test]
    fn validate_musicxml_accepts_numeric_char_refs_and_rejects_malformed_entities() {
        let mk_xml = |title: &str| {
            format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
<score-partwise version=\"3.1\">\n\
  <work><work-title>{title}</work-title></work>\n\
  <part-list><score-part id=\"P1\"><part-name>P1</part-name></score-part></part-list>\n\
  <part id=\"P1\"><measure number=\"1\">\n\
    <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>\n\
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>\n\
  </measure></part>\n\
</score-partwise>"
            )
        };
        for ok_title in ["A &#65; B", "Clef &#119070;", "Hex &#x1D11E; &#X0aF9;"] {
            let issues = validate_musicxml(&mk_xml(ok_title));
            assert!(
                !has_errors(&issues),
                "numeric char ref {ok_title:?} rejected: {issues:?}"
            );
        }
        for bad_title in ["&#;", "&#x;", "&#12a;", "&#12", "&bogus;"] {
            let issues = validate_musicxml(&mk_xml(bad_title));
            assert!(
                issues.iter().any(|i| i.code == "xml-escape"),
                "malformed entity {bad_title:?} was not rejected: {issues:?}"
            );
        }
    }

    #[test]
    fn to_empty_with_meta_preserves_all_score_metadata() {
        let meta = ScoreInput {
            title: Some("Empty Title".to_string()),
            subtitle: Some("Sub".to_string()),
            composer: Some("Comp".to_string()),
            lyricist: Some("Lyr".to_string()),
            arranger: Some("Arr".to_string()),
            copyright: Some("© 2026".to_string()),
            page_number: Some("7".to_string()),
            ..Default::default()
        };
        let xml = to_empty_musicxml_with_meta("Empty Title", &meta);
        let issues = validate_musicxml(&xml);
        let xml_errors: Vec<&str> = issues
            .iter()
            .filter(|i| i.severity == "error")
            .map(|i| i.code.as_str())
            .collect();
        assert_eq!(xml_errors, vec!["xml-nomeasures"]);
        for needle in [
            "<work-title>Empty Title</work-title>",
            "<movement-title>Empty Title</movement-title>",
            "<creator type=\"composer\">Comp</creator>",
            "<creator type=\"lyricist\">Lyr</creator>",
            "<creator type=\"arranger\">Arr</creator>",
            "<rights>© 2026</rights>",
            "<credit-type>subtitle</credit-type>",
            "<credit-type>page number</credit-type>",
        ] {
            assert!(xml.contains(needle), "missing {needle} in:\n{xml}");
        }

        let mscx = to_empty_mscx_with_meta("Empty Title", &meta);
        for needle in [
            "<metaTag name=\"workTitle\">Empty Title</metaTag>",
            "<metaTag name=\"subtitle\">Sub</metaTag>",
            "<metaTag name=\"composer\">Comp</metaTag>",
            "<metaTag name=\"lyricist\">Lyr</metaTag>",
            "<metaTag name=\"arranger\">Arr</metaTag>",
            "<metaTag name=\"copyright\">© 2026</metaTag>",
            "<metaTag name=\"pageNumber\">7</metaTag>",
            "<pageNumberOffset>6</pageNumberOffset>",
            "<showFooter>1</showFooter>",
        ] {
            assert!(mscx.contains(needle), "missing {needle} in:\n{mscx}");
        }
    }

    #[test]
    fn wave2_plan_mscx_tuplets_4_3_6_4_8_6_does_not_break_early() {
        // 4:3 quadruplet of four 8th notes (written 1/8 each -> base=eighth, normal=3 -> 3/8)
        let mk_tuplet_score = |actual: u32, normal: u32, count: usize, dur: f64| -> String {
            let mut notes = Vec::new();
            let scaled = dur * (normal as f64) / (actual as f64);
            for i in 0..count {
                notes.push(NoteInput {
                    pitch: Some("C4".to_string()),
                    onset: i as f64 * scaled,
                    dur: scaled,
                    voice: 1,
                    tuplet: Some((actual, normal)),
                    ..Default::default()
                });
            }
            let si = ScoreInput {
                divisions: 480,
                time: Some(TimeSig {
                    beats: 3,
                    beat_type: 4,
                }),
                parts: vec![PartInput {
                    name: "P".to_string(),
                    notes,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let (sc, mut losses) = parse_score(&si).expect("parse tuplet score");
            to_mscx(&sc, &mut losses)
        };

        // 4:3 of four 8th notes: single <Tuplet> with actualNotes=4, normalNotes=3, baseNote=eighth
        let mscx_4_3 = mk_tuplet_score(4, 3, 4, 0.5);
        assert_eq!(
            mscx_4_3.matches("<Tuplet>").count(),
            1,
            "4:3 must not split into two 2-note tuplets:\n{mscx_4_3}"
        );
        assert!(mscx_4_3.contains("<actualNotes>4</actualNotes>"));
        assert!(mscx_4_3.contains("<normalNotes>3</normalNotes>"));
        assert!(mscx_4_3.contains("<baseNote>eighth</baseNote>"));

        // 6:4 of six 8th notes: single <Tuplet> with baseNote=eighth
        let mscx_6_4 = mk_tuplet_score(6, 4, 6, 0.5);
        assert_eq!(
            mscx_6_4.matches("<Tuplet>").count(),
            1,
            "6:4 must not split:\n{mscx_6_4}"
        );
        assert!(mscx_6_4.contains("<baseNote>eighth</baseNote>"));

        // 8:6 of eight 16th notes: single <Tuplet> with baseNote=16th
        let mscx_8_6 = mk_tuplet_score(8, 6, 8, 0.25);
        assert_eq!(
            mscx_8_6.matches("<Tuplet>").count(),
            1,
            "8:6 must not split:\n{mscx_8_6}"
        );
        assert!(mscx_8_6.contains("<baseNote>16th</baseNote>"));
    }

    #[test]
    fn wave2_musicxml_midbar_key_propagation_voice_acc_isolation_and_part_attrs() {
        // 1. Mid-bar key change propagates to subsequent measure AND voice 2 starts from measure-start key / isolated acc state
        let si_voice_key = ScoreInput {
            divisions: 4,
            key_fifths: 0,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Lead".to_string(),
                notes: vec![
                    // Measure 1, voice 1: F#4 at beat 0 (before key change), then mid-bar key=+1 at beat 2, then F#4 at beat 2
                    NoteInput {
                        pitch: Some("F#4".to_string()),
                        onset: 0.0,
                        dur: 2.0,
                        voice: 1,
                        ..Default::default()
                    },
                    NoteInput {
                        pitch: Some("F#4".to_string()),
                        onset: 2.0,
                        dur: 2.0,
                        voice: 1,
                        ..Default::default()
                    },
                    // Measure 1, voice 2: F#4 at beat 0 must still emit <accidental>sharp</accidental> because at beat 0 key is 0 sharps!
                    NoteInput {
                        pitch: Some("F#4".to_string()),
                        onset: 0.0,
                        dur: 4.0,
                        voice: 2,
                        ..Default::default()
                    },
                    // Measure 2, voice 1: F#4 must NOT emit <accidental> because key=+1 carried over from bar 1!
                    NoteInput {
                        pitch: Some("F#4".to_string()),
                        onset: 4.0,
                        dur: 4.0,
                        voice: 1,
                        ..Default::default()
                    },
                ],
                measure_attrs: vec![MeasureAttr {
                    measure: 1,
                    timed_events: vec![TimedEvent {
                        onset_beats: 2.0,
                        kind: "key".to_string(),
                        value: "1".to_string(),
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc1, mut l1) = parse_score(&si_voice_key).expect("parse voice/key score");
        let xml1 = to_musicxml(&sc1, &mut l1);
        let m1_slice = xml1.split("<measure number=\"2\">").next().unwrap();
        assert_eq!(
            m1_slice.matches("<accidental>sharp</accidental>").count(),
            2,
            "voice 1 beat 0 and voice 2 beat 0 must both emit sharp before mid-bar key=+1:\n{m1_slice}"
        );
        let m2_slice = xml1.split("<measure number=\"2\">").nth(1).unwrap();
        assert!(
            !m2_slice.contains("<accidental>"),
            "measure 2 must inherit key=+1 from measure 1 mid-bar key change:\n{m2_slice}"
        );

        // 2. len == 2 resolves barline_left/barline_right/volta/next_has_volta from p1_attrs/p2_attrs
        let si_len2 = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![
                PartInput {
                    name: "Piano".to_string(),
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        group_symbol: Some("brace".to_string()),
                        ..Default::default()
                    })),
                    notes: vec![
                        NoteInput {
                            pitch: Some("C5".to_string()),
                            onset: 0.0,
                            dur: 4.0,
                            voice: 1,
                            ..Default::default()
                        },
                        NoteInput {
                            pitch: Some("D5".to_string()),
                            onset: 4.0,
                            dur: 4.0,
                            voice: 1,
                            ..Default::default()
                        },
                    ],
                    measure_attrs: vec![
                        MeasureAttr {
                            measure: 1,
                            barline_left: Some("repeat-left".to_string()),
                            volta: Some("1".to_string()),
                            barline_right: Some("repeat-right".to_string()),
                            ..Default::default()
                        },
                        MeasureAttr {
                            measure: 2,
                            volta: Some("2".to_string()),
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
                PartInput {
                    name: "Piano".to_string(),
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    notes: vec![
                        NoteInput {
                            pitch: Some("C3".to_string()),
                            onset: 0.0,
                            dur: 4.0,
                            voice: 1,
                            ..Default::default()
                        },
                        NoteInput {
                            pitch: Some("G2".to_string()),
                            onset: 4.0,
                            dur: 4.0,
                            voice: 1,
                            ..Default::default()
                        },
                    ],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (sc2, mut l2) = parse_score(&si_len2).expect("parse len==2 score");
        let xml2 = to_musicxml(&sc2, &mut l2);
        assert!(xml2.contains("<repeat direction=\"forward\"/>"));
        assert!(xml2.contains("<ending number=\"1\" type=\"start\"/>"));
        assert!(xml2.contains("<ending number=\"1\" type=\"stop\"/>"));
        assert!(xml2.contains("<ending number=\"2\" type=\"start\"/>"));

        // 3. len >= 3 m == 0 reads key_fifths from measure_attrs before emitting <key>
        let mk_group_part = |pitch: &str, m1_key: Option<i32>| PartInput {
            name: "Organ".to_string(),
            full: Some(Box::new(FullPartExt {
                part_index: Some(0),
                group_symbol: Some("brace".to_string()),
                ..Default::default()
            })),
            notes: vec![NoteInput {
                pitch: Some(pitch.to_string()),
                onset: 0.0,
                dur: 4.0,
                voice: 1,
                ..Default::default()
            }],
            measure_attrs: m1_key
                .map(|k| {
                    vec![MeasureAttr {
                        measure: 1,
                        key_fifths: Some(k),
                        ..Default::default()
                    }]
                })
                .unwrap_or_default(),
            ..Default::default()
        };
        let si_len3 = ScoreInput {
            divisions: 4,
            parts: vec![
                mk_group_part("C5", Some(-3)),
                mk_group_part("C4", None),
                mk_group_part("C3", None),
            ],
            ..Default::default()
        };
        let (sc3, mut l3) = parse_score(&si_len3).expect("parse len==3 score");
        let xml3 = to_musicxml(&sc3, &mut l3);
        assert!(
            xml3.contains("<key><fifths>-3</fifths></key>"),
            "len >= 3 m==0 must read m1 key_fifths:\n{xml3}"
        );
    }

    #[test]
    fn perc5line_drumset_emits_usedrumset_gm_table_and_musicxml_score_instruments() {
        let gm_pitches: [u8; 11] = [36, 37, 38, 42, 44, 45, 46, 47, 48, 49, 51];
        for staff_lines in [None, Some(5)] {
            let input = ScoreInput {
                divisions: 480,
                time: Some(TimeSig {
                    beats: 4,
                    beat_type: 4,
                }),
                parts: vec![
                    PartInput {
                        name: "Drums".to_string(),
                        clef_sign: Some('p'),
                        clef_line: Some(2),
                        notes: vec![
                            NoteInput {
                                pitch: Some("F4".to_string()),
                                onset: 0.0,
                                dur: 1.0,
                                voice: 1,
                                ..Default::default()
                            },
                            NoteInput {
                                pitch: Some("C5".to_string()),
                                onset: 1.0,
                                dur: 1.0,
                                voice: 1,
                                ..Default::default()
                            },
                            NoteInput::rest(2.0, 2.0),
                        ],
                        full: staff_lines.map(|sl| {
                            Box::new(FullPartExt {
                                staff_lines: Some(sl),
                                ..Default::default()
                            })
                        }),
                        ..Default::default()
                    },
                    PartInput {
                        name: "Snare 1-line".to_string(),
                        clef_sign: Some('p'),
                        clef_line: Some(2),
                        notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                        full: Some(Box::new(FullPartExt {
                            staff_lines: Some(1),
                            ..Default::default()
                        })),
                        ..Default::default()
                    },
                    PartInput {
                        name: "Toms 3-line".to_string(),
                        clef_sign: Some('X'),
                        clef_line: Some(2),
                        notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                        full: Some(Box::new(FullPartExt {
                            staff_lines: Some(3),
                            ..Default::default()
                        })),
                        ..Default::default()
                    },
                    PartInput {
                        name: "Flute".to_string(),
                        clef_sign: Some('G'),
                        clef_line: Some(2),
                        notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            };
            let (score, mut losses) = parse_score(&input).expect("parse drumset score");
            let mscx = to_mscx(&score, &mut losses);
            assert_eq!(
                mscx.matches("<useDrumset>1</useDrumset>").count(),
                1,
                "only perc5Line part should emit <useDrumset>1</useDrumset> (staff_lines={staff_lines:?}):\n{mscx}"
            );
            for pitch in gm_pitches {
                let tag = format!("<Drum pitch=\"{pitch}\">");
                assert!(
                    mscx.contains(&tag),
                    "missing GM {tag} in .mscx (staff_lines={staff_lines:?}):\n{mscx}"
                );
            }
            let bytes = pack_mscz(&score, &mscx).expect("pack_mscz");
            let mscz_issues = validate_mscz(&bytes);
            assert!(
                !has_errors(&mscz_issues),
                "validate_mscz errors: {mscz_issues:?}"
            );

            let xml = to_musicxml(&score, &mut losses);
            let xml_issues = validate_musicxml(&xml);
            assert!(
                !has_errors(&xml_issues),
                "validate_musicxml errors: {xml_issues:?}"
            );
            let p1_start = xml.find("<score-part id=\"P1\">").expect("P1 score-part");
            let p1_end = xml[p1_start..]
                .find("</score-part>")
                .expect("P1 score-part end")
                + p1_start;
            let p1_block = &xml[p1_start..p1_end];
            for pitch in gm_pitches {
                assert!(
                    p1_block.contains(&format!("<score-instrument id=\"P1-I{pitch}\">")),
                    "missing <score-instrument id=\"P1-I{pitch}\"> in P1:\n{p1_block}"
                );
                assert!(
                    p1_block.contains(&format!("<midi-unpitched>{}</midi-unpitched>", pitch + 1)),
                    "missing <midi-unpitched>{}</midi-unpitched> in P1:\n{p1_block}",
                    pitch + 1
                );
            }
            let last_score_inst = p1_block
                .rfind("</score-instrument>")
                .expect("last </score-instrument>");
            let first_midi_inst = p1_block
                .find("<midi-instrument ")
                .expect("first <midi-instrument>");
            assert!(
                last_score_inst < first_midi_inst,
                "MusicXML 3.1 requires all <score-instrument> before <midi-instrument>:\n{p1_block}"
            );
            let rest_list = &xml[p1_end..xml.find("</part-list>").expect("part-list end")];
            assert!(
                !rest_list.contains("<midi-unpitched>"),
                "perc1Line, perc3Line, and pitched parts must not emit <midi-unpitched>:\n{rest_list}"
            );
        }
    }

    #[test]
    fn mscx_style_emits_hide_empty_staves_when_any_measure_has_staff_hidden() {
        let plain_in = ScoreInput {
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Flute".to_string(),
                notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (plain_sc, mut plain_losses) = parse_score(&plain_in).expect("parse plain");
        let plain_mscx = to_mscx(&plain_sc, &mut plain_losses);
        assert!(
            !plain_mscx.contains("<hideEmptyStaves>"),
            "non-Frenched score must not emit <hideEmptyStaves>:\n{plain_mscx}"
        );
        assert!(!plain_mscx.contains("<Style>"));

        let frenched_in = ScoreInput {
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![
                PartInput {
                    name: "Trumpet".to_string(),
                    notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                    ..Default::default()
                },
                PartInput {
                    name: "Trombone".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![NoteInput::rest(0.0, 4.0)],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        full: Some(Box::new(FullMeasureExt {
                            staff_hidden: true,
                            ..Default::default()
                        })),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (frenched_sc, mut frenched_losses) = parse_score(&frenched_in).expect("parse frenched");
        let frenched_mscx = to_mscx(&frenched_sc, &mut frenched_losses);
        assert!(
            frenched_mscx.contains("<Style>\n      <hideEmptyStaves>1</hideEmptyStaves>\n"),
            "Frenched score must emit <hideEmptyStaves>1</hideEmptyStaves> in <Style>:\n{frenched_mscx}"
        );
        let bytes = pack_mscz(&frenched_sc, &frenched_mscx).expect("pack frenched mscz");
        assert!(!has_errors(&validate_mscz(&bytes)));
        let contents = read_mscz(&bytes).expect("read frenched mscz");
        assert!(
            contents
                .style_mss
                .as_deref()
                .is_some_and(|s| s.contains("<hideEmptyStaves>1</hideEmptyStaves>")),
            "score_style.mss should also emit <hideEmptyStaves>1</hideEmptyStaves>:\n{:?}",
            contents.style_mss
        );
    }

    #[test]
    fn learned_first_v47_gates_percussion_harmony_and_cross_staff_ottava() {
        // 1. Percussion harmony suppression in MusicXML and MSCX is gated on !learned_first_v47.
        let make_perc_input = |learned_first_v47: bool| ScoreInput {
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            learned_first_v47,
            parts: vec![PartInput {
                name: "Snare".to_string(),
                clef_sign: Some('P'),
                clef_line: Some(2),
                notes: vec![NoteInput::rest(0.0, 4.0)],
                measure_attrs: vec![MeasureAttr {
                    measure: 1,
                    timed_events: vec![TimedEvent {
                        onset_beats: 0.0,
                        kind: "harm".to_string(),
                        value: "C".to_string(),
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };

        let (sc_leg, mut losses_leg) = parse_score(&make_perc_input(false)).unwrap();
        let xml_leg = to_musicxml(&sc_leg, &mut losses_leg);
        let mscx_leg = to_mscx(&sc_leg, &mut losses_leg);
        assert!(!xml_leg.contains("<harmony>"));
        assert!(!mscx_leg.contains("<Harmony>"));

        let (sc_v47, mut losses_v47) = parse_score(&make_perc_input(true)).unwrap();
        let xml_v47 = to_musicxml(&sc_v47, &mut losses_v47);
        let mscx_v47 = to_mscx(&sc_v47, &mut losses_v47);
        assert!(xml_v47.contains("<harmony>"));
        assert!(mscx_v47.contains("<Harmony>"));

        // 2. Cross-staff ottava stop retargeting is gated on !learned_first_v47.
        let make_ottava_input = |learned_first_v47: bool| ScoreInput {
            divisions: 480,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            learned_first_v47,
            parts: vec![
                PartInput {
                    name: "Piano".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 0.0,
                            kind: "ottava".to_string(),
                            value: "8va".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        group_symbol: Some("brace".to_string()),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Piano".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![NoteInput::note("C3", 0.0, 4.0)],
                    measure_attrs: vec![MeasureAttr {
                        measure: 1,
                        timed_events: vec![TimedEvent {
                            onset_beats: 2.0,
                            kind: "ottava".to_string(),
                            value: "stop".to_string(),
                        }],
                        ..Default::default()
                    }],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };

        let (ott_leg, mut ott_losses_leg) = parse_score(&make_ottava_input(false)).unwrap();
        let ott_xml_leg = to_musicxml(&ott_leg, &mut ott_losses_leg);
        let _ott_mscx_leg = to_mscx(&ott_leg, &mut ott_losses_leg);
        assert!(ott_xml_leg.contains("<octave-shift type=\"stop\""));
        assert!(ott_losses_leg
            .entries
            .iter()
            .any(|e| e.kind == "cross-staff-ottava-stop-retargeted"));

        let (ott_v47, mut ott_losses_v47) = parse_score(&make_ottava_input(true)).unwrap();
        let ott_xml_v47 = to_musicxml(&ott_v47, &mut ott_losses_v47);
        let _ott_mscx_v47 = to_mscx(&ott_v47, &mut ott_losses_v47);
        assert!(
            ott_losses_v47
                .entries
                .iter()
                .all(|e| e.kind != "cross-staff-ottava-stop-retargeted"),
            "learned_first_v47=true must NOT retarget cross-staff ottava stops"
        );
        // Orphan stop remains on staff 2 rather than retargeted onto staff 1.
        assert!(ott_xml_v47.contains("<octave-shift type=\"stop\""));
    }

    #[test]
    fn same_number_volta_continuation_and_distinct_voltas() {
        let mk_parts = |n_staves: usize, n_measures: usize, attrs: Vec<MeasureAttr>| -> Vec<PartInput> {
            (0..n_staves)
                .map(|si| {
                    let pitch = match si {
                        0 => "C5",
                        1 => "C4",
                        _ => "C3",
                    };
                    let notes = (0..n_measures)
                        .map(|m| NoteInput {
                            pitch: Some(pitch.to_string()),
                            onset: (m * 4) as f64,
                            dur: 4.0,
                            voice: 1,
                            ..Default::default()
                        })
                        .collect();
                    let full = if n_staves > 1 {
                        Some(Box::new(FullPartExt {
                            part_index: Some(0),
                            group_symbol: (si == 0).then(|| "brace".to_string()),
                            ..Default::default()
                        }))
                    } else {
                        None
                    };
                    PartInput {
                        name: if n_staves == 1 {
                            "Flute".to_string()
                        } else if n_staves == 2 {
                            "Piano".to_string()
                        } else {
                            "Organ".to_string()
                        },
                        notes,
                        measure_attrs: if si == 0 { attrs.clone() } else { Vec::new() },
                        full,
                        ..Default::default()
                    }
                })
                .collect()
        };

        // 1. Autumn Leaves-style Bars 6-8 Volta 1 (redundant volta-1 on Bar 8 + repeat-right),
        // followed by Bar 9 Volta 2. Test across 1-staff, 2-staff, and 3-staff MusicXML branches
        // and MSCX output.
        let autumn_attrs = vec![
            MeasureAttr {
                measure: 6,
                volta: Some("1".to_string()),
                ..Default::default()
            },
            MeasureAttr {
                measure: 8,
                volta: Some("1".to_string()),
                barline_right: Some("repeat-right".to_string()),
                ..Default::default()
            },
            MeasureAttr {
                measure: 9,
                volta: Some("2".to_string()),
                barline_right: Some("light-heavy".to_string()),
                ..Default::default()
            },
        ];

        for n_staves in [1usize, 2, 3] {
            let si = ScoreInput {
                divisions: 4,
                time: Some(TimeSig {
                    beats: 4,
                    beat_type: 4,
                }),
                parts: mk_parts(n_staves, 9, autumn_attrs.clone()),
                ..Default::default()
            };
            let (sc, mut losses) = parse_score(&si).expect("parse autumn volta score");
            let xml = to_musicxml(&sc, &mut losses);
            assert_eq!(
                xml.matches("<ending number=\"1\" type=\"start\"/>").count(),
                1,
                "n_staves={n_staves}: expected single Volta 1 start:\n{xml}"
            );
            assert_eq!(
                xml.matches("<ending number=\"1\" type=\"stop\"/>").count(),
                1,
                "n_staves={n_staves}: expected single Volta 1 stop:\n{xml}"
            );
            assert_eq!(
                xml.matches("<ending number=\"1\" type=\"discontinue\"/>")
                    .count(),
                0,
                "n_staves={n_staves}: redundant volta-1 must not discontinue Volta 1:\n{xml}"
            );
            assert_eq!(
                xml.matches("<ending number=\"2\" type=\"start\"/>").count(),
                1,
                "n_staves={n_staves}: expected Volta 2 start:\n{xml}"
            );

            if n_staves == 1 {
                let mscx = to_mscx(&sc, &mut losses);
                assert_eq!(
                    mscx.matches("<beginText>1.</beginText>").count(),
                    1,
                    "mscx: expected single Volta 1 spanner:\n{mscx}"
                );
                assert_eq!(
                    mscx.matches("<beginText>2.</beginText>").count(),
                    1,
                    "mscx: expected single Volta 2 spanner:\n{mscx}"
                );
                let v1_block = mscx
                    .split("<Spanner type=\"Volta\">")
                    .find(|blk| blk.contains("<beginText>1.</beginText>"))
                    .expect("mscx Volta 1 block");
                assert!(
                    v1_block.contains("<endHookType>1</endHookType>"),
                    "mscx Volta 1 must have endHookType=1:\n{v1_block}"
                );
                assert!(
                    v1_block.contains("<measures>3</measures>"),
                    "mscx Volta 1 must span 3 measures:\n{v1_block}"
                );
            }
        }

        // 2. Distinct consecutive voltas (volta-1 -> volta-2 without intervening repeat)
        // must still close Volta 1 and open Volta 2.
        let distinct_attrs = vec![
            MeasureAttr {
                measure: 1,
                volta: Some("1".to_string()),
                ..Default::default()
            },
            MeasureAttr {
                measure: 2,
                volta: Some("2".to_string()),
                ..Default::default()
            },
        ];
        for n_staves in [1usize, 2, 3] {
            let si = ScoreInput {
                divisions: 4,
                time: Some(TimeSig {
                    beats: 4,
                    beat_type: 4,
                }),
                parts: mk_parts(n_staves, 2, distinct_attrs.clone()),
                ..Default::default()
            };
            let (sc, mut losses) = parse_score(&si).expect("parse distinct volta score");
            let xml = to_musicxml(&sc, &mut losses);
            assert_eq!(xml.matches("<ending number=\"1\" type=\"start\"/>").count(), 1);
            assert_eq!(
                xml.matches("<ending number=\"1\" type=\"discontinue\"/>")
                    .count(),
                1
            );
            assert_eq!(xml.matches("<ending number=\"2\" type=\"start\"/>").count(), 1);
            if n_staves == 1 {
                let mscx = to_mscx(&sc, &mut losses);
                assert_eq!(mscx.matches("<beginText>1.</beginText>").count(), 1);
                assert_eq!(mscx.matches("<beginText>2.</beginText>").count(), 1);
                let v1_block = mscx
                    .split("<Spanner type=\"Volta\">")
                    .find(|blk| blk.contains("<beginText>1.</beginText>"))
                    .expect("mscx Volta 1 block");
                assert!(v1_block.contains("<endHookType>0</endHookType>"));
                assert!(v1_block.contains("<measures>1</measures>"));
            }
        }

        // 3. Volta 1 closed by repeat-right followed by another Volta 1 in a later section
        // must still open and close two distinct Volta 1 brackets.
        let repeated_section_attrs = vec![
            MeasureAttr {
                measure: 1,
                volta: Some("1".to_string()),
                barline_right: Some("repeat-right".to_string()),
                ..Default::default()
            },
            MeasureAttr {
                measure: 2,
                volta: Some("1".to_string()),
                barline_right: Some("repeat-right".to_string()),
                ..Default::default()
            },
        ];
        for n_staves in [1usize, 2, 3] {
            let si = ScoreInput {
                divisions: 4,
                time: Some(TimeSig {
                    beats: 4,
                    beat_type: 4,
                }),
                parts: mk_parts(n_staves, 3, repeated_section_attrs.clone()),
                ..Default::default()
            };
            let (sc, mut losses) = parse_score(&si).expect("parse repeated section volta score");
            let xml = to_musicxml(&sc, &mut losses);
            assert_eq!(xml.matches("<ending number=\"1\" type=\"start\"/>").count(), 2);
            assert_eq!(xml.matches("<ending number=\"1\" type=\"stop\"/>").count(), 2);
            if n_staves == 1 {
                let mscx = to_mscx(&sc, &mut losses);
                assert_eq!(mscx.matches("<beginText>1.</beginText>").count(), 2);
            }
        }
    }

    #[test]
    fn standard_single_bar_meter_dyadic_predicate() {
        for (beats, beat_type) in [(3, 2), (4, 2), (6, 16), (9, 16), (4, 4), (12, 8)] {
            assert!(
                is_standard_single_bar_meter(beats, beat_type),
                "{beats}/{beat_type} should pass"
            );
        }
        for (beats, beat_type) in [(1, 4), (1, 8), (1, 16), (20, 4), (17, 16), (4, 32)] {
            assert!(
                !is_standard_single_bar_meter(beats, beat_type),
                "{beats}/{beat_type} should be rejected"
            );
        }
    }

    #[test]
    fn eof_unnumbered_slur_coexists_with_numbered_slur_in_musicxml_and_mscx() {
        let count_mscx_slurs = |mscx: &str| {
            let blocks: Vec<&str> = mscx.split("<Spanner type=\"Slur\">").skip(1).collect();
            let starts = blocks.iter().filter(|b| b.contains("<next>")).count();
            let stops = blocks.iter().filter(|b| b.contains("<prev>")).count();
            (starts, stops)
        };

        // 1. Unnumbered slur closes onto a note that carries numbered slur-2-open.
        let mk_note = |pitch: &str, onset: f64, slur_start: bool, slur_stop: bool, full: Option<FullNoteExt>| {
            NoteInput {
                pitch: Some(pitch.to_string()),
                onset,
                dur: 1.0,
                slur_start,
                slur_stop,
                full: full.map(Box::new),
                ..Default::default()
            }
        };
        let si_num2 = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    mk_note("C4", 0.0, true, false, None),
                    mk_note(
                        "D4",
                        1.0,
                        true,
                        true,
                        Some(FullNoteExt {
                            slur_starts: vec![2],
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "E4",
                        2.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![2],
                            ..Default::default()
                        }),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_num2, mut losses) = parse_score(&si_num2).expect("parse slur-2 coexistence");
        let xml_num2 = to_musicxml(&sc_num2, &mut losses);
        assert_eq!(xml_num2.matches("<slur type=\"start\" number=\"1\"/>").count(), 1, "{xml_num2}");
        assert_eq!(xml_num2.matches("<slur type=\"stop\" number=\"1\"/>").count(), 1, "{xml_num2}");
        assert_eq!(xml_num2.matches("<slur type=\"start\" number=\"2\"/>").count(), 1, "{xml_num2}");
        assert_eq!(xml_num2.matches("<slur type=\"stop\" number=\"2\"/>").count(), 1, "{xml_num2}");
        assert!(validate_musicxml(&xml_num2).is_empty(), "{xml_num2}");
        let mscx_num2 = to_mscx(&sc_num2, &mut losses);
        assert_eq!(count_mscx_slurs(&mscx_num2), (2, 2), "{mscx_num2}");

        // 2. Unnumbered slur closes onto a note that carries numbered slur-1-open:
        //    MusicXML picks unused number="2" instead of dropping the stop.
        let si_num1 = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    mk_note("C4", 0.0, true, false, None),
                    mk_note(
                        "D4",
                        1.0,
                        true,
                        true,
                        Some(FullNoteExt {
                            slur_starts: vec![1],
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "E4",
                        2.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![1],
                            ..Default::default()
                        }),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_num1, mut losses1) = parse_score(&si_num1).expect("parse slur-1 coexistence");
        let xml_num1 = to_musicxml(&sc_num1, &mut losses1);
        assert_eq!(xml_num1.matches("<slur type=\"start\"").count(), 2, "{xml_num1}");
        assert_eq!(xml_num1.matches("<slur type=\"stop\"").count(), 2, "{xml_num1}");
        assert!(xml_num1.contains("<slur type=\"stop\" number=\"2\"/>"), "{xml_num1}");
        assert!(validate_musicxml(&xml_num1).is_empty(), "{xml_num1}");
        let mscx_num1 = to_mscx(&sc_num1, &mut losses1);
        assert_eq!(count_mscx_slurs(&mscx_num1), (2, 2), "{mscx_num1}");

        // 3. Explicit slur-in / slur-out articulations alongside numbered slurs also emit.
        let mut slur_art_note = mk_note(
            "D4",
            1.0,
            true,
            false,
            Some(FullNoteExt {
                slur_starts: vec![1],
                ..Default::default()
            }),
        );
        slur_art_note.articulations.push("slur-in".to_string());
        let si_art = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    slur_art_note,
                    mk_note(
                        "E4",
                        2.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![1],
                            ..Default::default()
                        }),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_art, mut losses_art) = parse_score(&si_art).expect("parse slur-in art coexistence");
        let xml_art = to_musicxml(&sc_art, &mut losses_art);
        assert!(xml_art.contains("<slur type=\"start\" number=\"1\"/>"), "{xml_art}");
        assert!(xml_art.contains("<slur type=\"stop\" number=\"2\"/>"), "{xml_art}");
        assert!(xml_art.contains("<slur type=\"stop\" number=\"1\"/>"), "{xml_art}");

        // 4. MSCX pairs EOF unnumbered slur closing onto a note carrying numbered slur-1-close.
        let si_same_end = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    mk_note("C4", 0.0, true, false, None),
                    mk_note(
                        "D4",
                        1.0,
                        true,
                        false,
                        Some(FullNoteExt {
                            slur_starts: vec![1],
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "E4",
                        2.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![1],
                            slur_stop_unnum: true,
                            ..Default::default()
                        }),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_same, mut losses_same) = parse_score(&si_same_end).expect("parse same-end slur");
        let mscx_same = to_mscx(&sc_same, &mut losses_same);
        assert_eq!(count_mscx_slurs(&mscx_same), (2, 2), "{mscx_same}");

        // 4b. Unnumbered slur spanning across a nested numbered slur-1-open..slur-1-close
        //     must NOT close snum=0 early on the numbered close note.
        let si_nested = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    mk_note(
                        "C4",
                        0.0,
                        true,
                        false,
                        Some(FullNoteExt {
                            slur_starts: vec![1],
                            slur_start_unnum: true,
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "D4",
                        1.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![1],
                            ..Default::default()
                        }),
                    ),
                    mk_note("E4", 2.0, false, true, None),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_nested, mut losses_nested) = parse_score(&si_nested).expect("parse nested slur");
        let xml_nested = to_musicxml(&sc_nested, &mut losses_nested);
        assert_eq!(xml_nested.matches("<slur type=\"start\"").count(), 2, "{xml_nested}");
        assert_eq!(xml_nested.matches("<slur type=\"stop\"").count(), 2, "{xml_nested}");
        let mscx_nested = to_mscx(&sc_nested, &mut losses_nested);
        assert_eq!(count_mscx_slurs(&mscx_nested), (2, 2), "{mscx_nested}");
        // The nested close on D4 must only close 1 slur (numbered slur-1, -1/4),
        // while E4 closes snum=0 (-1/2) with zero early close on D4.
        let chords: Vec<&str> = mscx_nested.split("<Chord>").skip(1).collect();
        assert_eq!(chords.len(), 3, "{mscx_nested}");
        let c4_blk = chords[0].split("</Chord>").next().unwrap_or("");
        let d4_blk = chords[1].split("</Chord>").next().unwrap_or("");
        let e4_blk = chords[2].split("</Chord>").next().unwrap_or("");
        assert_eq!(c4_blk.matches("<next>").count(), 2, "{c4_blk}");
        assert_eq!(d4_blk.matches("<prev>").count(), 1, "D4 must close only numbered slur-1: {d4_blk}");
        assert!(d4_blk.contains("<fractions>-1/4</fractions>"), "{d4_blk}");
        assert_eq!(e4_blk.matches("<prev>").count(), 1, "E4 must close snum=0: {e4_blk}");
        assert!(e4_blk.contains("<fractions>-1/2</fractions>"), "{e4_blk}");

        // 5. Pure numbered slur-1-open..slur-1-close must NOT double-emit in MusicXML or MSCX.
        let si_pure_num = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    mk_note(
                        "C4",
                        0.0,
                        true,
                        false,
                        Some(FullNoteExt {
                            slur_starts: vec![1],
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "D4",
                        1.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![1],
                            ..Default::default()
                        }),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_pure, mut losses_pure) = parse_score(&si_pure_num).expect("parse pure num slur");
        let xml_pure = to_musicxml(&sc_pure, &mut losses_pure);
        assert_eq!(xml_pure.matches("<slur type=\"start\"").count(), 1, "{xml_pure}");
        assert_eq!(xml_pure.matches("<slur type=\"stop\"").count(), 1, "{xml_pure}");
        let mscx_pure = to_mscx(&sc_pure, &mut losses_pure);
        assert_eq!(count_mscx_slurs(&mscx_pure), (1, 1), "{mscx_pure}");
    }

    #[test]
    fn r5_unnumbered_slur_pairing_matches_number_across_numbered_and_simultaneous() {
        let mk_note = |pitch: &str, onset: f64, s_start: bool, s_stop: bool, full: Option<FullNoteExt>| {
            NoteInput {
                pitch: Some(pitch.to_string()),
                rest: false,
                onset,
                dur: 1.0,
                voice: 1,
                lyric: None,
                grace: false,
                grace_group: None,
                slur_start: s_start,
                slur_stop: s_stop,
                articulations: Vec::new(),
                tie_start: false,
                tie_stop: false,
                tuplet: None,
                cue: false,
                xstaff: None,
                full: full.map(Box::new),
            }
        };

        // 1. Note 1 (slur-1-open + slur-start) -> Note 2 (slur-1-close) -> Note 3 (slur-stop only)
        //    Unnumbered slur must emit number="2" on BOTH start (Note 1) and stop (Note 3).
        let si_pair = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    mk_note(
                        "C4",
                        0.0,
                        true,
                        false,
                        Some(FullNoteExt {
                            slur_starts: vec![1],
                            slur_start_unnum: true,
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "D4",
                        1.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![1],
                            ..Default::default()
                        }),
                    ),
                    mk_note("E4", 2.0, false, true, None),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_pair, mut losses_pair) = parse_score(&si_pair).expect("parse pair");
        let xml_pair = to_musicxml(&sc_pair, &mut losses_pair);
        let notes_pair: Vec<&str> = xml_pair.split("<note>").skip(1).collect();
        assert_eq!(notes_pair.len(), 4, "{xml_pair}");
        assert!(notes_pair[0].contains("<slur type=\"start\" number=\"1\"/>"), "{}", notes_pair[0]);
        assert!(notes_pair[0].contains("<slur type=\"start\" number=\"2\"/>"), "{}", notes_pair[0]);
        assert!(notes_pair[1].contains("<slur type=\"stop\" number=\"1\"/>"), "{}", notes_pair[1]);
        assert!(notes_pair[2].contains("<slur type=\"stop\" number=\"2\"/>"), "{}", notes_pair[2]);

        // 2. Simultaneous unnumbered stop + start on a note sharing a numbered slur
        //    must allocate distinct k values and pair cleanly with surrounding notes.
        let si_simul = ScoreInput {
            divisions: 4,
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            parts: vec![PartInput {
                name: "Violin".to_string(),
                notes: vec![
                    mk_note(
                        "C4",
                        0.0,
                        true,
                        false,
                        Some(FullNoteExt {
                            slur_starts: vec![1],
                            slur_start_unnum: true,
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "D4",
                        1.0,
                        true,
                        true,
                        Some(FullNoteExt {
                            slur_starts: vec![1],
                            slur_stops: vec![1],
                            slur_start_unnum: true,
                            slur_stop_unnum: true,
                            ..Default::default()
                        }),
                    ),
                    mk_note(
                        "E4",
                        2.0,
                        false,
                        true,
                        Some(FullNoteExt {
                            slur_stops: vec![1],
                            slur_stop_unnum: true,
                            ..Default::default()
                        }),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_simul, mut losses_simul) = parse_score(&si_simul).expect("parse simul");
        let xml_simul = to_musicxml(&sc_simul, &mut losses_simul);
        let notes_simul: Vec<&str> = xml_simul.split("<note>").skip(1).collect();
        assert_eq!(notes_simul.len(), 4, "{xml_simul}");
        assert!(notes_simul[0].contains("<slur type=\"start\" number=\"2\"/>"), "{}", notes_simul[0]);
        assert!(notes_simul[1].contains("<slur type=\"stop\" number=\"2\"/>"), "{}", notes_simul[1]);
        assert!(notes_simul[1].contains("<slur type=\"start\" number=\"3\"/>"), "{}", notes_simul[1]);
        assert!(notes_simul[2].contains("<slur type=\"stop\" number=\"3\"/>"), "{}", notes_simul[2]);
    }

    #[test]
    fn r6_unnumbered_slur_numbers_are_part_scoped() {
        let mk = |pitch: &str, onset: f64, voice: u32, start: bool, stop: bool| NoteInput {
            pitch: Some(pitch.to_string()),
            rest: false,
            onset,
            dur: 1.0,
            voice,
            lyric: None,
            grace: false,
            grace_group: None,
            slur_start: start,
            slur_stop: stop,
            articulations: Vec::new(),
            tie_start: false,
            tie_stop: false,
            tuplet: None,
            cue: false,
            xstaff: None,
            full: None,
        };
        // 1. Overlapping cross-bar unnumbered slurs in voice-1 and voice-2 within the same staff/part.
        let si_voices = ScoreInput {
            parts: vec![PartInput {
                name: "P".to_string(),
                notes: vec![
                    mk("C5", 0.0, 1, true, false),
                    mk("D5", 4.0, 1, false, true),
                    mk("E4", 0.0, 2, true, false),
                    mk("F4", 4.0, 2, false, true),
                ],
                ..Default::default()
            }],
            ..Default::default()
        };
        let (sc_v, mut l_v) = parse_score(&si_voices).expect("parse voices");
        let xml_v = to_musicxml(&sc_v, &mut l_v);
        assert!(
            xml_v.contains("<slur type=\"start\" number=\"1\"/>")
                && xml_v.contains("<slur type=\"stop\" number=\"1\"/>")
                && xml_v.contains("<slur type=\"start\" number=\"2\"/>")
                && xml_v.contains("<slur type=\"stop\" number=\"2\"/>"),
            "voice-1 and voice-2 overlapping slurs must use distinct numbers:\n{xml_v}"
        );

        // 2. Overlapping cross-bar unnumbered slurs across grand-staff staff-1 and staff-2 in the same <part>.
        let si_grand = ScoreInput {
            parts: vec![
                PartInput {
                    name: "Piano".to_string(),
                    clef_sign: Some('G'),
                    clef_line: Some(2),
                    notes: vec![mk("G4", 0.0, 1, true, false), mk("A4", 4.0, 1, false, true)],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        group_symbol: Some("brace".to_string()),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                PartInput {
                    name: "Piano".to_string(),
                    clef_sign: Some('F'),
                    clef_line: Some(4),
                    notes: vec![mk("C3", 0.0, 1, true, false), mk("D3", 4.0, 1, false, true)],
                    full: Some(Box::new(FullPartExt {
                        part_index: Some(0),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let (sc_g, mut l_g) = parse_score(&si_grand).expect("parse grand staff");
        let xml_g = to_musicxml(&sc_g, &mut l_g);
        assert!(
            xml_g.contains("<slur type=\"start\" number=\"1\"/>")
                && xml_g.contains("<slur type=\"stop\" number=\"1\"/>")
                && xml_g.contains("<slur type=\"start\" number=\"2\"/>")
                && xml_g.contains("<slur type=\"stop\" number=\"2\"/>"),
            "grand-staff staff-1 and staff-2 overlapping slurs must use distinct numbers:\n{xml_g}"
        );
    }
}
