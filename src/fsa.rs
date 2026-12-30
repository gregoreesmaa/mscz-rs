//! Unified pure-std beKern v3/v4/v5 Syntax & Grammar FSA.
//!
//! Unifies Python's `BekernFullGrammarState` + `PrefixState` (`bekern_fsa.py` /
//! `grammar.py`) and TypeScript's `BekernFsa` + `BekernFullSyntaxFsa`
//! (`bekern_fsa.ts`) into a single zero-dependency, WASM-safe implementation:
//!
//! - `VocabIndex`: precomputed token bitflags, compact LUTs, and v5 `HarmRole` /
//!   `TempoRole` tables shared across clones via `Arc<VocabIndex>`.
//! - `BekernFsa`: incremental constrained-decoding FSA supporting full
//!   rational bar-duration conservation (`strict` / `lax`) as well as
//!   `syntax_only` mode, v4/v5 `<harm-open>`/`<tempo-open>` sub-FSAs, `<part>`
//!   strict narrowing, `<sys_lyr>`/`<sys_lyr:*>` Always-OCR spans, exact
//!   note-tail vs beam-tail split (allowing beamed rests), and lazy-softmax
//!   `TokenUncertaintyStat` computation.
//! - `FsaStateSummary` (`#[repr(C)]`) + `FsaArena`: generational `u32` handle
//!   arena ready for WASM / FFI C-ABI wiring.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Public constants
// ---------------------------------------------------------------------------

pub const MAX_LAYER3_SPAN_TOKENS: usize = 128;
pub const MAX_TUPLET_VAL: u16 = 32;
pub const DEFAULT_MAX_TUPLET_DEPTH: usize = 2;
pub const DEFAULT_MODE_GATE_CONF_THRESH: f32 = 0.75;
/// Exact LCM quarter-note tick grid matching `decode::MAX_AUTO_DIVISIONS`.
pub const PURE_CFG_TICK_GRID: i64 = 8_168_160;

const MAX_CHORDS_PER_ONSET: usize = 8;
const MAX_CONSECUTIVE_GRACE: usize = 8;
const MAX_CONSECUTIVE_BAR_REST: usize = 64;
const MAX_CONSEC_DIR_TOKENS: usize = 3;
const MAX_CONSEC_DIR_SPANS: usize = 4;
const MAX_STAVES_PER_BAR: usize = 64;
const MAX_STAVES_SYNTAX_ONLY: usize = 56;
const MAX_MODS_PER_EVENT: usize = 8;
const MAX_DOTS_PER_EVENT: usize = 3;
const MAX_CONSEC_VOICE_SWITCHES: usize = 2;
const MAX_ALTERS_LAX: usize = 2;
const MAX_SYSTEMS: usize = 24;
const MAX_TOKENS_PER_BAR: usize = 384;
const MAX_BARS_PER_SYSTEM: usize = 28;
const MAX_TOKENS_PER_SYSTEM: usize = 1440;
const MAX_HEADER_STAVES_DEFAULT: usize = 64;
const SINGLE_STAFF_HEADER_REPEAT_LIMIT: usize = 2;
const RECENT_WINDOW_KEEP: usize = 576;
const RECENT_WINDOW_CAP: usize = 640;
const BAR_HASH_CONSEC_LIMIT: usize = 5;
const BAR_HASH_WINDOW_SIZE: usize = 12;
const BAR_HASH_WINDOW_LIMIT: usize = 8;
const MULTI_VOICE_BAR_HASH_CONSEC_LIMIT: usize = 3;
const SINGLE_VOICE_BAR_HASH_CONSEC_LIMIT: usize = 4;
const STAFF_BAR_HIST_CAP: usize = 12;

const V5_HARM_MAX_MODS: usize = 4;
const V5_TEMPO_MAX_WORDS: usize = 8;
const V5_TEMPO_MIN_BPM: u16 = 10;
const V5_TEMPO_MAX_BPM: u16 = 500;

const LAZY_MARGIN_MULT: f32 = 6.0;
const LAZY_TAIL_CUTOFF: f64 = 40.0;
const DIAG_MARGIN_CAP: f32 = 24.0;
const DIAG_GAP_CAP: f32 = 160.0;

// ---------------------------------------------------------------------------
// Options, Stats & Summary Types
// ---------------------------------------------------------------------------

/// Configuration flags for [`BekernFsa`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct FsaOptions {
    pub strict: bool,
    pub allow_percussion_tab: bool,
    pub max_tuplet_depth: usize,
    pub enforce_declared_staff_cap: bool,
    pub enforce_chord_order: bool,
    pub allow_legacy_harm: bool,
    pub ban_v5_tempo_words: bool,
    pub syntax_only: bool,
    #[serde(default)]
    pub pure_cfg_rational: bool,
}

impl Default for FsaOptions {
    fn default() -> Self {
        Self {
            strict: false,
            allow_percussion_tab: false,
            max_tuplet_depth: DEFAULT_MAX_TUPLET_DEPTH,
            enforce_declared_staff_cap: false,
            enforce_chord_order: false,
            allow_legacy_harm: false,
            ban_v5_tempo_words: false,
            syntax_only: false,
            pure_cfg_rational: false,
        }
    }
}

/// Per-step decoding guard options passed to mask / selection methods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeSelectOptions {
    pub text_gate_prob: Option<f32>,
    pub mode_gate_conf_thresh: f32,
    pub cur_len: Option<usize>,
    pub max_len: Option<usize>,
}

impl Default for DecodeSelectOptions {
    fn default() -> Self {
        Self {
            text_gate_prob: None,
            mode_gate_conf_thresh: DEFAULT_MODE_GATE_CONF_THRESH,
            cur_len: None,
            max_len: None,
        }
    }
}

/// Options controlling lazy uncertainty / candidate-delta extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectTokenStatsOptions {
    pub t_logit: f32,
    pub collect_cand_deltas: bool,
}

impl Default for SelectTokenStatsOptions {
    fn default() -> Self {
        Self {
            t_logit: 1.0,
            collect_cand_deltas: false,
        }
    }
}

/// Per-step constrained token selection result with lazy-softmax uncertainty stats.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenUncertaintyStat {
    pub best_id: usize,
    pub second_id: Option<usize>,
    pub margin: f32,
    pub top1_logit: f32,
    pub second_logit: f32,
    pub entropy: f32,
    pub top1_prob: f32,
    pub top2_prob: f32,
    pub cand_deltas: Option<Vec<f32>>,
}

/// Flat `#[repr(C)]` summary of the current [`BekernFsa`] state for C-ABI / WASM inspection.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FsaStateSummary {
    pub mode: u8,
    pub header_open: u8,
    pub in_text_span: u8,
    pub in_staff_def: u8,
    pub has_open_tuplet: u8,
    pub harm_state: u8,
    pub tempo_substate: u8,
    pub after_final_bar: u8,
    pub can_emit_sys: u8,
    pub can_emit_eos: u8,
    pub broken: u8,
    pub _pad: u8,
    pub pos: u32,
    pub sys_count: u32,
    pub bars_in_system: u32,
    pub staves_in_bar: u32,
    pub sys_note_count: u32,
    pub text_span_tokens: u32,
    pub consec_dir_spans: u32,
    pub active_staff_spanners: u16,
    pub open_slur_mask: u8,
    pub open_hairpin_mask: u8,
}

// ---------------------------------------------------------------------------
// Exact Rational Arithmetic (drift-free tuplet & polymeter math)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Rat {
    num: i64,
    den: i64,
}

impl Rat {
    const ZERO: Self = Self { num: 0, den: 1 };
    const ONE: Self = Self { num: 1, den: 1 };

    fn new(mut num: i64, mut den: i64) -> Self {
        if num == 0 {
            return Self::ZERO;
        }
        if den < 0 {
            num = -num;
            den = -den;
        }
        let g = gcd_i64(num.abs(), den);
        Self {
            num: num / g,
            den: den / g,
        }
    }

    fn mul(self, other: Self) -> Self {
        Self::new(
            self.num.saturating_mul(other.num),
            self.den.saturating_mul(other.den),
        )
    }

    fn add(self, other: Self) -> Self {
        Self::new(
            self.num
                .saturating_mul(other.den)
                .saturating_add(other.num.saturating_mul(self.den)),
            self.den.saturating_mul(other.den),
        )
    }

    fn cmp_rat(self, other: Self) -> i128 {
        (self.num as i128) * (other.den as i128) - (other.num as i128) * (self.den as i128)
    }

    fn dot_mult(dots: u8) -> Self {
        let shift = (dots as u32).min(10);
        Self {
            num: (1i64 << (shift + 1)) - 1,
            den: 1i64 << shift,
        }
    }

    /// Returns `true` iff this rational duration quantizes exactly onto [`PURE_CFG_TICK_GRID`].
    #[inline]
    pub fn fits_tick_grid(self) -> bool {
        self.den > 0 && PURE_CFG_TICK_GRID % self.den == 0
    }

    /// Convert to exact integer ticks on [`PURE_CFG_TICK_GRID`] if divisible without rounding.
    pub fn to_tick_grid(self) -> Option<i128> {
        if !self.fits_tick_grid() {
            return None;
        }
        let num = (self.num as i128).checked_mul(PURE_CFG_TICK_GRID as i128)?;
        let den = self.den as i128;
        if num % den == 0 {
            Some(num / den)
        } else {
            None
        }
    }

    #[inline]
    fn add_cmp_gt(self, addend: Self, limit: Self, use_tick_grid: bool) -> bool {
        if use_tick_grid {
            if let (Some(a), Some(b), Some(l)) = (
                self.to_tick_grid(),
                addend.to_tick_grid(),
                limit.to_tick_grid(),
            ) {
                return a + b > l;
            }
        }
        self.add(addend).cmp_rat(limit) > 0
    }

    #[inline]
    fn cmp_ge(self, other: Self, use_tick_grid: bool) -> bool {
        if use_tick_grid {
            if let (Some(a), Some(b)) = (self.to_tick_grid(), other.to_tick_grid()) {
                return a >= b;
            }
        }
        self.cmp_rat(other) >= 0
    }
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

// ---------------------------------------------------------------------------
// Token Classification & v5 Roles
// ---------------------------------------------------------------------------

/// `beKern v5` inline harmony token role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HarmRole {
    None = 0,
    Open = 1,
    Close = 2,
    Nc = 3,
    Off = 4,
    Root = 5,
    Acc = 6,
    Qual = 7,
    Ext = 8,
    Mod = 9,
    Slash = 10,
}

impl HarmRole {
    pub fn from_token(tok: &str) -> Self {
        match tok {
            "<harm-open>" => Self::Open,
            "<harm-close>" => Self::Close,
            "harm-nc" => Self::Nc,
            "harm-slash" => Self::Slash,
            "harm-off-0.5" | "harm-off-1" | "harm-off-1.5" | "harm-off-2" | "harm-off-2.5"
            | "harm-off-3" | "harm-off-3.5" => Self::Off,
            "harm-root-A" | "harm-root-B" | "harm-root-C" | "harm-root-D" | "harm-root-E"
            | "harm-root-F" | "harm-root-G" => Self::Root,
            "harm-acc-#" | "harm-acc-b" | "harm-acc-nat" | "harm-acc-##" | "harm-acc-bb" => {
                Self::Acc
            }
            "harm-qual-maj" | "harm-qual-dom" | "harm-qual-min" | "harm-qual-minmaj"
            | "harm-qual-dim" | "harm-qual-halfdim" | "harm-qual-aug" | "harm-qual-sus2"
            | "harm-qual-sus4" | "harm-qual-pow" | "harm-qual-ped" => Self::Qual,
            "harm-ext-6" | "harm-ext-69" | "harm-ext-7" | "harm-ext-9" | "harm-ext-11"
            | "harm-ext-13" => Self::Ext,
            _ if harm_mod_rank(tok) > 0 => Self::Mod,
            _ => Self::None,
        }
    }
}

/// `beKern v5` inline tempo/metronome token role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TempoRole {
    None = 0,
    Open = 1,
    Close = 2,
    Word = 3,
    Unit = 4,
    Ca = 5,
    Dash = 6,
    Digit = 7,
}

impl TempoRole {
    pub fn from_token(tok: &str) -> (Self, i8) {
        match tok {
            "<tempo-open>" => (Self::Open, -1),
            "<tempo-close>" => (Self::Close, -1),
            "bpm-ca" => (Self::Ca, -1),
            "bpm-dash" => (Self::Dash, -1),
            "tempo-unit-whole"
            | "tempo-unit-half-dot"
            | "tempo-unit-half"
            | "tempo-unit-quarter-dot"
            | "tempo-unit-quarter"
            | "tempo-unit-eighth-dot"
            | "tempo-unit-eighth"
            | "tempo-unit-16th-dot"
            | "tempo-unit-16th" => (Self::Unit, -1),
            _ if tok.len() == 5
                && tok.starts_with("bpm-")
                && tok.as_bytes()[4].is_ascii_digit() =>
            {
                (Self::Digit, (tok.as_bytes()[4] - b'0') as i8)
            }
            _ if tok.starts_with("tempo-")
                && !tok.starts_with("tempo-unit-")
                && tok != "tempo-span-open"
                && tok != "tempo-span-close" =>
            {
                (Self::Word, -1)
            }
            _ => (Self::None, -1),
        }
    }
}

fn harm_mod_rank(tok: &str) -> u8 {
    match tok {
        "harm-alt-b5" => 1,
        "harm-alt-#5" => 2,
        "harm-alt-b9" => 3,
        "harm-alt-#9" => 4,
        "harm-alt-#11" => 5,
        "harm-alt-b13" => 6,
        "harm-alt-alt" => 7,
        "harm-add-2" => 8,
        "harm-add-4" => 9,
        "harm-add-6" => 10,
        "harm-add-9" => 11,
        "harm-add-11" => 12,
        "harm-add-13" => 13,
        "harm-omit-1" => 14,
        "harm-omit-3" => 15,
        "harm-omit-5" => 16,
        _ => 0,
    }
}

fn harm_qual_no_ext(tok: &str) -> bool {
    matches!(tok, "harm-qual-halfdim" | "harm-qual-pow" | "harm-qual-ped")
}

// Token bitflags (u64) stored per vocab ID in `VocabIndex`.
pub const TF_SPECIAL: u64 = 1 << 0; // <pad>, <bos>
pub const TF_PROMPT_ONLY: u64 = 1 << 1; // <prev_state>, </prev_state>
pub const TF_EOS: u64 = 1 << 2; // <eos>
pub const TF_SYS: u64 = 1 << 3; // <sys>
pub const TF_SCHEMA: u64 = 1 << 4; // <schema:*>
pub const TF_DUR: u64 = 1 << 5; // maxima..256th
pub const TF_STEP: u64 = 1 << 6; // A..G
pub const TF_OCT: u64 = 1 << 7; // -1..9
pub const TF_ALTER: u64 = 1 << 8; // a-2, a-1, a1, a2
pub const TF_DOT: u64 = 1 << 9; // dot
pub const TF_TIE_START: u64 = 1 << 10; // tie-start
pub const TF_TIE_STOP: u64 = 1 << 11; // tie-stop
pub const TF_REST: u64 = 1 << 12; // rest, rest-hidden
pub const TF_BAR_REST: u64 = 1 << 13; // bar-rest, bar-rest-hidden
pub const TF_CHORD: u64 = 1 << 14; // chord, <chord>
pub const TF_GRACE: u64 = 1 << 15; // grace, grace-slash, grace-after, grace-after-slash
pub const TF_UNPITCHED: u64 = 1 << 16; // unpitched
pub const TF_BAR_LIKE: u64 = 1 << 17; // bar, bar-light-heavy, bar-repeat-right, bar-double, v4 barlines, =
pub const TF_BAR_LEFT: u64 = 1 << 18; // bar-repeat-left
pub const TF_STAFF_SEP: u64 = 1 << 19; // <staff>
pub const TF_VOICE: u64 = 1 << 20; // voice-N
pub const TF_CLEF: u64 = 1 << 21; // clef-* (excl clef-cue/after-barline)
pub const TF_KEY: u64 = 1 << 22; // key+0, key-3, key-atonal, key-hidden
pub const TF_TIME_TOK: u64 = 1 << 23; // time-B-T, time-common/cut/senza-misura/hidden, mensur-*
pub const TF_TIME_KW: u64 = 1 << 24; // time
pub const TF_TUPLET_START: u64 = 1 << 25; // tuplet-start-A-N
pub const TF_TUPLET_KW: u64 = 1 << 26; // tuplet-start
pub const TF_TUPLET_STOP: u64 = 1 << 27; // tuplet-stop, tup-close
pub const TF_TUP_OPEN: u64 = 1 << 28; // tup-open
pub const TF_MULTIREST_KW: u64 = 1 << 29; // multi-rest
pub const TF_DIGIT: u64 = 1 << 30; // '0'..'9'
pub const TF_UINT_ARG: u64 = 1 << 31; // '0'..'24'
pub const TF_UINT_POS: u64 = 1 << 32; // '1'..'24'
pub const TF_SLASH: u64 = 1 << 33; // '/'
pub const TF_COLON: u64 = 1 << 34; // ':'
pub const TF_TRANSPOSE_ARG: u64 = 1 << 35; // -24..24, +1..+12
pub const TF_TEXT_OPEN: u64 = 1 << 36; // <sys_lyr>, <sys_lyr:*>, <harm>, <tempo>, <dir>, <reh>, <fb>, <part_name>, <numeral>
pub const TF_TEXT_CLOSE: u64 = 1 << 37; // </text_span>
pub const TF_LAYER3_BODY: u64 = 1 << 38; // lyr-*, @\d+, v=1..8
pub const TF_NOTE_TAIL_ONLY: u64 = 1 << 39; // stem-up/down/double, acc-caut/paren/bracket
pub const TF_BEAM_TAIL: u64 = 1 << 40; // beam-start/cont/end/hook-l/hook-r/break-1/2
pub const TF_LEGACY_MOD: u64 = 1 << 41; // slur-start/stop, stacc, accent, tenuto, fermata, art-*, xstaff-up/down, cue
pub const TF_LEGACY_DIR: u64 = 1 << 42; // dyn-*, hairpin-*, bar-repeat-left, ottava-*, volta-1..8/stop/discontinue
pub const TF_PERC_TAB_DELEGATE: u64 = 1 << 43; // unpitched, nh-x/diamond/slash/triangle/circle-x/normal, str-1..6, fret-0..24
pub const TF_TAB_CLEF: u64 = 1 << 44; // clef-TAB-4/5/6, clef-T-2/4/5/6
pub const TF_STAFF_DEF_LINES: u64 = 1 << 45; // lines-1..6
pub const TF_GROUP_SYMBOL: u64 = 1 << 46; // brace, bracket, barline, square, line, group-none, none
pub const TF_EXT_PASSTHROUGH: u64 = 1 << 47; // Layer 0/1/2 non-perctab extensions
pub const TF_V4_NOTE_MOD: u64 = 1 << 48; // v4 note modifiers
pub const TF_V4_BOUNDARY_DIR: u64 = 1 << 49; // v4 boundary directions & clef/time/staff-def mods
pub const TF_COSMETIC_BAR: u64 = 1 << 50; // dyn-*, clef-*, key*, time-*, slur-start/stop
pub const TF_COSMETIC_SYS: u64 = 1 << 51; // dyn-*, slur-start/stop
pub const TF_V4_TOKEN: u64 = 1 << 52; // any v4 phase 6/7/8 token
pub const TF_V5_TOKEN: u64 = 1 << 53; // any v5 harm/tempo token

fn step_semitone(tok: &str) -> Option<i32> {
    match tok {
        "C" => Some(0),
        "D" => Some(2),
        "E" => Some(4),
        "F" => Some(5),
        "G" => Some(7),
        "A" => Some(9),
        "B" => Some(11),
        _ => None,
    }
}

fn step_index(tok: &str) -> Option<u8> {
    match tok {
        "A" => Some(0),
        "B" => Some(1),
        "C" => Some(2),
        "D" => Some(3),
        "E" => Some(4),
        "F" => Some(5),
        "G" => Some(6),
        _ => None,
    }
}

fn parse_oct_val(tok: &str) -> Option<i8> {
    match tok {
        "-1" => Some(-1),
        "0" => Some(0),
        "1" => Some(1),
        "2" => Some(2),
        "3" => Some(3),
        "4" => Some(4),
        "5" => Some(5),
        "6" => Some(6),
        "7" => Some(7),
        "8" => Some(8),
        "9" => Some(9),
        _ => None,
    }
}

fn parse_alter_semitone(tok: &str) -> Option<i8> {
    match tok {
        "a-2" => Some(-2),
        "a-1" => Some(-1),
        "a1" => Some(1),
        "a2" => Some(2),
        _ => None,
    }
}

fn parse_dur_rat(tok: &str) -> Option<Rat> {
    match tok {
        "maxima" => Some(Rat { num: 32, den: 1 }),
        "longa" => Some(Rat { num: 16, den: 1 }),
        "breve" => Some(Rat { num: 8, den: 1 }),
        "whole" => Some(Rat { num: 4, den: 1 }),
        "half" => Some(Rat { num: 2, den: 1 }),
        "quarter" => Some(Rat { num: 1, den: 1 }),
        "eighth" => Some(Rat { num: 1, den: 2 }),
        "16th" => Some(Rat { num: 1, den: 4 }),
        "32nd" => Some(Rat { num: 1, den: 8 }),
        "64th" => Some(Rat { num: 1, den: 16 }),
        "128th" => Some(Rat { num: 1, den: 32 }),
        "256th" => Some(Rat { num: 1, den: 64 }),
        _ => None,
    }
}

fn is_valid_clef(tok: &str) -> bool {
    if tok == "clef-none" || tok == "clef-hidden" {
        return true;
    }
    let Some(rest) = tok.strip_prefix("clef-") else {
        return false;
    };
    let mut parts = rest.split('-');
    let Some(letter) = parts.next() else {
        return false;
    };
    let Some(line) = parts.next() else {
        return false;
    };
    let oct_mod = parts.next();
    if parts.next().is_some() {
        return false;
    }
    if letter.len() != 1 || !letter.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    if line.is_empty() || !line.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if let Some(m) = oct_mod {
        return matches!(m, "8vb" | "8va" | "15ma" | "15mb");
    }
    true
}

fn is_valid_key(tok: &str) -> bool {
    if tok == "key-atonal" || tok == "key-hidden" {
        return true;
    }
    let Some(rest) = tok.strip_prefix("key") else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    let digits = rest.strip_prefix(['+', '-']).unwrap_or(rest);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn is_mensural_time(tok: &str) -> bool {
    matches!(
        tok,
        "mensur-O"
            | "mensur-O-dot"
            | "mensur-C-dot"
            | "mensur-O-slash"
            | "mensur-C-rev"
            | "mensur-C-rev-slash"
            | "mensur-O-slash-dot"
    )
}

fn parse_time_rat(tok: &str) -> Option<(bool, Option<Rat>)> {
    match tok {
        "time-common" | "time-cut" => Some((true, Some(Rat { num: 4, den: 1 }))),
        "time-senza-misura" | "time-hidden" => Some((true, None)),
        _ if is_mensural_time(tok) => Some((true, None)),
        _ => {
            let rest = tok.strip_prefix("time-")?;
            let (b_str, t_str) = rest.split_once('-')?;
            let b: i64 = b_str.parse().ok()?;
            let t: i64 = t_str.parse().ok()?;
            if b <= 0 || t <= 0 {
                return None;
            }
            Some((true, Some(Rat::new(b * 4, t))))
        }
    }
}

fn parse_voice_num(tok: &str) -> u16 {
    let Some(rest) = tok.strip_prefix("voice-") else {
        return 0;
    };
    rest.parse::<u16>().ok().filter(|&n| n >= 1).unwrap_or(0)
}

fn parse_tuplet_start(tok: &str) -> Option<(u16, u16)> {
    let (a, n) = crate::decode_guards::parse_compact_tuplet_prefix(tok)?;
    Some((u16::try_from(a).ok()?, u16::try_from(n).ok()?))
}

fn is_lyric_open_tag(tok: &str) -> bool {
    tok == "<sys_lyr>" || (tok.starts_with("<sys_lyr:") && tok.ends_with('>'))
}

fn is_text_open_tag(tok: &str) -> bool {
    is_lyric_open_tag(tok)
        || matches!(
            tok,
            "<harm>" | "<tempo>" | "<dir>" | "<reh>" | "<fb>" | "<part_name>" | "<numeral>"
        )
}

fn is_layer3_body_tok(tok: &str) -> (bool, Option<u16>, bool, bool) {
    if matches!(tok, "lyr-beg" | "lyr-mid" | "lyr-end" | "lyr-single") {
        return (true, None, false, true);
    }
    if tok == "lyr-ext" {
        return (true, None, false, false);
    }
    if let Some(rest) = tok.strip_prefix('@') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            let val = rest.parse::<u16>().ok();
            return (true, val, true, false);
        }
    }
    if let Some(rest) = tok.strip_prefix("v=") {
        if rest.len() == 1 && (b'1'..=b'8').contains(&rest.as_bytes()[0]) {
            return (true, None, false, false);
        }
    }
    (false, None, false, false)
}

fn is_bar_like(tok: &str) -> bool {
    matches!(
        tok,
        "bar"
            | "bar-light-heavy"
            | "bar-repeat-right"
            | "bar-double"
            | "="
            | "bar-repeat-both"
            | "bar-dashed"
            | "bar-dotted"
            | "bar-none"
            | "bar-tick"
            | "bar-short"
            | "bar-heavy"
            | "bar-heavy-light"
            | "bar-heavy-heavy"
            | "bar-mensurstrich"
    )
}

fn is_v4_barline(tok: &str) -> bool {
    matches!(
        tok,
        "bar-repeat-both"
            | "bar-dashed"
            | "bar-dotted"
            | "bar-none"
            | "bar-tick"
            | "bar-short"
            | "bar-heavy"
            | "bar-heavy-light"
            | "bar-heavy-heavy"
            | "bar-mensurstrich"
    )
}

fn is_note_tail_only_mod(tok: &str) -> bool {
    matches!(
        tok,
        "stem-up" | "stem-down" | "acc-caut" | "acc-paren" | "acc-bracket"
    )
}

fn is_beam_tail_mod(tok: &str) -> bool {
    matches!(
        tok,
        "beam-start"
            | "beam-cont"
            | "beam-end"
            | "beam-hook-l"
            | "beam-hook-r"
            | "beam-break-1"
            | "beam-break-2"
    )
}

fn is_group_symbol(tok: &str) -> bool {
    matches!(
        tok,
        "brace" | "bracket" | "barline" | "square" | "line" | "group-none" | "none"
    )
}

fn is_staff_def_lines(tok: &str) -> bool {
    matches!(
        tok,
        "lines-1" | "lines-2" | "lines-3" | "lines-4" | "lines-5" | "lines-6"
    )
}

fn is_perc_tab_delegate(tok: &str) -> bool {
    if tok == "unpitched" {
        return true;
    }
    if matches!(
        tok,
        "nh-x" | "nh-diamond" | "nh-slash" | "nh-triangle" | "nh-circle-x" | "nh-normal"
    ) {
        return true;
    }
    if let Some(s) = tok.strip_prefix("str-") {
        if let Ok(n) = s.parse::<u8>() {
            return (1..=6).contains(&n);
        }
    }
    if let Some(f) = tok.strip_prefix("fret-") {
        if let Ok(n) = f.parse::<u8>() {
            return n <= 24;
        }
    }
    false
}

fn is_tab_note_delegate(tok: &str) -> bool {
    tok.starts_with("str-") || tok.starts_with("fret-")
}

fn is_tab_clef(tok: &str) -> bool {
    matches!(
        tok,
        "clef-TAB-2"
            | "clef-TAB-5"
            | "clef-TAB-4"
            | "clef-TAB-6"
            | "clef-T-2"
            | "clef-T-4"
            | "clef-T-5"
            | "clef-T-6"
    )
}

fn is_legacy_mod(tok: &str) -> bool {
    matches!(
        tok,
        "slur-start"
            | "slur-stop"
            | "stacc"
            | "accent"
            | "tenuto"
            | "fermata"
            | "xstaff-up"
            | "xstaff-down"
            | "cue"
            | "art-arpeggiate"
            | "art-trill"
            | "art-tremolo"
            | "art-mordent"
            | "art-turn"
            | "art-staccatissimo"
            | "art-up-bow"
            | "art-down-bow"
            | "art-soft-accent"
    )
}

fn is_legacy_dyn(tok: &str) -> bool {
    matches!(
        tok,
        "dyn-pp"
            | "dyn-p"
            | "dyn-mp"
            | "dyn-mf"
            | "dyn-f"
            | "dyn-ff"
            | "dyn-sfz"
            | "dyn-ppp"
            | "dyn-fff"
            | "dyn-fp"
            | "dyn-sf"
            | "dyn-sfp"
            | "dyn-fz"
            | "dyn-rfz"
            | "dyn-sffz"
    )
}

fn is_legacy_hairpin(tok: &str) -> bool {
    matches!(
        tok,
        "hairpin-cresc-start" | "hairpin-dim-start" | "hairpin-stop"
    )
}

fn is_legacy_dir(tok: &str) -> bool {
    is_legacy_dyn(tok)
        || is_legacy_hairpin(tok)
        || matches!(
            tok,
            "bar-repeat-left" | "ottava-8va" | "ottava-8vb" | "ottava-stop" | "volta-1" | "volta-2"
        )
}

fn parse_slur_open(tok: &str) -> u8 {
    match tok {
        "slur-1-open" => 1,
        "slur-2-open" => 2,
        "slur-3-open" => 3,
        "slur-4-open" => 4,
        _ => 0,
    }
}

fn parse_slur_close(tok: &str) -> u8 {
    match tok {
        "slur-1-close" => 1,
        "slur-2-close" => 2,
        "slur-3-close" => 3,
        "slur-4-close" => 4,
        _ => 0,
    }
}

fn parse_hairpin_open(tok: &str) -> u8 {
    match tok {
        "hairpin-1-cresc" | "hairpin-1-dim" => 1,
        "hairpin-2-cresc" | "hairpin-2-dim" => 2,
        "hairpin-3-cresc" | "hairpin-3-dim" => 3,
        _ => 0,
    }
}

fn parse_hairpin_close(tok: &str) -> u8 {
    match tok {
        "hairpin-1-close" => 1,
        "hairpin-2-close" => 2,
        "hairpin-3-close" => 3,
        _ => 0,
    }
}

#[inline]
fn is_transpose_arg(tok: &str) -> bool {
    crate::token_class::is_transpose_arg(tok)
}

fn is_ext_music_passthrough(tok: &str) -> bool {
    // Layer 0/1/2/Phase-5 tokens outside legacy data.VOCAB, excluding perc/tab,
    // group/staff-def-only (`brace`, `bracket`, `barline`, `lines-1..6`),
    // numbered spanners, `<chord>`, `grace-slash`, `:`, and transpose-only args.
    // Note: structured openers (`<group>`, `<part>`, `<staff-def>`, `<transpose>`,
    // `<multirest>`, `tup-open`) are handled separately at step time, while in
    // allowed_normal_music they are permitted at safe span modes (subject to their
    // specific guards).
    if matches!(
        tok,
        "<part>"
            | "<staff-def>"
            | "<group>"
            | "<transpose>"
            | "<pickup>"
            | "<multirest>"
            | "mrep-1"
            | "mrep-2"
            | "mrep-4"
            | "<inst-change>"
            | "D.C."
            | "D.S."
            | "Segno"
            | "Coda"
            | "Fine"
            | "q#"
            | "qb"
            | "3q#"
            | "3qb"
            | "a0"
            | "acc-caut"
            | "acc-paren"
            | "stem-up"
            | "stem-down"
            | "beam-start"
            | "beam-cont"
            | "beam-end"
            | "beam-hook-l"
            | "beam-hook-r"
            | "nh-square"
            | "str"
            | "fret"
            | "bend"
            | "hopo"
            | "marcato"
            | "mordent-up"
            | "mordent-lo"
            | "turn"
            | "turn-inv"
            | "tremolo-1"
            | "tremolo-2"
            | "tremolo-3"
            | "tremolo-2n"
            | "15ma-open"
            | "15ma-close"
            | "15mb-open"
            | "15mb-close"
            | "15-stop"
            | "pedal-sost-open"
            | "pedal-sost-close"
            | "pedal-uc-open"
            | "pedal-uc-close"
            | "arp-up"
            | "arp-down"
            | "arp-non"
            | "trill-line-open"
            | "trill-line-close"
            | "gliss-open"
            | "gliss-close"
            | "breath"
            | "caesura"
            | "fing-1"
            | "fing-2"
            | "fing-3"
            | "fing-4"
            | "fing-5"
            | "harmonics"
            | "pedal-start"
            | "pedal-stop"
            | "pedal-change"
            | "<staff-hidden>"
            | "clef-G-2-15ma"
            | "clef-F-4-8va"
            | "<slash-start>"
            | "<slash-stop>"
            | "tuning-guitar-std"
            | "tuning-lute-ren"
    ) {
        return true;
    }
    if let Some(xs) = tok.strip_prefix("xstaff-") {
        if let Ok(n) = xs.parse::<u8>() {
            return (1..=16).contains(&n);
        }
    }
    false
}

fn is_v4_note_mod(tok: &str) -> bool {
    matches!(
        tok,
        // Phase 6
        "nh-paren"
            | "nh-filled"
            | "nh-hollow"
            | "nh-slashed"
            | "nh-circled"
            | "nh-cross"
            | "nh-inv-triangle"
            | "nh-cluster"
            | "nh-none"
            | "acc-bracket"
            | "a0#"
            | "a0b"
            | "stem-none"
            | "art-detached-legato"
            | "art-spiccato"
            | "art-scoop"
            | "art-plop"
            | "art-doit"
            | "art-falloff"
            | "orn-shake"
            | "jazz-flip"
            | "jazz-smear"
            | "jazz-bend"
            | "breath-tick"
            | "tremolo-unmeasured"
            | "tremolo-4"
            | "slide-open"
            | "slide-close"
            | "tie-lv"
            | "tie-dashed"
            | "slur-dashed"
            | "orn-turn-delayed"
            | "orn-turn-delayed-inv"
            | "orn-schleifer"
            | "fermata-inv"
            | "fermata-angled"
            | "fermata-square"
            | "tech-stopped"
            | "tech-open"
            | "tech-half-muted"
            | "tech-snap-pizz"
            | "tech-thumb"
            | "tech-open-string"
            | "fing-0"
            | "tech-heel"
            | "tech-toe"
            | "tech-double-tongue"
            | "tech-triple-tongue"
            | "arp-non-top"
            | "arp-non-bot"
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
            // Phase 7
            | "orn-acc-up-#"
            | "orn-acc-up-b"
            | "orn-acc-up-0"
            | "orn-acc-up-##"
            | "orn-acc-up-bb"
            | "orn-acc-lo-#"
            | "orn-acc-lo-b"
            | "orn-acc-lo-0"
            | "orn-acc-lo-##"
            | "orn-acc-lo-bb"
            | "acc-ficta"
            | "acc-edit"
            | "a1-up"
            | "a1-dn"
            | "a-1-up"
            | "a-1-dn"
            | "a0-up"
            | "a0-dn"
            | "beam-break-1"
            | "beam-break-2"
            | "beam-feather-accel"
            | "beam-feather-rit"
            | "beam-span-open"
            | "beam-span-close"
            | "tup-span-open"
            | "tup-span-close"
            | "tup-norm"
            | "tup-bracket-no"
            | "tup-curved"
            | "tup-show-both"
            | "tup-show-none"
            | "tremolo-2n-1"
            | "tremolo-2n-2"
            | "tremolo-2n-3"
            | "tremolo-2n-4"
            | "tremolo-2n-unmeasured"
            | "tie-repeat"
            | "tie-in"
            | "tie-out"
            | "slur-in"
            | "slur-out"
            | "hairpin-in"
            | "hairpin-out"
            | "arp-xstaff"
            | "xstaff-stem-span"
            | "slur-dotted"
            | "tie-dotted"
            | "hairpin-dashed"
            | "hairpin-dotted"
            | "hairpin-cresc-line"
            | "hairpin-dim-line"
            | "<textline-open>"
            | "<textline-close>"
            | "tempo-span-open"
            | "tempo-span-close"
            | "bracket-open-up"
            | "bracket-open-down"
            | "bracket-close-up"
            | "bracket-close-down"
            | "pedal-half"
            | "pedal-line-half"
            | "pedal-bounce"
            | "art-espressivo"
            | "fing-sub"
            | "fing-alt"
            | "fb-ext-start"
            | "fb-ext-stop"
            | "bend-pre"
            | "bend-release"
            | "bend-hold"
            | "bend-qtr"
            | "bend-half"
            | "bend-full"
            | "bend-1.5"
            | "bend-2"
            | "palm-mute-open"
            | "palm-mute-close"
            | "let-ring-open"
            | "let-ring-close"
            | "fret-x"
            | "barre-open"
            | "barre-close"
            | "pstr-1"
            | "pstr-2"
            | "pstr-3"
            | "pstr-4"
            | "pstr-5"
            | "pstr-6"
            | "tremolo-buzz"
            | "stem-sprech"
            | "stick-R"
            | "stick-L"
            | "stick-B"
            | "stick-K"
            | "perc-rimshot"
            | "perc-choke"
            | "perc-flam"
            | "perc-drag"
            | "perc-bell"
            | "cluster-sq"
            | "cluster-rd"
            | "cluster-open"
            | "cluster-close"
            | "tech-harmon-closed"
            | "tech-harmon-open"
            | "tech-harmon-half"
            | "harm-natural"
            | "harm-artificial"
            | "harm-touching"
            | "fermata-angled-inv"
            | "fermata-square-inv"
            | "lig-open"
            | "lig-close"
            | "colored-start"
            | "colored-stop"
            // Phase 8 R1
            | "pstr-7"
            | "pstr-8"
            | "slide-in-below"
            | "slide-in-above"
            | "slide-out-down"
            | "slide-out-up"
            | "vibrato-open"
            | "vibrato-close"
            | "vibrato-wide-open"
            | "vibrato-wide-close"
            | "tech-tap"
            | "tech-slap"
            | "tech-pop"
            | "tech-golpe"
            | "whammy-open"
            | "whammy-close"
            | "whammy-dive"
            | "whammy-dip"
            | "barre-half-open"
            | "barre-half-close"
            | "harm-pinch"
            | "harm-tap"
            | "pluck-c"
            | "acc-chord-maj"
            | "acc-chord-min"
            | "acc-chord-7"
            | "acc-chord-dim"
            | "acc-chord-aug"
            | "acc-counterbass"
            | "<edit-bracket>"
            | "<edit-paren>"
            | "orn-haydn"
            | "orn-turn-vert"
            | "orn-trill-prefix-up"
            | "orn-trill-prefix-dn"
            | "orn-prall-mordent"
            | "orn-prall-long"
            | "orn-chord-slash"
            | "orn-hook-before"
            | "orn-hook-after"
            | "aleatoric-box-open"
            | "aleatoric-box-close"
            | "aleatoric-line-arrow"
            | "aleatoric-line-wavy"
            | "aleatoric-line-stop"
            | "dur-line-open"
            | "dur-line-close"
            | "voice-line-open"
            | "voice-line-close"
            | "art-rip"
            | "perc-swirl"
            | "perc-scrape-out"
            | "perc-scrape-in"
            | "perc-scrape-rim"
            | "perc-zone-center"
            | "perc-zone-edge"
            | "perc-zone-normal"
            | "beater-soft"
            | "beater-med"
            | "beater-hard"
            | "beater-wood"
            | "beater-snare"
            | "beater-brush"
            | "beater-timp"
            | "beater-tri"
            | "beater-hand"
            // Phase 8 R2
            | "a2-up"
            | "a2-dn"
            | "a-2-up"
            | "a-2-dn"
            | "stem-double"
            | "jazz-turn"
            | "orn-turn-slash"
    )
}

fn is_v4_boundary_dir_or_mod(tok: &str) -> bool {
    matches!(
        tok,
        // Boundary directions
        "volta-3"
            | "volta-4"
            | "volta-5"
            | "volta-6"
            | "volta-7"
            | "volta-8"
            | "volta-stop"
            | "volta-discontinue"
            | "volta-dash"
            | "<group-stop>"
            | "brep-1"
            | "brep-2"
            | "brep-stop"
            | "mrep-3"
            | "mrep-8"
            | "mrep-stop"
            | "<slash-rhythm-start>"
            | "slash-except-voice"
            | "brep-except-voice"
            | "dyn-pppp"
            | "dyn-ffff"
            | "dyn-ppppp"
            | "dyn-fffff"
            | "dyn-pppppp"
            | "dyn-ffffff"
            | "dyn-rf"
            | "dyn-sfpp"
            | "dyn-pf"
            | "dyn-n"
            | "dyn-sp"
            | "dyn-spp"
            | "dyn-sff"
            | "dyn-ffp"
            | "dyn-sfzp"
            | "hairpin-niente"
            | "dashes-open"
            | "dashes-close"
            | "pedal-line-start"
            | "pedal-line-change"
            | "pedal-line-stop"
            | "nav-dc-al-fine"
            | "nav-dc-al-coda"
            | "nav-ds-al-fine"
            | "nav-ds-al-coda"
            | "nav-to-coda"
            | "nav-dss-al-fine"
            | "nav-dss-al-coda"
            | "nav-to-double-coda"
            | "nav-ds-al-double-coda"
            | "segno-double"
            | "coda-double"
            | "perc-damp"
            | "perc-damp-all"
            | "<ossia-start>"
            | "<ossia-stop>"
            | "<staff-split>"
            | "<staff-merge>"
            | "staff-div-up"
            | "staff-div-down"
            | "staff-div-updown"
            | "feel-swing"
            | "feel-straight"
            | "feel-double-time"
            | "feel-half-time"
            | "pvoice-H"
            | "pvoice-N"
            | "pvoice-plain"
            | "pvoice-stop"
            | "reh-box"
            | "reh-circle"
            | "reh-bracket"
            | "custos"
            // Staff-def tunings / extensions
            | "tuning-bass-4"
            | "tuning-bass-5"
            | "tuning-dropd"
            | "tuning-ukulele"
            | "tuning-banjo-5"
            | "<staff-ossia>"
            | "capo"
            | "str-7"
            | "str-8"
            | "lines-7"
            | "lines-8"
            // Clef / time modifiers
            | "clef-cue"
            | "clef-after-barline"
            | "time-single"
            | "time-denom-note"
            | "time-denom-dotted-note"
            | "time-rel-paren"
            | "time-rel-bracket"
            | "time-rel-equals"
            | "time-rel-slash"
    )
}

fn is_custom_key_body(tok: &str) -> bool {
    step_index(tok).is_some()
        || parse_alter_semitone(tok).is_some()
        || parse_oct_val(tok).is_some()
        || matches!(
            tok,
            "a0" | "q#"
                | "qb"
                | "3q#"
                | "3qb"
                | "a0#"
                | "a0b"
                | "a1-up"
                | "a1-dn"
                | "a-1-up"
                | "a-1-dn"
                | "a0-up"
                | "a0-dn"
                | "a2-up"
                | "a2-dn"
                | "a-2-up"
                | "a-2-dn"
                | "acc-ficta"
                | "acc-edit"
                | "acc-caut"
                | "acc-paren"
                | "acc-bracket"
        )
}

fn is_fret_grid_body(tok: &str) -> bool {
    matches!(
        tok,
        "fg-open"
            | "fg-mute"
            | "fg-dot"
            | "fg-barre-open"
            | "fg-barre-close"
            | "fg-first"
            | "str-7"
            | "str-8"
            | "fret-x"
            | "fing-0"
            | "fing-1"
            | "fing-2"
            | "fing-3"
            | "fing-4"
            | "fing-5"
    ) || is_perc_tab_delegate(tok) && tok != "unpitched" && !tok.starts_with("nh-")
        || tok.parse::<u16>().ok().is_some_and(|v| v <= 24)
}

fn is_tempo_eq_body(tok: &str) -> bool {
    parse_dur_rat(tok).is_some()
        || matches!(
            tok,
            "eq-equals"
                | "eq-approx"
                | "eq-range"
                | "dot"
                | "tup-open"
                | ":"
                | "tup-close"
                | "feel-swing"
                | "feel-straight"
                | "feel-double-time"
                | "feel-half-time"
        )
        || tok.parse::<u16>().ok().is_some_and(|v| v <= 24)
}

fn is_harp_pedal_slot(tok: &str) -> bool {
    matches!(tok, "harp-flat" | "harp-nat" | "harp-sharp")
}

fn is_harp_pedal_change_note(tok: &str) -> bool {
    matches!(
        tok,
        "harp-A" | "harp-B" | "harp-C" | "harp-D" | "harp-E" | "harp-F" | "harp-G"
    )
}

fn is_tuning_custom_body(tok: &str) -> bool {
    step_index(tok).is_some()
        || parse_alter_semitone(tok).is_some()
        || parse_oct_val(tok).is_some()
        || tok.parse::<u16>().ok().is_some_and(|v| v <= 24)
        || matches!(
            tok,
            "a0" | "q#"
                | "qb"
                | "3q#"
                | "3qb"
                | "a0#"
                | "a0b"
                | "a1-up"
                | "a1-dn"
                | "a-1-up"
                | "a-1-dn"
                | "a0-up"
                | "a0-dn"
                | "a2-up"
                | "a2-dn"
                | "a-2-up"
                | "a-2-dn"
                | "str-1"
                | "str-2"
                | "str-3"
                | "str-4"
                | "str-5"
                | "str-6"
                | "str-7"
                | "str-8"
                | "pstr-1"
                | "pstr-2"
                | "pstr-3"
                | "pstr-4"
                | "pstr-5"
                | "pstr-6"
                | "pstr-7"
                | "pstr-8"
        )
}

fn is_acc_reg_body(tok: &str) -> bool {
    matches!(
        tok,
        "acc-reg-high"
            | "acc-reg-mid-1"
            | "acc-reg-mid-2"
            | "acc-reg-mid-3"
            | "acc-reg-low"
            | "acc-reg-bass"
            | "acc-reg-free"
    )
}

fn is_fb_strict_body(tok: &str) -> bool {
    if matches!(
        tok,
        "fb-#"
            | "fb-b"
            | "fb-nat"
            | "fb-##"
            | "fb-bb"
            | "fb-slash"
            | "fb-backslash"
            | "fb-plus"
            | "fb-row"
            | "fb-paren-open"
            | "fb-paren-close"
            | "fb-bracket-open"
            | "fb-bracket-close"
    ) {
        return true;
    }
    if let Some(rest) = tok.strip_prefix("fb-") {
        if let Ok(n) = rest.parse::<u8>() {
            return n <= 13;
        }
    }
    false
}

fn is_fb_body(tok: &str) -> bool {
    is_fb_strict_body(tok)
        || matches!(
            tok,
            "<edit-bracket>" | "<edit-paren>" | "fb-ext-start" | "fb-ext-stop"
        )
}

fn is_v4_marker_token(tok: &str) -> bool {
    is_v4_note_mod(tok)
        || is_v4_boundary_dir_or_mod(tok)
        || is_v4_barline(tok)
        || is_custom_key_body(tok)
            && !matches!(
                tok,
                "A" | "B"
                    | "C"
                    | "D"
                    | "E"
                    | "F"
                    | "G"
                    | "-1"
                    | "0"
                    | "1"
                    | "2"
                    | "3"
                    | "4"
                    | "5"
                    | "6"
                    | "7"
                    | "8"
                    | "9"
                    | "a-2"
                    | "a-1"
                    | "a1"
                    | "a2"
                    | "a0"
                    | "q#"
                    | "qb"
                    | "3q#"
                    | "3qb"
                    | "acc-caut"
                    | "acc-paren"
            )
        || is_harp_pedal_slot(tok)
        || is_harp_pedal_change_note(tok)
        || is_acc_reg_body(tok)
        || is_fb_strict_body(tok)
        || is_mensural_time(tok)
        || matches!(
            tok,
            "256th"
                | "longa"
                | "maxima"
                | "rest-hidden"
                | "bar-rest-hidden"
                | "time-common"
                | "time-cut"
                | "time-senza-misura"
                | "time-hidden"
                | "time-open"
                | "time-plus"
                | "time-slash"
                | "time-close"
                | "key-atonal"
                | "key-hidden"
                | "key-cancel"
                | "key-custom-open"
                | "key-custom-close"
                | "clef-p-1"
                | "clef-p-3"
                | "clef-F-4-15mb"
                | "clef-G-2-15mb"
                | "clef-F-4-15ma"
                | "clef-none"
                | "clef-hidden"
                | "clef-T-7"
                | "clef-T-8"
                | "grace-after"
                | "grace-after-slash"
                | "volta-open"
                | "volta-comma"
                | "volta-close"
                | "rep-count"
                | "<caut>"
                | "<bar-mid>"
                | "<fret-grid>"
                | "</fret-grid>"
                | "fg-open"
                | "fg-mute"
                | "fg-dot"
                | "fg-barre-open"
                | "fg-barre-close"
                | "fg-first"
                | "<tempo-eq>"
                | "</tempo-eq>"
                | "eq-equals"
                | "eq-approx"
                | "eq-range"
                | "<harp-pedal>"
                | "<harp-pedal-change>"
                | "</harp-pedal-change>"
                | "<tuning-custom>"
                | "</tuning-custom>"
                | "<acc-reg>"
                | "</acc-reg>"
                | "<fb-open>"
                | "<fb-close>"
                | "<cadenza-start>"
                | "<cadenza-stop>"
                | "<kicks-open>"
                | "<kicks-close>"
                | "<incipit-start>"
                | "<incipit-stop>"
                | "square"
                | "line"
                | "group-none"
                | "<numeral>"
        )
}

// ---------------------------------------------------------------------------
// VocabIndex (immutable, shared across clone() via Arc)
// ---------------------------------------------------------------------------

/// Precomputed immutable vocabulary index, token bitflags, LUTs, and v5 role tables.
#[derive(Debug)]
pub struct VocabIndex {
    tokens: Vec<String>,
    token_to_id: HashMap<String, usize>,
    flags: Vec<u64>,
    pub pad_id: Option<usize>,
    pub bos_id: Option<usize>,
    pub eos_id: Option<usize>,
    pub sys_id: Option<usize>,
    pub is_v4: bool,
    pub is_v5: bool,

    // Special named IDs
    part_id: Option<usize>,
    part_name_id: Option<usize>,
    staff_def_id: Option<usize>,
    staff_sep_id: Option<usize>,
    dir_open_id: Option<usize>,
    harm_open_id: Option<usize>,
    v5_harm_open_id: Option<usize>,
    v5_tempo_open_id: Option<usize>,
    text_close_id: Option<usize>,
    partial_bar_id: Option<usize>,
    bar_id: Option<usize>,
    bar_rest_id: Option<usize>,
    bar_rest_hidden_id: Option<usize>,
    rest_id: Option<usize>,
    rest_hidden_id: Option<usize>,
    chord_id: Option<usize>,
    chord_alias_id: Option<usize>,
    grace_id: Option<usize>,
    unpitched_id: Option<usize>,
    multirest_id: Option<usize>,
    multirest_kw_id: Option<usize>,
    time_kw_id: Option<usize>,
    time_open_id: Option<usize>,
    time_plus_id: Option<usize>,
    time_slash_id: Option<usize>,
    time_close_id: Option<usize>,
    time_hidden_id: Option<usize>,
    key_hidden_id: Option<usize>,
    key_custom_open_id: Option<usize>,
    key_custom_close_id: Option<usize>,
    volta_open_id: Option<usize>,
    volta_comma_id: Option<usize>,
    volta_dash_id: Option<usize>,
    volta_close_id: Option<usize>,
    rep_count_id: Option<usize>,
    fret_grid_open_id: Option<usize>,
    tempo_eq_open_id: Option<usize>,
    harp_pedal_open_id: Option<usize>,
    harp_pedal_change_open_id: Option<usize>,
    tuning_custom_open_id: Option<usize>,
    acc_reg_open_id: Option<usize>,
    fb_open_id: Option<usize>,
    cadenza_start_id: Option<usize>,
    cadenza_stop_id: Option<usize>,
    kicks_open_id: Option<usize>,
    kicks_close_id: Option<usize>,
    incipit_start_id: Option<usize>,
    incipit_stop_id: Option<usize>,
    caut_id: Option<usize>,
    bar_mid_id: Option<usize>,
    tup_open_id: Option<usize>,
    tup_close_id: Option<usize>,
    tuplet_stop_id: Option<usize>,
    group_id: Option<usize>,
    transpose_id: Option<usize>,
    dot_id: Option<usize>,
    tie_start_id: Option<usize>,
    tie_stop_id: Option<usize>,
    hairpin_stop_id: Option<usize>,
    cue_id: Option<usize>,
    slash_id: Option<usize>,
    colon_id: Option<usize>,
    digit_ids: [Option<usize>; 10],

    // Per-token decoded metadata
    voice_num: Vec<u16>,
    tuplet_start_ratio: Vec<Option<(u16, u16)>>,
    digit_val: Vec<i8>,
    uint_val: Vec<Option<u16>>,
    dur_rat: Vec<Option<Rat>>,
    time_rat: Vec<Option<(bool, Option<Rat>)>>,
    alter_semitone: Vec<Option<i8>>,
    step_semi: Vec<Option<i32>>,
    oct_val: Vec<Option<i8>>,
    slur_open_ch: Vec<u8>,
    slur_close_ch: Vec<u8>,
    hairpin_open_ch: Vec<u8>,
    hairpin_close_ch: Vec<u8>,
    harm_role: Vec<HarmRole>,
    harm_mod_rank: Vec<u8>,
    harm_no_ext: Vec<bool>,
    tempo_role: Vec<TempoRole>,
    tempo_digit: Vec<i8>,
    is_lyric_open: Vec<bool>,
    layer3_onset_num: Vec<Option<u16>>,
    is_lyr_at_tok: Vec<bool>,
    is_lyr_onset_marker: Vec<bool>,
    is_staff_def_header_tok: Vec<bool>,
    is_staff_def_keep: Vec<bool>,
    is_pickup_short_time: Vec<bool>,
    is_hairpin_start_legacy: Vec<bool>,

    // Compact LUTs for narrow states
    lut_dur: Vec<usize>,
    lut_step: Vec<usize>,
    lut_oct: Vec<usize>,
    lut_alters: Vec<usize>,
    lut_digits: Vec<usize>,
    lut_nonzero_digits: Vec<usize>,
    lut_time_den_digits: Vec<usize>,
    lut_uint_args: Vec<usize>,
    lut_uint_pos: Vec<usize>,
    lut_transpose_args: Vec<usize>,
    lut_group_symbols: Vec<usize>,
    lut_mid_barlines: Vec<usize>,
    lut_custom_key: Vec<usize>,
    lut_fret_grid: Vec<usize>,
    lut_tempo_eq: Vec<usize>,
    lut_harp_pedal: Vec<usize>,
    lut_harp_pedal_change: Vec<usize>,
    lut_tuning_custom: Vec<usize>,
    lut_acc_reg: Vec<usize>,
    lut_fb: Vec<usize>,
    lut_layer3_body: Vec<usize>,
    lut_harm_v5: Vec<usize>,
    lut_tempo_v5: Vec<usize>,
}

impl VocabIndex {
    /// Build a [`VocabIndex`] dynamically from an ordered vocabulary slice.
    pub fn from_tokens(tokens: &[&str]) -> Result<Arc<Self>, String> {
        if tokens.is_empty() {
            return Err("vocabulary cannot be empty".to_string());
        }
        let n = tokens.len();
        let mut owned_tokens = Vec::with_capacity(n);
        let mut token_to_id = HashMap::with_capacity(n);
        let mut flags = vec![0u64; n];

        let mut pad_id = None;
        let mut bos_id = None;
        let mut eos_id = None;
        let mut sys_id = None;
        let mut is_v4 = false;
        let mut is_v5 = false;

        let mut part_id = None;
        let mut part_name_id = None;
        let mut staff_def_id = None;
        let mut staff_sep_id = None;
        let mut dir_open_id = None;
        let mut harm_open_id = None;
        let mut v5_harm_open_id = None;
        let mut v5_tempo_open_id = None;
        let mut text_close_id = None;
        let mut partial_bar_id = None;
        let mut bar_id = None;
        let mut bar_rest_id = None;
        let mut bar_rest_hidden_id = None;
        let mut rest_id = None;
        let mut rest_hidden_id = None;
        let mut chord_id = None;
        let mut chord_alias_id = None;
        let mut grace_id = None;
        let mut unpitched_id = None;
        let mut multirest_id = None;
        let mut multirest_kw_id = None;
        let mut time_kw_id = None;
        let mut time_open_id = None;
        let mut time_plus_id = None;
        let mut time_slash_id = None;
        let mut time_close_id = None;
        let mut time_hidden_id = None;
        let mut key_hidden_id = None;
        let mut key_custom_open_id = None;
        let mut key_custom_close_id = None;
        let mut volta_open_id = None;
        let mut volta_comma_id = None;
        let mut volta_dash_id = None;
        let mut volta_close_id = None;
        let mut rep_count_id = None;
        let mut fret_grid_open_id = None;
        let mut tempo_eq_open_id = None;
        let mut harp_pedal_open_id = None;
        let mut harp_pedal_change_open_id = None;
        let mut tuning_custom_open_id = None;
        let mut acc_reg_open_id = None;
        let mut fb_open_id = None;
        let mut cadenza_start_id = None;
        let mut cadenza_stop_id = None;
        let mut kicks_open_id = None;
        let mut kicks_close_id = None;
        let mut incipit_start_id = None;
        let mut incipit_stop_id = None;
        let mut caut_id = None;
        let mut bar_mid_id = None;
        let mut tup_open_id = None;
        let mut tup_close_id = None;
        let mut tuplet_stop_id = None;
        let mut group_id = None;
        let mut transpose_id = None;
        let mut dot_id = None;
        let mut tie_start_id = None;
        let mut tie_stop_id = None;
        let mut hairpin_stop_id = None;
        let mut cue_id = None;
        let mut slash_id = None;
        let mut colon_id = None;
        let mut digit_ids = [None; 10];

        let mut voice_num = vec![0u16; n];
        let mut tuplet_start_ratio = vec![None; n];
        let mut digit_val = vec![-1i8; n];
        let mut uint_val = vec![None; n];
        let mut dur_rat = vec![None; n];
        let mut time_rat = vec![None; n];
        let mut alter_semitone = vec![None; n];
        let mut step_semi = vec![None; n];
        let mut oct_val = vec![None; n];
        let mut slur_open_ch = vec![0u8; n];
        let mut slur_close_ch = vec![0u8; n];
        let mut hairpin_open_ch = vec![0u8; n];
        let mut hairpin_close_ch = vec![0u8; n];
        let mut harm_role = vec![HarmRole::None; n];
        let mut harm_mod_rank_vec = vec![0u8; n];
        let mut harm_no_ext = vec![false; n];
        let mut tempo_role = vec![TempoRole::None; n];
        let mut tempo_digit = vec![-1i8; n];
        let mut is_lyric_open = vec![false; n];
        let mut layer3_onset_num = vec![None; n];
        let mut is_lyr_at_tok = vec![false; n];
        let mut is_lyr_onset_marker = vec![false; n];
        let mut is_staff_def_header_tok = vec![false; n];
        let mut is_staff_def_keep = vec![false; n];
        let mut is_pickup_short_time = vec![false; n];
        let mut is_hairpin_start_legacy = vec![false; n];

        let mut lut_dur = Vec::new();
        let mut lut_step = Vec::new();
        let mut lut_oct = Vec::new();
        let mut lut_alters = Vec::new();
        let mut lut_digits = Vec::new();
        let mut lut_nonzero_digits = Vec::new();
        let mut lut_time_den_digits = Vec::new();
        let mut lut_uint_args = Vec::new();
        let mut lut_uint_pos = Vec::new();
        let mut lut_transpose_args = Vec::new();
        let mut lut_group_symbols = Vec::new();
        let mut lut_mid_barlines = Vec::new();
        let mut lut_custom_key = Vec::new();
        let mut lut_fret_grid = Vec::new();
        let mut lut_tempo_eq = Vec::new();
        let mut lut_harp_pedal = Vec::new();
        let mut lut_harp_pedal_change = Vec::new();
        let mut lut_tuning_custom = Vec::new();
        let mut lut_acc_reg = Vec::new();
        let mut lut_fb = Vec::new();
        let mut lut_layer3_body = Vec::new();
        let mut lut_harm_v5 = Vec::new();
        let mut lut_tempo_v5 = Vec::new();

        for (i, &tok) in tokens.iter().enumerate() {
            if token_to_id.contains_key(tok) {
                return Err(format!("duplicate token in vocabulary: {tok:?}"));
            }
            owned_tokens.push(tok.to_string());
            token_to_id.insert(tok.to_string(), i);

            let mut f = 0u64;
            match tok {
                "<pad>" => {
                    pad_id = Some(i);
                    f |= TF_SPECIAL;
                }
                "<bos>" => {
                    bos_id = Some(i);
                    f |= TF_SPECIAL;
                }
                "<prev_state>" | "</prev_state>" => {
                    f |= TF_PROMPT_ONLY;
                }
                "<eos>" => {
                    eos_id = Some(i);
                    f |= TF_EOS;
                }
                "<sys>" => {
                    sys_id = Some(i);
                    f |= TF_SYS;
                }
                "<schema:v1>" | "<schema:v2a>" | "<schema:full>" => f |= TF_SCHEMA,
                "<part>" => part_id = Some(i),
                "<part_name>" => part_name_id = Some(i),
                "<staff-def>" => staff_def_id = Some(i),
                "<staff>" => {
                    staff_sep_id = Some(i);
                    f |= TF_STAFF_SEP;
                }
                "<dir>" => dir_open_id = Some(i),
                "<harm>" => harm_open_id = Some(i),
                "</text_span>" => {
                    text_close_id = Some(i);
                    f |= TF_TEXT_CLOSE;
                }
                "<partial_bar>" => partial_bar_id = Some(i),
                "bar" => bar_id = Some(i),
                "bar-rest" => {
                    bar_rest_id = Some(i);
                    f |= TF_BAR_REST;
                }
                "bar-rest-hidden" => {
                    bar_rest_hidden_id = Some(i);
                    f |= TF_BAR_REST;
                }
                "rest" => {
                    rest_id = Some(i);
                    f |= TF_REST;
                }
                "rest-hidden" => {
                    rest_hidden_id = Some(i);
                    f |= TF_REST;
                }
                "chord" => {
                    chord_id = Some(i);
                    f |= TF_CHORD;
                }
                "<chord>" => {
                    chord_alias_id = Some(i);
                    f |= TF_CHORD;
                }
                "grace" => {
                    grace_id = Some(i);
                    f |= TF_GRACE;
                }
                "grace-slash" | "grace-after" | "grace-after-slash" => f |= TF_GRACE,
                "unpitched" => {
                    unpitched_id = Some(i);
                    f |= TF_UNPITCHED;
                }
                "<multirest>" => multirest_id = Some(i),
                "multi-rest" => {
                    multirest_kw_id = Some(i);
                    f |= TF_MULTIREST_KW;
                }
                "time" => {
                    time_kw_id = Some(i);
                    f |= TF_TIME_KW;
                }
                "time-open" => time_open_id = Some(i),
                "time-plus" => time_plus_id = Some(i),
                "time-slash" => time_slash_id = Some(i),
                "time-close" => time_close_id = Some(i),
                "time-hidden" => time_hidden_id = Some(i),
                "key-hidden" => key_hidden_id = Some(i),
                "key-custom-open" => key_custom_open_id = Some(i),
                "key-custom-close" => key_custom_close_id = Some(i),
                "volta-open" => volta_open_id = Some(i),
                "volta-comma" => volta_comma_id = Some(i),
                "volta-dash" => volta_dash_id = Some(i),
                "volta-close" => volta_close_id = Some(i),
                "rep-count" => rep_count_id = Some(i),
                "<fret-grid>" => fret_grid_open_id = Some(i),
                "<tempo-eq>" => tempo_eq_open_id = Some(i),
                "<harp-pedal>" => harp_pedal_open_id = Some(i),
                "<harp-pedal-change>" => harp_pedal_change_open_id = Some(i),
                "<tuning-custom>" => tuning_custom_open_id = Some(i),
                "<acc-reg>" => acc_reg_open_id = Some(i),
                "<fb-open>" => fb_open_id = Some(i),
                "<cadenza-start>" => cadenza_start_id = Some(i),
                "<cadenza-stop>" => cadenza_stop_id = Some(i),
                "<kicks-open>" => kicks_open_id = Some(i),
                "<kicks-close>" => kicks_close_id = Some(i),
                "<incipit-start>" => incipit_start_id = Some(i),
                "<incipit-stop>" => incipit_stop_id = Some(i),
                "<caut>" => caut_id = Some(i),
                "<bar-mid>" => bar_mid_id = Some(i),
                "tup-open" => {
                    tup_open_id = Some(i);
                    f |= TF_TUP_OPEN;
                }
                "tup-close" => {
                    tup_close_id = Some(i);
                    f |= TF_TUPLET_STOP;
                }
                "tuplet-start" => {
                    f |= TF_TUPLET_KW;
                }
                "tuplet-stop" => {
                    tuplet_stop_id = Some(i);
                    f |= TF_TUPLET_STOP;
                }
                "<group>" => group_id = Some(i),
                "<transpose>" => transpose_id = Some(i),
                "dot" => {
                    dot_id = Some(i);
                    f |= TF_DOT;
                }
                "tie-start" => {
                    tie_start_id = Some(i);
                    f |= TF_TIE_START;
                }
                "tie-stop" => {
                    tie_stop_id = Some(i);
                    f |= TF_TIE_STOP;
                }
                "hairpin-stop" => hairpin_stop_id = Some(i),
                "cue" => cue_id = Some(i),
                "/" => {
                    slash_id = Some(i);
                    f |= TF_SLASH;
                }
                ":" => {
                    colon_id = Some(i);
                    f |= TF_COLON;
                }
                _ => {}
            }

            if let Some(d_rat) = parse_dur_rat(tok) {
                f |= TF_DUR;
                dur_rat[i] = Some(d_rat);
                lut_dur.push(i);
            }
            if let Some(semi) = step_semitone(tok) {
                f |= TF_STEP;
                step_semi[i] = Some(semi);
                lut_step.push(i);
            }
            if let Some(ov) = parse_oct_val(tok) {
                f |= TF_OCT;
                oct_val[i] = Some(ov);
                lut_oct.push(i);
            }
            if let Some(alt) = parse_alter_semitone(tok) {
                f |= TF_ALTER;
                alter_semitone[i] = Some(alt);
                lut_alters.push(i);
            }
            if tok.len() == 1 && tok.as_bytes()[0].is_ascii_digit() {
                let d = (tok.as_bytes()[0] - b'0') as usize;
                f |= TF_DIGIT;
                digit_val[i] = d as i8;
                digit_ids[d] = Some(i);
                lut_digits.push(i);
                if d >= 1 {
                    lut_nonzero_digits.push(i);
                }
                if matches!(d, 1 | 2 | 3 | 4 | 6 | 8) {
                    lut_time_den_digits.push(i);
                }
            }
            if let Ok(uv) = tok.parse::<u16>() {
                if uv <= 24 && !tok.starts_with('+') && !(tok.len() > 1 && tok.starts_with('0')) {
                    f |= TF_UINT_ARG;
                    uint_val[i] = Some(uv);
                    lut_uint_args.push(i);
                    if uv >= 1 {
                        f |= TF_UINT_POS;
                        lut_uint_pos.push(i);
                    }
                }
            }
            if is_transpose_arg(tok) {
                f |= TF_TRANSPOSE_ARG;
                lut_transpose_args.push(i);
            }
            if is_bar_like(tok) {
                f |= TF_BAR_LIKE;
                lut_mid_barlines.push(i);
            }
            if tok == "bar-repeat-left" {
                f |= TF_BAR_LEFT;
                lut_mid_barlines.push(i);
            }
            let vn = parse_voice_num(tok);
            if vn > 0 {
                f |= TF_VOICE;
                voice_num[i] = vn;
            }
            if let Some(ratio) = parse_tuplet_start(tok) {
                f |= TF_TUPLET_START;
                tuplet_start_ratio[i] = Some(ratio);
            }
            if is_tab_clef(tok) {
                f |= TF_TAB_CLEF;
            } else if is_valid_clef(tok) {
                f |= TF_CLEF;
            }
            if is_valid_key(tok) {
                f |= TF_KEY;
            }
            if let Some(tr) = parse_time_rat(tok) {
                f |= TF_TIME_TOK;
                time_rat[i] = Some(tr);
                if matches!(tok, "time-1-32" | "time-1-16") {
                    is_pickup_short_time[i] = true;
                }
            }
            if is_text_open_tag(tok) {
                f |= TF_TEXT_OPEN;
                is_lyric_open[i] = is_lyric_open_tag(tok);
            }
            let (is_l3, l3_onset, is_at, is_onset_mk) = is_layer3_body_tok(tok);
            if is_l3 {
                f |= TF_LAYER3_BODY;
                layer3_onset_num[i] = l3_onset;
                is_lyr_at_tok[i] = is_at;
                is_lyr_onset_marker[i] = is_onset_mk;
                lut_layer3_body.push(i);
            }
            if is_note_tail_only_mod(tok) {
                f |= TF_NOTE_TAIL_ONLY;
            }
            if is_beam_tail_mod(tok) {
                f |= TF_BEAM_TAIL;
            }
            if is_legacy_mod(tok) {
                f |= TF_LEGACY_MOD;
            }
            if is_legacy_dir(tok) {
                f |= TF_LEGACY_DIR;
            }
            if is_perc_tab_delegate(tok) {
                f |= TF_PERC_TAB_DELEGATE;
            }
            if is_staff_def_lines(tok) {
                f |= TF_STAFF_DEF_LINES;
            }
            if is_group_symbol(tok) {
                f |= TF_GROUP_SYMBOL;
                lut_group_symbols.push(i);
            }
            if is_ext_music_passthrough(tok) {
                f |= TF_EXT_PASSTHROUGH;
            }
            if is_v4_note_mod(tok) {
                f |= TF_V4_NOTE_MOD;
            }
            if is_v4_boundary_dir_or_mod(tok) {
                f |= TF_V4_BOUNDARY_DIR;
            }
            if is_legacy_dyn(tok)
                || (f & (TF_CLEF | TF_TAB_CLEF | TF_KEY | TF_TIME_TOK)) != 0
                || matches!(tok, "slur-start" | "slur-stop")
            {
                f |= TF_COSMETIC_BAR;
            }
            if is_legacy_dyn(tok) || matches!(tok, "slur-start" | "slur-stop") {
                f |= TF_COSMETIC_SYS;
            }

            if matches!(
                tok,
                "hairpin-cresc-start"
                    | "hairpin-dim-start"
                    | "hairpin-cresc"
                    | "hairpin-dim"
                    | "hairpin-start"
            ) {
                is_hairpin_start_legacy[i] = true;
            }

            slur_open_ch[i] = parse_slur_open(tok);
            slur_close_ch[i] = parse_slur_close(tok);
            hairpin_open_ch[i] = parse_hairpin_open(tok);
            hairpin_close_ch[i] = parse_hairpin_close(tok);

            let hr = HarmRole::from_token(tok);
            harm_role[i] = hr;
            if hr != HarmRole::None {
                f |= TF_V5_TOKEN;
                is_v5 = true;
                lut_harm_v5.push(i);
                match hr {
                    HarmRole::Open => v5_harm_open_id = Some(i),
                    HarmRole::Mod => harm_mod_rank_vec[i] = harm_mod_rank(tok),
                    HarmRole::Qual => harm_no_ext[i] = harm_qual_no_ext(tok),
                    _ => {}
                }
            }
            let (tr_role, tr_dig) = TempoRole::from_token(tok);
            tempo_role[i] = tr_role;
            tempo_digit[i] = tr_dig;
            if tr_role != TempoRole::None {
                f |= TF_V5_TOKEN;
                is_v5 = true;
                lut_tempo_v5.push(i);
                if tr_role == TempoRole::Open {
                    v5_tempo_open_id = Some(i);
                }
            }

            if is_v4_marker_token(tok) {
                f |= TF_V4_TOKEN;
                is_v4 = true;
            }

            if is_custom_key_body(tok) || tok == "key-custom-close" {
                lut_custom_key.push(i);
            }
            if is_fret_grid_body(tok) || tok == "</fret-grid>" {
                lut_fret_grid.push(i);
            }
            if is_tempo_eq_body(tok) || tok == "</tempo-eq>" {
                lut_tempo_eq.push(i);
            }
            if is_harp_pedal_slot(tok) {
                lut_harp_pedal.push(i);
            }
            if is_harp_pedal_change_note(tok)
                || is_harp_pedal_slot(tok)
                || tok == "</harp-pedal-change>"
            {
                lut_harp_pedal_change.push(i);
            }
            if is_tuning_custom_body(tok) || tok == "</tuning-custom>" {
                lut_tuning_custom.push(i);
            }
            if is_acc_reg_body(tok) || tok == "</acc-reg>" {
                lut_acc_reg.push(i);
            }
            if is_fb_body(tok) || tok == "<fb-close>" {
                lut_fb.push(i);
            }

            is_staff_def_header_tok[i] = tok.starts_with("clef-")
                || tok.starts_with("lines-")
                || tok.starts_with("tuning-")
                || tok.starts_with("name-")
                || matches!(tok, "<part>" | "<part_name>" | "<tuning-custom>");

            is_staff_def_keep[i] = tok == "<staff-def>"
                || tok.starts_with("lines-")
                || matches!(
                    tok,
                    "tuning-guitar-std"
                        | "tuning-lute-ren"
                        | "<tuning-custom>"
                        | "tuning-bass-4"
                        | "tuning-bass-5"
                        | "tuning-dropd"
                        | "tuning-ukulele"
                        | "tuning-banjo-5"
                        | "<staff-ossia>"
                        | "<staff-hidden>"
                        | "capo"
                        | "str-7"
                        | "str-8"
                );

            flags[i] = f;
        }

        if is_v5 {
            is_v4 = true;
        }

        Ok(Arc::new(Self {
            tokens: owned_tokens,
            token_to_id,
            flags,
            pad_id,
            bos_id,
            eos_id,
            sys_id,
            is_v4,
            is_v5,
            part_id,
            part_name_id,
            staff_def_id,
            staff_sep_id,
            dir_open_id,
            harm_open_id,
            v5_harm_open_id,
            v5_tempo_open_id,
            text_close_id,
            partial_bar_id,
            bar_id,
            bar_rest_id,
            bar_rest_hidden_id,
            rest_id,
            rest_hidden_id,
            chord_id,
            chord_alias_id,
            grace_id,
            unpitched_id,
            multirest_id,
            multirest_kw_id,
            time_kw_id,
            time_open_id,
            time_plus_id,
            time_slash_id,
            time_close_id,
            time_hidden_id,
            key_hidden_id,
            key_custom_open_id,
            key_custom_close_id,
            volta_open_id,
            volta_comma_id,
            volta_dash_id,
            volta_close_id,
            rep_count_id,
            fret_grid_open_id,
            tempo_eq_open_id,
            harp_pedal_open_id,
            harp_pedal_change_open_id,
            tuning_custom_open_id,
            acc_reg_open_id,
            fb_open_id,
            cadenza_start_id,
            cadenza_stop_id,
            kicks_open_id,
            kicks_close_id,
            incipit_start_id,
            incipit_stop_id,
            caut_id,
            bar_mid_id,
            tup_open_id,
            tup_close_id,
            tuplet_stop_id,
            group_id,
            transpose_id,
            dot_id,
            tie_start_id,
            tie_stop_id,
            hairpin_stop_id,
            cue_id,
            slash_id,
            colon_id,
            digit_ids,
            voice_num,
            tuplet_start_ratio,
            digit_val,
            uint_val,
            dur_rat,
            time_rat,
            alter_semitone,
            step_semi,
            oct_val,
            slur_open_ch,
            slur_close_ch,
            hairpin_open_ch,
            hairpin_close_ch,
            harm_role,
            harm_mod_rank: harm_mod_rank_vec,
            harm_no_ext,
            tempo_role,
            tempo_digit,
            is_lyric_open,
            layer3_onset_num,
            is_lyr_at_tok,
            is_lyr_onset_marker,
            is_staff_def_header_tok,
            is_staff_def_keep,
            is_pickup_short_time,
            is_hairpin_start_legacy,
            lut_dur,
            lut_step,
            lut_oct,
            lut_alters,
            lut_digits,
            lut_nonzero_digits,
            lut_time_den_digits,
            lut_uint_args,
            lut_uint_pos,
            lut_transpose_args,
            lut_group_symbols,
            lut_mid_barlines,
            lut_custom_key,
            lut_fret_grid,
            lut_tempo_eq,
            lut_harp_pedal,
            lut_harp_pedal_change,
            lut_tuning_custom,
            lut_acc_reg,
            lut_fb,
            lut_layer3_body,
            lut_harm_v5,
            lut_tempo_v5,
        }))
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn token(&self, id: usize) -> Option<&str> {
        self.tokens.get(id).map(String::as_str)
    }

    #[inline]
    pub fn id_of(&self, tok: &str) -> Option<usize> {
        self.token_to_id.get(tok).copied()
    }

    #[inline]
    pub fn harm_role(&self, id: usize) -> HarmRole {
        self.harm_role.get(id).copied().unwrap_or(HarmRole::None)
    }

    #[inline]
    pub fn tempo_role(&self, id: usize) -> TempoRole {
        self.tempo_role.get(id).copied().unwrap_or(TempoRole::None)
    }

    #[inline]
    pub fn token_flags(&self, id: usize) -> u64 {
        self.flags.get(id).copied().unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------
// Internal FSA State
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum MusicMode {
    Bound = 0,
    Chord = 1,
    Grace = 2,
    Unpitched = 3,
    Dur = 4,
    Step = 5,
    PitchTail = 6,
    TieStart = 7,
    Rest = 8,
    RestTail = 9,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompMode {
    None,
    TimeNum,
    TimeDen,
    TupletA,
    TupletN,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TupMode {
    A,
    AOrLegacyN,
    NColon,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum HarmState {
    None = 0,
    Start = 1,
    AfterOff = 2,
    AfterRoot = 3,
    AfterRootAcc = 4,
    AfterQual = 5,
    AfterExt = 6,
    AfterMod = 7,
    AfterSlash = 8,
    AfterBassRoot = 9,
    AfterBassAcc = 10,
    Done = 11,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum TempoSubstate {
    None = 0,
    Start = 1,
    Words = 2,
    AfterUnit = 3,
    AfterCa = 4,
    Bpm1 = 5,
    AfterDash = 6,
    Bpm2 = 7,
}

#[derive(Debug, Clone)]
struct MusicState {
    mode: MusicMode,
    comp_mode: CompMode,
    comp_num: u16,
    comp_digits: u8,
    comp_val: u16,

    header_open: bool,
    seg_last: Vec<bool>,
    seg: usize,
    depth: Vec<usize>,
    pending: usize,
    broken: bool,

    run_tok: Option<usize>,
    run_len: usize,
    alter_seen: bool,
    dot_seen: bool,
    opened: BTreeSet<u16>,
    recent: Vec<usize>,

    tsig_rat: Option<Rat>,
    pending_tsig_rat: Option<Rat>,
    tsig_rat_by_staff: BTreeMap<usize, Rat>,
    pending_tsig_rat_by_staff: BTreeMap<usize, Rat>,
    alt_tsig_pair: Option<(Rat, Rat)>,
    alt_parity: usize,
    alt_tsig_pair_by_staff: BTreeMap<usize, (Rat, Rat)>,
    alt_parity_by_staff: BTreeMap<usize, usize>,
    pending_alt_tsig_pair: Option<(Rat, Rat)>,
    pending_alt_tsig_pair_by_staff: BTreeMap<usize, (Rat, Rat)>,

    vcurs_rat: Vec<Rat>,
    vscales: Vec<Vec<(i64, i64)>>,
    vscale_open_rat: Vec<Vec<Rat>>,
    pend_spans: Vec<(i64, i64)>,

    ev_base_rat: Option<Rat>,
    ev_dots: u8,
    ev_chord: bool,
    ev_grace: bool,
    ev_mods: usize,
    ev_alters: usize,
    ev_step: Option<i32>,
    ev_oct: Option<i8>,
    ev_alter: i8,
    ev_tie_start: bool,
    ev_tie_stop: bool,

    chords_on_onset: usize,
    grace_run: usize,
    consec_bar_rest_bars: usize,
    bar_has_pitched: bool,
    bar_has_bar_rest: bool,
    seg_has_bar_rest: bool,
    staves_in_bar: usize,

    dir_run: usize,
    last_dir_tok: Option<usize>,
    midbar_clefs: usize,
    midbar_keys: usize,
    midbar_times: usize,
    voice_switch_run: usize,

    sys_count: usize,
    sys_has_event: bool,
    bars_in_system: usize,
    tokens_in_system: usize,
    tokens_since_bar: usize,

    cur_sys_tokens: Vec<usize>,
    completed_system_hashes: BTreeMap<u64, usize>,
    last_completed_system_hash: Option<u64>,

    cur_bar_tokens: Vec<usize>,
    sys_bar_hashes: Vec<Option<u64>>,
    bar_repeat_forbidden_tok: Option<usize>,
    last_mv_bar_canon: Option<Vec<usize>>,
    mv_bar_consec: usize,
    last_sv_bar_canon: Option<Vec<usize>>,
    sv_bar_consec: usize,
    cur_staff_bar_notes: Vec<usize>,
    staff_bar_history: BTreeMap<usize, Vec<Vec<usize>>>,

    last_was_time: bool,
    consec_time_count: usize,
    bar_has_cue: bool,

    header_clefs: usize,
    header_keys: usize,
    header_times: usize,
    first_sys_staves: usize,
    cur_hdr_tuple: Option<[Option<usize>; 3]>,
    completed_hdr_tuples: Vec<[Option<usize>; 3]>,

    in_hairpin: bool,
    onset_pitches: BTreeSet<(i32, i8, i8)>,
    onset_last_midi: Option<i32>,
    open_ties: BTreeMap<usize, BTreeSet<(i32, i8, i8)>>,
    tie_stop_mismatch_count: usize,
}

impl MusicState {
    fn new() -> Self {
        Self {
            mode: MusicMode::Bound,
            comp_mode: CompMode::None,
            comp_num: 0,
            comp_digits: 0,
            comp_val: 0,
            header_open: true,
            seg_last: vec![false],
            seg: 0,
            depth: vec![0],
            pending: 0,
            broken: false,
            run_tok: None,
            run_len: 0,
            alter_seen: false,
            dot_seen: false,
            opened: BTreeSet::new(),
            recent: Vec::new(),
            tsig_rat: None,
            pending_tsig_rat: None,
            tsig_rat_by_staff: BTreeMap::new(),
            pending_tsig_rat_by_staff: BTreeMap::new(),
            alt_tsig_pair: None,
            alt_parity: 0,
            alt_tsig_pair_by_staff: BTreeMap::new(),
            alt_parity_by_staff: BTreeMap::new(),
            pending_alt_tsig_pair: None,
            pending_alt_tsig_pair_by_staff: BTreeMap::new(),
            vcurs_rat: vec![Rat::ZERO],
            vscales: vec![Vec::new()],
            vscale_open_rat: vec![Vec::new()],
            pend_spans: Vec::new(),
            ev_base_rat: None,
            ev_dots: 0,
            ev_chord: false,
            ev_grace: false,
            ev_mods: 0,
            ev_alters: 0,
            ev_step: None,
            ev_oct: None,
            ev_alter: 0,
            ev_tie_start: false,
            ev_tie_stop: false,
            chords_on_onset: 0,
            grace_run: 0,
            consec_bar_rest_bars: 0,
            bar_has_pitched: false,
            bar_has_bar_rest: false,
            seg_has_bar_rest: false,
            staves_in_bar: 0,
            dir_run: 0,
            last_dir_tok: None,
            midbar_clefs: 0,
            midbar_keys: 0,
            midbar_times: 0,
            voice_switch_run: 0,
            sys_count: 0,
            sys_has_event: false,
            bars_in_system: 0,
            tokens_in_system: 0,
            tokens_since_bar: 0,
            cur_sys_tokens: Vec::new(),
            completed_system_hashes: BTreeMap::new(),
            last_completed_system_hash: None,
            cur_bar_tokens: Vec::new(),
            sys_bar_hashes: Vec::new(),
            bar_repeat_forbidden_tok: None,
            last_mv_bar_canon: None,
            mv_bar_consec: 0,
            last_sv_bar_canon: None,
            sv_bar_consec: 0,
            cur_staff_bar_notes: Vec::new(),
            staff_bar_history: BTreeMap::new(),
            last_was_time: false,
            consec_time_count: 0,
            bar_has_cue: false,
            header_clefs: 0,
            header_keys: 0,
            header_times: 0,
            first_sys_staves: 0,
            cur_hdr_tuple: None,
            completed_hdr_tuples: Vec::new(),
            in_hairpin: false,
            onset_pitches: BTreeSet::new(),
            onset_last_midi: None,
            open_ties: BTreeMap::new(),
            tie_stop_mismatch_count: 0,
        }
    }

    #[inline]
    fn has_open_tuplet(&self) -> bool {
        self.pending > 0
            || self.depth.iter().any(|&d| d > 0)
            || !matches!(self.comp_mode, CompMode::None)
                && matches!(self.comp_mode, CompMode::TupletA | CompMode::TupletN)
    }

    fn clear_open_tuplet(&mut self) {
        self.pending = 0;
        self.pend_spans.clear();
        for d in &mut self.depth {
            *d = 0;
        }
        for vs in &mut self.vscales {
            vs.clear();
        }
        for vo in &mut self.vscale_open_rat {
            vo.clear();
        }
    }

    #[inline]
    fn is_safe_span_mode(&self) -> bool {
        self.comp_mode == CompMode::None
            && matches!(
                self.mode,
                MusicMode::Bound | MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            )
    }

    fn reset_event_guards(&mut self) {
        self.dir_run = 0;
        self.last_dir_tok = None;
        self.midbar_clefs = 0;
        self.midbar_keys = 0;
        self.midbar_times = 0;
        self.voice_switch_run = 0;
    }

    fn declared_staff_count(&self) -> usize {
        1usize
            .max(self.first_sys_staves)
            .max(self.header_clefs)
            .max(self.header_keys)
            .max(self.header_times)
            .max(self.staves_in_bar + 1)
    }

    fn max_staff_seps_per_bar(&self, opts: &FsaOptions) -> usize {
        if !opts.enforce_declared_staff_cap {
            return MAX_STAVES_PER_BAR;
        }
        let k = self.declared_staff_count();
        MAX_STAVES_PER_BAR.min(k.saturating_sub(1))
    }

    fn effective_max_tokens_per_bar(&self) -> usize {
        MAX_TOKENS_PER_BAR.max(64 * self.declared_staff_count())
    }

    fn effective_max_tokens_per_system(&self) -> usize {
        MAX_TOKENS_PER_SYSTEM.max(240 * self.declared_staff_count())
    }

    fn sys_is_capped(&self) -> bool {
        self.bars_in_system >= MAX_BARS_PER_SYSTEM
            || self.tokens_in_system >= self.effective_max_tokens_per_system()
    }

    fn header_staff_cap(&self) -> usize {
        self.first_sys_staves.max(MAX_HEADER_STAVES_DEFAULT)
    }

    fn single_staff_hdr_repeat_capped(&self, opts: &FsaOptions) -> bool {
        if opts.pure_cfg_rational || !self.header_open || self.first_sys_staves != 1 {
            return false;
        }
        let total = self.completed_hdr_tuples.len() + usize::from(self.cur_hdr_tuple.is_some());
        if total < SINGLE_STAFF_HEADER_REPEAT_LIMIT {
            return false;
        }
        let mut tail = Vec::with_capacity(SINGLE_STAFF_HEADER_REPEAT_LIMIT);
        if let Some(cur) = self.cur_hdr_tuple {
            let need_prev = SINGLE_STAFF_HEADER_REPEAT_LIMIT - 1;
            let start = self.completed_hdr_tuples.len() - need_prev;
            tail.extend_from_slice(&self.completed_hdr_tuples[start..]);
            tail.push(cur);
        } else {
            let start = self.completed_hdr_tuples.len() - SINGLE_STAFF_HEADER_REPEAT_LIMIT;
            tail.extend_from_slice(&self.completed_hdr_tuples[start..]);
        }
        tail.windows(2).all(|w| w[0] == w[1])
    }

    fn header_clef_ok(&self, opts: &FsaOptions) -> bool {
        if !self.header_open {
            return self.midbar_clefs < 1;
        }
        if self.header_clefs >= self.header_staff_cap() {
            return false;
        }
        !self.single_staff_hdr_repeat_capped(opts)
    }

    fn header_key_ok(&self, opts: &FsaOptions) -> bool {
        if !self.header_open {
            return self.midbar_keys < 1;
        }
        if self.header_keys >= self.header_staff_cap() {
            return false;
        }
        !self.single_staff_hdr_repeat_capped(opts)
    }

    /// Returns `true` iff the token immediately preceding the current position
    /// (accounting for whether the current token has already been pushed to `recent`)
    /// is a key signature declaration that `key-hidden` may modify.
    fn prev_is_key_sig(&self, vocab: &VocabIndex, post_push: bool) -> bool {
        let offset = 1 + usize::from(post_push);
        if self.recent.len() < offset {
            return false;
        }
        let prev = self.recent[self.recent.len() - offset];
        ((vocab.flags[prev] & TF_KEY) != 0 && Some(prev) != vocab.key_hidden_id)
            || Some(prev) == vocab.key_custom_close_id
    }

    fn key_token_allowed(
        &self,
        id: usize,
        vocab: &VocabIndex,
        opts: &FsaOptions,
        post_push: bool,
    ) -> bool {
        if Some(id) == vocab.key_hidden_id && self.prev_is_key_sig(vocab, post_push) {
            return true;
        }
        self.header_key_ok(opts)
    }

    /// In non-strict `pure_cfg_rational` mode, allow repeated `bar-rest` tokens in the
    /// same voice segment while bounded by `beat_limit_rat` (matching `rest` duration rules).
    /// Strict mode, legacy mode, and unbarred meters keep the single `bar-rest` limit.
    fn dup_bar_rest_blocked(&self, opts: &FsaOptions) -> bool {
        if !self.seg_has_bar_rest {
            return false;
        }
        if opts.strict || !opts.pure_cfg_rational {
            return true;
        }
        match self.active_tsig_rat() {
            Some(ts) => self.blocks_duration(ts, opts),
            None => true,
        }
    }

    fn header_time_ok(&self, opts: &FsaOptions) -> bool {
        if self.last_was_time {
            return self.consec_time_count < 2;
        }
        if !self.header_open {
            return self.midbar_times < 1;
        }
        if self.header_times >= self.header_staff_cap() {
            return false;
        }
        !self.single_staff_hdr_repeat_capped(opts)
    }

    fn active_tsig_rat(&self) -> Option<Rat> {
        if let Some(&r) = self.tsig_rat_by_staff.get(&self.staves_in_bar) {
            return Some(r);
        }
        self.tsig_rat
    }

    fn beat_limit_rat(&self, opts: &FsaOptions) -> Option<Rat> {
        let ts = self.active_tsig_rat()?;
        if opts.strict {
            return Some(ts);
        }
        if self.bar_has_cue {
            let scaled = ts.mul(Rat { num: 4, den: 1 });
            let floor = Rat { num: 32, den: 1 };
            Some(if scaled.cmp_rat(floor) >= 0 {
                scaled
            } else {
                floor
            })
        } else {
            let scaled = ts.mul(Rat { num: 5, den: 2 });
            let floor = Rat { num: 8, den: 1 };
            Some(if scaled.cmp_rat(floor) >= 0 {
                scaled
            } else {
                floor
            })
        }
    }

    fn open_scale_rat(&self) -> Rat {
        let mut r = Rat::ONE;
        for &(a, n) in &self.vscales[self.seg] {
            r = r.mul(Rat::new(n, a));
        }
        for &(a, n) in &self.pend_spans {
            r = r.mul(Rat::new(n, a));
        }
        r
    }

    fn drained_scale_rat(&mut self) -> Rat {
        let open_at = self.vcurs_rat[self.seg];
        for span in self.pend_spans.drain(..) {
            self.vscales[self.seg].push(span);
            self.vscale_open_rat[self.seg].push(open_at);
        }
        let mut r = Rat::ONE;
        for &(a, n) in &self.vscales[self.seg] {
            r = r.mul(Rat::new(n, a));
        }
        r
    }

    fn tuplet_open_rat_top(&self) -> Option<Rat> {
        let d = self.depth[self.seg];
        if d == 0 {
            return None;
        }
        // While newly drained tuplets still sit in `pend_spans` awaiting `close_event`
        // (e.g. inside `PitchTail` of the opening grace/note/rest), their open position
        // is the current committed `vcurs_rat[self.seg]`.
        if !self.pend_spans.is_empty() || self.vscale_open_rat[self.seg].len() < d {
            Some(self.vcurs_rat[self.seg])
        } else {
            self.vscale_open_rat[self.seg].last().copied()
        }
    }

    fn can_close_tuplet(&self, opts: &FsaOptions) -> bool {
        if opts.syntax_only {
            return true;
        }
        let Some(open_rat) = self.tuplet_open_rat_top() else {
            return false;
        };
        let cur_used = self.vcurs_rat[self.seg].add(self.pending_value_rat());
        cur_used.cmp_rat(open_rat) > 0
    }

    fn pending_value_rat(&self) -> Rat {
        if self.ev_chord || self.ev_grace {
            return Rat::ZERO;
        }
        match self.ev_base_rat {
            None => Rat::ZERO,
            Some(base) => base
                .mul(Rat::dot_mult(self.ev_dots))
                .mul(self.open_scale_rat()),
        }
    }

    fn header_attr_ok(&self, opts: &FsaOptions) -> bool {
        if !opts.strict || self.header_open {
            return true;
        }
        let cur_used = self.vcurs_rat[self.seg].add(self.pending_value_rat());
        if cur_used.num <= 0 {
            return true;
        }
        if let Some(ts) = self.active_tsig_rat() {
            return cur_used.cmp_ge(ts, opts.pure_cfg_rational);
        }
        false
    }

    fn blocks_duration(&self, base_rat: Rat, opts: &FsaOptions) -> bool {
        if opts.syntax_only {
            return false;
        }
        let Some(limit) = self.beat_limit_rat(opts) else {
            return false;
        };
        let ev_rat = base_rat.mul(self.open_scale_rat());
        if opts.strict {
            if opts.pure_cfg_rational {
                if let Some(ev_ticks) = ev_rat.to_tick_grid() {
                    if ev_ticks <= 0 {
                        return true;
                    }
                } else if ev_rat.num <= 0 {
                    return true;
                }
            } else if ((ev_rat.num as f64 * 480.0) / ev_rat.den as f64).round() <= 0.0 {
                return true;
            }
        }
        let used = self.vcurs_rat[self.seg].add(self.pending_value_rat());
        used.add_cmp_gt(ev_rat, limit, opts.pure_cfg_rational)
    }

    fn dot_ok(&self, opts: &FsaOptions) -> bool {
        if self.ev_dots as usize >= MAX_DOTS_PER_EVENT {
            return false;
        }
        if opts.syntax_only {
            return true;
        }
        let Some(limit) = self.beat_limit_rat(opts) else {
            return true;
        };
        if self.ev_chord || self.ev_grace {
            return true;
        }
        let Some(base) = self.ev_base_rat else {
            return true;
        };
        let val = base
            .mul(Rat::dot_mult(self.ev_dots + 1))
            .mul(self.open_scale_rat());
        !self.vcurs_rat[self.seg].add_cmp_gt(val, limit, opts.pure_cfg_rational)
    }

    fn bar_is_full(&self, opts: &FsaOptions) -> bool {
        if opts.syntax_only {
            return false;
        }
        let Some(limit) = self.beat_limit_rat(opts) else {
            return false;
        };
        let used = self.vcurs_rat[self.seg].add(self.pending_value_rat());
        if opts.strict {
            return used.cmp_ge(limit, opts.pure_cfg_rational);
        }
        let min_ev = Rat { num: 1, den: 32 }.mul(self.open_scale_rat());
        used.add_cmp_gt(min_ev, limit, opts.pure_cfg_rational)
    }

    fn short_pickup_time_ok(&self, vocab: &VocabIndex, opts: &FsaOptions) -> bool {
        if opts.pure_cfg_rational || self.header_open {
            return true;
        }
        if let Some(ts) = self.active_tsig_rat() {
            if ts.cmp_rat(Rat { num: 1, den: 4 }) <= 0 {
                return true;
            }
        }
        if let Some(ts) = self.tsig_rat {
            if ts.cmp_rat(Rat { num: 1, den: 4 }) <= 0 {
                return true;
            }
        }
        for &tid in self.recent.iter().rev() {
            let f = vocab.flags[tid];
            if (f & (TF_CLEF | TF_TAB_CLEF | TF_KEY)) != 0 {
                continue;
            }
            return (f & (TF_BAR_LIKE | TF_BAR_LEFT | TF_STAFF_SEP)) != 0;
        }
        true
    }

    fn grow_seg(&mut self, n: usize) {
        while self.seg_last.len() < n {
            self.seg_last.push(false);
            self.depth.push(0);
            self.vcurs_rat.push(Rat::ZERO);
            self.vscales.push(Vec::new());
            self.vscale_open_rat.push(Vec::new());
        }
    }

    fn drain_tuplets(&mut self) {
        if self.pending > 0 {
            self.depth[self.seg] += self.pending;
            self.pending = 0;
        }
    }

    fn apply_tsig(&mut self, beats_rat: Option<Rat>, is_alt_second: bool) {
        let staff_idx = if self.header_open {
            self.header_times.saturating_sub(1)
        } else {
            self.staves_in_bar
        };
        if is_alt_second {
            if self.vcurs_rat.iter().all(|v| v.num == 0) {
                let first_rat = self
                    .tsig_rat_by_staff
                    .get(&staff_idx)
                    .copied()
                    .or(self.tsig_rat);
                if let (Some(f), Some(b)) = (first_rat, beats_rat) {
                    if f != b {
                        self.alt_tsig_pair = Some((f, b));
                        self.alt_parity = 0;
                        self.alt_tsig_pair_by_staff.insert(staff_idx, (f, b));
                        self.alt_parity_by_staff.insert(staff_idx, 0);
                    }
                }
            } else {
                let first_rat = self
                    .pending_tsig_rat_by_staff
                    .get(&staff_idx)
                    .copied()
                    .or(self.pending_tsig_rat);
                if let (Some(f), Some(b)) = (first_rat, beats_rat) {
                    if f != b {
                        self.pending_alt_tsig_pair = Some((f, b));
                        self.pending_alt_tsig_pair_by_staff
                            .insert(staff_idx, (f, b));
                    }
                }
            }
            return;
        }

        if self.vcurs_rat.iter().all(|v| v.num == 0) {
            self.tsig_rat = beats_rat;
            self.pending_tsig_rat = None;
            self.alt_tsig_pair = None;
            self.alt_parity = 0;
            self.pending_alt_tsig_pair = None;
            if let Some(br) = beats_rat {
                self.tsig_rat_by_staff.insert(staff_idx, br);
                self.pending_tsig_rat_by_staff.remove(&staff_idx);
                self.alt_tsig_pair_by_staff.remove(&staff_idx);
                self.alt_parity_by_staff.remove(&staff_idx);
                self.pending_alt_tsig_pair_by_staff.remove(&staff_idx);
            }
        } else {
            self.pending_tsig_rat = beats_rat;
            self.pending_alt_tsig_pair = None;
            if let Some(br) = beats_rat {
                self.pending_tsig_rat_by_staff.insert(staff_idx, br);
                self.pending_alt_tsig_pair_by_staff.remove(&staff_idx);
            }
        }
    }

    #[inline]
    fn midi_of(step: i32, oct: i8, alter: i8) -> i32 {
        (oct as i32 + 1) * 12 + step + alter as i32
    }

    fn chord_pitch_ok(
        &self,
        step: i32,
        oct: i8,
        alter: i8,
        pitches: &BTreeSet<(i32, i8, i8)>,
        last_midi: Option<i32>,
    ) -> bool {
        let Some(lm) = last_midi else {
            return true;
        };
        if pitches.contains(&(step, oct, alter)) {
            return false;
        }
        Self::midi_of(step, oct, alter) >= lm
    }

    fn chord_oct_ok(
        &self,
        vocab: &VocabIndex,
        step: i32,
        oct: i8,
        pitches: &BTreeSet<(i32, i8, i8)>,
        last_midi: Option<i32>,
    ) -> bool {
        if self.chord_pitch_ok(step, oct, 0, pitches, last_midi) {
            return true;
        }
        for &aid in &vocab.lut_alters {
            if let Some(alt) = vocab.alter_semitone[aid] {
                if self.chord_pitch_ok(step, oct, alt, pitches, last_midi) {
                    return true;
                }
            }
        }
        false
    }

    fn chord_step_ok(
        &self,
        vocab: &VocabIndex,
        step: i32,
        pitches: &BTreeSet<(i32, i8, i8)>,
        last_midi: Option<i32>,
    ) -> bool {
        for &oid in &vocab.lut_oct {
            if let Some(ov) = vocab.oct_val[oid] {
                if self.chord_oct_ok(vocab, step, ov, pitches, last_midi) {
                    return true;
                }
            }
        }
        false
    }

    fn can_extend_chord(&self, vocab: &VocabIndex, opts: &FsaOptions) -> bool {
        if !opts.enforce_chord_order {
            return true;
        }
        let (eff_midi, owned_pitches);
        let eff_pitches = if matches!(self.mode, MusicMode::PitchTail | MusicMode::TieStart)
            && self.ev_step.is_some()
            && self.ev_oct.is_some()
        {
            let cur_pitch = (
                self.ev_step.unwrap_or(0),
                self.ev_oct.unwrap_or(4),
                self.ev_alter,
            );
            eff_midi = Some(Self::midi_of(cur_pitch.0, cur_pitch.1, cur_pitch.2));
            let mut set = if self.ev_chord {
                self.onset_pitches.clone()
            } else {
                BTreeSet::new()
            };
            set.insert(cur_pitch);
            owned_pitches = set;
            &owned_pitches
        } else {
            eff_midi = self.onset_last_midi;
            &self.onset_pitches
        };
        let Some(lm) = eff_midi else {
            return true;
        };
        if lm < 115 {
            return true;
        }
        for &sid in &vocab.lut_step {
            if let Some(step) = vocab.step_semi[sid] {
                if self.chord_step_ok(vocab, step, eff_pitches, Some(lm)) {
                    return true;
                }
            }
        }
        false
    }

    fn close_event(&mut self, placed: bool, opts: &FsaOptions) -> Result<(), String> {
        self.seg_last[self.seg] = placed;
        if placed {
            if let (Some(step), Some(oct)) = (self.ev_step, self.ev_oct) {
                let pitch = (step, oct, self.ev_alter);
                let midi = Self::midi_of(step, oct, self.ev_alter);
                if opts.enforce_chord_order && self.ev_chord {
                    if let Some(lm) = self.onset_last_midi {
                        if midi < lm || self.onset_pitches.contains(&pitch) {
                            return Err(format!(
                                "chord pitch {:?} (midi {}) violates ascending/dedup order (last={})",
                                pitch, midi, lm
                            ));
                        }
                    }
                }
                if self.ev_chord {
                    self.onset_pitches.insert(pitch);
                    self.onset_last_midi = Some(midi);
                } else {
                    self.onset_pitches.clear();
                    self.onset_pitches.insert(pitch);
                    self.onset_last_midi = Some(midi);
                }
                if self.ev_tie_stop {
                    let matched = self
                        .open_ties
                        .get_mut(&self.staves_in_bar)
                        .is_some_and(|s| s.remove(&pitch));
                    if !matched {
                        self.tie_stop_mismatch_count += 1;
                    }
                }
                if self.ev_tie_start {
                    self.open_ties
                        .entry(self.staves_in_bar)
                        .or_default()
                        .insert(pitch);
                }
            }
        }
        if let Some(base_rat) = self.ev_base_rat {
            let scale_rat = self.drained_scale_rat();
            if !self.ev_chord && !self.ev_grace && !opts.syntax_only {
                let val_rat = base_rat.mul(Rat::dot_mult(self.ev_dots)).mul(scale_rat);
                if let Some(limit) = self.beat_limit_rat(opts) {
                    if self.vcurs_rat[self.seg].add_cmp_gt(
                        val_rat,
                        limit,
                        opts.pure_cfg_rational,
                    ) {
                        return Err("duration overshoots bar capacity".to_string());
                    }
                }
                self.vcurs_rat[self.seg] = self.vcurs_rat[self.seg].add(val_rat);
            }
        }
        self.ev_base_rat = None;
        self.ev_dots = 0;
        self.ev_chord = false;
        self.ev_grace = false;
        self.ev_mods = 0;
        self.ev_alters = 0;
        self.ev_step = None;
        self.ev_oct = None;
        self.ev_alter = 0;
        self.ev_tie_start = false;
        self.ev_tie_stop = false;
        Ok(())
    }

    fn close_header_on_measure_start(&mut self) {
        if self.header_open {
            if let Some(hdr) = self.cur_hdr_tuple.take() {
                self.completed_hdr_tuples.push(hdr);
            }
            if self.first_sys_staves == 0 {
                let hdr_staves = self
                    .header_clefs
                    .max(self.header_keys)
                    .max(self.header_times);
                if hdr_staves > 0 {
                    self.first_sys_staves = hdr_staves;
                }
            }
            self.header_open = false;
        }
    }

    fn hash_ids(ids: &[usize]) -> u64 {
        // FNV-1a 64-bit hash (deterministic, zero-dep, WASM-safe).
        let mut h: u64 = 0xcbf29ce484222325;
        for &id in ids {
            let bytes = (id as u64).to_le_bytes();
            for b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    fn canonical_system_ids(&self, vocab: &VocabIndex) -> Vec<usize> {
        self.cur_sys_tokens
            .iter()
            .copied()
            .filter(|&id| (vocab.flags[id] & TF_COSMETIC_SYS) == 0)
            .collect()
    }

    fn is_pure_rest_ids(ids: &[usize], vocab: &VocabIndex) -> bool {
        !ids.iter()
            .any(|&id| (vocab.flags[id] & (TF_STEP | TF_UNPITCHED)) != 0)
    }

    fn is_pure_rest_cycle_pattern(ids: &[usize], vocab: &VocabIndex) -> bool {
        let has_rest = ids
            .iter()
            .any(|&id| (vocab.flags[id] & (TF_BAR_REST | TF_REST)) != 0);
        let has_sep = ids
            .iter()
            .any(|&id| (vocab.flags[id] & (TF_BAR_LIKE | TF_STAFF_SEP)) != 0);
        has_rest && has_sep && Self::is_pure_rest_ids(ids, vocab)
    }

    fn commit_staff_bar_notes(&mut self) {
        let hist = self
            .staff_bar_history
            .entry(self.staves_in_bar)
            .or_default();
        hist.push(std::mem::take(&mut self.cur_staff_bar_notes));
        if hist.len() > STAFF_BAR_HIST_CAP {
            let drop_n = hist.len() - STAFF_BAR_HIST_CAP;
            hist.drain(0..drop_n);
        }
    }

    fn canonicalize_measure_voices(canon: &[usize], vocab: &VocabIndex) -> Vec<usize> {
        let voice_positions: Vec<usize> = canon
            .iter()
            .enumerate()
            .filter_map(|(idx, &id)| {
                if vocab.voice_num[id] > 0 {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        if voice_positions.len() < 2 {
            return canon.to_vec();
        }
        let mut seen = BTreeSet::new();
        let mut prev_vn = 0u16;
        let mut already_canonical = true;
        for &pos in &voice_positions {
            let vn = vocab.voice_num[canon[pos]];
            if !seen.insert(vn) || vn < prev_vn {
                already_canonical = false;
                break;
            }
            prev_vn = vn;
        }
        if already_canonical {
            return canon.to_vec();
        }
        let first_v = voice_positions[0];
        let mut out = canon[..first_v].to_vec();
        let mut runs: Vec<(u16, Vec<usize>)> = Vec::with_capacity(voice_positions.len());
        let mut voice_id_by_num: BTreeMap<u16, usize> = BTreeMap::new();
        for (i, &pos) in voice_positions.iter().enumerate() {
            let end = voice_positions.get(i + 1).copied().unwrap_or(canon.len());
            let vid = canon[pos];
            let vn = vocab.voice_num[vid];
            voice_id_by_num.insert(vn, vid);
            runs.push((vn, canon[pos + 1..end].to_vec()));
        }
        for idx in 0..runs.len().saturating_sub(1) {
            let mut carry = Vec::new();
            while let Some(&last) = runs[idx].1.last() {
                if let Some(tok) = vocab.token(last) {
                    if is_legacy_dyn(tok) {
                        carry.push(runs[idx].1.pop().unwrap());
                        continue;
                    }
                }
                break;
            }
            if !carry.is_empty() {
                carry.reverse();
                carry.extend_from_slice(&runs[idx + 1].1);
                runs[idx + 1].1 = carry;
            }
        }
        let mut grouped: BTreeMap<u16, Vec<usize>> = BTreeMap::new();
        for (vn, seg) in runs {
            grouped.entry(vn).or_default().extend(seg);
        }
        for (vn, seg) in grouped {
            if let Some(&vid) = voice_id_by_num.get(&vn) {
                out.push(vid);
            }
            out.extend(seg);
        }
        out
    }

    fn record_completed_bar(&mut self, vocab: &VocabIndex) {
        if self.cur_bar_tokens.is_empty() || Self::is_pure_rest_ids(&self.cur_bar_tokens, vocab) {
            self.sys_bar_hashes.push(None);
            self.bar_repeat_forbidden_tok = None;
            self.last_mv_bar_canon = None;
            self.mv_bar_consec = 0;
            self.last_sv_bar_canon = None;
            self.sv_bar_consec = 0;
            return;
        }
        let canon: Vec<usize> = self
            .cur_bar_tokens
            .iter()
            .copied()
            .filter(|&id| (vocab.flags[id] & TF_COSMETIC_BAR) == 0)
            .collect();
        if canon.is_empty() {
            self.sys_bar_hashes.push(None);
            self.bar_repeat_forbidden_tok = None;
            self.last_mv_bar_canon = None;
            self.mv_bar_consec = 0;
            self.last_sv_bar_canon = None;
            self.sv_bar_consec = 0;
            return;
        }
        let bh = Self::hash_ids(&canon);
        self.sys_bar_hashes.push(Some(bh));
        let mut consec = 0usize;
        for prev in self.sys_bar_hashes.iter().rev() {
            if *prev == Some(bh) {
                consec += 1;
            } else {
                break;
            }
        }
        let win_start = self
            .sys_bar_hashes
            .len()
            .saturating_sub(BAR_HASH_WINDOW_SIZE);
        let win_count = self.sys_bar_hashes[win_start..]
            .iter()
            .filter(|&&x| x == Some(bh))
            .count();
        if consec >= BAR_HASH_CONSEC_LIMIT || win_count >= BAR_HASH_WINDOW_LIMIT {
            self.bar_repeat_forbidden_tok = Some(canon[0]);
        } else {
            self.bar_repeat_forbidden_tok = None;
        }

        let distinct_voices: BTreeSet<u16> = canon
            .iter()
            .filter_map(|&id| {
                let vn = vocab.voice_num[id];
                if vn > 0 {
                    Some(vn)
                } else {
                    None
                }
            })
            .collect();
        if distinct_voices.len() >= 2 {
            let mv_canon = Self::canonicalize_measure_voices(&canon, vocab);
            if self.last_mv_bar_canon.as_ref() == Some(&mv_canon) {
                self.mv_bar_consec += 1;
            } else {
                self.last_mv_bar_canon = Some(mv_canon);
                self.mv_bar_consec = 1;
            }
            self.last_sv_bar_canon = None;
            self.sv_bar_consec = 0;
        } else {
            self.last_mv_bar_canon = None;
            self.mv_bar_consec = 0;
            if self.last_sv_bar_canon.as_ref() == Some(&canon) {
                self.sv_bar_consec += 1;
            } else {
                self.last_sv_bar_canon = Some(canon);
                self.sv_bar_consec = 1;
            }
        }
    }

    fn cycle_forbidden(&self, vocab: &VocabIndex, opts: &FsaOptions) -> Option<usize> {
        if opts.syntax_only || opts.pure_cfg_rational || self.header_open {
            return None;
        }
        if let Some(ftok) = self.bar_repeat_forbidden_tok {
            if self
                .cur_bar_tokens
                .iter()
                .all(|&id| (vocab.flags[id] & TF_COSMETIC_BAR) != 0)
            {
                return Some(ftok);
            }
        }
        let guard0b_canon = if self.mv_bar_consec >= MULTI_VOICE_BAR_HASH_CONSEC_LIMIT {
            self.last_mv_bar_canon.as_ref().filter(|v| v.len() >= 6)
        } else if self.sv_bar_consec >= SINGLE_VOICE_BAR_HASH_CONSEC_LIMIT {
            self.last_sv_bar_canon.as_ref().filter(|v| v.len() >= 6)
        } else {
            None
        };
        if let Some(canon) = guard0b_canon {
            let cur_non_cos: Vec<usize> = self
                .cur_bar_tokens
                .iter()
                .copied()
                .filter(|&id| (vocab.flags[id] & TF_COSMETIC_BAR) == 0)
                .collect();
            let m = cur_non_cos.len();
            let min_prefix = 6usize.min(canon.len() - 1);
            if m >= min_prefix && m < canon.len() && cur_non_cos == canon[..m] {
                return Some(canon[m]);
            }
        }
        let cur_sn = &self.cur_staff_bar_notes;
        let m_sn = cur_sn.len();
        if m_sn >= 2 {
            if let Some(shist) = self.staff_bar_history.get(&self.staves_in_bar) {
                if shist.len() >= 4 {
                    for pat_n in [2usize, 3, 4] {
                        if shist.len() < 2 * pat_n {
                            continue;
                        }
                        let pat = &shist[shist.len() - pat_n..];
                        let ref_bar = &pat[0];
                        if ref_bar.is_empty() || ref_bar.len() <= m_sn {
                            continue;
                        }
                        if pat.windows(2).all(|w| w[0] == w[1]) {
                            continue;
                        }
                        let prev_pat = &shist[shist.len() - 2 * pat_n..shist.len() - pat_n];
                        if prev_pat == pat && cur_sn.as_slice() == &ref_bar[..m_sn] {
                            return Some(ref_bar[m_sn]);
                        }
                    }
                }
            }
        }

        let r = &self.recent;
        let n = r.len();
        // 1. 8..16 n-gram guard
        for p in 8usize..=16 {
            if n < 3 * p {
                continue;
            }
            if r[n - 1] != r[n - 1 - p] || r[n - p] != r[n - 2 * p] {
                continue;
            }
            let base = &r[n - p..];
            let has_bar = base.iter().any(|&id| (vocab.flags[id] & TF_BAR_LIKE) != 0);
            let req_reps = if has_bar { 3 } else { 8 };
            if n < req_reps * p {
                continue;
            }
            let ok = (1..req_reps).all(|k| &r[n - (k + 1) * p..n - k * p] == base);
            if ok && !Self::is_pure_rest_cycle_pattern(base, vocab) {
                return Some(base[0]);
            }
        }
        // 2. 17..160 bar-containing n-gram guard
        for p in 17usize..=160 {
            if n < 3 * p {
                continue;
            }
            if r[n - 1] != r[n - 1 - p] || r[n - p] != r[n - 2 * p] {
                continue;
            }
            let base = &r[n - p..];
            if !base.iter().any(|&id| (vocab.flags[id] & TF_BAR_LIKE) != 0) {
                continue;
            }
            let ok = (1..3).all(|k| &r[n - (k + 1) * p..n - k * p] == base);
            if ok && !Self::is_pure_rest_cycle_pattern(base, vocab) {
                return Some(base[0]);
            }
        }
        // 3. 1..24 short-period repeat guard (>= 12x)
        for p in 1usize..=24 {
            if n < 12 * p {
                continue;
            }
            if r[n - 1] != r[n - 1 - p] || r[n - p] != r[n - 2 * p] {
                continue;
            }
            let base = &r[n - p..];
            let ok = (1..12).all(|k| &r[n - (k + 1) * p..n - k * p] == base);
            if ok && !Self::is_pure_rest_cycle_pattern(base, vocab) {
                return Some(base[0]);
            }
        }
        None
    }

    fn reset_system(&mut self, vocab: &VocabIndex, syntax_only: bool) {
        if !syntax_only && self.sys_has_event {
            let cur_canon = self.canonical_system_ids(vocab);
            if !cur_canon.is_empty() {
                let h = Self::hash_ids(&cur_canon);
                *self.completed_system_hashes.entry(h).or_insert(0) += 1;
                self.last_completed_system_hash = Some(h);
            }
        }
        self.sys_count += 1;
        self.sys_has_event = false;
        self.bars_in_system = 0;
        self.tokens_in_system = 0;
        self.tokens_since_bar = 0;
        self.cur_sys_tokens.clear();
        self.cur_bar_tokens.clear();
        self.sys_bar_hashes.clear();
        self.bar_repeat_forbidden_tok = None;
        self.last_mv_bar_canon = None;
        self.mv_bar_consec = 0;
        self.last_sv_bar_canon = None;
        self.sv_bar_consec = 0;
        self.cur_staff_bar_notes.clear();
        self.last_was_time = false;
        self.consec_time_count = 0;
        self.bar_has_cue = false;
        self.header_clefs = 0;
        self.header_keys = 0;
        self.header_times = 0;
        self.cur_hdr_tuple = None;
        self.completed_hdr_tuples.clear();
        self.mode = MusicMode::Bound;
        self.comp_mode = CompMode::None;
        self.comp_num = 0;
        self.comp_digits = 0;
        self.comp_val = 0;
        self.header_open = true;
        self.seg_last.clear();
        self.seg_last.push(false);
        self.seg = 0;
        self.depth.clear();
        self.depth.push(0);
        self.pending = 0;
        self.broken = false;
        self.run_tok = None;
        self.run_len = 0;
        self.alter_seen = false;
        self.dot_seen = false;
        self.opened.clear();
        self.vcurs_rat.clear();
        self.vcurs_rat.push(Rat::ZERO);
        self.vscales.clear();
        self.vscales.push(Vec::new());
        self.vscale_open_rat.clear();
        self.vscale_open_rat.push(Vec::new());
        self.pend_spans.clear();
        self.ev_base_rat = None;
        self.ev_dots = 0;
        self.ev_chord = false;
        self.ev_grace = false;
        self.ev_mods = 0;
        self.ev_alters = 0;
        self.ev_step = None;
        self.ev_oct = None;
        self.ev_alter = 0;
        self.ev_tie_start = false;
        self.ev_tie_stop = false;
        self.onset_pitches.clear();
        self.onset_last_midi = None;
        self.chords_on_onset = 0;
        self.grace_run = 0;
        self.bar_has_pitched = false;
        self.bar_has_bar_rest = false;
        self.seg_has_bar_rest = false;
        self.staves_in_bar = 0;
        self.reset_event_guards();
        if !syntax_only {
            if let Some(sys_id) = vocab.sys_id {
                self.recent.push(sys_id);
                if self.recent.len() > RECENT_WINDOW_CAP {
                    let drop_n = self.recent.len() - RECENT_WINDOW_KEEP;
                    self.recent.drain(0..drop_n);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
struct TsigSnap {
    tsig_rat: Option<Rat>,
    pending_tsig_rat: Option<Rat>,
    tsig_rat_by_staff: BTreeMap<usize, Rat>,
    pending_tsig_rat_by_staff: BTreeMap<usize, Rat>,
    alt_tsig_pair: Option<(Rat, Rat)>,
    alt_parity: usize,
    alt_tsig_pair_by_staff: BTreeMap<usize, (Rat, Rat)>,
    alt_parity_by_staff: BTreeMap<usize, usize>,
    pending_alt_tsig_pair: Option<(Rat, Rat)>,
    pending_alt_tsig_pair_by_staff: BTreeMap<usize, (Rat, Rat)>,
}

#[derive(Debug, Clone)]
struct FsaState {
    ms: MusicState,
    pos: usize,
    schema: Option<usize>,

    // Layer 3 text span state
    in_text_span: bool,
    active_text_tag_id: Option<usize>,
    active_text_is_lyr: bool,
    text_span_tokens: usize,
    sys_harm_spans: usize,
    after_final_bar: bool,
    harm_after_final_bar: usize,
    sys_note_count: usize,
    sys_bars_syntax: usize,
    sys_staff_defs: usize,
    sys1_staves: usize,
    sys1_staff_defs: usize,
    sys1_header_clefs: usize,
    max_bar_staves_in_cur_sys: usize,
    staff_def_awaiting_header_tok: bool,
    sys_lyr_toks: Vec<usize>,
    sys_lyr_onset_count: usize,
    sys_lyr_max_onset: isize,

    // Per-staff numbered spanners (slur-1..4 = bits 0..3, hairpin-1..3 = bits 0..2)
    open_slurs_by_staff: BTreeMap<usize, u8>,
    open_hairpins_by_staff: BTreeMap<usize, u8>,
    consec_numbered_spanners: usize,

    // Argument / structural mini-states
    transpose_args_left: u8,
    transpose_opt_oct: bool,
    capo_digits_left: u8,
    multirest_state: u8, // 0=off, 1=need>=1 uint_pos, 2=opt uint_arg
    in_time_expr: bool,
    time_expr_tokens: Vec<usize>,
    tup_mode: Option<TupMode>,
    tup_a_val: u16,
    tup_a_digits: u8,
    tup_second_tok_id: Option<usize>,
    tup_second_val: u16,
    tup_second_is_single_digit: bool,
    tup_n_val: u16,
    tup_n_digits: u8,
    last_was_partial_bar: bool,
    expect_group_symbol: bool,
    expect_part_target: bool,
    in_staff_def: bool,
    in_score_meta: bool,

    // v4 extended mini-states
    in_custom_key: bool,
    expect_mid_barline: bool,
    in_volta_expr: bool,
    volta_expr_tokens: Vec<usize>,
    rep_count_state: u8,
    in_fret_grid: bool,
    in_tempo_eq: bool,
    harp_pedal_left: u8,
    in_cadenza: bool,
    cadenza_saved_tsig: Option<TsigSnap>,
    in_kicks: bool,
    kicks_saved_tsig: Option<TsigSnap>,
    in_harp_pedal_change: bool,
    in_tuning_custom: bool,
    in_acc_reg: bool,
    in_fb: bool,
    in_incipit: bool,
    incipit_saved_music_state: Option<MusicState>,
    tab_staff_header_hint: bool,
    tab_staves: BTreeSet<usize>,
    rest_disp_expect_oct: bool,
    rest_disp_done: bool,
    caut_pending: bool,
    caut_time_expr: bool,
    caut_time_kw: bool,
    caut_tsig_snap: Option<TsigSnap>,

    // v5 sub-FSAs
    harm_state: HarmState,
    harm_qual_no_ext: bool,
    harm_last_mod_rank: u8,
    harm_mod_count: usize,
    tempo_substate: TempoSubstate,
    tempo_word_count: usize,
    tempo_bpm1_val: u16,
    tempo_bpm1_digits: u8,
    tempo_bpm2_val: u16,
    tempo_bpm2_digits: u8,

    // Decoding anti-loop guards
    consec_dir_spans: usize,
    recent_l3_tags: Vec<usize>,
    pending_bar_mid_syntax: bool,
}

impl FsaState {
    fn new() -> Self {
        Self {
            ms: MusicState::new(),
            pos: 0,
            schema: None,
            in_text_span: false,
            active_text_tag_id: None,
            active_text_is_lyr: false,
            text_span_tokens: 0,
            sys_harm_spans: 0,
            after_final_bar: false,
            harm_after_final_bar: 0,
            sys_note_count: 0,
            sys_bars_syntax: 0,
            sys_staff_defs: 0,
            sys1_staves: 0,
            sys1_staff_defs: 0,
            sys1_header_clefs: 0,
            max_bar_staves_in_cur_sys: 1,
            staff_def_awaiting_header_tok: false,
            sys_lyr_toks: Vec::new(),
            sys_lyr_onset_count: 0,
            sys_lyr_max_onset: -1,
            open_slurs_by_staff: BTreeMap::new(),
            open_hairpins_by_staff: BTreeMap::new(),
            consec_numbered_spanners: 0,
            transpose_args_left: 0,
            transpose_opt_oct: false,
            capo_digits_left: 0,
            multirest_state: 0,
            in_time_expr: false,
            time_expr_tokens: Vec::new(),
            tup_mode: None,
            tup_a_val: 0,
            tup_a_digits: 0,
            tup_second_tok_id: None,
            tup_second_val: 0,
            tup_second_is_single_digit: false,
            tup_n_val: 0,
            tup_n_digits: 0,
            last_was_partial_bar: false,
            expect_group_symbol: false,
            expect_part_target: false,
            in_staff_def: false,
            in_score_meta: false,
            in_custom_key: false,
            expect_mid_barline: false,
            in_volta_expr: false,
            volta_expr_tokens: Vec::new(),
            rep_count_state: 0,
            in_fret_grid: false,
            in_tempo_eq: false,
            harp_pedal_left: 0,
            in_cadenza: false,
            cadenza_saved_tsig: None,
            in_kicks: false,
            kicks_saved_tsig: None,
            in_harp_pedal_change: false,
            in_tuning_custom: false,
            in_acc_reg: false,
            in_fb: false,
            in_incipit: false,
            incipit_saved_music_state: None,
            tab_staff_header_hint: false,
            tab_staves: BTreeSet::new(),
            rest_disp_expect_oct: false,
            rest_disp_done: false,
            caut_pending: false,
            caut_time_expr: false,
            caut_time_kw: false,
            caut_tsig_snap: None,
            harm_state: HarmState::None,
            harm_qual_no_ext: false,
            harm_last_mod_rank: 0,
            harm_mod_count: 0,
            tempo_substate: TempoSubstate::None,
            tempo_word_count: 0,
            tempo_bpm1_val: 0,
            tempo_bpm1_digits: 0,
            tempo_bpm2_val: 0,
            tempo_bpm2_digits: 0,
            consec_dir_spans: 0,
            recent_l3_tags: Vec::new(),
            pending_bar_mid_syntax: false,
        }
    }

    fn reset_system_only(&mut self, vocab: &VocabIndex, syntax_only: bool) {
        if self.ms.sys_count == 0 {
            if self.sys_staff_defs > 0 {
                self.sys1_staff_defs = self.sys1_staff_defs.max(self.sys_staff_defs);
            }
            if self.ms.header_clefs > 0 {
                self.sys1_header_clefs = self.sys1_header_clefs.max(self.ms.header_clefs);
            }
            let max_st = self
                .sys1_staves
                .max(self.sys_staff_defs)
                .max(self.ms.first_sys_staves)
                .max(self.ms.header_clefs)
                .max(self.max_bar_staves_in_cur_sys);
            if max_st > 0 {
                self.sys1_staves = max_st;
            }
        }
        self.ms.reset_system(vocab, syntax_only);
        self.in_text_span = false;
        self.active_text_tag_id = None;
        self.active_text_is_lyr = false;
        self.text_span_tokens = 0;
        self.sys_harm_spans = 0;
        self.after_final_bar = false;
        self.harm_after_final_bar = 0;
        self.sys_note_count = 0;
        self.sys_bars_syntax = 0;
        self.sys_staff_defs = 0;
        self.max_bar_staves_in_cur_sys = 1;
        self.staff_def_awaiting_header_tok = false;
        self.sys_lyr_toks.clear();
        self.sys_lyr_onset_count = 0;
        self.sys_lyr_max_onset = -1;
        self.transpose_args_left = 0;
        self.transpose_opt_oct = false;
        self.capo_digits_left = 0;
        self.multirest_state = 0;
        self.in_time_expr = false;
        self.time_expr_tokens.clear();
        self.tup_mode = None;
        self.tup_a_val = 0;
        self.tup_a_digits = 0;
        self.tup_second_tok_id = None;
        self.tup_second_val = 0;
        self.tup_second_is_single_digit = false;
        self.tup_n_val = 0;
        self.tup_n_digits = 0;
        self.last_was_partial_bar = false;
        self.expect_group_symbol = false;
        self.expect_part_target = false;
        self.in_staff_def = false;
        self.in_score_meta = false;
        self.in_custom_key = false;
        self.expect_mid_barline = false;
        self.in_volta_expr = false;
        self.volta_expr_tokens.clear();
        self.rep_count_state = 0;
        self.in_fret_grid = false;
        self.in_tempo_eq = false;
        self.harp_pedal_left = 0;
        self.in_harp_pedal_change = false;
        self.in_tuning_custom = false;
        self.in_acc_reg = false;
        self.in_fb = false;
        self.in_incipit = false;
        self.incipit_saved_music_state = None;
        self.tab_staff_header_hint = false;
        self.rest_disp_expect_oct = false;
        self.rest_disp_done = false;
        self.caut_pending = false;
        self.caut_time_expr = false;
        self.caut_time_kw = false;
        self.caut_tsig_snap = None;
        self.harm_state = HarmState::None;
        self.harm_qual_no_ext = false;
        self.harm_last_mod_rank = 0;
        self.harm_mod_count = 0;
        self.tempo_substate = TempoSubstate::None;
        self.tempo_word_count = 0;
        self.tempo_bpm1_val = 0;
        self.tempo_bpm1_digits = 0;
        self.tempo_bpm2_val = 0;
        self.tempo_bpm2_digits = 0;
        self.consec_numbered_spanners = 0;
        self.consec_dir_spans = 0;
        self.recent_l3_tags.clear();
        self.pending_bar_mid_syntax = false;
    }

    #[inline]
    fn has_active_mini_state(&self) -> bool {
        self.in_text_span
            || self.in_time_expr
            || self.transpose_args_left > 0
            || self.multirest_state == 1
            || self.tup_mode.is_some()
            || self.expect_group_symbol
            || self.expect_part_target
            || self.in_custom_key
            || self.expect_mid_barline
            || self.in_volta_expr
            || self.rep_count_state == 1
            || self.in_fret_grid
            || self.in_tempo_eq
            || self.harp_pedal_left > 0
            || self.in_harp_pedal_change
            || self.in_tuning_custom
            || self.in_acc_reg
            || self.in_fb
            || self.in_incipit
            || self.rest_disp_expect_oct
            || self.harm_state != HarmState::None
            || self.tempo_substate != TempoSubstate::None
            || matches!(
                self.ms.comp_mode,
                CompMode::TimeNum | CompMode::TimeDen | CompMode::TupletA | CompMode::TupletN
            )
    }

    #[inline]
    fn has_open_tuplet(&self) -> bool {
        self.ms.has_open_tuplet() || self.tup_mode.is_some()
    }

    fn declared_staves(&self) -> usize {
        if self.sys_staff_defs > 0 {
            self.sys_staff_defs
        } else if self.ms.header_clefs >= 2 {
            self.ms.header_clefs
        } else if self.ms.sys_count > 0 {
            if self.sys1_staff_defs > 0 {
                self.sys1_staff_defs
            } else if self.sys1_header_clefs >= 2 {
                self.sys1_header_clefs
            } else {
                0
            }
        } else {
            0
        }
    }

    fn effective_max_staff_seps(&self, opts: &FsaOptions) -> usize {
        let decl = self.declared_staves();
        let cap_limit = if opts.syntax_only {
            MAX_STAVES_SYNTAX_ONLY
        } else {
            MAX_STAVES_PER_BAR
        };
        if decl > 0 {
            cap_limit.min(decl.saturating_sub(1))
        } else if opts.syntax_only {
            MAX_STAVES_SYNTAX_ONLY.saturating_sub(1)
        } else {
            self.ms.max_staff_seps_per_bar(opts)
        }
    }

    fn snapshot_tsig(&self) -> TsigSnap {
        TsigSnap {
            tsig_rat: self.ms.tsig_rat,
            pending_tsig_rat: self.ms.pending_tsig_rat,
            tsig_rat_by_staff: self.ms.tsig_rat_by_staff.clone(),
            pending_tsig_rat_by_staff: self.ms.pending_tsig_rat_by_staff.clone(),
            alt_tsig_pair: self.ms.alt_tsig_pair,
            alt_parity: self.ms.alt_parity,
            alt_tsig_pair_by_staff: self.ms.alt_tsig_pair_by_staff.clone(),
            alt_parity_by_staff: self.ms.alt_parity_by_staff.clone(),
            pending_alt_tsig_pair: self.ms.pending_alt_tsig_pair,
            pending_alt_tsig_pair_by_staff: self.ms.pending_alt_tsig_pair_by_staff.clone(),
        }
    }

    fn restore_tsig_exact(&mut self, snap: TsigSnap) {
        self.ms.tsig_rat = snap.tsig_rat;
        self.ms.pending_tsig_rat = snap.pending_tsig_rat;
        self.ms.tsig_rat_by_staff = snap.tsig_rat_by_staff;
        self.ms.pending_tsig_rat_by_staff = snap.pending_tsig_rat_by_staff;
        self.ms.alt_tsig_pair = snap.alt_tsig_pair;
        self.ms.alt_parity = snap.alt_parity;
        self.ms.alt_tsig_pair_by_staff = snap.alt_tsig_pair_by_staff;
        self.ms.alt_parity_by_staff = snap.alt_parity_by_staff;
        self.ms.pending_alt_tsig_pair = snap.pending_alt_tsig_pair;
        self.ms.pending_alt_tsig_pair_by_staff = snap.pending_alt_tsig_pair_by_staff;
    }

    fn suspend_tsig(&mut self) -> TsigSnap {
        let snap = self.snapshot_tsig();
        self.ms.tsig_rat = None;
        self.ms.pending_tsig_rat = None;
        self.ms.tsig_rat_by_staff.clear();
        self.ms.pending_tsig_rat_by_staff.clear();
        self.ms.alt_tsig_pair = None;
        self.ms.alt_parity = 0;
        self.ms.alt_tsig_pair_by_staff.clear();
        self.ms.alt_parity_by_staff.clear();
        self.ms.pending_alt_tsig_pair = None;
        self.ms.pending_alt_tsig_pair_by_staff.clear();
        snap
    }

    fn restore_tsig(&mut self, snap: TsigSnap) {
        if self.ms.tsig_rat.is_some() || !self.ms.tsig_rat_by_staff.is_empty() {
            return;
        }
        let at_bar_start = self.ms.vcurs_rat.iter().all(|v| v.num == 0);
        if snap.tsig_rat.is_some() {
            self.ms.apply_tsig(snap.tsig_rat, false);
        } else if snap.pending_tsig_rat.is_some() {
            self.ms.pending_tsig_rat = snap.pending_tsig_rat;
        }
        if !snap.tsig_rat_by_staff.is_empty() {
            if at_bar_start {
                self.ms.tsig_rat_by_staff.extend(snap.tsig_rat_by_staff);
            } else {
                self.ms
                    .pending_tsig_rat_by_staff
                    .extend(snap.tsig_rat_by_staff);
            }
        }
        if !snap.pending_tsig_rat_by_staff.is_empty()
            && self.ms.pending_tsig_rat_by_staff.is_empty()
        {
            self.ms
                .pending_tsig_rat_by_staff
                .extend(snap.pending_tsig_rat_by_staff);
        }
        if snap.pending_alt_tsig_pair.is_some() && self.ms.pending_alt_tsig_pair.is_none() {
            self.ms.pending_alt_tsig_pair = snap.pending_alt_tsig_pair;
        }
        if snap.alt_tsig_pair.is_some() {
            if at_bar_start {
                self.ms.alt_tsig_pair = snap.alt_tsig_pair;
                self.ms.alt_parity = snap.alt_parity;
            } else if self.ms.pending_alt_tsig_pair.is_none() {
                self.ms.pending_alt_tsig_pair = snap.alt_tsig_pair;
            }
        }
        if !snap.pending_alt_tsig_pair_by_staff.is_empty() {
            for (s_idx, pair) in snap.pending_alt_tsig_pair_by_staff {
                self.ms
                    .pending_alt_tsig_pair_by_staff
                    .entry(s_idx)
                    .or_insert(pair);
            }
        }
        if !snap.alt_tsig_pair_by_staff.is_empty() {
            if at_bar_start {
                self.ms
                    .alt_tsig_pair_by_staff
                    .extend(snap.alt_tsig_pair_by_staff);
                self.ms.alt_parity_by_staff.extend(snap.alt_parity_by_staff);
            } else {
                for (s_idx, pair) in snap.alt_tsig_pair_by_staff {
                    self.ms
                        .pending_alt_tsig_pair_by_staff
                        .entry(s_idx)
                        .or_insert(pair);
                }
            }
        }
    }

    fn record_ext_step(&mut self, id: usize, syntax_only: bool) {
        self.ms.tokens_in_system += 1;
        self.ms.tokens_since_bar += 1;
        if !syntax_only {
            self.ms.recent.push(id);
            if self.ms.recent.len() > RECENT_WINDOW_CAP {
                let drop_n = self.ms.recent.len() - RECENT_WINDOW_KEEP;
                self.ms.recent.drain(0..drop_n);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// BekernFsa
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
struct LegalSignal {
    last_legal_count: AtomicUsize,
    had_zero_legal_continuations: AtomicBool,
}

impl Clone for LegalSignal {
    fn clone(&self) -> Self {
        Self {
            last_legal_count: AtomicUsize::new(self.last_legal_count.load(Ordering::Relaxed)),
            had_zero_legal_continuations: AtomicBool::new(
                self.had_zero_legal_continuations.load(Ordering::Relaxed),
            ),
        }
    }
}

impl LegalSignal {
    #[inline]
    fn set(&self, legal_count: usize, had_zero: bool) {
        self.last_legal_count.store(legal_count, Ordering::Relaxed);
        self.had_zero_legal_continuations
            .store(had_zero, Ordering::Relaxed);
    }

    #[inline]
    fn last_legal_count(&self) -> usize {
        self.last_legal_count.load(Ordering::Relaxed)
    }

    #[inline]
    fn had_zero(&self) -> bool {
        self.had_zero_legal_continuations.load(Ordering::Relaxed)
    }
}

/// Incremental constrained-decoding FSA unifying Python & TypeScript beKern v3/v4/v5.
#[derive(Debug, Clone)]
pub struct BekernFsa {
    vocab: Arc<VocabIndex>,
    opts: FsaOptions,
    state: FsaState,
    legal_signal: LegalSignal,
}

impl BekernFsa {
    pub fn new(vocab: Arc<VocabIndex>, mut opts: FsaOptions) -> Self {
        if opts.max_tuplet_depth == 0 {
            opts.max_tuplet_depth = 1;
        }
        if opts.pure_cfg_rational {
            opts.syntax_only = false;
        }
        Self {
            vocab,
            opts,
            state: FsaState::new(),
            legal_signal: LegalSignal::default(),
        }
    }

    #[inline]
    pub fn vocab(&self) -> &Arc<VocabIndex> {
        &self.vocab
    }

    #[inline]
    pub fn options(&self) -> &FsaOptions {
        &self.opts
    }

    #[inline]
    pub fn last_legal_count(&self) -> usize {
        self.legal_signal.last_legal_count()
    }

    #[inline]
    pub fn had_zero_legal_continuations(&self) -> bool {
        self.legal_signal.had_zero()
    }

    pub fn reset(&mut self) {
        self.state = FsaState::new();
        self.legal_signal.set(0, false);
    }

    pub fn reset_system(&mut self) {
        self.state
            .reset_system_only(&self.vocab, self.opts.syntax_only);
        self.legal_signal.set(0, false);
    }

    #[inline]
    pub fn pos(&self) -> usize {
        self.state.pos
    }

    #[inline]
    pub fn header_open(&self) -> bool {
        self.state.ms.header_open
    }

    #[inline]
    pub fn in_text_span(&self) -> bool {
        self.state.in_text_span
    }

    #[inline]
    pub fn in_staff_def(&self) -> bool {
        self.state.in_staff_def
    }

    #[inline]
    pub fn after_final_bar(&self) -> bool {
        self.state.after_final_bar
    }

    #[inline]
    pub fn active_text_tag(&self) -> Option<&str> {
        self.state
            .active_text_tag_id
            .and_then(|id| self.vocab.token(id))
    }

    #[inline]
    pub fn sys_note_count(&self) -> usize {
        self.state.sys_note_count
    }

    #[inline]
    pub fn sys_bars(&self) -> usize {
        if self.opts.syntax_only {
            self.state.sys_bars_syntax
        } else {
            self.state.ms.bars_in_system
        }
    }

    #[inline]
    pub fn staves_in_bar(&self) -> usize {
        self.state.ms.staves_in_bar
    }

    #[inline]
    pub fn has_open_tuplet(&self) -> bool {
        self.state.has_open_tuplet()
    }

    pub fn cycle_forbidden(&self) -> Option<&str> {
        self.state
            .ms
            .cycle_forbidden(&self.vocab, &self.opts)
            .and_then(|id| self.vocab.token(id))
    }

    #[inline]
    fn current_staff_idx(&self) -> usize {
        if self.state.ms.header_open {
            self.state.sys_staff_defs.saturating_sub(1)
        } else {
            self.state.ms.staves_in_bar
        }
    }

    #[inline]
    fn current_staff_is_tab(&self) -> bool {
        self.state.tab_staves.contains(&self.current_staff_idx())
    }

    #[inline]
    fn tab_clef_allowed(&self) -> bool {
        self.opts.allow_percussion_tab
            || self.state.tab_staff_header_hint
            || self.current_staff_is_tab()
    }

    #[inline]
    fn tab_note_delegate_allowed(&self, f: u64, tok: &str) -> bool {
        (f & TF_PERC_TAB_DELEGATE) != 0
            && (self.opts.allow_percussion_tab
                || (self.current_staff_is_tab() && is_tab_note_delegate(tok)))
    }

    pub fn can_emit_sys(&self) -> bool {
        if self.state.has_active_mini_state() {
            return false;
        }
        if !self.state.ms.is_safe_span_mode() {
            return false;
        }
        if !self.opts.pure_cfg_rational && self.state.ms.sys_count >= MAX_SYSTEMS - 1 {
            return false;
        }
        if self.state.has_open_tuplet() || self.state.in_text_span {
            return false;
        }
        if self.opts.syntax_only {
            return true;
        }
        if !self.state.ms.sys_has_event {
            return false;
        }
        if self.opts.pure_cfg_rational {
            return true;
        }
        let canon = self.state.ms.canonical_system_ids(&self.vocab);
        if canon.is_empty() {
            return false;
        }
        let h = MusicState::hash_ids(&canon);
        if self.state.ms.last_completed_system_hash == Some(h) {
            return false;
        }
        if self
            .state
            .ms
            .completed_system_hashes
            .get(&h)
            .copied()
            .unwrap_or(0)
            >= 2
        {
            return false;
        }
        true
    }

    pub fn can_emit_eos(&self, cur_len: Option<usize>, max_len: Option<usize>) -> bool {
        if self.state.has_active_mini_state() {
            return false;
        }
        if self.state.has_open_tuplet() || self.state.in_text_span {
            return false;
        }
        if let (Some(cl), Some(ml)) = (cur_len, max_len) {
            if cl >= ml {
                return true;
            }
        }
        if self.state.last_was_partial_bar {
            return true;
        }
        if self.opts.syntax_only {
            return self.state.ms.is_safe_span_mode();
        }
        if !self.opts.pure_cfg_rational && self.state.ms.sys_count + 1 >= MAX_SYSTEMS {
            return true;
        }
        if !self.opts.pure_cfg_rational && self.state.ms.sys_is_capped() {
            return true;
        }
        self.state.ms.sys_has_event
    }

    pub fn state_summary(&self) -> FsaStateSummary {
        let staff = self.state.ms.staves_in_bar;
        let open_slur_mask = self
            .state
            .open_slurs_by_staff
            .get(&staff)
            .copied()
            .unwrap_or(0);
        let open_hairpin_mask = self
            .state
            .open_hairpins_by_staff
            .get(&staff)
            .copied()
            .unwrap_or(0);
        let active_staff_spanners = ((open_hairpin_mask as u16) << 4) | (open_slur_mask as u16);

        FsaStateSummary {
            mode: self.state.ms.mode as u8,
            header_open: u8::from(self.state.ms.header_open),
            in_text_span: u8::from(self.state.in_text_span),
            in_staff_def: u8::from(self.state.in_staff_def),
            has_open_tuplet: u8::from(self.has_open_tuplet()),
            harm_state: self.state.harm_state as u8,
            tempo_substate: self.state.tempo_substate as u8,
            after_final_bar: u8::from(self.state.after_final_bar),
            can_emit_sys: u8::from(self.can_emit_sys()),
            can_emit_eos: u8::from(self.can_emit_eos(None, None)),
            broken: u8::from(self.state.ms.broken),
            _pad: 0,
            pos: self.state.pos as u32,
            sys_count: self.state.ms.sys_count as u32,
            bars_in_system: self.sys_bars() as u32,
            staves_in_bar: staff as u32,
            sys_note_count: self.state.sys_note_count as u32,
            text_span_tokens: self.state.text_span_tokens as u32,
            consec_dir_spans: self.state.consec_dir_spans as u32,
            active_staff_spanners,
            open_slur_mask,
            open_hairpin_mask,
        }
    }

    // -----------------------------------------------------------------------
    // Helper predicates
    // -----------------------------------------------------------------------

    fn sys_lyr_should_force_close(&self) -> bool {
        if self.opts.pure_cfg_rational || !self.state.active_text_is_lyr {
            return false;
        }
        let onset_cap = 40isize.max(2 * (self.state.sys_note_count as isize));
        if self.state.sys_lyr_max_onset >= onset_cap
            || (self.state.sys_lyr_onset_count as isize) >= onset_cap
        {
            return true;
        }
        let non_idx: Vec<usize> = self
            .state
            .sys_lyr_toks
            .iter()
            .copied()
            .filter(|&id| !self.vocab.is_lyr_at_tok[id])
            .collect();
        let m = non_idx.len();
        for n in [2usize, 3, 4] {
            if m >= 3 * n {
                let tail = &non_idx[m - n..];
                if tail == &non_idx[m - 2 * n..m - n] && tail == &non_idx[m - 3 * n..m - 2 * n] {
                    return true;
                }
            }
        }
        false
    }

    fn harm_allowed_now(&self) -> Result<(), String> {
        if self.vocab.is_v5 && !self.opts.allow_legacy_harm {
            return Err(
                "legacy <harm> span is forbidden in beKern v5; use inline <harm-open>..<harm-close>"
                    .to_string(),
            );
        }
        if self.opts.pure_cfg_rational {
            return Ok(());
        }
        let sb = self.sys_bars();
        if self.state.sys_note_count == 0 && sb == 0 {
            return Err("<harm> forbidden when sys_note_count == 0 and sys_bars == 0".to_string());
        }
        let max_sys_harm = 8usize.max(4 * sb.max(1));
        if self.state.sys_harm_spans >= max_sys_harm {
            return Err(format!(
                "<harm> spans ({}) reached system capacity {}",
                self.state.sys_harm_spans, max_sys_harm
            ));
        }
        if self.state.after_final_bar {
            let max_after = max_sys_harm.min(2 * sb.max(1));
            if self.state.harm_after_final_bar >= max_after {
                return Err(format!(
                    "<harm> spans after bar-light-heavy ({}) reached capacity {}",
                    self.state.harm_after_final_bar, max_after
                ));
            }
        }
        Ok(())
    }

    fn staff_def_allowed_now(&self) -> Result<(), String> {
        if !self.state.ms.header_open || self.state.in_score_meta {
            return Err("<staff-def> only permitted when header_open is true".to_string());
        }
        if self.state.staff_def_awaiting_header_tok {
            return Err("consecutive bare <staff-def> forbidden before header token".to_string());
        }
        if !self.opts.pure_cfg_rational && self.state.sys_staff_defs >= MAX_STAVES_SYNTAX_ONLY {
            return Err(format!(
                "<staff-def> count ({}) reached MAX_STAVES_SYNTAX_ONLY={}",
                self.state.sys_staff_defs, MAX_STAVES_SYNTAX_ONLY
            ));
        }
        Ok(())
    }

    fn part_allowed_now(&self) -> Result<(), String> {
        if !self.state.ms.header_open || self.state.in_score_meta {
            return Err("<part> only permitted when header_open is true".to_string());
        }
        if self.state.expect_part_target {
            return Err(
                "consecutive bare <part> forbidden before <staff-def> or <part_name>".to_string(),
            );
        }
        if !self.opts.pure_cfg_rational
            && !self.state.staff_def_awaiting_header_tok
            && self.state.sys_staff_defs >= MAX_STAVES_SYNTAX_ONLY
        {
            return Err(format!(
                "<part> disallowed after sys_staff_defs ({}) reached MAX_STAVES_SYNTAX_ONLY={}",
                self.state.sys_staff_defs, MAX_STAVES_SYNTAX_ONLY
            ));
        }
        Ok(())
    }

    fn v5_header_ok(&self) -> bool {
        if self.state.in_staff_def || self.state.staff_def_awaiting_header_tok {
            return false;
        }
        let is_schema_full =
            self.state.schema.and_then(|id| self.vocab.token(id)) == Some("<schema:full>");
        if is_schema_full && self.state.ms.header_open && self.state.ms.sys_count == 0 {
            return self.state.sys_staff_defs > 0 || self.state.ms.header_clefs > 0;
        }
        true
    }

    fn attr_ok(&self) -> bool {
        if self.opts.syntax_only {
            return true;
        }
        self.state.ms.header_attr_ok(&self.opts)
            || self.state.in_cadenza
            || self.state.in_incipit
            || (self.state.ms.active_tsig_rat().is_none()
                && self.state.ms.pending_tsig_rat.is_some())
    }

    fn in_full_header(&self) -> bool {
        let is_schema_full =
            self.state.schema.and_then(|id| self.vocab.token(id)) == Some("<schema:full>");
        self.state.in_staff_def || (is_schema_full && self.state.ms.header_open)
    }

    fn parse_time_expr_rat(&self, expr_ids: &[usize]) -> Option<Rat> {
        let time_plus = self.vocab.time_plus_id;
        let time_slash = self.vocab.time_slash_id;
        if expr_ids.is_empty() || time_slash.is_none_or(|sid| !expr_ids.contains(&sid)) {
            return None;
        }
        let parse_uint_group = |toks: &[usize]| -> Option<i64> {
            if toks.is_empty() {
                return None;
            }
            let mut val: i64 = 0;
            let mut have = false;
            for &id in toks {
                let s = self.vocab.token(id)?;
                if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
                    let iv: i64 = s.parse().ok()?;
                    if s.len() == 1 && have {
                        val = val.checked_mul(10)?.checked_add(iv)?;
                    } else if !have {
                        val = iv;
                        have = true;
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            }
            if have && val > 0 {
                Some(val)
            } else {
                None
            }
        };

        let mut groups: Vec<&[usize]> = Vec::new();
        let mut start = 0usize;
        for (idx, &id) in expr_ids.iter().enumerate() {
            if Some(id) == time_plus {
                if idx == start {
                    return None;
                }
                groups.push(&expr_ids[start..idx]);
                start = idx + 1;
            }
        }
        if start >= expr_ids.len() {
            return None;
        }
        groups.push(&expr_ids[start..]);

        let mut total = Rat::ZERO;
        let mut cur_den: Option<i64> = None;
        for grp in groups.iter().rev() {
            let slash_positions: Vec<usize> = grp
                .iter()
                .enumerate()
                .filter_map(|(i, &id)| {
                    if Some(id) == time_slash {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();
            if slash_positions.len() > 1 {
                return None;
            }
            if let Some(&s_idx) = slash_positions.first() {
                let num_val = parse_uint_group(&grp[..s_idx])?;
                let den_val = parse_uint_group(&grp[s_idx + 1..])?;
                cur_den = Some(den_val);
                let term = Rat::new(num_val.checked_mul(4)?, den_val);
                total = total.add(term);
            } else {
                let den = cur_den?;
                let num_val = parse_uint_group(grp)?;
                let term = Rat::new(num_val.checked_mul(4)?, den);
                total = total.add(term);
            }
        }
        if total.num > 0 {
            Some(total)
        } else {
            None
        }
    }

    fn spanner_allowed_id(&self, id: usize) -> bool {
        let cap_opens = !self.opts.pure_cfg_rational && self.state.consec_numbered_spanners >= 4;
        let staff = self.state.ms.staves_in_bar;
        let open_slurs = self
            .state
            .open_slurs_by_staff
            .get(&staff)
            .copied()
            .unwrap_or(0);
        let open_hp = self
            .state
            .open_hairpins_by_staff
            .get(&staff)
            .copied()
            .unwrap_or(0);

        let sc = self.vocab.slur_open_ch[id];
        if sc > 0 {
            if cap_opens {
                return false;
            }
            return !self.opts.strict || (open_slurs & (1 << (sc - 1))) == 0;
        }
        let scl = self.vocab.slur_close_ch[id];
        if scl > 0 {
            return !self.opts.strict && !cap_opens || (open_slurs & (1 << (scl - 1))) != 0;
        }
        let ho = self.vocab.hairpin_open_ch[id];
        if ho > 0 {
            if cap_opens {
                return false;
            }
            return !self.opts.strict || (open_hp & (1 << (ho - 1))) == 0;
        }
        let hcl = self.vocab.hairpin_close_ch[id];
        if hcl > 0 {
            return !self.opts.strict && !cap_opens || (open_hp & (1 << (hcl - 1))) != 0;
        }
        false
    }

    fn is_numbered_spanner(&self, id: usize) -> bool {
        self.vocab.slur_open_ch[id] > 0
            || self.vocab.slur_close_ch[id] > 0
            || self.vocab.hairpin_open_ch[id] > 0
            || self.vocab.hairpin_close_ch[id] > 0
    }

    fn is_harm_v5_allowed(&self, id: usize) -> bool {
        let r = self.vocab.harm_role[id];
        if r == HarmRole::None {
            return false;
        }
        match self.state.harm_state {
            HarmState::None => false,
            HarmState::Start => matches!(r, HarmRole::Off | HarmRole::Nc | HarmRole::Root),
            HarmState::AfterOff => matches!(r, HarmRole::Nc | HarmRole::Root),
            HarmState::AfterRoot => matches!(r, HarmRole::Acc | HarmRole::Qual),
            HarmState::AfterRootAcc => r == HarmRole::Qual,
            HarmState::AfterQual => {
                (r == HarmRole::Ext && !self.state.harm_qual_no_ext)
                    || matches!(r, HarmRole::Mod | HarmRole::Slash | HarmRole::Close)
            }
            HarmState::AfterExt => {
                matches!(r, HarmRole::Mod | HarmRole::Slash | HarmRole::Close)
            }
            HarmState::AfterMod => {
                (r == HarmRole::Mod
                    && self.state.harm_mod_count < V5_HARM_MAX_MODS
                    && self.vocab.harm_mod_rank[id] > self.state.harm_last_mod_rank)
                    || matches!(r, HarmRole::Slash | HarmRole::Close)
            }
            HarmState::AfterSlash => r == HarmRole::Root,
            HarmState::AfterBassRoot => matches!(r, HarmRole::Acc | HarmRole::Close),
            HarmState::AfterBassAcc | HarmState::Done => r == HarmRole::Close,
        }
    }

    fn is_tempo_v5_allowed(&self, id: usize) -> bool {
        let r = self.vocab.tempo_role[id];
        if r == TempoRole::None {
            return false;
        }
        let dv = self.vocab.tempo_digit[id];
        match self.state.tempo_substate {
            TempoSubstate::None => false,
            TempoSubstate::Start => {
                (!self.opts.ban_v5_tempo_words && r == TempoRole::Word) || r == TempoRole::Unit
            }
            TempoSubstate::Words => {
                (!self.opts.ban_v5_tempo_words
                    && r == TempoRole::Word
                    && self.state.tempo_word_count < V5_TEMPO_MAX_WORDS)
                    || r == TempoRole::Unit
                    || r == TempoRole::Close
            }
            TempoSubstate::AfterUnit => r == TempoRole::Ca || (r == TempoRole::Digit && dv >= 1),
            TempoSubstate::AfterCa => r == TempoRole::Digit && dv >= 1,
            TempoSubstate::Bpm1 => {
                let d = self.state.tempo_bpm1_digits;
                let cur = self.state.tempo_bpm1_val;
                if d == 1 {
                    r == TempoRole::Digit && dv >= 0
                } else if d == 2 {
                    (r == TempoRole::Digit && dv >= 0 && cur * 10 + (dv as u16) <= V5_TEMPO_MAX_BPM)
                        || (r == TempoRole::Dash && cur < V5_TEMPO_MAX_BPM)
                        || r == TempoRole::Close
                } else if d == 3 {
                    (r == TempoRole::Dash && cur < V5_TEMPO_MAX_BPM) || r == TempoRole::Close
                } else {
                    false
                }
            }
            TempoSubstate::AfterDash => {
                if r == TempoRole::Digit && dv >= 1 {
                    let bpm1 = self.state.tempo_bpm1_val;
                    let d_val = dv as u16;
                    let max_2d = d_val * 10 + 9;
                    let max_3d = if d_val * 100 <= V5_TEMPO_MAX_BPM {
                        V5_TEMPO_MAX_BPM.min(d_val * 100 + 99)
                    } else {
                        0
                    };
                    max_2d > bpm1 || max_3d > bpm1
                } else {
                    false
                }
            }
            TempoSubstate::Bpm2 => {
                let bpm1 = self.state.tempo_bpm1_val;
                let d = self.state.tempo_bpm2_digits;
                let cur2 = self.state.tempo_bpm2_val;
                if d == 1 {
                    if r == TempoRole::Digit && dv >= 0 {
                        let v2 = cur2 * 10 + (dv as u16);
                        let can_close_2d = v2 > bpm1;
                        let can_ext_3d =
                            v2 * 10 <= V5_TEMPO_MAX_BPM && V5_TEMPO_MAX_BPM.min(v2 * 10 + 9) > bpm1;
                        can_close_2d || can_ext_3d
                    } else {
                        false
                    }
                } else if d == 2 {
                    (r == TempoRole::Close && cur2 > bpm1)
                        || (r == TempoRole::Digit
                            && dv >= 0
                            && bpm1 < cur2 * 10 + (dv as u16)
                            && cur2 * 10 + (dv as u16) <= V5_TEMPO_MAX_BPM)
                } else if d == 3 {
                    r == TempoRole::Close && cur2 > bpm1
                } else {
                    false
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Step Logic
    // -----------------------------------------------------------------------

    /// Advance the FSA by token ID (atomic rollback on error).
    pub fn step_id(&mut self, id: usize) -> Result<(), String> {
        if id >= self.vocab.len() {
            return Err(format!("unknown bekern token id: {id}"));
        }
        if self.state.ms.broken {
            return Err("broken prefix".to_string());
        }
        let saved = self.state.clone();
        match self.step_id_inner(id) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.state = saved;
                Err(e)
            }
        }
    }

    /// Advance the FSA by token string (atomic rollback on error).
    pub fn step_token(&mut self, tok: &str) -> Result<(), String> {
        let Some(id) = self.vocab.id_of(tok) else {
            return Err(format!("unknown bekern token: {tok:?}"));
        };
        self.step_id(id)
    }

    fn step_id_inner(&mut self, id: usize) -> Result<(), String> {
        let f = self.vocab.flags[id];
        if (f & TF_PROMPT_ONLY) != 0 {
            return Err(format!(
                "prompt-only token {:?} is forbidden in decoder output",
                self.vocab.token(id).unwrap_or("")
            ));
        }
        if (f & TF_SPECIAL) != 0 {
            // <pad> / <bos> are transparent no-ops
            return Ok(());
        }

        self.step_impl(id)?;

        if self.vocab.slur_open_ch[id] > 0 || self.vocab.hairpin_open_ch[id] > 0 {
            self.state.consec_numbered_spanners += 1;
        } else {
            self.state.consec_numbered_spanners = 0;
        }

        if Some(id) != self.vocab.staff_def_id
            && (!self.state.ms.header_open
                || (self.state.staff_def_awaiting_header_tok
                    && self.vocab.is_staff_def_header_tok[id]))
        {
            self.state.staff_def_awaiting_header_tok = false;
        }
        Ok(())
    }

    fn commit_tuplet_ratio(&mut self, actual: u16, normal: u16) -> Result<(), String> {
        if actual == 0 || normal == 0 || actual > MAX_TUPLET_VAL || normal > MAX_TUPLET_VAL {
            return Err(format!("invalid tuplet ratio {actual}:{normal}"));
        }
        if actual == normal {
            return Err(format!("identity tuplet {actual}:{normal} forbidden"));
        }
        self.state.ms.pending += 1;
        self.state
            .ms
            .pend_spans
            .push((actual as i64, normal as i64));
        self.state.ms.comp_mode = CompMode::None;
        self.state.ms.comp_num = 0;
        self.state.ms.comp_digits = 0;
        self.state.ms.comp_val = 0;
        self.state.ms.mode = MusicMode::Bound;
        self.state.tup_mode = None;
        self.state.tup_a_val = 0;
        self.state.tup_a_digits = 0;
        self.state.tup_second_tok_id = None;
        self.state.tup_second_val = 0;
        self.state.tup_second_is_single_digit = false;
        self.state.tup_n_val = 0;
        self.state.tup_n_digits = 0;
        self.state.last_was_partial_bar = false;
        self.state.expect_group_symbol = false;
        self.state.expect_part_target = false;
        self.state.in_staff_def = false;
        Ok(())
    }

    fn step_harm_v5(&mut self, id: usize) -> Result<(), String> {
        let r = self.vocab.harm_role[id];
        if r == HarmRole::None {
            return Err(format!(
                "illegal token {:?} inside <harm-open>..<harm-close>",
                self.vocab.token(id).unwrap_or("")
            ));
        }
        let close_harm = |st: &mut FsaState| {
            st.harm_state = HarmState::None;
            st.harm_qual_no_ext = false;
            st.harm_last_mod_rank = 0;
            st.harm_mod_count = 0;
        };
        match self.state.harm_state {
            HarmState::Start => match r {
                HarmRole::Off => self.state.harm_state = HarmState::AfterOff,
                HarmRole::Nc => self.state.harm_state = HarmState::Done,
                HarmRole::Root => self.state.harm_state = HarmState::AfterRoot,
                _ => return Err("illegal token in harm START".to_string()),
            },
            HarmState::AfterOff => match r {
                HarmRole::Nc => self.state.harm_state = HarmState::Done,
                HarmRole::Root => self.state.harm_state = HarmState::AfterRoot,
                _ => return Err("illegal token in harm AFTER_OFF".to_string()),
            },
            HarmState::AfterRoot => match r {
                HarmRole::Acc => self.state.harm_state = HarmState::AfterRootAcc,
                HarmRole::Qual => {
                    self.state.harm_qual_no_ext = self.vocab.harm_no_ext[id];
                    self.state.harm_state = HarmState::AfterQual;
                }
                _ => return Err("illegal token in harm AFTER_ROOT".to_string()),
            },
            HarmState::AfterRootAcc => {
                if r == HarmRole::Qual {
                    self.state.harm_qual_no_ext = self.vocab.harm_no_ext[id];
                    self.state.harm_state = HarmState::AfterQual;
                } else {
                    return Err("illegal token in harm AFTER_ROOT_ACC".to_string());
                }
            }
            HarmState::AfterQual => match r {
                HarmRole::Ext => {
                    if self.state.harm_qual_no_ext {
                        return Err("harm extension forbidden for quality".to_string());
                    }
                    self.state.harm_state = HarmState::AfterExt;
                }
                HarmRole::Mod => {
                    self.state.harm_last_mod_rank = self.vocab.harm_mod_rank[id];
                    self.state.harm_mod_count = 1;
                    self.state.harm_state = HarmState::AfterMod;
                }
                HarmRole::Slash => self.state.harm_state = HarmState::AfterSlash,
                HarmRole::Close => close_harm(&mut self.state),
                _ => return Err("illegal token in harm AFTER_QUAL".to_string()),
            },
            HarmState::AfterExt => match r {
                HarmRole::Mod => {
                    self.state.harm_last_mod_rank = self.vocab.harm_mod_rank[id];
                    self.state.harm_mod_count = 1;
                    self.state.harm_state = HarmState::AfterMod;
                }
                HarmRole::Slash => self.state.harm_state = HarmState::AfterSlash,
                HarmRole::Close => close_harm(&mut self.state),
                _ => return Err("illegal token in harm AFTER_EXT".to_string()),
            },
            HarmState::AfterMod => match r {
                HarmRole::Mod => {
                    let rank = self.vocab.harm_mod_rank[id];
                    if self.state.harm_mod_count >= V5_HARM_MAX_MODS
                        || rank <= self.state.harm_last_mod_rank
                    {
                        return Err("harmony modifier order or count violated".to_string());
                    }
                    self.state.harm_last_mod_rank = rank;
                    self.state.harm_mod_count += 1;
                }
                HarmRole::Slash => self.state.harm_state = HarmState::AfterSlash,
                HarmRole::Close => close_harm(&mut self.state),
                _ => return Err("illegal token in harm AFTER_MOD".to_string()),
            },
            HarmState::AfterSlash => {
                if r == HarmRole::Root {
                    self.state.harm_state = HarmState::AfterBassRoot;
                } else {
                    return Err("expected bass root after harm-slash".to_string());
                }
            }
            HarmState::AfterBassRoot => match r {
                HarmRole::Acc => self.state.harm_state = HarmState::AfterBassAcc,
                HarmRole::Close => close_harm(&mut self.state),
                _ => return Err("illegal token in harm AFTER_BASS_ROOT".to_string()),
            },
            HarmState::AfterBassAcc | HarmState::Done => {
                if r == HarmRole::Close {
                    close_harm(&mut self.state);
                } else {
                    return Err("expected <harm-close>".to_string());
                }
            }
            HarmState::None => return Err("unexpected harm state NONE".to_string()),
        }
        self.state.record_ext_step(id, self.opts.syntax_only);
        self.state.pos += 1;
        Ok(())
    }

    fn step_tempo_v5(&mut self, id: usize) -> Result<(), String> {
        let r = self.vocab.tempo_role[id];
        if r == TempoRole::None {
            return Err(format!(
                "illegal token {:?} inside <tempo-open>..<tempo-close>",
                self.vocab.token(id).unwrap_or("")
            ));
        }
        let dv = self.vocab.tempo_digit[id];
        let close_tempo = |st: &mut FsaState| {
            st.tempo_substate = TempoSubstate::None;
            st.tempo_word_count = 0;
            st.tempo_bpm1_val = 0;
            st.tempo_bpm1_digits = 0;
            st.tempo_bpm2_val = 0;
            st.tempo_bpm2_digits = 0;
        };
        match self.state.tempo_substate {
            TempoSubstate::Start => match r {
                TempoRole::Word => {
                    if self.opts.ban_v5_tempo_words {
                        return Err(
                            "tempo word token forbidden when ban_v5_tempo_words=true".to_string()
                        );
                    }
                    self.state.tempo_substate = TempoSubstate::Words;
                    self.state.tempo_word_count = 1;
                }
                TempoRole::Unit => self.state.tempo_substate = TempoSubstate::AfterUnit,
                _ => return Err("illegal token in tempo START".to_string()),
            },
            TempoSubstate::Words => match r {
                TempoRole::Word => {
                    if self.opts.ban_v5_tempo_words {
                        return Err(
                            "tempo word token forbidden when ban_v5_tempo_words=true".to_string()
                        );
                    }
                    if self.state.tempo_word_count >= V5_TEMPO_MAX_WORDS {
                        return Err("tempo word count exceeded max".to_string());
                    }
                    self.state.tempo_word_count += 1;
                }
                TempoRole::Unit => self.state.tempo_substate = TempoSubstate::AfterUnit,
                TempoRole::Close => close_tempo(&mut self.state),
                _ => return Err("illegal token in tempo WORDS".to_string()),
            },
            TempoSubstate::AfterUnit => match r {
                TempoRole::Ca => self.state.tempo_substate = TempoSubstate::AfterCa,
                TempoRole::Digit if dv >= 1 => {
                    self.state.tempo_bpm1_val = dv as u16;
                    self.state.tempo_bpm1_digits = 1;
                    self.state.tempo_substate = TempoSubstate::Bpm1;
                }
                _ => return Err("illegal token in tempo AFTER_UNIT".to_string()),
            },
            TempoSubstate::AfterCa => {
                if r == TempoRole::Digit && dv >= 1 {
                    self.state.tempo_bpm1_val = dv as u16;
                    self.state.tempo_bpm1_digits = 1;
                    self.state.tempo_substate = TempoSubstate::Bpm1;
                } else {
                    return Err("illegal token in tempo AFTER_CA".to_string());
                }
            }
            TempoSubstate::Bpm1 => {
                let d = self.state.tempo_bpm1_digits;
                if d == 1 && r == TempoRole::Digit && dv >= 0 {
                    self.state.tempo_bpm1_val = self.state.tempo_bpm1_val * 10 + (dv as u16);
                    self.state.tempo_bpm1_digits = 2;
                } else if d == 2 && r == TempoRole::Digit && dv >= 0 {
                    let cand = self.state.tempo_bpm1_val * 10 + (dv as u16);
                    if cand > V5_TEMPO_MAX_BPM {
                        return Err(format!("BPM {cand} exceeds max {V5_TEMPO_MAX_BPM}"));
                    }
                    self.state.tempo_bpm1_val = cand;
                    self.state.tempo_bpm1_digits = 3;
                } else if (d == 2 || d == 3) && r == TempoRole::Dash {
                    if self.state.tempo_bpm1_val >= V5_TEMPO_MAX_BPM {
                        return Err("cannot start BPM range from max BPM".to_string());
                    }
                    self.state.tempo_bpm2_val = 0;
                    self.state.tempo_bpm2_digits = 0;
                    self.state.tempo_substate = TempoSubstate::AfterDash;
                } else if (d == 2 || d == 3) && r == TempoRole::Close {
                    let bpm1 = self.state.tempo_bpm1_val;
                    if !(V5_TEMPO_MIN_BPM..=V5_TEMPO_MAX_BPM).contains(&bpm1) {
                        return Err(format!("BPM {bpm1} outside valid range"));
                    }
                    close_tempo(&mut self.state);
                } else {
                    return Err("illegal token in tempo BPM1".to_string());
                }
            }
            TempoSubstate::AfterDash => {
                if r == TempoRole::Digit && dv >= 1 {
                    let d_val = dv as u16;
                    let bpm1 = self.state.tempo_bpm1_val;
                    let max_2d = d_val * 10 + 9;
                    let max_3d = if d_val * 100 <= V5_TEMPO_MAX_BPM {
                        V5_TEMPO_MAX_BPM.min(d_val * 100 + 99)
                    } else {
                        0
                    };
                    if max_2d <= bpm1 && max_3d <= bpm1 {
                        return Err("BPM range upper bound cannot exceed lower bound".to_string());
                    }
                    self.state.tempo_bpm2_val = d_val;
                    self.state.tempo_bpm2_digits = 1;
                    self.state.tempo_substate = TempoSubstate::Bpm2;
                } else {
                    return Err("illegal token in tempo AFTER_DASH".to_string());
                }
            }
            TempoSubstate::Bpm2 => {
                let bpm1 = self.state.tempo_bpm1_val;
                let d = self.state.tempo_bpm2_digits;
                if d == 1 && r == TempoRole::Digit && dv >= 0 {
                    let v2 = self.state.tempo_bpm2_val * 10 + (dv as u16);
                    let can_close_2d = v2 > bpm1;
                    let can_ext_3d =
                        v2 * 10 <= V5_TEMPO_MAX_BPM && V5_TEMPO_MAX_BPM.min(v2 * 10 + 9) > bpm1;
                    if !(can_close_2d || can_ext_3d) {
                        return Err("BPM range prefix cannot exceed lower bound".to_string());
                    }
                    self.state.tempo_bpm2_val = v2;
                    self.state.tempo_bpm2_digits = 2;
                } else if d == 2 && r == TempoRole::Digit && dv >= 0 {
                    let v3 = self.state.tempo_bpm2_val * 10 + (dv as u16);
                    if !(bpm1 < v3 && v3 <= V5_TEMPO_MAX_BPM) {
                        return Err("BPM range upper bound invalid".to_string());
                    }
                    self.state.tempo_bpm2_val = v3;
                    self.state.tempo_bpm2_digits = 3;
                } else if (d == 2 || d == 3) && r == TempoRole::Close {
                    let bpm2 = self.state.tempo_bpm2_val;
                    if !(bpm1 < bpm2 && bpm2 <= V5_TEMPO_MAX_BPM) {
                        return Err("BPM range upper bound must exceed lower bound".to_string());
                    }
                    close_tempo(&mut self.state);
                } else {
                    return Err("illegal token in tempo BPM2".to_string());
                }
            }
            TempoSubstate::None => return Err("unexpected tempo state NONE".to_string()),
        }
        self.state.record_ext_step(id, self.opts.syntax_only);
        self.state.pos += 1;
        Ok(())
    }

    fn step_impl(&mut self, id: usize) -> Result<(), String> {
        let vocab = Arc::clone(&self.vocab);
        let tok = vocab.tokens[id].as_str();
        let f = vocab.flags[id];

        if Some(id) != self.vocab.partial_bar_id {
            self.state.last_was_partial_bar = false;
        }
        if self.state.ms.mode != MusicMode::RestTail {
            self.state.rest_disp_done = false;
        }

        let was_caut = self.state.caut_pending;
        if Some(id) != self.vocab.caut_id {
            self.state.caut_pending = false;
        }

        if self.state.caut_time_kw
            && !matches!(
                self.state.ms.comp_mode,
                CompMode::TimeNum | CompMode::TimeDen
            )
        {
            if let Some(snap) = self.state.caut_tsig_snap.take() {
                self.state.restore_tsig_exact(snap);
            }
            self.state.caut_time_kw = false;
        }

        // 0. Active mini-states
        if self.state.expect_group_symbol {
            if (f & TF_GROUP_SYMBOL) == 0 {
                return Err(format!("expected group symbol after <group>, got {tok:?}"));
            }
            self.state.expect_group_symbol = false;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if self.state.expect_part_target {
            if Some(id) != self.vocab.staff_def_id && Some(id) != self.vocab.part_name_id {
                return Err(format!(
                    "expected <staff-def> or <part_name> after <part>, got {tok:?}"
                ));
            }
            self.state.expect_part_target = false;
        }

        if self.state.in_time_expr {
            if Some(id) == self.vocab.time_close_id {
                if self.state.time_expr_tokens.is_empty() {
                    return Err("empty time-open .. time-close expression".to_string());
                }
                let rat = self.parse_time_expr_rat(&self.state.time_expr_tokens);
                if self.opts.strict && rat.is_none() {
                    return Err("invalid time-open expression".to_string());
                }
                if self.state.ms.header_open {
                    let hdr = self
                        .state
                        .ms
                        .cur_hdr_tuple
                        .get_or_insert([None, None, None]);
                    hdr[2] = self.vocab.time_open_id;
                    self.state.ms.header_times += 1;
                } else {
                    self.state.ms.midbar_times += 1;
                }
                if rat.is_some() && !self.state.caut_time_expr {
                    self.state.ms.apply_tsig(rat, false);
                }
                self.state.caut_time_expr = false;
                self.state.ms.last_was_time = true;
                self.state.ms.consec_time_count = 1;
                self.state.in_time_expr = false;
                self.state.time_expr_tokens.clear();
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            let is_plus = Some(id) == self.vocab.time_plus_id;
            let is_slash = Some(id) == self.vocab.time_slash_id;
            if is_plus || is_slash || (f & TF_UINT_ARG) != 0 {
                if self.opts.strict {
                    if (is_plus || is_slash)
                        && self.state.time_expr_tokens.last().is_none_or(|&last| {
                            Some(last) == self.vocab.time_plus_id
                                || Some(last) == self.vocab.time_slash_id
                        })
                    {
                        return Err(format!("unexpected {tok:?} in time expression"));
                    }
                    if is_slash {
                        let last_plus = self
                            .state
                            .time_expr_tokens
                            .iter()
                            .rposition(|&x| Some(x) == self.vocab.time_plus_id);
                        let seg_start = last_plus.map_or(0, |p| p + 1);
                        if self.state.time_expr_tokens[seg_start..]
                            .iter()
                            .any(|&x| Some(x) == self.vocab.time_slash_id)
                        {
                            return Err(
                                "duplicate time-slash in time expression segment".to_string()
                            );
                        }
                    }
                }
                self.state.time_expr_tokens.push(id);
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!(
                "illegal token {tok:?} inside time-open .. time-close"
            ));
        }

        if self.state.expect_mid_barline {
            if (f & (TF_BAR_LIKE | TF_BAR_LEFT)) == 0 {
                return Err(format!(
                    "expected barline token after <bar-mid>, got {tok:?}"
                ));
            }
            self.state.expect_mid_barline = false;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if self.state.in_custom_key {
            if Some(id) == self.vocab.key_custom_close_id {
                self.state.in_custom_key = false;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if is_custom_key_body(tok) {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!(
                "illegal token {tok:?} inside key-custom-open .. key-custom-close"
            ));
        }

        if self.state.in_volta_expr {
            if Some(id) == self.vocab.volta_close_id {
                if self.state.volta_expr_tokens.last().is_none_or(|&last| {
                    Some(last) == self.vocab.volta_comma_id
                        || Some(last) == self.vocab.volta_dash_id
                }) {
                    return Err("unexpected volta-close".to_string());
                }
                self.state.in_volta_expr = false;
                self.state.volta_expr_tokens.clear();
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if Some(id) == self.vocab.volta_comma_id {
                if self.state.volta_expr_tokens.last().is_none_or(|&last| {
                    Some(last) == self.vocab.volta_comma_id
                        || Some(last) == self.vocab.volta_dash_id
                }) {
                    return Err("unexpected volta-comma".to_string());
                }
                self.state.volta_expr_tokens.push(id);
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if Some(id) == self.vocab.volta_dash_id {
                if self.state.volta_expr_tokens.last().is_none_or(|&last| {
                    Some(last) == self.vocab.volta_comma_id
                        || Some(last) == self.vocab.volta_dash_id
                }) {
                    return Err("unexpected volta-dash".to_string());
                }
                let last_comma = self
                    .state
                    .volta_expr_tokens
                    .iter()
                    .rposition(|&x| Some(x) == self.vocab.volta_comma_id);
                let seg_start = last_comma.map_or(0, |p| p + 1);
                if self.state.volta_expr_tokens[seg_start..]
                    .iter()
                    .any(|&x| Some(x) == self.vocab.volta_dash_id)
                {
                    return Err("duplicate volta-dash in segment".to_string());
                }
                self.state.volta_expr_tokens.push(id);
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if (f & TF_UINT_ARG) != 0 {
                let need_pos = self.state.volta_expr_tokens.last().is_none_or(|&last| {
                    Some(last) == self.vocab.volta_comma_id
                        || Some(last) == self.vocab.volta_dash_id
                });
                if need_pos && (f & TF_UINT_POS) == 0 {
                    return Err(format!(
                        "expected positive integer in volta-open, got {tok:?}"
                    ));
                }
                self.state.volta_expr_tokens.push(id);
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!(
                "illegal token {tok:?} inside volta-open .. volta-close"
            ));
        }

        if self.state.rep_count_state == 1 {
            if (f & TF_UINT_POS) == 0 {
                return Err(format!(
                    "expected positive integer after rep-count, got {tok:?}"
                ));
            }
            self.state.rep_count_state = 2;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }
        if self.state.rep_count_state == 2 {
            if (f & TF_UINT_ARG) != 0 {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            self.state.rep_count_state = 0;
        }

        if self.state.in_fret_grid {
            if tok == "</fret-grid>" {
                self.state.in_fret_grid = false;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if is_fret_grid_body(tok) || (f & TF_UINT_ARG) != 0 {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!(
                "illegal token {tok:?} inside <fret-grid> .. </fret-grid>"
            ));
        }

        if self.state.in_tempo_eq {
            if tok == "</tempo-eq>" {
                self.state.in_tempo_eq = false;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if is_tempo_eq_body(tok) || (f & TF_UINT_ARG) != 0 {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!(
                "illegal token {tok:?} inside <tempo-eq> .. </tempo-eq>"
            ));
        }

        if self.state.harp_pedal_left > 0 {
            if !is_harp_pedal_slot(tok) {
                return Err(format!(
                    "expected harp-flat/nat/sharp in <harp-pedal>, got {tok:?}"
                ));
            }
            self.state.harp_pedal_left -= 1;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if self.state.in_harp_pedal_change {
            if tok == "</harp-pedal-change>" {
                self.state.in_harp_pedal_change = false;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if is_harp_pedal_change_note(tok) || is_harp_pedal_slot(tok) {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!("illegal token {tok:?} inside <harp-pedal-change>"));
        }

        if self.state.in_tuning_custom {
            if tok == "</tuning-custom>" {
                self.state.in_tuning_custom = false;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if is_tuning_custom_body(tok) || (f & TF_UINT_ARG) != 0 {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!("illegal token {tok:?} inside <tuning-custom>"));
        }

        if self.state.in_acc_reg {
            if tok == "</acc-reg>" {
                self.state.in_acc_reg = false;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if is_acc_reg_body(tok) {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!("illegal token {tok:?} inside <acc-reg>"));
        }

        if self.state.in_fb {
            if tok == "<fb-close>" {
                self.state.in_fb = false;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if is_fb_body(tok) {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!(
                "illegal token {tok:?} inside <fb-open> .. <fb-close>"
            ));
        }

        if self.state.rest_disp_expect_oct {
            if (f & TF_OCT) == 0 {
                return Err(format!(
                    "expected octave after rest display step, got {tok:?}"
                ));
            }
            self.state.rest_disp_expect_oct = false;
            self.state.rest_disp_done = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if self.state.harm_state != HarmState::None {
            return self.step_harm_v5(id);
        }

        if self.state.tempo_substate != TempoSubstate::None {
            return self.step_tempo_v5(id);
        }

        if self.vocab.harm_role[id] != HarmRole::None && self.vocab.harm_role[id] != HarmRole::Open
        {
            return Err(format!(
                "harmony token {tok:?} outside <harm-open> .. <harm-close>"
            ));
        }
        if self.vocab.tempo_role[id] != TempoRole::None
            && self.vocab.tempo_role[id] != TempoRole::Open
        {
            return Err(format!(
                "tempo token {tok:?} outside <tempo-open> .. <tempo-close>"
            ));
        }

        // Reject orphan substate tokens outside their sub-FSA
        if matches!(
            tok,
            "time-plus"
                | "time-slash"
                | "time-close"
                | "key-custom-close"
                | "volta-comma"
                | "volta-close"
                | "</fret-grid>"
                | "fg-open"
                | "fg-mute"
                | "fg-dot"
                | "fg-barre-open"
                | "fg-barre-close"
                | "fg-first"
                | "</tempo-eq>"
                | "eq-equals"
                | "eq-approx"
                | "eq-range"
                | "</harp-pedal-change>"
                | "</tuning-custom>"
                | "</acc-reg>"
                | "<fb-close>"
        ) || is_harp_pedal_slot(tok)
            || is_harp_pedal_change_note(tok)
            || is_acc_reg_body(tok)
            || is_fb_strict_body(tok)
        {
            return Err(format!("sub-FSA token {tok:?} outside its opening span"));
        }

        // Score meta handling (optional header metadata span)
        if tok == "<score_meta>" {
            self.state.in_score_meta = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }
        if tok == "</score_meta>" {
            if !self.state.in_score_meta {
                return Err("unexpected </score_meta> outside <score_meta>".to_string());
            }
            self.state.in_score_meta = false;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        let bar_tok_capped_now = !self.opts.pure_cfg_rational
            && self.state.ms.tokens_since_bar >= self.state.ms.effective_max_tokens_per_bar();

        if self.state.in_staff_def {
            if matches!(tok, "<harm-open>" | "<tempo-open>") {
                return Err(format!("{tok:?} forbidden inside <staff-def>"));
            }
            if ((f & TF_BAR_LIKE) != 0
                || Some(id) == self.vocab.partial_bar_id
                || Some(id) == self.vocab.bar_mid_id)
                && !(Some(id) == self.vocab.bar_id && bar_tok_capped_now)
            {
                return Err(format!("bar token {tok:?} forbidden inside <staff-def>"));
            }
            if !self.vocab.is_staff_def_keep[id] {
                self.state.in_staff_def = false;
            }
        }

        let is_schema_full =
            self.state.schema.and_then(|sid| self.vocab.token(sid)) == Some("<schema:full>");
        if is_schema_full
            && self.state.ms.header_open
            && ((f & TF_BAR_LIKE) != 0
                || Some(id) == self.vocab.partial_bar_id
                || Some(id) == self.vocab.bar_mid_id)
            && !(Some(id) == self.vocab.bar_id && bar_tok_capped_now)
        {
            return Err(format!(
                "bar token {tok:?} forbidden inside <schema:full> system header"
            ));
        }

        if self.state.transpose_args_left > 0 {
            if (f & TF_TRANSPOSE_ARG) == 0 {
                return Err(format!(
                    "expected signed transpose integer argument, got {tok:?}"
                ));
            }
            self.state.transpose_args_left -= 1;
            if self.state.transpose_args_left == 0 {
                self.state.transpose_opt_oct = true;
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if self.state.transpose_opt_oct {
            self.state.transpose_opt_oct = false;
            if (f & TF_TRANSPOSE_ARG) != 0 {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
        }

        if self.state.capo_digits_left > 0 {
            if (f & TF_DIGIT) != 0 {
                self.state.capo_digits_left -= 1;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            self.state.capo_digits_left = 0;
        }

        if self.state.multirest_state == 1 {
            if (f & TF_UINT_POS) == 0 {
                return Err(format!(
                    "expected positive integer after <multirest>, got {tok:?}"
                ));
            }
            self.state.multirest_state = 2;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }
        if self.state.multirest_state == 2 {
            if (f & TF_UINT_ARG) != 0 {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            self.state.multirest_state = 0;
        }

        // tup-open multi-digit / colon / legacy mini-states
        if let Some(tmode) = self.state.tup_mode {
            match tmode {
                TupMode::A => {
                    if self.state.tup_a_digits == 0 {
                        let Some(uv) = self.vocab.uint_val[id] else {
                            return Err(format!("bad tup-open actual count token {tok:?}"));
                        };
                        if (f & TF_UINT_POS) == 0 || uv > MAX_TUPLET_VAL {
                            return Err(format!("bad tup-open actual count token {tok:?}"));
                        }
                        self.state.tup_a_val = uv;
                        self.state.tup_a_digits = if tok.len() == 1 { 1 } else { 2 };
                        self.state.record_ext_step(id, self.opts.syntax_only);
                        self.state.pos += 1;
                        return Ok(());
                    }
                    if Some(id) == self.vocab.colon_id {
                        self.state.tup_mode = Some(TupMode::NColon);
                        self.state.tup_n_val = 0;
                        self.state.tup_n_digits = 0;
                        self.state.record_ext_step(id, self.opts.syntax_only);
                        self.state.pos += 1;
                        return Ok(());
                    }
                    if let Some(uv) = self.vocab.uint_val[id] {
                        let single_dig = tok.len() == 1;
                        let can_extend_a = single_dig
                            && self.state.tup_a_digits == 1
                            && self.state.tup_a_val * 10 + uv <= MAX_TUPLET_VAL;
                        let can_legacy_n = (f & TF_UINT_POS) != 0
                            && uv <= MAX_TUPLET_VAL
                            && uv != self.state.tup_a_val;
                        if !(can_extend_a || can_legacy_n) {
                            return Err(format!("bad tup-open second token {tok:?}"));
                        }
                        self.state.tup_second_tok_id = Some(id);
                        self.state.tup_second_val = uv;
                        self.state.tup_second_is_single_digit = single_dig;
                        self.state.tup_mode = Some(TupMode::AOrLegacyN);
                        self.state.record_ext_step(id, self.opts.syntax_only);
                        self.state.pos += 1;
                        return Ok(());
                    }
                    return Err(format!("expected ':' or integer in tup-open, got {tok:?}"));
                }
                TupMode::AOrLegacyN => {
                    if Some(id) == self.vocab.colon_id {
                        let combined = self.state.tup_a_val * 10 + self.state.tup_second_val;
                        if !self.state.tup_second_is_single_digit
                            || self.state.tup_a_digits != 1
                            || combined > MAX_TUPLET_VAL
                        {
                            return Err("invalid multi-digit tup-open actual".to_string());
                        }
                        self.state.tup_a_val = combined;
                        self.state.tup_a_digits = 2;
                        self.state.tup_second_tok_id = None;
                        self.state.tup_second_val = 0;
                        self.state.tup_second_is_single_digit = false;
                        self.state.tup_mode = Some(TupMode::NColon);
                        self.state.tup_n_val = 0;
                        self.state.tup_n_digits = 0;
                        self.state.record_ext_step(id, self.opts.syntax_only);
                        self.state.pos += 1;
                        return Ok(());
                    }
                    let a_val = self.state.tup_a_val;
                    let n_val = self.state.tup_second_val;
                    self.commit_tuplet_ratio(a_val, n_val)?;
                    // Fall through to process `id` normally!
                }
                TupMode::NColon => {
                    if self.state.tup_n_digits == 0 {
                        let Some(v) = self.vocab.uint_val[id] else {
                            return Err(format!("bad tup-open normal count token {tok:?}"));
                        };
                        let a_val = self.state.tup_a_val;
                        if (f & TF_UINT_POS) == 0
                            || v > MAX_TUPLET_VAL
                            || !(v != a_val || v * 10 <= MAX_TUPLET_VAL)
                        {
                            return Err(format!("bad tup-open normal count token {tok:?}"));
                        }
                        self.state.tup_n_val = v;
                        self.state.tup_n_digits = if tok.len() == 1 { 1 } else { 2 };
                        self.state.record_ext_step(id, self.opts.syntax_only);
                        self.state.pos += 1;
                        return Ok(());
                    }
                    if (f & TF_DIGIT) != 0 && self.state.tup_n_digits == 1 {
                        let d = self.vocab.digit_val[id] as u16;
                        let nv = self.state.tup_n_val * 10 + d;
                        if nv <= MAX_TUPLET_VAL && nv != self.state.tup_a_val {
                            self.state.tup_n_val = nv;
                            self.state.tup_n_digits = 2;
                            self.state.record_ext_step(id, self.opts.syntax_only);
                            self.state.pos += 1;
                            return Ok(());
                        }
                        return Err(format!("tup-open normal count {nv} invalid"));
                    }
                    let a_val = self.state.tup_a_val;
                    let n_val = self.state.tup_n_val;
                    self.commit_tuplet_ratio(a_val, n_val)?;
                    // Fall through to process `id` normally!
                }
            }
        }

        // 1. Schema prefix token: position 0 only.
        if (f & TF_SCHEMA) != 0 {
            if self.state.pos != 0 {
                return Err(format!(
                    "schema token {tok:?} only allowed at position 0, got pos={}",
                    self.state.pos
                ));
            }
            self.state.schema = Some(id);
            self.state.pos += 1;
            return Ok(());
        }

        // 2. Inside a Layer 3 text span: rhythmic FSA is paused!
        if self.state.in_text_span {
            if (f & TF_TEXT_CLOSE) != 0 {
                self.state.in_text_span = false;
                self.state.active_text_tag_id = None;
                self.state.active_text_is_lyr = false;
                self.state.text_span_tokens = 0;
                self.state.sys_lyr_toks.clear();
                self.state.sys_lyr_onset_count = 0;
                self.state.sys_lyr_max_onset = -1;
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            if (f & TF_LAYER3_BODY) != 0 {
                if !self.opts.pure_cfg_rational
                    && self.state.text_span_tokens >= MAX_LAYER3_SPAN_TOKENS
                {
                    return Err(format!(
                        "Layer 3 text span exceeded MAX_LAYER3_SPAN_TOKENS={MAX_LAYER3_SPAN_TOKENS}"
                    ));
                }
                self.state.text_span_tokens += 1;
                if self.state.active_text_is_lyr {
                    self.state.sys_lyr_toks.push(id);
                    if self.vocab.is_lyr_at_tok[id] {
                        self.state.sys_lyr_onset_count += 1;
                        if let Some(num) = self.vocab.layer3_onset_num[id] {
                            let ni = num as isize;
                            if ni > self.state.sys_lyr_max_onset {
                                self.state.sys_lyr_max_onset = ni;
                            }
                        }
                    } else if self.vocab.is_lyr_onset_marker[id] {
                        self.state.sys_lyr_onset_count += 1;
                    }
                }
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.pos += 1;
                return Ok(());
            }
            return Err(format!("illegal token {tok:?} inside Layer 3 text span"));
        }

        // 3. Opening a Layer 3 text span
        if (f & TF_TEXT_OPEN) != 0 {
            if !self.state.ms.is_safe_span_mode()
                || (!self.opts.syntax_only && self.state.ms.has_open_tuplet())
            {
                return Err(format!(
                    "cannot open text span {tok:?} in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if Some(id) == self.vocab.harm_open_id {
                self.harm_allowed_now()?;
                self.state.sys_harm_spans += 1;
                if self.state.after_final_bar {
                    self.state.harm_after_final_bar += 1;
                }
            }
            if Some(id) == self.vocab.dir_open_id {
                self.state.consec_dir_spans += 1;
            }
            self.state.recent_l3_tags.push(id);
            if self.state.recent_l3_tags.len() > 16 {
                let keep_start = self.state.recent_l3_tags.len() - 8;
                self.state.recent_l3_tags.drain(0..keep_start);
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            self.state.in_text_span = true;
            self.state.active_text_tag_id = Some(id);
            self.state.active_text_is_lyr = self.vocab.is_lyric_open[id];
            self.state.text_span_tokens = 0;
            self.state.sys_lyr_toks.clear();
            self.state.sys_lyr_onset_count = 0;
            self.state.sys_lyr_max_onset = -1;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if (f & TF_TEXT_CLOSE) != 0 {
            return Err("unexpected </text_span> outside Layer 3 text span".to_string());
        }
        if (f & TF_LAYER3_BODY) != 0 {
            return Err(format!("Layer 3 token {tok:?} outside text span"));
        }

        // 3b. Optional <step> <oct> display pitch on positioned rests (`rest <dur> [<step> <oct>]`).
        if self.state.ms.mode == MusicMode::RestTail
            && !self.state.rest_disp_done
            && (f & TF_STEP) != 0
        {
            self.state.rest_disp_expect_oct = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // 4. System separator `<sys>`
        if (f & TF_SYS) != 0 {
            if !self.can_emit_sys() {
                return Err("<sys> not allowed in current state".to_string());
            }
            self.reset_system();
            self.state.pos += 1;
            return Ok(());
        }

        // 4a. Note / rest / unpitched / barline anti-loop resets
        if (f & (TF_STEP | TF_REST | TF_BAR_REST | TF_UNPITCHED)) != 0 {
            self.state.after_final_bar = false;
            self.state.harm_after_final_bar = 0;
        }
        if (f
            & (TF_BAR_LIKE
                | TF_BAR_LEFT
                | TF_STAFF_SEP
                | TF_CHORD
                | TF_GRACE
                | TF_UNPITCHED
                | TF_REST
                | TF_BAR_REST
                | TF_DUR
                | TF_STEP))
            != 0
            || Some(id) == self.vocab.partial_bar_id
            || Some(id) == self.vocab.bar_mid_id
            || Some(id) == self.vocab.multirest_id
        {
            self.state.consec_dir_spans = 0;
            self.state.recent_l3_tags.clear();
        }
        if (f & TF_STEP) != 0 {
            self.state.sys_note_count += 1;
        }

        // 4b. Mini-state openers
        if Some(id) == self.vocab.group_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "<group> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            self.state.expect_group_symbol = true;
            self.state.in_staff_def = false;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.part_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "<part> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            self.part_allowed_now()?;
            if !self.state.staff_def_awaiting_header_tok {
                self.state.expect_part_target = true;
            }
            self.state.in_staff_def = false;
            self.state.tab_staff_header_hint = false;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.staff_def_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "<staff-def> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            self.staff_def_allowed_now()?;
            self.state.in_staff_def = true;
            self.state.tab_staff_header_hint = false;
            self.state.staff_def_awaiting_header_tok = true;
            self.state.sys_staff_defs += 1;
            let si = self.current_staff_idx();
            self.state.tab_staves.remove(&si);
            if self.state.ms.sys_count == 0 {
                self.state.sys1_staves = self.state.sys1_staves.max(self.state.sys_staff_defs);
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.transpose_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "<transpose> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            self.state.transpose_args_left = 2;
            self.state.transpose_opt_oct = false;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.multirest_id {
            if !self.state.ms.is_safe_span_mode()
                || (!self.opts.syntax_only && self.state.ms.has_open_tuplet())
            {
                return Err(format!(
                    "<multirest> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if self.opts.syntax_only {
                self.state.ms.clear_open_tuplet();
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            self.state.ms.close_header_on_measure_start();
            self.state.in_staff_def = false;
            self.state.multirest_state = 1;
            self.state.ms.sys_has_event = true;
            if !self.opts.syntax_only {
                self.state.ms.cur_sys_tokens.push(id);
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.time_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "time-open not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if !self.opts.syntax_only && (!self.attr_ok() || !self.state.ms.header_time_ok(&self.opts)) {
                return Err("time-open not allowed in current header/bar state".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            self.state.in_time_expr = true;
            self.state.time_expr_tokens.clear();
            self.state.caut_time_expr = was_caut;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.tup_open_id {
            self.step_core_music(id)?;
            self.state.tup_mode = Some(TupMode::A);
            self.state.tup_a_val = 0;
            self.state.tup_a_digits = 0;
            self.state.tup_second_tok_id = None;
            self.state.tup_second_val = 0;
            self.state.tup_second_is_single_digit = false;
            self.state.tup_n_val = 0;
            self.state.tup_n_digits = 0;
            self.state.pos += 1;
            return Ok(());
        }

        // 5. Per-staff numbered spanners (slur-1..4, hairpin-1..3)
        if self.is_numbered_spanner(id) {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "numbered spanner {tok:?} not allowed in current mode"
                ));
            }
            let staff_idx = self.state.ms.staves_in_bar;
            let sc = self.vocab.slur_open_ch[id];
            if sc > 0 {
                let bit = 1u8 << (sc - 1);
                let cur = self
                    .state
                    .open_slurs_by_staff
                    .get(&staff_idx)
                    .copied()
                    .unwrap_or(0);
                if self.opts.strict && (cur & bit) != 0 {
                    return Err(format!(
                        "slur channel {sc} already open on staff {staff_idx}"
                    ));
                }
                self.state.open_slurs_by_staff.insert(staff_idx, cur | bit);
            } else if self.vocab.slur_close_ch[id] > 0 {
                let ch = self.vocab.slur_close_ch[id];
                let bit = 1u8 << (ch - 1);
                let cur = self
                    .state
                    .open_slurs_by_staff
                    .get(&staff_idx)
                    .copied()
                    .unwrap_or(0);
                if self.opts.strict && (cur & bit) == 0 {
                    return Err(format!(
                        "cannot close unopened slur channel {ch} on staff {staff_idx}"
                    ));
                }
                let next = cur & !bit;
                if next == 0 {
                    self.state.open_slurs_by_staff.remove(&staff_idx);
                } else {
                    self.state.open_slurs_by_staff.insert(staff_idx, next);
                }
            } else if self.vocab.hairpin_open_ch[id] > 0 {
                let ch = self.vocab.hairpin_open_ch[id];
                let bit = 1u8 << (ch - 1);
                let cur = self
                    .state
                    .open_hairpins_by_staff
                    .get(&staff_idx)
                    .copied()
                    .unwrap_or(0);
                if self.opts.strict && (cur & bit) != 0 {
                    return Err(format!(
                        "hairpin channel {ch} already open on staff {staff_idx}"
                    ));
                }
                self.state
                    .open_hairpins_by_staff
                    .insert(staff_idx, cur | bit);
            } else if self.vocab.hairpin_close_ch[id] > 0 {
                let ch = self.vocab.hairpin_close_ch[id];
                let bit = 1u8 << (ch - 1);
                let cur = self
                    .state
                    .open_hairpins_by_staff
                    .get(&staff_idx)
                    .copied()
                    .unwrap_or(0);
                if self.opts.strict && (cur & bit) == 0 {
                    return Err(format!(
                        "cannot close unopened hairpin channel {ch} on staff {staff_idx}"
                    ));
                }
                let next = cur & !bit;
                if next == 0 {
                    self.state.open_hairpins_by_staff.remove(&staff_idx);
                } else {
                    self.state.open_hairpins_by_staff.insert(staff_idx, next);
                }
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // 6. `<partial_bar>` & delegated aliases (`<chord>`, `grace-*`)
        if Some(id) == self.vocab.partial_bar_id {
            if !self.state.ms.is_safe_span_mode()
                || (!self.opts.syntax_only && self.state.ms.has_open_tuplet())
            {
                return Err(format!(
                    "<partial_bar> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if self.opts.syntax_only {
                self.state.ms.clear_open_tuplet();
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if !self.state.ms.cur_bar_tokens.is_empty()
                || self.state.ms.tokens_since_bar > 0
                || self.state.ms.vcurs_rat.iter().any(|v| v.num > 0)
            {
                if let Some(bar_id) = self.vocab.bar_id {
                    let prev_strict = self.opts.strict;
                    self.opts.strict = false;
                    let res = self.step_core_music(bar_id);
                    self.opts.strict = prev_strict;
                    res?;
                } else {
                    self.state.record_ext_step(id, self.opts.syntax_only);
                    self.state.sys_bars_syntax += 1;
                }
            } else {
                self.state.record_ext_step(id, self.opts.syntax_only);
                self.state.sys_bars_syntax += 1;
            }
            self.state.ms.staves_in_bar = 0;
            self.state.last_was_partial_bar = true;
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.chord_alias_id {
            let delegate_id = self.vocab.chord_id.unwrap_or(id);
            self.step_core_music(delegate_id)?;
            self.state.pos += 1;
            return Ok(());
        }

        if (f & TF_GRACE) != 0 && Some(id) != self.vocab.grace_id {
            let delegate_id = self.vocab.grace_id.unwrap_or(id);
            self.step_core_music(delegate_id)?;
            self.state.pos += 1;
            return Ok(());
        }

        // 6b. Phase-6/7/8/9 v4 & v5 structured openers & tokens
        if Some(id) == self.vocab.bar_mid_id {
            if !self.state.ms.is_safe_span_mode()
                || (!self.opts.syntax_only && self.state.ms.has_open_tuplet())
            {
                return Err(format!(
                    "<bar-mid> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if self.opts.syntax_only {
                self.state.ms.clear_open_tuplet();
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            self.state.expect_mid_barline = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.caut_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "<caut> not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            self.state.caut_pending = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.key_custom_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("key-custom-open not allowed in current mode".to_string());
            }
            if !self.opts.syntax_only && (!self.attr_ok() || !self.state.ms.header_key_ok(&self.opts)) {
                return Err("key-custom-open not allowed in current header/bar state".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if self.state.ms.header_open {
                let hdr = self
                    .state
                    .ms
                    .cur_hdr_tuple
                    .get_or_insert([None, None, None]);
                hdr[1] = Some(id);
                self.state.ms.header_keys += 1;
            } else {
                self.state.ms.midbar_keys += 1;
            }
            self.state.in_custom_key = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.volta_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("volta-open not allowed in current mode".to_string());
            }
            self.state.ms.close_header_on_measure_start();
            self.state.in_volta_expr = true;
            self.state.volta_expr_tokens.clear();
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.rep_count_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("rep-count not allowed in current mode".to_string());
            }
            self.state.rep_count_state = 1;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.fret_grid_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<fret-grid> not allowed in current mode".to_string());
            }
            self.state.in_fret_grid = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.tempo_eq_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<tempo-eq> not allowed in current mode".to_string());
            }
            self.state.in_tempo_eq = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.harp_pedal_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<harp-pedal> not allowed in current mode".to_string());
            }
            self.state.harp_pedal_left = 7;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.harp_pedal_change_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<harp-pedal-change> not allowed in current mode".to_string());
            }
            self.state.in_harp_pedal_change = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.tuning_custom_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<tuning-custom> not allowed in current mode".to_string());
            }
            self.state.in_tuning_custom = true;
            self.state.tab_staff_header_hint = true;
            let si = self.current_staff_idx();
            self.state.tab_staves.insert(si);
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.acc_reg_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<acc-reg> not allowed in current mode".to_string());
            }
            self.state.in_acc_reg = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.fb_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<fb-open> not allowed in current mode".to_string());
            }
            self.state.in_fb = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.v5_harm_open_id {
            if !self.vocab.is_v5 {
                return Err("<harm-open> requires beKern v5 vocabulary".to_string());
            }
            if !self.state.ms.is_safe_span_mode() || !self.v5_header_ok() {
                return Err("<harm-open> not allowed in current mode or header state".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            self.state.ms.close_header_on_measure_start();
            self.state.harm_state = HarmState::Start;
            self.state.harm_qual_no_ext = false;
            self.state.harm_last_mod_rank = 0;
            self.state.harm_mod_count = 0;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.v5_tempo_open_id {
            if !self.vocab.is_v5 {
                return Err("<tempo-open> requires beKern v5 vocabulary".to_string());
            }
            if !self.state.ms.is_safe_span_mode() || !self.v5_header_ok() {
                return Err("<tempo-open> not allowed in current mode or header state".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            self.state.ms.close_header_on_measure_start();
            self.state.tempo_substate = TempoSubstate::Start;
            self.state.tempo_word_count = 0;
            self.state.tempo_bpm1_val = 0;
            self.state.tempo_bpm1_digits = 0;
            self.state.tempo_bpm2_val = 0;
            self.state.tempo_bpm2_digits = 0;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.incipit_start_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<incipit-start> not allowed in current mode".to_string());
            }
            if self.opts.strict && self.state.in_incipit {
                return Err("nested <incipit-start> not allowed".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if !self.state.in_incipit {
                self.state.incipit_saved_music_state = Some(self.state.ms.clone());
                self.state.suspend_tsig();
            }
            self.state.in_incipit = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.incipit_stop_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<incipit-stop> not allowed in current mode".to_string());
            }
            if self.opts.strict && !self.state.in_incipit {
                return Err("orphan <incipit-stop> without <incipit-start>".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if self.state.in_incipit {
                self.state.in_incipit = false;
                if let Some(saved_ms) = self.state.incipit_saved_music_state.take() {
                    self.state.ms = saved_ms;
                }
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.cadenza_start_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<cadenza-start> not allowed in current mode".to_string());
            }
            if self.opts.strict && self.state.in_cadenza {
                return Err("nested <cadenza-start> not allowed".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if !self.state.in_cadenza && !self.state.in_kicks {
                let snap = self.state.suspend_tsig();
                self.state.cadenza_saved_tsig = Some(snap);
            }
            self.state.in_cadenza = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.cadenza_stop_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<cadenza-stop> not allowed in current mode".to_string());
            }
            if self.opts.strict && !self.state.in_cadenza {
                return Err("orphan <cadenza-stop> without <cadenza-start>".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if self.state.in_cadenza {
                self.state.in_cadenza = false;
                if let Some(snap) = self.state.cadenza_saved_tsig.take() {
                    if !self.state.in_kicks {
                        self.state.restore_tsig(snap);
                    }
                }
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.kicks_open_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<kicks-open> not allowed in current mode".to_string());
            }
            if self.opts.strict && self.state.in_kicks {
                return Err("nested <kicks-open> not allowed".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if !self.state.in_kicks && !self.state.in_cadenza {
                let snap = self.state.suspend_tsig();
                self.state.kicks_saved_tsig = Some(snap);
            }
            self.state.in_kicks = true;
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        if Some(id) == self.vocab.kicks_close_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("<kicks-close> not allowed in current mode".to_string());
            }
            if self.opts.strict && !self.state.in_kicks {
                return Err("orphan <kicks-close> without <kicks-open>".to_string());
            }
            if matches!(
                self.state.ms.mode,
                MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
            ) {
                let placed = self.state.ms.mode != MusicMode::RestTail;
                self.state.ms.close_event(placed, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
            }
            if self.state.in_kicks {
                self.state.in_kicks = false;
                if let Some(snap) = self.state.kicks_saved_tsig.take() {
                    if !self.state.in_cadenza {
                        self.state.restore_tsig(snap);
                    }
                }
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // `rest-hidden` / `bar-rest-hidden`
        if Some(id) == self.vocab.rest_hidden_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("rest-hidden not allowed in current mode".to_string());
            }
            self.step_core_music(id)?;
            self.state.after_final_bar = false;
            self.state.harm_after_final_bar = 0;
            self.state.rest_disp_expect_oct = false;
            self.state.rest_disp_done = false;
            self.state.pos += 1;
            return Ok(());
        }
        if Some(id) == self.vocab.bar_rest_hidden_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("bar-rest-hidden not allowed in current mode".to_string());
            }
            self.step_core_music(id)?;
            self.state.after_final_bar = false;
            self.state.harm_after_final_bar = 0;
            self.state.pos += 1;
            return Ok(());
        }

        // `key-cancel` prefix
        if tok == "key-cancel" {
            if !self.state.ms.is_safe_span_mode() {
                return Err("key-cancel not allowed in current mode".to_string());
            }
            if !self.opts.syntax_only && !self.attr_ok() {
                return Err("key-cancel not allowed in incomplete bar".to_string());
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // `time-hidden`
        if Some(id) == self.vocab.time_hidden_id {
            if !self.state.ms.is_safe_span_mode() {
                return Err("time-hidden not allowed in current mode".to_string());
            }
            if !self.opts.syntax_only && !self.attr_ok() {
                return Err("time-hidden not allowed in incomplete bar".to_string());
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // `capo` (keeps in_staff_def, allows up to 2 optional digits)
        if tok == "capo" {
            if !self.state.ms.is_safe_span_mode() {
                return Err("capo not allowed in current mode".to_string());
            }
            if self.state.ms.header_open {
                self.state.capo_digits_left = 2;
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // v4 note modifiers & boundary/staff/clef/time extensions
        if (f & (TF_V4_NOTE_MOD | TF_V4_BOUNDARY_DIR)) != 0 {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "v4 token {tok:?} not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if (f & TF_NOTE_TAIL_ONLY) != 0
                && !matches!(
                    self.state.ms.mode,
                    MusicMode::PitchTail | MusicMode::TieStart
                )
            {
                return Err(format!(
                    "note-tail modifier {tok:?} not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if (f & TF_BEAM_TAIL) != 0
                && !matches!(
                    self.state.ms.mode,
                    MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
                )
            {
                return Err(format!(
                    "beam-tail modifier {tok:?} not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if matches!(tok, "mrep-3" | "mrep-8" | "mrep-stop") {
                self.state.ms.header_open = false;
            } else if tok.starts_with("volta-") {
                self.state.ms.close_header_on_measure_start();
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // 7. Percussion / TAB tokens gated on `allow_percussion_tab` or active TAB staff context
        if (f & TF_PERC_TAB_DELEGATE) != 0 {
            if !self.tab_note_delegate_allowed(f, tok) {
                return Err(format!(
                    "percussion/TAB token {tok:?} forbidden when allow_percussion_tab=false"
                ));
            }
            self.step_core_music(id)?;
            self.state.pos += 1;
            return Ok(());
        }

        // 8. `lines-1..6` strictly gated on `in_staff_def`
        if (f & TF_STAFF_DEF_LINES) != 0 {
            if !self.state.in_staff_def || !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "staff-def token {tok:?} not allowed outside <staff-def>"
                ));
            }
            if tok == "lines-6" {
                self.state.tab_staff_header_hint = true;
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // 8b. Extended Layer 0/1/2 passthrough tokens
        if (f & TF_EXT_PASSTHROUGH) != 0 {
            if !self.state.ms.is_safe_span_mode() {
                return Err(format!(
                    "extended music token {tok:?} not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if (f & TF_NOTE_TAIL_ONLY) != 0
                && !matches!(
                    self.state.ms.mode,
                    MusicMode::PitchTail | MusicMode::TieStart
                )
            {
                return Err(format!(
                    "note-tail modifier {tok:?} not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if (f & TF_BEAM_TAIL) != 0
                && !matches!(
                    self.state.ms.mode,
                    MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
                )
            {
                return Err(format!(
                    "beam-tail modifier {tok:?} not allowed in mode {:?}",
                    self.state.ms.mode
                ));
            }
            if matches!(tok, "mrep-1" | "mrep-2" | "mrep-4" | "<pickup>") {
                self.state.ms.header_open = false;
            }
            if tok.starts_with("tuning-") {
                self.state.tab_staff_header_hint = true;
                let si = self.current_staff_idx();
                self.state.tab_staves.insert(si);
            }
            self.state.record_ext_step(id, self.opts.syntax_only);
            self.state.pos += 1;
            return Ok(());
        }

        // 9. Core music tokens (including `256th`, `longa`, `maxima`, v4 barlines, v4 clefs, v4 keys, v4 times)
        if was_caut && Some(id) == self.vocab.time_kw_id {
            self.state.caut_tsig_snap = Some(self.state.snapshot_tsig());
            self.state.caut_time_kw = true;
        }
        let caut_snap = if was_caut && (f & TF_TIME_TOK) != 0 {
            Some(self.state.snapshot_tsig())
        } else {
            None
        };
        let core_res = self.step_core_music(id);
        if let Some(snap) = caut_snap {
            self.state.restore_tsig_exact(snap);
        }
        core_res?;
        if Some(id) == self.vocab.rest_id {
            self.state.rest_disp_expect_oct = false;
            self.state.rest_disp_done = false;
        } else if tok == "bar-light-heavy" {
            self.state.after_final_bar = true;
            self.state.harm_after_final_bar = 0;
        }
        if self.state.caut_time_kw
            && !matches!(
                self.state.ms.comp_mode,
                CompMode::TimeNum | CompMode::TimeDen
            )
        {
            if let Some(snap) = self.state.caut_tsig_snap.take() {
                self.state.restore_tsig_exact(snap);
            }
            self.state.caut_time_kw = false;
        }
        self.state.pos += 1;
        Ok(())
    }

    fn step_core_music(&mut self, id: usize) -> Result<(), String> {
        let tok = self.vocab.tokens[id].as_str();
        let f = self.vocab.flags[id];

        if !self.opts.syntax_only {
            if self.state.ms.run_tok == Some(id) {
                self.state.ms.run_len += 1;
            } else {
                self.state.ms.run_tok = Some(id);
                self.state.ms.run_len = 1;
            }
            self.state.ms.recent.push(id);
            if self.state.ms.recent.len() > RECENT_WINDOW_CAP {
                let drop_n = self.state.ms.recent.len() - RECENT_WINDOW_KEEP;
                self.state.ms.recent.drain(0..drop_n);
            }
            self.state.ms.cur_sys_tokens.push(id);
            if (f & TF_BAR_LIKE) == 0 {
                self.state.ms.cur_bar_tokens.push(id);
            }
        }
        self.state.ms.tokens_in_system += 1;
        if (f & TF_BAR_LIKE) == 0 {
            self.state.ms.tokens_since_bar += 1;
        }

        // Handle active compositional modes first (`time N / D`, `tuplet-start A / N`, `multi-rest N bar`)
        match self.state.ms.comp_mode {
            CompMode::None => {}
            CompMode::TimeNum => {
                if Some(id) == self.vocab.slash_id {
                    if self.state.ms.comp_digits == 0 || self.state.ms.comp_val == 0 {
                        return Err("time slash without numerator".to_string());
                    }
                    self.state.ms.comp_num = self.state.ms.comp_val;
                    self.state.ms.comp_digits = 0;
                    self.state.ms.comp_val = 0;
                    self.state.ms.comp_mode = CompMode::TimeDen;
                    return Ok(());
                }
                if (f & TF_DIGIT) != 0 {
                    let d = self.vocab.digit_val[id] as u16;
                    if self.state.ms.comp_digits == 0 && d == 0 {
                        return Err("leading zero in time numerator".to_string());
                    }
                    if self.state.ms.comp_digits >= 2 {
                        return Err("time numerator too many digits".to_string());
                    }
                    self.state.ms.comp_val = self.state.ms.comp_val * 10 + d;
                    self.state.ms.comp_digits += 1;
                    return Ok(());
                }
                return Err(format!("bad time numerator token {tok:?}"));
            }
            CompMode::TimeDen => {
                if (f & TF_DIGIT) != 0 {
                    let d = self.vocab.digit_val[id] as u16;
                    if self.state.ms.comp_digits == 0 {
                        if !matches!(d, 1 | 2 | 3 | 4 | 6 | 8) {
                            return Err(format!("bad time denominator digit {tok:?}"));
                        }
                        self.state.ms.comp_val = d;
                        self.state.ms.comp_digits = 1;
                        if matches!(d, 2 | 4 | 8) {
                            let r = Rat::new(self.state.ms.comp_num as i64 * 4, d as i64);
                            self.state.ms.apply_tsig(Some(r), false);
                            self.state.ms.comp_num = 0;
                            self.state.ms.comp_digits = 0;
                            self.state.ms.comp_val = 0;
                            self.state.ms.last_was_time = true;
                            self.state.ms.consec_time_count = 2;
                            self.state.ms.comp_mode = CompMode::None;
                            self.state.ms.mode = MusicMode::Bound;
                        }
                        return Ok(());
                    } else if self.state.ms.comp_digits == 1 {
                        let den = self.state.ms.comp_val * 10 + d;
                        if !matches!(den, 16 | 32 | 64) {
                            return Err(format!("bad time denominator {den}"));
                        }
                        let r = Rat::new(self.state.ms.comp_num as i64 * 4, den as i64);
                        self.state.ms.apply_tsig(Some(r), false);
                        self.state.ms.comp_num = 0;
                        self.state.ms.comp_digits = 0;
                        self.state.ms.comp_val = 0;
                        self.state.ms.last_was_time = true;
                        self.state.ms.consec_time_count = 2;
                        self.state.ms.comp_mode = CompMode::None;
                        self.state.ms.mode = MusicMode::Bound;
                        return Ok(());
                    }
                    return Err("time denominator too many digits".to_string());
                } else if self.state.ms.comp_digits == 1 && self.state.ms.comp_val == 1 {
                    let r = Rat::new(self.state.ms.comp_num as i64 * 4, 1);
                    self.state.ms.apply_tsig(Some(r), false);
                    if self.state.caut_time_kw {
                        if let Some(snap) = self.state.caut_tsig_snap.take() {
                            self.state.restore_tsig_exact(snap);
                        }
                        self.state.caut_time_kw = false;
                    }
                    self.state.ms.comp_num = 0;
                    self.state.ms.comp_digits = 0;
                    self.state.ms.comp_val = 0;
                    self.state.ms.last_was_time = true;
                    self.state.ms.consec_time_count = 2;
                    self.state.ms.comp_mode = CompMode::None;
                    self.state.ms.mode = MusicMode::Bound;
                    // Fall through to bound!
                } else {
                    return Err(format!("incomplete time denominator before {tok:?}"));
                }
            }
            CompMode::TupletA => {
                if Some(id) == self.vocab.slash_id {
                    if self.state.ms.comp_digits == 0 || self.state.ms.comp_val == 0 {
                        return Err("tuplet slash without actual count".to_string());
                    }
                    self.state.ms.comp_num = self.state.ms.comp_val;
                    self.state.ms.comp_digits = 0;
                    self.state.ms.comp_val = 0;
                    self.state.ms.comp_mode = CompMode::TupletN;
                    return Ok(());
                }
                if (f & TF_DIGIT) != 0 {
                    let d = self.vocab.digit_val[id] as u16;
                    if self.state.ms.comp_digits == 0 && d == 0 {
                        return Err("leading zero in tuplet actual".to_string());
                    }
                    if self.state.ms.comp_digits >= 2 {
                        return Err("tuplet actual too many digits".to_string());
                    }
                    self.state.ms.comp_val = self.state.ms.comp_val * 10 + d;
                    self.state.ms.comp_digits += 1;
                    return Ok(());
                }
                return Err(format!("bad tuplet actual token {tok:?}"));
            }
            CompMode::TupletN => {
                if (f & TF_DIGIT) != 0 {
                    let d = self.vocab.digit_val[id] as u16;
                    if self.state.ms.comp_digits == 0 && d == 0 {
                        return Err("leading zero in tuplet normal".to_string());
                    }
                    if self.state.ms.comp_digits >= 2 {
                        return Err("tuplet normal too many digits".to_string());
                    }
                    self.state.ms.comp_val = self.state.ms.comp_val * 10 + d;
                    self.state.ms.comp_digits += 1;
                    if self.state.ms.comp_digits == 2 {
                        self.state.ms.pending += 1;
                        self.state
                            .ms
                            .pend_spans
                            .push((self.state.ms.comp_num as i64, self.state.ms.comp_val as i64));
                        self.state.ms.comp_num = 0;
                        self.state.ms.comp_digits = 0;
                        self.state.ms.comp_val = 0;
                        self.state.ms.comp_mode = CompMode::None;
                        self.state.ms.mode = MusicMode::Bound;
                    }
                    return Ok(());
                } else if self.state.ms.comp_digits > 0 {
                    self.state.ms.pending += 1;
                    self.state
                        .ms
                        .pend_spans
                        .push((self.state.ms.comp_num as i64, self.state.ms.comp_val as i64));
                    self.state.ms.comp_num = 0;
                    self.state.ms.comp_digits = 0;
                    self.state.ms.comp_val = 0;
                    self.state.ms.comp_mode = CompMode::None;
                    self.state.ms.mode = MusicMode::Bound;
                    // Fall through to bound!
                } else {
                    return Err(format!("tuplet normal missing before {tok:?}"));
                }
            }
        }

        match self.state.ms.mode {
            MusicMode::Bound => self.step_bound(id),
            MusicMode::Chord => {
                if self.opts.allow_percussion_tab && (f & TF_UNPITCHED) != 0 {
                    self.state.ms.mode = MusicMode::Unpitched;
                    return Ok(());
                }
                let Some(d_rat) = self.vocab.dur_rat[id] else {
                    return Err(format!("chord on non-duration {tok:?}"));
                };
                self.state.ms.drain_tuplets();
                self.state.ms.alter_seen = false;
                self.state.ms.dot_seen = false;
                self.state.ms.ev_base_rat = Some(d_rat);
                self.state.ms.ev_dots = 0;
                self.state.ms.ev_mods = 0;
                self.state.ms.ev_alters = 0;
                self.state.ms.ev_step = None;
                self.state.ms.ev_oct = None;
                self.state.ms.ev_alter = 0;
                self.state.ms.ev_tie_start = false;
                self.state.ms.ev_tie_stop = false;
                if !self.opts.syntax_only {
                    self.state.ms.cur_staff_bar_notes.push(id);
                }
                self.state.ms.mode = MusicMode::Dur;
                Ok(())
            }
            MusicMode::Grace => {
                if self.opts.allow_percussion_tab && (f & TF_UNPITCHED) != 0 {
                    self.state.ms.ev_grace = true;
                    self.state.ms.mode = MusicMode::Unpitched;
                    return Ok(());
                }
                let Some(d_rat) = self.vocab.dur_rat[id] else {
                    return Err(format!("grace without duration {tok:?}"));
                };
                self.state.ms.drain_tuplets();
                self.state.ms.alter_seen = false;
                self.state.ms.dot_seen = false;
                self.state.ms.ev_base_rat = Some(d_rat);
                self.state.ms.ev_dots = 0;
                self.state.ms.ev_mods = 0;
                self.state.ms.ev_alters = 0;
                self.state.ms.ev_step = None;
                self.state.ms.ev_oct = None;
                self.state.ms.ev_alter = 0;
                self.state.ms.ev_tie_start = false;
                self.state.ms.ev_tie_stop = false;
                self.state.ms.ev_grace = true;
                if !self.opts.syntax_only {
                    self.state.ms.cur_staff_bar_notes.push(id);
                }
                self.state.ms.mode = MusicMode::Dur;
                Ok(())
            }
            MusicMode::Unpitched => {
                let Some(d_rat) = self.vocab.dur_rat[id] else {
                    return Err(format!("unpitched without duration {tok:?}"));
                };
                if !self.state.ms.ev_grace
                    && !self.state.ms.ev_chord
                    && self.state.ms.blocks_duration(d_rat, &self.opts)
                {
                    return Err("unpitched duration overshoots bar".to_string());
                }
                self.state.ms.sys_has_event = true;
                self.state.ms.drain_tuplets();
                if !self.state.ms.ev_grace && !self.state.ms.ev_chord {
                    self.state.ms.onset_pitches.clear();
                    self.state.ms.onset_last_midi = None;
                    self.state.ms.chords_on_onset = 0;
                    self.state.ms.grace_run = 0;
                    self.state.ms.seg_has_bar_rest = false;
                }
                self.state.ms.alter_seen = false;
                self.state.ms.dot_seen = false;
                self.state.ms.ev_base_rat = Some(d_rat);
                self.state.ms.ev_dots = 0;
                self.state.ms.ev_mods = 0;
                self.state.ms.ev_alters = 0;
                self.state.ms.ev_step = None;
                self.state.ms.ev_oct = None;
                self.state.ms.ev_alter = 0;
                self.state.ms.ev_tie_start = false;
                self.state.ms.ev_tie_stop = false;
                if !self.opts.syntax_only {
                    self.state.ms.cur_staff_bar_notes.push(id);
                }
                self.state.ms.mode = MusicMode::Dur;
                Ok(())
            }
            MusicMode::Dur => {
                let Some(semi) = self.vocab.step_semi[id] else {
                    return Err(format!("bad step token {tok:?}"));
                };
                if self.opts.enforce_chord_order
                    && self.state.ms.ev_chord
                    && self.state.ms.onset_last_midi.is_some()
                    && !self.state.ms.chord_step_ok(
                        &self.vocab,
                        semi,
                        &self.state.ms.onset_pitches,
                        self.state.ms.onset_last_midi,
                    )
                {
                    return Err(format!(
                        "chord step {tok:?} cannot satisfy ascending/dedup order"
                    ));
                }
                self.state.ms.ev_step = Some(semi);
                self.state.ms.ev_oct = None;
                self.state.ms.ev_alter = 0;
                self.state.ms.bar_has_pitched = true;
                self.state.ms.consec_bar_rest_bars = 0;
                if !self.opts.syntax_only {
                    self.state.ms.cur_staff_bar_notes.push(id);
                }
                self.state.ms.mode = MusicMode::Step;
                Ok(())
            }
            MusicMode::Step => {
                let Some(ov) = self.vocab.oct_val[id] else {
                    return Err(format!("bad octave token {tok:?}"));
                };
                if self.opts.enforce_chord_order
                    && self.state.ms.ev_chord
                    && self.state.ms.onset_last_midi.is_some()
                {
                    if let Some(step) = self.state.ms.ev_step {
                        if !self.state.ms.chord_oct_ok(
                            &self.vocab,
                            step,
                            ov,
                            &self.state.ms.onset_pitches,
                            self.state.ms.onset_last_midi,
                        ) {
                            return Err(format!(
                                "chord octave {tok:?} violates ascending/dedup order"
                            ));
                        }
                    }
                }
                self.state.ms.ev_oct = Some(ov);
                if !self.opts.syntax_only {
                    self.state.ms.cur_staff_bar_notes.push(id);
                }
                self.state.ms.mode = MusicMode::PitchTail;
                Ok(())
            }
            MusicMode::PitchTail => {
                if self.opts.strict && (f & TF_ALTER) != 0 && self.state.ms.alter_seen {
                    return Err("second alter in one note".to_string());
                }
                if self.opts.strict && (f & TF_ALTER) != 0 && self.state.ms.dot_seen {
                    return Err("alter after dot".to_string());
                }
                let chord_guard = self.opts.enforce_chord_order
                    && self.state.ms.ev_chord
                    && self.state.ms.onset_last_midi.is_some()
                    && self.state.ms.ev_step.is_some()
                    && self.state.ms.ev_oct.is_some();

                if (f & TF_ALTER) != 0 {
                    if !self.opts.strict
                        && !self.opts.syntax_only
                        && !self.opts.pure_cfg_rational
                        && self.state.ms.ev_alters >= MAX_ALTERS_LAX
                    {
                        return Err("alter cap exceeded".to_string());
                    }
                    let alt_val = self.vocab.alter_semitone[id].unwrap_or(0);
                    if chord_guard {
                        let step = self.state.ms.ev_step.unwrap();
                        let oct = self.state.ms.ev_oct.unwrap();
                        if !self.state.ms.chord_pitch_ok(
                            step,
                            oct,
                            alt_val,
                            &self.state.ms.onset_pitches,
                            self.state.ms.onset_last_midi,
                        ) {
                            return Err(
                                "chord pitch with alter violates ascending/dedup order".to_string()
                            );
                        }
                    }
                    self.state.ms.alter_seen = true;
                    self.state.ms.ev_alters += 1;
                    self.state.ms.ev_alter = alt_val;
                    return Ok(());
                }

                if (f & TF_DOT) != 0 {
                    if chord_guard {
                        let step = self.state.ms.ev_step.unwrap();
                        let oct = self.state.ms.ev_oct.unwrap();
                        if !self.state.ms.chord_pitch_ok(
                            step,
                            oct,
                            self.state.ms.ev_alter,
                            &self.state.ms.onset_pitches,
                            self.state.ms.onset_last_midi,
                        ) {
                            return Err(
                                "chord pitch violates ascending/dedup order before dot".to_string()
                            );
                        }
                    }
                    if !self.opts.syntax_only && !self.state.ms.dot_ok(&self.opts) {
                        return Err("dot cap or bar limit exceeded".to_string());
                    }
                    self.state.ms.dot_seen = true;
                    self.state.ms.ev_dots = self.state.ms.ev_dots.saturating_add(1);
                    return Ok(());
                }

                if chord_guard {
                    let step = self.state.ms.ev_step.unwrap();
                    let oct = self.state.ms.ev_oct.unwrap();
                    if !self.state.ms.chord_pitch_ok(
                        step,
                        oct,
                        self.state.ms.ev_alter,
                        &self.state.ms.onset_pitches,
                        self.state.ms.onset_last_midi,
                    ) {
                        return Err("chord pitch violates ascending/dedup order".to_string());
                    }
                }

                if (f & TF_LEGACY_MOD) != 0
                    || (self.tab_note_delegate_allowed(f, tok) && (f & TF_UNPITCHED) == 0)
                {
                    if !self.opts.syntax_only
                        && !self.opts.pure_cfg_rational
                        && self.state.ms.ev_mods >= MAX_MODS_PER_EVENT
                    {
                        return Err("modifier cap exceeded".to_string());
                    }
                    if Some(id) == self.vocab.cue_id {
                        self.state.ms.bar_has_cue = true;
                    }
                    self.state.ms.ev_mods += 1;
                    return Ok(());
                }

                if (f & TF_TIE_START) != 0 {
                    self.state.ms.ev_tie_start = true;
                    self.state.ms.mode = MusicMode::TieStart;
                    return Ok(());
                }
                if (f & TF_TIE_STOP) != 0 {
                    self.state.ms.ev_tie_stop = true;
                    self.state.ms.close_event(true, &self.opts)?;
                    self.state.ms.mode = MusicMode::Bound;
                    return Ok(());
                }

                self.state.ms.close_event(true, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
                self.step_bound(id)
            }
            MusicMode::TieStart => {
                if (f & TF_TIE_STOP) != 0 {
                    self.state.ms.ev_tie_stop = true;
                    self.state.ms.close_event(true, &self.opts)?;
                    self.state.ms.mode = MusicMode::Bound;
                    return Ok(());
                }
                if (f & TF_LEGACY_MOD) != 0
                    || (self.tab_note_delegate_allowed(f, tok) && (f & TF_UNPITCHED) == 0)
                {
                    if !self.opts.syntax_only
                        && !self.opts.pure_cfg_rational
                        && self.state.ms.ev_mods >= MAX_MODS_PER_EVENT
                    {
                        return Err("modifier cap exceeded".to_string());
                    }
                    if Some(id) == self.vocab.cue_id {
                        self.state.ms.bar_has_cue = true;
                    }
                    self.state.ms.ev_mods += 1;
                    return Ok(());
                }
                self.state.ms.close_event(true, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
                self.step_bound(id)
            }
            MusicMode::Rest => {
                let Some(d_rat) = self.vocab.dur_rat[id] else {
                    return Err(format!("bad rest duration {tok:?}"));
                };
                if self.state.ms.blocks_duration(d_rat, &self.opts) {
                    return Err("rest duration overshoots bar".to_string());
                }
                self.state.ms.ev_base_rat = Some(d_rat);
                self.state.ms.ev_dots = 0;
                self.state.ms.ev_mods = 0;
                self.state.ms.ev_alters = 0;
                self.state.ms.mode = MusicMode::RestTail;
                Ok(())
            }
            MusicMode::RestTail => {
                if (f & TF_DOT) != 0 {
                    if !self.opts.syntax_only && !self.state.ms.dot_ok(&self.opts) {
                        return Err("rest dot cap or bar limit exceeded".to_string());
                    }
                    self.state.ms.ev_dots = self.state.ms.ev_dots.saturating_add(1);
                    return Ok(());
                }
                if (f & TF_LEGACY_MOD) != 0 {
                    if !self.opts.syntax_only
                        && !self.opts.pure_cfg_rational
                        && self.state.ms.ev_mods >= MAX_MODS_PER_EVENT
                    {
                        return Err("modifier cap exceeded".to_string());
                    }
                    if Some(id) == self.vocab.cue_id {
                        self.state.ms.bar_has_cue = true;
                    }
                    self.state.ms.ev_mods += 1;
                    return Ok(());
                }
                self.state.ms.close_event(false, &self.opts)?;
                self.state.ms.mode = MusicMode::Bound;
                self.step_bound(id)
            }
        }
    }

    fn step_bound(&mut self, id: usize) -> Result<(), String> {
        let tok = self.vocab.tokens[id].as_str();
        let f = self.vocab.flags[id];

        if Some(id) == self.vocab.time_kw_id {
            if !self.opts.syntax_only {
                if !self.state.ms.header_attr_ok(&self.opts) {
                    return Err("spurious mid-bar time header".to_string());
                }
                if !self.state.ms.header_time_ok(&self.opts) {
                    return Err("consecutive or capped time header".to_string());
                }
            }
            if self.state.ms.header_open {
                let hdr = self
                    .state
                    .ms
                    .cur_hdr_tuple
                    .get_or_insert([None, None, None]);
                hdr[2] = Some(id);
                self.state.ms.header_times += 1;
            } else {
                self.state.ms.midbar_times += 1;
            }
            self.state.ms.last_was_time = false;
            self.state.ms.consec_time_count = 0;
            self.state.ms.comp_mode = CompMode::TimeNum;
            self.state.ms.comp_num = 0;
            self.state.ms.comp_digits = 0;
            self.state.ms.comp_val = 0;
            return Ok(());
        }

        if (f & (TF_CLEF | TF_KEY | TF_TIME_TOK)) != 0
            || (self.tab_clef_allowed() && (f & TF_TAB_CLEF) != 0)
        {
            if !self.opts.syntax_only
                && (f & (TF_KEY | TF_TIME_TOK)) != 0
                && !self.state.ms.header_attr_ok(&self.opts)
            {
                return Err(format!("spurious mid-bar header {tok:?}"));
            }
            if (f & (TF_CLEF | TF_TAB_CLEF)) != 0 {
                if (f & TF_TAB_CLEF) != 0 {
                    let si = self.current_staff_idx();
                    self.state.tab_staves.insert(si);
                }
                if !self.opts.syntax_only && !self.state.ms.header_clef_ok(&self.opts) {
                    return Err(format!("header/mid-bar clef cap exceeded {tok:?}"));
                }
                if self.state.ms.header_open {
                    if let Some(prev) = self.state.ms.cur_hdr_tuple.take() {
                        self.state.ms.completed_hdr_tuples.push(prev);
                    }
                    self.state.ms.cur_hdr_tuple = Some([Some(id), None, None]);
                    self.state.ms.header_clefs += 1;
                } else {
                    self.state.ms.midbar_clefs += 1;
                }
                self.state.ms.last_was_time = false;
                self.state.ms.consec_time_count = 0;
                return Ok(());
            }
            if (f & TF_KEY) != 0 {
                let is_key_hidden_mod = Some(id) == self.vocab.key_hidden_id
                    && self.state.ms.prev_is_key_sig(&self.vocab, true);
                if !self.opts.syntax_only
                    && !self
                        .state
                        .ms
                        .key_token_allowed(id, &self.vocab, &self.opts, true)
                {
                    return Err(format!("header/mid-bar key cap exceeded {tok:?}"));
                }
                if !is_key_hidden_mod {
                    if self.state.ms.header_open {
                        let hdr = self
                            .state
                            .ms
                            .cur_hdr_tuple
                            .get_or_insert([None, None, None]);
                        hdr[1] = Some(id);
                        self.state.ms.header_keys += 1;
                    } else {
                        self.state.ms.midbar_keys += 1;
                    }
                }
                self.state.ms.last_was_time = false;
                self.state.ms.consec_time_count = 0;
                return Ok(());
            }
            // TF_TIME_TOK
            if !self.opts.syntax_only {
                if !self.state.ms.header_time_ok(&self.opts) {
                    return Err(format!("consecutive or capped time token {tok:?}"));
                }
                if self.vocab.is_pickup_short_time[id]
                    && !self.state.ms.short_pickup_time_ok(&self.vocab, &self.opts)
                {
                    return Err(format!("spurious mid-bar pickup time {tok:?}"));
                }
            }
            let is_second_time =
                self.state.ms.last_was_time && self.state.ms.consec_time_count == 1;
            if !is_second_time {
                if self.state.ms.header_open {
                    let hdr = self
                        .state
                        .ms
                        .cur_hdr_tuple
                        .get_or_insert([None, None, None]);
                    hdr[2] = Some(id);
                    self.state.ms.header_times += 1;
                } else {
                    self.state.ms.midbar_times += 1;
                }
            }
            let tr = self.vocab.time_rat[id].and_then(|(_, r)| r);
            self.state.ms.apply_tsig(tr, is_second_time);
            if tr.is_none() {
                // time-senza-misura / mensur-* clears staff-specific tsig at bar start
                let staff_idx = if self.state.ms.header_open {
                    self.state.ms.header_times.saturating_sub(1)
                } else {
                    self.state.ms.staves_in_bar
                };
                if self.state.ms.vcurs_rat.iter().all(|v| v.num == 0) {
                    self.state.ms.tsig_rat_by_staff.remove(&staff_idx);
                    self.state.ms.pending_tsig_rat_by_staff.remove(&staff_idx);
                    self.state.ms.alt_tsig_pair_by_staff.remove(&staff_idx);
                    self.state.ms.alt_parity_by_staff.remove(&staff_idx);
                    self.state
                        .ms
                        .pending_alt_tsig_pair_by_staff
                        .remove(&staff_idx);
                }
            }
            self.state.ms.last_was_time = true;
            self.state.ms.consec_time_count = if is_second_time { 2 } else { 1 };
            return Ok(());
        }

        self.state.ms.last_was_time = false;
        self.state.ms.consec_time_count = 0;
        self.state.ms.close_header_on_measure_start();

        if (f & TF_BAR_LIKE) != 0 {
            if !self.opts.syntax_only && self.state.ms.has_open_tuplet() {
                return Err(format!("unclosed tuplet before bar marker {tok:?}"));
            }
            if self.opts.syntax_only {
                self.state.ms.clear_open_tuplet();
            }
            if !self.opts.syntax_only && self.opts.strict {
                let len_rec = self.state.ms.recent.len();
                if len_rec >= 2
                    && (self.vocab.flags[self.state.ms.recent[len_rec - 2]] & TF_BAR_LIKE) != 0
                {
                    return Err("duplicate bar marker".to_string());
                }
            }
            if self.state.ms.bar_has_bar_rest && !self.state.ms.bar_has_pitched {
                self.state.ms.consec_bar_rest_bars += 1;
            } else {
                self.state.ms.consec_bar_rest_bars = 0;
            }
            if !self.opts.syntax_only {
                if !self.state.ms.cur_bar_tokens.is_empty() {
                    self.state.ms.commit_staff_bar_notes();
                } else {
                    self.state.ms.cur_staff_bar_notes.clear();
                }
                self.state.ms.record_completed_bar(&self.vocab);
            }
            self.state.ms.bars_in_system += 1;
            self.state.sys_bars_syntax += 1;
            self.state.ms.cur_bar_tokens.clear();
            self.state.ms.tokens_since_bar = 0;
            self.state.ms.bar_has_pitched = false;
            self.state.ms.bar_has_bar_rest = false;
            self.state.ms.seg_has_bar_rest = false;
            self.state.ms.staves_in_bar = 0;
            self.state.ms.reset_event_guards();
            self.state.ms.bar_has_cue = false;

            let had_pending = !self.state.ms.pending_tsig_rat_by_staff.is_empty()
                || self.state.ms.pending_tsig_rat.is_some();
            let pend_staff: Vec<(usize, Rat)> = self
                .state
                .ms
                .pending_tsig_rat_by_staff
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect();
            for (s_idx, pbr) in pend_staff {
                self.state.ms.tsig_rat_by_staff.insert(s_idx, pbr);
                if let Some(pair) = self
                    .state
                    .ms
                    .pending_alt_tsig_pair_by_staff
                    .get(&s_idx)
                    .copied()
                {
                    self.state.ms.alt_tsig_pair_by_staff.insert(s_idx, pair);
                    self.state.ms.alt_parity_by_staff.insert(s_idx, 0);
                } else {
                    self.state.ms.alt_tsig_pair_by_staff.remove(&s_idx);
                    self.state.ms.alt_parity_by_staff.remove(&s_idx);
                }
            }
            self.state.ms.pending_tsig_rat_by_staff.clear();
            self.state.ms.pending_alt_tsig_pair_by_staff.clear();

            if let Some(pt) = self.state.ms.pending_tsig_rat.take() {
                self.state.ms.tsig_rat = Some(pt);
                if let Some(pair) = self.state.ms.pending_alt_tsig_pair.take() {
                    self.state.ms.alt_tsig_pair = Some(pair);
                    self.state.ms.alt_parity = 0;
                } else {
                    self.state.ms.alt_tsig_pair = None;
                    self.state.ms.alt_parity = 0;
                }
            }
            if !had_pending {
                if let Some((a, b)) = self.state.ms.alt_tsig_pair {
                    self.state.ms.alt_parity ^= 1;
                    self.state.ms.tsig_rat =
                        Some(if self.state.ms.alt_parity == 0 { a } else { b });
                }
                let staff_pairs: Vec<(usize, (Rat, Rat))> = self
                    .state
                    .ms
                    .alt_tsig_pair_by_staff
                    .iter()
                    .map(|(&k, &v)| (k, v))
                    .collect();
                for (s_idx, (a, b)) in staff_pairs {
                    let p = self
                        .state
                        .ms
                        .alt_parity_by_staff
                        .get(&s_idx)
                        .copied()
                        .unwrap_or(0)
                        ^ 1;
                    self.state.ms.alt_parity_by_staff.insert(s_idx, p);
                    self.state
                        .ms
                        .tsig_rat_by_staff
                        .insert(s_idx, if p == 0 { a } else { b });
                }
            }

            self.state.ms.seg_last.clear();
            self.state.ms.seg_last.push(false);
            self.state.ms.seg = 0;
            self.state.ms.depth.clear();
            self.state.ms.depth.push(0);
            self.state.ms.opened.clear();
            self.state.ms.vcurs_rat.clear();
            self.state.ms.vcurs_rat.push(Rat::ZERO);
            self.state.ms.vscales.clear();
            self.state.ms.vscales.push(Vec::new());
            self.state.ms.vscale_open_rat.clear();
            self.state.ms.vscale_open_rat.push(Vec::new());
            self.state.ms.ev_base_rat = None;
            self.state.ms.ev_dots = 0;
            self.state.ms.ev_chord = false;
            self.state.ms.ev_grace = false;
            self.state.ms.ev_mods = 0;
            self.state.ms.ev_alters = 0;
            self.state.ms.ev_step = None;
            self.state.ms.ev_oct = None;
            self.state.ms.ev_alter = 0;
            self.state.ms.ev_tie_start = false;
            self.state.ms.ev_tie_stop = false;
            self.state.ms.onset_pitches.clear();
            self.state.ms.onset_last_midi = None;
            self.state.ms.chords_on_onset = 0;
            self.state.ms.grace_run = 0;
            return Ok(());
        }

        if (f & TF_STAFF_SEP) != 0 {
            if !self.opts.syntax_only && self.state.ms.has_open_tuplet() {
                return Err("unclosed tuplet before <staff>".to_string());
            }
            if self.opts.syntax_only {
                self.state.ms.clear_open_tuplet();
            }
            let max_seps = self.state.effective_max_staff_seps(&self.opts);
            if self.state.ms.staves_in_bar >= max_seps {
                return Err(format!("staves per bar cap exceeded ({max_seps})"));
            }
            if !self.opts.syntax_only {
                self.state.ms.commit_staff_bar_notes();
            }
            self.state.ms.staves_in_bar += 1;
            let cur_staves = 1 + self.state.ms.staves_in_bar;
            if cur_staves > self.state.max_bar_staves_in_cur_sys {
                self.state.max_bar_staves_in_cur_sys = cur_staves;
            }
            self.state.ms.seg_has_bar_rest = false;
            self.state.ms.reset_event_guards();
            self.state.ms.seg_last.clear();
            self.state.ms.seg_last.push(false);
            self.state.ms.seg = 0;
            self.state.ms.depth.clear();
            self.state.ms.depth.push(0);
            self.state.ms.opened.clear();
            self.state.ms.vcurs_rat.clear();
            self.state.ms.vcurs_rat.push(Rat::ZERO);
            self.state.ms.vscales.clear();
            self.state.ms.vscales.push(Vec::new());
            self.state.ms.vscale_open_rat.clear();
            self.state.ms.vscale_open_rat.push(Vec::new());
            self.state.ms.ev_base_rat = None;
            self.state.ms.ev_dots = 0;
            self.state.ms.ev_chord = false;
            self.state.ms.ev_grace = false;
            self.state.ms.ev_mods = 0;
            self.state.ms.ev_alters = 0;
            self.state.ms.ev_step = None;
            self.state.ms.ev_oct = None;
            self.state.ms.ev_alter = 0;
            self.state.ms.ev_tie_start = false;
            self.state.ms.ev_tie_stop = false;
            self.state.ms.onset_pitches.clear();
            self.state.ms.onset_last_midi = None;
            self.state.ms.chords_on_onset = 0;
            self.state.ms.grace_run = 0;
            return Ok(());
        }

        if (f & TF_VOICE) != 0 {
            if !self.opts.syntax_only && self.state.ms.has_open_tuplet() {
                return Err(format!("unclosed tuplet before voice marker {tok:?}"));
            }
            if self.opts.syntax_only {
                self.state.ms.clear_open_tuplet();
            }
            let n = self.vocab.voice_num[id];
            if !self.opts.syntax_only {
                let len_rec = self.state.ms.recent.len();
                if !self.opts.pure_cfg_rational
                    && len_rec >= 2
                    && self.state.ms.recent[len_rec - 2] == id
                {
                    return Err(format!("duplicate voice marker {tok:?}"));
                }
                if !self.opts.pure_cfg_rational
                    && self.state.ms.voice_switch_run >= MAX_CONSEC_VOICE_SWITCHES
                {
                    return Err("consecutive voice switch cap exceeded".to_string());
                }
                if self.opts.strict
                    && n != 1
                    && !self.state.ms.opened.contains(&(n - 1))
                    && !self.state.ms.opened.contains(&n)
                {
                    return Err(format!("non-sequential voice {tok:?}"));
                }
            }
            self.state.ms.grow_seg(n as usize);
            self.state.ms.seg = (n - 1) as usize;
            self.state.ms.opened.insert(n);
            self.state.ms.chords_on_onset = 0;
            self.state.ms.grace_run = 0;
            self.state.ms.onset_pitches.clear();
            self.state.ms.onset_last_midi = None;
            self.state.ms.seg_has_bar_rest = false;
            self.state.ms.voice_switch_run += 1;
            return Ok(());
        }

        if let Some((a, n)) = self.vocab.tuplet_start_ratio[id] {
            if !self.opts.syntax_only
                && (self.state.ms.depth[self.state.ms.seg] + self.state.ms.pending
                    >= self.opts.max_tuplet_depth
                    || (self.opts.strict && self.state.ms.bar_is_full(&self.opts)))
            {
                return Err(format!("tuplet-start blocked: {tok:?}"));
            }
            self.state.ms.pending += 1;
            self.state.ms.pend_spans.push((a as i64, n as i64));
            return Ok(());
        }

        if (f & TF_TUP_OPEN) != 0 {
            if !self.opts.syntax_only
                && (self.state.ms.depth[self.state.ms.seg] + self.state.ms.pending
                    >= self.opts.max_tuplet_depth
                    || (self.opts.strict && self.state.ms.bar_is_full(&self.opts)))
            {
                return Err("tup-open blocked".to_string());
            }
            self.state.ms.comp_num = 0;
            self.state.ms.comp_digits = 0;
            self.state.ms.comp_val = 0;
            return Ok(());
        }

        if (f & TF_TUPLET_KW) != 0 {
            if !self.opts.syntax_only
                && (self.state.ms.depth[self.state.ms.seg] + self.state.ms.pending
                    >= self.opts.max_tuplet_depth
                    || (self.opts.strict && self.state.ms.bar_is_full(&self.opts)))
            {
                return Err("tuplet-start blocked".to_string());
            }
            self.state.ms.comp_num = 0;
            self.state.ms.comp_digits = 0;
            self.state.ms.comp_val = 0;
            self.state.ms.comp_mode = CompMode::TupletA;
            return Ok(());
        }

        if (f & TF_TUPLET_STOP) != 0 {
            let cap_escape = !self.opts.pure_cfg_rational
                && (self.state.ms.sys_is_capped()
                    || self.state.ms.tokens_since_bar
                        >= self.state.ms.effective_max_tokens_per_bar());
            if !self.opts.syntax_only && !cap_escape && !self.state.ms.can_close_tuplet(&self.opts) {
                return Err(if self.state.ms.depth[self.state.ms.seg] == 0 {
                    format!("unmatched {tok:?}")
                } else {
                    format!("empty zero-tick tuplet close {tok:?}")
                });
            }
            if self.state.ms.depth[self.state.ms.seg] > 0 {
                self.state.ms.depth[self.state.ms.seg] -= 1;
                self.state.ms.vscales[self.state.ms.seg].pop();
                self.state.ms.vscale_open_rat[self.state.ms.seg].pop();
            }
            return Ok(());
        }

        if (f & TF_GRACE) != 0 {
            if !self.opts.syntax_only
                && !self.opts.pure_cfg_rational
                && self.state.ms.grace_run >= MAX_CONSECUTIVE_GRACE
            {
                return Err("grace run cap exceeded".to_string());
            }
            self.state.ms.grace_run += 1;
            self.state.ms.chords_on_onset = 0;
            self.state.ms.onset_pitches.clear();
            self.state.ms.onset_last_midi = None;
            self.state.ms.reset_event_guards();
            self.state.ms.mode = MusicMode::Grace;
            return Ok(());
        }

        if (f & TF_LEGACY_DIR) != 0 {
            if !self.opts.syntax_only {
                let len_rec = self.state.ms.recent.len();
                let prev_tok = if len_rec >= 2 {
                    Some(self.state.ms.recent[len_rec - 2])
                } else {
                    None
                };
                if !self.opts.pure_cfg_rational
                    && (self.state.ms.dir_run >= MAX_CONSEC_DIR_TOKENS
                        || self.state.ms.last_dir_tok == Some(id)
                        || prev_tok == Some(id))
                {
                    return Err(format!("consecutive or capped direction token {tok:?}"));
                }
                if Some(id) == self.vocab.hairpin_stop_id {
                    if !self.state.ms.in_hairpin {
                        return Err("orphan hairpin-stop without open hairpin".to_string());
                    }
                    self.state.ms.in_hairpin = false;
                } else if self.vocab.is_hairpin_start_legacy[id] {
                    self.state.ms.in_hairpin = true;
                }
                self.state.ms.dir_run += 1;
                self.state.ms.last_dir_tok = Some(id);
            }
            return Ok(());
        }

        if self.opts.allow_percussion_tab && (f & TF_UNPITCHED) != 0 {
            self.state.ms.reset_event_guards();
            self.state.ms.mode = MusicMode::Unpitched;
            return Ok(());
        }

        if (f & TF_CHORD) != 0 {
            if !self.opts.syntax_only {
                if !self.state.ms.seg_last[self.state.ms.seg] {
                    return Err("dangling chord marker".to_string());
                }
                if !self.opts.pure_cfg_rational
                    && self.state.ms.chords_on_onset >= MAX_CHORDS_PER_ONSET
                {
                    return Err("chord cap exceeded".to_string());
                }
                if self.opts.enforce_chord_order
                    && !self.state.ms.can_extend_chord(&self.vocab, &self.opts)
                {
                    return Err("no valid higher chord pitch available".to_string());
                }
            }
            self.state.ms.chords_on_onset += 1;
            self.state.ms.ev_chord = true;
            self.state.ms.reset_event_guards();
            self.state.ms.mode = MusicMode::Chord;
            return Ok(());
        }

        if (f & (TF_DUR | TF_REST | TF_BAR_REST)) != 0 {
            if let Some(d_rat) = self.vocab.dur_rat[id] {
                if self.state.ms.blocks_duration(d_rat, &self.opts) {
                    return Err(format!("duration {tok:?} overshoots bar capacity"));
                }
                self.state.ms.sys_has_event = true;
                self.state.ms.reset_event_guards();
                self.state.ms.drain_tuplets();
                self.state.ms.onset_pitches.clear();
                self.state.ms.onset_last_midi = None;
                self.state.ms.alter_seen = false;
                self.state.ms.dot_seen = false;
                self.state.ms.ev_base_rat = Some(d_rat);
                self.state.ms.ev_dots = 0;
                self.state.ms.ev_grace = false;
                self.state.ms.ev_mods = 0;
                self.state.ms.ev_alters = 0;
                self.state.ms.ev_step = None;
                self.state.ms.ev_oct = None;
                self.state.ms.ev_alter = 0;
                self.state.ms.ev_tie_start = false;
                self.state.ms.ev_tie_stop = false;
                self.state.ms.chords_on_onset = 0;
                self.state.ms.grace_run = 0;
                self.state.ms.bar_has_pitched = true;
                self.state.ms.consec_bar_rest_bars = 0;
                self.state.ms.seg_has_bar_rest = false;
                if !self.opts.syntax_only {
                    self.state.ms.cur_staff_bar_notes.push(id);
                }
                self.state.ms.mode = MusicMode::Dur;
                return Ok(());
            }
            if (f & TF_REST) != 0 {
                if self.state.ms.bar_is_full(&self.opts) {
                    return Err("rest blocked in full bar".to_string());
                }
                self.state.ms.sys_has_event = true;
                self.state.ms.reset_event_guards();
                self.state.ms.drain_tuplets();
                self.state.ms.onset_pitches.clear();
                self.state.ms.onset_last_midi = None;
                self.state.ms.ev_base_rat = None;
                self.state.ms.ev_dots = 0;
                self.state.ms.ev_mods = 0;
                self.state.ms.ev_alters = 0;
                self.state.ms.chords_on_onset = 0;
                self.state.ms.grace_run = 0;
                self.state.ms.seg_has_bar_rest = false;
                self.state.ms.mode = MusicMode::Rest;
                return Ok(());
            }
            // TF_BAR_REST
            if !self.opts.syntax_only {
                if self.state.ms.dup_bar_rest_blocked(&self.opts) {
                    return Err("duplicate bar-rest in same voice segment".to_string());
                }
                if !self.opts.pure_cfg_rational
                    && !self.state.ms.bar_has_pitched
                    && self.state.ms.consec_bar_rest_bars >= MAX_CONSECUTIVE_BAR_REST
                {
                    return Err("consecutive bar-rest cap exceeded".to_string());
                }
                if self.opts.strict
                    && (self.state.ms.bar_is_full(&self.opts)
                        || self.state.ms.vcurs_rat[self.state.ms.seg].num > 0)
                {
                    return Err("bar-rest blocked in non-empty/full bar".to_string());
                }
            }
            self.state.ms.sys_has_event = true;
            self.state.ms.reset_event_guards();
            self.state.ms.drain_tuplets();
            self.state.ms.drained_scale_rat();
            self.state.ms.onset_pitches.clear();
            self.state.ms.onset_last_midi = None;
            if let Some(ts_rat) = self.state.ms.active_tsig_rat() {
                let seg = self.state.ms.seg;
                if self.state.ms.seg_has_bar_rest
                    && !self.opts.strict
                    && self.opts.pure_cfg_rational
                {
                    self.state.ms.vcurs_rat[seg] = self.state.ms.vcurs_rat[seg].add(ts_rat);
                } else if ts_rat.cmp_rat(self.state.ms.vcurs_rat[seg]) > 0 {
                    self.state.ms.vcurs_rat[seg] = ts_rat;
                }
            }
            self.state.ms.ev_base_rat = None;
            self.state.ms.ev_dots = 0;
            self.state.ms.ev_mods = 0;
            self.state.ms.ev_alters = 0;
            self.state.ms.seg_last[self.state.ms.seg] = false;
            self.state.ms.chords_on_onset = 0;
            self.state.ms.grace_run = 0;
            self.state.ms.bar_has_bar_rest = true;
            self.state.ms.seg_has_bar_rest = true;
            return Ok(());
        }

        Err(format!(
            "unexpected token {tok:?} in mode {:?}",
            self.state.ms.mode
        ))
    }

    // -----------------------------------------------------------------------
    // Masking & Token Selection
    // -----------------------------------------------------------------------

    /// Fill `out_mask[..vocab.len()]` with `1` for legal token IDs and `0` otherwise.
    /// Returns `true` iff `<eos>` is legal in the current state.
    pub fn allowed_mask_into(&self, out_mask: &mut [u8], opts: &DecodeSelectOptions) -> bool {
        let n = out_mask.len().min(self.vocab.len());
        out_mask[..n].fill(0);
        let eos_ok = self.compute_allowed_mask_raw(&mut out_mask[..n], opts);
        if eos_ok {
            if let Some(eid) = self.vocab.eos_id {
                if eid < n {
                    out_mask[eid] = 1;
                }
            }
        }
        let legal_count = out_mask[..n].iter().filter(|&&m| m != 0).count();
        self.legal_signal.set(legal_count, legal_count == 0);
        eos_ok
    }

    /// Return all legal token IDs for the current state (including `<eos>` iff legal).
    pub fn allowed_ids(&self, opts: &DecodeSelectOptions) -> Vec<usize> {
        let mut mask = vec![0u8; self.vocab.len()];
        self.allowed_mask_into(&mut mask, opts);
        mask.iter()
            .enumerate()
            .filter_map(|(i, &m)| if m != 0 { Some(i) } else { None })
            .collect()
    }

    /// Select the highest-scoring legal token ID from `logits` under FSA + decode guards.
    pub fn select_next_token(&self, logits: &[f32], opts: &DecodeSelectOptions) -> usize {
        let n = logits.len().min(self.vocab.len());
        if n == 0 {
            self.legal_signal.set(0, true);
            return 0;
        }
        let mut mask = vec![0u8; n];
        self.allowed_mask_into(&mut mask, opts);

        let mut viable_legal_count = 0usize;
        let mut first_legal: Option<usize> = None;
        let mut best_id = None;
        let mut best_val = f32::NEG_INFINITY;
        for i in 0..n {
            if mask[i] == 0 {
                continue;
            }
            if first_legal.is_none() {
                first_legal = Some(i);
            }
            let v = logits[i];
            if v > f32::NEG_INFINITY {
                viable_legal_count += 1;
            }
            if v > best_val {
                best_val = v;
                best_id = Some(i);
            }
        }
        if let Some(bid) = best_id {
            self.legal_signal.set(viable_legal_count, false);
            return bid;
        }
        self.legal_signal.set(0, true);
        if let Some(fl) = first_legal {
            return fl;
        }

        // Fallback: unconstrained argmax over finite logits
        let mut fb_id = 0usize;
        let mut fb_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate().take(n) {
            if v > fb_val {
                fb_val = v;
                fb_id = i;
            }
        }
        fb_id
    }

    /// Select the highest-scoring legal token ID and compute lazy-softmax [`TokenUncertaintyStat`].
    pub fn select_next_token_with_stats(
        &self,
        logits: &[f32],
        opts: &DecodeSelectOptions,
        stats_opts: &SelectTokenStatsOptions,
    ) -> TokenUncertaintyStat {
        let n = logits.len().min(self.vocab.len());
        if n == 0 {
            self.legal_signal.set(0, true);
            return TokenUncertaintyStat {
                best_id: 0,
                second_id: None,
                margin: f32::INFINITY,
                top1_logit: 0.0,
                second_logit: f32::NEG_INFINITY,
                entropy: 0.0,
                top1_prob: 1.0,
                top2_prob: 0.0,
                cand_deltas: None,
            };
        }

        let mut mask = vec![0u8; n];
        self.allowed_mask_into(&mut mask, opts);

        let mut viable_legal_count = 0usize;
        let mut first_legal: Option<usize> = None;
        let mut best_id: Option<usize> = None;
        let mut best_val = f32::NEG_INFINITY;
        let mut second_id: Option<usize> = None;
        let mut second_val = f32::NEG_INFINITY;

        for i in 0..n {
            if mask[i] == 0 {
                continue;
            }
            if first_legal.is_none() {
                first_legal = Some(i);
            }
            let v = logits[i];
            if v > f32::NEG_INFINITY {
                viable_legal_count += 1;
            }
            if v > best_val {
                second_val = best_val;
                second_id = best_id;
                best_val = v;
                best_id = Some(i);
            } else if v > second_val {
                second_val = v;
                second_id = Some(i);
            }
        }

        if let Some(bid) = best_id.or(first_legal) {
            if best_id.is_some() {
                self.legal_signal.set(viable_legal_count, false);
            } else {
                self.legal_signal.set(0, true);
            }
            let eff_best_val = if best_id.is_some() {
                best_val
            } else {
                logits[bid]
            };
            return build_lazy_stat(
                bid,
                eff_best_val,
                second_id,
                second_val,
                |cb| {
                    for i in 0..n {
                        if mask[i] != 0 {
                            cb(logits[i]);
                        }
                    }
                },
                stats_opts,
            );
        }

        self.legal_signal.set(0, true);

        // Unconstrained fallback if all legal logits were -inf/NaN
        let mut fb_best = 0usize;
        let mut fb_best_val = f32::NEG_INFINITY;
        let mut fb_second: Option<usize> = None;
        let mut fb_second_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate().take(n) {
            if v > fb_best_val {
                fb_second_val = fb_best_val;
                fb_second = Some(fb_best);
                fb_best_val = v;
                fb_best = i;
            } else if v > fb_second_val {
                fb_second_val = v;
                fb_second = Some(i);
            }
        }
        build_lazy_stat(
            fb_best,
            fb_best_val,
            fb_second,
            fb_second_val,
            |cb| {
                for &v in logits.iter().take(n) {
                    cb(v);
                }
            },
            stats_opts,
        )
    }

    fn compute_allowed_mask_raw(&self, mask: &mut [u8], opts: &DecodeSelectOptions) -> bool {
        let n = mask.len();
        let set_id = |mask: &mut [u8], id: usize| {
            if id < mask.len() {
                mask[id] = 1;
            }
        };
        let set_slice = |mask: &mut [u8], ids: &[usize]| {
            for &id in ids {
                if id < mask.len() {
                    mask[id] = 1;
                }
            }
        };

        // 1. Active Layer 3 text span
        if self.state.in_text_span {
            if !self.opts.pure_cfg_rational
                && (self.state.text_span_tokens >= MAX_LAYER3_SPAN_TOKENS
                    || self.sys_lyr_should_force_close())
            {
                if let Some(cid) = self.vocab.text_close_id {
                    set_id(mask, cid);
                }
                return false;
            }
            set_slice(mask, &self.vocab.lut_layer3_body);
            if let Some(cid) = self.vocab.text_close_id {
                set_id(mask, cid);
            }
            return false;
        }

        // 2. Active mini-states
        if self.state.in_time_expr {
            let is_leading = self.state.time_expr_tokens.last().is_none_or(|&last| {
                Some(last) == self.vocab.time_plus_id || Some(last) == self.vocab.time_slash_id
            });
            if self.opts.strict && is_leading {
                set_slice(mask, &self.vocab.lut_uint_pos);
            } else {
                set_slice(mask, &self.vocab.lut_uint_args);
            }
            if !self.state.time_expr_tokens.is_empty() {
                let last_plus = self
                    .state
                    .time_expr_tokens
                    .iter()
                    .rposition(|&x| Some(x) == self.vocab.time_plus_id);
                let seg_start = last_plus.map_or(0, |p| p + 1);
                let has_slash = self.state.time_expr_tokens[seg_start..]
                    .iter()
                    .any(|&x| Some(x) == self.vocab.time_slash_id);
                if !self.opts.strict || !is_leading {
                    if let Some(pid) = self.vocab.time_plus_id {
                        set_id(mask, pid);
                    }
                    if !has_slash {
                        if let Some(sid) = self.vocab.time_slash_id {
                            set_id(mask, sid);
                        }
                    }
                    let close_ok = if self.opts.strict {
                        self.parse_time_expr_rat(&self.state.time_expr_tokens)
                            .is_some()
                    } else {
                        true
                    };
                    if close_ok {
                        if let Some(cid) = self.vocab.time_close_id {
                            set_id(mask, cid);
                        }
                    }
                }
            }
            return false;
        }

        if self.state.expect_group_symbol {
            set_slice(mask, &self.vocab.lut_group_symbols);
            return false;
        }

        if self.state.expect_part_target {
            // Strict narrowing: {<staff-def>, <part_name>}; <part_name> is exempt from
            // textGateBlocked & recentL3Tags!
            if let Some(sd_id) = self.vocab.staff_def_id {
                if self.staff_def_allowed_now().is_ok() {
                    set_id(mask, sd_id);
                }
            }
            if let Some(pn_id) = self.vocab.part_name_id {
                set_id(mask, pn_id);
            }
            return false;
        }

        if self.state.expect_mid_barline {
            set_slice(mask, &self.vocab.lut_mid_barlines);
            return false;
        }

        if self.state.in_custom_key {
            set_slice(mask, &self.vocab.lut_custom_key);
            return false;
        }

        if self.state.in_volta_expr {
            let need_pos = self.state.volta_expr_tokens.last().is_none_or(|&last| {
                Some(last) == self.vocab.volta_comma_id || Some(last) == self.vocab.volta_dash_id
            });
            if need_pos {
                set_slice(mask, &self.vocab.lut_uint_pos);
            } else {
                set_slice(mask, &self.vocab.lut_uint_args);
                if let Some(cid) = self.vocab.volta_comma_id {
                    set_id(mask, cid);
                }
                if let Some(clid) = self.vocab.volta_close_id {
                    set_id(mask, clid);
                }
                let last_comma = self
                    .state
                    .volta_expr_tokens
                    .iter()
                    .rposition(|&x| Some(x) == self.vocab.volta_comma_id);
                let seg_start = last_comma.map_or(0, |p| p + 1);
                let has_dash = self.state.volta_expr_tokens[seg_start..]
                    .iter()
                    .any(|&x| Some(x) == self.vocab.volta_dash_id);
                if !has_dash {
                    if let Some(did) = self.vocab.volta_dash_id {
                        set_id(mask, did);
                    }
                }
            }
            return false;
        }

        if self.state.rep_count_state == 1 {
            set_slice(mask, &self.vocab.lut_uint_pos);
            return false;
        }

        if self.state.in_fret_grid {
            set_slice(mask, &self.vocab.lut_uint_args);
            set_slice(mask, &self.vocab.lut_fret_grid);
            return false;
        }

        if self.state.in_tempo_eq {
            set_slice(mask, &self.vocab.lut_uint_args);
            set_slice(mask, &self.vocab.lut_tempo_eq);
            return false;
        }

        if self.state.harp_pedal_left > 0 {
            set_slice(mask, &self.vocab.lut_harp_pedal);
            return false;
        }

        if self.state.in_harp_pedal_change {
            set_slice(mask, &self.vocab.lut_harp_pedal_change);
            return false;
        }

        if self.state.in_tuning_custom {
            set_slice(mask, &self.vocab.lut_uint_args);
            set_slice(mask, &self.vocab.lut_tuning_custom);
            return false;
        }

        if self.state.in_acc_reg {
            set_slice(mask, &self.vocab.lut_acc_reg);
            return false;
        }

        if self.state.in_fb {
            set_slice(mask, &self.vocab.lut_fb);
            return false;
        }

        if self.state.rest_disp_expect_oct {
            set_slice(mask, &self.vocab.lut_oct);
            return false;
        }

        if self.state.harm_state != HarmState::None {
            for &id in &self.vocab.lut_harm_v5 {
                if id < n && self.is_harm_v5_allowed(id) {
                    mask[id] = 1;
                }
            }
            return false;
        }

        if self.state.tempo_substate != TempoSubstate::None {
            for &id in &self.vocab.lut_tempo_v5 {
                if id < n && self.is_tempo_v5_allowed(id) {
                    mask[id] = 1;
                }
            }
            return false;
        }

        if self.state.transpose_args_left > 0 {
            set_slice(mask, &self.vocab.lut_transpose_args);
            return false;
        }

        if self.state.multirest_state == 1 {
            set_slice(mask, &self.vocab.lut_uint_pos);
            return false;
        }

        // tup-open mini-states (up to MAX_TUPLET_VAL=32, A != N)
        if let Some(tmode) = self.state.tup_mode {
            match tmode {
                TupMode::A => {
                    if self.state.tup_a_digits == 0 {
                        for &id in &self.vocab.lut_uint_pos {
                            if self.vocab.uint_val[id].is_some_and(|v| v <= MAX_TUPLET_VAL) {
                                set_id(mask, id);
                            }
                        }
                    } else {
                        if let Some(cid) = self.vocab.colon_id {
                            set_id(mask, cid);
                        }
                        let a_val = self.state.tup_a_val;
                        for &id in &self.vocab.lut_uint_args {
                            let tok = self.vocab.tokens[id].as_str();
                            let uv = self.vocab.uint_val[id].unwrap_or(999);
                            let can_extend_a = tok.len() == 1
                                && self.state.tup_a_digits == 1
                                && a_val * 10 + uv <= MAX_TUPLET_VAL;
                            let can_legacy_n = (self.vocab.flags[id] & TF_UINT_POS) != 0
                                && uv <= MAX_TUPLET_VAL
                                && uv != a_val;
                            if can_extend_a || can_legacy_n {
                                set_id(mask, id);
                            }
                        }
                    }
                    return false;
                }
                TupMode::AOrLegacyN => {
                    if self.state.tup_second_is_single_digit
                        && self.state.tup_a_digits == 1
                        && self.state.tup_a_val * 10 + self.state.tup_second_val <= MAX_TUPLET_VAL
                    {
                        if let Some(cid) = self.vocab.colon_id {
                            set_id(mask, cid);
                        }
                    }
                    let a_val = self.state.tup_a_val;
                    let n_val = self.state.tup_second_val;
                    if n_val > 0 && n_val != a_val && n_val <= MAX_TUPLET_VAL {
                        let mut scratch = self.clone();
                        if scratch.commit_tuplet_ratio(a_val, n_val).is_ok() {
                            scratch.allowed_normal_music_into(mask, opts);
                        }
                    }
                    return false;
                }
                TupMode::NColon => {
                    let a_val = self.state.tup_a_val;
                    if self.state.tup_n_digits == 0 {
                        for &id in &self.vocab.lut_uint_pos {
                            if let Some(v) = self.vocab.uint_val[id] {
                                if v <= MAX_TUPLET_VAL && (v != a_val || v * 10 <= MAX_TUPLET_VAL) {
                                    set_id(mask, id);
                                }
                            }
                        }
                        return false;
                    }
                    if self.state.tup_n_digits == 1 {
                        for &id in &self.vocab.lut_digits {
                            let dv = self.vocab.digit_val[id] as u16;
                            let nv = self.state.tup_n_val * 10 + dv;
                            if nv <= MAX_TUPLET_VAL && nv != a_val {
                                set_id(mask, id);
                            }
                        }
                    }
                    let n_val = self.state.tup_n_val;
                    if n_val > 0 && n_val != a_val && n_val <= MAX_TUPLET_VAL {
                        let mut scratch = self.clone();
                        if scratch.commit_tuplet_ratio(a_val, n_val).is_ok() {
                            scratch.allowed_normal_music_into(mask, opts);
                        }
                    }
                    return false;
                }
            }
        }

        let eos_ok = self.allowed_normal_music_into(mask, opts);
        if self.state.multirest_state == 2 || self.state.rep_count_state == 2 {
            set_slice(mask, &self.vocab.lut_uint_args);
        }
        if self.state.transpose_opt_oct {
            set_slice(mask, &self.vocab.lut_transpose_args);
        }
        eos_ok
    }

    fn allowed_normal_music_into(&self, mask: &mut [u8], opts: &DecodeSelectOptions) -> bool {
        let n = mask.len();
        let set_id = |mask: &mut [u8], id: usize| {
            if id < mask.len() {
                mask[id] = 1;
            }
        };
        let set_slice = |mask: &mut [u8], ids: &[usize]| {
            for &id in ids {
                if id < mask.len() {
                    mask[id] = 1;
                }
            }
        };

        // Compositional sub-modes (`time N / D`, `tuplet-start A / N`)
        match self.state.ms.comp_mode {
            CompMode::None => {}
            CompMode::TimeNum | CompMode::TupletA => {
                if self.state.ms.comp_digits == 0 {
                    set_slice(mask, &self.vocab.lut_nonzero_digits);
                } else if self.state.ms.comp_digits == 1 {
                    set_slice(mask, &self.vocab.lut_digits);
                    if let Some(sid) = self.vocab.slash_id {
                        set_id(mask, sid);
                    }
                } else if let Some(sid) = self.vocab.slash_id {
                    set_id(mask, sid);
                }
                return false;
            }
            CompMode::TimeDen => {
                if self.state.ms.comp_digits == 0 {
                    set_slice(mask, &self.vocab.lut_time_den_digits);
                    return false;
                }
                if self.state.ms.comp_val == 3 {
                    if let Some(d2) = self.vocab.digit_ids[2] {
                        set_id(mask, d2);
                    }
                    return false;
                }
                if self.state.ms.comp_val == 6 {
                    if let Some(d4) = self.vocab.digit_ids[4] {
                        set_id(mask, d4);
                    }
                    return false;
                }
                // comp_val == 1: '6' (for 16) OR boundary
                if let Some(d6) = self.vocab.digit_ids[6] {
                    set_id(mask, d6);
                }
                // Fall through to boundary with last_was_time=true, consec_time_count=2
                let mut scratch = self.clone();
                let r = Rat::new(scratch.state.ms.comp_num as i64 * 4, 1);
                scratch.state.ms.apply_tsig(Some(r), false);
                if scratch.state.caut_time_kw {
                    if let Some(snap) = scratch.state.caut_tsig_snap.take() {
                        scratch.state.restore_tsig_exact(snap);
                    }
                    scratch.state.caut_time_kw = false;
                }
                scratch.state.ms.comp_num = 0;
                scratch.state.ms.comp_digits = 0;
                scratch.state.ms.comp_val = 0;
                scratch.state.ms.comp_mode = CompMode::None;
                scratch.state.ms.mode = MusicMode::Bound;
                scratch.state.ms.last_was_time = true;
                scratch.state.ms.consec_time_count = 2;
                return scratch.allowed_normal_music_into(mask, opts);
            }
            CompMode::TupletN => {
                if self.state.ms.comp_digits == 0 {
                    set_slice(mask, &self.vocab.lut_nonzero_digits);
                    return false;
                }
                set_slice(mask, &self.vocab.lut_digits);
                let mut scratch = self.clone();
                scratch.state.ms.pending += 1;
                scratch.state.ms.pend_spans.push((
                    scratch.state.ms.comp_num as i64,
                    scratch.state.ms.comp_val as i64,
                ));
                scratch.state.ms.comp_mode = CompMode::None;
                scratch.state.ms.mode = MusicMode::Bound;
                scratch.allowed_normal_music_into(mask, opts);
                return false;
            }
        }

        // Core modes (Grace, Unpitched, Chord, Dur, Step, Rest)
        match self.state.ms.mode {
            MusicMode::Grace => {
                set_slice(mask, &self.vocab.lut_dur);
                if self.opts.allow_percussion_tab {
                    if let Some(uid) = self.vocab.unpitched_id {
                        set_id(mask, uid);
                    }
                }
                return false;
            }
            MusicMode::Unpitched => {
                for &id in &self.vocab.lut_dur {
                    if self.state.ms.ev_grace
                        || self.state.ms.ev_chord
                        || self.vocab.dur_rat[id]
                            .is_some_and(|r| !self.state.ms.blocks_duration(r, &self.opts))
                    {
                        set_id(mask, id);
                    }
                }
                return false;
            }
            MusicMode::Chord => {
                set_slice(mask, &self.vocab.lut_dur);
                if self.opts.allow_percussion_tab {
                    if let Some(uid) = self.vocab.unpitched_id {
                        set_id(mask, uid);
                    }
                }
                return false;
            }
            MusicMode::Dur => {
                if self.opts.enforce_chord_order
                    && self.state.ms.ev_chord
                    && self.state.ms.onset_last_midi.is_some()
                {
                    for &sid in &self.vocab.lut_step {
                        if let Some(semi) = self.vocab.step_semi[sid] {
                            if self.state.ms.chord_step_ok(
                                &self.vocab,
                                semi,
                                &self.state.ms.onset_pitches,
                                self.state.ms.onset_last_midi,
                            ) {
                                set_id(mask, sid);
                            }
                        }
                    }
                } else {
                    set_slice(mask, &self.vocab.lut_step);
                }
                return false;
            }
            MusicMode::Step => {
                if self.opts.enforce_chord_order
                    && self.state.ms.ev_chord
                    && self.state.ms.onset_last_midi.is_some()
                {
                    if let Some(step) = self.state.ms.ev_step {
                        for &oid in &self.vocab.lut_oct {
                            if let Some(ov) = self.vocab.oct_val[oid] {
                                if self.state.ms.chord_oct_ok(
                                    &self.vocab,
                                    step,
                                    ov,
                                    &self.state.ms.onset_pitches,
                                    self.state.ms.onset_last_midi,
                                ) {
                                    set_id(mask, oid);
                                }
                            }
                        }
                    }
                } else {
                    set_slice(mask, &self.vocab.lut_oct);
                }
                return false;
            }
            MusicMode::Rest => {
                if self.state.ms.bar_is_full(&self.opts) {
                    return false;
                }
                for &id in &self.vocab.lut_dur {
                    if self.vocab.dur_rat[id]
                        .is_some_and(|r| !self.state.ms.blocks_duration(r, &self.opts))
                    {
                        set_id(mask, id);
                    }
                }
                return false;
            }
            MusicMode::Bound | MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail => {
                // Handled uniformly below!
            }
        }

        // Safe span modes (`Bound`, `PitchTail`, `TieStart`, `RestTail`)
        let chord_alter_only = self.state.ms.mode == MusicMode::PitchTail
            && self.opts.enforce_chord_order
            && self.state.ms.ev_chord
            && self.state.ms.onset_last_midi.is_some()
            && self.state.ms.ev_step.is_some()
            && self.state.ms.ev_oct.is_some()
            && !self.state.ms.chord_pitch_ok(
                self.state.ms.ev_step.unwrap(),
                self.state.ms.ev_oct.unwrap(),
                self.state.ms.ev_alter,
                &self.state.ms.onset_pitches,
                self.state.ms.onset_last_midi,
            );

        if chord_alter_only {
            let step = self.state.ms.ev_step.unwrap();
            let oct = self.state.ms.ev_oct.unwrap();
            for &aid in &self.vocab.lut_alters {
                let alt = self.vocab.alter_semitone[aid].unwrap_or(0);
                if self.state.ms.chord_pitch_ok(
                    step,
                    oct,
                    alt,
                    &self.state.ms.onset_pitches,
                    self.state.ms.onset_last_midi,
                ) {
                    set_id(mask, aid);
                }
            }
            return false;
        }

        let bar_tok_capped = !self.opts.pure_cfg_rational
            && self.state.ms.tokens_since_bar >= self.state.ms.effective_max_tokens_per_bar();
        let sys_capped = !self.opts.pure_cfg_rational && self.state.ms.sys_is_capped();
        let not_capped = !sys_capped && !bar_tok_capped;

        // Decode anti-loop guards
        let text_gate_blocked = if self.opts.pure_cfg_rational {
            false
        } else {
            let thresh = if opts.mode_gate_conf_thresh.is_finite() {
                opts.mode_gate_conf_thresh
            } else {
                DEFAULT_MODE_GATE_CONF_THRESH
            };
            opts.text_gate_prob
                .is_some_and(|p| p.is_finite() && p < thresh)
        };
        let dir_span_blocked =
            !self.opts.pure_cfg_rational && self.state.consec_dir_spans >= MAX_CONSEC_DIR_SPANS;
        let blocked_p2_tag_id = if self.opts.pure_cfg_rational {
            None
        } else {
            let r = &self.state.recent_l3_tags;
            let len = r.len();
            if len >= 4
                && r[len - 4] == r[len - 2]
                && r[len - 3] == r[len - 1]
                && r[len - 4] != r[len - 3]
            {
                Some(r[len - 2])
            } else {
                None
            }
        };

        let after_barline = !self.opts.syntax_only
            && self.opts.strict
            && self
                .state
                .ms
                .recent
                .last()
                .is_some_and(|&last_id| (self.vocab.flags[last_id] & TF_BAR_LIKE) != 0);

        // Note/Tie/Rest tail modifiers
        if not_capped {
            if self.state.ms.mode == MusicMode::PitchTail {
                let chord_guard = self.opts.enforce_chord_order
                    && self.state.ms.ev_chord
                    && self.state.ms.onset_last_midi.is_some()
                    && self.state.ms.ev_step.is_some()
                    && self.state.ms.ev_oct.is_some();
                let alter_ok = (!self.opts.strict
                    || (!self.state.ms.alter_seen && !self.state.ms.dot_seen))
                    && (self.opts.strict
                        || self.opts.syntax_only
                        || self.opts.pure_cfg_rational
                        || self.state.ms.ev_alters < MAX_ALTERS_LAX);
                if alter_ok {
                    if chord_guard {
                        let step = self.state.ms.ev_step.unwrap();
                        let oct = self.state.ms.ev_oct.unwrap();
                        for &aid in &self.vocab.lut_alters {
                            let alt = self.vocab.alter_semitone[aid].unwrap_or(0);
                            if self.state.ms.chord_pitch_ok(
                                step,
                                oct,
                                alt,
                                &self.state.ms.onset_pitches,
                                self.state.ms.onset_last_midi,
                            ) {
                                set_id(mask, aid);
                            }
                        }
                    } else {
                        set_slice(mask, &self.vocab.lut_alters);
                    }
                }
                if self.state.ms.dot_ok(&self.opts) {
                    if let Some(did) = self.vocab.dot_id {
                        set_id(mask, did);
                    }
                }
                if let Some(ts_id) = self.vocab.tie_start_id {
                    set_id(mask, ts_id);
                }
                if let Some(te_id) = self.vocab.tie_stop_id {
                    set_id(mask, te_id);
                }
                if self.opts.syntax_only
                    || self.opts.pure_cfg_rational
                    || self.state.ms.ev_mods < MAX_MODS_PER_EVENT
                {
                    for i in 0..n {
                        if (self.vocab.flags[i] & TF_LEGACY_MOD) != 0 {
                            set_id(mask, i);
                        }
                        if self.tab_note_delegate_allowed(self.vocab.flags[i], &self.vocab.tokens[i])
                            && (self.vocab.flags[i] & TF_UNPITCHED) == 0
                        {
                            set_id(mask, i);
                        }
                    }
                }
            } else if self.state.ms.mode == MusicMode::TieStart {
                if let Some(te_id) = self.vocab.tie_stop_id {
                    set_id(mask, te_id);
                }
                if self.opts.syntax_only
                    || self.opts.pure_cfg_rational
                    || self.state.ms.ev_mods < MAX_MODS_PER_EVENT
                {
                    for i in 0..n {
                        if (self.vocab.flags[i] & TF_LEGACY_MOD) != 0 {
                            set_id(mask, i);
                        }
                        if self.tab_note_delegate_allowed(self.vocab.flags[i], &self.vocab.tokens[i])
                            && (self.vocab.flags[i] & TF_UNPITCHED) == 0
                        {
                            set_id(mask, i);
                        }
                    }
                }
            } else if self.state.ms.mode == MusicMode::RestTail {
                if self.state.ms.dot_ok(&self.opts) {
                    if let Some(did) = self.vocab.dot_id {
                        set_id(mask, did);
                    }
                }
                if self.opts.syntax_only
                    || self.opts.pure_cfg_rational
                    || self.state.ms.ev_mods < MAX_MODS_PER_EVENT
                {
                    for i in 0..n {
                        if (self.vocab.flags[i] & TF_LEGACY_MOD) != 0 {
                            set_id(mask, i);
                        }
                    }
                }
                // Optional rest display pitch <step>
                if !self.state.rest_disp_done {
                    set_slice(mask, &self.vocab.lut_step);
                }
            }
        }

        // Boundary additions
        let placed = match self.state.ms.mode {
            MusicMode::PitchTail | MusicMode::TieStart => true,
            MusicMode::RestTail => false,
            _ => self.state.ms.seg_last[self.state.ms.seg],
        };
        let open_tup = !self.opts.syntax_only && self.state.ms.has_open_tuplet();
        let in_full_hdr = self.in_full_header();

        if sys_capped || bar_tok_capped {
            if self.state.ms.depth[self.state.ms.seg] > 0 {
                if let Some(id) = self.vocab.tuplet_stop_id {
                    set_id(mask, id);
                }
                if let Some(id) = self.vocab.tup_close_id {
                    set_id(mask, id);
                }
            } else if self.state.ms.pending > 0 {
                let mut any_dur = false;
                for &id in &self.vocab.lut_dur {
                    if self.vocab.dur_rat[id]
                        .is_some_and(|r| !self.state.ms.blocks_duration(r, &self.opts))
                    {
                        set_id(mask, id);
                        any_dur = true;
                    }
                }
                if !any_dur {
                    if self.state.ms.grace_run < MAX_CONSECUTIVE_GRACE {
                        for i in 0..n {
                            if (self.vocab.flags[i] & TF_GRACE) != 0 {
                                set_id(mask, i);
                            }
                        }
                    }
                    if placed
                        && self.state.ms.chords_on_onset < MAX_CHORDS_PER_ONSET
                        && self.state.ms.can_extend_chord(&self.vocab, &self.opts)
                    {
                        if let Some(cid) = self.vocab.chord_id {
                            set_id(mask, cid);
                        }
                        if let Some(caid) = self.vocab.chord_alias_id {
                            set_id(mask, caid);
                        }
                    }
                }
            } else if bar_tok_capped && !sys_capped && !in_full_hdr {
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_BAR_LIKE) != 0 {
                        set_id(mask, i);
                    }
                }
            }
        } else {
            // Normal uncapped boundary
            if !open_tup && !in_full_hdr && !after_barline {
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_BAR_LIKE) != 0 {
                        set_id(mask, i);
                    }
                }
            }
            if !open_tup && !in_full_hdr {
                if let Some(pid) = self.vocab.partial_bar_id {
                    set_id(mask, pid);
                }
                if self.vocab.is_v4 {
                    if let Some(bmid) = self.vocab.bar_mid_id {
                        set_id(mask, bmid);
                    }
                }
            }

            if !open_tup {
                if let Some(ssid) = self.vocab.staff_sep_id {
                    let max_seps = self.state.effective_max_staff_seps(&self.opts);
                    if self.state.ms.staves_in_bar < max_seps {
                        set_id(mask, ssid);
                    }
                }
            }

            if !open_tup
                && (self.opts.syntax_only
                    || self.opts.pure_cfg_rational
                    || self.state.ms.voice_switch_run < MAX_CONSEC_VOICE_SWITCHES)
            {
                let last_rec = self.state.ms.recent.last().copied();
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_VOICE) == 0 {
                        continue;
                    }
                    if !self.opts.syntax_only && !self.opts.pure_cfg_rational && last_rec == Some(i) {
                        continue;
                    }
                    if !self.opts.syntax_only && self.opts.strict {
                        let vn = self.vocab.voice_num[i];
                        if vn != 1
                            && !self.state.ms.opened.contains(&(vn - 1))
                            && !self.state.ms.opened.contains(&vn)
                        {
                            continue;
                        }
                    }
                    set_id(mask, i);
                }
            }

            let tuplet_open_ok = self.opts.syntax_only
                || !(self.state.ms.depth[self.state.ms.seg] + self.state.ms.pending
                    >= self.opts.max_tuplet_depth
                    || (self.opts.strict && self.state.ms.bar_is_full(&self.opts)));
            if tuplet_open_ok {
                for i in 0..n {
                    if (self.vocab.flags[i] & (TF_TUPLET_START | TF_TUP_OPEN | TF_TUPLET_KW)) != 0 {
                        set_id(mask, i);
                    }
                }
            }

            for &id in &self.vocab.lut_dur {
                if self.vocab.dur_rat[id]
                    .is_some_and(|r| !self.state.ms.blocks_duration(r, &self.opts))
                {
                    set_id(mask, id);
                }
            }

            if !self.state.ms.bar_is_full(&self.opts) {
                if let Some(rid) = self.vocab.rest_id {
                    set_id(mask, rid);
                }
                if self.vocab.is_v4 {
                    if let Some(rhid) = self.vocab.rest_hidden_id {
                        set_id(mask, rhid);
                    }
                }
            }

            let cur_used =
                self.state.ms.vcurs_rat[self.state.ms.seg].add(self.state.ms.pending_value_rat());
            let bar_rest_capped = !self.opts.syntax_only
                && (self.state.ms.dup_bar_rest_blocked(&self.opts)
                    || (!self.opts.pure_cfg_rational
                        && !self.state.ms.bar_has_pitched
                        && self.state.ms.consec_bar_rest_bars >= MAX_CONSECUTIVE_BAR_REST));
            let strict_bar_rest_blocked = !self.opts.syntax_only
                && self.opts.strict
                && (self.state.ms.bar_is_full(&self.opts) || cur_used.num > 0);
            if !bar_rest_capped && !strict_bar_rest_blocked {
                if let Some(brid) = self.vocab.bar_rest_id {
                    set_id(mask, brid);
                }
                if self.vocab.is_v4 {
                    if let Some(brhid) = self.vocab.bar_rest_hidden_id {
                        set_id(mask, brhid);
                    }
                }
                if !open_tup {
                    if let Some(mrid) = self.vocab.multirest_kw_id {
                        set_id(mask, mrid);
                    }
                }
            }

            if self.opts.syntax_only || self.state.ms.can_close_tuplet(&self.opts) {
                if let Some(id) = self.vocab.tuplet_stop_id {
                    set_id(mask, id);
                }
                if let Some(id) = self.vocab.tup_close_id {
                    set_id(mask, id);
                }
            }

            if (self.opts.syntax_only || placed)
                && (self.opts.syntax_only
                    || self.opts.pure_cfg_rational
                    || self.state.ms.chords_on_onset < MAX_CHORDS_PER_ONSET)
                && self.state.ms.can_extend_chord(&self.vocab, &self.opts)
            {
                if let Some(cid) = self.vocab.chord_id {
                    set_id(mask, cid);
                }
                if let Some(caid) = self.vocab.chord_alias_id {
                    set_id(mask, caid);
                }
            }

            if self.opts.syntax_only || self.state.ms.header_clef_ok(&self.opts) {
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_CLEF) != 0 {
                        set_id(mask, i);
                    }
                }
            }

            let attr_ok = self.attr_ok();
            if attr_ok {
                if self.opts.syntax_only || self.state.ms.header_key_ok(&self.opts) {
                    for i in 0..n {
                        if (self.vocab.flags[i] & TF_KEY) != 0 {
                            set_id(mask, i);
                        }
                    }
                    if self.vocab.is_v4 {
                        if let Some(koid) = self.vocab.key_custom_open_id {
                            set_id(mask, koid);
                        }
                    }
                } else if let Some(khid) = self.vocab.key_hidden_id {
                    if self.state.ms.prev_is_key_sig(&self.vocab, false) {
                        set_id(mask, khid);
                    }
                }
                if self.opts.syntax_only || self.state.ms.header_time_ok(&self.opts) {
                    let short_ok = self.opts.syntax_only
                        || self.state.ms.short_pickup_time_ok(&self.vocab, &self.opts);
                    for i in 0..n {
                        if (self.vocab.flags[i] & TF_TIME_TOK) != 0
                            && (short_ok || !self.vocab.is_pickup_short_time[i])
                        {
                            set_id(mask, i);
                        }
                    }
                    if let Some(tkid) = self.vocab.time_kw_id {
                        set_id(mask, tkid);
                    }
                    if self.vocab.is_v4 {
                        if let Some(toid) = self.vocab.time_open_id {
                            set_id(mask, toid);
                        }
                    }
                }
                if self.vocab.is_v4 {
                    if let Some(thid) = self.vocab.time_hidden_id {
                        set_id(mask, thid);
                    }
                    for i in 0..n {
                        if self.vocab.tokens[i] == "key-cancel" {
                            set_id(mask, i);
                        }
                    }
                }
            }

            if self.opts.syntax_only
                || self.opts.pure_cfg_rational
                || self.state.ms.grace_run < MAX_CONSECUTIVE_GRACE
            {
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_GRACE) != 0 {
                        set_id(mask, i);
                    }
                }
            }

            let last_rec = self.state.ms.recent.last().copied();
            for i in 0..n {
                if (self.vocab.flags[i] & TF_LEGACY_DIR) != 0
                    && (self.opts.syntax_only
                        || ((self.opts.pure_cfg_rational
                            || (self.state.ms.dir_run < MAX_CONSEC_DIR_TOKENS
                                && self.state.ms.last_dir_tok != Some(i)
                                && last_rec != Some(i)))
                            && !(Some(i) == self.vocab.hairpin_stop_id
                                && !self.state.ms.in_hairpin)))
                {
                    set_id(mask, i);
                }
            }

            if self.tab_clef_allowed()
                && (self.opts.syntax_only || self.state.ms.header_clef_ok(&self.opts))
            {
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_TAB_CLEF) != 0 {
                        set_id(mask, i);
                    }
                }
            }
            if self.opts.allow_percussion_tab {
                if !self.state.ms.bar_is_full(&self.opts) {
                    if let Some(uid) = self.vocab.unpitched_id {
                        set_id(mask, uid);
                    }
                }
            }

            // Extended Layer 0/1/2/Phase-4/5 tokens
            for i in 0..n {
                if (self.vocab.flags[i] & TF_EXT_PASSTHROUGH) != 0 {
                    set_id(mask, i);
                }
                if self.is_numbered_spanner(i) && self.spanner_allowed_id(i) {
                    set_id(mask, i);
                }
            }
            if self.state.in_staff_def {
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_STAFF_DEF_LINES) != 0 {
                        set_id(mask, i);
                    }
                }
            }

            if let Some(sd_id) = self.vocab.staff_def_id {
                if sd_id < n {
                    mask[sd_id] = u8::from(self.staff_def_allowed_now().is_ok());
                }
            }
            if let Some(pid) = self.vocab.part_id {
                if pid < n {
                    mask[pid] = u8::from(self.part_allowed_now().is_ok());
                }
            }
            if let Some(mrid) = self.vocab.multirest_id {
                if open_tup && mrid < n {
                    mask[mrid] = 0;
                }
            }

            // Layer 3 text span opens (subject to open_tup, harm_allowed_now, dirBlocked, textGateBlocked, recentL3Tags)
            if !open_tup && !text_gate_blocked {
                let harm_ok = self.harm_allowed_now().is_ok();
                for i in 0..n {
                    if (self.vocab.flags[i] & TF_TEXT_OPEN) == 0 {
                        continue;
                    }
                    if Some(i) == self.vocab.harm_open_id && !harm_ok {
                        continue;
                    }
                    if Some(i) == self.vocab.dir_open_id && dir_span_blocked {
                        continue;
                    }
                    if blocked_p2_tag_id == Some(i) {
                        continue;
                    }
                    set_id(mask, i);
                }
            }

            // v4 modifiers, boundary dirs, and structured openers
            if self.vocab.is_v4 {
                for i in 0..n {
                    if (self.vocab.flags[i] & (TF_V4_NOTE_MOD | TF_V4_BOUNDARY_DIR)) != 0 {
                        set_id(mask, i);
                    }
                }
                for id in [
                    self.vocab.caut_id,
                    self.vocab.rep_count_id,
                    self.vocab.volta_open_id,
                    self.vocab.fret_grid_open_id,
                    self.vocab.tempo_eq_open_id,
                    self.vocab.harp_pedal_open_id,
                    self.vocab.harp_pedal_change_open_id,
                    self.vocab.tuning_custom_open_id,
                    self.vocab.acc_reg_open_id,
                    self.vocab.fb_open_id,
                ]
                .into_iter()
                .flatten()
                {
                    set_id(mask, id);
                }
                if !self.opts.strict || !self.state.in_cadenza {
                    if let Some(id) = self.vocab.cadenza_start_id {
                        set_id(mask, id);
                    }
                }
                if !self.opts.strict || self.state.in_cadenza {
                    if let Some(id) = self.vocab.cadenza_stop_id {
                        set_id(mask, id);
                    }
                }
                if !self.opts.strict || !self.state.in_kicks {
                    if let Some(id) = self.vocab.kicks_open_id {
                        set_id(mask, id);
                    }
                }
                if !self.opts.strict || self.state.in_kicks {
                    if let Some(id) = self.vocab.kicks_close_id {
                        set_id(mask, id);
                    }
                }
                if !self.opts.strict || !self.state.in_incipit {
                    if let Some(id) = self.vocab.incipit_start_id {
                        set_id(mask, id);
                    }
                }
                if !self.opts.strict || self.state.in_incipit {
                    if let Some(id) = self.vocab.incipit_stop_id {
                        set_id(mask, id);
                    }
                }
                if self.vocab.is_v5 && self.v5_header_ok() {
                    if let Some(id) = self.vocab.v5_harm_open_id {
                        set_id(mask, id);
                    }
                    if let Some(id) = self.vocab.v5_tempo_open_id {
                        set_id(mask, id);
                    }
                }
            }
        }

        // Enforce exact `_NOTE_TAIL_ONLY_MOD_SET` vs `_BEAM_TAIL_MOD_SET` split!
        let in_pitch_or_tie = matches!(
            self.state.ms.mode,
            MusicMode::PitchTail | MusicMode::TieStart
        );
        let in_any_tail = matches!(
            self.state.ms.mode,
            MusicMode::PitchTail | MusicMode::TieStart | MusicMode::RestTail
        );
        for (i, slot) in mask.iter_mut().enumerate().take(n) {
            let f = self.vocab.flags[i];
            if !in_pitch_or_tie && (f & TF_NOTE_TAIL_ONLY) != 0 {
                *slot = 0;
            }
            if !in_any_tail && (f & TF_BEAM_TAIL) != 0 {
                *slot = 0;
            }
            if (f & (TF_SPECIAL | TF_PROMPT_ONLY | TF_EOS)) != 0 {
                *slot = 0;
            }
        }

        // Position 0 schema & EOS legality
        let mut eos_ok = if self.state.pos == 0 {
            for (i, slot) in mask.iter_mut().enumerate().take(n) {
                if (self.vocab.flags[i] & TF_SCHEMA) != 0 {
                    *slot = 1;
                }
            }
            true
        } else {
            self.can_emit_eos(opts.cur_len, opts.max_len)
        };

        if self.can_emit_sys() {
            if let Some(sid) = self.vocab.sys_id {
                set_id(mask, sid);
            }
        }

        if let Some(forb_id) = self.state.ms.cycle_forbidden(&self.vocab, &self.opts) {
            if forb_id < n && mask[forb_id] != 0 {
                let has_other_legal = eos_ok
                    || mask
                        .iter()
                        .enumerate()
                        .any(|(i, &m)| i != forb_id && m != 0);
                if has_other_legal {
                    mask[forb_id] = 0;
                }
            }
        }

        // Deadlock safety inside full header if barlines were masked out
        if in_full_hdr && !eos_ok && !mask.iter().any(|&m| m != 0) {
            if let Some(bid) = self.vocab.bar_id {
                if !open_tup && !after_barline && bid < n {
                    mask[bid] = 1;
                }
            }
            if !mask.iter().any(|&m| m != 0) {
                if self.can_emit_sys() {
                    if let Some(sid) = self.vocab.sys_id {
                        set_id(mask, sid);
                    }
                } else {
                    eos_ok = true;
                }
            }
        }

        eos_ok
    }
}

fn build_lazy_stat<F>(
    best_id: usize,
    best_val: f32,
    second_id: Option<usize>,
    second_val: f32,
    mut for_each_legal: F,
    stats_opts: &SelectTokenStatsOptions,
) -> TokenUncertaintyStat
where
    F: FnMut(&mut dyn FnMut(f32)),
{
    let has_second = second_id.is_some() && second_val.is_finite();
    let margin = if best_val.is_finite() && has_second {
        best_val - second_val
    } else {
        f32::INFINITY
    };
    let eff_t = if stats_opts.t_logit.is_finite() && stats_opts.t_logit > 0.0 {
        stats_opts.t_logit
    } else {
        1.0
    };
    let cutoff = LAZY_MARGIN_MULT * eff_t.max(1.0);
    let collect_deltas =
        stats_opts.collect_cand_deltas && margin.is_finite() && margin < DIAG_MARGIN_CAP;
    let need_softmax = has_second && margin.is_finite() && margin < cutoff;

    let mut entropy = 0.0f32;
    let mut top1_prob = 1.0f32;
    let mut top2_prob = 0.0f32;
    let mut cand_deltas: Option<Vec<f32>> = None;

    if need_softmax || collect_deltas {
        let mut sum_exp = 0.0f64;
        let mut sum_scaled = 0.0f64;
        let mut deltas = Vec::new();
        let best64 = best_val as f64;
        let t64 = eff_t as f64;

        for_each_legal(&mut |v: f32| {
            if !v.is_finite() {
                return;
            }
            if need_softmax {
                let d = ((v as f64) - best64) / t64;
                if d >= -LAZY_TAIL_CUTOFF {
                    let e = d.exp();
                    sum_exp += e;
                    sum_scaled += d * e;
                }
            }
            if collect_deltas {
                let gap = best_val - v;
                if (0.0..=DIAG_GAP_CAP).contains(&gap) {
                    deltas.push(gap);
                }
            }
        });

        if need_softmax && sum_exp > 0.0 && sum_exp.is_finite() {
            let h = sum_exp.ln() - sum_scaled / sum_exp;
            entropy = if h > 0.0 && h.is_finite() {
                h as f32
            } else {
                0.0
            };
            top1_prob = (1.0 / sum_exp).clamp(0.0, 1.0) as f32;
            let d2 = ((second_val as f64) - best64) / t64;
            top2_prob = if d2 >= -LAZY_TAIL_CUTOFF {
                (d2.exp() / sum_exp).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
        }
        if collect_deltas && !deltas.is_empty() {
            deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            cand_deltas = Some(deltas);
        }
    }

    TokenUncertaintyStat {
        best_id,
        second_id,
        margin,
        top1_logit: if best_val.is_finite() { best_val } else { 0.0 },
        second_logit: if has_second {
            second_val
        } else {
            f32::NEG_INFINITY
        },
        entropy,
        top1_prob,
        top2_prob,
        cand_deltas,
    }
}

// ---------------------------------------------------------------------------
// FsaArena (Generational u32 Handle Arena for WASM / FFI)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ArenaSlot {
    gen: u16,
    value: Option<BekernFsa>,
}

/// Generational `u32` handle arena managing live [`BekernFsa`] instances for C-ABI / WASM.
///
/// Handle layout: `(generation_u16 << 16) | (slot_index_u16)`.
/// `generation` is always in `1..=u16::MAX` (never `0`), so `0u32` is guaranteed invalid
/// and stale handles are rejected deterministically.
#[derive(Debug, Default)]
pub struct FsaArena {
    slots: Vec<ArenaSlot>,
    free: Vec<u16>,
    live: usize,
}

impl FsaArena {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    fn decode_handle(handle: u32) -> Result<(usize, u16), String> {
        if handle == 0 {
            return Err("invalid null FSA handle 0".to_string());
        }
        let gen = (handle >> 16) as u16;
        let idx = (handle & 0xFFFF) as usize;
        if gen == 0 {
            return Err(format!("invalid FSA handle {handle:#x} (zero generation)"));
        }
        Ok((idx, gen))
    }

    #[inline]
    fn encode_handle(idx: u16, gen: u16) -> u32 {
        ((gen as u32) << 16) | (idx as u32)
    }

    pub fn insert(&mut self, fsa: BekernFsa) -> Result<u32, String> {
        if let Some(idx) = self.free.pop() {
            let slot = &mut self.slots[idx as usize];
            debug_assert!(slot.value.is_none());
            slot.value = Some(fsa);
            self.live += 1;
            return Ok(Self::encode_handle(idx, slot.gen));
        }
        if self.slots.len() >= u16::MAX as usize {
            return Err("FSA arena capacity exhausted".to_string());
        }
        let idx = self.slots.len() as u16;
        let gen = 1u16;
        self.slots.push(ArenaSlot {
            gen,
            value: Some(fsa),
        });
        self.live += 1;
        Ok(Self::encode_handle(idx, gen))
    }

    pub fn get(&self, handle: u32) -> Result<&BekernFsa, String> {
        let (idx, gen) = Self::decode_handle(handle)?;
        let Some(slot) = self.slots.get(idx) else {
            return Err(format!("FSA handle {handle:#x} out of range"));
        };
        if slot.gen != gen {
            return Err(format!("stale FSA handle {handle:#x}"));
        }
        slot.value
            .as_ref()
            .ok_or_else(|| format!("FSA handle {handle:#x} already removed"))
    }

    pub fn get_mut(&mut self, handle: u32) -> Result<&mut BekernFsa, String> {
        let (idx, gen) = Self::decode_handle(handle)?;
        let Some(slot) = self.slots.get_mut(idx) else {
            return Err(format!("FSA handle {handle:#x} out of range"));
        };
        if slot.gen != gen {
            return Err(format!("stale FSA handle {handle:#x}"));
        }
        slot.value
            .as_mut()
            .ok_or_else(|| format!("FSA handle {handle:#x} already removed"))
    }

    pub fn clone_handle(&mut self, handle: u32) -> Result<u32, String> {
        let cloned = self.get(handle)?.clone();
        self.insert(cloned)
    }

    pub fn remove(&mut self, handle: u32) -> Result<BekernFsa, String> {
        let (idx, gen) = Self::decode_handle(handle)?;
        let Some(slot) = self.slots.get_mut(idx) else {
            return Err(format!("FSA handle {handle:#x} out of range"));
        };
        if slot.gen != gen {
            return Err(format!("stale FSA handle {handle:#x}"));
        }
        let fsa = slot
            .value
            .take()
            .ok_or_else(|| format!("FSA handle {handle:#x} already removed"))?;
        slot.gen = if slot.gen == u16::MAX {
            1
        } else {
            slot.gen + 1
        };
        self.free.push(idx as u16);
        self.live -= 1;
        Ok(fsa)
    }

    pub fn clear(&mut self) {
        for (idx, slot) in self.slots.iter_mut().enumerate() {
            if slot.value.take().is_some() {
                slot.gen = if slot.gen == u16::MAX {
                    1
                } else {
                    slot.gen + 1
                };
                self.free.push(idx as u16);
            }
        }
        self.live = 0;
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vocab_tokens() -> Vec<&'static str> {
        vec![
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<schema:v1>",
            "<schema:v2a>",
            "<schema:full>",
            "<prev_state>",
            "</prev_state>",
            "<partial_bar>",
            // Structural & header
            "<part>",
            "<part_name>",
            "<staff-def>",
            "<staff>",
            "<group>",
            "brace",
            "bracket",
            "barline",
            "square",
            "line",
            "group-none",
            "<transpose>",
            "<multirest>",
            "rep-count",
            "<caut>",
            "<bar-mid>",
            "lines-1",
            "lines-2",
            "lines-3",
            "lines-4",
            "lines-5",
            "lines-6",
            "lines-7",
            "lines-8",
            "clef-G-2",
            "clef-F-4",
            "clef-p-1",
            "clef-cue",
            "clef-hidden",
            "key+0",
            "key-1",
            "key+2",
            "key-atonal",
            "key-cancel",
            "key-custom-open",
            "key-custom-close",
            "time-4-4",
            "time-3-4",
            "time-1-16",
            "time-common",
            "time-cut",
            "time-senza-misura",
            "time-hidden",
            "time",
            "time-open",
            "time-plus",
            "time-slash",
            "time-close",
            "/",
            ":",
            // Digits & ints
            "-24",
            "-12",
            "-2",
            "-1",
            "0",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "10",
            "11",
            "12",
            "16",
            "24",
            "+1",
            "+2",
            "+12",
            // Voices & tuplets
            "voice-1",
            "voice-2",
            "voice-3",
            "tuplet-start-3-2",
            "tuplet-stop",
            "tuplet-start",
            "tup-open",
            "tup-close",
            // Durations, steps, alters, dots, ties, rests, bars
            "maxima",
            "longa",
            "breve",
            "whole",
            "half",
            "quarter",
            "eighth",
            "16th",
            "32nd",
            "64th",
            "128th",
            "256th",
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "G",
            "a-2",
            "a-1",
            "a1",
            "a2",
            "dot",
            "tie-start",
            "tie-stop",
            "rest",
            "rest-hidden",
            "bar-rest",
            "bar-rest-hidden",
            "chord",
            "<chord>",
            "grace",
            "grace-slash",
            "grace-after",
            "unpitched",
            "nh-x",
            "str-1",
            "fret-0",
            "bar",
            "bar-light-heavy",
            "bar-repeat-left",
            "bar-repeat-right",
            "bar-double",
            "bar-dashed",
            // Note tail & beam tail & mods
            "stem-up",
            "stem-down",
            "stem-double",
            "acc-caut",
            "acc-paren",
            "acc-bracket",
            "beam-start",
            "beam-cont",
            "beam-end",
            "beam-hook-l",
            "beam-hook-r",
            "beam-break-1",
            "beam-break-2",
            "slur-start",
            "slur-stop",
            "stacc",
            "fermata",
            "cue",
            "slur-1-open",
            "slur-1-close",
            "slur-2-open",
            "slur-2-close",
            "hairpin-1-cresc",
            "hairpin-1-close",
            "hairpin-cresc-start",
            "hairpin-stop",
            "dyn-pp",
            "dyn-f",
            "volta-1",
            "volta-open",
            "volta-comma",
            "volta-dash",
            "volta-close",
            // Special v4 blocks
            "<cadenza-start>",
            "<cadenza-stop>",
            "<kicks-open>",
            "<kicks-close>",
            "<incipit-start>",
            "<incipit-stop>",
            "<harp-pedal>",
            "harp-flat",
            "harp-nat",
            "harp-sharp",
            "<fret-grid>",
            "</fret-grid>",
            "fg-open",
            "<tempo-eq>",
            "</tempo-eq>",
            "eq-equals",
            "<fb-open>",
            "<fb-close>",
            "fb-6",
            "fb-4",
            // Layer 3 text spans
            "<sys_lyr>",
            "<sys_lyr:2>",
            "<harm>",
            "<tempo>",
            "<dir>",
            "<reh>",
            "<fb>",
            "<numeral>",
            "</text_span>",
            "lyr-beg",
            "lyr-mid",
            "lyr-end",
            "lyr-ext",
            "lyr-single",
            "@0",
            "@1",
            "@2",
            "@40",
            "@41",
            "v=1",
            "v=2",
            // v5 Harmony
            "<harm-open>",
            "<harm-close>",
            "harm-nc",
            "harm-slash",
            "harm-off-0.5",
            "harm-off-2",
            "harm-root-C",
            "harm-root-E",
            "harm-root-G",
            "harm-root-B",
            "harm-acc-#",
            "harm-acc-b",
            "harm-acc-nat",
            "harm-qual-maj",
            "harm-qual-dom",
            "harm-qual-min",
            "harm-qual-halfdim",
            "harm-qual-pow",
            "harm-ext-7",
            "harm-ext-9",
            "harm-ext-13",
            "harm-alt-b5",
            "harm-alt-#9",
            "harm-add-9",
            "harm-omit-5",
            // v5 Tempo
            "<tempo-open>",
            "<tempo-close>",
            "tempo-allegro",
            "tempo-molto",
            "tempo-brio",
            "tempo-unit-quarter",
            "tempo-unit-eighth-dot",
            "bpm-ca",
            "bpm-dash",
            "bpm-0",
            "bpm-1",
            "bpm-2",
            "bpm-3",
            "bpm-4",
            "bpm-5",
            "bpm-6",
            "bpm-7",
            "bpm-8",
            "bpm-9",
        ]
    }

    fn build_fsa(opts: FsaOptions) -> BekernFsa {
        let vocab = VocabIndex::from_tokens(&test_vocab_tokens()).expect("vocab build");
        BekernFsa::new(vocab, opts)
    }

    #[test]
    fn vocab_index_dynamic_resolution_and_roles() {
        let toks = test_vocab_tokens();
        let vocab = VocabIndex::from_tokens(&toks).unwrap();
        assert_eq!(vocab.pad_id, Some(0));
        assert_eq!(vocab.bos_id, Some(1));
        assert_eq!(vocab.eos_id, Some(2));
        assert_eq!(vocab.sys_id, Some(3));
        assert!(vocab.is_v4);
        assert!(vocab.is_v5);
        assert_eq!(
            vocab.harm_role(vocab.id_of("harm-qual-maj").unwrap()),
            HarmRole::Qual
        );
        assert_eq!(
            vocab.tempo_role(vocab.id_of("bpm-ca").unwrap()),
            TempoRole::Ca
        );
        assert_eq!(
            vocab.tempo_role(vocab.id_of("tempo-allegro").unwrap()),
            TempoRole::Word
        );

        // v3-only vocab detects is_v4 == false, is_v5 == false
        let v3_vocab = VocabIndex::from_tokens(&[
            "<pad>", "<bos>", "<eos>", "<sys>", "clef-G-2", "key+0", "time-4-4", "quarter", "C",
            "4", "bar",
        ])
        .unwrap();
        assert!(!v3_vocab.is_v4);
        assert!(!v3_vocab.is_v5);

        // Duplicate token rejection
        assert!(VocabIndex::from_tokens(&["a", "a"]).is_err());
    }

    #[test]
    fn v3_strict_duration_conservation_and_atomic_rollback() {
        let mut fsa = build_fsa(FsaOptions {
            strict: true,
            ..Default::default()
        });
        for t in [
            "clef-G-2", "key+0", "time-4-4", "half", "C", "4", "half", "D", "4",
        ] {
            fsa.step_token(t).unwrap();
        }
        // Bar is now full (4/4). Stepping another quarter must fail atomically.
        let before_pos = fsa.pos();
        let before_summary = fsa.state_summary();
        let err = fsa.step_token("quarter");
        assert!(err.is_err());
        assert_eq!(fsa.pos(), before_pos);
        assert_eq!(fsa.state_summary(), before_summary);

        // Barline closes cleanly and resets cursor
        fsa.step_token("bar").unwrap();
        fsa.step_token("quarter").unwrap();
        fsa.step_token("E").unwrap();
        fsa.step_token("4").unwrap();
    }

    #[test]
    fn note_tail_only_vs_beam_tail_split_allows_beamed_rests() {
        let mut fsa = build_fsa(FsaOptions::default());
        let opts = DecodeSelectOptions::default();

        // At bound: neither note-tail-only nor beam-tail modifiers are allowed
        let bound_ids = fsa.allowed_ids(&opts);
        assert!(!bound_ids.contains(&fsa.vocab().id_of("stem-up").unwrap()));
        assert!(!bound_ids.contains(&fsa.vocab().id_of("beam-start").unwrap()));

        // On rest-tail: beam-tail modifiers ARE allowed, note-tail-only modifiers are FORBIDDEN
        fsa.step_token("rest").unwrap();
        fsa.step_token("eighth").unwrap();
        let rest_ids = fsa.allowed_ids(&opts);
        assert!(rest_ids.contains(&fsa.vocab().id_of("beam-start").unwrap()));
        assert!(rest_ids.contains(&fsa.vocab().id_of("beam-break-1").unwrap()));
        assert!(!rest_ids.contains(&fsa.vocab().id_of("stem-up").unwrap()));
        assert!(rest_ids.contains(&fsa.vocab().id_of("stem-double").unwrap()));
        assert!(!rest_ids.contains(&fsa.vocab().id_of("acc-caut").unwrap()));
        fsa.step_token("beam-start").unwrap();
        fsa.step_token("dot").unwrap();

        // On pitch-tail: BOTH note-tail-only and beam-tail modifiers are allowed
        fsa.step_token("eighth").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        let pitch_ids = fsa.allowed_ids(&opts);
        assert!(pitch_ids.contains(&fsa.vocab().id_of("stem-up").unwrap()));
        assert!(pitch_ids.contains(&fsa.vocab().id_of("stem-double").unwrap()));
        assert!(pitch_ids.contains(&fsa.vocab().id_of("acc-caut").unwrap()));
        assert!(pitch_ids.contains(&fsa.vocab().id_of("beam-end").unwrap()));
        fsa.step_token("stem-up").unwrap();
        fsa.step_token("beam-end").unwrap();
    }

    #[test]
    fn part_strict_narrowing_exempts_part_name_from_text_gate_and_l3_pingpong() {
        let mut fsa = build_fsa(FsaOptions::default());
        fsa.step_token("<schema:full>").unwrap();

        // Build recent_l3_tags ping-pong: <part_name> <reh> <part_name> <reh>
        for span in ["<part_name>", "<reh>", "<part_name>", "<reh>"] {
            fsa.step_token(span).unwrap();
            fsa.step_token("</text_span>").unwrap();
        }
        // Now step <part>; text_gate_prob is super low (0.05 < 0.75) AND <part_name> was in ping-pong
        fsa.step_token("<part>").unwrap();
        let gated_opts = DecodeSelectOptions {
            text_gate_prob: Some(0.05),
            mode_gate_conf_thresh: 0.75,
            ..Default::default()
        };
        let ids = fsa.allowed_ids(&gated_opts);
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&fsa.vocab().id_of("<staff-def>").unwrap()));
        assert!(ids.contains(&fsa.vocab().id_of("<part_name>").unwrap()));
        assert!(fsa.step_token("<part_name>").is_ok());
        assert!(fsa.step_token("</text_span>").is_ok());
    }

    #[test]
    fn v5_harm_open_sub_fsa_and_legacy_harm_ban() {
        let mut fsa = build_fsa(FsaOptions {
            strict: true,
            ..Default::default()
        });
        fsa.step_token("<schema:full>").unwrap();
        // Inside <schema:full> header before <staff-def>/clef, <harm-open> is blocked
        assert!(fsa.step_token("<harm-open>").is_err());

        fsa.step_token("<staff-def>").unwrap();
        fsa.step_token("lines-5").unwrap();
        fsa.step_token("clef-G-2").unwrap();
        fsa.step_token("key+0").unwrap();
        fsa.step_token("time-4-4").unwrap();

        // Legacy <harm> is forbidden in v5 unless allow_legacy_harm=true
        assert!(fsa.step_token("<harm>").is_err());

        // <harm-open> closes header_open and enforces canonical modifier rank ordering
        assert!(fsa.header_open());
        fsa.step_token("<harm-open>").unwrap();
        assert!(!fsa.header_open());
        fsa.step_token("harm-off-2").unwrap();
        fsa.step_token("harm-root-C").unwrap();
        fsa.step_token("harm-acc-#").unwrap();
        fsa.step_token("harm-qual-dom").unwrap();
        fsa.step_token("harm-ext-7").unwrap();
        fsa.step_token("harm-alt-b5").unwrap();
        // Lower-rank modifier after higher-rank or duplicate must fail
        assert!(fsa.step_token("harm-alt-b5").is_err());
        fsa.step_token("harm-add-9").unwrap();
        fsa.step_token("harm-slash").unwrap();
        fsa.step_token("harm-root-G").unwrap();
        fsa.step_token("<harm-close>").unwrap();

        // Halfdim disallows harm-ext-*
        fsa.step_token("<harm-open>").unwrap();
        fsa.step_token("harm-root-B").unwrap();
        fsa.step_token("harm-qual-halfdim").unwrap();
        assert!(fsa.step_token("harm-ext-7").is_err());
        fsa.step_token("<harm-close>").unwrap();
    }

    #[test]
    fn v5_tempo_open_sub_fsa_and_ban_words() {
        let mut fsa = build_fsa(FsaOptions {
            ban_v5_tempo_words: false,
            ..Default::default()
        });
        fsa.step_token("clef-G-2").unwrap();
        fsa.step_token("<tempo-open>").unwrap();
        fsa.step_token("tempo-allegro").unwrap();
        fsa.step_token("tempo-molto").unwrap();
        fsa.step_token("tempo-unit-quarter").unwrap();
        fsa.step_token("bpm-ca").unwrap();
        fsa.step_token("bpm-1").unwrap();
        fsa.step_token("bpm-2").unwrap();
        fsa.step_token("bpm-0").unwrap();
        fsa.step_token("bpm-dash").unwrap();
        // Range upper bound starting with 1 (max 199) cannot exceed 120? Wait: 199 > 120 IS valid,
        // while 110 <= 120 is invalid! Let's test 1-1-0 rejection and 1-3-2 acceptance:
        fsa.step_token("bpm-1").unwrap();
        fsa.step_token("bpm-3").unwrap();
        // Closing at 13 <= 120 must fail!
        assert!(fsa.step_token("<tempo-close>").is_err());
        fsa.step_token("bpm-2").unwrap();
        fsa.step_token("<tempo-close>").unwrap();

        // With ban_v5_tempo_words=true, tempo words are blocked
        let mut fsa_ban = build_fsa(FsaOptions {
            ban_v5_tempo_words: true,
            ..Default::default()
        });
        fsa_ban.step_token("<tempo-open>").unwrap();
        assert!(fsa_ban.step_token("tempo-allegro").is_err());
        fsa_ban.step_token("tempo-unit-quarter").unwrap();
        fsa_ban.step_token("bpm-8").unwrap();
        fsa_ban.step_token("bpm-0").unwrap();
        fsa_ban.step_token("<tempo-close>").unwrap();
    }

    #[test]
    fn sys_lyr_and_variant_always_ocr_force_close() {
        let mut fsa = build_fsa(FsaOptions::default());
        fsa.step_token("clef-G-2").unwrap();
        fsa.step_token("quarter").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();

        // <sys_lyr:2> tolerates lyr-single if in vocab and triggers force-close on 3x n-gram repeat
        fsa.step_token("<sys_lyr:2>").unwrap();
        fsa.step_token("v=1").unwrap();
        fsa.step_token("@0").unwrap();
        fsa.step_token("lyr-single").unwrap();
        // Repeat 2-token pattern (v=2, lyr-beg) 3 times
        for _ in 0..3 {
            fsa.step_token("v=2").unwrap();
            fsa.step_token("lyr-beg").unwrap();
        }
        let ids = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert_eq!(ids, vec![fsa.vocab().id_of("</text_span>").unwrap()]);
        fsa.step_token("</text_span>").unwrap();

        // Also test @40 onset cap (max(40, 2 * 1) = 40)
        fsa.step_token("<sys_lyr>").unwrap();
        fsa.step_token("@40").unwrap();
        let ids2 = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert_eq!(ids2, vec![fsa.vocab().id_of("</text_span>").unwrap()]);
    }

    #[test]
    fn group_transpose_multirest_tup_open_cadenza_partial_bar_and_guards() {
        let mut fsa = build_fsa(FsaOptions {
            strict: true,
            ..Default::default()
        });
        fsa.step_token("<schema:full>").unwrap();
        fsa.step_token("<group>").unwrap();
        assert!(fsa.step_token("clef-G-2").is_err());
        fsa.step_token("brace").unwrap();

        fsa.step_token("<staff-def>").unwrap();
        // lines-5 valid inside <staff-def>
        fsa.step_token("lines-5").unwrap();
        fsa.step_token("clef-G-2").unwrap();
        // lines-5 invalid outside <staff-def>
        assert!(fsa.step_token("lines-5").is_err());

        fsa.step_token("<transpose>").unwrap();
        fsa.step_token("-2").unwrap();
        fsa.step_token("-2").unwrap();
        fsa.step_token("-1").unwrap(); // optional 3rd octave arg

        fsa.step_token("key+0").unwrap();
        fsa.step_token("time-4-4").unwrap();

        // tup-open up to 32 (A != N)
        fsa.step_token("tup-open").unwrap();
        fsa.step_token("24").unwrap();
        fsa.step_token(":").unwrap();
        fsa.step_token("16").unwrap();
        fsa.step_token("16th").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("tup-close").unwrap();

        // <cadenza-start> suspends time signature so arbitrary durations don't overshoot
        fsa.step_token("<cadenza-start>").unwrap();
        for _ in 0..4 {
            fsa.step_token("whole").unwrap();
            fsa.step_token("D").unwrap();
            fsa.step_token("4").unwrap();
        }
        fsa.step_token("<cadenza-stop>").unwrap();
        fsa.step_token("bar").unwrap();

        // <multirest> + rep-count + volta-dash at boundary + <partial_bar>
        fsa.step_token("volta-dash").unwrap();
        fsa.step_token("rep-count").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("<multirest>").unwrap();
        fsa.step_token("12").unwrap();
        fsa.step_token("<partial_bar>").unwrap();
        assert!(fsa.can_emit_eos(None, None));

        // Both `<tempo-open>...<tempo-close> <multirest>` (with and without `voice-1`) and legacy
        // `<multirest> N <tempo-open>...<tempo-close>` must pass strict v5 FSA.
        for seq in [
            vec![
                "<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4",
                "<tempo-open>", "tempo-unit-quarter", "bpm-9", "bpm-0", "<tempo-close>",
                "<multirest>", "4", "bar",
            ],
            vec![
                "<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4",
                "voice-1", "<tempo-open>", "tempo-unit-quarter", "bpm-9", "bpm-0", "<tempo-close>",
                "<multirest>", "4", "bar",
            ],
            vec![
                "<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4",
                "<multirest>", "4", "<tempo-open>", "tempo-unit-quarter", "bpm-9", "bpm-0",
                "<tempo-close>", "bar",
            ],
            vec![
                "<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4",
                "<multirest>", "1", "2", "<tempo-open>", "tempo-unit-quarter", "bpm-9", "bpm-0",
                "<tempo-close>", "bar",
            ],
        ] {
            let mut f = build_fsa(FsaOptions {
                strict: true,
                ..Default::default()
            });
            for tok in &seq {
                let tid = f
                    .vocab()
                    .id_of(tok)
                    .unwrap_or_else(|| panic!("missing token {tok:?} in test vocab"));
                let allow = f.allowed_ids(&DecodeSelectOptions::default());
                assert!(
                    allow.contains(&tid),
                    "token {tok:?} disallowed in strict v5 FSA for seq {seq:?}"
                );
                f.step_token(tok)
                    .unwrap_or_else(|e| panic!("step {tok:?} failed in seq {seq:?}: {e}"));
            }
            assert!(f.can_emit_eos(None, None), "eos disallowed for seq {seq:?}");
        }

        // after_final_bar cleared on note
        fsa.step_token("quarter").unwrap();
        fsa.step_token("E").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("bar-light-heavy").unwrap();
        assert!(fsa.after_final_bar());
        fsa.step_token("quarter").unwrap();
        fsa.step_token("C").unwrap();
        assert!(!fsa.after_final_bar());
    }

    #[test]
    fn select_next_token_with_stats_and_cand_deltas() {
        let mut fsa = build_fsa(FsaOptions::default());
        fsa.step_token("quarter").unwrap(); // mode = Dur -> only A..G allowed

        let vocab = fsa.vocab().clone();
        let mut logits = vec![-100.0f32; vocab.len()];
        let c_id = vocab.id_of("C").unwrap();
        let d_id = vocab.id_of("D").unwrap();
        let e_id = vocab.id_of("E").unwrap();
        // Give illegal token <pad> an even higher logit to confirm FSA masking works
        logits[vocab.pad_id.unwrap()] = 999.0;
        logits[c_id] = 5.0;
        logits[d_id] = 3.5;
        logits[e_id] = 2.0;

        let sel = fsa.select_next_token(&logits, &DecodeSelectOptions::default());
        assert_eq!(sel, c_id);

        let stat = fsa.select_next_token_with_stats(
            &logits,
            &DecodeSelectOptions::default(),
            &SelectTokenStatsOptions {
                t_logit: 1.0,
                collect_cand_deltas: true,
            },
        );
        assert_eq!(stat.best_id, c_id);
        assert_eq!(stat.second_id, Some(d_id));
        assert!((stat.margin - 1.5).abs() < 1e-5);
        assert!((stat.top1_logit - 5.0).abs() < 1e-5);
        assert!((stat.second_logit - 3.5).abs() < 1e-5);
        assert!(stat.entropy > 0.0);
        assert!(stat.top1_prob > stat.top2_prob && stat.top1_prob < 1.0);
        let deltas = stat.cand_deltas.unwrap();
        assert_eq!(deltas[0], 0.0);
        assert!((deltas[1] - 1.5).abs() < 1e-5);
        assert!((deltas[2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn fsa_arena_generational_handle_safety() {
        let mut arena = FsaArena::new();
        assert!(arena.get(0).is_err());

        let fsa = build_fsa(FsaOptions::default());
        let h1 = arena.insert(fsa).unwrap();
        assert_ne!(h1, 0);
        assert_eq!(arena.len(), 1);

        arena.get_mut(h1).unwrap().step_token("quarter").unwrap();
        let h2 = arena.clone_handle(h1).unwrap();
        assert_ne!(h1, h2);
        assert_eq!(arena.len(), 2);

        // Removing h1 invalidates h1 even after slot reuse
        let removed = arena.remove(h1).unwrap();
        assert_eq!(removed.pos(), 1);
        assert!(arena.get(h1).is_err());
        assert!(arena.get_mut(h1).is_err());

        let h3 = arena.insert(removed).unwrap();
        assert_ne!(h3, h1); // new generation
        assert!(arena.get(h1).is_err()); // stale h1 still fails!
        assert_eq!(arena.get(h3).unwrap().pos(), 1);
        assert_eq!(arena.get(h2).unwrap().pos(), 1);

        arena.clear();
        assert!(arena.is_empty());
        assert!(arena.get(h2).is_err());
        assert!(arena.get(h3).is_err());
    }

    #[test]
    fn fsa_state_summary_abi_layout() {
        assert_eq!(std::mem::size_of::<FsaStateSummary>(), 44);
        assert_eq!(std::mem::align_of::<FsaStateSummary>(), 4);
    }

    #[test]
    fn syntax_only_and_v4_sub_fsas() {
        let mut fsa = build_fsa(FsaOptions {
            syntax_only: true,
            ..Default::default()
        });
        // Even with time-4-4, syntax_only permits arbitrary written durations
        for t in [
            "clef-G-2", "key+0", "time-4-4", "whole", "C", "4", "whole", "D", "4", "bar",
        ] {
            fsa.step_token(t).unwrap();
        }
        // <kicks-open>, <incipit-start>, <caut>, <harp-pedal>, <fret-grid>, <tempo-eq>, <fb-open>, volta-open
        fsa.step_token("<caut>").unwrap();
        fsa.step_token("time-3-4").unwrap();
        fsa.step_token("<kicks-open>").unwrap();
        fsa.step_token("quarter").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("<kicks-close>").unwrap();

        fsa.step_token("<incipit-start>").unwrap();
        fsa.step_token("clef-p-1").unwrap();
        fsa.step_token("half").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("<incipit-stop>").unwrap();

        fsa.step_token("<harp-pedal>").unwrap();
        for _ in 0..7 {
            fsa.step_token("harp-nat").unwrap();
        }
        fsa.step_token("<fret-grid>").unwrap();
        fsa.step_token("fg-open").unwrap();
        fsa.step_token("</fret-grid>").unwrap();

        fsa.step_token("<tempo-eq>").unwrap();
        fsa.step_token("eq-equals").unwrap();
        fsa.step_token("</tempo-eq>").unwrap();

        fsa.step_token("<fb-open>").unwrap();
        fsa.step_token("fb-6").unwrap();
        fsa.step_token("fb-4").unwrap();
        fsa.step_token("<fb-close>").unwrap();

        fsa.step_token("volta-open").unwrap();
        fsa.step_token("1").unwrap();
        fsa.step_token("volta-dash").unwrap();
        fsa.step_token("3").unwrap();
        fsa.step_token("volta-close").unwrap();

        // Consecutive <dir> cap (4)
        for _ in 0..4 {
            fsa.step_token("<dir>").unwrap();
            fsa.step_token("</text_span>").unwrap();
        }
        let dir_id = fsa.vocab().id_of("<dir>").unwrap();
        assert!(!fsa
            .allowed_ids(&DecodeSelectOptions::default())
            .contains(&dir_id));
        // Note clears consec_dir_spans
        fsa.step_token("quarter").unwrap();
        fsa.step_token("E").unwrap();
        fsa.step_token("4").unwrap();
        assert!(fsa
            .allowed_ids(&DecodeSelectOptions::default())
            .contains(&dir_id));
    }

    #[test]
    fn chord_order_time_open_spanners_rest_disp_and_l3_guards() {
        // 1. Chord order + chord_alter_only forcing
        let mut fsa = build_fsa(FsaOptions {
            strict: true,
            enforce_chord_order: true,
            ..Default::default()
        });
        fsa.step_token("clef-G-2").unwrap();
        fsa.step_token("key+0").unwrap();
        // Compositional time-open (2+3)/8 -> 5/8 (2.5 quarter beats)
        fsa.step_token("time-open").unwrap();
        fsa.step_token("2").unwrap();
        fsa.step_token("time-plus").unwrap();
        fsa.step_token("3").unwrap();
        fsa.step_token("time-slash").unwrap();
        fsa.step_token("8").unwrap();
        fsa.step_token("time-close").unwrap();

        fsa.step_token("quarter").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("<chord>").unwrap();
        fsa.step_token("quarter").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        // Same pitch C4 in chord must force sharp alter (a1 or a2)
        let allowed = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(allowed.contains(&fsa.vocab().id_of("a1").unwrap()));
        assert!(!allowed.contains(&fsa.vocab().id_of("bar").unwrap()));
        fsa.step_token("a1").unwrap();

        // Positioned rest display pitch + beamed rest
        fsa.step_token("rest").unwrap();
        fsa.step_token("quarter").unwrap();
        fsa.step_token("G").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("eighth").unwrap();
        fsa.step_token("E").unwrap();
        fsa.step_token("4").unwrap();
        // Full 2.5 beats reached -> bar required
        assert!(fsa.step_token("eighth").is_err());
        fsa.step_token("bar").unwrap();

        // 2. Numbered spanner strict parity per staff
        fsa.step_token("slur-1-open").unwrap();
        assert!(fsa.step_token("slur-1-open").is_err());
        assert!(fsa.step_token("slur-2-close").is_err());
        fsa.step_token("slur-1-close").unwrap();
        fsa.step_token("hairpin-1-cresc").unwrap();
        assert!(fsa.step_token("hairpin-1-cresc").is_err());
        fsa.step_token("hairpin-1-close").unwrap();

        // 3. Ping-pong recent_l3_tags & text_gate_prob blocker
        fsa.step_token("<reh>").unwrap();
        fsa.step_token("</text_span>").unwrap();
        fsa.step_token("<fb>").unwrap();
        fsa.step_token("</text_span>").unwrap();
        fsa.step_token("<reh>").unwrap();
        fsa.step_token("</text_span>").unwrap();
        fsa.step_token("<fb>").unwrap();
        fsa.step_token("</text_span>").unwrap();
        let reh_id = fsa.vocab().id_of("<reh>").unwrap();
        let fb_id = fsa.vocab().id_of("<fb>").unwrap();
        let ids_pp = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(!ids_pp.contains(&reh_id));
        assert!(ids_pp.contains(&fb_id));

        let gated = fsa.allowed_ids(&DecodeSelectOptions {
            text_gate_prob: Some(0.40),
            mode_gate_conf_thresh: 0.75,
            ..Default::default()
        });
        assert!(!gated.contains(&fb_id));
    }

    #[test]
    fn partial_bar_syntax_only_bar_count_and_can_emit_eos_guards() {
        let mut fsa = build_fsa(FsaOptions {
            syntax_only: true,
            ..Default::default()
        });
        assert_eq!(fsa.sys_bars(), 0);
        for t in ["clef-G-2", "quarter", "C", "4", "<partial_bar>"] {
            fsa.step_token(t).unwrap();
        }
        // Non-empty bar closed via <partial_bar> delegates to step_core_music(bar) and must count as 1 bar, not 2.
        assert_eq!(fsa.sys_bars(), 1);
        assert!(fsa.can_emit_eos(None, None));

        // Empty bar closed via <partial_bar> (step_core_music not called) increments sys_bars() by 1.
        fsa.step_token("<partial_bar>").unwrap();
        assert_eq!(fsa.sys_bars(), 2);

        // Open tuplet or open text span must block EOS even when cur_len >= max_len.
        fsa.step_token("tup-open").unwrap();
        fsa.step_token("3").unwrap();
        fsa.step_token(":").unwrap();
        fsa.step_token("2").unwrap();
        assert!(!fsa.can_emit_eos(Some(10), Some(10)));
        fsa.step_token("eighth").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("tup-close").unwrap();
        assert!(fsa.can_emit_eos(Some(10), Some(10)));

        fsa.step_token("<dir>").unwrap();
        assert!(!fsa.can_emit_eos(Some(10), Some(10)));
        fsa.step_token("</text_span>").unwrap();
        assert!(fsa.can_emit_eos(Some(10), Some(10)));
    }

    #[test]
    fn comp_mode_blocks_safe_span_mode_tokens() {
        let mut vocab: Vec<String> = vec![
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<staff>",
            "<schema:full>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "time",
            "/",
            "tuplet-start",
            ":",
            "2",
            "3",
            "4",
            "quarter",
            "eighth",
            "C",
            "bar",
            "<dir>",
            "</text_span>",
            "dyn-p",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let idx =
            VocabIndex::from_tokens(&vocab.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
        let mut fsa = BekernFsa::new(
            idx,
            FsaOptions {
                syntax_only: true,
                ..Default::default()
            },
        );
        for t in ["clef-G-2", "key+0", "time"] {
            fsa.step_token(t).unwrap();
        }
        // Inside CompMode::TimeNum: structural/Layer-3/extension tokens must be blocked.
        assert!(!fsa.can_emit_sys());
        assert!(!fsa.can_emit_eos(Some(10), Some(10)));
        assert!(fsa.step_token("<dir>").is_err());
        assert!(fsa.step_token("dyn-p").is_err());
        assert!(fsa.step_token("<sys>").is_err());
        fsa.step_token("3").unwrap();
        // Inside CompMode::TimeDen: still blocked.
        assert!(fsa.step_token("<dir>").is_err());
        assert!(fsa.step_token("dyn-p").is_err());
        fsa.step_token("/").unwrap();
        fsa.step_token("4").unwrap();

        // Inside CompMode::TupletA / CompMode::TupletN: blocked until finished.
        fsa.step_token("tuplet-start").unwrap();
        assert!(!fsa.can_emit_sys());
        assert!(fsa.step_token("<dir>").is_err());
        assert!(fsa.step_token("dyn-p").is_err());
        fsa.step_token("3").unwrap();
        fsa.step_token("/").unwrap();
        assert!(fsa.step_token("<dir>").is_err());
        assert!(fsa.step_token("dyn-p").is_err());
        fsa.step_token("2").unwrap();
        assert!(fsa.step_token("dyn-p").is_ok());
        vocab.clear();
    }

    #[test]
    fn wave2_tab_clef_transpose_delegation_cadenza_kicks_alt_tsig_and_time_den_1() {
        let vocab = vec![
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "<transpose>",
            "diat-0",
            "chrom-0",
            "clef-TAB-2",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "time-3-4",
            "time-2-4",
            "time",
            "/",
            "1",
            "3",
            "6",
            "<caut>",
            "<cadenza-start>",
            "<cadenza-stop>",
            "<kicks-open>",
            "<kicks-close>",
            "whole",
            "half",
            "quarter",
            "C",
            "D",
            "4",
            "bar",
        ];
        let idx = VocabIndex::from_tokens(&vocab).unwrap();

        // 1. clef-TAB-2 is recognized as tab clef (blocked without allow_percussion_tab, allowed with it)
        let mut fsa_no_tab = BekernFsa::new(
            Arc::clone(&idx),
            FsaOptions {
                allow_percussion_tab: false,
                ..Default::default()
            },
        );
        fsa_no_tab.step_token("<schema:full>").unwrap();
        fsa_no_tab.step_token("<part>").unwrap();
        fsa_no_tab.step_token("<staff-def>").unwrap();
        assert!(fsa_no_tab.step_token("clef-TAB-2").is_err());

        let mut fsa_tab = BekernFsa::new(
            Arc::clone(&idx),
            FsaOptions {
                allow_percussion_tab: true,
                ..Default::default()
            },
        );
        fsa_tab.step_token("<schema:full>").unwrap();
        fsa_tab.step_token("<part>").unwrap();
        fsa_tab.step_token("<staff-def>").unwrap();
        fsa_tab.step_token("clef-TAB-2").unwrap();
        fsa_tab.step_token("<transpose>").unwrap();
        fsa_tab.step_token("diat-0").unwrap();
        fsa_tab.step_token("chrom-0").unwrap();

        // 2. <kicks-open> + <cadenza-start> must not clobber kicks_saved_tsig;
        //    alternating time signatures + parity must survive suspend/restore.
        let mut fsa_cad = BekernFsa::new(Arc::clone(&idx), FsaOptions::default());
        for t in [
            "clef-G-2",
            "key+0",
            "time-3-4",
            "time-2-4",
            "half",
            "C",
            "4",
            "quarter",
            "D",
            "4",
            "bar", // finishes 3/4 bar, flips alt_parity to 1 (2/4 active)
            "<cadenza-start>",
            "whole",
            "C",
            "4",
            "<cadenza-stop>",
            "half",
            "C",
            "4",
            "bar", // must pass 2/4 bar and flip parity back to 0 (3/4 active)
            "half",
            "C",
            "4",
            "quarter",
            "D",
            "4",
            "bar", // must pass 3/4 bar
        ] {
            fsa_cad.step_token(t).unwrap();
        }
        // Kicks + cadenza nesting preserves tsig across both closes
        fsa_cad.step_token("<kicks-open>").unwrap();
        fsa_cad.step_token("<cadenza-start>").unwrap();
        fsa_cad.step_token("whole").unwrap();
        fsa_cad.step_token("C").unwrap();
        fsa_cad.step_token("4").unwrap();
        fsa_cad.step_token("<cadenza-stop>").unwrap();
        fsa_cad.step_token("<kicks-close>").unwrap();
        // Now 2/4 is restored (alternated from 3/4) -> half C 4 bar succeeds, whole C 4 bar fails
        fsa_cad.step_token("half").unwrap();
        fsa_cad.step_token("C").unwrap();
        fsa_cad.step_token("4").unwrap();
        fsa_cad.step_token("bar").unwrap();

        // 3. CompMode::TimeDen (comp_val == 1): non-caut `time 3 / 1` allows 3 whole notes in allowed_normal_music_into,
        //    while `<caut> time 3 / 1` restores 4/4 before fallthrough in both allowed_ids and step_core_music.
        let strict_opts = FsaOptions {
            strict: true,
            ..Default::default()
        };
        let mut fsa_td = BekernFsa::new(Arc::clone(&idx), strict_opts);
        for t in [
            "clef-G-2", "key+0", "time-2-4", "half", "C", "4", "bar", "time", "3", "/", "1",
        ] {
            fsa_td.step_token(t).unwrap();
        }
        let whole_id = idx.id_of("whole").unwrap();
        let allowed = fsa_td.allowed_ids(&DecodeSelectOptions::default());
        assert!(
            allowed.contains(&whole_id),
            "scratch apply_tsig(3/1) must allow whole note (4 beats <= 12 beats) right after time 3 / 1"
        );
        for _ in 0..3 {
            fsa_td.step_token("whole").unwrap();
            fsa_td.step_token("C").unwrap();
            fsa_td.step_token("4").unwrap();
        }
        fsa_td.step_token("bar").unwrap();

        let mut fsa_caut_td = BekernFsa::new(Arc::clone(&idx), strict_opts);
        for t in [
            "clef-G-2", "key+0", "time-4-4", "whole", "C", "4", "<caut>", "time", "3", "/", "1",
        ] {
            fsa_caut_td.step_token(t).unwrap();
        }
        let allowed_caut = fsa_caut_td.allowed_ids(&DecodeSelectOptions::default());
        assert!(
            !allowed_caut.contains(&whole_id),
            "<caut> time 3 / 1 must not expand bar budget to 3/1"
        );
        fsa_caut_td.step_token("bar").unwrap();
        // Next bar must still be 4/4 (not 3/1)
        fsa_caut_td.step_token("whole").unwrap();
        fsa_caut_td.step_token("C").unwrap();
        fsa_caut_td.step_token("4").unwrap();
        fsa_caut_td.step_token("bar").unwrap();
    }

    #[test]
    fn guitar_tab_staff_context_allows_clef_t_fret_and_str_even_when_allow_percussion_tab_false() {
        let vocab = vec![
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "lines-6",
            "tuning-guitar-std",
            "clef-T-5",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "quarter",
            "E",
            "4",
            "stem-down",
            "fret-1",
            "str-6",
            "bar",
        ];
        let idx = VocabIndex::from_tokens(&vocab).unwrap();
        let mut fsa = BekernFsa::new(
            Arc::clone(&idx),
            FsaOptions {
                allow_percussion_tab: false,
                syntax_only: true,
                ..Default::default()
            },
        );
        for tok in ["<schema:full>", "<part>", "<staff-def>", "lines-6", "tuning-guitar-std"] {
            fsa.step_token(tok).unwrap();
        }
        let clef_t5_id = idx.id_of("clef-T-5").unwrap();
        let allowed_after_tuning = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(
            allowed_after_tuning.contains(&clef_t5_id),
            "clef-T-5 must be allowed after lines-6 tuning-guitar-std"
        );
        for tok in ["clef-T-5", "key+0", "time-4-4", "quarter", "E", "4"] {
            fsa.step_token(tok).unwrap();
        }
        let fret1_id = idx.id_of("fret-1").unwrap();
        let str6_id = idx.id_of("str-6").unwrap();
        let allowed_tail = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(
            allowed_tail.contains(&fret1_id) && allowed_tail.contains(&str6_id),
            "fret-* and str-* must be allowed on PitchTail in guitar TAB context"
        );
        fsa.step_token("fret-1").unwrap();
        fsa.step_token("stem-down").unwrap();
        let allowed_after_stem = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(
            allowed_after_stem.contains(&str6_id),
            "str-* must remain allowed after stem-down on PitchTail"
        );
        fsa.step_token("str-6").unwrap();
        fsa.step_token("bar").unwrap();
    }

    #[test]
    fn sys2_staff_expansion_and_syntax_only_tuplet_auto_close() {
        // 1. System 1 has 2 staves, System 2 expands to 3 staves (Aloha Oe pattern)
        let mut vocab: Vec<String> = vec![
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "clef-F-4",
            "key+0",
            "time-4-4",
            "<staff>",
            "voice-1",
            "voice-2",
            "tup-open",
            ":",
            "2",
            "3",
            "eighth",
            "16th",
            "C",
            "4",
            "5",
            "whole",
            "bar",
            "bar-light-heavy",
            "tup-close",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let idx =
            VocabIndex::from_tokens(&vocab.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();
        let mut fsa = BekernFsa::new(
            Arc::clone(&idx),
            FsaOptions {
                syntax_only: true,
                ..Default::default()
            },
        );
        for t in [
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "<part>",
            "<staff-def>",
            "clef-F-4",
            "key+0",
            "time-4-4",
            "whole",
            "C",
            "4",
            "<staff>",
            "whole",
            "C",
            "3",
            "bar",
            "<sys>",
        ] {
            if t == "3" {
                fsa.step_token("4").unwrap();
            } else {
                fsa.step_token(t).unwrap();
            }
        }
        // System 2 adds a 3rd <part> + <staff-def> + <staff>
        for t in [
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "<part>",
            "<staff-def>",
            "clef-F-4",
            "whole",
            "C",
            "4",
            "<staff>",
            "whole",
            "C",
            "4",
            "<staff>",
            "whole",
            "C",
            "4",
            "bar",
        ] {
            fsa.step_token(t).unwrap();
        }

        // 2. Debussy nested tuplet auto-close on voice-2 / <staff> / bar when syntax_only=true
        // On staff 0 of 3-staff System 2: voice-2, <staff>, and bar (variable-staff cutaway) are all allowed.
        for t in [
            "voice-1", "tup-open", "3", ":", "2", "eighth", "C", "5", "tup-open", "3", ":", "2",
            "16th", "C", "5", "tup-close",
        ] {
            fsa.step_token(t).unwrap();
        }
        let voice2_id = idx.id_of("voice-2").unwrap();
        let staff_id = idx.id_of("<staff>").unwrap();
        let bar_id = idx.id_of("bar").unwrap();
        let allowed_s0 = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(allowed_s0.contains(&voice2_id));
        assert!(allowed_s0.contains(&staff_id));
        assert!(allowed_s0.contains(&bar_id));
        fsa.step_token("voice-2").unwrap();
        fsa.step_token("whole").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("<staff>").unwrap();
        fsa.step_token("whole").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("<staff>").unwrap();
        // Now on staff 2 (final staff of 3-staff System 2): nested tuplet auto-closes on voice-2 / bar, while <staff> is forbidden.
        for t in [
            "voice-1", "tup-open", "3", ":", "2", "eighth", "C", "5", "tup-open", "3", ":", "2",
            "16th", "C", "5", "tup-close",
        ] {
            fsa.step_token(t).unwrap();
        }
        let allowed_s2 = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(allowed_s2.contains(&voice2_id));
        assert!(!allowed_s2.contains(&staff_id));
        assert!(allowed_s2.contains(&bar_id));
        fsa.step_token("voice-2").unwrap();
        fsa.step_token("whole").unwrap();
        fsa.step_token("C").unwrap();
        fsa.step_token("4").unwrap();
        fsa.step_token("bar").unwrap();
        assert!(fsa.can_emit_eos(None, None));
        vocab.clear();
    }

    #[test]
    fn declared_staves_upper_cap_and_cutaway_bar_allowance() {
        let mut vocab: Vec<String> = vec![
            "<pad>", "<bos>", "<eos>", "<sys>", "<schema:full>", "<part>", "<staff-def>",
            "<staff>", "<bar-mid>", "<multirest>", "clef-G-2", "clef-F-4", "key+0", "time-4-4",
            "whole", "C", "4", "bar", "bar-light-heavy", "rest-4",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let idx =
            VocabIndex::from_tokens(&vocab.iter().map(String::as_str).collect::<Vec<_>>()).unwrap();

        // Case A: 7-staff upper cap STILL blocks emitting an 8th staff separator (declared_staves + 1),
        // while cutaway bars with fewer than 7 staves (e.g. aloha-oe 7->3 staves) ARE allowed to emit
        // bar / bar-light-heavy / <sys> / <eos> in both grammar and syntax_only modes.
        for syntax_only in [false, true] {
            let mut fsa = BekernFsa::new(
                Arc::clone(&idx),
                FsaOptions {
                    syntax_only,
                    ..Default::default()
                },
            );
            fsa.step_token("<schema:full>").unwrap();
            for s in 0..7 {
                fsa.step_token("<part>").unwrap();
                fsa.step_token("<staff-def>").unwrap();
                fsa.step_token("clef-G-2").unwrap();
                if s == 0 {
                    fsa.step_token("key+0").unwrap();
                    fsa.step_token("time-4-4").unwrap();
                }
            }
            let staff_id = idx.id_of("<staff>").unwrap();
            let bar_id = idx.id_of("bar").unwrap();
            let bar_lh_id = idx.id_of("bar-light-heavy").unwrap();
            let sys_id = idx.id_of("<sys>").unwrap();
            let eos_id = idx.id_of("<eos>").unwrap();
            for s in 0..7 {
                fsa.step_token("whole").unwrap();
                fsa.step_token("C").unwrap();
                fsa.step_token("4").unwrap();
                let allowed = fsa.allowed_ids(&DecodeSelectOptions::default());
                if s < 6 {
                    assert!(allowed.contains(&staff_id), "s={s} syntax_only={syntax_only}");
                    assert!(allowed.contains(&bar_id), "cutaway bar blocked at s={s} syntax_only={syntax_only}");
                    assert!(allowed.contains(&bar_lh_id), "cutaway bar-light-heavy blocked at s={s} syntax_only={syntax_only}");
                    assert!(allowed.contains(&sys_id), "cutaway <sys> blocked at s={s} syntax_only={syntax_only}");
                    assert!(allowed.contains(&eos_id), "cutaway <eos> blocked at s={s} syntax_only={syntax_only}");
                    assert!(fsa.can_emit_sys(), "can_emit_sys false at s={s} syntax_only={syntax_only}");
                    assert!(fsa.can_emit_eos(None, None), "can_emit_eos false at s={s} syntax_only={syntax_only}");
                    fsa.step_token("<staff>").unwrap();
                } else {
                    assert!(!allowed.contains(&staff_id), "overflow allowed at s=6 syntax_only={syntax_only}");
                    assert!(fsa.step_token("<staff>").is_err(), "8th staff step must fail at s=6 syntax_only={syntax_only}");
                    assert!(allowed.contains(&bar_id), "bar blocked at s=6 syntax_only={syntax_only}");
                }
            }
            fsa.step_token("bar").unwrap();
        }

        // Case B: Cutaway / variable-staff bar (e.g. 7->3 staves or 4->2 staves) explicitly transitions
        // through bar, <sys>, and <eos> cleanly when staff_seps_in_bar < declared_staves - 1.
        for syntax_only in [false, true] {
            let mut fsa = BekernFsa::new(
                Arc::clone(&idx),
                FsaOptions {
                    syntax_only,
                    ..Default::default()
                },
            );
            fsa.step_token("<schema:full>").unwrap();
            for s in 0..7 {
                fsa.step_token("<part>").unwrap();
                fsa.step_token("<staff-def>").unwrap();
                fsa.step_token("clef-G-2").unwrap();
                if s == 0 {
                    fsa.step_token("key+0").unwrap();
                    fsa.step_token("time-4-4").unwrap();
                }
            }
            let bar_id = idx.id_of("bar").unwrap();
            let sys_id = idx.id_of("<sys>").unwrap();
            let eos_id = idx.id_of("<eos>").unwrap();
            let staff_id = idx.id_of("<staff>").unwrap();
            // Emit only 3 of 7 staves, then close bar.
            for s in 0..3 {
                fsa.step_token("whole").unwrap();
                fsa.step_token("C").unwrap();
                fsa.step_token("4").unwrap();
                let allowed = fsa.allowed_ids(&DecodeSelectOptions::default());
                assert!(allowed.contains(&bar_id));
                assert!(allowed.contains(&sys_id));
                assert!(allowed.contains(&eos_id));
                assert!(allowed.contains(&staff_id));
                if s < 2 {
                    fsa.step_token("<staff>").unwrap();
                }
            }
            fsa.step_token("bar").unwrap();
            // Partial 2nd bar on 1 staff can still emit <sys> or <eos>.
            fsa.step_token("whole").unwrap();
            fsa.step_token("C").unwrap();
            fsa.step_token("4").unwrap();
            assert!(fsa.can_emit_sys());
            assert!(fsa.can_emit_eos(None, None));
            let allowed = fsa.allowed_ids(&DecodeSelectOptions::default());
            assert!(allowed.contains(&sys_id));
            assert!(allowed.contains(&eos_id));
            fsa.step_token("<sys>").unwrap();
        }
        vocab.clear();
    }

    #[test]
    fn syntax_only_sys_is_capped_with_partial_bar_allows_eos() {
        let vocab = vec![
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "<staff>",
            "clef-G-2",
            "clef-F-4",
            "key+0",
            "time-4-4",
            "whole",
            "C",
            "4",
            "bar",
        ];
        let idx = VocabIndex::from_tokens(&vocab).unwrap();
        let mut fsa = BekernFsa::new(
            Arc::clone(&idx),
            FsaOptions {
                syntax_only: true,
                ..Default::default()
            },
        );
        fsa.step_token("<schema:full>").unwrap();
        fsa.step_token("<part>").unwrap();
        fsa.step_token("<staff-def>").unwrap();
        fsa.step_token("clef-G-2").unwrap();
        fsa.step_token("key+0").unwrap();
        fsa.step_token("time-4-4").unwrap();
        fsa.step_token("<part>").unwrap();
        fsa.step_token("<staff-def>").unwrap();
        fsa.step_token("clef-F-4").unwrap();

        // Advance MAX_BARS_PER_SYSTEM (28) complete 2-staff bars so sys_is_capped() becomes true.
        for _ in 0..MAX_BARS_PER_SYSTEM {
            for tok in ["whole", "C", "4", "<staff>", "whole", "C", "4", "bar"] {
                fsa.step_token(tok).unwrap();
            }
        }
        assert!(fsa.state.ms.sys_is_capped());

        // Enter a partial next bar on staff 0 while sys_is_capped().
        // sys_capped disables normal body/staff tokens, so <eos> must remain allowed to avoid deadlock.
        for tok in ["whole", "C", "4"] {
            fsa.step_token(tok).unwrap();
        }
        assert!(fsa.state.ms.sys_is_capped());
        assert!(fsa.can_emit_eos(None, None));

        let eos_id = idx.id_of("<eos>").unwrap();
        let allowed = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(
            allowed.contains(&eos_id),
            "<eos> must be allowed when syntax_only && sys_is_capped"
        );
        let mut logits = vec![-10.0f32; idx.len()];
        logits[eos_id] = 10.0;
        assert_eq!(
            fsa.select_next_token(&logits, &DecodeSelectOptions::default()),
            eos_id
        );
    }

    #[test]
    fn pure_cfg_rational_tick_grid_and_legacy_invariance() {
        assert_eq!(PURE_CFG_TICK_GRID, 8_168_160);
        assert!(Rat { num: 1, den: 1 }.fits_tick_grid());
        assert!(Rat { num: 1, den: 32 }.fits_tick_grid());
        assert!(Rat::new(1, 3).fits_tick_grid());
        assert!(Rat::new(1, 7).fits_tick_grid());
        assert!(Rat::new(1, 11).fits_tick_grid());
        assert!(Rat::new(1, 13).fits_tick_grid());
        assert!(Rat::new(1, 17).fits_tick_grid());
        assert!(!Rat::new(1, 64).fits_tick_grid());
        assert!(!Rat::new(1, 19).fits_tick_grid());

        let def_opts = FsaOptions::default();
        assert!(!def_opts.pure_cfg_rational);

        // Legacy mode (pure_cfg_rational == false) still enforces MAX_SYSTEMS,
        // MAX_CONSECUTIVE_BAR_REST, and MAX_CONSEC_DIR_SPANS.
        let mut fsa_leg = build_fsa(FsaOptions {
            strict: true,
            pure_cfg_rational: false,
            ..Default::default()
        });
        for t in ["<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4"] {
            fsa_leg.step_token(t).unwrap();
        }
        for _ in 0..4 {
            fsa_leg.step_token("<dir>").unwrap();
            fsa_leg.step_token("</text_span>").unwrap();
        }
        let dir_id = fsa_leg.vocab().id_of("<dir>").unwrap();
        assert!(
            !fsa_leg
                .allowed_ids(&DecodeSelectOptions::default())
                .contains(&dir_id),
            "legacy mode must still block 5th consecutive <dir> span"
        );
        for _ in 0..MAX_CONSECUTIVE_BAR_REST {
            fsa_leg.step_token("bar-rest").unwrap();
            fsa_leg.step_token("bar").unwrap();
        }
        assert!(
            fsa_leg.step_token("bar-rest").is_err(),
            "legacy mode must still block 65th consecutive bar-rest"
        );
    }

    #[test]
    fn pure_cfg_rational_enforces_conservation_and_declared_staves_while_bypassing_caps() {
        let mut fsa = build_fsa(FsaOptions {
            strict: true,
            syntax_only: true, // pure_cfg_rational must force syntax_only = false
            pure_cfg_rational: true,
            ..Default::default()
        });
        assert!(!fsa.options().syntax_only);

        // 2-staff <schema:full> header
        for t in [
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "<part>",
            "<staff-def>",
            "clef-F-4",
            "key+0",
            "time-4-4",
        ] {
            fsa.step_token(t).unwrap();
        }

        // 1. Rational measure-tick conservation is ACTIVE (whole fills 4/4; quarter/256th blocked).
        for t in ["whole", "C", "4"] {
            fsa.step_token(t).unwrap();
        }
        let quarter_id = fsa.vocab().id_of("quarter").unwrap();
        let dur_256_id = fsa.vocab().id_of("256th").unwrap();
        let allowed_full = fsa.allowed_ids(&DecodeSelectOptions::default());
        assert!(!allowed_full.contains(&quarter_id));
        assert!(!allowed_full.contains(&dur_256_id));
        assert!(fsa.step_token("quarter").is_err());

        // 2. declared_staves structural invariant (2 staves) is PRESERVED: 1st <staff> ok, 2nd <staff> rejected.
        fsa.step_token("<staff>").unwrap();
        for t in ["whole", "C", "4"] {
            fsa.step_token(t).unwrap();
        }
        let staff_id = fsa.vocab().id_of("<staff>").unwrap();
        assert!(!fsa
            .allowed_ids(&DecodeSelectOptions::default())
            .contains(&staff_id));
        assert!(fsa.step_token("<staff>").is_err());
        fsa.step_token("bar").unwrap();

        // 3. Bypass > MAX_CONSEC_DIR_SPANS (4), DEFAULT_MODE_GATE_CONF_THRESH, and MAX_LAYER3_SPAN_TOKENS (128).
        let low_gate = DecodeSelectOptions {
            text_gate_prob: Some(0.01),
            mode_gate_conf_thresh: 0.99,
            ..Default::default()
        };
        let dir_id = fsa.vocab().id_of("<dir>").unwrap();
        for _ in 0..6 {
            assert!(fsa.allowed_ids(&low_gate).contains(&dir_id));
            fsa.step_token("<dir>").unwrap();
            fsa.step_token("</text_span>").unwrap();
        }
        fsa.step_token("<dir>").unwrap();
        for _ in 0..(MAX_LAYER3_SPAN_TOKENS + 8) {
            fsa.step_token("lyr-mid").unwrap();
        }
        fsa.step_token("</text_span>").unwrap();

        // 4. Bypass MAX_CONSECUTIVE_GRACE (8), MAX_CHORDS_PER_ONSET (8), MAX_MODS_PER_EVENT (8), MAX_CONSEC_VOICE_SWITCHES (2).
        for t in ["voice-1", "voice-2", "voice-3", "voice-1"] {
            fsa.step_token(t).unwrap();
        }
        for _ in 0..(MAX_CONSECUTIVE_GRACE + 2) {
            for t in ["grace", "eighth", "C", "5"] {
                fsa.step_token(t).unwrap();
            }
        }
        for t in ["whole", "C", "4"] {
            fsa.step_token(t).unwrap();
        }
        for _ in 0..(MAX_MODS_PER_EVENT + 2) {
            fsa.step_token("stacc").unwrap();
        }
        for _ in 0..(MAX_CHORDS_PER_ONSET + 2) {
            for t in ["chord", "whole", "E", "4"] {
                fsa.step_token(t).unwrap();
            }
        }
        fsa.step_token("<staff>").unwrap();
        fsa.step_token("bar-rest").unwrap();
        fsa.step_token("bar").unwrap();

        // 5. Bypass MAX_CONSECUTIVE_BAR_REST (64) and MAX_BARS_PER_SYSTEM (28).
        for _ in 0..(MAX_CONSECUTIVE_BAR_REST + 6) {
            fsa.step_token("bar-rest").unwrap();
            fsa.step_token("<staff>").unwrap();
            fsa.step_token("bar-rest").unwrap();
            fsa.step_token("bar").unwrap();
        }

        // 6. Bypass MAX_SYSTEMS (24) and identical-system repeat hash cap.
        for _ in 0..(MAX_SYSTEMS + 2) {
            assert!(fsa.can_emit_sys());
            fsa.step_token("<sys>").unwrap();
            for t in [
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
                "<part>",
                "<staff-def>",
                "clef-F-4",
                "key+0",
                "time-4-4",
                "whole",
                "C",
                "4",
                "<staff>",
                "whole",
                "C",
                "4",
                "bar",
            ] {
                fsa.step_token(t).unwrap();
            }
        }
        assert!(fsa.can_emit_sys());
    }

    #[test]
    fn zero_legal_continuations_signal_reports_empty_mask_and_all_neg_inf_logits() {
        let fsa = build_fsa(FsaOptions {
            strict: true,
            pure_cfg_rational: true,
            ..Default::default()
        });
        let opts = DecodeSelectOptions::default();

        // Normal non-empty legal mask
        let mut mask = vec![0u8; fsa.vocab().len()];
        fsa.allowed_mask_into(&mut mask, &opts);
        assert!(fsa.last_legal_count() > 0);
        assert!(!fsa.had_zero_legal_continuations());

        // All -inf logits -> select_next_token & select_next_token_with_stats report 0 legal continuations
        let neg_inf_logits = vec![f32::NEG_INFINITY; fsa.vocab().len()];
        let _picked = fsa.select_next_token(&neg_inf_logits, &opts);
        assert_eq!(fsa.last_legal_count(), 0);
        assert!(fsa.had_zero_legal_continuations());

        let _stat = fsa.select_next_token_with_stats(
            &neg_inf_logits,
            &opts,
            &SelectTokenStatsOptions::default(),
        );
        assert_eq!(fsa.last_legal_count(), 0);
        assert!(fsa.had_zero_legal_continuations());

        // Finite logits restore non-zero legal count
        let finite_logits = vec![0.0f32; fsa.vocab().len()];
        let _picked_ok = fsa.select_next_token(&finite_logits, &opts);
        assert!(fsa.last_legal_count() > 0);
        assert!(!fsa.had_zero_legal_continuations());

        // Authentic empty mask: `<part>` with a minimal vocab lacking `<staff-def>` and `<part_name>`.
        let dead_vocab = ["<pad>", "<bos>", "<eos>", "<schema:full>", "<part>"];
        let dead_idx = VocabIndex::from_tokens(&dead_vocab).unwrap();
        let mut dead_fsa = BekernFsa::new(
            dead_idx,
            FsaOptions {
                pure_cfg_rational: true,
                ..Default::default()
            },
        );
        dead_fsa.step_token("<schema:full>").unwrap();
        dead_fsa.step_token("<part>").unwrap();
        let mut dead_mask = vec![0u8; dead_vocab.len()];
        let eos_ok = dead_fsa.allowed_mask_into(&mut dead_mask, &opts);
        assert!(!eos_ok);
        assert!(dead_mask.iter().all(|&m| m == 0));
        assert_eq!(dead_fsa.last_legal_count(), 0);
        assert!(dead_fsa.had_zero_legal_continuations());

        let dead_logits = vec![1.0f32; dead_vocab.len()];
        let _ = dead_fsa.select_next_token(&dead_logits, &opts);
        assert_eq!(dead_fsa.last_legal_count(), 0);
        assert!(dead_fsa.had_zero_legal_continuations());
    }

    #[test]
    fn pure_cfg_rational_bypasses_header_repeat_pickup_and_56_staff_caps() {
        // 1. single_staff_hdr_repeat_capped bypassed in pure_cfg_rational mode
        //    (triggers on system 2+ when first_sys_staves == 1).
        let mut leg_hdr = build_fsa(FsaOptions {
            strict: true,
            pure_cfg_rational: false,
            ..Default::default()
        });
        let mut pcr_hdr = build_fsa(FsaOptions {
            strict: true,
            pure_cfg_rational: true,
            ..Default::default()
        });
        let hdr_seq = [
            "clef-G-2", "key+0", "time-4-4", "whole", "C", "4", "bar", "<sys>",
            "clef-G-2", "key+0", "time-4-4", "clef-G-2", "key+0", "time-4-4",
        ];
        for t in hdr_seq {
            leg_hdr.step_token(t).unwrap();
            pcr_hdr.step_token(t).unwrap();
        }
        assert!(leg_hdr.step_token("clef-G-2").is_err());
        assert!(pcr_hdr.step_token("clef-G-2").is_ok());

        // 2. short_pickup_time_ok bypassed in pure_cfg_rational mode (`time-1-16`).
        let mut pick_toks = test_vocab_tokens();
        if !pick_toks.contains(&"time-1-16") {
            pick_toks.push("time-1-16");
        }
        let pick_vocab = VocabIndex::from_tokens(&pick_toks).unwrap();
        let mut leg_pick = BekernFsa::new(
            Arc::clone(&pick_vocab),
            FsaOptions {
                strict: true,
                pure_cfg_rational: false,
                ..Default::default()
            },
        );
        let mut pcr_pick = BekernFsa::new(
            pick_vocab,
            FsaOptions {
                strict: true,
                pure_cfg_rational: true,
                ..Default::default()
            },
        );
        for t in ["clef-G-2", "key+0", "time-4-4", "whole", "C", "4"] {
            leg_pick.step_token(t).unwrap();
            pcr_pick.step_token(t).unwrap();
        }
        assert!(leg_pick.step_token("time-1-16").is_err());
        assert!(pcr_pick.step_token("time-1-16").is_ok());

        // 3. MAX_STAVES_SYNTAX_ONLY (56) cap in staff_def_allowed_now/part_allowed_now
        //    bypassed in pure_cfg_rational mode.
        let mut leg_st = build_fsa(FsaOptions {
            strict: true,
            pure_cfg_rational: false,
            ..Default::default()
        });
        let mut pcr_st = build_fsa(FsaOptions {
            strict: true,
            pure_cfg_rational: true,
            ..Default::default()
        });
        leg_st.step_token("<schema:full>").unwrap();
        pcr_st.step_token("<schema:full>").unwrap();
        for _ in 0..MAX_STAVES_SYNTAX_ONLY {
            for t in ["<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4"] {
                leg_st.step_token(t).unwrap();
                pcr_st.step_token(t).unwrap();
            }
        }
        assert!(leg_st.step_token("<part>").is_err());
        for _ in 0..2 {
            for t in ["<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4"] {
                pcr_st.step_token(t).unwrap();
            }
        }
    }

    fn exp145_test_vocab() -> Arc<VocabIndex> {
        let mut toks = test_vocab_tokens();
        for extra in [
            "key+1",
            "key-hidden",
            "time-2-4",
            "bar-double",
            "bar-none",
            "rest-hidden",
            "dot",
            "<sys_lyr>",
        ] {
            if !toks.contains(&extra) {
                toks.push(extra);
            }
        }
        VocabIndex::from_tokens(&toks).unwrap()
    }

    #[test]
    fn pure_cfg_rational_allows_bounded_repeated_bar_rest_in_non_strict_only() {
        let vocab = exp145_test_vocab();
        let br_id = vocab.id_of("bar-rest").unwrap();
        let sel = DecodeSelectOptions::default();

        // 1. Non-strict pure_cfg_rational accepts 2x bar-rest in 4/4, 3/4, 2/4
        //    and rejects overflow (3rd bar-rest in 4/4 and 3/4).
        for (time_tok, allow_count) in [("time-4-4", 2usize), ("time-3-4", 2), ("time-2-4", 4)] {
            let mut fsa = BekernFsa::new(
                Arc::clone(&vocab),
                FsaOptions {
                    strict: false,
                    pure_cfg_rational: true,
                    ..Default::default()
                },
            );
            for t in ["<schema:full>", "<part>", "<staff-def>", "clef-G-2", "key+0", time_tok] {
                fsa.step_token(t).unwrap();
            }
            fsa.step_token("voice-1").unwrap();
            for _ in 0..allow_count {
                assert!(fsa.allowed_ids(&sel).contains(&br_id));
                fsa.step_token("bar-rest").unwrap();
            }
            assert!(
                !fsa.allowed_ids(&sel).contains(&br_id),
                "expected meter-bounded rejection after {allow_count} bar-rests in {time_tok}"
            );
            assert!(fsa.step_token("bar-rest").is_err());
            assert!(fsa.last_legal_count() > 0);
            assert!(!fsa.had_zero_legal_continuations());
            fsa.step_token("bar").unwrap();
            assert!(fsa.allowed_ids(&sel).contains(&br_id));
        }

        // 2. Repeated bar-rest across <staff> and after time-4-4 matches exp-tabgrid-145 patterns.
        let mut fsa_ms = BekernFsa::new(
            Arc::clone(&vocab),
            FsaOptions {
                strict: false,
                pure_cfg_rational: true,
                ..Default::default()
            },
        );
        for t in [
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "<part>",
            "<staff-def>",
            "clef-F-4",
            "key+0",
            "time-4-4",
            "voice-1",
            "bar-rest",
            "bar-rest",
            "<staff>",
            "voice-1",
            "bar-rest",
            "bar-rest",
            "bar",
            "voice-1",
            "bar-rest",
            "bar-rest",
            "bar",
        ] {
            let tid = vocab.id_of(t).unwrap();
            assert!(fsa_ms.allowed_ids(&sel).contains(&tid), "mask rejected {t}");
            fsa_ms.step_token(t).unwrap();
        }
        assert!(fsa_ms.can_emit_eos(None, None));

        // 3. Strict pure_cfg_rational, legacy mode, and unbarred meters still reject dup bar-rest.
        for (opts, time_tok) in [
            (
                FsaOptions {
                    strict: true,
                    pure_cfg_rational: true,
                    ..Default::default()
                },
                "time-4-4",
            ),
            (
                FsaOptions {
                    strict: false,
                    pure_cfg_rational: false,
                    ..Default::default()
                },
                "time-4-4",
            ),
            (
                FsaOptions {
                    strict: false,
                    pure_cfg_rational: true,
                    ..Default::default()
                },
                "time-senza-misura",
            ),
        ] {
            let mut fsa = BekernFsa::new(Arc::clone(&vocab), opts);
            for t in [
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                time_tok,
                "voice-1",
                "bar-rest",
            ] {
                fsa.step_token(t).unwrap();
            }
            assert!(!fsa.allowed_ids(&sel).contains(&br_id));
            assert!(fsa.step_token("bar-rest").is_err());
        }
    }

    #[test]
    fn key_hidden_modifier_allowed_after_key_sig_without_weakening_key_caps() {
        let vocab = exp145_test_vocab();
        let kh_id = vocab.id_of("key-hidden").unwrap();
        let k2_id = vocab.id_of("key+2").unwrap();
        let sel = DecodeSelectOptions::default();

        for strict in [false, true] {
            let mut fsa = BekernFsa::new(
                Arc::clone(&vocab),
                FsaOptions {
                    strict,
                    pure_cfg_rational: true,
                    ..Default::default()
                },
            );
            // Header `key+1 key-hidden` does not double-count `header_keys` (1 declared staff).
            let seq = [
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+1",
                "key-hidden",
                "time-4-4",
                "voice-1",
                "bar-rest",
                "bar",
                "key+1",
                "key-hidden",
                "voice-1",
                "whole",
                "C",
                "4",
                "bar-double",
                "key-1",
                "key-hidden",
                "voice-1",
                "whole",
                "D",
                "4",
                "bar",
                "key-custom-open",
                "key-custom-close",
                "key-hidden",
                "voice-1",
                "whole",
                "E",
                "4",
                "bar",
            ];
            for t in seq {
                let tid = vocab.id_of(t).unwrap();
                assert!(
                    fsa.allowed_ids(&sel).contains(&tid),
                    "strict={strict} mask rejected {t}"
                );
                fsa.step_token(t).unwrap();
            }
            // Reject duplicate `key-hidden` and second `key+2` immediately after `key+1 key-hidden`.
            fsa.step_token("key+1").unwrap();
            assert!(fsa.allowed_ids(&sel).contains(&kh_id));
            assert!(!fsa.allowed_ids(&sel).contains(&k2_id));
            assert!(fsa.step_token("key+2").is_err());

            fsa.step_token("key-hidden").unwrap();
            assert!(!fsa.allowed_ids(&sel).contains(&kh_id));
            assert!(!fsa.allowed_ids(&sel).contains(&k2_id));
            assert!(fsa.step_token("key-hidden").is_err());
            assert!(fsa.step_token("key+2").is_err());

            // Reject `key-hidden` detached from key signature once `midbar_keys == 1`.
            fsa.step_token("voice-1").unwrap();
            assert!(!fsa.allowed_ids(&sel).contains(&kh_id));
            assert!(fsa.step_token("key-hidden").is_err());
            fsa.step_token("whole").unwrap();
            fsa.step_token("F").unwrap();
            fsa.step_token("4").unwrap();
            fsa.step_token("bar").unwrap();
            assert!(fsa.can_emit_eos(None, None));

            // Strict mode rejects mid-bar `key-hidden` after a partial beat.
            if strict {
                fsa.step_token("voice-1").unwrap();
                fsa.step_token("quarter").unwrap();
                fsa.step_token("C").unwrap();
                fsa.step_token("4").unwrap();
                assert!(!fsa.allowed_ids(&sel).contains(&kh_id));
                assert!(fsa.step_token("key-hidden").is_err());
            }
        }
    }

    #[test]
    fn empty_span_sys_boundaries_pass_and_rest_hidden_conserves_meter() {
        let vocab = exp145_test_vocab();
        let sel = DecodeSelectOptions::default();

        // 1. Clean empty `<dir> </text_span>` and `bar-none <sys_lyr> </text_span>` allow `<sys>` and `<eos>`.
        let mut fsa = BekernFsa::new(
            Arc::clone(&vocab),
            FsaOptions {
                strict: false,
                pure_cfg_rational: true,
                ..Default::default()
            },
        );
        let seq = [
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "voice-1",
            "whole",
            "C",
            "4",
            "bar",
            "<dir>",
            "</text_span>",
            "<dir>",
            "</text_span>",
            "<sys>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "voice-1",
            "whole",
            "D",
            "4",
            "bar-none",
            "<sys_lyr>",
            "</text_span>",
            "<sys>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "voice-1",
            "whole",
            "E",
            "4",
            "bar",
        ];
        for t in seq {
            let tid = vocab.id_of(t).unwrap();
            assert!(fsa.allowed_ids(&sel).contains(&tid), "mask rejected {t}");
            fsa.step_token(t).unwrap();
        }
        assert!(fsa.can_emit_sys());
        assert!(fsa.can_emit_eos(None, None));

        // Unclosed text span still blocks `<sys>` and `<eos>`.
        fsa.step_token("<sys_lyr>").unwrap();
        assert!(!fsa.can_emit_sys());
        assert!(!fsa.can_emit_eos(None, None));
        fsa.step_token("</text_span>").unwrap();
        assert!(fsa.can_emit_sys());

        // 2. `rest-hidden` conserves exact rational meter capacity (`4 + 6 = 10` in non-strict 4/4):
        //    overflowing `half` / `dot` / `whole` remain rejected without deadlock.
        let mut fsa_rh = BekernFsa::new(
            Arc::clone(&vocab),
            FsaOptions {
                strict: false,
                pure_cfg_rational: true,
                ..Default::default()
            },
        );
        for t in [
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "voice-1",
            "bar-rest",
            "rest-hidden",
            "whole",
            "dot",
        ] {
            fsa_rh.step_token(t).unwrap();
        }
        let half_id = vocab.id_of("half").unwrap();
        let dot_id = vocab.id_of("dot").unwrap();
        let bar_id = vocab.id_of("bar").unwrap();
        let allowed = fsa_rh.allowed_ids(&sel);
        assert!(allowed.contains(&bar_id));
        assert!(!allowed.contains(&half_id));
        assert!(!allowed.contains(&dot_id));
        assert!(fsa_rh.last_legal_count() > 0);
        assert!(!fsa_rh.had_zero_legal_continuations());
        assert!(fsa_rh.step_token("half").is_err());
        assert!(fsa_rh.step_token("dot").is_err());
        fsa_rh.step_token("bar").unwrap();
    }

    #[test]
    fn parse_tuplet_start_and_fsa_accept_compact_forms_atomically() {
        for (tok, expected) in [
            ("tuplet-start-3-2", (3, 2)),
            ("tuplet-start-3:2", (3, 2)),
            ("tuplet-start-3/2", (3, 2)),
            ("tup-open-5-4", (5, 4)),
            ("tup-open-5:4", (5, 4)),
            ("tup-open-3/2", (3, 2)),
            ("tup-7-4", (7, 4)),
            ("tup-7:4", (7, 4)),
            ("tup-3/2", (3, 2)),
        ] {
            assert_eq!(parse_tuplet_start(tok), Some(expected), "tok={tok}");
        }
        for invalid in [
            "tuplet-start",
            "tup-open",
            "tup-close",
            "tuplet-start-0-2",
            "tuplet-start-3:0",
            "tuplet-start-bad",
            "tuplet-start-1:2-3",
            "tuplet-start-65536-2",
            "tup-open-0:2",
            "tup-open-3:0",
            "tup-open-bad",
            "tup-0-2",
            "tup-3:0",
            "tup-3:2:1",
            "tup-2-65536",
            "tup-norm",
            "tup-span-open",
            "tup-+3-2",
        ] {
            assert_eq!(parse_tuplet_start(invalid), None, "invalid={invalid}");
        }

        let mut toks = test_vocab_tokens();
        toks.extend(["tup-3-2", "tup-open-3:2", "tuplet-start-3/2"]);
        let vocab = Arc::new(VocabIndex::from_tokens(&toks).unwrap());
        for compact in ["tup-3-2", "tup-open-3:2", "tuplet-start-3/2"] {
            let id = vocab.id_of(compact).unwrap();
            let f = vocab.flags[id];
            assert_ne!(f & TF_TUPLET_START, 0, "missing TF_TUPLET_START: {compact}");
            assert_eq!(f & (TF_TUP_OPEN | TF_TUPLET_KW), 0, "bad flags: {compact}");
            assert_eq!(vocab.tuplet_start_ratio[id], Some((3, 2)), "ratio: {compact}");
        }
        let open_id = vocab.id_of("tup-open").unwrap();
        assert_ne!(vocab.flags[open_id] & TF_TUP_OPEN, 0);
        assert_eq!(vocab.flags[open_id] & TF_TUPLET_START, 0);
        assert_eq!(vocab.tuplet_start_ratio[open_id], None);
        let kw_id = vocab.id_of("tuplet-start").unwrap();
        assert_ne!(vocab.flags[kw_id] & TF_TUPLET_KW, 0);
        assert_eq!(vocab.flags[kw_id] & TF_TUPLET_START, 0);
        assert_eq!(vocab.tuplet_start_ratio[kw_id], None);

        for (opener, closer) in [
            ("tup-3-2", "tup-close"),
            ("tup-open-3:2", "tup-close"),
            ("tuplet-start-3/2", "tuplet-stop"),
        ] {
            let mut fsa = BekernFsa::new(
                Arc::clone(&vocab),
                FsaOptions {
                    strict: false,
                    pure_cfg_rational: true,
                    ..Default::default()
                },
            );
            for t in [
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
                opener,
                "eighth",
                "C",
                "4",
                "eighth",
                "D",
                "4",
                "eighth",
                "E",
                "4",
                closer,
                "bar",
            ] {
                fsa.step_token(t).unwrap();
            }
            assert!(fsa.can_emit_sys());
        }
    }

    #[test]
    fn r6_rest_blocked_in_step_after_bar_rest_hidden() {
        let toks = test_vocab_tokens();
        let vocab = Arc::new(VocabIndex::from_tokens(&toks).unwrap());
        let mut fsa = BekernFsa::new(
            Arc::clone(&vocab),
            FsaOptions {
                strict: true,
                pure_cfg_rational: true,
                ..Default::default()
            },
        );
        for t in [
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "voice-1",
            "bar-rest-hidden",
        ] {
            fsa.step_token(t).unwrap();
        }
        let sel = DecodeSelectOptions::default();
        let allowed = fsa.allowed_ids(&sel);
        for bad in ["rest", "rest-hidden"] {
            let tid = vocab.id_of(bad).unwrap();
            assert!(!allowed.contains(&tid), "{bad} must be masked after bar-rest-hidden");
            assert!(
                fsa.step_token(bad).is_err(),
                "{bad} must be rejected by step() after bar-rest-hidden"
            );
        }
    }

    #[test]
    fn pure_cfg_rational_forbids_zero_tick_tuplet_close_without_capping_grace() {
        let mut toks = test_vocab_tokens();
        for extra in ["grace-slash", "unpitched"] {
            if !toks.contains(&extra) {
                toks.push(extra);
            }
        }
        let vocab = Arc::new(VocabIndex::from_tokens(&toks).unwrap());
        let sel = DecodeSelectOptions::default();
        let tup_close_id = vocab.id_of("tup-close").unwrap();
        let tuplet_stop_id = vocab.id_of("tuplet-stop").unwrap();
        let bar_id = vocab.id_of("bar").unwrap();
        let quarter_id = vocab.id_of("quarter").unwrap();
        let rest_id = vocab.id_of("rest").unwrap();
        let grace_id = vocab.id_of("grace").unwrap();

        let new_fsa = |strict: bool| {
            let mut fsa = BekernFsa::new(
                Arc::clone(&vocab),
                FsaOptions {
                    strict,
                    allow_percussion_tab: true,
                    pure_cfg_rational: true,
                    ..Default::default()
                },
            );
            for t in [
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
            ] {
                fsa.step_token(t).unwrap();
            }
            fsa
        };

        // 1. Bare `tup-open 3 : 2 tup-close` at 0 elapsed ticks is rejected.
        let mut fsa = new_fsa(false);
        for t in ["tup-open", "3", ":", "2"] {
            fsa.step_token(t).unwrap();
        }
        let allowed = fsa.allowed_ids(&sel);
        assert!(!allowed.contains(&tup_close_id));
        assert!(!allowed.contains(&tuplet_stop_id));
        assert!(allowed.contains(&quarter_id));
        assert!(allowed.contains(&rest_id));
        assert!(fsa.step_token("tup-close").is_err());

        // 2. Exact National Anthem loop pattern: `tup-open 3 : 2 grace-slash unpitched eighth E 4`
        //    must block `tup-close`, `tuplet-stop`, and `bar`, while allowing positive durations/rests.
        let mut fsa = new_fsa(false);
        for t in [
            "tup-open",
            "3",
            ":",
            "2",
            "grace-slash",
            "unpitched",
            "eighth",
            "E",
            "4",
        ] {
            fsa.step_token(t).unwrap();
        }
        let allowed = fsa.allowed_ids(&sel);
        assert!(!allowed.contains(&tup_close_id));
        assert!(!allowed.contains(&tuplet_stop_id));
        assert!(!allowed.contains(&bar_id));
        assert!(allowed.contains(&quarter_id));
        assert!(allowed.contains(&rest_id));
        assert!(fsa.step_token("tup-close").is_err());

        // 3. Multiple consecutive grace notes inside a tuplet remain unbounded (Chopin cadenza safe),
        //    and still cannot close until a positive-duration event elapses.
        let mut fsa = new_fsa(true);
        for t in ["tup-open", "3", ":", "2"] {
            fsa.step_token(t).unwrap();
        }
        for _ in 0..16 {
            assert!(fsa.allowed_ids(&sel).contains(&grace_id));
            for t in ["grace", "eighth", "C", "5"] {
                fsa.step_token(t).unwrap();
            }
            let al = fsa.allowed_ids(&sel);
            assert!(!al.contains(&tup_close_id));
            assert!(!al.contains(&tuplet_stop_id));
        }
        // Adding a positive-duration note enables `tup-close` immediately (even in PitchTail).
        for t in ["quarter", "C", "4"] {
            fsa.step_token(t).unwrap();
        }
        assert!(fsa.allowed_ids(&sel).contains(&tup_close_id));
        fsa.step_token("tup-close").unwrap();
        assert!(fsa.allowed_ids(&sel).contains(&bar_id));

        // 4. Positive-duration rest and chord-extension inside tuplet allow close cleanly.
        let mut fsa = new_fsa(true);
        for t in ["tup-open", "3", ":", "2", "rest", "quarter"] {
            fsa.step_token(t).unwrap();
        }
        assert!(fsa.allowed_ids(&sel).contains(&tup_close_id));
        fsa.step_token("tup-close").unwrap();

        let mut fsa = new_fsa(false);
        for t in [
            "tup-open", "3", ":", "2", "quarter", "C", "4", "chord", "quarter", "E", "4",
        ] {
            fsa.step_token(t).unwrap();
        }
        assert!(fsa.allowed_ids(&sel).contains(&tup_close_id));
        // Trailing grace note inside an already positive-duration tuplet stays valid.
        for t in ["grace", "eighth", "D", "4"] {
            fsa.step_token(t).unwrap();
        }
        assert!(fsa.allowed_ids(&sel).contains(&tup_close_id));
        fsa.step_token("tup-close").unwrap();

        // 5. Nested tuplet: outer has positive duration (`quarter C 4`), inner has only grace note ->
        //    inner close must stay blocked until a positive-duration event elapses inside inner.
        let mut fsa = new_fsa(false);
        for t in [
            "tup-open",
            "3",
            ":",
            "2",
            "quarter",
            "C",
            "4",
            "tup-open",
            "5",
            ":",
            "4",
            "grace-slash",
            "unpitched",
            "eighth",
            "E",
            "4",
        ] {
            fsa.step_token(t).unwrap();
        }
        assert!(!fsa.allowed_ids(&sel).contains(&tup_close_id));
        for t in ["eighth", "F", "4"] {
            fsa.step_token(t).unwrap();
        }
        assert!(fsa.allowed_ids(&sel).contains(&tup_close_id));
        fsa.step_token("tup-close").unwrap();
        assert!(fsa.allowed_ids(&sel).contains(&tup_close_id));
        fsa.step_token("tup-close").unwrap();
        fsa.step_token("bar").unwrap();

        // 6. Nachschlag grace note immediately before `bar` outside tuplets stays legal.
        let mut fsa = new_fsa(true);
        for t in ["whole", "C", "4", "grace-slash", "eighth", "B", "3"] {
            fsa.step_token(t).unwrap();
        }
        assert!(fsa.allowed_ids(&sel).contains(&bar_id));
        fsa.step_token("bar").unwrap();

        // 7. `bar-rest` inside tuplet? Even if `strict=false`, `vcurs_rat` advances to `4/1 > 0`
        //    so no deadlock occurs. And Pass-1 `<dir> </text_span>` repeats remain allowed.
        let mut fsa = new_fsa(false);
        for _ in 0..6 {
            fsa.step_token("<dir>").unwrap();
            fsa.step_token("</text_span>").unwrap();
        }
        // Check `syntax_only` still permits empty tuplet close for legacy compatibility.
        let mut fsa_syn = BekernFsa::new(
            Arc::clone(&vocab),
            FsaOptions {
                syntax_only: true,
                allow_percussion_tab: true,
                ..Default::default()
            },
        );
        for t in [
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "tup-open",
            "3",
            ":",
            "2",
            "grace",
            "eighth",
            "C",
            "5",
        ] {
            fsa_syn.step_token(t).unwrap();
        }
        assert!(fsa_syn.allowed_ids(&sel).contains(&tup_close_id));
        fsa_syn.step_token("tup-close").unwrap();
    }
}
