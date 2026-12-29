//! Unified decode guards, bar-KV rewind gates, `VocabMeta` bitflags, and
//! `BarAnchorMonitor` + generational `MonitorArena`.
//!
//! Cross-language parity port of `contracts/decode_guards_rewind.json`,
//! `tmp-train/mvd/bar_kv_rewind.py`, `tmp-train/mvd/decode_flags.py`,
//! `web/src/decode_guards.ts`, and `web/src/bar_kv_rewind.ts`.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Precomputed per-token bitflags (`VocabMeta`)
// ---------------------------------------------------------------------------

pub const FLAG_BAR_CLOSE: u32 = 1 << 0;
pub const FLAG_FINAL_BAR: u32 = 1 << 1;
pub const FLAG_STEP: u32 = 1 << 2;
pub const FLAG_DURATION: u32 = 1 << 3;
pub const FLAG_REST: u32 = 1 << 4;
pub const FLAG_BAR_REST: u32 = 1 << 5;
pub const FLAG_SYS: u32 = 1 << 6;
pub const FLAG_STAFF: u32 = 1 << 7;
pub const FLAG_SEP: u32 = 1 << 8;
pub const FLAG_VOICE: u32 = 1 << 9;
pub const FLAG_HARM_OPEN: u32 = 1 << 10;
pub const FLAG_TEMPO_OPEN: u32 = 1 << 11;
pub const FLAG_L3_OPEN: u32 = 1 << 12;
pub const FLAG_L3_CLOSE: u32 = 1 << 13;
pub const FLAG_LYRIC_OPEN: u32 = 1 << 14;
pub const FLAG_SLASH_COMPING: u32 = 1 << 15;
pub const FLAG_MREP: u32 = 1 << 16;
pub const FLAG_MULTIREST: u32 = 1 << 17;
pub const FLAG_CLEF: u32 = 1 << 18;
pub const FLAG_KEY: u32 = 1 << 19;
pub const FLAG_TIME: u32 = 1 << 20;
pub const FLAG_HEADER_STRUCT: u32 = 1 << 21;
pub const FLAG_UNPITCHED: u32 = 1 << 22;
pub const FLAG_NOTEHEAD_PREFIX: u32 = 1 << 23;
pub const FLAG_DOT: u32 = 1 << 24;
pub const FLAG_ACCIDENTAL: u32 = 1 << 25;
pub const FLAG_OCTAVE: u32 = 1 << 26;
pub const FLAG_DIGIT: u32 = 1 << 27;
pub const FLAG_CHORD: u32 = 1 << 28;
pub const FLAG_GRACE: u32 = 1 << 29;
pub const FLAG_SPECIAL_META: u32 = 1 << 30;
pub const FLAG_BAR_MID: u32 = 1 << 31;

/// Precomputed per-token bitflags and O(1) musical attribute lookup tables for a
/// decoded vocabulary.
#[derive(Debug, Clone)]
pub struct VocabMeta {
    tokens: Vec<String>,
    token_to_id: HashMap<String, u32>,
    flags: Vec<u32>,
    dur_beats: Vec<Option<f64>>,
    step_semitone: Vec<Option<i32>>,
    step_diatonic: Vec<Option<i32>>,
    acc_semitone: Vec<Option<i32>>,
    alter_semitone: Vec<Option<i32>>,
    time_beats: Vec<Option<f64>>,
    voice_num: Vec<Option<u32>>,
    octave_val: Vec<Option<i32>>,
    uint_val: Vec<Option<u32>>,
    all_dur_ids: Vec<u32>,
    min_dur_beats: f64,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub sys_id: Option<u32>,
    pub staff_id: Option<u32>,
    pub sep_id: Option<u32>,
    pub page_id: Option<u32>,
    pub bar_mid_id: Option<u32>,
    pub harm_open_id: Option<u32>,
    pub harm_close_id: Option<u32>,
    pub tempo_open_id: Option<u32>,
    pub tempo_close_id: Option<u32>,
    pub text_span_close_id: Option<u32>,
    pub rest_id: Option<u32>,
    pub rest_hidden_id: Option<u32>,
    pub bar_rest_id: Option<u32>,
    pub bar_rest_hidden_id: Option<u32>,
    pub unpitched_id: Option<u32>,
    pub pickup_id: Option<u32>,
    pub partial_bar_id: Option<u32>,
    pub multirest_id: Option<u32>,
    pub part_id: Option<u32>,
    pub staff_def_id: Option<u32>,
    pub part_name_id: Option<u32>,
    pub score_meta_close_id: Option<u32>,
}

impl VocabMeta {
    /// Build precomputed metadata from an ordered `id_to_token` vocabulary table.
    pub fn from_tokens<S: AsRef<str>>(vocab: &[S]) -> Self {
        let n = vocab.len();
        let mut tokens = Vec::with_capacity(n);
        let mut token_to_id = HashMap::with_capacity(n);
        let mut flags = Vec::with_capacity(n);
        let mut dur_beats = Vec::with_capacity(n);
        let mut step_semitone = Vec::with_capacity(n);
        let mut step_diatonic = Vec::with_capacity(n);
        let mut acc_semitone = Vec::with_capacity(n);
        let mut alter_semitone = Vec::with_capacity(n);
        let mut time_beats = Vec::with_capacity(n);
        let mut voice_num = Vec::with_capacity(n);
        let mut octave_val = Vec::with_capacity(n);
        let mut uint_val = Vec::with_capacity(n);
        let mut all_dur_ids = Vec::new();
        let mut min_dur_beats = f64::INFINITY;

        let mut bos_id = None;
        let mut eos_id = None;
        let mut pad_id = None;
        let mut sys_id = None;
        let mut staff_id = None;
        let mut sep_id = None;
        let mut page_id = None;
        let mut bar_mid_id = None;
        let mut harm_open_id = None;
        let mut harm_close_id = None;
        let mut tempo_open_id = None;
        let mut tempo_close_id = None;
        let mut text_span_close_id = None;
        let mut rest_id = None;
        let mut rest_hidden_id = None;
        let mut bar_rest_id = None;
        let mut bar_rest_hidden_id = None;
        let mut unpitched_id = None;
        let mut pickup_id = None;
        let mut partial_bar_id = None;
        let mut multirest_id = None;
        let mut part_id = None;
        let mut staff_def_id = None;
        let mut part_name_id = None;
        let mut score_meta_close_id = None;

        for (idx, raw) in vocab.iter().enumerate() {
            let tid = idx as u32;
            let tok = raw.as_ref().to_string();
            let f = classify_token_flags(&tok);
            let db = dur_base_beats_of(&tok);
            if let Some(b) = db {
                all_dur_ids.push(tid);
                if b < min_dur_beats {
                    min_dur_beats = b;
                }
            }
            match tok.as_str() {
                "<bos>" => bos_id = Some(tid),
                "<eos>" => eos_id = Some(tid),
                "<pad>" => pad_id = Some(tid),
                "<sys>" => sys_id = Some(tid),
                "<staff>" => staff_id = Some(tid),
                "<sep>" => sep_id = Some(tid),
                "<page>" => page_id = Some(tid),
                "<bar-mid>" => bar_mid_id = Some(tid),
                "<harm-open>" => harm_open_id = Some(tid),
                "<harm-close>" => harm_close_id = Some(tid),
                "<tempo-open>" => tempo_open_id = Some(tid),
                "<tempo-close>" => tempo_close_id = Some(tid),
                "</text_span>" => text_span_close_id = Some(tid),
                "rest" => rest_id = Some(tid),
                "rest-hidden" => rest_hidden_id = Some(tid),
                "bar-rest" => bar_rest_id = Some(tid),
                "bar-rest-hidden" => bar_rest_hidden_id = Some(tid),
                "unpitched" => unpitched_id = Some(tid),
                "<pickup>" => pickup_id = Some(tid),
                "<partial_bar>" => partial_bar_id = Some(tid),
                "<multirest>" => multirest_id = Some(tid),
                "<part>" => part_id = Some(tid),
                "<staff-def>" => staff_def_id = Some(tid),
                "<part_name>" => part_name_id = Some(tid),
                "</score_meta>" => score_meta_close_id = Some(tid),
                _ => {}
            }

            flags.push(f);
            dur_beats.push(db);
            step_semitone.push(step_to_semitone(&tok));
            step_diatonic.push(step_to_diatonic(&tok));
            acc_semitone.push(acc_to_semitone(&tok));
            alter_semitone.push(alter_to_semitone(&tok));
            time_beats.push(beats_of_time_tok(&tok));
            voice_num.push(parse_voice_num(&tok));
            octave_val.push(parse_octave_val(&tok));
            uint_val.push(parse_ascii_uint(&tok));
            token_to_id.insert(tok.clone(), tid);
            tokens.push(tok);
        }

        if !min_dur_beats.is_finite() {
            min_dur_beats = REMAINING_BEAT_MIN_DUR_FALLBACK;
        }

        Self {
            tokens,
            token_to_id,
            flags,
            dur_beats,
            step_semitone,
            step_diatonic,
            acc_semitone,
            alter_semitone,
            time_beats,
            voice_num,
            octave_val,
            uint_val,
            all_dur_ids,
            min_dur_beats,
            bos_id,
            eos_id,
            pad_id,
            sys_id,
            staff_id,
            sep_id,
            page_id,
            bar_mid_id,
            harm_open_id,
            harm_close_id,
            tempo_open_id,
            tempo_close_id,
            text_span_close_id,
            rest_id,
            rest_hidden_id,
            bar_rest_id,
            bar_rest_hidden_id,
            unpitched_id,
            pickup_id,
            partial_bar_id,
            multirest_id,
            part_id,
            staff_def_id,
            part_name_id,
            score_meta_close_id,
        }
    }

    /// Parse a JSON array of vocabulary token strings into `VocabMeta`.
    #[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]
    pub fn from_vocab_json(json: &str) -> Result<Self, serde_json::Error> {
        let toks: Vec<String> = serde_json::from_str(json)?;
        Ok(Self::from_tokens(&toks))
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
    pub fn id_of(&self, tok: &str) -> Option<u32> {
        self.token_to_id.get(tok).copied()
    }

    #[inline]
    pub fn token_str(&self, id: u32) -> &str {
        self.tokens
            .get(id as usize)
            .map(String::as_str)
            .unwrap_or("")
    }

    #[inline]
    pub fn flags_of(&self, id: u32) -> u32 {
        self.flags.get(id as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn has_flag(&self, id: u32, mask: u32) -> bool {
        (self.flags_of(id) & mask) != 0
    }

    #[inline]
    pub fn is_bar_close(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_BAR_CLOSE)
    }

    #[inline]
    pub fn is_final_bar(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_FINAL_BAR)
    }

    #[inline]
    pub fn is_step(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_STEP)
    }

    #[inline]
    pub fn is_duration(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_DURATION)
    }

    #[inline]
    pub fn is_rest(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_REST)
    }

    #[inline]
    pub fn is_bar_rest(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_BAR_REST)
    }

    #[inline]
    pub fn is_any_rest(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_REST | FLAG_BAR_REST)
    }

    #[inline]
    pub fn is_sys(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_SYS)
    }

    #[inline]
    pub fn is_staff(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_STAFF)
    }

    #[inline]
    pub fn is_sep(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_SEP)
    }

    #[inline]
    pub fn is_voice(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_VOICE)
    }

    #[inline]
    pub fn is_harm_open(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_HARM_OPEN)
    }

    #[inline]
    pub fn is_tempo_open(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_TEMPO_OPEN)
    }

    #[inline]
    pub fn is_l3_open(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_L3_OPEN)
    }

    #[inline]
    pub fn is_l3_close(&self, id: u32) -> bool {
        self.has_flag(id, FLAG_L3_CLOSE)
    }

    #[inline]
    pub fn dur_beats(&self, id: u32) -> Option<f64> {
        self.dur_beats.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn step_semitone(&self, id: u32) -> Option<i32> {
        self.step_semitone.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn step_diatonic(&self, id: u32) -> Option<i32> {
        self.step_diatonic.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn acc_semitone(&self, id: u32) -> Option<i32> {
        self.acc_semitone.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn alter_semitone(&self, id: u32) -> Option<i32> {
        self.alter_semitone.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn time_beats(&self, id: u32) -> Option<f64> {
        self.time_beats.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn voice_num(&self, id: u32) -> Option<u32> {
        self.voice_num.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn octave_val(&self, id: u32) -> Option<i32> {
        self.octave_val.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn uint_val(&self, id: u32) -> Option<u32> {
        self.uint_val.get(id as usize).copied().flatten()
    }
}

fn is_text_span_open_str(tok: &str) -> bool {
    matches!(
        tok,
        "<dir>"
            | "<fb>"
            | "<harm>"
            | "<numeral>"
            | "<part_name>"
            | "<reh>"
            | "<sys_lyr>"
            | "<tempo>"
            | "<txt>"
            | "<lyr>"
    ) || (tok.starts_with("<sys_lyr:") && tok.ends_with('>'))
}

fn is_lyric_open_str(tok: &str) -> bool {
    matches!(tok, "<lyr>" | "<sys_lyr>") || (tok.starts_with("<sys_lyr:") && tok.ends_with('>'))
}

/// Pure token-string closing-barline predicate matching
/// `contracts/decode_guards_rewind.json` (`is_barline_token`).
pub fn is_barline_token(tok: Option<&str>, prev_tok: Option<&str>) -> bool {
    let Some(t) = tok else {
        return false;
    };
    if t.is_empty() || t == "<bar-mid>" || prev_tok == Some("<bar-mid>") {
        return false;
    }
    if matches!(t, "bar-rest" | "bar-rest-hidden" | "bar-repeat-left") {
        return false;
    }
    t == "bar" || t == "=" || t.starts_with("bar-")
}

/// Classify all precomputed bitflags for a vocabulary token string.
pub fn classify_token_flags(tok: &str) -> u32 {
    let mut f = 0u32;
    if is_barline_token(Some(tok), None) {
        f |= FLAG_BAR_CLOSE;
    }
    if matches!(tok, "bar-light-heavy" | "bar-heavy-heavy") {
        f |= FLAG_FINAL_BAR;
    }
    if step_to_semitone(tok).is_some() {
        f |= FLAG_STEP;
    }
    if dur_base_beats_of(tok).is_some() {
        f |= FLAG_DURATION;
    }
    if matches!(tok, "rest" | "rest-hidden") {
        f |= FLAG_REST;
    }
    if matches!(tok, "bar-rest" | "bar-rest-hidden") {
        f |= FLAG_BAR_REST;
    }
    if tok == "<sys>" {
        f |= FLAG_SYS | FLAG_SEP;
    }
    if tok == "<staff>" {
        f |= FLAG_STAFF | FLAG_SEP;
    }
    if matches!(tok, "<sep>" | "<page>" | "<part>" | "<staff-def>") {
        f |= FLAG_SEP;
    }
    if tok == "<bar-mid>" {
        f |= FLAG_BAR_MID | FLAG_SEP;
    }
    if parse_voice_num(tok).is_some() {
        f |= FLAG_VOICE;
    }
    if tok == "<harm-open>" {
        f |= FLAG_HARM_OPEN;
    }
    if tok == "<tempo-open>" {
        f |= FLAG_TEMPO_OPEN;
    }
    if is_text_span_open_str(tok) {
        f |= FLAG_L3_OPEN;
    }
    if matches!(tok, "</text_span>" | "</txt>") {
        f |= FLAG_L3_CLOSE;
    }
    if is_lyric_open_str(tok) {
        f |= FLAG_LYRIC_OPEN;
    }
    if matches!(tok, "<slash-start>" | "<slash-rhythm-start>" | "nh-slash") {
        f |= FLAG_SLASH_COMPING;
    }
    if (tok.starts_with("mrep-") && tok != "mrep-stop")
        || matches!(
            tok,
            "bar-repeat-both" | "bar-repeat-left" | "bar-repeat-right" | "mrep-stop"
        )
    {
        f |= FLAG_MREP;
    }
    if matches!(tok, "<multirest>" | "multi-rest") || tok.starts_with("multirest-") {
        f |= FLAG_MULTIREST;
    }
    if tok.starts_with("clef-") {
        f |= FLAG_CLEF;
    }
    if tok.starts_with("key") {
        f |= FLAG_KEY;
    }
    if tok.starts_with("time-") {
        f |= FLAG_TIME;
    }
    if tok.starts_with("<schema:")
        || tok.starts_with("lines-")
        || tok.starts_with("tuning-")
        || matches!(
            tok,
            "<part>"
                | "<staff-def>"
                | "<group>"
                | "<group-stop>"
                | "</group>"
                | "<transpose>"
                | "<caut>"
                | "<staff-ossia>"
                | "<staff-hidden>"
                | "<staff-split>"
                | "<staff-merge>"
                | "brace"
                | "bracket"
                | "barline"
                | "square"
                | "line"
                | "none"
                | "group-none"
                | "capo"
                | "str-7"
                | "str-8"
        )
    {
        f |= FLAG_HEADER_STRUCT;
    }
    if tok == "unpitched" {
        f |= FLAG_UNPITCHED;
    }
    if tok.starts_with("nh-") {
        f |= FLAG_NOTEHEAD_PREFIX;
    }
    if matches!(tok, "dot" | "dot2" | "dot3" | ".") {
        f |= FLAG_DOT;
    }
    if acc_to_semitone(tok).is_some() || alter_to_semitone(tok).is_some() {
        f |= FLAG_ACCIDENTAL;
    }
    if parse_octave_val(tok).is_some() {
        f |= FLAG_OCTAVE;
    }
    if parse_ascii_uint(tok).is_some() {
        f |= FLAG_DIGIT;
    }
    if matches!(tok, "chord" | "<chord>") {
        f |= FLAG_CHORD;
    }
    if matches!(
        tok,
        "grace" | "grace-slash" | "grace-after" | "grace-after-slash"
    ) {
        f |= FLAG_GRACE;
    }
    if matches!(tok, "<bos>" | "<eos>" | "<pad>" | "<unk>" | "<page>") {
        f |= FLAG_SPECIAL_META;
    }
    f
}

// ---------------------------------------------------------------------------
// Canonical Musical Lookup Tables (`contracts/decode_guards_rewind.json`)
// ---------------------------------------------------------------------------

pub const REMAINING_BEAT_MIN_DUR_FALLBACK: f64 = 0.03125;
pub const REMAINING_BEAT_EPS: f64 = 1e-4;
pub const METER_ERR_EPS: f64 = 1e-3;
pub const BEAT_DIFF_TOLERANCE: f64 = 0.05;
pub const TEXT_MODE_GATE_CONF_THRESH: f64 = 0.75;
pub const DEFAULT_MAX_CONSEC_REST_BARS: usize = 8;

/// Base beat value for duration tokens (`quarter` = 1.0).
pub fn dur_base_beats_of(tok: &str) -> Option<f64> {
    match tok {
        "maxima" => Some(32.0),
        "longa" => Some(16.0),
        "breve" => Some(8.0),
        "whole" => Some(4.0),
        "half" => Some(2.0),
        "quarter" => Some(1.0),
        "eighth" => Some(0.5),
        "16th" => Some(0.25),
        "32nd" => Some(0.125),
        "64th" => Some(0.0625),
        "128th" => Some(0.03125),
        "256th" => Some(0.015625),
        _ => None,
    }
}

/// Chromatic semitone offset within octave for pitch steps `C..B`.
pub fn step_to_semitone(tok: &str) -> Option<i32> {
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

/// Diatonic step index `0..=6` for `C..B`.
pub fn step_to_diatonic(tok: &str) -> Option<i32> {
    match tok {
        "C" => Some(0),
        "D" => Some(1),
        "E" => Some(2),
        "F" => Some(3),
        "G" => Some(4),
        "A" => Some(5),
        "B" => Some(6),
        _ => None,
    }
}

pub fn acc_to_semitone(tok: &str) -> Option<i32> {
    match tok {
        "#" => Some(1),
        "##" => Some(2),
        "b" => Some(-1),
        "bb" => Some(-2),
        "n" => Some(0),
        _ => None,
    }
}

pub fn alter_to_semitone(tok: &str) -> Option<i32> {
    match tok {
        "a-2" | "a-2-up" | "a-2-dn" => Some(-2),
        "a-1" | "3qb" | "a-1-up" | "a-1-dn" => Some(-1),
        "a1" | "3q#" | "a1-up" | "a1-dn" => Some(1),
        "a2" | "a2-up" | "a2-dn" => Some(2),
        "a0" | "a0#" | "a0b" | "q#" | "qb" | "a0-up" | "a0-dn" | "acc-caut" | "acc-paren"
        | "acc-bracket" | "acc-ficta" | "acc-edit" => Some(0),
        _ => None,
    }
}

fn parse_voice_num(tok: &str) -> Option<u32> {
    let rest = tok.strip_prefix("voice-")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u32>().ok()
}

fn parse_octave_val(tok: &str) -> Option<i32> {
    if tok == "-1" {
        return Some(-1);
    }
    if tok.len() == 1 && tok.as_bytes()[0].is_ascii_digit() {
        return Some((tok.as_bytes()[0] - b'0') as i32);
    }
    None
}

fn parse_ascii_uint(tok: &str) -> Option<u32> {
    if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    tok.parse::<u32>().ok()
}

fn beats_of_time_tok(tok: &str) -> Option<f64> {
    if matches!(tok, "time-common" | "time-cut" | "time-C" | "time-C-slash") {
        return Some(4.0);
    }
    let rest = tok.strip_prefix("time-")?;
    let (num_s, den_s) = rest.split_once('-')?;
    if den_s.contains('-') {
        return None;
    }
    let b = num_s.parse::<f64>().ok()?;
    let t = den_s.parse::<f64>().ok()?;
    if !b.is_finite() || !t.is_finite() || b <= 0.0 || t <= 0.0 {
        return None;
    }
    Some((b * 4.0) / t)
}

fn parse_uint_token_group(toks: &[&str]) -> Option<u32> {
    if toks.is_empty() {
        return None;
    }
    let mut val = 0u32;
    let mut have = false;
    for &t in toks {
        let iv = parse_ascii_uint(t)?;
        if t.len() == 1 && have {
            val = val.saturating_mul(10).saturating_add(iv);
        } else if !have {
            val = iv;
            have = true;
        } else {
            return None;
        }
    }
    if have && val > 0 {
        Some(val)
    } else {
        None
    }
}

fn parse_time_expr_beats(expr_toks: &[&str]) -> Option<f64> {
    if expr_toks.is_empty() || !expr_toks.contains(&"time-slash") {
        return None;
    }
    let mut groups: Vec<&[&str]> = Vec::new();
    let mut start = 0usize;
    for (i, &t) in expr_toks.iter().enumerate() {
        if t == "time-plus" {
            if i == start {
                return None;
            }
            groups.push(&expr_toks[start..i]);
            start = i + 1;
        }
    }
    if start >= expr_toks.len() {
        return None;
    }
    groups.push(&expr_toks[start..]);

    let mut total = 0.0f64;
    let mut cur_den: Option<u32> = None;
    for grp in groups.iter().rev() {
        let mut slash_count = 0usize;
        let mut slash_idx = 0usize;
        for (k, &t) in grp.iter().enumerate() {
            if t == "time-slash" {
                slash_count += 1;
                slash_idx = k;
            }
        }
        if slash_count > 1 {
            return None;
        }
        if slash_count == 1 {
            let num_val = parse_uint_token_group(&grp[..slash_idx])?;
            let den_val = parse_uint_token_group(&grp[slash_idx + 1..])?;
            cur_den = Some(den_val);
            total += (num_val as f64 * 4.0) / (den_val as f64);
        } else {
            let den_val = cur_den?;
            let num_val = parse_uint_token_group(grp)?;
            total += (num_val as f64 * 4.0) / (den_val as f64);
        }
    }
    if total > 0.0 {
        Some(total)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Pure Guard Functions (1:1 Contract Parity)
// ---------------------------------------------------------------------------

/// Compute dynamic per-bar token budget (`max(base_floor, max(1, num_staves) * per_staff_extra)`).
///
/// Defaults match `contracts/decode_guards_rewind.json` (`base_floor = 64`,
/// `per_staff_extra = 28`).
#[inline]
pub fn compute_dynamic_max_bar_toks(
    num_staves: usize,
    base_cap: Option<usize>,
    per_staff_extra: Option<usize>,
) -> usize {
    let staves = num_staves.max(1);
    let floor = base_cap.filter(|&b| b > 0).unwrap_or(64);
    let extra = per_staff_extra.unwrap_or(28);
    floor.max(staves.saturating_mul(extra))
}

/// Variant of [`compute_dynamic_max_bar_toks`] honoring an explicit positive
/// override (matches `web/src/v2_kv_cache.ts:computeDynamicMaxBarToks`).
#[inline]
pub fn compute_dynamic_max_bar_toks_with_override(
    num_staves: usize,
    explicit_max_bar_toks: Option<usize>,
) -> usize {
    if let Some(explicit) = explicit_max_bar_toks {
        if explicit > 0 {
            return explicit;
        }
    }
    compute_dynamic_max_bar_toks(num_staves, None, None)
}

/// Effective per-bar token budget scaling with staff count and dense system mode.
///
/// When `in_dense_system` is `true`, uses the Python `effective_max_bar_toks`
/// formula (`max(8, base_max_bar_toks, 48 * max(1, num_staves))`). When `false`,
/// uses `max(8, base_max_bar_toks, 28 * max(1, num_staves))`.
#[inline]
pub fn effective_max_bar_toks(
    num_staves: usize,
    in_dense_system: bool,
    base_max_bar_toks: usize,
) -> usize {
    let staves = num_staves.max(1);
    let mult = if in_dense_system { 48 } else { 28 };
    8usize
        .max(base_max_bar_toks)
        .max(staves.saturating_mul(mult))
}

/// Decide whether the decoder should enter Layer-3 text mode based on `text_gate_prob`.
#[inline]
pub fn should_enter_text_mode(text_gate_prob: Option<f64>, thresh: f64) -> bool {
    match text_gate_prob {
        Some(p) if p.is_finite() => p >= thresh,
        _ => false,
    }
}

/// Parameters for [`should_suppress_early_eos`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct EarlyEosParams<'a> {
    pub emitted_systems: usize,
    pub expected_sys_count: Option<f64>,
    pub is_negative_control: bool,
    pub eos_min_sys_gap: i32,
    pub n_tokens: Option<usize>,
    pub safety_max_tokens: Option<usize>,
    pub ended_with_final_bar: bool,
    pub tokens: Option<&'a [&'a str]>,
    pub expected_from_sys_count_pred: bool,
    pub eos_min_tokens_per_sys: usize,
}

impl<'a> EarlyEosParams<'a> {
    pub fn new(emitted_systems: usize, expected_sys_count: Option<f64>) -> Self {
        Self {
            emitted_systems,
            expected_sys_count,
            is_negative_control: false,
            eos_min_sys_gap: 2,
            n_tokens: None,
            safety_max_tokens: None,
            ended_with_final_bar: false,
            tokens: None,
            expected_from_sys_count_pred: true,
            eos_min_tokens_per_sys: 180,
        }
    }
}

fn has_current_system_ended_with_final_bar(tokens: &[&str]) -> bool {
    if tokens.is_empty() {
        return false;
    }
    let start = tokens
        .iter()
        .rposition(|&t| t == "<sys>")
        .map_or(0, |idx| idx + 1);
    let mut prev_tok: Option<&str> = None;
    let mut last_tok: Option<&str> = None;
    let mut in_span = false;
    for &t in &tokens[start..] {
        if is_text_span_open_str(t) {
            in_span = true;
            continue;
        }
        if in_span {
            if matches!(t, "</text_span>" | "</txt>") {
                in_span = false;
            }
            continue;
        }
        prev_tok = last_tok;
        last_tok = Some(t);
    }
    matches!(last_tok, Some("bar-light-heavy" | "bar-heavy-heavy")) && prev_tok != Some("<bar-mid>")
}

/// Decide whether to suppress `<eos>` to prevent premature multi-system truncation.
///
/// Unifies BOTH `bar-light-heavy` AND `bar-heavy-heavy` final-bar termination
/// checks alongside the `sys_count_pred` gap gate and negative-control guard.
pub fn should_suppress_early_eos(params: &EarlyEosParams<'_>) -> bool {
    if params.is_negative_control {
        return false;
    }
    if let Some(n_toks) = params.n_tokens {
        if n_toks == 0 {
            return false;
        }
    }
    if params.emitted_systems == 0 {
        return false;
    }
    let Some(exp_sys) = params.expected_sys_count else {
        return false;
    };
    if !exp_sys.is_finite() || exp_sys < 0.5 {
        return false;
    }
    let target_sys = exp_sys.round() as i64;
    if target_sys < 2 {
        return false;
    }
    let emitted = params.emitted_systems as i64;
    if emitted >= target_sys {
        return false;
    }
    let ended_final = params.ended_with_final_bar
        || params
            .tokens
            .is_some_and(has_current_system_ended_with_final_bar);
    if params.emitted_systems >= 1 && ended_final {
        // Do NOT waive early-EOS suppression when expected_sys_count is known (>= 2)
        // and emitted_systems < target_sys by >= 1 system (als03-fiddle-strathspey).
        if !(target_sys >= 2 && emitted < target_sys) {
            return false;
        }
    }
    let sys_gap = target_sys - emitted;
    let eff_min_gap = if target_sys >= 2 && params.eos_min_sys_gap > 0 {
        params.eos_min_sys_gap.min(1) as i64
    } else {
        params.eos_min_sys_gap as i64
    };
    if sys_gap < eff_min_gap || sys_gap <= 0 {
        return false;
    }
    if let (Some(n_toks), Some(cap)) = (params.n_tokens, params.safety_max_tokens) {
        if n_toks >= cap {
            return false;
        }
    }
    if params.expected_from_sys_count_pred || params.eos_min_tokens_per_sys == 0 {
        return true;
    }
    let floor = (target_sys.max(1) as usize).saturating_mul(params.eos_min_tokens_per_sys);
    params.n_tokens.is_none_or(|n| n < floor)
}

/// Active `MusicState` mode for beat-overflow duration masking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MsMode {
    Bound,
    Chord,
    Grace,
    Rest,
    Unpitched,
}

impl MsMode {
    pub fn from_str_name(s: &str) -> Self {
        match s {
            "chord" => Self::Chord,
            "grace" => Self::Grace,
            "rest" => Self::Rest,
            "unpitched" => Self::Unpitched,
            _ => Self::Bound,
        }
    }

    pub fn is_exempt(self) -> bool {
        !matches!(self, Self::Bound)
    }
}

/// Return token IDs (duration/rest/unpitched) that would overflow `remaining_beats`.
///
/// Exempt modes (`Chord`, `Grace`, `Rest`, `Unpitched`) return an empty `Vec`
/// so `allowed \ forbidden` never deadlocks on the following duration token.
pub fn remaining_beat_forbidden_ids(
    remaining_beats: Option<f64>,
    vocab_meta: &VocabMeta,
    ms_mode: MsMode,
) -> Vec<u32> {
    if ms_mode.is_exempt() {
        return Vec::new();
    }
    let Some(rem) = remaining_beats else {
        return Vec::new();
    };
    if !rem.is_finite() {
        return Vec::new();
    }
    let mut forb = Vec::new();
    if rem < vocab_meta.min_dur_beats - REMAINING_BEAT_EPS {
        forb.extend_from_slice(&vocab_meta.all_dur_ids);
        if let Some(id) = vocab_meta.rest_id {
            forb.push(id);
        }
        if let Some(id) = vocab_meta.rest_hidden_id {
            forb.push(id);
        }
        if let Some(id) = vocab_meta.unpitched_id {
            forb.push(id);
        }
        return forb;
    }
    for &did in &vocab_meta.all_dur_ids {
        if let Some(beats) = vocab_meta.dur_beats(did) {
            if beats > rem + REMAINING_BEAT_EPS {
                forb.push(did);
            }
        }
    }
    forb
}

// ---------------------------------------------------------------------------
// Repetition Loop & Rhythm-Skeleton Bar Loop Detection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepetitionLoopResult {
    pub detected: bool,
    pub period: usize,
    pub cut_at: usize,
    pub bar_count: usize,
}

impl RepetitionLoopResult {
    #[inline]
    pub const fn clean() -> Self {
        Self {
            detected: false,
            period: 0,
            cut_at: 0,
            bar_count: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RepetitionLoopOptions {
    pub known_staff_def_count: Option<usize>,
    pub expected_sys_count: Option<f64>,
    pub emitted_systems: Option<usize>,
    pub allow_rest_loop_sys_break: bool,
    pub max_window: usize,
    pub period1_min_run: usize,
}

impl Default for RepetitionLoopOptions {
    fn default() -> Self {
        Self {
            known_staff_def_count: None,
            expected_sys_count: None,
            emitted_systems: None,
            allow_rest_loop_sys_break: true,
            max_window: 32,
            period1_min_run: 24,
        }
    }
}

/// Pure token-ID trailing repetition-loop detector (`p = 1..=window`).
pub fn detect_repetition_loop(
    tokens: &[u32],
    window: Option<usize>,
    repeats: Option<usize>,
) -> RepetitionLoopResult {
    let n = tokens.len();
    let period1_min_run = repeats.unwrap_or(24).max(2);
    if n >= period1_min_run {
        let last = tokens[n - 1];
        let mut run = 1usize;
        while run < period1_min_run && tokens[n - 1 - run] == last {
            run += 1;
        }
        if run >= period1_min_run {
            return RepetitionLoopResult {
                detected: true,
                period: 1,
                cut_at: n - run,
                bar_count: 0,
            };
        }
    }
    let max_p = window.unwrap_or(32).min(n / 6);
    for p in 2..=max_p {
        let min_reps = if let Some(r) = repeats {
            r.max(2)
        } else if p <= 5 {
            16usize.max(64usize.div_ceil(p))
        } else {
            6usize.max(48usize.div_ceil(p))
        };
        if n < p * (min_reps + 1) {
            continue;
        }
        let span = p * min_reps;
        let mut matched = true;
        for k in 0..span {
            if tokens[n - 1 - k] != tokens[n - 1 - k - p] {
                matched = false;
                break;
            }
        }
        if matched {
            return RepetitionLoopResult {
                detected: true,
                period: p,
                cut_at: n - span,
                bar_count: 0,
            };
        }
    }
    RepetitionLoopResult::clean()
}

fn is_token_barline_at(tokens: &[u32], idx: usize, meta: &VocabMeta) -> bool {
    let id = tokens[idx];
    if !meta.is_bar_close(id) {
        return false;
    }
    if idx > 0 && meta.bar_mid_id == Some(tokens[idx - 1]) {
        return false;
    }
    true
}

fn is_pure_rest_cycle(tokens: &[u32], n: usize, p: usize, meta: &VocabMeta) -> bool {
    if p < 2 {
        return false;
    }
    let mut has_rest = false;
    let mut has_barline = false;
    for k in 0..p {
        let idx = n - 1 - k;
        let id = tokens[idx];
        if meta.is_any_rest(id) {
            has_rest = true;
        } else if is_token_barline_at(tokens, idx, meta) {
            has_barline = true;
        } else if !meta.is_voice(id) {
            return false;
        }
    }
    has_rest && has_barline
}

fn is_staff_bar_rest_cycle(tokens: &[u32], n: usize, p: usize, meta: &VocabMeta) -> bool {
    if !(2..=4).contains(&p) || n < p {
        return false;
    }
    let mut has_staff = false;
    let mut has_rest = false;
    for k in 0..p {
        let id = tokens[n - 1 - k];
        if meta.is_staff(id) {
            has_staff = true;
        } else if meta.is_bar_rest(id) {
            has_rest = true;
        } else if !meta.is_voice(id) {
            return false;
        }
    }
    has_staff && has_rest
}

fn count_trailing_staff_bar_rest_pairs(tokens: &[u32], n: usize, meta: &VocabMeta) -> usize {
    if n < 2 {
        return 0;
    }
    for p in [2usize, 3, 4] {
        if n < p || !is_staff_bar_rest_cycle(tokens, n, p, meta) {
            continue;
        }
        let mut blocks = 0usize;
        let mut idx = n - 1;
        while idx + 1 >= p {
            let mut ok = true;
            for k in 0..p {
                if tokens[idx - k] != tokens[n - 1 - k] {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            blocks += 1;
            if idx < p {
                break;
            }
            idx -= p;
        }
        return blocks;
    }
    0
}

fn is_multi_part_header_cycle(tokens: &[u32], n: usize, p: usize, meta: &VocabMeta) -> bool {
    if p < 3 {
        return false;
    }
    let mut has_staff_def = false;
    let mut has_clef_key_time = false;
    for k in 0..p {
        let idx = n - 1 - k;
        let id = tokens[idx];
        if meta.staff_def_id == Some(id) {
            has_staff_def = true;
        } else if meta.has_flag(id, FLAG_CLEF | FLAG_KEY | FLAG_TIME)
            || meta.token_str(id).starts_with("mensur-")
        {
            has_clef_key_time = true;
        } else if is_token_barline_at(tokens, idx, meta)
            || meta.has_flag(id, FLAG_STEP | FLAG_UNPITCHED | FLAG_REST | FLAG_BAR_REST)
        {
            return false;
        }
    }
    has_staff_def && has_clef_key_time
}

fn is_slash_comping_bar_cycle(tokens: &[u32], n: usize, p: usize, meta: &VocabMeta) -> bool {
    if p < 4 {
        return false;
    }
    let mut has_slash = false;
    let mut has_barline = false;
    for k in 0..p {
        let idx = n - 1 - k;
        let id = tokens[idx];
        if meta.has_flag(id, FLAG_SLASH_COMPING) {
            has_slash = true;
        } else if is_token_barline_at(tokens, idx, meta) {
            has_barline = true;
        }
    }
    has_slash && has_barline
}

/// Full vocabulary-aware repetition-loop detector matching
/// `web/src/v2_decode_helpers.ts:detectRepetitionLoop` and `contracts/decode_guards_rewind.json`.
pub fn detect_repetition_loop_with_meta(
    tokens: &[u32],
    meta: &VocabMeta,
    opts: &RepetitionLoopOptions,
) -> RepetitionLoopResult {
    let n = tokens.len();
    let p1_min = opts.period1_min_run.max(2);
    if n >= p1_min {
        let last = tokens[n - 1];
        let mut run = 1usize;
        while run < p1_min && tokens[n - 1 - run] == last {
            run += 1;
        }
        if run >= p1_min {
            return RepetitionLoopResult {
                detected: true,
                period: 1,
                cut_at: n - run,
                bar_count: 0,
            };
        }
    }

    let staff_def_count = match opts.known_staff_def_count {
        Some(cnt) => cnt,
        None => tokens
            .iter()
            .filter(|&&id| meta.staff_def_id == Some(id))
            .count(),
    };
    let is_multi_staff = staff_def_count >= 6;
    let max_allowed_rest_staves = (staff_def_count + 4).max(60);
    let trailing_staff_rest_pairs = count_trailing_staff_bar_rest_pairs(tokens, n, meta);

    let max_p = opts.max_window.min(n / 6);
    for p in 2..=max_p {
        let mut has_staff_sep_tok = false;
        let mut has_structural_tok = false;
        for k in 0..p {
            let id = tokens[n - 1 - k];
            if meta.is_staff(id) {
                has_staff_sep_tok = true;
                has_structural_tok = true;
            } else if meta.is_bar_rest(id) || (p >= 6 && meta.staff_def_id == Some(id)) {
                has_structural_tok = true;
            }
        }
        let is_staff_rest_cycle = is_staff_bar_rest_cycle(tokens, n, p, meta);
        if is_staff_rest_cycle && trailing_staff_rest_pairs <= max_allowed_rest_staves {
            continue;
        }
        let is_valid_header_cycle = is_multi_part_header_cycle(tokens, n, p, meta);
        let is_slash_bar_cycle = is_slash_comping_bar_cycle(tokens, n, p, meta);
        let mut min_reps = if p <= 5 {
            16usize.max(64usize.div_ceil(p))
        } else {
            6usize.max(48usize.div_ceil(p))
        };
        if is_staff_rest_cycle || is_valid_header_cycle {
            min_reps = min_reps.max(max_allowed_rest_staves);
        } else if is_slash_bar_cycle {
            min_reps = min_reps.max(32);
        } else if is_multi_staff && has_structural_tok && p >= 6 {
            min_reps = min_reps.max(staff_def_count + 8);
        }
        if n < p * (min_reps + 1) {
            continue;
        }
        let span = p * min_reps;
        let mut matched = true;
        for k in 0..span {
            if tokens[n - 1 - k] != tokens[n - 1 - k - p] {
                matched = false;
                break;
            }
        }
        if matched {
            if p == 2 {
                let id0 = tokens[n - 1];
                let id1 = tokens[n - 2];
                if ((meta.is_bar_close(id0) && meta.is_bar_rest(id1))
                    || (meta.is_bar_close(id1) && meta.is_bar_rest(id0)))
                    && n < 130
                {
                    continue;
                }
            }
            if opts.allow_rest_loop_sys_break
                && opts
                    .expected_sys_count
                    .is_some_and(|e| e.is_finite() && e >= 0.5)
                && meta.sys_id.is_some()
                && is_pure_rest_cycle(tokens, n, p, meta)
            {
                let eff_emitted = opts
                    .emitted_systems
                    .unwrap_or_else(|| 1 + tokens.iter().filter(|&&id| meta.is_sys(id)).count());
                if eff_emitted < opts.expected_sys_count.unwrap_or(0.0).round() as usize {
                    continue;
                }
            }
            if n < 384 && has_staff_sep_tok && !is_staff_rest_cycle {
                continue;
            }
            return RepetitionLoopResult {
                detected: true,
                period: p,
                cut_at: n - span,
                bar_count: 0,
            };
        }
    }

    if n >= 30 {
        let mut near_barline = false;
        let check_tail = n.min(6);
        for k in 0..check_tail {
            if is_token_barline_at(tokens, n - 1 - k, meta) {
                near_barline = true;
                break;
            }
        }
        if near_barline {
            let mut tail_start = n.saturating_sub(1024);
            for i in (tail_start..n).rev() {
                let id = tokens[i];
                if meta.is_sys(id)
                    || meta.page_id == Some(id)
                    || meta.score_meta_close_id == Some(id)
                    || meta.bos_id == Some(id)
                {
                    tail_start = i;
                    break;
                }
            }
            let skel = detect_rhythm_skeleton_bar_loop(&tokens[tail_start..], meta, 10);
            if skel.detected {
                return RepetitionLoopResult {
                    detected: true,
                    period: skel.period.max(1),
                    cut_at: tail_start + skel.cut_at,
                    bar_count: skel.bar_count,
                };
            }
        }
    }

    RepetitionLoopResult::clean()
}

fn is_rhythm_system_header_token(id: u32, meta: &VocabMeta) -> bool {
    let tok = meta.token_str(id);
    meta.has_flag(id, FLAG_CLEF | FLAG_KEY | FLAG_TIME)
        || tok.starts_with("<schema:")
        || tok.starts_with("lines-")
        || matches!(
            tok,
            "<part>" | "<staff-def>" | "<group>" | "brace" | "bracket" | "barline"
        )
}

fn is_rhythm_accidental_token(tok: &str) -> bool {
    matches!(
        tok,
        "a-2" | "a-1" | "a0" | "a1" | "a2" | "q#" | "qb" | "3q#" | "3qb" | "acc-caut" | "acc-paren"
    )
}

#[derive(Debug, Clone)]
struct ParsedSkeletonBar {
    start_idx: usize,
    skeleton: Vec<i32>,
    raw_ids: Vec<u32>,
    note_count: usize,
    is_excluded_rest_bar: bool,
    steps: Vec<i32>,
    diatonics: Vec<i32>,
    contour: Vec<i32>,
    contour_mod7: bool,
}

/// Pitch-agnostic rhythm-skeleton bar-loop detector matching
/// `web/src/decode_guards.ts:detectRhythmSkeletonBarLoop`.
pub fn detect_rhythm_skeleton_bar_loop(
    tokens: &[u32],
    meta: &VocabMeta,
    min_bars: usize,
) -> RepetitionLoopResult {
    let n = tokens.len();
    let min_bars = min_bars.max(4);
    if n < min_bars * 3 {
        return RepetitionLoopResult {
            detected: false,
            period: 0,
            cut_at: n,
            bar_count: 0,
        };
    }

    let mut sys_start = 0usize;
    for i in (0..n).rev() {
        let id = tokens[i];
        if meta.is_sys(id)
            || meta.page_id == Some(id)
            || meta.score_meta_close_id == Some(id)
            || meta.bos_id == Some(id)
        {
            sys_start = i + 1;
            break;
        }
    }

    let mut music_start = sys_start;
    while music_start < n {
        let id = tokens[music_start];
        let tok = meta.token_str(id);
        if meta.part_name_id == Some(id) || meta.is_l3_open(id) {
            let Some(rel_close) = tokens[music_start + 1..]
                .iter()
                .position(|&x| meta.is_l3_close(x))
            else {
                return RepetitionLoopResult {
                    detected: false,
                    period: 0,
                    cut_at: n,
                    bar_count: 0,
                };
            };
            music_start += 1 + rel_close + 1;
            continue;
        }
        if tok == "<transpose>"
            && music_start + 2 < n
            && meta
                .token_str(tokens[music_start + 1])
                .parse::<i32>()
                .is_ok()
            && meta
                .token_str(tokens[music_start + 2])
                .parse::<i32>()
                .is_ok()
        {
            music_start += 3;
            continue;
        }
        if is_rhythm_system_header_token(id, meta) {
            music_start += 1;
            continue;
        }
        break;
    }

    let mut bars: Vec<ParsedSkeletonBar> = Vec::new();
    let mut bar_start = music_start;
    let mut in_span = false;
    let mut last_closing_bar_end = music_start;

    const SKEL_PITCH: i32 = -1;
    const SKEL_OCTAVE: i32 = -2;

    for i in music_start..n {
        let id = tokens[i];
        if meta.is_l3_open(id) {
            in_span = true;
            continue;
        }
        if in_span {
            if meta.is_l3_close(id) {
                in_span = false;
            }
            continue;
        }
        let prev_tok = if i > music_start {
            Some(meta.token_str(tokens[i - 1]))
        } else {
            None
        };
        if !is_barline_token(Some(meta.token_str(id)), prev_tok) {
            continue;
        }
        let bar_end = i + 1;
        last_closing_bar_end = bar_end;

        let mut note_count = 0usize;
        let mut has_mrep_or_multi = false;
        let mut has_bar_rest = false;
        let mut skel: Vec<i32> = Vec::new();
        let mut raw_ids: Vec<u32> = Vec::new();
        let mut steps: Vec<i32> = Vec::new();
        let mut diatonics: Vec<i32> = Vec::new();

        let mut span_inner = false;
        let mut k = bar_start;
        while k < i {
            let bid = tokens[k];
            if meta.is_l3_open(bid) {
                span_inner = true;
                k += 1;
                continue;
            }
            if span_inner {
                if meta.is_l3_close(bid) {
                    span_inner = false;
                }
                k += 1;
                continue;
            }
            let bt = meta.token_str(bid);
            raw_ids.push(bid);
            if meta.has_flag(bid, FLAG_MULTIREST)
                || (meta.has_flag(bid, FLAG_MREP) && bt != "mrep-stop")
            {
                has_mrep_or_multi = true;
            }
            if meta.is_bar_rest(bid) {
                has_bar_rest = true;
            }
            if let Some(step_idx) = meta.step_diatonic(bid) {
                note_count += 1;
                steps.push(step_idx);
                skel.push(SKEL_PITCH);
                if k + 1 < i {
                    if let Ok(oct) = meta.token_str(tokens[k + 1]).parse::<i32>() {
                        diatonics.push(oct * 7 + step_idx);
                        skel.push(SKEL_OCTAVE);
                        raw_ids.push(tokens[k + 1]);
                        k += 2;
                        continue;
                    }
                }
                k += 1;
                continue;
            }
            if is_rhythm_accidental_token(bt) {
                k += 1;
                continue;
            }
            skel.push(bid as i32);
            k += 1;
        }
        skel.push(id as i32);
        raw_ids.push(id);

        let (contour, contour_mod7) = if diatonics.len() == note_count && note_count >= 2 {
            let mut diffs = Vec::with_capacity(diatonics.len() - 1);
            for m in 1..diatonics.len() {
                diffs.push(diatonics[m] - diatonics[m - 1]);
            }
            (diffs, false)
        } else if steps.len() >= 2 {
            let mut diffs = Vec::with_capacity(steps.len() - 1);
            for m in 1..steps.len() {
                diffs.push((steps[m] - steps[m - 1]).rem_euclid(7));
            }
            (diffs, true)
        } else {
            (Vec::new(), false)
        };

        bars.push(ParsedSkeletonBar {
            start_idx: bar_start,
            skeleton: skel,
            raw_ids,
            note_count,
            is_excluded_rest_bar: note_count == 0
                || has_mrep_or_multi
                || (has_bar_rest && note_count == 0),
            steps,
            diatonics,
            contour,
            contour_mod7,
        });
        bar_start = bar_end;
    }

    if in_span || bars.len() < min_bars || n - last_closing_bar_end > 32 {
        return RepetitionLoopResult {
            detected: false,
            period: 0,
            cut_at: n,
            bar_count: bars.len(),
        };
    }

    let last_bar = &bars[bars.len() - 1];
    if last_bar.note_count < 1 || last_bar.is_excluded_rest_bar {
        return RepetitionLoopResult {
            detected: false,
            period: 0,
            cut_at: n,
            bar_count: 0,
        };
    }

    let mut run_start = bars.len() - 1;
    while run_start > 0 {
        let prev_bar = &bars[run_start - 1];
        if prev_bar.skeleton == last_bar.skeleton
            && prev_bar.note_count >= 1
            && !prev_bar.is_excluded_rest_bar
        {
            run_start -= 1;
        } else {
            break;
        }
    }

    let run = &bars[run_start..];
    let m = run.len();
    if m < min_bars {
        return RepetitionLoopResult {
            detected: false,
            period: 0,
            cut_at: n,
            bar_count: m,
        };
    }

    let first_raw = &run[0].raw_ids;
    if run.iter().all(|b| &b.raw_ids == first_raw) {
        return RepetitionLoopResult {
            detected: false,
            period: 0,
            cut_at: n,
            bar_count: m,
        };
    }

    let bar_shift = |idx: usize| -> i32 {
        let cur = &run[idx];
        let prv = &run[idx - 1];
        if !cur.diatonics.is_empty() && !prv.diatonics.is_empty() {
            cur.diatonics[0] - prv.diatonics[0]
        } else {
            (cur.steps[0] - prv.steps[0]).rem_euclid(7)
        }
    };

    for p in 1..=4usize {
        if m < min_bars.max(p * 3) {
            continue;
        }
        let mut ok = true;
        for i in p..m {
            if run[i].contour != run[i - p].contour
                || run[i].contour_mod7 != run[i - p].contour_mod7
            {
                ok = false;
                break;
            }
            if i > p && bar_shift(i) != bar_shift(i - p) {
                ok = false;
                break;
            }
        }
        if ok {
            let cut_at = run[p].start_idx;
            return RepetitionLoopResult {
                detected: true,
                period: cut_at - run[0].start_idx,
                cut_at,
                bar_count: m,
            };
        }
    }

    for p in 1..=4usize {
        if m < min_bars.max(p * 3) {
            continue;
        }
        let mut ok = true;
        for i in p..m {
            if run[i].steps != run[i - p].steps {
                ok = false;
                break;
            }
        }
        if ok {
            let cut_at = run[p].start_idx;
            return RepetitionLoopResult {
                detected: true,
                period: cut_at - run[0].start_idx,
                cut_at,
                bar_count: m,
            };
        }
    }

    if last_bar.note_count >= 3 {
        let mut same_contour = true;
        let mut all_non_pos = true;
        let mut all_non_neg = true;
        let mut has_neg = false;
        let mut has_pos = false;
        for i in 1..m {
            if run[i].contour != run[0].contour || run[i].contour_mod7 != run[0].contour_mod7 {
                same_contour = false;
                break;
            }
            let sh = bar_shift(i);
            if sh > 0 {
                all_non_pos = false;
                has_pos = true;
            } else if sh < 0 {
                all_non_neg = false;
                has_neg = true;
            }
        }
        if same_contour && ((all_non_pos && has_neg) || (all_non_neg && has_pos)) {
            let cut_at = run[1].start_idx;
            return RepetitionLoopResult {
                detected: true,
                period: cut_at - run[0].start_idx,
                cut_at,
                bar_count: m,
            };
        }
    }

    RepetitionLoopResult {
        detected: false,
        period: 0,
        cut_at: n,
        bar_count: m,
    }
}

// ---------------------------------------------------------------------------
// Rewind Gate & Config
// ---------------------------------------------------------------------------

/// Configuration for `BarAnchorMonitor` and `evaluate_rewind_gate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarRewindConfig {
    pub enabled: bool,
    pub max_rewinds_per_page: usize,
    pub max_loop_rewinds_per_page: usize,
    pub max_bar_toks: usize,
    pub max_lp_drop: f64,
    pub bar_rest_to_pitched_max_lp_drop: f64,
    pub register_jump_semitones: i32,
    pub max_consec_rest_bars: usize,
}

impl Default for BarRewindConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_rewinds_per_page: 3,
            max_loop_rewinds_per_page: 6,
            max_bar_toks: 64,
            max_lp_drop: 1.8,
            bar_rest_to_pitched_max_lp_drop: 1.0,
            register_jump_semitones: 24,
            max_consec_rest_bars: DEFAULT_MAX_CONSEC_REST_BARS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RewindReason {
    Meter,
    Staff,
    Register,
    RepetitionLoop,
    BarTokenOverflow,
    ConsecRestLoop,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BarErrors {
    pub meter_err: f64,
    pub staff_err: f64,
    pub max_reg_jump: f64,
    pub n_staves: usize,
    pub conflicting_staves: BTreeSet<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BarTriggerEvaluation {
    pub reason: Option<RewindReason>,
    pub errs: BarErrors,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlaggedMeasure {
    pub system_index: usize,
    pub bar_in_system: usize,
    pub measure: usize,
    pub meter_err: f64,
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RewindCandidate<'a> {
    pub tokens: &'a [u32],
    pub raw_lp: f64,
    pub errs: BarErrors,
}

#[derive(Debug, Clone, Serialize)]
pub struct RewindGateInput<'a> {
    pub failed_tokens: &'a [u32],
    pub failed_raw_lp: f64,
    pub failed_errs: &'a BarErrors,
    pub candidates: &'a [RewindCandidate<'a>],
    pub sys_idx: usize,
    pub bar_idx: usize,
    pub total_bars: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RewindGateResult {
    pub accepted: bool,
    pub tokens: Vec<u32>,
    pub flagged_measures: Vec<FlaggedMeasure>,
}

/// Evaluate candidate bar rollouts against the logprob-drop and structural
/// invariant acceptance gate (`contracts/decode_guards_rewind.json:run_bar_kv_rewind_gate`).
pub fn evaluate_rewind_gate(
    input: &RewindGateInput<'_>,
    meta: &VocabMeta,
    cfg: &BarRewindConfig,
) -> RewindGateResult {
    let failed_has_bar_rest = input.failed_tokens.iter().any(|&id| meta.is_bar_rest(id));
    let mut best: Option<(usize, f64)> = None;

    for (idx, cand) in input.candidates.iter().enumerate() {
        let win_has_pitched = cand.tokens.iter().any(|&id| meta.is_step(id));
        let max_drop = if failed_has_bar_rest
            && win_has_pitched
            && input.failed_errs.conflicting_staves.is_empty()
        {
            cfg.bar_rest_to_pitched_max_lp_drop
        } else {
            cfg.max_lp_drop
        };
        let lp_drop = input.failed_raw_lp - cand.raw_lp;
        if cand.errs.meter_err <= METER_ERR_EPS
            && cand.errs.staff_err <= 0.0
            && cand.errs.max_reg_jump < cfg.register_jump_semitones as f64
            && lp_drop <= max_drop
            && best.is_none_or(|(_, best_lp)| cand.raw_lp > best_lp)
        {
            best = Some((idx, cand.raw_lp));
        }
    }

    if let Some((win_idx, _)) = best {
        return RewindGateResult {
            accepted: true,
            tokens: input.candidates[win_idx].tokens.to_vec(),
            flagged_measures: Vec::new(),
        };
    }

    let mut flagged_measures = Vec::new();
    if input.failed_errs.meter_err > METER_ERR_EPS {
        let scaled = input.failed_errs.meter_err * 10_000.0;
        let rounded = if scaled.is_finite() {
            scaled.round() / 10_000.0
        } else if input.failed_errs.meter_err.is_finite() {
            input.failed_errs.meter_err
        } else {
            0.0
        };
        flagged_measures.push(FlaggedMeasure {
            system_index: input.sys_idx,
            bar_in_system: input.bar_idx,
            measure: input.total_bars + 1,
            meter_err: rounded,
            flags: vec!["printed_meter_mismatch".to_string()],
        });
    }

    RewindGateResult {
        accepted: false,
        tokens: input.failed_tokens.to_vec(),
        flagged_measures,
    }
}

// ---------------------------------------------------------------------------
// Stateful BarAnchorMonitor & MonitorStepResult
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum MonitorStepResult {
    Continue,
    RewindTo {
        kv_pos: usize,
        reason: RewindReason,
        ban_token_id: Option<u32>,
    },
    ForceBar,
    ForceSys,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarUpdateKind {
    Normal,
    BarClose,
    Sys,
}

#[derive(Debug, Clone)]
pub struct BarAnchor {
    pub kv_len: usize,
    pub out_len: usize,
    pub cache_position: usize,
    pub evicted_total_at_anchor: usize,
    pub trigger_id: u32,
    pub bar_idx: usize,
    pub total_bars: usize,
    pub sys_idx: usize,
    pub expected_sys_staves: Option<usize>,
    pub active_tsig: Option<f64>,
    pub alt_tsig_pair: Option<(f64, f64)>,
    pub alt_parity: usize,
    pub prev_bar_median_midi_by_staff: BTreeMap<usize, i32>,
    pub cur_sys_bars: usize,
    pub consec_pure_rest_bars: usize,
    pub perc_staves: BTreeSet<usize>,
    pub last_was_time: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TupMode {
    TupA,
    TupAmbig,
    TupSepOrN,
    TupN,
    TupNMore,
}

/// Incremental O(1) bar/system anchor monitor with KV checkpointing, rewind
/// budget accounting, and loop/meter/staff/register invariant tracking.
#[derive(Debug, Clone)]
pub struct BarAnchorMonitor {
    pub meta: VocabMeta,
    pub cfg: BarRewindConfig,

    pub bar_idx: usize,
    pub total_bars: usize,
    pub sys_idx: usize,
    pub expected_sys_staves: Option<usize>,
    pub prev_bar_median_midi_by_staff: BTreeMap<usize, i32>,

    pub in_leading_bar_header: bool,
    pub anchor: Option<BarAnchor>,
    pending_transpose_args: usize,
    in_score_meta: bool,
    in_part_name_span: bool,
    after_staff_def: bool,
    after_group: bool,
    after_capo: bool,
    in_hdr_time_expr: bool,
    in_hdr_custom_key: bool,
    in_hdr_tuning_custom: bool,
    in_hdr_harm_v5: bool,
    in_hdr_tempo_v5: bool,

    pub in_text_span: bool,
    pub in_harm_v5: bool,
    pub in_tempo_v5: bool,
    in_time_expr: bool,
    in_volta_expr: bool,
    in_tempo_eq: bool,
    in_custom_key: bool,
    in_tuning_custom: bool,
    in_fret_grid: bool,
    in_fb: bool,
    harp_pedal_left: usize,
    in_harp_pedal_change: bool,
    in_acc_reg: bool,
    in_cadenza: bool,
    in_kicks: bool,
    rep_count_state: u8,
    time_expr_toks: Vec<String>,
    prev_non_txt_tok: Option<String>,

    pub active_tsig: Option<f64>,
    pub alt_tsig_pair: Option<(f64, f64)>,
    pub alt_parity: usize,
    last_was_time: bool,

    pub cur_bar_has_pickup: bool,
    pub cur_bar_is_multirest: bool,
    pub cur_bar_staves: usize,
    pub cur_bar_ids: Vec<u32>,
    pub cur_bar_logprobs: Vec<f64>,
    pub cur_bar_margins: Vec<f64>,
    pub cur_bar_second_ids: Vec<i32>,
    pub cur_bar_clef_changed: BTreeSet<usize>,
    pub cur_bar_pitches_by_staff: BTreeMap<usize, Vec<i32>>,
    pub cur_bar_completed_staff_vcurs: Vec<Vec<f64>>,
    pub conflicting_staves: BTreeSet<usize>,
    pub perc_staves: BTreeSet<usize>,
    header_clef_count: usize,

    pub rewinds_used: usize,
    pub loop_rewinds_used: usize,
    pub consec_pure_rest_bars: usize,
    pub consec_loop_triggers: usize,
    pub cur_sys_bars: usize,
    pub page_tokens: Vec<u32>,

    seg: usize,
    vcurs: Vec<f64>,
    opened_voices: BTreeSet<usize>,
    pending_dur: f64,
    pending_base_dur: f64,
    pending_dots: u32,
    pending_step: Option<i32>,
    pending_acc: i32,
    last_pitch_staff: Option<usize>,
    cur_event_unpitched: bool,
    in_chord: bool,
    in_grace: bool,
    tup_mode: Option<TupMode>,
    tup_a: i32,
    tup_n: i32,
    tup_combined_a: i32,
    tup_first_tok: String,
    vscales: Vec<Vec<f64>>,
    pend_tup_scales: Vec<f64>,
}

impl BarAnchorMonitor {
    pub fn new(meta: VocabMeta, cfg: BarRewindConfig) -> Self {
        let mut mon = Self {
            meta,
            cfg,
            bar_idx: 0,
            total_bars: 0,
            sys_idx: 0,
            expected_sys_staves: None,
            prev_bar_median_midi_by_staff: BTreeMap::new(),
            in_leading_bar_header: true,
            anchor: None,
            pending_transpose_args: 0,
            in_score_meta: false,
            in_part_name_span: false,
            after_staff_def: false,
            after_group: false,
            after_capo: false,
            in_hdr_time_expr: false,
            in_hdr_custom_key: false,
            in_hdr_tuning_custom: false,
            in_hdr_harm_v5: false,
            in_hdr_tempo_v5: false,
            in_text_span: false,
            in_harm_v5: false,
            in_tempo_v5: false,
            in_time_expr: false,
            in_volta_expr: false,
            in_tempo_eq: false,
            in_custom_key: false,
            in_tuning_custom: false,
            in_fret_grid: false,
            in_fb: false,
            harp_pedal_left: 0,
            in_harp_pedal_change: false,
            in_acc_reg: false,
            in_cadenza: false,
            in_kicks: false,
            rep_count_state: 0,
            time_expr_toks: Vec::new(),
            prev_non_txt_tok: None,
            active_tsig: None,
            alt_tsig_pair: None,
            alt_parity: 0,
            last_was_time: false,
            cur_bar_has_pickup: false,
            cur_bar_is_multirest: false,
            cur_bar_staves: 1,
            cur_bar_ids: Vec::new(),
            cur_bar_logprobs: Vec::new(),
            cur_bar_margins: Vec::new(),
            cur_bar_second_ids: Vec::new(),
            cur_bar_clef_changed: BTreeSet::new(),
            cur_bar_pitches_by_staff: BTreeMap::new(),
            cur_bar_completed_staff_vcurs: Vec::new(),
            conflicting_staves: BTreeSet::new(),
            perc_staves: BTreeSet::new(),
            header_clef_count: 0,
            rewinds_used: 0,
            loop_rewinds_used: 0,
            consec_pure_rest_bars: 0,
            consec_loop_triggers: 0,
            cur_sys_bars: 0,
            page_tokens: Vec::new(),
            seg: 0,
            vcurs: vec![0.0],
            opened_voices: BTreeSet::new(),
            pending_dur: 0.0,
            pending_base_dur: 0.0,
            pending_dots: 0,
            pending_step: None,
            pending_acc: 0,
            last_pitch_staff: None,
            cur_event_unpitched: false,
            in_chord: false,
            in_grace: false,
            tup_mode: None,
            tup_a: 0,
            tup_n: 0,
            tup_combined_a: 0,
            tup_first_tok: String::new(),
            vscales: vec![Vec::new()],
            pend_tup_scales: Vec::new(),
        };
        mon.reset_bar_buffers();
        mon
    }

    fn reset_staff_cursors(&mut self) {
        self.seg = 0;
        self.vcurs.clear();
        self.vcurs.push(0.0);
        self.opened_voices.clear();
        self.pending_dur = 0.0;
        self.pending_base_dur = 0.0;
        self.pending_dots = 0;
        self.pending_step = None;
        self.pending_acc = 0;
        self.last_pitch_staff = None;
        self.cur_event_unpitched = false;
        self.in_chord = false;
        self.in_grace = false;
        self.tup_mode = None;
        self.tup_a = 0;
        self.tup_n = 0;
        self.tup_combined_a = 0;
        self.tup_first_tok.clear();
        self.vscales.clear();
        self.vscales.push(Vec::new());
        self.pend_tup_scales.clear();
    }

    pub fn reset_bar_buffers(&mut self) {
        self.cur_bar_has_pickup = false;
        self.cur_bar_is_multirest = false;
        self.cur_bar_staves = 1;
        self.cur_bar_ids.clear();
        self.cur_bar_logprobs.clear();
        self.cur_bar_margins.clear();
        self.cur_bar_second_ids.clear();
        self.cur_bar_clef_changed.clear();
        self.cur_bar_pitches_by_staff.clear();
        self.cur_bar_completed_staff_vcurs.clear();
        self.conflicting_staves.clear();
        self.prev_non_txt_tok = None;
        self.reset_staff_cursors();
    }

    pub fn snapshot_anchor(
        &self,
        kv_len: usize,
        out_len: Option<usize>,
        cache_position: Option<usize>,
        evicted_total: usize,
        trigger_id: u32,
    ) -> BarAnchor {
        BarAnchor {
            kv_len,
            out_len: out_len.unwrap_or(self.page_tokens.len()),
            cache_position: cache_position.unwrap_or(kv_len + evicted_total),
            evicted_total_at_anchor: evicted_total,
            trigger_id,
            bar_idx: self.bar_idx,
            total_bars: self.total_bars,
            sys_idx: self.sys_idx,
            expected_sys_staves: self.expected_sys_staves,
            active_tsig: self.active_tsig,
            alt_tsig_pair: self.alt_tsig_pair,
            alt_parity: self.alt_parity,
            prev_bar_median_midi_by_staff: self.prev_bar_median_midi_by_staff.clone(),
            cur_sys_bars: self.cur_sys_bars,
            consec_pure_rest_bars: self.consec_pure_rest_bars,
            perc_staves: self.perc_staves.clone(),
            last_was_time: self.last_was_time,
        }
    }

    pub fn restore_anchor(&mut self, anchor: &BarAnchor) {
        self.bar_idx = anchor.bar_idx;
        self.total_bars = anchor.total_bars;
        self.sys_idx = anchor.sys_idx;
        self.expected_sys_staves = anchor.expected_sys_staves;
        self.active_tsig = anchor.active_tsig;
        self.alt_tsig_pair = anchor.alt_tsig_pair;
        self.alt_parity = anchor.alt_parity;
        self.prev_bar_median_midi_by_staff = anchor.prev_bar_median_midi_by_staff.clone();
        self.cur_sys_bars = anchor.cur_sys_bars;
        self.consec_pure_rest_bars = anchor.consec_pure_rest_bars;
        self.perc_staves = anchor.perc_staves.clone();
        self.last_was_time = anchor.last_was_time;
        if self.page_tokens.len() > anchor.out_len {
            self.page_tokens.truncate(anchor.out_len);
        }
        self.reset_bar_buffers();
    }

    fn ensure_voice(&mut self, v_idx: usize) {
        while self.vcurs.len() <= v_idx {
            self.vcurs.push(0.0);
            self.vscales.push(Vec::new());
        }
    }

    fn flush_pending_event(&mut self) {
        if self.pending_dur > 0.0 && !self.in_chord && !self.in_grace {
            self.ensure_voice(self.seg);
            let mut scale = 1.0f64;
            for &s in &self.vscales[self.seg] {
                scale *= s;
            }
            self.vcurs[self.seg] += self.pending_dur * scale;
            self.opened_voices.insert(self.seg);
        }
        self.pending_dur = 0.0;
        self.pending_base_dur = 0.0;
        self.pending_dots = 0;
        self.in_chord = false;
        self.in_grace = false;
    }

    fn drain_pending_tuplets(&mut self) {
        self.ensure_voice(self.seg);
        for sc in self.pend_tup_scales.drain(..) {
            self.vscales[self.seg].push(sc);
        }
    }

    fn extract_current_staff_vcurs(&self) -> Vec<f64> {
        let mut vcurs_eff = self.vcurs.clone();
        let mut eff_opened = self.opened_voices.clone();
        if self.pending_dur > 0.0 && !self.in_chord && !self.in_grace {
            let mut scale = 1.0f64;
            if let Some(stack) = self.vscales.get(self.seg) {
                for &s in stack {
                    scale *= s;
                }
            }
            while vcurs_eff.len() <= self.seg {
                vcurs_eff.push(0.0);
            }
            vcurs_eff[self.seg] += self.pending_dur * scale;
            eff_opened.insert(self.seg);
        }
        if vcurs_eff.first().is_some_and(|&v| v > 1e-4) {
            eff_opened.insert(0);
        }
        let mut active = Vec::new();
        for v in eff_opened {
            if let Some(&val) = vcurs_eff.get(v) {
                if val > 1e-4 {
                    active.push(val);
                }
            }
        }
        active
    }

    fn apply_parsed_time_beats(&mut self, b: f64) {
        if self.last_was_time {
            if let Some(prev) = self.active_tsig {
                if (b - prev).abs() > 1e-6 {
                    self.alt_tsig_pair = Some((prev, b));
                    self.alt_parity = 0;
                    self.last_was_time = true;
                    return;
                }
            }
        }
        self.active_tsig = Some(b);
        self.alt_tsig_pair = None;
        self.alt_parity = 0;
        self.last_was_time = true;
    }

    fn reset_block_states(&mut self) {
        self.pending_transpose_args = 0;
        self.in_score_meta = false;
        self.in_part_name_span = false;
        self.after_staff_def = false;
        self.after_group = false;
        self.after_capo = false;
        self.in_hdr_time_expr = false;
        self.in_hdr_custom_key = false;
        self.in_hdr_tuning_custom = false;
        self.in_hdr_harm_v5 = false;
        self.in_hdr_tempo_v5 = false;
        self.in_harm_v5 = false;
        self.in_tempo_v5 = false;
        self.in_time_expr = false;
        self.in_volta_expr = false;
        self.in_tempo_eq = false;
        self.in_custom_key = false;
        self.in_tuning_custom = false;
        self.in_fret_grid = false;
        self.in_fb = false;
        self.harp_pedal_left = 0;
        self.in_harp_pedal_change = false;
        self.in_acc_reg = false;
        self.in_cadenza = false;
        self.in_kicks = false;
        self.rep_count_state = 0;
        self.time_expr_toks.clear();
        self.prev_non_txt_tok = None;
    }

    fn record_bar_tok(&mut self, tok_id: u32, logprob: f64, margin: f64, second_id: i32) {
        self.cur_bar_ids.push(tok_id);
        self.cur_bar_logprobs.push(logprob);
        self.cur_bar_margins.push(margin);
        self.cur_bar_second_ids.push(second_id);
    }

    /// Incremental token update matching `web/src/bar_kv_rewind.ts:BarAnchorMonitor.update`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        tok_id: u32,
        kv_len: Option<usize>,
        out_len: Option<usize>,
        cache_position: Option<usize>,
        evicted_total: usize,
        logprob: f64,
        margin: f64,
        second_id: i32,
    ) -> BarUpdateKind {
        self.page_tokens.push(tok_id);
        let tok = self.meta.token_str(tok_id).to_string();
        let eff_kv = kv_len.unwrap_or(0);

        if tok == "<bos>" {
            self.in_leading_bar_header = true;
            self.in_text_span = false;
            self.reset_block_states();
            if kv_len.is_some() {
                self.anchor = Some(self.snapshot_anchor(
                    eff_kv,
                    out_len,
                    cache_position,
                    evicted_total,
                    tok_id,
                ));
            }
            return BarUpdateKind::Normal;
        }

        if !self.in_text_span && !self.in_harm_v5 && !self.in_tempo_v5 && tok == "<sys>" {
            self.flush_pending_event();
            self.sys_idx += 1;
            self.bar_idx = 0;
            self.cur_sys_bars = 0;
            self.consec_pure_rest_bars = 0;
            self.consec_loop_triggers = 0;
            self.expected_sys_staves = None;
            self.perc_staves.clear();
            self.header_clef_count = 0;
            self.in_leading_bar_header = true;
            self.reset_block_states();
            self.last_was_time = false;
            self.reset_bar_buffers();
            if kv_len.is_some() {
                self.anchor = Some(self.snapshot_anchor(
                    eff_kv,
                    out_len,
                    cache_position,
                    evicted_total,
                    tok_id,
                ));
            }
            return BarUpdateKind::Sys;
        }

        let mut should_snapshot_hdr = false;
        if self.in_leading_bar_header {
            if self.in_score_meta {
                if tok == "</score_meta>" {
                    self.in_score_meta = false;
                    should_snapshot_hdr = true;
                }
            } else if self.in_hdr_time_expr {
                if tok == "time-close" {
                    self.in_hdr_time_expr = false;
                    should_snapshot_hdr = true;
                }
            } else if self.in_hdr_custom_key {
                if tok == "key-custom-close" {
                    self.in_hdr_custom_key = false;
                    should_snapshot_hdr = true;
                }
            } else if self.in_hdr_tuning_custom {
                if tok == "</tuning-custom>" {
                    self.in_hdr_tuning_custom = false;
                    should_snapshot_hdr = true;
                }
            } else if self.in_hdr_harm_v5 {
                if tok == "<harm-close>" {
                    self.in_hdr_harm_v5 = false;
                    should_snapshot_hdr = true;
                }
            } else if self.in_hdr_tempo_v5 {
                if tok == "<tempo-close>" {
                    self.in_hdr_tempo_v5 = false;
                    should_snapshot_hdr = true;
                }
            } else if self.in_part_name_span {
                if self.meta.is_l3_close(tok_id) {
                    self.in_part_name_span = false;
                    should_snapshot_hdr = true;
                }
            } else if self.pending_transpose_args > 0 {
                self.pending_transpose_args -= 1;
                self.after_capo = false;
                if self.pending_transpose_args == 0 {
                    should_snapshot_hdr = true;
                }
            } else if self.after_capo && parse_ascii_uint(&tok).is_some() {
                should_snapshot_hdr = true;
            } else if tok == "<score_meta>" {
                self.in_score_meta = true;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok == "<part_name>" {
                self.in_part_name_span = true;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok == "<transpose>" {
                self.pending_transpose_args = 2;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok == "time-open" {
                self.in_hdr_time_expr = true;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok == "key-custom-open" {
                self.in_hdr_custom_key = true;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok == "<tuning-custom>" {
                self.in_hdr_tuning_custom = true;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok == "<harm-open>" {
                self.in_hdr_harm_v5 = true;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok == "<tempo-open>" {
                self.in_hdr_tempo_v5 = true;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            } else if tok.starts_with("<schema:")
                || tok.starts_with("clef-")
                || tok.starts_with("key")
                || tok.starts_with("time-")
                || tok.starts_with("mensur-")
                || matches!(
                    tok.as_str(),
                    "<part>"
                        | "<staff-ossia>"
                        | "<staff-hidden>"
                        | "<staff-split>"
                        | "<staff-merge>"
                        | "<incipit-start>"
                        | "<incipit-stop>"
                        | "<caut>"
                        | "<group-stop>"
                        | "</group>"
                        | "group-none"
                        | "barline"
                        | "capo"
                )
            {
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = tok == "capo";
                should_snapshot_hdr = true;
            } else if tok == "<staff-def>" {
                self.after_staff_def = true;
                self.after_group = false;
                self.after_capo = false;
                should_snapshot_hdr = true;
            } else if self.after_staff_def
                && (tok.starts_with("lines-")
                    || tok.starts_with("tuning-")
                    || matches!(tok.as_str(), "<staff-ossia>" | "capo" | "str-7" | "str-8"))
            {
                self.after_staff_def = false;
                self.after_capo = tok == "capo";
                should_snapshot_hdr = true;
            } else if tok == "<group>" {
                self.after_group = true;
                self.after_staff_def = false;
                self.after_capo = false;
                should_snapshot_hdr = true;
            } else if self.after_group
                && matches!(
                    tok.as_str(),
                    "brace" | "bracket" | "barline" | "square" | "line" | "none" | "group-none"
                )
            {
                self.after_group = false;
                self.after_capo = false;
                should_snapshot_hdr = true;
            } else if tok == "<sys>" {
                self.after_capo = false;
                should_snapshot_hdr = true;
            } else if self.meta.is_bar_close(tok_id)
                && self.prev_non_txt_tok.as_deref() != Some("<bar-mid>")
            {
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
                should_snapshot_hdr = true;
            } else {
                self.in_leading_bar_header = false;
                self.after_staff_def = false;
                self.after_group = false;
                self.after_capo = false;
            }
        }

        if self.in_score_meta {
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            return BarUpdateKind::Normal;
        }

        if self.in_text_span {
            if self.meta.is_l3_close(tok_id) {
                self.in_text_span = false;
            }
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            if should_snapshot_hdr && kv_len.is_some() {
                if self.in_leading_bar_header {
                    self.reset_bar_buffers();
                }
                self.anchor = Some(self.snapshot_anchor(
                    eff_kv,
                    out_len,
                    cache_position,
                    evicted_total,
                    tok_id,
                ));
            }
            return BarUpdateKind::Normal;
        }

        if self.in_harm_v5 || self.in_tempo_v5 {
            if self.in_harm_v5 && tok == "<harm-close>" {
                self.in_harm_v5 = false;
            } else if self.in_tempo_v5 && tok == "<tempo-close>" {
                self.in_tempo_v5 = false;
            }
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            if should_snapshot_hdr && kv_len.is_some() {
                if self.in_leading_bar_header {
                    self.reset_bar_buffers();
                }
                self.anchor = Some(self.snapshot_anchor(
                    eff_kv,
                    out_len,
                    cache_position,
                    evicted_total,
                    tok_id,
                ));
            }
            return BarUpdateKind::Normal;
        }

        let mark_non_txt = |this: &mut Self, t: &str| {
            if !t.is_empty() && !matches!(t, "<bos>" | "<eos>" | "<pad>") {
                this.prev_non_txt_tok = Some(t.to_string());
            }
        };

        if self.in_time_expr
            || self.in_volta_expr
            || self.in_tempo_eq
            || self.in_custom_key
            || self.in_tuning_custom
            || self.in_fret_grid
            || self.in_fb
            || self.in_harp_pedal_change
            || self.in_acc_reg
            || self.in_cadenza
            || self.in_kicks
        {
            if self.in_time_expr {
                if tok == "time-close" {
                    self.in_time_expr = false;
                    let refs: Vec<&str> = self.time_expr_toks.iter().map(String::as_str).collect();
                    let parsed = parse_time_expr_beats(&refs);
                    self.time_expr_toks.clear();
                    if let Some(b) = parsed {
                        self.apply_parsed_time_beats(b);
                    } else {
                        self.last_was_time = false;
                    }
                } else {
                    self.time_expr_toks.push(tok.clone());
                }
            } else if self.in_volta_expr && tok == "volta-close" {
                self.in_volta_expr = false;
            } else if self.in_tempo_eq && tok == "</tempo-eq>" {
                self.in_tempo_eq = false;
            } else if self.in_custom_key && tok == "key-custom-close" {
                self.in_custom_key = false;
            } else if self.in_tuning_custom && tok == "</tuning-custom>" {
                self.in_tuning_custom = false;
            } else if self.in_fret_grid && tok == "</fret-grid>" {
                self.in_fret_grid = false;
            } else if self.in_fb && tok == "<fb-close>" {
                self.in_fb = false;
            } else if self.in_harp_pedal_change && tok == "</harp-pedal-change>" {
                self.in_harp_pedal_change = false;
            } else if self.in_acc_reg && tok == "</acc-reg>" {
                self.in_acc_reg = false;
            } else if self.in_cadenza && tok == "<cadenza-stop>" {
                self.in_cadenza = false;
            } else if self.in_kicks && tok == "<kicks-close>" {
                self.in_kicks = false;
            }
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            mark_non_txt(self, &tok);
            if should_snapshot_hdr && kv_len.is_some() {
                if self.in_leading_bar_header {
                    self.reset_bar_buffers();
                }
                self.anchor = Some(self.snapshot_anchor(
                    eff_kv,
                    out_len,
                    cache_position,
                    evicted_total,
                    tok_id,
                ));
            }
            return BarUpdateKind::Normal;
        }

        if self.harp_pedal_left > 0 {
            if matches!(tok.as_str(), "harp-flat" | "harp-nat" | "harp-sharp") {
                self.harp_pedal_left -= 1;
                self.record_bar_tok(tok_id, logprob, margin, second_id);
                mark_non_txt(self, &tok);
                return BarUpdateKind::Normal;
            }
            self.harp_pedal_left = 0;
        }

        if self.rep_count_state > 0 {
            if self.rep_count_state == 1 && parse_ascii_uint(&tok).is_some() {
                self.rep_count_state = if tok.len() >= 2 { 0 } else { 2 };
                self.record_bar_tok(tok_id, logprob, margin, second_id);
                mark_non_txt(self, &tok);
                return BarUpdateKind::Normal;
            }
            if self.rep_count_state == 2 && tok.len() == 1 && tok.as_bytes()[0].is_ascii_digit() {
                self.rep_count_state = 0;
                self.record_bar_tok(tok_id, logprob, margin, second_id);
                mark_non_txt(self, &tok);
                return BarUpdateKind::Normal;
            }
            self.rep_count_state = 0;
        }

        if self.meta.is_l3_open(tok_id) {
            self.flush_pending_event();
            self.in_text_span = true;
            self.last_was_time = false;
            self.last_pitch_staff = None;
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            mark_non_txt(self, &tok);
            return BarUpdateKind::Normal;
        }

        if matches!(tok.as_str(), "<harm-open>" | "<tempo-open>") {
            self.flush_pending_event();
            if tok == "<harm-open>" {
                self.in_harm_v5 = true;
            } else {
                self.in_tempo_v5 = true;
            }
            self.last_was_time = false;
            self.last_pitch_staff = None;
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            mark_non_txt(self, &tok);
            return BarUpdateKind::Normal;
        }

        if tok == "time-open" {
            self.flush_pending_event();
            self.in_time_expr = true;
            self.time_expr_toks.clear();
            self.last_pitch_staff = None;
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            mark_non_txt(self, &tok);
            return BarUpdateKind::Normal;
        }

        if matches!(
            tok.as_str(),
            "volta-open"
                | "<tempo-eq>"
                | "key-custom-open"
                | "<tuning-custom>"
                | "<fret-grid>"
                | "<fb-open>"
                | "<harp-pedal>"
                | "<harp-pedal-change>"
                | "<acc-reg>"
                | "<cadenza-start>"
                | "<kicks-open>"
                | "rep-count"
        ) {
            self.flush_pending_event();
            match tok.as_str() {
                "volta-open" => self.in_volta_expr = true,
                "<tempo-eq>" => self.in_tempo_eq = true,
                "key-custom-open" => self.in_custom_key = true,
                "<tuning-custom>" => self.in_tuning_custom = true,
                "<fret-grid>" => self.in_fret_grid = true,
                "<fb-open>" => self.in_fb = true,
                "<harp-pedal>" => self.harp_pedal_left = 7,
                "<harp-pedal-change>" => self.in_harp_pedal_change = true,
                "<acc-reg>" => self.in_acc_reg = true,
                "<cadenza-start>" => self.in_cadenza = true,
                "<kicks-open>" => self.in_kicks = true,
                "rep-count" => self.rep_count_state = 1,
                _ => {}
            }
            self.last_was_time = false;
            self.last_pitch_staff = None;
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            mark_non_txt(self, &tok);
            return BarUpdateKind::Normal;
        }

        if matches!(tok.as_str(), "<cadenza-stop>" | "<kicks-close>") {
            self.flush_pending_event();
            self.last_was_time = false;
            self.last_pitch_staff = None;
            self.record_bar_tok(tok_id, logprob, margin, second_id);
            mark_non_txt(self, &tok);
            return BarUpdateKind::Normal;
        }

        if tok.starts_with("time-") {
            if let Some(b) = self.meta.time_beats(tok_id) {
                self.apply_parsed_time_beats(b);
            }
        } else {
            self.last_was_time = false;
        }

        let mut tup_consumed = false;
        if let Some(mode) = self.tup_mode {
            match mode {
                TupMode::TupA => {
                    if (tok == ":" || tok == "/") && self.tup_a > 0 {
                        self.tup_mode = Some(TupMode::TupN);
                        self.tup_n = 0;
                        tup_consumed = true;
                    } else if let Some(val_u) = parse_ascii_uint(&tok) {
                        let val = val_u as i32;
                        if self.tup_first_tok.is_empty() {
                            self.tup_first_tok = tok.clone();
                            self.tup_a = val;
                            if tok != "1" && tok != "2" {
                                self.tup_mode = Some(TupMode::TupSepOrN);
                            }
                            tup_consumed = true;
                        } else if tok.len() == 1
                            && (self.tup_first_tok == "1"
                                || (self.tup_first_tok == "2"
                                    && matches!(tok.as_str(), "0" | "1" | "2" | "3" | "4")))
                        {
                            self.tup_n = val;
                            self.tup_combined_a = self.tup_a * 10 + val;
                            self.tup_mode = Some(TupMode::TupAmbig);
                            tup_consumed = true;
                        } else {
                            if self.tup_a > 0 && val > 0 && val != self.tup_a {
                                self.pend_tup_scales.push(val as f64 / self.tup_a as f64);
                            }
                            self.tup_mode = None;
                            tup_consumed = true;
                        }
                    } else {
                        self.tup_mode = None;
                    }
                }
                TupMode::TupAmbig => {
                    if tok == ":" || tok == "/" {
                        self.tup_a = self.tup_combined_a;
                        self.tup_mode = Some(TupMode::TupN);
                        self.tup_n = 0;
                        tup_consumed = true;
                    } else {
                        if self.tup_a > 0 && self.tup_n > 0 && self.tup_n != self.tup_a {
                            self.pend_tup_scales
                                .push(self.tup_n as f64 / self.tup_a as f64);
                        }
                        self.tup_mode = None;
                    }
                }
                TupMode::TupSepOrN => {
                    if tok == ":" || tok == "/" {
                        self.tup_mode = Some(TupMode::TupN);
                        self.tup_n = 0;
                        tup_consumed = true;
                    } else if let Some(val_u) = parse_ascii_uint(&tok) {
                        let val = val_u as i32;
                        if val > 0 && val != self.tup_a {
                            if tok == "1" || tok == "2" {
                                self.tup_n = val;
                                self.tup_mode = Some(TupMode::TupNMore);
                            } else {
                                if self.tup_a > 0 {
                                    self.pend_tup_scales.push(val as f64 / self.tup_a as f64);
                                }
                                self.tup_mode = None;
                            }
                        } else {
                            self.tup_mode = None;
                        }
                        tup_consumed = true;
                    } else {
                        self.tup_mode = None;
                    }
                }
                TupMode::TupN => {
                    if let Some(val_u) = parse_ascii_uint(&tok) {
                        self.tup_n = val_u as i32;
                        if tok == "1" || tok == "2" {
                            self.tup_mode = Some(TupMode::TupNMore);
                        } else {
                            if self.tup_a > 0 && self.tup_n > 0 {
                                self.pend_tup_scales
                                    .push(self.tup_n as f64 / self.tup_a as f64);
                            }
                            self.tup_mode = None;
                        }
                        tup_consumed = true;
                    } else {
                        self.tup_mode = None;
                    }
                }
                TupMode::TupNMore => {
                    let full_n = if tok.len() == 1 && tok.as_bytes()[0].is_ascii_digit() {
                        self.tup_n * 10 + (tok.as_bytes()[0] - b'0') as i32
                    } else {
                        -1
                    };
                    if full_n > 0
                        && (self.tup_n == 1 || matches!(tok.as_str(), "0" | "1" | "2" | "3" | "4"))
                        && full_n <= (2 * self.tup_a).max(16)
                    {
                        if self.tup_a > 0 {
                            self.pend_tup_scales.push(full_n as f64 / self.tup_a as f64);
                        }
                        self.tup_mode = None;
                        tup_consumed = true;
                    } else {
                        if self.tup_a > 0 && self.tup_n > 0 {
                            self.pend_tup_scales
                                .push(self.tup_n as f64 / self.tup_a as f64);
                        }
                        self.tup_mode = None;
                    }
                }
            }
        }

        let st_idx = self.cur_bar_staves - 1;
        if tup_consumed {
            // consumed by tuplet state machine
        } else if tok == "<pickup>" {
            self.cur_bar_has_pickup = true;
            self.last_pitch_staff = None;
            self.cur_event_unpitched = false;
        } else if tok == "<multirest>" || tok.starts_with("multirest-") {
            self.cur_bar_is_multirest = true;
            self.last_pitch_staff = None;
            self.cur_event_unpitched = false;
        } else if tok.starts_with("clef-") {
            if !matches!(
                tok.as_str(),
                "clef-cue" | "clef-after-barline" | "clef-hidden"
            ) {
                let clef_st_idx = if self.in_leading_bar_header {
                    let cur = self.header_clef_count;
                    self.header_clef_count += 1;
                    cur
                } else {
                    st_idx
                };
                if tok.starts_with("clef-p-") {
                    self.perc_staves.insert(clef_st_idx);
                } else {
                    self.perc_staves.remove(&clef_st_idx);
                }
            }
            self.cur_bar_clef_changed.insert(st_idx);
            self.last_pitch_staff = None;
            self.cur_event_unpitched = false;
        } else if tok == "<staff>" {
            self.flush_pending_event();
            let completed = self.extract_current_staff_vcurs();
            self.cur_bar_completed_staff_vcurs.push(completed);
            self.reset_staff_cursors();
            self.cur_bar_staves += 1;
        } else if let Some(v_num) = self.meta.voice_num(tok_id) {
            self.flush_pending_event();
            self.seg = (v_num as usize).saturating_sub(1);
            self.ensure_voice(self.seg);
            self.last_pitch_staff = None;
            self.cur_event_unpitched = false;
        } else if tok == "tup-open" {
            self.flush_pending_event();
            self.tup_mode = Some(TupMode::TupA);
            self.tup_a = 0;
            self.tup_n = 0;
            self.tup_combined_a = 0;
            self.tup_first_tok.clear();
        } else if matches!(tok.as_str(), "tuplet-stop" | "tup-close" | "tup-end") {
            self.flush_pending_event();
            self.ensure_voice(self.seg);
            if !self.vscales[self.seg].is_empty() {
                self.vscales[self.seg].pop();
            } else if !self.pend_tup_scales.is_empty() {
                self.pend_tup_scales.pop();
            }
        } else if let Some((a, b)) = parse_prefix_tuplet(&tok) {
            self.flush_pending_event();
            self.pend_tup_scales.push(b as f64 / a as f64);
        } else if tok == "chord" || tok == "<chord>" {
            self.flush_pending_event();
            self.in_chord = true;
        } else if matches!(
            tok.as_str(),
            "grace" | "grace-slash" | "grace-after" | "grace-after-slash"
        ) {
            self.flush_pending_event();
            self.in_grace = true;
        } else if matches!(
            tok.as_str(),
            "rest" | "rest-hidden" | "bar-rest" | "bar-rest-hidden"
        ) || tok.starts_with("mrep-")
        {
            self.flush_pending_event();
            self.cur_event_unpitched = false;
        } else if tok == "unpitched" {
            self.cur_event_unpitched = true;
            self.last_pitch_staff = None;
        } else if let Some(base_dur) = self.meta.dur_beats(tok_id) {
            let keep_chord = self.in_chord && self.pending_dur == 0.0;
            let keep_grace = self.in_grace && self.pending_dur == 0.0;
            self.flush_pending_event();
            self.drain_pending_tuplets();
            self.pending_base_dur = base_dur;
            self.pending_dots = 0;
            self.pending_dur = base_dur;
            self.in_chord = keep_chord;
            self.in_grace = keep_grace;
        } else if matches!(tok.as_str(), "dot" | "dot2" | "dot3") && self.pending_base_dur > 0.0 {
            self.pending_dots += match tok.as_str() {
                "dot2" => 2,
                "dot3" => 3,
                _ => 1,
            };
            self.pending_dur =
                self.pending_base_dur * (2.0 - 0.5f64.powi(self.pending_dots as i32));
        } else if let Some(semi) = self.meta.step_semitone(tok_id) {
            self.pending_step = Some(semi);
            self.pending_acc = 0;
            self.last_pitch_staff = None;
        } else if let (Some(acc), Some(_)) = (self.meta.acc_semitone(tok_id), self.pending_step) {
            self.pending_acc = acc;
        } else if let (Some(octv), Some(step_semi)) =
            (self.meta.octave_val(tok_id), self.pending_step)
        {
            let midi = 12 * (octv + 1) + step_semi + self.pending_acc;
            if !self.cur_event_unpitched && !self.perc_staves.contains(&st_idx) {
                self.cur_bar_pitches_by_staff
                    .entry(st_idx)
                    .or_default()
                    .push(midi);
                self.last_pitch_staff = Some(st_idx);
            } else {
                self.last_pitch_staff = None;
            }
            self.pending_step = None;
            self.pending_acc = 0;
            self.cur_event_unpitched = false;
        } else if tok == "nh-slash" {
            if let Some(lp_st) = self.last_pitch_staff {
                if let Some(arr) = self.cur_bar_pitches_by_staff.get_mut(&lp_st) {
                    arr.pop();
                }
            }
            self.last_pitch_staff = None;
            self.cur_event_unpitched = false;
        } else if let Some(delta) = self.meta.alter_semitone(tok_id) {
            if delta != 0 {
                if let Some(lp_st) = self.last_pitch_staff {
                    if let Some(arr) = self.cur_bar_pitches_by_staff.get_mut(&lp_st) {
                        if let Some(last_m) = arr.last_mut() {
                            *last_m += delta;
                        }
                    }
                }
            }
        } else {
            self.last_pitch_staff = None;
        }

        self.record_bar_tok(tok_id, logprob, margin, second_id);

        if should_snapshot_hdr && kv_len.is_some() {
            if self.in_leading_bar_header {
                self.reset_bar_buffers();
            }
            self.anchor =
                Some(self.snapshot_anchor(eff_kv, out_len, cache_position, evicted_total, tok_id));
        }

        let is_mid_barline = self.prev_non_txt_tok.as_deref() == Some("<bar-mid>");
        mark_non_txt(self, &tok);

        if tok == "<partial_bar>" && !is_mid_barline {
            self.cur_bar_has_pickup = true;
            self.flush_pending_event();
            return BarUpdateKind::BarClose;
        }
        if self.meta.is_bar_close(tok_id) && !is_mid_barline && !self.in_leading_bar_header {
            self.flush_pending_event();
            return BarUpdateKind::BarClose;
        }
        BarUpdateKind::Normal
    }

    pub fn compute_bar_errors(&mut self, bar_tok: &str) -> BarErrors {
        let mut all_staff_vcurs = self.cur_bar_completed_staff_vcurs.clone();
        all_staff_vcurs.push(self.extract_current_staff_vcurs());

        let mut meter_err = 0.0f64;
        let mut conflicting_staves = BTreeSet::new();
        if let Some(ts) = self.active_tsig {
            if ts > 0.0 {
                for (s, active_vcurs) in all_staff_vcurs.iter().enumerate() {
                    if active_vcurs.is_empty() {
                        continue;
                    }
                    let max_vc = active_vcurs.iter().copied().fold(0.0f64, f64::max);
                    if max_vc <= REMAINING_BEAT_EPS {
                        continue;
                    }
                    let is_exempt_underfill = self.cur_bar_has_pickup
                        || (self.total_bars == 0 && max_vc < ts - METER_ERR_EPS)
                        || (matches!(bar_tok, "bar-light-heavy" | "bar-heavy-heavy")
                            && max_vc < ts - METER_ERR_EPS);
                    let mut st_err = 0.0f64;
                    for &b in active_vcurs {
                        let diff = b - ts;
                        if diff > BEAT_DIFF_TOLERANCE
                            || (diff < -BEAT_DIFF_TOLERANCE && !is_exempt_underfill)
                        {
                            st_err += diff.abs();
                        }
                    }
                    if st_err > METER_ERR_EPS {
                        conflicting_staves.insert(s);
                        meter_err += st_err;
                    }
                }
            }
        }
        self.conflicting_staves = conflicting_staves.clone();

        let mut staff_err = 0.0f64;
        if !self.cur_bar_is_multirest {
            if let Some(exp) = self.expected_sys_staves {
                if self.cur_bar_staves != exp {
                    staff_err = (self.cur_bar_staves as f64 - exp as f64).abs();
                }
            }
        }

        let mut max_reg_jump = 0.0f64;
        for (&st_idx, plist) in &self.cur_bar_pitches_by_staff {
            if self.cur_bar_clef_changed.contains(&st_idx) || plist.len() < 2 {
                continue;
            }
            let Some(&prev_med) = self.prev_bar_median_midi_by_staff.get(&st_idx) else {
                continue;
            };
            let mut sorted = plist.clone();
            sorted.sort_unstable();
            let cur_med = sorted[sorted.len() >> 1];
            let jump = (cur_med - prev_med).abs() as f64;
            if jump > max_reg_jump {
                max_reg_jump = jump;
            }
        }

        BarErrors {
            meter_err,
            staff_err,
            max_reg_jump,
            n_staves: self.cur_bar_staves,
            conflicting_staves,
        }
    }

    pub fn evaluate_trigger_a(&mut self, bar_tok: &str) -> BarTriggerEvaluation {
        let errs = self.compute_bar_errors(bar_tok);
        let reason = if errs.meter_err > METER_ERR_EPS {
            Some(RewindReason::Meter)
        } else if errs.staff_err > 0.0 {
            Some(RewindReason::Staff)
        } else if errs.max_reg_jump >= self.cfg.register_jump_semitones as f64 {
            Some(RewindReason::Register)
        } else {
            None
        };
        BarTriggerEvaluation { reason, errs }
    }

    pub fn commit_bar_close(
        &mut self,
        bar_tok: &str,
        kv_len: Option<usize>,
        out_len: Option<usize>,
        cache_position: Option<usize>,
        evicted_total: usize,
        trigger_id: Option<u32>,
    ) {
        if !self.cur_bar_is_multirest
            && self.expected_sys_staves.is_none()
            && self.cur_bar_ids.len() > 1
        {
            self.expected_sys_staves = Some(self.cur_bar_staves);
        }
        for (&st_idx, plist) in &self.cur_bar_pitches_by_staff {
            if plist.len() >= 2 {
                let mut sorted = plist.clone();
                sorted.sort_unstable();
                self.prev_bar_median_midi_by_staff
                    .insert(st_idx, sorted[sorted.len() >> 1]);
            }
        }
        if self.cur_bar_is_multirest {
            self.consec_pure_rest_bars = 0;
        } else {
            let has_pitch = self
                .cur_bar_ids
                .iter()
                .any(|&id| self.meta.has_flag(id, FLAG_STEP | FLAG_UNPITCHED));
            let has_rest = self.cur_bar_ids.iter().any(|&id| self.meta.is_any_rest(id));
            if has_rest && !has_pitch {
                self.consec_pure_rest_bars += 1;
            } else {
                self.consec_pure_rest_bars = 0;
            }
        }
        if let Some(pair) = self.alt_tsig_pair {
            if bar_tok != "<partial_bar>" {
                self.alt_parity ^= 1;
                self.active_tsig = Some(if self.alt_parity == 0 { pair.0 } else { pair.1 });
            }
        }
        self.bar_idx += 1;
        self.cur_sys_bars += 1;
        self.total_bars += 1;
        self.reset_bar_buffers();
        if let (Some(kv), Some(tid)) = (kv_len, trigger_id) {
            self.anchor =
                Some(self.snapshot_anchor(kv, out_len, cache_position, evicted_total, tid));
        }
    }

    /// High-level stateful step emitting `MonitorStepResult` (`Continue`,
    /// `RewindTo`, `ForceBar`, `ForceSys`) for Wave 3 WASM / FFI integration.
    pub fn step(
        &mut self,
        tok_id: u32,
        kv_len: usize,
        out_len: Option<usize>,
        logprob: f64,
        margin: f64,
        second_id: i32,
    ) -> MonitorStepResult {
        let kind = self.update(
            tok_id,
            Some(kv_len),
            out_len,
            None,
            0,
            logprob,
            margin,
            second_id,
        );
        match kind {
            BarUpdateKind::Sys => {
                self.consec_loop_triggers = 0;
                MonitorStepResult::Continue
            }
            BarUpdateKind::BarClose => {
                let pre_bar_anchor = self.anchor.clone();
                let bar_tok = self.meta.token_str(tok_id).to_string();
                let eval = self.evaluate_trigger_a(&bar_tok);
                if let Some(reason) = eval.reason {
                    if self.cfg.enabled && self.rewinds_used < self.cfg.max_rewinds_per_page {
                        if let Some(target_anchor) = pre_bar_anchor {
                            self.rewinds_used += 1;
                            let ban_token_id = self.cur_bar_ids.first().copied();
                            let kv_pos = target_anchor.kv_len;
                            self.restore_anchor(&target_anchor);
                            self.anchor = Some(target_anchor);
                            return MonitorStepResult::RewindTo {
                                kv_pos,
                                reason,
                                ban_token_id,
                            };
                        }
                    }
                }
                self.commit_bar_close(&bar_tok, Some(kv_len), out_len, None, 0, Some(tok_id));
                if self.cfg.max_consec_rest_bars > 0
                    && self.consec_pure_rest_bars >= self.cfg.max_consec_rest_bars
                {
                    self.consec_loop_triggers += 1;
                    return MonitorStepResult::ForceSys;
                }
                let loop_res = detect_repetition_loop_with_meta(
                    &self.page_tokens,
                    &self.meta,
                    &RepetitionLoopOptions::default(),
                );
                if loop_res.detected {
                    self.consec_loop_triggers += 1;
                    if self.cfg.enabled
                        && self.loop_rewinds_used < self.cfg.max_loop_rewinds_per_page
                    {
                        if let Some(target_anchor) = pre_bar_anchor {
                            self.loop_rewinds_used += 1;
                            let ban_token_id = self.page_tokens.get(loop_res.cut_at).copied();
                            let kv_pos = target_anchor.kv_len;
                            self.restore_anchor(&target_anchor);
                            self.anchor = Some(target_anchor);
                            return MonitorStepResult::RewindTo {
                                kv_pos,
                                reason: RewindReason::RepetitionLoop,
                                ban_token_id,
                            };
                        }
                    }
                    return MonitorStepResult::ForceSys;
                }
                self.consec_loop_triggers = 0;
                MonitorStepResult::Continue
            }
            BarUpdateKind::Normal => {
                if !self.in_leading_bar_header && !self.in_text_span {
                    let eff_staves = self
                        .expected_sys_staves
                        .unwrap_or(self.cur_bar_staves)
                        .max(1);
                    let max_toks =
                        compute_dynamic_max_bar_toks(eff_staves, Some(self.cfg.max_bar_toks), None);
                    if self.cur_bar_ids.len() >= max_toks {
                        return MonitorStepResult::ForceBar;
                    }
                }
                MonitorStepResult::Continue
            }
        }
    }
}

/// Parse a compact tuplet opener (`tuplet-start-A<sep>N`, `tup-open-A<sep>N`,
/// or `tup-A<sep>N` where `<sep>` is `-`, `:`, or `/`) with strict positive-integer
/// validation (`a > 0 && n > 0`).
pub(crate) fn parse_compact_tuplet_prefix(tok: &str) -> Option<(u32, u32)> {
    let rest = tok
        .strip_prefix("tuplet-start-")
        .or_else(|| tok.strip_prefix("tup-open-"))
        .or_else(|| tok.strip_prefix("tup-"))?;
    let (a_s, b_s) = rest
        .split_once('-')
        .or_else(|| rest.split_once(':'))
        .or_else(|| rest.split_once('/'))?;
    let a = parse_ascii_uint(a_s)?;
    let b = parse_ascii_uint(b_s)?;
    if a > 0 && b > 0 {
        Some((a, b))
    } else {
        None
    }
}

fn parse_prefix_tuplet(tok: &str) -> Option<(i32, i32)> {
    let (a, b) = parse_compact_tuplet_prefix(tok)?;
    Some((i32::try_from(a).ok()?, i32::try_from(b).ok()?))
}

// ---------------------------------------------------------------------------
// Generational `u32` Handle Arena (`MonitorArena`)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct MonitorSlot {
    generation: u16,
    monitor: Option<BarAnchorMonitor>,
}

/// Generational `u32` handle arena for [`BarAnchorMonitor`] instances.
///
/// Handle layout matches the Wave 2 `fsa.rs` generational pattern:
/// `(generation as u32) << 16 | (index as u32)`, with `generation >= 1`
/// so handle `0` is permanently reserved as the invalid/null sentinel.
#[derive(Debug, Default)]
pub struct MonitorArena {
    slots: Vec<MonitorSlot>,
    free_list: Vec<u16>,
}

impl MonitorArena {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn pack(index: u16, generation: u16) -> u32 {
        ((generation as u32) << 16) | (index as u32)
    }

    #[inline]
    fn unpack(handle: u32) -> Option<(usize, u16)> {
        let generation = (handle >> 16) as u16;
        if generation == 0 {
            return None;
        }
        let index = (handle & 0xFFFF) as usize;
        Some((index, generation))
    }

    /// Insert a new [`BarAnchorMonitor`] and return its non-zero generational `u32` handle.
    /// Returns `0` if the 16-bit slot table is full.
    pub fn insert(&mut self, monitor: BarAnchorMonitor) -> u32 {
        if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            if slot.generation == 0 {
                slot.generation = 1;
            }
            slot.monitor = Some(monitor);
            return Self::pack(idx, slot.generation);
        }
        if self.slots.len() >= u16::MAX as usize {
            return 0;
        }
        let idx = self.slots.len() as u16;
        self.slots.push(MonitorSlot {
            generation: 1,
            monitor: Some(monitor),
        });
        Self::pack(idx, 1)
    }

    pub fn get(&self, handle: u32) -> Option<&BarAnchorMonitor> {
        let (idx, gen) = Self::unpack(handle)?;
        let slot = self.slots.get(idx)?;
        if slot.generation != gen {
            return None;
        }
        slot.monitor.as_ref()
    }

    pub fn get_mut(&mut self, handle: u32) -> Option<&mut BarAnchorMonitor> {
        let (idx, gen) = Self::unpack(handle)?;
        let slot = self.slots.get_mut(idx)?;
        if slot.generation != gen {
            return None;
        }
        slot.monitor.as_mut()
    }

    /// Remove and drop the monitor referenced by `handle`, bumping its slot generation.
    pub fn remove(&mut self, handle: u32) -> bool {
        let Some((idx, gen)) = Self::unpack(handle) else {
            return false;
        };
        let Some(slot) = self.slots.get_mut(idx) else {
            return false;
        };
        if slot.generation != gen || slot.monitor.is_none() {
            return false;
        }
        slot.monitor = None;
        slot.generation = slot.generation.wrapping_add(1);
        if slot.generation == 0 {
            slot.generation = 1;
        }
        self.free_list.push(idx as u16);
        true
    }

    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.monitor.is_some()).count()
    }
}

// ---------------------------------------------------------------------------
// Tests (100% of `contracts/decode_guards_rewind.json` + MonitorArena)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn standard_test_vocab() -> Vec<&'static str> {
        vec![
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<staff>",
            "<sep>",
            "<page>",
            "<bar-mid>",
            "<schema:full>",
            "<part>",
            "<part_name>",
            "<staff-def>",
            "<pickup>",
            "<partial_bar>",
            "<multirest>",
            "<slash-start>",
            "<slash-rhythm-start>",
            "<harm-open>",
            "<harm-close>",
            "<tempo-open>",
            "<tempo-close>",
            "<dir>",
            "<sys_lyr>",
            "</text_span>",
            "</score_meta>",
            "bar",
            "=",
            "bar-double",
            "bar-light-heavy",
            "bar-heavy-heavy",
            "bar-repeat-right",
            "bar-repeat-left",
            "bar-rest",
            "bar-rest-hidden",
            "rest",
            "rest-hidden",
            "unpitched",
            "nh-slash",
            "clef-G-2",
            "clef-F-4",
            "clef-p-2",
            "key+0",
            "time-4-4",
            "time-3-4",
            "time-6-8",
            "voice-1",
            "voice-2",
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
            "dot",
            "C",
            "D",
            "E",
            "F",
            "G",
            "A",
            "B",
            "2",
            "3",
            "4",
            "5",
            "6",
            "#",
            "b",
            "a1",
            "a-1",
            "mrep-1",
            "Fl",
            "Tpt",
        ]
    }

    fn run_monitor_case(
        meta: &VocabMeta,
        header: &[&str],
        committed_bars: &[Vec<&str>],
        eval_bar: &[&str],
    ) -> BarTriggerEvaluation {
        let mut mon = BarAnchorMonitor::new(meta.clone(), BarRewindConfig::default());
        let mut kv = 0usize;
        for &tok in header {
            kv += 1;
            let tid = meta.id_of(tok).expect(tok);
            mon.update(tid, Some(kv), Some(kv), None, 0, 0.0, f64::INFINITY, -1);
        }
        for bar in committed_bars {
            for &tok in bar {
                kv += 1;
                let tid = meta.id_of(tok).expect(tok);
                let ev = mon.update(tid, Some(kv), Some(kv), None, 0, 0.0, f64::INFINITY, -1);
                if ev == BarUpdateKind::BarClose {
                    mon.commit_bar_close(tok, Some(kv), Some(kv), None, 0, Some(tid));
                }
            }
        }
        let mut last_ev = BarUpdateKind::Normal;
        let mut last_tok = "";
        for &tok in eval_bar {
            kv += 1;
            let tid = meta.id_of(tok).expect(tok);
            last_ev = mon.update(tid, Some(kv), Some(kv), None, 0, 0.0, f64::INFINITY, -1);
            last_tok = tok;
        }
        assert_eq!(last_ev, BarUpdateKind::BarClose);
        mon.evaluate_trigger_a(last_tok)
    }

    #[test]
    fn vocab_meta_precomputes_bitflags_and_json_roundtrip() {
        let toks = standard_test_vocab();
        let json = serde_json::to_string(&toks).unwrap();
        let meta = VocabMeta::from_vocab_json(&json).unwrap();
        assert_eq!(meta.len(), toks.len());
        assert!(meta.is_bar_close(meta.id_of("bar").unwrap()));
        assert!(meta.is_bar_close(meta.id_of("=").unwrap()));
        assert!(meta.is_final_bar(meta.id_of("bar-light-heavy").unwrap()));
        assert!(meta.is_final_bar(meta.id_of("bar-heavy-heavy").unwrap()));
        assert!(!meta.is_final_bar(meta.id_of("bar").unwrap()));
        assert!(meta.is_step(meta.id_of("C").unwrap()));
        assert!(meta.is_duration(meta.id_of("quarter").unwrap()));
        assert!(meta.is_rest(meta.id_of("rest").unwrap()));
        assert!(meta.is_bar_rest(meta.id_of("bar-rest").unwrap()));
        assert!(meta.is_sys(meta.id_of("<sys>").unwrap()));
        assert!(meta.is_staff(meta.id_of("<staff>").unwrap()));
        assert!(meta.is_sep(meta.id_of("<sep>").unwrap()));
        assert!(meta.is_voice(meta.id_of("voice-1").unwrap()));
        assert!(meta.is_harm_open(meta.id_of("<harm-open>").unwrap()));
        assert!(meta.is_tempo_open(meta.id_of("<tempo-open>").unwrap()));
        assert!(meta.is_l3_open(meta.id_of("<dir>").unwrap()));
        assert!(meta.is_l3_open(meta.id_of("<sys_lyr>").unwrap()));
        assert!(meta.is_l3_close(meta.id_of("</text_span>").unwrap()));
    }

    #[test]
    fn contract_compute_dynamic_max_bar_toks_vectors() {
        let cases = [
            (1usize, None, 64usize),
            (2, None, 64),
            (4, None, 112),
            (14, None, 392),
            (24, None, 672),
            (14, Some(150), 150),
            (0, None, 64),
            (10, Some(0), 280),
        ];
        for (n_staves, explicit, expected) in cases {
            assert_eq!(
                compute_dynamic_max_bar_toks_with_override(n_staves, explicit),
                expected,
                "n_staves={n_staves} explicit={explicit:?}"
            );
        }
        assert_eq!(compute_dynamic_max_bar_toks(14, None, None), 392);
        assert_eq!(compute_dynamic_max_bar_toks(14, Some(500), Some(20)), 500);
    }

    #[test]
    fn contract_effective_max_bar_toks_vectors() {
        let cases = [
            (64usize, 1usize, 64usize),
            (64, 2, 96),
            (64, 4, 192),
            (64, 14, 672),
            (120, 2, 120),
        ];
        for (base, n_staves, expected) in cases {
            assert_eq!(effective_max_bar_toks(n_staves, true, base), expected);
        }
        assert_eq!(effective_max_bar_toks(2, false, 64), 64);
        assert_eq!(effective_max_bar_toks(4, false, 64), 112);
    }

    #[test]
    fn contract_is_barline_token_vectors() {
        let cases = [
            (Some("bar"), None, true),
            (Some("="), None, true),
            (Some("bar-light-heavy"), None, true),
            (Some("bar-repeat-right"), None, true),
            (Some("bar-double"), None, true),
            (Some("bar-rest"), None, false),
            (Some("bar-rest-hidden"), None, false),
            (Some("bar-repeat-left"), None, false),
            (Some("<bar-mid>"), None, false),
            (Some("bar"), Some("<bar-mid>"), false),
            (Some("bar-light-heavy"), Some("<bar-mid>"), false),
            (Some("quarter"), None, false),
            (Some(""), None, false),
            (None, None, false),
        ];
        for (tok, prev, expected) in cases {
            assert_eq!(
                is_barline_token(tok, prev),
                expected,
                "tok={tok:?} prev={prev:?}"
            );
        }
    }

    #[test]
    fn contract_should_suppress_early_eos_vectors_and_final_bar_unification() {
        let mut p = EarlyEosParams::new(1, Some(4.94));
        p.n_tokens = Some(20);
        p.safety_max_tokens = Some(3968);
        assert!(should_suppress_early_eos(&p));

        p.expected_sys_count = Some(1.89);
        assert!(should_suppress_early_eos(&p));

        p.emitted_systems = 5;
        p.expected_sys_count = Some(4.94);
        p.n_tokens = Some(200);
        assert!(!should_suppress_early_eos(&p));

        p.emitted_systems = 1;
        p.n_tokens = Some(20);
        p.is_negative_control = true;
        assert!(!should_suppress_early_eos(&p));

        p.is_negative_control = false;
        p.expected_sys_count = Some(0.49);
        assert!(!should_suppress_early_eos(&p));

        p.expected_sys_count = Some(1.2);
        assert!(!should_suppress_early_eos(&p));

        p.expected_sys_count = Some(4.94);
        p.n_tokens = Some(3968);
        assert!(!should_suppress_early_eos(&p));

        // When expected_sys_count is known (>= 2) and emitted_systems < target_sys,
        // ended_with_final_bar does NOT waive early-EOS suppression (suppress_after_final_bar_when_short_of_expected).
        p.n_tokens = Some(20);
        p.ended_with_final_bar = true;
        assert!(should_suppress_early_eos(&p));

        p.ended_with_final_bar = false;
        let heavy_heavy = ["voice-1", "whole", "C", "4", "bar-heavy-heavy"];
        p.tokens = Some(&heavy_heavy);
        assert!(should_suppress_early_eos(&p));

        let mid_bar_heavy = ["voice-1", "whole", "C", "4", "<bar-mid>", "bar-heavy-heavy"];
        p.tokens = Some(&mid_bar_heavy);
        assert!(should_suppress_early_eos(&p));

        // Once emitted_systems reaches target_sys, final bar allows EOS.
        p.emitted_systems = 5;
        p.ended_with_final_bar = true;
        p.tokens = None;
        assert!(!should_suppress_early_eos(&p));
    }

    #[test]
    fn contract_should_enter_text_mode_vectors() {
        assert!(should_enter_text_mode(Some(0.75), 0.75));
        assert!(should_enter_text_mode(Some(0.95), 0.75));
        assert!(!should_enter_text_mode(Some(0.749), 0.75));
        assert!(!should_enter_text_mode(Some(0.0), 0.75));
        assert!(!should_enter_text_mode(None, 0.75));
    }

    #[test]
    fn contract_remaining_beat_forbidden_ids_vectors() {
        let meta = VocabMeta::from_tokens(&standard_test_vocab());
        for mode in [
            MsMode::Chord,
            MsMode::Grace,
            MsMode::Rest,
            MsMode::Unpitched,
        ] {
            assert!(remaining_beat_forbidden_ids(Some(0.0), &meta, mode).is_empty());
        }

        let forb_one = remaining_beat_forbidden_ids(Some(1.0), &meta, MsMode::Bound);
        let forb_one_toks: BTreeSet<&str> = forb_one.iter().map(|&id| meta.token_str(id)).collect();
        let exp_one: BTreeSet<&str> = ["maxima", "longa", "breve", "whole", "half"]
            .into_iter()
            .collect();
        assert_eq!(forb_one_toks, exp_one);

        let forb_tiny = remaining_beat_forbidden_ids(Some(0.01), &meta, MsMode::Bound);
        let forb_tiny_toks: BTreeSet<&str> =
            forb_tiny.iter().map(|&id| meta.token_str(id)).collect();
        let exp_tiny: BTreeSet<&str> = [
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
            "rest",
            "rest-hidden",
            "unpitched",
        ]
        .into_iter()
        .collect();
        assert_eq!(forb_tiny_toks, exp_tiny);
    }

    #[test]
    fn contract_bar_anchor_monitor_vectors() {
        let meta = VocabMeta::from_tokens(&standard_test_vocab());

        // 1. clean_4_4_bar
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
            ],
            &[],
            &[
                "voice-1", "quarter", "C", "4", "quarter", "D", "4", "quarter", "E", "4",
                "quarter", "F", "4", "bar",
            ],
        );
        assert_eq!(ev.reason, None);
        assert_eq!(ev.errs.meter_err, 0.0);
        assert_eq!(ev.errs.staff_err, 0.0);
        assert_eq!(ev.errs.max_reg_jump, 0.0);

        // 2. meter_overflow_4_4
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
            ],
            &[],
            &["voice-1", "whole", "C", "4", "quarter", "D", "4", "bar"],
        );
        assert_eq!(ev.reason, Some(RewindReason::Meter));
        assert!((ev.errs.meter_err - 1.0).abs() < 1e-6);

        // 3. pickup_underfill_exempt
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
            ],
            &[],
            &["<pickup>", "voice-1", "quarter", "C", "4", "bar"],
        );
        assert_eq!(ev.reason, None);
        assert_eq!(ev.errs.meter_err, 0.0);

        // 4. within_sys_staff_mismatch
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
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
            ],
            &[vec![
                "voice-1", "whole", "C", "4", "<staff>", "voice-1", "whole", "C", "3", "bar",
            ]],
            &["voice-1", "whole", "D", "4", "bar"],
        );
        assert_eq!(ev.reason, Some(RewindReason::Staff));
        assert!((ev.errs.staff_err - 1.0).abs() < 1e-6);

        // 5. register_jump_ge_24
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
            ],
            &[vec!["voice-1", "half", "C", "4", "half", "D", "4", "bar"]],
            &["voice-1", "half", "C", "6", "half", "D", "6", "bar"],
        );
        assert_eq!(ev.reason, Some(RewindReason::Register));
        assert!((ev.errs.max_reg_jump - 24.0).abs() < 1e-6);

        // 6. register_jump_clef_change_exempt
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
            ],
            &[vec!["voice-1", "half", "C", "4", "half", "D", "4", "bar"]],
            &[
                "clef-F-4", "voice-1", "half", "C", "2", "half", "D", "2", "bar",
            ],
        );
        assert_eq!(ev.reason, None);
        assert_eq!(ev.errs.max_reg_jump, 0.0);

        // 7. nh_slash_dummy_pitch_never_poisons_register
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
            ],
            &[vec![
                "voice-1",
                "unpitched",
                "quarter",
                "B",
                "4",
                "nh-slash",
                "unpitched",
                "quarter",
                "B",
                "4",
                "nh-slash",
                "unpitched",
                "quarter",
                "B",
                "4",
                "nh-slash",
                "unpitched",
                "quarter",
                "B",
                "4",
                "nh-slash",
                "bar",
            ]],
            &[
                "voice-1", "quarter", "C", "2", "quarter", "D", "2", "quarter", "E", "2",
                "quarter", "F", "2", "bar",
            ],
        );
        assert_eq!(ev.reason, None);
        assert_eq!(ev.errs.max_reg_jump, 0.0);

        // 8. multirest_staff_count_exempt
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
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
            ],
            &[vec![
                "voice-1", "whole", "C", "4", "<staff>", "voice-1", "whole", "C", "3", "bar",
            ]],
            &["<multirest>", "bar-rest", "bar"],
        );
        assert_eq!(ev.reason, None);
        assert_eq!(ev.errs.staff_err, 0.0);

        // 9. bar_mid_ignored_for_bar_close
        let ev = run_monitor_case(
            &meta,
            &[
                "<bos>",
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "clef-G-2",
                "key+0",
                "time-4-4",
            ],
            &[],
            &[
                "voice-1",
                "half",
                "C",
                "4",
                "<bar-mid>",
                "bar-double",
                "half",
                "D",
                "4",
                "bar",
            ],
        );
        assert_eq!(ev.reason, None);
        assert_eq!(ev.errs.meter_err, 0.0);
    }

    #[test]
    fn contract_evaluate_rewind_gate_vectors() {
        let meta = VocabMeta::from_tokens(&standard_test_vocab());
        let cfg = BarRewindConfig::default();
        let ids =
            |toks: &[&str]| -> Vec<u32> { toks.iter().map(|t| meta.id_of(t).unwrap()).collect() };

        // 1. accept_within_max_lp_drop
        let failed = ids(&["voice-1", "whole", "C", "4", "quarter", "D", "4", "bar"]);
        let cand_toks = ids(&["voice-1", "whole", "C", "4", "bar"]);
        let res1 = evaluate_rewind_gate(
            &RewindGateInput {
                failed_tokens: &failed,
                failed_raw_lp: -1.0,
                failed_errs: &BarErrors {
                    meter_err: 1.0,
                    ..Default::default()
                },
                candidates: &[RewindCandidate {
                    tokens: &cand_toks,
                    raw_lp: -1.5,
                    errs: BarErrors::default(),
                }],
                sys_idx: 0,
                bar_idx: 0,
                total_bars: 0,
            },
            &meta,
            &cfg,
        );
        assert!(res1.accepted);
        assert_eq!(res1.tokens, cand_toks);

        // 2. reject_lp_drop_exceeded_flags_printed_meter_mismatch
        let res2 = evaluate_rewind_gate(
            &RewindGateInput {
                failed_tokens: &failed,
                failed_raw_lp: -1.0,
                failed_errs: &BarErrors {
                    meter_err: 1.0,
                    ..Default::default()
                },
                candidates: &[RewindCandidate {
                    tokens: &cand_toks,
                    raw_lp: -3.0,
                    errs: BarErrors::default(),
                }],
                sys_idx: 0,
                bar_idx: 0,
                total_bars: 0,
            },
            &meta,
            &cfg,
        );
        assert!(!res2.accepted);
        assert_eq!(res2.flagged_measures.len(), 1);
        assert_eq!(
            res2.flagged_measures[0].flags,
            vec!["printed_meter_mismatch".to_string()]
        );

        // 3. reject_bar_rest_to_pitched_above_1_0_lp_drop
        let failed_rest = ids(&["bar-rest", "bar"]);
        let res3 = evaluate_rewind_gate(
            &RewindGateInput {
                failed_tokens: &failed_rest,
                failed_raw_lp: -1.0,
                failed_errs: &BarErrors::default(),
                candidates: &[RewindCandidate {
                    tokens: &cand_toks,
                    raw_lp: -2.2,
                    errs: BarErrors::default(),
                }],
                sys_idx: 0,
                bar_idx: 0,
                total_bars: 0,
            },
            &meta,
            &cfg,
        );
        assert!(!res3.accepted);
    }

    #[test]
    fn contract_repetition_loop_and_rhythm_skeleton_vectors() {
        let meta = VocabMeta::from_tokens(&standard_test_vocab());
        let id = |t: &str| meta.id_of(t).unwrap();

        // period1_23_tokens_safe & period1_24_tokens_detected
        let seq23 = vec![id("quarter"); 23];
        assert!(!detect_repetition_loop(&seq23, None, None).detected);
        let seq24 = vec![id("quarter"); 24];
        let r24 = detect_repetition_loop(&seq24, None, None);
        assert!(r24.detected);
        assert_eq!(r24.period, 1);

        // big_band_24_staff_8_bars_bar_rest_and_nh_slash_safe
        let mut bb: Vec<u32> = Vec::new();
        for _ in 0..24 {
            bb.extend([id("<part>"), id("<staff-def>"), id("clef-G-2")]);
        }
        for _ in 0..8 {
            for s in 0..24 {
                if s > 0 {
                    bb.push(id("<staff>"));
                }
                if s == 23 {
                    bb.extend([
                        id("unpitched"),
                        id("quarter"),
                        id("B"),
                        id("4"),
                        id("nh-slash"),
                    ]);
                } else {
                    bb.push(id("bar-rest"));
                }
            }
            bb.push(id("bar"));
        }
        assert!(
            !detect_repetition_loop_with_meta(&bb, &meta, &RepetitionLoopOptions::default())
                .detected
        );

        // single_staff_16_bar_nh_slash_comping_safe vs 36_bar_runaway_detected
        let mut slash16 = vec![id("<part>"), id("<staff-def>"), id("clef-G-2")];
        for _ in 0..16 {
            slash16.extend([id("unpitched"), id("quarter"), id("nh-slash"), id("bar")]);
        }
        assert!(
            !detect_repetition_loop_with_meta(&slash16, &meta, &RepetitionLoopOptions::default())
                .detected
        );
        let mut slash36 = vec![id("<part>"), id("<staff-def>"), id("clef-G-2")];
        for _ in 0..36 {
            slash36.extend([id("unpitched"), id("quarter"), id("nh-slash"), id("bar")]);
        }
        assert!(
            detect_repetition_loop_with_meta(&slash36, &meta, &RepetitionLoopOptions::default())
                .detected
        );

        // multi_staff_52_bar_rest_staves_safe vs 66_bar_rest_staves_runaway_detected
        let mut ms52 = Vec::new();
        for _ in 0..15 {
            ms52.extend([id("<part>"), id("<staff-def>")]);
        }
        for _ in 0..52 {
            ms52.extend([id("<staff>"), id("bar-rest")]);
        }
        assert!(
            !detect_repetition_loop_with_meta(&ms52, &meta, &RepetitionLoopOptions::default())
                .detected
        );
        let mut ms66 = Vec::new();
        for _ in 0..15 {
            ms66.extend([id("<part>"), id("<staff-def>")]);
        }
        for _ in 0..66 {
            ms66.extend([id("<staff>"), id("bar-rest")]);
        }
        let rms66 =
            detect_repetition_loop_with_meta(&ms66, &meta, &RepetitionLoopOptions::default());
        assert!(rms66.detected);
        assert_eq!(rms66.period, 2);

        // rhythm_skeleton_9_desc_bars_safe vs rhythm_skeleton_12_desc_bars_detected
        let steps_cycle = ["C", "D", "E", "F", "G", "A", "B"];
        let build_desc_bars = |n_bars: usize| -> Vec<u32> {
            let mut v = vec![
                id("<bos>"),
                id("<part>"),
                id("<staff-def>"),
                id("clef-G-2"),
                id("time-4-4"),
            ];
            for b in 0..n_bars {
                v.push(id("voice-1"));
                for j in 0..4 {
                    let dia = 35i32 - (b as i32 + j);
                    let oct_str = match dia.div_euclid(7) {
                        2 => "2",
                        3 => "3",
                        4 => "4",
                        5 => "5",
                        _ => "6",
                    };
                    let s = steps_cycle[dia.rem_euclid(7) as usize];
                    v.extend([id("quarter"), id(s), id(oct_str)]);
                }
                v.push(id("bar"));
            }
            v
        };
        assert!(!detect_rhythm_skeleton_bar_loop(&build_desc_bars(9), &meta, 10).detected);
        assert!(detect_rhythm_skeleton_bar_loop(&build_desc_bars(12), &meta, 10).detected);
    }

    #[test]
    fn bar_anchor_monitor_step_and_arena_lifecycle() {
        let meta = VocabMeta::from_tokens(&standard_test_vocab());
        let id = |t: &str| meta.id_of(t).unwrap();

        let mut cfg = BarRewindConfig {
            enabled: true,
            max_rewinds_per_page: 2,
            max_bar_toks: 12,
            max_consec_rest_bars: 3,
            ..Default::default()
        };
        let mut mon = BarAnchorMonitor::new(meta.clone(), cfg.clone());
        let mut arena = MonitorArena::new();
        let h1 = arena.insert(mon.clone());
        assert_ne!(h1, 0);
        assert_eq!(arena.active_count(), 1);

        // Drive header + 1 overflow bar via arena handle -> RewindTo
        let m = arena.get_mut(h1).unwrap();
        let header = [
            "<bos>",
            "<schema:full>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
        ];
        let mut kv = 0usize;
        for t in header {
            kv += 1;
            assert_eq!(
                m.step(id(t), kv, Some(kv), 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        let anchor_kv = kv;
        let bad_bar = ["voice-1", "whole", "C", "4", "quarter", "D", "4"];
        for t in bad_bar {
            kv += 1;
            assert_eq!(
                m.step(id(t), kv, Some(kv), 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        kv += 1;
        let res = m.step(id("bar"), kv, Some(kv), 0.0, f64::INFINITY, -1);
        assert_eq!(
            res,
            MonitorStepResult::RewindTo {
                kv_pos: anchor_kv,
                reason: RewindReason::Meter,
                ban_token_id: Some(id("voice-1")),
            }
        );
        let snap = m.anchor.clone().unwrap();
        m.restore_anchor(&snap);
        assert_eq!(m.rewinds_used, 1);

        // Generational handle invalidation on remove/re-insert
        assert!(arena.remove(h1));
        assert!(arena.get(h1).is_none());
        assert!(!arena.remove(h1));
        let h2 = arena.insert(BarAnchorMonitor::new(meta.clone(), cfg.clone()));
        assert_ne!(h2, h1);
        assert!(arena.get(h1).is_none());
        assert!(arena.get(h2).is_some());

        // ForceBar on runaway mid-bar token count & ForceSys on consecutive rest bars
        cfg.enabled = false;
        cfg.max_bar_toks = 64;
        mon = BarAnchorMonitor::new(meta.clone(), cfg);
        for (i, t) in ["<bos>", "<part>", "<staff-def>", "clef-G-2", "time-4-4"]
            .iter()
            .enumerate()
        {
            mon.step(id(t), i + 1, None, 0.0, f64::INFINITY, -1);
        }
        assert_eq!(
            mon.step(id("voice-1"), 6, None, 0.0, f64::INFINITY, -1),
            MonitorStepResult::Continue
        );
        // Trigger ForceBar when cur_bar_ids reaches dynamic max_bar_toks (64 for 1 staff).
        for k in 0..63 {
            let expected = if k == 62 {
                MonitorStepResult::ForceBar
            } else {
                MonitorStepResult::Continue
            };
            assert_eq!(
                mon.step(id("quarter"), 7 + k, None, 0.0, f64::INFINITY, -1),
                expected
            );
        }

        // Consecutive pure-rest bars -> ForceSys at 3rd bar
        let mut mon_rest = BarAnchorMonitor::new(
            meta.clone(),
            BarRewindConfig {
                max_consec_rest_bars: 3,
                ..Default::default()
            },
        );
        for (i, t) in ["<bos>", "<part>", "<staff-def>", "clef-G-2", "time-4-4"]
            .iter()
            .enumerate()
        {
            mon_rest.step(id(t), i + 1, None, 0.0, f64::INFINITY, -1);
        }
        for b in 0..3 {
            mon_rest.step(id("bar-rest"), 10 + b * 2, None, 0.0, f64::INFINITY, -1);
            let step_res = mon_rest.step(id("bar"), 11 + b * 2, None, 0.0, f64::INFINITY, -1);
            if b < 2 {
                assert_eq!(step_res, MonitorStepResult::Continue);
            } else {
                assert_eq!(step_res, MonitorStepResult::ForceSys);
            }
        }
    }

    #[test]
    fn bar_anchor_monitor_step_restores_pre_bar_anchor_on_trigger_a_and_repetition_loop() {
        let vocab: Vec<String> = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "time-4-4",
            "voice-1",
            "whole",
            "quarter",
            "half",
            "C",
            "D",
            "E",
            "F",
            "4",
            "bar",
            "bar-rest",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let meta = VocabMeta::from_tokens(&vocab);
        let id = |tok: &str| -> u32 { vocab.iter().position(|t| t == tok).unwrap() as u32 };

        // 1. Trigger-A (Meter) rewind: retrying a valid bar immediately via step() must succeed
        // without carrying over failed bar beats or tokens.
        let mut mon = BarAnchorMonitor::new(
            meta.clone(),
            BarRewindConfig {
                enabled: true,
                max_rewinds_per_page: 3,
                max_loop_rewinds_per_page: 3,
                ..Default::default()
            },
        );
        let mut kv = 0usize;
        for t in ["<bos>", "<part>", "<staff-def>", "clef-G-2", "time-4-4"] {
            kv += 1;
            assert_eq!(
                mon.step(id(t), kv, Some(kv), 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        let anchor_kv = kv;
        // Failed bar 1: 5 beats in 4/4 -> Trigger-A Meter rewind
        for t in ["voice-1", "whole", "C", "4", "quarter", "D", "4"] {
            kv += 1;
            assert_eq!(
                mon.step(id(t), kv, Some(kv), 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        kv += 1;
        assert_eq!(
            mon.step(id("bar"), kv, Some(kv), 0.0, f64::INFINITY, -1),
            MonitorStepResult::RewindTo {
                kv_pos: anchor_kv,
                reason: RewindReason::Meter,
                ban_token_id: Some(id("voice-1")),
            }
        );
        assert!(mon.cur_bar_ids.is_empty());
        assert_eq!(mon.page_tokens.len(), anchor_kv);

        // Immediately retry bar 1 from anchor_kv with a valid 4/4 bar (without manual restore_anchor):
        kv = anchor_kv;
        for t in ["voice-1", "whole", "C", "4", "bar"] {
            kv += 1;
            assert_eq!(
                mon.step(id(t), kv, Some(kv), 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        assert_eq!(mon.total_bars, 1);

        // 2. RepetitionLoop rewind: must rewind to pre_bar_anchor (strictly < cur kv_len),
        // not 0 tokens, and allow continuing with a non-looping bar.
        let mut loop_mon = BarAnchorMonitor::new(
            meta,
            BarRewindConfig {
                enabled: true,
                max_rewinds_per_page: 3,
                max_loop_rewinds_per_page: 3,
                ..Default::default()
            },
        );
        let mut lkv = 0usize;
        for t in ["<bos>", "<part>", "<staff-def>", "clef-G-2", "time-4-4"] {
            lkv += 1;
            assert_eq!(
                loop_mon.step(id(t), lkv, Some(lkv), 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        // Emit 6 valid identical bars ("voice-1 half C 4 half D 4 bar" = 8 toks, p=8 -> min_reps=6,
        // requires min_reps + 1 = 7 copies) so the 7th bar triggers RepetitionLoop.
        let mut pre_7th_anchor_kv = lkv;
        for b in 0..7 {
            pre_7th_anchor_kv = lkv;
            for t in ["voice-1", "half", "C", "4", "half", "D", "4"] {
                lkv += 1;
                assert_eq!(
                    loop_mon.step(id(t), lkv, Some(lkv), 0.0, f64::INFINITY, -1),
                    MonitorStepResult::Continue
                );
            }
            lkv += 1;
            let res = loop_mon.step(id("bar"), lkv, Some(lkv), 0.0, f64::INFINITY, -1);
            if b < 6 {
                assert_eq!(res, MonitorStepResult::Continue);
            } else {
                match res {
                    MonitorStepResult::RewindTo { kv_pos, reason, .. } => {
                        assert_eq!(reason, RewindReason::RepetitionLoop);
                        assert_eq!(kv_pos, pre_7th_anchor_kv);
                        assert!(kv_pos < lkv);
                    }
                    other => panic!("expected RepetitionLoop RewindTo, got {other:?}"),
                }
            }
        }
        assert_eq!(loop_mon.loop_rewinds_used, 1);
        assert_eq!(loop_mon.total_bars, 6);
        assert_eq!(loop_mon.page_tokens.len(), pre_7th_anchor_kv);

        // Retry 7th bar with distinct rhythm/pitch -> should commit cleanly
        let mut retry_kv = pre_7th_anchor_kv;
        for t in ["voice-1", "half", "E", "4", "half", "F", "4", "bar"] {
            retry_kv += 1;
            assert_eq!(
                loop_mon.step(id(t), retry_kv, Some(retry_kv), 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        assert_eq!(loop_mon.total_bars, 7);
    }

    #[test]
    fn snapshot_anchor_out_len_defaults_to_page_tokens_len_not_kv_len_and_finite_meter_err() {
        let vocab: Vec<String> = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "time-4-4",
            "whole",
            "half",
            "quarter",
            "C",
            "4",
            "D",
            "4",
            "bar",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let meta = VocabMeta::from_tokens(&vocab);
        let id = |tok: &str| -> u32 { vocab.iter().position(|t| t == tok).unwrap() as u32 };
        let mut mon = BarAnchorMonitor::new(
            meta.clone(),
            BarRewindConfig {
                enabled: true,
                max_rewinds_per_page: 3,
                ..Default::default()
            },
        );
        // Simulate 500 encoder prefix KV tokens with out_len = None.
        let enc_prefix = 500usize;
        for (i, t) in ["<bos>", "<part>", "<staff-def>", "clef-G-2", "time-4-4"]
            .iter()
            .enumerate()
        {
            assert_eq!(
                mon.step(id(t), enc_prefix + i + 1, None, 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        assert_eq!(mon.page_tokens.len(), 5);
        assert_eq!(mon.anchor.as_ref().unwrap().out_len, 5);
        // Emit overfull 5/4 bar in 4/4 -> rewind must truncate page_tokens back to 5 (not stay at 11!)
        for (i, t) in ["whole", "C", "4", "quarter", "D", "4"].iter().enumerate() {
            assert_eq!(
                mon.step(id(t), enc_prefix + 5 + i + 1, None, 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        let res = mon.step(id("bar"), enc_prefix + 12, None, 0.0, f64::INFINITY, -1);
        assert!(matches!(
            res,
            MonitorStepResult::RewindTo { kv_pos: 505, .. }
        ));
        assert_eq!(mon.page_tokens.len(), 5);

        // Non-finite / overflowing meter_err must still serialize as a finite JSON number.
        let failed_errs = BarErrors {
            meter_err: f64::INFINITY,
            ..Default::default()
        };
        let gate = evaluate_rewind_gate(
            &RewindGateInput {
                failed_tokens: &[1],
                failed_raw_lp: -1.0,
                failed_errs: &failed_errs,
                candidates: &[],
                sys_idx: 0,
                bar_idx: 0,
                total_bars: 0,
            },
            &meta,
            &BarRewindConfig::default(),
        );
        assert_eq!(gate.flagged_measures.len(), 1);
        assert!(gate.flagged_measures[0].meter_err.is_finite());
        let json_str = serde_json::to_string(&gate.flagged_measures[0]).unwrap();
        assert!(!json_str.contains("null"), "unexpected null in {json_str}");
    }

    #[test]
    fn score_meta_preserves_leading_bar_header_and_snapshots_on_close() {
        let vocab: Vec<String> = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<schema:full>",
            "<score_meta>",
            "</score_meta>",
            "Symphony",
            "<part>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "quarter",
            "C",
            "4",
            "bar",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let meta = VocabMeta::from_tokens(&vocab);
        let id = |tok: &str| -> u32 { vocab.iter().position(|t| t == tok).unwrap() as u32 };
        let mut mon = BarAnchorMonitor::new(meta, BarRewindConfig::default());

        assert_eq!(
            mon.step(id("<bos>"), 1, None, 0.0, f64::INFINITY, -1),
            MonitorStepResult::Continue
        );
        assert_eq!(
            mon.step(id("<schema:full>"), 2, None, 0.0, f64::INFINITY, -1),
            MonitorStepResult::Continue
        );
        assert!(mon.in_leading_bar_header);

        // Entering <score_meta> and consuming arbitrary payload (even pitch/dir tokens)
        // must keep in_leading_bar_header = true without leaking into cur_bar_pitches.
        for (i, t) in ["<score_meta>", "Symphony", "C", "4"].iter().enumerate() {
            assert_eq!(
                mon.step(id(t), 3 + i, None, 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
            assert!(mon.in_leading_bar_header, "cleared early on {t}");
            assert!(mon.cur_bar_pitches_by_staff.is_empty());
        }

        // Closing </score_meta> snapshots anchor and stays in_leading_bar_header.
        assert_eq!(
            mon.step(id("</score_meta>"), 7, None, 0.0, f64::INFINITY, -1),
            MonitorStepResult::Continue
        );
        assert!(mon.in_leading_bar_header);
        assert_eq!(mon.anchor.as_ref().unwrap().kv_len, 7);

        // Header clef/key/time remain part of leading header and advance the anchor.
        for (i, t) in ["<part>", "<staff-def>", "clef-G-2", "key+0", "time-4-4"]
            .iter()
            .enumerate()
        {
            assert_eq!(
                mon.step(id(t), 8 + i, None, 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
            assert!(mon.in_leading_bar_header);
        }
        assert_eq!(mon.anchor.as_ref().unwrap().kv_len, 12);

        // First body event clears in_leading_bar_header.
        assert_eq!(
            mon.step(id("quarter"), 13, None, 0.0, f64::INFINITY, -1),
            MonitorStepResult::Continue
        );
        assert!(!mon.in_leading_bar_header);
    }

    #[test]
    fn bar_anchor_monitor_l3_close_txt_and_restore_anchor_state() {
        let vocab: Vec<String> = [
            "<bos>",
            "<schema:full>",
            "<part>",
            "<part_name>",
            "<staff-def>",
            "<dir>",
            "</txt>",
            "Flute",
            "clef-G-2",
            "clef-p-1",
            "key+0",
            "time-3-4",
            "time-4-4",
            "bar-rest",
            "quarter",
            "C",
            "4",
            "bar",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let meta = VocabMeta::from_tokens(&vocab);
        let id = |tok: &str| -> u32 { vocab.iter().position(|t| t == tok).unwrap() as u32 };
        let mut mon = BarAnchorMonitor::new(meta, BarRewindConfig::default());

        for (i, t) in [
            "<bos>",
            "<schema:full>",
            "<part>",
            "<part_name>",
            "Flute",
            "</txt>",
            "<staff-def>",
            "clef-G-2",
            "key+0",
            "time-4-4",
        ]
        .iter()
        .enumerate()
        {
            assert_eq!(
                mon.step(id(t), i + 1, None, 0.0, f64::INFINITY, -1),
                MonitorStepResult::Continue
            );
        }
        assert!(mon.in_leading_bar_header);

        // Text span closed with </txt> in body
        mon.step(id("<dir>"), 11, None, 0.0, f64::INFINITY, -1);
        assert!(mon.in_text_span);
        mon.step(id("</txt>"), 12, None, 0.0, f64::INFINITY, -1);
        assert!(!mon.in_text_span);

        // Bar 1 completes cleanly -> snapshot anchor
        for (i, t) in [
            "quarter", "C", "4", "quarter", "C", "4", "quarter", "C", "4", "quarter", "C", "4",
            "bar",
        ]
        .iter()
        .enumerate()
        {
            mon.step(id(t), 13 + i, None, 0.0, f64::INFINITY, -1);
        }
        let anchor = mon.anchor.clone().expect("bar close anchor");
        assert_eq!(anchor.cur_sys_bars, 1);
        assert_eq!(anchor.consec_pure_rest_bars, 0);
        assert!(anchor.perc_staves.is_empty());
        assert!(!anchor.last_was_time);

        // Mutate state in subsequent bars (pure rest bar + perc clef + time-3-4) then restore_anchor
        mon.step(id("bar-rest"), 26, None, 0.0, f64::INFINITY, -1);
        mon.step(id("bar"), 27, None, 0.0, f64::INFINITY, -1);
        mon.step(id("clef-p-1"), 28, None, 0.0, f64::INFINITY, -1);
        mon.step(id("time-3-4"), 29, None, 0.0, f64::INFINITY, -1);
        assert_eq!(mon.cur_sys_bars, 2);
        assert_eq!(mon.consec_pure_rest_bars, 1);
        assert!(mon.perc_staves.contains(&0));
        assert!(mon.last_was_time);

        mon.restore_anchor(&anchor);
        assert_eq!(mon.cur_sys_bars, 1);
        assert_eq!(mon.consec_pure_rest_bars, 0);
        assert!(mon.perc_staves.is_empty());
        assert!(!mon.last_was_time);
    }

    #[test]
    fn parse_prefix_tuplet_accepts_dash_colon_and_slash() {
        assert_eq!(parse_prefix_tuplet("tuplet-start-3-2"), Some((3, 2)));
        assert_eq!(parse_prefix_tuplet("tuplet-start-3:2"), Some((3, 2)));
        assert_eq!(parse_prefix_tuplet("tuplet-start-3/2"), Some((3, 2)));
        assert_eq!(parse_prefix_tuplet("tup-open-5:4"), Some((5, 4)));
        assert_eq!(parse_prefix_tuplet("tup-open-5-4"), Some((5, 4)));
        assert_eq!(parse_prefix_tuplet("tup-open-3/2"), Some((3, 2)));
        assert_eq!(parse_prefix_tuplet("tup-7:4"), Some((7, 4)));
        assert_eq!(parse_prefix_tuplet("tup-7-4"), Some((7, 4)));
        assert_eq!(parse_prefix_tuplet("tup-3/2"), Some((3, 2)));
        assert_eq!(parse_prefix_tuplet("tup-0:2"), None);
        assert_eq!(parse_prefix_tuplet("tup-open-0:2"), None);
        assert_eq!(parse_prefix_tuplet("tup-open-3:0"), None);
        assert_eq!(parse_prefix_tuplet("tup-open-bad"), None);
        assert_eq!(parse_prefix_tuplet("tup-3:2:1"), None);
    }
}
