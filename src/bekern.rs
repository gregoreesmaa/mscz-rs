//! Canonical `bekern+` symbolic notation token encoder.
//!
//! Semantic encoding: one token per duration/step/octave/
//! accidental/dot, then slur/modifier marks, then tie marks;
//! `rest` + duration + dots (+ modifiers) for rests, `bar` (or a
//! `bar-*-*` variant) after each measure's events, per-staff
//! `clef-*-*` / `key-*` / `time-*-*-*` headers up front plus mid-stream
//! changes at any measure start (or mid-measure voice cursor).
//! Measure dynamics (`dyn-*`), hairpins (`hairpin-*-start|stop`) and an
//! opening repeat (`bar-repeat-left`) ride at measure scope. Events sort
//! canonically by (measure, staff, voice, onset, grace-first, midi) so
//! every measure emits voice segments in a single strictly monotonic
//! `voice-1`, `voice-2`, ... sequence; chord tones are
//! full note tokens each (no spine markers in v1). Grace notes emit
//! their duration + pitch (zero advance on decode); only grace rests are
//! un-notatable and skipped (counted). Tuplet members carry written
//! durations inside `tuplet-start-A-N` ... `tuplet-stop` spans.
//! Genuinely untypeable durations are an error, never rounded (near
//! misses within [`DURATION_SNAP_BEATS`] snap to the table).
//!
//! Timing authority is `<time-modification>` (per-note tick scaling),
//! never the visual `<tuplet>` bracket alone: MuseScore split exports
//! carry visual-only brackets whose members lack time-modification
//! (straight ticks under a triplet bracket, e.g. ds0091 m37, ds0324-p4
//! split-m8). Opening a scaling span for those would phantom-shift
//! onsets away from the engraved positions (0.167-beat lies that no
//! quantizer can honestly fix), so markers without a ratio only balance
//! against each other and never scale. A no-ratio stop with no pending
//! visual start on its key still fails closed (stray-stop).

use super::musicxml_import::{BekernNote, StaffHeader};

/// Open tuplet spans keyed by `(staff, voice)`: a stack of
/// `((actual, normal), number, is_implicit)` so nested tuplets stay balanced
/// and unmarked implicit spans can close before an abutting explicit bracket.
type TupletSpans = std::collections::HashMap<(u32, u32), Vec<((u32, u32), u32, bool)>>;

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

fn reduce_ratio((a, n): (u32, u32)) -> (u32, u32) {
    let g = gcd_u32(a.max(1), n.max(1));
    (a.max(1) / g, n.max(1) / g)
}

fn span_scale_rat(stack: &[((u32, u32), u32, bool)]) -> (u32, u32) {
    let mut num = 1u64;
    let mut den = 1u64;
    for &((a, n), _, _) in stack {
        num = num.saturating_mul(a.max(1) as u64);
        den = den.saturating_mul(n.max(1) as u64);
    }
    let g = {
        let mut x = num;
        let mut y = den;
        while y != 0 {
            let r = x % y;
            x = y;
            y = r;
        }
        x.max(1)
    };
    (
        (num / g).min(u32::MAX as u64) as u32,
        (den / g).min(u32::MAX as u64) as u32,
    )
}

fn tuplet_starts_of(e: &BekernNote) -> Vec<u32> {
    let mut out = Vec::new();
    if let Some(n) = e.tuplet_start {
        out.push(n);
    }
    if let Some(f) = e.full.as_deref() {
        out.extend_from_slice(&f.extra_tuplet_starts);
    }
    out
}

fn tuplet_stops_of(e: &BekernNote) -> Vec<u32> {
    let mut out = Vec::new();
    if let Some(n) = e.tuplet_stop {
        out.push(n);
    }
    if let Some(f) = e.full.as_deref() {
        out.extend_from_slice(&f.extra_tuplet_stops);
    }
    out
}

/// Tick-quantum tolerance (beats) for snapping an engraved duration to
/// the duration table. MuseScore distributes triplet rounding across
/// beam-group members (suite31: 1654/1673/1683/1693 ticks at divisions
/// 10080 for true triplet 16ths, up to 39 written-ticks = 0.00387 beats
/// off the dyadic value), so written durations near the table are
/// quantization of it, never distinct values. 0.005 sits ~3x below the
/// half-gap to the nearest distinct table entry (0.0156 between 32nd..
/// and 16th), so genuine values (triplet quarters at 0.667, ...) can
/// never snap: they fail closed as before.
pub const DURATION_SNAP_BEATS: f64 = 0.005;

/// Canonical bekern duration table sorted largest-first (beats, dot count).
/// Shared by [`duration_token`] and [`emit_rest`].
const DURATION_TABLE: &[(&str, f64, u8)] = &[
    ("breve", 15.0, 3),
    ("breve", 14.0, 2),
    ("breve", 12.0, 1),
    ("breve", 8.0, 0),
    ("whole", 7.5, 3),
    ("whole", 7.0, 2),
    ("whole", 6.0, 1),
    ("whole", 4.0, 0),
    ("half", 3.75, 3),
    ("half", 3.5, 2),
    ("half", 3.0, 1),
    ("half", 2.0, 0),
    ("quarter", 1.875, 3),
    ("quarter", 1.75, 2),
    ("quarter", 1.5, 1),
    ("quarter", 1.0, 0),
    ("eighth", 0.9375, 3),
    ("eighth", 0.875, 2),
    ("eighth", 0.75, 1),
    ("eighth", 0.5, 0),
    ("16th", 0.46875, 3),
    ("16th", 0.4375, 2),
    ("16th", 0.375, 1),
    ("16th", 0.25, 0),
    ("32nd", 0.21875, 2),
    ("32nd", 0.1875, 1),
    ("32nd", 0.125, 0),
    ("64th", 0.09375, 1),
    ("64th", 0.0625, 0),
    ("128th", 0.03125, 0),
];

/// Extended `bekern_v4` duration table (includes `maxima`, `longa`, and `256th`).
const DURATION_TABLE_V4: &[(&str, f64, u8)] = &[
    ("maxima", 60.0, 3),
    ("maxima", 56.0, 2),
    ("maxima", 48.0, 1),
    ("maxima", 32.0, 0),
    ("longa", 30.0, 3),
    ("longa", 28.0, 2),
    ("longa", 24.0, 1),
    ("longa", 16.0, 0),
    ("breve", 15.0, 3),
    ("breve", 14.0, 2),
    ("breve", 12.0, 1),
    ("breve", 8.0, 0),
    ("whole", 7.5, 3),
    ("whole", 7.0, 2),
    ("whole", 6.0, 1),
    ("whole", 4.0, 0),
    ("half", 3.75, 3),
    ("half", 3.5, 2),
    ("half", 3.0, 1),
    ("half", 2.0, 0),
    ("quarter", 1.875, 3),
    ("quarter", 1.75, 2),
    ("quarter", 1.5, 1),
    ("quarter", 1.0, 0),
    ("eighth", 0.9375, 3),
    ("eighth", 0.875, 2),
    ("eighth", 0.75, 1),
    ("eighth", 0.5, 0),
    ("16th", 0.46875, 3),
    ("16th", 0.4375, 2),
    ("16th", 0.375, 1),
    ("16th", 0.25, 0),
    ("32nd", 0.21875, 2),
    ("32nd", 0.1875, 1),
    ("32nd", 0.125, 0),
    ("64th", 0.09375, 1),
    ("64th", 0.0625, 0),
    ("128th", 0.03125, 0),
    ("256th", 0.029296875, 3),
    ("256th", 0.02734375, 2),
    ("256th", 0.0234375, 1),
    ("256th", 0.015625, 0),
];

/// Map a beat duration to (type token, dot count): the nearest table
/// entry within [`DURATION_SNAP_BEATS`]; anything farther (tuplets,
/// genuinely un-notatable values) is `None`.
pub fn duration_token(dur_beats: f64) -> Option<(&'static str, u8)> {
    duration_token_with_v4(dur_beats, false)
}

fn duration_token_with_v4(dur_beats: f64, v4: bool) -> Option<(&'static str, u8)> {
    let table = if v4 {
        DURATION_TABLE_V4
    } else {
        DURATION_TABLE
    };
    let mut best: Option<(&'static str, u8)> = None;
    let mut best_dist = f64::INFINITY;
    for (t, d, dots) in table {
        let dist = (d - dur_beats).abs();
        if dist < best_dist {
            best_dist = dist;
            best = Some((*t, *dots));
        }
    }
    match best {
        Some(b) if best_dist <= DURATION_SNAP_BEATS => Some(b),
        _ => None,
    }
}

fn clef_token(sign: char, line: u32, octave_change: Option<i32>) -> String {
    if sign == 'N' {
        return "clef-none".to_string();
    }
    match octave_change {
        Some(-2) => format!("clef-{sign}-{line}-15mb"),
        Some(-1) => format!("clef-{sign}-{line}-8vb"),
        Some(1) => format!("clef-{sign}-{line}-8va"),
        Some(2) => format!("clef-{sign}-{line}-15ma"),
        _ => format!("clef-{sign}-{line}"),
    }
}

fn clef_token_with_v4(sign: char, line: u32, octave_change: Option<i32>, v4: bool) -> String {
    if !v4 {
        if sign == 'N' {
            return "clef-G-2".to_string();
        }
        if matches!(sign, 'p' | 'P' | 'X') && (line == 1 || line == 3) {
            return "clef-p-2".to_string();
        }
        if sign == 'F' && line == 4 && octave_change == Some(-2) {
            return "clef-F-4-8vb".to_string();
        }
    }
    clef_token(sign, line, octave_change)
}

fn is_tab_tuning_tok(tok: &str) -> bool {
    matches!(
        tok,
        "tuning-guitar-std"
            | "tuning-lute-ren"
            | "tuning-bass-4"
            | "tuning-bass-5"
            | "tuning-banjo-5"
            | "tuning-dropd"
            | "tuning-ukulele"
    )
}

fn is_v3_time_sig(beats: u32, beat_type: u32) -> bool {
    matches!(
        (beats, beat_type),
        (4, 4)
            | (3, 4)
            | (2, 4)
            | (5, 4)
            | (6, 4)
            | (2, 2)
            | (3, 2)
            | (4, 2)
            | (3, 8)
            | (4, 8)
            | (6, 8)
            | (7, 8)
            | (8, 8)
            | (9, 8)
            | (12, 8)
            | (12, 16)
            | (5, 8)
            | (15, 8)
            | (2, 8)
            | (1, 2)
            | (1, 16)
            | (1, 32)
            | (9, 4)
            | (4, 16)
            | (9, 16)
            | (7, 4)
            | (6, 16)
            | (8, 16)
            | (1, 4)
            | (12, 4)
            | (27, 8)
            | (2, 1)
            | (3, 1)
            | (1, 8)
            | (8, 4)
            | (11, 8)
            | (13, 8)
            | (13, 16)
            | (15, 16)
            | (16, 4)
            | (17, 16)
            | (3, 16)
            | (5, 16)
            | (7, 16)
            | (10, 8)
            | (10, 4)
            | (14, 4)
            | (18, 4)
            | (19, 16)
            | (2, 16)
            | (6, 2)
            | (22, 8)
            | (17, 8)
            | (11, 16)
            | (19, 32)
            | (21, 16)
            | (35, 32)
    )
}

fn push_v4_uint_str(out: &mut Vec<String>, s: &str) {
    if s.parse::<u32>().is_ok_and(|v| v <= 24) {
        out.push(s.to_string());
    } else if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
        for ch in s.chars() {
            out.push(ch.to_string());
        }
    } else {
        out.push(s.to_string());
    }
}

fn emit_time_tokens(
    out: &mut Vec<String>,
    beats: u32,
    beat_type: u32,
    time_symbol: Option<&str>,
    time_beats_expr: Option<&str>,
    v4: bool,
) {
    if !v4 {
        out.push(format!("time-{beats}-{beat_type}"));
        return;
    }
    match time_symbol {
        Some("common") => {
            out.push("time-common".to_string());
            return;
        }
        Some("cut") => {
            out.push("time-cut".to_string());
            return;
        }
        Some("senza-misura") => {
            out.push("time-senza-misura".to_string());
            return;
        }
        Some("single-number") => {
            out.push("time-single".to_string());
        }
        Some("note") => {
            out.push("time-denom-note".to_string());
        }
        Some("dotted-note") => {
            out.push("time-denom-dotted-note".to_string());
        }
        Some("hidden") => {
            out.push("time-hidden".to_string());
        }
        _ => {}
    }
    if let Some(expr) = time_beats_expr.filter(|e| e.contains('+')) {
        if expr.contains('/') {
            out.push("time-open".to_string());
            for (g_idx, grp) in expr
                .split('+')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .enumerate()
            {
                if g_idx > 0 {
                    out.push("time-plus".to_string());
                }
                if let Some((num_s, den_s)) = grp.split_once('/') {
                    push_v4_uint_str(out, num_s.trim());
                    out.push("time-slash".to_string());
                    push_v4_uint_str(out, den_s.trim());
                } else {
                    push_v4_uint_str(out, grp);
                }
            }
            out.push("time-close".to_string());
        } else {
            out.push("time-open".to_string());
            for (idx, term) in expr
                .split('+')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .enumerate()
            {
                if idx > 0 {
                    out.push("time-plus".to_string());
                }
                push_v4_uint_str(out, term);
            }
            out.push("time-slash".to_string());
            push_v4_uint_str(out, &beat_type.to_string());
            out.push("time-close".to_string());
        }
    } else if !is_v3_time_sig(beats, beat_type) {
        out.push("time-open".to_string());
        push_v4_uint_str(out, &beats.to_string());
        out.push("time-slash".to_string());
        push_v4_uint_str(out, &beat_type.to_string());
        out.push("time-close".to_string());
    } else {
        out.push(format!("time-{beats}-{beat_type}"));
    }
}

fn is_key_tok(tok: &str) -> bool {
    tok.strip_prefix("key")
        .is_some_and(|r| r.parse::<i32>().is_ok())
}

fn is_header_tok(tok: &str) -> bool {
    tok.starts_with("clef-")
        || is_key_tok(tok)
        || tok.starts_with("time-")
        || is_tab_tuning_tok(tok)
        || matches!(
            tok,
            "<schema:full>"
                | "<schema:v1>"
                | "<schema:v2a>"
                | "<score_meta>"
                | "<group>"
                | "<group-stop>"
                | "<part>"
                | "<part_name>"
                | "<staff-def>"
                | "<transpose>"
                | "key-custom-open"
                | "<tuning-custom>"
        )
}

fn is_barline_tok(tok: &str) -> bool {
    tok == "bar"
        || (tok.starts_with("bar-")
            && tok != "bar-rest"
            && tok != "bar-rest-hidden"
            && tok != "bar-repeat-left")
}

fn is_text_span_start(tok: &str) -> bool {
    tok == "<sys_lyr>"
        || tok == "<sys_lyr"
        || tok.starts_with("<sys_lyr:")
        || matches!(
            tok,
            "<harm>" | "<tempo>" | "<dir>" | "<reh>" | "<fb>" | "<numeral>" | "<part_name>"
        )
}

fn is_text_span_stop(tok: &str) -> bool {
    tok == "<sys>"
        || tok == "<page>"
        || tok == "<eos>"
        || tok == "<staff>"
        || tok == "<group>"
        || tok == "<part>"
        || tok == "<staff-def>"
        || tok == "<transpose>"
        || is_text_span_start(tok)
}

fn is_at_anchor(tok: &str) -> Option<usize> {
    tok.strip_prefix('@')
        .filter(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|r| r.parse::<usize>().ok())
}

fn is_dur_head_tok(tok: &str) -> bool {
    matches!(
        tok,
        "maxima"
            | "longa"
            | "breve"
            | "whole"
            | "half"
            | "quarter"
            | "eighth"
            | "16th"
            | "32nd"
            | "64th"
            | "128th"
            | "256th"
    )
}

/// Count pitched/unpitched noteheads (matching `bekern.rs` `sys_note_idx` and
/// `decode_bekern_unmerged` `emitted_note_indices`: excludes `rest`,
/// `rest-hidden`, and `bar-rest`, includes grace noteheads).
fn count_noteheads_in_slice(toks: &[String]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    while i < toks.len() {
        let t = toks[i].as_str();
        if t == "<score_meta>" {
            i += 1;
            while i < toks.len() {
                let p = toks[i].as_str();
                i += 1;
                if p == "</score_meta>" {
                    break;
                }
            }
            continue;
        }
        if is_text_span_start(t) {
            i += 1;
            while i < toks.len() {
                let p = toks[i].as_str();
                if p == "</text_span>" {
                    i += 1;
                    break;
                }
                if is_text_span_stop(p) {
                    break;
                }
                i += 1;
            }
            continue;
        }
        if matches!(
            t,
            "<fret-grid>" | "<tempo-eq>" | "<harm-open>" | "<tempo-open>"
        ) {
            let closer = match t {
                "<fret-grid>" => "</fret-grid>",
                "<tempo-eq>" => "</tempo-eq>",
                "<harm-open>" => "<harm-close>",
                _ => "<tempo-close>",
            };
            i += 1;
            while i < toks.len() {
                let p = toks[i].as_str();
                if matches!(p, "<sys>" | "<page>" | "<eos>") {
                    break;
                }
                i += 1;
                if p == closer {
                    break;
                }
            }
            continue;
        }
        if t == "key-custom-open" || t == "<tuning-custom>" {
            let closer = if t == "key-custom-open" {
                "key-custom-close"
            } else {
                "</tuning-custom>"
            };
            i += 1;
            while i < toks.len() {
                let p = toks[i].as_str();
                if matches!(p, "<sys>" | "<page>" | "<eos>") {
                    break;
                }
                i += 1;
                if p == closer {
                    break;
                }
            }
            continue;
        }
        if t == "tup-norm" {
            i += 1;
            if i < toks.len() && is_dur_head_tok(toks[i].as_str()) {
                i += 1;
            }
            continue;
        }
        if t == "grace" || t == "grace-slash" || t == "grace-after" || t == "grace-after-slash" {
            i += 1;
            continue;
        }
        if t == "rest" || t == "rest-hidden" || t == "bar-rest" || t == "bar-rest-hidden" {
            i += 1;
            if t == "rest" || t == "rest-hidden" {
                if i + 2 < toks.len()
                    && matches!(toks[i].as_str(), "A" | "B" | "C" | "D" | "E" | "F" | "G")
                    && toks[i + 1].parse::<i32>().is_ok()
                    && is_dur_head_tok(toks[i + 2].as_str())
                {
                    i += 3;
                } else if i < toks.len() && is_dur_head_tok(toks[i].as_str()) {
                    i += 1;
                }
            }
            continue;
        }
        if t == "unpitched" {
            count += 1;
            i += 1;
            if i < toks.len() && is_dur_head_tok(toks[i].as_str()) {
                i += 1;
            }
            continue;
        }
        if is_dur_head_tok(t) {
            count += 1;
            i += 1;
            continue;
        }
        if t == "chord" || t == "<chord>" {
            i += 1;
            continue;
        }
        i += 1;
    }
    count
}

fn split_sys_music_and_l3(sys: &[String]) -> (Vec<String>, Vec<Vec<String>>) {
    // End-of-system Layer-3 spans (`<sys_lyr*>`, `<tempo>`, `<dir>`, `<reh>`, `<harm>`, `<fb>`).
    // Walk from the start, keeping header/music tokens in `music` and collecting trailing
    // Layer-3 spans that occur at the tail of the system (after all music/barlines).
    let mut last_music_end = 0usize;
    let mut i = 0usize;
    while i < sys.len() {
        let t = sys[i].as_str();
        if t == "<score_meta>" {
            i += 1;
            while i < sys.len() {
                let p = sys[i].as_str();
                i += 1;
                if p == "</score_meta>" {
                    break;
                }
            }
            last_music_end = i;
            continue;
        }
        if is_text_span_start(t) && t != "<part_name>" {
            i += 1;
            while i < sys.len() {
                let p = sys[i].as_str();
                if p == "</text_span>" {
                    i += 1;
                    break;
                }
                if is_text_span_stop(p) {
                    break;
                }
                i += 1;
            }
            while i < sys.len() && is_at_anchor(sys[i].as_str()).is_some() {
                i += 1;
            }
            continue;
        }
        if t == "<part_name>" {
            i += 1;
            while i < sys.len() {
                let p = sys[i].as_str();
                if p == "</text_span>" {
                    i += 1;
                    break;
                }
                if is_text_span_stop(p) {
                    break;
                }
                i += 1;
            }
            last_music_end = i;
            continue;
        }
        i += 1;
        last_music_end = i;
    }
    let music = sys[..last_music_end].to_vec();
    let mut spans: Vec<Vec<String>> = Vec::new();
    let mut j = last_music_end;
    while j < sys.len() {
        let t = sys[j].as_str();
        if is_text_span_start(t) && t != "<part_name>" {
            let start = j;
            j += 1;
            while j < sys.len() {
                let p = sys[j].as_str();
                if p == "</text_span>" {
                    j += 1;
                    break;
                }
                if is_text_span_stop(p) {
                    break;
                }
                j += 1;
            }
            while j < sys.len() && is_at_anchor(sys[j].as_str()).is_some() {
                j += 1;
            }
            spans.push(sys[start..j].to_vec());
        } else {
            j += 1;
        }
    }
    (music, spans)
}

fn header_end_of_sys(toks: &[String]) -> usize {
    let mut idx = 0usize;
    while idx < toks.len() && is_header_tok(toks[idx].as_str()) {
        let t = toks[idx].as_str();
        if t == "<score_meta>" {
            idx += 1;
            while idx < toks.len() {
                let p = toks[idx].as_str();
                idx += 1;
                if p == "</score_meta>" {
                    break;
                }
            }
        } else if t == "<group>" {
            idx += 1;
            if toks.get(idx).is_some_and(|s| {
                matches!(
                    s.as_str(),
                    "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                )
            }) {
                idx += 1;
            }
        } else if t == "<part_name>" {
            idx += 1;
            while idx < toks.len() {
                let p = toks[idx].as_str();
                if p == "</text_span>" {
                    idx += 1;
                    break;
                }
                if matches!(
                    p,
                    "<group>"
                        | "<part>"
                        | "<staff-def>"
                        | "<transpose>"
                        | "<sys>"
                        | "<page>"
                        | "<staff>"
                ) || p.starts_with("clef-")
                    || is_barline_tok(p)
                {
                    break;
                }
                idx += 1;
            }
        } else if t == "<staff-def>" {
            idx += 1;
            if toks.get(idx).is_some_and(|s| {
                s.starts_with("lines-") && s["lines-".len()..].parse::<u32>().is_ok()
            }) {
                idx += 1;
            }
            if toks.get(idx).is_some_and(|s| is_tab_tuning_tok(s.as_str())) {
                idx += 1;
            }
        } else if t == "key-custom-open" || t == "<tuning-custom>" {
            let closer = if t == "key-custom-open" {
                "key-custom-close"
            } else {
                "</tuning-custom>"
            };
            idx += 1;
            while idx < toks.len() {
                let p = toks[idx].as_str();
                if p == "<sys>" || p == "<page>" || p == "<eos>" {
                    break;
                }
                idx += 1;
                if p == closer {
                    break;
                }
            }
        } else if t == "<group-stop>" || is_tab_tuning_tok(t) {
            idx += 1;
        } else if t == "<transpose>" {
            if idx + 2 < toks.len()
                && toks[idx + 1].parse::<i32>().is_ok()
                && toks[idx + 2].parse::<i32>().is_ok()
            {
                idx += 3;
            } else {
                idx += 1;
            }
        } else {
            idx += 1;
        }
    }
    idx
}

fn try_merge_partial_bar(prev_page: &mut Vec<String>, next_page: &mut Vec<String>) -> bool {
    // Find S_last in prev_page (after its last `<sys>` / `<page>`).
    let prev_sys_start = prev_page
        .iter()
        .rposition(|t| t == "<sys>" || t == "<page>")
        .map(|p| p + 1)
        .unwrap_or(0);
    let s_last_slice = &prev_page[prev_sys_start..];
    let (s_last_music, s_last_l3) = split_sys_music_and_l3(s_last_slice);
    // Find `<partial_bar>` after the last closing barline in `s_last_music`.
    let last_bar_pos = s_last_music.iter().rposition(|t| is_barline_tok(t));
    let tail_start = last_bar_pos
        .map(|p| p + 1)
        .unwrap_or(header_end_of_sys(&s_last_music));
    let Some(pb_rel) = s_last_music[tail_start..]
        .iter()
        .position(|t| t == "<partial_bar>")
    else {
        return false;
    };
    let pb_pos = tail_start + pb_rel;

    // Find S_1 in next_page (before its first `<sys>` / `<page>`).
    let next_sys_end = next_page
        .iter()
        .position(|t| t == "<sys>" || t == "<page>")
        .unwrap_or(next_page.len());
    let s1_slice = &next_page[..next_sys_end];
    let (s1_music, s1_l3) = split_sys_music_and_l3(s1_slice);
    let s1_hdr_end = header_end_of_sys(&s1_music);
    if s1_music.get(s1_hdr_end).map(String::as_str) != Some("<partial_bar>") {
        return false;
    }
    let s1_pb_start = s1_hdr_end + 1;
    let s1_close_rel = s1_music[s1_pb_start..]
        .iter()
        .position(|t| is_barline_tok(t));
    let (s1_pb_end, s1_close_bar, s1_rest_start) = match s1_close_rel {
        Some(rel) => (
            s1_pb_start + rel,
            s1_music[s1_pb_start + rel].clone(),
            s1_pb_start + rel + 1,
        ),
        None => (s1_music.len(), "bar".to_string(), s1_music.len()),
    };

    let s_last_complete = &s_last_music[..pb_pos];
    let n_prev = count_noteheads_in_slice(s_last_complete);

    let split_staves = |slice: &[String]| -> Vec<Vec<String>> {
        let mut staves: Vec<Vec<String>> = vec![Vec::new()];
        for tok in slice {
            if tok == "<staff>" {
                staves.push(Vec::new());
            } else {
                staves.last_mut().unwrap().push(tok.clone());
            }
        }
        staves
    };
    let a_staves = split_staves(&s_last_music[pb_pos + 1..]);
    let c_staves = split_staves(&s1_music[s1_pb_start..s1_pb_end]);
    let a_counts: Vec<usize> = a_staves
        .iter()
        .map(|s| count_noteheads_in_slice(s))
        .collect();
    let c_counts: Vec<usize> = c_staves
        .iter()
        .map(|s| count_noteheads_in_slice(s))
        .collect();
    let k_partial: usize = c_counts.iter().sum();

    let n_staves = a_staves.len().max(c_staves.len());
    let mut merged_bar: Vec<String> = Vec::new();
    for s in 0..n_staves {
        if s > 0 {
            merged_bar.push("<staff>".to_string());
        }
        let a_seg = a_staves.get(s).map(Vec::as_slice).unwrap_or(&[]);
        let c_seg = c_staves.get(s).map(Vec::as_slice).unwrap_or(&[]);
        merged_bar.extend_from_slice(a_seg);
        if !c_seg.is_empty() {
            // Insert `"voice-1"` on cross-page `<partial_bar>` voice switches.
            let last_a_voice = a_seg.iter().rev().find(|t| t.starts_with("voice-"));
            let c_starts_voice = c_seg.first().is_some_and(|t| t.starts_with("voice-"));
            if last_a_voice.is_some_and(|v| v != "voice-1") && !c_starts_voice {
                merged_bar.push("voice-1".to_string());
            }
            merged_bar.extend_from_slice(c_seg);
        }
    }
    merged_bar.push(s1_close_bar);

    // 3-part `@i` remap:
    // (a) Shift `S_last`'s partial-bar `@i` on `s' > 0` by `+\sum_{u < s'} c_u`.
    let mut new_s_last_l3: Vec<String> = Vec::new();
    for span in s_last_l3 {
        for tok in span {
            if let Some(idx_val) = is_at_anchor(&tok) {
                if idx_val >= n_prev {
                    let local = idx_val - n_prev;
                    let mut acc_a = 0usize;
                    let mut staff_idx = 0usize;
                    for (s, &ac) in a_counts.iter().enumerate() {
                        if local < acc_a + ac {
                            staff_idx = s;
                            break;
                        }
                        acc_a += ac;
                        staff_idx = s + 1;
                    }
                    let c_shift: usize = c_counts.iter().take(staff_idx).sum();
                    new_s_last_l3.push(format!("@{}", idx_val + c_shift));
                    continue;
                }
            }
            new_s_last_l3.push(tok);
        }
    }

    // (b) Hoist `S_1` spans with `@k < K_partial` to `S_last` with `@(N_prev + \sum_{u <= s'} a_u + k)`.
    // (c) Decrement remaining `S_1` spans `@i >= K_partial` by `-K_partial`.
    let mut remaining_s1_l3: Vec<String> = Vec::new();
    for span in s1_l3 {
        let anchors: Vec<usize> = span.iter().filter_map(|t| is_at_anchor(t)).collect();
        let all_hoist = !anchors.is_empty() && anchors.iter().all(|&k| k < k_partial);
        if all_hoist {
            for tok in span {
                if let Some(k) = is_at_anchor(&tok) {
                    let mut acc_c = 0usize;
                    let mut staff_idx = 0usize;
                    for (s, &cc) in c_counts.iter().enumerate() {
                        if k < acc_c + cc {
                            staff_idx = s;
                            break;
                        }
                        acc_c += cc;
                        staff_idx = s + 1;
                    }
                    let a_prefix_incl: usize = a_counts.iter().take(staff_idx + 1).sum();
                    new_s_last_l3.push(format!("@{}", n_prev + a_prefix_incl + k));
                } else {
                    new_s_last_l3.push(tok);
                }
            }
        } else {
            for tok in span {
                if let Some(k) = is_at_anchor(&tok) {
                    if k >= k_partial {
                        remaining_s1_l3.push(format!("@{}", k - k_partial));
                    } else {
                        remaining_s1_l3.push(tok);
                    }
                } else {
                    remaining_s1_l3.push(tok);
                }
            }
        }
    }

    // Rebuild `prev_page` tail (`S_last`).
    let mut new_s_last = s_last_complete.to_vec();
    new_s_last.extend(merged_bar);
    new_s_last.extend(new_s_last_l3);
    prev_page.truncate(prev_sys_start);
    prev_page.extend(new_s_last);

    // Rebuild `next_page` (`S_1` + any `S_2..`).
    let s1_rest = &s1_music[s1_rest_start..];
    let tail_after_s1 = if next_sys_end < next_page.len() {
        // Starts with `<sys> ...`
        next_page[next_sys_end + 1..].to_vec()
    } else {
        Vec::new()
    };
    let next_sep = next_page.get(next_sys_end).cloned();
    if s1_rest.is_empty() && remaining_s1_l3.is_empty() {
        // Omit empty `S_1` and its `<sys>` separator.
        *next_page = tail_after_s1;
    } else {
        let mut rebuilt = s1_music[..s1_hdr_end].to_vec();
        rebuilt.extend_from_slice(s1_rest);
        rebuilt.extend(remaining_s1_l3);
        if !tail_after_s1.is_empty() {
            rebuilt.push(next_sep.unwrap_or_else(|| "<sys>".to_string()));
            rebuilt.extend(tail_after_s1);
        }
        *next_page = rebuilt;
    }
    true
}

/// Stitch consecutive pages of `bekern+` / `bekern-full` into a single `<page>`-joined stream.
///
/// Walks `pages` in order, strips `<bos>`/`<pad>` (stopping each page at
/// `<eos>`), tracks active per-staff `clef-*`, `key*`, `<transpose>`, and
/// score `time-*` (including alternating dual meters with parity) across each
/// page, skips duplicate `<score_meta>...</score_meta>` on Page 2+, merges
/// cross-page `<partial_bar>` splits with 3-part `@i` remapping, and joins
/// non-empty pages with `<page>`.
pub fn stitch_pages_bekern(pages: &[&str]) -> String {
    let mut active_clefs: Vec<&str> = Vec::new();
    let mut active_keys: Vec<Option<&str>> = Vec::new();
    let mut active_transposes: Vec<Option<(&str, &str)>> = Vec::new();
    let mut active_time: Vec<&str> = Vec::new();
    let mut measures_since_time_change: usize = 0;
    let mut seen_score_meta = false;
    let mut stitched_pages: Vec<Vec<String>> = Vec::with_capacity(pages.len());

    fn is_numeric_time_tok(tok: &str) -> bool {
        let Some(rest) = tok.strip_prefix("time-") else {
            return false;
        };
        let mut parts = rest.split('-');
        matches!(
            (
                parts.next().and_then(|s| s.parse::<u32>().ok()),
                parts.next().and_then(|s| s.parse::<u32>().ok()),
                parts.next()
            ),
            (Some(b), Some(bt), None) if b > 0 && bt > 0
        )
    }

    fn emit_carried_time<'a>(out: &mut Vec<&'a str>, active_time: &[&'a str], parity: usize) {
        if active_time.len() == 2
            && parity % 2 == 1
            && is_numeric_time_tok(active_time[0])
            && is_numeric_time_tok(active_time[1])
        {
            out.push(active_time[1]);
            out.push(active_time[0]);
        } else {
            out.extend_from_slice(active_time);
        }
    }

    fn count_sys_header_clefs(toks: &[&str], mut k: usize) -> usize {
        let mut count = 0usize;
        while k < toks.len() && is_header_tok(toks[k]) {
            let t = toks[k];
            if t == "<score_meta>" {
                k += 1;
                while k < toks.len() {
                    let p = toks[k];
                    k += 1;
                    if p == "</score_meta>" {
                        break;
                    }
                }
            } else if t == "<group>" {
                k += 1;
                if toks.get(k).is_some_and(|&s| {
                    matches!(
                        s,
                        "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                    )
                }) {
                    k += 1;
                }
            } else if t == "<staff-def>" {
                k += 1;
                if toks.get(k) == Some(&"<staff-ossia>") {
                    k += 1;
                }
                if toks.get(k).is_some_and(|s| {
                    s.starts_with("lines-") && s["lines-".len()..].parse::<u32>().is_ok()
                }) {
                    k += 1;
                }
                if toks.get(k).is_some_and(|s| is_tab_tuning_tok(s)) {
                    k += 1;
                }
            } else if t == "<part_name>" {
                k += 1;
                while k < toks.len() {
                    let ptk = toks[k];
                    if ptk == "</text_span>" {
                        k += 1;
                        break;
                    }
                    if matches!(
                        ptk,
                        "<group>"
                            | "<part>"
                            | "<staff-def>"
                            | "<transpose>"
                            | "<sys>"
                            | "<page>"
                            | "<staff>"
                    ) || ptk.starts_with("clef-")
                        || is_barline_tok(ptk)
                    {
                        break;
                    }
                    k += 1;
                }
            } else if t == "time-open" {
                k += 1;
                while k < toks.len() {
                    let tk = toks[k];
                    k += 1;
                    if tk == "time-close" {
                        break;
                    }
                }
            } else if t == "<transpose>" {
                if k + 2 < toks.len()
                    && toks[k + 1].parse::<i32>().is_ok()
                    && toks[k + 2].parse::<i32>().is_ok()
                {
                    k += 3;
                } else {
                    k += 1;
                }
            } else {
                if t.starts_with("clef-") {
                    count += 1;
                }
                k += 1;
            }
        }
        count
    }

    for page in pages {
        let mut toks: Vec<&str> = Vec::new();
        for tok in page.split_whitespace() {
            match tok {
                "<bos>" | "<pad>" => continue,
                "<eos>" => break,
                _ => toks.push(tok),
            }
        }
        if toks.is_empty() {
            continue;
        }

        // Parse the opening header (supporting both `bekern+` and `bekern-full`).
        let mut hdr_end = 0usize;
        let mut schema_end = 0usize;
        let mut page_clefs: Vec<&str> = Vec::new();
        let mut page_keys: Vec<Option<&str>> = Vec::new();
        let mut page_transposes: Vec<Option<(&str, &str)>> = Vec::new();
        let mut has_time = false;
        while hdr_end < toks.len() && is_header_tok(toks[hdr_end]) {
            let t = toks[hdr_end];
            if matches!(t, "<schema:full>" | "<schema:v1>" | "<schema:v2a>") {
                hdr_end += 1;
                if page_clefs.is_empty() {
                    schema_end = hdr_end;
                }
            } else if t == "<score_meta>" {
                hdr_end += 1;
                while hdr_end < toks.len() {
                    let p = toks[hdr_end];
                    hdr_end += 1;
                    if p == "</score_meta>" {
                        break;
                    }
                }
                if page_clefs.is_empty() {
                    schema_end = hdr_end;
                }
            } else if t == "<group>" {
                hdr_end += 1;
                if toks.get(hdr_end).is_some_and(|&s| {
                    matches!(
                        s,
                        "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                    )
                }) {
                    hdr_end += 1;
                }
            } else if t == "<part>" {
                hdr_end += 1;
            } else if t == "<part_name>" {
                hdr_end += 1;
                while hdr_end < toks.len() {
                    let ptk = toks[hdr_end];
                    if ptk == "</text_span>" {
                        hdr_end += 1;
                        break;
                    }
                    if matches!(
                        ptk,
                        "<group>" | "<part>" | "<staff-def>" | "<transpose>" | "<sys>" | "<staff>"
                    ) || ptk.starts_with("clef-")
                        || is_barline_tok(ptk)
                    {
                        break;
                    }
                    hdr_end += 1;
                }
            } else if t == "<staff-def>" {
                hdr_end += 1;
                if toks.get(hdr_end) == Some(&"<staff-ossia>") {
                    hdr_end += 1;
                }
                if toks.get(hdr_end).is_some_and(|s| {
                    s.starts_with("lines-") && s["lines-".len()..].parse::<u32>().is_ok()
                }) {
                    hdr_end += 1;
                }
                if toks.get(hdr_end).is_some_and(|s| is_tab_tuning_tok(s)) {
                    hdr_end += 1;
                }
            } else if t == "<group-stop>" || is_tab_tuning_tok(t) {
                hdr_end += 1;
            } else if t == "<transpose>" {
                if let (Some(&dia), Some(&chr)) = (
                    toks.get(hdr_end + 1).filter(|s| s.parse::<i32>().is_ok()),
                    toks.get(hdr_end + 2).filter(|s| s.parse::<i32>().is_ok()),
                ) {
                    if let Some(slot) = page_transposes.last_mut() {
                        *slot = Some((dia, chr));
                    } else {
                        page_transposes.push(Some((dia, chr)));
                    }
                    hdr_end += 3;
                } else {
                    hdr_end += 1;
                }
            } else if t.starts_with("clef-") {
                page_clefs.push(t);
                page_keys.push(None);
                page_transposes.push(None);
                hdr_end += 1;
            } else if is_key_tok(t) {
                if let Some(slot) = page_keys.last_mut() {
                    *slot = Some(t);
                } else {
                    page_keys.push(Some(t));
                }
                hdr_end += 1;
            } else if t == "time-open" {
                has_time = true;
                hdr_end += 1;
                while hdr_end < toks.len() {
                    let tk = toks[hdr_end];
                    hdr_end += 1;
                    if tk == "time-close" {
                        break;
                    }
                }
            } else if t.starts_with("time-") {
                has_time = true;
                hdr_end += 1;
            } else {
                break;
            }
        }

        let parity = measures_since_time_change % 2;
        let mut page_out: Vec<&str> = Vec::with_capacity(toks.len() + active_clefs.len() * 5 + 4);
        if !stitched_pages.is_empty() {
            if page_clefs.is_empty() {
                // Keep any leading `<schema:*>` token(s) first (skip duplicate `<score_meta>`).
                let mut si = 0usize;
                while si < schema_end {
                    if toks[si] == "<score_meta>" {
                        si += 1;
                        while si < schema_end {
                            let p = toks[si];
                            si += 1;
                            if p == "</score_meta>" {
                                break;
                            }
                        }
                    } else {
                        page_out.push(toks[si]);
                        si += 1;
                    }
                }
                let had_explicit_key = page_keys.iter().any(Option::is_some);
                let had_explicit_tr = page_transposes.iter().any(Option::is_some);
                for (st, &clef) in active_clefs.iter().enumerate() {
                    page_out.push(clef);
                    if !had_explicit_key {
                        if let Some(k) = active_keys.get(st).copied().flatten() {
                            page_out.push(k);
                        }
                    }
                    if st == 0 && !has_time {
                        emit_carried_time(&mut page_out, &active_time, parity);
                    }
                    if !had_explicit_tr {
                        if let Some((dia, chr)) = active_transposes.get(st).copied().flatten() {
                            page_out.push("<transpose>");
                            page_out.push(dia);
                            page_out.push(chr);
                        }
                    }
                }
                if active_clefs.is_empty() {
                    if !had_explicit_key {
                        if let Some(k) = active_keys.first().copied().flatten() {
                            page_out.push(k);
                        }
                    }
                    if !has_time {
                        emit_carried_time(&mut page_out, &active_time, parity);
                    }
                }
                page_out.extend_from_slice(&toks[schema_end..hdr_end]);
            } else {
                // Page p has its own opening clef(s): walk `toks[..hdr_end]` and
                // inject any omitted per-staff key, transpose, or score time-sig
                // right after the corresponding staff's header items (never before `<schema:*>`).
                let is_staff_count_change =
                    !active_clefs.is_empty() && page_clefs.len() != active_clefs.len();
                let mut cur_st: Option<usize> = None;
                let mut st_has_key = false;
                let mut st_has_tr = false;
                let mut time_injected = has_time;
                #[allow(clippy::too_many_arguments)]
                fn flush_staff_missing<'a>(
                    out: &mut Vec<&'a str>,
                    st: usize,
                    has_k: bool,
                    has_tr: bool,
                    skip_positional_key_tr: bool,
                    time_done: &mut bool,
                    active_keys: &[Option<&'a str>],
                    active_time: &[&'a str],
                    parity: usize,
                    active_transposes: &[Option<(&'a str, &'a str)>],
                ) {
                    if !has_k && !skip_positional_key_tr {
                        if let Some(k) = active_keys.get(st).copied().flatten() {
                            out.push(k);
                        }
                    }
                    if st == 0 && !*time_done {
                        emit_carried_time(out, active_time, parity);
                        *time_done = true;
                    }
                    if !has_tr && !skip_positional_key_tr {
                        if let Some((dia, chr)) = active_transposes.get(st).copied().flatten() {
                            out.push("<transpose>");
                            out.push(dia);
                            out.push(chr);
                        }
                    }
                }
                let mut hi = 0usize;
                while hi < hdr_end {
                    let t = toks[hi];
                    if t == "<score_meta>" {
                        hi += 1;
                        while hi < hdr_end {
                            let p = toks[hi];
                            hi += 1;
                            if p == "</score_meta>" {
                                break;
                            }
                        }
                        continue;
                    }
                    if matches!(t, "<group>" | "<part>" | "<part_name>" | "<staff-def>")
                        || t.starts_with("clef-")
                    {
                        if let Some(st) = cur_st {
                            if t.starts_with("clef-")
                                || matches!(t, "<group>" | "<part>" | "<staff-def>")
                            {
                                flush_staff_missing(
                                    &mut page_out,
                                    st,
                                    st_has_key,
                                    st_has_tr,
                                    is_staff_count_change,
                                    &mut time_injected,
                                    &active_keys,
                                    &active_time,
                                    parity,
                                    &active_transposes,
                                );
                                cur_st = None;
                            }
                        }
                    }
                    if t == "<part_name>" {
                        page_out.push(t);
                        hi += 1;
                        while hi < hdr_end {
                            let ptk = toks[hi];
                            if ptk == "</text_span>" {
                                page_out.push(ptk);
                                hi += 1;
                                break;
                            }
                            if matches!(ptk, "<group>" | "<part>" | "<staff-def>" | "<transpose>")
                                || ptk.starts_with("clef-")
                            {
                                break;
                            }
                            page_out.push(ptk);
                            hi += 1;
                        }
                    } else if t == "<transpose>" {
                        if let Some(st) = cur_st {
                            if !st_has_key && !is_staff_count_change {
                                if let Some(k) = active_keys.get(st).copied().flatten() {
                                    page_out.push(k);
                                }
                                st_has_key = true;
                            }
                            if st == 0 && !time_injected {
                                emit_carried_time(&mut page_out, &active_time, parity);
                                time_injected = true;
                            }
                        }
                        st_has_tr = true;
                        page_out.push(t);
                        if hi + 2 < hdr_end
                            && toks[hi + 1].parse::<i32>().is_ok()
                            && toks[hi + 2].parse::<i32>().is_ok()
                        {
                            page_out.push(toks[hi + 1]);
                            page_out.push(toks[hi + 2]);
                            hi += 3;
                        } else {
                            hi += 1;
                        }
                    } else if t.starts_with("clef-") {
                        let next_st = match cur_st {
                            None => page_out.iter().filter(|x| x.starts_with("clef-")).count(),
                            Some(prev) => prev + 1,
                        };
                        cur_st = Some(next_st);
                        st_has_key = false;
                        st_has_tr = false;
                        page_out.push(t);
                        hi += 1;
                    } else if is_key_tok(t) {
                        st_has_key = true;
                        page_out.push(t);
                        hi += 1;
                    } else if t == "<group-stop>" || is_tab_tuning_tok(t) {
                        page_out.push(t);
                        hi += 1;
                    } else if t == "time-open" {
                        if let Some(st) = cur_st {
                            if !st_has_key && !is_staff_count_change {
                                if let Some(k) = active_keys.get(st).copied().flatten() {
                                    page_out.push(k);
                                }
                                st_has_key = true;
                            }
                        }
                        time_injected = true;
                        page_out.push(t);
                        hi += 1;
                        while hi < hdr_end {
                            let tk = toks[hi];
                            page_out.push(tk);
                            hi += 1;
                            if tk == "time-close" {
                                break;
                            }
                        }
                    } else if t.starts_with("time-") {
                        if let Some(st) = cur_st {
                            if !st_has_key && !is_staff_count_change {
                                if let Some(k) = active_keys.get(st).copied().flatten() {
                                    page_out.push(k);
                                }
                                st_has_key = true;
                            }
                        }
                        time_injected = true;
                        page_out.push(t);
                        hi += 1;
                    } else {
                        page_out.push(t);
                        hi += 1;
                    }
                }
                if let Some(st) = cur_st {
                    flush_staff_missing(
                        &mut page_out,
                        st,
                        st_has_key,
                        st_has_tr,
                        is_staff_count_change,
                        &mut time_injected,
                        &active_keys,
                        &active_time,
                        parity,
                        &active_transposes,
                    );
                }
                if !time_injected {
                    emit_carried_time(&mut page_out, &active_time, parity);
                }
            }
            page_out.extend_from_slice(&toks[hdr_end..]);
        } else {
            // Keep first `<score_meta>...</score_meta>`, skip any duplicates.
            let mut ti = 0usize;
            while ti < toks.len() {
                if toks[ti] == "<score_meta>" {
                    if !seen_score_meta {
                        seen_score_meta = true;
                        page_out.push(toks[ti]);
                        ti += 1;
                        while ti < toks.len() {
                            let p = toks[ti];
                            page_out.push(p);
                            ti += 1;
                            if p == "</score_meta>" {
                                break;
                            }
                        }
                    } else {
                        ti += 1;
                        while ti < toks.len() {
                            let p = toks[ti];
                            ti += 1;
                            if p == "</score_meta>" {
                                break;
                            }
                        }
                    }
                } else {
                    page_out.push(toks[ti]);
                    ti += 1;
                }
            }
        }

        // Track active per-staff clefs/keys/transposes and score time across the
        // entire page (including intra-page `<sys>` headers and body changes)
        // so mid-page changes carry forward accurately to Page p+1.
        let mut idx = 0usize;
        let mut in_sys_header = true;
        let mut hdr_clef_pos = 0usize;
        let mut body_staff = 0usize;
        let mut cur_sys_is_cutaway = {
            let c = count_sys_header_clefs(&page_out, 0);
            if c > active_clefs.len() && !active_clefs.is_empty() {
                active_clefs.clear();
                active_keys.clear();
                active_transposes.clear();
            }
            c > 0 && c < active_clefs.len()
        };
        while idx < page_out.len() {
            let tok = page_out[idx];
            if tok == "<sys>" || tok == "<page>" {
                in_sys_header = true;
                hdr_clef_pos = 0;
                body_staff = 0;
                let mut scan_c = idx + 1;
                while scan_c < page_out.len()
                    && matches!(page_out[scan_c], "bar-repeat-left" | "<pickup>")
                {
                    scan_c += 1;
                }
                let c = count_sys_header_clefs(&page_out, scan_c);
                if c > active_clefs.len() && !active_clefs.is_empty() {
                    active_clefs.clear();
                    active_keys.clear();
                    active_transposes.clear();
                }
                cur_sys_is_cutaway = c > 0 && c < active_clefs.len();
                idx += 1;
                continue;
            }
            if tok == "<score_meta>" {
                idx += 1;
                while idx < page_out.len() {
                    let p = page_out[idx];
                    idx += 1;
                    if p == "</score_meta>" {
                        break;
                    }
                }
                continue;
            }
            if in_sys_header && is_header_tok(tok) {
                if matches!(tok, "<schema:full>" | "<schema:v1>" | "<schema:v2a>") {
                    idx += 1;
                } else if tok == "<group>" {
                    idx += 1;
                    if page_out.get(idx).is_some_and(|&s| {
                        matches!(
                            s,
                            "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                        )
                    }) {
                        idx += 1;
                    }
                } else if tok == "<part>" {
                    idx += 1;
                } else if tok == "<part_name>" {
                    idx += 1;
                    while idx < page_out.len() {
                        let ptk = page_out[idx];
                        if ptk == "</text_span>" {
                            idx += 1;
                            break;
                        }
                        if matches!(
                            ptk,
                            "<group>"
                                | "<part>"
                                | "<staff-def>"
                                | "<transpose>"
                                | "<sys>"
                                | "<page>"
                        ) || ptk.starts_with("clef-")
                            || is_barline_tok(ptk)
                        {
                            break;
                        }
                        idx += 1;
                    }
                } else if tok == "<staff-def>" {
                    idx += 1;
                    if page_out.get(idx) == Some(&"<staff-ossia>") {
                        idx += 1;
                    }
                    if page_out.get(idx).is_some_and(|s| {
                        s.starts_with("lines-") && s["lines-".len()..].parse::<u32>().is_ok()
                    }) {
                        idx += 1;
                    }
                    if page_out.get(idx).is_some_and(|s| is_tab_tuning_tok(s)) {
                        idx += 1;
                    }
                } else if tok == "<group-stop>" || is_tab_tuning_tok(tok) {
                    idx += 1;
                } else if tok.starts_with("clef-") {
                    if !cur_sys_is_cutaway {
                        if hdr_clef_pos < active_clefs.len() {
                            active_clefs[hdr_clef_pos] = tok;
                        } else {
                            active_clefs.push(tok);
                            active_keys.push(None);
                            active_transposes.push(None);
                        }
                    }
                    hdr_clef_pos += 1;
                    idx += 1;
                } else if is_key_tok(tok) {
                    if !cur_sys_is_cutaway {
                        let st = hdr_clef_pos.saturating_sub(1);
                        if active_keys.len() <= st {
                            active_keys.resize(st + 1, None);
                        }
                        active_keys[st] = Some(tok);
                    }
                    idx += 1;
                } else if tok == "time-open" {
                    let start_t = idx;
                    idx += 1;
                    while idx < page_out.len() {
                        let tk = page_out[idx];
                        idx += 1;
                        if tk == "time-close" {
                            break;
                        }
                    }
                    let pair = page_out[start_t..idx].to_vec();
                    if active_time != pair {
                        active_time = pair;
                        measures_since_time_change = 0;
                    }
                } else if tok.starts_with("time-") {
                    let mut pair = vec![tok];
                    idx += 1;
                    if let Some(&t2) = page_out
                        .get(idx)
                        .filter(|s| s.starts_with("time-") && **s != tok)
                    {
                        pair.push(t2);
                        idx += 1;
                    }
                    if active_time != pair {
                        active_time = pair;
                        measures_since_time_change = 0;
                    }
                } else if tok == "<transpose>" {
                    if let (Some(&dia), Some(&chr)) = (
                        page_out.get(idx + 1).filter(|s| s.parse::<i32>().is_ok()),
                        page_out.get(idx + 2).filter(|s| s.parse::<i32>().is_ok()),
                    ) {
                        if !cur_sys_is_cutaway {
                            let st = hdr_clef_pos.saturating_sub(1);
                            if active_transposes.len() <= st {
                                active_transposes.resize(st + 1, None);
                            }
                            active_transposes[st] = Some((dia, chr));
                        }
                        idx += 3;
                    } else {
                        idx += 1;
                    }
                } else {
                    in_sys_header = false;
                }
                continue;
            }
            in_sys_header = false;
            if is_text_span_start(tok) {
                idx += 1;
                while idx < page_out.len() {
                    let ptk = page_out[idx];
                    if ptk == "</text_span>" {
                        idx += 1;
                        break;
                    }
                    if is_text_span_stop(ptk) {
                        break;
                    }
                    idx += 1;
                }
                continue;
            }
            if tok == "<bar-mid>" {
                idx += 1;
                if page_out.get(idx).is_some_and(|s| is_barline_tok(s)) {
                    idx += 1;
                }
                continue;
            }
            if tok == "<caut>" {
                idx += 1;
                if let Some(&nt) = page_out.get(idx) {
                    if nt == "time-open" {
                        idx += 1;
                        while idx < page_out.len() {
                            let tk = page_out[idx];
                            idx += 1;
                            if tk == "time-close" {
                                break;
                            }
                        }
                    } else if nt == "key-custom-open" {
                        idx += 1;
                        while idx < page_out.len() {
                            let tk = page_out[idx];
                            idx += 1;
                            if tk == "key-custom-close" {
                                break;
                            }
                        }
                    } else if nt.starts_with("clef-") || is_key_tok(nt) || nt.starts_with("time-") {
                        idx += 1;
                    }
                }
                continue;
            }
            if matches!(
                tok,
                "<fret-grid>" | "<tempo-eq>" | "key-custom-open" | "<harm-open>" | "<tempo-open>"
            ) {
                let closer = match tok {
                    "<fret-grid>" => "</fret-grid>",
                    "<tempo-eq>" => "</tempo-eq>",
                    "<harm-open>" => "<harm-close>",
                    "<tempo-open>" => "<tempo-close>",
                    _ => "key-custom-close",
                };
                idx += 1;
                while idx < page_out.len() {
                    let tk = page_out[idx];
                    idx += 1;
                    if tk == closer {
                        break;
                    }
                }
                continue;
            }
            if is_barline_tok(tok) {
                body_staff = 0;
                measures_since_time_change += 1;
            } else if tok == "<staff>" {
                body_staff += 1;
            } else if tok.starts_with("clef-") {
                if !cur_sys_is_cutaway {
                    if body_staff >= active_clefs.len() {
                        active_clefs.resize(body_staff + 1, "clef-G-2");
                    }
                    active_clefs[body_staff] = tok;
                    if active_keys.len() < active_clefs.len() {
                        active_keys.resize(active_clefs.len(), None);
                    }
                    if active_transposes.len() < active_clefs.len() {
                        active_transposes.resize(active_clefs.len(), None);
                    }
                }
            } else if is_key_tok(tok) {
                if !cur_sys_is_cutaway {
                    if body_staff >= active_keys.len() {
                        active_keys.resize(body_staff + 1, None);
                    }
                    active_keys[body_staff] = Some(tok);
                }
            } else if tok == "time-open" {
                let start_t = idx;
                idx += 1;
                while idx < page_out.len() {
                    let tk = page_out[idx];
                    idx += 1;
                    if tk == "time-close" {
                        break;
                    }
                }
                let pair = page_out[start_t..idx].to_vec();
                if active_time != pair {
                    active_time = pair;
                    measures_since_time_change = 0;
                }
                continue;
            } else if tok.starts_with("time-") {
                let mut pair = vec![tok];
                idx += 1;
                if let Some(&t2) = page_out
                    .get(idx)
                    .filter(|s| s.starts_with("time-") && **s != tok)
                {
                    pair.push(t2);
                    idx += 1;
                }
                if active_time != pair {
                    active_time = pair;
                    measures_since_time_change = 0;
                }
                continue;
            } else if tok == "<transpose>" {
                if let (Some(&dia), Some(&chr)) = (
                    page_out.get(idx + 1).filter(|s| s.parse::<i32>().is_ok()),
                    page_out.get(idx + 2).filter(|s| s.parse::<i32>().is_ok()),
                ) {
                    if !cur_sys_is_cutaway {
                        if body_staff >= active_transposes.len() {
                            active_transposes.resize(body_staff + 1, None);
                        }
                        active_transposes[body_staff] = Some((dia, chr));
                    }
                    idx += 3;
                    continue;
                }
            }
            idx += 1;
        }

        let mut owned_page: Vec<String> = page_out.into_iter().map(String::from).collect();
        if let Some(prev) = stitched_pages.last_mut() {
            let _ = try_merge_partial_bar(prev, &mut owned_page);
        }
        if !owned_page.is_empty() {
            stitched_pages.push(owned_page);
        }
    }

    if stitched_pages.is_empty() {
        return String::new();
    }

    let total_toks: usize =
        stitched_pages.iter().map(Vec::len).sum::<usize>() + stitched_pages.len() - 1;
    let mut joined: Vec<&str> = Vec::with_capacity(total_toks);
    for (idx, p) in stitched_pages.iter().enumerate() {
        if idx > 0 {
            joined.push("<page>");
        }
        for tok in p {
            joined.push(tok.as_str());
        }
    }
    joined.join(" ")
}

fn key_token(fifths: i32) -> String {
    if fifths < 0 {
        format!("key{fifths}")
    } else {
        format!("key+{fifths}")
    }
}

fn midi_of(step: char, octave: i32, alter: i32) -> i32 {
    crate::pitch::pitch_to_midi(step, alter, octave)
}

/// Gaps at or below this (beats) are swallowed, not filled: onsets are
/// quantized to 0.001 and every fill injects up to half a quantum, so
/// sub-quantum gaps are indistinguishable from rounding noise. Real
/// silence is at least a tick (1/division beats); swallowing only
/// affects sub-tick slivers the scorer cannot see anyway.
const GAP_MIN_BEATS: f64 = 0.0015;

/// Emit one or more `rest` tokens summing to `written` beats (greedy
/// largest-first, same table as [`duration_token`]). Gaps spanning
/// several beats need several rests. A leftover at or below a quantum
/// is rounding slop (quantum error amplifies under nested scales),
/// not real time, and is swallowed; anything larger below a 128th is
/// un-notatable and fails loudly.
///
/// `resid` carries the residual-dust bound when the emitting voice sits
/// inside a real (ratio-backed) tuplet span: `Some(max_snap)` allows the
/// sub-64th greedy remainder to snap to the 64th grid (drop it when it
/// rounds to zero, else one 64th rest) provided the snap moves timing by
/// at most `max_snap` beats. Callers pass `None` in straight time, so
/// straight-time untypeable gaps still fail closed. `None` also keeps
/// structural remainders loud: the corpus-censused bound
/// (`4 * scale * GAP_MIN_BEATS`, at most ~0.0135 beats) sits well below
/// half a 64th, so only quantum-amplified dust (ds0324-7: 0.065 written
/// for a true 64th under a 1.40625 nested scale) snaps — never a real
/// non-dyadic silence.
#[cfg(test)]
fn emit_rest(
    out: &mut Vec<String>,
    written: f64,
    measure: u32,
    tol: f64,
    resid: Option<f64>,
) -> Result<(), String> {
    emit_rest_with_v4(out, written, measure, tol, resid, "rest", false)
}

fn emit_rest_with_v4(
    out: &mut Vec<String>,
    written: f64,
    measure: u32,
    tol: f64,
    resid: Option<f64>,
    rest_tok: &str,
    v4: bool,
) -> Result<(), String> {
    // Atomic: callers emit a wrapper bracket for the whole gap when
    // this fails, so a partial prefix here would double-fill decode's
    // cursor (e.g. half-dot + 16th + 64th, then a whole+quarter wrapper
    // covering the same gap again — observed as +150-tick shifts and
    // cross-bar spills on triplet-grid late entries). Record `mark` and
    // truncate `out` on error to avoid staging into a separate Vec.
    let mark = out.len();
    let table = if v4 {
        DURATION_TABLE_V4
    } else {
        DURATION_TABLE
    };
    let mut rem = written;
    while rem > tol {
        // Match within the tolerance: quantum-rounded values land on
        // rounding ties (0.333 x 3/2 = 0.4995 vs an eighth), and
        // snapping recovers the tick-exact intent. Anything farther
        // than the tolerance from every unit is genuinely un-notatable.
        // Callers pass a scale-aware tolerance (gap-space quantum times
        // the written-space amplification): residue dust grows with the
        // span product, so a fixed quantum would reject exactly-typed
        // gaps under nested brackets (ds0134: 0.498 vs an eighth under
        // a (3,2) wrapper). Decoded timing shifts stay within one
        // gap-space quantum either way.
        let Some(&(typ, val, dots)) = table.iter().find(|(_, v, _)| *v <= rem + tol) else {
            // Greedy is stuck with a sub-128th remainder (failure implies
            // `rem < 128th - tol`: anything larger would have matched the
            // 128th row). Inside a real tuplet span this is quantum dust
            // amplified by the nesting product, so snap it to the grid;
            // in straight time (or past the dust bound) stay loud.
            const SIXTY_FOURTH: f64 = 0.0625;
            if let Some(cap) = resid {
                let n = (rem / SIXTY_FOURTH).round();
                if (n == 0.0 || n == 1.0) && (rem - n * SIXTY_FOURTH).abs() <= cap {
                    if n == 1.0 {
                        out.push(rest_tok.to_string());
                        out.push("64th".to_string());
                    }
                    return Ok(());
                }
            }
            out.truncate(mark);
            return Err(format!(
                "untypeable rest gap {written} at measure {measure}"
            ));
        };
        out.push(rest_tok.to_string());
        out.push(typ.to_string());
        for _ in 0..dots {
            out.push("dot".to_string());
        }
        rem -= val;
    }
    Ok(())
}

/// Written-to-performed scale of a voice's open spans: the product of
/// actual/normal over the stack. A note's performed duration is its
/// written beats divided by this; a silent gap's written rest is the
/// gap times this.
fn span_scale_an(open: &TupletSpans, key: (u32, u32)) -> f64 {
    open.get(&key).map_or(1.0, |s| {
        s.iter()
            .map(|((a, n), _, _)| *a as f64 / *n as f64)
            .product()
    })
}

/// Output dialect for `bekern` token emission.
///
/// - [`BekernDialect::V1`]: canonical legacy `bekern+` (byte-identical default).
/// - [`BekernDialect::V2`]: `bekern+v2` (`<staff>`, cursor-anchored dynamics,
///   extended dynamics/articulations, `tup-open A N` / `tup-close`).
/// - [`BekernDialect::Full`]: 4-layer `bekern-full` (`<schema:full>`, Layer 0
///   structure/multi-part/navigation, Layer 1 microtones/beams/percussion/TAB/
///   `tup-open-N:M`/`<chord>`/`xstaff-N`, Layer 2 lossless expressive split &
///   numbered spanners, Layer 3 end-of-system anchored text/lyrics blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BekernDialect {
    #[default]
    V1,
    V2,
    Full,
    FullV4,
    FullV5,
}

fn emit_tuplet_start(out: &mut Vec<String>, ratio: (u32, u32), dialect: BekernDialect) {
    match dialect {
        BekernDialect::V1 => out.push(format!("tuplet-start-{}-{}", ratio.0, ratio.1)),
        BekernDialect::V2 => {
            out.push("tup-open".to_string());
            out.push(ratio.0.to_string());
            out.push(ratio.1.to_string());
        }
        BekernDialect::Full | BekernDialect::FullV4 | BekernDialect::FullV5 => {
            out.push(format!("tup-open-{}:{}", ratio.0, ratio.1));
        }
    }
}

fn emit_tuplet_stop(out: &mut Vec<String>, dialect: BekernDialect) {
    out.push(
        match dialect {
            BekernDialect::V1 => "tuplet-stop",
            BekernDialect::V2
            | BekernDialect::Full
            | BekernDialect::FullV4
            | BekernDialect::FullV5 => "tup-close",
        }
        .to_string(),
    );
}

/// Emit a deferred `tuplet-stop` (or `tup-close` in `v2`/`full`): pop the key's span
/// (validating the number the stop was deferred with) and push the token. Decode
/// sees the token while positioned in the stopped note's chord-run segment, so
/// the pop routes to the right stack.
fn flush_stop(
    out: &mut Vec<String>,
    open: &mut TupletSpans,
    key: (u32, u32),
    num: u32,
    measure: u32,
    dialect: BekernDialect,
) -> Result<(), String> {
    match open.get_mut(&key).and_then(|s| s.pop()) {
        Some((_, open_num, _)) if open_num == num => {
            emit_tuplet_stop(out, dialect);
            Ok(())
        }
        _ => Err(format!(
            "unmatched tuplet-stop (number {num}) at measure {measure}"
        )),
    }
}

fn emit_volta_tokens(out: &mut Vec<String>, v: &str, v4: bool) {
    if !v4 {
        if v == "volta-1" || v.starts_with("volta-1,") {
            out.push("volta-1".to_string());
        } else {
            out.push("volta-2".to_string());
        }
        return;
    }
    let body = v.strip_prefix("volta-").unwrap_or(v);
    let mut parts: Vec<String> = Vec::new();
    for raw in body.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((a_s, b_s)) = raw.split_once('-') {
            if let (Ok(a), Ok(b)) = (a_s.trim().parse::<u32>(), b_s.trim().parse::<u32>()) {
                if a >= 1 && b >= a && b - a <= 32 {
                    for n in a..=b {
                        parts.push(n.to_string());
                    }
                    continue;
                }
            }
        }
        parts.push(raw.to_string());
    }
    if parts.is_empty() {
        out.push("volta-2".to_string());
    } else if parts.len() == 1 {
        if parts[0].parse::<u32>().is_ok_and(|n| (1..=8).contains(&n)) {
            out.push(format!("volta-{}", parts[0]));
        } else {
            out.push("volta-open".to_string());
            out.push(parts[0].clone());
            out.push("volta-close".to_string());
        }
    } else {
        out.push("volta-open".to_string());
        for (idx, p) in parts.iter().enumerate() {
            if idx > 0 {
                out.push("volta-comma".to_string());
            }
            out.push(p.clone());
        }
        out.push("volta-close".to_string());
    }
}

fn is_v4_nav_dir(d: &str) -> bool {
    d.starts_with("nav-") || matches!(d, "segno-double" | "coda-double")
}

fn emit_harp_pedal_tokens(out: &mut Vec<String>, spec: &str) {
    out.push("<harp-pedal>".to_string());
    let trimmed = spec.trim();
    if trimmed.contains(' ') {
        for tok in trimmed.split_whitespace() {
            out.push(tok.to_string());
        }
    } else {
        for ch in trimmed.chars() {
            match ch {
                'b' | 'B' | '♭' => out.push("harp-flat".to_string()),
                'n' | 'N' | '♮' => out.push("harp-nat".to_string()),
                '#' | '♯' => out.push("harp-sharp".to_string()),
                _ => {}
            }
        }
    }
}

fn emit_v4_inline_dir(out: &mut Vec<String>, d: &str) {
    if let Some(style) = d.strip_prefix("bar-mid:") {
        out.push("<bar-mid>".to_string());
        let btok = if style.is_empty() || style == "single" {
            "bar"
        } else if style.starts_with("bar-") {
            style
        } else {
            match style {
                "double" | "light-light" => "bar-double",
                "light-heavy" => "bar-light-heavy",
                "dashed" => "bar-dashed",
                "dotted" => "bar-dotted",
                "none" => "bar-none",
                "tick" => "bar-tick",
                "short" => "bar-short",
                "heavy" => "bar-heavy",
                "heavy-light" => "bar-heavy-light",
                "heavy-heavy" => "bar-heavy-heavy",
                "mensurstrich" => "bar-mensurstrich",
                _ => "bar",
            }
        };
        out.push(btok.to_string());
    } else if let Some(tok) = d.strip_prefix("caut:") {
        out.push("<caut>".to_string());
        for w in tok.split_whitespace() {
            out.push(w.to_string());
        }
    } else if let Some(spec) = d.strip_prefix("key-custom:") {
        out.push("key-custom-open".to_string());
        for entry in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some((step, alt)) = entry.split_once(':') {
                out.push(step.trim().to_string());
                let alt_t = alt.trim();
                if let Ok(a) = alt_t.parse::<i32>() {
                    out.push(format!("a{a}"));
                } else {
                    out.push(alt_t.to_string());
                }
            } else {
                for w in entry.split_whitespace() {
                    out.push(w.to_string());
                }
            }
        }
        out.push("key-custom-close".to_string());
    } else if let Some(spec) = d.strip_prefix("harp-pedal:") {
        emit_harp_pedal_tokens(out, spec);
    } else if let Some(cnt) = d
        .strip_prefix("rep-count:")
        .or_else(|| d.strip_prefix("rep-count "))
    {
        out.push("rep-count".to_string());
        out.push(cnt.trim().to_string());
    } else if let Some(inner) = d.strip_prefix("fret-grid:") {
        out.push("<fret-grid>".to_string());
        for w in inner.split_whitespace() {
            out.push(w.to_string());
        }
        out.push("</fret-grid>".to_string());
    } else if let Some(inner) = d.strip_prefix("tempo-eq:") {
        out.push("<tempo-eq>".to_string());
        for w in inner.split_whitespace() {
            out.push(w.to_string());
        }
        out.push("</tempo-eq>".to_string());
    } else if let Some(v) = d
        .strip_prefix("slash-except-voice:")
        .or_else(|| d.strip_prefix("slash-except-voice "))
    {
        out.push("slash-except-voice".to_string());
        out.push(v.trim().to_string());
    } else if let Some(v) = d
        .strip_prefix("brep-except-voice:")
        .or_else(|| d.strip_prefix("brep-except-voice "))
    {
        out.push("brep-except-voice".to_string());
        out.push(v.trim().to_string());
    } else {
        out.push(d.to_string());
    }
}

fn emit_v4_inline_text_span(out: &mut Vec<String>, tag: &str, text: &str, v4: bool) -> bool {
    match tag {
        "<fret-grid>" => {
            if v4 {
                out.push("<fret-grid>".to_string());
                for w in text.split_whitespace() {
                    out.push(w.to_string());
                }
                out.push("</fret-grid>".to_string());
            }
            true
        }
        "<tempo-eq>" => {
            if v4 {
                out.push("<tempo-eq>".to_string());
                for w in text.split_whitespace() {
                    out.push(w.to_string());
                }
                out.push("</tempo-eq>".to_string());
            }
            true
        }
        "<harp-pedal>" => {
            if v4 {
                emit_harp_pedal_tokens(out, text);
            }
            true
        }
        "<numeral>" => !v4, // handled inline (suppressed) when !v4, routed to sys_text_spans when v4
        _ => false,
    }
}

fn emit_full_text_spans(
    out: &mut Vec<String>,
    sys_text_spans: &mut Vec<(String, usize, String)>,
    sys_note_idx: usize,
    spans: &[(String, String, f64)],
    v4: bool,
    v5: bool,
) {
    if !v5 {
        for (tag, text, _) in spans {
            if !emit_v4_inline_text_span(out, tag, text, v4) {
                sys_text_spans.push((tag.clone(), sys_note_idx, text.clone()));
            }
        }
        return;
    }

    let mut tempo_items: Vec<&str> = Vec::new();
    let mut harm_items: Vec<(f64, &str)> = Vec::new();
    let mut other_items: Vec<(&str, &str)> = Vec::new();
    for (tag, text, off) in spans {
        match tag.as_str() {
            "<tempo>" => tempo_items.push(text.as_str()),
            "<harm>" => harm_items.push((*off, text.as_str())),
            _ => other_items.push((tag.as_str(), text.as_str())),
        }
    }

    if !tempo_items.is_empty() {
        for route in super::v5_canon::canonicalize_tempo_items_v5(&tempo_items) {
            match route {
                super::v5_canon::TempoV5Routing::Native(p) => {
                    out.push("<tempo-open>".to_string());
                    out.extend(p.canonical_tokens());
                    out.push("<tempo-close>".to_string());
                }
                super::v5_canon::TempoV5Routing::Split {
                    native_met,
                    prose_words,
                } => {
                    out.push("<tempo-open>".to_string());
                    out.extend(native_met.canonical_tokens());
                    out.push("<tempo-close>".to_string());
                    sys_text_spans.push(("<tempo>".to_string(), sys_note_idx, prose_words));
                }
                super::v5_canon::TempoV5Routing::Prose(w) => {
                    sys_text_spans.push(("<tempo>".to_string(), sys_note_idx, w));
                }
                super::v5_canon::TempoV5Routing::TempoEq(eq) => {
                    out.push("<tempo-eq>".to_string());
                    for w in eq.split_whitespace() {
                        out.push(w.to_string());
                    }
                    out.push("</tempo-eq>".to_string());
                }
                super::v5_canon::TempoV5Routing::Drop => {}
            }
        }
    }

    if !harm_items.is_empty() {
        harm_items.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (off, text) in harm_items {
            if let Some(p) = super::v5_canon::canonicalize_harmony_to_v5(text, off) {
                out.push("<harm-open>".to_string());
                out.extend(super::v5_canon::harm_v5_canonical_tokens(&p, true));
                out.push("<harm-close>".to_string());
            }
        }
    }

    for (tag, text) in other_items {
        if !emit_v4_inline_text_span(out, tag, text, v4) {
            sys_text_spans.push((tag.to_string(), sys_note_idx, text.to_string()));
        }
    }
}

/// Flatten events + headers to bekern tokens. Returns the tokens and
/// the skip count: grace rests (no engraved duration to steal) plus
/// bar-overflow spacing rests (written rests starting at or past their
/// bar's nominal capacity, e.g. invisible `print-object="no"` layout
/// spacing — keeping them would leak them into the next bar's rendering
/// and shift its voice).
pub fn to_bekern(
    events: &[BekernNote],
    headers: &[StaffHeader],
) -> Result<(Vec<String>, usize), String> {
    to_bekern_inner(events, headers, BekernDialect::V1)
}

/// Flatten events + headers to `bekern+v2` tokens: explicit `<staff>`
/// delimiters in multi-staff measures, cursor-anchored inline dynamics/hairpins/
/// ottavas/mid-bar context changes, extended 15-token dynamics, 13-token
/// articulations/ornaments/technical, `cue`, `xstaff-up`/`xstaff-down`, and
/// `volta-1`/`volta-2`.
pub fn to_bekern_v2(
    events: &[BekernNote],
    headers: &[StaffHeader],
) -> Result<(Vec<String>, usize), String> {
    to_bekern_inner(events, headers, BekernDialect::V2)
}

/// Flatten events + headers to 4-layer `bekern-full` tokens (`<schema:full>`).
pub fn to_bekern_full(
    events: &[BekernNote],
    headers: &[StaffHeader],
) -> Result<(Vec<String>, usize), String> {
    to_bekern_inner(events, headers, BekernDialect::Full)
}

/// Flatten events + headers to `bekern_v4` tokens (opt-in Phase-6 closed-set extensions).
pub fn to_bekern_v4(
    events: &[BekernNote],
    headers: &[StaffHeader],
) -> Result<(Vec<String>, usize), String> {
    to_bekern_inner(events, headers, BekernDialect::FullV4)
}

/// Flatten events + headers to `bekern_v5` tokens (native closed-set inline harmony and tempo/metronome).
pub fn to_bekern_v5(
    events: &[BekernNote],
    headers: &[StaffHeader],
) -> Result<(Vec<String>, usize), String> {
    to_bekern_inner(events, headers, BekernDialect::FullV5)
}

/// Flatten events + headers using the selected [`BekernDialect`].
pub fn to_bekern_with_dialect(
    events: &[BekernNote],
    headers: &[StaffHeader],
    dialect: BekernDialect,
) -> Result<(Vec<String>, usize), String> {
    to_bekern_inner(events, headers, dialect)
}

fn to_bekern_inner(
    events: &[BekernNote],
    headers: &[StaffHeader],
    dialect: BekernDialect,
) -> Result<(Vec<String>, usize), String> {
    let v2 = matches!(
        dialect,
        BekernDialect::V2 | BekernDialect::Full | BekernDialect::FullV4 | BekernDialect::FullV5
    );
    let full = matches!(
        dialect,
        BekernDialect::Full | BekernDialect::FullV4 | BekernDialect::FullV5
    );
    let v4 = matches!(dialect, BekernDialect::FullV4 | BekernDialect::FullV5);
    let v5 = dialect == BekernDialect::FullV5;
    let mut heads: Vec<&StaffHeader> = headers.iter().collect();
    heads.sort_by_key(|h| h.staff);
    let mut out = Vec::with_capacity(events.len() * 4 + heads.len() * 3 + 16);
    if full {
        out.push("<schema:full>".to_string());
        let mut cur_part: Option<u32> = None;
        for h in &heads {
            if let Some(hf) = h.full.as_deref() {
                if let Some(gs) = &hf.group_start {
                    if v4 {
                        if matches!(
                            gs.as_str(),
                            "brace"
                                | "bracket"
                                | "barline"
                                | "square"
                                | "line"
                                | "group-none"
                                | "none"
                        ) {
                            out.push("<group>".to_string());
                            out.push(if gs == "none" {
                                "group-none".to_string()
                            } else {
                                gs.clone()
                            });
                        }
                    } else if matches!(gs.as_str(), "brace" | "bracket" | "barline" | "line") {
                        out.push("<group>".to_string());
                        out.push(if gs == "line" {
                            "barline".to_string()
                        } else {
                            gs.clone()
                        });
                    }
                }
                if cur_part != Some(hf.part_index) {
                    out.push("<part>".to_string());
                    if let Some(pname) = hf
                        .part_name
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        out.push("<part_name>".to_string());
                        for w in pname.split_whitespace() {
                            out.push(w.to_string());
                        }
                        out.push("</text_span>".to_string());
                    }
                    cur_part = Some(hf.part_index);
                }
                out.push("<staff-def>".to_string());
                if let Some(lines) = hf.staff_lines {
                    if lines != 5 {
                        out.push(format!("lines-{lines}"));
                    }
                }
                if let Some(tuning) = &hf.staff_tuning {
                    if v4 || matches!(tuning.as_str(), "tuning-guitar-std" | "tuning-lute-ren") {
                        out.push(tuning.clone());
                    }
                }
            } else {
                if cur_part.is_none() {
                    out.push("<part>".to_string());
                    cur_part = Some(0);
                }
                out.push("<staff-def>".to_string());
            }
            out.push(clef_token_with_v4(
                h.clef_sign,
                h.clef_line,
                h.clef_octave_change,
                v4,
            ));
            out.push(key_token(h.key_fifths));
            emit_time_tokens(
                &mut out,
                h.beats,
                h.beat_type,
                h.full.as_deref().and_then(|x| x.time_symbol.as_deref()),
                h.full.as_deref().and_then(|x| x.time_beats_expr.as_deref()),
                v4,
            );
            if let Some(hf) = h.full.as_deref() {
                if let Some((dia, chr)) = hf.transpose {
                    out.push("<transpose>".to_string());
                    out.push(dia.to_string());
                    out.push(chr.to_string());
                }
                if v4 && hf.group_stop {
                    out.push("<group-stop>".to_string());
                }
            }
        }
    } else {
        for h in &heads {
            out.push(clef_token_with_v4(
                h.clef_sign,
                h.clef_line,
                h.clef_octave_change,
                false,
            ));
            out.push(key_token(h.key_fifths));
            out.push(format!("time-{}-{}", h.beats, h.beat_type));
        }
    }
    // Nominal bar capacity in beats per measure: the score-initial
    // signature, overridden from each mid-stream time change's carrier
    // measure on (last-wins per measure in walk order). Rests starting
    // at or past their measure's capacity are bar-overflow spacing
    // (e.g. invisible `print-object="no"` layout rests): they belong to
    // no bar's content — a rest exactly at the barline would otherwise
    // render at the next bar's head and shift its voice.
    let initial_cap = heads
        .first()
        .map(|h| h.beats as f64 * 4.0 / h.beat_type.max(1) as f64)
        .unwrap_or(4.0);
    let mut sig_by_measure: std::collections::BTreeMap<u32, f64> =
        std::collections::BTreeMap::new();
    for e in events.iter() {
        if let Some((b, t)) = e.time_change {
            sig_by_measure.insert(e.measure, b as f64 * 4.0 / t.max(1) as f64);
        }
    }
    let cap_for = |m: u32| -> f64 {
        sig_by_measure
            .range(..=m)
            .next_back()
            .map_or(initial_cap, |(_, &sig)| sig)
    };
    let mut evs: Vec<&BekernNote> = Vec::with_capacity(events.len());
    let mut graces = 0usize;
    // Carrier marks attached to skipped grace rests or bar-overflow
    // spacing rests are preserved per measure so dynamics, hairpins,
    // mid-stream headers, and barlines are never silently dropped.
    let mut skipped_clef: std::collections::HashMap<(u32, u32), (char, u32, Option<i32>)> =
        std::collections::HashMap::new();
    let mut skipped_key: std::collections::HashMap<(u32, u32), i32> =
        std::collections::HashMap::new();
    let mut skipped_time: std::collections::HashMap<(u32, u32), (u32, u32)> =
        std::collections::HashMap::new();
    let mut skipped_time_v4: std::collections::HashMap<
        (u32, u32),
        (Option<String>, Option<String>),
    > = std::collections::HashMap::new();
    let mut skipped_dyn: std::collections::HashMap<(u32, u32), Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_v4_dyns: std::collections::HashMap<(u32, u32), Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_hairpin: std::collections::HashMap<(u32, u32), Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_bleft: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    let mut skipped_bright: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    let mut skipped_v4_bright: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    let mut skipped_ottava: std::collections::HashMap<(u32, u32), String> =
        std::collections::HashMap::new();
    let mut skipped_volta: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    let mut skipped_volta_stop: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    let mut skipped_pickup: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut skipped_multirest: std::collections::HashMap<u32, u32> =
        std::collections::HashMap::new();
    let mut skipped_mrep: std::collections::HashMap<(u32, u32), u32> =
        std::collections::HashMap::new();
    let mut skipped_staff_hidden: std::collections::HashSet<(u32, u32)> =
        std::collections::HashSet::new();
    let mut skipped_slash_style: std::collections::HashMap<(u32, u32), bool> =
        std::collections::HashMap::new();
    let mut skipped_slash_use_stems: std::collections::HashSet<(u32, u32)> =
        std::collections::HashSet::new();
    let mut skipped_beat_repeat: std::collections::HashMap<(u32, u32), u8> =
        std::collections::HashMap::new();
    let mut skipped_inst_change: std::collections::HashSet<(u32, u32)> =
        std::collections::HashSet::new();
    let mut skipped_transpose: std::collections::HashMap<(u32, u32), (i32, i32)> =
        std::collections::HashMap::new();
    let mut skipped_nav: std::collections::HashMap<u32, Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_num_hp: std::collections::HashMap<(u32, u32), Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_ott15: std::collections::HashMap<(u32, u32), Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_pedals: std::collections::HashMap<(u32, u32), Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_v4_nav: std::collections::HashMap<u32, Vec<String>> =
        std::collections::HashMap::new();
    let mut skipped_v4_dirs: std::collections::HashMap<(u32, u32), Vec<String>> =
        std::collections::HashMap::new();
    type SkippedTextSpansMap = std::collections::HashMap<(u32, u32), Vec<(String, String, f64)>>;
    let mut skipped_text_spans: SkippedTextSpansMap = std::collections::HashMap::new();
    let mut stash_skipped = |e: &BekernNote| {
        let ms = (e.measure, e.staff);
        if let Some(c) = e.clef_change {
            skipped_clef.insert(ms, c);
        }
        if let Some(k) = e.key_change {
            skipped_key.insert(ms, k);
        }
        if let Some(t) = e.time_change {
            skipped_time.insert(ms, t);
        }
        if v2 {
            if !e.extra_dynamics.is_empty() {
                skipped_dyn
                    .entry(ms)
                    .or_default()
                    .extend(e.extra_dynamics.iter().cloned());
            }
            if let Some(d) = e.v2_dynamic.as_ref().or(e.dynamic.as_ref()) {
                skipped_dyn.entry(ms).or_default().push(d.clone());
            }
        } else if let Some(d) = &e.dynamic {
            skipped_dyn.entry(ms).or_default().push(d.clone());
        }
        if !(full
            && e.full
                .as_deref()
                .is_some_and(|f| !f.numbered_hairpins.is_empty()))
        {
            if v2 && !e.extra_hairpins.is_empty() {
                skipped_hairpin
                    .entry(ms)
                    .or_default()
                    .extend(e.extra_hairpins.iter().cloned());
            }
            if let Some(h) = &e.hairpin {
                skipped_hairpin.entry(ms).or_default().push(h.clone());
            }
        }
        if let Some(o) = &e.ottava {
            skipped_ottava.insert(ms, o.clone());
        }
        if let Some(b) = &e.barline_left {
            skipped_bleft.insert(e.measure, b.clone());
        }
        if let Some(b) = &e.barline_right {
            skipped_bright.insert(e.measure, b.clone());
        }
        if let Some(v) = &e.volta {
            skipped_volta.insert(e.measure, v.clone());
        }
        if full {
            if let Some(ef) = e.full.as_deref() {
                if ef.pickup {
                    skipped_pickup.insert(e.measure);
                }
                if let Some(mr) = ef.multirest {
                    skipped_multirest.insert(e.measure, mr);
                }
                if let Some(mrep) = ef.measure_repeat {
                    skipped_mrep.insert(ms, mrep);
                }
                if ef.staff_hidden {
                    skipped_staff_hidden.insert(ms);
                }
                if let Some(sl) = ef.slash_style {
                    skipped_slash_style.insert(ms, sl);
                }
                if ef.slash_use_stems {
                    skipped_slash_use_stems.insert(ms);
                }
                if let Some(br) = ef.beat_repeat {
                    skipped_beat_repeat.insert(ms, br);
                }
                if let Some(vs) = &ef.volta_stop {
                    skipped_volta_stop.insert(e.measure, vs.clone());
                }
                if let Some(v4b) = &ef.v4_barline_right {
                    skipped_v4_bright.insert(e.measure, v4b.clone());
                }
                if ef.time_symbol.is_some() || ef.time_beats_expr.is_some() {
                    skipped_time_v4
                        .insert(ms, (ef.time_symbol.clone(), ef.time_beats_expr.clone()));
                }
                if ef.inst_change.is_some() {
                    skipped_inst_change.insert(ms);
                }
                if let Some(tr) = ef.transpose_change {
                    skipped_transpose.insert(ms, tr);
                }
                if !ef.navigation.is_empty() {
                    skipped_nav
                        .entry(e.measure)
                        .or_default()
                        .extend(ef.navigation.iter().cloned());
                }
                if !ef.numbered_hairpins.is_empty() {
                    skipped_num_hp
                        .entry(ms)
                        .or_default()
                        .extend(ef.numbered_hairpins.iter().cloned());
                }
                if !ef.ottava_15.is_empty() {
                    skipped_ott15
                        .entry(ms)
                        .or_default()
                        .extend(ef.ottava_15.iter().cloned());
                }
                if !ef.pedals.is_empty() {
                    skipped_pedals
                        .entry(ms)
                        .or_default()
                        .extend(ef.pedals.iter().cloned());
                }
                if !ef.v4_dynamics.is_empty() {
                    skipped_v4_dyns
                        .entry(ms)
                        .or_default()
                        .extend(ef.v4_dynamics.iter().cloned());
                }
                if !ef.v4_directions.is_empty() {
                    for d in &ef.v4_directions {
                        if is_v4_nav_dir(d) {
                            skipped_v4_nav.entry(e.measure).or_default().push(d.clone());
                        } else {
                            skipped_v4_dirs.entry(ms).or_default().push(d.clone());
                        }
                    }
                }
                if !ef.text_spans.is_empty() {
                    let entry = skipped_text_spans.entry(ms).or_default();
                    for (si, (tag, text)) in ef.text_spans.iter().enumerate() {
                        let off = if tag == "<harm>" {
                            ef.harm_offsets
                                .iter()
                                .find(|&&(i, _)| i == si)
                                .map(|&(_, d)| d)
                                .unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        entry.push((tag.clone(), text.clone(), off));
                    }
                }
            }
        }
    };
    for e in events {
        // Only grace rests are un-notatable (no engraved duration to
        // steal); pitched grace notes emit `grace` + duration + pitch.
        if e.grace && e.pitch.is_none() {
            stash_skipped(e);
            graces += 1;
            continue;
        }
        // Whole-bar rests start at zero and never hit the overflow bar.
        if e.pitch.is_none() && !e.measure_rest && e.onset >= cap_for(e.measure) {
            stash_skipped(e);
            graces += 1;
            continue;
        }
        evs.push(e);
    }
    // Canonical per-measure (staff, voice) ordering (I1): group events
    // contiguously by ascending (staff, voice) within each measure, then
    // by onset, grace-first, and MIDI pitch. Every measure emits voice
    // segments in a single strictly monotonic `voice-1`, `voice-2`, ...
    // sequence independent of XML voice declaration order or late-entry
    // onsets. The sort is stable, so all other ties keep document order
    // (chord runs stay adjacent).
    evs.sort_by(|a, b| {
        a.measure
            .cmp(&b.measure)
            .then(a.staff.cmp(&b.staff))
            .then(a.voice.cmp(&b.voice))
            .then(a.onset.total_cmp(&b.onset))
            .then((!a.grace).cmp(&!b.grace))
            .then(a.grace_seq.cmp(&b.grace_seq))
            .then(midi_key(a).cmp(&midi_key(b)))
            .then(pitch_tie_key(a).cmp(&pitch_tie_key(b)))
    });
    let first_measure = evs.first().map(|e| e.measure);
    let mut measure = 0u32;
    let mut started = false;
    // Open tuplet spans per (staff, voice): `(ratio, number)` stack, so
    // nested tuplets and page-cut continuations stay deterministic.
    let mut open: TupletSpans = std::collections::HashMap::new();
    // A stop is deferred past the stopped note's same-onset chord run:
    // the chord tones belong to the stopped note's bracket, so the span
    // must stay open (and scaled) through them. The pop happens now
    // (bookkeeping), the token is emitted at the next non-chord event,
    // at the barline, or at end of stream — never mid-chord. Without
    // this, chord tones after a stop would open phantom implicit spans.
    let mut deferred_stops: Vec<((u32, u32), u32)> = Vec::new();
    let mut last_ratio_stops: Option<((u32, u32), Vec<u32>)> = None;
    // Visual-only bracket balance per (staff, voice): numbers of
    // `<tuplet type="start">` markers seen with NO time-modification
    // (no timing span opened for them). A later no-ratio stop consumes
    // one pending number of the same value; a stop with nothing pending
    // is a stray and fails closed. Chord-tone duplicates of the root's
    // markers are idempotent via `last_visual_*` (same (key, number) on
    // the same onset skips), mirroring the ratio-stop single slot.
    let mut pending_visual: std::collections::HashMap<(u32, u32), Vec<u32>> =
        std::collections::HashMap::new();
    let mut last_visual_start: Option<((u32, u32), u32)> = None;
    let mut last_visual_stop: Option<((u32, u32), u32)> = None;
    // Per-voice performed-time cursor (beats, measure-relative): the
    // import cursor advances through un-notated silence (late-entering
    // voices, `<forward>` gaps) with no same-key events, but token
    // streams carry no positions — without an explicit rest here,
    // decode would place every later note of this voice too early.
    // Tracks decode's cursor (performed durations under open spans),
    // reset each bar like the import cursor.
    let mut pos: std::collections::HashMap<(u32, u32), f64> = std::collections::HashMap::new();
    // Measure of each voice's last event: a span left open across a
    // barline whose voice then stays silent for whole bars is unclosed
    // in the source (its stop marker is missing), not a bracket
    // continuing here. Recency (not a same-measure flag) tells a live
    // cross-bar bracket from a stale one.
    let mut live: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    // Spans split at barlines (decode resets per-measure cursors and
    // cannot carry a span across `bar`): pre-bar tails closed here,
    // reopened below on the key's next event with identical stacks.
    // Sorted keys keep emission deterministic.
    let mut reopen: TupletSpans = std::collections::HashMap::new();
    // Previous emitted event's (measure, onset, staff, voice, pitched):
    // a pitched note repeating all five is a chord tone, marked `chord`
    // (without the marker the stream cannot tell chords from sequential
    // same-voice notes).
    // Previous event key: (measure, onset, staff, voice, pitched,
    // grace, grace_seq). The grace + grace_seq bits keep chord detection
    // honest: a grace note and the note it ornaments share onset/staff/voice
    // but are sequential, and two sequential grace notes have distinct
    // `grace_seq` (only simultaneous `<grace/><chord/>` pairs share
    // `grace_seq` and emit `chord`).
    let mut prev: Option<(u32, f64, u32, u32, bool, bool, u32)> = None;
    // Voice segments per measure: (staff, voice) -> 1-based appearance
    // number, kept for the whole measure. A marker is emitted on EVERY
    // voice run (including reappearances with their original number):
    // token order interleaves voices by onset, so first-appearance-only
    // markers would strand later runs in the wrong decode segment.
    // Without these markers decode cannot invert multi-voice bars.
    let mut seg_of: std::collections::HashMap<(u32, u32), u32> = std::collections::HashMap::new();
    let mut prev_key: Option<(u32, u32)> = None;
    let mut cur_staff_slot: usize = 0;
    // Closing barline style of the measure being built (last-wins
    // across its events): emitted instead of `bar` at the close.
    let mut pending_right: Option<String> = None;
    let mut pending_right_v4: Option<String> = None;
    let mut pending_volta_stop: Option<String> = None;
    // Layer 3 end-of-system anchored text/lyrics collectors (only populated in `Full`).
    let mut sys_note_idx: usize = 0;
    let mut sys_lyrics: std::collections::BTreeMap<u32, Vec<(usize, String, String)>> =
        std::collections::BTreeMap::new();
    let mut sys_text_spans: Vec<(String, usize, String)> = Vec::new();
    // W3C `<multirest> multirest-N <closing_barline>` collapse (in `Full` mode):
    // emit without inline `bar-rest` so `decode.rs` unambiguously distinguishes
    // collapsed W3C multirests from legacy uncollapsed streams, and propagate
    // Measure `m+N-1`'s right barline when `m+1..=m+N-1` are contiguous pure
    // rest bars across all staves with no mid-span attributes.
    let mut collapsed_mr_head: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut collapsed_mr_tail: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut propagated_mr_bright: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    let mut propagated_mr_v4_bright: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    let mut propagated_mr_volta_stop: std::collections::HashMap<u32, String> =
        std::collections::HashMap::new();
    type MrSpanVec = Vec<(String, String, f64)>;
    let mut mr_head_tempo_spans: std::collections::HashMap<u32, MrSpanVec> =
        std::collections::HashMap::new();
    let mut mr_head_other_spans: std::collections::HashMap<u32, MrSpanVec> =
        std::collections::HashMap::new();
    let mut mr_head_all_spans: std::collections::HashMap<u32, MrSpanVec> =
        std::collections::HashMap::new();
    let mut mr_head_navs: std::collections::HashMap<u32, Vec<String>> =
        std::collections::HashMap::new();
    let mut mr_head_v4_navs: std::collections::HashMap<u32, Vec<String>> =
        std::collections::HashMap::new();
    let mut mr_head_voltas: std::collections::HashMap<u32, Vec<String>> =
        std::collections::HashMap::new();
    let mut mr_head_blefts: std::collections::HashMap<u32, Vec<String>> =
        std::collections::HashMap::new();
    if full {
        let mut by_meas: std::collections::BTreeMap<u32, Vec<&BekernNote>> =
            std::collections::BTreeMap::new();
        for ev in &evs {
            by_meas.entry(ev.measure).or_default().push(ev);
        }
        let is_pure_rest_meas = |ms: &[&BekernNote]| -> bool {
            !ms.is_empty()
                && ms.iter().all(|ev| {
                    ev.pitch.is_none()
                        && !ev.full.as_deref().is_some_and(|f| f.unpitched)
                        && !ev.grace
                })
        };
        let has_mid_span_attr = |ms: &[&BekernNote], allow_closing: bool| -> bool {
            ms.iter().any(|ev| {
                ev.clef_change.is_some()
                    || ev.key_change.is_some()
                    || ev.time_change.is_some()
                    || ev.volta.is_some()
                    || ev.barline_left.is_some()
                    || ev.dynamic.is_some()
                    || ev.v2_dynamic.is_some()
                    || !ev.extra_dynamics.is_empty()
                    || ev.hairpin.is_some()
                    || !ev.extra_hairpins.is_empty()
                    || ev.ottava.is_some()
                    || ev.slur_start
                    || ev.slur_stop
                    || !ev.articulations.is_empty()
                    || !ev.v2_articulations.is_empty()
                    || ev.full.as_deref().is_some_and(|f| {
                        f.pickup
                            || !f.navigation.is_empty()
                            || !f.text_spans.is_empty()
                            || f.transpose_change.is_some()
                            || f.inst_change.is_some()
                            || f.measure_repeat.is_some()
                            || f.staff_hidden
                            || f.slash_style.is_some()
                            || f.slash_use_stems
                            || f.multirest.is_some()
                            || f.beat_repeat.is_some()
                            || (!allow_closing && f.volta_stop.is_some())
                            || (!allow_closing && f.v4_barline_right.is_some())
                            || f.time_symbol.is_some()
                            || f.time_beats_expr.is_some()
                            || !f.v4_dynamics.is_empty()
                            || !f.v4_directions.is_empty()
                            || !f.numbered_hairpins.is_empty()
                            || !f.ottava_15.is_empty()
                            || !f.pedals.is_empty()
                            || !f.numbered_slurs.is_empty()
                            || !f.full_articulations.is_empty()
                            || !f.v4_articulations.is_empty()
                    })
            })
        };
        let has_unemitted_mr_head_attr = |ms: &[&BekernNote]| -> bool {
            ms.iter().any(|ev| {
                ev.clef_change.is_some()
                    || ev.key_change.is_some()
                    || ev.time_change.is_some()
                    || ev.dynamic.is_some()
                    || ev.v2_dynamic.is_some()
                    || !ev.extra_dynamics.is_empty()
                    || ev.hairpin.is_some()
                    || !ev.extra_hairpins.is_empty()
                    || ev.ottava.is_some()
                    || ev.slur_start
                    || ev.slur_stop
                    || !ev.articulations.is_empty()
                    || !ev.v2_articulations.is_empty()
                    || ev.full.as_deref().is_some_and(|f| {
                        f.pickup
                            || f.transpose_change.is_some()
                            || f.inst_change.is_some()
                            || f.measure_repeat.is_some()
                            || f.staff_hidden
                            || f.slash_style.is_some()
                            || f.slash_use_stems
                            || f.beat_repeat.is_some()
                            || f.time_symbol.is_some()
                            || f.time_beats_expr.is_some()
                            || !f.v4_dynamics.is_empty()
                            || !f.numbered_hairpins.is_empty()
                            || !f.ottava_15.is_empty()
                            || !f.pedals.is_empty()
                            || !f.full_articulations.is_empty()
                            || !f.v4_articulations.is_empty()
                            || !f.numbered_slurs.is_empty()
                            || f.v4_directions.iter().any(|d| !is_v4_nav_dir(d))
                    })
            })
        };
        let has_skipped_unemitted_attr = |tm: u32,
                                          allow_closing: bool,
                                          is_head: bool,
                                          s_br: &std::collections::HashMap<u32, String>,
                                          s_v4br: &std::collections::HashMap<u32, String>,
                                          s_vs: &std::collections::HashMap<u32, String>|
         -> bool {
            let has_ms = skipped_clef.keys().any(|&(sm, _)| sm == tm)
                || skipped_key.keys().any(|&(sm, _)| sm == tm)
                || skipped_time.keys().any(|&(sm, _)| sm == tm)
                || skipped_time_v4.keys().any(|&(sm, _)| sm == tm)
                || skipped_dyn.keys().any(|&(sm, _)| sm == tm)
                || skipped_v4_dyns.keys().any(|&(sm, _)| sm == tm)
                || skipped_hairpin.keys().any(|&(sm, _)| sm == tm)
                || skipped_num_hp.keys().any(|&(sm, _)| sm == tm)
                || skipped_ottava.keys().any(|&(sm, _)| sm == tm)
                || skipped_ott15.keys().any(|&(sm, _)| sm == tm)
                || skipped_pedals.keys().any(|&(sm, _)| sm == tm)
                || skipped_mrep.keys().any(|&(sm, _)| sm == tm)
                || skipped_staff_hidden.iter().any(|&(sm, _)| sm == tm)
                || skipped_slash_style.keys().any(|&(sm, _)| sm == tm)
                || skipped_slash_use_stems.iter().any(|&(sm, _)| sm == tm)
                || skipped_beat_repeat.keys().any(|&(sm, _)| sm == tm)
                || skipped_inst_change.iter().any(|&(sm, _)| sm == tm)
                || skipped_transpose.keys().any(|&(sm, _)| sm == tm)
                || skipped_v4_dirs.keys().any(|&(sm, _)| sm == tm)
                || skipped_pickup.contains(&tm);
            if has_ms {
                return true;
            }
            if !is_head
                && (skipped_multirest.contains_key(&tm)
                    || skipped_text_spans.keys().any(|&(sm, _)| sm == tm)
                    || skipped_nav.contains_key(&tm)
                    || skipped_v4_nav.contains_key(&tm)
                    || skipped_volta.contains_key(&tm)
                    || skipped_bleft.contains_key(&tm))
            {
                return true;
            }
            if !allow_closing
                && (s_br.contains_key(&tm) || s_v4br.contains_key(&tm) || s_vs.contains_key(&tm))
            {
                return true;
            }
            false
        };
        let meas_keys: Vec<u32> = by_meas.keys().copied().collect();
        for m in meas_keys {
            if collapsed_mr_tail.contains(&m) {
                continue;
            }
            let Some(ms) = by_meas.get(&m) else { continue };
            let mr_opt = skipped_multirest.get(&m).copied().or_else(|| {
                ms.iter()
                    .find_map(|ev| ev.full.as_deref().and_then(|f| f.multirest))
            });
            let Some(mr) = mr_opt.filter(|&n| n >= 2) else {
                continue;
            };
            if !is_pure_rest_meas(ms)
                || has_unemitted_mr_head_attr(ms)
                || has_skipped_unemitted_attr(
                    m,
                    true,
                    true,
                    &skipped_bright,
                    &skipped_v4_bright,
                    &skipped_volta_stop,
                )
            {
                continue;
            }
            let all_tail_backed_pure = (1..mr).all(|off| {
                let tm = m + off;
                !has_skipped_unemitted_attr(
                    tm,
                    off == mr - 1,
                    false,
                    &skipped_bright,
                    &skipped_v4_bright,
                    &skipped_volta_stop,
                ) && by_meas
                    .get(&tm)
                    .is_some_and(|tms| is_pure_rest_meas(tms) && !has_mid_span_attr(tms, off == mr - 1))
            });
            let none_tail_present = (1..mr).all(|off| {
                let tm = m + off;
                !by_meas.contains_key(&tm)
                    && !has_skipped_unemitted_attr(
                        tm,
                        off == mr - 1,
                        false,
                        &skipped_bright,
                        &skipped_v4_bright,
                        &skipped_volta_stop,
                    )
            });
            let last_m = m + mr - 1;
            if all_tail_backed_pure {
                collapsed_mr_head.insert(m);
                for off in 1..mr {
                    collapsed_mr_tail.insert(m + off);
                }
                let last_skip_br = skipped_bright.remove(&last_m);
                let last_skip_v4br = skipped_v4_bright.remove(&last_m);
                let last_skip_vs = skipped_volta_stop.remove(&last_m);
                if let Some(last_ms) = by_meas.get(&last_m) {
                    if let Some(br) = last_ms
                        .iter()
                        .rev()
                        .find_map(|ev| ev.barline_right.clone())
                        .or(last_skip_br)
                    {
                        propagated_mr_bright.insert(m, br);
                    }
                    if let Some(br4) = last_ms
                        .iter()
                        .rev()
                        .find_map(|ev| ev.full.as_deref().and_then(|f| f.v4_barline_right.clone()))
                        .or(last_skip_v4br)
                    {
                        propagated_mr_v4_bright.insert(m, br4);
                    }
                    if let Some(vs) = last_ms
                        .iter()
                        .rev()
                        .find_map(|ev| ev.full.as_deref().and_then(|f| f.volta_stop.clone()))
                        .or(last_skip_vs)
                    {
                        propagated_mr_volta_stop.insert(m, vs);
                    }
                }
            } else if none_tail_present {
                collapsed_mr_head.insert(m);
                if let Some(br) = skipped_bright.remove(&last_m) {
                    propagated_mr_bright.insert(m, br);
                }
                if let Some(br4) = skipped_v4_bright.remove(&last_m) {
                    propagated_mr_v4_bright.insert(m, br4);
                }
                if let Some(vs) = skipped_volta_stop.remove(&last_m) {
                    propagated_mr_volta_stop.insert(m, vs);
                }
            }
        }
        for &m in &collapsed_mr_head {
            let mut t_spans: MrSpanVec = Vec::new();
            let mut o_spans: MrSpanVec = Vec::new();
            let mut a_spans: MrSpanVec = Vec::new();
            let mut navs: Vec<String> = Vec::new();
            let mut v4_navs: Vec<String> = Vec::new();
            let mut voltas: Vec<String> = Vec::new();
            let mut blefts: Vec<String> = Vec::new();
            let mut skipped_staves: Vec<u32> = skipped_text_spans
                .keys()
                .filter(|&&(sm, _)| sm == m)
                .map(|&(_, ss)| ss)
                .collect();
            skipped_staves.sort_unstable();
            for ss in skipped_staves {
                if let Some(sts) = skipped_text_spans.remove(&(m, ss)) {
                    for item in sts {
                        if v5 {
                            if item.0 == "<tempo>" {
                                t_spans.push(item);
                            } else {
                                o_spans.push(item);
                            }
                        } else {
                            a_spans.push(item);
                        }
                    }
                }
            }
            if let Some(s_nav) = skipped_nav.remove(&m) {
                navs.extend(s_nav);
            }
            if let Some(s_v4nav) = skipped_v4_nav.remove(&m) {
                v4_navs.extend(s_v4nav);
            }
            if let Some(s_volta) = skipped_volta.remove(&m) {
                voltas.push(s_volta);
            }
            if let Some(s_bleft) = skipped_bleft.remove(&m) {
                blefts.push(s_bleft);
            }
            if let Some(ms) = by_meas.get(&m) {
                for ev in ms {
                    if let Some(b) = &ev.barline_left {
                        if !blefts.contains(b) {
                            blefts.push(b.clone());
                        }
                    }
                    if let Some(v) = &ev.volta {
                        if !voltas.contains(v) {
                            voltas.push(v.clone());
                        }
                    }
                    if let Some(ef) = ev.full.as_deref() {
                        for nav in &ef.navigation {
                            navs.push(nav.clone());
                        }
                        for d in &ef.v4_directions {
                            if is_v4_nav_dir(d) {
                                v4_navs.push(d.clone());
                            }
                        }
                        for (si, (tag, text)) in ef.text_spans.iter().enumerate() {
                            let off = if tag == "<harm>" {
                                ef.harm_offsets
                                    .iter()
                                    .find(|&&(i, _)| i == si)
                                    .map(|&(_, d)| d)
                                    .unwrap_or(0.0)
                            } else {
                                0.0
                            };
                            let entry = (tag.clone(), text.clone(), off);
                            if v5 {
                                if tag == "<tempo>" {
                                    t_spans.push(entry);
                                } else {
                                    o_spans.push(entry);
                                }
                            } else {
                                a_spans.push(entry);
                            }
                        }
                    }
                }
            }
            if !t_spans.is_empty() {
                mr_head_tempo_spans.insert(m, t_spans);
            }
            if !o_spans.is_empty() {
                mr_head_other_spans.insert(m, o_spans);
            }
            if !a_spans.is_empty() {
                mr_head_all_spans.insert(m, a_spans);
            }
            if !navs.is_empty() {
                mr_head_navs.insert(m, navs);
            }
            if !v4_navs.is_empty() {
                mr_head_v4_navs.insert(m, v4_navs);
            }
            if !voltas.is_empty() {
                mr_head_voltas.insert(m, voltas);
            }
            if !blefts.is_empty() {
                mr_head_blefts.insert(m, blefts);
            }
        }
    }
    let mut emitted_mr_head: std::collections::HashSet<u32> = std::collections::HashSet::new();
    for e in evs {
        if collapsed_mr_tail.contains(&e.measure) {
            continue;
        }
        // Flush a deferred stop at the first event that is not a
        // same-onset chord continuation of the stopped note. Grace
        // parity: only grace+grace pairs chord (a grace and its
        // ornamented note share the key but are sequential).
        let continues_chord = e.pitch.is_some()
            && prev
                == Some((
                    e.measure,
                    e.onset,
                    e.staff,
                    e.voice,
                    true,
                    e.grace,
                    e.grace_seq,
                ));
        // Key whose span the marker path just closed this round: the
        // marker owns that key, so the synthetic precise stop below
        // must not pop a level behind it (nested brackets).
        let mut flushed_key: Option<(u32, u32)> = None;
        if !continues_chord {
            for (dkey, dnum) in deferred_stops.drain(..) {
                flush_stop(&mut out, &mut open, dkey, dnum, e.measure, dialect)?;
                flushed_key = Some(dkey);
            }
            last_ratio_stops = None;
            // A new chord-run root ends visual-marker idempotence for the
            // previous run (same rule as the deferred-stop single slot).
            last_visual_start = None;
            last_visual_stop = None;
        }
        let key = (e.staff, e.voice);
        // When leaving a (staff, voice) run (either switching to the next
        // canonical voice in the same measure or closing the measure),
        // close any open tuplet spans for `prev_key` right here while
        // decode's cursor is still on `prev_key`'s segment. Because
        // events are contiguous by (staff, voice) within each measure,
        // `prev_key` will not reappear in this measure — closing now
        // avoids a non-monotonic `voice-N` jump at bar close.
        if let Some(pk) = prev_key {
            if e.measure != measure || pk != key {
                if let Some(stack) = open.remove(&pk) {
                    if !stack.is_empty() {
                        for _ in &stack {
                            emit_tuplet_stop(&mut out, dialect);
                        }
                        reopen.insert(pk, stack);
                    }
                }
            }
        }
        if e.measure != measure {
            if started {
                debug_assert!(
                    open.values().all(|s| s.is_empty()),
                    "open span left unclosed at measure boundary"
                );
                if v4 {
                    if let Some(vs) = pending_volta_stop.take() {
                        out.push(format!("volta-{vs}"));
                    }
                    out.push(
                        pending_right_v4
                            .take()
                            .or_else(|| pending_right.take())
                            .unwrap_or_else(|| "bar".to_string()),
                    );
                } else {
                    pending_volta_stop = None;
                    pending_right_v4 = None;
                    out.push(pending_right.take().unwrap_or_else(|| "bar".to_string()));
                }
            }
            measure = e.measure;
            started = true;
            seg_of.clear();
            pos.clear();
            prev_key = None;
            cur_staff_slot = 0;
        }
        // The current event's closing barline (if it carries one)
        // applies to the close of THIS measure, so it is collected
        // after the previous measure closed above.
        if let Some(b) = skipped_bright.remove(&e.measure) {
            pending_right = Some(b);
        }
        if let Some(b) = skipped_v4_bright.remove(&e.measure) {
            pending_right_v4 = Some(b);
        }
        if let Some(b) = &e.barline_right {
            pending_right = Some(b.clone());
        }
        if let Some(b) = e.full.as_deref().and_then(|f| f.v4_barline_right.as_ref()) {
            pending_right_v4 = Some(b.clone());
        }
        if let Some(vs) = skipped_volta_stop.remove(&e.measure) {
            pending_volta_stop = Some(vs);
        }
        if let Some(vs) = e.full.as_deref().and_then(|f| f.volta_stop.as_ref()) {
            pending_volta_stop = Some(vs.clone());
        }
        if let Some(b) = propagated_mr_bright.get(&e.measure) {
            pending_right = Some(b.clone());
            if !propagated_mr_v4_bright.contains_key(&e.measure) {
                pending_right_v4 = None;
            }
        }
        if let Some(b4) = propagated_mr_v4_bright.get(&e.measure) {
            pending_right_v4 = Some(b4.clone());
        }
        if let Some(vs) = propagated_mr_volta_stop.get(&e.measure) {
            pending_volta_stop = Some(vs.clone());
        }
        if collapsed_mr_head.contains(&e.measure) {
            if !emitted_mr_head.insert(e.measure) {
                continue;
            }
            if let Some(blefts) = mr_head_blefts.remove(&e.measure) {
                for b in blefts {
                    out.push(b);
                }
            }
            if v2 {
                if let Some(voltas) = mr_head_voltas.remove(&e.measure) {
                    for v in voltas {
                        emit_volta_tokens(&mut out, &v, v4);
                    }
                }
            }
            let mr_tempo_spans = if v5 {
                mr_head_tempo_spans.remove(&e.measure).unwrap_or_default()
            } else {
                Vec::new()
            };
            let mr_other_spans = if v5 {
                mr_head_other_spans.remove(&e.measure).unwrap_or_default()
            } else {
                Vec::new()
            };
            if v5 && !mr_tempo_spans.is_empty() {
                emit_full_text_spans(
                    &mut out,
                    &mut sys_text_spans,
                    sys_note_idx,
                    &mr_tempo_spans,
                    v4,
                    v5,
                );
            }
            if let Some(mr) = skipped_multirest
                .remove(&e.measure)
                .or_else(|| e.full.as_deref().and_then(|ef| ef.multirest))
            {
                out.push("<multirest>".to_string());
                out.push(format!("multirest-{mr}"));
            }
            let agg_navs = mr_head_navs.remove(&e.measure).unwrap_or_default();
            let agg_v4_navs = mr_head_v4_navs.remove(&e.measure).unwrap_or_default();
            if v4 {
                let has_dc_compound = agg_v4_navs
                    .iter()
                    .any(|d| d == "nav-dc-al-fine" || d == "nav-dc-al-coda");
                let has_ds_compound = agg_v4_navs.iter().any(|d| {
                    matches!(
                        d.as_str(),
                        "nav-ds-al-fine"
                            | "nav-ds-al-coda"
                            | "nav-dss-al-fine"
                            | "nav-dss-al-coda"
                            | "nav-ds-al-double-coda"
                    )
                });
                let has_fine_compound = agg_v4_navs.iter().any(|d| {
                    matches!(
                        d.as_str(),
                        "nav-dc-al-fine" | "nav-ds-al-fine" | "nav-dss-al-fine"
                    )
                });
                let has_double_segno = agg_v4_navs.iter().any(|d| d == "segno-double");
                let has_double_coda = agg_v4_navs.iter().any(|d| d == "coda-double");
                for nav in agg_navs {
                    if (has_dc_compound && nav == "D.C.")
                        || (has_ds_compound && nav == "D.S.")
                        || (has_fine_compound && nav == "Fine")
                        || (has_double_segno && nav == "Segno")
                        || (has_double_coda && nav == "Coda")
                    {
                        continue;
                    }
                    out.push(nav);
                }
                out.extend(agg_v4_navs);
            } else {
                out.extend(agg_navs);
            }
            if v5 {
                if !mr_other_spans.is_empty() {
                    emit_full_text_spans(
                        &mut out,
                        &mut sys_text_spans,
                        sys_note_idx,
                        &mr_other_spans,
                        v4,
                        v5,
                    );
                }
            } else if let Some(collected) = mr_head_all_spans.remove(&e.measure) {
                emit_full_text_spans(
                    &mut out,
                    &mut sys_text_spans,
                    sys_note_idx,
                    &collected,
                    v4,
                    v5,
                );
            }
            prev = Some((e.measure, e.onset, e.staff, e.voice, false, false, 0));
            continue;
        }
        // Measure-opening barline and volta markers precede staff/voice markers.
        if let Some(b) = skipped_bleft.remove(&e.measure) {
            out.push(b);
        }
        if let Some(b) = &e.barline_left {
            out.push(b.clone());
        }
        if v2 {
            if let Some(v) = skipped_volta.remove(&e.measure) {
                emit_volta_tokens(&mut out, &v, v4);
            }
            if let Some(v) = &e.volta {
                emit_volta_tokens(&mut out, v, v4);
            }
            if full {
                let mut emitted_pickup = false;
                if skipped_pickup.remove(&e.measure) {
                    out.push("<pickup>".to_string());
                    emitted_pickup = true;
                }
                if let Some(mr) = skipped_multirest.remove(&e.measure) {
                    out.push("<multirest>".to_string());
                    out.push(format!("multirest-{mr}"));
                }
                let has_dc_compound = v4
                    && (skipped_v4_nav.get(&e.measure).is_some_and(|v| {
                        v.iter()
                            .any(|d| d == "nav-dc-al-fine" || d == "nav-dc-al-coda")
                    }) || e.full.as_deref().is_some_and(|ef| {
                        ef.v4_directions
                            .iter()
                            .any(|d| d == "nav-dc-al-fine" || d == "nav-dc-al-coda")
                    }));
                let has_ds_compound = v4
                    && (skipped_v4_nav.get(&e.measure).is_some_and(|v| {
                        v.iter().any(|d| {
                            matches!(
                                d.as_str(),
                                "nav-ds-al-fine"
                                    | "nav-ds-al-coda"
                                    | "nav-dss-al-fine"
                                    | "nav-dss-al-coda"
                                    | "nav-ds-al-double-coda"
                            )
                        })
                    }) || e.full.as_deref().is_some_and(|ef| {
                        ef.v4_directions.iter().any(|d| {
                            matches!(
                                d.as_str(),
                                "nav-ds-al-fine"
                                    | "nav-ds-al-coda"
                                    | "nav-dss-al-fine"
                                    | "nav-dss-al-coda"
                                    | "nav-ds-al-double-coda"
                            )
                        })
                    }));
                let has_fine_compound = v4
                    && (skipped_v4_nav.get(&e.measure).is_some_and(|v| {
                        v.iter().any(|d| {
                            matches!(
                                d.as_str(),
                                "nav-dc-al-fine" | "nav-ds-al-fine" | "nav-dss-al-fine"
                            )
                        })
                    }) || e.full.as_deref().is_some_and(|ef| {
                        ef.v4_directions.iter().any(|d| {
                            matches!(
                                d.as_str(),
                                "nav-dc-al-fine" | "nav-ds-al-fine" | "nav-dss-al-fine"
                            )
                        })
                    }));
                let has_double_segno = v4
                    && (skipped_v4_nav
                        .get(&e.measure)
                        .is_some_and(|v| v.iter().any(|d| d == "segno-double"))
                        || e.full.as_deref().is_some_and(|ef| {
                            ef.v4_directions.iter().any(|d| d == "segno-double")
                        }));
                let has_double_coda = v4
                    && (skipped_v4_nav
                        .get(&e.measure)
                        .is_some_and(|v| v.iter().any(|d| d == "coda-double"))
                        || e.full
                            .as_deref()
                            .is_some_and(|ef| ef.v4_directions.iter().any(|d| d == "coda-double")));
                if let Some(navs) = skipped_nav.remove(&e.measure) {
                    for nav in navs {
                        if (has_dc_compound && nav == "D.C.")
                            || (has_ds_compound && nav == "D.S.")
                            || (has_fine_compound && nav == "Fine")
                            || (has_double_segno && nav == "Segno")
                            || (has_double_coda && nav == "Coda")
                        {
                            continue;
                        }
                        out.push(nav);
                    }
                }
                if let Some(v4navs) = skipped_v4_nav.remove(&e.measure) {
                    if v4 {
                        out.extend(v4navs);
                    }
                }
                if let Some(ef) = e.full.as_deref() {
                    if ef.pickup && !emitted_pickup {
                        out.push("<pickup>".to_string());
                    }
                    if let Some(mr) = ef.multirest {
                        out.push("<multirest>".to_string());
                        out.push(format!("multirest-{mr}"));
                    }
                    for nav in &ef.navigation {
                        if (has_dc_compound && nav == "D.C.")
                            || (has_ds_compound && nav == "D.S.")
                            || (has_fine_compound && nav == "Fine")
                            || (has_double_segno && nav == "Segno")
                            || (has_double_coda && nav == "Coda")
                        {
                            continue;
                        }
                        out.push(nav.clone());
                    }
                    if v4 {
                        for d in &ef.v4_directions {
                            if is_v4_nav_dir(d) {
                                out.push(d.clone());
                            }
                        }
                    }
                }
            }
            if heads.len() > 1 {
                let target_slot = heads
                    .iter()
                    .position(|h| h.staff == e.staff)
                    .unwrap_or(e.staff as usize);
                if target_slot > cur_staff_slot {
                    for _ in cur_staff_slot..target_slot {
                        out.push("<staff>".to_string());
                    }
                    cur_staff_slot = target_slot;
                    seg_of.clear();
                    prev_key = None;
                }
            }
        }
        let is_first_in_voice = prev_key != Some(key);
        let is_beat_zero_start = is_first_in_voice && e.onset <= GAP_MIN_BEATS;
        // On the first measure of a slice (`--measures START..END`), the
        // opening `StaffHeader` already carries any beat-0 attributes active
        // at `START`; suppress redundant duplicates matching that header on
        // both the beat-0 path and the `!is_beat_zero_start` fallback (e.g.
        // when voice 1 starts after `<forward>`).
        let open_head = if Some(e.measure) == first_measure && is_first_in_voice {
            heads.iter().find(|h| h.staff == e.staff).copied()
        } else {
            None
        };
        let ms = (e.measure, e.staff);
        if full {
            // Emit per-staff `mrep-1/2/4`, `<inst-change>`, and mid-piece / mid-bar
            // `<transpose>` AFTER any `<staff>` transition so multi-staff repeats and
            // doubling swaps attach to the owning staff at the exact beat position.
            let mrep_val = skipped_mrep
                .remove(&ms)
                .or_else(|| e.full.as_deref().and_then(|ef| ef.measure_repeat))
                .filter(|&m| m > 0 || v4);
            if let Some(mrep) = mrep_val {
                let tok = if v4 {
                    match mrep {
                        0 => "mrep-stop",
                        8 => "mrep-8",
                        4 => "mrep-4",
                        3 => "mrep-3",
                        2 => "mrep-2",
                        _ => "mrep-1",
                    }
                } else {
                    match mrep {
                        4 => "mrep-4",
                        2 => "mrep-2",
                        _ => "mrep-1",
                    }
                };
                out.push(tok.to_string());
            }
            if v4 {
                if let Some(br) = skipped_beat_repeat
                    .remove(&ms)
                    .or_else(|| e.full.as_deref().and_then(|ef| ef.beat_repeat))
                {
                    let tok = match br {
                        1 => "brep-1",
                        2 => "brep-2",
                        _ => "brep-stop",
                    };
                    out.push(tok.to_string());
                }
            }
            if skipped_staff_hidden.remove(&ms)
                || e.full.as_deref().is_some_and(|ef| ef.staff_hidden)
            {
                out.push("<staff-hidden>".to_string());
            }
            let slash_val = skipped_slash_style
                .remove(&ms)
                .or_else(|| e.full.as_deref().and_then(|ef| ef.slash_style));
            let slash_rhythm = skipped_slash_use_stems.remove(&ms)
                || e.full.as_deref().is_some_and(|ef| ef.slash_use_stems);
            if let Some(sl) = slash_val {
                if sl {
                    out.push(
                        if v4 && slash_rhythm {
                            "<slash-rhythm-start>"
                        } else {
                            "<slash-start>"
                        }
                        .to_string(),
                    );
                } else {
                    out.push("<slash-stop>".to_string());
                }
            }
            let mut emitted_inst_change = false;
            if skipped_inst_change.remove(&ms) {
                out.push("<inst-change>".to_string());
                emitted_inst_change = true;
            }
            if !emitted_inst_change && e.full.as_deref().is_some_and(|ef| ef.inst_change.is_some())
            {
                out.push("<inst-change>".to_string());
            }
            let open_tr = open_head
                .and_then(|h| h.full.as_deref())
                .and_then(|hf| hf.transpose);
            let mut emitted_transpose = false;
            if let Some((dia, chr)) = skipped_transpose.remove(&ms) {
                if !(is_beat_zero_start && open_tr == Some((dia, chr))) {
                    out.push("<transpose>".to_string());
                    out.push(dia.to_string());
                    out.push(chr.to_string());
                    emitted_transpose = true;
                }
            }
            if !emitted_transpose {
                if let Some((dia, chr)) = e.full.as_deref().and_then(|ef| ef.transpose_change) {
                    if !(is_beat_zero_start && open_tr == Some((dia, chr))) {
                        out.push("<transpose>".to_string());
                        out.push(dia.to_string());
                        out.push(chr.to_string());
                    }
                }
            }
        }
        macro_rules! emit_cursor_state {
            () => {
                if let Some((sign, line, oct)) = skipped_clef.remove(&ms) {
                    if !open_head.is_some_and(|h| {
                        (h.clef_sign, h.clef_line, h.clef_octave_change) == (sign, line, oct)
                    }) {
                        out.push(clef_token_with_v4(sign, line, oct, v4));
                    }
                }
                if let Some((sign, line, oct)) = e.clef_change {
                    if !open_head.is_some_and(|h| {
                        (h.clef_sign, h.clef_line, h.clef_octave_change) == (sign, line, oct)
                    }) {
                        out.push(clef_token_with_v4(sign, line, oct, v4));
                    }
                }
                if let Some(k) = skipped_key.remove(&ms) {
                    if !open_head.is_some_and(|h| h.key_fifths == k) {
                        out.push(key_token(k));
                    }
                }
                if let Some(k) = e.key_change {
                    if !open_head.is_some_and(|h| h.key_fifths == k) {
                        out.push(key_token(k));
                    }
                }
                if let Some((b, t)) = skipped_time.remove(&ms) {
                    let (tsym, tex) = skipped_time_v4.remove(&ms).unwrap_or((None, None));
                    let matches_open = open_head.is_some_and(|h| {
                        (h.beats, h.beat_type) == (b, t)
                            && (!v4
                                || (h.full.as_deref().and_then(|f| f.time_symbol.as_deref())
                                    == tsym.as_deref()
                                    && h.full
                                        .as_deref()
                                        .and_then(|f| f.time_beats_expr.as_deref())
                                        == tex.as_deref()))
                    });
                    if !matches_open {
                        emit_time_tokens(&mut out, b, t, tsym.as_deref(), tex.as_deref(), v4);
                    }
                }
                if let Some((b, t)) = e.time_change {
                    let tsym = e.full.as_deref().and_then(|f| f.time_symbol.as_deref());
                    let tex = e.full.as_deref().and_then(|f| f.time_beats_expr.as_deref());
                    let matches_open = open_head.is_some_and(|h| {
                        (h.beats, h.beat_type) == (b, t)
                            && (!v4
                                || (h.full.as_deref().and_then(|f| f.time_symbol.as_deref())
                                    == tsym
                                    && h.full
                                        .as_deref()
                                        .and_then(|f| f.time_beats_expr.as_deref())
                                        == tex))
                    });
                    if !matches_open {
                        emit_time_tokens(&mut out, b, t, tsym, tex, v4);
                    }
                }
                if let Some(ds) = skipped_dyn.remove(&ms) {
                    out.extend(ds);
                }
                if v2 {
                    out.extend(e.extra_dynamics.iter().cloned());
                    if let Some(d) = e.v2_dynamic.as_ref().or(e.dynamic.as_ref()) {
                        out.push(d.clone());
                    }
                } else if let Some(d) = &e.dynamic {
                    out.push(d.clone());
                }
                if let Some(v4ds) = skipped_v4_dyns.remove(&ms) {
                    if v4 {
                        out.extend(v4ds);
                    }
                }
                if v4 {
                    if let Some(ef) = e.full.as_deref() {
                        out.extend(ef.v4_dynamics.iter().cloned());
                    }
                }
                if let Some(hs) = skipped_hairpin.remove(&ms) {
                    out.extend(hs);
                }
                if full {
                    if let Some(nh) = skipped_num_hp.remove(&ms) {
                        out.extend(nh);
                    }
                    if let Some(ef) = e
                        .full
                        .as_deref()
                        .filter(|f| !f.numbered_hairpins.is_empty())
                    {
                        out.extend(ef.numbered_hairpins.iter().cloned());
                    } else {
                        out.extend(e.extra_hairpins.iter().cloned());
                        if let Some(h) = &e.hairpin {
                            out.push(h.clone());
                        }
                    }
                } else {
                    if v2 {
                        out.extend(e.extra_hairpins.iter().cloned());
                    }
                    if let Some(h) = &e.hairpin {
                        out.push(h.clone());
                    }
                }
                let mut v4_inline_dirs: Vec<String> = Vec::new();
                if let Some(ds) = skipped_v4_dirs.remove(&ms) {
                    if v4 {
                        v4_inline_dirs.extend(ds);
                    }
                }
                if v4 {
                    if let Some(ef) = e.full.as_deref() {
                        for d in &ef.v4_directions {
                            if !is_v4_nav_dir(d) {
                                v4_inline_dirs.push(d.clone());
                            }
                        }
                    }
                    for d in &v4_inline_dirs {
                        if matches!(
                            d.as_str(),
                            "hairpin-niente" | "hairpin-dashed" | "hairpin-dotted"
                        ) {
                            out.push(d.clone());
                        }
                    }
                }
                if v2 {
                    if let Some(o) = skipped_ottava.remove(&ms) {
                        out.push(o);
                    }
                    if let Some(o) = &e.ottava {
                        out.push(o.clone());
                    }
                }
                if full {
                    if let Some(o15) = skipped_ott15.remove(&ms) {
                        out.extend(o15);
                    }
                    let has_pedal_line =
                        v4 && v4_inline_dirs.iter().any(|d| d.starts_with("pedal-line-"));
                    if let Some(peds) = skipped_pedals.remove(&ms) {
                        for p in peds {
                            if has_pedal_line
                                && matches!(
                                    p.as_str(),
                                    "pedal-start" | "pedal-change" | "pedal-stop"
                                )
                            {
                                continue;
                            }
                            out.push(p);
                        }
                    }
                    if let Some(ef) = e.full.as_deref() {
                        out.extend(ef.ottava_15.iter().cloned());
                        for p in &ef.pedals {
                            if has_pedal_line
                                && matches!(
                                    p.as_str(),
                                    "pedal-start" | "pedal-change" | "pedal-stop"
                                )
                            {
                                continue;
                            }
                            out.push(p.clone());
                        }
                    }
                    if v4 {
                        for d in v4_inline_dirs {
                            if !matches!(
                                d.as_str(),
                                "hairpin-niente" | "hairpin-dashed" | "hairpin-dotted"
                            ) {
                                emit_v4_inline_dir(&mut out, &d);
                            }
                        }
                    }
                    let suppress_to_coda_dir = v4
                        && e.full
                            .as_deref()
                            .is_some_and(|f| f.v4_directions.iter().any(|d| d == "nav-to-coda"));
                    let suppress_to_double_coda_dir = v4
                        && e.full.as_deref().is_some_and(|f| {
                            f.v4_directions.iter().any(|d| d == "nav-to-double-coda")
                        });
                    let mut pending_full_spans: Vec<(String, String, f64)> = Vec::new();
                    if let Some(sts) = skipped_text_spans.remove(&ms) {
                        for (tag, text, off) in sts {
                            if (suppress_to_coda_dir
                                && tag == "<dir>"
                                && text.trim().eq_ignore_ascii_case("to coda"))
                                || (suppress_to_double_coda_dir
                                    && tag == "<dir>"
                                    && (text.trim().eq_ignore_ascii_case("to double coda")
                                        || text.trim().eq_ignore_ascii_case("to coda coda")))
                            {
                                continue;
                            }
                            pending_full_spans.push((tag, text, off));
                        }
                    }
                    if let Some(ef) = e.full.as_deref() {
                        for (si, (tag, text)) in ef.text_spans.iter().enumerate() {
                            if (suppress_to_coda_dir
                                && tag == "<dir>"
                                && text.trim().eq_ignore_ascii_case("to coda"))
                                || (suppress_to_double_coda_dir
                                    && tag == "<dir>"
                                    && (text.trim().eq_ignore_ascii_case("to double coda")
                                        || text.trim().eq_ignore_ascii_case("to coda coda")))
                            {
                                continue;
                            }
                            let off = if tag == "<harm>" {
                                ef.harm_offsets
                                    .iter()
                                    .find(|&&(i, _)| i == si)
                                    .map(|&(_, d)| d)
                                    .unwrap_or(0.0)
                            } else {
                                0.0
                            };
                            pending_full_spans.push((tag.clone(), text.clone(), off));
                        }
                    }
                    if !pending_full_spans.is_empty() {
                        emit_full_text_spans(
                            &mut out,
                            &mut sys_text_spans,
                            sys_note_idx,
                            &pending_full_spans,
                            v4,
                            v5,
                        );
                    }
                }
            };
        }
        if is_beat_zero_start {
            // Beat-0 attributes/directions before `voice-N` (canonical legacy order).
            emit_cursor_state!();
        }
        if prev_key != Some(key) {
            debug_assert!(
                !seg_of.contains_key(&key),
                "canonical (staff, voice) sort guarantees contiguous voice runs per measure"
            );
            let seg = seg_of.len() as u32 + 1;
            seg_of.insert(key, seg);
            out.push(format!("voice-{seg}"));
            prev_key = Some(key);
        }
        // Whole-bar rest: emit any remaining state if not already emitted at beat 0.
        if e.measure_rest {
            if !is_beat_zero_start {
                emit_cursor_state!();
            }
            let br_tok = if v4 && e.full.as_deref().is_some_and(|f| f.hidden_rest) {
                "bar-rest-hidden"
            } else {
                "bar-rest"
            };
            out.push(br_tok.to_string());
            prev = Some((e.measure, e.onset, e.staff, e.voice, false, false, 0));
            live.insert(key, measure);
            continue;
        }
        let starts = tuplet_starts_of(e);
        let stops = tuplet_stops_of(e);
        // Per-event span-restore bookkeeping: whether this event
        // reattached a barline-split span (barline reads nest by
        // default), and whether the voice cursor abuts this onset
        // (no silence since the last note — evidence the previous run
        // ended exactly here, used by the sequential-bracket rule).
        let mut restored_this_event = false;
        let mut cursor_abuts = false;
        // Cancel reopened spans for voices silent for a bar or more:
        // the voice has no events since an earlier measure, so the
        // unclosed span is a missing stop marker in the source, not a
        // bracket continuing here — restoring it would double-scale
        // every note below (decode opens the restored start on the
        // next event, so a later close cannot match either). The
        // pre-bar tail was already closed with a stop, so discarding
        // the reopen is balanced by construction. Live cross-bar
        // brackets (voice active last bar) restore normally. Skipped
        // while a deferred stop is pending: the stack settles at the
        // next non-chord event first.
        if deferred_stops.is_empty() && live.get(&key).is_some_and(|&m| measure > m + 1) {
            reopen.remove(&key);
        }
        // Reopen spans split at the previous barline: identical stacks,
        // emitted bottom-first so decode reattaches in order. Runs
        // before the per-event logic so the implicit-member check
        // below sees the restored top (no duplicate start). Member-
        // recency: a reopened span survives only when this key's next
        // event is a bracket member (ratio/start/stop marker present).
        // A same-key non-member means the bracket did not continue
        // across the barline (the voice went plain) — dropping the
        // reopen stays balanced (the pre-bar tail already closed it)
        // and a stale leak can no longer rescale whole bars below.
        // A ratio mismatch drops the reopen even with an explicit
        // start or stop on the new note: at a barline the old content
        // ends by construction, so a new ratio is always a new bracket
        // (nesting across the barline would need old-ratio members
        // below, which re-open implicitly). The old bracket ended (its
        // stop printed in an earlier measure, possibly on another key);
        // reattaching would double-scale every note below (ds0026
        // m51->m52: a restored (3,2) under (2,1) duplets is scale 3,
        // amplifying quantum dust into an untypeable rest). A bare
        // start/stop marker with no ratio never drops (nothing to
        // compare). The pre-bar tail already closed these levels
        // token-side, and the wrapper/implicit paths below open the new
        // bracket, so dropping stays balanced by construction.
        // Timing evidence only: a continuing bracket member carries
        // its ratio (time-modification). Bare visual markers (no ratio)
        // neither restore a split span nor drop it — the reopen entry
        // stays pending for the next ratio-backed member. (A visual
        // marker alone must not resurrect a stale span and rescale whole
        // bars below.)
        if e.tuplet_ratio.is_some() {
            if let Some(stack) = reopen.remove(&key) {
                let stale = match (e.tuplet_ratio, e.tuplet_start, e.tuplet_stop) {
                    (Some(r), _, _) => {
                        stack.last().is_some_and(|(sr, _, _)| *sr != r)
                            && reduce_ratio(span_scale_rat(&stack)) != reduce_ratio(r)
                    }
                    _ => false,
                };
                if !stale {
                    for &(ratio, num, is_implicit) in &stack {
                        open.entry(key).or_default().push((ratio, num, is_implicit));
                        emit_tuplet_start(&mut out, ratio, dialect);
                    }
                    restored_this_event = true;
                }
            }
        }
        // Fill a silent gap before this event: the voice was quiet while
        // time passed (late entry, `<forward>`, un-notated intra-voice
        // gap). The rest is written under the currently open spans, so
        // decode's cursor lands exactly on this event.
        if !continues_chord {
            let cur = pos.get(&key).copied().unwrap_or(0.0);
            // Compare against the rounded cursor with the import's own
            // function; anything at or below a quantum is rounding
            // noise (triplet grids quantize asymmetrically: 0.333 +
            // 0.333 reads back as 0.666 against an onset of 0.667).
            let gap = e.onset - super::musicxml_import::round3(cur);
            cursor_abuts = gap.abs() <= GAP_MIN_BEATS;
            if gap > GAP_MIN_BEATS {
                // The gap rest joins the currently open spans (a voice
                // silent inside its own bracket), so decode scales it
                // back to exactly the gap; multi-beat gaps decompose.
                // Quantum-round the emitted value (float dust like
                // 1.0005 for a true quarter would otherwise leave an
                // untypeable sliver); the cursor chain stays exact.
                let fill_scale = span_scale_an(&open, key);
                // Tolerance cap (arch-review-gap-encoding Q3): the
                // scale-aware quantum compensates dust amplified by
                // nesting; corpus census (2026-11-07) finds max
                // fill_scale 2.25, so anything above 3.0 is novel input
                // that deserves a conscious decision, not silent
                // tolerance growth. Release builds skip the check.
                debug_assert!(
                    fill_scale <= 3.0,
                    "fill_scale {fill_scale} exceeds censused bound"
                );
                let written = super::musicxml_import::round3(gap * fill_scale);
                let emit_ctx = || {
                    format!(
                        "gap {gap:.17} onset {:.17} scale {fill_scale} key {key:?} pitch {:?} tm {:?}",
                        e.onset, e.pitch, e.tuplet_ratio
                    )
                };
                // Residual-dust bound for the snap inside `emit_rest`:
                // only a voice under a real (ratio-backed) span may snap
                // a sub-64th remainder (quantum dust amplified by the
                // nesting product, ds0324-7); straight-time gaps stay
                // fail-closed (`None`).
                let resid =
                    (span_scale_an(&open, key) != 1.0).then_some(4.0 * fill_scale * GAP_MIN_BEATS);
                let gap_rest_tok = if v4 { "rest-hidden" } else { "rest" };
                match emit_rest_with_v4(
                    &mut out,
                    written,
                    e.measure,
                    fill_scale * GAP_MIN_BEATS,
                    resid,
                    gap_rest_tok,
                    v4,
                )
                .map_err(|inner| format!("{inner} | {}", emit_ctx()))
                {
                    Ok(()) => {}
                    Err(_) => {
                        // Non-dyadic silence with no open span (e.g. a
                        // voice entering on a triplet gridline): wrap it
                        // in a self-contained bracket of the upcoming
                        // note's ratio so timing stays exact. Straight
                        // non-dyadic silence is un-notatable — fail loud.
                        if span_scale_an(&open, key) != 1.0 {
                            return Err(format!(
                                "untypeable rest gap {written} at measure {} | {}",
                                e.measure,
                                emit_ctx()
                            ));
                        }
                        let (r, n) = match (starts.first().copied(), e.tuplet_ratio) {
                            (_, Some(t)) => (t, starts.first().copied().unwrap_or(1)),
                            // A bare visual start (no time-modification)
                            // carries no ratio, so it cannot anchor a
                            // timing wrapper — inventing (3,2) here would
                            // fake a bracket the source never timed.
                            (Some(_), None) | (None, None) => {
                                return Err(format!(
                                    "untypeable rest gap {written} at measure {} | {}",
                                    e.measure,
                                    emit_ctx()
                                ));
                            }
                        };
                        emit_tuplet_start(&mut out, r, dialect);
                        open.entry(key).or_default().push((r, n, false));
                        // Round from the unrounded gap (0.667 x 3/2 is
                        // exactly a quarter; rounding `written` first
                        // would bake the quantum in as 1.0005).
                        let inner_written =
                            super::musicxml_import::round3(gap * r.0 as f64 / r.1 as f64);
                        let inner = emit_rest_with_v4(
                            &mut out,
                            inner_written,
                            e.measure,
                            r.0 as f64 / r.1 as f64 * GAP_MIN_BEATS,
                            Some(4.0 * r.0 as f64 / r.1 as f64 * GAP_MIN_BEATS),
                            gap_rest_tok,
                            v4,
                        )
                        .map_err(|inner_err| format!("{inner_err} | {}", emit_ctx()));
                        open.get_mut(&key).and_then(|s| s.pop());
                        emit_tuplet_stop(&mut out, dialect);
                        inner?;
                    }
                }
                pos.insert(key, cur + gap);
            }
            // Precise per-voice stop (cross-staff brackets): the stopped
            // note's marker can live on another key, leaving this key's
            // span open past its last member. A plain event on a key
            // with an open span ends that span here — the gap above was
            // already filled under the span (decode's cursor still lands
            // exactly), but this note and everything after it decode
            // unscaled. Never mid-chord-run (this whole block is
            // skipped there — the second and later chord tones all
            // satisfy `continues_chord`, and the chord root is a genuine
            // event that must close the span), and never for the key
            // the marker path just flushed (the marker owns it). The
            // stop routes to this event's segment: the voice marker
            // above already switched `seg` to this key.
            if flushed_key != Some(key)
                && e.tuplet_ratio.is_none()
                && starts.is_empty()
                && stops.is_empty()
                && open.get(&key).is_some_and(|s| !s.is_empty())
            {
                while open.get_mut(&key).and_then(|s| s.pop()).is_some() {
                    emit_tuplet_stop(&mut out, dialect);
                }
            }
        }
        // Inline cursor-anchored notation state (clef/key/time changes,
        // dynamics, hairpins, ottava): emitted AFTER gap-fill so every mid-bar
        // mark lands at this event's exact active voice cursor onset.
        if !is_beat_zero_start {
            emit_cursor_state!();
        }
        if !starts.is_empty() {
            if let Some(ratio) = e.tuplet_ratio {
                // Sequential, not nested: an explicitly starting bracket of
                // a different ratio arriving where the voice cursor abuts
                // means an unmarked implicit run ended exactly here (e.g.
                // ds0226). Explicit brackets (waiting for their own stop)
                // are never closed here so nested tuplets stay intact.
                if !restored_this_event
                    && cursor_abuts
                    && matches!(open.get(&key).and_then(|s| s.last().copied()),
                        Some(((a, n), _, true)) if (a, n) != ratio)
                {
                    open.get_mut(&key).and_then(|s| s.pop());
                    emit_tuplet_stop(&mut out, dialect);
                }
                for (s_idx, &num) in starts.iter().enumerate() {
                    let top = open.get(&key).and_then(|s| s.last().copied());
                    let already_matches = top.is_some_and(|(tr, tn, _)| {
                        tn == num
                            && (tr == ratio
                                || open.get(&key).is_some_and(|s| {
                                    reduce_ratio(span_scale_rat(s)) == reduce_ratio(ratio)
                                }))
                    });
                    if already_matches {
                        continue;
                    }
                    let push_ratio = if s_idx == 0 && starts.len() == 1 {
                        if let Some(stack) = open.get(&key).filter(|s| !s.is_empty()) {
                            let top_num = stack.last().unwrap().1;
                            if top_num != num {
                                let (p_open, q_open) = span_scale_rat(stack);
                                let rel = reduce_ratio((
                                    ratio.0.saturating_mul(q_open),
                                    ratio.1.saturating_mul(p_open),
                                ));
                                if rel.0 > 0 && rel.1 > 0 && rel.0 != rel.1 {
                                    rel
                                } else {
                                    ratio
                                }
                            } else {
                                ratio
                            }
                        } else {
                            ratio
                        }
                    } else {
                        ratio
                    };
                    open.entry(key).or_default().push((push_ratio, num, false));
                    emit_tuplet_start(&mut out, push_ratio, dialect);
                }
            } else {
                // Visual-only bracket start (no time-modification).
                for &num in &starts {
                    if !(continues_chord && last_visual_start == Some((key, num))) {
                        pending_visual.entry(key).or_default().push(num);
                        last_visual_start = Some((key, num));
                    }
                }
            }
        } else if let Some(ratio) = e.tuplet_ratio {
            // Marker-less member (page-cut continuation or unmarked
            // inner note): open implicitly unless this exact ratio (or
            // the cumulative product of the open stack) already matches.
            let already_active = open.get(&key).is_some_and(|s| {
                !s.is_empty()
                    && (s.last().unwrap().0 == ratio
                        || reduce_ratio(span_scale_rat(s)) == reduce_ratio(ratio))
            });
            if !already_active {
                open.entry(key).or_default().push((ratio, 1, true));
                emit_tuplet_start(&mut out, ratio, dialect);
            }
        }
        // NOTE: no fallback decomposition (e.g. breve = 2 x whole):
        // the decoder must learn the engraved duration, not an
        // arithmetic alias of it.
        let (typ, dots) = duration_token_with_v4(e.dur_beats, v4).ok_or_else(|| {
            format!(
                "untypeable duration {} at measure {}",
                e.dur_beats, e.measure
            )
        })?;
        let is_chord_tone = e.pitch.is_some()
            && prev
                == Some((
                    e.measure,
                    e.onset,
                    e.staff,
                    e.voice,
                    true,
                    e.grace,
                    e.grace_seq,
                ));
        let ef = if full { e.full.as_deref() } else { None };
        // The `grace` marker leads the chord run once (chord tones
        // inherit grace from their root on decode).
        let is_grace_after = v4
            && ef.is_some_and(|f| {
                f.v4_articulations
                    .iter()
                    .any(|a| a == "grace-after" || a == "grace-after-slash")
            });
        let is_grace_after_slash = v4
            && ef.is_some_and(|f| {
                f.grace_slash || f.v4_articulations.iter().any(|a| a == "grace-after-slash")
            });
        if e.grace && !is_chord_tone {
            if is_grace_after {
                out.push(
                    if is_grace_after_slash {
                        "grace-after-slash"
                    } else {
                        "grace-after"
                    }
                    .to_string(),
                );
            } else if ef.is_some_and(|f| f.grace_slash) {
                out.push("grace-slash".to_string());
            } else {
                out.push("grace".to_string());
            }
        }
        if is_chord_tone {
            out.push(if full { "<chord>" } else { "chord" }.to_string());
        }
        match e.pitch {
            Some((step, octave, alter)) => {
                if ef.is_some_and(|f| f.unpitched) {
                    out.push("unpitched".to_string());
                }
                out.push(typ.to_string());
                out.push(step.to_string());
                out.push(octave.to_string());
                if v4 {
                    if let Some(ac) = ef.and_then(|f| f.acc_compound.as_deref()) {
                        let tok = match ac {
                            "natural-sharp" | "a0#" => "a0#",
                            "natural-flat" | "a0b" => "a0b",
                            other => other,
                        };
                        out.push(tok.to_string());
                    } else if let Some(micro) = ef.and_then(|f| f.microtone.as_deref()) {
                        out.push(micro.to_string());
                    } else if alter != 0 {
                        out.push(format!("a{alter}"));
                    } else if ef.is_some_and(|f| f.explicit_natural) {
                        out.push("a0".to_string());
                    }
                } else if let Some(micro) = ef
                    .and_then(|f| f.microtone.as_deref())
                    .filter(|m| matches!(*m, "q#" | "qb" | "3q#" | "3qb"))
                {
                    out.push(micro.to_string());
                } else if alter != 0 {
                    out.push(format!("a{alter}"));
                } else if ef.is_some_and(|f| f.explicit_natural) {
                    out.push("a0".to_string());
                }
                if let Some(f) = ef {
                    if f.acc_cautionary {
                        out.push("acc-caut".to_string());
                    }
                    if f.acc_parentheses {
                        out.push("acc-paren".to_string());
                    }
                    if v4 && f.acc_bracket {
                        out.push("acc-bracket".to_string());
                    }
                }
            }
            None => {
                let rtok = if v4 && ef.is_some_and(|f| f.hidden_rest) {
                    "rest-hidden"
                } else {
                    "rest"
                };
                out.push(rtok.to_string());
                out.push(typ.to_string());
            }
        }
        for _ in 0..dots {
            out.push("dot".to_string());
        }
        if v4 && e.pitch.is_none() && !e.measure_rest {
            if let Some((step, oct)) = ef.and_then(|f| f.rest_display) {
                out.push(step.to_string());
                out.push(oct.to_string());
            }
        }
        // Layer 1 engraving tokens (full mode only): stem, beam, notehead, TAB.
        if let Some(f) = ef {
            if let Some(st) = &f.stem {
                if st == "sprech" || st == "stem-sprech" {
                    if v4 {
                        out.push("stem-sprech".to_string());
                    }
                } else if v4 || (st != "stem-none" && st != "stem-double") {
                    out.push(st.clone());
                }
            }
            if let Some(bm) = &f.beam {
                out.push(bm.clone());
            }
            if v4 {
                if f.notehead_paren {
                    out.push("nh-paren".to_string());
                }
                match f.notehead_filled {
                    Some(true) => out.push("nh-filled".to_string()),
                    Some(false) => out.push("nh-hollow".to_string()),
                    None => {}
                }
                if let Some(nh) = &f.notehead {
                    out.push(nh.clone());
                }
            } else if let Some(nh) = &f.notehead {
                if matches!(
                    nh.as_str(),
                    "nh-x"
                        | "nh-diamond"
                        | "nh-slash"
                        | "nh-triangle"
                        | "nh-circle-x"
                        | "nh-square"
                ) {
                    out.push(nh.clone());
                }
            }
            if let Some(s) = f.tab_string {
                if v4 || (1..=6).contains(&s) {
                    out.push(format!("str-{s}"));
                }
            }
            if let Some(fr) = f.tab_fret {
                out.push(format!("fret-{fr}"));
            }
            if f.tab_bend {
                let has_v4_bend = v4 && f.v4_articulations.iter().any(|a| a.starts_with("bend-"));
                if !has_v4_bend {
                    out.push("bend".to_string());
                }
            }
            if f.tab_hopo {
                out.push("hopo".to_string());
            }
        }
        // Modifiers precede ties (decode's pitch-tail consumes them in
        // this order); rests carry them too (fermatas over rests).
        if full {
            if let Some(f) = ef.filter(|f| !f.numbered_slurs.is_empty()) {
                for s in &f.numbered_slurs {
                    out.push(s.clone());
                }
            } else {
                if e.slur_start {
                    out.push("slur-1-open".to_string());
                }
                if e.slur_stop {
                    out.push("slur-1-close".to_string());
                }
            }
            let has_marcato =
                ef.is_some_and(|f| f.full_articulations.iter().any(|a| a == "marcato"));
            let has_v4_fermata = v4
                && ef.is_some_and(|f| {
                    f.v4_articulations.iter().any(|a| {
                        matches!(
                            a.as_str(),
                            "fermata-inv"
                                | "fermata-angled"
                                | "fermata-square"
                                | "fermata-angled-inv"
                                | "fermata-square-inv"
                        )
                    })
                });
            for a in &e.articulations {
                if has_marcato && a == "accent" {
                    continue;
                }
                if has_v4_fermata && a == "fermata" {
                    continue;
                }
                out.push(a.clone());
            }
            let has_full_trem = ef.is_some_and(|f| {
                f.full_articulations
                    .iter()
                    .any(|a| a.starts_with("tremolo-"))
            });
            let has_full_mord = ef.is_some_and(|f| {
                f.full_articulations
                    .iter()
                    .any(|a| a.starts_with("mordent-"))
            });
            let has_full_turn = ef.is_some_and(|f| {
                f.full_articulations
                    .iter()
                    .any(|a| a == "turn" || a == "turn-inv")
            });
            let has_full_arp = ef.is_some_and(|f| {
                f.full_articulations
                    .iter()
                    .any(|a| a == "arp-up" || a == "arp-down" || a == "arp-non")
            });
            for a in &e.v2_articulations {
                if (has_full_trem && a == "art-tremolo")
                    || (has_full_mord && a == "art-mordent")
                    || (has_full_turn && a == "art-turn")
                    || (has_full_arp && a == "art-arpeggiate")
                {
                    continue;
                }
                out.push(a.clone());
            }
            if let Some(f) = ef {
                let has_v4_breath_tick =
                    v4 && f.v4_articulations.iter().any(|a| a == "breath-tick");
                let has_v4_trem = v4
                    && f.v4_articulations
                        .iter()
                        .any(|a| matches!(a.as_str(), "tremolo-4" | "tremolo-unmeasured"));
                let has_v4_trem_2n = v4
                    && f.v4_articulations
                        .iter()
                        .any(|a| a.starts_with("tremolo-2n-"));
                let has_v4_harm = v4
                    && f.v4_articulations.iter().any(|a| {
                        matches!(
                            a.as_str(),
                            "harm-natural" | "harm-artificial" | "harm-touching"
                        )
                    });
                let has_v4_arp_non = v4
                    && f.v4_articulations
                        .iter()
                        .any(|a| matches!(a.as_str(), "arp-non-top" | "arp-non-bot"));
                let has_v4_slide_open = v4 && f.v4_articulations.iter().any(|a| a == "slide-open");
                let has_v4_slide_close =
                    v4 && f.v4_articulations.iter().any(|a| a == "slide-close");
                let has_v4_del_turn =
                    v4 && f.v4_articulations.iter().any(|a| a == "orn-turn-delayed");
                let has_v4_del_turn_inv = v4
                    && f.v4_articulations
                        .iter()
                        .any(|a| a == "orn-turn-delayed-inv");
                for a in &f.full_articulations {
                    if (has_v4_breath_tick && a == "breath")
                        || (has_v4_trem && a == "tremolo-3")
                        || (has_v4_trem_2n && a == "tremolo-2n")
                        || (has_v4_harm && a == "harmonics")
                        || (has_v4_arp_non && a == "arp-non")
                        || (has_v4_slide_open && a == "gliss-open")
                        || (has_v4_slide_close && a == "gliss-close")
                        || (has_v4_del_turn && a == "turn")
                        || (has_v4_del_turn_inv && a == "turn-inv")
                    {
                        continue;
                    }
                    out.push(a.clone());
                }
                if v4 {
                    let already_emitted_sprech =
                        matches!(f.stem.as_deref(), Some("sprech" | "stem-sprech"));
                    for a in &f.v4_articulations {
                        if a == "grace-after" || a == "grace-after-slash" {
                            continue;
                        }
                        if already_emitted_sprech && a == "stem-sprech" {
                            continue;
                        }
                        out.push(a.clone());
                    }
                }
            }
            if e.cue {
                out.push("cue".to_string());
            }
            if let Some(abs_st) = ef.and_then(|f| f.xstaff_abs) {
                out.push(format!("xstaff-{abs_st}"));
            } else if let Some(delta) = e.xstaff {
                if delta < 0 {
                    out.push("xstaff-up".to_string());
                } else if delta > 0 {
                    out.push("xstaff-down".to_string());
                }
            }
        } else {
            if e.slur_start {
                out.push("slur-start".to_string());
            }
            if e.slur_stop {
                out.push("slur-stop".to_string());
            }
            for a in &e.articulations {
                out.push(a.clone());
            }
            if v2 {
                for a in &e.v2_articulations {
                    out.push(a.clone());
                }
                if e.cue {
                    out.push("cue".to_string());
                }
                if let Some(delta) = e.xstaff {
                    if delta < 0 {
                        out.push("xstaff-up".to_string());
                    } else if delta > 0 {
                        out.push("xstaff-down".to_string());
                    }
                }
            }
        }
        if e.pitch.is_some() {
            if e.tie_start {
                out.push("tie-start".to_string());
            }
            if e.tie_stop {
                out.push("tie-stop".to_string());
            }
            // Collect Layer 3 anchored lyrics keyed by 0-based system note index.
            if let Some(f) = ef {
                for (verse, syl, text) in &f.lyrics {
                    sys_lyrics.entry(*verse).or_default().push((
                        sys_note_idx,
                        syl.clone(),
                        text.clone(),
                    ));
                }
            }
            sys_note_idx += 1;
        }
        // Advance this voice's cursor by the note's performed duration
        // (written undo-scaled by the still-open spans — the stop below
        // only defers, so the stack is intact here). Chord tones share
        // their root's onset and advance nothing; grace notes steal no
        // time (decode's cursor holds too, so the gap-fill below sees
        // the true silence). Full precision: the chain carries its own
        // residue and only the gap comparison is quantized, so triplet
        // grids (0.333 + 0.333 = 0.667 in float) never phantom-fill;
        // the threshold swallows the straddle.
        if !continues_chord && !e.grace {
            let cur = pos.get(&key).copied().unwrap_or(0.0);
            let performed = e.dur_beats / span_scale_an(&open, key);
            pos.insert(key, cur + performed);
        }
        live.insert(key, measure);
        // Single-slot invariant for the deferred stop below: two keys
        // can never have stops pending at once — the loop-top flush runs
        // before any new event is processed, and same-onset chord runs
        // (the only events that skip the flush) are forced same-key by
        // `continues_chord`. So the take-then-set never silently
        // discards another key's pending stop.
        if !stops.is_empty() {
            let stack_len = open.get(&key).map_or(0, Vec::len);
            if stack_len == 0 {
                if let Some(ratio) = e.tuplet_ratio {
                    if stops.len() == 1 {
                        let num = stops[0];
                        if last_ratio_stops.as_ref() != Some(&(key, stops.clone())) {
                            for (dkey, dnum) in deferred_stops.drain(..) {
                                flush_stop(&mut out, &mut open, dkey, dnum, e.measure, dialect)?;
                            }
                            open.entry(key).or_default().push((ratio, num, false));
                            emit_tuplet_start(&mut out, ratio, dialect);
                            deferred_stops.push((key, num));
                            last_ratio_stops = Some((key, stops));
                        }
                    } else {
                        return Err(format!(
                            "unmatched tuplet-stop (number {}) at measure {}",
                            stops[0], e.measure
                        ));
                    }
                } else {
                    for &num in &stops {
                        if continues_chord && last_visual_stop == Some((key, num)) {
                            continue;
                        }
                        if let Some(pending) = pending_visual.get_mut(&key) {
                            if let Some(i) = pending.iter().rposition(|&n| n == num) {
                                pending.remove(i);
                                last_visual_stop = Some((key, num));
                            } else {
                                return Err(format!(
                                    "unmatched tuplet-stop (number {}) at measure {}",
                                    num, e.measure
                                ));
                            }
                        } else {
                            return Err(format!(
                                "unmatched tuplet-stop (number {}) at measure {}",
                                num, e.measure
                            ));
                        }
                    }
                }
            } else if continues_chord && last_ratio_stops.as_ref() == Some(&(key, stops.clone())) {
                // Repeated stop marker on a later tone of the same chord run: idempotent.
            } else if stack_len >= stops.len() {
                let stack_top_nums: Vec<u32> = open[&key]
                    .iter()
                    .rev()
                    .take(stops.len())
                    .map(|t| t.1)
                    .collect();
                let exact_match = stack_top_nums == stops;
                let perm_match = !exact_match && stops.len() > 1 && {
                    let mut a = stack_top_nums.clone();
                    let mut b = stops.clone();
                    a.sort_unstable();
                    b.sort_unstable();
                    a == b
                };
                if exact_match || perm_match {
                    for (dkey, dnum) in deferred_stops.drain(..) {
                        flush_stop(&mut out, &mut open, dkey, dnum, e.measure, dialect)?;
                    }
                    for dnum in stack_top_nums {
                        deferred_stops.push((key, dnum));
                    }
                    last_ratio_stops = Some((key, stops));
                } else {
                    let bad_num = stops
                        .iter()
                        .copied()
                        .find(|n| !stack_top_nums.contains(n))
                        .unwrap_or(stops[0]);
                    return Err(format!(
                        "unmatched tuplet-stop (number {}) at measure {}",
                        bad_num, e.measure
                    ));
                }
            } else {
                let bad_num = stops.get(stack_len).copied().unwrap_or(stops[0]);
                return Err(format!(
                    "unmatched tuplet-stop (number {}) at measure {}",
                    bad_num, e.measure
                ));
            }
        }
        prev = Some((
            e.measure,
            e.onset,
            e.staff,
            e.voice,
            e.pitch.is_some(),
            e.grace,
            e.grace_seq,
        ));
    }
    // A stop deferred past the final event's chord run flushes here.
    for (dkey, dnum) in deferred_stops.drain(..) {
        flush_stop(&mut out, &mut open, dkey, dnum, measure, dialect)?;
    }
    // Page-cut leftovers stay open: no stops are emitted here. A stop
    // would need the key's current segment for routing, but keys with
    // no events in the final measure have none (and decode grows fresh
    // empty stacks on unknown voice markers, so any routing would
    // error or mis-pop). Open spans at EOS are tolerated on both sides:
    // decode ignores them, the mask still allows EOS, and the next
    // page's implicit-member rule reopens the span by ratio.
    if started {
        if v4 {
            if let Some(vs) = pending_volta_stop.take() {
                out.push(format!("volta-{vs}"));
            }
            out.push(
                pending_right_v4
                    .take()
                    .or_else(|| pending_right.take())
                    .unwrap_or_else(|| "bar".to_string()),
            );
        } else {
            out.push(pending_right.take().unwrap_or_else(|| "bar".to_string()));
        }
    }
    // Layer 3 end-of-system anchored text & lyric blocks (`bekern-full` only).
    if full {
        for (verse, entries) in sys_lyrics {
            out.push("<sys_lyr>".to_string());
            out.push(format!("v={verse}"));
            for (nidx, syl, text) in entries {
                out.push(format!("@{nidx}"));
                if !syl.is_empty() {
                    out.push(syl);
                }
                for w in text.split_whitespace() {
                    out.push(w.to_string());
                }
            }
            out.push("</text_span>".to_string());
        }
        for (tag, nidx, text) in sys_text_spans {
            out.push(tag);
            out.push(format!("@{nidx}"));
            for w in text.split_whitespace() {
                out.push(w.to_string());
            }
            out.push("</text_span>".to_string());
        }
    }
    Ok((out, graces))
}

fn midi_key(e: &BekernNote) -> i32 {
    match e.pitch {
        Some((step, octave, alter)) => midi_of(step, octave, alter),
        None => i32::MAX,
    }
}

fn pitch_tie_key(e: &BekernNote) -> (char, i32, i32) {
    match e.pitch {
        Some((step, octave, alter)) => (step, alter, octave),
        None => ('\u{FFFF}', i32::MAX, i32::MAX),
    }
}

// ---------------------------------------------------------------------------
// Deterministic GT Coverage Sidecar (dynamics/hairpins, lyrics/text, Gate-D
// opt-in drum/tab notation).
//
// Keeps the closed bekern+ token vocabulary and 31/31 suite31 round-trip
// untouched while extracting full measure/beat-aligned ground truth for
// dynamics, hairpins, lyrics, text directions, and (when opted in for
// Gate D) unpitched percussion, slash notation, and guitar tab.
// ---------------------------------------------------------------------------

use serde::{Deserialize, Serialize};

/// Schema version for [`GtCoverageSidecar`] JSON serialization.
pub const GT_SIDECAR_SCHEMA_VERSION: u32 = 1;

/// Extraction options for [`extract_gt_sidecar`].
///
/// `include_percussion_tab` defaults to `false` to enforce the Gate-D
/// boundary (no drum-kit / slash-note / tab events in Gate A-C training).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GtCoverageOptions {
    pub include_percussion_tab: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicEvent {
    pub measure: u32,
    pub onset: f64,
    pub staff: u32,
    pub voice: u32,
    pub mark: String,
    pub bekern_token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HairpinEvent {
    pub measure: u32,
    pub onset: f64,
    pub staff: u32,
    pub voice: u32,
    pub wedge_type: String,
    pub number: u32,
    pub bekern_token: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LyricEvent {
    pub measure: u32,
    pub onset: f64,
    pub staff: u32,
    pub voice: u32,
    pub verse: String,
    pub syllabic: Option<String>,
    pub text: String,
    pub extend: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextDirectionEvent {
    pub measure: u32,
    pub onset: f64,
    pub staff: u32,
    pub voice: u32,
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PercussionEvent {
    pub measure: u32,
    pub onset: f64,
    pub dur_beats: f64,
    pub staff: u32,
    pub voice: u32,
    pub display_step: char,
    pub display_octave: i32,
    pub notehead: Option<String>,
    pub instrument_id: Option<String>,
    pub instrument_name: Option<String>,
    pub chord: bool,
    pub grace: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TabEvent {
    pub measure: u32,
    pub onset: f64,
    pub dur_beats: f64,
    pub staff: u32,
    pub voice: u32,
    pub string: u32,
    pub fret: u32,
    pub pitch: Option<String>,
    pub chord: bool,
    pub grace: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlashSpanEvent {
    pub measure: u32,
    pub onset: f64,
    pub staff: u32,
    pub span_type: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GtCoverageSidecar {
    pub schema_version: u32,
    pub include_percussion_tab: bool,
    pub has_percussion_or_tab: bool,
    pub excluded_staves: Vec<u32>,
    pub dynamics: Vec<DynamicEvent>,
    pub hairpins: Vec<HairpinEvent>,
    pub lyrics: Vec<LyricEvent>,
    pub text_directions: Vec<TextDirectionEvent>,
    pub percussion: Vec<PercussionEvent>,
    pub tab: Vec<TabEvent>,
    pub slash_spans: Vec<SlashSpanEvent>,
}

fn xml_attr(tag: &str, name: &str) -> Option<String> {
    let open_end = tag.find('>').map(|q| q + 1).unwrap_or(tag.len());
    super::musicxml_import::attr_value(&tag[..open_end], name)
}

fn xml_tag_text(s: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let mut pos = 0;
    while let Some(p) = s[pos..].find(&open) {
        let abs = pos + p;
        let after = &s[abs + open.len()..];
        if after.starts_with('>')
            || after.starts_with(' ')
            || after.starts_with('\t')
            || after.starts_with('\n')
            || after.starts_with('\r')
        {
            let gt = s[abs..].find('>')? + abs;
            if s.as_bytes().get(gt.saturating_sub(1)) == Some(&b'/') {
                return None;
            }
            let close = format!("</{tag}>");
            let end = s[gt + 1..].find(&close)? + gt + 1;
            let unescaped = super::musicxml_import::unescape_xml(&s[gt + 1..end]);
            let trimmed = unescaped.trim();
            return if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        pos = abs + open.len();
    }
    None
}

fn xml_blocks<'a>(s: &'a str, tag: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut pos = 0;
    while let Some(p) = s[pos..].find(&open) {
        let abs = pos + p;
        let after = &s[abs + open.len()..];
        let boundary = after.starts_with('>')
            || after.starts_with(' ')
            || after.starts_with('\t')
            || after.starts_with('\n')
            || after.starts_with('\r')
            || after.starts_with('/');
        if !boundary {
            pos = abs + open.len();
            continue;
        }
        let Some(gt_rel) = s[abs..].find('>') else {
            break;
        };
        let gt = abs + gt_rel;
        if s.as_bytes().get(gt.saturating_sub(1)) == Some(&b'/') {
            out.push(&s[abs..=gt]);
            pos = gt + 1;
            continue;
        }
        let Some(end_rel) = s[gt + 1..].find(&close) else {
            break;
        };
        let end = gt + 1 + end_rel + close.len();
        out.push(&s[abs..end]);
        pos = end;
    }
    out
}

fn bekern_dyn_token(mark: &str) -> Option<String> {
    match mark {
        "pp" | "p" | "mp" | "mf" | "f" | "ff" | "sfz" => Some(format!("dyn-{mark}")),
        _ => None,
    }
}

fn bekern_wedge_token(wtype: &str) -> Option<String> {
    match wtype {
        "crescendo" => Some("hairpin-cresc-start".to_string()),
        "diminuendo" => Some("hairpin-dim-start".to_string()),
        "stop" => Some("hairpin-stop".to_string()),
        _ => None,
    }
}

fn sidecar_grace_beats(note_type: Option<&str>) -> f64 {
    match note_type {
        Some("breve") => 8.0,
        Some("whole") => 4.0,
        Some("half") => 2.0,
        Some("quarter") => 1.0,
        Some("eighth") => 0.5,
        Some("16th") => 0.25,
        Some("32nd") => 0.125,
        Some("64th") => 0.0625,
        Some("128th") => 0.03125,
        _ => 0.5,
    }
}

/// Extract a deterministic GT coverage sidecar for the full MusicXML score.
pub fn extract_gt_sidecar(
    xml: &str,
    opts: &GtCoverageOptions,
) -> Result<GtCoverageSidecar, String> {
    extract_gt_sidecar_inner(xml, None, opts)
}

/// Extract a deterministic GT coverage sidecar for a 1-based inclusive
/// measure range `start_measure..=end_measure`.
pub fn extract_gt_sidecar_measures(
    xml: &str,
    start_measure: u32,
    end_measure: u32,
    opts: &GtCoverageOptions,
) -> Result<GtCoverageSidecar, String> {
    if start_measure == 0 || end_measure < start_measure {
        return Err(format!(
            "invalid measure range {start_measure}..{end_measure}"
        ));
    }
    extract_gt_sidecar_inner(xml, Some((start_measure, end_measure)), opts)
}

fn extract_gt_sidecar_inner(
    xml: &str,
    range: Option<(u32, u32)>,
    opts: &GtCoverageOptions,
) -> Result<GtCoverageSidecar, String> {
    if !xml.contains("<score-partwise") {
        return Err("not a score-partwise document".to_string());
    }
    let mut inst_names: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for si in xml_blocks(xml, "score-instrument") {
        if let (Some(id), Some(name)) = (xml_attr(si, "id"), xml_tag_text(si, "instrument-name")) {
            inst_names.insert(id, name);
        }
    }

    let mut dynamics = Vec::new();
    let mut hairpins = Vec::new();
    let mut lyrics = Vec::new();
    let mut text_directions = Vec::new();
    let mut percussion = Vec::new();
    let mut tab = Vec::new();
    let mut slash_spans = Vec::new();
    let mut excluded_staves: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();

    let mut staff_base = 0u32;
    for part in xml_blocks(xml, "part") {
        let measures = xml_blocks(part, "measure");
        let mut divisions = 1i64;
        let mut part_staves = 1u32;
        let mut probe_staff = 1u32;
        for m in &measures {
            for attr in xml_blocks(m, "attributes") {
                if let Some(s) = xml_tag_text(attr, "staves").and_then(|v| v.parse::<u32>().ok()) {
                    part_staves = part_staves.max(s.max(1));
                }
            }
            for note in xml_blocks(m, "note") {
                let local = xml_tag_text(note, "staff")
                    .and_then(|v| v.parse::<u32>().ok())
                    .unwrap_or(probe_staff)
                    .max(1);
                probe_staff = local;
                part_staves = part_staves.max(local);
            }
        }

        for (ord0, meas) in measures.iter().enumerate() {
            let measure = ord0 as u32 + 1;
            let in_range = range.is_none_or(|(s, e)| measure >= s && measure <= e);
            let mut cursor = 0i64;
            let mut last_onset = 0i64;
            let mut last_staff = 1u32;

            // Walk top-level elements inside <measure> in document order.
            let mut rest = match meas.find('>') {
                Some(q) => &meas[q + 1..],
                None => continue,
            };
            while let Some(lt) = rest.find('<') {
                rest = &rest[lt..];
                if rest.starts_with("</measure>") {
                    break;
                } else if rest.starts_with("<attributes") {
                    let Some(end) = rest
                        .find("</attributes>")
                        .map(|q| q + "</attributes>".len())
                    else {
                        break;
                    };
                    let blk = &rest[..end];
                    if let Some(d) =
                        xml_tag_text(blk, "divisions").and_then(|v| v.parse::<i64>().ok())
                    {
                        if d > 0 {
                            divisions = d;
                        }
                    }
                    for clef in xml_blocks(blk, "clef") {
                        let cnum = xml_attr(clef, "number")
                            .and_then(|v| v.parse::<u32>().ok())
                            .unwrap_or(1)
                            .max(1);
                        if let Some(sign) = xml_tag_text(clef, "sign") {
                            if sign.eq_ignore_ascii_case("percussion")
                                || sign.eq_ignore_ascii_case("TAB")
                            {
                                excluded_staves.insert(staff_base + cnum - 1);
                            }
                        }
                    }
                    for ms in xml_blocks(blk, "measure-style") {
                        for sl in xml_blocks(ms, "slash") {
                            let stype = xml_attr(sl, "type").unwrap_or_else(|| "start".to_string());
                            let gstaff = staff_base + last_staff - 1;
                            excluded_staves.insert(gstaff);
                            if opts.include_percussion_tab && in_range {
                                slash_spans.push(SlashSpanEvent {
                                    measure,
                                    onset: super::musicxml_import::round3(
                                        cursor as f64 / divisions as f64,
                                    ),
                                    staff: gstaff,
                                    span_type: stype,
                                });
                            }
                        }
                    }
                    for sd in xml_blocks(blk, "staff-details") {
                        if sd.contains("<staff-tuning") {
                            let snum = xml_attr(sd, "number")
                                .and_then(|v| v.parse::<u32>().ok())
                                .unwrap_or(1)
                                .max(1);
                            excluded_staves.insert(staff_base + snum - 1);
                        }
                    }
                    rest = &rest[end..];
                } else if rest.starts_with("<backup>") || rest.starts_with("<backup ") {
                    let Some(end) = rest.find("</backup>").map(|q| q + "</backup>".len()) else {
                        break;
                    };
                    let d = xml_tag_text(&rest[..end], "duration")
                        .and_then(|v| v.parse::<i64>().ok())
                        .unwrap_or(0);
                    cursor -= d;
                    rest = &rest[end..];
                } else if rest.starts_with("<forward>") || rest.starts_with("<forward ") {
                    let Some(end) = rest.find("</forward>").map(|q| q + "</forward>".len()) else {
                        break;
                    };
                    let d = xml_tag_text(&rest[..end], "duration")
                        .and_then(|v| v.parse::<i64>().ok())
                        .unwrap_or(0);
                    cursor += d;
                    rest = &rest[end..];
                } else if rest.starts_with("<direction") {
                    let Some(end) = rest.find("</direction>").map(|q| q + "</direction>".len())
                    else {
                        break;
                    };
                    let blk = &rest[..end];
                    if in_range && !super::musicxml_import::is_hidden_element(blk) {
                        let local = xml_tag_text(blk, "staff")
                            .and_then(|v| v.parse::<u32>().ok())
                            .unwrap_or(last_staff)
                            .max(1);
                        let gstaff = staff_base + local - 1;
                        let voice = xml_tag_text(blk, "voice")
                            .and_then(|v| v.parse::<u32>().ok())
                            .unwrap_or(1);
                        let onset =
                            super::musicxml_import::round3(cursor as f64 / divisions as f64);

                        let dir_types = xml_blocks(blk, "direction-type");
                        let visible_dts: Vec<&str> = if dir_types.is_empty() {
                            vec![blk]
                        } else {
                            dir_types
                                .into_iter()
                                .filter(|dt| !super::musicxml_import::is_hidden_element(dt))
                                .collect()
                        };

                        for dt in visible_dts {
                            for dyn_blk in xml_blocks(dt, "dynamics") {
                                if super::musicxml_import::is_hidden_element(dyn_blk) {
                                    continue;
                                }
                                let mut inner = match dyn_blk.find('>') {
                                    Some(q) => &dyn_blk[q + 1..],
                                    None => continue,
                                };
                                while let Some(p) = inner.find('<') {
                                    inner = &inner[p..];
                                    if inner.starts_with("</dynamics>") {
                                        break;
                                    }
                                    if inner.starts_with("</") {
                                        if let Some(q) = inner.find('>') {
                                            inner = &inner[q + 1..];
                                            continue;
                                        }
                                        break;
                                    }
                                    let open_end =
                                        inner.find('>').map(|q| q + 1).unwrap_or(inner.len());
                                    let child_hidden = super::musicxml_import::is_hidden_element(
                                        &inner[..open_end],
                                    );
                                    let name: String = inner[1..]
                                        .chars()
                                        .take_while(|c| {
                                            !matches!(c, ' ' | '\t' | '\n' | '\r' | '/' | '>')
                                        })
                                        .collect();
                                    let mark = if name == "other-dynamics" {
                                        xml_tag_text(inner, "other-dynamics")
                                            .unwrap_or_else(|| "other".to_string())
                                    } else {
                                        name.clone()
                                    };
                                    if !child_hidden && !mark.is_empty() {
                                        dynamics.push(DynamicEvent {
                                            measure,
                                            onset,
                                            staff: gstaff,
                                            voice,
                                            bekern_token: bekern_dyn_token(&mark),
                                            mark,
                                        });
                                    }
                                    if name == "other-dynamics" {
                                        if let Some(q) = inner.find("</other-dynamics>") {
                                            inner = &inner[q + "</other-dynamics>".len()..];
                                            continue;
                                        }
                                    }
                                    match inner.find('>') {
                                        Some(q) => inner = &inner[q + 1..],
                                        None => break,
                                    }
                                }
                            }

                            for wedge in xml_blocks(dt, "wedge") {
                                if super::musicxml_import::is_hidden_element(wedge) {
                                    continue;
                                }
                                if let Some(wtype) = xml_attr(wedge, "type") {
                                    if matches!(
                                        wtype.as_str(),
                                        "crescendo" | "diminuendo" | "stop" | "continue"
                                    ) {
                                        let number = xml_attr(wedge, "number")
                                            .and_then(|v| v.parse::<u32>().ok())
                                            .unwrap_or(1)
                                            .max(1);
                                        hairpins.push(HairpinEvent {
                                            measure,
                                            onset,
                                            staff: gstaff,
                                            voice,
                                            bekern_token: bekern_wedge_token(&wtype),
                                            wedge_type: wtype,
                                            number,
                                        });
                                    }
                                }
                            }

                            for w in xml_blocks(dt, "words") {
                                if super::musicxml_import::is_hidden_element(w) {
                                    continue;
                                }
                                if let Some(txt) = xml_tag_text(w, "words") {
                                    text_directions.push(TextDirectionEvent {
                                        measure,
                                        onset,
                                        staff: gstaff,
                                        voice,
                                        kind: "words".to_string(),
                                        text: txt,
                                    });
                                }
                            }
                            for r in xml_blocks(dt, "rehearsal") {
                                if super::musicxml_import::is_hidden_element(r) {
                                    continue;
                                }
                                if let Some(txt) = xml_tag_text(r, "rehearsal") {
                                    text_directions.push(TextDirectionEvent {
                                        measure,
                                        onset,
                                        staff: gstaff,
                                        voice,
                                        kind: "rehearsal".to_string(),
                                        text: txt,
                                    });
                                }
                            }
                            for m in xml_blocks(dt, "metronome") {
                                if super::musicxml_import::is_hidden_element(m) {
                                    continue;
                                }
                                let bu = xml_tag_text(m, "beat-unit").unwrap_or_default();
                                let dots = ".".repeat(xml_blocks(m, "beat-unit-dot").len());
                                let pm = xml_tag_text(m, "per-minute").unwrap_or_default();
                                let txt = if !bu.is_empty() && !pm.is_empty() {
                                    format!("{bu}{dots}={pm}")
                                } else {
                                    format!("{bu}{dots}{pm}")
                                };
                                if !txt.is_empty() {
                                    text_directions.push(TextDirectionEvent {
                                        measure,
                                        onset,
                                        staff: gstaff,
                                        voice,
                                        kind: "metronome".to_string(),
                                        text: txt,
                                    });
                                }
                            }
                        }
                    }
                    rest = &rest[end..];
                } else if rest.starts_with("<harmony") {
                    let Some(end) = rest.find("</harmony>").map(|q| q + "</harmony>".len()) else {
                        break;
                    };
                    let blk = &rest[..end];
                    if in_range {
                        let local = xml_tag_text(blk, "staff")
                            .and_then(|v| v.parse::<u32>().ok())
                            .unwrap_or(last_staff)
                            .max(1);
                        let gstaff = staff_base + local - 1;
                        if let Some(htxt) = super::musicxml_import::parse_harmony(blk) {
                            text_directions.push(TextDirectionEvent {
                                measure,
                                onset: super::musicxml_import::round3(
                                    cursor as f64 / divisions as f64,
                                ),
                                staff: gstaff,
                                voice: 1,
                                kind: "harmony".to_string(),
                                text: htxt,
                            });
                        }
                    }
                    rest = &rest[end..];
                } else if rest.starts_with("<note") {
                    let Some(end) = rest.find("</note>").map(|q| q + "</note>".len()) else {
                        break;
                    };
                    let blk = &rest[..end];
                    let is_chord = blk.contains("<chord/>") || blk.contains("<chord ");
                    let is_grace = blk.contains("<grace/>") || blk.contains("<grace ");
                    let dur = xml_tag_text(blk, "duration")
                        .and_then(|v| v.parse::<i64>().ok())
                        .unwrap_or(0);
                    let dur_beats = if is_grace {
                        sidecar_grace_beats(xml_tag_text(blk, "type").as_deref())
                    } else {
                        dur as f64 / divisions as f64
                    };
                    let onset_ticks = if is_chord { last_onset } else { cursor };
                    let onset =
                        super::musicxml_import::round3(onset_ticks as f64 / divisions as f64);
                    let local = xml_tag_text(blk, "staff")
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(last_staff)
                        .max(1);
                    last_staff = local;
                    let gstaff = staff_base + local - 1;
                    let voice = xml_tag_text(blk, "voice")
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(1);

                    if in_range {
                        for lyr in xml_blocks(blk, "lyric") {
                            if super::musicxml_import::is_hidden_element(lyr) {
                                continue;
                            }
                            let verse = xml_attr(lyr, "number").unwrap_or_else(|| "1".to_string());
                            let syllabic = xml_tag_text(lyr, "syllabic");
                            let text = xml_blocks(lyr, "text")
                                .into_iter()
                                .find(|tb| !super::musicxml_import::is_hidden_element(tb))
                                .and_then(|tb| xml_tag_text(tb, "text"));
                            let extend = lyr.contains("<extend");
                            if text.is_some() || extend {
                                lyrics.push(LyricEvent {
                                    measure,
                                    onset,
                                    staff: gstaff,
                                    voice,
                                    verse,
                                    syllabic,
                                    text: text.unwrap_or_default(),
                                    extend,
                                });
                            }
                        }
                    }

                    if let Some(unp) = xml_blocks(blk, "unpitched").into_iter().next() {
                        excluded_staves.insert(gstaff);
                        if opts.include_percussion_tab && in_range {
                            let dstep = xml_tag_text(unp, "display-step")
                                .and_then(|s| s.chars().next())
                                .unwrap_or('C')
                                .to_ascii_uppercase();
                            let doct = xml_tag_text(unp, "display-octave")
                                .and_then(|v| v.parse::<i32>().ok())
                                .unwrap_or(4);
                            let notehead =
                                xml_tag_text(blk, "notehead").map(|s| s.to_ascii_lowercase());
                            let inst_id = xml_blocks(blk, "instrument")
                                .into_iter()
                                .next()
                                .and_then(|el| xml_attr(el, "id"));
                            let instrument_name =
                                inst_id.as_ref().and_then(|id| inst_names.get(id).cloned());
                            percussion.push(PercussionEvent {
                                measure,
                                onset,
                                dur_beats: super::musicxml_import::round3(dur_beats),
                                staff: gstaff,
                                voice,
                                display_step: dstep,
                                display_octave: doct,
                                notehead,
                                instrument_id: inst_id,
                                instrument_name,
                                chord: is_chord,
                                grace: is_grace,
                            });
                        }
                    }

                    if let Some(tech) = xml_blocks(blk, "technical").into_iter().next() {
                        if let (Some(s_num), Some(f_num)) = (
                            xml_tag_text(tech, "string").and_then(|v| v.parse::<u32>().ok()),
                            xml_tag_text(tech, "fret").and_then(|v| v.parse::<u32>().ok()),
                        ) {
                            excluded_staves.insert(gstaff);
                            if opts.include_percussion_tab && in_range {
                                let pitch = xml_blocks(blk, "pitch").into_iter().next().map(|p| {
                                    let st =
                                        xml_tag_text(p, "step").unwrap_or_else(|| "C".to_string());
                                    let al = xml_tag_text(p, "alter")
                                        .and_then(|v| v.parse::<i32>().ok())
                                        .unwrap_or(0);
                                    let oc = xml_tag_text(p, "octave")
                                        .unwrap_or_else(|| "4".to_string());
                                    let acc = match al {
                                        1 => "#",
                                        2 => "x",
                                        -1 => "b",
                                        -2 => "bb",
                                        _ => "",
                                    };
                                    format!("{st}{acc}{oc}")
                                });
                                tab.push(TabEvent {
                                    measure,
                                    onset,
                                    dur_beats: super::musicxml_import::round3(dur_beats),
                                    staff: gstaff,
                                    voice,
                                    string: s_num,
                                    fret: f_num,
                                    pitch,
                                    chord: is_chord,
                                    grace: is_grace,
                                });
                            }
                        }
                    }

                    if !is_chord {
                        last_onset = cursor;
                        if !is_grace {
                            cursor += dur;
                        }
                    }
                    rest = &rest[end..];
                } else {
                    match rest.find('>') {
                        Some(q) => rest = &rest[q + 1..],
                        None => break,
                    }
                }
            }
        }
        staff_base += part_staves;
    }

    Ok(GtCoverageSidecar {
        schema_version: GT_SIDECAR_SCHEMA_VERSION,
        include_percussion_tab: opts.include_percussion_tab,
        has_percussion_or_tab: !excluded_staves.is_empty(),
        excluded_staves: excluded_staves.into_iter().collect(),
        dynamics,
        hairpins,
        lyrics,
        text_directions,
        percussion,
        tab,
        slash_spans,
    })
}

#[cfg(test)]
mod tests {
    use super::super::musicxml_import::{BekernNote, StaffHeader};
    use super::duration_token;
    use super::{midi_of, to_bekern};

    #[test]
    fn duration_table_covers_dotted_values() {
        assert_eq!(duration_token(0.5), Some(("eighth", 0)));
        assert_eq!(duration_token(1.5), Some(("quarter", 1)));
        assert_eq!(duration_token(3.5), Some(("half", 2)));
        assert_eq!(duration_token(4.0), Some(("whole", 0)));
        assert_eq!(duration_token(8.0), Some(("breve", 0)));
        assert_eq!(duration_token(0.0625), Some(("64th", 0)));
        // Triplet quarter: not representable, never rounded.
        assert_eq!(duration_token(2.0 / 3.0), None);
    }

    #[test]
    fn duration_table_covers_128th_and_dotted_64th() {
        // Leland cull recovery (2026-11-22): 308 pages failed on 128th
        // notes (0.03125, below the 64th table floor) and 8 on dotted
        // 64ths (0.09375, the one missing dotted row).
        assert_eq!(duration_token(0.03125), Some(("128th", 0)));
        assert_eq!(duration_token(0.09375), Some(("64th", 1)));
        // Snap edges: within tolerance snaps, past it fails closed.
        assert_eq!(duration_token(0.03125 + 0.004), Some(("128th", 0)));
        assert_eq!(duration_token(0.03125 + 0.006), None);
        // Neighbors unchanged: 64th still wins its own cell.
        assert_eq!(duration_token(0.0625), Some(("64th", 0)));
        assert_eq!(duration_token(0.125), Some(("32nd", 0)));
    }

    #[test]
    fn duration_token_snaps_tick_quantized_triplets() {
        // suite31 tick-quantized triplet 16ths (divisions 10080):
        // cpebach-h186 m3 + weber-concertino m18 (1683 ticks),
        // schubert-lindenbaum m1 (1654 and 1693 ticks). True written
        // value is a 16th (0.25) in all three cases.
        assert_eq!(duration_token(5049.0 / 20160.0), Some(("16th", 0)));
        assert_eq!(duration_token(4962.0 / 20160.0), Some(("16th", 0)));
        assert_eq!(duration_token(5079.0 / 20160.0), Some(("16th", 0)));
        // Genuine non-dyadic values still fail closed: 0.26 sits 0.01
        // off the table, far past the snap tolerance.
        assert_eq!(duration_token(0.26), None);
    }

    #[allow(clippy::too_many_arguments)]
    fn note(
        measure: u32,
        onset: f64,
        step: char,
        octave: i32,
        alter: i32,
        dur: f64,
        voice: u32,
        staff: u32,
    ) -> BekernNote {
        BekernNote {
            measure,
            onset,
            pitch: Some((step, octave, alter)),
            dur_beats: dur,
            voice,
            staff,
            tie_start: false,
            tie_stop: false,
            grace: false,
            grace_seq: 0,
            slur_start: false,
            slur_stop: false,
            articulations: Vec::new(),
            v2_articulations: Vec::new(),
            cue: false,
            xstaff: None,
            tuplet_ratio: None,
            tuplet_start: None,
            tuplet_stop: None,
            measure_rest: false,
            clef_change: None,
            key_change: None,
            time_change: None,
            dynamic: None,
            v2_dynamic: None,
            extra_dynamics: Vec::new(),
            hairpin: None,
            extra_hairpins: Vec::new(),
            ottava: None,
            barline_left: None,
            barline_right: None,
            volta: None,
            full: None,
        }
    }

    #[test]
    fn token_stream_orders_and_marks_everything() {
        let headers = vec![
            StaffHeader {
                staff: 1,
                clef_sign: 'F',
                clef_line: 4,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
            StaffHeader {
                staff: 0,
                clef_sign: 'G',
                clef_line: 2,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
        ];
        let mut tied = note(1, 0.0, 'C', 4, 0, 1.0, 1, 0);
        tied.tie_start = true;
        let events = vec![
            // Unsorted input: rest on staff 1 sorts after staff-0 notes.
            BekernNote {
                measure: 1,
                onset: 0.0,
                pitch: None,
                dur_beats: 3.0,
                voice: 1,
                staff: 1,
                tie_start: false,
                tie_stop: false,
                grace: false,
                grace_seq: 0,
                slur_start: false,
                slur_stop: false,
                articulations: Vec::new(),
                v2_articulations: Vec::new(),
                cue: false,
                xstaff: None,
                tuplet_ratio: None,
                tuplet_start: None,
                tuplet_stop: None,
                measure_rest: false,
                clef_change: None,
                key_change: None,
                time_change: None,
                dynamic: None,
                v2_dynamic: None,
                extra_dynamics: Vec::new(),
                hairpin: None,
                extra_hairpins: Vec::new(),
                ottava: None,
                barline_left: None,
                barline_right: None,
                volta: None,
                full: None,
            },
            note(1, 0.0, 'E', 4, 1, 0.5, 1, 0),
            tied,
            note(1, 1.0, 'G', 4, 0, 1.5, 1, 0),
        ];
        let (toks, graces) = to_bekern(&events, &headers).unwrap();
        assert_eq!(graces, 0);
        assert_eq!(
            toks,
            vec![
                "clef-G-2",
                "key+0",
                "time-4-4",
                "clef-F-4",
                "key+0",
                "time-4-4",
                "voice-1",
                "quarter",
                "C",
                "4",
                "tie-start",
                "chord",
                "eighth",
                "E",
                "4",
                "a1",
                "quarter",
                "G",
                "4",
                "dot",
                "voice-2",
                "rest",
                "half",
                "dot",
                "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    // Cross-staff triplet (ds0037 ordinal 39 skeleton): bracket 1 opens
    // on key A, middle members + stop live on key B, then key A plays a
    // plain rest and a plain quarter. The span must close right after
    // key A's gap fill so the trailing quarter decodes unscaled; the
    // bar must carry no tail stop and no reopen. Rests are unscored but
    // cursor-exactness is asserted through the note positions.
    #[test]
    fn cross_staff_bracket_closes_before_trailing_plain_quarter() {
        let headers = vec![
            StaffHeader {
                staff: 0,
                clef_sign: 'G',
                clef_line: 2,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
            StaffHeader {
                staff: 1,
                clef_sign: 'G',
                clef_line: 2,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
        ];
        let mut e4b = note(1, 0.0, 'E', 4, -1, 0.5, 1, 0);
        e4b.tuplet_ratio = Some((3, 2));
        e4b.tuplet_start = Some(1);
        let mut f3a = note(1, 0.333, 'F', 3, 0, 0.5, 1, 1);
        f3a.tuplet_ratio = Some((3, 2));
        let mut ab3a = note(1, 0.667, 'A', 3, -1, 0.5, 1, 1);
        ab3a.tuplet_ratio = Some((3, 2));
        ab3a.tuplet_stop = Some(1);
        let mut d4 = note(1, 1.0, 'D', 4, 0, 0.5, 1, 0);
        d4.tuplet_ratio = Some((3, 2));
        d4.tuplet_start = Some(1);
        let mut f3b = note(1, 1.333, 'F', 3, 0, 0.5, 1, 1);
        f3b.tuplet_ratio = Some((3, 2));
        let mut ab3b = note(1, 1.667, 'A', 3, -1, 0.5, 1, 1);
        ab3b.tuplet_ratio = Some((3, 2));
        ab3b.tuplet_stop = Some(1);
        let events = vec![
            e4b,
            f3a,
            ab3a,
            d4,
            f3b,
            ab3b,
            note(1, 2.0, 'R', 4, 0, 0.0, 1, 0),
            note(1, 3.0, 'F', 5, 0, 1.0, 1, 0),
        ];
        // Plain rest: pitch None.
        let mut evs = events;
        evs[6].pitch = None;
        evs[6].dur_beats = 1.0;
        let (toks, _) = to_bekern(&evs, &headers).unwrap();
        assert_eq!(
            toks,
            vec![
                "clef-G-2",
                "key+0",
                "time-4-4",
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
                "tuplet-start-3-2",
                "eighth",
                "E",
                "4",
                "a-1",
                "rest",
                "quarter",
                "eighth",
                "D",
                "4",
                "rest",
                "quarter",
                // Synthetic precise stop: key A's span closes after its
                // gap fill, so the rest and the trailing quarter below
                // decode unscaled.
                "tuplet-stop",
                "rest",
                "quarter",
                "quarter",
                "F",
                "5",
                "voice-2",
                "tuplet-start-3-2",
                "rest",
                "eighth",
                "tuplet-stop",
                "tuplet-start-3-2",
                "eighth",
                "F",
                "3",
                "eighth",
                "A",
                "3",
                "a-1",
                "tuplet-stop",
                "tuplet-start-3-2",
                "rest",
                "eighth",
                "tuplet-stop",
                "tuplet-start-3-2",
                "eighth",
                "F",
                "3",
                "eighth",
                "A",
                "3",
                "a-1",
                "tuplet-stop",
                "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn midi_of_matches_scorer_arithmetic() {
        assert_eq!(midi_of('C', 4, 0), 60);
        assert_eq!(midi_of('A', 3, 1), 58);
    }

    const TRIPLET: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start" number="1"/></notations></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop" number="1"/></notations></note>
<note><rest/><duration>36</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn triplet_emits_written_durations_inside_span_tokens() {
        // Triplet eighths perform 4 ticks at divisions=12 (0.333 beats):
        // untypeable as-is. The written duration (4*3/2 = 6 ticks = an
        // eighth) plus tuplet span tokens must come out instead of the
        // whole page erroring.
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(TRIPLET).unwrap();
        let events = bekern_events(TRIPLET).unwrap();
        assert_eq!(events.len(), 4, "3 triplet notes + closing rest");
        let (toks, graces) = to_bekern(&events, &headers).unwrap();
        assert_eq!(graces, 0);
        assert_eq!(
            toks,
            vec![
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
                "tuplet-start-3-2",
                "eighth",
                "C",
                "4",
                "eighth",
                "D",
                "4",
                "eighth",
                "E",
                "4",
                "tuplet-stop",
                "rest",
                "half",
                "dot",
                "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn tuplet_stop_deferred_past_chord_run() {
        // The stop belongs to the whole chord: emitted after the run,
        // never between the root and its chord tone.
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(CHORD_STOP_TRIPLET).unwrap();
        let events = bekern_events(CHORD_STOP_TRIPLET).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec![
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
                "tuplet-start-3-2",
                "eighth",
                "C",
                "4",
                "eighth",
                "D",
                "4",
                "eighth",
                "E",
                "4",
                "chord",
                "eighth",
                "G",
                "4",
                "tuplet-stop",
                "rest",
                "half",
                "dot",
                "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn repeated_stop_on_chord_tone_is_idempotent() {
        // Engraver repeated the stop on the chord tone: same tokens as
        // the single-stop page, no error.
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(REPEATED_STOP_TRIPLET).unwrap();
        let events = bekern_events(REPEATED_STOP_TRIPLET).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec![
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
                "tuplet-start-3-2",
                "eighth",
                "C",
                "4",
                "eighth",
                "D",
                "4",
                "eighth",
                "E",
                "4",
                "chord",
                "eighth",
                "G",
                "4",
                "tuplet-stop",
                "rest",
                "half",
                "dot",
                "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn stray_stop_with_no_open_span_errors() {
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(STRAY_STOP).unwrap();
        let events = bekern_events(STRAY_STOP).unwrap();
        let err = to_bekern(&events, &headers).unwrap_err();
        assert!(
            err.contains("unmatched tuplet-stop"),
            "fail closed, got: {err}"
        );
    }

    fn plain_headers() -> Vec<StaffHeader> {
        vec![StaffHeader {
            staff: 0,
            clef_sign: 'G',
            clef_line: 2,
            clef_octave_change: None,
            key_fifths: 0,
            beats: 4,
            beat_type: 4,
            full: None,
        }]
    }

    fn toks(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn visual_bracket_without_time_mod_encodes_straight() {
        // Regression: ds0091 m37 part-2 staff-1 (frozen pages 3/5, spike
        // pages p2/p6). The engraved ticks are straight eighths under a
        // visual-only triplet bracket (markers, no time-modification);
        // opening a scaling span for it phantom-shifted every member
        // (0.167-beat "untypeable rest gap 0.166" lies). Straight in,
        // straight out: no tuplet tokens, no gap fills.
        let mut evs = vec![
            note(1, 0.0, 'D', 4, 0, 0.5, 1, 0),
            note(1, 0.0, 'F', 4, 0, 0.5, 1, 0),
            note(1, 0.0, 'C', 5, 0, 0.5, 1, 0),
            note(1, 0.5, 'E', 4, 0, 0.5, 1, 0),
            note(1, 0.5, 'G', 4, 0, 0.5, 1, 0),
            note(1, 0.5, 'C', 5, 0, 0.5, 1, 0),
            note(1, 1.0, 'F', 4, 0, 0.5, 1, 0),
            note(1, 1.0, 'A', 4, 0, 0.5, 1, 0),
            note(1, 1.0, 'C', 5, 0, 0.5, 1, 0),
        ];
        evs[0].tuplet_start = Some(1);
        evs[3].tuplet_stop = Some(1);
        let mut rest = note(1, 1.5, 'C', 4, 0, 0.5, 1, 0);
        rest.pitch = None;
        evs.push(rest);
        let (t, _) = to_bekern(&evs, &plain_headers()).unwrap();
        assert_eq!(
            t,
            toks(&[
                "clef-G-2", "key+0", "time-4-4", "voice-1", "eighth", "D", "4", "chord", "eighth",
                "F", "4", "chord", "eighth", "C", "5", "eighth", "E", "4", "chord", "eighth", "G",
                "4", "chord", "eighth", "C", "5", "eighth", "F", "4", "chord", "eighth", "A", "4",
                "chord", "eighth", "C", "5", "rest", "eighth", "bar",
            ])
        );
    }

    #[test]
    fn visual_bracket_stop_balances_start_without_tokens() {
        // Regression: ds0324-p4 split-m8. Four straight 16ths under a
        // visual-only bracket (start on F, stop on E, no time-mod). No
        // span opens, so no early close dangles: the stop balances the
        // pending visual start and emits nothing. The real eighth rest
        // before the run still fills explicitly.
        let mut evs = vec![
            note(1, 0.0, 'C', 4, 0, 0.5, 1, 0),
            note(1, 0.5, 'E', 4, 0, 0.5, 1, 0),
            note(1, 1.5, 'F', 4, 0, 0.25, 1, 0),
            note(1, 1.75, 'A', 4, 0, 0.25, 1, 0),
            note(1, 2.0, 'C', 5, 0, 0.25, 1, 0),
            note(1, 2.25, 'E', 4, 0, 0.25, 1, 0),
        ];
        evs[2].tuplet_start = Some(1);
        evs[5].tuplet_stop = Some(1);
        let (t, _) = to_bekern(&evs, &plain_headers()).unwrap();
        assert_eq!(
            t,
            toks(&[
                "clef-G-2", "key+0", "time-4-4", "voice-1", "eighth", "C", "4", "eighth", "E", "4",
                "rest", "eighth", "16th", "F", "4", "16th", "A", "4", "16th", "C", "5", "16th",
                "E", "4", "bar",
            ])
        );
    }

    #[test]
    fn truncated_bracket_stop_with_ratio_reopens_implicitly() {
        // Page-truncated real bracket: the opener lives off-page, but the
        // stopped note carries its ratio, so timing is exact. The span
        // opens implicitly (explicit start token) and closes through the
        // normal deferred path — balanced, never dangling.
        let mut e = note(1, 0.0, 'C', 4, 0, 0.5, 1, 0);
        e.tuplet_ratio = Some((3, 2));
        e.tuplet_stop = Some(1);
        let (t, _) = to_bekern(std::slice::from_ref(&e), &plain_headers()).unwrap();
        assert_eq!(
            t,
            toks(&[
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
                "tuplet-start-3-2",
                "eighth",
                "C",
                "4",
                "tuplet-stop",
                "bar",
            ])
        );
    }

    #[test]
    fn residual_dust_gap_snaps_to_64th_grid() {
        // Regression: ds0324-7 (0.065 written for a true 64th under a
        // 1.40625 nested scale). Sub-64th dust inside a real span snaps;
        // straight-time gaps and structural remainders stay loud.
        use super::emit_rest;
        let scale = 1.40625f64;
        let dust_tol = scale * 0.0015;
        let dust_cap = 4.0 * scale * 0.0015;
        let mut out = Vec::new();
        emit_rest(&mut out, 0.065, 7, dust_tol, Some(dust_cap)).unwrap();
        assert_eq!(out, toks(&["rest", "64th"]));
        // Straight time: identical gap fails closed.
        let mut out2 = Vec::new();
        let err = emit_rest(&mut out2, 0.065, 7, 0.0015, None).unwrap_err();
        assert!(err.contains("untypeable rest gap"), "got: {err}");
        assert!(out2.is_empty(), "failed emits stay atomic");
        // Structural remainder (0.166 -> 32nd + 0.041) stays loud even
        // with span context: the snap bound only covers dust.
        let mut out3 = Vec::new();
        let err = emit_rest(&mut out3, 0.166, 3, 0.0015, Some(4.0 * 0.0015)).unwrap_err();
        assert!(err.contains("untypeable rest gap"), "got: {err}");
        assert!(out3.is_empty(), "failed emits stay atomic");
    }

    #[test]
    fn rest_tiler_covers_128th_and_dotted_64th() {
        // Same Leland recovery as duration_token: exact 128th and
        // dotted-64th gaps tile instead of failing loudly.
        use super::emit_rest;
        let mut out = Vec::new();
        emit_rest(&mut out, 0.03125, 7, 0.0015, None).unwrap();
        assert_eq!(out, toks(&["rest", "128th"]));
        let mut out = Vec::new();
        emit_rest(&mut out, 0.09375, 7, 0.0015, None).unwrap();
        assert_eq!(out, toks(&["rest", "64th", "dot"]));
        // Off-grid remainder still fails closed (no partial fill).
        let mut out = Vec::new();
        let err = emit_rest(&mut out, 0.05, 7, 0.0015, None).unwrap_err();
        assert!(err.contains("untypeable rest gap"), "got: {err}");
        assert!(out.is_empty(), "failed emits stay atomic");
    }

    // Triplet whose final note is a two-tone chord (stop marker on the
    // root only, MuseScore style): the stop must come AFTER the whole
    // chord run, so the chord tone stays inside the bracket and scaled.
    const CHORD_STOP_TRIPLET: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start" number="1"/></notations></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop" number="1"/></notations></note>
<note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><rest/><duration>36</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    // Same page, but the engraver repeated the stop marker on the chord
    // tone too: idempotent like the start path (single stop after the
    // run), never a mid-chord flush or an error.
    const REPEATED_STOP_TRIPLET: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start" number="1"/></notations></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop" number="1"/></notations></note>
<note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop" number="1"/></notations></note>
<note><rest/><duration>36</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    // Stop marker with no open span (no time-mod anywhere): unbalanced
    // input must fail closed, like a number mismatch or a decode pop
    // of an empty stack — never a silent skip.
    const STRAY_STOP: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><notations><tuplet type="stop" number="1"/></notations></note>
<note><rest/><duration>36</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    const ODD_DIV_TRIPLET: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start" number="1"/></notations></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>7</duration><voice>1</voice><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop" number="1"/></notations></note>
</measure>
</part>
</score-partwise>"#;

    const BREVE_NOTE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice><type>breve</type></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn breve_note_emits_breve_token() {
        // 8-beat note (e.g. ds0349): decomposing into whole notes would
        // teach the decoder an arithmetic alias of the engraved glyph.
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(BREVE_NOTE).unwrap();
        let events = bekern_events(BREVE_NOTE).unwrap();
        assert_eq!(events.len(), 1);
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec!["clef-G-2", "key+0", "time-4-4", "voice-1", "breve", "C", "4", "bar",]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn fractional_tick_triplet_recovers_exact_written_value() {
        // Double-dotted-eighth triplet member at divisions=12: performed
        // 7 ticks, written 7*3/(2*12) = 0.875 exactly in f64. A
        // tick-exactness gate would reject this (21 % 2 != 0); the float
        // quotient hits the duration table dead on.
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(ODD_DIV_TRIPLET).unwrap();
        let events = bekern_events(ODD_DIV_TRIPLET).unwrap();
        assert_eq!(events.len(), 3);
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec![
                "clef-G-2",
                "key+0",
                "time-4-4",
                "voice-1",
                "tuplet-start-3-2",
                "eighth",
                "C",
                "4",
                "eighth",
                "D",
                "4",
                "eighth",
                "E",
                "4",
                "dot",
                "dot",
                "tuplet-stop",
                "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    const BAR_REST_98: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>8</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>9</beats><beat-type>8</beat-type></time></attributes>
<note><rest measure="yes"/><duration>36</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn full_bar_rest_in_compound_meter_is_one_token() {
        // 9/8 whole-bar rest: 4.5 beats, no plain duration token.
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(BAR_REST_98).unwrap();
        let events = bekern_events(BAR_REST_98).unwrap();
        assert_eq!(events.len(), 1);
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec!["clef-G-2", "key+0", "time-9-8", "voice-1", "bar-rest", "bar",]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );
    }

    const FINE_DURATIONS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>128</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>64th</type></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>24</duration><voice>1</voice><type>32nd</type><dot/></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>28</duration><voice>1</voice><type>32nd</type><dot/><dot/></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn sixtyfourth_and_dotted_thirtyseconds_survive() {
        // 64ths (0.0625) and dotted 32nds (0.1875/0.21875) must not be
        // mangled by decimal rounding: the tokenizer matches exact tick
        // quotients (the old round3 turned 0.0625 into 0.062).
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(FINE_DURATIONS).unwrap();
        let events = bekern_events(FINE_DURATIONS).unwrap();
        assert_eq!(events.len(), 3);
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec![
                "clef-G-2", "key+0", "time-4-4", "voice-1", "64th", "C", "4", "32nd", "D", "4",
                "dot", "32nd", "E", "4", "dot", "dot", "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn chord_tones_carry_an_explicit_marker() {
        // Same (measure, onset, staff, voice), both pitched: the second
        // tone must be marked — without it the token stream cannot tell
        // a chord from sequential same-voice notes.
        let headers = vec![StaffHeader {
            staff: 0,
            clef_sign: 'G',
            clef_line: 2,
            clef_octave_change: None,
            key_fifths: 0,
            beats: 4,
            beat_type: 4,
            full: None,
        }];
        let events = vec![
            note(1, 0.0, 'C', 4, 0, 1.0, 1, 0),
            note(1, 0.0, 'E', 4, 0, 1.0, 1, 0),
            note(1, 1.0, 'G', 4, 0, 1.0, 1, 0),
        ];
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec![
                "clef-G-2", "key+0", "time-4-4", "voice-1", "quarter", "C", "4", "chord",
                "quarter", "E", "4", "quarter", "G", "4", "bar",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn ds0001_page_one_tokenizes_to_golden_count() {
        // Golden pin: tokenizer output on real corpus data. Page-1 event
        // counts (179/11) triple-reconcile with ds0001-p1.json ScoreInput.
        // Breakdown, each verified against the MusicXML independently:
        // headers 3 staves x 3 = 9; pitched 168 x 3 base + 33 alter +
        // 22 dots (18 pitched + 4 on rests) = 559; plain rests 7 x 2 =
        // 14 (6 written + 1 gap-fill `rest quarter` for voice 2's
        // `<forward>`-covered entry silence in m1); whole-bar rests
        // (measure="yes") 5 x 1 = 5; `chord` markers 47 (one per 2nd+
        // chord tone); `voice-N` markers 128 (one per voice run: token
        // order interleaves voices by onset, max voice-6 here);
        // barlines 12 `bar` + 1 `bar-double` (measure 5 closes
        // light-light in the score); bekern+ marks 25 (5 slur-start
        // 2 fermata, dyn-p + dyn-mf, 3 hairpin-cresc-start +
        // 4 hairpin-dim-start + 4 hairpin-stop): 9 + 559 + 14 + 5 + 47
        // + 128 + 13 + 25 = 800.
        // The 5 bar rests previously emitted `rest quarter dot` (their
        // stored duration is a dotted quarter); `bar-rest` matches the
        // rendered bar-rest glyph. A re-render with different pagination
        // updates the 800.
        let xml = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ds0001.musicxml"
        ))
        .expect("corpus fixture ds0001.musicxml");
        let breaks = super::super::musicxml_import::page_breaks(&xml);
        assert!(
            breaks.len() >= 2,
            "expected multi-page score, got {breaks:?}"
        );
        let p1_end = breaks[1].1 - 1;
        let headers = super::super::musicxml_import::staff_headers(&xml).unwrap();
        assert_eq!(headers.len(), 3, "page-1 staves");
        let events: Vec<super::super::musicxml_import::BekernNote> =
            super::super::musicxml_import::bekern_events(&xml)
                .unwrap()
                .into_iter()
                .filter(|e| e.measure <= p1_end)
                .collect();
        assert_eq!(events.len(), 179, "page-1 events vs ds0001-p1.json");
        assert_eq!(
            events.iter().filter(|e| e.pitch.is_none()).count(),
            11,
            "page-1 rests vs ds0001-p1.json"
        );
        let (toks, graces) = to_bekern(&events, &headers).unwrap();
        assert_eq!(graces, 0, "unexpected grace notes on ds0001-1");
        let bars = toks.iter().filter(|t| t.as_str() == "bar").count();
        assert_eq!(bars, 12, "plain barlines (measure 5 closes light-light)");
        assert_eq!(
            toks.iter().filter(|t| t.as_str() == "bar-double").count(),
            1,
            "measure-5 light-light close"
        );
        assert_eq!(
            toks.iter().filter(|t| t.as_str() == "bar-rest").count(),
            5,
            "whole-bar rests become one token each"
        );
        assert_eq!(
            toks.iter().filter(|t| t.as_str() == "chord").count(),
            47,
            "one marker per 2nd+ chord tone"
        );
        assert_eq!(
            toks.iter().filter(|t| t.starts_with("voice-")).count(),
            55,
            "one canonical marker per active (staff, voice) per bar"
        );
        // bekern+ marks on page 1 (each verified against the score):
        // 5 slur runs, 2 fermatas, p + mf dynamics, 3 cresc + 4 dim
        // openings closed by 4 stops.
        for (tok, n) in [
            ("slur-start", 5),
            ("slur-stop", 5),
            ("fermata", 2),
            ("dyn-p", 1),
            ("dyn-mf", 1),
            ("hairpin-cresc-start", 3),
            ("hairpin-dim-start", 4),
            ("hairpin-stop", 4),
        ] {
            assert_eq!(
                toks.iter().filter(|t| t.as_str() == tok).count(),
                n,
                "bekern+ mark {tok}"
            );
        }
        assert_eq!(toks.len(), 727, "golden token total");
    }

    #[test]
    fn overflow_rest_preserves_attached_dynamic_and_hairpin() {
        // An invisible bar-overflow spacing rest (onset >= measure cap) is
        // skipped by to_bekern, but any dynamic/hairpin attached to it must
        // survive on the measure rather than being silently dropped.
        let mut overflow_rest = note(1, 4.0, 'C', 4, 0, 1.0, 1, 0);
        overflow_rest.pitch = None;
        overflow_rest.dynamic = Some("dyn-ff".to_string());
        overflow_rest.hairpin = Some("hairpin-stop".to_string());
        let events = vec![note(1, 0.0, 'C', 4, 0, 4.0, 1, 0), overflow_rest];
        let (toks, skipped) = to_bekern(&events, &plain_headers()).unwrap();
        assert_eq!(skipped, 1);
        assert!(toks.iter().any(|t| t == "dyn-ff"), "got: {toks:?}");
        assert!(toks.iter().any(|t| t == "hairpin-stop"), "got: {toks:?}");
    }

    #[test]
    fn sidecar_extracts_full_dynamics_hairpins_lyrics_and_text() {
        use super::{extract_gt_sidecar, extract_gt_sidecar_measures, GtCoverageOptions};
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
  <attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
  <direction><direction-type><rehearsal>A</rehearsal></direction-type></direction>
  <direction><direction-type><words>dolce</words></direction-type></direction>
  <direction><direction-type><dynamics><ppp/></dynamics></direction-type></direction>
  <direction><direction-type><wedge type="crescendo" number="1"/></direction-type></direction>
  <harmony><root><root-step>C</root-step></root><kind text="maj7">major-seventh</kind></harmony>
  <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice>
    <lyric number="1"><syllabic>begin</syllabic><text>Hel</text></lyric>
    <lyric number="2"><syllabic>single</syllabic><text>La</text><extend/></lyric>
  </note>
  <direction><direction-type><wedge type="continue" number="1"/></direction-type></direction>
  <direction><direction-type><dynamics><f/></dynamics></direction-type></direction>
  <note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice>
    <lyric number="1"><syllabic>end</syllabic><text>lo</text></lyric>
  </note>
</measure>
<measure number="2">
  <direction><direction-type><wedge type="stop" number="1"/></direction-type></direction>
  <direction><direction-type><dynamics><rfz/></dynamics></direction-type></direction>
  <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;
        let sc = extract_gt_sidecar(xml, &GtCoverageOptions::default()).unwrap();
        assert!(!sc.has_percussion_or_tab);
        assert!(sc.excluded_staves.is_empty());
        assert_eq!(sc.dynamics.len(), 3);
        assert_eq!(sc.dynamics[0].mark, "ppp");
        assert_eq!(sc.dynamics[0].bekern_token, None);
        assert_eq!(sc.dynamics[1].mark, "f");
        assert_eq!(sc.dynamics[1].bekern_token.as_deref(), Some("dyn-f"));
        assert_eq!(sc.dynamics[2].mark, "rfz");
        assert_eq!(sc.hairpins.len(), 3);
        assert_eq!(sc.hairpins[0].wedge_type, "crescendo");
        assert_eq!(sc.hairpins[1].wedge_type, "continue");
        assert_eq!(sc.hairpins[1].bekern_token, None);
        assert_eq!(sc.hairpins[2].wedge_type, "stop");
        assert_eq!(sc.lyrics.len(), 3);
        assert_eq!(sc.lyrics[0].text, "Hel");
        assert_eq!(sc.lyrics[0].syllabic.as_deref(), Some("begin"));
        assert_eq!(sc.lyrics[1].verse, "2");
        assert!(sc.lyrics[1].extend);
        assert_eq!(sc.lyrics[2].onset, 2.0);
        assert_eq!(sc.text_directions.len(), 3);
        assert!(sc
            .text_directions
            .iter()
            .any(|t| t.kind == "rehearsal" && t.text == "A"));
        assert!(sc
            .text_directions
            .iter()
            .any(|t| t.kind == "words" && t.text == "dolce"));
        assert!(sc
            .text_directions
            .iter()
            .any(|t| t.kind == "harmony" && t.text == "Cmaj7"));

        // Measure slicing keeps only measure 2 events.
        let m2 = extract_gt_sidecar_measures(xml, 2, 2, &GtCoverageOptions::default()).unwrap();
        assert_eq!(m2.dynamics.len(), 1);
        assert_eq!(m2.dynamics[0].mark, "rfz");
        assert_eq!(m2.lyrics.len(), 0);
    }

    #[test]
    fn sidecar_unescapes_respects_print_object_no_and_uses_parse_harmony() {
        use super::{extract_gt_sidecar, GtCoverageOptions};
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <direction><direction-type><words>Rock &amp; Roll&#160;B&#x266d;</words></direction-type></direction>
      <direction print-object="no"><direction-type><words>HiddenDir</words></direction-type></direction>
      <direction><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>60</per-minute></metronome></direction-type></direction>
      <harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="Bbm7">minor-seventh</kind></harmony>
      <harmony><root><root-step>C</root-step></root><kind>minor-seventh</kind></harmony>
      <harmony print-object="no"><root><root-step>F</root-step></root><kind>major</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let sc = extract_gt_sidecar(xml, &GtCoverageOptions::default()).unwrap();
        assert!(sc
            .text_directions
            .iter()
            .any(|t| t.kind == "words" && t.text == "Rock & Roll B♭"));
        assert!(!sc.text_directions.iter().any(|t| t.text == "HiddenDir"));
        assert!(sc
            .text_directions
            .iter()
            .any(|t| t.kind == "metronome" && t.text == "quarter.=60"));
        let harms: Vec<&str> = sc
            .text_directions
            .iter()
            .filter(|t| t.kind == "harmony")
            .map(|t| t.text.as_str())
            .collect();
        assert_eq!(harms, vec!["Bbm7", "Cm7"]);
    }

    #[test]
    fn sidecar_enforces_gate_d_boundary_for_percussion_and_tab() {
        use super::{extract_gt_sidecar, GtCoverageOptions};
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list>
  <score-part id="P1"><part-name>Drums</part-name>
    <score-instrument id="P1-I36"><instrument-name>Bass Drum 1</instrument-name></score-instrument>
    <score-instrument id="P1-I42"><instrument-name>Closed Hi-Hat</instrument-name></score-instrument>
  </score-part>
  <score-part id="P2"><part-name>Guitar TAB</part-name></score-part>
</part-list>
<part id="P1">
<measure number="1">
  <attributes><divisions>4</divisions><clef><sign>percussion</sign><line>2</line></clef><measure-style><slash type="start"/></measure-style></attributes>
  <note><unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched><duration>4</duration><instrument id="P1-I36"/><voice>1</voice></note>
  <note><chord/><unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched><duration>4</duration><instrument id="P1-I42"/><voice>1</voice><notehead>x</notehead></note>
</measure>
</part>
<part id="P2">
<measure number="1">
  <attributes><divisions>4</divisions><clef><sign>TAB</sign><line>5</line></clef></attributes>
  <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice>
    <notations><technical><string>6</string><fret>0</fret></technical></notations>
  </note>
</measure>
</part>
</score-partwise>"#;
        // Default (Gate A-C): detects and excludes staves, emits empty payload.
        let def = extract_gt_sidecar(xml, &GtCoverageOptions::default()).unwrap();
        assert!(!def.include_percussion_tab);
        assert!(def.has_percussion_or_tab);
        assert_eq!(def.excluded_staves, vec![0, 1]);
        assert!(def.percussion.is_empty());
        assert!(def.tab.is_empty());
        assert!(def.slash_spans.is_empty());

        // Opt-in (Gate D): extracts full percussion, tab, and slash events.
        let opt = extract_gt_sidecar(
            xml,
            &GtCoverageOptions {
                include_percussion_tab: true,
            },
        )
        .unwrap();
        assert!(opt.include_percussion_tab);
        assert_eq!(opt.percussion.len(), 2);
        assert_eq!(opt.percussion[0].display_step, 'F');
        assert_eq!(
            opt.percussion[0].instrument_name.as_deref(),
            Some("Bass Drum 1")
        );
        assert!(opt.percussion[1].chord);
        assert_eq!(opt.percussion[1].notehead.as_deref(), Some("x"));
        assert_eq!(opt.tab.len(), 1);
        assert_eq!((opt.tab[0].string, opt.tab[0].fret), (6, 0));
        assert_eq!(opt.tab[0].pitch.as_deref(), Some("E3"));
        assert_eq!(opt.slash_spans.len(), 1);
        assert_eq!(opt.slash_spans[0].span_type, "start");
    }

    #[test]
    fn sidecar_extracts_real_lyrics_and_dynamics_from_ds0001() {
        use super::{extract_gt_sidecar, GtCoverageOptions};
        let xml = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ds0001.musicxml"
        ))
        .expect("corpus fixture ds0001.musicxml");
        let sc = extract_gt_sidecar(&xml, &GtCoverageOptions::default()).unwrap();
        assert!(!sc.has_percussion_or_tab);
        assert!(!sc.lyrics.is_empty(), "ds0001 is a vocal lied with lyrics");
        assert!(!sc.dynamics.is_empty(), "ds0001 has dynamics");
        assert!(!sc.hairpins.is_empty(), "ds0001 has hairpins");
    }

    #[test]
    fn different_xml_voice_orders_emit_bit_identical_canonical_bekern() {
        use super::super::musicxml_import::{bekern_events, staff_headers};
        // Voice 1 emitted before Voice 2 in XML document order.
        let xml_v1_first = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
  <attributes><divisions>4</divisions><staves>2</staves>
    <clef number="1"><sign>G</sign><line>2</line></clef>
    <clef number="2"><sign>F</sign><line>4</line></clef>
    <key><fifths>0</fifths></key>
    <time><beats>4</beats><beat-type>4</beat-type></time>
  </attributes>
  <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
  <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
  <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>
  <backup><duration>16</duration></backup>
  <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice><staff>1</staff></note>
  <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice><staff>1</staff></note>
  <backup><duration>16</duration></backup>
  <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
</measure>
</part>
</score-partwise>"#;

        // Identical musical content, but voices written in reverse XML order
        // (staff 2 voice 5 first, then staff 1 voice 2, then staff 1 voice 1).
        let xml_reversed = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
  <attributes><divisions>4</divisions><staves>2</staves>
    <clef number="1"><sign>G</sign><line>2</line></clef>
    <clef number="2"><sign>F</sign><line>4</line></clef>
    <key><fifths>0</fifths></key>
    <time><beats>4</beats><beat-type>4</beat-type></time>
  </attributes>
  <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
  <backup><duration>16</duration></backup>
  <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice><staff>1</staff></note>
  <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice><staff>1</staff></note>
  <backup><duration>16</duration></backup>
  <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
  <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
  <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>
</measure>
</part>
</score-partwise>"#;

        let (toks_a, _) = to_bekern(
            &bekern_events(xml_v1_first).unwrap(),
            &staff_headers(xml_v1_first).unwrap(),
        )
        .unwrap();
        let (toks_b, _) = to_bekern(
            &bekern_events(xml_reversed).unwrap(),
            &staff_headers(xml_reversed).unwrap(),
        )
        .unwrap();
        assert_eq!(
            toks_a.join(" "),
            toks_b.join(" "),
            "XML voice declaration order must not change canonical bekern output"
        );
    }

    #[test]
    fn multistaff_multivoice_emits_strictly_monotonic_canonical_voices() {
        // Multi-staff + multi-voice across 2 measures, including a late-entering
        // voice on staff 0 (voice 1 enters at beat 2.0 while staff 0 voice 2 and
        // staff 1 voice 5 start at beat 0.0) and a cross-bar tuplet on staff 0.
        let headers = vec![
            StaffHeader {
                staff: 0,
                clef_sign: 'G',
                clef_line: 2,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
            StaffHeader {
                staff: 1,
                clef_sign: 'F',
                clef_line: 4,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
        ];
        let mut tup_m1 = note(1, 3.0, 'G', 4, 0, 1.5, 1, 0);
        tup_m1.tuplet_ratio = Some((3, 2));
        tup_m1.tuplet_start = Some(1);
        let mut tup_m2 = note(2, 0.0, 'A', 4, 0, 1.5, 1, 0);
        tup_m2.tuplet_ratio = Some((3, 2));
        tup_m2.tuplet_stop = Some(1);

        let events = vec![
            // Measure 1: unsorted order, late entry on (staff 0, voice 1)
            note(1, 0.0, 'C', 3, 0, 2.0, 5, 1),
            note(1, 2.0, 'G', 3, 0, 2.0, 5, 1),
            note(1, 0.0, 'E', 3, 0, 4.0, 6, 1),
            note(1, 0.0, 'E', 4, 0, 2.0, 2, 0),
            note(1, 2.0, 'F', 4, 0, 2.0, 2, 0),
            note(1, 2.0, 'C', 5, 0, 1.0, 1, 0),
            tup_m1,
            // Measure 2
            note(2, 0.0, 'C', 3, 0, 4.0, 5, 1),
            tup_m2,
            note(2, 1.0, 'B', 4, 0, 3.0, 1, 0),
        ];
        let (toks, _) = to_bekern(&events, &headers).unwrap();

        // Check every measure has strictly increasing voice-1, voice-2, ...
        let mut bar_voices: Vec<Vec<u32>> = Vec::new();
        let mut cur: Vec<u32> = Vec::new();
        for t in &toks {
            if let Some(rest) = t.strip_prefix("voice-") {
                cur.push(rest.parse::<u32>().unwrap());
            } else if t == "bar"
                || t.starts_with("bar-") && t != "bar-rest" && t != "bar-repeat-left"
            {
                bar_voices.push(std::mem::take(&mut cur));
            }
        }
        assert_eq!(
            bar_voices,
            vec![vec![1, 2, 3, 4], vec![1, 2]],
            "every bar must emit strictly monotonic 1..=K voice markers; toks={toks:?}"
        );
    }

    #[test]
    fn canonical_bekern_roundtrips_musicxml_preserving_pitches_onsets_durs_ties_voices() {
        use super::super::decode::{decode_bekern, decode_bekern_unmerged};
        use super::super::musicxml_import::{
            bekern_events, score_input_from_musicxml, staff_headers,
        };
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml};

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
  <attributes><divisions>4</divisions><staves>2</staves>
    <clef number="1"><sign>G</sign><line>2</line></clef>
    <clef number="2"><sign>F</sign><line>4</line></clef>
    <key><fifths>0</fifths></key>
    <time><beats>4</beats><beat-type>4</beat-type></time>
  </attributes>
  <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>
  <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff><tie type="start"/><notations><tied type="start"/></notations></note>
  <backup><duration>16</duration></backup>
  <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>
  <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><staff>1</staff></note>
  <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>2</voice><staff>1</staff></note>
  <backup><duration>16</duration></backup>
  <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
</measure>
<measure number="2">
  <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff><tie type="stop"/><notations><tied type="stop"/></notations></note>
  <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><staff>1</staff></note>
  <backup><duration>16</duration></backup>
  <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>5</voice><staff>2</staff></note>
</measure>
</part>
</score-partwise>"#;

        let headers = staff_headers(xml).unwrap();
        let events = bekern_events(xml).unwrap();
        let (toks, graces) = to_bekern(&events, &headers).unwrap();
        assert_eq!(graces, 0);
        let bekern_str = toks.join(" ");

        // 1. Merged decode matches reference MusicXML import on every pitched
        // note's (onset, pitch, duration) — including the cross-bar merged tie.
        let pitched_multiset = |sc: &super::super::ScoreInput| -> Vec<(i64, String, i64)> {
            let mut v: Vec<(i64, String, i64)> = sc
                .parts
                .iter()
                .flat_map(|p| p.notes.iter())
                .filter(|n| !n.rest)
                .map(|n| {
                    (
                        (n.onset * 480.0).round() as i64,
                        n.pitch.clone().unwrap_or_default(),
                        (n.dur * 480.0).round() as i64,
                    )
                })
                .collect();
            v.sort();
            v
        };
        let ref_input = score_input_from_musicxml(xml).unwrap();
        let dec_merged = decode_bekern(&bekern_str).unwrap();
        assert_eq!(
            pitched_multiset(&ref_input),
            pitched_multiset(&dec_merged),
            "merged decode must preserve all pitches, onsets, durations, and merged ties"
        );

        // 2. Unmerged decode -> MusicXML -> re-import preserves tie links,
        // pitches, onsets, durations, and canonical voice lanes.
        let dec_unmerged = decode_bekern_unmerged(&bekern_str).unwrap();
        let (score, mut losses) = parse_score(&dec_unmerged).unwrap();
        let out_xml = to_musicxml(&score, &mut losses);
        let issues = validate_musicxml(&out_xml);
        assert!(
            !has_errors(&issues),
            "round-trip MusicXML errors: {issues:?}"
        );

        let reimported = score_input_from_musicxml(&out_xml).unwrap();
        assert_eq!(
            pitched_multiset(&ref_input),
            pitched_multiset(&reimported),
            "MusicXML -> bekern -> MusicXML round-trip must preserve all pitches, onsets, durations, and ties"
        );
        let pitched_with_voice = |sc: &super::super::ScoreInput| -> Vec<(i64, String, i64, u32)> {
            let mut v: Vec<(i64, String, i64, u32)> = sc
                .parts
                .iter()
                .flat_map(|p| p.notes.iter())
                .filter(|n| !n.rest)
                .map(|n| {
                    (
                        (n.onset * 480.0).round() as i64,
                        n.pitch.clone().unwrap_or_default(),
                        (n.dur * 480.0).round() as i64,
                        n.voice,
                    )
                })
                .collect();
            v.sort();
            v
        };
        assert_eq!(
            pitched_with_voice(&dec_merged),
            pitched_with_voice(&reimported),
            "decoded bekern -> MusicXML -> re-import must preserve pitches, onsets, durations, ties, and voices"
        );
        // Verify tie link survived in unmerged decode and re-serialized XML.
        assert!(out_xml.contains(r#"<tie type="start"/>"#));
        assert!(out_xml.contains(r#"<tie type="stop"/>"#));
        // Multi-staff piano input (G-2 + F-4) decodes into 2 parts with exact clefs
        // and 3 distinct (part, voice) streams in measure 1.
        assert_eq!(dec_unmerged.parts.len(), 2);
        assert_eq!(
            (
                dec_unmerged.parts[0].clef_sign,
                dec_unmerged.parts[0].clef_line
            ),
            (Some('G'), Some(2))
        );
        assert_eq!(
            (
                dec_unmerged.parts[1].clef_sign,
                dec_unmerged.parts[1].clef_line
            ),
            (Some('F'), Some(4))
        );
        let part_voices_m1: std::collections::BTreeSet<(usize, u32)> = dec_unmerged
            .parts
            .iter()
            .enumerate()
            .flat_map(|(pi, p)| {
                p.notes
                    .iter()
                    .filter(|n| !n.rest && n.onset < 4.0)
                    .map(move |n| (pi, n.voice))
            })
            .collect();
        assert_eq!(part_voices_m1.len(), 3);
    }

    #[test]
    fn octave_clef_8vb_and_8va_round_trip() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Tenor</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef>
      </attributes>
      <note><pitch><step>F</step><octave>3</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <attributes>
        <clef><sign>G</sign><line>2</line><clef-octave-change>1</clef-octave-change></clef>
      </attributes>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers = super::super::musicxml_import::staff_headers(xml).unwrap();
        assert_eq!(headers[0].clef_octave_change, Some(-1));
        let events = super::super::musicxml_import::bekern_events(xml).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(
            toks,
            vec![
                "clef-G-2-8vb",
                "key+0",
                "time-4-4",
                "voice-1",
                "whole",
                "F",
                "3",
                "bar",
                "clef-G-2-8va",
                "voice-1",
                "whole",
                "C",
                "6",
                "bar",
            ]
        );
        // Decode back to MusicXML and verify both <clef-octave-change> tags and sounding pitches.
        let dec = super::super::decode::decode_bekern_unmerged(&toks.join(" ")).unwrap();
        let (score, mut losses) = super::super::parse_score(&dec).unwrap();
        let out_xml = super::super::to_musicxml(&score, &mut losses);
        assert!(
            out_xml.contains("<clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef>"),
            "missing 8vb clef in:\n{out_xml}"
        );
        assert!(
            out_xml.contains("<clef><sign>G</sign><line>2</line><clef-octave-change>1</clef-octave-change></clef>"),
            "missing 8va clef in:\n{out_xml}"
        );
        // Re-import and verify exact sounding pitch match (F3 and C6, no octave shift).
        let reimp = super::super::musicxml_import::score_input_from_musicxml(&out_xml).unwrap();
        let pitches: Vec<&str> = reimp.parts[0]
            .notes
            .iter()
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(pitches, vec!["F3", "C6"]);
    }

    #[test]
    fn octave_clef_8vb_and_8va_emit_for_bass_and_c_clefs() {
        assert_eq!(super::clef_token('F', 4, Some(-1)), "clef-F-4-8vb");
        assert_eq!(super::clef_token('F', 4, Some(1)), "clef-F-4-8va");
        assert_eq!(super::clef_token('G', 2, Some(-1)), "clef-G-2-8vb");
        assert_eq!(super::clef_token('G', 2, Some(1)), "clef-G-2-8va");
        assert_eq!(super::clef_token('C', 3, Some(-1)), "clef-C-3-8vb");
        assert_eq!(super::clef_token('F', 4, None), "clef-F-4");

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Contrabass</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line><clef-octave-change>-1</clef-octave-change></clef>
      </attributes>
      <note><pitch><step>E</step><octave>1</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <attributes>
        <clef><sign>F</sign><line>4</line><clef-octave-change>1</clef-octave-change></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers = super::super::musicxml_import::staff_headers(xml).unwrap();
        let events = super::super::musicxml_import::bekern_events(xml).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert_eq!(toks[0], "clef-F-4-8vb");
        assert!(toks.contains(&"clef-F-4-8va".to_string()));

        let dec = super::super::decode::decode_bekern_unmerged(&toks.join(" ")).unwrap();
        let (score, mut losses) = super::super::parse_score(&dec).unwrap();
        let out_xml = super::super::to_musicxml(&score, &mut losses);
        assert!(out_xml.contains(
            "<clef><sign>F</sign><line>4</line><clef-octave-change>-1</clef-octave-change></clef>"
        ));
        assert!(out_xml.contains(
            "<clef><sign>F</sign><line>4</line><clef-octave-change>1</clef-octave-change></clef>"
        ));
        let mscx = super::super::to_mscx(&score, &mut losses);
        assert!(mscx.contains("<concertClefType>F8vb</concertClefType>"));
        assert!(mscx.contains("<concertClefType>F8va</concertClefType>"));
    }

    #[test]
    fn duration_table_covers_triple_dots_and_dotted_breve() {
        assert_eq!(duration_token(15.0), Some(("breve", 3)));
        assert_eq!(duration_token(14.0), Some(("breve", 2)));
        assert_eq!(duration_token(12.0), Some(("breve", 1)));
        assert_eq!(duration_token(7.5), Some(("whole", 3)));
        assert_eq!(duration_token(3.75), Some(("half", 3)));
        assert_eq!(duration_token(1.875), Some(("quarter", 3)));
        assert_eq!(duration_token(0.9375), Some(("eighth", 3)));
        assert_eq!(duration_token(0.46875), Some(("16th", 3)));
        // Round-trip through decode_bekern_unmerged + quantize_duration
        let stream = "clef-G-2 key+0 time-4-4 quarter C 4 dot dot dot 32nd D 4 half E 4 bar";
        let dec = super::super::decode::decode_bekern_unmerged(stream).unwrap();
        let (score, mut losses) = super::super::parse_score(&dec).unwrap();
        let xml = super::super::to_musicxml(&score, &mut losses);
        assert_eq!(xml.matches("<dot/>").count(), 3);
        let (t, dots, ticks) = super::super::quantize_duration(5760, 480);
        assert_eq!((t, dots, ticks), ("breve", 1, 5760));
    }

    #[test]
    fn stitch_pages_bekern_carries_over_omitted_time_and_midpage_changes() {
        let page1 = "<bos> clef-G-2 key+1 time-3-4 quarter G 4 half A 4 bar time-6-8 quarter B 4 dot quarter C 5 dot bar <eos>";
        // Standard engraving on Page 2: repeats clef + key, omits time-*
        let page2 = "<bos> clef-G-2 key+1 quarter D 5 dot quarter E 5 dot bar <eos>";
        // Page 3 has an explicit meter change to 2/4: must NOT inject 6/8
        let page3 = "<bos> clef-G-2 key+1 time-2-4 quarter F 5 quarter G 5 bar-light-heavy <eos>";
        let stitched = super::stitch_pages_bekern(&[page1, page2, page3]);
        assert_eq!(
            stitched,
            concat!(
                "clef-G-2 key+1 time-3-4 quarter G 4 half A 4 bar time-6-8 quarter B 4 dot quarter C 5 dot bar ",
                "<page> ",
                "clef-G-2 key+1 time-6-8 quarter D 5 dot quarter E 5 dot bar ",
                "<page> ",
                "clef-G-2 key+1 time-2-4 quarter F 5 quarter G 5 bar-light-heavy"
            )
        );
        // Empty pages are ignored cleanly; missing clef/key/time all carry forward.
        let bare_p2 = "quarter A 4 quarter B 4 bar";
        let stitched2 = super::stitch_pages_bekern(&["   ", page1, "", bare_p2]);
        assert!(stitched2.ends_with("<page> clef-G-2 key+1 time-6-8 quarter A 4 quarter B 4 bar"));
    }

    #[test]
    fn slice_first_measure_starting_after_forward_dedups_beat0_headers() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <attributes>
        <key><fifths>1</fifths></key>
        <time><beats>3</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <forward><duration>4</duration></forward>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers_m2 = super::super::musicxml_import::staff_headers_at_measure(xml, 2).unwrap();
        let events_m2: Vec<_> = super::super::musicxml_import::bekern_events(xml)
            .unwrap()
            .into_iter()
            .filter(|e| e.measure == 2)
            .collect();
        let (toks, _) = to_bekern(&events_m2, &headers_m2).unwrap();
        assert_eq!(toks.iter().filter(|t| t.starts_with("clef-")).count(), 1);
        assert_eq!(toks.iter().filter(|t| t.starts_with("key")).count(), 1);
        assert_eq!(toks.iter().filter(|t| t.starts_with("time-")).count(), 1);
    }

    #[test]
    fn skipped_staff_scoped_maps_do_not_leak_across_staves() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute</part-name></score-part>
    <score-part id="P2"><part-name>Clarinet</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers = super::super::musicxml_import::staff_headers(xml).unwrap();
        let mut events = super::super::musicxml_import::bekern_events(xml).unwrap();
        let mut grace_rest = events[1].clone();
        grace_rest.grace = true;
        grace_rest.pitch = None;
        grace_rest.measure_rest = false;
        grace_rest.full = Some(Box::new(super::super::musicxml_import::FullBekernNoteExt {
            inst_change: Some("Clarinet in Bb".into()),
            transpose_change: Some((-1, -2)),
            ..Default::default()
        }));
        events.insert(1, grace_rest);
        let (toks, _) = super::to_bekern_full(&events, &headers).unwrap();
        let joined = toks.join(" ");
        let staff_pos = joined.find("<staff>").expect("expected <staff>");
        let inst_pos = joined
            .find("<inst-change>")
            .expect("expected <inst-change>");
        let tr_pos = joined
            .find("<transpose> -1 -2")
            .expect("expected <transpose> -1 -2");
        assert!(
            inst_pos > staff_pos,
            "inst-change leaked to staff 1: {joined}"
        );
        assert!(tr_pos > staff_pos, "transpose leaked to staff 1: {joined}");
    }

    #[test]
    fn stitch_pages_ignores_bar_rest_repeat_left_and_text_span_headers() {
        // Page 1 has bar-rest on staff 1 followed by clef-G-2, plus Layer-3 text spans
        // containing `key+5`, `clef-F-4`, `time-3-4`, and `keyboard`.
        let p1 = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 voice-1 whole C 5 <staff> bar-rest clef-G-2 <dir> key+5 clef-F-4 time-3-4 </text_span> <sys_lyr> @0 keyboard </text_span> bar";
        // Page 2 omits key and time; it must inherit key+0 (not key+5 / keyboard) and time-4-4 (not time-3-4),
        // and staff 1 must carry clef-G-2 (not clef-F-4).
        let p2 = "clef-G-2 clef-G-2 voice-1 whole D 5 <staff> voice-1 whole E 4 bar-light-heavy";
        let stitched = super::stitch_pages_bekern(&[p1, p2]);
        let parts: Vec<&str> = stitched.split("<page>").collect();
        assert_eq!(parts.len(), 2, "stitched: {stitched}");
        let p2_out = parts[1].trim();
        assert!(
            p2_out.contains("time-4-4") && !p2_out.contains("time-3-4"),
            "page 2 inherited corrupted time: {p2_out}"
        );
        assert!(
            !p2_out.contains("key+5") && !p2_out.contains("keyboard"),
            "page 2 inherited corrupted key: {p2_out}"
        );
        assert_eq!(
            p2_out.matches("key+0").count(),
            2,
            "page 2 should inherit key+0 on both staves: {p2_out}"
        );
    }

    #[test]
    fn stitch_pages_text_span_with_word_bar_does_not_break_out() {
        let p1 =
            "clef-G-2 key+0 time-4-4 voice-1 whole C 5 <dir> @0 next bar key+5 </text_span> bar";
        let p2 = "clef-G-2 voice-1 whole D 5 bar-light-heavy";
        let stitched = super::stitch_pages_bekern(&[p1, p2]);
        let parts: Vec<&str> = stitched.split("<page>").collect();
        assert_eq!(parts.len(), 2, "stitched: {stitched}");
        let p2_out = parts[1].trim();
        assert!(
            p2_out.contains("key+0") && !p2_out.contains("key+5"),
            "word `bar` inside text span prematurely broke out and leaked key+5: {p2_out}"
        );
    }

    #[test]
    fn ranged_volta_expands_cleanly_in_v4_without_oov() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <barline location="left"><ending number="2-4" type="start"/></barline>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="2-4" type="stop"/><repeat direction="backward"/></barline>
    </measure>
  </part>
</score-partwise>"#;
        let evs = super::super::musicxml_import::bekern_events(xml).unwrap();
        let hds = super::super::musicxml_import::staff_headers(xml).unwrap();
        let (toks, _) = super::to_bekern_v4(&evs, &hds).unwrap();
        let joined = toks.join(" ");
        assert!(
            joined.contains("volta-open 2 volta-comma 3 volta-comma 4 volta-close"),
            "ranged volta 2-4 should expand cleanly: {joined}"
        );
        assert!(!toks.iter().any(|t| t == "2-4"), "OOV 2-4 leaked: {joined}");
        let dec = super::super::decode::decode_bekern(&joined).expect("decode expanded volta");
        assert_eq!(dec.measure_attrs[0].volta.as_deref(), Some("2,3,4"));
    }

    #[test]
    fn v4_suppresses_phantom_fine_for_dc_and_ds_al_fine() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <direction placement="above"><direction-type><words>D.C. al Fine</words></direction-type><sound dacapo="yes" fine="yes"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <direction placement="above"><direction-type><words>D.S. al Fine</words></direction-type><sound dalsegno="yes" fine="yes"/></direction>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let evs = super::super::musicxml_import::bekern_events(xml).unwrap();
        let hds = super::super::musicxml_import::staff_headers(xml).unwrap();
        let (toks, _) = super::to_bekern_v4(&evs, &hds).unwrap();
        let joined = toks.join(" ");
        assert!(
            toks.iter().any(|t| t == "nav-dc-al-fine"),
            "missing nav-dc-al-fine: {joined}"
        );
        assert!(
            toks.iter().any(|t| t == "nav-ds-al-fine"),
            "missing nav-ds-al-fine: {joined}"
        );
        assert!(
            !toks.iter().any(|t| t == "Fine"),
            "phantom Fine emitted: {joined}"
        );
        assert!(
            !toks.iter().any(|t| t == "D.C."),
            "phantom D.C. emitted: {joined}"
        );
        assert!(
            !toks.iter().any(|t| t == "D.S."),
            "phantom D.S. emitted: {joined}"
        );
    }

    #[test]
    fn stitch_pages_bekern_cutaway_guard_preserves_active_clefs() {
        let p1 = "<schema:full> clef-G-2 key+1 time-4-4 clef-F-4 key+1 voice-1 whole C 5 <staff> voice-1 whole C 3 bar";
        // Cutaway 1-staff page starting with bass clef only (omits key & time)
        let p2 = "<schema:full> clef-F-4 voice-1 whole G 2 bar";
        // Full 2-staff page 3 omitting all headers must still inherit clef-G-2 & clef-F-4 and key+1!
        let p3 = "<schema:full> voice-1 whole D 5 <staff> voice-1 whole D 3 bar-light-heavy";
        let stitched = super::stitch_pages_bekern(&[p1, p2, p3]);
        let pages: Vec<&str> = stitched.split("<page>").collect();
        assert_eq!(pages.len(), 3, "stitched: {stitched}");
        let p2_out = pages[1].trim();
        let p3_out = pages[2].trim();
        assert!(
            p2_out.contains("time-4-4") && !p2_out.contains("key+1"),
            "cutaway page 2 should inherit global time-4-4 without staff-0 key+1: {p2_out}"
        );
        assert!(
            p3_out.contains("clef-G-2 key+1 time-4-4 clef-F-4 key+1"),
            "page 3 lost active_clefs[0] after cutaway page 2: {p3_out}"
        );
    }

    #[test]
    fn v4_256th_longa_maxima_and_32_4_meter_roundtrip() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>64</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>32</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2048</duration><voice>1</voice><type>maxima</type></note>
    </measure>
    <measure number="2">
      <attributes><time><beats>16</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>1024</duration><voice>1</voice><type>long</type></note>
    </measure>
    <measure number="3">
      <attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>256th</type></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>256th</type></note>
      <note><rest/><duration>2</duration><voice>1</voice><type>128th</type></note>
      <note><rest/><duration>4</duration><voice>1</voice><type>64th</type></note>
      <note><rest/><duration>8</duration><voice>1</voice><type>32nd</type></note>
      <note><rest/><duration>16</duration><voice>1</voice><type>16th</type></note>
      <note><rest/><duration>32</duration><voice>1</voice><type>eighth</type></note>
      <note><rest/><duration>64</duration><voice>1</voice><type>quarter</type></note>
      <note><rest/><duration>128</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let evs = super::super::musicxml_import::bekern_events(xml).unwrap();
        let hds = super::super::musicxml_import::staff_headers(xml).unwrap();
        let (toks, _) = super::to_bekern_v4(&evs, &hds).unwrap();
        let joined = toks.join(" ");
        assert!(
            joined.contains("time-open 3 2 time-slash 4 time-close"),
            "missing decomposed 32/4 meter: {joined}"
        );
        assert!(
            toks.iter().any(|t| t == "maxima"),
            "missing maxima: {joined}"
        );
        assert!(toks.iter().any(|t| t == "longa"), "missing longa: {joined}");
        assert_eq!(
            toks.iter().filter(|t| t.as_str() == "256th").count(),
            2,
            "missing 256th pair: {joined}"
        );

        let dec = super::super::decode::decode_bekern(&joined).expect("decode v4 durations");
        let ts = dec.time.expect("decoded time sig");
        assert_eq!(ts.beats, 32);
        assert_eq!(ts.beat_type, 4);
        let pitched: Vec<_> = dec.parts[0].notes.iter().filter(|n| !n.rest).collect();
        assert_eq!(pitched.len(), 4);
        assert!((pitched[0].dur - 32.0).abs() < 1e-6);
        assert!((pitched[1].dur - 16.0).abs() < 1e-6);
        assert!((pitched[2].dur - 0.015625).abs() < 1e-6);
        assert!((pitched[3].dur - 0.015625).abs() < 1e-6);
    }

    #[test]
    fn nested_tuplet_cumulative_time_mod_and_dual_stop_roundtrip() {
        // Outer 3:2 eighths (2x) + inner 5:4 32nds (5x, cumulative XML time-mod 15:8)
        // ending with dual <tuplet type="stop" number="2"/><tuplet type="stop" number="1"/>,
        // followed by a straight dotted half note filling beats 1..4 with zero phantom rests.
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>6720</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2240</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start" number="1" bracket="yes"/></notations></note>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2240</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>448</duration><voice>1</voice><type>32nd</type><time-modification><actual-notes>15</actual-notes><normal-notes>8</normal-notes></time-modification><notations><tuplet type="start" number="2" bracket="yes"/></notations></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>448</duration><voice>1</voice><type>32nd</type><time-modification><actual-notes>15</actual-notes><normal-notes>8</normal-notes></time-modification></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>448</duration><voice>1</voice><type>32nd</type><time-modification><actual-notes>15</actual-notes><normal-notes>8</normal-notes></time-modification></note>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>448</duration><voice>1</voice><type>32nd</type><time-modification><actual-notes>15</actual-notes><normal-notes>8</normal-notes></time-modification></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>448</duration><voice>1</voice><type>32nd</type><time-modification><actual-notes>15</actual-notes><normal-notes>8</normal-notes></time-modification><notations><tuplet type="stop" number="2"/><tuplet type="stop" number="1"/></notations></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>20160</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
  </part>
</score-partwise>"#;
        let evs = super::super::musicxml_import::bekern_events(xml).unwrap();
        let hds = super::super::musicxml_import::staff_headers(xml).unwrap();
        let (toks, _) = super::to_bekern_v4(&evs, &hds).unwrap();
        let joined = toks.join(" ");
        assert!(
            joined.contains("tup-open-3:2"),
            "missing outer 3:2: {joined}"
        );
        assert!(
            joined.contains("tup-open-5:4"),
            "missing relative inner 5:4: {joined}"
        );
        assert!(
            !joined.contains("tup-open-15:8"),
            "should decompose nested 15:8 under 3:2 to 5:4: {joined}"
        );
        assert_eq!(
            toks.iter().filter(|t| t.as_str() == "tup-close").count(),
            2,
            "expected 2 tup-close tokens: {joined}"
        );
        assert!(
            !toks.iter().any(|t| t == "rest" || t == "rest-hidden"),
            "unexpected phantom gap rest in nested tuplet bar: {joined}"
        );

        let dec = super::super::decode::decode_bekern(&joined).expect("decode nested tuplet");
        let notes: Vec<_> = dec.parts[0].notes.iter().filter(|n| !n.rest).collect();
        assert_eq!(notes.len(), 8);
        assert!((notes[0].dur - 1.0 / 3.0).abs() < 1e-6);
        assert!((notes[2].dur - 1.0 / 15.0).abs() < 1e-6);
        assert!((notes[7].onset - 1.0).abs() < 1e-6);
        assert!((notes[7].dur - 3.0).abs() < 1e-6);

        // Also verify v1/v3 compile cleanly on the same nested-tuplet score.
        let (v1_toks, _) = super::to_bekern(&evs, &hds).unwrap();
        assert!(v1_toks.iter().any(|t| t == "tuplet-start-3-2"));
        assert!(v1_toks.iter().any(|t| t == "tuplet-start-5-4"));
        assert_eq!(
            v1_toks
                .iter()
                .filter(|t| t.as_str() == "tuplet-stop")
                .count(),
            2
        );
    }

    #[test]
    fn v4_bar_rest_hidden_and_other_dynamics_sp_spp_sff_roundtrip() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below"><direction-type><dynamics><other-dynamics>sp</other-dynamics></dynamics></direction-type></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <direction placement="below"><direction-type><dynamics><other-dynamics>spp</other-dynamics></dynamics></direction-type></direction>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <direction placement="below"><direction-type><dynamics><other-dynamics>sff</other-dynamics></dynamics></direction-type></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <note print-object="no"><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#;
        let evs = super::super::musicxml_import::bekern_events(xml).unwrap();
        let hds = super::super::musicxml_import::staff_headers(xml).unwrap();
        let (toks_v4, _) = super::to_bekern_v4(&evs, &hds).unwrap();
        let joined = toks_v4.join(" ");
        assert!(
            toks_v4.iter().any(|t| t == "dyn-sp"),
            "missing dyn-sp: {joined}"
        );
        assert!(
            toks_v4.iter().any(|t| t == "dyn-spp"),
            "missing dyn-spp: {joined}"
        );
        assert!(
            toks_v4.iter().any(|t| t == "dyn-sff"),
            "missing dyn-sff: {joined}"
        );
        assert!(
            toks_v4.iter().any(|t| t == "bar-rest-hidden"),
            "missing bar-rest-hidden in v4: {joined}"
        );
        assert!(
            !toks_v4.iter().any(|t| t == "bar-rest"),
            "hidden bar rest leaked plain bar-rest in v4: {joined}"
        );

        // In v3 (`to_bekern_full`), hidden bar rest collapses to `bar-rest`.
        let (toks_v3, _) = super::to_bekern_full(&evs, &hds).unwrap();
        assert!(toks_v3.iter().any(|t| t == "bar-rest"));
        assert!(!toks_v3.iter().any(|t| t == "bar-rest-hidden"));

        // Full roundtrip: v4 bekern -> decode -> MusicXML -> re-import -> v4 bekern.
        let dec = super::super::decode::decode_bekern(&joined)
            .expect("decode v4 sp/spp/sff/bar-rest-hidden");
        let (sc, mut losses) = super::super::parse_score(&dec).expect("parse score");
        let out_xml = super::super::to_musicxml(&sc, &mut losses);
        assert!(
            out_xml.contains("<other-dynamics>sp</other-dynamics>"),
            "XML:\n{out_xml}"
        );
        assert!(
            out_xml.contains("<other-dynamics>spp</other-dynamics>"),
            "XML:\n{out_xml}"
        );
        assert!(
            out_xml.contains("<other-dynamics>sff</other-dynamics>"),
            "XML:\n{out_xml}"
        );
        assert!(
            out_xml.contains(
                "<note print-object=\"no\" print-spacing=\"yes\">\n        <rest measure=\"yes\"/>"
            ),
            "roundtrip XML lost hidden bar-rest:\n{out_xml}"
        );
        let evs2 = super::super::musicxml_import::bekern_events(&out_xml).unwrap();
        let hds2 = super::super::musicxml_import::staff_headers(&out_xml).unwrap();
        let (toks_v4_rt, _) = super::to_bekern_v4(&evs2, &hds2).unwrap();
        assert!(toks_v4_rt.iter().any(|t| t == "bar-rest-hidden"));
        assert!(toks_v4_rt.iter().any(|t| t == "dyn-sp"));
        assert!(toks_v4_rt.iter().any(|t| t == "dyn-spp"));
        assert!(toks_v4_rt.iter().any(|t| t == "dyn-sff"));
    }

    #[test]
    fn stitch_pages_bekern_13_to_14_to_13_preserves_drums_and_clears_stale_transposes() {
        // Pages 1 (13st): slot 8 is Trumpet (Bb <transpose> -1 -2), slot 11 is Bass (clef-F-4 key-2), slot 12 is Drums (clef-p-2).
        let p1_hdr = (0..13)
            .map(|i| match i {
                8 => "<part> <part_name> Trumpet </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 <transpose> -1 -2".to_string(),
                11 => "<part> <part_name> Bass </text_span> <staff-def> lines-5 clef-F-4 key-2".to_string(),
                12 => "<part> <part_name> Drums </text_span> <staff-def> lines-5 clef-p-2".to_string(),
                _ => format!("<part> <part_name> Inst{i} </text_span> <staff-def> lines-5 clef-G-2 key-2"),
            })
            .collect::<Vec<_>>()
            .join(" ");
        let p1_body = format!(
            "voice-1 whole C 5{} bar",
            " <staff> voice-1 whole C 5".repeat(12)
        );
        let p1 = format!("<schema:full> {p1_hdr} {p1_body}");

        // Page 2 (14st expanding): Concert Flute enters at slot 8 (no <transpose>), Trumpet moves to slot 9,
        // Bass moves to slot 12 (omits key), Drums moves to slot 13 (clef-p-2).
        let p2_hdr = (0..14)
            .map(|i| match i {
                8 => "<part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key-2".to_string(),
                9 => "<part> <part_name> Trumpet </text_span> <staff-def> lines-5 clef-G-2 key+0 <transpose> -1 -2".to_string(),
                12 => "<part> <part_name> Bass </text_span> <staff-def> lines-5 clef-F-4".to_string(),
                13 => "<part> <part_name> Drums </text_span> <staff-def> lines-5 clef-p-2".to_string(),
                _ => format!("<part> <part_name> Inst{i} </text_span> <staff-def> lines-5 clef-G-2 key-2"),
            })
            .collect::<Vec<_>>()
            .join(" ");
        let p2_body = format!(
            "voice-1 whole D 5{} bar",
            " <staff> voice-1 whole D 5".repeat(13)
        );
        let p2 = format!("<schema:full> {p2_hdr} {p2_body}");

        // Page 3 (13st shrinking back): Drums at slot 12 (clef-p-2); must NOT overwrite active_clefs[13].
        let p3_hdr = (0..13)
            .map(|i| match i {
                8 => "<part> <part_name> Trumpet </text_span> <staff-def> lines-5 clef-G-2 key+0 <transpose> -1 -2".to_string(),
                11 => "<part> <part_name> Bass </text_span> <staff-def> lines-5 clef-F-4 key-2".to_string(),
                12 => "<part> <part_name> Drums </text_span> <staff-def> lines-5 clef-p-2".to_string(),
                _ => format!("<part> <part_name> Inst{i} </text_span> <staff-def> lines-5 clef-G-2 key-2"),
            })
            .collect::<Vec<_>>()
            .join(" ");
        let p3 = format!("<schema:full> {p3_hdr} {p1_body}");

        // Page 4 (14st omitting opening headers): must inherit Page 2's 14 clefs with clef-p-2 at slot 13,
        // and slot 8 (Flute) must NOT inherit Page 1's stale <transpose> -1 -2!
        let p4 = format!("<schema:full> {p2_body}");

        let stitched = super::stitch_pages_bekern(&[&p1, &p2, &p3, &p4]);
        let pages: Vec<&str> = stitched.split("<page>").collect();
        assert_eq!(pages.len(), 4);
        let p2_out = pages[1].trim();
        let p4_out = pages[3].trim();
        assert!(
            !p2_out.contains(
                "Flute </text_span> <staff-def> lines-5 clef-G-2 key-2 time-4-4 <transpose>"
            ),
            "expanding 13->14 Page 2 must not inject Page 1 slot-8 transpose onto Flute: {p2_out}"
        );
        assert!(
            p4_out.ends_with(&format!("clef-F-4 clef-p-2 {p2_body}")),
            "Page 4 must preserve 14-staff active_clefs with clef-p-2 at bottom after 13-staff Page 3: {p4_out}"
        );
        assert_eq!(
            p4_out.matches("<transpose>").count(),
            1,
            "Page 4 must have only Trumpet's <transpose>, never stale slot-8 transpose on Flute: {p4_out}"
        );
    }

    #[test]
    fn v5_collapsed_multirest_emits_tempo_before_multirest_and_preserves_legacy_order() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><multiple-rest>4</multiple-rest></measure-style>
      </attributes>
      <direction placement="above">
        <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>90</per-minute></metronome></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><words>tacet</words></direction-type>
      </direction>
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
    <measure number="2"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="4"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="5">
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers = super::super::musicxml_import::staff_headers(xml).unwrap();
        let events = super::super::musicxml_import::bekern_events(xml).unwrap();
        let (toks_v5, _) = super::to_bekern_v5(&events, &headers).expect("to_bekern_v5");
        let s_v5 = toks_v5.join(" ");
        let tempo_open_idx = toks_v5
            .iter()
            .position(|t| t == "<tempo-open>")
            .expect("missing <tempo-open> in v5");
        let tempo_close_idx = toks_v5
            .iter()
            .position(|t| t == "<tempo-close>")
            .expect("missing <tempo-close> in v5");
        let mr_idx = toks_v5
            .iter()
            .position(|t| t == "<multirest>")
            .expect("missing <multirest> in v5");
        assert!(
            tempo_open_idx < tempo_close_idx && tempo_close_idx + 1 == mr_idx,
            "expected <tempo-open>...<tempo-close> immediately before <multirest>, got: {s_v5}"
        );
        assert!(
            s_v5.contains("<tempo-open> tempo-unit-quarter bpm-9 bpm-0 <tempo-close> <multirest> multirest-4 bar"),
            "unexpected v5 multirest+tempo order: {s_v5}"
        );
        assert!(
            s_v5.contains("<dir> @0 tacet </text_span>"),
            "non-tempo span must keep same sys_note_idx: {s_v5}"
        );

        let (toks_v4, _) = super::to_bekern_v4(&events, &headers).expect("to_bekern_v4");
        let s_v4 = toks_v4.join(" ");
        assert!(
            s_v4.contains("<multirest> multirest-4 bar"),
            "legacy v4 order must stay unchanged: {s_v4}"
        );
        assert!(!s_v4.contains("<tempo-open>"));
        assert!(s_v4.contains("<tempo> @0"));
    }

    #[test]
    fn v5_collapsed_multirest_aggregates_tempo_and_spans_from_later_staves() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>P1</part-name></score-part>
    <score-part id="P2"><part-name>P2</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><multiple-rest>4</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
    <measure number="2"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="4"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="5">
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>120</per-minute></metronome></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><words>col legno</words></direction-type>
      </direction>
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
    <measure number="2"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="4"><note><rest measure="yes"/><duration>16</duration><voice>1</voice></note></measure>
    <measure number="5">
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers = super::super::musicxml_import::staff_headers(xml).unwrap();
        let events = super::super::musicxml_import::bekern_events(xml).unwrap();
        let (toks_v5, _) = super::to_bekern_v5(&events, &headers).expect("to_bekern_v5");
        let s_v5 = toks_v5.join(" ");
        assert!(
            s_v5.contains("<tempo-open> tempo-unit-quarter bpm-1 bpm-2 bpm-0 <tempo-close> <multirest> multirest-4 bar"),
            "expected staff-2 <tempo> emitted before <multirest>, got: {s_v5}"
        );
        assert!(
            s_v5.contains("<dir> @0 col legno </text_span>"),
            "expected staff-2 non-tempo span preserved on multirest bar, got: {s_v5}"
        );
    }

    #[test]
    fn collapsed_mr_head_guards_attrs_and_propagates_tail_endings() {
        use super::super::musicxml_import::FullBekernNoteExt;

        let make_rest = |m: u32, staff: u32| -> BekernNote {
            let mut n = note(m, 0.0, 'C', 4, 0, 4.0, 1, staff);
            n.pitch = None;
            n.measure_rest = true;
            n
        };
        let headers = vec![
            StaffHeader {
                staff: 1,
                clef_sign: 'G',
                clef_line: 2,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
            StaffHeader {
                staff: 2,
                clef_sign: 'F',
                clef_line: 4,
                clef_octave_change: None,
                key_fifths: 0,
                beats: 4,
                beat_type: 4,
                full: None,
            },
        ];

        // 1. Head measure with unemitted attribute (dynamic / clef_change) must NOT collapse tail bars.
        let mut h0 = make_rest(1, 1);
        h0.dynamic = Some("dyn-p".to_string());
        h0.full = Some(Box::new(FullBekernNoteExt {
            multirest: Some(2),
            ..Default::default()
        }));
        let t0 = make_rest(2, 1);
        let (toks_attr, _) = super::to_bekern_v4(&[h0.clone(), t0.clone()], &headers[..1]).unwrap();
        let s_attr = toks_attr.join(" ");
        assert!(
            s_attr.contains("dyn-p") && s_attr.matches("bar-rest").count() == 2,
            "head with dynamic must preserve dynamic and not collapse tail, got: {s_attr}"
        );
        h0.dynamic = None;
        h0.clef_change = Some(('F', 4, None));
        let (toks_clef, _) = super::to_bekern_v4(&[h0, t0], &headers[..1]).unwrap();
        let s_clef = toks_clef.join(" ");
        assert!(
            s_clef.contains("clef-F-4") && s_clef.matches("bar-rest").count() == 2,
            "head with clef_change must preserve clef_change and not collapse tail, got: {s_clef}"
        );

        // 2. Tail v4_barline_right and volta_stop propagate to the collapsed multirest close.
        let mut head_v4 = make_rest(1, 1);
        head_v4.volta = Some("1".to_string());
        head_v4.full = Some(Box::new(FullBekernNoteExt {
            multirest: Some(2),
            ..Default::default()
        }));
        let mut tail_v4 = make_rest(2, 1);
        tail_v4.full = Some(Box::new(FullBekernNoteExt {
            v4_barline_right: Some("bar-double".to_string()),
            volta_stop: Some("1-stop".to_string()),
            ..Default::default()
        }));
        let (toks_v4, _) = super::to_bekern_v4(&[head_v4, tail_v4], &headers[..1]).unwrap();
        let s_v4 = toks_v4.join(" ");
        assert!(
            s_v4.contains("<multirest> multirest-2 volta-1-stop bar-double"),
            "expected v4_barline_right and volta_stop propagated from tail, got: {s_v4}"
        );

        // 3. Tail barline_right takes precedence over head measure event 1+ barline_right.
        let mut head_s0 = make_rest(1, 1);
        head_s0.full = Some(Box::new(FullBekernNoteExt {
            multirest: Some(2),
            ..Default::default()
        }));
        let mut head_s1 = make_rest(1, 2);
        head_s1.barline_right = Some("bar".to_string());
        let mut tail_s0 = make_rest(2, 1);
        tail_s0.barline_right = Some("bar-repeat-right".to_string());
        let tail_s1 = make_rest(2, 2);
        let (toks_prec, _) =
            super::to_bekern_v4(&[head_s0, head_s1, tail_s0, tail_s1], &headers).unwrap();
        let s_prec = toks_prec.join(" ");
        assert!(
            s_prec.contains("<multirest> multirest-2 bar-repeat-right"),
            "expected tail barline_right precedence over head event 1, got: {s_prec}"
        );

        // 4. Head rest with fermata, articulation, or slur_start/slur_stop must NOT collapse.
        let mut h_ferm = make_rest(1, 1);
        h_ferm.articulations.push("fermata".to_string());
        h_ferm.full = Some(Box::new(FullBekernNoteExt {
            multirest: Some(2),
            ..Default::default()
        }));
        let t_plain = make_rest(2, 1);
        let (toks_ferm, _) = super::to_bekern_v4(&[h_ferm, t_plain.clone()], &headers[..1]).unwrap();
        assert_eq!(
            toks_ferm.iter().filter(|t| t.as_str() == "bar-rest").count(),
            2,
            "head rest with fermata must not collapse: {}",
            toks_ferm.join(" ")
        );
        let mut h_slur = make_rest(1, 1);
        h_slur.slur_start = true;
        h_slur.full = Some(Box::new(FullBekernNoteExt {
            multirest: Some(2),
            ..Default::default()
        }));
        let (toks_slur, _) = super::to_bekern_v4(&[h_slur, t_plain], &headers[..1]).unwrap();
        assert_eq!(
            toks_slur.iter().filter(|t| t.as_str() == "bar-rest").count(),
            2,
            "head rest with slur_start must not collapse: {}",
            toks_slur.join(" ")
        );

        // 5. Tail measure with skipped_text_spans / skipped_nav / skipped_volta / skipped_bleft
        //    (e.g. attached to a grace rest skipped into skipped_* maps) must NOT collapse.
        let h_ok = {
            let mut n = make_rest(1, 1);
            n.full = Some(Box::new(FullBekernNoteExt {
                multirest: Some(2),
                ..Default::default()
            }));
            n
        };
        let t_ok = make_rest(2, 1);
        let mut t_skip_span = make_rest(2, 1);
        t_skip_span.grace = true;
        t_skip_span.full = Some(Box::new(FullBekernNoteExt {
            text_spans: vec![("<dir>".to_string(), "pizz.".to_string())],
            ..Default::default()
        }));
        let (toks_sp, _) =
            super::to_bekern_v4(&[h_ok.clone(), t_ok.clone(), t_skip_span], &headers[..1]).unwrap();
        assert_eq!(
            toks_sp.iter().filter(|t| t.as_str() == "bar-rest").count(),
            2,
            "tail with skipped text span must not collapse: {}",
            toks_sp.join(" ")
        );
        let mut t_skip_volta = make_rest(2, 1);
        t_skip_volta.grace = true;
        t_skip_volta.volta = Some("1".to_string());
        let (toks_vo, _) =
            super::to_bekern_v4(&[h_ok.clone(), t_ok.clone(), t_skip_volta], &headers[..1]).unwrap();
        assert_eq!(
            toks_vo.iter().filter(|t| t.as_str() == "bar-rest").count(),
            2,
            "tail with skipped volta must not collapse: {}",
            toks_vo.join(" ")
        );
        let mut t_skip_bleft = make_rest(2, 1);
        t_skip_bleft.grace = true;
        t_skip_bleft.barline_left = Some("bar-repeat-left".to_string());
        let (toks_bl, _) =
            super::to_bekern_v4(&[h_ok, t_ok, t_skip_bleft], &headers[..1]).unwrap();
        assert_eq!(
            toks_bl.iter().filter(|t| t.as_str() == "bar-rest").count(),
            2,
            "tail with skipped barline_left must not collapse: {}",
            toks_bl.join(" ")
        );
    }

    #[test]
    fn header_and_notehead_count_handle_key_custom_and_tuning_custom() {
        let toks: Vec<String> = [
            "<schema:full>",
            "key-custom-open",
            "quarter",
            "C",
            "4",
            "key-custom-close",
            "<tuning-custom>",
            "half",
            "E",
            "2",
            "</tuning-custom>",
            "clef-G-2",
            "time-4-4",
            "quarter",
            "G",
            "4",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert!(super::is_header_tok("key-custom-open"));
        assert!(super::is_header_tok("<tuning-custom>"));
        assert_eq!(super::header_end_of_sys(&toks), 13);
        assert_eq!(super::count_noteheads_in_slice(&toks), 1);
    }

    #[test]
    fn r5_count_noteheads_stops_at_sys_page_eos_inside_unclosed_spans() {
        for opener in [
            "<fret-grid>",
            "<tempo-eq>",
            "<harm-open>",
            "<tempo-open>",
            "key-custom-open",
            "<tuning-custom>",
        ] {
            for boundary in ["<sys>", "<page>", "<eos>"] {
                let toks: Vec<String> = [opener, "quarter", "C", "4", boundary, "quarter", "D", "4"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect();
                assert_eq!(
                    super::count_noteheads_in_slice(&toks),
                    1,
                    "opener={opener} boundary={boundary}"
                );
            }
        }
    }

    #[test]
    fn r5_multirest_checks_all_skipped_unemitted_attrs_on_head_and_tail() {
        use super::super::musicxml_import::FullBekernNoteExt;

        let headers = vec![StaffHeader {
            staff: 1,
            clef_sign: 'G',
            clef_line: 2,
            clef_octave_change: None,
            key_fifths: 0,
            beats: 4,
            beat_type: 4,
            full: None,
        }];
        let make_rest = |m: u32, mr: u32| -> BekernNote {
            let mut n = note(m, 0.0, 'C', 4, 0, 4.0, 1, 1);
            n.pitch = None;
            n.measure_rest = true;
            if mr > 0 {
                n.full = Some(Box::new(FullBekernNoteExt {
                    multirest: Some(mr),
                    ..Default::default()
                }));
            }
            n
        };
        let make_skipped = |m: u32| -> BekernNote {
            let mut n = note(m, 0.0, 'C', 4, 0, 0.0, 1, 1);
            n.pitch = None;
            n.grace = true;
            n
        };
        let h_ok = make_rest(1, 3);
        let t1_ok = make_rest(2, 0);
        let t2_ok = make_rest(3, 0);

        // Head with skipped dynamic must NOT collapse.
        let mut h_skip_dyn = make_skipped(1);
        h_skip_dyn.dynamic = Some("p".to_string());
        let (toks_hd, _) = super::to_bekern_v4(
            &[h_skip_dyn, h_ok.clone(), t1_ok.clone(), t2_ok.clone()],
            &headers,
        )
        .unwrap();
        assert_eq!(
            toks_hd.iter().filter(|t| t.as_str() == "bar-rest").count(),
            3,
            "head with skipped dyn must not collapse: {}",
            toks_hd.join(" ")
        );

        // Mid-tail (off=1 < mr-1=2) with skipped bright must NOT collapse.
        let mut t1_skip_br = make_skipped(2);
        t1_skip_br.barline_right = Some("bar-double".to_string());
        let (toks_tb, _) = super::to_bekern_v4(
            &[h_ok.clone(), t1_ok.clone(), t1_skip_br, t2_ok.clone()],
            &headers,
        )
        .unwrap();
        assert_eq!(
            toks_tb.iter().filter(|t| t.as_str() == "bar-rest").count(),
            3,
            "mid-tail with skipped barline_right must not collapse: {}",
            toks_tb.join(" ")
        );

        // Tail with skipped numbered hairpin must NOT collapse.
        let mut t1_skip_nhp = make_skipped(2);
        t1_skip_nhp.full = Some(Box::new(FullBekernNoteExt {
            numbered_hairpins: vec!["hairpin-1-cresc".to_string()],
            ..Default::default()
        }));
        let (toks_tn, _) = super::to_bekern_v4(
            &[h_ok.clone(), t1_ok.clone(), t1_skip_nhp, t2_ok.clone()],
            &headers,
        )
        .unwrap();
        assert_eq!(
            toks_tn.iter().filter(|t| t.as_str() == "bar-rest").count(),
            3,
            "tail with skipped numbered hairpin must not collapse: {}",
            toks_tn.join(" ")
        );

        // Final tail (off=2 == mr-1=2) with skipped barline_right DOES collapse and propagates bar-double.
        let mut t2_skip_br = make_skipped(3);
        t2_skip_br.barline_right = Some("bar-double".to_string());
        let (toks_ok, _) =
            super::to_bekern_v4(&[h_ok, t1_ok, t2_ok, t2_skip_br], &headers).unwrap();
        assert!(
            toks_ok.iter().any(|t| t.as_str() == "<multirest>")
                && !toks_ok.iter().any(|t| t.as_str() == "bar-rest")
                && toks_ok.iter().any(|t| t.as_str() == "bar-double"),
            "final tail with skipped barline_right should collapse and propagate: {}",
            toks_ok.join(" ")
        );
    }

    #[test]
    fn r6_multirest_blocks_collapse_for_mirrored_head_and_tail_attrs() {
        use super::super::musicxml_import::FullBekernNoteExt;

        let headers = vec![StaffHeader {
            staff: 1,
            clef_sign: 'G',
            clef_line: 2,
            clef_octave_change: None,
            key_fifths: 0,
            beats: 4,
            beat_type: 4,
            full: None,
        }];
        let mk_rest = |m: u32, mr: Option<u32>, full: Option<FullBekernNoteExt>| BekernNote {
            measure: m,
            onset: 0.0,
            pitch: None,
            dur_beats: 4.0,
            voice: 1,
            staff: 1,
            tie_start: false,
            tie_stop: false,
            grace: false,
            grace_seq: 0,
            slur_start: false,
            slur_stop: false,
            articulations: Vec::new(),
            v2_articulations: Vec::new(),
            cue: false,
            xstaff: None,
            tuplet_ratio: None,
            tuplet_start: None,
            tuplet_stop: None,
            measure_rest: true,
            clef_change: None,
            key_change: None,
            time_change: None,
            dynamic: None,
            v2_dynamic: None,
            extra_dynamics: Vec::new(),
            hairpin: None,
            extra_hairpins: Vec::new(),
            ottava: None,
            barline_left: None,
            barline_right: None,
            volta: None,
            full: full.map(Box::new).or_else(|| {
                mr.map(|n| {
                    Box::new(FullBekernNoteExt {
                        multirest: Some(n),
                        ..Default::default()
                    })
                })
            }),
        };

        let head_cases: Vec<(&str, FullBekernNoteExt)> = vec![
            (
                "pickup",
                FullBekernNoteExt {
                    multirest: Some(2),
                    pickup: true,
                    ..Default::default()
                },
            ),
            (
                "slash_use_stems",
                FullBekernNoteExt {
                    multirest: Some(2),
                    slash_use_stems: true,
                    ..Default::default()
                },
            ),
            (
                "numbered_hairpins",
                FullBekernNoteExt {
                    multirest: Some(2),
                    numbered_hairpins: vec!["hairpin-1-cresc".to_string()],
                    ..Default::default()
                },
            ),
            (
                "ottava_15",
                FullBekernNoteExt {
                    multirest: Some(2),
                    ottava_15: vec!["ottava-15ma".to_string()],
                    ..Default::default()
                },
            ),
            (
                "pedals",
                FullBekernNoteExt {
                    multirest: Some(2),
                    pedals: vec!["pedal-start".to_string()],
                    ..Default::default()
                },
            ),
        ];
        for (name, ext) in head_cases {
            let (toks, _) =
                super::to_bekern_v4(&[mk_rest(1, None, Some(ext)), mk_rest(2, None, None)], &headers)
                    .unwrap();
            assert_eq!(
                toks.iter().filter(|t| t.as_str() == "bar-rest").count(),
                2,
                "head attr {name} must block multirest collapse: {}",
                toks.join(" ")
            );
        }

        let tail_cases: Vec<(&str, BekernNote)> = vec![
            (
                "pickup",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        pickup: true,
                        ..Default::default()
                    }),
                ),
            ),
            (
                "slash_use_stems",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        slash_use_stems: true,
                        ..Default::default()
                    }),
                ),
            ),
            (
                "numbered_hairpins",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        numbered_hairpins: vec!["hairpin-1-cresc".to_string()],
                        ..Default::default()
                    }),
                ),
            ),
            (
                "ottava_15",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        ottava_15: vec!["ottava-15ma".to_string()],
                        ..Default::default()
                    }),
                ),
            ),
            (
                "pedals",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        pedals: vec!["pedal-start".to_string()],
                        ..Default::default()
                    }),
                ),
            ),
            (
                "slur_start",
                BekernNote {
                    slur_start: true,
                    ..mk_rest(2, None, None)
                },
            ),
            (
                "slur_stop",
                BekernNote {
                    slur_stop: true,
                    ..mk_rest(2, None, None)
                },
            ),
            (
                "numbered_slurs",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        numbered_slurs: vec!["slur-1-open".to_string()],
                        ..Default::default()
                    }),
                ),
            ),
            (
                "articulations",
                BekernNote {
                    articulations: vec!["fermata".to_string()],
                    ..mk_rest(2, None, None)
                },
            ),
            (
                "v2_articulations",
                BekernNote {
                    v2_articulations: vec!["art-trill".to_string()],
                    ..mk_rest(2, None, None)
                },
            ),
            (
                "full_articulations",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        full_articulations: vec!["art-tenuto".to_string()],
                        ..Default::default()
                    }),
                ),
            ),
            (
                "v4_articulations",
                mk_rest(
                    2,
                    None,
                    Some(FullBekernNoteExt {
                        v4_articulations: vec!["fermata-square".to_string()],
                        ..Default::default()
                    }),
                ),
            ),
        ];
        for (name, tail) in tail_cases {
            let (toks, _) =
                super::to_bekern_v4(&[mk_rest(1, Some(2), None), tail], &headers).unwrap();
            assert_eq!(
                toks.iter().filter(|t| t.as_str() == "bar-rest").count(),
                2,
                "tail attr {name} must block multirest collapse: {}",
                toks.join(" ")
            );
        }
    }
}
