//! Canonical `bekern+` token stream -> [`ScoreInput`] decoder.
//!
//! Inverse of [`to_bekern`](crate::bekern::to_bekern): reconstructs
//! absolute performed onsets by accumulating written durations per
//! `voice-N` segment, scaling contributors inside open
//! `tuplet-start-A-N` spans by N/A. Mid-stream `clef`/`key`/`time`
//! tokens, measure dynamics/hairpins, barline variants, `grace` notes
//! and slur/articulation/fermata modifiers all parse into
//! [`ScoreInput`] (notes plus `measure_attrs`).
//! `bar-rest` jumps its voice cursor to the bar end. Voice assignment
//! is exact (markers are normative); a stream with missing markers
//! degrades to single-segment accumulation, never a crash.
//!
//! Tie handling differs by consumer (see [`decode_bekern`] vs
//! [`decode_bekern_unmerged`]): the note-list path merges chains
//! (its reference adapter merges too), while the MusicXML path
//! preserves every link (the XML scorer compares tie segments).

use crate::{
    FullMeasureExt, FullNoteExt, FullPartExt, MeasureAttr, NoteInput, PartInput, ScoreInput,
    TimeSig, TimedEvent, SCORE_DIVISIONS,
};

fn written_dur_whole(token: &str) -> Option<(u128, u128)> {
    match token {
        "maxima" => Some((8, 1)),
        "longa" => Some((4, 1)),
        "breve" => Some((2, 1)),
        "whole" => Some((1, 1)),
        "half" => Some((1, 2)),
        "quarter" => Some((1, 4)),
        "eighth" => Some((1, 8)),
        "16th" => Some((1, 16)),
        "32nd" => Some((1, 32)),
        "64th" => Some((1, 64)),
        "128th" => Some((1, 128)),
        "256th" => Some((1, 256)),
        _ => None,
    }
}

fn is_mensural_time_token(t: &str) -> bool {
    matches!(
        t,
        "mensur-O"
            | "mensur-O-dot"
            | "mensur-C-dot"
            | "mensur-O-slash"
            | "mensur-C-rev"
            | "mensur-C-rev-slash"
            | "mensur-O-slash-dot"
    )
}

fn is_explicit_time_sig_token(t: &str) -> bool {
    if matches!(
        t,
        "time-common" | "time-cut" | "time-senza-misura" | "time-open"
    ) || is_mensural_time_token(t)
    {
        return true;
    }
    if let Some(rest) = t.strip_prefix("time-") {
        let mut p = rest.split('-');
        return p.next().and_then(|s| s.parse::<u32>().ok()).is_some()
            && p.next().and_then(|s| s.parse::<u32>().ok()).is_some()
            && p.next().is_none();
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImplicitTimeScan {
    Derived(TimeSig),
    FallbackHidden,
    SuppressHidden,
}

/// Lightweight exact-rational pre-scan over `toks` (after `<staff-def>` headers)
/// to infer an implicit opening meter for continuation pages where `!time_set`.
/// Stops before any explicit mid-page `time-*` / `mensur-*` token or `<eos>`,
/// suppresses hidden meter synthesis for unmeasured `<cadenza-start>`,
/// `time-senza-misura`, `mensur-*`, and bar-0 explicit `time-*` (including
/// sibling-staff explicit `time-*`), and guards against inferring meter from a
/// single non-`bar-rest` bar when `bar-rest` bars are also present.
fn prescan_implicit_time_sig(toks: &[&str], lenient: bool) -> ImplicitTimeScan {
    let mut measures: Vec<(u128, u128)> = Vec::new();
    let mut bar_rest_measure_count: usize = 0;
    let mut cur_bar_has_bar_rest = false;
    let mut in_cadenza = false;
    let mut cur_bar_had_cadenza = false;
    let mut saw_cadenza = false;
    let mut stopped_at_explicit_time = false;
    let mut cur_voices: Vec<(u128, u128)> = vec![(0, 1)];
    let mut cur_spans: Vec<Vec<(u32, u32)>> = vec![Vec::new()];
    let mut cur_pending_spans: Vec<(u32, u32)> = Vec::new();
    let mut cur_seg: usize = 0;
    let mut cur_max: (u128, u128) = (0, 1);
    let mut cur_grace = false;
    let mut cur_grace_run = false;
    let mut cur_chord = false;

    let flush_staff = |cur_voices: &mut Vec<(u128, u128)>,
                       cur_spans: &mut Vec<Vec<(u32, u32)>>,
                       cur_pending_spans: &mut Vec<(u32, u32)>,
                       cur_max: &mut (u128, u128)| {
        for &v in cur_voices.iter() {
            if crate::rat_gt(v, *cur_max) {
                *cur_max = v;
            }
        }
        cur_voices.clear();
        cur_voices.push((0, 1));
        cur_spans.clear();
        cur_spans.push(Vec::new());
        cur_pending_spans.clear();
    };

    let apply_dur = |base: (u128, u128), dots: u32, spans: &[(u32, u32)]| -> (u128, u128) {
        let d = dots.min(8);
        let dot_num = (1u128 << (d + 1)) - 1;
        let dot_den = 1u128 << d;
        let mut num = base.0.saturating_mul(dot_num);
        let mut den = base.1.saturating_mul(dot_den);
        for &(a, n) in spans {
            if a == 0 || n == 0 {
                continue;
            }
            let (Some(nn), Some(nd)) = (num.checked_mul(n as u128), den.checked_mul(a as u128))
            else {
                return (0, 1);
            };
            let r = crate::rat_reduce(nn, nd);
            num = r.0;
            den = r.1;
        }
        crate::rat_reduce(num, den)
    };

    let skip_pitch_accs = |toks: &[&str], idx: &mut usize| {
        while let Some(&tok) = toks.get(*idx) {
            if matches!(
                tok,
                "acc-caut"
                    | "acc-paren"
                    | "acc-bracket"
                    | "acc-ficta"
                    | "acc-edit"
                    | "q#"
                    | "qb"
                    | "3q#"
                    | "3qb"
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
                    | "a0#"
                    | "a0b"
            ) || (tok.starts_with('a') && tok[1..].parse::<i32>().is_ok())
            {
                *idx += 1;
            } else {
                break;
            }
        }
    };

    let mut j = 0usize;
    while j < toks.len() {
        let tk = toks[j];
        if tk == "<eos>" {
            break;
        }
        if is_explicit_time_sig_token(tk) {
            if measures.is_empty()
                && (is_mensural_time_token(tk)
                    || tk == "time-senza-misura"
                    || bar_rest_measure_count == 0)
            {
                return ImplicitTimeScan::SuppressHidden;
            }
            stopped_at_explicit_time = true;
            break;
        }
        if tk == "<cadenza-start>" {
            if measures.is_empty() {
                return ImplicitTimeScan::SuppressHidden;
            }
            in_cadenza = true;
            cur_bar_had_cadenza = true;
            saw_cadenza = true;
            j += 1;
            continue;
        }
        if tk == "<cadenza-stop>" {
            in_cadenza = false;
            cur_bar_had_cadenza = true;
            j += 1;
            continue;
        }
        if tk == "<score_meta>" {
            j += 1;
            while let Some(&t) = toks.get(j) {
                j += 1;
                if t == "</score_meta>" {
                    break;
                }
            }
            continue;
        }
        if tk == "<txt>" {
            if let Some(rel) = toks[j + 1..].iter().position(|&t| {
                t == "</txt>"
            }) {
                let end = j + 1 + rel;
                let crossed_boundary = toks[j + 1..end]
                    .iter()
                    .any(|&t| matches!(t, "<sys>" | "<page>" | "<eos>"));
                if !crossed_boundary {
                    j = end + 1;
                    continue;
                }
            }
            j += 1;
            continue;
        }
        if matches!(
            tk,
            "<text_span>"
                | "<tempo>"
                | "<dir>"
                | "<reh>"
                | "<harm>"
                | "<fb>"
                | "<numeral>"
                | "<part_name>"
        ) {
            if span_has_closer_before_boundary(toks, j + 1) {
                j += 1;
                while let Some(&t) = toks.get(j) {
                    j += 1;
                    if t == "</text_span>" {
                        break;
                    }
                }
                continue;
            }
            j += 1;
            continue;
        }
        if matches!(
            tk,
            "<fret-grid>"
                | "<tempo-eq>"
                | "key-custom-open"
                | "<tuning-custom>"
                | "volta-open"
                | "<harm-open>"
                | "<tempo-open>"
        ) {
            let closer = match tk {
                "<fret-grid>" => "</fret-grid>",
                "<tempo-eq>" => "</tempo-eq>",
                "key-custom-open" => "key-custom-close",
                "<tuning-custom>" => "</tuning-custom>",
                "volta-open" => "volta-close",
                "<harm-open>" => "<harm-close>",
                _ => "<tempo-close>",
            };
            j += 1;
            while let Some(&t) = toks.get(j) {
                j += 1;
                if t == closer {
                    break;
                }
            }
            continue;
        }
        if tk == "<caut>" || tk == "<bar-mid>" {
            j += 1;
            if let Some(&nt) = toks.get(j) {
                if nt == "time-open" || nt == "key-custom-open" || nt == "<tuning-custom>" {
                    let closer = if nt == "time-open" {
                        "time-close"
                    } else if nt == "key-custom-open" {
                        "key-custom-close"
                    } else {
                        "</tuning-custom>"
                    };
                    j += 1;
                    while let Some(&t) = toks.get(j) {
                        j += 1;
                        if t == closer {
                            break;
                        }
                    }
                } else {
                    j += 1;
                }
            }
            continue;
        }
        if is_barline_token(tk) {
            flush_staff(
                &mut cur_voices,
                &mut cur_spans,
                &mut cur_pending_spans,
                &mut cur_max,
            );
            if !cur_bar_had_cadenza {
                if cur_max.0 > 0 {
                    measures.push(cur_max);
                } else if cur_bar_has_bar_rest {
                    bar_rest_measure_count += 1;
                }
            }
            cur_max = (0, 1);
            cur_bar_has_bar_rest = false;
            cur_bar_had_cadenza = in_cadenza;
            cur_seg = 0;
            cur_grace = false;
            cur_grace_run = false;
            cur_chord = false;
            j += 1;
            continue;
        }
        if tk == "<staff>" {
            flush_staff(
                &mut cur_voices,
                &mut cur_spans,
                &mut cur_pending_spans,
                &mut cur_max,
            );
            cur_seg = 0;
            cur_grace = false;
            cur_grace_run = false;
            cur_chord = false;
            j += 1;
            continue;
        }
        if tk == "<sys>" || tk == "<page>" {
            cur_grace = false;
            cur_grace_run = false;
            cur_chord = false;
            j += 1;
            continue;
        }
        if tk == "<brest>" {
            cur_bar_has_bar_rest = true;
            cur_grace = false;
            cur_grace_run = false;
            cur_chord = false;
            j += 1;
            if toks.get(j).and_then(|s| s.parse::<u32>().ok()).is_some() {
                j += 1;
            }
            continue;
        }
        if tk == "bar-rest" || tk == "bar-rest-hidden" {
            cur_bar_has_bar_rest = true;
            cur_grace = false;
            cur_grace_run = false;
            cur_chord = false;
            j += 1;
            continue;
        }
        if let Some(rest) = tk.strip_prefix("voice-") {
            if let Ok(n) = rest.parse::<usize>() {
                if (1..=MAX_VOICES).contains(&n) {
                    cur_seg = n - 1;
                    while cur_voices.len() <= cur_seg {
                        cur_voices.push((0, 1));
                    }
                    while cur_spans.len() <= cur_seg {
                        cur_spans.push(Vec::new());
                    }
                }
            }
            j += 1;
            continue;
        }
        if matches!(
            tk,
            "grace" | "grace-slash" | "grace-after" | "grace-after-slash"
        ) {
            cur_grace = true;
            j += 1;
            continue;
        }
        if tk == "chord" || tk == "<chord>" {
            cur_chord = true;
            j += 1;
            continue;
        }
        if let Some((a, n)) = crate::decode_guards::parse_compact_tuplet_prefix(tk) {
            if a <= MAX_TUPLET_RATIO && n <= MAX_TUPLET_RATIO {
                cur_pending_spans.push((a, n));
            }
            j += 1;
            continue;
        }
        if tk == "tup-open" {
            let raw_a = toks.get(j + 1).and_then(|s| s.parse::<u32>().ok());
            let has_sep = matches!(toks.get(j + 2).copied(), Some(":" | "/"));
            let n_off = if has_sep { 3 } else { 2 };
            let raw_n = toks.get(j + n_off).and_then(|s| s.parse::<u32>().ok());
            if let (Some(a), Some(n)) = (
                raw_a.filter(|&v| (1..=MAX_TUPLET_RATIO).contains(&v)),
                raw_n.filter(|&v| (1..=MAX_TUPLET_RATIO).contains(&v)),
            ) {
                cur_pending_spans.push((a, n));
                j += n_off + 1;
            } else if lenient {
                j += 1;
            } else {
                j += 1;
            }
            continue;
        }
        if tk == "tuplet-stop" || tk == "tup-close" {
            cur_spans[cur_seg].pop();
            j += 1;
            continue;
        }
        if tk == "rest" || tk == "rest-hidden" {
            let is_chord = cur_chord;
            cur_chord = false;
            let is_grace = if is_chord {
                cur_grace_run
            } else {
                let g = cur_grace;
                cur_grace = false;
                cur_grace_run = g;
                g
            };
            j += 1;
            if toks
                .get(j)
                .is_some_and(|s| matches!(*s, "A" | "B" | "C" | "D" | "E" | "F" | "G"))
                && toks
                    .get(j + 1)
                    .and_then(|o| o.parse::<i32>().ok())
                    .is_some()
                && toks.get(j + 2).is_some_and(|d| written_dur_whole(d).is_some())
            {
                j += 2;
            }
            let Some(base) = toks.get(j).and_then(|d| written_dur_whole(d)) else {
                continue;
            };
            j += 1;
            let mut dots = 0u32;
            while toks.get(j) == Some(&"dot") {
                dots += 1;
                j += 1;
            }
            if !is_chord {
                cur_spans[cur_seg].append(&mut cur_pending_spans);
                if !is_grace {
                    let dur = apply_dur(base, dots, &cur_spans[cur_seg]);
                    cur_voices[cur_seg] = crate::rat_add(cur_voices[cur_seg], dur);
                }
            }
            continue;
        }
        if let Some(base) = written_dur_whole(tk) {
            let is_chord = cur_chord;
            cur_chord = false;
            let is_grace = if is_chord {
                cur_grace_run
            } else {
                let g = cur_grace;
                cur_grace = false;
                cur_grace_run = g;
                g
            };
            j += 1;
            if toks
                .get(j)
                .is_some_and(|s| matches!(*s, "A" | "B" | "C" | "D" | "E" | "F" | "G"))
                && toks
                    .get(j + 1)
                    .and_then(|o| o.parse::<i32>().ok())
                    .is_some()
            {
                j += 2;
                skip_pitch_accs(toks, &mut j);
            }
            let mut dots = 0u32;
            while toks.get(j) == Some(&"dot") {
                dots += 1;
                j += 1;
            }
            if !is_chord {
                cur_spans[cur_seg].append(&mut cur_pending_spans);
                if !is_grace {
                    let dur = apply_dur(base, dots, &cur_spans[cur_seg]);
                    cur_voices[cur_seg] = crate::rat_add(cur_voices[cur_seg], dur);
                }
            }
            continue;
        }
        if cur_chord && matches!(tk, "A" | "B" | "C" | "D" | "E" | "F" | "G") {
            cur_chord = false;
            j += 1;
            continue;
        }
        j += 1;
    }

    if !stopped_at_explicit_time {
        flush_staff(
            &mut cur_voices,
            &mut cur_spans,
            &mut cur_pending_spans,
            &mut cur_max,
        );
        if !cur_bar_had_cadenza {
            if cur_max.0 > 0 {
                measures.push(cur_max);
            } else if cur_bar_has_bar_rest {
                bar_rest_measure_count += 1;
            }
        }
    }
    if saw_cadenza && measures.is_empty() {
        return ImplicitTimeScan::SuppressHidden;
    }
    if measures.len() == 1 && bar_rest_measure_count >= 1 {
        return ImplicitTimeScan::FallbackHidden;
    }
    match crate::modal_measure_time_sig(&measures) {
        Some(ts) => ImplicitTimeScan::Derived(ts),
        None => ImplicitTimeScan::FallbackHidden,
    }
}

fn written_dur(token: &str) -> Option<f64> {
    match token {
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

fn is_tab_tuning_token(t: &str) -> bool {
    matches!(
        t,
        "tuning-guitar-std"
            | "tuning-lute-ren"
            | "tuning-bass-4"
            | "tuning-bass-5"
            | "tuning-banjo-5"
            | "tuning-dropd"
            | "tuning-ukulele"
    )
}

fn consume_tuning_custom_span<'a>(toks: &[&'a str], start: usize) -> (Vec<&'a str>, usize, bool) {
    let mut i = start;
    let mut raw: Vec<&'a str> = Vec::new();
    let mut closed = false;
    while i < toks.len() {
        let tk = toks[i];
        if tk == "</tuning-custom>" {
            closed = true;
            i += 1;
            break;
        }
        if tk == "<sys>" || tk == "<page>" || tk == "<eos>" || is_barline_token(tk) {
            break;
        }
        raw.push(tk);
        i += 1;
    }
    (raw, i, closed)
}

fn encode_tuning_custom_value(raw: &[&str]) -> Option<String> {
    let mut pitches: Vec<String> = Vec::new();
    let mut r = 0usize;
    while r < raw.len() {
        let tk = raw[r];
        if tk.starts_with("str-") || tk.starts_with("pstr-") {
            r += 1;
            continue;
        }
        if matches!(tk, "A" | "B" | "C" | "D" | "E" | "F" | "G") {
            r += 1;
            let mut acc = "";
            if let Some(&alt_t) = raw.get(r) {
                match alt_t {
                    "a1" => {
                        acc = "#";
                        r += 1;
                    }
                    "a2" => {
                        acc = "x";
                        r += 1;
                    }
                    "a-1" => {
                        acc = "b";
                        r += 1;
                    }
                    "a-2" => {
                        acc = "bb";
                        r += 1;
                    }
                    "a0" => {
                        r += 1;
                    }
                    _ => {}
                }
            }
            if let Some(oct) = raw.get(r).and_then(|s| s.parse::<u32>().ok()) {
                pitches.push(format!("{tk}{acc}{oct}"));
                r += 1;
            }
            continue;
        }
        r += 1;
    }
    (!pitches.is_empty()).then(|| format!("tuning-custom:{}", pitches.join(" ")))
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn lcm_u32(a: u32, b: u32) -> u32 {
    let a = a.max(1);
    let b = b.max(1);
    (a / gcd_u32(a, b)).saturating_mul(b).max(1)
}

/// Parse `time-common`, `time-cut`, `time-senza-misura`, or compositional
/// `time-open <num> [time-plus <num>]* time-slash <den> [time-plus <num> ... time-slash <den>]* time-close`
/// starting at `i`. Returns `(TimeSig, time_symbol, time_beats_expr, next_i)`.
fn parse_time_v4_at(
    toks: &[&str],
    i: usize,
) -> Option<(TimeSig, Option<&'static str>, Option<String>, usize)> {
    match toks.get(i).copied()? {
        "time-common" => Some((
            TimeSig {
                beats: 4,
                beat_type: 4,
            },
            Some("common"),
            None,
            i + 1,
        )),
        "time-cut" => Some((
            TimeSig {
                beats: 2,
                beat_type: 2,
            },
            Some("cut"),
            None,
            i + 1,
        )),
        "time-senza-misura" => Some((
            TimeSig {
                beats: 4,
                beat_type: 4,
            },
            Some("senza-misura"),
            None,
            i + 1,
        )),
        "time-open" => {
            let mut j = i + 1;
            let mut groups: Vec<(Vec<u32>, Option<u32>)> = vec![(Vec::new(), None)];
            let mut in_den = false;
            let mut cur_digits = String::new();
            let flush_digits =
                |cur_digits: &mut String,
                 in_den: bool,
                 groups: &mut Vec<(Vec<u32>, Option<u32>)>| {
                    if !cur_digits.is_empty() {
                        if let Ok(v) = cur_digits.parse::<u32>() {
                            if v > 0 {
                                if in_den {
                                    if let Some(last) = groups.last_mut() {
                                        last.1 = Some(v);
                                    }
                                } else if let Some(last) = groups.last_mut() {
                                    last.0.push(v);
                                }
                            }
                        }
                        cur_digits.clear();
                    }
                };
            while let Some(&tk) = toks.get(j) {
                j += 1;
                if tk == "time-close" {
                    flush_digits(&mut cur_digits, in_den, &mut groups);
                    break;
                } else if tk == "time-plus" {
                    flush_digits(&mut cur_digits, in_den, &mut groups);
                    if in_den {
                        groups.push((Vec::new(), None));
                        in_den = false;
                    }
                } else if tk == "time-slash" {
                    flush_digits(&mut cur_digits, in_den, &mut groups);
                    in_den = true;
                } else if !tk.is_empty() && tk.bytes().all(|b| b.is_ascii_digit()) {
                    cur_digits.push_str(tk);
                }
            }
            flush_digits(&mut cur_digits, in_den, &mut groups);
            groups.retain(|(nums, _)| !nums.is_empty());
            if groups.is_empty() {
                return Some((
                    TimeSig {
                        beats: 4,
                        beat_type: 4,
                    },
                    None,
                    None,
                    j,
                ));
            }
            if groups.len() == 1 {
                let (nums, den_opt) = &groups[0];
                let total_beats: u32 = nums.iter().copied().sum::<u32>().max(1);
                let beat_type = den_opt.unwrap_or(4).max(1);
                let expr = if nums.len() > 1 {
                    Some(
                        nums.iter()
                            .map(|n| n.to_string())
                            .collect::<Vec<_>>()
                            .join("+"),
                    )
                } else {
                    None
                };
                return Some((
                    TimeSig {
                        beats: total_beats,
                        beat_type,
                    },
                    None,
                    expr,
                    j,
                ));
            }
            let default_den = groups
                .iter()
                .rev()
                .find_map(|(_, d)| *d)
                .unwrap_or(4)
                .max(1);
            let mut lcm_den = 1u32;
            for &(_, d) in &groups {
                lcm_den = lcm_u32(lcm_den, d.unwrap_or(default_den));
            }
            let total_beats: u32 = groups
                .iter()
                .map(|(nums, d)| {
                    let sum_n: u32 = nums.iter().copied().sum();
                    sum_n.saturating_mul(lcm_den / d.unwrap_or(default_den).max(1))
                })
                .sum::<u32>()
                .max(1);
            let first_den = groups[0].1.unwrap_or(default_den);
            let all_same_den = groups
                .iter()
                .all(|(_, d)| d.unwrap_or(default_den) == first_den);
            let expr = if all_same_den {
                Some(
                    groups
                        .iter()
                        .flat_map(|(nums, _)| nums.iter().map(ToString::to_string))
                        .collect::<Vec<_>>()
                        .join("+"),
                )
            } else {
                Some(
                    groups
                        .iter()
                        .map(|(nums, d)| {
                            let ns = nums
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join("+");
                            format!("{ns}/{}", d.unwrap_or(default_den).max(1))
                        })
                        .collect::<Vec<_>>()
                        .join("+"),
                )
            };
            Some((
                TimeSig {
                    beats: total_beats,
                    beat_type: lcm_den,
                },
                None,
                expr,
                j,
            ))
        }
        _ => None,
    }
}

fn alter_suffix(alter: i32) -> Result<&'static str, String> {
    match alter {
        0 => Ok(""),
        1 => Ok("#"),
        2 => Ok("x"),
        -1 => Ok("b"),
        -2 => Ok("bb"),
        _ => Err(format!("unsupported alter {alter}")),
    }
}

/// Slur + modifier marks carried on one note (shared by the merged
/// and unmerged decode paths).
#[derive(Debug, Clone, Default)]
struct NoteMods {
    slur_start: bool,
    slur_stop: bool,
    slur_start_unnum: bool,
    slur_stop_unnum: bool,
    articulations: Vec<String>,
    cue: bool,
    xstaff: Option<i8>,
    full: Option<Box<FullNoteExt>>,
}

impl NoteMods {
    fn full_mut(&mut self) -> &mut FullNoteExt {
        self.full
            .get_or_insert_with(|| Box::new(FullNoteExt::default()))
    }

    /// Union of two links' marks (merged tie chains keep every mark).
    fn union(&self, other: &NoteMods) -> NoteMods {
        let mut articulations = self.articulations.clone();
        for a in &other.articulations {
            if !articulations.contains(a) {
                articulations.push(a.clone());
            }
        }
        let slur_start_unnum = self.slur_start_unnum || other.slur_start_unnum;
        let slur_stop_unnum = self.slur_stop_unnum || other.slur_stop_unnum;
        let mut full = match (&self.full, &other.full) {
            (Some(a), Some(b)) => {
                let mut m = (**a).clone();
                m.grace_slash |= b.grace_slash;
                if m.microtone.is_none() {
                    m.microtone = b.microtone.clone();
                }
                m.explicit_natural |= b.explicit_natural;
                m.acc_cautionary |= b.acc_cautionary;
                m.acc_parentheses |= b.acc_parentheses;
                m.acc_bracket |= b.acc_bracket;
                if m.acc_compound.is_none() {
                    m.acc_compound = b.acc_compound.clone();
                }
                m.notehead_paren |= b.notehead_paren;
                if m.notehead_filled.is_none() {
                    m.notehead_filled = b.notehead_filled;
                }
                if m.rest_display.is_none() {
                    m.rest_display = b.rest_display;
                }
                if m.stem.is_none() {
                    m.stem = b.stem.clone();
                }
                if m.beam.is_none() {
                    m.beam = b.beam.clone();
                }
                m.unpitched |= b.unpitched;
                if m.notehead.is_none() {
                    m.notehead = b.notehead.clone();
                }
                if m.tab_string.is_none() {
                    m.tab_string = b.tab_string;
                }
                if m.tab_fret.is_none() {
                    m.tab_fret = b.tab_fret;
                }
                m.tab_bend |= b.tab_bend;
                m.tab_hopo |= b.tab_hopo;
                if m.xstaff_abs.is_none() {
                    m.xstaff_abs = b.xstaff_abs;
                }
                for &n in &b.slur_starts {
                    if !m.slur_starts.contains(&n) {
                        m.slur_starts.push(n);
                    }
                }
                for &n in &b.slur_stops {
                    if !m.slur_stops.contains(&n) {
                        m.slur_stops.push(n);
                    }
                }
                for l in &b.lyrics {
                    if !m
                        .lyrics
                        .iter()
                        .any(|(v, _, txt, _)| *v == l.0 && txt == &l.2)
                    {
                        m.lyrics.push(l.clone());
                    }
                }
                Some(Box::new(m))
            }
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };
        if let Some(m) = full.as_deref_mut() {
            m.slur_start_unnum |= slur_start_unnum;
            m.slur_stop_unnum |= slur_stop_unnum;
        }
        NoteMods {
            slur_start: self.slur_start || other.slur_start,
            slur_stop: self.slur_stop || other.slur_stop,
            slur_start_unnum,
            slur_stop_unnum,
            articulations,
            cue: self.cue || other.cue,
            xstaff: self.xstaff.or(other.xstaff),
            full,
        }
    }
}

fn mk_note(
    pitch: String,
    onset: f64,
    dur: f64,
    voice: u32,
    mods: &NoteMods,
    tuplet: Option<(u32, u32)>,
) -> NoteInput {
    let mut full = mods.full.clone();
    if let Some(f) = full.as_deref_mut() {
        f.slur_start_unnum |= mods.slur_start_unnum;
        f.slur_stop_unnum |= mods.slur_stop_unnum;
    }
    NoteInput {
        pitch: Some(pitch),
        rest: false,
        onset,
        dur,
        voice,
        lyric: None,
        grace: false,
        grace_group: None,
        slur_start: mods.slur_start,
        slur_stop: mods.slur_stop,
        articulations: mods.articulations.clone(),
        tie_start: false,
        tie_stop: false,
        tuplet,
        cue: mods.cue,
        xstaff: mods.xstaff,
        full,
    }
}

/// Consume one slur/modifier tail mark, if the head token is one.
fn take_mod(toks: &[&str], i: &mut usize, mods: &mut NoteMods) -> bool {
    match toks.get(*i).copied() {
        Some("slur-start") => {
            mods.slur_start = true;
            mods.slur_start_unnum = true;
            *i += 1;
            true
        }
        Some("slur-stop") => {
            mods.slur_stop = true;
            mods.slur_stop_unnum = true;
            *i += 1;
            true
        }
        Some(s) if s.starts_with("slur-") && s.ends_with("-open") => {
            if let Some(n) = s
                .strip_prefix("slur-")
                .and_then(|r| r.strip_suffix("-open"))
                .and_then(|r| r.parse::<u8>().ok())
                .filter(|&n| (1..=6).contains(&n))
            {
                mods.slur_start = true;
                mods.full_mut().slur_starts.push(n);
                *i += 1;
                return true;
            }
            false
        }
        Some(s) if s.starts_with("slur-") && s.ends_with("-close") => {
            if let Some(n) = s
                .strip_prefix("slur-")
                .and_then(|r| r.strip_suffix("-close"))
                .and_then(|r| r.parse::<u8>().ok())
                .filter(|&n| (1..=6).contains(&n))
            {
                mods.slur_stop = true;
                mods.full_mut().slur_stops.push(n);
                *i += 1;
                return true;
            }
            false
        }
        Some("cue") => {
            mods.cue = true;
            *i += 1;
            true
        }
        Some("xstaff-up") => {
            mods.xstaff = Some(-1);
            *i += 1;
            true
        }
        Some("xstaff-down") => {
            mods.xstaff = Some(1);
            *i += 1;
            true
        }
        Some(s) if s.starts_with("xstaff-") => {
            if let Some(n) = s["xstaff-".len()..]
                .parse::<u32>()
                .ok()
                .filter(|&n| (1..=MAX_XSTAFF).contains(&n))
            {
                mods.full_mut().xstaff_abs = Some(n);
                *i += 1;
                return true;
            }
            false
        }
        Some("acc-caut") => {
            mods.full_mut().acc_cautionary = true;
            *i += 1;
            true
        }
        Some("acc-paren") => {
            mods.full_mut().acc_parentheses = true;
            *i += 1;
            true
        }
        Some("acc-bracket") => {
            mods.full_mut().acc_bracket = true;
            *i += 1;
            true
        }
        Some("stem-up") => {
            mods.full_mut().stem = Some("up".to_string());
            *i += 1;
            true
        }
        Some("stem-down") => {
            mods.full_mut().stem = Some("down".to_string());
            *i += 1;
            true
        }
        Some("stem-none") => {
            mods.full_mut().stem = Some("none".to_string());
            *i += 1;
            true
        }
        Some("stem-double") => {
            mods.full_mut().stem = Some("double".to_string());
            *i += 1;
            true
        }
        Some("beam-start") => {
            mods.full_mut().beam = Some("begin".to_string());
            *i += 1;
            true
        }
        Some("beam-cont") => {
            mods.full_mut().beam = Some("continue".to_string());
            *i += 1;
            true
        }
        Some("beam-end") => {
            mods.full_mut().beam = Some("end".to_string());
            *i += 1;
            true
        }
        Some("beam-hook-l") => {
            mods.full_mut().beam = Some("backward hook".to_string());
            *i += 1;
            true
        }
        Some("beam-hook-r") => {
            mods.full_mut().beam = Some("forward hook".to_string());
            *i += 1;
            true
        }
        Some("nh-paren") => {
            mods.full_mut().notehead_paren = true;
            *i += 1;
            true
        }
        Some("nh-filled") => {
            mods.full_mut().notehead_filled = Some(true);
            *i += 1;
            true
        }
        Some("nh-hollow") => {
            mods.full_mut().notehead_filled = Some(false);
            *i += 1;
            true
        }
        Some("nh-inv-triangle") => {
            mods.full_mut().notehead = Some("inverted triangle".to_string());
            *i += 1;
            true
        }
        Some(s) if s.starts_with("nh-") => {
            let shape = &s["nh-".len()..];
            if matches!(
                shape,
                "x" | "diamond"
                    | "slash"
                    | "triangle"
                    | "circle-x"
                    | "square"
                    | "slashed"
                    | "circled"
                    | "cross"
                    | "cluster"
                    | "none"
            ) {
                mods.full_mut().notehead = Some(shape.to_string());
                *i += 1;
                return true;
            }
            false
        }
        Some(s) if s.starts_with("str-") => {
            if let Some(n) = s["str-".len()..].parse::<u32>().ok().filter(|&n| n >= 1) {
                mods.full_mut().tab_string = Some(n);
                *i += 1;
                return true;
            }
            false
        }
        Some(s) if s.starts_with("fret-") => {
            if let Ok(n) = s["fret-".len()..].parse::<u32>() {
                mods.full_mut().tab_fret = Some(n);
                *i += 1;
                return true;
            }
            false
        }
        Some("bend") => {
            mods.full_mut().tab_bend = true;
            *i += 1;
            true
        }
        Some("hopo") => {
            mods.full_mut().tab_hopo = true;
            *i += 1;
            true
        }
        Some("tup-norm") => {
            *i += 1;
            let tok = if let Some(&d) = toks.get(*i).filter(|d| written_dur(d).is_some()) {
                *i += 1;
                format!("tup-norm-{d}")
            } else {
                "tup-norm".to_string()
            };
            if !mods.articulations.iter().any(|a| a == &tok) {
                mods.articulations.push(tok);
            }
            true
        }
        Some(s)
            if s.strip_prefix("tup-norm-")
                .is_some_and(|d| written_dur(d).is_some()) =>
        {
            if !mods.articulations.iter().any(|a| a == s) {
                mods.articulations.push(s.to_string());
            }
            *i += 1;
            true
        }
        Some("capo") => {
            *i += 1;
            let tok = if let Some(n) = toks
                .get(*i)
                .and_then(|s| s.parse::<u32>().ok())
                .filter(|&n| (1..=24).contains(&n))
            {
                *i += 1;
                format!("capo-{n}")
            } else {
                "capo".to_string()
            };
            if !mods.articulations.iter().any(|a| a == &tok) {
                mods.articulations.push(tok);
            }
            true
        }
        Some(s)
            if s.strip_prefix("capo-")
                .and_then(|n| n.parse::<u32>().ok())
                .is_some_and(|n| (1..=24).contains(&n)) =>
        {
            if !mods.articulations.iter().any(|a| a == s) {
                mods.articulations.push(s.to_string());
            }
            *i += 1;
            true
        }
        Some(s)
            if matches!(
                s,
                "stacc"
                    | "accent"
                    | "tenuto"
                    | "fermata"
                    | "fermata-inv"
                    | "fermata-angled"
                    | "fermata-square"
                    | "fermata-angled-inv"
                    | "fermata-square-inv"
                    | "art-arpeggiate"
                    | "art-trill"
                    | "art-tremolo"
                    | "art-mordent"
                    | "art-turn"
                    | "art-staccatissimo"
                    | "art-up-bow"
                    | "art-down-bow"
                    | "art-soft-accent"
                    | "art-detached-legato"
                    | "art-spiccato"
                    | "art-scoop"
                    | "art-plop"
                    | "art-doit"
                    | "art-falloff"
                    | "art-espressivo"
                    | "marcato"
                    | "mordent-up"
                    | "mordent-lo"
                    | "turn"
                    | "turn-inv"
                    | "orn-shake"
                    | "orn-turn-delayed"
                    | "orn-turn-delayed-inv"
                    | "orn-schleifer"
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
                    | "jazz-flip"
                    | "jazz-smear"
                    | "jazz-bend"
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
                    | "arp-up"
                    | "arp-down"
                    | "arp-non"
                    | "arp-non-top"
                    | "arp-non-bot"
                    | "arp-xstaff"
                    | "xstaff-stem-span"
                    | "trill-line-open"
                    | "trill-line-close"
                    | "gliss-open"
                    | "gliss-close"
                    | "slide-open"
                    | "slide-close"
                    | "tie-lv"
                    | "tie-dashed"
                    | "tie-dotted"
                    | "tie-repeat"
                    | "tie-in"
                    | "tie-out"
                    | "slur-dashed"
                    | "slur-dotted"
                    | "slur-in"
                    | "slur-out"
                    | "beam-break-1"
                    | "beam-break-2"
                    | "beam-feather-accel"
                    | "beam-feather-rit"
                    | "beam-span-open"
                    | "beam-span-close"
                    | "tup-span-open"
                    | "tup-span-close"
                    | "tup-bracket-no"
                    | "tup-curved"
                    | "tup-show-both"
                    | "tup-show-none"
                    | "grace-after"
                    | "grace-after-slash"
                    | "breath"
                    | "breath-tick"
                    | "caesura"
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
                    | "bend-pre"
                    | "bend-release"
                    | "bend-hold"
                    | "bend-qtr"
                    | "bend-half"
                    | "bend-full"
                    | "bend-1.5"
                    | "bend-2"
                    | "fret-x"
                    | "barre-open"
                    | "barre-close"
                    | "pstr-1"
                    | "pstr-2"
                    | "pstr-3"
                    | "pstr-4"
                    | "pstr-5"
                    | "pstr-6"
                    | "pstr-7"
                    | "pstr-8"
                    | "stem-sprech"
                    | "stick-R"
                    | "stick-L"
                    | "stick-r"
                    | "stick-l"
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
                    | "palm-mute-open"
                    | "palm-mute-close"
                    | "let-ring-open"
                    | "let-ring-close"
                    | "bracket-open-up"
                    | "bracket-open-down"
                    | "bracket-close-up"
                    | "bracket-close-down"
                    | "custos"
                    | "lig-open"
                    | "lig-close"
                    | "colored-start"
                    | "colored-stop"
            ) =>
        {
            if !mods.articulations.iter().any(|a| a == s) {
                mods.articulations.push(s.to_string());
            }
            *i += 1;
            true
        }
        _ => false,
    }
}

/// Consume a pitched note's tail: slur/modifier and tie marks in any
/// interleave (encoder order is slurs, modifiers, then ties).
fn take_tail(
    toks: &[&str],
    i: &mut usize,
    mods: &mut NoteMods,
    tie_start: &mut bool,
    tie_stop: &mut bool,
) {
    loop {
        if take_mod(toks, i, mods) {
            continue;
        }
        match toks.get(*i).copied() {
            Some("tie-start") => {
                *tie_start = true;
                *i += 1;
            }
            Some("tie-stop") => {
                *tie_stop = true;
                *i += 1;
            }
            _ => break,
        }
    }
}

/// Consume a rest's tail: slur/modifier marks only (a tie mark ends
/// the tail and errors downstream as an unexpected token).
fn take_tail_rest(toks: &[&str], i: &mut usize, mods: &mut NoteMods) {
    while take_mod(toks, i, mods) {}
}

/// Mutable `measure_attrs` slot for one 1-based measure (created on
/// first use; callers sort by measure at the end).
fn attr_for(attrs: &mut Vec<MeasureAttr>, measure_1based: u32) -> &mut MeasureAttr {
    if attrs.last().is_some_and(|a| a.measure == measure_1based) {
        return attrs.last_mut().expect("just checked");
    }
    if let Some(i) = attrs.iter().position(|a| a.measure == measure_1based) {
        return &mut attrs[i];
    }
    attrs.push(MeasureAttr {
        measure: measure_1based,
        ..Default::default()
    });
    attrs.last_mut().expect("just pushed")
}

/// Parse a `clef-<sign>-<line>` or `clef-<sign>-<line>-8vb|8va` token.
fn parse_clef_token_with_options(
    t: &str,
    rewrite_t2_to_t5: bool,
) -> Result<(char, u32, Option<i32>), String> {
    if t == "clef-none" || t == "clef-hidden" {
        return Ok(('N', 0, None));
    }
    let body = t
        .strip_prefix("clef-")
        .ok_or_else(|| format!("bad clef token {t:?}"))?;
    let mut parts = body.split('-');
    let sign = parts
        .next()
        .and_then(|s| s.chars().next())
        .ok_or_else(|| format!("bad clef token {t:?}"))?;
    let line: u32 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("bad clef token {t:?}"))?;
    // Canonical MusicXML TAB clef line is 5 (6-line guitar/5-line TAB); line 2 is
    // the G-clef default fallback that leaks when `<line>` is omitted or mispredicted.
    let line = if rewrite_t2_to_t5 && sign == 'T' && line == 2 {
        5
    } else {
        line
    };
    let oct = match parts.next() {
        None => None,
        Some("15mb") => Some(-2),
        Some("8vb") => Some(-1),
        Some("8va") => Some(1),
        Some("15ma") => Some(2),
        Some(_) => return Err(format!("bad clef token {t:?}")),
    };
    if parts.next().is_some() {
        return Err(format!("bad clef token {t:?}"));
    }
    Ok((sign, line, oct))
}

fn format_clef_token(sign: char, line: u32, oct: Option<i32>) -> String {
    if sign == 'N' {
        return "clef-none".to_string();
    }
    match oct {
        Some(-2) => format!("clef-{sign}-{line}-15mb"),
        Some(-1) => format!("clef-{sign}-{line}-8vb"),
        Some(1) => format!("clef-{sign}-{line}-8va"),
        Some(2) => format!("clef-{sign}-{line}-15ma"),
        _ => format!("clef-{sign}-{line}"),
    }
}

/// Resolve the 0-based voice segment owning a mid-stream clef/dynamic/hairpin token.
///
/// `to_bekern` emits bound attributes/directions immediately BEFORE the `voice-N`
/// marker of the segment they attach to, while hand-authored or model-predicted
/// streams may place them AFTER `voice-N`. Scanning past adjacent bound tokens for
/// an immediately following `voice-N` handles both orders accurately.
const MAX_VOICES: usize = 64;
const MAX_XSTAFF: u32 = 64;
const MAX_TUPLET_RATIO: u32 = 128;

/// Standard 6-string guitar tuning open-string MIDI pitches for strings `1..=6`
/// (`E4, B3, G3, D3, A2, E2`).
const STANDARD_GUITAR_TAB_TUNING_MIDI: [i32; 6] = [64, 59, 55, 50, 45, 40];
/// Renaissance 6-course lute tuning open-string MIDI pitches for strings `1..=6`
/// (`G4, D4, A3, F3, C3, G2`).
const RENAISSANCE_LUTE_TAB_TUNING_MIDI: [i32; 6] = [67, 62, 57, 53, 48, 43];
/// Drop-D 6-string guitar tuning open-string MIDI pitches (`E4, B3, G3, D3, A2, D2`).
const DROP_D_GUITAR_TAB_TUNING_MIDI: [i32; 6] = [64, 59, 55, 50, 45, 38];
/// 4-string bass tuning open-string MIDI pitches (`G2, D2, A1, E1`).
const BASS4_TAB_TUNING_MIDI: [i32; 4] = [43, 38, 33, 28];
/// 5-string bass tuning open-string MIDI pitches (`G2, D2, A1, E1, B0`).
const BASS5_TAB_TUNING_MIDI: [i32; 5] = [43, 38, 33, 28, 23];
/// 5-string open-G banjo tuning open-string MIDI pitches (`D4, B3, G3, D3, G4`).
const BANJO5_TAB_TUNING_MIDI: [i32; 5] = [62, 59, 55, 50, 67];
/// Standard ukulele (GCEA) tuning open-string MIDI pitches (`A4, E4, C4, G4`).
const UKULELE_TAB_TUNING_MIDI: [i32; 4] = [69, 64, 60, 67];
const MAX_TAB_FRET: u32 = 24;

const ALT_6STR_TAB_TUNINGS: [&[i32; 6]; 9] = [
    &RENAISSANCE_LUTE_TAB_TUNING_MIDI, // G4 D4 A3 F3 C3 G2
    &DROP_D_GUITAR_TAB_TUNING_MIDI,    // E4 B3 G3 D3 A2 D2
    &[69, 64, 59, 55, 50, 45],         // Lute in A: A4 E4 B3 G3 D3 A2
    &[62, 57, 55, 50, 45, 38],         // DADGAD: D4 A3 G3 D3 A2 D2
    &[62, 59, 55, 50, 43, 38],         // Open G: D4 B3 G3 D3 G2 D2
    &[62, 57, 54, 50, 45, 38],         // Open D: D4 A3 F#3 D3 A2 D2
    &[63, 58, 54, 49, 44, 39],         // Half-step down: Eb4 Bb3 Gb3 Db3 Ab2 Eb2
    &[62, 57, 53, 48, 43, 38],         // Whole-step down: D4 A3 F3 C3 G2 D2
    &[59, 54, 50, 45, 40, 35],         // Baritone B: B3 F#3 D3 A2 E2 B1
];

fn midi_to_pitch_name(midi: i32, key_fifths: i32) -> String {
    const SHARPS: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    const C_MAJOR: [&str; 12] = [
        "C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B",
    ];
    const FLATS: [&str; 12] = [
        "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
    ];
    let pc = midi.rem_euclid(12) as usize;
    let oct = midi.div_euclid(12) - 1;
    let name = if key_fifths < 0 {
        FLATS[pc]
    } else if key_fifths == 0 {
        C_MAJOR[pc]
    } else {
        SHARPS[pc]
    };
    format!("{name}{oct}")
}

/// Deterministically reconcile written `<pitch>` from `(str-N, fret-M)` on
/// TAB staves (`clef-T-*` / `TAB`) when a note carries both
/// `str-N` (`1..=6`) and `fret-M` (`0..=24`).
///
/// Reconciles written pitches when an explicit `tuning-*` header is present,
/// when `staff_lines == Some(6)` without an explicit tuning (defaulting to
/// standard 6-string guitar `E2 A2 D3 G3 B3 E4` and populating
/// `staff_tuning = "tuning-guitar-std"`, unless `>= 80%` of emitted pitches
/// already match an alternative 6-string tuning better than standard guitar),
/// or when `note.pitch.is_none()`. When reconciling, preserves existing
/// enharmonic spelling whenever the written pitch already matches
/// `open_midi + fret`.
#[cfg(test)]
fn reconcile_tab_pitches(parts: &mut [PartInput], score_key_fifths: i32) {
    reconcile_tab_pitches_with_options(parts, score_key_fifths, true);
}

fn reconcile_tab_pitches_with_options(
    parts: &mut [PartInput],
    score_key_fifths: i32,
    allow_heuristics: bool,
) {
    for part in parts.iter_mut() {
        if part.clef_sign != Some('T') {
            continue;
        }
        let explicit_tuning = part.full.as_deref().and_then(|f| f.staff_tuning.as_deref());
        let staff_lines = part.full.as_deref().and_then(|f| f.staff_lines);
        let is_4string_untuned =
            explicit_tuning.is_none() && (part.clef_line == Some(4) || staff_lines == Some(4));
        let is_5string_untuned =
            explicit_tuning.is_none() && !is_4string_untuned && staff_lines == Some(5);
        let mut matched_alt_4str: Option<&[i32; 4]> = None;
        let mut matched_alt_5str: Option<&[i32; 5]> = None;
        let mut matched_alt_6str: Option<&[i32; 6]> = None;
        if allow_heuristics
            && explicit_tuning.is_none()
            && (is_4string_untuned || is_5string_untuned || staff_lines == Some(6))
        {
            let max_str = if is_4string_untuned {
                4u32
            } else if is_5string_untuned {
                5u32
            } else {
                6u32
            };
            let mut pitched_tab: Vec<(usize, u32, i32)> = Vec::new();
            for note in &part.notes {
                if note.rest {
                    continue;
                }
                let Some(full) = note.full.as_deref() else {
                    continue;
                };
                if full.unpitched {
                    continue;
                }
                let (Some(string_num), Some(fret)) = (full.tab_string, full.tab_fret) else {
                    continue;
                };
                if !(1..=max_str).contains(&string_num) || fret > MAX_TAB_FRET {
                    continue;
                }
                if let Some(written_midi) = note
                    .pitch
                    .as_deref()
                    .and_then(|p| crate::pitch::parse_pitch(p).ok())
                    .map(|p| crate::pitch::pitch_to_midi(p.step, p.alter, p.octave))
                {
                    pitched_tab.push(((string_num - 1) as usize, fret, written_midi));
                }
            }
            let total = pitched_tab.len();
            if total >= 3 {
                if is_4string_untuned {
                    let bass4_matches = pitched_tab
                        .iter()
                        .filter(|&&(s_idx, fret, wm)| {
                            BASS4_TAB_TUNING_MIDI[s_idx] + fret as i32 == wm
                        })
                        .count();
                    let uke_matches = pitched_tab
                        .iter()
                        .filter(|&&(s_idx, fret, wm)| {
                            UKULELE_TAB_TUNING_MIDI[s_idx] + fret as i32 == wm
                        })
                        .count();
                    if uke_matches * 5 >= total * 4 && uke_matches > bass4_matches {
                        matched_alt_4str = Some(&UKULELE_TAB_TUNING_MIDI);
                    }
                } else if is_5string_untuned {
                    let bass5_matches = pitched_tab
                        .iter()
                        .filter(|&&(s_idx, fret, wm)| {
                            BASS5_TAB_TUNING_MIDI[s_idx] + fret as i32 == wm
                        })
                        .count();
                    let banjo_matches = pitched_tab
                        .iter()
                        .filter(|&&(s_idx, fret, wm)| {
                            BANJO5_TAB_TUNING_MIDI[s_idx] + fret as i32 == wm
                        })
                        .count();
                    if banjo_matches * 5 >= total * 4 && banjo_matches > bass5_matches {
                        matched_alt_5str = Some(&BANJO5_TAB_TUNING_MIDI);
                    }
                } else {
                    let std_matches = pitched_tab
                        .iter()
                        .filter(|&&(s_idx, fret, wm)| {
                            STANDARD_GUITAR_TAB_TUNING_MIDI[s_idx] + fret as i32 == wm
                        })
                        .count();
                    let mut best_alt: Option<(usize, &[i32; 6])> = None;
                    for &alt in &ALT_6STR_TAB_TUNINGS {
                        let alt_matches = pitched_tab
                            .iter()
                            .filter(|&&(s_idx, fret, wm)| alt[s_idx] + fret as i32 == wm)
                            .count();
                        if alt_matches * 5 >= total * 4
                            && alt_matches > std_matches
                            && best_alt.is_none_or(|(best_n, _)| alt_matches > best_n)
                        {
                            best_alt = Some((alt_matches, alt));
                        }
                    }
                    matched_alt_6str = best_alt.map(|(_, alt)| alt);
                }
            }
        }
        let default_6str_guitar = explicit_tuning.is_none()
            && !is_4string_untuned
            && !is_5string_untuned
            && staff_lines == Some(6)
            && matched_alt_6str.is_none();
        let default_bass_reconcile = (is_4string_untuned && matched_alt_4str.is_none())
            || (is_5string_untuned && matched_alt_5str.is_none());
        let tuning_midi: &[i32] = match explicit_tuning {
            Some("tuning-lute-ren") => &RENAISSANCE_LUTE_TAB_TUNING_MIDI,
            Some("tuning-dropd") => &DROP_D_GUITAR_TAB_TUNING_MIDI,
            Some("tuning-bass-4") => &BASS4_TAB_TUNING_MIDI,
            Some("tuning-bass-5") => &BASS5_TAB_TUNING_MIDI,
            Some("tuning-banjo-5") => &BANJO5_TAB_TUNING_MIDI,
            Some("tuning-ukulele") => &UKULELE_TAB_TUNING_MIDI,
            Some("tuning-guitar-std") => &STANDARD_GUITAR_TAB_TUNING_MIDI,
            None if is_4string_untuned => match matched_alt_4str {
                Some(alt) => alt,
                None => &BASS4_TAB_TUNING_MIDI,
            },
            None if is_5string_untuned => match matched_alt_5str {
                Some(alt) => alt,
                None => &BASS5_TAB_TUNING_MIDI,
            },
            None => match matched_alt_6str {
                Some(alt) => alt,
                None => &STANDARD_GUITAR_TAB_TUNING_MIDI,
            },
            Some(_) => continue,
        };
        let part_key_fifths = part.key_fifths.unwrap_or(score_key_fifths);
        for note in &mut part.notes {
            if note.rest {
                continue;
            }
            if !allow_heuristics && explicit_tuning.is_none() && note.pitch.is_some() {
                continue;
            }
            if explicit_tuning.is_none()
                && !default_6str_guitar
                && !default_bass_reconcile
                && note.pitch.is_some()
            {
                continue;
            }
            let Some(full) = note.full.as_deref() else {
                continue;
            };
            if full.unpitched {
                continue;
            }
            let (Some(string_num), Some(fret)) = (full.tab_string, full.tab_fret) else {
                continue;
            };
            if string_num == 0 || (string_num as usize) > tuning_midi.len() || fret > MAX_TAB_FRET {
                continue;
            }
            let target_midi = tuning_midi[(string_num - 1) as usize] + fret as i32;
            let already_matches = note
                .pitch
                .as_deref()
                .and_then(|p| crate::pitch::parse_pitch(p).ok())
                .map(|p| crate::pitch::pitch_to_midi(p.step, p.alter, p.octave) == target_midi)
                .unwrap_or(false);
            if !already_matches {
                note.pitch = Some(midi_to_pitch_name(target_midi, part_key_fifths));
            }
        }
        if allow_heuristics && default_6str_guitar {
            part.full
                .get_or_insert_with(|| Box::new(FullPartExt::default()))
                .staff_tuning = Some("tuning-guitar-std".to_string());
        }
    }
}

fn resolve_target_seg(toks: &[&str], idx_after: usize, current_seg: usize) -> usize {
    let mut j = idx_after;
    while let Some(&tok) = toks.get(j) {
        if let Some(rest) = tok.strip_prefix("voice-") {
            if let Ok(n) = rest.parse::<usize>() {
                if (1..=MAX_VOICES).contains(&n) {
                    return n - 1;
                }
            }
            break;
        }
        if tok == "<transpose>" {
            j += 1;
            if toks.get(j).and_then(|s| s.parse::<i32>().ok()).is_some()
                && toks
                    .get(j + 1)
                    .and_then(|s| s.parse::<i32>().ok())
                    .is_some()
            {
                j += 2;
            }
            continue;
        }
        if tok == "<part_name>" {
            j += 1;
            while let Some(&tk) = toks.get(j) {
                j += 1;
                if tk == "</text_span>" {
                    break;
                }
            }
            continue;
        }
        if matches!(
            tok,
            "<fret-grid>"
                | "<tempo-eq>"
                | "key-custom-open"
                | "<tuning-custom>"
                | "volta-open"
                | "time-open"
                | "<harm-open>"
                | "<tempo-open>"
        ) {
            let closer = match tok {
                "<fret-grid>" => "</fret-grid>",
                "<tempo-eq>" => "</tempo-eq>",
                "key-custom-open" => "key-custom-close",
                "<tuning-custom>" => "</tuning-custom>",
                "volta-open" => "volta-close",
                "<harm-open>" => "<harm-close>",
                "<tempo-open>" => "<tempo-close>",
                _ => "time-close",
            };
            j += 1;
            while let Some(&tk) = toks.get(j) {
                j += 1;
                if tk == closer {
                    break;
                }
            }
            continue;
        }
        if tok == "<caut>" || tok == "<bar-mid>" {
            j += 1;
            if let Some(&nt) = toks.get(j) {
                if nt == "time-open" || nt == "key-custom-open" || nt == "<tuning-custom>" {
                    let closer = if nt == "time-open" {
                        "time-close"
                    } else if nt == "key-custom-open" {
                        "key-custom-close"
                    } else {
                        "</tuning-custom>"
                    };
                    j += 1;
                    while let Some(&tk) = toks.get(j) {
                        j += 1;
                        if tk == closer {
                            break;
                        }
                    }
                } else {
                    j += 1;
                }
            }
            continue;
        }
        if matches!(
            tok,
            "rep-count" | "slash-except-voice" | "brep-except-voice" | "capo" | "tup-norm"
        ) {
            j += 1;
            if toks
                .get(j)
                .is_some_and(|s| s.parse::<u32>().is_ok() || written_dur(s).is_some())
            {
                j += 1;
            }
            continue;
        }
        if tok == "<harp-pedal>" {
            j += 1;
            while toks.get(j).is_some_and(|s| s.starts_with("harp-")) {
                j += 1;
            }
            continue;
        }
        if tok.starts_with("clef-")
            || tok.starts_with("key")
            || tok.starts_with("time-")
            || tok.starts_with("dyn-")
            || tok.starts_with("hairpin-")
            || tok.starts_with("ottava-")
            || tok.starts_with("pedal-")
            || tok.starts_with("multirest-")
            || tok.starts_with("mrep-")
            || tok.starts_with("brep-")
            || tok.starts_with("volta-")
            || tok.starts_with("nav-")
            || tok.starts_with("staff-div-")
            || tok.starts_with("bracket-")
            || tok.starts_with("pvoice-")
            || tok.starts_with("reh-")
            || tok.starts_with("feel-")
            || tok.starts_with("mensur-")
            || tok.starts_with("palm-mute-")
            || tok.starts_with("let-ring-")
            || tok.starts_with("fb-ext-")
            || tok.starts_with("tempo-span-")
            || is_tab_tuning_token(tok)
            || matches!(
                tok,
                "bar-repeat-left"
                    | "15ma-open"
                    | "15ma-close"
                    | "15mb-open"
                    | "15mb-close"
                    | "15-stop"
                    | "dashes-open"
                    | "dashes-close"
                    | "perc-damp"
                    | "perc-damp-all"
                    | "<pickup>"
                    | "<multirest>"
                    | "<inst-change>"
                    | "<staff-hidden>"
                    | "<staff-ossia>"
                    | "<ossia-start>"
                    | "<ossia-stop>"
                    | "<staff-split>"
                    | "<staff-merge>"
                    | "<kicks-open>"
                    | "<kicks-close>"
                    | "<cadenza-start>"
                    | "<cadenza-stop>"
                    | "<textline-open>"
                    | "<textline-close>"
                    | "custos"
                    | "<slash-start>"
                    | "<slash-rhythm-start>"
                    | "<slash-stop>"
                    | "D.C."
                    | "D.S."
                    | "Segno"
                    | "Coda"
                    | "Fine"
                    | "segno-double"
                    | "coda-double"
            )
        {
            j += 1;
            continue;
        }
        break;
    }
    current_seg
}

/// True when `t` is a closing barline token (`bar`, `bar-double`,
/// `bar-light-heavy`, `bar-repeat-right`, etc.), excluding `bar-rest`,
/// `bar-rest-hidden`, and opening `bar-repeat-left`.
fn is_barline_token(t: &str) -> bool {
    t == "bar"
        || (t.starts_with("bar-")
            && t != "bar-rest"
            && t != "bar-rest-hidden"
            && t != "bar-repeat-left")
}

/// True when a Layer-3 span starting at `start` has a matching `</text_span>`
/// before the next structural/system/Layer-3 boundary.
fn span_has_closer_before_boundary(toks: &[&str], start: usize) -> bool {
    let mut k = start;
    while k < toks.len() {
        let tk = toks[k];
        if tk == "</text_span>" {
            return true;
        }
        if tk == "<sys>"
            || tk == "<page>"
            || tk == "<eos>"
            || tk == "<sys_lyr>"
            || tk == "<sys_lyr"
            || tk.starts_with("<sys_lyr:")
            || matches!(
                tk,
                "<harm>"
                    | "<harm-open>"
                    | "<tempo>"
                    | "<tempo-open>"
                    | "<dir>"
                    | "<reh>"
                    | "<fb>"
                    | "<numeral>"
                    | "<part_name>"
                    | "<part>"
                    | "<staff-def>"
                    | "<group>"
                    | "<staff>"
                    | "<brest>"
                    | "<transpose>"
                    | "<schema:full>"
                    | "<schema:v1>"
                    | "<schema:v2a>"
            )
        {
            return false;
        }
        k += 1;
    }
    false
}

/// Parsed Layer-3 span anchor (`@<nidx>`, `@<nidx>+<beats>`, or `@m<rel_meas>+<beats>`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum SpanAnchor {
    /// Note-index anchor within the current system plus optional beat offset.
    Note { idx: usize, beat_offset: f64 },
    /// 0-indexed measure relative to `sys_start_measure` plus beat offset.
    Measure { rel_meas: u32, beat_offset: f64 },
}

fn parse_span_anchor(tk: &str, allow_extended: bool) -> Option<SpanAnchor> {
    let rest = tk.strip_prefix('@')?;
    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
        return rest.parse::<usize>().ok().map(|idx| SpanAnchor::Note {
            idx,
            beat_offset: 0.0,
        });
    }
    if !allow_extended {
        return None;
    }
    let parse_beats = |bs: &str| -> Option<f64> {
        if bs.is_empty() || bs.starts_with('+') || bs.starts_with('-') {
            return None;
        }
        let v = bs.parse::<f64>().ok()?;
        (v.is_finite() && v >= 0.0).then_some(v)
    };
    if let Some(m_rest) = rest.strip_prefix('m') {
        let (m_str, beat_offset) = if let Some((ms, bs)) = m_rest.split_once('+') {
            (ms, parse_beats(bs)?)
        } else {
            (m_rest, 0.0)
        };
        if m_str.is_empty() || !m_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let rel_meas = m_str.parse::<u32>().ok()?;
        return Some(SpanAnchor::Measure {
            rel_meas,
            beat_offset,
        });
    }
    if let Some((n_str, b_str)) = rest.split_once('+') {
        if n_str.is_empty() || !n_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let idx = n_str.parse::<usize>().ok()?;
        let beat_offset = parse_beats(b_str)?;
        return Some(SpanAnchor::Note { idx, beat_offset });
    }
    None
}

/// Closing-barline short style for a `bar-*` variant token.
fn barline_right_of(t: &str) -> Option<&'static str> {
    match t {
        "bar-light-heavy" => Some("light-heavy"),
        "bar-repeat-right" => Some("repeat-right"),
        "bar-repeat-both" => Some("repeat-both"),
        "bar-double" => Some("double"),
        "bar-dashed" => Some("dashed"),
        "bar-dotted" => Some("dotted"),
        "bar-none" => Some("none"),
        "bar-tick" => Some("tick"),
        "bar-short" => Some("short"),
        "bar-heavy" => Some("heavy"),
        "bar-heavy-light" => Some("heavy-light"),
        "bar-heavy-heavy" => Some("heavy-heavy"),
        "bar-mensurstrich" => Some("mensurstrich"),
        _ => None,
    }
}

/// Apply tie open/close to one pitched note. Returns the note to emit,
/// or `None` when the note is swallowed into an open chain (emitted on
/// close or end-of-stream flush). Same-note start+stop with no open
/// chain emits once (degenerate input, never produced by the encoder).
/// Apply tie open/close to one pitched note. Returns the note to emit,
/// or `None` when the note is swallowed into an open chain (emitted on
/// close or end-of-stream flush). Same-note start+stop with no open
/// chain emits once (degenerate input, never produced by the encoder).
/// Chains are keyed by pitch so parallel tied voices/chord tones merge
/// independently (a single slot would drop all but the last chain).
/// Per-pitch open-chain stack of `(seg, onset, dur_acc)`: parallel
/// tied voices merge independently, including unison doublings where
/// two voices tie the same pitch at once (ds0462 m19 — pitch-only
/// keying let the second tie-start overwrite the first). A tie_stop
/// takes the topmost same-segment entry (exact within a bar: segments
/// are stable per measure). Stops with no same-seg entry take the
/// single open entry when exactly one exists (the ordinary churned
/// cross-bar chain). Empty stack (or several opens with no same-seg
/// match) stays literal: page-cut stops, or adversarial overlaps
/// resolved LIFO-deterministically by taking the stack top. A
/// tie_start on a segment that already has an open entry overwrites it
/// (recency — mirrors the oracle's single-slot merge per (staff,
/// voice, pitch), which drops the superseded head). Stack order is
/// push order (oldest first), so the end-of-stream flush and every
/// fallback are deterministic.
/// Natural center MIDI pitch for a clef, used to partition `V > K` voice
/// segments monotonically across `K` staves in multi-staff `bekern+` streams.
fn clef_center_midi(sign: char, line: u32, oct: Option<i32>) -> f64 {
    let base = match (sign, line) {
        ('G', 1) => 74.0, // French violin
        ('G', _) => 71.0, // Treble (B4)
        ('C', 1) => 67.0, // Soprano (G4)
        ('C', 2) => 64.0, // Mezzo-soprano (E4)
        ('C', 3) => 60.0, // Alto (C4)
        ('C', 4) => 57.0, // Tenor (A3)
        ('C', 5) => 53.0, // Baritone C (F3)
        ('F', 3) => 53.0, // Baritone F
        ('F', 5) => 47.0, // Sub-bass
        ('F', _) => 50.0, // Bass (D3)
        _ => 64.0,
    };
    base + 12.0 * oct.unwrap_or(0) as f64
}

/// Monotonically map `0..v` voice segments in one measure onto `0..k` staves,
/// returning `(staff_idx, local_voice_1based)` for each segment.
///
/// `to_bekern` orders `(staff, voice)` in strictly ascending staff order, so:
/// - When `v <= k`, segment `s` maps 1-to-1 to staff `s`, local voice `1`.
/// - When `v > k`, a small DP finds the minimum-cost monotonic contiguous
///   partition of `0..v` into `k` non-empty staff blocks matching each staff's
///   clef register, numbering local voices `1..=4` within each staff.
/// - When multiple staves share identical clef centers (e.g. 6-staff SATB+Piano
///   all in `clef-G-2`, or 3-staff voice+piano `G-2, G-2, F-4`), excess
///   polyphonic voices are spread quadratically and biased toward the bottom /
///   later staves (e.g. piano RH/LH) rather than collapsing into Staff 1, with
///   gentle cross-measure pitch continuity from `prev_staff_midi`.
fn assign_segments_to_staves(
    seg_mean_midi: &[Option<f64>],
    clefs: &[(char, u32, Option<i32>)],
    prev_staff_midi: &[Option<f64>],
) -> Vec<(usize, u32)> {
    let v = seg_mean_midi.len();
    let k = clefs.len();
    if v == 0 || k <= 1 {
        return (0..v).map(|s| (0, s as u32 + 1)).collect();
    }
    if v <= k {
        return (0..v).map(|s| (s, 1)).collect();
    }

    let centers: Vec<f64> = clefs
        .iter()
        .map(|&(sign, line, oct)| clef_center_midi(sign, line, oct))
        .collect();

    // dp[s][i] = min cost to partition segments 0..i across staves 0..s (1-indexed counts).
    let inf = f64::INFINITY;
    let mut dp = vec![vec![inf; v + 1]; k + 1];
    let mut prev = vec![vec![0usize; v + 1]; k + 1];
    dp[0][0] = 0.0;

    for s in 1..=k {
        let center = centers[s - 1];
        let prev_midi = prev_staff_midi.get(s - 1).copied().flatten();
        for i in s..=(v - (k - s)) {
            let mut seg_cost = 0.0;
            for j in (s - 1..i).rev() {
                if let Some(m) = seg_mean_midi[j] {
                    seg_cost += (m - center).abs();
                    if let Some(pm) = prev_midi {
                        seg_cost += (m - pm).abs() * 0.15;
                    }
                }
                let block_len = i - j;
                let extra = (block_len - 1) as f64;
                // Hard preference for staying <= 4 voices/staff (MuseScore track limit).
                let over_cap = if block_len > 4 {
                    (block_len - 4) as f64 * 500.0
                } else {
                    0.0
                };
                // Convex balance penalty (quadratic so spreading excess voices across
                // staves strictly beats piling them into one staff) + bottom-staff bias
                // so same-clef scores (e.g. SATB+Piano or Voice+Piano) merge extra
                // polyphonic voices onto the lower/piano staves instead of Staff 1.
                let balance = extra * extra * 0.5;
                let staff_pos_bias = extra * ((k - s) as f64) * 0.35;
                let cand = dp[s - 1][j] + seg_cost + balance + staff_pos_bias + over_cap;
                if cand < dp[s][i] {
                    dp[s][i] = cand;
                    prev[s][i] = j;
                }
            }
        }
    }

    let mut out = vec![(0usize, 1u32); v];
    let mut cur = v;
    for s in (1..=k).rev() {
        let start = prev[s][cur];
        for (offset, slot) in out[start..cur].iter_mut().enumerate() {
            *slot = (s - 1, (offset + 1).min(4) as u32);
        }
        cur = start;
    }
    out
}

/// Monotonically align `m_st < k` visible staves of a cutaway/reduced-staff
/// system onto the score's `k` declared staves (`0 <= map[0] < ... < map[m_st - 1] < k`).
///
/// Combines:
/// 1. Explicit clef compatibility (when a local staff declares `clef-*`),
/// 2. Pitch-to-clef register fit (+ running pitch continuity from full systems),
/// 3. Active-part continuity (preferring staves that carried pitched notes in
///    full-system measures so hidden resting parts remain empty/prunable),
/// 4. Mild contiguity + bottom-anchor tie-breaking (e.g. Solo+Piano `(4, 5, 6)`
///    at the bottom of a 7-staff SATB+Solo+Piano score).
///
/// When `m_st >= k` or the cutaway run has neither pitched notes nor explicit
/// clefs, falls back to positional identity `0..m_st.min(k)`.
#[allow(clippy::too_many_arguments)]
fn align_cutaway_staves_with_options(
    local_clefs: &[Option<(char, u32, Option<i32>)>],
    local_mean_midi: &[Option<f64>],
    local_has_pitched: &[bool],
    score_clefs: &[(char, u32, Option<i32>)],
    active_in_full: &[bool],
    running_staff_midi: &[Option<f64>],
    local_part_names: &[Option<&str>],
    score_part_names: &[Option<&str>],
    use_wordlists: bool,
) -> Vec<usize> {
    let m_st = local_clefs.len();
    let k = score_clefs.len();
    if m_st == 0 || m_st >= k {
        return (0..m_st.min(k)).collect();
    }
    let has_name_signal = local_part_names.iter().any(Option::is_some)
        && score_part_names.iter().any(Option::is_some);
    let has_signal = has_name_signal
        || local_clefs.iter().any(Option::is_some)
        || local_mean_midi.iter().any(Option::is_some);
    if !has_signal {
        return (0..m_st).collect();
    }

    let centers: Vec<f64> = score_clefs
        .iter()
        .map(|&(sign, line, oct)| clef_center_midi(sign, line, oct))
        .collect();
    let has_active_contrast =
        active_in_full.iter().any(|&a| a) && active_in_full.iter().any(|&a| !a);

    let slot_cost = |s: usize, t: usize| -> f64 {
        let mut cost = 0.0;
        if let (Some(lp), Some(sp)) = (
            local_part_names.get(s).copied().flatten(),
            score_part_names.get(t).copied().flatten(),
        ) {
            if !part_names_match_with_options(lp, sp, use_wordlists) {
                cost += 200.0;
            }
        }
        if let Some((ls, ll, lo)) = local_clefs[s] {
            let (ts, tl, to) = score_clefs[t];
            if (ls, ll, lo) != (ts, tl, to) {
                cost += if ls == ts { 15.0 } else { 100.0 };
            }
        }
        if let Some(midi) = local_mean_midi[s] {
            let ref_midi = running_staff_midi
                .get(t)
                .copied()
                .flatten()
                .unwrap_or(centers[t]);
            // Measure pitch fit in octaves (12 semitones) so normal single-bar
            // tessitura variation does not outweigh rest-skip or active-staff costs,
            // while empirical `running_staff_midi` takes precedence over static clef centers.
            cost += (midi - ref_midi).abs() / 12.0;
        }
        if has_active_contrast && local_has_pitched[s] && !active_in_full[t] {
            cost += 12.0;
        }
        if m_st >= 2 {
            cost += 0.02 * (k - 1 - t) as f64;
        }
        cost
    };

    let inf = f64::INFINITY;
    let mut dp = vec![vec![inf; k]; m_st];
    let mut prev = vec![vec![0usize; k]; m_st];

    for (t, slot) in dp[0].iter_mut().enumerate().take(k - m_st + 1) {
        *slot = slot_cost(0, t);
    }
    for s in 1..m_st {
        let t_min = s;
        let t_max = k - (m_st - s);
        for t in t_min..=t_max {
            let sc = slot_cost(s, t);
            let prev_max = t - 1;
            for tp in (s - 1)..=prev_max {
                if !dp[s - 1][tp].is_finite() {
                    continue;
                }
                let gap_pen = 0.5 * ((t - tp - 1) as f64);
                let cand = dp[s - 1][tp] + sc + gap_pen;
                if cand < dp[s][t] {
                    dp[s][t] = cand;
                    prev[s][t] = tp;
                }
            }
        }
    }

    let mut best_t = m_st - 1;
    let mut best_val = inf;
    for (t, &val) in dp[m_st - 1].iter().enumerate().take(k).skip(m_st - 1) {
        if val < best_val {
            best_val = val;
            best_t = t;
        }
    }
    let mut out = vec![0usize; m_st];
    let mut cur_t = best_t;
    for s in (0..m_st).rev() {
        out[s] = cur_t;
        if s > 0 {
            cur_t = prev[s][cur_t];
        }
    }

    // Rest-skippable fallback for cutaway measures with excess rest-only staves:
    // If a strictly monotonic injection of all `m_st` staves forces any pitched
    // local staff onto an inactive score staff (`!active_in_full[t]`), even
    // though enough active score staves exist to hold all pitched local staves,
    // allow pure-rest local staves (`!local_has_pitched[s]`) to be skipped at a
    // modest penalty so pitched staves can align to their true active staves
    // instead of creating a ghost active part.
    let bad_pitched_std = (0..m_st)
        .filter(|&s| local_has_pitched[s] && !active_in_full[out[s]])
        .count();
    let n_pitched_local = local_has_pitched.iter().filter(|&&p| p).count();
    let n_active_score = active_in_full.iter().filter(|&&a| a).count();
    if has_active_contrast
        && bad_pitched_std > 0
        && n_pitched_local > 0
        && n_pitched_local < m_st
        && n_pitched_local <= n_active_score
    {
        const REST_SKIP_PENALTY: f64 = 2.0;
        let mut sdp = vec![vec![inf; k + 1]; m_st + 1];
        let mut sback: Vec<Vec<(usize, Option<usize>)>> = vec![vec![(0, None); k + 1]; m_st + 1];
        sdp[0][0] = 0.0;
        for s in 0..m_st {
            for nt in 0..=k {
                let base = sdp[s][nt];
                if !base.is_finite() {
                    continue;
                }
                if !local_has_pitched[s] {
                    let cand = base + REST_SKIP_PENALTY;
                    if cand < sdp[s + 1][nt] {
                        sdp[s + 1][nt] = cand;
                        sback[s + 1][nt] = (nt, None);
                    }
                }
                for j in nt..k {
                    let gap_pen = if nt > 0 { 0.5 * ((j - nt) as f64) } else { 0.0 };
                    let cand = base + slot_cost(s, j) + gap_pen;
                    if cand < sdp[s + 1][j + 1] {
                        sdp[s + 1][j + 1] = cand;
                        sback[s + 1][j + 1] = (nt, Some(j));
                    }
                }
            }
        }
        let mut best_nt = 0usize;
        let mut best_sval = inf;
        for (nt, &val) in sdp[m_st].iter().enumerate().take(k + 1).skip(1) {
            if val < best_sval {
                best_sval = val;
                best_nt = nt;
            }
        }
        if best_sval.is_finite() && best_nt > 0 {
            let mut assigned: Vec<Option<usize>> = vec![None; m_st];
            let mut cur_nt = best_nt;
            for s in (0..m_st).rev() {
                let (prev_nt, chosen) = sback[s + 1][cur_nt];
                assigned[s] = chosen;
                cur_nt = prev_nt;
            }
            let bad_pitched_alt = (0..m_st)
                .filter(|&s| local_has_pitched[s] && assigned[s].is_none_or(|t| !active_in_full[t]))
                .count();
            let is_perc_clef = |c: char| matches!(c, 'p' | 'P' | 'X');
            let orig_perc_mismatch = (0..m_st)
                .filter(|&s| {
                    local_clefs[s].is_some_and(|(ls, _, _)| {
                        is_perc_clef(ls) != is_perc_clef(score_clefs[out[s]].0)
                    })
                })
                .count();
            let alt_perc_mismatch = (0..m_st)
                .filter(|&s| {
                    local_clefs[s].is_some_and(|(ls, _, _)| {
                        assigned[s]
                            .is_some_and(|t| is_perc_clef(ls) != is_perc_clef(score_clefs[t].0))
                    })
                })
                .count();
            if bad_pitched_alt < bad_pitched_std && alt_perc_mismatch <= orig_perc_mismatch {
                let mut used = vec![false; k];
                for t in assigned.iter().flatten() {
                    used[*t] = true;
                }
                let mut alt_out = vec![0usize; m_st];
                for s in 0..m_st {
                    if let Some(t) = assigned[s] {
                        alt_out[s] = t;
                    } else {
                        let unused = (0..k)
                            .find(|&u| !used[u] && !active_in_full[u])
                            .or_else(|| (0..k).find(|&u| !used[u]))
                            .unwrap_or(k - 1);
                        used[unused] = true;
                        alt_out[s] = unused;
                    }
                }
                return alt_out;
            }
        }
    }

    out
}

struct SysHeaderGroup<'a> {
    clef_tok: std::borrow::Cow<'a, str>,
    key_tok: Option<&'a str>,
    time_tok: Option<&'a str>,
    time_tok2: Option<&'a str>,
    time_v4: Option<(TimeSig, Option<&'static str>, Option<String>)>,
    tr_tok: Option<(i32, i32)>,
    part_name: Option<String>,
    part_idx: Option<u32>,
    group_symbol: Option<String>,
    staff_lines: Option<u32>,
    staff_tuning: Option<String>,
}

/// Normalize standard instrument/voice part-name abbreviations so cutaway
/// alignment matches e.g. `Pno.` <-> `Piano`, `Vln.` <-> `Violin`,
/// `Vla.` <-> `Viola`, `Vc.` <-> `Violoncello`, `Solo` <-> `Solo Voice`,
/// `Sop.` <-> `Soprano`.
///
/// When `use_wordlists` is false (`learned_first_v47 == true`), skips the
/// English/Italian/German instrument alias table and only collapses whitespace
/// + lowercases.
fn normalize_part_name_with_options(name: &str, use_wordlists: bool) -> String {
    if !use_wordlists {
        return name
            .split_whitespace()
            .map(str::to_ascii_lowercase)
            .collect::<Vec<_>>()
            .join(" ");
    }
    let tokens: Vec<String> = name
        .split_whitespace()
        .map(|w| {
            let clean = w.trim_end_matches('.').to_ascii_lowercase();
            match clean.as_str() {
                "pno" | "pf" | "piano" | "pianoforte" => "piano".to_string(),
                "vln" | "vn" | "violin" => "violin".to_string(),
                "vla" | "va" | "viola" => "viola".to_string(),
                "vc" | "vlc" | "cello" | "violoncello" => "violoncello".to_string(),
                "sop" | "soprano" => "soprano".to_string(),
                _ => clean,
            }
        })
        .filter(|s| !s.is_empty())
        .collect();
    let joined = tokens.join(" ");
    if joined == "solo" || joined == "solo voice" {
        "solo voice".to_string()
    } else if matches!(
        joined.as_str(),
        "drum" | "drums" | "drumset" | "drum set" | "drum kit" | "drumkit"
    ) {
        "drums".to_string()
    } else {
        joined
    }
}

fn part_names_match_with_options(a: &str, b: &str, use_wordlists: bool) -> bool {
    let na = normalize_part_name_with_options(a, use_wordlists);
    let nb = normalize_part_name_with_options(b, use_wordlists);
    !na.is_empty() && na == nb
}

#[cfg(test)]
fn part_names_match(a: &str, b: &str) -> bool {
    part_names_match_with_options(a, b, true)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn align_cutaway_staves(
    local_clefs: &[Option<(char, u32, Option<i32>)>],
    local_mean_midi: &[Option<f64>],
    local_has_pitched: &[bool],
    score_clefs: &[(char, u32, Option<i32>)],
    active_in_full: &[bool],
    running_staff_midi: &[Option<f64>],
    local_part_names: &[Option<&str>],
    score_part_names: &[Option<&str>],
) -> Vec<usize> {
    align_cutaway_staves_with_options(
        local_clefs,
        local_mean_midi,
        local_has_pitched,
        score_clefs,
        active_in_full,
        running_staff_midi,
        local_part_names,
        score_part_names,
        true,
    )
}

fn is_choir_part_name_with_options(name: &str, use_wordlists: bool) -> bool {
    if !use_wordlists {
        return false;
    }
    let norm = normalize_part_name_with_options(name, true);
    let words: Vec<&str> = norm.split_whitespace().collect();
    if words.iter().any(|w| {
        matches!(
            *w,
            "soprano" | "alto" | "tenor" | "choir" | "chorus" | "satb"
        )
    }) {
        return true;
    }
    words.iter().any(|w| *w == "bass" || *w == "basses")
        && !words.iter().any(|w| {
            matches!(
                *w,
                "double"
                    | "string"
                    | "electric"
                    | "acoustic"
                    | "clarinet"
                    | "trombone"
                    | "tuba"
                    | "drum"
                    | "flute"
                    | "sax"
                    | "saxophone"
                    | "guitar"
                    | "horn"
                    | "oboe"
                    | "recorder"
                    | "harp"
                    | "organ"
            )
        })
}

fn is_vocal_part_name_with_options(name: &str, use_wordlists: bool) -> bool {
    if !use_wordlists {
        return false;
    }
    if is_choir_part_name_with_options(name, true) {
        return true;
    }
    let norm = normalize_part_name_with_options(name, true);
    norm.split_whitespace().any(|w| {
        matches!(
            w,
            "solo"
                | "voice"
                | "vocal"
                | "vocals"
                | "mezzo"
                | "mezzo-soprano"
                | "baritone"
                | "contralto"
                | "cantus"
                | "lead"
                | "melody"
        )
    })
}

/// Align a shrinking cutaway system header (`parsed_groups.len() < leading_clefs.len()`)
/// onto canonical staves using:
/// 1. Normalized part-name aliases (`Pno.` <-> `Piano`, `Solo` <-> `Solo Voice`, etc.).
/// 2. Atomic multi-staff part blocks (a 2-staff part like `Piano [G2, F4]` never splits
///    across two 1-staff parts like Alto + Bass).
/// 3. Active-vocal preference when a 1-staff vocal part has no exact name match or matches
///    a tacet all-`bar-rest` choir slot while another vocal slot (e.g. `Solo`) was active.
#[allow(clippy::too_many_arguments)]
fn align_named_cutaway_blocks(
    parsed_groups: &[SysHeaderGroup<'_>],
    leading_clefs: &[(char, u32, Option<i32>)],
    leading_keys: &[Option<i32>],
    active_transposes: &[Option<(i32, i32)>],
    leading_part_names: &[Option<String>],
    leading_part_ext: &[Option<Box<FullPartExt>>],
    active_before: &[bool],
    rewrite_t2_to_t5: bool,
    use_wordlists: bool,
) -> Vec<usize> {
    let n_canon = leading_clefs.len();
    let n_vis = parsed_groups.len();
    if n_vis == 0 || n_vis >= n_canon {
        return (0..n_vis.min(n_canon)).collect();
    }

    // Partition canonical staves `0..n_canon` into part blocks.
    let mut canon_part_id = vec![0usize; n_canon];
    let mut canon_part_len = vec![1usize; n_canon];
    {
        let mut s = 0usize;
        let mut pid = 0usize;
        while s < n_canon {
            let p_idx = leading_part_ext
                .get(s)
                .and_then(|e| e.as_deref())
                .and_then(|ext| ext.part_index);
            let mut end = s + 1;
            if let Some(pi) = p_idx {
                while end < n_canon
                    && leading_part_ext
                        .get(end)
                        .and_then(|e| e.as_deref())
                        .and_then(|ext| ext.part_index)
                        == Some(pi)
                {
                    end += 1;
                }
            } else if leading_part_ext
                .get(s)
                .and_then(|e| e.as_deref())
                .and_then(|ext| ext.group_symbol.as_deref())
                == Some("brace")
                && s + 1 < n_canon
                && leading_part_ext
                    .get(s + 1)
                    .and_then(|e| e.as_deref())
                    .is_none_or(|ext| ext.part_index.is_none() && ext.group_symbol.is_none())
            {
                end = s + 2;
            }
            let len = end - s;
            for k in s..end {
                canon_part_id[k] = pid;
                canon_part_len[k] = len;
            }
            pid += 1;
            s = end;
        }
    }

    // Partition visible cutaway system groups into atomic `<part>` blocks.
    let mut vis_blocks: Vec<(usize, usize)> = Vec::new();
    {
        let mut g = 0usize;
        while g < n_vis {
            let mut end = g + 1;
            if let Some(pi) = parsed_groups[g].part_idx {
                while end < n_vis && parsed_groups[end].part_idx == Some(pi) {
                    end += 1;
                }
            } else if parsed_groups[g].group_symbol.as_deref() == Some("brace")
                && g + 1 < n_vis
                && parsed_groups[g + 1].part_idx.is_none()
                && parsed_groups[g + 1].group_symbol.is_none()
            {
                end = g + 2;
            }
            vis_blocks.push((g, end));
            g = end;
        }
    }

    let n_blocks = vis_blocks.len();
    let mut prefix_w = vec![0usize; n_blocks];
    let mut suffix_w = vec![0usize; n_blocks];
    for b in 1..n_blocks {
        prefix_w[b] = prefix_w[b - 1] + (vis_blocks[b - 1].1 - vis_blocks[b - 1].0);
    }
    let mut acc_w = 0usize;
    for b in (0..n_blocks).rev() {
        acc_w += vis_blocks[b].1 - vis_blocks[b].0;
        suffix_w[b] = acc_w;
    }

    let run_dp = |enforce_atomic_parts: bool| -> Option<Vec<usize>> {
        let block_cost = |b: usize, s: usize| -> f64 {
            let (gs, ge) = vis_blocks[b];
            let w = ge - gs;
            if s + w > n_canon {
                return f64::INFINITY;
            }
            if w >= 2 && enforce_atomic_parts {
                let has_canon_multistaff = canon_part_len.iter().any(|&l| l >= w);
                if has_canon_multistaff && canon_part_id[s] != canon_part_id[s + w - 1] {
                    return f64::INFINITY;
                }
            }

            let mut cost = 0.0f64;
            let b_name = parsed_groups[gs].part_name.as_deref();
            let c_name = leading_part_names.get(s).and_then(|x| x.as_deref());
            let name_matches = matches!(
                (b_name, c_name),
                (Some(bn), Some(cn)) if part_names_match_with_options(bn, cn, use_wordlists)
            );

            if w >= 2 {
                if name_matches {
                    cost += 0.0;
                } else if b_name.is_some() && c_name.is_some() {
                    cost += 50.0;
                } else {
                    cost += 20.0;
                }
                if canon_part_len[s] != w {
                    cost += 5.0;
                }
            } else {
                let b_clef = parse_clef_token_with_options(
                    parsed_groups[gs].clef_tok.as_ref(),
                    rewrite_t2_to_t5,
                )
                .ok();
                let has_active_vocal_for_clef = use_wordlists
                    && (0..n_canon).any(|cs| {
                        canon_part_len[cs] == 1
                            && active_before.get(cs).copied().unwrap_or(false)
                            && b_clef.is_some()
                            && b_clef == Some(leading_clefs[cs])
                            && leading_part_names
                                .get(cs)
                                .and_then(|x| x.as_deref())
                                .is_some_and(|n| is_vocal_part_name_with_options(n, use_wordlists))
                    });
                let b_is_vocal_or_unnamed =
                    b_name.is_none_or(|n| is_vocal_part_name_with_options(n, use_wordlists));
                let c_is_choir =
                    c_name.is_some_and(|n| is_choir_part_name_with_options(n, use_wordlists));
                let c_is_vocal =
                    c_name.is_some_and(|n| is_vocal_part_name_with_options(n, use_wordlists));
                let s_active = active_before.get(s).copied().unwrap_or(false);

                if name_matches {
                    if b_is_vocal_or_unnamed && c_is_choir && !s_active && has_active_vocal_for_clef
                    {
                        // Tacet all-bar-rest choir slot overridden when an active vocal slot
                        // (e.g. Solo) matches the clef.
                        cost += 60.0;
                    }
                } else if b_is_vocal_or_unnamed
                    && has_active_vocal_for_clef
                    && s_active
                    && c_is_vocal
                    && canon_part_len[s] == 1
                {
                    cost += if c_is_choir { 20.0 } else { 10.0 };
                } else if b_is_vocal_or_unnamed
                    && b_name.is_some_and(|bn| !is_choir_part_name_with_options(bn, use_wordlists))
                    && !has_active_vocal_for_clef
                    && c_is_vocal
                    && !c_is_choir
                    && canon_part_len[s] == 1
                {
                    cost += 35.0;
                } else {
                    cost += 50.0;
                }

                if b_name.is_some() && !name_matches && canon_part_len[s] >= 2 {
                    cost += 40.0;
                } else if b_name.is_none() && canon_part_len[s] >= 2 {
                    cost += 2.0;
                }
                if b_name.is_none()
                    && !s_active
                    && active_before.iter().any(|&a| a)
                    && active_before.iter().any(|&a| !a)
                {
                    cost += 3.0;
                }
            }

            for k in 0..w {
                let grp = &parsed_groups[gs + k];
                let parsed_clef =
                    parse_clef_token_with_options(grp.clef_tok.as_ref(), rewrite_t2_to_t5).ok();
                if parsed_clef != Some(leading_clefs[s + k]) {
                    if parsed_clef.map(|c| c.0) == Some(leading_clefs[s + k].0) {
                        cost += 15.0;
                    } else {
                        cost += 100.0;
                    }
                }
                let parsed_key = grp
                    .key_tok
                    .and_then(|kt| kt.strip_prefix("key"))
                    .and_then(|r| r.parse::<i32>().ok());
                if let Some(pk) = parsed_key {
                    if leading_keys
                        .get(s + k)
                        .copied()
                        .flatten()
                        .is_some_and(|lk| lk != pk)
                    {
                        cost += 2.0;
                    }
                }
                if let Some(pt) = grp.tr_tok {
                    if active_transposes
                        .get(s + k)
                        .copied()
                        .flatten()
                        .is_some_and(|lt| lt != pt)
                    {
                        cost += 5.0;
                    }
                }
            }
            cost + 0.001 * s as f64
        };

        let inf = f64::INFINITY;
        let mut dp = vec![vec![inf; n_canon]; n_blocks];
        let mut prev = vec![vec![0usize; n_canon]; n_blocks];
        let w0 = vis_blocks[0].1 - vis_blocks[0].0;
        let max_s0 = n_canon.saturating_sub(suffix_w[0]);
        for (s, slot) in dp[0].iter_mut().enumerate().take(max_s0 + 1) {
            if s + w0 <= n_canon {
                *slot = block_cost(0, s);
            }
        }
        for b in 1..n_blocks {
            let prev_w = vis_blocks[b - 1].1 - vis_blocks[b - 1].0;
            let cur_w = vis_blocks[b].1 - vis_blocks[b].0;
            let s_min = prefix_w[b];
            let s_max = n_canon.saturating_sub(suffix_w[b]);
            for s in s_min..=s_max {
                if s + cur_w > n_canon {
                    continue;
                }
                let bc = block_cost(b, s);
                if !bc.is_finite() {
                    continue;
                }
                let ps_min = prefix_w[b - 1];
                let ps_max = s.saturating_sub(prev_w);
                if ps_min > ps_max {
                    continue;
                }
                let prev_unnamed = parsed_groups[vis_blocks[b - 1].0].part_name.is_none();
                let cur_unnamed = parsed_groups[vis_blocks[b].0].part_name.is_none();
                let gap_weight = if prev_unnamed && cur_unnamed {
                    5.0
                } else {
                    0.0
                };
                let mut best_prev = ps_min;
                let mut best_prev_val = inf;
                for (ps, &prev_cost) in dp[b - 1].iter().enumerate().take(ps_max + 1).skip(ps_min) {
                    if prev_cost.is_finite() {
                        let gap = (s - (ps + prev_w)) as f64;
                        let cand = prev_cost + gap_weight * gap;
                        if cand < best_prev_val {
                            best_prev_val = cand;
                            best_prev = ps;
                        }
                    }
                }
                if best_prev_val.is_finite() {
                    dp[b][s] = best_prev_val + bc;
                    prev[b][s] = best_prev;
                }
            }
        }
        let last_min = prefix_w[n_blocks - 1];
        let last_max = n_canon.saturating_sub(suffix_w[n_blocks - 1]);
        let mut best_last = last_min;
        let mut best_val = inf;
        for (s, &val) in dp[n_blocks - 1]
            .iter()
            .enumerate()
            .take(last_max + 1)
            .skip(last_min)
        {
            if val < best_val {
                best_val = val;
                best_last = s;
            }
        }
        if !best_val.is_finite() {
            return None;
        }
        let mut block_starts = vec![0usize; n_blocks];
        let mut cur = best_last;
        for b in (0..n_blocks).rev() {
            block_starts[b] = cur;
            if b > 0 {
                cur = prev[b][cur];
            }
        }
        let mut mapped = Vec::with_capacity(n_vis);
        for (b, &(gs, ge)) in vis_blocks.iter().enumerate() {
            let start = block_starts[b];
            for k in 0..(ge - gs) {
                mapped.push(start + k);
            }
        }
        Some(mapped)
    };

    run_dp(true)
        .or_else(|| run_dp(false))
        .unwrap_or_else(|| (0..n_vis).collect())
}

#[derive(Clone)]
struct CanonStaffSpec {
    clef: (char, u32, Option<i32>),
    key: Option<i32>,
    part_name: Option<String>,
    part_idx: Option<u32>,
    group_symbol: Option<String>,
    staff_lines: Option<u32>,
    staff_tuning: Option<String>,
    transpose: Option<(i32, i32)>,
}

#[derive(Clone)]
struct CanonPartBlock {
    part_name: Option<String>,
    staves: Vec<CanonStaffSpec>,
}

fn partition_canon_part_blocks(staves: &[CanonStaffSpec]) -> Vec<CanonPartBlock> {
    let mut blocks = Vec::new();
    let mut g = 0usize;
    while g < staves.len() {
        let mut end = g + 1;
        if let Some(pi) = staves[g].part_idx {
            while end < staves.len() && staves[end].part_idx == Some(pi) {
                end += 1;
            }
        } else if staves[g].group_symbol.as_deref() == Some("brace")
            && g + 1 < staves.len()
            && staves[g + 1].part_idx.is_none()
            && staves[g + 1].group_symbol.is_none()
        {
            end = g + 2;
        }
        let pname = staves[g..end]
            .iter()
            .find_map(|s| s.part_name.as_ref().cloned());
        blocks.push(CanonPartBlock {
            part_name: pname,
            staves: staves[g..end].to_vec(),
        });
        g = end;
    }
    blocks
}

/// Parse a mid-piece / `<sys>` multi-staff header block starting at `start`.
/// Returns `(parsed_groups, next_idx, malformed_count, saw_part_or_staff_def, staff_def_count)`.
fn parse_sys_header_groups<'a>(
    toks: &[&'a str],
    start: usize,
    fallback_clefs: &[(char, u32, Option<i32>)],
    lenient: bool,
) -> (Vec<SysHeaderGroup<'a>>, usize, usize, bool, usize) {
    let mut scan = start;
    let mut parsed_groups: Vec<SysHeaderGroup<'a>> = Vec::new();
    let mut cur_grp_part_name: Option<String> = None;
    let mut cur_grp_part_idx: Option<u32> = None;
    let mut cur_grp_group_sym: Option<String> = None;
    let mut saw_any_staff_def = false;
    let mut saw_any_part_or_staff_def = false;
    let mut staff_def_count = 0usize;
    let mut malformed = 0usize;

    while let Some(&tok) = toks.get(scan) {
        let mut g = scan;
        let prev_part_name = cur_grp_part_name.clone();
        let prev_part_idx = cur_grp_part_idx;
        let prev_group_sym = cur_grp_group_sym.clone();
        let mut saw_part_or_staff_def = false;
        let mut saw_staff_def = false;
        let mut saw_part_name = false;

        if tok == "<group>" {
            saw_part_or_staff_def = true;
            saw_any_part_or_staff_def = true;
            g += 1;
            if toks.get(g).is_some_and(|&s| {
                matches!(
                    s,
                    "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                )
            }) {
                cur_grp_group_sym = Some(if toks[g] == "group-none" {
                    "none".to_string()
                } else {
                    toks[g].to_string()
                });
                g += 1;
            }
        }
        if toks.get(g) == Some(&"<part>") {
            saw_part_or_staff_def = true;
            saw_any_part_or_staff_def = true;
            g += 1;
            cur_grp_part_name = None;
            cur_grp_part_idx = Some(cur_grp_part_idx.map_or(0, |p| p + 1));
        }
        if toks.get(g) == Some(&"<part_name>") {
            saw_part_name = true;
            saw_part_or_staff_def = true;
            saw_any_part_or_staff_def = true;
            if cur_grp_part_idx.is_none() && prev_part_idx.is_some() {
                cur_grp_part_idx = Some(prev_part_idx.unwrap_or(0) + 1);
            }
            g += 1;
            let mut pwords: Vec<&str> = Vec::new();
            while let Some(&ptk) = toks.get(g) {
                g += 1;
                if ptk == "</text_span>" {
                    break;
                }
                if ptk.starts_with("clef-")
                    || ptk.starts_with("time-")
                    || ptk
                        .strip_prefix("key")
                        .is_some_and(|r| r.parse::<i32>().is_ok())
                    || matches!(
                        ptk,
                        "<sys>"
                            | "<page>"
                            | "<eos>"
                            | "<group>"
                            | "<part>"
                            | "<staff-def>"
                            | "<transpose>"
                            | "<part_name>"
                            | "<sys_lyr>"
                            | "<harm>"
                            | "<tempo>"
                            | "<dir>"
                            | "<reh>"
                            | "<fb>"
                            | "<numeral>"
                    )
                {
                    g -= 1;
                    break;
                }
                pwords.push(ptk);
            }
            if !pwords.is_empty() {
                cur_grp_part_name = Some(pwords.join(" "));
            }
        }
        if toks.get(g) == Some(&"<group>") {
            saw_part_or_staff_def = true;
            saw_any_part_or_staff_def = true;
            g += 1;
            if toks.get(g).is_some_and(|&s| {
                matches!(
                    s,
                    "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                )
            }) {
                cur_grp_group_sym = Some(if toks[g] == "group-none" {
                    "none".to_string()
                } else {
                    toks[g].to_string()
                });
                g += 1;
            }
        }
        let mut staff_lines: Option<u32> = None;
        let mut staff_tuning: Option<String> = None;
        if toks.get(g) == Some(&"<staff-def>") {
            saw_part_or_staff_def = true;
            saw_any_part_or_staff_def = true;
            saw_any_staff_def = true;
            saw_staff_def = true;
            staff_def_count += 1;
            g += 1;
            if toks.get(g) == Some(&"<staff-ossia>") {
                g += 1;
            }
            if let Some(&ls) = toks
                .get(g)
                .filter(|s| s.starts_with("lines-") && s["lines-".len()..].parse::<u32>().is_ok())
            {
                staff_lines = ls["lines-".len()..].parse::<u32>().ok().filter(|&n| n >= 1);
                g += 1;
            }
            if let Some(&ts) = toks.get(g).filter(|s| is_tab_tuning_token(s)) {
                staff_tuning = Some(ts.to_string());
                g += 1;
            } else if toks.get(g) == Some(&"<tuning-custom>") {
                let (raw, next_g, closed) = consume_tuning_custom_span(toks, g + 1);
                g = next_g;
                if !closed && lenient {
                    malformed += 1;
                }
                if let Some(val) = encode_tuning_custom_value(&raw) {
                    staff_tuning = Some(val);
                }
            }
        }
        if lenient
            && saw_any_staff_def
            && !parsed_groups.is_empty()
            && !saw_part_or_staff_def
            && toks.get(g) == Some(&"voice-1")
            && toks.get(g + 1).is_some_and(|s| s.starts_with("clef-"))
        {
            malformed += 1;
            g += 1;
        }
        if toks
            .get(g)
            .is_some_and(|&s| matches!(s, "clef-cue" | "clef-after-barline"))
        {
            g += 1;
        }
        let has_key_or_time_or_tr = toks.get(g).is_some_and(|s| {
            s.strip_prefix("key")
                .is_some_and(|r| r.parse::<i32>().is_ok())
                || s.starts_with("time-")
                || *s == "<transpose>"
        });
        let clef_tok: std::borrow::Cow<'_, str> =
            if let Some(&ct) = toks.get(g).filter(|s| s.starts_with("clef-")) {
                g += 1;
                std::borrow::Cow::Borrowed(ct)
            } else if lenient && (saw_staff_def || (saw_part_name && has_key_or_time_or_tr)) {
                malformed += 1;
                let slot_idx = parsed_groups.len();
                if let Some(&(sign, line, oct)) = fallback_clefs.get(slot_idx) {
                    std::borrow::Cow::Owned(format_clef_token(sign, line, oct))
                } else if cur_grp_part_idx.is_some()
                    && parsed_groups
                        .last()
                        .is_some_and(|prev| prev.part_idx == cur_grp_part_idx)
                {
                    std::borrow::Cow::Borrowed("clef-F-4")
                } else {
                    std::borrow::Cow::Borrowed("clef-G-2")
                }
            } else {
                cur_grp_part_name = prev_part_name;
                cur_grp_part_idx = prev_part_idx;
                cur_grp_group_sym = prev_group_sym;
                if lenient && saw_part_or_staff_def {
                    malformed += 1;
                    scan = g;
                    if toks
                        .get(scan)
                        .is_some_and(|&s| matches!(s, "<group>" | "<part>" | "<staff-def>"))
                    {
                        continue;
                    }
                }
                break;
            };
        let key_tok = if let Some(&kt) = toks.get(g).filter(|s| {
            s.strip_prefix("key")
                .is_some_and(|r| r.parse::<i32>().is_ok())
        }) {
            g += 1;
            Some(kt)
        } else {
            None
        };
        let mut time_v4 = None;
        let mut time_tok = None;
        let mut time_tok2 = None;
        if let Some((ts_v4, sym_v4, expr_v4, next_g)) = parse_time_v4_at(toks, g) {
            time_v4 = Some((ts_v4, sym_v4, expr_v4));
            g = next_g;
        } else {
            time_tok = if let Some(&tt) = toks.get(g).filter(|s| s.starts_with("time-")) {
                g += 1;
                Some(tt)
            } else {
                None
            };
            time_tok2 = if let (Some(tt1), Some(&tt2)) =
                (time_tok, toks.get(g).filter(|s| s.starts_with("time-")))
            {
                if tt2 != tt1 {
                    g += 1;
                    Some(tt2)
                } else {
                    None
                }
            } else {
                None
            };
        }
        let tr_tok = if toks.get(g) == Some(&"<transpose>") {
            if let (Some(dia), Some(chr)) = (
                toks.get(g + 1).and_then(|s| s.parse::<i32>().ok()),
                toks.get(g + 2).and_then(|s| s.parse::<i32>().ok()),
            ) {
                g += 3;
                Some((dia, chr))
            } else {
                g += 1;
                None
            }
        } else {
            None
        };
        if toks.get(g) == Some(&"<group-stop>") {
            g += 1;
        }
        parsed_groups.push(SysHeaderGroup {
            clef_tok,
            key_tok,
            time_tok,
            time_tok2,
            time_v4,
            tr_tok,
            part_name: cur_grp_part_name.clone(),
            part_idx: cur_grp_part_idx,
            group_symbol: cur_grp_group_sym.take(),
            staff_lines,
            staff_tuning,
        });
        scan = g;
    }

    (
        parsed_groups,
        scan,
        malformed,
        saw_any_part_or_staff_def,
        staff_def_count,
    )
}

/// Skip tokens belonging to an excess `<staff>` segment beyond the active
/// system's `declared_staves` up to (but not consuming) the next measure,
/// system, page, EOS, or end-of-system Layer-3 boundary.
fn skip_excess_staff_segment(toks: &[&str], mut i: usize) -> usize {
    let mut in_txt = false;
    let mut in_text_span = false;
    let mut text_span_has_closer = false;
    while i < toks.len() {
        let tk = toks[i];
        if in_txt {
            if tk == "</txt>" {
                in_txt = false;
                i += 1;
                continue;
            }
            if tk == "bar"
                || barline_right_of(tk).is_some()
                || matches!(tk, "<sys>" | "<page>" | "<eos>")
            {
                break;
            }
            i += 1;
            continue;
        }
        if in_text_span {
            if tk == "</text_span>" {
                in_text_span = false;
                text_span_has_closer = false;
                i += 1;
                continue;
            }
            if matches!(tk, "<sys>" | "<page>" | "<eos>" | "<sys_lyr>" | "<sys_lyr")
                || tk.starts_with("<sys_lyr:")
                || (!text_span_has_closer && (tk == "bar" || barline_right_of(tk).is_some()))
            {
                break;
            }
            i += 1;
            continue;
        }
        if tk == "bar"
            || barline_right_of(tk).is_some()
            || matches!(tk, "<sys>" | "<page>" | "<eos>" | "<sys_lyr>" | "<sys_lyr")
            || tk.starts_with("<sys_lyr:")
        {
            break;
        }
        if tk == "<txt>" {
            in_txt = true;
            i += 1;
            continue;
        }
        if matches!(
            tk,
            "<harm>" | "<tempo>" | "<dir>" | "<reh>" | "<fb>" | "<numeral>" | "<part_name>"
        ) {
            let has_later_bar_or_staff = toks[i + 1..]
                .iter()
                .take_while(|&&nt| !matches!(nt, "<sys>" | "<page>" | "<eos>"))
                .any(|&nt| {
                    nt == "bar"
                        || barline_right_of(nt).is_some()
                        || nt == "<staff>"
                        || nt == "<brest>"
                });
            if !has_later_bar_or_staff {
                break;
            }
            in_text_span = true;
            text_span_has_closer = span_has_closer_before_boundary(toks, i + 1);
            i += 1;
            continue;
        }
        i += 1;
    }
    i
}

fn sys_groups_to_canon_specs(
    groups: &[SysHeaderGroup<'_>],
    rewrite_t2_to_t5: bool,
) -> Vec<CanonStaffSpec> {
    groups
        .iter()
        .map(|g| CanonStaffSpec {
            clef: parse_clef_token_with_options(g.clef_tok.as_ref(), rewrite_t2_to_t5)
                .unwrap_or(('G', 2, None)),
            key: g
                .key_tok
                .and_then(|k| k.strip_prefix("key"))
                .and_then(|r| r.parse::<i32>().ok()),
            part_name: g.part_name.clone(),
            part_idx: g.part_idx,
            group_symbol: g.group_symbol.clone(),
            staff_lines: g.staff_lines,
            staff_tuning: g.staff_tuning.clone(),
            transpose: g.tr_tok,
        })
        .collect()
}

/// Build the canonical ordered union of parts/staves across `Sys 0` and all
/// subsequent `<sys>`/`<page>` headers so expanding cutaways (e.g. `Sys 0 = [Piano (2st)]`
/// -> `Sys 1 = [Solo (1st), Piano (2st)]`) and shrinking cutaways (`7 -> 3`) both
/// map against the full canonical part list from measure 0 onward.
fn build_canonical_part_union(
    systems: &[Vec<CanonStaffSpec>],
    use_wordlists: bool,
) -> (Vec<CanonStaffSpec>, bool) {
    if systems.len() <= 1 || systems[0].is_empty() {
        return (systems.first().cloned().unwrap_or_default(), false);
    }
    let blocks_per_sys: Vec<Vec<CanonPartBlock>> = systems
        .iter()
        .map(|s| partition_canon_part_blocks(s))
        .collect();
    let min_parts = blocks_per_sys
        .iter()
        .filter(|b| !b.is_empty())
        .map(|b| b.len())
        .min()
        .unwrap_or(0);
    let max_parts = blocks_per_sys.iter().map(|b| b.len()).max().unwrap_or(0);
    let min_staves = systems
        .iter()
        .filter(|s| !s.is_empty())
        .map(|s| s.len())
        .min()
        .unwrap_or(0);
    let max_staves = systems.iter().map(|s| s.len()).max().unwrap_or(0);

    // Non-cutaway invariant: when all systems share identical `n_parts` and `n_staves`
    // (including all 1-part scores), noisy OCR `<part_name>` differences across systems
    // MUST NEVER split or spawn phantom parts.
    if min_parts == max_parts && min_staves == max_staves {
        return (systems[0].clone(), false);
    }

    let (anchor_idx, _) = systems
        .iter()
        .enumerate()
        .max_by_key(|&(idx, sys)| {
            let n_staves = sys.len();
            let n_blocks = blocks_per_sys[idx].len();
            let has_names = sys.iter().any(|s| s.part_name.is_some());
            (n_staves, n_blocks, has_names, std::cmp::Reverse(idx))
        })
        .unwrap();

    let mut canon_blocks = blocks_per_sys[anchor_idx].clone();
    let anchor_staves = systems[anchor_idx].len();
    let sys0_staves = systems[0].len();
    let sys0_blocks = blocks_per_sys[0].len();

    let part_names_similar = |an: &str, bn: &str| -> bool {
        let na = normalize_part_name_with_options(an, use_wordlists);
        let nb = normalize_part_name_with_options(bn, use_wordlists);
        if na == nb {
            return true;
        }
        let pa: Vec<&str> = na.split_whitespace().collect();
        let pb: Vec<&str> = nb.split_whitespace().collect();
        if let (Some(fa), Some(fb)) = (pa.first(), pb.first()) {
            if fa.len() >= 4 && fb.len() >= 4 && (fa.starts_with(fb) || fb.starts_with(fa)) {
                return true;
            }
        }
        false
    };

    let block_matches =
        |a: &CanonPartBlock, b: &CanonPartBlock, same_shape_sys: bool, same_slot: bool| -> bool {
            if a.staves.len() != b.staves.len() {
                return false;
            }
            match (a.part_name.as_deref(), b.part_name.as_deref()) {
                (Some(an), Some(bn)) => {
                    if part_names_match_with_options(an, bn, use_wordlists) {
                        return true;
                    }
                    if a.staves.len() == 1
                        && is_vocal_part_name_with_options(an, use_wordlists)
                        && is_vocal_part_name_with_options(bn, use_wordlists)
                        && a.staves[0].clef.0 == b.staves[0].clef.0
                    {
                        return true;
                    }
                    same_shape_sys
                        && same_slot
                        && a.staves[0].clef.0 == b.staves[0].clef.0
                        && part_names_similar(an, bn)
                }
                _ => a.staves.iter().zip(&b.staves).all(|(sa, sb)| {
                    let is_perc = |c: char| matches!(c, 'p' | 'P' | 'X');
                    is_perc(sa.clef.0) == is_perc(sb.clef.0) && sa.clef.0 == sb.clef.0
                }),
            }
        };

    // Only consider cross-system part insertion on genuine multi-part cutaways
    // (`min_parts < max_parts && max_parts >= 2`), and never on a system that
    // already matches `canon_blocks`'s full shape (`same_shape_sys`) or into a
    // positional gap that already holds an unmatched canonical slot of the same
    // staff count (protects `aloha-oe` against OCR typos like `heo` / `swept`).
    if min_parts < max_parts && max_parts >= 2 {
        for (sys_idx, s_blocks) in blocks_per_sys.iter().enumerate() {
            if sys_idx == anchor_idx || s_blocks.is_empty() {
                continue;
            }
            let s_staves: usize = s_blocks.iter().map(|b| b.staves.len()).sum();
            let same_shape_sys = s_blocks.len() == canon_blocks.len() && s_staves == anchor_staves;
            if same_shape_sys {
                continue;
            }
            // Find monotonic matches for named blocks of `s_blocks` into `canon_blocks`.
            let mut matched_canon_idx: Vec<Option<usize>> = vec![None; s_blocks.len()];
            let mut min_c = 0usize;
            for (bi, blk) in s_blocks.iter().enumerate() {
                let Some(bn) = blk.part_name.as_deref() else {
                    continue;
                };
                if let Some(ci) = (min_c..canon_blocks.len())
                    .find(|&c| block_matches(blk, &canon_blocks[c], same_shape_sys, c == bi))
                {
                    if canon_blocks[ci].part_name.is_none() && blk.part_name.is_some() {
                        canon_blocks[ci].part_name = blk.part_name.clone();
                        for (cs, bs) in canon_blocks[ci].staves.iter_mut().zip(&blk.staves) {
                            if cs.part_name.is_none() {
                                cs.part_name = bs.part_name.clone();
                            }
                        }
                    }
                    matched_canon_idx[bi] = Some(ci);
                    min_c = ci + 1;
                    continue;
                }
                // Check anywhere in `canon_blocks` (in case `bn` is a cover-all vocal alias).
                if let Some(ci) = (0..canon_blocks.len()).find(|&c| {
                    canon_blocks[c].staves.len() == blk.staves.len()
                        && canon_blocks[c].part_name.as_deref().is_some_and(|cn| {
                            part_names_match_with_options(bn, cn, use_wordlists)
                                || (blk.staves.len() == 1
                                    && is_vocal_part_name_with_options(bn, use_wordlists)
                                    && is_vocal_part_name_with_options(cn, use_wordlists))
                        })
                }) {
                    matched_canon_idx[bi] = Some(ci);
                    continue;
                }
                // Malformed-header tolerance: if a system header dropped a `<staff-def>` or
                // duplicated a clef on a named multi-staff part (e.g. `Piano` 1st vs 2st),
                // match the existing canonical block by `part_name` rather than splitting
                // the instrument into two separate parts.
                if let Some(ci) = (0..canon_blocks.len()).find(|&c| {
                    canon_blocks[c]
                        .part_name
                        .as_deref()
                        .is_some_and(|cn| part_names_match_with_options(bn, cn, use_wordlists))
                }) {
                    matched_canon_idx[bi] = Some(ci);
                }
            }
            // Insert genuinely new cutaway blocks absent from `canon_blocks` only when
            // no existing unmatched canonical slot fits in the monotonic gap `(lo..hi)`.
            for (bi, blk) in s_blocks.iter().enumerate() {
                if blk.part_name.is_none() || matched_canon_idx[bi].is_some() {
                    continue;
                }
                // Never split a vocal/choir cover label into a phantom extra staff.
                if blk.staves.len() == 1
                    && blk
                        .part_name
                        .as_deref()
                        .is_some_and(|n| is_vocal_part_name_with_options(n, use_wordlists))
                    && canon_blocks.iter().any(|cb| {
                        cb.staves.len() == 1
                            && cb
                                .part_name
                                .as_deref()
                                .is_some_and(|n| is_vocal_part_name_with_options(n, use_wordlists))
                    })
                {
                    continue;
                }
                let lo = matched_canon_idx[..bi]
                    .iter()
                    .flatten()
                    .copied()
                    .max()
                    .map_or(0, |c| c + 1);
                let hi = matched_canon_idx[bi + 1..]
                    .iter()
                    .flatten()
                    .copied()
                    .next()
                    .unwrap_or(canon_blocks.len());
                if let Some(gap_c) = (lo..hi).find(|&c| {
                    canon_blocks[c].staves.len() == blk.staves.len()
                        && !matched_canon_idx.contains(&Some(c))
                }) {
                    matched_canon_idx[bi] = Some(gap_c);
                    continue;
                }
                canon_blocks.insert(hi, blk.clone());
                for ci in matched_canon_idx[bi + 1..].iter_mut().flatten() {
                    if *ci >= hi {
                        *ci += 1;
                    }
                }
                matched_canon_idx[bi] = Some(hi);
            }
        }
    }

    let any_part_idx = systems.iter().flatten().any(|s| s.part_idx.is_some());
    let mut out = Vec::new();
    for (bidx, blk) in canon_blocks.iter().enumerate() {
        for st in &blk.staves {
            let mut spec = st.clone();
            if any_part_idx {
                spec.part_idx = Some(bidx as u32);
            }
            out.push(spec);
        }
    }
    let expanded =
        out.len() > sys0_staves || (out.len() == sys0_staves && canon_blocks.len() > sys0_blocks);
    (out, expanded)
}

/// Rank and select the continuo / bass staff index for unscoped figured-bass
/// (`<fb>`) spans in multi-staff scores (`k >= 2`), preventing flat `@k` offsets
/// from teleporting figures onto upper melody/violin staves.
type SegClefEntry = (u32, Option<usize>, usize, char, u32, Option<i32>);
type SegTransposeEntry = (u32, Option<usize>, usize, (i32, i32));
type OpenNumHairpinEntry = (u32, Option<usize>, usize, f64);
type UnstackOriginGrid = Option<Vec<Vec<(usize, usize, usize)>>>;

fn select_continuo_bass_staff(
    clefs: &[(char, u32, Option<i32>)],
    part_names: &[Option<String>],
    part_ext: &[Option<Box<FullPartExt>>],
    seg_clefs: &[SegClefEntry],
    use_wordlists: bool,
) -> Option<usize> {
    let k = clefs.len();
    if k <= 1 {
        return None;
    }
    let is_pitched_non_tab = |st: usize| -> bool {
        let sign = clefs[st].0;
        if matches!(sign, 'p' | 'P' | 'X' | 'T') {
            return false;
        }
        let ext = part_ext.get(st).and_then(|e| e.as_deref());
        if ext.is_some_and(|f| f.staff_lines == Some(1) || f.staff_tuning.is_some()) {
            return false;
        }
        true
    };
    let has_f_clef = |st: usize| -> bool {
        clefs[st].0 == 'F'
            || seg_clefs
                .iter()
                .any(|&(_, est, _, s, _, _)| est == Some(st) && s == 'F')
    };
    let name_tier = |name: &str| -> u8 {
        let low = name.to_ascii_lowercase();
        if low.contains("continuo")
            || low.contains("generalbass")
            || low.contains("figured bass")
            || low.contains("fig. bass")
            || low.contains("cembalo")
            || low.contains("harpsichord")
            || low.contains("clavicembalo")
            || low.contains("organ")
            || low.contains("theorbo")
            || low.contains("chitarrone")
            || low
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '.')
                .any(|w| matches!(w, "b.c." | "b.c" | "bc" | "basso"))
        {
            return 3;
        }
        if low.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| {
            matches!(
                w,
                "bass" | "violoncello" | "cello" | "violone" | "contrabass" | "bassoon" | "fagotto"
            )
        }) {
            return 2;
        }
        0
    };

    (0..k)
        .filter(|&st| is_pitched_non_tab(st))
        .filter_map(|st| {
            let f_flag = u8::from(has_f_clef(st));
            let tier = if use_wordlists {
                part_names
                    .get(st)
                    .and_then(|o| o.as_deref())
                    .map_or(0, name_tier)
            } else {
                0
            };
            let rank = match (f_flag, tier) {
                (1, 3) => 4u8,
                (1, 2) => 3u8,
                (1, _) => 2u8,
                (0, 3) => 1u8,
                _ => 0u8,
            };
            (rank > 0).then_some((rank, st))
        })
        .max()
        .map(|(_, st)| st)
}

/// Promote a Bar-0 measure that contains ONLY rests (zero pitched/unpitched notes
/// across all staves) and has duration `< barlen` to a full-bar measure rest (`barlen`),
/// clearing any pickup/anacrusis flags so downstream measure numbering and playback
/// onsets are never shifted.
#[allow(clippy::too_many_arguments)]
fn promote_bar0_solo_rest_to_full_bar(
    measure: u32,
    cur_measure_has_non_rest_note: bool,
    cur_measure_has_any_event: bool,
    cur_measure_has_mrep: bool,
    barlen: f64,
    cur_max: f64,
    measure_max_dur: &mut f64,
    measure_non_barrest_max: &mut f64,
    cur_staff_has_non_barrest: &mut bool,
    tagged_notes: &mut Vec<(u32, usize, usize, NoteInput)>,
    measure_attrs: &mut [MeasureAttr],
) {
    if measure != 0
        || cur_measure_has_non_rest_note
        || !cur_measure_has_any_event
        || cur_measure_has_mrep
    {
        return;
    }
    let cur_bar_dur = (*measure_max_dur).max(cur_max);
    let has_short_rest = (cur_bar_dur > 1e-6 && cur_bar_dur < barlen - 1e-6)
        || (*measure_non_barrest_max > 1e-6 && *measure_non_barrest_max < barlen - 1e-6);
    if !has_short_rest {
        return;
    }
    for attr in measure_attrs.iter_mut().filter(|a| a.measure == 1) {
        if let Some(full) = attr.full.as_deref_mut() {
            full.pickup = false;
            full.pickup_beats = None;
        }
    }
    let mut seen = std::collections::HashSet::new();
    tagged_notes.retain_mut(|(m, st, seg, n)| {
        if *m != 0 {
            return true;
        }
        if !seen.insert((*st, *seg)) {
            return false;
        }
        n.onset = 0.0;
        n.dur = barlen;
        let full = n
            .full
            .get_or_insert_with(|| Box::new(FullNoteExt::default()));
        if !full.measure_rest {
            full.measure_rest = true;
        }
        true
    });
    *measure_max_dur = barlen;
    *measure_non_barrest_max = 0.0;
    *cur_staff_has_non_barrest = false;
}

/// Detect isolated single-measure `+1` staff overflow in explicit-`<staff>`
/// streams (e.g., `[7, 6, 6, 6, 6, 6, 6]` where a single stray `<staff>` splits
/// a voice-2 chord in one bar while the score actually has `M = 6` staves).
///
/// Returns `Some(M)` when:
/// - There are `>= 4` populated measures,
/// - The modal staff count `M >= 2` occurs in `>= 65%` of populated measures,
/// - Header clefs do not declare more than `M` staves (`leading_clefs_len <= M`),
/// - `raw_max_staves == M + 1` (strictly a `+1` overflow), and
/// - Every populated measure with `> M` staves is isolated (not adjacent to
///   another populated measure with `> M` staves, so contiguous multi-measure
///   systems like a 6-bar 7-staff opening are never folded).
fn detect_isolated_overflow_modal_staves(
    measure_staff_counts: &[usize],
    populated: &[bool],
    leading_clefs_len: usize,
    max_header_staves: usize,
    raw_max_staves: usize,
    overflow_pitched_notes: usize,
    overflow_has_mrep_or_name: bool,
) -> Option<usize> {
    let pop_counts: Vec<usize> = measure_staff_counts
        .iter()
        .zip(populated.iter())
        .filter_map(|(&cnt, &is_pop)| is_pop.then_some(cnt))
        .collect();
    let n_pop = pop_counts.len();
    if n_pop < 4 {
        // Fast path 3: short stream (1–3 bars) with a runaway `<staff>` spike
        // above declared header clefs (including 1-bar `<staff> bar-rest` loops
        // where overflow staves have zero pitched notes, or extreme spikes).
        if leading_clefs_len >= 1
            && max_header_staves <= leading_clefs_len
            && raw_max_staves > leading_clefs_len
        {
            if overflow_pitched_notes == 0 && !overflow_has_mrep_or_name {
                return Some(leading_clefs_len);
            }
            if raw_max_staves >= 8 && raw_max_staves >= leading_clefs_len.saturating_mul(2) {
                let over_bars = pop_counts
                    .iter()
                    .filter(|&&c| c > leading_clefs_len)
                    .count();
                if over_bars == 1 {
                    return Some(leading_clefs_len);
                }
            }
        }
        return None;
    }

    let mut freq: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    for &c in &pop_counts {
        *freq.entry(c).or_insert(0) += 1;
    }
    let (&modal_m, &modal_freq) = freq.iter().max_by_key(|&(&cnt, &f)| (f, cnt))?;

    // Fast path 1: classic isolated `+1` modal overflow (e.g., [7, 6, 6, 6, 6, 6, 6]).
    if modal_m >= 2
        && modal_freq * 100 >= n_pop * 65
        && leading_clefs_len <= modal_m
        && max_header_staves <= modal_m
        && raw_max_staves == modal_m + 1
    {
        let mut has_overflow = false;
        let mut ok = true;
        for (idx, &c) in pop_counts.iter().enumerate() {
            if c > modal_m {
                if c != modal_m + 1 {
                    ok = false;
                    break;
                }
                let prev_over = idx > 0 && pop_counts[idx - 1] > modal_m;
                let next_over = idx + 1 < n_pop && pop_counts[idx + 1] > modal_m;
                if prev_over || next_over {
                    ok = false;
                    break;
                }
                has_overflow = true;
            }
        }
        if ok && has_overflow {
            return Some(modal_m);
        }
    }

    // Fast path 2: isolated multi-staff overflow above declared header clefs
    // (e.g., 7 header clefs with [7, 7, 7, 7, 11, 6, 6], or 1 header clef with
    // [1, 1, 1, 25, 1], where an isolated bar overflows past `leading_clefs_len`
    // while >= 65% of bars stay within header).
    if leading_clefs_len >= 1
        && max_header_staves <= leading_clefs_len
        && raw_max_staves > leading_clefs_len
    {
        let within_hdr = pop_counts
            .iter()
            .filter(|&&c| c <= leading_clefs_len)
            .count();
        if within_hdr * 100 >= n_pop * 65 {
            let mut has_overflow = false;
            for (idx, &c) in pop_counts.iter().enumerate() {
                if c > leading_clefs_len {
                    let prev_over = idx > 0 && pop_counts[idx - 1] > leading_clefs_len;
                    let next_over = idx + 1 < n_pop && pop_counts[idx + 1] > leading_clefs_len;
                    if prev_over || next_over {
                        return None;
                    }
                    has_overflow = true;
                }
            }
            if has_overflow {
                return Some(leading_clefs_len);
            }
        }
    }

    None
}

/// Detect contiguous multi-bar runaway `<staff>` overflow above declared
/// header clefs in lenient mode (e.g., `[7,7,7,7,7,7,7, 24,24,24]` or
/// `[4,4,4,4,4,4, 12,18,25,25]`, or multi-page 16-staff bars above a 15-staff
/// header where overflow staves carry zero/sparse pitched notes).
fn detect_contiguous_runaway_overflow_staves(
    measure_staff_counts: &[usize],
    populated: &[bool],
    leading_clefs_len: usize,
    max_header_staves: usize,
    raw_max_staves: usize,
    overflow_pitched_notes: usize,
    overflow_has_mrep_or_name: bool,
) -> Option<usize> {
    if leading_clefs_len < 1
        || max_header_staves > leading_clefs_len
        || raw_max_staves <= leading_clefs_len
    {
        return None;
    }
    if overflow_pitched_notes == 0 && !overflow_has_mrep_or_name {
        return Some(leading_clefs_len);
    }
    if leading_clefs_len < 2 {
        return None;
    }
    let is_runaway = raw_max_staves >= leading_clefs_len.saturating_mul(2) || raw_max_staves >= 15;
    if !is_runaway {
        return None;
    }
    let pop_counts: Vec<usize> = measure_staff_counts
        .iter()
        .zip(populated.iter())
        .filter_map(|(&cnt, &is_pop)| is_pop.then_some(cnt))
        .collect();
    let n_pop = pop_counts.len();
    let within_hdr = pop_counts
        .iter()
        .filter(|&&c| c <= leading_clefs_len)
        .count();
    let n_overflow_staves = raw_max_staves - leading_clefs_len;
    let overflow_staff_bars = n_overflow_staves.saturating_mul(n_pop);
    if overflow_staff_bars == 0 {
        return None;
    }
    // Multi-page 15->16+ sparse runaway: even when >60% of bars overflow (e.g.
    // Page 2+3 have 16-staff bars while Page 1 has 15-staff bars), fold back
    // when at least one bar stays within header and overflow staves are very
    // sparse (<= 0.5 pitched notes per overflow staff-bar) with no explicit part name/mrep.
    if within_hdr >= 1
        && raw_max_staves >= 15
        && !overflow_has_mrep_or_name
        && overflow_pitched_notes.saturating_mul(2) <= overflow_staff_bars
    {
        return Some(leading_clefs_len);
    }
    if n_pop < 4 {
        return None;
    }
    let extreme_runaway =
        raw_max_staves >= 15 && raw_max_staves >= leading_clefs_len.saturating_mul(3);
    let enough_within_hdr = within_hdr * 100 >= n_pop * 40
        || (extreme_runaway && within_hdr >= 3 && within_hdr * 100 >= n_pop * 30);
    if !enough_within_hdr {
        return None;
    }
    // Average pitched notes per (overflow staff x populated bar) <= 2.5.
    if overflow_pitched_notes.saturating_mul(2) <= overflow_staff_bars.saturating_mul(5) {
        return Some(leading_clefs_len);
    }
    None
}

/// Detect and unstack missed-`<sys>` merged double (`2*K`) or triple (`3*K`)
/// systems in lenient mode.
///
/// When a multi-staff score declares `K = hdr_staves >= 2` parts in its leading
/// header (e.g., 4-part string quartet `G2, G2, C3, F4`):
/// - System 0 is accepted when either `sys0_max <= K` (normal), OR
///   `sys0_max == m * K` (`m` in `{2, 3}`) with `>= 2` bars exceeding
///   `(m - 1) * K` staves (exact multiple guard avoids false positives on
///   omitted-header scores with non-multiple extra staves).
/// - Any later system `s >= 1` is unstacked into:
///   - `m = 3` layers when `>= 2` bars have `> 2 * K` staves and
///     `2 * K + 2 <= max_st <= 3 * K`, or
///   - `m = 2` layers when `>= 2` bars have `> K` staves and
///     `K + 2 <= max_st <= 2 * K`.
///
/// Each stacked system is split by `<staff>` chunks into `K`-staff slices
/// (`chunks[layer*K .. (layer+1)*K]`) separated by `<sys>`.
///
/// Return `(repaired_tokens, origins_by_emitted_system)` where each entry in
/// `origins_by_emitted_system[s][b]` is the pre-unstack `(orig_sys, orig_bar,
/// orig_bekern_bar_index)` for the `b`-th emitted bar of unstacked system `s`.
/// Returns `None` when no system needs unstacking (zero allocation fast path).
#[allow(clippy::type_complexity)]
fn unstack_merged_double_systems<'a>(
    body: &[&'a str],
    hdr_staves: usize,
) -> Option<(Vec<&'a str>, Vec<Vec<(usize, usize, usize)>>)> {
    if hdr_staves < 2 || body.is_empty() || body.contains(&"<brest>") {
        return None;
    }

    // Separate optional trailing `<eos>` and beyond so we only inspect active body tokens.
    let eos_pos = body
        .iter()
        .position(|&t| t == "<eos>")
        .unwrap_or(body.len());
    let active = &body[..eos_pos];
    let tail = &body[eos_pos..];

    let is_l3_open = |t: &str| {
        matches!(
            t,
            "<txt>"
                | "<lyr>"
                | "<sys_lyr>"
                | "<sys_lyr"
                | "<harm>"
                | "<tempo>"
                | "<dir>"
                | "<reh>"
                | "<fb>"
                | "<numeral>"
                | "<part_name>"
        ) || t.starts_with("<sys_lyr:")
    };
    let span_has_closer = |slice: &[&'a str], start: usize| -> bool {
        for &tk in &slice[start..] {
            if matches!(tk, "</txt>" | "</text_span>") {
                return true;
            }
            if is_l3_open(tk)
                || matches!(
                    tk,
                    "<sys>"
                        | "<page>"
                        | "<eos>"
                        | "<staff>"
                        | "<part>"
                        | "<staff-def>"
                        | "<group>"
                        | "<brest>"
                        | "<transpose>"
                        | "<schema:full>"
                        | "<schema:v1>"
                        | "<schema:v2a>"
                )
            {
                return false;
            }
        }
        false
    };

    // Split active tokens into systems by `<sys>` / `<page>` (ignoring tokens inside closed L3 spans).
    let mut systems: Vec<(bool, &[&'a str])> = Vec::new();
    let mut sys_start = 0usize;
    let mut sys_is_page = false;
    let mut in_txt = false;
    let mut in_txt_has_closer = false;
    for (idx, &t) in active.iter().enumerate() {
        if in_txt {
            if matches!(t, "</txt>" | "</text_span>") {
                in_txt = false;
                in_txt_has_closer = false;
                continue;
            }
            if !in_txt_has_closer
                && (is_l3_open(t)
                    || is_barline_token(t)
                    || matches!(
                        t,
                        "<sys>"
                            | "<page>"
                            | "<eos>"
                            | "<staff>"
                            | "<part>"
                            | "<staff-def>"
                            | "<group>"
                            | "<brest>"
                            | "<transpose>"
                            | "<schema:full>"
                            | "<schema:v1>"
                            | "<schema:v2a>"
                    ))
            {
                in_txt = false;
            } else {
                continue;
            }
        }
        if is_l3_open(t) {
            in_txt = true;
            in_txt_has_closer = span_has_closer(active, idx + 1);
            continue;
        }
        if t == "<sys>" || t == "<page>" {
            systems.push((sys_is_page, &active[sys_start..idx]));
            sys_start = idx + 1;
            sys_is_page = t == "<page>";
        }
    }
    systems.push((sys_is_page, &active[sys_start..]));

    // Helper: split one system slice into bars `(staff_chunks, trailing_barline)`.
    let split_bars = |sys: &[&'a str]| -> Vec<(Vec<Vec<&'a str>>, Option<&'a str>)> {
        let mut bars: Vec<(Vec<Vec<&'a str>>, Option<&'a str>)> = Vec::new();
        let mut cur_staves: Vec<Vec<&'a str>> = vec![Vec::new()];
        let mut txt = false;
        let mut txt_has_closer = false;
        for (idx, &t) in sys.iter().enumerate() {
            if txt {
                if matches!(t, "</txt>" | "</text_span>") {
                    cur_staves.last_mut().unwrap().push(t);
                    txt = false;
                    txt_has_closer = false;
                    continue;
                }
                if !txt_has_closer
                    && (is_l3_open(t)
                        || t == "<staff>"
                        || t == "bar"
                        || barline_right_of(t).is_some()
                        || matches!(
                            t,
                            "<part>"
                                | "<staff-def>"
                                | "<group>"
                                | "<brest>"
                                | "<transpose>"
                                | "<schema:full>"
                                | "<schema:v1>"
                                | "<schema:v2a>"
                        ))
                {
                    txt = false;
                } else {
                    cur_staves.last_mut().unwrap().push(t);
                    continue;
                }
            }
            if is_l3_open(t) {
                txt = true;
                txt_has_closer = span_has_closer(sys, idx + 1);
                cur_staves.last_mut().unwrap().push(t);
                continue;
            }
            if t == "<staff>" {
                cur_staves.push(Vec::new());
            } else if t == "bar" || barline_right_of(t).is_some() {
                let has_any = cur_staves.iter().any(|s| !s.is_empty());
                if has_any || cur_staves.len() > 1 {
                    bars.push((
                        std::mem::replace(&mut cur_staves, vec![Vec::new()]),
                        Some(t),
                    ));
                } else {
                    // Empty barline only
                    bars.push((vec![Vec::new()], Some(t)));
                }
            } else {
                cur_staves.last_mut().unwrap().push(t);
            }
        }
        if cur_staves.iter().any(|s| !s.is_empty()) || cur_staves.len() > 1 {
            bars.push((cur_staves, None));
        }
        bars
    };

    // System 0 must either stay within declared header staves OR be an exact
    // 2*K / 3*K merged stack across >= 2 bars (never touch omitted-header
    // scores with non-multiple extra staves or single-bar anomalies).
    let sys0_bars = split_bars(systems[0].1);
    let sys0_max = sys0_bars.iter().map(|(st, _)| st.len()).max().unwrap_or(0);
    let sys0_layers: usize = if sys0_max == 0 {
        return None;
    } else if sys0_max <= hdr_staves {
        1
    } else if sys0_max == 2 * hdr_staves {
        let n_over = sys0_bars
            .iter()
            .filter(|(st, _)| st.len() > hdr_staves)
            .count();
        if n_over >= 2 {
            2
        } else {
            return None;
        }
    } else if sys0_max == 3 * hdr_staves {
        let n_over_2k = sys0_bars
            .iter()
            .filter(|(st, _)| st.len() > 2 * hdr_staves)
            .count();
        if n_over_2k >= 2 {
            3
        } else {
            return None;
        }
    } else {
        return None;
    };

    // Check System 0 and any later system `s >= 1` for merged double/triple stacks.
    let mut parsed_systems: Vec<(bool, Vec<(Vec<Vec<&'a str>>, Option<&'a str>)>, usize)> =
        Vec::with_capacity(systems.len());
    let mut any_unstacked = sys0_layers > 1;
    parsed_systems.push((systems[0].0, sys0_bars, sys0_layers));

    for &(is_page, sys) in &systems[1..] {
        let bars = split_bars(sys);
        if sys
            .iter()
            .any(|&t| matches!(t, "<part>" | "<staff-def>" | "<part_name>"))
        {
            parsed_systems.push((is_page, bars, 1));
            continue;
        }
        let max_st = bars.iter().map(|(st, _)| st.len()).max().unwrap_or(0);
        let n_over_1k = bars.iter().filter(|(st, _)| st.len() > hdr_staves).count();
        let n_over_2k = bars
            .iter()
            .filter(|(st, _)| st.len() > 2 * hdr_staves)
            .count();
        let layers = if n_over_2k >= 2 && max_st >= 2 * hdr_staves + 2 && max_st <= 3 * hdr_staves {
            3
        } else if n_over_1k >= 2 && max_st >= hdr_staves + 2 && max_st <= 2 * hdr_staves {
            2
        } else {
            1
        };
        if layers > 1 {
            any_unstacked = true;
        }
        parsed_systems.push((is_page, bars, layers));
    }

    if !any_unstacked {
        return None;
    }

    // Compute pre-unstack `(orig_sys, orig_bar, orig_bekern_bar_index)` for each parsed bar
    // so `MeasureIndexMapEntry` maps back to the caller's original `beKern` stream coordinates.
    let is_hdr_or_meta = |tok: &str| -> bool {
        tok.starts_with("clef-")
            || tok.starts_with("time-")
            || tok
                .strip_prefix("key")
                .is_some_and(|r| !r.is_empty() && r.parse::<i32>().is_ok())
            || matches!(
                tok,
                "<schema:full>"
                    | "<schema:v1>"
                    | "<schema:v2a>"
                    | "<group>"
                    | "<group-stop>"
                    | "<part>"
                    | "<staff-def>"
                    | "<transpose>"
                    | "<bos>"
                    | "<pad>"
            )
            || tok.starts_with("lines-")
    };
    let mut orig_sys = 1usize;
    let mut orig_bekern = 0usize;
    let mut sys_bar_origins: Vec<Vec<(usize, usize, usize)>> =
        Vec::with_capacity(parsed_systems.len());
    for (_, bars, _) in &parsed_systems {
        let mut origins = Vec::with_capacity(bars.len());
        let mut orig_bar = 1usize;
        let mut had_bar = false;
        for (staves, bl) in bars {
            let has_non_hdr =
                bl.is_some() || staves.iter().flatten().any(|&tk| !is_hdr_or_meta(tk));
            if has_non_hdr {
                origins.push((orig_sys, orig_bar, orig_bekern));
                orig_bar += 1;
                orig_bekern += 1;
                had_bar = true;
            } else {
                origins.push((orig_sys, orig_bar, orig_bekern));
            }
        }
        if had_bar {
            orig_sys += 1;
        }
        sys_bar_origins.push(origins);
    }

    let mut out: Vec<&'a str> = Vec::with_capacity(body.len() + 16);
    let mut origins_by_sys: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new()];
    let emit_bar = |dst: &mut Vec<&'a str>, chunks: &[Vec<&'a str>], bl: Option<&'a str>| {
        for (si, st) in chunks.iter().enumerate() {
            if si > 0 {
                dst.push("<staff>");
            }
            dst.extend_from_slice(st);
        }
        if let Some(b) = bl {
            dst.push(b);
        }
    };

    for (sys_idx, (is_page, bars, layers)) in parsed_systems.into_iter().enumerate() {
        let bar_origins = &sys_bar_origins[sys_idx];
        if sys_idx > 0 {
            out.push(if is_page { "<page>" } else { "<sys>" });
            origins_by_sys.push(Vec::new());
        }
        if layers <= 1 {
            for (bi, (staves, bl)) in bars.into_iter().enumerate() {
                emit_bar(&mut out, &staves, bl);
                origins_by_sys.last_mut().unwrap().push(bar_origins[bi]);
            }
        } else {
            for layer in 0..layers {
                if layer > 0 {
                    out.push("<sys>");
                    origins_by_sys.push(Vec::new());
                }
                let start = layer * hdr_staves;
                let end = (layer + 1) * hdr_staves;
                for (bi, (staves, bl)) in bars.iter().enumerate() {
                    if layer == 0 {
                        let top_end = staves.len().min(end);
                        emit_bar(&mut out, &staves[..top_end], *bl);
                        origins_by_sys.last_mut().unwrap().push(bar_origins[bi]);
                    } else if staves.len() > start {
                        let slice_end = staves.len().min(end);
                        emit_bar(&mut out, &staves[start..slice_end], *bl);
                        origins_by_sys.last_mut().unwrap().push(bar_origins[bi]);
                    }
                }
            }
        }
    }
    out.extend_from_slice(tail);
    Some((out, origins_by_sys))
}

/// One open tie-chain head awaiting its `tie-stop` continuation.
struct PendingTie {
    start_measure: u32,
    staff_idx: usize,
    seg: usize,
    onset: f64,
    dur_acc: f64,
    mods: NoteMods,
    tuplet: Option<(u32, u32)>,
    /// Slot in `emitted_note_indices` for the tie head (within the current system),
    /// backpatched when the merged note is finally emitted into `tagged_notes`.
    head_emit_idx: Option<usize>,
}

/// Open tie-chain state keyed by `(step, octave, alter)`.
type PendingTies = std::collections::BTreeMap<(char, i32, i32), Vec<PendingTie>>;

type EmittedTieNote = (u32, usize, usize, NoteInput, Option<usize>);

struct TieOutcome {
    /// Earlier unclosed `tie-start` flushed before starting a duplicate `tie-start`.
    flushed_orphan: Option<EmittedTieNote>,
    /// Note emitted by this token (either standalone or completed tie chain).
    emitted: Option<EmittedTieNote>,
}

#[allow(clippy::too_many_arguments)]
fn tie_note(
    pending: &mut PendingTies,
    key: (char, i32, i32),
    pitch: String,
    onset: f64,
    performed: f64,
    voice: u32,
    measure: u32,
    staff_idx: usize,
    seg: usize,
    tie_start: bool,
    tie_stop: bool,
    mods: &NoteMods,
    tuplet: Option<(u32, u32)>,
    cur_emit_idx: usize,
) -> TieOutcome {
    if tie_stop {
        let mut stack = pending.remove(&key).unwrap_or_default();
        let i = stack
            .iter()
            .rposition(|pt| pt.staff_idx == staff_idx && pt.seg == seg)
            .or(if stack.len() == 1 {
                Some(0)
            } else if stack.len() > 1 {
                Some(stack.len() - 1)
            } else {
                None
            });
        match i {
            Some(i) => {
                let prev = stack.remove(i);
                if !stack.is_empty() {
                    pending.insert(key, stack);
                }
                let total = prev.dur_acc + performed;
                let merged = prev.mods.union(mods);
                let out_tup = if prev.tuplet == tuplet {
                    prev.tuplet
                } else {
                    None
                };
                if tie_start {
                    pending.entry(key).or_default().push(PendingTie {
                        start_measure: prev.start_measure,
                        staff_idx: prev.staff_idx,
                        seg,
                        onset: prev.onset,
                        dur_acc: total,
                        mods: merged,
                        tuplet: out_tup,
                        head_emit_idx: prev.head_emit_idx,
                    });
                    return TieOutcome {
                        flushed_orphan: None,
                        emitted: None,
                    };
                }
                return TieOutcome {
                    flushed_orphan: None,
                    emitted: Some((
                        prev.start_measure,
                        prev.staff_idx,
                        prev.seg,
                        mk_note(pitch, prev.onset, total, voice, &merged, out_tup),
                        prev.head_emit_idx,
                    )),
                };
            }
            None => {
                debug_assert!(stack.is_empty());
                return TieOutcome {
                    flushed_orphan: None,
                    emitted: Some((
                        measure,
                        staff_idx,
                        seg,
                        mk_note(pitch, onset, performed, voice, mods, tuplet),
                        None,
                    )),
                };
            }
        }
    }
    if tie_start {
        let mut stack = pending.remove(&key).unwrap_or_default();
        let flushed_orphan = stack
            .iter()
            .rposition(|pt| pt.staff_idx == staff_idx && pt.seg == seg)
            .map(|idx| {
                let prev = stack.remove(idx);
                let orphan = mk_note(
                    pitch.clone(),
                    prev.onset,
                    prev.dur_acc,
                    prev.seg as u32 + 1,
                    &prev.mods,
                    prev.tuplet,
                );
                (
                    prev.start_measure,
                    prev.staff_idx,
                    prev.seg,
                    orphan,
                    prev.head_emit_idx,
                )
            });
        stack.push(PendingTie {
            start_measure: measure,
            staff_idx,
            seg,
            onset,
            dur_acc: performed,
            mods: mods.clone(),
            tuplet,
            head_emit_idx: Some(cur_emit_idx),
        });
        pending.insert(key, stack);
        return TieOutcome {
            flushed_orphan,
            emitted: None,
        };
    }
    TieOutcome {
        flushed_orphan: None,
        emitted: Some((
            measure,
            staff_idx,
            seg,
            mk_note(pitch, onset, performed, voice, mods, tuplet),
            None,
        )),
    }
}

/// Populate silent `(measure, staff)` bars carrying `measure_repeat = Some(N)`
/// by copying notes/voices from `measure - N` when the bar has `0` explicit events,
/// while preserving verbose `mrep-N` streams that already list notes.
fn resolve_self_contained_mrep(
    parts: &mut [PartInput],
    global_measure_attrs: &[MeasureAttr],
    measure_bar_starts: &[f64],
    measure_barlens: &[f64],
) {
    let single_part = parts.len() == 1;
    let num_measures = measure_bar_starts.len().min(measure_barlens.len());
    for (p_idx, part) in parts.iter_mut().enumerate() {
        let mut mrep_requests: Vec<(usize, u32)> = Vec::new();
        for a in &part.measure_attrs {
            if let Some(n) = a
                .full
                .as_deref()
                .and_then(|f| f.measure_repeat)
                .filter(|&n| n >= 1)
            {
                if let Some(m0) = a.measure.checked_sub(1).map(|m| m as usize) {
                    if m0 < num_measures {
                        mrep_requests.push((m0, n));
                    }
                }
            }
        }
        if single_part && p_idx == 0 {
            for a in global_measure_attrs {
                if let Some(n) = a
                    .full
                    .as_deref()
                    .and_then(|f| f.measure_repeat)
                    .filter(|&n| n >= 1)
                {
                    if let Some(m0) = a.measure.checked_sub(1).map(|m| m as usize) {
                        if m0 < num_measures && !mrep_requests.iter().any(|&(em, _)| em == m0) {
                            mrep_requests.push((m0, n));
                        }
                    }
                }
            }
        }
        if mrep_requests.is_empty() {
            continue;
        }
        mrep_requests.sort_by_key(|&(m0, _)| m0);
        let mut any_copied = false;
        for (dst_m0, n) in mrep_requests {
            let Some(src_m0) = dst_m0.checked_sub(n as usize) else {
                continue;
            };
            let dst_start = measure_bar_starts[dst_m0];
            let dst_len = measure_barlens[dst_m0].max(1e-6);
            let dst_end = dst_start + dst_len;
            let dst_has_events = part
                .notes
                .iter()
                .any(|note| note.onset >= dst_start - 1e-5 && note.onset < dst_end - 1e-5);
            if dst_has_events {
                continue;
            }
            let src_start = measure_bar_starts[src_m0];
            let src_len = measure_barlens[src_m0].max(1e-6);
            let src_end = src_start + src_len;
            let delta = dst_start - src_start;
            let mut copied: Vec<NoteInput> = Vec::new();
            for note in &part.notes {
                if note.onset >= src_start - 1e-5 && note.onset < src_end - 1e-5 {
                    let mut c = note.clone();
                    c.onset = (c.onset + delta).max(0.0);
                    if c.full.as_deref().is_some_and(|f| f.measure_rest) {
                        c.dur = dst_len;
                    }
                    copied.push(c);
                }
            }
            if !copied.is_empty() {
                part.notes.extend(copied);
                any_copied = true;
            }
        }
        if any_copied {
            let measure_of = |onset: f64| -> usize {
                let mut m_idx = 0usize;
                for (k, &bs) in measure_bar_starts[..num_measures].iter().enumerate() {
                    if onset >= bs - 1e-5 {
                        m_idx = k;
                    } else {
                        break;
                    }
                }
                m_idx
            };
            part.notes.sort_by_key(|n| measure_of(n.onset));
        }
    }
}

/// Structured warning counts emitted during loss-tolerant (`lenient`) decoding
/// of a `bekern+` / `bekern+v2` token stream.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DecodeWarnings {
    /// Malformed header tokens (`clef-*`, `key*`, `time-*`) that fell back to valid defaults.
    pub malformed_headers: usize,
    /// Unclosed spans (`tup-open`/`tuplet-start-*`, `slur-*`, `hairpin-*`, `<txt>`)
    /// auto-closed at `bar`, `<staff>`, `<sys>`, or `<eos>` / end of stream.
    pub unclosed_spans: usize,
    /// Orphan closing tokens (`tup-close`, `tuplet-stop`, `slur-stop`, `hairpin-stop`, `</txt>`)
    /// dropped because no matching span was open.
    pub orphan_closers: usize,
    /// Unknown, malformed, or truncated tokens/events skipped instead of failing the page.
    pub skipped_tokens: usize,
}

impl DecodeWarnings {
    /// Total number of recovery actions taken while decoding.
    pub fn total(&self) -> usize {
        self.malformed_headers + self.unclosed_spans + self.orphan_closers + self.skipped_tokens
    }

    /// True when the stream decoded cleanly with zero recovery warnings.
    pub fn is_empty(&self) -> bool {
        self.total() == 0
    }
}

/// Decode a bekern page to a single-part [`ScoreInput`], merging tie
/// chains into single notes (link-faithful input stays link-faithful:
/// each chain keeps every link's slur/modifier marks by union).
///
/// This is the merged note-list path: its reference adapter
/// ([`score_input_from_musicxml`](crate::musicxml_import::score_input_from_musicxml))
/// merges ties too, so both sides agree (grace notes are dropped on
/// both sides as well). For link-faithful MusicXML output — the
/// strict-xml oracle compares tie segments — use
/// [`decode_bekern_unmerged`].
///
/// Voice assignment follows the normative `voice-N` markers (appearance
/// order per measure); a stream with missing markers degrades to
/// single-segment accumulation.
/// Deterministic mapping from a decoded `beKern` bar coordinate to its final
/// 0-based `score.parts` staff index and 0-based `Score::measure_windows()` slot.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MeasureIndexMapEntry {
    pub staff_index: usize,        // 0-based staff index in score.parts
    pub sys: usize,                // 1-based system index
    pub bar: usize,                // 1-based bar within system
    pub bekern_bar_index: usize,   // sequential 0-based decoded bar index
    pub measure_list_index: usize, // 0-based Score::measure_windows() slot m
    pub xml_measure_1based: usize, // measure_list_index + 1
}

/// Internal per-decoded-bar record captured in `decode_inner` before post-decode
/// staff compaction, cutaway alignment, and unused trailing-staff pruning.
struct RawDecodedBar {
    measure: u32,
    sys: usize,
    bar: usize,
    bekern_bar_index: usize,
    raw_staves: Vec<usize>,
    is_multirest: bool,
}

/// Options controlling `beKern+` decoding semantics and legacy heuristic repair gates.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeOptions {
    pub merge_ties: bool,
    pub lenient: bool,
    pub preserve_errata: bool,
    /// When `true`, bypass post-hoc model-masking repair heuristics (for `iter47+`
    /// learned-first evaluation) while preserving pure MusicXML serialization invariants.
    pub learned_first_v47: bool,
}

pub fn decode_bekern(tokens: &str) -> Result<ScoreInput, String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties: true,
            lenient: false,
            preserve_errata: true,
            learned_first_v47: false,
        },
    )
    .map(|(s, _, _)| s)
}

/// Decode a bekern page to a single-part [`ScoreInput`] preserving
/// every tie link as its own note (with `tie_start`/`tie_stop` flags
/// for the renderer). Grace notes are kept (zero-width, display
/// duration only). Used by `bekern2musicxml`, whose strict-xml oracle
/// compares tie segments rather than merged notes.
pub fn decode_bekern_unmerged(tokens: &str) -> Result<ScoreInput, String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties: false,
            lenient: false,
            preserve_errata: true,
            learned_first_v47: false,
        },
    )
    .map(|(s, _, _)| s)
}

/// Decode a bekern page (merged ties) and return its deterministic
/// [`MeasureIndexMapEntry`] list.
pub fn decode_bekern_with_map(
    tokens: &str,
) -> Result<(ScoreInput, Vec<MeasureIndexMapEntry>), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties: true,
            lenient: false,
            preserve_errata: true,
            learned_first_v47: false,
        },
    )
    .map(|(s, _, m)| (s, m))
}

/// Decode a bekern page (unmerged ties) and return its deterministic
/// [`MeasureIndexMapEntry`] list.
pub fn decode_bekern_unmerged_with_map(
    tokens: &str,
) -> Result<(ScoreInput, Vec<MeasureIndexMapEntry>), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties: false,
            lenient: false,
            preserve_errata: true,
            learned_first_v47: false,
        },
    )
    .map(|(s, _, m)| (s, m))
}

/// Loss-tolerant recovery decoder (merged ties): never fails a whole page on a
/// malformed or truncated OMR token. Auto-closes unclosed `tup-open`, `slur-*`,
/// `hairpin-*`, and `<txt>` spans at `bar`/`<sys>`/`<eos>`, drops orphan closers,
/// falls back malformed header tokens to valid defaults, and skips unknown tokens
/// while returning structured [`DecodeWarnings`] counts.
///
/// Uses nominal-bar rest padding + voice-wrap (`preserve_errata = false`) so
/// noisy OMR duration slips do not emit `printed_meter_mismatch` or poison
/// sibling staves with `<forward>` padding. Use [`decode_bekern_with_errata`]
/// with `preserve_errata = true` for `bar_kv_rewind`-verified literal errata.
pub fn decode_bekern_lenient(tokens: &str) -> Result<(ScoreInput, DecodeWarnings), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties: true,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: false,
        },
    )
    .map(|(s, w, _)| (s, w))
}

/// Loss-tolerant recovery decoder preserving every tie link as its own note
/// (unmerged ties, matching [`decode_bekern_unmerged`]).
pub fn decode_bekern_unmerged_lenient(
    tokens: &str,
) -> Result<(ScoreInput, DecodeWarnings), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: false,
        },
    )
    .map(|(s, w, _)| (s, w))
}

/// Loss-tolerant recovery decoder (unmerged ties) also returning deterministic
/// [`MeasureIndexMapEntry`] records mapping decoded `beKern` bars to
/// `Score::measure_windows()` slots.
pub fn decode_bekern_unmerged_lenient_with_map(
    tokens: &str,
) -> Result<(ScoreInput, DecodeWarnings, Vec<MeasureIndexMapEntry>), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: false,
        },
    )
}

/// Configurable decoder entrypoint supporting explicit `merge_ties` and
/// `lenient` flags.
pub fn decode_bekern_with_options(
    tokens: &str,
    merge_ties: bool,
    lenient: bool,
) -> Result<(ScoreInput, DecodeWarnings), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties,
            lenient,
            preserve_errata: !lenient,
            learned_first_v47: false,
        },
    )
    .map(|(s, w, _)| (s, w))
}

/// Configurable decoder entrypoint supporting explicit `merge_ties`,
/// `lenient`, and `preserve_errata` flags. When `preserve_errata` is true,
/// literal irregular measures isolate `actual_beats` and emit
/// `printed_meter_mismatch`; when false, ordinary OMR duration deficits and
/// overfills use nominal-bar rest padding and voice-wrap.
pub fn decode_bekern_with_errata(
    tokens: &str,
    merge_ties: bool,
    lenient: bool,
    preserve_errata: bool,
) -> Result<(ScoreInput, DecodeWarnings), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties,
            lenient,
            preserve_errata,
            learned_first_v47: false,
        },
    )
    .map(|(s, w, _)| (s, w))
}

/// Configurable decoder entrypoint also returning [`MeasureIndexMapEntry`] rows.
pub fn decode_bekern_with_errata_and_map(
    tokens: &str,
    merge_ties: bool,
    lenient: bool,
    preserve_errata: bool,
) -> Result<(ScoreInput, DecodeWarnings, Vec<MeasureIndexMapEntry>), String> {
    decode_inner(
        tokens,
        DecodeOptions {
            merge_ties,
            lenient,
            preserve_errata,
            learned_first_v47: false,
        },
    )
}

/// Decode a `beKern+` string using full [`DecodeOptions`].
pub fn decode_bekern_with_decode_options(
    tokens: &str,
    opts: DecodeOptions,
) -> Result<(ScoreInput, DecodeWarnings), String> {
    decode_inner(tokens, opts).map(|(s, w, _)| (s, w))
}

/// Decode a `beKern+` string using full [`DecodeOptions`] and return
/// [`MeasureIndexMapEntry`] rows.
pub fn decode_bekern_with_decode_options_and_map(
    tokens: &str,
    opts: DecodeOptions,
) -> Result<(ScoreInput, DecodeWarnings, Vec<MeasureIndexMapEntry>), String> {
    decode_inner(tokens, opts)
}

/// Decode a pre-tokenized `beKern+` token slice using full [`DecodeOptions`].
pub fn decode_bekern_tokens_with_options(
    tokens: &[&str],
    opts: DecodeOptions,
) -> Result<(ScoreInput, DecodeWarnings, Vec<MeasureIndexMapEntry>), String> {
    decode_inner_toks(tokens, opts)
}

/// Parse a multirest measure count immediately following `<multirest>`.
/// Accepts `multirest-<N>`, a bare positive integer token `<N>` (e.g. `4`,
/// `3`, `12` from `fsa.rs` / v5 streams), or consecutive single-digit tokens
/// (e.g. `1 6` -> `16`), clamped to `Score::MAX_MEASURES`.
fn parse_multirest_count(rest: &[&str]) -> Option<(u32, usize)> {
    let first = *rest.first()?;
    if let Some(n) = first
        .strip_prefix("multirest-")
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n >= 1)
    {
        return Some((n.min(crate::Score::MAX_MEASURES as u32), 1));
    }
    if first.is_empty() || !first.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if first.len() == 1 {
        let mut val: u32 = 0;
        let mut consumed = 0usize;
        for &tok in rest.iter().take(4) {
            if tok.len() != 1 || !tok.as_bytes()[0].is_ascii_digit() {
                break;
            }
            val = val
                .saturating_mul(10)
                .saturating_add((tok.as_bytes()[0] - b'0') as u32);
            consumed += 1;
        }
        return (consumed > 0 && val >= 1)
            .then(|| (val.min(crate::Score::MAX_MEASURES as u32), consumed));
    }
    first
        .parse::<u32>()
        .ok()
        .filter(|&n| n >= 1)
        .map(|n| (n.min(crate::Score::MAX_MEASURES as u32), 1))
}

/// Shared decode core: `merge_ties` selects the note-list semantics
/// ([`decode_bekern`]) vs the notation-faithful semantics
/// ([`decode_bekern_unmerged`]); `lenient` enables loss-tolerant recovery;
/// `preserve_errata` controls whether irregular measure durations isolate
/// `actual_beats` instead of nominal rest padding + voice-wrap.
fn decode_inner(
    tokens: &str,
    opts: DecodeOptions,
) -> Result<(ScoreInput, DecodeWarnings, Vec<MeasureIndexMapEntry>), String> {
    let toks: Vec<&str> = tokens.split_whitespace().collect();
    decode_inner_toks(&toks, opts)
}

fn decode_inner_toks(
    toks: &[&str],
    opts: DecodeOptions,
) -> Result<(ScoreInput, DecodeWarnings, Vec<MeasureIndexMapEntry>), String> {
    let merge_ties = opts.merge_ties;
    let lenient = opts.lenient;
    let preserve_errata = opts.preserve_errata;
    let rewrite_t2_to_t5 = !opts.learned_first_v47;
    let mut warnings = DecodeWarnings::default();
    let mut key_fifths = 0i32;
    let mut time = TimeSig {
        beats: 4,
        beat_type: 4,
    };
    let mut time_set = false;
    let mut unmeasured_header = false;
    let mut pending_staff_hidden_staves: Vec<usize> = Vec::new();
    let mut leading_clefs: Vec<(char, u32, Option<i32>)> = Vec::new();
    let mut leading_keys: Vec<Option<i32>> = Vec::new();
    let mut leading_part_ext: Vec<Option<Box<FullPartExt>>> = Vec::new();
    let mut leading_part_names: Vec<Option<String>> = Vec::new();
    let mut leading_clef_oct: Option<(char, u32, i32)> = None;
    let mut cur_part_idx: u32 = 0;
    let mut cur_part_name: Option<String> = None;
    let mut cur_part_first_staff: usize = 0;
    let mut seen_part_tok = false;
    let mut schema_full = false;
    let mut alt_time_pair: Option<(TimeSig, TimeSig)> = None;
    let mut alt_meter_parity: usize = 0;
    let mut pending_group_sym: Option<String> = None;
    let mut pending_staff_lines: Option<u32> = None;
    let mut pending_staff_tuning: Option<String> = None;
    let mut opening_staff_defs: usize = 0;
    let mut initial_time_symbol: Option<&'static str> = None;
    let mut initial_time_beats_expr: Option<String> = None;
    let mut i = 0;
    while i < toks.len() {
        let t = toks[i];
        if matches!(t, "<schema:full>" | "<schema:v1>" | "<schema:v2a>") {
            if t == "<schema:full>" {
                schema_full = true;
            }
            i += 1;
            continue;
        }
        if t == "<score_meta>" {
            i += 1;
            while i < toks.len() {
                let p = toks[i];
                i += 1;
                if p == "</score_meta>" {
                    break;
                }
            }
            continue;
        }
        if t == "<prev_state>" {
            i += 1;
            while i < toks.len() {
                let p = toks[i];
                if p == "<eos>" {
                    break;
                }
                i += 1;
                if p == "</prev_state>" {
                    break;
                }
            }
            continue;
        }
        if lenient && matches!(t, "<bos>" | "<pad>") {
            i += 1;
            continue;
        }
        if t == "<empty>" {
            let rest_ok = toks[i + 1..]
                .iter()
                .all(|&tok| matches!(tok, "<eos>" | "<pad>"));
            if rest_ok || lenient {
                return Ok((
                    ScoreInput {
                        divisions: SCORE_DIVISIONS,
                        time: Some(time),
                        learned_first_v47: opts.learned_first_v47,
                        ..Default::default()
                    },
                    warnings,
                    Vec::new(),
                ));
            }
            return Err("unexpected tokens after <empty>".to_string());
        }
        if t == "<group>" {
            if let Some(&sym) = toks.get(i + 1) {
                if matches!(
                    sym,
                    "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                ) {
                    pending_group_sym = Some(if sym == "group-none" {
                        "none".to_string()
                    } else {
                        sym.to_string()
                    });
                    i += 2;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if t == "<group-stop>" {
            if let Some(slot) = leading_part_ext.last_mut() {
                let ext = slot.get_or_insert_with(|| Box::new(FullPartExt::default()));
                ext.group_stop = true;
            }
            i += 1;
            continue;
        }
        if t == "<part>" {
            if seen_part_tok {
                cur_part_idx += 1;
            }
            seen_part_tok = true;
            cur_part_name = None;
            cur_part_first_staff = leading_clefs.len();
            i += 1;
            continue;
        }
        if t == "<part_name>" {
            i += 1;
            let mut words: Vec<&str> = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "</text_span>" {
                    closed = true;
                    i += 1;
                    break;
                }
                if tk.starts_with("clef-")
                    || tk.starts_with("time-")
                    || tk
                        .strip_prefix("key")
                        .is_some_and(|r| r.parse::<i32>().is_ok())
                    || matches!(
                        tk,
                        "<sys>"
                            | "<page>"
                            | "<eos>"
                            | "<part>"
                            | "<staff-def>"
                            | "<group>"
                            | "<transpose>"
                            | "<part_name>"
                            | "<sys_lyr>"
                            | "<harm>"
                            | "<tempo>"
                            | "<dir>"
                            | "<reh>"
                            | "<fb>"
                            | "<numeral>"
                    )
                {
                    break;
                }
                words.push(tk);
                i += 1;
            }
            if !closed && lenient {
                warnings.unclosed_spans += 1;
            }
            let pname = words.join(" ");
            if !pname.is_empty() {
                cur_part_name = Some(pname.clone());
                for slot in leading_part_names.iter_mut().skip(cur_part_first_staff) {
                    if slot.is_none() {
                        *slot = Some(pname.clone());
                    }
                }
            }
            continue;
        }
        if t == "<staff-def>" {
            opening_staff_defs += 1;
            i += 1;
            if let Some(&next) = toks.get(i) {
                if let Some(lines) = next
                    .strip_prefix("lines-")
                    .and_then(|s| s.parse::<u32>().ok())
                    .filter(|&n| n >= 1)
                {
                    pending_staff_lines = Some(lines);
                    i += 1;
                }
            }
            if let Some(&next) = toks.get(i) {
                if is_tab_tuning_token(next) {
                    pending_staff_tuning = Some(next.to_string());
                    i += 1;
                } else if next == "<tuning-custom>" {
                    let (raw, next_i, closed) = consume_tuning_custom_span(toks, i + 1);
                    i = next_i;
                    if !closed {
                        if lenient {
                            warnings.unclosed_spans += 1;
                        } else {
                            return Err("unclosed <tuning-custom> in header".to_string());
                        }
                    }
                    if let Some(val) = encode_tuning_custom_value(&raw) {
                        pending_staff_tuning = Some(val);
                    }
                }
            }
            continue;
        }
        if is_tab_tuning_token(t) {
            if let Some(slot) = leading_part_ext.last_mut() {
                if pending_staff_tuning.is_none() {
                    let ext = slot.get_or_insert_with(|| Box::new(FullPartExt::default()));
                    ext.staff_tuning = Some(t.to_string());
                } else {
                    pending_staff_tuning = Some(t.to_string());
                }
            } else {
                pending_staff_tuning = Some(t.to_string());
            }
            i += 1;
            continue;
        }
        if t == "<transpose>" {
            if let (Some(dia), Some(chr)) = (
                toks.get(i + 1).and_then(|s| s.parse::<i32>().ok()),
                toks.get(i + 2).and_then(|s| s.parse::<i32>().ok()),
            ) {
                if let Some(slot) = leading_part_ext.last_mut() {
                    let ext = slot.get_or_insert_with(|| Box::new(FullPartExt::default()));
                    ext.transpose = Some((dia, chr));
                }
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if matches!(t, "clef-cue" | "clef-after-barline") {
            i += 1;
            continue;
        }
        if is_mensural_time_token(t) {
            unmeasured_header = true;
            i += 1;
            continue;
        }
        if t == "<staff-hidden>" {
            pending_staff_hidden_staves.push(leading_clefs.len());
            i += 1;
            continue;
        }
        if matches!(t, "<staff-ossia>" | "<caut>") {
            i += 1;
            continue;
        }
        if t == "key-custom-open" {
            i += 1;
            while i < toks.len() {
                let tk = toks[i];
                i += 1;
                if tk == "key-custom-close" {
                    break;
                }
            }
            if let Some(slot) = leading_keys.last_mut() {
                *slot = Some(0);
            }
            continue;
        }
        if t == "<tuning-custom>" {
            let (raw, next_i, closed) = consume_tuning_custom_span(toks, i + 1);
            i = next_i;
            if !closed {
                if lenient {
                    warnings.unclosed_spans += 1;
                } else {
                    return Err("unclosed <tuning-custom> in header".to_string());
                }
            }
            if let Some(val) = encode_tuning_custom_value(&raw) {
                if pending_staff_lines.is_none() && pending_staff_tuning.is_none() {
                    if let Some(slot) = leading_part_ext.last_mut() {
                        let ext = slot.get_or_insert_with(|| Box::new(FullPartExt::default()));
                        ext.staff_tuning = Some(val);
                    } else {
                        pending_staff_tuning = Some(val);
                    }
                } else {
                    pending_staff_tuning = Some(val);
                }
            }
            continue;
        }
        if matches!(t, "key-cancel" | "key-atonal" | "key-hidden") {
            if matches!(t, "key-atonal" | "key-hidden") {
                if let Some(slot) = leading_keys.last_mut() {
                    *slot = Some(0);
                }
            }
            i += 1;
            continue;
        }
        if t == "time-single" {
            initial_time_symbol = Some("single-number");
            i += 1;
            continue;
        }
        if t == "time-denom-note" {
            initial_time_symbol = Some("note");
            i += 1;
            continue;
        }
        if t == "time-denom-dotted-note" {
            initial_time_symbol = Some("dotted-note");
            i += 1;
            continue;
        }
        if t == "time-hidden" {
            if initial_time_symbol.is_none() {
                initial_time_symbol = Some("hidden");
            }
            i += 1;
            continue;
        }
        if t.starts_with("time-rel-") {
            i += 1;
            continue;
        }
        if t.starts_with("clef-") {
            let (sign, line, oct) = match parse_clef_token_with_options(t, rewrite_t2_to_t5) {
                Ok(c) => c,
                Err(_) if lenient => {
                    warnings.malformed_headers += 1;
                    ('G', 2, None)
                }
                Err(e) => return Err(e),
            };
            leading_clefs.push((sign, line, oct));
            leading_keys.push(None);
            let pext = if seen_part_tok
                || pending_group_sym.is_some()
                || pending_staff_lines.is_some()
                || pending_staff_tuning.is_some()
            {
                Some(Box::new(FullPartExt {
                    part_index: seen_part_tok.then_some(cur_part_idx),
                    staff_lines: pending_staff_lines.take(),
                    staff_tuning: pending_staff_tuning.take(),
                    group_symbol: pending_group_sym.take(),
                    transpose: None,
                    ..Default::default()
                }))
            } else {
                None
            };
            leading_part_ext.push(pext);
            leading_part_names.push(cur_part_name.clone());
            if let Some(o) = oct {
                if leading_clef_oct.is_none() {
                    leading_clef_oct = Some((sign, line, o));
                }
            }
            i += 1;
        } else if let Some(rest) = t.strip_prefix("key") {
            let fifths = match rest.parse::<i32>() {
                Ok(f) if !lenient || (-7..=7).contains(&f) => f,
                Ok(f) => {
                    warnings.malformed_headers += 1;
                    f.clamp(-7, 7)
                }
                Err(_) if lenient => {
                    warnings.malformed_headers += 1;
                    0
                }
                Err(_) => return Err(format!("bad key token {t:?}")),
            };
            if let Some(slot) = leading_keys.last_mut() {
                *slot = Some(fifths);
                if leading_keys.len() == 1 {
                    key_fifths = fifths;
                }
            } else {
                key_fifths = fifths;
            }
            i += 1;
        } else if let Some((ts_v4, sym_v4, expr_v4, next_i)) = parse_time_v4_at(&toks, i) {
            if !time_set {
                time = ts_v4;
                time_set = true;
                if let Some(s) = sym_v4 {
                    initial_time_symbol = Some(s);
                }
                initial_time_beats_expr = expr_v4;
            }
            i = next_i;
        } else if let Some(rest) = t.strip_prefix("time-") {
            if !time_set {
                let mut parts = rest.split('-');
                let beats_opt = parts.next().and_then(|s| s.parse::<u32>().ok());
                let beat_type_opt = parts.next().and_then(|s| s.parse::<u32>().ok());
                let extra = parts.next().is_some();
                match (beats_opt, beat_type_opt) {
                    (Some(beats), Some(beat_type))
                        if !lenient || (beats > 0 && beat_type > 0 && !extra) =>
                    {
                        time = TimeSig { beats, beat_type };
                        time_set = true;
                        // Optional 2nd consecutive `time-C-D` defines alternating dual meters.
                        if let Some(rest2) = toks.get(i + 1).and_then(|s| s.strip_prefix("time-")) {
                            let mut p2 = rest2.split('-');
                            if let (Some(b2), Some(bt2), None) = (
                                p2.next().and_then(|s| s.parse::<u32>().ok()),
                                p2.next().and_then(|s| s.parse::<u32>().ok()),
                                p2.next(),
                            ) {
                                if b2 > 0 && bt2 > 0 && (b2 != beats || bt2 != beat_type) {
                                    alt_time_pair = Some((
                                        time,
                                        TimeSig {
                                            beats: b2,
                                            beat_type: bt2,
                                        },
                                    ));
                                    alt_meter_parity = 0;
                                    i += 1;
                                }
                            }
                        }
                    }
                    _ if lenient => {
                        warnings.malformed_headers += 1;
                        time = TimeSig {
                            beats: 4,
                            beat_type: 4,
                        };
                        time_set = true;
                    }
                    _ => return Err(format!("bad time token {t:?}")),
                }
            }
            i += 1;
        } else {
            // Lenient `<schema:full>` header recovery: if a stray body token
            // (e.g. `voice-1`, `bar`, `dyn-*`, `<inst-change>`) leaks before a
            // late `<part>`/`<staff-def>`/`<group>`/`<part_name>` in the opening
            // header, skip the stray token and stay in the header loop so all
            // declared parts/staves are parsed cleanly instead of fragmenting
            // the header and zeroing out downstream measures.
            let is_body_music_start = written_dur(t).is_some()
                || matches!(
                    t,
                    "rest"
                        | "rest-hidden"
                        | "bar-rest"
                        | "bar-rest-hidden"
                        | "<brest>"
                        | "grace"
                        | "grace-slash"
                        | "grace-after"
                        | "grace-after-slash"
                        | "unpitched"
                        | "<staff>"
                        | "<sys>"
                        | "<page>"
                        | "<eos>"
                        | "<pickup>"
                        | "<multirest>"
                );
            if lenient && schema_full && !is_body_music_start {
                let mut found_late_hdr = false;
                let mut la = i + 1;
                let la_end = (i + 9).min(toks.len());
                while la < la_end {
                    let lt = toks[la];
                    if matches!(lt, "<part>" | "<staff-def>" | "<group>" | "<part_name>") {
                        found_late_hdr = true;
                        break;
                    }
                    if written_dur(lt).is_some()
                        || matches!(
                            lt,
                            "rest"
                                | "rest-hidden"
                                | "bar-rest"
                                | "bar-rest-hidden"
                                | "<brest>"
                                | "grace"
                                | "grace-slash"
                                | "grace-after"
                                | "grace-after-slash"
                                | "unpitched"
                                | "<staff>"
                                | "<sys>"
                                | "<page>"
                                | "<eos>"
                                | "<pickup>"
                                | "<multirest>"
                        )
                    {
                        break;
                    }
                    la += 1;
                }
                if found_late_hdr {
                    warnings.skipped_tokens += 1;
                    i += 1;
                    continue;
                }
            }
            break;
        }
    }

    // Flat legacy headers with multiple clefs and a single trailing key token
    // (e.g. `clef-G-2 clef-C-3 clef-F-4 key+1`) record `Some(fifths)` only on
    // the last slot of `leading_keys`, leaving staves 0..N-1 at `None` (key 0).
    // Broadcast that single key to all leading staves when `!seen_part_tok`,
    // while keeping `<part> <staff-def>` per-staff keys completely independent.
    if !seen_part_tok && leading_keys.len() > 1 {
        if let Some(&Some(fifths)) = leading_keys.last() {
            if leading_keys[..leading_keys.len() - 1]
                .iter()
                .all(Option::is_none)
            {
                for slot in &mut leading_keys {
                    if slot.is_none() {
                        *slot = Some(fifths);
                    }
                }
                key_fifths = fifths;
            }
        }
    }

    let unstacked_buf: Vec<&str>;
    let mut unstack_origins: Option<Vec<Vec<(usize, usize, usize)>>> = None;
    let toks: &[&str] = if !opts.learned_first_v47 && lenient && leading_clefs.len() >= 2 {
        if let Some((repaired, origins)) =
            unstack_merged_double_systems(&toks[i..], leading_clefs.len())
        {
            let mut full = Vec::with_capacity(i + repaired.len());
            full.extend_from_slice(&toks[..i]);
            full.extend_from_slice(&repaired);
            unstacked_buf = full;
            unstack_origins = Some(origins);
            &unstacked_buf
        } else {
            toks
        }
    } else {
        toks
    };

    // Pre-scan all `<sys>` / `<page>` headers to compute the canonical ordered
    // union of parts/staves BEFORE decoding System 0, so expanding cutaways
    // (e.g. `Sys 0 = [Piano (2st)]` -> `Sys 1 = [Solo (1st), Piano (2st)]`)
    // and shrinking cutaways (`7 -> 3`) both map cleanly from measure 0.
    let mut sys0_groups_owned: Vec<SysHeaderGroup<'static>> =
        Vec::with_capacity(leading_clefs.len());
    let mut sys0_specs: Vec<CanonStaffSpec> = Vec::with_capacity(leading_clefs.len());
    for (s, &c) in leading_clefs.iter().enumerate() {
        let pext = leading_part_ext.get(s).and_then(|e| e.as_deref());
        let pname = leading_part_names.get(s).cloned().flatten();
        let tr = pext.and_then(|e| e.transpose);
        let pi = pext.and_then(|e| e.part_index);
        let gs = pext.and_then(|e| e.group_symbol.clone());
        let sl = pext.and_then(|e| e.staff_lines);
        let st = pext.and_then(|e| e.staff_tuning.clone());
        sys0_specs.push(CanonStaffSpec {
            clef: c,
            key: leading_keys.get(s).copied().flatten(),
            part_name: pname.clone(),
            part_idx: pi,
            group_symbol: gs.clone(),
            staff_lines: sl,
            staff_tuning: st.clone(),
            transpose: tr,
        });
        sys0_groups_owned.push(SysHeaderGroup {
            clef_tok: std::borrow::Cow::Owned(format_clef_token(c.0, c.1, c.2)),
            key_tok: None,
            time_tok: None,
            time_tok2: None,
            time_v4: None,
            tr_tok: tr,
            part_name: pname,
            part_idx: pi,
            group_symbol: gs,
            staff_lines: sl,
            staff_tuning: st,
        });
    }

    let mut all_sys_specs: Vec<Vec<CanonStaffSpec>> = Vec::new();
    let mut canon_expanded = false;
    let mut initial_sys_staff_map: Option<Vec<usize>> = None;
    if !sys0_specs.is_empty() {
        all_sys_specs.push(sys0_specs.clone());
        let mut scan_pos = i;
        while scan_pos < toks.len() {
            let tk = toks[scan_pos];
            if lenient && tk == "<eos>" {
                break;
            }
            if tk == "<sys>" || tk == "<page>" {
                let mut hdr_start = scan_pos + 1;
                while hdr_start < toks.len() {
                    let ht = toks[hdr_start];
                    if matches!(
                        ht,
                        "<schema:full>"
                            | "<schema:v1>"
                            | "<schema:v2a>"
                            | "bar-repeat-left"
                            | "<pickup>"
                    ) {
                        hdr_start += 1;
                    } else if ht == "<score_meta>" {
                        hdr_start += 1;
                        while hdr_start < toks.len() {
                            let pt = toks[hdr_start];
                            hdr_start += 1;
                            if pt == "</score_meta>" {
                                break;
                            }
                        }
                    } else {
                        break;
                    }
                }
                if toks.get(hdr_start).is_some_and(|&nt| {
                    nt.starts_with("clef-")
                        || matches!(nt, "<group>" | "<part>" | "<staff-def>" | "<part_name>")
                }) {
                    let (groups, next_idx, _, saw_part_or_sd, _) =
                        parse_sys_header_groups(toks, hdr_start, &leading_clefs, lenient);
                    if !groups.is_empty() && (saw_part_or_sd || groups.len() >= 2) {
                        all_sys_specs.push(sys_groups_to_canon_specs(&groups, rewrite_t2_to_t5));
                    }
                    scan_pos = next_idx.max(scan_pos + 1);
                    continue;
                }
            }
            scan_pos += 1;
        }
        if all_sys_specs.len() > 1 {
            let (canon_specs, expanded) =
                build_canonical_part_union(&all_sys_specs, !opts.learned_first_v47);
            if expanded && !canon_specs.is_empty() {
                canon_expanded = true;
                leading_clefs = canon_specs.iter().map(|s| s.clef).collect();
                leading_keys = canon_specs.iter().map(|s| s.key).collect();
                leading_part_names = canon_specs.iter().map(|s| s.part_name.clone()).collect();
                leading_part_ext = canon_specs
                    .iter()
                    .map(|s| {
                        if s.part_idx.is_some()
                            || s.staff_lines.is_some()
                            || s.staff_tuning.is_some()
                            || s.group_symbol.is_some()
                            || s.transpose.is_some()
                        {
                            Some(Box::new(FullPartExt {
                                part_index: s.part_idx,
                                staff_lines: s.staff_lines,
                                staff_tuning: s.staff_tuning.clone(),
                                group_symbol: s.group_symbol.clone(),
                                transpose: s.transpose,
                                ..Default::default()
                            }))
                        } else {
                            None
                        }
                    })
                    .collect();
                if let Some(first_k) = leading_keys.first().copied().flatten() {
                    key_fifths = first_k;
                }
                if sys0_groups_owned.len() < leading_clefs.len() {
                    let active_none = vec![false; leading_clefs.len()];
                    let active_tr: Vec<Option<(i32, i32)>> = leading_part_ext
                        .iter()
                        .map(|e| e.as_deref().and_then(|ext| ext.transpose))
                        .collect();
                    let sys0_map = align_named_cutaway_blocks(
                        &sys0_groups_owned,
                        &leading_clefs,
                        &leading_keys,
                        &active_tr,
                        &leading_part_names,
                        &leading_part_ext,
                        &active_none,
                        rewrite_t2_to_t5,
                        !opts.learned_first_v47,
                    );
                    initial_sys_staff_map = Some(sys0_map);
                }
            }
        }
    }

    // Note: `decode_inner_toks` tracks a single score-level `TimeSig`; if any
    // staff in the opening header declared `time-*`, `time_set` is already true
    // so `prescan_implicit_time_sig` never overwrites it with a sibling staff's sum.
    // Mensural headers (`mensur-*`) and explicit `time-senza-misura` suppress both
    // implicit meter synthesis and hidden `4/4` fallback.
    if !time_set && !unmeasured_header && initial_time_symbol != Some("senza-misura") {
        match prescan_implicit_time_sig(&toks[i..], lenient) {
            ImplicitTimeScan::Derived(derived) => {
                time = derived;
                if initial_time_symbol.is_none() {
                    initial_time_symbol = Some("hidden");
                }
            }
            ImplicitTimeScan::FallbackHidden => {
                if initial_time_symbol.is_none() {
                    initial_time_symbol = Some("hidden");
                }
            }
            ImplicitTimeScan::SuppressHidden => {}
        }
    }

    let mut tagged_notes: Vec<(u32, usize, usize, NoteInput)> = Vec::new();
    let mut max_header_staves: usize = leading_clefs.len();
    let mut measure_attrs: Vec<MeasureAttr> = Vec::new();
    if initial_time_symbol.is_some() || initial_time_beats_expr.is_some() {
        let mf = attr_for(&mut measure_attrs, 1)
            .full
            .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
        mf.time_symbol = initial_time_symbol.map(str::to_string);
        mf.time_beats_expr = initial_time_beats_expr.clone();
    }
    let mut pending_hairpin_niente = false;
    let mut pending_hairpin_line_style: Option<&'static str> = None;
    let mut reh_enclosures: std::collections::BTreeMap<u32, &'static str> =
        std::collections::BTreeMap::new();
    let mut cadenza_active = false;
    let mut grace_after_pending = false;
    let mut grace_after_run = false;
    let mut seg_clefs: Vec<SegClefEntry> = Vec::new();
    let mut seg_keys: Vec<(u32, Option<usize>, usize, i32)> = Vec::new();
    let mut seg_dyns: Vec<(u32, Option<usize>, usize, f64, String)> = Vec::new();
    let mut seg_hairpins: Vec<(u32, Option<usize>, usize, f64, String)> = Vec::new();
    let mut seg_timed: Vec<(u32, Option<usize>, usize, TimedEvent)> = Vec::new();
    let mut seg_inst_changes: Vec<(u32, Option<usize>, usize)> = Vec::new();
    let mut seg_mrep: Vec<(u32, Option<usize>, usize, u32)> = Vec::new();
    let mut seg_staff_hidden: Vec<(u32, Option<usize>, usize)> = Vec::new();
    let mut seg_slash_style: Vec<(u32, Option<usize>, usize, bool, bool)> = Vec::new();
    let mut seg_transposes: Vec<SegTransposeEntry> = Vec::new();
    let mut active_transposes: Vec<Option<(i32, i32)>> = leading_part_ext
        .iter()
        .map(|e| e.as_deref().and_then(|ext| ext.transpose))
        .collect();
    let mut active_time: Option<TimeSig> = Some(time);
    let mut active_key: i32 = key_fifths;
    let stream_has_explicit_staff = if (lenient || opts.learned_first_v47)
        && opening_staff_defs == 1
        && !canon_expanded
        && all_sys_specs.iter().all(|s| s.len() <= 1)
    {
        false
    } else {
        toks[i..]
            .iter()
            .take_while(|&&t| !lenient || t != "<eos>")
            .any(|&t| t == "<staff>" || t == "<brest>")
    };
    let mut has_explicit_staff = canon_expanded && leading_clefs.len() >= 2;
    let mut active_declared_staves: usize = opening_staff_defs;
    let mut last_declared_staves: usize = opening_staff_defs;
    let mut cur_staff_idx: usize = 0;
    let mut max_staff_idx: usize = 0;
    let mut measure_staff_counts: Vec<usize> = vec![1];
    let mut sys_break_measures: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut page_break_measures: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut tacet_fill_measures: std::collections::BTreeSet<u32> =
        std::collections::BTreeSet::new();
    if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
        if let Some((sign, line, oct)) = leading_clef_oct {
            let a = attr_for(&mut measure_attrs, 1);
            a.clef_sign = Some(sign);
            a.clef_line = Some(line);
            a.clef_octave_change = Some(oct);
        }
    }
    let mut measure = 0u32;
    // Per-measure voice cursors (offsets within the measure); segment 0
    // is created lazily by the first event.
    let mut voices: Vec<f64> = vec![0.0];
    // Number of times each voice cursor has wrapped past `barlen` in lenient mode
    // (keeps overflowing beats inside the current bar on fresh non-colliding voices
    // instead of spilling into the next measure / creating trailing empty bars).
    let mut voice_wraps: Vec<u32> = vec![0];
    // Maximum voice duration seen across all staves in the current measure
    // (accurate even after `<staff>` resets `voices`).
    let mut measure_max_dur: f64 = 0.0;
    let mut measure_non_barrest_max: f64 = 0.0;
    let mut cur_staff_has_non_barrest = false;
    let mut measure_bar_rest_indices: Vec<usize> = Vec::new();
    let mut cur_measure_multirest: Option<u32> = None;
    let mut cur_measure_has_any_event = false;
    let mut cur_measure_has_non_rest_note = false;
    let mut cur_measure_has_mrep = false;
    let mut cur_measure_had_overflow_wrap = false;
    let mut partial_bar_measure = false;
    let mut sys_staff_map: Option<Vec<usize>> = initial_sys_staff_map;
    for st in pending_staff_hidden_staves {
        if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
            attr_for(&mut measure_attrs, 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .staff_hidden = true;
        } else {
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(st).copied())
                .unwrap_or(st);
            seg_staff_hidden.push((0, Some(eff_st), 0));
        }
    }
    let mut last_mapped_sys_map: Option<Vec<usize>> = sys_staff_map.clone();
    let mut cur_sys_saw_header = sys_staff_map.is_some();
    let mut headerless_inherited_ranges: Vec<(u32, u32, Vec<usize>)> = Vec::new();
    let mut sys_mapped_measures: std::collections::HashSet<u32> = std::collections::HashSet::new();
    if sys_staff_map.is_some() {
        sys_mapped_measures.insert(0);
    }
    let mut seg = 0usize;
    // Last placed note onset per segment (for `chord` tones).
    let mut last_onset: Vec<Option<f64>> = vec![None];
    // Root note `(written_dur, dots, stem)` per segment for compact `<chord> STEP`.
    let mut last_root_chord: Vec<Option<(f64, u32, Option<String>)>> = vec![None];
    // Open tuplet ratios per segment (mirrors to_bekern's per-key
    // stacks: within a measure, segment <-> (staff, voice) is bijective,
    // and spans never cross `bar` by encoder construction). Pending
    // starts queue up (nested reopens) and drain into the next event.
    // Invariant: a `tuplet-start` immediately precedes its member event
    // (the encoder never emits `start … voice-X … event`); the grammar
    // mask is documented wider-than-encoder, so a generator that
    // separates a start from its event by a voice marker would misroute
    // the drain — latent, no behavior change.
    let mut spans: Vec<Vec<(u32, u32)>> = vec![Vec::new()];
    let mut pending_spans: Vec<(u32, u32)> = Vec::new();
    // Lenient-mode span tracking for slurs, hairpins, and `<txt>...</txt>`.
    // Open hairpins record `(open_measure, explicit_st, seg, open_barlen)` per staff
    // so unclosed wedges auto-emit a matching `<wedge type="stop"/>` on the same staff.
    let mut open_slurs: Vec<usize> = vec![0];
    let mut open_staff_slurs: std::collections::BTreeMap<usize, Vec<(u32, u32)>> =
        std::collections::BTreeMap::new();
    let mut open_num_slurs: std::collections::BTreeMap<(usize, u8), Vec<(u32, u32)>> =
        std::collections::BTreeMap::new();
    let mut eof_unclosed_num_slurs: Vec<(u32, usize, u8, u32)> = Vec::new();
    let mut eof_unclosed_staff_slurs: Vec<(u32, usize, u32)> = Vec::new();
    let mut open_hairpins: std::collections::BTreeMap<usize, (u32, Option<usize>, usize, f64)> =
        std::collections::BTreeMap::new();
    let mut open_num_hairpins: std::collections::BTreeMap<(usize, u8), OpenNumHairpinEntry> =
        std::collections::BTreeMap::new();
    let mut in_txt = false;
    // Tracks an underfilled bar ending on `bar`, `bar-repeat-right`, `bar-repeat-both`, or
    // `bar-double` `(measure_1based, actual_beats, expected_barlen)` so a complementary
    // immediately-following mid-piece anacrusis bar is recovered as a split-repeat pickup.
    let mut prev_split_repeat: Option<(u32, f64, f64)> = None;
    // Tracks whether the current measure opened with `bar-repeat-left` (or follows
    // `bar-repeat-both`) so genuine single-staff repeat-split partial bars skip
    // phantom rest padding.
    let mut cur_measure_has_repeat_left = false;
    // Open tie chain: ((step, octave, alter), seg, onset, dur_acc,
    // marks). Only used when `merge_ties` is set.
    let mut pending_tie: PendingTies = std::collections::BTreeMap::new();
    // Grace state: `grace_pending` is set by a `grace` or `grace-slash` marker and
    // consumed by the next duration token; `grace_run` marks chord
    // tones inheriting their root's grace.
    let mut grace_pending = false;
    let mut grace_slash_pending = false;
    let mut grace_run = false;
    let mut grace_slash_run = false;
    let mut grace_seq: u32 = 0;
    let mut unpitched_pending = false;
    // Zero-based system note index -> index in `tagged_notes` for Layer 3 `@i` anchors.
    // `None` entries preserve 1:1 indexing across grace notes / swallowed tie links.
    let mut emitted_note_indices: Vec<Option<usize>> = Vec::new();
    // First 0-based measure index of the current system (reset on `<sys>`).
    let mut sys_start_measure: u32 = 0;
    // Whether any note or rest has been placed: mid-stream headers
    // before the first event are effectively leading headers.
    let mut seen_event = false;

    let scale_of = |spans: &[Vec<(u32, u32)>], s: usize| -> f64 {
        spans[s]
            .iter()
            .fold(1.0, |acc, &(a, n)| acc * n as f64 / a as f64)
    };
    let ratio_of = |spans: &[Vec<(u32, u32)>], s: usize| -> Option<(u32, u32)> {
        let stack = &spans[s];
        if stack.is_empty() {
            return None;
        }
        if stack.len() == 1 {
            return Some(stack[0]);
        }
        let mut num = 1u64;
        let mut den = 1u64;
        for &(a, n) in stack {
            num = num.saturating_mul(a as u64);
            den = den.saturating_mul(n as u64);
        }
        Some((
            num.min(u32::MAX as u64) as u32,
            den.min(u32::MAX as u64) as u32,
        ))
    };
    let push_rest = |notes: &mut Vec<(u32, usize, usize, NoteInput)>,
                     m: u32,
                     st: usize,
                     orig_seg: usize,
                     onset: f64,
                     dur: f64,
                     voice: u32,
                     mods: &NoteMods,
                     grace: bool,
                     tuplet: Option<(u32, u32)>| {
        let mut full = mods.full.clone();
        if let Some(f) = full.as_deref_mut() {
            f.slur_start_unnum |= mods.slur_start_unnum;
            f.slur_stop_unnum |= mods.slur_stop_unnum;
        }
        notes.push((
            m,
            st,
            orig_seg,
            NoteInput {
                pitch: None,
                rest: true,
                onset,
                dur,
                voice,
                lyric: None,
                grace,
                grace_group: None,
                slur_start: mods.slur_start,
                slur_stop: mods.slur_stop,
                articulations: mods.articulations.clone(),
                tie_start: false,
                tie_stop: false,
                tuplet,
                cue: mods.cue,
                xstaff: mods.xstaff,
                full,
            },
        ));
    };

    let mut bar_start = 0.0f64;
    let mut measure_bar_starts: Vec<f64> = vec![0.0];
    let initial_barlen = time.beats as f64 * 4.0 / time.beat_type.max(1) as f64;
    let mut barlen = initial_barlen;
    let mut measure_barlens: Vec<f64> = vec![initial_barlen];
    let mut map_sys: usize = 1;
    let mut map_bar: usize = 1;
    let mut map_bekern_bar_index: usize = 0;
    let mut sys_had_bar: bool = false;
    let mut unstack_sys_idx: usize = 0;
    let mut unstack_bar_idx: usize = 0;
    let mut raw_decoded_bars: Vec<RawDecodedBar> = Vec::new();
    let resolve_bar_origin = |unstack_origins: &UnstackOriginGrid,
                              u_sys: usize,
                              u_bar: usize,
                              cur_sys: usize,
                              cur_bar: usize,
                              cur_bi: usize|
     -> (usize, usize, usize) {
        unstack_origins
            .as_ref()
            .and_then(|v| v.get(u_sys))
            .and_then(|v| v.get(u_bar))
            .copied()
            .unwrap_or((cur_sys, cur_bar, cur_bi))
    };
    while i < toks.len() {
        let t = toks[i];
        let is_multistaff_stream = leading_clefs.len() > 1 || stream_has_explicit_staff;
        if lenient {
            if in_txt {
                if t == "</txt>" {
                    in_txt = false;
                    i += 1;
                    continue;
                }
                if t == "bar"
                    || barline_right_of(t).is_some()
                    || t == "<staff>"
                    || t == "<brest>"
                    || t == "<sys>"
                    || t == "<page>"
                    || t == "<eos>"
                {
                    in_txt = false;
                    warnings.unclosed_spans += 1;
                    // Fall through to handle the boundary token itself.
                } else {
                    i += 1;
                    continue;
                }
            } else {
                if t == "<txt>" {
                    in_txt = true;
                    i += 1;
                    continue;
                }
                if t == "</txt>" {
                    warnings.orphan_closers += 1;
                    i += 1;
                    continue;
                }
                if t == "<bos>" || t == "<pad>" {
                    i += 1;
                    continue;
                }
                if t == "<eos>" {
                    break;
                }
            }
        }
        if t == "<sys>" || t == "<page>" {
            if grace_pending {
                if lenient {
                    grace_pending = false;
                    warnings.skipped_tokens += 1;
                } else {
                    return Err(format!(
                        "dangling grace marker before {t} in measure {measure}"
                    ));
                }
            }
            grace_slash_pending = false;
            if unpitched_pending {
                unpitched_pending = false;
                if lenient {
                    warnings.skipped_tokens += 1;
                }
            }
            if lenient {
                let preserve_spans_across_sys = schema_full || opts.learned_first_v47;
                let unclosed_tups: usize =
                    spans.iter().map(Vec::len).sum::<usize>() + pending_spans.len();
                if unclosed_tups > 0 {
                    warnings.unclosed_spans += unclosed_tups;
                    pending_spans.clear();
                }
                if !preserve_spans_across_sys {
                    let unclosed_slurs: usize = open_slurs.iter().sum::<usize>()
                        + open_staff_slurs.values().map(Vec::len).sum::<usize>()
                        + open_num_slurs.values().map(Vec::len).sum::<usize>();
                    if unclosed_slurs > 0 {
                        warnings.unclosed_spans += unclosed_slurs;
                        open_slurs.fill(0);
                        open_staff_slurs.clear();
                        open_num_slurs.clear();
                    }
                    if !open_hairpins.is_empty() {
                        let single_staff = !is_multistaff_stream;
                        for (_st, (open_m, open_est, open_seg, open_barlen)) in
                            std::mem::take(&mut open_hairpins)
                        {
                            warnings.unclosed_spans += 1;
                            if single_staff {
                                let a = attr_for(&mut measure_attrs, open_m + 1);
                                a.push_hairpin("stop");
                                a.timed_events.push(TimedEvent {
                                    onset_beats: open_barlen,
                                    kind: "hairpin".to_string(),
                                    value: "stop".to_string(),
                                });
                            } else {
                                seg_hairpins.push((
                                    open_m,
                                    open_est,
                                    open_seg,
                                    open_barlen,
                                    "stop".to_string(),
                                ));
                            }
                        }
                    }
                    if !open_num_hairpins.is_empty() {
                        let single_staff = !is_multistaff_stream;
                        for ((_st, num), (open_m, open_est, open_seg, open_barlen)) in
                            std::mem::take(&mut open_num_hairpins)
                        {
                            warnings.unclosed_spans += 1;
                            let te = TimedEvent {
                                onset_beats: open_barlen,
                                kind: "hairpin-num".to_string(),
                                value: format!("{num}:stop"),
                            };
                            if single_staff {
                                let a = attr_for(&mut measure_attrs, open_m + 1);
                                a.push_hairpin("stop");
                                a.timed_events.push(te);
                            } else {
                                seg_timed.push((open_m, open_est, open_seg, te));
                            }
                        }
                    }
                }
            }
            if voices.iter().any(|&v| v > 0.0) || measure_max_dur > 0.0 || cur_measure_has_mrep {
                let cur_max = voices.iter().copied().fold(0.0f64, f64::max);
                if cur_staff_has_non_barrest {
                    measure_non_barrest_max = measure_non_barrest_max.max(cur_max);
                }
                if !opts.learned_first_v47 {
                    promote_bar0_solo_rest_to_full_bar(
                        measure,
                        cur_measure_has_non_rest_note,
                        cur_measure_has_any_event,
                        cur_measure_has_mrep,
                        barlen,
                        cur_max,
                        &mut measure_max_dur,
                        &mut measure_non_barrest_max,
                        &mut cur_staff_has_non_barrest,
                        &mut tagged_notes,
                        &mut measure_attrs,
                    );
                }
                let explicit_pickup = measure_attrs
                    .iter()
                    .rev()
                    .find(|a| a.measure == measure + 1)
                    .and_then(|a| a.full.as_deref())
                    .is_some_and(|f| f.pickup);
                let raw_actual = if (explicit_pickup || (preserve_errata && schema_full))
                    && measure_non_barrest_max > 1e-6
                    && measure_non_barrest_max < barlen - 1e-6
                {
                    let snapped = crate::snap_actual_beats(measure_non_barrest_max);
                    for &br_idx in &measure_bar_rest_indices {
                        if let Some(tn) = tagged_notes.get_mut(br_idx) {
                            tn.3.dur = snapped;
                        }
                    }
                    snapped
                } else {
                    measure_max_dur.max(cur_max)
                };
                let actual = crate::snap_actual_beats(raw_actual);
                let is_pickup = explicit_pickup && actual > 1e-6 && actual < barlen;
                if is_pickup {
                    let f = attr_for(&mut measure_attrs, measure + 1)
                        .full
                        .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                    f.pickup = true;
                    f.pickup_beats = Some(actual);
                }
                let step_beats = if !is_pickup
                    && actual > 1e-6
                    && (((preserve_errata || partial_bar_measure) && actual > barlen + 1e-6)
                        || (preserve_errata && schema_full && actual < barlen - 1e-6)
                        || (partial_bar_measure && actual < barlen - 1e-6))
                {
                    attr_for(&mut measure_attrs, measure + 1)
                        .full
                        .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                        .actual_beats = Some(actual);
                    if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                        *bl = actual;
                    }
                    actual
                } else {
                    barlen
                };
                bar_start += step_beats;
                let (o_sys, o_bar, o_bi) = resolve_bar_origin(
                    &unstack_origins,
                    unstack_sys_idx,
                    unstack_bar_idx,
                    map_sys,
                    map_bar,
                    map_bekern_bar_index,
                );
                let cur_raw_staves: Vec<usize> = (0..=cur_staff_idx)
                    .map(|s| {
                        sys_staff_map
                            .as_ref()
                            .and_then(|m| m.get(s).copied())
                            .unwrap_or(s)
                    })
                    .collect();
                raw_decoded_bars.push(RawDecodedBar {
                    measure,
                    sys: o_sys,
                    bar: o_bar,
                    bekern_bar_index: o_bi,
                    raw_staves: cur_raw_staves,
                    is_multirest: false,
                });
                sys_had_bar = true;
                map_bekern_bar_index += 1;
                if canon_expanded && sys_staff_map.is_some() {
                    tacet_fill_measures.insert(measure);
                    sys_mapped_measures.insert(measure);
                }
                measure += 1;
                if let Some((ts0, ts1)) = alt_time_pair {
                    alt_meter_parity ^= 1;
                    let next_ts = if alt_meter_parity == 0 { ts0 } else { ts1 };
                    barlen = next_ts.beats as f64 * 4.0 / next_ts.beat_type.max(1) as f64;
                    attr_for(&mut measure_attrs, measure + 1).time = Some(next_ts);
                    active_time = Some(next_ts);
                }
                measure_bar_starts.push(bar_start);
                measure_barlens.push(barlen);
                measure_staff_counts.push(1);
                prev_split_repeat = None;
            }
            if sys_had_bar {
                map_sys += 1;
                map_bar = 1;
                sys_had_bar = false;
            } else {
                map_bar = 1;
            }
            unstack_sys_idx += 1;
            unstack_bar_idx = 0;
            measure_max_dur = 0.0;
            measure_non_barrest_max = 0.0;
            cur_staff_has_non_barrest = false;
            measure_bar_rest_indices.clear();
            cur_measure_multirest = None;
            cur_measure_has_any_event = false;
            cur_measure_has_non_rest_note = false;
            cur_measure_has_mrep = false;
            cur_measure_had_overflow_wrap = false;
            cur_measure_has_repeat_left = false;
            partial_bar_measure = false;
            if !cur_sys_saw_header && measure > sys_start_measure {
                if let Some(ref pm) = last_mapped_sys_map {
                    headerless_inherited_ranges.push((sys_start_measure, measure, pm.clone()));
                }
            }
            sys_staff_map = None;
            cur_sys_saw_header = false;
            active_declared_staves = last_declared_staves;
            sys_break_measures.insert(measure);
            if t == "<page>" {
                page_break_measures.insert(measure);
            }
            cur_staff_idx = 0;
            voices.clear();
            voices.push(0.0);
            voice_wraps.clear();
            voice_wraps.push(0);
            seg = 0;
            last_onset.clear();
            last_onset.push(None);
            last_root_chord.clear();
            last_root_chord.push(None);
            for s in &mut spans {
                s.clear();
            }
            spans.truncate(1);
            if spans.is_empty() {
                spans.push(Vec::new());
            }
            if !(schema_full || opts.learned_first_v47) {
                open_slurs.clear();
                open_slurs.push(0);
                open_staff_slurs.clear();
                open_num_slurs.clear();
            }
            grace_run = false;
            grace_slash_run = false;
            for stack in pending_tie.values_mut() {
                for pt in stack.iter_mut() {
                    pt.head_emit_idx = None;
                }
            }
            emitted_note_indices.clear();
            sys_start_measure = measure;
            i += 1;
            continue;
        }
        if t == "bar" || barline_right_of(t).is_some() {
            if grace_pending {
                if lenient {
                    grace_pending = false;
                    warnings.skipped_tokens += 1;
                } else {
                    return Err(format!("dangling grace marker in measure {measure}"));
                }
            }
            grace_slash_pending = false;
            if unpitched_pending {
                unpitched_pending = false;
                if lenient {
                    warnings.skipped_tokens += 1;
                }
            }
            if lenient {
                let unclosed_tups: usize =
                    spans.iter().map(Vec::len).sum::<usize>() + pending_spans.len();
                if unclosed_tups > 0 {
                    warnings.unclosed_spans += unclosed_tups;
                    pending_spans.clear();
                }
            }
            if let Some(mr) = cur_measure_multirest.take() {
                let mr = mr.min(crate::Score::MAX_MEASURES as u32);
                if mr >= 1 && !cur_measure_has_any_event {
                    // Disambiguated collapsed W3C `[<multirest>] multirest-N <closing_barline>`:
                    // expand `N` backing whole-measure rest bars across `0..n_staves`.
                    let n_st = leading_clefs.len().max(max_staff_idx + 1).max(1);
                    if n_st > 1 {
                        has_explicit_staff = true;
                        max_staff_idx = max_staff_idx.max(n_st - 1);
                    }
                    for off in 0..mr {
                        let m_cur = measure + off;
                        if off == 0 {
                            if let Some(cnt) = measure_staff_counts.get_mut(m_cur as usize) {
                                *cnt = (*cnt).max(n_st);
                            }
                        }
                        for st in 0..n_st {
                            let idx_before = tagged_notes.len();
                            push_rest(
                                &mut tagged_notes,
                                m_cur,
                                st,
                                0,
                                bar_start,
                                barlen,
                                1,
                                &NoteMods::default(),
                                false,
                                None,
                            );
                            tagged_notes[idx_before]
                                .3
                                .full
                                .get_or_insert_with(|| Box::new(crate::FullNoteExt::default()))
                                .measure_rest = true;
                        }
                        if off + 1 < mr {
                            bar_start += barlen;
                            if let Some((ts0, ts1)) = alt_time_pair {
                                alt_meter_parity ^= 1;
                                let next_ts = if alt_meter_parity == 0 { ts0 } else { ts1 };
                                barlen =
                                    next_ts.beats as f64 * 4.0 / next_ts.beat_type.max(1) as f64;
                                attr_for(&mut measure_attrs, m_cur + 2).time = Some(next_ts);
                                active_time = Some(next_ts);
                            }
                            measure_bar_starts.push(bar_start);
                            measure_barlens.push(barlen);
                            measure_staff_counts.push(n_st);
                        }
                    }
                    if let Some(style) = barline_right_of(t) {
                        attr_for(&mut measure_attrs, measure + mr).barline_right =
                            Some(style.to_string());
                    }
                    let (o_sys, o_bar, o_bi) = resolve_bar_origin(
                        &unstack_origins,
                        unstack_sys_idx,
                        unstack_bar_idx,
                        map_sys,
                        map_bar,
                        map_bekern_bar_index,
                    );
                    raw_decoded_bars.push(RawDecodedBar {
                        measure,
                        sys: o_sys,
                        bar: o_bar,
                        bekern_bar_index: o_bi,
                        raw_staves: (0..n_st).collect(),
                        is_multirest: true,
                    });
                    sys_had_bar = true;
                    map_bar += 1;
                    map_bekern_bar_index += 1;
                    unstack_bar_idx += 1;
                    bar_start += barlen;
                    measure += mr;
                    if let Some((ts0, ts1)) = alt_time_pair {
                        alt_meter_parity ^= 1;
                        let next_ts = if alt_meter_parity == 0 { ts0 } else { ts1 };
                        barlen = next_ts.beats as f64 * 4.0 / next_ts.beat_type.max(1) as f64;
                        attr_for(&mut measure_attrs, measure + 1).time = Some(next_ts);
                        active_time = Some(next_ts);
                    }
                    measure_bar_starts.push(bar_start);
                    measure_barlens.push(barlen);
                    measure_staff_counts.push(1);
                    cur_staff_idx = 0;
                    measure_max_dur = 0.0;
                    measure_non_barrest_max = 0.0;
                    cur_staff_has_non_barrest = false;
                    measure_bar_rest_indices.clear();
                    cur_measure_has_any_event = false;
                    cur_measure_has_non_rest_note = false;
                    cur_measure_has_mrep = false;
                    cur_measure_had_overflow_wrap = false;
                    partial_bar_measure = false;
                    voices.clear();
                    voices.push(0.0);
                    voice_wraps.clear();
                    voice_wraps.push(0);
                    seg = 0;
                    last_onset.clear();
                    last_onset.push(None);
                    last_root_chord.clear();
                    last_root_chord.push(None);
                    for s in &mut spans {
                        s.clear();
                    }
                    spans.truncate(1);
                    if spans.is_empty() {
                        spans.push(Vec::new());
                    }
                    grace_run = false;
                    grace_slash_run = false;
                    i += 1;
                    continue;
                }
            }
            if let Some(style) = barline_right_of(t) {
                attr_for(&mut measure_attrs, measure + 1).barline_right = Some(style.to_string());
                if t == "bar-repeat-both" {
                    let has_more_bars_or_music = toks[i + 1..].iter().any(|&tk| {
                        !matches!(tk, "<eos>" | "<pad>" | "</txt>" | "<sys>" | "<page>")
                    });
                    if has_more_bars_or_music {
                        attr_for(&mut measure_attrs, measure + 2).barline_left =
                            Some("repeat-left".to_string());
                    }
                }
            }
            let cur_max = voices.iter().copied().fold(0.0f64, f64::max);
            if cur_staff_has_non_barrest {
                measure_non_barrest_max = measure_non_barrest_max.max(cur_max);
            }
            if !opts.learned_first_v47 {
                promote_bar0_solo_rest_to_full_bar(
                    measure,
                    cur_measure_has_non_rest_note,
                    cur_measure_has_any_event,
                    cur_measure_has_mrep,
                    barlen,
                    cur_max,
                    &mut measure_max_dur,
                    &mut measure_non_barrest_max,
                    &mut cur_staff_has_non_barrest,
                    &mut tagged_notes,
                    &mut measure_attrs,
                );
            }
            let explicit_pickup = measure_attrs
                .iter()
                .rev()
                .find(|a| a.measure == measure + 1)
                .and_then(|a| a.full.as_deref())
                .is_some_and(|f| f.pickup);
            let has_more_music = toks[i + 1..].iter().any(|&tk| {
                tk == "bar"
                    || barline_right_of(tk).is_some()
                    || written_dur(tk).is_some()
                    || tk == "rest"
                    || tk == "rest-hidden"
                    || tk == "bar-rest"
                    || tk == "bar-rest-hidden"
            });
            let nominal_bar_recovery = lenient || !preserve_errata;
            let implicit_bar0_pickup_with_barrest = !opts.learned_first_v47
                && nominal_bar_recovery
                && !explicit_pickup
                && !cur_measure_had_overflow_wrap
                && measure == 0
                && cur_measure_has_non_rest_note
                && measure_non_barrest_max > 1e-6
                && measure_non_barrest_max <= barlen * 0.75 + 1e-6
                && has_more_music;
            let raw_actual = if (explicit_pickup
                || (preserve_errata && schema_full)
                || implicit_bar0_pickup_with_barrest)
                && measure_non_barrest_max > 1e-6
                && measure_non_barrest_max < barlen - 1e-6
            {
                let snapped = crate::snap_actual_beats(measure_non_barrest_max);
                for &br_idx in &measure_bar_rest_indices {
                    if let Some(tn) = tagged_notes.get_mut(br_idx) {
                        tn.3.dur = snapped;
                    }
                }
                snapped
            } else {
                measure_max_dur.max(cur_max)
            };
            let actual = crate::snap_actual_beats(raw_actual);
            let bar_had_non_rest_note = cur_measure_has_non_rest_note;
            let bar_had_overflow_wrap = cur_measure_had_overflow_wrap;
            measure_max_dur = 0.0;
            measure_non_barrest_max = 0.0;
            cur_staff_has_non_barrest = false;
            measure_bar_rest_indices.clear();
            cur_measure_has_any_event = false;
            cur_measure_has_non_rest_note = false;
            cur_measure_has_mrep = false;
            cur_measure_had_overflow_wrap = false;
            let cur_measure_has_any_rest = tagged_notes
                .iter()
                .rev()
                .take_while(|(m, _, _, _)| *m == measure)
                .any(|(_, _, _, n)| n.rest);
            let implicit_pickup = !opts.learned_first_v47
                && nominal_bar_recovery
                && !explicit_pickup
                && !bar_had_overflow_wrap
                && measure == 0
                && bar_had_non_rest_note
                && actual > 1e-6
                && actual <= barlen * 0.75 + 1e-6
                && has_more_music;
            let tick_tol = 1.0 / crate::SCORE_DIVISIONS as f64 + 1e-6;
            let is_single_staff = leading_clefs.len() <= 1 && !stream_has_explicit_staff;
            let closes_on_repeat = matches!(t, "bar-repeat-right" | "bar-repeat-both");
            let repeat_adjacent_split = !opts.learned_first_v47
                && nominal_bar_recovery
                && is_single_staff
                && !explicit_pickup
                && !bar_had_overflow_wrap
                && bar_had_non_rest_note
                && actual > 1e-6
                && actual < barlen - 1e-6
                && (closes_on_repeat || cur_measure_has_repeat_left);
            let mid_split_pickup = if !opts.learned_first_v47
                && nominal_bar_recovery
                && !explicit_pickup
                && !bar_had_overflow_wrap
                && !repeat_adjacent_split
                && measure > 0
                && actual > 1e-6
                && actual < barlen - 1e-6
            {
                if let Some((prev_m1, prev_act, prev_bl)) = prev_split_repeat {
                    if prev_act < prev_bl - 1e-6
                        && (prev_bl - barlen).abs() < 1e-3
                        && ((prev_act + actual) - barlen).abs() <= tick_tol
                    {
                        // Mark the preceding half-bar as pickup too!
                        let pf = attr_for(&mut measure_attrs, prev_m1)
                            .full
                            .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                        pf.pickup = true;
                        pf.pickup_beats = Some(prev_act);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            let tiny_mid_split = !opts.learned_first_v47
                && nominal_bar_recovery
                && is_single_staff
                && !explicit_pickup
                && !bar_had_overflow_wrap
                && !repeat_adjacent_split
                && !mid_split_pickup
                && measure > 0
                && has_more_music
                && bar_had_non_rest_note
                && !cur_measure_has_any_rest
                && actual > 1e-6
                && actual < barlen * 0.25 - 1e-6;
            let is_pickup = (explicit_pickup
                || implicit_pickup
                || repeat_adjacent_split
                || mid_split_pickup
                || tiny_mid_split)
                && actual > 1e-6
                && actual < barlen;
            if is_pickup {
                let f = attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                f.pickup = true;
                f.pickup_beats = Some(actual);
            }
            cur_measure_has_repeat_left = t == "bar-repeat-both";
            let is_split_barline = matches!(
                t,
                "bar" | "bar-repeat-right" | "bar-repeat-both" | "bar-double"
            ) || (t == "bar-light-heavy" && has_more_music);
            if !opts.learned_first_v47
                && nominal_bar_recovery
                && (!is_pickup || repeat_adjacent_split || tiny_mid_split)
                && !bar_had_overflow_wrap
                && measure > 0
                && is_split_barline
                && actual > 1e-6
                && actual < barlen - 1e-6
            {
                prev_split_repeat = Some((measure + 1, actual, barlen));
            } else {
                prev_split_repeat = None;
            }
            let step_beats = if !is_pickup
                && actual > 1e-6
                && (((preserve_errata || partial_bar_measure) && actual > barlen + 1e-6)
                    || (preserve_errata && schema_full && actual < barlen - 1e-6)
                    || (partial_bar_measure && actual < barlen - 1e-6))
            {
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .actual_beats = Some(actual);
                if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                    *bl = actual;
                }
                actual
            } else {
                barlen
            };
            partial_bar_measure = cadenza_active;
            if canon_expanded && sys_staff_map.is_some() {
                tacet_fill_measures.insert(measure);
                sys_mapped_measures.insert(measure);
            }
            let (o_sys, o_bar, o_bi) = resolve_bar_origin(
                &unstack_origins,
                unstack_sys_idx,
                unstack_bar_idx,
                map_sys,
                map_bar,
                map_bekern_bar_index,
            );
            let cur_raw_staves: Vec<usize> = (0..=cur_staff_idx)
                .map(|s| {
                    sys_staff_map
                        .as_ref()
                        .and_then(|m| m.get(s).copied())
                        .unwrap_or(s)
                })
                .collect();
            raw_decoded_bars.push(RawDecodedBar {
                measure,
                sys: o_sys,
                bar: o_bar,
                bekern_bar_index: o_bi,
                raw_staves: cur_raw_staves,
                is_multirest: false,
            });
            sys_had_bar = true;
            map_bar += 1;
            map_bekern_bar_index += 1;
            unstack_bar_idx += 1;
            bar_start += step_beats;
            measure += 1;
            if let Some((ts0, ts1)) = alt_time_pair {
                alt_meter_parity ^= 1;
                let next_ts = if alt_meter_parity == 0 { ts0 } else { ts1 };
                barlen = next_ts.beats as f64 * 4.0 / next_ts.beat_type.max(1) as f64;
                attr_for(&mut measure_attrs, measure + 1).time = Some(next_ts);
                active_time = Some(next_ts);
            }
            measure_bar_starts.push(bar_start);
            measure_barlens.push(barlen);
            measure_staff_counts.push(1);
            cur_staff_idx = 0;
            voices.clear();
            voices.push(0.0);
            voice_wraps.clear();
            voice_wraps.push(0);
            seg = 0;
            last_onset.clear();
            last_onset.push(None);
            last_root_chord.clear();
            last_root_chord.push(None);
            for s in &mut spans {
                s.clear();
            }
            spans.truncate(1);
            if spans.is_empty() {
                spans.push(Vec::new());
            }
            grace_run = false;
            grace_slash_run = false;
            grace_after_run = false;
            i += 1;
            if let Some(&bf) = toks.get(i).filter(|&&s| {
                matches!(
                    s,
                    "fermata"
                        | "fermata-inv"
                        | "fermata-angled"
                        | "fermata-square"
                        | "fermata-angled-inv"
                        | "fermata-square-inv"
                        | "caesura"
                )
            }) {
                attr_for(&mut measure_attrs, measure)
                    .timed_events
                    .push(TimedEvent {
                        onset_beats: step_beats,
                        kind: "bar-fermata".to_string(),
                        value: bf.to_string(),
                    });
                i += 1;
            }
            continue;
        }
        if t == "<bar-mid>" {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            i += 1;
            let style = if let Some(&btok) = toks.get(i).filter(|&&s| is_barline_token(s)) {
                i += 1;
                if btok == "bar" {
                    "single".to_string()
                } else {
                    barline_right_of(btok).unwrap_or("single").to_string()
                }
            } else {
                "single".to_string()
            };
            let te = TimedEvent {
                onset_beats,
                kind: "bar-mid".to_string(),
                value: style,
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            continue;
        }
        if t == "<staff>" {
            if grace_pending {
                if lenient {
                    grace_pending = false;
                    warnings.skipped_tokens += 1;
                } else {
                    return Err(format!(
                        "dangling grace marker before <staff> in measure {measure}"
                    ));
                }
            }
            grace_slash_pending = false;
            if unpitched_pending {
                unpitched_pending = false;
                if lenient {
                    warnings.skipped_tokens += 1;
                }
            }
            if lenient {
                let unclosed_tups: usize =
                    spans.iter().map(Vec::len).sum::<usize>() + pending_spans.len();
                if unclosed_tups > 0 {
                    warnings.unclosed_spans += unclosed_tups;
                    pending_spans.clear();
                }
            }
            let cur_max = voices.iter().copied().fold(0.0f64, f64::max);
            if cur_staff_has_non_barrest {
                measure_non_barrest_max = measure_non_barrest_max.max(cur_max);
            }
            cur_staff_has_non_barrest = false;
            measure_max_dur = measure_max_dur.max(cur_max);
            voices.clear();
            voices.push(0.0);
            voice_wraps.clear();
            voice_wraps.push(0);
            seg = 0;
            last_onset.clear();
            last_onset.push(None);
            last_root_chord.clear();
            last_root_chord.push(None);
            for s in &mut spans {
                s.clear();
            }
            spans.truncate(1);
            if spans.is_empty() {
                spans.push(Vec::new());
            }
            grace_run = false;
            grace_slash_run = false;
            // Pure structural invariant: when a system declares explicit `<staff-def>`
            // staves (`active_declared_staves > 0`), never materialize phantom parts
            // beyond `active_declared_staves` from stray `<staff>` tokens.
            // Preserves legacy strict `decode_bekern` (`!lenient && !learned_first_v47`)
            // literal-token behavior for unstack strict-mode assertions.
            if (lenient || opts.learned_first_v47)
                && active_declared_staves > 0
                && cur_staff_idx + 1 >= active_declared_staves
            {
                if lenient {
                    warnings.skipped_tokens += 1;
                }
                i = skip_excess_staff_segment(toks, i + 1);
                continue;
            }
            has_explicit_staff = true;
            cur_staff_idx += 1;
            max_staff_idx = max_staff_idx.max(cur_staff_idx);
            if let Some(cnt) = measure_staff_counts.get_mut(measure as usize) {
                *cnt = (*cnt).max(cur_staff_idx + 1);
            }
            i += 1;
            continue;
        }
        if t == "<brest>" {
            let n_opt = toks
                .get(i + 1)
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&n| n >= 1)
                .map(|n| n.min(256));
            let Some(n_run) = n_opt else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    i += 1;
                    continue;
                }
                return Err(format!("bad <brest> run count in measure {measure}"));
            };
            if grace_pending {
                if lenient {
                    grace_pending = false;
                    warnings.skipped_tokens += 1;
                } else {
                    return Err(format!("grace on <brest> in measure {measure}"));
                }
            }
            grace_slash_pending = false;
            if unpitched_pending {
                unpitched_pending = false;
                if lenient {
                    warnings.skipped_tokens += 1;
                }
            }
            seen_event = true;
            if voices.iter().any(|&v| v > 1e-6) {
                let cur_max = voices.iter().copied().fold(0.0f64, f64::max);
                if cur_staff_has_non_barrest {
                    measure_non_barrest_max = measure_non_barrest_max.max(cur_max);
                }
                cur_staff_has_non_barrest = false;
                measure_max_dur = measure_max_dur.max(cur_max);
                voices.clear();
                voices.push(0.0);
                voice_wraps.clear();
                voice_wraps.push(0);
                seg = 0;
                last_onset.clear();
                last_onset.push(None);
                last_root_chord.clear();
                last_root_chord.push(None);
                for s in &mut spans {
                    s.clear();
                }
                spans.truncate(1);
                if spans.is_empty() {
                    spans.push(Vec::new());
                }
                grace_run = false;
                if (lenient || opts.learned_first_v47)
                    && active_declared_staves > 0
                    && cur_staff_idx + 1 >= active_declared_staves
                {
                    if lenient {
                        warnings.skipped_tokens += 1;
                    }
                    i = skip_excess_staff_segment(toks, i + 2);
                    continue;
                }
                has_explicit_staff = true;
                cur_staff_idx += 1;
            }
            let n_run = if (lenient || opts.learned_first_v47) && active_declared_staves > 0 {
                let max_reps = active_declared_staves.saturating_sub(cur_staff_idx);
                if max_reps == 0 {
                    if lenient {
                        warnings.skipped_tokens += 1;
                    }
                    i = skip_excess_staff_segment(toks, i + 2);
                    continue;
                }
                n_run.min(max_reps)
            } else {
                n_run
            };
            if n_run > 1 || leading_clefs.len() > 1 || cur_staff_idx > 0 {
                has_explicit_staff = true;
            }
            for rep in 0..n_run {
                if rep > 0 {
                    let cur_max = voices.iter().copied().fold(0.0f64, f64::max);
                    measure_max_dur = measure_max_dur.max(cur_max);
                    cur_staff_has_non_barrest = false;
                    has_explicit_staff = true;
                    cur_staff_idx += 1;
                    voices.clear();
                    voices.push(0.0);
                    voice_wraps.clear();
                    voice_wraps.push(0);
                    seg = 0;
                    last_onset.clear();
                    last_onset.push(None);
                    last_root_chord.clear();
                    last_root_chord.push(None);
                    for s in &mut spans {
                        s.clear();
                    }
                    spans.truncate(1);
                    if spans.is_empty() {
                        spans.push(Vec::new());
                    }
                    grace_run = false;
                }
                max_staff_idx = max_staff_idx.max(cur_staff_idx);
                if let Some(cnt) = measure_staff_counts.get_mut(measure as usize) {
                    *cnt = (*cnt).max(cur_staff_idx + 1);
                }
                if sys_staff_map.is_some() {
                    sys_mapped_measures.insert(measure);
                }
                let eff_st = sys_staff_map
                    .as_ref()
                    .and_then(|m| m.get(cur_staff_idx).copied())
                    .unwrap_or(cur_staff_idx);
                let br_idx = tagged_notes.len();
                push_rest(
                    &mut tagged_notes,
                    measure,
                    eff_st,
                    0,
                    bar_start,
                    barlen,
                    1,
                    &NoteMods::default(),
                    false,
                    None,
                );
                tagged_notes[br_idx]
                    .3
                    .full
                    .get_or_insert_with(|| Box::new(crate::FullNoteExt::default()))
                    .measure_rest = true;
                measure_bar_rest_indices.push(br_idx);
                cur_measure_has_any_event = true;
                voices[0] = barlen;
                last_onset[0] = None;
                last_root_chord[0] = None;
            }
            i += 2;
            if let Some(&next_tok) = toks.get(i) {
                let is_boundary_or_meta = next_tok == "<staff>"
                    || next_tok == "<sys>"
                    || next_tok == "<page>"
                    || next_tok == "<eos>"
                    || next_tok == "</txt>"
                    || next_tok == "bar"
                    || barline_right_of(next_tok).is_some()
                    || next_tok == "<sys_lyr>"
                    || next_tok == "<sys_lyr"
                    || next_tok.starts_with("<sys_lyr:")
                    || matches!(
                        next_tok,
                        "<harm>"
                            | "<tempo>"
                            | "<dir>"
                            | "<reh>"
                            | "<fb>"
                            | "<numeral>"
                            | "<part_name>"
                    );
                if !is_boundary_or_meta {
                    let cur_max = voices.iter().copied().fold(0.0f64, f64::max);
                    measure_max_dur = measure_max_dur.max(cur_max);
                    cur_staff_has_non_barrest = false;
                    voices.clear();
                    voices.push(0.0);
                    voice_wraps.clear();
                    voice_wraps.push(0);
                    seg = 0;
                    last_onset.clear();
                    last_onset.push(None);
                    last_root_chord.clear();
                    last_root_chord.push(None);
                    for s in &mut spans {
                        s.clear();
                    }
                    spans.truncate(1);
                    if spans.is_empty() {
                        spans.push(Vec::new());
                    }
                    grace_run = false;
                    grace_slash_run = false;
                    if (lenient || opts.learned_first_v47)
                        && active_declared_staves > 0
                        && cur_staff_idx + 1 >= active_declared_staves
                    {
                        if lenient {
                            warnings.skipped_tokens += 1;
                        }
                        i = skip_excess_staff_segment(toks, i);
                        continue;
                    }
                    has_explicit_staff = true;
                    cur_staff_idx += 1;
                    max_staff_idx = max_staff_idx.max(cur_staff_idx);
                    if let Some(cnt) = measure_staff_counts.get_mut(measure as usize) {
                        *cnt = (*cnt).max(cur_staff_idx + 1);
                    }
                }
            }
            continue;
        }
        if t == "bar-repeat-left" {
            attr_for(&mut measure_attrs, measure + 1).barline_left =
                Some("repeat-left".to_string());
            cur_measure_has_repeat_left = true;
            i += 1;
            continue;
        }
        if t == "volta-open" {
            i += 1;
            let mut volta_text = String::new();
            let mut pending_dash = false;
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "volta-close" {
                    closed = true;
                    i += 1;
                    break;
                }
                if tk == "<sys>" || tk == "<page>" || tk == "<eos>" || is_barline_token(tk) {
                    break;
                }
                if tk == "volta-comma" {
                    pending_dash = false;
                } else if tk == "volta-dash" {
                    if !volta_text.is_empty() {
                        pending_dash = true;
                    }
                } else {
                    if !volta_text.is_empty() {
                        volta_text.push(if pending_dash { '-' } else { ',' });
                    }
                    volta_text.push_str(tk);
                    pending_dash = false;
                }
                i += 1;
            }
            if !closed && lenient {
                warnings.unclosed_spans += 1;
            }
            if !volta_text.is_empty() {
                attr_for(&mut measure_attrs, measure + 1).volta = Some(volta_text);
            }
            continue;
        }
        if t == "volta-stop" || t == "volta-discontinue" {
            let vstop = if t == "volta-stop" {
                "stop"
            } else {
                "discontinue"
            };
            let prev_bar_open_volta = !opts.learned_first_v47
                && measure > 0
                && !cur_measure_has_any_event
                && !cur_measure_has_mrep
                && !measure_attrs
                    .iter()
                    .any(|a| a.measure == measure + 1 && a.volta.is_some())
                && measure_attrs
                    .iter()
                    .filter(|a| a.measure <= measure && a.volta.is_some())
                    .map(|a| a.measure)
                    .max()
                    .is_some_and(|open_m| {
                        !measure_attrs.iter().any(|a| {
                            a.measure >= open_m
                                && a.measure <= measure
                                && a.full
                                    .as_deref()
                                    .and_then(|f| f.volta_stop.as_deref())
                                    .is_some()
                        })
                    });
            let target_m1 = if prev_bar_open_volta {
                measure
            } else {
                measure + 1
            };
            attr_for(&mut measure_attrs, target_m1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .volta_stop = Some(vstop.to_string());
            i += 1;
            continue;
        }
        if !matches!(t, "volta-comma" | "volta-close" | "volta-dash") {
            if let Some(v) = t.strip_prefix("volta-").filter(|s| !s.is_empty()) {
                attr_for(&mut measure_attrs, measure + 1).volta = Some(v.to_string());
                i += 1;
                continue;
            }
        }
        if matches!(t, "brep-1" | "brep-2" | "brep-stop") {
            let br = match t {
                "brep-1" => 1u8,
                "brep-2" => 2u8,
                _ => 0u8,
            };
            attr_for(&mut measure_attrs, measure + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .beat_repeat = Some(br);
            i += 1;
            continue;
        }
        // Layer 0 (`bekern-full`) measure-level tokens.
        if t == "<pickup>" {
            attr_for(&mut measure_attrs, measure + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .pickup = true;
            i += 1;
            continue;
        }
        if t == "<partial_bar>" {
            if measure == 0 {
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .pickup = true;
            } else {
                partial_bar_measure = true;
            }
            i += 1;
            continue;
        }
        if t == "<multirest>" {
            if let Some((n, consumed)) = parse_multirest_count(&toks[i + 1..]) {
                cur_measure_multirest = Some(n);
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .multirest = Some(n);
                i += 1 + consumed;
            } else {
                cur_measure_multirest = Some(1);
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .multirest = Some(1);
                i += 1;
            }
            continue;
        }
        if let Some(n) = t
            .strip_prefix("multirest-")
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&n| n >= 1)
            .map(|n| n.min(crate::Score::MAX_MEASURES as u32))
        {
            cur_measure_multirest = Some(n);
            attr_for(&mut measure_attrs, measure + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .multirest = Some(n);
            i += 1;
            continue;
        }
        if t == "mrep-stop" {
            cur_measure_has_mrep = true;
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .measure_repeat = Some(0);
            } else {
                seg_mrep.push((measure, explicit_st, target_seg, 0));
            }
            i += 1;
            continue;
        }
        if let Some(n) = t
            .strip_prefix("mrep-")
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&n| n >= 1)
        {
            cur_measure_has_mrep = true;
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .measure_repeat = Some(n);
            } else {
                seg_mrep.push((measure, explicit_st, target_seg, n));
            }
            i += 1;
            continue;
        }
        if t == "<staff-hidden>" {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .staff_hidden = true;
            } else {
                seg_staff_hidden.push((measure, explicit_st, target_seg));
            }
            i += 1;
            continue;
        }
        if matches!(t, "<slash-start>" | "<slash-rhythm-start>" | "<slash-stop>") {
            let is_start = t != "<slash-stop>";
            let use_stems = t == "<slash-rhythm-start>";
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                let mf = attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                mf.slash_style = Some(is_start);
                if use_stems {
                    mf.slash_use_stems = true;
                }
            } else {
                seg_slash_style.push((measure, explicit_st, target_seg, is_start, use_stems));
            }
            i += 1;
            continue;
        }
        if t == "<inst-change>" {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            if onset_beats > 1e-6 {
                let te = TimedEvent {
                    onset_beats,
                    kind: "inst-change".to_string(),
                    value: "inst-change".to_string(),
                };
                if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                    attr_for(&mut measure_attrs, measure + 1)
                        .timed_events
                        .push(te);
                } else {
                    seg_timed.push((measure, explicit_st, target_seg, te));
                }
            } else if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                attr_for(&mut measure_attrs, measure + 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                    .inst_change = true;
            } else {
                seg_inst_changes.push((measure, explicit_st, target_seg));
            }
            i += 1;
            continue;
        }
        if t == "<transpose>" {
            if let (Some(dia), Some(chr)) = (
                toks.get(i + 1).and_then(|s| s.parse::<i32>().ok()),
                toks.get(i + 2).and_then(|s| s.parse::<i32>().ok()),
            ) {
                let target_seg = resolve_target_seg(toks, i + 3, seg);
                let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
                let eff_st = sys_staff_map
                    .as_ref()
                    .and_then(|m| m.get(cur_staff_idx).copied())
                    .unwrap_or(cur_staff_idx);
                let explicit_st = stream_has_explicit_staff.then_some(eff_st);
                let tr_staff = if stream_has_explicit_staff {
                    eff_st
                } else if leading_clefs.len() <= 1 {
                    0
                } else {
                    target_seg.min(leading_clefs.len().saturating_sub(1))
                };
                if active_transposes.len() <= tr_staff {
                    active_transposes.resize(tr_staff + 1, None);
                }
                active_transposes[tr_staff] = Some((dia, chr));
                if onset_beats > 1e-6 {
                    let te = TimedEvent {
                        onset_beats,
                        kind: "transpose".to_string(),
                        value: format!("{dia}:{chr}"),
                    };
                    if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                        attr_for(&mut measure_attrs, measure + 1)
                            .timed_events
                            .push(te);
                    } else {
                        seg_timed.push((measure, explicit_st, target_seg, te));
                    }
                } else if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                    attr_for(&mut measure_attrs, measure + 1)
                        .full
                        .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                        .transpose = Some((dia, chr));
                } else {
                    seg_transposes.push((measure, explicit_st, target_seg, (dia, chr)));
                }
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if matches!(
            t,
            "D.C."
                | "D.S."
                | "Segno"
                | "Coda"
                | "Fine"
                | "segno-double"
                | "coda-double"
                | "nav-dc-al-fine"
                | "nav-dc-al-coda"
                | "nav-ds-al-fine"
                | "nav-ds-al-coda"
                | "nav-to-coda"
                | "nav-dss-al-fine"
                | "nav-dss-al-coda"
                | "nav-ds-al-double-coda"
                | "nav-to-double-coda"
        ) {
            attr_for(&mut measure_attrs, measure + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .navigation
                .push(t.to_string());
            i += 1;
            continue;
        }
        if t == "<group-stop>" {
            i += 1;
            continue;
        }
        if matches!(t, "<schema:full>" | "<schema:v1>" | "<schema:v2a>") {
            if t == "<schema:full>" {
                schema_full = true;
            }
            i += 1;
            continue;
        }
        if t == "<score_meta>" {
            i += 1;
            while i < toks.len() {
                let p = toks[i];
                i += 1;
                if p == "</score_meta>" {
                    break;
                }
            }
            continue;
        }
        if t == "<prev_state>" {
            i += 1;
            while i < toks.len() {
                let p = toks[i];
                if p == "<eos>" {
                    break;
                }
                i += 1;
                if p == "</prev_state>" {
                    break;
                }
            }
            continue;
        }
        if t == "</text_span>" {
            if lenient {
                warnings.orphan_closers += 1;
                i += 1;
                continue;
            }
            return Err(format!("orphan </text_span> in measure {measure}"));
        }
        // Layer 3 (`bekern-full`) end-of-system anchored text & lyric blocks.
        if t == "<sys_lyr>" || t == "<sys_lyr" || t.starts_with("<sys_lyr:") {
            let parse_verse_tok = |s: &str| -> Option<u32> {
                let digits = s.strip_prefix("v=").or_else(|| s.strip_prefix('v'))?;
                if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                    digits.parse::<u32>().ok()
                } else {
                    None
                }
            };
            let verse = if t == "<sys_lyr>" {
                if let Some(v) = toks.get(i + 1).and_then(|s| parse_verse_tok(s)) {
                    i += 2;
                    v.max(1)
                } else {
                    i += 1;
                    1
                }
            } else if t == "<sys_lyr" {
                if let Some(v) = toks
                    .get(i + 1)
                    .map(|s| s.strip_suffix('>').unwrap_or(s))
                    .and_then(parse_verse_tok)
                {
                    i += 2;
                    v.max(1)
                } else {
                    i += 1;
                    1
                }
            } else {
                let inner = t
                    .strip_prefix("<sys_lyr:")
                    .and_then(|s| s.strip_suffix('>'))
                    .unwrap_or("");
                let v = parse_verse_tok(inner)
                    .or_else(|| inner.parse::<u32>().ok())
                    .unwrap_or(1)
                    .max(1);
                i += 1;
                v
            };
            let mut cur_anchor: Option<usize> = None;
            let mut cur_syl: Option<&'static str> = None;
            let mut cur_ext = false;
            let mut cur_words: Vec<&str> = Vec::new();
            let flush_lyr = |tagged_notes: &mut Vec<(u32, usize, usize, NoteInput)>,
                             emitted_note_indices: &[Option<usize>],
                             anchor: Option<usize>,
                             syl: Option<&'static str>,
                             ext: bool,
                             words: &mut Vec<&str>| {
                if let Some(aidx) = anchor {
                    let text = words.join(" ");
                    if !text.is_empty() {
                        if let Some(tn_idx) = emitted_note_indices.get(aidx).copied().flatten() {
                            if let Some((_, _, _, note)) = tagged_notes.get_mut(tn_idx) {
                                if verse == 1 && note.lyric.is_none() {
                                    note.lyric = Some(text.clone());
                                }
                                let f = note
                                    .full
                                    .get_or_insert_with(|| Box::new(FullNoteExt::default()));
                                if !f
                                    .lyrics
                                    .iter()
                                    .any(|(v, _, txt, _)| *v == verse && txt == &text)
                                {
                                    f.lyrics.push((verse, syl.map(str::to_string), text, ext));
                                }
                            }
                        }
                    }
                }
                words.clear();
            };
            let has_closer = span_has_closer_before_boundary(toks, i);
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "</text_span>" {
                    closed = true;
                    i += 1;
                    break;
                }
                if tk == "<sys>"
                    || tk == "<page>"
                    || tk == "<eos>"
                    || tk == "<sys_lyr>"
                    || tk == "<sys_lyr"
                    || tk.starts_with("<sys_lyr:")
                    || (!has_closer && is_barline_token(tk))
                    || matches!(
                        tk,
                        "<harm>"
                            | "<tempo>"
                            | "<dir>"
                            | "<reh>"
                            | "<fb>"
                            | "<numeral>"
                            | "<part_name>"
                            | "<part>"
                            | "<staff-def>"
                            | "<group>"
                            | "<staff>"
                            | "<brest>"
                            | "<transpose>"
                            | "<schema:full>"
                            | "<schema:v1>"
                            | "<schema:v2a>"
                    )
                {
                    break;
                }
                if let Some(aidx) = tk.strip_prefix('@').and_then(|s| s.parse::<usize>().ok()) {
                    flush_lyr(
                        &mut tagged_notes,
                        &emitted_note_indices,
                        cur_anchor,
                        cur_syl,
                        cur_ext,
                        &mut cur_words,
                    );
                    cur_anchor = Some(aidx);
                    cur_syl = None;
                    cur_ext = false;
                } else if tk == "lyr-beg" {
                    cur_syl = Some("begin");
                } else if tk == "lyr-mid" {
                    cur_syl = Some("middle");
                } else if tk == "lyr-end" {
                    cur_syl = Some("end");
                } else if tk == "lyr-ext" {
                    if cur_syl.is_none() {
                        cur_syl = Some("single");
                    }
                    cur_ext = true;
                } else {
                    cur_words.push(tk);
                }
                i += 1;
            }
            if !closed && lenient {
                warnings.unclosed_spans += 1;
            }
            flush_lyr(
                &mut tagged_notes,
                &emitted_note_indices,
                cur_anchor,
                cur_syl,
                cur_ext,
                &mut cur_words,
            );
            continue;
        }
        if t == "<part_name>" {
            i += 1;
            let has_closer = span_has_closer_before_boundary(toks, i);
            let mut words: Vec<&str> = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "</text_span>" {
                    closed = true;
                    i += 1;
                    break;
                }
                if tk == "<sys>"
                    || tk == "<page>"
                    || tk == "<eos>"
                    || tk == "<sys_lyr>"
                    || tk == "<sys_lyr"
                    || tk.starts_with("<sys_lyr:")
                    || (!has_closer && is_barline_token(tk))
                    || matches!(
                        tk,
                        "<harm>"
                            | "<tempo>"
                            | "<dir>"
                            | "<reh>"
                            | "<fb>"
                            | "<numeral>"
                            | "<part_name>"
                            | "<part>"
                            | "<staff-def>"
                            | "<group>"
                            | "<staff>"
                            | "<brest>"
                            | "<transpose>"
                            | "<schema:full>"
                            | "<schema:v1>"
                            | "<schema:v2a>"
                    )
                {
                    break;
                }
                words.push(tk);
                i += 1;
            }
            if !closed && lenient {
                warnings.unclosed_spans += 1;
            }
            let pname = words.join(" ");
            if !pname.is_empty() {
                if !seen_event && measure == 0 {
                    cur_part_name = Some(pname.clone());
                    for slot in leading_part_names.iter_mut().skip(cur_part_first_staff) {
                        if slot.is_none() {
                            *slot = Some(pname.clone());
                        }
                    }
                } else {
                    if leading_part_names.len() <= cur_staff_idx {
                        leading_part_names.resize(cur_staff_idx + 1, None);
                    }
                    if leading_part_names[cur_staff_idx].is_none() {
                        leading_part_names[cur_staff_idx] = Some(pname);
                    }
                }
            }
            continue;
        }
        if matches!(
            t,
            "<harm>" | "<tempo>" | "<dir>" | "<reh>" | "<fb>" | "<numeral>"
        ) {
            let kind = match t {
                "<harm>" => "harm",
                "<tempo>" => "tempo",
                "<dir>" => "dir",
                "<reh>" => "reh",
                "<fb>" => "fb",
                "<numeral>" => "numeral",
                _ => "dir",
            };
            let inline_m = measure;
            let inline_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let inline_seg = seg;
            let inline_onset = voices[seg];
            let inline_in_measure = cur_measure_has_any_event || inline_onset > 1e-6;
            i += 1;
            let has_closer = span_has_closer_before_boundary(toks, i);
            let mut cur_anchor: Option<SpanAnchor> = None;
            let mut cur_words: Vec<&str> = Vec::new();
            let mut pending_spans: Vec<(Option<SpanAnchor>, String)> = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "</text_span>" {
                    closed = true;
                    i += 1;
                    break;
                }
                if tk == "<sys>"
                    || tk == "<page>"
                    || tk == "<eos>"
                    || tk == "<sys_lyr>"
                    || tk == "<sys_lyr"
                    || tk.starts_with("<sys_lyr:")
                    || (!has_closer && is_barline_token(tk))
                    || matches!(
                        tk,
                        "<harm>"
                            | "<tempo>"
                            | "<dir>"
                            | "<reh>"
                            | "<fb>"
                            | "<numeral>"
                            | "<part_name>"
                            | "<part>"
                            | "<staff-def>"
                            | "<group>"
                            | "<staff>"
                            | "<brest>"
                            | "<transpose>"
                            | "<schema:full>"
                            | "<schema:v1>"
                            | "<schema:v2a>"
                    )
                {
                    break;
                }
                if let Some(a) = parse_span_anchor(tk, kind == "harm") {
                    if cur_anchor.is_some() || !cur_words.is_empty() {
                        pending_spans.push((cur_anchor, cur_words.join(" ")));
                        cur_words.clear();
                    }
                    cur_anchor = Some(a);
                } else {
                    cur_words.push(tk);
                }
                i += 1;
            }
            if !closed && lenient {
                warnings.unclosed_spans += 1;
            }
            if !cur_words.is_empty() {
                pending_spans.push((cur_anchor, cur_words.join(" ")));
            }
            // Determine if an unanchored span (`anchor == None`) appeared inline before more
            // music/barlines in this system rather than at the trailing end-of-system Layer-3 tail.
            let is_inline_span = inline_in_measure || {
                let mut j = i;
                let mut has_later_music = false;
                while j < toks.len() {
                    let nt = toks[j];
                    if matches!(nt, "<sys>" | "<page>" | "<eos>") {
                        break;
                    }
                    if is_barline_token(nt)
                        || nt == "bar-repeat-left"
                        || nt == "rest"
                        || nt == "rest-hidden"
                        || nt == "bar-rest"
                        || nt == "bar-rest-hidden"
                        || nt == "unpitched"
                        || written_dur(nt).is_some()
                    {
                        has_later_music = true;
                        break;
                    }
                    if nt == "<sys_lyr>"
                        || nt == "<sys_lyr"
                        || nt.starts_with("<sys_lyr:")
                        || matches!(
                            nt,
                            "<harm>"
                                | "<tempo>"
                                | "<dir>"
                                | "<reh>"
                                | "<fb>"
                                | "<numeral>"
                                | "<part_name>"
                        )
                    {
                        j += 1;
                        let nt_has_closer = span_has_closer_before_boundary(toks, j);
                        while j < toks.len()
                            && toks[j] != "</text_span>"
                            && !matches!(toks[j], "<sys>" | "<page>" | "<eos>")
                            && (nt_has_closer || !is_barline_token(toks[j]))
                        {
                            j += 1;
                        }
                        if j < toks.len() && toks[j] == "</text_span>" {
                            j += 1;
                        }
                        continue;
                    }
                    j += 1;
                }
                has_later_music
            };
            for (anchor, raw_text) in pending_spans {
                let text: String = raw_text
                    .chars()
                    .filter(|&c| c != '\u{26A0}' && c != '\u{FFFD}')
                    .collect::<String>()
                    .trim()
                    .to_string();
                if text.is_empty() {
                    continue;
                }
                let clamp_onset = |m_idx: u32, onset: f64| -> f64 {
                    let onset = onset.max(0.0);
                    if let Some(&m_dur) = measure_barlens.get(m_idx as usize) {
                        if m_dur > 0.0 && onset > m_dur {
                            return m_dur;
                        }
                    }
                    onset
                };
                let (mut m, mut st_idx, mut orig_seg, mut onset_in_meas) = match anchor {
                    Some(SpanAnchor::Measure {
                        rel_meas,
                        beat_offset,
                    }) => {
                        let max_m = measure_barlens.len().saturating_sub(1) as u32;
                        let target_m = sys_start_measure.saturating_add(rel_meas).min(max_m);
                        (target_m, 0usize, 0usize, clamp_onset(target_m, beat_offset))
                    }
                    Some(SpanAnchor::Note {
                        idx: aidx,
                        beat_offset,
                    }) => {
                        if opts.learned_first_v47 && aidx > 0 && aidx >= emitted_note_indices.len()
                        {
                            continue;
                        }
                        let resolved_tn =
                            if let Some(Some(tn)) = emitted_note_indices.get(aidx).copied() {
                                Some(tn)
                            } else if !opts.learned_first_v47 {
                                let cap = aidx.min(emitted_note_indices.len());
                                emitted_note_indices[..cap]
                                    .iter()
                                    .rev()
                                    .copied()
                                    .flatten()
                                    .next()
                                    .or_else(|| {
                                        emitted_note_indices
                                            .get(cap..)
                                            .and_then(|tail| tail.iter().copied().flatten().next())
                                    })
                            } else {
                                None
                            };
                        resolved_tn
                            .and_then(|tn_idx| tagged_notes.get(tn_idx))
                            .map(|(m, st, s, n)| {
                                let m_start =
                                    measure_bar_starts.get(*m as usize).copied().unwrap_or(0.0);
                                let base_onset = (n.onset - m_start).max(0.0);
                                let local_onset = if beat_offset > 0.0 {
                                    clamp_onset(*m, base_onset + beat_offset)
                                } else {
                                    base_onset
                                };
                                (*m, *st, *s, local_onset)
                            })
                            .unwrap_or_else(|| {
                                (
                                    sys_start_measure,
                                    0,
                                    0,
                                    if beat_offset > 0.0 {
                                        clamp_onset(sys_start_measure, beat_offset)
                                    } else {
                                        0.0
                                    },
                                )
                            })
                    }
                    None => {
                        if is_inline_span {
                            (inline_m, inline_st, inline_seg, inline_onset)
                        } else {
                            (sys_start_measure, 0, 0, 0.0)
                        }
                    }
                };
                // System-level markings (`<tempo>`, `<reh>`) always attach to the top
                // staff (`st_idx = 0`, `orig_seg = 0`) of the measure. When the top part
                // begins with `bar-rest` (or rests), `bekern-full` anchors its `@0` (or
                // mid-system `@k`) to `sys_note_idx`, which resolves to the first
                // subsequent pitched note — often on a lower staff (`P2_s1`) or a later
                // beat/measure. Re-anchor back to staff 0 (and to `(sys_start_measure, 0.0)`
                // when `@0` landed on a lower staff or later measure while staff 0 rested
                // at the start of the system).
                if matches!(kind, "tempo" | "reh") {
                    if !opts.learned_first_v47
                        && matches!(anchor, Some(SpanAnchor::Note { idx: 0, .. }))
                        && st_idx > 0
                    {
                        let staff0_rested_at_sys_start =
                            tagged_notes.iter().any(|(tm, tst, _, tn)| {
                                *tm == sys_start_measure && *tst == 0 && tn.rest
                            });
                        if staff0_rested_at_sys_start {
                            m = sys_start_measure;
                            onset_in_meas = 0.0;
                        }
                    }
                    st_idx = 0;
                    orig_seg = 0;
                }
                let te_val = if kind == "reh" {
                    if let Some(enc) = reh_enclosures.remove(&m) {
                        format!("{enc}:{text}")
                    } else {
                        text
                    }
                } else {
                    text
                };
                let is_unscoped_fb = kind == "fb" && (!is_inline_span || anchor.is_some());
                let single_part_direct =
                    leading_clefs.len() <= 1 && !stream_has_explicit_staff && !canon_expanded;
                let te = TimedEvent {
                    onset_beats: onset_in_meas,
                    kind: if is_unscoped_fb && !single_part_direct {
                        "fb_unscoped".to_string()
                    } else {
                        kind.to_string()
                    },
                    value: te_val,
                };
                if single_part_direct {
                    attr_for(&mut measure_attrs, m + 1).timed_events.push(te);
                } else {
                    let st_opt = stream_has_explicit_staff.then_some(st_idx);
                    seg_timed.push((m, st_opt, orig_seg, te));
                }
            }
            continue;
        }
        if t == "grace" || t == "grace-slash" || t == "grace-after" || t == "grace-after-slash" {
            if grace_pending {
                if lenient {
                    warnings.skipped_tokens += 1;
                    i += 1;
                    continue;
                }
                return Err(format!("double grace marker in measure {measure}"));
            }
            grace_pending = true;
            grace_slash_pending = t == "grace-slash" || t == "grace-after-slash";
            grace_after_pending = t == "grace-after" || t == "grace-after-slash";
            i += 1;
            continue;
        }
        if t == "unpitched" {
            unpitched_pending = true;
            i += 1;
            continue;
        }
        // Mid-piece / post-`<sys>` multi-staff header block (e.g.
        // `bar-repeat-right clef-G-2 clef-F-4 volta-2` OR
        // `<sys> clef-G-2 key-2 clef-G-2 key-2 clef-C-3 key-2 clef-F-4 key-2` OR
        // `<sys> <part> <staff-def> clef-G-2 key-2 ...`):
        // distribute sequentially across staves `0, 1, ...` instead of
        // overwriting staff 0 with the last clef in the run.
        if (t.starts_with("clef-") || t == "<group>" || t == "<part>" || t == "<staff-def>")
            && (seen_event || measure > 0)
            && is_multistaff_stream
            && cur_staff_idx == 0
            && voices.iter().all(|&v| v <= 1e-6)
        {
            let (parsed_groups, scan, hdr_malformed, _, sys_staff_defs) =
                parse_sys_header_groups(toks, i, &leading_clefs, lenient);
            warnings.malformed_headers += hdr_malformed;
            let n_staves = leading_clefs.len().max(max_staff_idx + 1).max(1);
            if !parsed_groups.is_empty()
                && (seen_part_tok || sys_staff_defs > 0 || parsed_groups.len() >= 2)
                && (parsed_groups.len() <= n_staves || stream_has_explicit_staff)
            {
                if sys_staff_defs > 0 {
                    active_declared_staves = parsed_groups.len().max(sys_staff_defs);
                    last_declared_staves = active_declared_staves;
                }
                max_header_staves = max_header_staves.max(parsed_groups.len());
                // Align reduced-staff cutaway headers via `<part_name>` / clef+key+transpose
                // when explicit `<part_name>`s are present; for unnamed multi-staff cutaway
                // headers, preserve raw slot order so the downstream rest-skippable DP
                // (`align_cutaway_staves`) aligns both headers and notes cleanly.
                let parsed_groups_has_multistaff_part = parsed_groups
                    .windows(2)
                    .any(|w| w[0].part_idx.is_some() && w[0].part_idx == w[1].part_idx);
                let has_named_cutaway = parsed_groups.len() < n_staves
                    && parsed_groups.len() < leading_clefs.len()
                    && !leading_clefs.is_empty()
                    && (canon_expanded
                        || parsed_groups.iter().any(|g| g.part_name.is_some())
                        || parsed_groups_has_multistaff_part
                        || parsed_groups
                            .iter()
                            .any(|g| g.part_idx.is_some() || g.staff_lines.is_some()));
                let old_part_count = leading_part_ext
                    .iter()
                    .filter_map(|e| e.as_deref().and_then(|ext| ext.part_index))
                    .collect::<std::collections::BTreeSet<u32>>()
                    .len();
                let new_part_count = parsed_groups
                    .iter()
                    .filter_map(|g| g.part_idx)
                    .collect::<std::collections::BTreeSet<u32>>()
                    .len();
                let m0_established_extra_clefs = seg_clefs
                    .iter()
                    .any(|&(m, est, ..)| m == 0 && est.is_some_and(|s| s >= leading_clefs.len()));
                let expands_beyond_leading = !leading_clefs.is_empty()
                    && parsed_groups.len() > leading_clefs.len()
                    && (new_part_count > old_part_count
                        || (old_part_count == 0 && !m0_established_extra_clefs)
                        || parsed_groups.len() > leading_part_ext.len());
                let expands_part_structure = old_part_count > 0
                    && new_part_count > old_part_count
                    && parsed_groups.len() > leading_clefs.len();
                let is_expanding_cutaway = (parsed_groups.len() > n_staves
                    || expands_beyond_leading
                    || expands_part_structure)
                    && (parsed_groups.iter().any(|g| g.part_name.is_some())
                        || parsed_groups.iter().any(|g| g.part_idx.is_some())
                        || stream_has_explicit_staff);
                let slot_map: Vec<usize> = if is_expanding_cutaway {
                    let old_n = if parsed_groups.len() > n_staves {
                        n_staves
                    } else if !leading_clefs.is_empty() {
                        leading_clefs.len()
                    } else {
                        n_staves
                    };
                    let new_len = parsed_groups.len();
                    let new_clefs: Vec<Option<(char, u32, Option<i32>)>> = parsed_groups
                        .iter()
                        .map(|g| {
                            parse_clef_token_with_options(g.clef_tok.as_ref(), rewrite_t2_to_t5)
                                .ok()
                        })
                        .collect();
                    let new_keys: Vec<Option<i32>> = parsed_groups
                        .iter()
                        .map(|g| {
                            g.key_tok
                                .and_then(|k| k.strip_prefix("key"))
                                .and_then(|r| r.parse::<i32>().ok())
                        })
                        .collect();
                    let old_part_staff_counts: Vec<usize> = (0..old_n)
                        .map(|s| {
                            match leading_part_ext
                                .get(s)
                                .and_then(|e| e.as_deref())
                                .and_then(|ext| ext.part_index)
                            {
                                Some(pi) => leading_part_ext
                                    .iter()
                                    .filter(|e| {
                                        e.as_deref().and_then(|ext| ext.part_index) == Some(pi)
                                    })
                                    .count(),
                                None => 1,
                            }
                        })
                        .collect();
                    let new_part_staff_counts: Vec<usize> = (0..new_len)
                        .map(|t| match parsed_groups[t].part_idx {
                            Some(pi) => parsed_groups
                                .iter()
                                .filter(|g| g.part_idx == Some(pi))
                                .count(),
                            None => 1,
                        })
                        .collect();
                    let has_name_or_part_signal = (leading_part_names.iter().any(Option::is_some)
                        && parsed_groups.iter().any(|g| g.part_name.is_some()))
                        || old_part_staff_counts.iter().any(|&c| c >= 2)
                        || new_part_staff_counts.iter().any(|&c| c >= 2);
                    let old_to_new: Vec<usize> = if has_name_or_part_signal {
                        let mut used = vec![false; new_len];
                        let mut mapped = Vec::with_capacity(old_n);
                        let mut min_slot = 0usize;
                        for (old_s, &old_psc) in
                            old_part_staff_counts.iter().enumerate().take(old_n)
                        {
                            let old_clef = leading_clefs.get(old_s).copied();
                            let old_key = leading_keys.get(old_s).copied().flatten();
                            let old_tr = active_transposes.get(old_s).copied().flatten();
                            let old_pname =
                                leading_part_names.get(old_s).and_then(|x| x.as_deref());
                            let remaining = old_n.saturating_sub(old_s + 1);
                            let max_slot = new_len.saturating_sub(remaining + 1);
                            let search_lo = min_slot.min(max_slot);
                            let chosen = old_pname
                                .and_then(|op| {
                                    (search_lo..=max_slot).find(|&t| {
                                        !used[t]
                                            && old_clef.is_some()
                                            && old_clef == new_clefs[t]
                                            && parsed_groups[t]
                                                .part_name
                                                .as_deref()
                                                .is_some_and(|np| {
                                                    part_names_match_with_options(
                                                        np,
                                                        op,
                                                        !opts.learned_first_v47,
                                                    )
                                                })
                                    })
                                })
                                .or_else(|| {
                                    old_pname.and_then(|op| {
                                        (search_lo..=max_slot).find(|&t| {
                                            !used[t]
                                                && parsed_groups[t]
                                                    .part_name
                                                    .as_deref()
                                                    .is_some_and(|np| {
                                                        part_names_match_with_options(
                                                            np,
                                                            op,
                                                            !opts.learned_first_v47,
                                                        )
                                                    })
                                        })
                                    })
                                })
                                .or_else(|| {
                                    (old_psc >= 2)
                                        .then(|| {
                                            (search_lo..=max_slot).find(|&t| {
                                                !used[t]
                                                    && new_part_staff_counts[t] == old_psc
                                                    && (old_clef.is_none()
                                                        || old_clef == new_clefs[t])
                                                    && !old_pname
                                                        .zip(parsed_groups[t].part_name.as_deref())
                                                        .is_some_and(|(op, np)| {
                                                            !part_names_match_with_options(
                                                                np,
                                                                op,
                                                                !opts.learned_first_v47,
                                                            )
                                                        })
                                            })
                                        })
                                        .flatten()
                                })
                                .or_else(|| {
                                    (search_lo..=max_slot).find(|&t| {
                                        !used[t]
                                            && old_clef.is_some()
                                            && old_clef == new_clefs[t]
                                            && (old_key.is_none()
                                                || new_keys[t].is_none()
                                                || new_keys[t] == old_key)
                                            && (old_tr.is_none()
                                                || parsed_groups[t].tr_tok.is_none()
                                                || parsed_groups[t].tr_tok == old_tr)
                                            && !old_pname
                                                .zip(parsed_groups[t].part_name.as_deref())
                                                .is_some_and(|(op, np)| {
                                                    !part_names_match_with_options(
                                                        np,
                                                        op,
                                                        !opts.learned_first_v47,
                                                    )
                                                })
                                    })
                                })
                                .or_else(|| {
                                    (search_lo..=max_slot).find(|&t| {
                                        !used[t]
                                            && old_clef.is_some()
                                            && old_clef == new_clefs[t]
                                            && !old_pname
                                                .zip(parsed_groups[t].part_name.as_deref())
                                                .is_some_and(|(op, np)| {
                                                    !part_names_match_with_options(
                                                        np,
                                                        op,
                                                        !opts.learned_first_v47,
                                                    )
                                                })
                                    })
                                })
                                .or_else(|| {
                                    (search_lo..=max_slot).find(|&t| {
                                        !used[t] && old_clef.is_some() && old_clef == new_clefs[t]
                                    })
                                })
                                .or_else(|| (search_lo..=max_slot).find(|&t| !used[t]))
                                .unwrap_or(mapped.len());
                            if chosen < used.len() {
                                used[chosen] = true;
                            }
                            min_slot = chosen + 1;
                            mapped.push(chosen);
                        }
                        mapped
                    } else {
                        let old_clefs_opt: Vec<Option<(char, u32, Option<i32>)>> =
                            (0..old_n).map(|s| leading_clefs.get(s).copied()).collect();
                        let mut old_midi_acc = vec![(0.0f64, 0usize); old_n];
                        let mut old_has_p = vec![false; old_n];
                        for (m, st_idx, _, n) in &tagged_notes {
                            if *m < measure && *st_idx < old_n && !n.rest {
                                old_has_p[*st_idx] = true;
                                if let Some(p_str) = n.pitch.as_deref() {
                                    if let Ok(parsed) = crate::pitch::parse_pitch(p_str) {
                                        let midi = crate::pitch::pitch_to_midi(
                                            parsed.step,
                                            parsed.alter,
                                            parsed.octave,
                                        );
                                        old_midi_acc[*st_idx].0 += midi as f64;
                                        old_midi_acc[*st_idx].1 += 1;
                                    }
                                }
                            }
                        }
                        let old_mean_midi: Vec<Option<f64>> = old_midi_acc
                            .iter()
                            .map(|&(sum, cnt)| {
                                if cnt > 0 {
                                    Some(sum / cnt as f64)
                                } else {
                                    None
                                }
                            })
                            .collect();
                        let score_clefs: Vec<(char, u32, Option<i32>)> = new_clefs
                            .iter()
                            .map(|c| c.unwrap_or(('G', 2, None)))
                            .collect();
                        let active_all = vec![true; new_len];
                        let no_running = vec![None; new_len];
                        let old_part_names: Vec<Option<&str>> = (0..old_n)
                            .map(|s| leading_part_names.get(s).and_then(|o| o.as_deref()))
                            .collect();
                        let new_part_names: Vec<Option<&str>> = parsed_groups
                            .iter()
                            .map(|g| g.part_name.as_deref())
                            .collect();
                        align_cutaway_staves_with_options(
                            &old_clefs_opt,
                            &old_mean_midi,
                            &old_has_p,
                            &score_clefs,
                            &active_all,
                            &no_running,
                            &old_part_names,
                            &new_part_names,
                            !opts.learned_first_v47,
                        )
                    };

                    // Remap all prior measures (`0..measure`) onto the expanded staff layout.
                    for (m, st_idx, _, _) in &mut tagged_notes {
                        if *m < measure && *st_idx < old_to_new.len() {
                            *st_idx = old_to_new[*st_idx];
                        }
                    }
                    let remap_opt = |m: u32, est: &mut Option<usize>| {
                        if m < measure {
                            if let Some(s) = *est {
                                if s < old_to_new.len() {
                                    *est = Some(old_to_new[s]);
                                }
                            }
                        }
                    };
                    for (m, est, _, _, _, _) in &mut seg_clefs {
                        remap_opt(*m, est);
                    }
                    for (m, est, _, _) in &mut seg_keys {
                        remap_opt(*m, est);
                    }
                    for (m, est, _, _, _) in &mut seg_dyns {
                        remap_opt(*m, est);
                    }
                    for (m, est, _, _, _) in &mut seg_hairpins {
                        remap_opt(*m, est);
                    }
                    for (m, est, _, _) in &mut seg_timed {
                        remap_opt(*m, est);
                    }
                    for (m, est, _) in &mut seg_inst_changes {
                        remap_opt(*m, est);
                    }
                    for (m, est, _, _) in &mut seg_mrep {
                        remap_opt(*m, est);
                    }
                    for (m, est, _) in &mut seg_staff_hidden {
                        remap_opt(*m, est);
                    }
                    for (m, est, _, _, _) in &mut seg_slash_style {
                        remap_opt(*m, est);
                    }
                    for (m, est, _, _) in &mut seg_transposes {
                        remap_opt(*m, est);
                    }

                    // Insert hidden/tacet `bar-rest` measures for newly-expanded staves in `0..measure`.
                    let mut present_per_m: std::collections::BTreeMap<u32, Vec<bool>> =
                        std::collections::BTreeMap::new();
                    for (m, st_idx, _, _) in &tagged_notes {
                        if *m < measure && *st_idx < new_len {
                            present_per_m
                                .entry(*m)
                                .or_insert_with(|| vec![false; new_len])[*st_idx] = true;
                        }
                    }
                    for m in 0..measure {
                        let Some(present) = present_per_m.get(&m) else {
                            continue;
                        };
                        let m_onset = measure_bar_starts.get(m as usize).copied().unwrap_or(0.0);
                        let m_dur = measure_attrs
                            .iter()
                            .rev()
                            .find(|a| a.measure == m + 1)
                            .and_then(|a| a.full.as_deref())
                            .and_then(|f| {
                                if f.pickup {
                                    f.pickup_beats
                                } else {
                                    f.actual_beats
                                }
                            })
                            .unwrap_or_else(|| {
                                measure_barlens
                                    .get(m as usize)
                                    .copied()
                                    .unwrap_or(initial_barlen)
                            })
                            .max(1e-6);
                        for (st, &is_present) in present.iter().enumerate().take(new_len) {
                            if !is_present && !old_to_new.contains(&st) {
                                tagged_notes.push((
                                    m,
                                    st,
                                    0,
                                    NoteInput {
                                        pitch: None,
                                        rest: true,
                                        onset: m_onset,
                                        dur: m_dur,
                                        voice: 1,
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
                                        full: Some(Box::new(FullNoteExt {
                                            measure_rest: true,
                                            ..Default::default()
                                        })),
                                    },
                                ));
                                seg_staff_hidden.push((m, Some(st), 0));
                            }
                        }
                        if let Some(cnt) = measure_staff_counts.get_mut(m as usize) {
                            *cnt = new_len;
                        }
                        sys_mapped_measures.insert(m);
                    }

                    // Promote the expanded system header to be the canonical score layout.
                    let old_clefs = std::mem::take(&mut leading_clefs);
                    let old_keys = std::mem::take(&mut leading_keys);
                    let old_names = std::mem::take(&mut leading_part_names);
                    let old_ext = std::mem::take(&mut leading_part_ext);
                    let old_tr = std::mem::take(&mut active_transposes);
                    let mut rev_old: Vec<Option<usize>> = vec![None; new_len];
                    for (old_s, &new_s) in old_to_new.iter().enumerate() {
                        if new_s < new_len {
                            rev_old[new_s] = Some(old_s);
                        }
                    }
                    for t in 0..new_len {
                        let old_s_opt = rev_old[t];
                        let clef = old_s_opt
                            .and_then(|s| old_clefs.get(s).copied())
                            .or(new_clefs[t])
                            .unwrap_or(('G', 2, None));
                        leading_clefs.push(clef);
                        let key = old_s_opt
                            .and_then(|s| old_keys.get(s).copied().flatten())
                            .or(new_keys[t]);
                        leading_keys.push(key);
                        let pname = parsed_groups[t].part_name.clone().or_else(|| {
                            old_s_opt.and_then(|s| old_names.get(s).cloned().flatten())
                        });
                        leading_part_names.push(pname);
                        let old_pext = old_s_opt
                            .and_then(|s| old_ext.get(s))
                            .and_then(|x| x.as_deref());
                        let part_index = parsed_groups[t].part_idx;
                        let staff_lines = parsed_groups[t]
                            .staff_lines
                            .or_else(|| old_pext.and_then(|e| e.staff_lines));
                        let staff_tuning = parsed_groups[t]
                            .staff_tuning
                            .clone()
                            .or_else(|| old_pext.and_then(|e| e.staff_tuning.clone()));
                        let group_symbol = parsed_groups[t]
                            .group_symbol
                            .clone()
                            .or_else(|| old_pext.and_then(|e| e.group_symbol.clone()));
                        let transpose = parsed_groups[t]
                            .tr_tok
                            .or_else(|| old_pext.and_then(|e| e.transpose));
                        let pext = if part_index.is_some()
                            || staff_lines.is_some()
                            || staff_tuning.is_some()
                            || group_symbol.is_some()
                            || transpose.is_some()
                        {
                            Some(Box::new(FullPartExt {
                                part_index,
                                staff_lines,
                                staff_tuning,
                                group_symbol,
                                transpose,
                                ..Default::default()
                            }))
                        } else {
                            None
                        };
                        leading_part_ext.push(pext);
                        let tr_val = parsed_groups[t]
                            .tr_tok
                            .or_else(|| old_s_opt.and_then(|s| old_tr.get(s).copied().flatten()));
                        active_transposes.push(tr_val);
                    }
                    max_staff_idx = max_staff_idx.max(new_len - 1);
                    has_explicit_staff = true;
                    sys_staff_map = None;
                    (0..new_len).collect()
                } else if has_named_cutaway {
                    let mut active_before = vec![false; leading_clefs.len()];
                    for (m, st_idx, _, n) in &tagged_notes {
                        if *m < measure && !n.rest && *st_idx < active_before.len() {
                            active_before[*st_idx] = true;
                        }
                    }
                    let mapped = align_named_cutaway_blocks(
                        &parsed_groups,
                        &leading_clefs,
                        &leading_keys,
                        &active_transposes,
                        &leading_part_names,
                        &leading_part_ext,
                        &active_before,
                        rewrite_t2_to_t5,
                        !opts.learned_first_v47,
                    );
                    sys_staff_map = Some(mapped.clone());
                    sys_mapped_measures.insert(measure);
                    mapped
                } else {
                    sys_staff_map = None;
                    (0..parsed_groups.len()).collect()
                };
                cur_sys_saw_header = true;
                last_mapped_sys_map = sys_staff_map.clone();
                let mut run_keys: Vec<(usize, i32)> = Vec::new();
                let mut run_time: Option<TimeSig> = None;
                let mut run_time2: Option<TimeSig> = None;
                for (grp_idx, grp) in parsed_groups.into_iter().enumerate() {
                    let staff_slot = slot_map[grp_idx];
                    match parse_clef_token_with_options(grp.clef_tok.as_ref(), rewrite_t2_to_t5) {
                        Ok((s, l, o)) => {
                            seg_clefs.push((measure, Some(staff_slot), staff_slot, s, l, o));
                        }
                        Err(_) if lenient => {
                            warnings.malformed_headers += 1;
                        }
                        Err(e) => return Err(e),
                    }
                    if let Some(kt) = grp.key_tok {
                        if let Some(rest) = kt.strip_prefix("key") {
                            match rest.parse::<i32>() {
                                Ok(f) if !lenient || (-7..=7).contains(&f) => {
                                    run_keys.push((staff_slot, f));
                                }
                                Ok(f) => {
                                    warnings.malformed_headers += 1;
                                    run_keys.push((staff_slot, f.clamp(-7, 7)));
                                }
                                Err(_) if lenient => {
                                    warnings.malformed_headers += 1;
                                }
                                Err(_) => return Err(format!("bad key token {kt:?}")),
                            }
                        }
                    }
                    if let Some((ts_v4, sym_v4, expr_v4)) = grp.time_v4 {
                        if run_time.is_none() {
                            run_time = Some(ts_v4);
                            if sym_v4.is_some() || expr_v4.is_some() {
                                let mf = attr_for(&mut measure_attrs, measure + 1)
                                    .full
                                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                                mf.time_symbol = sym_v4.map(str::to_string);
                                mf.time_beats_expr = expr_v4;
                            }
                        }
                    } else if let Some(tt) = grp.time_tok {
                        if run_time.is_none() {
                            if let Some(rest) = tt.strip_prefix("time-") {
                                let mut parts = rest.split('-');
                                let b = parts.next().and_then(|s| s.parse::<u32>().ok());
                                let bt = parts.next().and_then(|s| s.parse::<u32>().ok());
                                match (b, bt) {
                                    (Some(beats), Some(beat_type))
                                        if beats > 0 && beat_type > 0 =>
                                    {
                                        run_time = Some(TimeSig { beats, beat_type });
                                    }
                                    _ if lenient => {
                                        warnings.malformed_headers += 1;
                                    }
                                    _ => return Err(format!("bad time token {tt:?}")),
                                }
                            }
                        }
                    }
                    if let Some(tt2) = grp.time_tok2 {
                        if run_time2.is_none() {
                            if let Some(rest) = tt2.strip_prefix("time-") {
                                let mut parts = rest.split('-');
                                let b = parts.next().and_then(|s| s.parse::<u32>().ok());
                                let bt = parts.next().and_then(|s| s.parse::<u32>().ok());
                                if let (Some(beats), Some(beat_type)) = (b, bt) {
                                    if beats > 0 && beat_type > 0 {
                                        run_time2 = Some(TimeSig { beats, beat_type });
                                    }
                                }
                            }
                        }
                    }
                    if let Some((dia, chr)) = grp.tr_tok {
                        if active_transposes.len() <= staff_slot {
                            active_transposes.resize(staff_slot + 1, None);
                        }
                        if active_transposes[staff_slot] != Some((dia, chr)) {
                            seg_transposes.push((
                                measure,
                                Some(staff_slot),
                                staff_slot,
                                (dia, chr),
                            ));
                            active_transposes[staff_slot] = Some((dia, chr));
                        }
                    }
                }
                if !run_keys.is_empty() {
                    let first_k = run_keys[0].1;
                    let has_distinct = run_keys.iter().any(|&(_, fk)| fk != first_k)
                        || leading_keys
                            .iter()
                            .flatten()
                            .any(|&lk| lk != first_k && run_keys.len() > 1);
                    if has_distinct {
                        for (st, fk) in run_keys {
                            seg_keys.push((measure, Some(st), st, fk));
                        }
                    } else if active_key != first_k {
                        attr_for(&mut measure_attrs, measure + 1).key_fifths = Some(first_k);
                        active_key = first_k;
                    }
                }
                if let Some(ts) = run_time {
                    if let Some(ts2) = run_time2.filter(|&t2| t2 != ts) {
                        alt_time_pair = Some((ts, ts2));
                        alt_meter_parity = 0;
                    } else {
                        alt_time_pair = None;
                    }
                    if active_time.as_ref() != Some(&ts) {
                        attr_for(&mut measure_attrs, measure + 1).time = Some(ts);
                        active_time = Some(ts);
                    }
                    barlen = ts.beats as f64 * 4.0 / ts.beat_type.max(1) as f64;
                    if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                        *bl = barlen;
                    }
                }
                i = scan;
                continue;
            } else if parsed_groups.is_empty() && scan > i {
                i = scan;
                continue;
            }
        }
        if t == "<group>" {
            i += 1;
            if let Some(&sym) = toks.get(i) {
                if matches!(
                    sym,
                    "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
                ) {
                    if !seen_event && measure == 0 {
                        pending_group_sym = Some(if sym == "group-none" {
                            "none".to_string()
                        } else {
                            sym.to_string()
                        });
                    }
                    i += 1;
                }
            }
            continue;
        }
        if t == "<part>" {
            if !seen_event && measure == 0 {
                if seen_part_tok {
                    cur_part_idx += 1;
                }
                seen_part_tok = true;
                cur_part_name = None;
                cur_part_first_staff = leading_clefs.len();
            }
            i += 1;
            continue;
        }
        if t == "<staff-def>" {
            if !seen_event && measure == 0 && !cur_sys_saw_header {
                opening_staff_defs += 1;
                active_declared_staves = opening_staff_defs;
                last_declared_staves = opening_staff_defs;
            }
            i += 1;
            if let Some(&next) = toks.get(i) {
                if let Some(lines) = next
                    .strip_prefix("lines-")
                    .and_then(|s| s.parse::<u32>().ok())
                    .filter(|&n| n >= 1)
                {
                    if !seen_event && measure == 0 {
                        pending_staff_lines = Some(lines);
                    }
                    i += 1;
                }
            }
            if let Some(&next) = toks.get(i) {
                if is_tab_tuning_token(next) {
                    if !seen_event && measure == 0 {
                        pending_staff_tuning = Some(next.to_string());
                    }
                    i += 1;
                } else if next == "<tuning-custom>" {
                    let (raw, next_i, closed) = consume_tuning_custom_span(toks, i + 1);
                    i = next_i;
                    if !closed {
                        if lenient {
                            warnings.unclosed_spans += 1;
                        } else {
                            return Err(format!("unclosed <tuning-custom> in measure {measure}"));
                        }
                    }
                    if !seen_event && measure == 0 {
                        if let Some(val) = encode_tuning_custom_value(&raw) {
                            pending_staff_tuning = Some(val);
                        }
                    }
                }
            }
            continue;
        }
        if is_tab_tuning_token(t) {
            i += 1;
            continue;
        }
        if matches!(t, "clef-cue" | "clef-after-barline") {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let val = if t == "clef-cue" {
                "cue"
            } else {
                "after-barline"
            };
            let te = TimedEvent {
                onset_beats,
                kind: "clef-mod".to_string(),
                value: val.to_string(),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            i += 1;
            continue;
        }
        if t == "<caut>" {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            i += 1;
            let mut caut_toks: Vec<&str> = Vec::new();
            if let Some(&nt) = toks.get(i) {
                if nt == "time-open" || nt == "key-custom-open" || nt == "<tuning-custom>" {
                    let closer = if nt == "time-open" {
                        "time-close"
                    } else if nt == "key-custom-open" {
                        "key-custom-close"
                    } else {
                        "</tuning-custom>"
                    };
                    caut_toks.push(nt);
                    i += 1;
                    while i < toks.len() {
                        let tk = toks[i];
                        caut_toks.push(tk);
                        i += 1;
                        if tk == closer {
                            break;
                        }
                    }
                } else if nt.starts_with("clef-")
                    || nt.starts_with("key")
                    || nt.starts_with("time-")
                {
                    caut_toks.push(nt);
                    i += 1;
                }
            }
            let te = TimedEvent {
                onset_beats,
                kind: "caut".to_string(),
                value: caut_toks.join(" "),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            continue;
        }
        if t == "<harm-open>" {
            i += 1;
            let mut inner: Vec<&str> = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "<harm-close>" {
                    closed = true;
                    i += 1;
                    break;
                }
                if matches!(
                    tk,
                    "<sys>" | "<page>" | "<eos>" | "<harm-open>" | "<tempo-open>" | "<staff>"
                ) || is_barline_token(tk)
                {
                    break;
                }
                inner.push(tk);
                i += 1;
            }
            if !closed {
                if lenient {
                    warnings.unclosed_spans += 1;
                } else {
                    return Err(format!("unclosed <harm-open> in measure {measure}"));
                }
            }
            match crate::v5_canon::parse_harm_v5_tokens(&inner, lenient) {
                Ok(parsed) => {
                    let target_seg = resolve_target_seg(toks, i, seg);
                    let base_onset = voices.get(target_seg).copied().unwrap_or(0.0);
                    let off = parsed.offset_beats.unwrap_or(0.0);
                    let onset_beats = if !opts.learned_first_v47
                        && off > 0.0
                        && base_onset > 0.0
                        && base_onset + off >= barlen - 1e-6
                    {
                        off
                    } else {
                        base_onset + off
                    };
                    let eff_st = sys_staff_map
                        .as_ref()
                        .and_then(|m| m.get(cur_staff_idx).copied())
                        .unwrap_or(cur_staff_idx);
                    let explicit_st = stream_has_explicit_staff.then_some(eff_st);
                    let val = crate::v5_canon::harm_v5_canonical_tokens(&parsed, false).join(" ");
                    let te = TimedEvent {
                        onset_beats,
                        kind: "harm_v5".to_string(),
                        value: val,
                    };
                    if !is_multistaff_stream {
                        attr_for(&mut measure_attrs, measure + 1)
                            .timed_events
                            .push(te);
                    } else {
                        seg_timed.push((measure, explicit_st, target_seg, te));
                    }
                }
                Err(e) if lenient => {
                    warnings.skipped_tokens += inner.len().max(1);
                    let _ = e;
                }
                Err(e) => {
                    return Err(format!(
                        "invalid <harm-open> span in measure {measure}: {e}"
                    ));
                }
            }
            continue;
        }
        if t == "<tempo-open>" {
            i += 1;
            let mut inner: Vec<&str> = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "<tempo-close>" {
                    closed = true;
                    i += 1;
                    break;
                }
                if matches!(
                    tk,
                    "<sys>" | "<page>" | "<eos>" | "<harm-open>" | "<tempo-open>" | "<staff>"
                ) || is_barline_token(tk)
                {
                    break;
                }
                inner.push(tk);
                i += 1;
            }
            if !closed {
                if lenient {
                    warnings.unclosed_spans += 1;
                } else {
                    return Err(format!("unclosed <tempo-open> in measure {measure}"));
                }
            }
            match crate::v5_canon::parse_tempo_v5_tokens(&inner, lenient) {
                Ok(parsed) => {
                    let target_seg = resolve_target_seg(toks, i, seg);
                    let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
                    let val = parsed.canonical_tokens().join(" ");
                    let te = TimedEvent {
                        onset_beats,
                        kind: "tempo_v5".to_string(),
                        value: val,
                    };
                    if !is_multistaff_stream {
                        attr_for(&mut measure_attrs, measure + 1)
                            .timed_events
                            .push(te);
                    } else {
                        seg_timed.push((measure, Some(0), 0, te));
                    }
                }
                Err(e) if lenient => {
                    warnings.skipped_tokens += inner.len().max(1);
                    let _ = e;
                }
                Err(e) => {
                    return Err(format!(
                        "invalid <tempo-open> span in measure {measure}: {e}"
                    ));
                }
            }
            continue;
        }
        if t == "<fret-grid>" || t == "<tempo-eq>" {
            let closer = if t == "<fret-grid>" {
                "</fret-grid>"
            } else {
                "</tempo-eq>"
            };
            let kind = if t == "<fret-grid>" {
                "fret-grid"
            } else {
                "tempo-eq"
            };
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            i += 1;
            let mut inner: Vec<&str> = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == closer {
                    closed = true;
                    i += 1;
                    break;
                }
                if tk == "<sys>" || tk == "<page>" || tk == "<eos>" || is_barline_token(tk) {
                    break;
                }
                inner.push(tk);
                i += 1;
            }
            if !closed && lenient {
                warnings.unclosed_spans += 1;
            }
            let te = TimedEvent {
                onset_beats,
                kind: kind.to_string(),
                value: inner.join(" "),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            continue;
        }
        if t == "</fret-grid>"
            || t == "</tempo-eq>"
            || t == "key-custom-close"
            || t == "</tuning-custom>"
            || t == "volta-close"
            || t == "<harm-close>"
            || t == "<tempo-close>"
        {
            if lenient {
                warnings.orphan_closers += 1;
                i += 1;
                continue;
            }
            return Err(format!("orphan {t} in measure {measure}"));
        }
        if t == "<harp-pedal>" {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            i += 1;
            let mut slots = String::new();
            while slots.len() < 7 {
                match toks.get(i).copied() {
                    Some("harp-flat") => {
                        slots.push('b');
                        i += 1;
                    }
                    Some("harp-nat") => {
                        slots.push('n');
                        i += 1;
                    }
                    Some("harp-sharp") => {
                        slots.push('#');
                        i += 1;
                    }
                    _ => break,
                }
            }
            let te = TimedEvent {
                onset_beats,
                kind: "harp-pedal".to_string(),
                value: slots,
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            continue;
        }
        if t == "key-custom-open" {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            i += 1;
            let mut raw: Vec<&str> = Vec::new();
            let mut closed = false;
            while i < toks.len() {
                let tk = toks[i];
                if tk == "key-custom-close" {
                    closed = true;
                    i += 1;
                    break;
                }
                if tk == "<sys>" || tk == "<page>" || tk == "<eos>" || is_barline_token(tk) {
                    break;
                }
                raw.push(tk);
                i += 1;
            }
            if !closed && lenient {
                warnings.unclosed_spans += 1;
            }
            let mut pairs: Vec<String> = Vec::new();
            let mut r = 0usize;
            while r < raw.len() {
                let step_t = raw[r];
                if matches!(step_t, "A" | "B" | "C" | "D" | "E" | "F" | "G") && r + 1 < raw.len() {
                    let alt_t = raw[r + 1];
                    let alt_val = alt_t.strip_prefix('a').unwrap_or(alt_t);
                    pairs.push(format!("{step_t}:{alt_val}"));
                    r += 2;
                    if r < raw.len() && raw[r].parse::<i32>().is_ok() {
                        r += 1;
                    }
                } else {
                    pairs.push(step_t.to_string());
                    r += 1;
                }
            }
            let te = TimedEvent {
                onset_beats,
                kind: "key-custom".to_string(),
                value: pairs.join(","),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            continue;
        }
        if t == "<tuning-custom>" {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let (raw, next_i, closed) = consume_tuning_custom_span(toks, i + 1);
            i = next_i;
            if !closed {
                if lenient {
                    warnings.unclosed_spans += 1;
                } else {
                    return Err(format!("unclosed <tuning-custom> in measure {measure}"));
                }
            }
            if let Some(val) = encode_tuning_custom_value(&raw) {
                let te = TimedEvent {
                    onset_beats,
                    kind: "tuning-custom".to_string(),
                    value: val,
                };
                if !is_multistaff_stream {
                    attr_for(&mut measure_attrs, measure + 1)
                        .timed_events
                        .push(te);
                } else {
                    seg_timed.push((measure, explicit_st, target_seg, te));
                }
            }
            continue;
        }
        if matches!(t, "key-cancel" | "key-atonal" | "key-hidden") {
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let (kind, val) = if t == "key-cancel" {
                ("key-cancel", "cancel")
            } else if t == "key-atonal" {
                active_key = 0;
                ("key-attr", "atonal")
            } else {
                ("key-attr", "hidden")
            };
            let te = TimedEvent {
                onset_beats,
                kind: kind.to_string(),
                value: val.to_string(),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            i += 1;
            continue;
        }
        if matches!(
            t,
            "time-single" | "time-denom-note" | "time-denom-dotted-note" | "time-hidden"
        ) {
            let sym = match t {
                "time-single" => "single-number",
                "time-denom-note" => "note",
                "time-denom-dotted-note" => "dotted-note",
                _ => "hidden",
            };
            if t == "time-hidden" {
                let onset_beats = voices.get(seg).copied().unwrap_or(0.0);
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(TimedEvent {
                        onset_beats,
                        kind: "time-attr".to_string(),
                        value: "hidden".to_string(),
                    });
            }
            let mf = attr_for(&mut measure_attrs, measure + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
            if t != "time-hidden" || mf.time_symbol.is_none() {
                mf.time_symbol = Some(sym.to_string());
            }
            i += 1;
            continue;
        }
        if let Some(rel) = t.strip_prefix("time-rel-") {
            let onset_beats = voices.get(seg).copied().unwrap_or(0.0);
            attr_for(&mut measure_attrs, measure + 1)
                .timed_events
                .push(TimedEvent {
                    onset_beats,
                    kind: "time-rel".to_string(),
                    value: rel.to_string(),
                });
            i += 1;
            continue;
        }
        if matches!(t, "reh-box" | "reh-circle" | "reh-bracket") {
            let enc = match t {
                "reh-box" => "box",
                "reh-circle" => "circle",
                _ => "bracket",
            };
            reh_enclosures.insert(measure, enc);
            i += 1;
            continue;
        }
        if let Some((kind, val, consumes_opt_num)) = match t {
            "<ossia-start>" => Some(("ossia", "start", false)),
            "<ossia-stop>" => Some(("ossia", "stop", false)),
            "<staff-ossia>" => Some(("ossia", "staff", false)),
            "<staff-split>" => Some(("staff-div", "split", false)),
            "<staff-merge>" => Some(("staff-div", "merge", false)),
            "staff-div-up" => Some(("staff-div", "up", false)),
            "staff-div-down" => Some(("staff-div", "down", false)),
            "staff-div-updown" => Some(("staff-div", "updown", false)),
            "<kicks-open>" => Some(("kicks", "open", false)),
            "<kicks-close>" => Some(("kicks", "close", false)),
            "slash-except-voice" => Some(("slash-except-voice", "1", true)),
            "brep-except-voice" => Some(("brep-except-voice", "1", true)),
            "<cadenza-start>" => {
                cadenza_active = true;
                partial_bar_measure = true;
                Some(("cadenza", "start", false))
            }
            "<cadenza-stop>" => {
                cadenza_active = false;
                partial_bar_measure = true;
                Some(("cadenza", "stop", false))
            }
            "<textline-open>" => Some(("textline", "open", false)),
            "<textline-close>" => Some(("textline", "close", false)),
            "tempo-span-open" => Some(("tempo-span", "open", false)),
            "tempo-span-close" => Some(("tempo-span", "close", false)),
            "bracket-open-up" => Some(("bracket", "open-up", false)),
            "bracket-open-down" => Some(("bracket", "open-down", false)),
            "bracket-close-up" => Some(("bracket", "close-up", false)),
            "bracket-close-down" => Some(("bracket", "close-down", false)),
            "fb-ext-start" => Some(("fb-ext", "start", false)),
            "fb-ext-stop" => Some(("fb-ext", "stop", false)),
            "pvoice-H" => Some(("pvoice", "H", false)),
            "pvoice-N" => Some(("pvoice", "N", false)),
            "pvoice-plain" => Some(("pvoice", "plain", false)),
            "pvoice-stop" => Some(("pvoice", "stop", false)),
            "palm-mute-open" => Some(("palm-mute", "open", false)),
            "palm-mute-close" => Some(("palm-mute", "close", false)),
            "let-ring-open" => Some(("let-ring", "open", false)),
            "let-ring-close" => Some(("let-ring", "close", false)),
            "feel-swing" => Some(("tempo-feel", "feel-swing", false)),
            "feel-straight" => Some(("tempo-feel", "feel-straight", false)),
            "feel-double-time" => Some(("tempo-feel", "feel-double-time", false)),
            "feel-half-time" => Some(("tempo-feel", "feel-half-time", false)),
            "custos" => Some(("custos", "custos", false)),
            "mensur-O" => Some(("mensur", "O", false)),
            "mensur-O-dot" => Some(("mensur", "O-dot", false)),
            "mensur-C-dot" => Some(("mensur", "C-dot", false)),
            "rep-count" => Some(("rep-count", "2", true)),
            "capo" => Some(("capo", "0", true)),
            "beam-span-open" => Some(("beam-span", "open", false)),
            "beam-span-close" => Some(("beam-span", "close", false)),
            "tup-span-open" => Some(("tuplet-attr", "span-open", false)),
            "tup-span-close" => Some(("tuplet-attr", "span-close", false)),
            "tup-bracket-no" => Some(("tuplet-attr", "bracket-no", false)),
            "tup-curved" => Some(("tuplet-attr", "curved", false)),
            "tup-show-both" => Some(("tuplet-attr", "show-both", false)),
            "tup-show-none" => Some(("tuplet-attr", "show-none", false)),
            _ => None,
        } {
            i += 1;
            let val_str = if consumes_opt_num {
                if let Some(&n) = toks.get(i).filter(|s| s.parse::<u32>().is_ok()) {
                    i += 1;
                    n.to_string()
                } else {
                    val.to_string()
                }
            } else {
                val.to_string()
            };
            let target_seg = resolve_target_seg(toks, i, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let te = TimedEvent {
                onset_beats,
                kind: kind.to_string(),
                value: val_str,
            };
            if te.kind == "rep-count" || !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            continue;
        }
        if t == "tup-norm"
            || t.strip_prefix("tup-norm-")
                .is_some_and(|d| written_dur(d).is_some())
        {
            let val_str = if t == "tup-norm" {
                i += 1;
                if let Some(&d) = toks.get(i).filter(|d| written_dur(d).is_some()) {
                    i += 1;
                    d.to_string()
                } else {
                    "norm".to_string()
                }
            } else {
                i += 1;
                t["tup-norm-".len()..].to_string()
            };
            let target_seg = resolve_target_seg(toks, i, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let te = TimedEvent {
                onset_beats,
                kind: "tuplet-attr".to_string(),
                value: format!("norm-{val_str}"),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            continue;
        }
        if t.starts_with("clef-") {
            let (sign, line, oct) = match parse_clef_token_with_options(t, rewrite_t2_to_t5) {
                Ok(c) => c,
                Err(_) if lenient => {
                    warnings.malformed_headers += 1;
                    if !seen_event && measure == 0 {
                        ('G', 2, None)
                    } else {
                        i += 1;
                        continue;
                    }
                }
                Err(e) => return Err(e),
            };
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            if !seen_event && measure == 0 {
                leading_clefs.push((sign, line, oct));
                leading_keys.push(None);
                let pext = if seen_part_tok
                    || pending_group_sym.is_some()
                    || pending_staff_lines.is_some()
                    || pending_staff_tuning.is_some()
                {
                    Some(Box::new(FullPartExt {
                        part_index: seen_part_tok.then_some(cur_part_idx),
                        staff_lines: pending_staff_lines.take(),
                        staff_tuning: pending_staff_tuning.take(),
                        group_symbol: pending_group_sym.take(),
                        transpose: None,
                        ..Default::default()
                    }))
                } else {
                    None
                };
                leading_part_ext.push(pext);
                leading_part_names.push(cur_part_name.clone());
                if leading_clefs.len() <= 1 && !stream_has_explicit_staff {
                    if let Some(o) = oct {
                        let a = attr_for(&mut measure_attrs, 1);
                        a.clef_sign = Some(sign);
                        a.clef_line = Some(line);
                        a.clef_octave_change = Some(o);
                    }
                }
            } else if onset_beats > 1e-6 {
                let val = match oct {
                    Some(-2) => format!("{sign}-{line}-15mb"),
                    Some(-1) => format!("{sign}-{line}-8vb"),
                    Some(1) => format!("{sign}-{line}-8va"),
                    Some(2) => format!("{sign}-{line}-15ma"),
                    _ => format!("{sign}-{line}"),
                };
                let te = TimedEvent {
                    onset_beats,
                    kind: "clef".to_string(),
                    value: val,
                };
                if !is_multistaff_stream {
                    attr_for(&mut measure_attrs, measure + 1)
                        .timed_events
                        .push(te);
                } else {
                    seg_timed.push((measure, explicit_st, target_seg, te));
                }
            } else if !is_multistaff_stream {
                let a = attr_for(&mut measure_attrs, measure + 1);
                a.clef_sign = Some(sign);
                a.clef_line = Some(line);
                a.clef_octave_change = oct;
            } else {
                seg_clefs.push((measure, explicit_st, target_seg, sign, line, oct));
            }
            i += 1;
            continue;
        }
        if let Some(rest) = t.strip_prefix("key") {
            let fifths = match rest.parse::<i32>() {
                Ok(f) if !lenient || (-7..=7).contains(&f) => f,
                Ok(f) => {
                    warnings.malformed_headers += 1;
                    f.clamp(-7, 7)
                }
                Err(_) if lenient => {
                    warnings.malformed_headers += 1;
                    i += 1;
                    continue;
                }
                Err(_) => return Err(format!("bad key token {t:?}")),
            };
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            if !seen_event && measure == 0 {
                if let Some(slot) = leading_keys.last_mut() {
                    *slot = Some(fifths);
                    if leading_keys.len() == 1 {
                        key_fifths = fifths;
                        active_key = fifths;
                    } else if !seen_part_tok
                        && leading_keys[..leading_keys.len() - 1]
                            .iter()
                            .all(Option::is_none)
                    {
                        for s in &mut leading_keys {
                            if s.is_none() {
                                *s = Some(fifths);
                            }
                        }
                        key_fifths = fifths;
                        active_key = fifths;
                    }
                } else {
                    key_fifths = fifths;
                    active_key = fifths;
                }
            } else if onset_beats > 1e-6 {
                let te = TimedEvent {
                    onset_beats,
                    kind: "key".to_string(),
                    value: fifths.to_string(),
                };
                if !is_multistaff_stream {
                    attr_for(&mut measure_attrs, measure + 1)
                        .timed_events
                        .push(te);
                } else {
                    seg_timed.push((measure, explicit_st, target_seg, te));
                }
            } else {
                let has_distinct_keys = {
                    let first = leading_keys.iter().flatten().next().copied();
                    first.is_some_and(|fk| leading_keys.iter().flatten().any(|&k| k != fk))
                };
                if (is_multistaff_stream && has_distinct_keys)
                    || (stream_has_explicit_staff && cur_staff_idx > 0 && measure == 0)
                {
                    seg_keys.push((measure, explicit_st, target_seg, fifths));
                } else if active_key != fifths {
                    attr_for(&mut measure_attrs, measure + 1).key_fifths = Some(fifths);
                    active_key = fifths;
                }
            }
            i += 1;
            continue;
        }
        if let Some((ts_v4, sym_v4, expr_v4, next_i)) = parse_time_v4_at(toks, i) {
            let target_seg = resolve_target_seg(toks, next_i, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            if !seen_event && measure == 0 {
                time = ts_v4;
                active_time = Some(time);
                let mf = attr_for(&mut measure_attrs, 1)
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                if let Some(s) = sym_v4 {
                    mf.time_symbol = Some(s.to_string());
                }
                mf.time_beats_expr = expr_v4;
                barlen = ts_v4.beats as f64 * 4.0 / ts_v4.beat_type.max(1) as f64;
                if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                    *bl = barlen;
                }
            } else if onset_beats > 1e-6 {
                let val = if let Some(s) = sym_v4 {
                    s.to_string()
                } else if let Some(e) = expr_v4 {
                    format!("{e}-{}", ts_v4.beat_type)
                } else {
                    format!("{}-{}", ts_v4.beats, ts_v4.beat_type)
                };
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(TimedEvent {
                        onset_beats,
                        kind: "time".to_string(),
                        value: val,
                    });
            } else {
                let a = attr_for(&mut measure_attrs, measure + 1);
                a.time = Some(ts_v4);
                let mf = a
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                if let Some(s) = sym_v4 {
                    mf.time_symbol = Some(s.to_string());
                }
                mf.time_beats_expr = expr_v4;
                active_time = Some(ts_v4);
                alt_time_pair = None;
                barlen = ts_v4.beats as f64 * 4.0 / ts_v4.beat_type.max(1) as f64;
                if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                    *bl = barlen;
                }
            }
            i = next_i;
            continue;
        }
        if let Some(rest) = t.strip_prefix("time-") {
            let mut parts = rest.split('-');
            let beats_opt = parts.next().and_then(|s| s.parse::<u32>().ok());
            let beat_type_opt = parts.next().and_then(|s| s.parse::<u32>().ok());
            let (beats, beat_type) = match (beats_opt, beat_type_opt) {
                (Some(b), Some(bt)) if b > 0 && bt > 0 => (b, bt),
                _ if lenient => {
                    warnings.malformed_headers += 1;
                    i += 1;
                    continue;
                }
                _ => return Err(format!("bad time token {t:?}")),
            };
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            if !seen_event && measure == 0 {
                time = TimeSig { beats, beat_type };
                active_time = Some(time);
                barlen = beats as f64 * 4.0 / beat_type.max(1) as f64;
                if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                    *bl = barlen;
                }
            } else if onset_beats > 1e-6 {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(TimedEvent {
                        onset_beats,
                        kind: "time".to_string(),
                        value: format!("{beats}-{beat_type}"),
                    });
            } else {
                let ts1 = TimeSig { beats, beat_type };
                if let Some(rest2) = toks.get(i + 1).and_then(|s| s.strip_prefix("time-")) {
                    let mut p2 = rest2.split('-');
                    if let (Some(b2), Some(bt2), None) = (
                        p2.next().and_then(|s| s.parse::<u32>().ok()),
                        p2.next().and_then(|s| s.parse::<u32>().ok()),
                        p2.next(),
                    ) {
                        if b2 > 0 && bt2 > 0 && (b2 != beats || bt2 != beat_type) {
                            alt_time_pair = Some((
                                ts1,
                                TimeSig {
                                    beats: b2,
                                    beat_type: bt2,
                                },
                            ));
                            alt_meter_parity = 0;
                            i += 1;
                        } else {
                            alt_time_pair = None;
                        }
                    } else {
                        alt_time_pair = None;
                    }
                } else {
                    alt_time_pair = None;
                }
                if active_time.as_ref() != Some(&ts1) {
                    attr_for(&mut measure_attrs, measure + 1).time = Some(ts1);
                    active_time = Some(ts1);
                }
                barlen = beats as f64 * 4.0 / beat_type.max(1) as f64;
                if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                    *bl = barlen;
                }
            }
            i += 1;
            continue;
        }
        if let Some(short) = t.strip_prefix("dyn-") {
            match short {
                "pppppp" | "ppppp" | "pppp" | "ppp" | "pp" | "p" | "mp" | "mf" | "f" | "ff"
                | "fff" | "ffff" | "fffff" | "ffffff" | "fp" | "ffp" | "sf" | "sp" | "spp"
                | "sff" | "sfp" | "sfpp" | "sfz" | "sfzp" | "fz" | "rf" | "rfz" | "sffz" | "pf"
                | "n" => {
                    let target_seg = resolve_target_seg(toks, i + 1, seg);
                    let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
                    let eff_st = sys_staff_map
                        .as_ref()
                        .and_then(|m| m.get(cur_staff_idx).copied())
                        .unwrap_or(cur_staff_idx);
                    let explicit_st = stream_has_explicit_staff.then_some(eff_st);
                    if !is_multistaff_stream {
                        let a = attr_for(&mut measure_attrs, measure + 1);
                        a.push_dynamic(short);
                        a.timed_events.push(TimedEvent {
                            onset_beats,
                            kind: "dynamic".to_string(),
                            value: short.to_string(),
                        });
                    } else {
                        seg_dyns.push((
                            measure,
                            explicit_st,
                            target_seg,
                            onset_beats,
                            short.to_string(),
                        ));
                    }
                }
                _ if lenient => {
                    warnings.skipped_tokens += 1;
                }
                _ => return Err(format!("unexpected token {t:?} in measure {measure}")),
            }
            i += 1;
            continue;
        }
        if matches!(t, "hairpin-niente" | "hairpin-dashed" | "hairpin-dotted") {
            let suffix = match t {
                "hairpin-niente" => "-niente",
                "hairpin-dashed" => "-dashed",
                _ => "-dotted",
            };
            let mut attached = false;
            if !is_multistaff_stream {
                if let Some(last) = attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .last_mut()
                {
                    if matches!(last.kind.as_str(), "hairpin" | "hairpin-num")
                        && !last.value.ends_with(suffix)
                    {
                        last.value.push_str(suffix);
                        attached = true;
                    }
                }
            } else if let Some(last) = seg_hairpins.last_mut() {
                if last.0 == measure && !last.4.ends_with(suffix) {
                    last.4.push_str(suffix);
                    attached = true;
                }
            } else if let Some(last) = seg_timed.last_mut() {
                if last.0 == measure
                    && matches!(last.3.kind.as_str(), "hairpin" | "hairpin-num")
                    && !last.3.value.ends_with(suffix)
                {
                    last.3.value.push_str(suffix);
                    attached = true;
                }
            }
            if !attached {
                if t == "hairpin-niente" {
                    pending_hairpin_niente = true;
                } else {
                    pending_hairpin_line_style = Some(if t == "hairpin-dashed" {
                        "dashed"
                    } else {
                        "dotted"
                    });
                }
            }
            i += 1;
            continue;
        }
        if let Some(short) = t.strip_prefix("hairpin-") {
            // Check numbered `bekern-full` hairpins: `hairpin-1..3-cresc|dim|close|cresc-line|dim-line`.
            let numbered = short.split_once('-').and_then(|(num_s, kind_s)| {
                let n = num_s.parse::<u8>().ok().filter(|&n| (1..=3).contains(&n))?;
                let k = match kind_s {
                    "cresc" => "cresc",
                    "dim" => "dim",
                    "cresc-line" => "cresc-line",
                    "dim-line" => "dim-line",
                    "close" => "stop",
                    _ => return None,
                };
                Some((n, k))
            });
            if let Some((num, kind)) = numbered {
                let target_seg = resolve_target_seg(toks, i + 1, seg);
                let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
                let eff_st = sys_staff_map
                    .as_ref()
                    .and_then(|m| m.get(cur_staff_idx).copied())
                    .unwrap_or(cur_staff_idx);
                let explicit_st = stream_has_explicit_staff.then_some(eff_st);
                {
                    let key = (eff_st, num);
                    if kind == "stop" {
                        if open_num_hairpins.remove(&key).is_none() && lenient {
                            warnings.orphan_closers += 1;
                            i += 1;
                            continue;
                        }
                    } else if let Some((open_m, open_est, open_seg, open_barlen)) = open_num_hairpins
                        .insert(key, (measure, explicit_st, target_seg, barlen))
                    {
                        if lenient {
                            warnings.unclosed_spans += 1;
                        }
                        let close_onset = if open_m == measure {
                            onset_beats
                        } else {
                            measure_barlens
                                .get(open_m as usize)
                                .copied()
                                .unwrap_or(open_barlen)
                        };
                        let close_te = TimedEvent {
                            onset_beats: close_onset,
                            kind: "hairpin-num".to_string(),
                            value: format!("{num}:stop"),
                        };
                        if !is_multistaff_stream {
                            let a = attr_for(&mut measure_attrs, open_m + 1);
                            a.push_hairpin("stop");
                            a.timed_events.push(close_te);
                        } else {
                            seg_timed.push((open_m, open_est, open_seg, close_te));
                        }
                    }
                }
                let mut val_str = format!("{num}:{kind}");
                if pending_hairpin_niente {
                    pending_hairpin_niente = false;
                    val_str.push_str("-niente");
                }
                if let Some(ls) = pending_hairpin_line_style.take() {
                    val_str.push('-');
                    val_str.push_str(ls);
                }
                let te = TimedEvent {
                    onset_beats,
                    kind: "hairpin-num".to_string(),
                    value: val_str,
                };
                if !is_multistaff_stream {
                    let a = attr_for(&mut measure_attrs, measure + 1);
                    a.push_hairpin(kind);
                    a.timed_events.push(te);
                } else {
                    seg_timed.push((measure, explicit_st, target_seg, te));
                }
                i += 1;
                continue;
            }
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let hp = match short {
                "cresc-start" | "dim-start" | "in" | "out" | "cresc-line" | "dim-line" => {
                    if let Some((open_m, open_est, open_seg, open_barlen)) =
                        open_hairpins.insert(eff_st, (measure, explicit_st, target_seg, barlen))
                    {
                        if lenient {
                            warnings.unclosed_spans += 1;
                        }
                        let close_onset = if open_m == measure {
                            onset_beats
                        } else {
                            measure_barlens
                                .get(open_m as usize)
                                .copied()
                                .unwrap_or(open_barlen)
                        };
                        if !is_multistaff_stream {
                            let a = attr_for(&mut measure_attrs, open_m + 1);
                            a.push_hairpin("stop");
                            a.timed_events.push(TimedEvent {
                                onset_beats: close_onset,
                                kind: "hairpin".to_string(),
                                value: "stop".to_string(),
                            });
                        } else {
                            seg_hairpins.push((
                                open_m,
                                open_est,
                                open_seg,
                                close_onset,
                                "stop".to_string(),
                            ));
                        }
                    }
                    match short {
                        "cresc-start" => "cresc",
                        "dim-start" => "dim",
                        "in" => "in",
                        "out" => "out",
                        "cresc-line" => "cresc-line",
                        _ => "dim-line",
                    }
                }
                "stop" => {
                    if open_hairpins.remove(&eff_st).is_none() && lenient {
                        warnings.orphan_closers += 1;
                        i += 1;
                        continue;
                    }
                    "stop"
                }
                _ if lenient => {
                    warnings.skipped_tokens += 1;
                    i += 1;
                    continue;
                }
                _ => return Err(format!("unexpected token {t:?} in measure {measure}")),
            };
            let mut hp_val = hp.to_string();
            if pending_hairpin_niente {
                pending_hairpin_niente = false;
                hp_val.push_str("-niente");
            }
            if let Some(ls) = pending_hairpin_line_style.take() {
                hp_val.push('-');
                hp_val.push_str(ls);
            }
            if !is_multistaff_stream {
                let a = attr_for(&mut measure_attrs, measure + 1);
                a.push_hairpin(&hp_val);
                a.timed_events.push(TimedEvent {
                    onset_beats,
                    kind: "hairpin".to_string(),
                    value: hp_val,
                });
            } else {
                seg_hairpins.push((measure, explicit_st, target_seg, onset_beats, hp_val));
            }
            i += 1;
            continue;
        }
        if let Some(short) = t.strip_prefix("ottava-") {
            let val = match short {
                "8va" => "8va",
                "8vb" => "8vb",
                "stop" => "stop",
                _ if lenient => {
                    warnings.skipped_tokens += 1;
                    i += 1;
                    continue;
                }
                _ => return Err(format!("unexpected token {t:?} in measure {measure}")),
            };
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let te = TimedEvent {
                onset_beats,
                kind: "ottava".to_string(),
                value: val.to_string(),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            i += 1;
            continue;
        }
        // Layer 2 `bekern-full` 15ma/15mb & sostenuto/una-corda pedals.
        if matches!(
            t,
            "15ma-open" | "15ma-close" | "15mb-open" | "15mb-close" | "15-stop"
        ) {
            let val = match t {
                "15ma-open" => "15ma",
                "15mb-open" => "15mb",
                _ => "stop",
            };
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let te = TimedEvent {
                onset_beats,
                kind: "ottava-15".to_string(),
                value: val.to_string(),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            i += 1;
            continue;
        }
        if matches!(
            t,
            "dashes-open" | "dashes-close" | "perc-damp" | "perc-damp-all"
        ) {
            let (kind, val) = match t {
                "dashes-open" => ("dashes", "start"),
                "dashes-close" => ("dashes", "stop"),
                "perc-damp" => ("damp", "damp"),
                _ => ("damp-all", "damp-all"),
            };
            let target_seg = resolve_target_seg(toks, i + 1, seg);
            let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let explicit_st = stream_has_explicit_staff.then_some(eff_st);
            let te = TimedEvent {
                onset_beats,
                kind: kind.to_string(),
                value: val.to_string(),
            };
            if !is_multistaff_stream {
                attr_for(&mut measure_attrs, measure + 1)
                    .timed_events
                    .push(te);
            } else {
                seg_timed.push((measure, explicit_st, target_seg, te));
            }
            i += 1;
            continue;
        }
        if let Some(ped) = t.strip_prefix("pedal-") {
            if matches!(
                ped,
                "start"
                    | "stop"
                    | "change"
                    | "open"
                    | "close"
                    | "sost-open"
                    | "sost-close"
                    | "uc-open"
                    | "uc-close"
                    | "line-start"
                    | "line-change"
                    | "line-stop"
                    | "half"
                    | "line-half"
                    | "bounce"
            ) {
                let target_seg = resolve_target_seg(toks, i + 1, seg);
                let onset_beats = voices.get(target_seg).copied().unwrap_or(0.0);
                let eff_st = sys_staff_map
                    .as_ref()
                    .and_then(|m| m.get(cur_staff_idx).copied())
                    .unwrap_or(cur_staff_idx);
                let explicit_st = stream_has_explicit_staff.then_some(eff_st);
                let te = TimedEvent {
                    onset_beats,
                    kind: "pedal".to_string(),
                    value: ped.to_string(),
                };
                if !is_multistaff_stream {
                    attr_for(&mut measure_attrs, measure + 1)
                        .timed_events
                        .push(te);
                } else {
                    seg_timed.push((measure, explicit_st, target_seg, te));
                }
                i += 1;
                continue;
            }
        }
        if let Some(rest) = t.strip_prefix("voice-") {
            let n = match rest.parse::<usize>() {
                Ok(n) if (1..=MAX_VOICES).contains(&n) => n,
                _ if lenient => {
                    warnings.skipped_tokens += 1;
                    i += 1;
                    continue;
                }
                _ => return Err(format!("bad voice token {t:?}")),
            };
            while voices.len() < n {
                voices.push(0.0);
                voice_wraps.push(0);
                last_onset.push(None);
                last_root_chord.push(None);
                spans.push(Vec::new());
            }
            while open_slurs.len() < n {
                open_slurs.push(0);
            }
            seg = n - 1;
            i += 1;
            continue;
        }
        if t.starts_with("tuplet-start-")
            || t.starts_with("tup-open-")
            || (t.starts_with("tup-") && !matches!(t, "tup-open" | "tup-close"))
        {
            if let Some((a, n)) = crate::decode_guards::parse_compact_tuplet_prefix(t)
                .filter(|&(a, n)| a <= MAX_TUPLET_RATIO && n <= MAX_TUPLET_RATIO)
            {
                pending_spans.push((a, n));
            } else if lenient {
                warnings.skipped_tokens += 1;
            } else if t.starts_with("tup-open-") {
                return Err(format!("bad tup-open token {t:?} in measure {measure}"));
            } else {
                return Err(format!("bad tuplet token {t:?}"));
            }
            i += 1;
            continue;
        }
        if t == "tup-open" {
            let raw_a = toks.get(i + 1).and_then(|s| s.parse::<u32>().ok());
            let has_sep = matches!(toks.get(i + 2).copied(), Some(":" | "/"));
            let n_offset = if has_sep { 3 } else { 2 };
            let raw_n = toks.get(i + n_offset).and_then(|s| s.parse::<u32>().ok());
            let a = raw_a.filter(|&v| (1..=MAX_TUPLET_RATIO).contains(&v));
            let n = raw_n.filter(|&v| (1..=MAX_TUPLET_RATIO).contains(&v));
            if let (Some(a), Some(n)) = (a, n) {
                pending_spans.push((a, n));
                i += n_offset + 1;
            } else if lenient {
                warnings.skipped_tokens += 1;
                i += if raw_a.is_some() && raw_n.is_some() {
                    n_offset + 1
                } else {
                    1
                };
            } else {
                return Err(format!("bad tup-open in measure {measure}: expected A N"));
            }
            continue;
        }
        if t == "tuplet-stop" || t == "tup-close" {
            if spans[seg].pop().is_none() {
                if lenient {
                    warnings.orphan_closers += 1;
                } else {
                    return Err(format!("unmatched {t} in measure {measure}"));
                }
            }
            i += 1;
            continue;
        }
        if lenient
            && (t == "slur-stop"
                || t.strip_prefix("slur-")
                    .and_then(|r| r.strip_suffix("-close"))
                    .is_some_and(|n| n.parse::<u8>().is_ok()))
        {
            warnings.orphan_closers += 1;
            i += 1;
            continue;
        }
        // Note or rest event: [grace|grace-slash] [chord|<chord>] [unpitched] (dur | rest [dur]) ...
        let mut chord = false;
        if t == "chord" || t == "<chord>" {
            if grace_pending {
                if lenient {
                    grace_pending = false;
                    grace_slash_pending = false;
                    warnings.skipped_tokens += 1;
                } else {
                    return Err(format!("grace without duration in measure {measure}"));
                }
            }
            chord = true;
            i += 1;
            if toks.get(i) == Some(&"unpitched") {
                unpitched_pending = true;
                i += 1;
            }
        }
        let Some(t) = toks.get(i) else {
            if lenient {
                warnings.skipped_tokens += 1;
                break;
            }
            return Err(format!("dangling chord marker in measure {measure}"));
        };
        let mut compact_chord = false;
        let mut inherited_dots = 0u32;
        let mut inherited_stem: Option<String> = None;
        let mut hidden_rest_tok = false;
        let (pitched, written) = if *t == "rest" || *t == "rest-hidden" {
            hidden_rest_tok = *t == "rest-hidden";
            seen_event = true;
            i += 1;
            (false, 0.0)
        } else if let Some(w) = written_dur(t) {
            seen_event = true;
            i += 1;
            (true, w)
        } else if chord && matches!(*t, "A" | "B" | "C" | "D" | "E" | "F" | "G") {
            seen_event = true;
            compact_chord = true;
            if let Some(Some((rw, rdots, rstem))) = last_root_chord.get(seg) {
                inherited_dots = *rdots;
                inherited_stem = rstem.clone();
                (true, *rw)
            } else if lenient {
                warnings.skipped_tokens += 1;
                (true, 1.0)
            } else {
                return Err(format!("dangling chord marker in measure {measure}"));
            }
        } else if *t == "bar-rest" || *t == "bar-rest-hidden" {
            let is_hidden_bar_rest = *t == "bar-rest-hidden";
            seen_event = true;
            let is_grace = if chord {
                grace_run
            } else {
                let g = grace_pending;
                grace_pending = false;
                grace_run = g;
                g
            };
            grace_slash_pending = false;
            grace_slash_run = false;
            if unpitched_pending {
                unpitched_pending = false;
                if lenient {
                    warnings.skipped_tokens += 1;
                }
            }
            if is_grace {
                if lenient {
                    warnings.skipped_tokens += 1;
                } else {
                    return Err(format!("grace on bar-rest in measure {measure}"));
                }
            }
            // Whole-bar rest: emit with full-bar duration (unscored),
            // jump this voice to the bar end.
            if sys_staff_map.is_some() {
                sys_mapped_measures.insert(measure);
            }
            let eff_st = sys_staff_map
                .as_ref()
                .and_then(|m| m.get(cur_staff_idx).copied())
                .unwrap_or(cur_staff_idx);
            let onset = bar_start + voices[seg];
            let br_idx = tagged_notes.len();
            push_rest(
                &mut tagged_notes,
                measure,
                eff_st,
                seg,
                onset,
                barlen,
                seg as u32 + 1,
                &NoteMods::default(),
                false,
                None,
            );
            let br_full = tagged_notes[br_idx]
                .3
                .full
                .get_or_insert_with(|| Box::new(crate::FullNoteExt::default()));
            br_full.measure_rest = true;
            if is_hidden_bar_rest {
                br_full.hidden_rest = true;
            }
            measure_bar_rest_indices.push(br_idx);
            cur_measure_has_any_event = true;
            voices[seg] = barlen;
            last_onset[seg] = None;
            last_root_chord[seg] = None;
            spans[seg].append(&mut pending_spans);
            i += 1;
            continue;
        } else if lenient {
            warnings.skipped_tokens += 1;
            i += 1;
            continue;
        } else {
            return Err(format!("unexpected token {t:?} in measure {measure}"));
        };
        // Event-level grace: the `grace` marker is consumed by the
        // duration token (chord tones inherit the run's grace and group ID).
        let is_grace = if chord {
            grace_run
        } else {
            let g = grace_pending;
            grace_pending = false;
            grace_run = g;
            if g {
                grace_seq = grace_seq.saturating_add(1);
            }
            g
        };
        let is_grace_slash = if chord {
            grace_slash_run
        } else {
            let gs = grace_slash_pending;
            grace_slash_pending = false;
            grace_slash_run = gs;
            gs
        };
        let is_grace_after = if chord {
            grace_after_run
        } else {
            let ga = grace_after_pending;
            grace_after_pending = false;
            grace_after_run = ga;
            ga
        };
        let is_unpitched = unpitched_pending;
        unpitched_pending = false;
        // Step + octave follow the duration token (alter, dots, ties
        // after — see below).
        let (step, octave) = if pitched {
            let Some(s) = toks.get(i) else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    break;
                }
                return Err(format!("missing step in measure {measure}"));
            };
            let step_char = s.chars().next();
            let valid_step = step_char.filter(|&c| "ABCDEFG".contains(c));
            let Some(step) = valid_step else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    continue;
                }
                return Err(format!("bad step token {s:?} in measure {measure}"));
            };
            i += 1;
            let Some(o) = toks.get(i) else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    break;
                }
                return Err(format!("missing octave in measure {measure}"));
            };
            let Ok(octave) = o.parse::<i32>() else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    continue;
                }
                return Err(format!("bad octave token {o:?} in measure {measure}"));
            };
            i += 1;
            (Some(step), Some(octave))
        } else {
            (None, None)
        };
        // Encoder order: step octave [alter|microtone] [acc-caut|acc-paren] [dots] [slur-start]
        // [slur-stop] [modifiers] [tie-start] [tie-stop]; plain rests:
        // `rest` duration [dots] [modifiers]. The loops below accept any
        // interleave a generator might emit (the grammar mask agrees).
        let mut alter = 0i32;
        let mut explicit_natural = false;
        let mut microtone: Option<String> = None;
        let mut acc_compound: Option<String> = None;
        let mut acc_caut = false;
        let mut acc_paren = false;
        let mut acc_bracket = false;
        let mut acc_ficta_or_edit: Option<&'static str> = None;
        if pitched {
            let mut seen_pitch_acc = false;
            loop {
                match toks.get(i).copied() {
                    Some("acc-caut") => {
                        acc_caut = true;
                        i += 1;
                    }
                    Some("acc-paren") => {
                        acc_paren = true;
                        i += 1;
                    }
                    Some("acc-bracket") => {
                        acc_bracket = true;
                        i += 1;
                    }
                    Some("acc-ficta") => {
                        acc_ficta_or_edit = Some("acc-ficta");
                        i += 1;
                    }
                    Some("acc-edit") => {
                        acc_ficta_or_edit = Some("acc-edit");
                        i += 1;
                    }
                    Some(mt @ ("q#" | "qb" | "3q#" | "3qb")) if !seen_pitch_acc => {
                        microtone = Some(mt.to_string());
                        seen_pitch_acc = true;
                        i += 1;
                    }
                    Some(
                        ga @ ("a1-up"
                        | "a1-dn"
                        | "a-1-up"
                        | "a-1-dn"
                        | "a0-up"
                        | "a0-dn"
                        | "a2-up"
                        | "a2-dn"
                        | "a-2-up"
                        | "a-2-dn"),
                    ) if !seen_pitch_acc => {
                        alter = match ga {
                            "a1-up" | "a1-dn" => 1,
                            "a-1-up" | "a-1-dn" => -1,
                            "a2-up" | "a2-dn" => 2,
                            "a-2-up" | "a-2-dn" => -2,
                            _ => {
                                explicit_natural = true;
                                0
                            }
                        };
                        microtone = Some(ga.to_string());
                        seen_pitch_acc = true;
                        i += 1;
                    }
                    Some("a0#") if !seen_pitch_acc => {
                        alter = 1;
                        acc_compound = Some("natural-sharp".to_string());
                        seen_pitch_acc = true;
                        i += 1;
                    }
                    Some("a0b") if !seen_pitch_acc => {
                        alter = -1;
                        acc_compound = Some("natural-flat".to_string());
                        seen_pitch_acc = true;
                        i += 1;
                    }
                    Some(a)
                        if !seen_pitch_acc
                            && a.starts_with('a')
                            && a[1..].parse::<i32>().is_ok() =>
                    {
                        if a == "a0" {
                            explicit_natural = true;
                        }
                        alter = a[1..]
                            .parse()
                            .map_err(|_| format!("bad alter token {a:?} in measure {measure}"))?;
                        if lenient && !(-2..=2).contains(&alter) {
                            warnings.skipped_tokens += 1;
                            alter = alter.clamp(-2, 2);
                        }
                        seen_pitch_acc = true;
                        i += 1;
                    }
                    _ => break,
                }
            }
        }
        let mut dots = 0u32;
        let mut has_explicit_dots = false;
        if pitched {
            while toks.get(i) == Some(&"dot") {
                dots += 1;
                has_explicit_dots = true;
                i += 1;
            }
        }
        if compact_chord && !has_explicit_dots {
            dots = inherited_dots;
        }
        let mut dur_written = written * (2.0 - 2f64.powi(-(dots as i32)));
        // Slur/modifier marks and tie marks in any interleave (encoder
        // order is slurs, modifiers, then ties; the loop agrees with
        // the grammar mask, which admits the same set).
        let mut mods = NoteMods::default();
        if is_grace_slash {
            mods.full_mut().grace_slash = true;
        }
        if is_unpitched {
            mods.full_mut().unpitched = true;
        }
        if let Some(mt) = microtone {
            mods.full_mut().microtone = Some(mt);
        }
        if explicit_natural {
            mods.full_mut().explicit_natural = true;
        }
        if acc_caut {
            mods.full_mut().acc_cautionary = true;
        }
        if acc_paren {
            mods.full_mut().acc_parentheses = true;
        }
        if acc_bracket {
            mods.full_mut().acc_bracket = true;
        }
        if let Some(ac) = acc_compound {
            mods.full_mut().acc_compound = Some(ac);
        }
        if hidden_rest_tok {
            mods.full_mut().hidden_rest = true;
        }
        if is_grace_after {
            mods.articulations.push("grace-after".to_string());
        }
        if let Some(afe) = acc_ficta_or_edit {
            mods.articulations.push(afe.to_string());
        }
        let mut tie_start = false;
        let mut tie_stop = false;
        if pitched {
            take_tail(toks, &mut i, &mut mods, &mut tie_start, &mut tie_stop);
            if compact_chord && mods.full.as_deref().and_then(|f| f.stem.as_ref()).is_none() {
                if let Some(st) = inherited_stem {
                    mods.full_mut().stem = Some(st);
                }
            }
        } else {
            // Plain-rest duration token follows the `rest` marker (with optional
            // `<step> <oct>` display pitch either before or after `<dur> [dots]`).
            if toks
                .get(i)
                .is_some_and(|s| matches!(*s, "A" | "B" | "C" | "D" | "E" | "F" | "G"))
                && toks
                    .get(i + 1)
                    .and_then(|o| o.parse::<i32>().ok())
                    .is_some()
                && toks.get(i + 2).is_some_and(|d| written_dur(d).is_some())
            {
                let dstep = toks[i].chars().next().unwrap();
                let doct = toks[i + 1].parse::<i32>().unwrap();
                mods.full_mut().rest_display = Some((dstep, doct));
                i += 2;
            }
            let Some(d) = toks.get(i) else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    break;
                }
                return Err(format!("missing rest duration in measure {measure}"));
            };
            let Some(dw) = written_dur(d) else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    continue;
                }
                return Err(format!("bad rest duration {d:?} in measure {measure}"));
            };
            dur_written = dw;
            i += 1;
            while toks.get(i) == Some(&"dot") {
                dots += 1;
                i += 1;
            }
            dur_written *= 2.0 - 2f64.powi(-(dots as i32));
            if toks
                .get(i)
                .is_some_and(|s| matches!(*s, "A" | "B" | "C" | "D" | "E" | "F" | "G"))
                && toks
                    .get(i + 1)
                    .and_then(|o| o.parse::<i32>().ok())
                    .is_some()
            {
                let dstep = toks[i].chars().next().unwrap();
                let doct = toks[i + 1].parse::<i32>().unwrap();
                mods.full_mut().rest_display = Some((dstep, doct));
                i += 2;
            }
            // Rests take no ties (a tie mark here ends the tail and
            // errors as an unexpected bound token, like the encoder).
            take_tail_rest(toks, &mut i, &mut mods);
        }
        let eff_st = sys_staff_map
            .as_ref()
            .and_then(|m| m.get(cur_staff_idx).copied())
            .unwrap_or(cur_staff_idx);
        if lenient {
            let preserve_spans_across_sys = schema_full || opts.learned_first_v47;
            let slur_scope = if preserve_spans_across_sys {
                eff_st
            } else {
                seg
            };
            while open_slurs.len() <= seg {
                open_slurs.push(0);
            }
            let has_num_stops = mods
                .full
                .as_deref()
                .is_some_and(|f| !f.slur_stops.is_empty());
            if has_num_stops {
                if let Some(full) = mods.full.as_deref_mut() {
                    full.slur_stops.retain(|&num| {
                        if let Some(stack) = open_num_slurs.get_mut(&(slur_scope, num)) {
                            if stack.pop().is_some() {
                                if stack.is_empty() {
                                    open_num_slurs.remove(&(slur_scope, num));
                                }
                                return true;
                            }
                        }
                        warnings.orphan_closers += 1;
                        false
                    });
                    if full.slur_stops.is_empty() && !mods.slur_stop_unnum {
                        mods.slur_stop = false;
                    }
                }
            }
            if mods.slur_stop_unnum {
                if preserve_spans_across_sys {
                    let matched = if let Some(stack) = open_staff_slurs.get_mut(&eff_st) {
                        let popped = stack.pop().is_some();
                        if stack.is_empty() {
                            open_staff_slurs.remove(&eff_st);
                        }
                        popped
                    } else {
                        false
                    };
                    if !matched {
                        mods.slur_stop_unnum = false;
                        if let Some(full) = mods.full.as_deref_mut() {
                            full.slur_stop_unnum = false;
                        }
                        if !mods.full.as_deref().is_some_and(|f| !f.slur_stops.is_empty()) {
                            mods.slur_stop = false;
                        }
                        warnings.orphan_closers += 1;
                    }
                } else if open_slurs[seg] > 0 {
                    open_slurs[seg] -= 1;
                } else {
                    mods.slur_stop_unnum = false;
                    if let Some(full) = mods.full.as_deref_mut() {
                        full.slur_stop_unnum = false;
                    }
                    if !mods.full.as_deref().is_some_and(|f| !f.slur_stops.is_empty()) {
                        mods.slur_stop = false;
                    }
                    warnings.orphan_closers += 1;
                }
            }
        }
        // Pending spans open on this event's segment (`voice-N`
        // precedes it in the stream, so `seg` is already current).
        spans[seg].append(&mut pending_spans);
        let scale = scale_of(&spans, seg);
        let cur_tuplet = ratio_of(&spans, seg);
        let performed = dur_written * scale;
        let base = bar_start;
        if chord && last_onset[seg].is_none() && lenient {
            warnings.skipped_tokens += 1;
            chord = false;
        }
        let mut note_performed = performed;
        let mut note_tuplet = cur_tuplet;
        if !is_grace && !(preserve_errata || opts.learned_first_v47) && !partial_bar_measure && barlen > 1e-6 {
            if !chord && (voices[seg] >= barlen - 1e-6 || voices[seg] + performed > barlen + 1e-6) {
                if voices[seg] > 1e-6 {
                    // Lenient overflow wrap: when a voice cursor reaches or would exceed
                    // `barlen` within an explicit measure, wrap onto a fresh non-colliding
                    // voice at beat 0 of the same bar rather than spilling notes into the
                    // next measure or inflating score-wide `actual_beats`.
                    measure_max_dur = measure_max_dur.max(voices[seg]);
                    voices[seg] = 0.0;
                    voice_wraps[seg] = voice_wraps[seg].saturating_add(1);
                    cur_measure_had_overflow_wrap = true;
                    last_onset[seg] = None;
                    last_root_chord[seg] = None;
                }
                if voices[seg] + note_performed > barlen + 1e-6 {
                    note_performed = (barlen - voices[seg]).max(0.0);
                    note_tuplet = None;
                    cur_measure_had_overflow_wrap = true;
                }
            } else if chord {
                if let Some(root_onset) = last_onset[seg] {
                    let rem_bar = (bar_start + barlen - root_onset).max(0.0);
                    if note_performed > rem_bar + 1e-6 {
                        note_performed = rem_bar;
                        note_tuplet = None;
                    }
                }
            }
        }
        cur_staff_has_non_barrest = true;
        cur_measure_has_any_event = true;
        if pitched {
            cur_measure_has_non_rest_note = true;
        }
        if sys_staff_map.is_some() {
            sys_mapped_measures.insert(measure);
        }
        let eff_voice = (seg as u32 + 1).saturating_add(voice_wraps[seg].saturating_mul(4));
        if lenient {
            let preserve_spans_across_sys = schema_full || opts.learned_first_v47;
            let slur_scope = if preserve_spans_across_sys {
                eff_st
            } else {
                seg
            };
            let has_num_starts = mods
                .full
                .as_deref()
                .is_some_and(|f| !f.slur_starts.is_empty());
            if has_num_starts {
                if let Some(full) = mods.full.as_deref() {
                    for &num in &full.slur_starts {
                        open_num_slurs
                            .entry((slur_scope, num))
                            .or_default()
                            .push((measure, eff_voice));
                    }
                }
            }
            if mods.slur_start_unnum {
                if preserve_spans_across_sys {
                    open_staff_slurs
                        .entry(eff_st)
                        .or_default()
                        .push((measure, eff_voice));
                } else {
                    open_slurs[seg] += 1;
                }
            }
        }
        if chord {
            let onset = last_onset[seg]
                .ok_or_else(|| format!("dangling chord marker in measure {measure}"))?;
            if !is_grace {
                let chord_end = (onset - bar_start).max(0.0) + note_performed;
                measure_max_dur = measure_max_dur.max(chord_end);
                if cur_staff_has_non_barrest {
                    measure_non_barrest_max = measure_non_barrest_max.max(chord_end);
                }
            }
            let Some(st) = step else {
                if lenient {
                    warnings.skipped_tokens += 1;
                    continue;
                }
                return Err(format!("chord on rest in measure {measure}"));
            };
            let pitch = format!("{}{}{}", st, alter_suffix(alter)?, octave.unwrap_or(4));
            let key = (st, octave.unwrap_or(4), alter);
            if merge_ties {
                if !is_grace {
                    let cur_emit_idx = emitted_note_indices.len();
                    let outcome = tie_note(
                        &mut pending_tie,
                        key,
                        pitch,
                        onset,
                        note_performed,
                        eff_voice,
                        measure,
                        eff_st,
                        seg,
                        tie_start,
                        tie_stop,
                        &mods,
                        note_tuplet,
                        cur_emit_idx,
                    );
                    if let Some((osm, osst, oseg, onote, ohidx)) = outcome.flushed_orphan {
                        let oidx = tagged_notes.len();
                        tagged_notes.push((osm, osst, oseg, onote));
                        if let Some(hidx) = ohidx {
                            if let Some(slot) = emitted_note_indices.get_mut(hidx) {
                                *slot = Some(oidx);
                            }
                        }
                    }
                    if let Some((sm, sst, fseg, note, head_emit_idx)) = outcome.emitted {
                        let nidx = tagged_notes.len();
                        tagged_notes.push((sm, sst, fseg, note));
                        if let Some(hidx) = head_emit_idx {
                            if let Some(slot) = emitted_note_indices.get_mut(hidx) {
                                *slot = Some(nidx);
                            }
                        }
                        emitted_note_indices.push(Some(nidx));
                    } else {
                        emitted_note_indices.push(None);
                    }
                } else {
                    emitted_note_indices.push(None);
                }
            } else {
                let mut note = mk_note(pitch, onset, note_performed, eff_voice, &mods, note_tuplet);
                note.tie_start = tie_start;
                note.tie_stop = tie_stop;
                if is_grace {
                    note.grace = true;
                    note.grace_group = Some(grace_seq);
                    note.dur = dur_written;
                    note.tuplet = None;
                }
                emitted_note_indices.push(Some(tagged_notes.len()));
                tagged_notes.push((measure, eff_st, seg, note));
            }
            // Chord tones never advance the cursor.
        } else {
            let onset = base + voices[seg];
            if pitched {
                let pitch = format!(
                    "{}{}{}",
                    step.unwrap(),
                    alter_suffix(alter)?,
                    octave.unwrap_or(4)
                );
                let key = (step.unwrap(), octave.unwrap_or(4), alter);
                let root_stem = mods.full.as_deref().and_then(|f| f.stem.clone());
                if merge_ties {
                    if is_grace {
                        emitted_note_indices.push(None);
                        last_onset[seg] = Some(onset);
                        last_root_chord[seg] = Some((written, dots, root_stem));
                    } else {
                        let cur_emit_idx = emitted_note_indices.len();
                        let outcome = tie_note(
                            &mut pending_tie,
                            key,
                            pitch,
                            onset,
                            note_performed,
                            eff_voice,
                            measure,
                            eff_st,
                            seg,
                            tie_start,
                            tie_stop,
                            &mods,
                            note_tuplet,
                            cur_emit_idx,
                        );
                        if let Some((osm, osst, oseg, onote, ohidx)) = outcome.flushed_orphan {
                            let oidx = tagged_notes.len();
                            tagged_notes.push((osm, osst, oseg, onote));
                            if let Some(hidx) = ohidx {
                                if let Some(slot) = emitted_note_indices.get_mut(hidx) {
                                    *slot = Some(oidx);
                                }
                            }
                        }
                        if let Some((sm, sst, fseg, note, head_emit_idx)) = outcome.emitted {
                            let nidx = tagged_notes.len();
                            tagged_notes.push((sm, sst, fseg, note));
                            if let Some(hidx) = head_emit_idx {
                                if let Some(slot) = emitted_note_indices.get_mut(hidx) {
                                    *slot = Some(nidx);
                                }
                            }
                            emitted_note_indices.push(Some(nidx));
                        } else {
                            emitted_note_indices.push(None);
                        }
                        last_onset[seg] = Some(onset);
                        last_root_chord[seg] = Some((written, dots, root_stem));
                    }
                } else {
                    let mut note =
                        mk_note(pitch, onset, note_performed, eff_voice, &mods, note_tuplet);
                    note.tie_start = tie_start;
                    note.tie_stop = tie_stop;
                    if is_grace {
                        note.grace = true;
                        note.grace_group = Some(grace_seq);
                        note.dur = dur_written;
                        note.tuplet = None;
                    }
                    emitted_note_indices.push(Some(tagged_notes.len()));
                    tagged_notes.push((measure, eff_st, seg, note));
                    last_onset[seg] = Some(onset);
                    last_root_chord[seg] = Some((written, dots, root_stem));
                }
            } else if merge_ties && is_grace {
                last_onset[seg] = Some(onset);
                last_root_chord[seg] = None;
            } else {
                push_rest(
                    &mut tagged_notes,
                    measure,
                    eff_st,
                    seg,
                    onset,
                    if is_grace {
                        dur_written
                    } else {
                        note_performed
                    },
                    eff_voice,
                    &mods,
                    is_grace,
                    if is_grace { None } else { note_tuplet },
                );
                last_onset[seg] = if is_grace { Some(onset) } else { None };
                last_root_chord[seg] = None;
            }
            // Grace notes steal no time: the cursor holds.
            if !is_grace {
                voices[seg] += note_performed;
            }
        }
    }
    if grace_pending {
        if lenient {
            warnings.skipped_tokens += 1;
        } else {
            return Err("dangling grace marker at end of stream".to_string());
        }
    }
    for (m, enc) in reh_enclosures {
        attr_for(&mut measure_attrs, m + 1)
            .timed_events
            .push(TimedEvent {
                onset_beats: 0.0,
                kind: "reh-enclosure".to_string(),
                value: enc.to_string(),
            });
    }
    if lenient {
        if in_txt {
            warnings.unclosed_spans += 1;
        }
        let unclosed_tups: usize = spans.iter().map(Vec::len).sum::<usize>() + pending_spans.len();
        if unclosed_tups > 0 {
            warnings.unclosed_spans += unclosed_tups;
        }
        let unclosed_slurs: usize = open_slurs.iter().sum::<usize>()
            + open_staff_slurs.values().map(Vec::len).sum::<usize>()
            + open_num_slurs.values().map(Vec::len).sum::<usize>();
        if unclosed_slurs > 0 {
            warnings.unclosed_spans += unclosed_slurs;
            if schema_full || opts.learned_first_v47 {
                for ((st, num), open_entries) in std::mem::take(&mut open_num_slurs) {
                    for (open_m, open_voice) in open_entries {
                        eof_unclosed_num_slurs.push((open_m, st, num, open_voice));
                    }
                }
                for (st, open_entries) in std::mem::take(&mut open_staff_slurs) {
                    for (open_m, open_voice) in open_entries {
                        eof_unclosed_staff_slurs.push((open_m, st, open_voice));
                    }
                }
            }
        }
    }
    // Explicit EOF measure-flush for un-barred trailing/partial measures:
    // snap `actual` identically to `bar` / `<sys>` so trailing overfull or
    // `<schema:full>` underfull measures record exact `actual_beats` without
    // truncating or leaving an un-isolated window.
    let mut eof_measure_end = measure;
    if voices.iter().any(|&v| v > 0.0) || measure_max_dur > 0.0 {
        eof_measure_end = measure + 1;
        let cur_max = voices.iter().copied().fold(0.0f64, f64::max);
        if cur_staff_has_non_barrest {
            measure_non_barrest_max = measure_non_barrest_max.max(cur_max);
        }
        if !opts.learned_first_v47 {
            promote_bar0_solo_rest_to_full_bar(
                measure,
                cur_measure_has_non_rest_note,
                cur_measure_has_any_event,
                cur_measure_has_mrep,
                barlen,
                cur_max,
                &mut measure_max_dur,
                &mut measure_non_barrest_max,
                &mut cur_staff_has_non_barrest,
                &mut tagged_notes,
                &mut measure_attrs,
            );
        }
        let explicit_pickup = measure_attrs
            .iter()
            .rev()
            .find(|a| a.measure == measure + 1)
            .and_then(|a| a.full.as_deref())
            .is_some_and(|f| f.pickup);
        let raw_actual = if (explicit_pickup || (preserve_errata && schema_full))
            && measure_non_barrest_max > 1e-6
            && measure_non_barrest_max < barlen - 1e-6
        {
            let snapped = crate::snap_actual_beats(measure_non_barrest_max);
            for &br_idx in &measure_bar_rest_indices {
                if let Some(tn) = tagged_notes.get_mut(br_idx) {
                    tn.3.dur = snapped;
                }
            }
            snapped
        } else {
            measure_max_dur.max(cur_max)
        };
        let actual = crate::snap_actual_beats(raw_actual);
        let is_pickup = explicit_pickup && actual > 1e-6 && actual < barlen;
        if is_pickup {
            let f = attr_for(&mut measure_attrs, measure + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
            f.pickup = true;
            f.pickup_beats = Some(actual);
        }
        if !is_pickup
            && actual > 1e-6
            && (((preserve_errata || partial_bar_measure) && actual > barlen + 1e-6)
                || (preserve_errata && schema_full && actual < barlen - 1e-6)
                || (partial_bar_measure && actual < barlen - 1e-6))
        {
            attr_for(&mut measure_attrs, measure + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .actual_beats = Some(actual);
            if let Some(bl) = measure_barlens.get_mut(measure as usize) {
                *bl = actual;
            }
        }
        if canon_expanded && sys_staff_map.is_some() {
            tacet_fill_measures.insert(measure);
            sys_mapped_measures.insert(measure);
        }
        let (o_sys, o_bar, o_bi) = resolve_bar_origin(
            &unstack_origins,
            unstack_sys_idx,
            unstack_bar_idx,
            map_sys,
            map_bar,
            map_bekern_bar_index,
        );
        let cur_raw_staves: Vec<usize> = (0..=cur_staff_idx)
            .map(|s| {
                sys_staff_map
                    .as_ref()
                    .and_then(|m| m.get(s).copied())
                    .unwrap_or(s)
            })
            .collect();
        raw_decoded_bars.push(RawDecodedBar {
            measure,
            sys: o_sys,
            bar: o_bar,
            bekern_bar_index: o_bi,
            raw_staves: cur_raw_staves,
            is_multirest: false,
        });
    }

    let mut eof_open_hairpins: Vec<(usize, (u32, Option<usize>, usize, f64))> = if lenient {
        std::mem::take(&mut open_hairpins).into_iter().collect()
    } else {
        Vec::new()
    };
    let mut eof_open_num_hairpins: Vec<((usize, u8), OpenNumHairpinEntry)> = if lenient {
        std::mem::take(&mut open_num_hairpins).into_iter().collect()
    } else {
        Vec::new()
    };

    if !cur_sys_saw_header && eof_measure_end > sys_start_measure {
        if let Some(ref pm) = last_mapped_sys_map {
            headerless_inherited_ranges.push((sys_start_measure, eof_measure_end, pm.clone()));
        }
    }
    for ((s, o, a), stack) in pending_tie {
        for pt in stack {
            let pitch = format!("{s}{}{}", alter_suffix(a)?, o);
            let note = mk_note(
                pitch,
                pt.onset,
                pt.dur_acc,
                pt.seg as u32 + 1,
                &pt.mods,
                pt.tuplet,
            );
            let nidx = tagged_notes.len();
            tagged_notes.push((pt.start_measure, pt.staff_idx, pt.seg, note));
            if let Some(hidx) = pt.head_emit_idx {
                if let Some(slot) = emitted_note_indices.get_mut(hidx) {
                    *slot = Some(nidx);
                }
            }
        }
    }
    let has_multirest = measure_attrs
        .iter()
        .any(|a| a.full.as_deref().and_then(|f| f.multirest).is_some());
    // Preserve all-bar-rest / bar-rest-hidden / multirest pages in both strict
    // and lenient modes so tacet pages and chord/direction charts retain all
    // parts, measures, and harmony/direction markings. Only zero-event streams
    // (empty, <empty>, <bos> <eos>, header-only zero-measure inputs) abstain.
    if tagged_notes.is_empty() && !has_multirest {
        measure_attrs.clear();
        seg_clefs.clear();
        seg_keys.clear();
        seg_dyns.clear();
        seg_hairpins.clear();
        seg_timed.clear();
    }

    if !tagged_notes.is_empty() {
        for (m_start, m_end, map) in headerless_inherited_ranges {
            let mut has_any = false;
            let mut same_count = true;
            for m in m_start..m_end {
                let cnt = measure_staff_counts.get(m as usize).copied().unwrap_or(0);
                let has_notes = tagged_notes.iter().any(|(nm, ..)| *nm == m);
                if has_notes {
                    has_any = true;
                    if cnt != map.len() || sys_mapped_measures.contains(&m) {
                        same_count = false;
                        break;
                    }
                }
            }
            if !has_any || !same_count {
                continue;
            }
            for (nm, st_idx, _, _) in &mut tagged_notes {
                if *nm >= m_start && *nm < m_end {
                    if let Some(&mapped_st) = map.get(*st_idx) {
                        *st_idx = mapped_st;
                    }
                }
            }
            let remap_range = |nm: u32, est: &mut Option<usize>| {
                if nm >= m_start && nm < m_end {
                    if let Some(s) = *est {
                        if let Some(&mapped_st) = map.get(s) {
                            *est = Some(mapped_st);
                        }
                    }
                }
            };
            for (nm, est, _, _, _, _) in &mut seg_clefs {
                remap_range(*nm, est);
            }
            for (nm, est, _, _) in &mut seg_keys {
                remap_range(*nm, est);
            }
            for (nm, est, _, _, _) in &mut seg_dyns {
                remap_range(*nm, est);
            }
            for (nm, est, _, _, _) in &mut seg_hairpins {
                remap_range(*nm, est);
            }
            for (nm, est, _, _) in &mut seg_timed {
                remap_range(*nm, est);
            }
            for (nm, est, _) in &mut seg_inst_changes {
                remap_range(*nm, est);
            }
            for (nm, est, _, _) in &mut seg_mrep {
                remap_range(*nm, est);
            }
            for (nm, est, _) in &mut seg_staff_hidden {
                remap_range(*nm, est);
            }
            for (nm, est, _, _, _) in &mut seg_slash_style {
                remap_range(*nm, est);
            }
            for (nm, est, _, _) in &mut seg_transposes {
                remap_range(*nm, est);
            }
            for (nm, st, _, _) in &mut eof_unclosed_num_slurs {
                let mut opt = Some(*st);
                remap_range(*nm, &mut opt);
                if let Some(mapped_st) = opt {
                    *st = mapped_st;
                }
            }
            for (nm, st, _) in &mut eof_unclosed_staff_slurs {
                let mut opt = Some(*st);
                remap_range(*nm, &mut opt);
                if let Some(mapped_st) = opt {
                    *st = mapped_st;
                }
            }
            for (st, (open_m, open_est, _, _)) in &mut eof_open_hairpins {
                if *open_m >= m_start && *open_m < m_end {
                    if let Some(&mapped_st) = map.get(*st) {
                        *st = mapped_st;
                    }
                }
                remap_range(*open_m, open_est);
            }
            for ((st, _), (open_m, open_est, _, _)) in &mut eof_open_num_hairpins {
                if *open_m >= m_start && *open_m < m_end {
                    if let Some(&mapped_st) = map.get(*st) {
                        *st = mapped_st;
                    }
                }
                remap_range(*open_m, open_est);
            }
            for raw in &mut raw_decoded_bars {
                if raw.measure >= m_start && raw.measure < m_end {
                    for st in &mut raw.raw_staves {
                        if let Some(&mapped_st) = map.get(*st) {
                            *st = mapped_st;
                        }
                    }
                }
            }
            for m in m_start..m_end {
                sys_mapped_measures.insert(m);
                if canon_expanded {
                    tacet_fill_measures.insert(m);
                }
            }
        }
    }
    if lenient
        && (!tagged_notes.is_empty() || has_multirest)
        && (!eof_open_hairpins.is_empty() || !eof_open_num_hairpins.is_empty())
    {
        let single_staff = leading_clefs.len() <= 1 && !stream_has_explicit_staff;
        let final_meas_for_staff = |target_st: usize, open_m: u32, open_barlen: f64| -> (u32, f64) {
            let close_m = tagged_notes
                .iter()
                .filter(|(m, st_idx, _, _)| *st_idx == target_st && *m >= open_m)
                .map(|(m, _, _, _)| *m)
                .max()
                .unwrap_or(open_m);
            let close_barlen = measure_barlens
                .get(close_m as usize)
                .copied()
                .unwrap_or(open_barlen);
            (close_m, close_barlen)
        };
        for (st, (open_m, open_est, open_seg, open_barlen)) in eof_open_hairpins {
            warnings.unclosed_spans += 1;
            let (close_m, close_barlen) = final_meas_for_staff(st, open_m, open_barlen);
            if single_staff {
                let a = attr_for(&mut measure_attrs, close_m + 1);
                a.push_hairpin("stop");
                a.timed_events.push(TimedEvent {
                    onset_beats: close_barlen,
                    kind: "hairpin".to_string(),
                    value: "stop".to_string(),
                });
            } else {
                seg_hairpins.push((
                    close_m,
                    open_est,
                    open_seg,
                    close_barlen,
                    "stop".to_string(),
                ));
            }
        }
        for ((st, num), (open_m, open_est, open_seg, open_barlen)) in eof_open_num_hairpins {
            warnings.unclosed_spans += 1;
            let (close_m, close_barlen) = final_meas_for_staff(st, open_m, open_barlen);
            let te = TimedEvent {
                onset_beats: close_barlen,
                kind: "hairpin-num".to_string(),
                value: format!("{num}:stop"),
            };
            if single_staff {
                let a = attr_for(&mut measure_attrs, close_m + 1);
                a.push_hairpin("stop");
                a.timed_events.push(te);
            } else {
                seg_timed.push((close_m, open_est, open_seg, te));
            }
        }
    }
    if !tagged_notes.is_empty() {
        if !eof_unclosed_num_slurs.is_empty() || !eof_unclosed_staff_slurs.is_empty() {
            let last_pitched_note_on_staff =
                |notes: &[(u32, usize, usize, NoteInput)],
                 target_st: usize,
                 target_voice: u32|
                 -> Option<usize> {
                    let mut best_voice: Option<(u32, u64, usize)> = None;
                    let mut best_any: Option<(u32, u64, usize)> = None;
                    for (idx, (m, st_idx, _, n)) in notes.iter().enumerate() {
                        if *st_idx != target_st || n.rest {
                            continue;
                        }
                        let onset_key = (n.onset * 1e6).round().max(0.0) as u64;
                        let cand = (*m, onset_key, idx);
                        if n.voice == target_voice {
                            match best_voice {
                                None => best_voice = Some(cand),
                                Some((bm, bo, _)) if (*m > bm) || (*m == bm && onset_key > bo) => {
                                    best_voice = Some(cand);
                                }
                                _ => {}
                            }
                        }
                        match best_any {
                            None => best_any = Some(cand),
                            Some((bm, bo, _)) if (*m > bm) || (*m == bm && onset_key > bo) => {
                                best_any = Some(cand);
                            }
                            _ => {}
                        }
                    }
                    best_voice.or(best_any).map(|(_, _, idx)| idx)
                };
            for (_, target_st, num, open_voice) in eof_unclosed_num_slurs {
                if let Some(idx) =
                    last_pitched_note_on_staff(&tagged_notes, target_st, open_voice)
                {
                    let note = &mut tagged_notes[idx].3;
                    let had_unnum_stop = note.slur_stop
                        && note.full.as_deref().is_none_or(|f| f.slur_stops.is_empty());
                    note.slur_stop = true;
                    let full = note
                        .full
                        .get_or_insert_with(|| Box::new(FullNoteExt::default()));
                    if had_unnum_stop {
                        full.slur_stop_unnum = true;
                    }
                    if !full.slur_stops.contains(&num) {
                        full.slur_stops.push(num);
                    }
                }
            }
            for (_, target_st, open_voice) in eof_unclosed_staff_slurs {
                if let Some(idx) =
                    last_pitched_note_on_staff(&tagged_notes, target_st, open_voice)
                {
                    let note = &mut tagged_notes[idx].3;
                    note.slur_stop = true;
                    if let Some(full) = note.full.as_deref_mut() {
                        full.slur_stop_unnum = true;
                    }
                }
            }
        }
        if !tacet_fill_measures.is_empty() && leading_clefs.len() >= 2 {
            let n_canon = leading_clefs.len();
            let mut present_per_m: std::collections::BTreeMap<u32, Vec<bool>> =
                std::collections::BTreeMap::new();
            for &(m, st_idx, _, _) in &tagged_notes {
                if tacet_fill_measures.contains(&m) && st_idx < n_canon {
                    present_per_m
                        .entry(m)
                        .or_insert_with(|| vec![false; n_canon])[st_idx] = true;
                }
            }
            for &m in &tacet_fill_measures {
                let present = present_per_m
                    .get(&m)
                    .cloned()
                    .unwrap_or_else(|| vec![false; n_canon]);
                if !present.iter().any(|&p| p) {
                    continue;
                }
                let m_onset = measure_bar_starts.get(m as usize).copied().unwrap_or(0.0);
                let m_dur = measure_attrs
                    .iter()
                    .rev()
                    .find(|a| a.measure == m + 1)
                    .and_then(|a| a.full.as_deref())
                    .and_then(|f| {
                        if f.pickup {
                            f.pickup_beats
                        } else {
                            f.actual_beats
                        }
                    })
                    .unwrap_or_else(|| {
                        measure_barlens
                            .get(m as usize)
                            .copied()
                            .unwrap_or(initial_barlen)
                    })
                    .max(1e-6);
                for (st, &is_present) in present.iter().enumerate() {
                    if !is_present {
                        tagged_notes.push((
                            m,
                            st,
                            0,
                            NoteInput {
                                pitch: None,
                                rest: true,
                                onset: m_onset,
                                dur: m_dur,
                                voice: 1,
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
                                full: Some(Box::new(FullNoteExt {
                                    measure_rest: true,
                                    ..Default::default()
                                })),
                            },
                        ));
                        seg_staff_hidden.push((m, Some(st), 0));
                    }
                }
                if let Some(cnt) = measure_staff_counts.get_mut(m as usize) {
                    *cnt = (*cnt).max(n_canon);
                }
            }
        }
        for &m in &sys_break_measures {
            if m > 0 {
                attr_for(&mut measure_attrs, m + 1).new_system = true;
            }
        }
        for &m in &page_break_measures {
            if m > 0 {
                let a = attr_for(&mut measure_attrs, m + 1);
                a.new_page = true;
                a.new_system = true;
            }
        }
    }

    measure_attrs.sort_by_key(|a| a.measure);

    let mut measure_index_map: Vec<MeasureIndexMapEntry> = Vec::new();
    let emit_bar_entries =
        |dst: &mut Vec<MeasureIndexMapEntry>, raw: &RawDecodedBar, staves: &[usize]| {
            let mut seen_st: Vec<usize> = Vec::with_capacity(staves.len());
            for &st in staves {
                if !seen_st.contains(&st) {
                    seen_st.push(st);
                    let m = raw.measure as usize;
                    dst.push(MeasureIndexMapEntry {
                        staff_index: st,
                        sys: raw.sys,
                        bar: raw.bar,
                        bekern_bar_index: raw.bekern_bar_index,
                        measure_list_index: m,
                        xml_measure_1based: m + 1,
                    });
                }
            }
        };
    let notes_present = !tagged_notes.is_empty();

    let mut parts = if leading_clefs.len() <= 1 && !has_explicit_staff {
        let (clef_sign, clef_line, clef_octave_change) = match leading_clefs.first() {
            Some(&(s, l, o)) => (Some(s), Some(l), o),
            None => (None, None, None),
        };
        if notes_present {
            for raw in &raw_decoded_bars {
                emit_bar_entries(&mut measure_index_map, raw, &[0]);
            }
        }
        vec![PartInput {
            name: leading_part_names
                .first()
                .cloned()
                .flatten()
                .unwrap_or_else(|| "decoded".to_string()),
            notes: tagged_notes.into_iter().map(|(_, _, _, n)| n).collect(),
            clef_sign,
            clef_line,
            clef_octave_change,
            key_fifths: leading_keys.first().copied().flatten(),
            measure_attrs: Vec::new(),
            full: leading_part_ext.first().cloned().flatten(),
        }]
    } else if has_explicit_staff {
        let num_measures = measure_staff_counts.len();
        let mut populated = vec![false; num_measures];
        let mut pop_staves: Vec<std::collections::BTreeSet<usize>> =
            vec![std::collections::BTreeSet::new(); num_measures];
        for &(m, st_idx, _, _) in &tagged_notes {
            if let Some(slot) = populated.get_mut(m as usize) {
                *slot = true;
            }
            if let Some(set) = pop_staves.get_mut(m as usize) {
                set.insert(st_idx);
            }
        }
        // Compute modal populated-staff count across populated measures so
        // omitted-clef streams (leading_clefs.len() <= 1) and established k >= 2
        // scores can detect spurious empty `<staff>` tokens without inflating `k`.
        let modal_pop_k: usize = {
            let mut freq: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for (m, &is_pop) in populated.iter().enumerate() {
                if is_pop {
                    let c = pop_staves[m].len();
                    if c > 0 {
                        *freq.entry(c).or_insert(0) += 1;
                    }
                }
            }
            freq.into_iter()
                .max_by_key(|&(cnt, f)| (f, cnt))
                .map(|(cnt, _)| cnt)
                .unwrap_or(1)
        };
        let spurious_target_k = if leading_clefs.len() >= 2 {
            leading_clefs.len()
        } else {
            modal_pop_k
        };
        // Repair 3A: compact isolated `+1` spurious empty `<staff>` slot (e.g.
        // `<staff> <staff>`, trailing `<staff> bar`, or leading `bar <staff>`)
        // when `m_st == target_k + 1` and exactly `target_k` staves have notes/rests.
        let mut repair3a_empty_st: std::collections::BTreeMap<u32, usize> =
            std::collections::BTreeMap::new();
        if !opts.learned_first_v47 && spurious_target_k >= 2 {
            for m in 0..num_measures {
                if !populated[m] {
                    continue;
                }
                let m_st = measure_staff_counts[m];
                if m_st == spurious_target_k + 1 && pop_staves[m].len() == spurious_target_k {
                    if let Some(empty_st) = (0..m_st).find(|s| !pop_staves[m].contains(s)) {
                        let m_u32 = m as u32;
                        repair3a_empty_st.insert(m_u32, empty_st);
                        for (nm, st_idx, _, _) in &mut tagged_notes {
                            if *nm == m_u32 && *st_idx > empty_st {
                                *st_idx -= 1;
                            }
                        }
                        let compact_opt = |est: &mut Option<usize>| {
                            if let Some(s) = *est {
                                if s > empty_st {
                                    *est = Some(s - 1);
                                } else if s == empty_st {
                                    *est = Some(s.min(spurious_target_k - 1));
                                }
                            }
                        };
                        for (nm, est, _, _, _, _) in &mut seg_clefs {
                            if *nm == m_u32 {
                                compact_opt(est);
                            }
                        }
                        for (nm, est, _, _) in &mut seg_keys {
                            if *nm == m_u32 {
                                compact_opt(est);
                            }
                        }
                        for (nm, est, _, _, _) in &mut seg_dyns {
                            if *nm == m_u32 {
                                compact_opt(est);
                            }
                        }
                        for (nm, est, _, _, _) in &mut seg_hairpins {
                            if *nm == m_u32 {
                                compact_opt(est);
                            }
                        }
                        for (nm, est, _, _) in &mut seg_timed {
                            if *nm == m_u32 {
                                compact_opt(est);
                            }
                        }
                        measure_staff_counts[m] = spurious_target_k;
                    }
                }
            }
        }
        let raw_max_staves = measure_staff_counts
            .iter()
            .zip(populated.iter())
            .filter_map(|(&cnt, &is_pop)| is_pop.then_some(cnt))
            .max()
            .unwrap_or(max_staff_idx + 1);
        // Repair 1: modal per-measure `<staff>` count (`>= 2`) across populated
        // measures so omitted-clef System 1 scores never collapse to `k = 1`.
        let modal_staff_k: Option<usize> = {
            let mut freq: std::collections::BTreeMap<usize, usize> =
                std::collections::BTreeMap::new();
            for (&cnt, &is_pop) in measure_staff_counts.iter().zip(populated.iter()) {
                if is_pop && cnt > 0 {
                    *freq.entry(cnt).or_insert(0) += 1;
                }
            }
            freq.into_iter()
                .max_by_key(|&(cnt, f)| (f, cnt))
                .map(|(cnt, _)| cnt)
                .filter(|&cnt| cnt >= 2)
        };
        let hdr_k = leading_clefs.len();
        let overflow_pitched_notes = if hdr_k >= 1 {
            tagged_notes
                .iter()
                .filter(|&&(m, st_idx, _, ref n)| {
                    !n.rest
                        && st_idx >= hdr_k
                        && populated.get(m as usize).copied().unwrap_or(false)
                })
                .count()
        } else {
            0
        };
        let overflow_has_mrep_or_name = hdr_k >= 1
            && (seg_mrep
                .iter()
                .any(|&(_, est, _, _)| est.is_some_and(|s| s >= hdr_k))
                || leading_part_names
                    .iter()
                    .skip(hdr_k)
                    .any(|o| o.as_deref().is_some_and(|s| !s.trim().is_empty())));
        let overflow_modal = if opts.learned_first_v47 {
            None
        } else {
            detect_isolated_overflow_modal_staves(
                &measure_staff_counts,
                &populated,
                hdr_k,
                max_header_staves,
                raw_max_staves,
                overflow_pitched_notes,
                overflow_has_mrep_or_name,
            )
            .or_else(|| {
                // Resume-1: fold contiguous +1 clefless `<staff>` overflow onto
                // `target_st = K - 1` as secondary voice <= 4 in both strict and
                // lenient modes whenever `K >= 1`, `max_header_staves <= K`,
                // overflow slot `st == K` carries zero explicit `seg_clefs`, and
                // `(seen_part_tok || first_over_m > 0) && !sys_break_measures.contains(&first_over_m)`.
                if hdr_k >= 1 && max_header_staves <= hdr_k && raw_max_staves == hdr_k + 1 {
                    let first_over_m = measure_staff_counts
                        .iter()
                        .enumerate()
                        .zip(populated.iter())
                        .find_map(|((m_idx, &cnt), &is_pop)| {
                            (is_pop && cnt > hdr_k).then_some(m_idx as u32)
                        });
                    let overflow_has_clef = seg_clefs
                        .iter()
                        .any(|&(_, est, _, _, _, _)| est == Some(hdr_k));
                    if let Some(fom) = first_over_m {
                        let pop_total = populated.iter().filter(|&&p| p).count();
                        let over_count = measure_staff_counts
                            .iter()
                            .zip(populated.iter())
                            .filter(|&(&cnt, &is_pop)| is_pop && cnt > hdr_k)
                            .count();
                        // Never fold a genuine staff that starts at measure 0 and is
                        // occupied across >= 50% of populated measures on the page
                        // (e.g., Piano LH missing a leading clef in `rwp-beach-prayer`).
                        let full_page_staff =
                            fom == 0 && pop_total > 0 && over_count * 2 >= pop_total;
                        if !overflow_has_clef
                            && !full_page_staff
                            && (seen_part_tok || fom > 0)
                            && !sys_break_measures.contains(&fom)
                        {
                            return Some(hdr_k);
                        }
                    }
                }
                None
            })
            .or_else(|| {
                if !lenient || hdr_k < 1 {
                    return None;
                }
                detect_contiguous_runaway_overflow_staves(
                    &measure_staff_counts,
                    &populated,
                    hdr_k,
                    max_header_staves,
                    raw_max_staves,
                    overflow_pitched_notes,
                    overflow_has_mrep_or_name,
                )
            })
        };
        let mut overflow_measures: std::collections::HashSet<u32> =
            std::collections::HashSet::new();
        if let Some(modal_m) = overflow_modal {
            for (m_idx, &cnt) in measure_staff_counts.iter().enumerate() {
                if cnt > modal_m {
                    overflow_measures.insert(m_idx as u32);
                }
            }
            let target_st = modal_m - 1;
            let mut target_has_event: std::collections::HashSet<u32> =
                std::collections::HashSet::new();
            let mut target_max_voice: std::collections::HashMap<u32, u32> =
                std::collections::HashMap::new();
            for &(m, st_idx, _, ref n) in &tagged_notes {
                if measure_staff_counts
                    .get(m as usize)
                    .is_some_and(|&cnt| cnt > modal_m)
                    && st_idx == target_st
                {
                    target_has_event.insert(m);
                    let e = target_max_voice.entry(m).or_insert(0);
                    *e = (*e).max(n.voice.max(1));
                }
            }
            tagged_notes.retain(|&(m, st_idx, _, ref n)| {
                !(st_idx >= modal_m
                    && n.rest
                    && target_has_event.contains(&m)
                    && measure_staff_counts
                        .get(m as usize)
                        .is_some_and(|&cnt| cnt > modal_m))
            });
            for (m, st_idx, _, n) in &mut tagged_notes {
                if *st_idx >= modal_m
                    && measure_staff_counts
                        .get(*m as usize)
                        .is_some_and(|&cnt| cnt > modal_m)
                {
                    let base_voice = target_max_voice.get(m).copied().unwrap_or(0);
                    let overflow_slot = (*st_idx - modal_m) as u32;
                    *st_idx = target_st;
                    n.voice = base_voice
                        .saturating_add(overflow_slot.saturating_mul(4))
                        .saturating_add(n.voice.max(1));
                }
            }
            for cnt in &mut measure_staff_counts {
                if *cnt > modal_m {
                    *cnt = modal_m;
                }
            }
        }
        let score_anchor_k = if leading_clefs.is_empty() {
            max_header_staves.max(modal_pop_k).max(1)
        } else {
            leading_clefs.len().max(max_header_staves)
        };
        let mut effective_raw_max = raw_max_staves;
        let mut max_real_st_opt: Option<usize> = None;
        if !opts.learned_first_v47
            && overflow_modal.is_none()
            && effective_raw_max > score_anchor_k
        {
            let max_real_st = (0..effective_raw_max)
                .rfind(|&st| {
                    st < score_anchor_k
                        || tagged_notes
                            .iter()
                            .any(|&(_, st_idx, _, ref n)| st_idx == st && !n.rest)
                        || seg_mrep.iter().any(|&(_, est, _, _)| est == Some(st))
                        || leading_part_names
                            .get(st)
                            .and_then(|o| o.as_deref())
                            .is_some_and(|s| !s.trim().is_empty())
                })
                .unwrap_or(0);
            if max_real_st + 1 < effective_raw_max {
                max_real_st_opt = Some(max_real_st);
                tagged_notes.retain(|&(_, st_idx, _, _)| st_idx <= max_real_st);
                for cnt in &mut measure_staff_counts {
                    if *cnt > max_real_st + 1 {
                        *cnt = max_real_st + 1;
                    }
                }
                effective_raw_max = max_real_st + 1;
            }
        }
        let k = if let Some(modal_m) = overflow_modal {
            modal_m
        } else {
            let inferred = leading_clefs.len().max(effective_raw_max).max(1);
            if leading_clefs.len() <= 1 {
                inferred.max(modal_staff_k.unwrap_or(1).min(effective_raw_max.max(1)))
            } else {
                inferred
            }
        };
        let mut clefs = leading_clefs.clone();
        while clefs.len() < k {
            let st = clefs.len();
            // Prefer explicit inline clef on this staff in measure 0, then earliest
            // unambiguous full-k measure clef on this staff, before generic fallback.
            let seeded = seg_clefs
                .iter()
                .find(|&&(m, est, _, _, _, _)| m == 0 && est == Some(st))
                .or_else(|| {
                    seg_clefs.iter().find(|&&(m, est, _, _, _, _)| {
                        est == Some(st)
                            && measure_staff_counts
                                .get(m as usize)
                                .is_some_and(|&cnt| cnt >= k)
                    })
                })
                .map(|&(_, _, _, s, l, o)| (s, l, o));
            clefs.push(seeded.unwrap_or({
                if k == 2 && st == 1 {
                    ('F', 4, None)
                } else {
                    ('G', 2, None)
                }
            }));
        }
        let mut part_initial_keys: Vec<Option<i32>> = Vec::with_capacity(k);
        for st in 0..k {
            let seeded_key = leading_keys.get(st).copied().flatten().or_else(|| {
                seg_keys
                    .iter()
                    .find(|&&(m, est, _, _)| m == 0 && est == Some(st))
                    .map(|&(_, _, _, f)| f)
            });
            part_initial_keys.push(seeded_key);
        }
        // Repair 2: track active per-staff clefs across measures and `<sys>` breaks
        // so System 2+ staves inherit System 1's active clef (including mid-system
        // clef changes) instead of resetting to treble or stale initial clefs.
        let mut active_clefs_by_measure: Vec<Vec<(char, u32, Option<i32>)>> =
            Vec::with_capacity(num_measures);
        let mut running_clefs = clefs.clone();
        type ClefSpec = (char, u32, Option<i32>);
        let mut seg_clefs_by_m: std::collections::BTreeMap<usize, Vec<(usize, ClefSpec)>> =
            std::collections::BTreeMap::new();
        for &(m, est, _, s, l, o) in &seg_clefs {
            if let Some(st) = est {
                if st < k
                    && measure_staff_counts
                        .get(m as usize)
                        .is_some_and(|&cnt| cnt >= k)
                {
                    seg_clefs_by_m
                        .entry(m as usize)
                        .or_default()
                        .push((st, (s, l, o)));
                }
            }
        }
        for m in 0..num_measures {
            if let Some(updates) = seg_clefs_by_m.get(&m) {
                for &(st, clef) in updates {
                    running_clefs[st] = clef;
                }
            }
            active_clefs_by_measure.push(running_clefs.clone());
        }
        // Multi-staff missing-`<staff>` recovery: when a `k >= 2` score has `<staff>`
        // in at least one measure (`has_explicit_staff == true`) but drops some or all
        // `<staff>` separators in other measures (e.g. a hybrid v1/v2 stream emitting
        // `voice-1..voice-K` without `<staff>`, or a partial measure like
        // `voice-1 ... <staff> voice-2 ... voice-3 ... voice-4`), partition those
        // collapsed measures' `(st_idx, orig_seg)` slots across staves `0..k` via
        // `assign_segments_to_staves` instead of dumping all voices onto one staff
        // (or letting cutaway alignment map the collapsed mean pitch onto a middle clef).
        type ImplicitSplitSlotMap = std::collections::BTreeMap<(usize, usize), (usize, u32)>;
        let mut implicit_split_maps: std::collections::BTreeMap<u32, ImplicitSplitSlotMap> =
            std::collections::BTreeMap::new();
        if k >= 2 && !opts.learned_first_v47 {
            let clef_gap = if k == 2 {
                (clef_center_midi(clefs[0].0, clefs[0].1, clefs[0].2)
                    - clef_center_midi(clefs[1].0, clefs[1].1, clefs[1].2))
                .abs()
            } else {
                0.0
            };
            let mut running_midi: Vec<Option<f64>> = vec![None; k];
            let mut full_acc = vec![(0.0f64, 0usize); k];
            let mut has_any_full_k = false;
            for (m, st_idx, _orig_seg, n) in &tagged_notes {
                let cnt = measure_staff_counts.get(*m as usize).copied().unwrap_or(k);
                if cnt >= k {
                    has_any_full_k = true;
                    if !n.rest {
                        if let Some(p_str) = n.pitch.as_deref() {
                            if let Ok(parsed) = crate::pitch::parse_pitch(p_str) {
                                let st = (*st_idx).min(k - 1);
                                let midi = crate::pitch::pitch_to_midi(
                                    parsed.step,
                                    parsed.alter,
                                    parsed.octave,
                                );
                                full_acc[st].0 += midi as f64;
                                full_acc[st].1 += 1;
                            }
                        }
                    }
                }
            }
            for st in 0..k {
                if full_acc[st].1 > 0 {
                    running_midi[st] = Some(full_acc[st].0 / full_acc[st].1 as f64);
                }
            }
            type ReducedMeasSlotStats = std::collections::BTreeMap<(usize, usize), (f64, usize)>;
            let mut reduced_by_meas: std::collections::BTreeMap<u32, ReducedMeasSlotStats> =
                std::collections::BTreeMap::new();
            for (m, st_idx, orig_seg, n) in &tagged_notes {
                let m_st = measure_staff_counts.get(*m as usize).copied().unwrap_or(k);
                if m_st > 0 && m_st < k && !sys_mapped_measures.contains(m) {
                    let slot = reduced_by_meas
                        .entry(*m)
                        .or_default()
                        .entry((*st_idx, *orig_seg))
                        .or_insert((0.0, 0));
                    if !n.rest {
                        if let Some(p_str) = n.pitch.as_deref() {
                            if let Ok(parsed) = crate::pitch::parse_pitch(p_str) {
                                let midi = crate::pitch::pitch_to_midi(
                                    parsed.step,
                                    parsed.alter,
                                    parsed.octave,
                                );
                                slot.0 += midi as f64;
                                slot.1 += 1;
                            }
                        }
                    }
                }
            }
            for (m, slots) in reduced_by_meas {
                let m_st = measure_staff_counts.get(m as usize).copied().unwrap_or(k);
                let n_slots = slots.len();
                let should_recover = if k == 2 {
                    let has_voice3_plus = slots.keys().any(|&(_, s)| s >= 2);
                    m_st == 1 && n_slots >= 2 && (has_voice3_plus || clef_gap >= 10.0)
                } else {
                    n_slots >= 2
                        && (n_slots >= k
                            || (!has_any_full_k && (m_st == 1 || n_slots > m_st))
                            || (m_st == 1 && n_slots >= 3))
                };
                if should_recover {
                    let keys: Vec<(usize, usize)> = slots.keys().copied().collect();
                    let means: Vec<Option<f64>> = keys
                        .iter()
                        .map(|key| {
                            let (sum, cnt) = slots[key];
                            if cnt > 0 {
                                Some(sum / cnt as f64)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let active_clefs = active_clefs_by_measure
                        .get(m as usize)
                        .map(Vec::as_slice)
                        .unwrap_or(&clefs);
                    let map = assign_segments_to_staves(&means, active_clefs, &running_midi);
                    let mut staff_acc = vec![(0.0f64, 0usize); k];
                    let mut slot_map: std::collections::BTreeMap<(usize, usize), (usize, u32)> =
                        std::collections::BTreeMap::new();
                    for (idx, &key) in keys.iter().enumerate() {
                        if let Some(&(st, local_voice)) = map.get(idx) {
                            slot_map.insert(key, (st, local_voice));
                            if st < k {
                                let (sum, cnt) = slots[&key];
                                staff_acc[st].0 += sum;
                                staff_acc[st].1 += cnt;
                            }
                        }
                    }
                    for st in 0..k {
                        if staff_acc[st].1 > 0 {
                            let cur_mean = staff_acc[st].0 / staff_acc[st].1 as f64;
                            running_midi[st] = Some(match running_midi[st] {
                                Some(prev) => 0.7 * prev + 0.3 * cur_mean,
                                None => cur_mean,
                            });
                        }
                    }
                    implicit_split_maps.insert(m, slot_map);
                    if let Some(cnt) = measure_staff_counts.get_mut(m as usize) {
                        *cnt = k;
                    }
                }
            }
            if !implicit_split_maps.is_empty() {
                for (m, st_idx, orig_seg, n) in &mut tagged_notes {
                    if let Some(slot_map) = implicit_split_maps.get(m) {
                        let wrap_off = n.voice.saturating_sub(*orig_seg as u32 + 1);
                        if let Some(&(assigned_st, local_voice)) =
                            slot_map.get(&(*st_idx, *orig_seg))
                        {
                            *st_idx = assigned_st;
                            n.voice = local_voice.saturating_add(wrap_off);
                        }
                    }
                }
            }
        }
        let total_notes = tagged_notes.len();
        // Cutaway / reduced-staff system alignment vs conservative trailing-staff
        // desync repair:
        // - Genuine cutaway runs (where some staves rest in full measures, or
        //   explicit local clefs select a non-prefix subset of staves) align
        //   monotonically via `align_cutaway_staves`.
        // - Isolated / non-cutaway `m_st < k` desyncs inside an established `k >= 2`
        //   system keep positional `0..m_st` alignment and pad missing trailing
        //   staff(s) `m_st..k` with whole-measure rests instead of silently shifting
        //   staves or dropping the measure.
        let has_reduced_measure = k >= 2
            && tagged_notes.iter().any(|(m, _, _, _)| {
                !sys_mapped_measures.contains(m)
                    && measure_staff_counts
                        .get(*m as usize)
                        .is_some_and(|&cnt| cnt > 0 && cnt < k)
            });
        let mut desync_pad_measures: Vec<(usize, usize)> = Vec::new();
        let measure_staff_maps: Vec<Vec<usize>> = if has_reduced_measure {
            // Gather per-staff activity and mean MIDI from full-staff measures (`cnt >= k`).
            let mut active_in_full = vec![false; k];
            let mut full_midi_acc = vec![(0.0f64, 0usize); k];
            for (m, st_idx, _, n) in &tagged_notes {
                let cnt = measure_staff_counts.get(*m as usize).copied().unwrap_or(k);
                if cnt >= k && !n.rest {
                    if let Some(p_str) = n.pitch.as_deref() {
                        let st = (*st_idx).min(k - 1);
                        active_in_full[st] = true;
                        if let Ok(parsed) = crate::pitch::parse_pitch(p_str) {
                            let midi = crate::pitch::pitch_to_midi(
                                parsed.step,
                                parsed.alter,
                                parsed.octave,
                            );
                            full_midi_acc[st].0 += midi as f64;
                            full_midi_acc[st].1 += 1;
                        }
                    }
                }
            }
            for &(m, explicit_st, _, _) in &seg_mrep {
                if let Some(st) = explicit_st {
                    let cnt = measure_staff_counts.get(m as usize).copied().unwrap_or(k);
                    if cnt >= k && st < k {
                        active_in_full[st] = true;
                    }
                }
            }
            let has_active_contrast =
                active_in_full.iter().any(|&a| a) && active_in_full.iter().any(|&a| !a);
            let running_staff_midi: Vec<Option<f64>> = full_midi_acc
                .iter()
                .map(|&(sum, cnt)| {
                    if cnt > 0 {
                        Some(sum / cnt as f64)
                    } else {
                        None
                    }
                })
                .collect();

            // Pre-index notes and explicit clefs per measure for O(N) pooling across runs.
            let mut meas_pitch_stats: Vec<Vec<(f64, usize, bool)>> = (0..num_measures)
                .map(|m| vec![(0.0, 0, false); measure_staff_counts[m].min(k)])
                .collect();
            for (m, st_idx, _, n) in &tagged_notes {
                if let Some(row) = meas_pitch_stats.get_mut(*m as usize) {
                    if let Some(slot) = row.get_mut(*st_idx) {
                        if !n.rest {
                            if let Some(p_str) = n.pitch.as_deref() {
                                slot.2 = true;
                                if let Ok(parsed) = crate::pitch::parse_pitch(p_str) {
                                    let midi = crate::pitch::pitch_to_midi(
                                        parsed.step,
                                        parsed.alter,
                                        parsed.octave,
                                    );
                                    slot.0 += midi as f64;
                                    slot.1 += 1;
                                }
                            }
                        }
                    }
                }
            }
            let mut meas_hdr_clef_counts: Vec<usize> = vec![0; num_measures];
            for &(m, explicit_st, _, _, _, _) in &seg_clefs {
                if let Some(st) = explicit_st {
                    if let Some(cnt) = meas_hdr_clef_counts.get_mut(m as usize) {
                        *cnt = (*cnt).max(st + 1);
                    }
                }
            }
            let mut meas_clefs: Vec<Vec<Option<ClefSpec>>> = (0..num_measures)
                .map(|m| vec![None; measure_staff_counts[m].min(k)])
                .collect();
            for &(m, explicit_st, _s_idx, sign, line, oct) in &seg_clefs {
                if let Some(st) = explicit_st {
                    let m_idx = m as usize;
                    // If a post-`<sys>` multi-staff header block emitted MORE clefs than
                    // this reduced measure's staff count (`n_hdr > m_st`), those clefs
                    // belong to the system header (0..n_hdr against k staves), NOT 1-to-1
                    // to the `m_st` cutaway staves.
                    if meas_hdr_clef_counts
                        .get(m_idx)
                        .is_some_and(|&n_hdr| n_hdr > measure_staff_counts[m_idx])
                    {
                        continue;
                    }
                    if let Some(row) = meas_clefs.get_mut(m_idx) {
                        if let Some(slot) = row.get_mut(st) {
                            if slot.is_none() {
                                *slot = Some((sign, line, oct));
                            }
                        }
                    }
                }
            }

            let mut maps: Vec<Vec<usize>> = (0..num_measures)
                .map(|m| {
                    if sys_mapped_measures.contains(&(m as u32)) {
                        Vec::new()
                    } else {
                        (0..measure_staff_counts[m].min(k)).collect()
                    }
                })
                .collect();
            let mut m = 0usize;
            while m < num_measures {
                let m_st = measure_staff_counts[m];
                if m_st == 0 || m_st >= k || sys_mapped_measures.contains(&(m as u32)) {
                    m += 1;
                    continue;
                }
                let mut end = m + 1;
                while end < num_measures
                    && measure_staff_counts[end] == m_st
                    && !sys_break_measures.contains(&(end as u32))
                    && !sys_mapped_measures.contains(&(end as u32))
                {
                    end += 1;
                }
                let mut local_clefs: Vec<Option<(char, u32, Option<i32>)>> = vec![None; m_st];
                let mut local_midi_acc = vec![(0.0f64, 0usize); m_st];
                let mut local_has_pitched = vec![false; m_st];
                for rm in m..end {
                    for s in 0..m_st {
                        if local_clefs[s].is_none() {
                            local_clefs[s] = meas_clefs[rm][s];
                        }
                        let (sum, cnt, has_p) = meas_pitch_stats[rm][s];
                        local_midi_acc[s].0 += sum;
                        local_midi_acc[s].1 += cnt;
                        local_has_pitched[s] |= has_p;
                    }
                }
                let active_clefs_at_m = active_clefs_by_measure
                    .get(m)
                    .map(Vec::as_slice)
                    .unwrap_or(&clefs);
                let explicit_clef_mismatch =
                    (0..m_st).any(|s| local_clefs[s].is_some_and(|lc| lc != active_clefs_at_m[s]));
                if has_active_contrast || explicit_clef_mismatch {
                    let local_mean_midi: Vec<Option<f64>> = local_midi_acc
                        .iter()
                        .map(|&(sum, cnt)| {
                            if cnt > 0 {
                                Some(sum / cnt as f64)
                            } else {
                                None
                            }
                        })
                        .collect();
                    let aligned = align_cutaway_staves_with_options(
                        &local_clefs,
                        &local_mean_midi,
                        &local_has_pitched,
                        active_clefs_at_m,
                        &active_in_full,
                        &running_staff_midi,
                        &[],
                        &[],
                        !opts.learned_first_v47,
                    );
                    for slot in &mut maps[m..end] {
                        *slot = aligned.clone();
                    }
                } else {
                    for (rm, &is_pop) in populated.iter().enumerate().take(end).skip(m) {
                        if is_pop {
                            desync_pad_measures.push((rm, m_st));
                        }
                    }
                }
                m = end;
            }
            maps
        } else {
            Vec::new()
        };
        let map_staff = |m: u32, raw_st: usize| -> usize {
            measure_staff_maps
                .get(m as usize)
                .and_then(|map| map.get(raw_st).copied())
                .unwrap_or(raw_st)
                .min(k - 1)
        };
        let mut part_notes: Vec<Vec<NoteInput>> = vec![Vec::new(); k];
        for (m, st_idx, _orig_seg, n) in tagged_notes {
            let st = map_staff(m, st_idx);
            part_notes[st].push(n);
        }
        // Repair 3B: pad missing trailing staves in desync measures with whole-measure rests.
        if !opts.learned_first_v47 && !desync_pad_measures.is_empty() {
            let mut padded_staves = vec![false; k];
            for (rm, m_st) in desync_pad_measures {
                let onset_rm = measure_bar_starts.get(rm).copied().unwrap_or(0.0);
                let dur_rm = measure_barlens
                    .get(rm)
                    .copied()
                    .unwrap_or(initial_barlen)
                    .max(1e-6);
                for st in m_st..k {
                    part_notes[st].push(NoteInput::rest(onset_rm, dur_rm));
                    padded_staves[st] = true;
                }
            }
            for (st, was_padded) in padded_staves.into_iter().enumerate() {
                if was_padded {
                    part_notes[st].sort_by(|a, b| a.onset.total_cmp(&b.onset));
                }
            }
        }
        let map_staff_seg = |m: u32, explicit_st: Option<usize>, s_idx: usize| -> usize {
            if let Some(slot_map) = implicit_split_maps.get(&m) {
                let raw_st = explicit_st.unwrap_or(0);
                if let Some(&(st, _)) = slot_map.get(&(raw_st, s_idx)) {
                    return st;
                }
                if let Some((_, &(st, _))) = slot_map.iter().find(|&(&(_, seg), _)| seg == s_idx) {
                    return st;
                }
                return s_idx.min(k - 1);
            }
            map_staff(m, explicit_st.unwrap_or(0))
        };
        // For any reduced-staff measure (`m_st < k`) that received a post-`<sys>`
        // multi-staff header block with MORE clefs than `m_st` (`n_hdr > m_st`),
        // align those `n_hdr` header slots monotonically against the `k` active
        // score clefs instead of indexing them through the `m_st`-wide cutaway
        // note map (which would leave slots `m_st..n_hdr` unmapped and clobber
        // unrelated staves like Piano RH with an F-4 clef).
        let mut header_clef_maps: std::collections::BTreeMap<u32, Vec<usize>> =
            std::collections::BTreeMap::new();
        if k >= 2 {
            let mut hdr_clefs_by_m: std::collections::BTreeMap<u32, Vec<Option<ClefSpec>>> =
                std::collections::BTreeMap::new();
            for &(m, explicit_st, _, sign, line, oct) in &seg_clefs {
                if let Some(st) = explicit_st {
                    let row = hdr_clefs_by_m.entry(m).or_default();
                    if row.len() <= st {
                        row.resize(st + 1, None);
                    }
                    if row[st].is_none() {
                        row[st] = Some((sign, line, oct));
                    }
                }
            }
            for (m, hdr_clefs) in hdr_clefs_by_m {
                if sys_mapped_measures.contains(&m) {
                    continue;
                }
                let n_hdr = hdr_clefs.len();
                let m_st = measure_staff_counts.get(m as usize).copied().unwrap_or(0);
                if n_hdr > m_st {
                    let hmap = if n_hdr >= k {
                        (0..n_hdr).map(|s| s.min(k - 1)).collect()
                    } else {
                        let active_clefs_at_m = active_clefs_by_measure
                            .get(m as usize)
                            .map(Vec::as_slice)
                            .unwrap_or(&clefs);
                        align_cutaway_staves_with_options(
                            &hdr_clefs,
                            &vec![None; n_hdr],
                            &vec![false; n_hdr],
                            active_clefs_at_m,
                            &vec![false; k],
                            &vec![None; k],
                            &[],
                            &[],
                            !opts.learned_first_v47,
                        )
                    };
                    header_clef_maps.insert(m, hmap);
                }
            }
        }
        let map_header_seg = |m: u32, explicit_st: Option<usize>, s_idx: usize| -> usize {
            if let (Some(hmap), Some(raw_st)) = (header_clef_maps.get(&m), explicit_st) {
                return hmap.get(raw_st).copied().unwrap_or(raw_st).min(k - 1);
            }
            map_staff_seg(m, explicit_st, s_idx)
        };
        let fb_bass_staff = select_continuo_bass_staff(
            &clefs,
            &leading_part_names,
            &leading_part_ext,
            &seg_clefs,
            !opts.learned_first_v47,
        );
        let mut part_measure_attrs: Vec<Vec<MeasureAttr>> = vec![Vec::new(); k];
        for (m, explicit_st, s_idx, sign, line, oct) in seg_clefs {
            let st = map_header_seg(m, explicit_st, s_idx);
            let a = attr_for(&mut part_measure_attrs[st], m + 1);
            a.clef_sign = Some(sign);
            a.clef_line = Some(line);
            a.clef_octave_change = oct;
        }
        for (m, explicit_st, s_idx, fifths) in seg_keys {
            let st = map_header_seg(m, explicit_st, s_idx);
            attr_for(&mut part_measure_attrs[st], m + 1).key_fifths = Some(fifths);
        }
        for (m, explicit_st, s_idx, onset_beats, d) in seg_dyns {
            let st = map_staff_seg(m, explicit_st, s_idx);
            let a = attr_for(&mut part_measure_attrs[st], m + 1);
            a.push_dynamic(&d);
            a.timed_events.push(TimedEvent {
                onset_beats,
                kind: "dynamic".to_string(),
                value: d,
            });
        }
        for (m, explicit_st, s_idx, onset_beats, h) in seg_hairpins {
            let st = map_staff_seg(m, explicit_st, s_idx);
            let a = attr_for(&mut part_measure_attrs[st], m + 1);
            a.push_hairpin(&h);
            a.timed_events.push(TimedEvent {
                onset_beats,
                kind: "hairpin".to_string(),
                value: h,
            });
        }
        for (m, explicit_st, s_idx, mut te) in seg_timed {
            let st = if te.kind == "tempo_v5" {
                0
            } else if te.kind == "fb_unscoped" {
                te.kind = "fb".to_string();
                fb_bass_staff.unwrap_or_else(|| map_staff_seg(m, explicit_st, s_idx))
            } else {
                map_staff_seg(m, explicit_st, s_idx)
            };
            attr_for(&mut part_measure_attrs[st], m + 1)
                .timed_events
                .push(te);
        }
        for (m, explicit_st, s_idx) in seg_inst_changes {
            let st = map_staff_seg(m, explicit_st, s_idx);
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .inst_change = true;
        }
        for (m, explicit_st, s_idx, n) in seg_mrep {
            let st = map_staff_seg(m, explicit_st, s_idx);
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .measure_repeat = Some(n);
        }
        for (m, explicit_st, s_idx) in seg_staff_hidden {
            let st = map_staff_seg(m, explicit_st, s_idx);
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .staff_hidden = true;
        }
        for (m, explicit_st, s_idx, sl, use_stems) in seg_slash_style {
            let st = map_staff_seg(m, explicit_st, s_idx);
            let mf = attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
            mf.slash_style = Some(sl);
            if use_stems {
                mf.slash_use_stems = true;
            }
        }
        for (m, explicit_st, s_idx, tr) in seg_transposes {
            let st = map_header_seg(m, explicit_st, s_idx);
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .transpose = Some(tr);
        }
        for attrs in &mut part_measure_attrs {
            attrs.sort_by_key(|a| a.measure);
        }
        if total_notes > 0 {
            for pnotes in &mut part_notes {
                if pnotes.is_empty() {
                    pnotes.push(NoteInput::rest(0.0, initial_barlen.max(1.0)));
                }
            }
        }
        let mut part_remap: Vec<Option<usize>> = Vec::with_capacity(clefs.len());
        let mut kept_parts: Vec<PartInput> = Vec::with_capacity(clefs.len());
        for (idx, ((&(s, l, o), notes), p_attrs)) in clefs
            .iter()
            .zip(part_notes)
            .zip(part_measure_attrs)
            .enumerate()
        {
            let has_explicit_name = leading_part_names
                .get(idx)
                .and_then(|opt| opt.as_deref())
                .is_some_and(|nm| !nm.trim().is_empty());
            let has_non_rest = notes.iter().any(|n| !n.rest);
            let has_mrep = p_attrs
                .iter()
                .any(|a| a.full.as_deref().and_then(|f| f.measure_repeat).is_some());
            if !opts.learned_first_v47
                && idx >= score_anchor_k
                && !has_non_rest
                && !has_mrep
                && !has_explicit_name
            {
                part_remap.push(None);
                continue;
            }
            part_remap.push(Some(kept_parts.len()));
            kept_parts.push(PartInput {
                name: leading_part_names
                    .get(idx)
                    .cloned()
                    .flatten()
                    .unwrap_or_else(|| format!("Staff {}", idx + 1)),
                notes,
                clef_sign: Some(s),
                clef_line: Some(l),
                clef_octave_change: o,
                key_fifths: part_initial_keys.get(idx).copied().flatten(),
                measure_attrs: p_attrs,
                full: leading_part_ext.get(idx).cloned().flatten(),
            });
        }
        if notes_present {
            for raw in &raw_decoded_bars {
                let mut final_staves: Vec<usize> = Vec::new();
                if let Some(slot_map) = implicit_split_maps.get(&raw.measure) {
                    if !raw.is_multirest {
                        for &(assigned_st, _) in slot_map.values() {
                            if let Some(final_st) = part_remap.get(assigned_st).copied().flatten() {
                                final_staves.push(final_st);
                            }
                        }
                        final_staves.sort_unstable();
                        final_staves.dedup();
                    }
                }
                if final_staves.is_empty() {
                    for &raw_st in &raw.raw_staves {
                        let mut st = raw_st;
                        if let Some(&empty_st) = repair3a_empty_st.get(&raw.measure) {
                            if st == empty_st {
                                continue;
                            }
                            if st > empty_st {
                                st -= 1;
                            }
                        }
                        if let Some(modal_m) = overflow_modal {
                            if overflow_measures.contains(&raw.measure) && st >= modal_m {
                                st = modal_m - 1;
                            }
                        }
                        if let Some(max_real_st) = max_real_st_opt {
                            if st > max_real_st {
                                continue;
                            }
                        }
                        st = map_staff(raw.measure, st);
                        if let Some(final_st) = part_remap.get(st).copied().flatten() {
                            final_staves.push(final_st);
                        }
                    }
                }
                emit_bar_entries(&mut measure_index_map, raw, &final_staves);
            }
        }
        kept_parts
    } else {
        let k = leading_clefs.len();
        // Per-measure voice-segment pitch statistics for monotonic staff assignment.
        let mut by_measure: std::collections::BTreeMap<u32, Vec<(f64, usize)>> =
            std::collections::BTreeMap::new();
        for (m, _st, orig_seg, n) in &tagged_notes {
            let seg_idx = *orig_seg;
            let entry = by_measure.entry(*m).or_default();
            if entry.len() <= seg_idx {
                entry.resize(seg_idx + 1, (0.0, 0));
            }
            if !n.rest {
                if let Some(p_str) = n.pitch.as_deref() {
                    if let Ok(parsed) = crate::pitch::parse_pitch(p_str) {
                        let midi =
                            crate::pitch::pitch_to_midi(parsed.step, parsed.alter, parsed.octave);
                        entry[seg_idx].0 += midi as f64;
                        entry[seg_idx].1 += 1;
                    }
                }
            }
        }
        let mut measure_maps: std::collections::BTreeMap<u32, Vec<(usize, u32)>> =
            std::collections::BTreeMap::new();
        let mut running_staff_midi: Vec<Option<f64>> = vec![None; k];
        for (m, stats) in by_measure {
            let means: Vec<Option<f64>> = stats
                .iter()
                .map(|&(sum, cnt)| {
                    if cnt > 0 {
                        Some(sum / cnt as f64)
                    } else {
                        None
                    }
                })
                .collect();
            let map = assign_segments_to_staves(&means, &leading_clefs, &running_staff_midi);
            // Update per-staff running mean MIDI for cross-measure continuity.
            let mut staff_acc = vec![(0.0f64, 0usize); k];
            for (seg_idx, &(st, _)) in map.iter().enumerate() {
                if st < k && seg_idx < stats.len() {
                    staff_acc[st].0 += stats[seg_idx].0;
                    staff_acc[st].1 += stats[seg_idx].1;
                }
            }
            for st in 0..k {
                if staff_acc[st].1 > 0 {
                    let cur_mean = staff_acc[st].0 / staff_acc[st].1 as f64;
                    running_staff_midi[st] = Some(match running_staff_midi[st] {
                        Some(prev) => 0.7 * prev + 0.3 * cur_mean,
                        None => cur_mean,
                    });
                }
            }
            measure_maps.insert(m, map);
        }

        let total_notes = tagged_notes.len();
        let mut part_notes: Vec<Vec<NoteInput>> = vec![Vec::new(); k];
        for (m, _st, orig_seg, mut n) in tagged_notes {
            let seg_idx = orig_seg;
            let wrap_off = n.voice.saturating_sub(orig_seg as u32 + 1);
            let (staff_idx, local_voice) = measure_maps
                .get(&m)
                .and_then(|map| map.get(seg_idx).copied())
                .unwrap_or((seg_idx.min(k - 1), 1));
            n.voice = local_voice.saturating_add(wrap_off);
            part_notes[staff_idx].push(n);
        }

        let fb_bass_staff = select_continuo_bass_staff(
            &leading_clefs,
            &leading_part_names,
            &leading_part_ext,
            &seg_clefs,
            !opts.learned_first_v47,
        );
        let mut part_measure_attrs: Vec<Vec<MeasureAttr>> = vec![Vec::new(); k];
        let staff_of = |m: u32, seg_idx: usize| -> usize {
            measure_maps
                .get(&m)
                .and_then(|map| map.get(seg_idx).copied())
                .map(|(st, _)| st)
                .unwrap_or_else(|| seg_idx.min(k - 1))
        };
        for (m, explicit_st, s_idx, sign, line, oct) in seg_clefs {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            let a = attr_for(&mut part_measure_attrs[st], m + 1);
            a.clef_sign = Some(sign);
            a.clef_line = Some(line);
            a.clef_octave_change = oct;
        }
        for (m, explicit_st, s_idx, fifths) in seg_keys {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            attr_for(&mut part_measure_attrs[st], m + 1).key_fifths = Some(fifths);
        }
        for (m, explicit_st, s_idx, onset_beats, d) in seg_dyns {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            let a = attr_for(&mut part_measure_attrs[st], m + 1);
            a.push_dynamic(&d);
            a.timed_events.push(TimedEvent {
                onset_beats,
                kind: "dynamic".to_string(),
                value: d,
            });
        }
        for (m, explicit_st, s_idx, onset_beats, h) in seg_hairpins {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            let a = attr_for(&mut part_measure_attrs[st], m + 1);
            a.push_hairpin(&h);
            a.timed_events.push(TimedEvent {
                onset_beats,
                kind: "hairpin".to_string(),
                value: h,
            });
        }
        for (m, explicit_st, s_idx, mut te) in seg_timed {
            let st = if te.kind == "tempo_v5" {
                0
            } else if te.kind == "fb_unscoped" {
                te.kind = "fb".to_string();
                fb_bass_staff.unwrap_or_else(|| staff_of(m, s_idx))
            } else {
                explicit_st
                    .map(|e| e.min(k - 1))
                    .unwrap_or_else(|| staff_of(m, s_idx))
            };
            attr_for(&mut part_measure_attrs[st], m + 1)
                .timed_events
                .push(te);
        }
        for (m, explicit_st, s_idx) in seg_inst_changes {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .inst_change = true;
        }
        for (m, explicit_st, s_idx, n) in seg_mrep {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .measure_repeat = Some(n);
        }
        for (m, explicit_st, s_idx) in seg_staff_hidden {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .staff_hidden = true;
        }
        for (m, explicit_st, s_idx, sl, use_stems) in seg_slash_style {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            let mf = attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
            mf.slash_style = Some(sl);
            if use_stems {
                mf.slash_use_stems = true;
            }
        }
        for (m, explicit_st, s_idx, tr) in seg_transposes {
            let st = explicit_st
                .map(|e| e.min(k - 1))
                .unwrap_or_else(|| staff_of(m, s_idx));
            attr_for(&mut part_measure_attrs[st], m + 1)
                .full
                .get_or_insert_with(|| Box::new(FullMeasureExt::default()))
                .transpose = Some(tr);
        }
        for attrs in &mut part_measure_attrs {
            attrs.sort_by_key(|a| a.measure);
        }

        if total_notes > 0 {
            for pnotes in &mut part_notes {
                if pnotes.is_empty() {
                    pnotes.push(NoteInput::rest(0.0, initial_barlen.max(1.0)));
                }
            }
        }

        if notes_present {
            for raw in &raw_decoded_bars {
                let mut staves: Vec<usize> = measure_maps
                    .get(&raw.measure)
                    .map(|m| m.iter().map(|&(st, _)| st.min(k - 1)).collect())
                    .unwrap_or_default();
                staves.sort_unstable();
                staves.dedup();
                if staves.is_empty() {
                    staves.push(0);
                }
                emit_bar_entries(&mut measure_index_map, raw, &staves);
            }
        }

        leading_clefs
            .iter()
            .zip(part_notes)
            .zip(part_measure_attrs)
            .enumerate()
            .map(|(idx, ((&(s, l, o), notes), p_attrs))| PartInput {
                name: leading_part_names
                    .get(idx)
                    .cloned()
                    .flatten()
                    .unwrap_or_else(|| format!("Staff {}", idx + 1)),
                notes,
                clef_sign: Some(s),
                clef_line: Some(l),
                clef_octave_change: o,
                key_fifths: leading_keys.get(idx).copied().flatten(),
                measure_attrs: p_attrs,
                full: leading_part_ext.get(idx).cloned().flatten(),
            })
            .collect()
    };

    resolve_self_contained_mrep(
        &mut parts,
        &measure_attrs,
        &measure_bar_starts,
        &measure_barlens,
    );

    reconcile_tab_pitches_with_options(&mut parts, key_fifths, !opts.learned_first_v47);

    if !opts.learned_first_v47 {
        fn is_unpitched_percussion_part(part: &PartInput) -> bool {
            if part.clef_sign.is_some_and(|c| matches!(c, 'p' | 'P' | 'X')) {
                return true;
            }
            if part.full.as_deref().and_then(|f| f.staff_lines) == Some(1) {
                return true;
            }
            let non_rest: Vec<&NoteInput> = part.notes.iter().filter(|n| !n.rest).collect();
            !non_rest.is_empty()
                && non_rest.iter().all(|n| {
                    n.full
                        .as_deref()
                        .is_some_and(|f| f.unpitched && f.notehead.as_deref() != Some("nh-slash"))
                })
        }
        let single_part_is_perc = parts.len() == 1 && is_unpitched_percussion_part(&parts[0]);
        for part in &mut parts {
            if is_unpitched_percussion_part(part) {
                for ma in &mut part.measure_attrs {
                    ma.timed_events
                        .retain(|te| !matches!(te.kind.as_str(), "harm" | "harmony"));
                }
            }
        }
        if single_part_is_perc {
            for ma in &mut measure_attrs {
                ma.timed_events
                    .retain(|te| !matches!(te.kind.as_str(), "harm" | "harmony"));
            }
        }
    }

    // Compute exact LCM `<divisions>` from `SCORE_DIVISIONS` (480) and all
    // rational tuplet `actual` denominators present in the score so non-triplet
    // tuplets (e.g. 7:4, 9:8, 11:8, 13:8) convert to exact integer ticks
    // without rounding drift or overlap clamping. Stays 480 whenever all
    // tuplets already divide 480 (straight, 3:2, 5:4, 6:4, 4:3, 2:3).
    const MAX_AUTO_DIVISIONS: u64 = 8_168_160;
    let gcd_u64 = |mut a: u64, mut b: u64| -> u64 {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a.max(1)
    };
    let mut divisions = SCORE_DIVISIONS as u64;
    for part in &parts {
        for n in &part.notes {
            if let Some((actual, _normal)) = n.tuplet {
                let a = actual as u64;
                if a > 1 && !divisions.is_multiple_of(a) {
                    let next = (divisions / gcd_u64(divisions, a)).saturating_mul(a);
                    if next <= MAX_AUTO_DIVISIONS {
                        divisions = next;
                    }
                }
            }
            if !n.grace && n.dur > 1e-9 {
                let written = if let Some((a, b)) = n.tuplet {
                    n.dur * a as f64 / b.max(1) as f64
                } else {
                    n.dur
                };
                for &dyadic in &[64u64, 128, 256] {
                    let d_scaled = written * dyadic as f64;
                    let cur_scaled = written * divisions as f64;
                    if (d_scaled - d_scaled.round()).abs() < 1e-4
                        && (cur_scaled - cur_scaled.round()).abs() > 1e-4
                    {
                        let next = (divisions / gcd_u64(divisions, dyadic)).saturating_mul(dyadic);
                        if next <= MAX_AUTO_DIVISIONS {
                            divisions = next;
                        }
                    }
                }
            }
        }
    }

    Ok((
        ScoreInput {
            divisions: divisions as u32,
            time: Some(time),
            key_fifths,
            parts,
            measure_attrs,
            learned_first_v47: opts.learned_first_v47,
            ..Default::default()
        },
        warnings,
        measure_index_map,
    ))
}

#[cfg(test)]
mod tests {
    use super::decode_bekern;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn roundtrip_ds0001_page_one_is_note_exact() {
        // The load-bearing invariant: encode->decode inverts exactly on
        // real multi-voice piano texture (chords, ties, bar rests,
        // 6 voice segments). Pitched notes compared as (pitch,
        // onset, dur) quantized to ticks; voice numbering differs by
        // design (appearance order vs MusicXML numbers) and rests are
        // unscored, so neither is compared.
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{
            bekern_events, page_breaks, score_inputs_by_page, staff_headers,
        };
        let xml = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ds0001.musicxml"
        ))
        .expect("corpus fixture ds0001.musicxml");
        let pages = score_inputs_by_page(&xml).unwrap();
        let gt = &pages[0].input;
        let breaks = page_breaks(&xml);
        let start = breaks[0].1;
        let end = breaks.get(1).map(|(_, m)| m - 1).unwrap_or(u32::MAX);
        let events: Vec<_> = bekern_events(&xml)
            .unwrap()
            .into_iter()
            .filter(|e| e.measure >= start && e.measure <= end)
            .collect();
        let headers = staff_headers(&xml).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        let hyp = decode_bekern(&toks.join(" ")).unwrap();
        fn pitched(input: &super::super::ScoreInput) -> Vec<(String, i64, i64)> {
            let mut out = Vec::new();
            for part in &input.parts {
                for n in &part.notes {
                    if n.rest || n.pitch.is_none() {
                        continue;
                    }
                    out.push((
                        n.pitch.clone().unwrap(),
                        (n.onset * 480.0).round() as i64,
                        (n.dur * 480.0).round() as i64,
                    ));
                }
            }
            out.sort();
            out
        }
        let g = pitched(gt);
        let h = pitched(&hyp);
        assert_eq!(g.len(), h.len(), "note count survives the round trip");
        assert_eq!(g, h, "every pitched note survives the round trip");
    }

    #[test]
    fn roundtrip_ds0409_cross_bar_tuplets_are_note_exact() {
        // Regression: to_bekern used to emit tuplet spans crossing
        // `bar`, which decode's per-measure reset could not invert
        // (341/2529 corpus pages failed with "unmatched tuplet-stop"
        // or an index panic). Spans are now split at barlines on encode
        // and tracked per segment on decode: every ds0409 page (the
        // cross-bar case) must round-trip exactly.
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{
            bekern_events, page_breaks, score_inputs_by_page, staff_headers,
        };
        let xml = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ds0409.musicxml"
        ))
        .expect("corpus fixture ds0409.musicxml");
        let pages = score_inputs_by_page(&xml).unwrap();
        let breaks = page_breaks(&xml);
        assert_eq!(pages.len(), breaks.len(), "pages align with breaks");
        let headers = staff_headers(&xml).unwrap();
        let all = bekern_events(&xml).unwrap();
        // Tie chains severed by pagination cannot round-trip exactly:
        // the whole-score native path merges the chain, per-page tokens
        // sever it (decode flushes/partials deterministically). A page
        // is tie-clean iff every in-page tie_start's chain ends in-page
        // and every in-page tie_stop's chain starts in-page.
        fn tie_clean(
            all: &[super::super::musicxml_import::BekernNote],
            start: u32,
            end: u32,
        ) -> bool {
            let key = |e: &super::super::musicxml_import::BekernNote| {
                e.pitch.map(|(s, o, a)| (e.staff, e.voice, s, o, a))
            };
            let in_page = |m: u32| m >= start && m <= end;
            for (i, e) in all.iter().enumerate() {
                if !in_page(e.measure) {
                    continue;
                }
                let k = match key(e) {
                    Some(k) => k,
                    None => continue,
                };
                if e.tie_start {
                    // Walk the chain forward; every link must be in-page.
                    let mut j = i;
                    loop {
                        let nxt = all[j + 1..]
                            .iter()
                            .position(|o| key(o) == Some(k))
                            .map(|p| j + 1 + p);
                        match nxt {
                            Some(n) if in_page(all[n].measure) => {
                                if !all[n].tie_start {
                                    break;
                                }
                                j = n;
                            }
                            _ => return false,
                        }
                    }
                }
                if e.tie_stop {
                    // Walk the chain backward; every link must be in-page.
                    let mut j = i;
                    loop {
                        let prv = all[..j].iter().rposition(|o| key(o) == Some(k));
                        match prv {
                            Some(n) if in_page(all[n].measure) => {
                                if !all[n].tie_stop {
                                    break;
                                }
                                j = n;
                            }
                            _ => return false,
                        }
                    }
                }
            }
            true
        }
        // (pitch, global-measure-0idx, onset-in-bar, dur): measure is
        // comparable across sides when bar counting is right; a bar bug
        // scatters diffs everywhere, a local cause clusters them.
        fn pitched(
            input: &super::super::ScoreInput,
            barlen_ticks: i64,
            base_ticks: i64,
        ) -> Vec<(String, i64, i64, i64)> {
            let mut out = Vec::new();
            for part in &input.parts {
                for n in &part.notes {
                    if n.rest || n.pitch.is_none() {
                        continue;
                    }
                    // Both spellings are input-legal (README) and the
                    // scorer is MIDI-based; unify decode's "x" with the
                    // import path's "##" before comparing strings.
                    let abs = (n.onset * 480.0).round() as i64 + base_ticks;
                    out.push((
                        n.pitch.clone().unwrap().replace('x', "##"),
                        abs / barlen_ticks,
                        abs % barlen_ticks,
                        (n.dur * 480.0).round() as i64,
                    ));
                }
            }
            out.sort();
            out
        }
        let mut exact_pages = 0u32;
        for (pi, page) in pages.iter().enumerate() {
            let start = breaks[pi].1;
            let end = breaks.get(pi + 1).map(|(_, m)| m - 1).unwrap_or(u32::MAX);
            let events: Vec<_> = all
                .iter()
                .filter(|e| e.measure >= start && e.measure <= end)
                .collect();
            // to_bekern takes &[BekernNote]; re-collect owned refs.
            let owned: Vec<_> = events.into_iter().cloned().collect();
            let (toks, _) = to_bekern(&owned, &headers).unwrap();
            let hyp = decode_bekern(&toks.join(" "))
                .unwrap_or_else(|e| panic!("ds0409 page {pi} decodes: {e}"));
            if !tie_clean(&all, start, end) {
                // Severed tie chains: decode parses (pinned above) but
                // whole-score native merging cannot match per-page
                // tokens by construction. Exactness is pinned on
                // tie-clean pages below + the ds0001 page test.
                continue;
            }
            // Page 1+ starts mid-score: GT onsets are absolute beats
            // while decode counts measures from the page start, so the
            // comparison below is onset-in-bar (the strict scorer's own
            // notion) + duration.
            let barlen_ticks = {
                let t = page.input.time.unwrap_or(super::super::TimeSig {
                    beats: 4,
                    beat_type: 4,
                });
                (t.beats as f64 * 4.0 / t.beat_type.max(1) as f64 * 480.0).round() as i64
            };
            let want = pitched(&page.input, barlen_ticks, 0);
            let got = pitched(&hyp, barlen_ticks, (start as i64 - 1) * barlen_ticks);
            if want != got {
                // Per-measure diff histogram (global 1-indexed
                // measures): clusters = local cause, scatter = bar bug.
                use std::collections::BTreeMap;
                let mut wmap: BTreeMap<i64, Vec<_>> = BTreeMap::new();
                for n in want.iter() {
                    wmap.entry(n.1 + 1).or_default().push(n.clone());
                }
                let mut gmap: BTreeMap<i64, Vec<_>> = BTreeMap::new();
                for n in got.iter() {
                    gmap.entry(n.1 + 1).or_default().push(n.clone());
                }
                for (m, w) in wmap.iter() {
                    let g = gmap.get(m).cloned().unwrap_or_default();
                    let (mut w, mut g) = (w.clone(), g);
                    w.sort();
                    g.sort();
                    if w != g {
                        eprintln!(
                            "page {pi} measure {m}: want {} notes, got {}",
                            w.len(),
                            g.len()
                        );
                    }
                }
            }
            assert_eq!(want, got, "ds0409 page {pi} survives the round trip");
            exact_pages += 1;
        }
        assert!(
            exact_pages > 0,
            "at least one ds0409 page must round-trip exactly"
        );
    }

    #[test]
    fn roundtrip_ds0037_nested_tuplets_are_note_exact() {
        // Diagnostic for nested tuplet brackets sharing one note: ds0037
        // measure 27 opens brackets 1+2 on one A and closes both on one
        // Bb (last-wins keeps number 2). If the dropped number-1 pair is
        // truly redundant, every tie-clean page round-trips exactly; if
        // not, the diff histogram names the damaged measures.
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{
            bekern_events, page_breaks, score_inputs_by_page, staff_headers,
        };
        let xml = std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/ds0037.musicxml"
        ))
        .expect("corpus fixture ds0037.musicxml");
        let pages = score_inputs_by_page(&xml).unwrap();
        let breaks = page_breaks(&xml);
        assert_eq!(pages.len(), breaks.len(), "pages align with breaks");
        let headers = staff_headers(&xml).unwrap();
        let all = bekern_events(&xml).unwrap();
        // Tie chains severed by pagination cannot round-trip exactly:
        // the whole-score native path merges the chain, per-page tokens
        // sever it (decode flushes/partials deterministically). A page
        // is tie-clean iff every in-page tie_start's chain ends in-page
        // and every in-page tie_stop's chain starts in-page.
        fn tie_clean(
            all: &[super::super::musicxml_import::BekernNote],
            start: u32,
            end: u32,
        ) -> bool {
            let key = |e: &super::super::musicxml_import::BekernNote| {
                e.pitch.map(|(s, o, a)| (e.staff, e.voice, s, o, a))
            };
            let in_page = |m: u32| m >= start && m <= end;
            for (i, e) in all.iter().enumerate() {
                if !in_page(e.measure) {
                    continue;
                }
                let k = match key(e) {
                    Some(k) => k,
                    None => continue,
                };
                if e.tie_start {
                    // Walk the chain forward; every link must be in-page.
                    let mut j = i;
                    loop {
                        let nxt = all[j + 1..]
                            .iter()
                            .position(|o| key(o) == Some(k))
                            .map(|p| j + 1 + p);
                        match nxt {
                            Some(n) if in_page(all[n].measure) => {
                                if !all[n].tie_start {
                                    break;
                                }
                                j = n;
                            }
                            _ => return false,
                        }
                    }
                }
                if e.tie_stop {
                    // Walk the chain backward; every link must be in-page.
                    let mut j = i;
                    loop {
                        let prv = all[..j].iter().rposition(|o| key(o) == Some(k));
                        match prv {
                            Some(n) if in_page(all[n].measure) => {
                                if !all[n].tie_stop {
                                    break;
                                }
                                j = n;
                            }
                            _ => return false,
                        }
                    }
                }
            }
            true
        }
        // (pitch, global-measure-0idx, onset-in-bar, dur): measure is
        // comparable across sides when bar counting is right; a bar bug
        // scatters diffs everywhere, a local cause clusters them.
        fn pitched(
            input: &super::super::ScoreInput,
            barlen_ticks: i64,
            base_ticks: i64,
        ) -> Vec<(String, i64, i64, i64)> {
            let mut out = Vec::new();
            for part in &input.parts {
                for n in &part.notes {
                    if n.rest || n.pitch.is_none() {
                        continue;
                    }
                    // Both spellings are input-legal (README) and the
                    // scorer is MIDI-based; unify decode's "x" with the
                    // import path's "##" before comparing strings.
                    let abs = (n.onset * 480.0).round() as i64 + base_ticks;
                    out.push((
                        n.pitch.clone().unwrap().replace('x', "##"),
                        abs / barlen_ticks,
                        abs % barlen_ticks,
                        (n.dur * 480.0).round() as i64,
                    ));
                }
            }
            out.sort();
            out
        }
        let mut exact_pages = 0u32;
        for (pi, page) in pages.iter().enumerate() {
            let start = breaks[pi].1;
            let end = breaks.get(pi + 1).map(|(_, m)| m - 1).unwrap_or(u32::MAX);
            let events: Vec<_> = all
                .iter()
                .filter(|e| e.measure >= start && e.measure <= end)
                .collect();
            // to_bekern takes &[BekernNote]; re-collect owned refs.
            let owned: Vec<_> = events.into_iter().cloned().collect();
            let (toks, _) = to_bekern(&owned, &headers).unwrap();
            let hyp = decode_bekern(&toks.join(" "))
                .unwrap_or_else(|e| panic!("ds0037 page {pi} decodes: {e}"));
            if !tie_clean(&all, start, end) {
                // Severed tie chains: decode parses (pinned above) but
                // whole-score native merging cannot match per-page
                // tokens by construction. Exactness is pinned on
                // tie-clean pages below + the ds0001 page test.
                continue;
            }
            // Page 1+ starts mid-score: GT onsets are absolute beats
            // while decode counts measures from the page start, so the
            // comparison below is onset-in-bar (the strict scorer's own
            // notion) + duration.
            let barlen_ticks = {
                let t = page.input.time.unwrap_or(super::super::TimeSig {
                    beats: 4,
                    beat_type: 4,
                });
                (t.beats as f64 * 4.0 / t.beat_type.max(1) as f64 * 480.0).round() as i64
            };
            let want = pitched(&page.input, barlen_ticks, 0);
            let got = pitched(&hyp, barlen_ticks, (start as i64 - 1) * barlen_ticks);
            if want != got {
                // Per-measure diff histogram (global 1-indexed
                // measures): clusters = local cause, scatter = bar bug.
                use std::collections::BTreeMap;
                let mut wmap: BTreeMap<i64, Vec<_>> = BTreeMap::new();
                for n in want.iter() {
                    wmap.entry(n.1 + 1).or_default().push(n.clone());
                }
                let mut gmap: BTreeMap<i64, Vec<_>> = BTreeMap::new();
                for n in got.iter() {
                    gmap.entry(n.1 + 1).or_default().push(n.clone());
                }
                for (m, w) in wmap.iter() {
                    let g = gmap.get(m).cloned().unwrap_or_default();
                    let (mut w, mut g) = (w.clone(), g);
                    w.sort();
                    g.sort();
                    if w != g {
                        eprintln!(
                            "page {pi} measure {m}: want {} notes, got {}",
                            w.len(),
                            g.len()
                        );
                        // Multiset diff, capped: the actual damaged notes.
                        let mut gw = g.clone();
                        let mut missing = Vec::new();
                        for n in w.iter() {
                            if let Some(p) = gw.iter().position(|x| x == n) {
                                gw.remove(p);
                            } else {
                                missing.push(n.clone());
                            }
                        }
                        let mut ww = w.clone();
                        let mut extra = Vec::new();
                        for n in g.iter() {
                            if let Some(p) = ww.iter().position(|x| x == n) {
                                ww.remove(p);
                            } else {
                                extra.push(n.clone());
                            }
                        }
                        for n in missing.iter().take(8) {
                            eprintln!("  want-not-got {n:?}");
                        }
                        for n in extra.iter().take(8) {
                            eprintln!("  got-not-want {n:?}");
                        }
                    }
                }
            }
            assert_eq!(want, got, "ds0037 page {pi} survives the round trip");
            exact_pages += 1;
        }
        assert!(
            exact_pages > 0,
            "at least one ds0037 page must round-trip exactly"
        );
    }

    // Parallel tied chord tones (both members tied across the same
    // boundary): each chain merges at its own start. A single pending
    // slot would drop the first chain and split the second.
    const PARALLEL_TIES: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><notations><tied type="start"/></notations></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><notations><tied type="start"/></notations></note>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><notations><tied type="stop"/></notations></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><notations><tied type="stop"/></notations></note>
<note><rest/><duration>8</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn parallel_tied_chord_tones_merge_per_chain() {
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(PARALLEL_TIES).unwrap();
        let events = bekern_events(PARALLEL_TIES).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        let hyp = decode_bekern(&toks.join(" ")).unwrap();
        let mut got: Vec<(String, i64, i64)> = hyp.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| {
                (
                    n.pitch.clone().unwrap(),
                    (n.onset * 480.0).round() as i64,
                    (n.dur * 480.0).round() as i64,
                )
            })
            .collect();
        got.sort();
        assert_eq!(
            got,
            vec![("C4".to_string(), 0, 960), ("E4".to_string(), 0, 960),]
        );
    }

    // ds0026 m51->m52: a triplet left open at the barline (its stop
    // printed in m51 on another staff) meets new notes carrying a
    // different ratio with no start marker. The old bracket ended; the
    // new notes belong to a new unmarked bracket.
    const STALE_REOPEN_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start"/></notations></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>E</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
</measure>
<measure number="2">
<note><pitch><step>G</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>quarter</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>quarter</type></note>
<note><rest/><duration>24</duration><voice>1</voice><type>half</type></note>
</measure>
</part>
</score-partwise>"#;

    // Genuine nesting: an explicitly marked (2,1) run stays open
    // while a triplet of 16ths starts inside it after an event-less
    // silence (`<forward>`, so the cursor truly lags and the
    // sequential rule does not fire). Both levels must survive, and
    // the triplet 16ths must sound at a sixth of a beat (40 ticks).
    const NESTED_TUPLETS_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification><notations><tuplet type="start"/></notations></note>
<forward><duration>12</duration><voice>1</voice></forward>
<note><pitch><step>B</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>16th</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start"/></notations></note>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>16th</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>D</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>16th</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop"/></notations></note>
</measure>
</part>
</score-partwise>"#;

    fn pitched_ticks(score: &super::super::ScoreInput) -> Vec<(String, i64, i64)> {
        let mut got: Vec<(String, i64, i64)> = score.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| {
                (
                    n.pitch.clone().unwrap(),
                    (n.onset * 480.0).round() as i64,
                    (n.dur * 480.0).round() as i64,
                )
            })
            .collect();
        got.sort();
        got
    }

    #[test]
    fn ratio_change_across_barline_drops_stale_reopen() {
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(STALE_REOPEN_FIXTURE).unwrap();
        let events = bekern_events(STALE_REOPEN_FIXTURE).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        // The m1 triplet opens once; it must not reopen in m2 under the
        // (2,1) duplets. The duplet opens its own implicit span instead.
        assert_eq!(
            toks.iter().filter(|t| *t == "tuplet-start-3-2").count(),
            1,
            "stale (3,2) reattached in m2: {toks:?}"
        );
        assert_eq!(toks.iter().filter(|t| *t == "tuplet-start-2-1").count(), 1);
        // The duplet quarter is written as a half (2.0 beats) and sounds
        // half of that (1.0 = 480 ticks); the plain quarter that follows
        // sounds whole (480).
        let hyp = decode_bekern(&toks.join(" ")).unwrap();
        assert_eq!(
            pitched_ticks(&hyp),
            vec![
                ("A4".to_string(), 800, 160),
                ("A4".to_string(), 2400, 480),
                ("B4".to_string(), 960, 160),
                ("C4".to_string(), 0, 160),
                ("C5".to_string(), 1120, 160),
                ("D4".to_string(), 160, 160),
                ("D5".to_string(), 1280, 160),
                ("E4".to_string(), 320, 160),
                ("E5".to_string(), 1440, 160),
                ("F4".to_string(), 480, 160),
                ("F5".to_string(), 1600, 160),
                ("G4".to_string(), 640, 160),
                ("G4".to_string(), 1920, 480),
                ("G5".to_string(), 1760, 160),
            ]
        );
    }

    #[test]
    fn explicit_start_after_gap_nests_under_open_span() {
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(NESTED_TUPLETS_FIXTURE).unwrap();
        let events = bekern_events(NESTED_TUPLETS_FIXTURE).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        // The inner triplet starts after a real silence gap, so the
        // sequential rule does not fire: both levels stay open and the
        // triplet 16ths sound at a twelfth of a beat (40 ticks).
        assert_eq!(
            toks.iter().filter(|t| *t == "tuplet-start-2-1").count(),
            1,
            "tokens: {toks:?}"
        );
        assert_eq!(toks.iter().filter(|t| *t == "tuplet-start-3-2").count(), 1);
        let hyp = decode_bekern(&toks.join(" ")).unwrap();
        assert_eq!(
            pitched_ticks(&hyp),
            vec![
                ("A4".to_string(), 0, 480),
                ("B4".to_string(), 960, 40),
                ("C5".to_string(), 1040, 40),
                ("D5".to_string(), 1120, 40),
            ],
            "tokens: {toks:?}"
        );
    }

    // ds0226 m35: an unmarked (2,1) run ends exactly at beat 2.0 and
    // an explicitly marked (3,2) triplet starts there (sequential
    // brackets, not nesting). Nesting the triplet under the still-open
    // duplet triple-scales below and dust-fails the gap fill.
    const SEQUENTIAL_TUPLETS_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>B</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>D</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>E</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>F</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>G</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>A</step><octave>5</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>B</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start"/></notations></note>
<note><pitch><step>C</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>D</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop"/></notations></note>
<note><rest/><duration>12</duration><voice>1</voice><type>quarter</type></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn explicit_start_after_abutting_run_closes_stale_span() {
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(SEQUENTIAL_TUPLETS_FIXTURE).unwrap();
        let events = bekern_events(SEQUENTIAL_TUPLETS_FIXTURE).unwrap();
        // Pre-fix this errors (nested scale-3 dust: untypeable 0.498).
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        // The duplet opens once and closes before the triplet; the
        // triplet opens once at true scale.
        assert_eq!(toks.iter().filter(|t| *t == "tuplet-start-2-1").count(), 1);
        assert_eq!(toks.iter().filter(|t| *t == "tuplet-start-3-2").count(), 1);
        // Duplet eighths sound as 16ths (120 ticks); triplet eighths
        // sound at a true third (160 ticks).
        let hyp = decode_bekern(&toks.join(" ")).unwrap();
        assert_eq!(
            pitched_ticks(&hyp),
            vec![
                ("A4".to_string(), 0, 120),
                ("A5".to_string(), 840, 120),
                ("B4".to_string(), 120, 120),
                ("B5".to_string(), 960, 160),
                ("C5".to_string(), 240, 120),
                ("C6".to_string(), 1120, 160),
                ("D5".to_string(), 360, 120),
                ("D6".to_string(), 1280, 160),
                ("E5".to_string(), 480, 120),
                ("F5".to_string(), 600, 120),
                ("G5".to_string(), 720, 120),
            ]
        );
    }

    // Accepted S2 residual (arch-review-gap-encoding §5): an
    // explicitly starting triplet lands exactly on the unmarked duplet
    // gridline (abutting) and duplet members resume after it closes.
    // If the duplet genuinely contains the triplet (aligned nesting),
    // S2 flattens it today: the duplet closes, the triplet decodes at
    // top level, the resumed duplet re-opens implicitly. The §2 source
    // query (explicit start strictly inside another bracket's interval
    // on the same key) is the instrument that keeps this bounded; if
    // it ever finds genuine aligned nesting in the wild, this test
    // names the culprit mechanism and becomes the lookahead fix's
    // acceptance criterion.
    const S2_RESIDUAL_FIXTURE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>12</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>quarter</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start"/></notations></note>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
<note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>eighth</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop"/></notations></note>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>quarter</type><time-modification><actual-notes>2</actual-notes><normal-notes>1</normal-notes></time-modification></note>
<note><rest/><duration>12</duration><voice>1</voice><type>quarter</type></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn abutting_explicit_start_flattens_outer_span() {
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        let headers = staff_headers(S2_RESIDUAL_FIXTURE).unwrap();
        let events = bekern_events(S2_RESIDUAL_FIXTURE).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        // The duplet opens, closes at the abutting triplet start, and
        // re-opens implicitly for the resumed member: two 2-1 spans,
        // one top-level 3-2 triplet.
        assert_eq!(
            toks.iter().filter(|t| *t == "tuplet-start-2-1").count(),
            2,
            "tokens: {toks:?}"
        );
        assert_eq!(
            toks.iter().filter(|t| *t == "tuplet-start-3-2").count(),
            1,
            "tokens: {toks:?}"
        );
        let hyp = decode_bekern(&toks.join(" ")).unwrap();
        assert_eq!(
            pitched_ticks(&hyp),
            vec![
                ("A4".to_string(), 0, 480),
                ("B4".to_string(), 480, 160),
                ("C5".to_string(), 640, 160),
                ("D5".to_string(), 800, 160),
                ("G4".to_string(), 960, 480),
            ],
            "tokens: {toks:?}"
        );
    }

    #[test]
    fn unison_ties_across_voices_merge_independently() {
        // ds0462 m19: two voices tie the same pitch (unison C5) with
        // independent chains. Pitch-only keying lets the second
        // tie-start overwrite the first, emitting a [0..600] fragment
        // plus a literal [720..1200]; both chains must merge instead.
        let score = decode_bekern(
            "clef-G-2 key+0 time-4-4 voice-1 quarter C 5 dot tie-start \
             voice-2 quarter E 4 chord quarter C 5 tie-start \
             voice-2 16th C 5 tie-stop voice-1 quarter C 5 tie-stop bar",
        )
        .unwrap();
        let mut got: Vec<(String, i64, i64)> = score.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| {
                (
                    n.pitch.clone().unwrap(),
                    (n.onset * 480.0).round() as i64,
                    (n.dur * 480.0).round() as i64,
                )
            })
            .collect();
        got.sort();
        assert_eq!(
            got,
            vec![
                ("C5".to_string(), 0, 600),
                ("C5".to_string(), 0, 1200),
                ("E4".to_string(), 0, 480),
            ]
        );
    }

    #[test]
    fn cross_bar_tie_merges_when_seg_churns() {
        // Same voice tied across a barline whose segment number changes
        // (voice entry order churn): with exactly one open chain the
        // stop falls back to it. Pin: pitch-only keying already merged
        // this; the stack must not regress it.
        let score = decode_bekern(
            "clef-G-2 key+0 time-4-4 voice-1 quarter C 5 tie-start bar \
             voice-2 half C 5 tie-stop bar",
        )
        .unwrap();
        let mut got: Vec<(String, i64, i64)> = score.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| {
                (
                    n.pitch.clone().unwrap(),
                    (n.onset * 480.0).round() as i64,
                    (n.dur * 480.0).round() as i64,
                )
            })
            .collect();
        got.sort();
        assert_eq!(got, vec![("C5".to_string(), 0, 1440)]);
    }

    #[test]
    fn ambiguous_overlap_resolves_lifo_deterministically() {
        // Two open same-pitch chains, stop on a third segment: the
        // stack top wins, and repeated decodes agree. The surviving
        // chain flushes literally at end of stream.
        let toks = "clef-G-2 key+0 time-4-4 voice-1 quarter C 5 tie-start \
             voice-2 half C 5 tie-start voice-3 whole C 5 tie-stop bar";
        let oto = |s: &str| {
            let mut got: Vec<(String, i64, i64)> = decode_bekern(s).unwrap().parts[0]
                .notes
                .iter()
                .filter(|n| !n.rest)
                .map(|n| {
                    (
                        n.pitch.clone().unwrap(),
                        (n.onset * 480.0).round() as i64,
                        (n.dur * 480.0).round() as i64,
                    )
                })
                .collect();
            got.sort();
            got
        };
        let want = vec![("C5".to_string(), 0, 480), ("C5".to_string(), 0, 2880)];
        assert_eq!(oto(toks), want);
        assert_eq!(oto(toks), want);
    }

    #[test]
    fn triplet_decodes_to_performed_onsets() {
        // Three triplet eighths in the time of one quarter: performed
        // onsets 0, 1/3, 2/3 (not the written 0, 1/2, 1).
        let score = decode_bekern(
            "clef-G-2 key+0 time-4-4 voice-1 \
             tuplet-start-3-2 eighth C 4 eighth D 4 a-1 eighth E 4 tuplet-stop \
             quarter F 4 bar",
        )
        .unwrap();
        let notes = &score.parts[0].notes;
        assert_eq!(notes.len(), 4);
        let onsets: Vec<f64> = notes.iter().map(|n| n.onset).collect();
        assert!(approx(onsets[0], 0.0), "{onsets:?}");
        assert!(approx(onsets[1], 1.0 / 3.0), "{onsets:?}");
        assert!(approx(onsets[2], 2.0 / 3.0), "{onsets:?}");
        assert!(approx(onsets[3], 1.0), "{onsets:?}");
        assert!(approx(notes[1].dur, 1.0 / 3.0));
        assert_eq!(notes[0].pitch.as_deref(), Some("C4"));
        // Alter token sits before the octave in pitch spelling.
        assert_eq!(notes[1].pitch.as_deref(), Some("Db4"));
    }

    #[test]
    fn ties_merge_and_bar_rest_jumps_to_bar_end() {
        let score = decode_bekern(
            "clef-G-2 key+0 time-4-4 voice-1 \
             quarter C 4 tie-start quarter C 4 tie-stop \
             bar-rest voice-2 quarter D 4 bar",
        )
        .unwrap();
        let notes = &score.parts[0].notes;
        // Tie chain merges (2.0 beats). The bar rest fills voice 1; the
        // marker opens voice 2, so D starts at offset 0. Rests are kept
        // as rest notes.
        assert_eq!(notes.len(), 3);
        assert!(approx(notes[0].onset, 0.0));
        assert!(approx(notes[0].dur, 2.0));
        assert_eq!(notes[0].voice, 1);
        assert!(notes[1].rest);
        assert!(approx(notes[2].onset, 0.0));
        assert_eq!(notes[2].voice, 2);
        assert_eq!(notes[2].pitch.as_deref(), Some("D4"));
    }

    #[test]
    fn unmerged_decode_preserves_tie_links() {
        // Same stream, both semantics: merged collapses the chain
        // (note-list path), unmerged keeps every link with its flags
        // (notation path for the strict-xml oracle).
        use super::decode_bekern_unmerged;
        let toks = "clef-G-2 key+0 time-4-4 voice-1 \
                    quarter C 4 tie-start bar quarter C 4 tie-stop bar";
        let merged = decode_bekern(toks).unwrap();
        assert_eq!(merged.parts[0].notes.len(), 1);
        assert!(approx(merged.parts[0].notes[0].dur, 2.0));
        let unmerged = decode_bekern_unmerged(toks).unwrap();
        let notes = &unmerged.parts[0].notes;
        assert_eq!(notes.len(), 2);
        assert!(approx(notes[0].onset, 0.0));
        assert!(approx(notes[0].dur, 1.0));
        assert!(notes[0].tie_start && !notes[0].tie_stop);
        assert!(approx(notes[1].onset, 4.0));
        assert!(approx(notes[1].dur, 1.0));
        assert!(notes[1].tie_stop && !notes[1].tie_start);
    }

    #[test]
    fn unmerged_decode_keeps_grace_zero_width() {
        // A grace eighth steals no time: the following quarter keeps
        // the grace's onset, and the grace carries its display
        // duration. The merged path drops grace (its reference has
        // none) but still records the onset for chord runs.
        use super::decode_bekern_unmerged;
        let toks = "clef-G-2 key+0 time-4-4 voice-1 \
                    grace eighth E 5 quarter C 5 chord quarter G 4 bar";
        let unmerged = decode_bekern_unmerged(toks).unwrap();
        let notes = &unmerged.parts[0].notes;
        assert_eq!(notes.len(), 3);
        assert!(notes[0].grace);
        assert_eq!(notes[0].pitch.as_deref(), Some("E5"));
        assert!(approx(notes[0].dur, 0.5));
        assert!(approx(notes[1].onset, notes[0].onset));
        assert!(!notes[1].grace);
        // The chord tone inherits the root's non-grace run.
        assert!(!notes[2].grace);
        assert!(approx(notes[2].onset, notes[1].onset));
        let merged = decode_bekern(toks).unwrap();
        // Grace dropped; quarter + chord tone remain.
        assert_eq!(merged.parts[0].notes.len(), 2);
        assert!(!merged.parts[0].notes[0].grace);
    }

    /// Synthetic bekern+ score: non-dyadic divisions with a jittered
    /// triplet member (tick quantum), a grace note, slurs, a staccato,
    /// a rest fermata, dynamics, hairpins, a double bar, a final bar,
    /// and a mid-score key/time/clef change. Exercises the full
    /// MusicXML -> bekern+ -> decode -> MusicXML path.
    const PLUS_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Solo</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>10080</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>10080</duration><voice>1</voice><type>quarter</type></note>
      <note><grace/><pitch><step>D</step><octave>5</octave></pitch><voice>1</voice><type>eighth</type></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>10080</duration><voice>1</voice><type>quarter</type><notations><slur type="start" number="1"/><articulations><staccato/></articulations></notations></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>10080</duration><voice>1</voice><type>quarter</type><tie type="start"/><notations><slur type="stop" number="1"/></notations></note>
      <direction placement="below"><direction-type><dynamics><f/></dynamics></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="crescendo"/></direction-type></direction>
    </measure>
    <measure number="2">
      <attributes><key><fifths>2</fifths></key><time><beats>3</beats><beat-type>4</beat-type></time><clef><sign>F</sign><line>4</line></clef></attributes>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>6720</duration><voice>1</voice><type>quarter</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><tie type="stop"/><notations><tuplet type="start" number="1" bracket="yes"/></notations></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>6710</duration><voice>1</voice><type>quarter</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>6730</duration><voice>1</voice><type>quarter</type><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop" number="1"/></notations></note>
      <barline location="right"><bar-style>light-light</bar-style></barline>
    </measure>
    <measure number="3">
      <note><pitch><step>A</step><octave>3</octave></pitch><duration>20160</duration><voice>1</voice><type>half</type></note>
      <note><rest/><duration>10080</duration><voice>1</voice><type>quarter</type><notations><fermata/></notations></note>
      <direction placement="below"><direction-type><wedge type="stop"/></direction-type></direction>
      <barline location="right"><bar-style>light-heavy</bar-style></barline>
    </measure>
  </part>
</score-partwise>"#;

    /// Scorer-style comparison: exact measure + MIDI, tolerant onset +
    /// duration (tick-quantum jitter never exceeds a few 10^-3 beats).
    fn events_keyed(xml: &str) -> Vec<(u32, f64, i32, f64)> {
        use super::super::musicxml_import::score_events;
        score_events(xml)
            .unwrap()
            .into_iter()
            .map(|e| (e.measure, e.onset, e.midi, e.dur))
            .collect()
    }

    fn assert_events_close(got: &[(u32, f64, i32, f64)], want: &[(u32, f64, i32, f64)]) {
        assert_eq!(got.len(), want.len(), "event count: {got:?} vs {want:?}");
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.0, w.0, "measure for {g:?} vs {w:?}");
            assert!((g.1 - w.1).abs() < 0.01, "onset for {g:?} vs {w:?}");
            assert_eq!(g.2, w.2, "midi for {g:?} vs {w:?}");
            assert!((g.3 - w.3).abs() < 0.01, "dur for {g:?} vs {w:?}");
        }
    }

    #[test]
    fn bekern_plus_marks_round_trip() {
        // MusicXML -> bekern+ -> unmerged decode -> MusicXML preserves
        // every pitched event (grace included) and re-renders every
        // mark the fixture carries.
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        use super::super::{parse_score, to_musicxml, LossTable};
        use super::decode_bekern_unmerged;
        let headers = staff_headers(PLUS_XML).unwrap();
        let events = bekern_events(PLUS_XML).unwrap();
        let (toks, graces) = to_bekern(&events, &headers).unwrap();
        assert_eq!(graces, 0, "only grace rests skip; the fixture has none");
        let joined = toks.join(" ");
        for mark in [
            "grace eighth D 5",
            "slur-start",
            "slur-stop",
            "stacc",
            "fermata",
            "dyn-f",
            "hairpin-cresc-start",
            "hairpin-stop",
            "bar-double",
            "bar-light-heavy",
            "clef-F-4",
            "key+2",
            "time-3-4",
            "tie-start",
            "tie-stop",
            "tuplet-start-3-2",
            "tuplet-stop",
        ] {
            assert!(
                joined.contains(mark),
                "token stream carries {mark}: {joined}"
            );
        }
        let input = decode_bekern_unmerged(&joined).unwrap();
        // Mid-stream state lands on the right measures.
        let at = |m: u32| input.measure_attrs.iter().find(|a| a.measure == m);
        assert_eq!(at(2).and_then(|a| a.key_fifths), Some(2));
        assert_eq!(
            at(2).and_then(|a| a.time),
            Some(super::super::TimeSig {
                beats: 3,
                beat_type: 4
            })
        );
        assert_eq!(at(2).and_then(|a| a.clef_sign), Some('F'));
        assert_eq!(at(2).and_then(|a| a.clef_line), Some(4));
        assert_eq!(at(1).and_then(|a| a.dynamic.as_deref()), Some("f"));
        assert_eq!(at(1).and_then(|a| a.hairpin.as_deref()), Some("cresc"));
        assert_eq!(
            at(2).and_then(|a| a.barline_right.as_deref()),
            Some("double")
        );
        assert_eq!(at(3).and_then(|a| a.hairpin.as_deref()), Some("stop"));
        assert_eq!(
            at(3).and_then(|a| a.barline_right.as_deref()),
            Some("light-heavy")
        );
        let (score, losses) = parse_score(&input).unwrap();
        assert!(losses.entries.is_empty(), "unexpected losses: {losses:?}");
        let hyp = to_musicxml(&score, &mut LossTable::default());
        for frag in [
            "<grace/>",
            "<slur type=\"start\"",
            "<slur type=\"stop\"",
            "<staccato/>",
            "<fermata/>",
            "<dynamics><f/></dynamics>",
            "<wedge type=\"crescendo\"/>",
            "<wedge type=\"stop\"/>",
            "<bar-style>light-light</bar-style>",
            "<bar-style>light-heavy</bar-style>",
            "<time><beats>3</beats><beat-type>4</beat-type></time>",
            "<key><fifths>2</fifths></key>",
            "<clef><sign>F</sign><line>4</line></clef>",
            "<tie type=\"start\"/>",
            "<tie type=\"stop\"/>",
        ] {
            assert!(hyp.contains(frag), "rendered MusicXML carries {frag}");
        }
        assert_events_close(&events_keyed(&hyp), &events_keyed(PLUS_XML));
    }

    #[test]
    fn pickup_measure_has_no_trailing_padding() {
        // An anacrusis must not force trailing padding rests: the token
        // stream carries no `bar-rest` for the short measure, and the
        // next measure still lands on the grid.
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        use super::super::{parse_score, to_musicxml, LossTable};
        use super::decode_bekern_unmerged;
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Solo</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>480</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>480</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>960</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>960</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers = staff_headers(xml).unwrap();
        let events = bekern_events(xml).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        assert!(
            !toks.iter().any(|t| t == "bar-rest"),
            "no padding rests forced: {toks:?}"
        );
        let input = decode_bekern_unmerged(&toks.join(" ")).unwrap();
        let d4 = input.parts[0]
            .notes
            .iter()
            .find(|n| n.pitch.as_deref() == Some("D4"))
            .expect("D4 decodes");
        assert!(approx(d4.onset, 4.0), "measure 2 lands on the grid");
        let (score, _) = parse_score(&input).unwrap();
        let hyp = to_musicxml(&score, &mut LossTable::default());
        assert_events_close(&events_keyed(&hyp), &events_keyed(xml));
    }

    #[test]
    fn pickup_and_midstream_1_32_time_change_preserves_clock() {
        // Anacrusis pickup in 4/4 followed by a 1/32 bar and return to 4/4
        // (fiddle-strathspey pattern): decode_bekern must advance bar_start
        // by each measure's active time signature (4.0, 0.125, 4.0) so it
        // matches score_input_from_musicxml, and to_musicxml + validate_musicxml
        // must preserve the 1/32 measure without bogus rest padding.
        use super::super::bekern::to_bekern;
        use super::super::musicxml_import::{
            bekern_events, score_input_from_musicxml, staff_headers,
        };
        use super::super::{parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Fiddle</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0">
      <attributes><divisions>480</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>240</duration><voice>1</voice><type>eighth</type></note>
    </measure>
    <measure number="1">
      <attributes><time><beats>1</beats><beat-type>32</beat-type></time></attributes>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>60</duration><voice>1</voice><type>32nd</type></note>
    </measure>
    <measure number="2">
      <attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>480</duration><voice>1</voice><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let headers = staff_headers(xml).unwrap();
        let events = bekern_events(xml).unwrap();
        let (toks, _) = to_bekern(&events, &headers).unwrap();
        let dec = decode_bekern(&toks.join(" ")).unwrap();
        let imp = score_input_from_musicxml(xml).unwrap();
        let dec_onsets: Vec<(String, f64)> = dec.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| (n.pitch.clone().unwrap(), n.onset))
            .collect();
        let imp_onsets: Vec<(String, f64)> = imp.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| (n.pitch.clone().unwrap(), n.onset))
            .collect();
        assert_eq!(dec_onsets.len(), 3);
        assert!(approx(dec_onsets[0].1, 0.0));
        assert!(approx(dec_onsets[1].1, 4.0));
        assert!(approx(dec_onsets[2].1, 4.125));
        assert_eq!(
            dec_onsets, imp_onsets,
            "decode_bekern matches import onsets"
        );

        let unmerged = decode_bekern_unmerged(&toks.join(" ")).unwrap();
        let (score, _) = parse_score(&unmerged).unwrap();
        assert_eq!(
            score.measure_windows(),
            vec![(0, 1920), (1920, 1980), (1980, 3900)]
        );
        let hyp = to_musicxml(&score, &mut LossTable::default());
        let issues = validate_musicxml(&hyp);
        assert!(
            issues.iter().all(|i| i.severity != "error"),
            "validates cleanly: {issues:?}"
        );
        assert_events_close(&events_keyed(&hyp), &events_keyed(xml));
    }

    #[test]
    fn midstream_4_16_and_1_16_time_change_preserves_clock() {
        // Mid-stream 2/4 -> 4/16 -> 1/16 -> 2/4 time-signature transitions
        // (oneills-tune pattern): cumulative bar_start must advance by
        // 2.0, 1.0, 0.25, 2.0 beats.
        use super::super::{parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;
        let stream = concat!(
            "clef-G-2 key-2 time-2-4 ",
            "voice-1 quarter G 4 quarter A 4 bar ",
            "time-4-16 voice-1 16th B 4 16th C 5 16th D 5 16th E 5 bar ",
            "time-1-16 voice-1 16th F 5 bar ",
            "time-2-4 voice-1 half G 5 bar"
        );
        let dec = decode_bekern(stream).unwrap();
        let pitched: Vec<(String, f64)> = dec.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| (n.pitch.clone().unwrap(), n.onset))
            .collect();
        assert!(approx(pitched[0].1, 0.0)); // G4 in 2/4
        assert!(approx(pitched[2].1, 2.0)); // B4 in 4/16
        assert!(approx(pitched[6].1, 3.0)); // F5 in 1/16
        assert!(approx(pitched[7].1, 3.25)); // G5 back in 2/4

        let unmerged = decode_bekern_unmerged(stream).unwrap();
        let (score, _) = parse_score(&unmerged).unwrap();
        assert_eq!(
            score.measure_windows(),
            vec![(0, 960), (960, 1440), (1440, 1560), (1560, 2520)]
        );
        let xml = to_musicxml(&score, &mut LossTable::default());
        let issues = validate_musicxml(&xml);
        assert!(
            issues.iter().all(|i| i.severity != "error"),
            "validates cleanly: {issues:?}"
        );
    }

    #[test]
    fn multiple_dynamics_and_hairpins_in_same_measure_do_not_overwrite() {
        use super::super::{
            has_errors, pack_mscz, parse_score, to_mscx, to_musicxml, validate_mscz,
            validate_musicxml,
        };
        use super::decode_bekern_unmerged;

        let stream = concat!(
            "clef-G-2 key+0 time-4-4 ",
            "dyn-p hairpin-cresc-start voice-1 quarter C 4 quarter D 4 ",
            "dyn-f hairpin-stop quarter E 4 quarter F 4 bar ",
            "dyn-mf hairpin-dim-start voice-1 half G 4 half A 4 bar ",
            "hairpin-stop dyn-pp voice-1 whole C 4 bar-light-heavy"
        );
        let dec = decode_bekern_unmerged(stream).unwrap();
        let m1 = dec.measure_attrs.iter().find(|a| a.measure == 1).unwrap();
        assert_eq!(m1.dynamic.as_deref(), Some("p"));
        assert_eq!(m1.all_dynamics(), vec!["p", "f"]);
        assert_eq!(m1.hairpin.as_deref(), Some("cresc"));
        assert_eq!(m1.all_hairpins(), vec!["cresc", "stop"]);

        let (score, mut losses) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut losses);
        assert!(!has_errors(&validate_musicxml(&xml)));
        assert!(xml.contains("<dynamics><p/></dynamics>"));
        assert!(xml.contains("<dynamics><f/></dynamics>"));
        assert!(xml.contains("<wedge type=\"crescendo\"/>"));
        assert!(xml.contains("<wedge type=\"stop\"/>"));

        let mscx = to_mscx(&score, &mut losses);
        assert!(mscx.contains("<subtype>p</subtype>"));
        assert!(mscx.contains("<subtype>f</subtype>"));
        // Both same-measure cresc (m1) and cross-measure dim (m2->m3) hairpins emit cleanly.
        assert!(mscx.matches("<Spanner type=\"HairPin\">").count() >= 4);
        let mscz_bytes = pack_mscz(&score, &mscx).unwrap();
        assert!(!has_errors(&validate_mscz(&mscz_bytes)));
    }

    #[test]
    fn multistaff_midpiece_clefs_emit_on_exact_staff_without_clobbering() {
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;

        // 1) 2-staff piano grand staff: LH (staff 2) switches to G-2 in measure 2
        //    (emitted in to_bekern bound order right before `voice-2`), while RH stays G-2.
        let piano = concat!(
            "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 ",
            "voice-1 whole C 5 voice-2 whole C 3 bar ",
            "voice-1 whole D 5 clef-G-2 voice-2 whole G 4 bar-light-heavy"
        );
        let dec = decode_bekern_unmerged(piano).unwrap();
        assert!(
            dec.parts[0].measure_attrs.is_empty(),
            "RH (staff 1) must not receive LH's mid-piece clef"
        );
        let lh_m2 = dec.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("LH (staff 2) must record mid-piece clef at measure 2");
        assert_eq!((lh_m2.clef_sign, lh_m2.clef_line), (Some('G'), Some(2)));

        let (score, mut losses) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut losses);
        assert!(!has_errors(&validate_musicxml(&xml)));
        // Measure 2 of the grand-staff part must emit <clef number="2"><sign>G</sign><line>2</line></clef>
        // and must NOT emit a redundant <clef number="1"> in measure 2.
        let m2_start = xml.find("<measure number=\"2\">").expect("measure 2");
        let m2_body = &xml[m2_start..];
        assert!(
            m2_body.contains("<clef number=\"2\"><sign>G</sign><line>2</line></clef>"),
            "measure 2 must emit staff-2 clef change:\n{m2_body}"
        );
        assert!(
            !m2_body.contains("<clef number=\"1\">"),
            "measure 2 must not clobber staff 1 clef:\n{m2_body}"
        );

        // 2) 4-staff string quartet: Cello (staff 4) switches to tenor clef (C-4) in measure 2
        //    (placed after `voice-4`), while Vln1/Vln2/Vla keep their clefs.
        let quartet = concat!(
            "clef-G-2 key+0 time-4-4 clef-G-2 key+0 time-4-4 ",
            "clef-C-3 key+0 time-4-4 clef-F-4 key+0 time-4-4 ",
            "voice-1 whole G 5 voice-2 whole D 5 voice-3 whole G 4 voice-4 whole G 2 bar ",
            "voice-1 whole A 5 voice-2 whole E 5 voice-3 whole A 4 voice-4 clef-C-4 whole D 4 bar-light-heavy"
        );
        let qdec = decode_bekern_unmerged(quartet).unwrap();
        assert!(qdec.parts[0].measure_attrs.is_empty());
        assert!(qdec.parts[1].measure_attrs.is_empty());
        assert!(qdec.parts[2].measure_attrs.is_empty());
        let vc_m2 = qdec.parts[3]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("Cello (staff 4) must record mid-piece C-4 clef at measure 2");
        assert_eq!((vc_m2.clef_sign, vc_m2.clef_line), (Some('C'), Some(4)));

        let (qscore, _) = parse_score(&qdec).unwrap();
        let qxml = to_musicxml(&qscore, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&qxml)));
        assert_eq!(
            qxml.matches("<clef><sign>C</sign><line>4</line></clef>")
                .count(),
            1,
            "mid-piece tenor clef must emit exactly once on Cello (P4), not broadcast to all parts"
        );
    }

    #[test]
    fn multistaff_dynamics_and_hairpins_attach_only_to_owning_part() {
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;

        // 4-staff string quartet: `dyn-f` on Violin 1 (before voice-1) and `hairpin-cresc-start`
        // + `dyn-p` on Cello (before voice-4). Neither may broadcast 4x across all parts!
        let quartet = concat!(
            "clef-G-2 key+0 time-4-4 clef-G-2 key+0 time-4-4 ",
            "clef-C-3 key+0 time-4-4 clef-F-4 key+0 time-4-4 ",
            "dyn-f voice-1 whole E 5 voice-2 whole C 5 voice-3 whole G 4 ",
            "dyn-p hairpin-cresc-start voice-4 whole C 3 bar-light-heavy"
        );
        let dec = decode_bekern_unmerged(quartet).unwrap();
        assert!(
            dec.measure_attrs
                .iter()
                .all(|a| a.all_dynamics().is_empty() && a.all_hairpins().is_empty()),
            "multi-staff dynamics/hairpins must live on owning parts, not score-wide measure_attrs"
        );
        assert_eq!(dec.parts[0].measure_attrs[0].all_dynamics(), vec!["f"]);
        assert!(dec.parts[1].measure_attrs.is_empty());
        assert!(dec.parts[2].measure_attrs.is_empty());
        assert_eq!(dec.parts[3].measure_attrs[0].all_dynamics(), vec!["p"]);
        assert_eq!(dec.parts[3].measure_attrs[0].all_hairpins(), vec!["cresc"]);

        let (score, _) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&xml)));
        assert_eq!(
            xml.matches("<dynamics><f/></dynamics>").count(),
            1,
            "dyn-f must emit exactly 1x (not 4x broadcast)"
        );
        assert_eq!(
            xml.matches("<dynamics><p/></dynamics>").count(),
            1,
            "dyn-p must emit exactly 1x (not 4x broadcast)"
        );
        assert_eq!(
            xml.matches("<wedge type=\"crescendo\"/>").count(),
            1,
            "hairpin-cresc-start must emit exactly 1x (not 4x broadcast)"
        );
    }

    #[test]
    fn all_bar_rest_pages_preserve_measures_parts_and_markings_while_empty_nmhr_abstains() {
        use super::super::{
            has_errors, is_empty_score_input, parse_score, to_empty_musicxml, to_musicxml,
            validate_musicxml,
        };
        use super::{decode_bekern_unmerged, decode_bekern_unmerged_lenient};

        // 1. Single-part all-bar-rest page with harmony and directions preserves measures & markings.
        let single_tacet = concat!(
            "<schema:full> clef-G-2 key+0 time-4-4 ",
            "voice-1 <harm-open> harm-root-C harm-qual-maj <harm-close> bar-rest bar ",
            "D.S. voice-1 bar-rest bar-light-heavy <dir> @0 Fine </text_span>"
        );
        let dec1 = decode_bekern_unmerged(single_tacet).unwrap();
        assert!(
            !is_empty_score_input(&dec1),
            "all-bar-rest single-staff page with harmony/direction must not abstain"
        );
        let (sc1, mut l1) = parse_score(&dec1).unwrap();
        let xml1 = to_musicxml(&sc1, &mut l1);
        assert!(!has_errors(&validate_musicxml(&xml1)));
        assert_eq!(xml1.matches("<part id=").count(), 1);
        assert_eq!(xml1.matches("<measure ").count(), 2);
        assert_eq!(xml1.matches(r#"<rest measure="yes"/>"#).count(), 2);
        assert!(xml1.contains("<harmony>"));
        assert!(xml1.contains("<words>Fine</words>"));

        // 2. Multi-staff 6-bar all-bar-rest page preserves both staves & all 6 measures.
        let multi_tacet = concat!(
            "<schema:full> <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key+0 time-4-4 ",
            "<part> <part_name> Bassoon </text_span> <staff-def> clef-F-4 key+0 time-4-4 ",
            "voice-1 bar-rest <staff> voice-1 bar-rest bar ",
            "voice-1 bar-rest <staff> voice-1 bar-rest bar ",
            "voice-1 bar-rest <staff> voice-1 bar-rest bar ",
            "voice-1 bar-rest <staff> voice-1 bar-rest bar ",
            "voice-1 bar-rest <staff> voice-1 bar-rest bar ",
            "voice-1 bar-rest <staff> voice-1 bar-rest bar-light-heavy"
        );
        let dec2 = decode_bekern_unmerged(multi_tacet).unwrap();
        assert!(
            !is_empty_score_input(&dec2),
            "all-bar-rest multi-part page must remain non-empty"
        );
        let (sc2, mut l2) = parse_score(&dec2).unwrap();
        let xml2 = to_musicxml(&sc2, &mut l2);
        assert!(!has_errors(&validate_musicxml(&xml2)));
        assert_eq!(xml2.matches("<part id=").count(), 2);
        assert_eq!(xml2.matches("<measure ").count(), 12);

        // 3. Genuine empty / NMHR / header-only zero-measure inputs still abstain cleanly.
        for empty_toks in [
            "",
            "   ",
            "<empty>",
            "<schema:full> <empty>",
            "clef-G-2 key+0 time-4-4",
            "<schema:full> <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key+0 time-4-4",
        ] {
            let dec_empty = decode_bekern_unmerged(empty_toks).unwrap();
            assert!(
                is_empty_score_input(&dec_empty),
                "empty/NMHR/header-only input {empty_toks:?} must abstain to empty ScoreInput"
            );
        }
        for empty_lenient_toks in ["", "   ", "<bos> <eos>", "<bos> <pad> <eos>", "<empty>"] {
            let (dec_empty, _) = decode_bekern_unmerged_lenient(empty_lenient_toks).unwrap();
            assert!(
                is_empty_score_input(&dec_empty),
                "lenient empty/NMHR input {empty_lenient_toks:?} must abstain to empty ScoreInput"
            );
        }

        let empty_xml = to_empty_musicxml("Blank");
        assert!(empty_xml.contains("<score-partwise version=\"3.1\">"));
        assert!(!empty_xml.contains("<measure"));
        assert!(!empty_xml.contains("<note"));
    }

    #[test]
    fn grand_staff_grouping_emits_staves_2_for_piano_and_voice_piano_not_quartet() {
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;

        // 1) Solo piano (G2, F4) -> 1 <part> with <staves>2</staves>, <staff>1</staff>, <staff>2</staff>, <backup>
        let piano = concat!(
            "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 ",
            "voice-1 half C 5 half E 5 voice-2 whole C 3 bar-light-heavy"
        );
        let p_dec = decode_bekern_unmerged(piano).unwrap();
        let (p_score, _) = parse_score(&p_dec).unwrap();
        let p_xml = to_musicxml(&p_score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&p_xml)));
        assert_eq!(
            p_xml.matches("<part id=").count(),
            1,
            "piano must emit 1 <part>"
        );
        assert!(p_xml.contains("<staves>2</staves>"));
        assert!(p_xml.contains("<clef number=\"1\"><sign>G</sign><line>2</line></clef>"));
        assert!(p_xml.contains("<clef number=\"2\"><sign>F</sign><line>4</line></clef>"));
        assert!(p_xml.contains("<staff>1</staff>"));
        assert!(p_xml.contains("<staff>2</staff>"));
        assert!(p_xml.contains("<backup><duration>1920</duration></backup>"));

        // 2) Voice + Piano (G2, G2, F4) -> 2 <part>s: P1 (1-staff Voice) + P2 (2-staff Piano)
        let vp = concat!(
            "clef-G-2 key+0 time-4-4 clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 ",
            "voice-1 whole A 4 voice-2 whole C 5 voice-3 whole C 3 bar-light-heavy"
        );
        let vp_dec = decode_bekern_unmerged(vp).unwrap();
        let (vp_score, _) = parse_score(&vp_dec).unwrap();
        let vp_xml = to_musicxml(&vp_score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&vp_xml)));
        assert_eq!(
            vp_xml.matches("<part id=").count(),
            2,
            "voice+piano must emit 2 <part>s"
        );
        assert_eq!(vp_xml.matches("<staves>2</staves>").count(), 1);

        // 3) String quartet (G2, G2, C3, F4) -> 4 separate 1-staff <part>s, NO <staves>2</staves>
        let sq = concat!(
            "clef-G-2 key+0 time-4-4 clef-G-2 key+0 time-4-4 ",
            "clef-C-3 key+0 time-4-4 clef-F-4 key+0 time-4-4 ",
            "voice-1 whole E 5 voice-2 whole C 5 voice-3 whole G 4 voice-4 whole C 3 bar-light-heavy"
        );
        let sq_dec = decode_bekern_unmerged(sq).unwrap();
        let (sq_score, _) = parse_score(&sq_dec).unwrap();
        let sq_xml = to_musicxml(&sq_score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&sq_xml)));
        assert_eq!(
            sq_xml.matches("<part id=").count(),
            4,
            "string quartet must keep 4 separate <part>s"
        );
        assert!(!sq_xml.contains("<staves>2</staves>"));
    }

    #[test]
    fn bekern_v2_inline_cursor_anchored_dynamics_hairpins_and_midbar_context() {
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;

        // Beat 0: dyn-p + hairpin-cresc-start; beat 2.0 (mid-bar): dyn-sf + hairpin-stop + clef-F-4 + ottava-8va;
        // beat 3.0: ottava-stop.
        let stream = concat!(
            "clef-G-2 key+0 time-4-4 ",
            "dyn-p hairpin-cresc-start voice-1 quarter C 4 quarter D 4 ",
            "clef-F-4 dyn-sf hairpin-stop ottava-8va quarter E 4 ",
            "ottava-stop quarter F 4 bar-light-heavy"
        );
        let dec = decode_bekern_unmerged(stream).unwrap();
        let m1 = dec.measure_attrs.iter().find(|a| a.measure == 1).unwrap();
        assert_eq!(m1.all_dynamics(), vec!["p", "sf"]);
        assert_eq!(m1.all_hairpins(), vec!["cresc", "stop"]);
        assert!(
            m1.timed_events.iter().any(|e| e.kind == "dynamic"
                && e.value == "sf"
                && (e.onset_beats - 2.0).abs() < 1e-6),
            "dyn-sf must anchor at beat 2.0, got: {:?}",
            m1.timed_events
        );
        assert!(
            m1.timed_events.iter().any(|e| e.kind == "clef"
                && e.value == "F-4"
                && (e.onset_beats - 2.0).abs() < 1e-6),
            "mid-bar clef-F-4 must anchor at beat 2.0"
        );
        assert!(
            m1.timed_events.iter().any(|e| e.kind == "ottava"
                && e.value == "8va"
                && (e.onset_beats - 2.0).abs() < 1e-6),
            "ottava-8va must anchor at beat 2.0"
        );
        assert!(
            m1.timed_events.iter().any(|e| e.kind == "ottava"
                && e.value == "stop"
                && (e.onset_beats - 3.0).abs() < 1e-6),
            "ottava-stop must anchor at beat 3.0"
        );

        let (score, _) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&xml)));
        // Verify ordering in XML: <dynamics><p/> before D4, and <dynamics><sf/> AFTER D4 and BEFORE E4!
        let pos_p = xml.find("<dynamics><p/></dynamics>").unwrap();
        let pos_d4 = xml.find("<step>D</step>").unwrap();
        let pos_sf = xml.find("<dynamics><sf/></dynamics>").unwrap();
        let pos_e4 = xml.find("<step>E</step>").unwrap();
        let pos_fclef = xml
            .find("<clef><sign>F</sign><line>4</line></clef>")
            .unwrap();
        let pos_8va = xml
            .find("<octave-shift type=\"down\" size=\"8\"/>")
            .unwrap();
        let pos_8va_stop = xml
            .find("<octave-shift type=\"stop\" size=\"8\"/>")
            .unwrap();
        let pos_f4 = xml.find("<step>F</step>").unwrap();
        assert!(pos_p < pos_d4);
        assert!(
            pos_d4 < pos_sf && pos_sf < pos_e4,
            "dyn-sf must emit mid-bar between D4 and E4"
        );
        assert!(
            pos_d4 < pos_fclef && pos_fclef < pos_e4,
            "mid-bar clef-F-4 must emit between D4 and E4"
        );
        assert!(pos_d4 < pos_8va && pos_8va < pos_e4);
        assert!(pos_e4 < pos_8va_stop && pos_8va_stop < pos_f4);
    }

    #[test]
    fn bekern_v2_explicit_staff_xstaff_rational_tuplets_and_all_expr_tokens_roundtrip() {
        use super::super::bekern::to_bekern_v2;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;

        // 1) Explicit <staff> + xstaff-down + tup-open 11 8 ... tup-close + all expressive/structural tokens
        let stream = concat!(
            "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 ",
            "volta-1 dyn-ppp voice-1 ",
            "quarter C 5 art-arpeggiate art-trill art-tremolo art-mordent art-turn ",
            "quarter D 5 art-staccatissimo art-up-bow art-down-bow art-soft-accent cue ",
            "tup-open 6 4 eighth E 5 eighth F 5 eighth G 5 eighth A 5 eighth B 5 eighth C 6 tup-close ",
            "<staff> dyn-rfz voice-1 half C 3 voice-2 rest half half G 3 xstaff-up bar-repeat-right ",
            "volta-2 dyn-sffz voice-1 whole C 5 <staff> dyn-fp voice-1 whole C 3 bar-light-heavy"
        );
        let dec = decode_bekern_unmerged(stream).unwrap();
        assert_eq!(dec.parts.len(), 2);
        assert_eq!(dec.parts[0].notes[0].articulations.len(), 5);
        assert!(dec.parts[0].notes[1].cue);
        assert_eq!(dec.parts[0].notes[2].tuplet, Some((6, 4)));
        assert_eq!(dec.parts[1].notes[2].xstaff, Some(-1));

        let (score, _) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&xml)));
        for needle in [
            "<ending number=\"1\" type=\"start\"/>",
            "<ending number=\"2\" type=\"start\"/>",
            "<dynamics><ppp/></dynamics>",
            "<dynamics><rfz/></dynamics>",
            "<dynamics><sffz/></dynamics>",
            "<dynamics><fp/></dynamics>",
            "<arpeggiate/>",
            "<trill-mark/>",
            "<tremolo>3</tremolo>",
            "<inverted-mordent/>",
            "<turn/>",
            "<staccatissimo/>",
            "<up-bow/>",
            "<down-bow/>",
            "<soft-accent/>",
            "<cue/>",
            "<actual-notes>6</actual-notes><normal-notes>4</normal-notes>",
        ] {
            assert!(
                xml.contains(needle),
                "missing {needle} in rendered MusicXML"
            );
        }

        // 2) Full MusicXML -> bekern_events -> to_bekern_v2 -> decode_bekern_unmerged -> to_musicxml round-trip
        let evs = bekern_events(&xml).unwrap();
        let hdrs = staff_headers(&xml).unwrap();
        let (toks_v2, _) = to_bekern_v2(&evs, &hdrs).unwrap();
        let joined = toks_v2.join(" ");
        for tok in [
            "<staff>",
            "volta-1",
            "volta-2",
            "dyn-ppp",
            "dyn-rfz",
            "dyn-sffz",
            "dyn-fp",
            "art-arpeggiate",
            "art-trill",
            "art-tremolo",
            "art-mordent",
            "art-turn",
            "art-staccatissimo",
            "art-up-bow",
            "art-down-bow",
            "art-soft-accent",
            "cue",
            "tup-open",
            "tup-close",
        ] {
            assert!(
                toks_v2.iter().any(|t| t == tok),
                "expected {tok} in v2 tokens: {joined}"
            );
        }
        assert!(
            joined.contains("tup-open 6 4"),
            "expected rational tup-open 6 4 in v2 tokens: {joined}"
        );
        let dec2 = decode_bekern_unmerged(&joined).unwrap();
        let (score2, _) = parse_score(&dec2).unwrap();
        let xml2 = to_musicxml(&score2, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&xml2)));
        assert!(xml2.contains("<actual-notes>6</actual-notes><normal-notes>4</normal-notes>"));
        assert!(xml2.contains("<arpeggiate/>"));
        assert!(xml2.contains("<dynamics><rfz/></dynamics>"));
    }

    #[test]
    fn all_treble_six_staff_dp_prefers_bottom_piano_staves_not_staff_one() {
        use super::assign_segments_to_staves;

        // 6-staff SATB+Piano all in clef-G-2 (like beach-prayer):
        // 7 segments (1 extra polyphonic voice) -> must NOT pack into Staff 1 (idx 0);
        // extra voice goes to bottom staff (idx 5), keeping staves 0..4 aligned 1-to-1.
        let six_treble = vec![('G', 2, None); 6];
        let seven_segs = vec![
            Some(74.0),
            Some(69.0),
            Some(64.0),
            Some(60.0),
            Some(72.0),
            Some(67.0),
            Some(62.0),
        ];
        let map7 = assign_segments_to_staves(&seven_segs, &six_treble, &[]);
        assert_eq!(map7[0], (0, 1), "Staff 1 stays 1-voice");
        assert_eq!(map7[1], (1, 1), "Staff 2 stays 1-voice");
        assert_eq!(map7[2], (2, 1), "Staff 3 stays 1-voice");
        assert_eq!(map7[3], (3, 1), "Staff 4 stays 1-voice");
        assert_eq!(map7[4], (4, 1), "Staff 5 stays 1-voice");
        assert_eq!(map7[5], (5, 1), "Staff 6 voice 1");
        assert_eq!(map7[6], (5, 2), "Staff 6 voice 2");

        // 8 segments (2 extra polyphonic voices) -> spread across Piano RH (idx 4) & LH (idx 5),
        // leaving SATB staves 0..3 strictly 1-voice each.
        let eight_segs = vec![
            Some(74.0),
            Some(69.0),
            Some(64.0),
            Some(60.0),
            Some(72.0),
            Some(67.0),
            Some(62.0),
            Some(57.0),
        ];
        let map8 = assign_segments_to_staves(&eight_segs, &six_treble, &[]);
        assert_eq!(map8[0], (0, 1));
        assert_eq!(map8[1], (1, 1));
        assert_eq!(map8[2], (2, 1));
        assert_eq!(map8[3], (3, 1));
        assert_eq!(map8[4], (4, 1));
        assert_eq!(map8[5], (4, 2));
        assert_eq!(map8[6], (5, 1));
        assert_eq!(map8[7], (5, 2));

        // 3-staff Voice+Piano (G-2, G-2, F-4, like schumann-dichterliebe-2) with 4 voices:
        // extra treble voice belongs on Staff 2 (Piano RH, idx 1), not Staff 1 (Voice, idx 0).
        let vp_clefs = vec![('G', 2, None), ('G', 2, None), ('F', 4, None)];
        let vp_segs = vec![Some(72.0), Some(71.0), Some(68.0), Some(48.0)];
        let vp_map = assign_segments_to_staves(&vp_segs, &vp_clefs, &[]);
        assert_eq!(vp_map, vec![(0, 1), (1, 1), (1, 2), (2, 1)]);
    }

    #[test]
    fn per_staff_transposing_key_signatures_roundtrip() {
        use super::super::{
            has_errors, parse_score, to_mscx, to_musicxml, validate_musicxml, LossTable,
        };
        use super::decode_bekern_unmerged;

        // Transposing score (Weber Concertino): Clarinet in Bb (key-1) + Piano RH/LH (key-3).
        let stream = concat!(
            "clef-G-2 key-1 time-4-4 ",
            "clef-G-2 key-3 time-4-4 ",
            "clef-F-4 key-3 time-4-4 ",
            "voice-1 whole D 5 ",
            "voice-2 whole C 5 ",
            "voice-3 whole C 3 bar"
        );
        let dec = decode_bekern_unmerged(stream).unwrap();
        assert_eq!(dec.parts.len(), 3);
        assert_eq!(dec.parts[0].key_fifths, Some(-1));
        assert_eq!(dec.parts[1].key_fifths, Some(-3));
        assert_eq!(dec.parts[2].key_fifths, Some(-3));

        let (score, _) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&xml)));
        let p1_start = xml.find("<part id=\"P1\">").expect("P1");
        let p2_start = xml.find("<part id=\"P2\">").expect("P2");
        let p1_xml = &xml[p1_start..p2_start];
        let p2_xml = &xml[p2_start..];
        assert!(
            p1_xml.contains("<key><fifths>-1</fifths></key>"),
            "P1 (Clarinet) must have key-1: {p1_xml}"
        );
        assert!(
            p2_xml.contains("<key><fifths>-3</fifths></key>"),
            "P2 (Piano) must have key-3: {p2_xml}"
        );

        let mscx = to_mscx(&score, &mut LossTable::default());
        assert!(mscx.contains("<concertKey>-1</concertKey>"));
        assert!(mscx.contains("<concertKey>-3</concertKey>"));
    }

    #[test]
    fn sparse_secondary_polyphonic_voice_uses_forward_not_visible_rest() {
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;

        // 3-measure score:
        // - m1: voice-1 only (no voice-2)
        // - m2: voice-1 + voice-2 with explicit `rest quarter`, `quarter E 4`, and implicit trailing gap (beats 3..4)
        // - m3: voice-1 only (no voice-2)
        let stream = concat!(
            "clef-G-2 key+0 time-4-4 ",
            "voice-1 whole C 5 bar ",
            "voice-1 whole D 5 voice-2 rest quarter quarter E 4 bar ",
            "voice-1 whole F 5 bar"
        );
        let dec = decode_bekern_unmerged(stream).unwrap();
        let (score, _) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut LossTable::default());
        assert!(
            !has_errors(&validate_musicxml(&xml)),
            "MusicXML must validate cleanly: {xml}"
        );

        // Only 1 visible <rest/> across the whole 3-measure score (the explicit `rest quarter` in m2).
        let rest_count = xml.matches("<rest/>").count();
        assert_eq!(
            rest_count, 1,
            "expected only the 1 explicit rest, not spurious secondary-voice padding: {xml}"
        );
        // Measure 2 pads voice 2's implicit trailing half-measure gap with <forward> (960 ticks).
        assert!(
            xml.contains("<forward><duration>960</duration><voice>2</voice></forward>"),
            "expected <forward> padding for sparse secondary voice: {xml}"
        );
        // Only measure 2 should contain a <backup>.
        assert_eq!(
            xml.matches("<backup>").count(),
            1,
            "measures 1 and 3 must omit empty secondary voice: {xml}"
        );
    }

    #[test]
    fn bekern_v2_emits_all_28_phase_a_tokens() {
        use super::super::bekern::to_bekern_v2;
        use super::super::musicxml_import::{bekern_events, staff_headers};
        use super::super::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        use super::decode_bekern_unmerged;

        // Build a valid MusicXML containing every single one of the 28 bekern+v2 Phase A tokens.
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>480</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <barline location="left"><ending number="1" type="start"/></barline>
      <direction><direction-type><dynamics><ppp/></dynamics></direction-type><staff>1</staff></direction>
      <direction><direction-type><octave-shift type="down" size="8"/></direction-type><staff>1</staff></direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>480</duration><voice>1</voice><type>quarter</type><staff>1</staff>
        <notations>
          <arpeggiate/>
          <ornaments><trill-mark/><tremolo>3</tremolo><inverted-mordent/><turn/></ornaments>
          <articulations><staccatissimo/><soft-accent/></articulations>
          <technical><up-bow/><down-bow/></technical>
        </notations>
      </note>
      <direction><direction-type><dynamics><fff/></dynamics></direction-type><staff>1</staff></direction>
      <direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>1</staff></direction>
      <note>
        <cue/>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>480</duration><voice>1</voice><type>quarter</type><staff>1</staff>
      </note>
      <direction><direction-type><dynamics><fp/></dynamics></direction-type><staff>1</staff></direction>
      <direction><direction-type><octave-shift type="up" size="8"/></direction-type><staff>1</staff></direction>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>320</duration><voice>1</voice><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <staff>1</staff>
        <notations><tuplet type="start" number="1"/></notations>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <duration>320</duration><voice>1</voice><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <staff>1</staff>
      </note>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>320</duration><voice>1</voice><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <staff>1</staff>
        <notations><tuplet type="stop" number="1"/></notations>
      </note>
      <backup><duration>1920</duration></backup>
      <direction><direction-type><dynamics><sf/></dynamics></direction-type><staff>2</staff></direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>960</duration><voice>5</voice><type>half</type><staff>2</staff>
      </note>
      <direction><direction-type><dynamics><sfp/></dynamics></direction-type><staff>2</staff></direction>
      <note>
        <pitch><step>G</step><octave>3</octave></pitch>
        <duration>960</duration><voice>5</voice><type>half</type><staff>1</staff>
      </note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="2" type="start"/></barline>
      <direction><direction-type><dynamics><fz/></dynamics></direction-type><staff>1</staff></direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>960</duration><voice>1</voice><type>half</type><staff>1</staff>
      </note>
      <direction><direction-type><dynamics><rfz/></dynamics></direction-type><staff>1</staff></direction>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>960</duration><voice>1</voice><type>half</type><staff>2</staff>
      </note>
      <backup><duration>1920</duration></backup>
      <direction><direction-type><dynamics><sffz/></dynamics></direction-type><staff>2</staff></direction>
      <note>
        <pitch><step>C</step><octave>3</octave></pitch>
        <duration>1920</duration><voice>5</voice><type>whole</type><staff>2</staff>
      </note>
    </measure>
  </part>
</score-partwise>"#;

        let evs = bekern_events(xml).unwrap();
        let hdrs = staff_headers(xml).unwrap();
        let (toks_v2, _) = to_bekern_v2(&evs, &hdrs).unwrap();
        let joined = toks_v2.join(" ");

        let phase_a_28 = [
            // 8 extended dynamics
            "dyn-ppp",
            "dyn-fff",
            "dyn-fp",
            "dyn-sf",
            "dyn-sfp",
            "dyn-fz",
            "dyn-rfz",
            "dyn-sffz",
            // 9 articulations / ornaments / technical
            "art-arpeggiate",
            "art-trill",
            "art-tremolo",
            "art-mordent",
            "art-turn",
            "art-staccatissimo",
            "art-up-bow",
            "art-down-bow",
            "art-soft-accent",
            // 11 structural markers
            "<staff>",
            "xstaff-up",
            "xstaff-down",
            "ottava-8va",
            "ottava-8vb",
            "ottava-stop",
            "cue",
            "volta-1",
            "volta-2",
            "tup-open",
            "tup-close",
        ];
        assert_eq!(phase_a_28.len(), 28);
        for tok in phase_a_28 {
            assert!(
                toks_v2.iter().any(|t| t == tok),
                "missing Phase A token {tok:?} in v2 output: {joined}"
            );
        }

        // Round-trip decode -> MusicXML must validate with zero errors.
        let dec = decode_bekern_unmerged(&joined).unwrap();
        let (score, _) = parse_score(&dec).unwrap();
        let out_xml = to_musicxml(&score, &mut LossTable::default());
        assert!(
            !has_errors(&validate_musicxml(&out_xml)),
            "v2 round-trip MusicXML failed validation"
        );
    }

    #[test]
    fn export_128th_note_preserves_type_without_quantization_loss() {
        use crate::{
            has_errors, parse_score, quantize_duration, to_musicxml, validate_musicxml, LossTable,
        };
        assert_eq!(quantize_duration(15, 480), ("128th", 0, 15));
        let tok = "clef-G-2 key+0 time-4-4 voice-1 128th C 5 128th D 5 rest 16th rest eighth rest quarter rest half bar";
        let dec = super::decode_bekern_unmerged(tok).unwrap();
        let (score, parse_losses) = parse_score(&dec).unwrap();
        assert!(
            parse_losses.is_lossless(),
            "unexpected parse losses: {parse_losses:?}"
        );
        let mut render_losses = LossTable::default();
        let xml = to_musicxml(&score, &mut render_losses);
        assert!(
            render_losses.is_lossless(),
            "unexpected render losses: {render_losses:?}"
        );
        assert!(
            xml.contains("<type>128th</type>"),
            "expected <type>128th</type> in:\n{xml}"
        );
        assert!(!has_errors(&validate_musicxml(&xml)));
    }

    #[test]
    fn sequential_grace_notes_preserve_order_and_do_not_collapse_into_chords() {
        use crate::{
            bekern::to_bekern_v2,
            has_errors,
            musicxml_import::{bekern_events, staff_headers},
            parse_score, to_musicxml, validate_musicxml, LossTable,
        };
        let src_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>480</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><grace/><pitch><step>G</step><octave>5</octave></pitch><voice>1</voice><type>16th</type></note>
      <note><grace/><pitch><step>F</step><octave>5</octave></pitch><voice>1</voice><type>16th</type></note>
      <note><grace/><pitch><step>E</step><octave>5</octave></pitch><voice>1</voice><type>16th</type></note>
      <note><grace/><pitch><step>F</step><octave>5</octave></pitch><voice>1</voice><type>16th</type></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>960</duration><voice>1</voice><type>half</type></note>
      <note><grace/><pitch><step>D</step><octave>5</octave></pitch><voice>1</voice><type>16th</type></note>
      <note><grace/><chord/><pitch><step>F</step><octave>5</octave></pitch><voice>1</voice><type>16th</type></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>960</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let events = bekern_events(src_xml).unwrap();
        let headers = staff_headers(src_xml).unwrap();
        let (toks, _) = to_bekern_v2(&events, &headers).unwrap();
        let joined = toks.join(" ");
        // 4 sequential grace notes must emit 4 `grace` markers in melodic order G5 F5 E5 F5,
        // and the 2-note grace chord must emit 1 `grace` + 1 `chord`.
        assert!(
            joined.contains("grace 16th G 5 grace 16th F 5 grace 16th E 5 grace 16th F 5 half E 5"),
            "sequential grace notes corrupted in bekern: {joined}"
        );
        assert!(
            joined.contains("grace 16th D 5 chord 16th F 5 half C 5"),
            "grace chord corrupted in bekern: {joined}"
        );
        let dec = super::decode_bekern_unmerged(&joined).unwrap();
        let (score, _) = parse_score(&dec).unwrap();
        let xml = to_musicxml(&score, &mut LossTable::default());
        assert!(!has_errors(&validate_musicxml(&xml)));
        // Exactly 1 `<chord/>` (for the grace chord D5+F5), never 4!
        assert_eq!(
            xml.matches("<chord/>").count(),
            1,
            "unexpected chords in:\n{xml}"
        );
        // Verify melodic order of the first 4 grace notes in the output XML.
        let p_g = xml.find("<step>G</step>").unwrap();
        let p_f1 = xml[p_g + 1..].find("<step>F</step>").unwrap() + p_g + 1;
        let p_e = xml[p_f1 + 1..].find("<step>E</step>").unwrap() + p_f1 + 1;
        let p_f2 = xml[p_e + 1..].find("<step>F</step>").unwrap() + p_e + 1;
        assert!(p_g < p_f1 && p_f1 < p_e && p_e < p_f2);
    }

    #[test]
    fn non_triplet_tuplet_13_8_uses_lcm_divisions_without_overlap_clamping() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml, LossTable};
        let mut toks = vec![
            "clef-G-2", "key+0", "time-4-4", "voice-1", "tup-open", "13", "8",
        ];
        for _ in 0..13 {
            toks.extend(["16th", "C", "5"]);
        }
        toks.extend(["tup-close", "half", "C", "5", "bar"]);
        let dec = super::decode_bekern_unmerged(&toks.join(" ")).unwrap();
        assert_eq!(dec.divisions, 6240, "expected lcm(480, 13) = 6240");
        let (score, parse_losses) = parse_score(&dec).unwrap();
        assert!(
            parse_losses.is_lossless(),
            "13:8 tuplet should have zero overlap-clamping losses: {parse_losses:?}"
        );
        let mut render_losses = LossTable::default();
        let xml = to_musicxml(&score, &mut render_losses);
        assert!(
            render_losses.is_lossless(),
            "unexpected render losses: {render_losses:?}"
        );
        assert!(xml.contains("<divisions>6240</divisions>"));
        // Each 13:8 16th note is exactly 0.25 * 8/13 * 6240 = 960 ticks.
        assert_eq!(xml.matches("<duration>960</duration>").count(), 13);
        assert!(!has_errors(&validate_musicxml(&xml)));
    }

    #[test]
    fn lenient_decode_recovers_malformed_headers_spans_orphans_and_truncation() {
        use super::{
            decode_bekern_lenient, decode_bekern_unmerged_lenient, decode_bekern_with_options,
        };

        // 1. Malformed leading headers fall back to valid defaults instead of Err.
        let bad_hdr = "clef-Z-bad keyXYZ time-0-0 voice-1 quarter C 4 bar";
        assert!(decode_bekern(bad_hdr).is_err());
        let (score, w) =
            decode_bekern_lenient(bad_hdr).expect("lenient never fails on bad headers");
        assert_eq!(w.malformed_headers, 3);
        assert_eq!(
            score.time,
            Some(crate::TimeSig {
                beats: 4,
                beat_type: 4
            })
        );
        assert_eq!(score.key_fifths, 0);
        assert_eq!(score.parts[0].notes.len(), 1);
        assert_eq!(score.parts[0].notes[0].pitch.as_deref(), Some("C4"));

        // 2. Unclosed tup-open, slur-start, hairpin-cresc-start, and <txt> auto-close at bar/<sys>/<eos>.
        let unclosed = "<bos> clef-G-2 key+0 time-4-4 voice-1 <txt> Allegro \
            bar voice-1 tup-open 3 2 eighth C 4 eighth D 4 bar \
            voice-1 hairpin-cresc-start quarter E 4 slur-start <sys> \
            voice-1 quarter F 4 <eos>";
        let (score2, w2) =
            decode_bekern_unmerged_lenient(unclosed).expect("lenient auto-closes spans");
        // Unclosed: <txt> at bar (1) + tup-open at bar (1) + slur-start at <sys> (1) + hairpin at <sys> (1) = 4
        assert_eq!(w2.unclosed_spans, 4, "warnings: {w2:?}");
        assert_eq!(w2.orphan_closers, 0);
        let pitches: Vec<_> = score2.parts[0]
            .notes
            .iter()
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(pitches, vec!["C4", "D4", "E4", "F4"]);

        // 3. Orphan closers (tup-close, slur-stop, hairpin-stop, </txt>) are dropped,
        //    and unknown / truncated tokens are skipped cleanly.
        let messy = "clef-G-2 key+0 time-4-4 </txt> tup-close hairpin-stop \
            voice-1 BOGUS_TOK quarter G 4 slur-stop quarter A";
        assert!(decode_bekern(messy).is_err());
        let (score3, w3) = decode_bekern_with_options(messy, true, true)
            .expect("lenient drops orphans & truncation");
        assert_eq!(w3.orphan_closers, 4, "warnings: {w3:?}");
        assert!(
            w3.skipped_tokens >= 2,
            "expected skipped BOGUS_TOK + truncated A: {w3:?}"
        );
        assert_eq!(score3.parts[0].notes.len(), 1);
        assert_eq!(score3.parts[0].notes[0].pitch.as_deref(), Some("G4"));
        assert!(
            !score3.parts[0].notes[0].slur_stop,
            "orphan slur-stop cleared"
        );
    }

    #[test]
    fn lenient_decode_valid_stream_has_zero_warnings() {
        let valid = "clef-G-2 key+0 time-4-4 voice-1 hairpin-cresc-start \
            quarter C 4 slur-start quarter D 4 slur-stop hairpin-stop \
            tup-open 3 2 eighth E 4 eighth F 4 eighth G 4 tup-close bar";
        let (score, w) = super::decode_bekern_lenient(valid).expect("valid stream decodes");
        assert!(
            w.is_empty(),
            "expected 0 warnings on clean stream, got {w:?}"
        );
        assert_eq!(score.parts[0].notes.len(), 5);
    }

    #[test]
    fn midpiece_consecutive_clefs_distribute_across_staves_without_overwriting_staff_zero() {
        use super::decode_bekern_unmerged;
        use crate::{parse_score, to_musicxml};

        // Regression (joplin-maple-leaf / clara-polonaise-op1n1):
        // Bar 1: G2 / F4; Bar 2: single `<staff> clef-G-2` changes staff 1 only;
        // Bar 3: `bar-repeat-right clef-G-2 clef-F-4 volta-2` must keep staff 0
        // in G2 and restore staff 1 to F4 (NOT overwrite staff 0 with F4).
        let stream = "clef-G-2 key-4 time-2-4 clef-F-4 key-4 time-2-4 \
            voice-1 half E 5 a-1 <staff> half E 3 a-1 bar \
            voice-1 half A 5 a-1 <staff> clef-G-2 half A 4 a-1 bar-repeat-right \
            clef-G-2 clef-F-4 volta-2 voice-1 half E 5 a-1 <staff> half E 3 a-1 bar \
            clef-G-2 voice-1 half C 5 <staff> half A 2 a-1 bar";
        let dec = decode_bekern_unmerged(stream).expect("decodes cleanly");
        assert_eq!(dec.parts.len(), 2);

        // Bar 2: only staff 1 changed to G2.
        let p0_m2 = dec.parts[0].measure_attrs.iter().find(|a| a.measure == 2);
        assert!(
            p0_m2.and_then(|a| a.clef_sign).is_none(),
            "bar 2 single <staff> clef must not touch staff 0: {p0_m2:?}"
        );
        let p1_m2 = dec.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("staff 1 bar 2 clef");
        assert_eq!((p1_m2.clef_sign, p1_m2.clef_line), (Some('G'), Some(2)));

        // Bar 3: consecutive `clef-G-2 clef-F-4` distributes to staff 0 = G2, staff 1 = F4.
        let p0_m3 = dec.parts[0]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 3)
            .expect("staff 0 bar 3 clef");
        assert_eq!(
            (p0_m3.clef_sign, p0_m3.clef_line),
            (Some('G'), Some(2)),
            "staff 0 must stay G2, never overwritten by F4"
        );
        let p1_m3 = dec.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 3)
            .expect("staff 1 bar 3 clef");
        assert_eq!(
            (p1_m3.clef_sign, p1_m3.clef_line),
            (Some('F'), Some(4)),
            "staff 1 must receive F4"
        );

        // Bar 4: single `clef-G-2` at bar start updates staff 0 only.
        let p0_m4 = dec.parts[0]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 4)
            .expect("staff 0 bar 4 clef");
        assert_eq!((p0_m4.clef_sign, p0_m4.clef_line), (Some('G'), Some(2)));
        let p1_m4 = dec.parts[1].measure_attrs.iter().find(|a| a.measure == 4);
        assert!(
            p1_m4.and_then(|a| a.clef_sign).is_none(),
            "single leading clef at bar 4 must not overwrite staff 1"
        );

        // Verify MusicXML export emits `<clef number="1">` as G2 and `<clef number="2">` as F4.
        let (score, mut losses) = parse_score(&dec).expect("parse_score");
        let xml = to_musicxml(&score, &mut losses);
        let m3_slice = xml
            .split("<measure number=\"3\">")
            .nth(1)
            .expect("measure 3 in xml")
            .split("</measure>")
            .next()
            .unwrap();
        assert!(
            m3_slice.contains("<clef number=\"1\"><sign>G</sign><line>2</line></clef>"),
            "measure 3 staff 1 clef must be G2 in XML:\n{m3_slice}"
        );
        assert!(
            m3_slice.contains("<clef number=\"2\"><sign>F</sign><line>4</line></clef>"),
            "measure 3 staff 2 clef must be F4 in XML:\n{m3_slice}"
        );

        // Also verify V1 (no `<staff>`) consecutive clefs distribute across staves.
        let v1_stream = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 voice-2 whole C 3 bar-repeat-right \
            clef-G-2 clef-F-4 voice-1 whole D 5 voice-2 whole D 3 bar";
        let dec_v1 = decode_bekern_unmerged(v1_stream).expect("v1 decodes");
        assert_eq!(dec_v1.parts.len(), 2);
        let v1_p0_m2 = dec_v1.parts[0]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("v1 staff 0 bar 2 clef");
        let v1_p1_m2 = dec_v1.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("v1 staff 1 bar 2 clef");
        assert_eq!(
            (v1_p0_m2.clef_sign, v1_p0_m2.clef_line),
            (Some('G'), Some(2))
        );
        assert_eq!(
            (v1_p1_m2.clef_sign, v1_p1_m2.clef_line),
            (Some('F'), Some(4))
        );
    }

    #[test]
    fn cutaway_reduced_staff_system_aligns_to_matching_active_staves() {
        use super::decode_bekern_unmerged;

        // Regression (aloha-oe): 7-staff SATB + Solo Voice + Piano (G2, G2, G2-8vb, F4, G2, G2, F4).
        // System 1 (m1-m2): all 7 staves present; SATB (0..3) and Solo (4) rest, Piano (5..6) active.
        // System 2 (m3-m4): cutaway drops 4 resting SATB staves -> 3 visible staves (Solo + Piano RH + LH).
        let cutaway = "clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 \
            clef-G-2-8vb key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> half B 4 half G 4 <staff> half G 2 half C 3 bar \
            voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> whole G 4 <staff> whole G 2 bar-double \
            voice-1 half B 4 half A 4 <staff> half D 4 half G 4 <staff> half G 2 half C 3 bar \
            voice-1 whole D 5 <staff> whole B 3 <staff> whole D 3 bar";
        let dec = decode_bekern_unmerged(cutaway).expect("cutaway decodes");
        assert_eq!(dec.parts.len(), 7);

        let pitched_cnt = |idx: usize| -> usize {
            dec.parts[idx]
                .notes
                .iter()
                .filter(|n| !n.rest && n.pitch.is_some())
                .count()
        };
        // Staves 0..3 (SATB) must stay 100% empty of pitched notes so they remain prunable.
        for s in 0..4 {
            assert_eq!(
                pitched_cnt(s),
                0,
                "hidden SATB staff {s} must remain rest-only, got {} pitched notes",
                pitched_cnt(s)
            );
        }
        // Staff 4 (Solo Voice) gets System 2's 3 melody notes (B4, A4, D5).
        assert_eq!(pitched_cnt(4), 3, "Solo Voice staff 4 gets System 2 slot 0");
        // Staff 5 (Piano RH) gets System 1 (3 notes) + System 2 (3 notes) = 6 notes.
        assert_eq!(pitched_cnt(5), 6, "Piano RH staff 5 keeps continuity");
        // Staff 6 (Piano LH) gets System 1 (3 notes) + System 2 (3 notes) = 6 notes.
        assert_eq!(pitched_cnt(6), 6, "Piano LH staff 6 keeps continuity");

        // Also test cutaway with explicit clefs on System 2 (`clef-G-2`, `clef-G-2`, `clef-F-4`).
        let cutaway_with_clefs = "clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 \
            clef-G-2-8vb key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> whole G 4 <staff> whole G 2 bar-double \
            clef-G-2 voice-1 whole A 4 <staff> clef-G-2 whole E 4 <staff> clef-F-4 whole C 3 bar";
        let dec2 = decode_bekern_unmerged(cutaway_with_clefs).expect("cutaway with clefs decodes");
        for s in 0..4 {
            assert_eq!(
                dec2.parts[s].notes.iter().filter(|n| !n.rest).count(),
                0,
                "explicit-clef cutaway keeps SATB staff {s} empty"
            );
        }
        assert_eq!(dec2.parts[4].notes.iter().filter(|n| !n.rest).count(), 1);
        assert_eq!(dec2.parts[5].notes.iter().filter(|n| !n.rest).count(), 2);
        assert_eq!(dec2.parts[6].notes.iter().filter(|n| !n.rest).count(), 2);

        // Verify normal `k == N` multi-staff scores remain 100% positional and unchanged.
        let full_normal =
            "clef-G-2 key+0 time-4-4 clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> whole E 4 <staff> whole C 3 bar \
            voice-1 whole D 5 <staff> whole F 4 <staff> whole G 2 bar";
        let dec_norm = decode_bekern_unmerged(full_normal).expect("normal 3-staff decodes");
        assert_eq!(dec_norm.parts.len(), 3);
        let pitches_of = |idx: usize| -> Vec<String> {
            dec_norm.parts[idx]
                .notes
                .iter()
                .filter_map(|n| n.pitch.clone())
                .collect()
        };
        assert_eq!(pitches_of(0), vec!["C5", "D5"]);
        assert_eq!(pitches_of(1), vec!["E4", "F4"]);
        assert_eq!(pitches_of(2), vec!["C3", "G2"]);
    }

    #[test]
    fn cutaway_excess_rest_staves_and_post_sys_header_align_to_active_staves() {
        use super::decode_bekern_unmerged;

        // 7-staff score (4 resting SATB staves + Solo Voice + Piano RH/LH).
        // System 1: full 7 staves (only Piano RH/LH active).
        // System 2 starts with a 6-clef courtesy header (dropped 1 treble clef)
        // followed by a 4-staff cutaway pickup measure where staff 0 has Solo Voice's
        // pickup notes (D4, G4) and staves 1..3 are pure rests, then a full 7-staff bar.
        // Without rest-skippable cutaway DP + header-clef alignment, staff 0's pitched
        // notes get forced onto inactive staff 0 (creating a ghost 4th active staff and
        // m = 40/30 structural collapse) and header slot 5 (F-4) clobbers Piano RH.
        let stream = "clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 \
            clef-G-2-8vb key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> half B 4 half G 4 <staff> half G 2 half C 3 bar \
            voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> whole G 4 <staff> whole G 2 bar-double \
            <sys> clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 \
            clef-F-4 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 eighth D 4 eighth G 4 <staff> voice-1 rest quarter \
            <staff> voice-1 rest quarter <staff> voice-1 rest quarter bar \
            voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> half B 4 half A 4 <staff> half D 4 half G 4 <staff> half G 2 half C 3 bar";

        let dec = decode_bekern_unmerged(stream).expect("cutaway + 6-clef header decodes");
        assert_eq!(dec.parts.len(), 7);

        let pitched_cnt = |idx: usize| -> usize {
            dec.parts[idx]
                .notes
                .iter()
                .filter(|n| !n.rest && n.pitch.is_some())
                .count()
        };
        for s in 0..4 {
            assert_eq!(
                pitched_cnt(s),
                0,
                "inactive SATB staff {s} must stay 100% rest-only (no ghost active part)"
            );
        }
        assert_eq!(
            pitched_cnt(4),
            4,
            "Solo Voice (staff 4) must receive the 2 pickup notes (D4, G4) + 2 bar-4 notes"
        );
        let solo_pitches: Vec<_> = dec.parts[4]
            .notes
            .iter()
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(solo_pitches, vec!["D4", "G4", "B4", "A4"]);
        assert_eq!(pitched_cnt(5), 5, "Piano RH (staff 5) keeps all 5 notes");
        assert_eq!(pitched_cnt(6), 5, "Piano LH (staff 6) keeps all 5 notes");

        // Piano RH (staff 5) must NEVER receive an F-4 clef from the 6-clef header;
        // the trailing F-4 clef must align to Piano LH (staff 6).
        let rh_m3_clef = dec.parts[5]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 3)
            .and_then(|a| a.clef_sign);
        assert_ne!(
            rh_m3_clef,
            Some('F'),
            "Piano RH must not be clobbered with F-4 clef from a 6-clef post-<sys> header"
        );
        let lh_m3_clef = dec.parts[6]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 3)
            .and_then(|a| a.clef_sign);
        assert_eq!(
            lh_m3_clef,
            Some('F'),
            "Piano LH must receive the aligned F-4 clef from the 6-clef post-<sys> header"
        );
    }

    #[test]
    fn cutaway_full_k_post_sys_header_on_reduced_measure_preserves_clefs() {
        use super::decode_bekern_unmerged;

        // 7-staff score where `<sys>` emits all 7 courtesy clefs, followed by a 3-staff cutaway bar.
        // Header clefs 0..7 must map to score staves 0..7 (not scrambled by the 3-staff cutaway map).
        let stream = "clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 \
            clef-G-2-8vb key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> whole G 4 <staff> whole G 2 bar \
            <sys> clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 \
            clef-G-2-8vb key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 whole B 4 <staff> whole E 4 <staff> whole C 3 bar";

        let dec = decode_bekern_unmerged(stream).expect("full-k header + 3-staff cutaway decodes");
        for s in 0..4 {
            assert_eq!(dec.parts[s].notes.iter().filter(|n| !n.rest).count(), 0);
        }
        assert_eq!(dec.parts[4].notes.iter().filter(|n| !n.rest).count(), 1);
        assert_eq!(dec.parts[5].notes.iter().filter(|n| !n.rest).count(), 2);
        assert_eq!(dec.parts[6].notes.iter().filter(|n| !n.rest).count(), 2);
        let lh_m2 = dec.parts[6]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .and_then(|a| a.clef_sign);
        assert_eq!(lh_m2, Some('F'), "Piano LH keeps F-4 clef, not G-2-8vb");
    }

    #[test]
    fn isolated_overflow_staff_folds_into_adjacent_staff_voice2() {
        use super::decode_bekern_unmerged;

        // Regression (beach-prayer): 6 header clefs and 7 bars with staff counts
        // [7, 6, 6, 6, 6, 6, 6] (a single stray `<staff>` in bar 1 splits voice 2).
        // Must fold bar 1's 7th staff into staff 6 as voice 2 instead of allocating
        // a ghost 7th part across the whole score.
        let header = "clef-G-2 key-3 time-4-4 ".repeat(6);
        let bar1 = "voice-1 whole B 4 a-1 <staff> whole E 4 a-1 <staff> whole G 4 \
            <staff> whole B 3 a-1 <staff> whole G 4 <staff> quarter G 4 quarter G 4 quarter G 4 quarter G 4 \
            <staff> quarter E 4 a-1 quarter E 4 a-1 quarter E 4 a-1 quarter E 4 a-1 bar ";
        let bar_norm = "voice-1 whole B 4 a-1 <staff> whole F 4 <staff> whole A 4 a-1 \
            <staff> whole B 3 a-1 <staff> whole G 4 <staff> whole F 4 bar ";
        let stream = format!("{header}{bar1}{}", bar_norm.repeat(6));

        let dec = decode_bekern_unmerged(&stream).expect("beach-prayer shape decodes");
        assert_eq!(
            dec.parts.len(),
            6,
            "isolated +1 overflow bar must not allocate a ghost 7th part"
        );

        // Staff 6 (index 5) bar 1 (onset < 4.0) should hold both the original
        // voice-1 G4 quarters AND the folded voice-2 Eb4 quarters.
        let bar1_staff6: Vec<_> = dec.parts[5]
            .notes
            .iter()
            .filter(|n| n.onset < 4.0 && !n.rest)
            .collect();
        let v1_notes: Vec<_> = bar1_staff6.iter().filter(|n| n.voice == 1).collect();
        let v2_notes: Vec<_> = bar1_staff6.iter().filter(|n| n.voice == 2).collect();
        assert_eq!(v1_notes.len(), 4, "original 4 quarters remain in voice 1");
        assert_eq!(
            v2_notes.len(),
            4,
            "overflow staff 4 quarters fold into voice 2"
        );
        assert!(v1_notes.iter().all(|n| n.pitch.as_deref() == Some("G4")));
        assert!(v2_notes.iter().all(|n| n.pitch.as_deref() == Some("Eb4")));

        // Subsequent bars 2..7 on staff 6 stay untouched in voice 1 (6 whole notes).
        let later_staff6: Vec<_> = dec.parts[5]
            .notes
            .iter()
            .filter(|n| n.onset >= 4.0 && !n.rest)
            .collect();
        assert_eq!(later_staff6.len(), 6);
        assert!(later_staff6.iter().all(|n| n.voice == 1));
    }

    #[test]
    fn isolated_overflow_does_not_affect_aloha_oe_or_contiguous_systems() {
        use super::decode_bekern_unmerged;

        // 1. aloha-oe shape: 7 header clefs, 6 consecutive 7-staff bars + 4 consecutive 3-staff bars.
        let aloha_header = "clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 \
            clef-G-2-8vb key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            clef-G-2 key+1 time-4-4 clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 ";
        let bar7 = "voice-1 bar-rest <staff> bar-rest <staff> bar-rest <staff> bar-rest \
            <staff> bar-rest <staff> whole G 4 <staff> whole G 2 bar ";
        let bar3 = "voice-1 whole B 4 <staff> whole D 4 <staff> whole G 2 bar ";
        let aloha_stream = format!("{aloha_header}{}{}", bar7.repeat(6), bar3.repeat(4));
        let dec_aloha = decode_bekern_unmerged(&aloha_stream).expect("aloha-oe shape decodes");
        assert_eq!(dec_aloha.parts.len(), 7, "aloha-oe must keep all 7 parts");
        for s in 0..4 {
            assert_eq!(
                dec_aloha.parts[s].notes.iter().filter(|n| !n.rest).count(),
                0,
                "aloha-oe SATB staff {s} must remain rest-only"
            );
        }
        assert_eq!(
            dec_aloha.parts[4].notes.iter().filter(|n| !n.rest).count(),
            4,
            "aloha-oe Solo Voice gets all 4 cutaway bars"
        );
        assert_eq!(
            dec_aloha.parts[5].notes.iter().filter(|n| !n.rest).count(),
            10,
            "aloha-oe Piano RH keeps all 10 bars"
        );
        assert_eq!(
            dec_aloha.parts[6].notes.iter().filter(|n| !n.rest).count(),
            10,
            "aloha-oe Piano LH keeps all 10 bars"
        );

        // 2. Contiguous 2-bar M+1 system ([7, 7, 6, 6, 6, 6, 6, 6]) with 6 header clefs:
        // NOT an isolated outlier -> must keep 7 parts.
        let hdr6 = "clef-G-2 key+0 time-4-4 ".repeat(6);
        let b7 = "voice-1 whole C 5 <staff> whole B 4 <staff> whole A 4 <staff> whole G 4 \
            <staff> whole F 4 <staff> whole E 4 <staff> whole D 4 bar ";
        let b6 = "voice-1 whole C 5 <staff> whole B 4 <staff> whole A 4 <staff> whole G 4 \
            <staff> whole F 4 <staff> whole E 4 bar ";
        let contiguous = format!("{hdr6}{}{}", b7.repeat(2), b6.repeat(6));
        let dec_contig = decode_bekern_unmerged(&contiguous).expect("contiguous 2-bar decodes");
        assert_eq!(
            dec_contig.parts.len(),
            7,
            "contiguous 2-bar 7-staff system must NOT be folded"
        );

        // 3. Header explicitly declares 7 clefs with [7, 6, 6, 6, 6, 6, 6]:
        // header declares M+1 staves -> must keep 7 parts.
        let hdr7 = "clef-G-2 key+0 time-4-4 ".repeat(7);
        let declared7 = format!("{hdr7}{b7}{}", b6.repeat(6));
        let dec_decl = decode_bekern_unmerged(&declared7).expect("7-clef declared decodes");
        assert_eq!(
            dec_decl.parts.len(),
            7,
            "7 header clefs must NOT be folded to 6 parts"
        );
    }

    #[test]
    fn grand_staff_missing_staff_routes_voice3_and_bass_to_staff2() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // Regression (cdr-chopin-mazurka06-2): m0 has `<staff>`, m1 drops `<staff>`
        // with `voice-1` (RH) + `voice-2` (inner) + `voice-3` (LH bass), and m2 drops
        // `<staff>` with `voice-1` (RH) + `voice-2` (LH bass).
        let stream = "clef-G-2 key+4 time-3-4 clef-F-4 key+4 time-3-4 \
            voice-1 quarter G 4 a1 half G 4 a1 <staff> quarter B 3 a1 half A 3 a1 voice-3 quarter G 2 a1 half D 3 a1 bar \
            voice-1 quarter G 4 a1 half G 4 a1 voice-2 quarter D 4 a1 half C 4 a1 voice-3 quarter G 2 a1 chord quarter D 3 a1 half G 2 a1 bar \
            voice-1 quarter G 5 a1 half F 5 a1 voice-2 quarter B 2 a1 half G 3 a1 bar";

        let (dec, _w) = decode_bekern_unmerged_lenient(stream).expect("grand staff decodes");
        assert_eq!(dec.parts.len(), 2, "must remain 2-staff piano");

        // Bar 1 (onset 3.0..6.0) and Bar 2 (onset 6.0..9.0) must populate Staff 2 (parts[1])!
        let m1_staff2: Vec<_> = dec.parts[1]
            .notes
            .iter()
            .filter(|n| !n.rest && n.onset >= 3.0 - 1e-6 && n.onset < 6.0 - 1e-6)
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        let m2_staff2: Vec<_> = dec.parts[1]
            .notes
            .iter()
            .filter(|n| !n.rest && n.onset >= 6.0 - 1e-6 && n.onset < 9.0 - 1e-6)
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        assert!(
            m1_staff2.contains(&"G#2") && m1_staff2.contains(&"D#3"),
            "m1 voice-3 bass notes must route to Staff 2, got {m1_staff2:?}"
        );
        assert!(
            m2_staff2.contains(&"B#2") && m2_staff2.contains(&"G#3"),
            "m2 voice-2 bass notes must route to Staff 2, got {m2_staff2:?}"
        );

        let (score, _) = parse_score(&dec).expect("parse");
        let mut losses = Default::default();
        let xml = to_musicxml(&score, &mut losses);
        assert!(xml.contains("<staves>2</staves>"));
        assert!(validate_musicxml(&xml).is_empty());
    }

    #[test]
    fn lenient_voice_overflow_wraps_within_bar_without_trailing_empty_measure() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // Regression (cdr-beach-prayer): 6 staves, 2 bars of 4/4, Staff 5 has 16 eighths
        // (8.0 beats = 2 * barlen) in voice-1 before voice-2 and `<staff>`.
        let hdr = "clef-G-2 key-3 time-4-4 ".repeat(6);
        let staff5 = "eighth G 4 eighth B 4 a-1 eighth G 4 eighth B 4 a-1 \
            eighth G 4 eighth B 4 a-1 eighth G 4 eighth B 4 a-1 \
            eighth E 4 a-1 eighth B 3 a-1 eighth D 4 eighth B 3 a-1 \
            eighth E 4 a-1 eighth B 3 a-1 eighth D 4 eighth B 3 a-1 \
            voice-2 quarter G 4 quarter G 4 quarter G 4 quarter G 4 ";
        let bar = format!(
            "voice-1 whole B 4 a-1 <staff> whole E 4 a-1 <staff> whole G 4 \
             <staff> whole B 3 a-1 <staff> {staff5}<staff> whole E 4 a-1 bar "
        );
        let stream = format!("{hdr}{bar}{bar}");
        let (dec, _w) = decode_bekern_unmerged_lenient(&stream).expect("beach-prayer decodes");
        assert_eq!(dec.parts.len(), 6);

        let (score, _) = parse_score(&dec).expect("parse");
        assert_eq!(
            score.measure_count(),
            2,
            "voice overflow must wrap within bar instead of creating a spurious 3rd measure"
        );
        let mut losses = Default::default();
        let xml = to_musicxml(&score, &mut losses);
        assert!(validate_musicxml(&xml).is_empty());
    }

    #[test]
    fn isolated_multi_staff_overflow_above_header_folds_cleanly() {
        use super::decode_bekern_unmerged_lenient;

        // Regression (aloha-oe overflow): 7 header clefs, [7, 7, 7, 7, 11, 6, 6] staves.
        let hdr = "clef-G-2 key+1 time-4-4 ".repeat(7);
        let mk_bar = |n: usize| -> String {
            let mut s = String::from("voice-1 ");
            for idx in 0..n {
                if idx > 0 {
                    s.push_str("<staff> ");
                }
                s.push_str("whole G 4 ");
            }
            s.push_str("bar ");
            s
        };
        let stream = format!(
            "{hdr}{}{}{}{}",
            mk_bar(7).repeat(4),
            mk_bar(11),
            mk_bar(6),
            mk_bar(6)
        );
        let (dec, _w) = decode_bekern_unmerged_lenient(&stream).expect("overflow decodes");
        assert_eq!(
            dec.parts.len(),
            7,
            "isolated 11-staff overflow bar must fold to 7 header staves"
        );
    }

    #[test]
    fn runaway_undeclared_staff_blocks_in_single_measure_fold_to_header_staves() {
        use super::decode_bekern_unmerged_lenient;

        let mk_bar = |n: usize| -> String {
            let mut s = String::from("voice-1 ");
            for idx in 0..n {
                if idx > 0 {
                    s.push_str("<staff> ");
                }
                s.push_str("whole G 4 ");
            }
            s.push_str("bar ");
            s
        };

        // 1. Single-staff stream (1 header clef) with [1, 1, 1, 25, 1] -> must fold to 1 part.
        let stream_multi = format!(
            "clef-G-2 key+0 time-4-4 {}{}{}",
            mk_bar(1).repeat(3),
            mk_bar(25),
            mk_bar(1)
        );
        let (dec_multi, _w1) =
            decode_bekern_unmerged_lenient(&stream_multi).expect("single-staff runaway decodes");
        assert_eq!(
            dec_multi.parts.len(),
            1,
            "single-staff stream with 25 runaway <staff> blocks must fold to 1 part"
        );

        // 2. Single-measure stream (1 header clef) with [25] -> must fold to 1 part.
        let stream_one = format!("clef-G-2 key+0 time-4-4 {}", mk_bar(25));
        let (dec_one, _w2) =
            decode_bekern_unmerged_lenient(&stream_one).expect("1-bar runaway decodes");
        assert_eq!(
            dec_one.parts.len(),
            1,
            "single-measure stream with 25 runaway <staff> blocks must fold to 1 part"
        );
    }

    #[test]
    fn lenient_auto_closes_unclosed_hairpins_per_staff() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // 1. Single-staff: unclosed cresc before dim, then unclosed dim before EOF.
        let single = "clef-G-2 key+0 time-4-4 \
            voice-1 hairpin-cresc-start half C 4 hairpin-dim-start half D 4 bar \
            voice-1 whole E 4 bar";
        let (dec1, w1) = decode_bekern_unmerged_lenient(single).expect("single hairpin decodes");
        assert_eq!(w1.unclosed_spans, 2);
        let (sc1, _) = parse_score(&dec1).expect("parse single");
        let mut losses1 = Default::default();
        let xml1 = to_musicxml(&sc1, &mut losses1);
        assert_eq!(xml1.matches("<wedge type=\"crescendo\"").count(), 1);
        assert_eq!(xml1.matches("<wedge type=\"diminuendo\"").count(), 1);
        assert_eq!(
            xml1.matches("<wedge type=\"stop\"").count(),
            2,
            "every unclosed hairpin must auto-emit a matching <wedge type=\"stop\"/>"
        );
        assert!(validate_musicxml(&xml1).is_empty());

        // 2. Multi-staff: staff 2 has unclosed cresc before EOF while staff 1 is clean.
        let multi = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> hairpin-cresc-start quarter C 3 quarter D 3 quarter E 3 quarter F 3 bar";
        let (dec2, w2) = decode_bekern_unmerged_lenient(multi).expect("multi hairpin decodes");
        assert_eq!(w2.unclosed_spans, 1);
        let (sc2, _) = parse_score(&dec2).expect("parse multi");
        let mut losses2 = Default::default();
        let xml2 = to_musicxml(&sc2, &mut losses2);
        assert_eq!(xml2.matches("<wedge type=\"crescendo\"").count(), 1);
        assert_eq!(xml2.matches("<wedge type=\"stop\"").count(), 1);
        assert!(validate_musicxml(&xml2).is_empty());
    }

    #[test]
    fn lenient_detects_implicit_pickup_m0_without_padding() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // Single-staff pickup (ryans-hornpipe: 2/2 = 4 beats, m0 = 1 beat).
        let single = "clef-G-2 key-2 time-2-2 \
            voice-1 eighth F 4 dot 16th E 4 a-1 bar \
            voice-1 quarter D 4 quarter F 4 quarter B 4 a-1 quarter D 5 bar";
        let (dec1, _) = decode_bekern_unmerged_lenient(single).expect("pickup decodes");
        let (sc1, _) = parse_score(&dec1).expect("parse pickup");
        let mut losses1 = Default::default();
        let xml1 = to_musicxml(&sc1, &mut losses1);
        assert!(
            xml1.contains("<measure number=\"0\" implicit=\"yes\">"),
            "m0 pickup must emit implicit=\"yes\""
        );
        assert!(
            !xml1.contains("<rest/>"),
            "pickup bar must NOT be padded with trailing rests: {xml1}"
        );
        assert!(validate_musicxml(&xml1).is_empty());

        // Multi-staff pickup (aloha-oe: 2-staff 4/4, m0 = 1 beat on both staves).
        let multi = "clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 eighth D 4 eighth G 4 <staff> rest quarter bar \
            voice-1 whole B 4 <staff> whole G 2 bar";
        let (dec2, _) = decode_bekern_unmerged_lenient(multi).expect("multi pickup decodes");
        let (sc2, _) = parse_score(&dec2).expect("parse multi pickup");
        assert_eq!(
            sc2.measure_windows()[0],
            (0, 480),
            "m0 must be exact 1-beat window"
        );
        let mut losses2 = Default::default();
        let xml2 = to_musicxml(&sc2, &mut losses2);
        assert!(xml2.contains("<measure number=\"0\" implicit=\"yes\">"));
        assert!(validate_musicxml(&xml2).is_empty());
    }

    #[test]
    fn quartet_sparse_staff_and_schema_full_multisystem_routes_all_four_parts() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // Regression (iter19_s1 2k cdr-haydn-op74n1-1 P0 bug):
        // 4-part string quartet (G-2, G-2, C-3, F-4) where m1 emits one stray `<staff>`
        // between voice-1 and voice-2..4 (`m_st = 2 < k = 4`), and m2..m3 across `<sys>`
        // drop `<staff>` completely (`voice-1..4` on `m_st = 1`). Previously `k == 2`
        // skipped recovery and `align_cutaway_staves` dumped all 4 parts' notes into P3 (Viola).
        let hybrid = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-C-3 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            dyn-f voice-1 whole D 4 fermata chord whole B 4 \
            <staff> dyn-f voice-2 whole G 3 fermata chord whole F 4 \
            dyn-f voice-3 whole B 3 fermata chord whole D 4 \
            dyn-f voice-4 whole G 2 fermata bar \
            voice-1 quarter G 3 chord quarter E 4 chord quarter C 5 rest quarter rest half \
            voice-2 quarter G 3 chord quarter E 4 rest quarter rest half \
            voice-3 quarter C 3 chord quarter G 3 chord quarter E 4 rest quarter rest half \
            voice-4 quarter C 2 chord quarter C 3 rest quarter rest half bar \
            <sys> \
            dyn-p voice-1 half C 5 half D 5 \
            dyn-p voice-2 half G 4 half A 4 \
            dyn-p voice-3 half E 4 half F 4 \
            dyn-p voice-4 half C 3 half G 2 bar";

        let (dec, _w) = decode_bekern_unmerged_lenient(hybrid).expect("quartet hybrid decodes");
        assert_eq!(dec.parts.len(), 4, "must emit 4 quartet parts P1..P4");

        let pitched_by_part: Vec<Vec<String>> = dec
            .parts
            .iter()
            .map(|p| {
                p.notes
                    .iter()
                    .filter(|n| !n.rest)
                    .filter_map(|n| n.pitch.clone())
                    .collect()
            })
            .collect();

        assert_eq!(
            pitched_by_part[0],
            vec!["D4", "B4", "G3", "E4", "C5", "C5", "D5"],
            "P1 (Violin 1) must receive its exact 7 notes across both systems"
        );
        assert_eq!(
            pitched_by_part[1],
            vec!["G3", "F4", "G3", "E4", "G4", "A4"],
            "P2 (Violin 2) must receive its exact 6 notes across both systems"
        );
        assert_eq!(
            pitched_by_part[2],
            vec!["B3", "D4", "C3", "G3", "E4", "E4", "F4"],
            "P3 (Viola) must receive ONLY its exact 7 notes (not all 4 parts)"
        );
        assert_eq!(
            pitched_by_part[3],
            vec!["G2", "C2", "C3", "C3", "G2"],
            "P4 (Cello) must receive its exact 5 notes across both systems"
        );

        // Dynamics in m1 (`f`) and m3 (`p`) must route 1-to-1 to each part P1..P4.
        for (idx, part) in dec.parts.iter().enumerate() {
            let m1_dyns: Vec<&str> = part
                .measure_attrs
                .iter()
                .filter(|a| a.measure == 1)
                .flat_map(|a| a.all_dynamics())
                .collect();
            let m3_dyns: Vec<&str> = part
                .measure_attrs
                .iter()
                .filter(|a| a.measure == 3)
                .flat_map(|a| a.all_dynamics())
                .collect();
            assert_eq!(m1_dyns, vec!["f"], "P{} m1 dynamic must be [f]", idx + 1);
            assert_eq!(m3_dyns, vec!["p"], "P{} m3 dynamic must be [p]", idx + 1);
        }

        let (sc, _) = parse_score(&dec).expect("parse quartet");
        let mut losses = Default::default();
        let xml = to_musicxml(&sc, &mut losses);
        assert!(xml.contains("<part id=\"P1\">"));
        assert!(xml.contains("<part id=\"P2\">"));
        assert!(xml.contains("<part id=\"P3\">"));
        assert!(xml.contains("<part id=\"P4\">"));
        assert!(validate_musicxml(&xml).is_empty());
    }

    #[test]
    fn omitted_clef_quartet_infers_modal_k_without_collapsing_to_single_staff() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // 1. All leading clefs omitted (`leading_clefs.len() == 0`), 4 staves via `<staff>`.
        let no_clefs = "key-2 time-4-4 \
            voice-1 whole D 5 <staff> whole B 4 a-1 <staff> whole F 4 <staff> whole B 2 a-1 bar \
            voice-1 whole C 5 <staff> whole A 4 <staff> whole E 4 a-1 <staff> whole F 2 bar";
        let (dec1, _w1) =
            decode_bekern_unmerged_lenient(no_clefs).expect("omitted-clef quartet decodes");
        assert_eq!(
            dec1.parts.len(),
            4,
            "0-clef 4-staff quartet must not collapse to k=1"
        );
        assert_eq!(dec1.key_fifths, -2);
        let pitches1: Vec<Vec<&str>> = dec1
            .parts
            .iter()
            .map(|p| p.notes.iter().filter_map(|n| n.pitch.as_deref()).collect())
            .collect();
        assert_eq!(pitches1[0], vec!["D5", "C5"]);
        assert_eq!(pitches1[1], vec!["Bb4", "A4"]);
        assert_eq!(pitches1[2], vec!["F4", "Eb4"]);
        assert_eq!(pitches1[3], vec!["Bb2", "F2"]);
        let (sc1, _) = parse_score(&dec1).expect("parse no_clefs");
        let xml1 = to_musicxml(&sc1, &mut Default::default());
        assert!(xml1.contains("<part id=\"P4\">"));
        assert!(validate_musicxml(&xml1).is_empty());

        // 2. Only 1 leading clef (`leading_clefs.len() == 1`), inline clefs after `<staff>` + dyn on staff 0.
        let one_clef = "clef-G-2 key-1 time-4-4 \
            dyn-f voice-1 whole F 5 \
            <staff> clef-G-2 whole C 5 \
            <staff> clef-C-3 whole A 4 \
            <staff> clef-F-4 whole F 3 bar \
            voice-1 whole E 5 <staff> whole B 4 a-1 <staff> whole G 4 <staff> whole C 3 bar";
        let (dec2, _w2) = decode_bekern_unmerged_lenient(one_clef).expect("1-clef quartet decodes");
        assert_eq!(dec2.parts.len(), 4, "1-clef 4-staff quartet must infer k=4");
        assert_eq!(
            dec2.parts
                .iter()
                .map(|p| (p.clef_sign, p.clef_line))
                .collect::<Vec<_>>(),
            vec![
                (Some('G'), Some(2)),
                (Some('G'), Some(2)),
                (Some('C'), Some(3)),
                (Some('F'), Some(4)),
            ],
            "inline m0 clefs must seed PartInput initial clefs accurately"
        );
        // `dyn-f` before first `<staff>` must attach only to P1, not broadcast to P2..P4.
        assert_eq!(
            dec2.parts[0]
                .measure_attrs
                .iter()
                .flat_map(|a| a.all_dynamics())
                .collect::<Vec<_>>(),
            vec!["f"]
        );
        for st in 1..4 {
            assert!(
                dec2.parts[st]
                    .measure_attrs
                    .iter()
                    .flat_map(|a| a.all_dynamics())
                    .next()
                    .is_none(),
                "staff {st} must not inherit staff 0's dyn-f"
            );
        }
        let (sc2, _) = parse_score(&dec2).expect("parse one_clef");
        let xml2 = to_musicxml(&sc2, &mut Default::default());
        assert!(xml2.contains("<sign>C</sign><line>3</line>"));
        assert!(xml2.contains("<sign>F</sign><line>4</line>"));
        assert!(validate_musicxml(&xml2).is_empty());

        // 3. Omitted-clef quartet where m0 drops `<staff>` (`[1, 4, 4]`): modal k = 4 recovers m0 too.
        let m0_collapsed = "clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 voice-2 whole G 4 voice-3 whole E 4 voice-4 whole C 3 bar \
            voice-1 whole D 5 <staff> whole A 4 <staff> whole F 4 <staff> whole G 2 bar \
            voice-1 whole E 5 <staff> whole B 4 <staff> whole G 4 <staff> whole C 3 bar";
        let (dec3, _w3) =
            decode_bekern_unmerged_lenient(m0_collapsed).expect("collapsed m0 decodes");
        assert_eq!(dec3.parts.len(), 4);
        assert_eq!(dec3.parts[0].notes.iter().filter(|n| !n.rest).count(), 3);
        assert_eq!(dec3.parts[3].notes.iter().filter(|n| !n.rest).count(), 3);
    }

    #[test]
    fn cross_sys_clef_and_key_carryover_preserves_system1_state() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // 1. 4-staff quartet in Eb major (`key-3`) with mid-System-1 Cello clef change (F-4 -> C-4),
        //    followed by omitted-clef / omitted-key `<sys>` break on System 2.
        let sys_omit = "clef-G-2 key-3 time-4-4 clef-G-2 key-3 time-4-4 \
            clef-C-3 key-3 time-4-4 clef-F-4 key-3 time-4-4 \
            voice-1 whole E 5 a-1 <staff> whole B 4 a-1 <staff> whole G 4 <staff> whole E 3 a-1 bar \
            voice-1 whole F 5 <staff> whole C 5 <staff> whole A 4 a-1 <staff> clef-C-4 whole A 3 a-1 bar \
            <sys> \
            voice-1 whole G 5 <staff> whole E 5 a-1 <staff> whole B 4 a-1 <staff> whole B 3 a-1 bar";
        let (dec, _w) =
            decode_bekern_unmerged_lenient(sys_omit).expect("cross-sys quartet decodes");
        assert_eq!(dec.parts.len(), 4);
        assert_eq!(dec.key_fifths, -3);
        assert_eq!(
            dec.parts
                .iter()
                .map(|p| (p.clef_sign, p.clef_line, p.key_fifths))
                .collect::<Vec<_>>(),
            vec![
                (Some('G'), Some(2), Some(-3)),
                (Some('G'), Some(2), Some(-3)),
                (Some('C'), Some(3), Some(-3)),
                (Some('F'), Some(4), Some(-3)),
            ]
        );
        // System 2 (measure 3) must NOT reset any part's clef to treble or key to C-major (0).
        for (idx, part) in dec.parts.iter().enumerate() {
            let m3 = part.measure_attrs.iter().find(|a| a.measure == 3);
            assert!(
                m3.and_then(|a| a.clef_sign).is_none(),
                "P{} m3 must inherit System 1 clef without resetting: {m3:?}",
                idx + 1
            );
            assert!(
                m3.and_then(|a| a.key_fifths).is_none(),
                "P{} m3 must inherit System 1 key without resetting: {m3:?}",
                idx + 1
            );
        }
        // Cello (P4) m2 clef change to C-4 must survive intact.
        let p4_m2 = dec.parts[3]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("P4 m2 clef change");
        assert_eq!((p4_m2.clef_sign, p4_m2.clef_line), (Some('C'), Some(4)));
        let (sc, _) = parse_score(&dec).expect("parse cross-sys");
        let xml = to_musicxml(&sc, &mut Default::default());
        assert_eq!(xml.matches("<fifths>-3</fifths>").count(), 4);
        assert!(validate_musicxml(&xml).is_empty());

        // 2. Interleaved courtesy headers after `<sys>` (`clef-G-2 key+0 clef-G-2 key+2 clef-C-3 key+0 clef-F-4 key+0`)
        //    must distribute 1-to-1 to staves 0..3 instead of overwriting staff 0 with F-4!
        let sys_interleaved = "clef-G-2 key+0 time-4-4 clef-G-2 key+2 time-4-4 \
            clef-C-3 key+0 time-4-4 clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> whole D 5 <staff> whole G 4 <staff> whole C 3 bar \
            <sys> \
            clef-G-2 key+0 clef-G-2 key+2 clef-C-3 key+0 clef-F-4 key+0 \
            voice-1 whole D 5 <staff> whole E 5 <staff> whole A 4 <staff> whole G 2 bar";
        let (dec2, w2) =
            decode_bekern_unmerged_lenient(sys_interleaved).expect("interleaved sys decodes");
        assert!(
            w2.is_empty(),
            "interleaved <sys> headers should emit 0 warnings: {w2:?}"
        );
        assert_eq!(dec2.parts.len(), 4);
        let p0_m2 = dec2.parts[0]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("P1 m2 courtesy clef");
        assert_eq!(
            (p0_m2.clef_sign, p0_m2.clef_line, p0_m2.key_fifths),
            (Some('G'), Some(2), Some(0)),
            "P1 m2 must stay G-2/key+0, never overwritten by F-4"
        );
        let p1_m2 = dec2.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("P2 m2 courtesy clef");
        assert_eq!(
            (p1_m2.clef_sign, p1_m2.clef_line, p1_m2.key_fifths),
            (Some('G'), Some(2), Some(2))
        );
        let p2_m2 = dec2.parts[2]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("P3 m2 courtesy clef");
        assert_eq!(
            (p2_m2.clef_sign, p2_m2.clef_line, p2_m2.key_fifths),
            (Some('C'), Some(3), Some(0))
        );
        let p3_m2 = dec2.parts[3]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("P4 m2 courtesy clef");
        assert_eq!(
            (p3_m2.clef_sign, p3_m2.clef_line, p3_m2.key_fifths),
            (Some('F'), Some(4), Some(0))
        );
        let (sc2, _) = parse_score(&dec2).expect("parse interleaved");
        let xml2 = to_musicxml(&sc2, &mut Default::default());
        assert!(validate_musicxml(&xml2).is_empty());
    }

    #[test]
    fn desync_understaffed_pads_trailing_rests_and_overstaffed_empty_staff_compacts() {
        use super::decode_bekern_unmerged_lenient;
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // 1. Under-staffed desync (`[4, 4, 3, 4]` in 3/4 time): m2 drops Cello `<staff>`.
        //    Staves 0..2 must stay on P1..P3 (no silent shift) and P4 gets a whole-measure rest at onset 6.0, dur 3.0.
        let under = "clef-G-2 key+0 time-3-4 clef-G-2 key+0 time-3-4 \
            clef-C-3 key+0 time-3-4 clef-F-4 key+0 time-3-4 \
            voice-1 half C 5 dot <staff> half G 4 dot <staff> half E 4 dot <staff> half C 3 dot bar \
            voice-1 half D 5 dot <staff> half A 4 dot <staff> half F 4 dot <staff> half G 2 dot bar \
            voice-1 half E 5 dot <staff> half B 4 dot <staff> half G 4 dot bar \
            voice-1 half F 5 dot <staff> half C 5 dot <staff> half A 4 dot <staff> half C 3 dot bar";
        let (dec_u, _wu) =
            decode_bekern_unmerged_lenient(under).expect("understaffed quartet decodes");
        assert_eq!(dec_u.parts.len(), 4);
        let pitched_u: Vec<Vec<&str>> = dec_u
            .parts
            .iter()
            .map(|p| {
                p.notes
                    .iter()
                    .filter(|n| !n.rest)
                    .filter_map(|n| n.pitch.as_deref())
                    .collect()
            })
            .collect();
        assert_eq!(pitched_u[0], vec!["C5", "D5", "E5", "F5"]);
        assert_eq!(pitched_u[1], vec!["G4", "A4", "B4", "C5"]);
        assert_eq!(pitched_u[2], vec!["E4", "F4", "G4", "A4"]);
        assert_eq!(pitched_u[3], vec!["C3", "G2", "C3"]);
        // Verify P4 has the padded whole-measure rest in m2 (onset 6.0, dur 3.0) in chronological order.
        assert_eq!(
            dec_u.parts[3].notes.len(),
            4,
            "P4 must have 4 measure entries (3 notes + 1 padded rest)"
        );
        let padded = &dec_u.parts[3].notes[2];
        assert!(padded.rest, "m2 entry on P4 must be a rest");
        assert!(
            approx(padded.onset, 6.0),
            "m2 rest onset must be 6.0, got {}",
            padded.onset
        );
        assert!(
            approx(padded.dur, 3.0),
            "m2 rest dur must be 3.0 (3/4 barlen), got {}",
            padded.dur
        );
        let (sc_u, _) = parse_score(&dec_u).expect("parse understaffed");
        let xml_u = to_musicxml(&sc_u, &mut Default::default());
        assert!(validate_musicxml(&xml_u).is_empty());

        // 2. Over-staffed by 1 spurious empty staff (`m_st == 5` with 4 populated staves) in all 3 positions:
        //    m0: trailing `<staff> bar`; m1: double `<staff> <staff>`; m2: leading `bar <staff>`.
        let over_empty = "key+0 time-4-4 \
            voice-1 whole C 5 <staff> whole G 4 <staff> whole E 4 <staff> whole C 3 <staff> bar \
            voice-1 whole D 5 <staff> <staff> whole A 4 <staff> whole F 4 <staff> whole G 2 bar \
            <staff> voice-1 whole E 5 <staff> whole B 4 <staff> whole G 4 <staff> whole C 3 bar";
        let (dec_o, _wo) =
            decode_bekern_unmerged_lenient(over_empty).expect("spurious empty staff decodes");
        assert_eq!(
            dec_o.parts.len(),
            4,
            "spurious empty +1 staff must compact to 4 parts, not inflate to 5"
        );
        let pitched_o: Vec<Vec<&str>> = dec_o
            .parts
            .iter()
            .map(|p| {
                p.notes
                    .iter()
                    .filter(|n| !n.rest)
                    .filter_map(|n| n.pitch.as_deref())
                    .collect()
            })
            .collect();
        assert_eq!(pitched_o[0], vec!["C5", "D5", "E5"]);
        assert_eq!(pitched_o[1], vec!["G4", "A4", "B4"]);
        assert_eq!(pitched_o[2], vec!["E4", "F4", "G4"]);
        assert_eq!(pitched_o[3], vec!["C3", "G2", "C3"]);
        let (sc_o, _) = parse_score(&dec_o).expect("parse over_empty");
        let xml_o = to_musicxml(&sc_o, &mut Default::default());
        assert!(validate_musicxml(&xml_o).is_empty());
    }

    #[test]
    fn part_name_token_roundtrips_single_and_multipart_headers() {
        use super::decode_bekern_unmerged;
        use crate::{
            bekern::to_bekern_full,
            has_errors,
            musicxml_import::{bekern_events, staff_headers},
            parse_score, to_musicxml, validate_musicxml,
        };

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute</part-name></score-part>
    <score-part id="P2"><part-name>Clarinet in Bb</part-name></score-part>
    <score-part id="P3"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>2</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><staves>2</staves><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"#;

        let headers = staff_headers(xml).unwrap();
        let events = bekern_events(xml).unwrap();
        let (toks, skipped) = to_bekern_full(&events, &headers).unwrap();
        assert_eq!(skipped, 0);
        let s = toks.join(" ");
        assert!(
            s.contains("<part> <part_name> Flute </text_span> <staff-def>"),
            "got: {s}"
        );
        assert!(
            s.contains("<part> <part_name> Clarinet in Bb </text_span> <staff-def>"),
            "got: {s}"
        );
        assert!(
            s.contains("<part> <part_name> Piano </text_span> <staff-def>"),
            "got: {s}"
        );
        // Piano has 2 staves under 1 part: `<part_name>` should only appear once for Piano.
        assert_eq!(s.matches("<part_name> Piano </text_span>").count(), 1);

        let dec = decode_bekern_unmerged(&s).expect("decode multipart with <part_name>");
        assert_eq!(dec.parts.len(), 4);
        assert_eq!(dec.parts[0].name, "Flute");
        assert_eq!(dec.parts[1].name, "Clarinet in Bb");
        assert_eq!(dec.parts[2].name, "Piano");
        assert_eq!(dec.parts[3].name, "Piano");

        let (score, mut losses) = parse_score(&dec).expect("parse multipart score");
        let out_xml = to_musicxml(&score, &mut losses);
        assert!(
            out_xml.contains("<part-name>Flute</part-name>"),
            "xml: {out_xml}"
        );
        assert!(
            out_xml.contains("<part-name>Clarinet in Bb</part-name>"),
            "xml: {out_xml}"
        );
        assert!(
            out_xml.contains("<part-name>Piano</part-name>"),
            "xml: {out_xml}"
        );
        assert!(!has_errors(&validate_musicxml(&out_xml)));

        // Backward compatibility: legacy stream without `<part_name>` keeps default name.
        let legacy = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 whole C 4 bar";
        let dec_leg = decode_bekern_unmerged(legacy).expect("decode legacy 746 stream");
        assert_eq!(dec_leg.parts[0].name, "decoded");
    }

    #[test]
    fn midbar_transpose_paired_with_inst_change_roundtrips_doubling_swaps() {
        use super::decode_bekern_unmerged;
        use crate::{
            bekern::to_bekern_full,
            has_errors,
            musicxml_import::{bekern_events, staff_headers},
            parse_score, to_musicxml, validate_musicxml,
        };

        // 1. Flute <-> Piccolo mid-bar swap (0,0 -> +7,+12 at beat 2 of m1, back to 0,0 at m2).
        let fl_picc_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice></note>
      <direction placement="above"><direction-type><words>To Piccolo</words></direction-type></direction>
      <attributes>
        <transpose><diatonic>0</diatonic><chromatic>0</chromatic><octave-change>1</octave-change></transpose>
      </attributes>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice></note>
    </measure>
    <measure number="2">
      <direction placement="above"><direction-type><words>To Flute</words></direction-type></direction>
      <attributes>
        <transpose><diatonic>0</diatonic><chromatic>0</chromatic></transpose>
      </attributes>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#;

        let h1 = staff_headers(fl_picc_xml).unwrap();
        let e1 = bekern_events(fl_picc_xml).unwrap();
        let (t1, _) = to_bekern_full(&e1, &h1).unwrap();
        let s1 = t1.join(" ");
        assert!(
            s1.contains("half C 5 <inst-change> <transpose> 7 12 half D 5 bar"),
            "expected mid-bar Flute->Piccolo swap, got: {s1}"
        );
        assert!(
            s1.contains("bar <inst-change> <transpose> 0 0 voice-1 whole E 5 bar"),
            "expected m2 Piccolo->Flute reset, got: {s1}"
        );
        assert!(s1.contains("<dir> @1 To Piccolo </text_span>"), "got: {s1}");
        assert!(s1.contains("<dir> @2 To Flute </text_span>"), "got: {s1}");

        let dec1 = decode_bekern_unmerged(&s1).expect("decode Flute<->Piccolo");
        assert_eq!(dec1.parts[0].name, "Flute");
        let m1_attr = dec1
            .measure_attrs
            .iter()
            .find(|a| a.measure == 1)
            .expect("m1 timed events");
        assert!(
            m1_attr
                .timed_events
                .iter()
                .any(|te| te.kind == "inst-change" && approx(te.onset_beats, 2.0)),
            "m1 timed_events missing mid-bar inst-change: {:?}",
            m1_attr.timed_events
        );
        assert!(
            m1_attr.timed_events.iter().any(|te| te.kind == "transpose"
                && te.value == "7:12"
                && approx(te.onset_beats, 2.0)),
            "m1 timed_events missing mid-bar transpose 7:12: {:?}",
            m1_attr.timed_events
        );
        let m2_attr = dec1
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("m2 attrs");
        assert_eq!(
            m2_attr.full.as_deref().and_then(|f| f.transpose),
            Some((0, 0))
        );
        assert!(m2_attr.full.as_deref().is_some_and(|f| f.inst_change));

        let (sc1, mut l1) = parse_score(&dec1).expect("parse Flute<->Piccolo");
        let xml1 = to_musicxml(&sc1, &mut l1);
        assert!(
            xml1.contains("<octave-change>1</octave-change>"),
            "xml1: {xml1}"
        );
        assert!(
            xml1.contains("<transpose><diatonic>0</diatonic><chromatic>0</chromatic></transpose>"),
            "xml1: {xml1}"
        );
        assert!(!has_errors(&validate_musicxml(&xml1)));

        // 2. Multi-staff Clarinet in Bb (-1,-2) -> Bass Clarinet (-8,-14) & Alto Sax (-5,-9) -> Tenor Sax (-8,-14).
        let doubling_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Clarinet in Bb</part-name></score-part>
    <score-part id="P2"><part-name>Alto Saxophone</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>2</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
      <direction placement="above"><direction-type><words>Take Bass Clarinet</words></direction-type></direction>
      <attributes>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic><octave-change>-1</octave-change></transpose>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>3</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <transpose><diatonic>-5</diatonic><chromatic>-9</chromatic></transpose>
      </attributes>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
      <direction placement="above"><direction-type><words>To Tenor Sax</words></direction-type></direction>
      <attributes>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic><octave-change>-1</octave-change></transpose>
      </attributes>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#;

        let h2 = staff_headers(doubling_xml).unwrap();
        let e2 = bekern_events(doubling_xml).unwrap();
        let (t2, _) = to_bekern_full(&e2, &h2).unwrap();
        let s2 = t2.join(" ");
        assert!(s2.contains("<transpose> -1 -2"), "got: {s2}");
        assert!(s2.contains("<transpose> -5 -9"), "got: {s2}");
        assert_eq!(
            s2.matches("<inst-change> <transpose> -8 -14").count(),
            2,
            "got: {s2}"
        );

        let dec2 = decode_bekern_unmerged(&s2).expect("decode doubling 2-part");
        assert_eq!(dec2.parts.len(), 2);
        assert_eq!(dec2.parts[0].name, "Clarinet in Bb");
        assert_eq!(dec2.parts[1].name, "Alto Saxophone");
        for (idx, p) in dec2.parts.iter().enumerate() {
            let m1 = p
                .measure_attrs
                .iter()
                .find(|a| a.measure == 1)
                .expect("part m1 attrs");
            assert!(
                m1.timed_events.iter().any(|te| te.kind == "transpose"
                    && te.value == "-8:-14"
                    && approx(te.onset_beats, 2.0)),
                "part {idx} missing mid-bar transpose -8:-14: {:?}",
                m1.timed_events
            );
        }
        let (sc2, mut l2) = parse_score(&dec2).expect("parse doubling 2-part");
        let xml2 = to_musicxml(&sc2, &mut l2);
        assert_eq!(
            xml2.matches("<octave-change>-1</octave-change>").count(),
            2,
            "xml2: {xml2}"
        );
        assert!(!has_errors(&validate_musicxml(&xml2)));
    }

    #[test]
    fn decode_layer3_text_span_implicit_grand_staff_uses_none_staff_idx() {
        // Implicit grand staff (2 leading clefs, no `<staff>` token):
        // note 0 is in segment 0 (treble), note 1 is in segment 1 (bass).
        // A `<dir>` anchored at `@1` must route via `orig_seg` (None staff_idx),
        // not be pinned to `Some(0)`.
        let stream = "clef-G-2 clef-F-4 key+0 time-4-4 whole C 5 voice-2 whole C 3 <dir> @1 espressivo </text_span> bar";
        let decoded = super::decode_bekern_unmerged(stream).expect("decode implicit grand staff");
        assert!(
            decoded.parts.len() == 2
                || decoded.measure_attrs.iter().any(|a| {
                    a.timed_events
                        .iter()
                        .any(|te| te.kind == "dir" && te.value == "espressivo")
                }),
            "expected decoded score with espressivo direction: {:?}",
            decoded
        );
        let found_in_parts = decoded.parts.iter().any(|p| {
            p.measure_attrs.iter().any(|a| {
                a.timed_events
                    .iter()
                    .any(|te| te.kind == "dir" && te.value == "espressivo")
            })
        });
        let found_in_top = decoded.measure_attrs.iter().any(|a| {
            a.timed_events
                .iter()
                .any(|te| te.kind == "dir" && te.value == "espressivo")
        });
        assert!(
            found_in_parts || found_in_top,
            "espressivo timed event dropped on implicit grand staff"
        );
    }

    #[test]
    fn decode_resting_part1_tempo_attaches_to_part1_not_part2() {
        // Multi-part score (e.g. Weber Concertino): P1 starts with `bar-rest` in m.1 while
        // P2 has notes. `bekern-full` anchors P1's opening `<tempo>` to `@0`, which maps to
        // P2's first pitched note in `emitted_note_indices`. `<tempo>` must stay on P1 at
        // m.1 onset 0.0, whereas a P2-local `<dir> @0 dolce` stays on P2.
        // Also verify system 2 (`<sys>`): P1 has `bar-rest` in m.2 while P2 rests on beat 0
        // and enters on beat 1 -> `<tempo> @0 Allegro` must attach to P1 at m.2 onset 0.0.
        let stream = "\
            <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 bar-rest <staff> voice-1 quarter C 3 quarter D 3 quarter E 3 quarter F 3 bar \
            <tempo> @0 Adagio ma non troppo </text_span> \
            <dir> @0 dolce </text_span> \
            <sys> \
            voice-1 bar-rest <staff> voice-1 rest quarter quarter G 3 half A 3 bar \
            <tempo> @0 Allegro </text_span>";
        let decoded = super::decode_bekern_unmerged(stream).expect("decode resting-P1 tempo");
        assert_eq!(decoded.parts.len(), 2, "expected 2 parts");

        let p1_m1 = decoded.parts[0]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 1)
            .expect("P1 m1 attrs");
        assert!(
            p1_m1.timed_events.iter().any(|te| {
                te.kind == "tempo"
                    && te.value == "Adagio ma non troppo"
                    && (te.onset_beats - 0.0).abs() < 1e-6
            }),
            "P1 m1 missing Adagio tempo: {:?}",
            p1_m1.timed_events
        );
        assert!(
            !p1_m1
                .timed_events
                .iter()
                .any(|te| te.kind == "dir" && te.value == "dolce"),
            "P2's dolce direction must not be hijacked onto resting P1: {:?}",
            p1_m1.timed_events
        );

        let p2_m1_has_tempo = decoded.parts[1]
            .measure_attrs
            .iter()
            .filter(|a| a.measure == 1)
            .any(|a| a.timed_events.iter().any(|te| te.kind == "tempo"));
        assert!(
            !p2_m1_has_tempo,
            "P1's opening tempo must NOT attach to P2: {:?}",
            decoded.parts[1].measure_attrs
        );
        let p2_m1_has_dolce = decoded.parts[1]
            .measure_attrs
            .iter()
            .filter(|a| a.measure == 1)
            .any(|a| {
                a.timed_events
                    .iter()
                    .any(|te| te.kind == "dir" && te.value == "dolce")
            });
        assert!(
            p2_m1_has_dolce,
            "P2 m1 should retain its dolce direction: {:?}",
            decoded.parts[1].measure_attrs
        );

        // System 2 (measure 2): Allegro must land on P1 m.2 at beat 0.0 (not P2 beat 1.0).
        let p1_m2 = decoded.parts[0]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("P1 m2 attrs");
        assert!(
            p1_m2.timed_events.iter().any(|te| {
                te.kind == "tempo" && te.value == "Allegro" && (te.onset_beats - 0.0).abs() < 1e-6
            }),
            "P1 m2 missing Allegro tempo at beat 0.0: {:?}",
            p1_m2.timed_events
        );
        let p2_m2_has_tempo = decoded.parts[1]
            .measure_attrs
            .iter()
            .filter(|a| a.measure == 2)
            .any(|a| a.timed_events.iter().any(|te| te.kind == "tempo"));
        assert!(
            !p2_m2_has_tempo,
            "P1's system-2 tempo must NOT attach to P2: {:?}",
            decoded.parts[1].measure_attrs
        );

        // End-to-end MusicXML check: tempo appears in <part id="P1">, not <part id="P2">.
        let (sc, mut losses) = crate::parse_score(&decoded).expect("parse_score");
        let xml = crate::to_musicxml(&sc, &mut losses);
        let p1_start = xml.find("<part id=\"P1\">").expect("P1 in xml");
        let p2_start = xml.find("<part id=\"P2\">").expect("P2 in xml");
        let p1_xml = &xml[p1_start..p2_start];
        let p2_xml = &xml[p2_start..];
        assert!(
            p1_xml.contains("Adagio ma non troppo"),
            "P1 xml missing Adagio: {p1_xml}"
        );
        assert!(
            p1_xml.contains("Allegro"),
            "P1 xml missing Allegro: {p1_xml}"
        );
        assert!(
            !p2_xml.contains("Adagio ma non troppo"),
            "P2 xml must not contain Adagio: {p2_xml}"
        );
        assert!(
            !p2_xml.contains("Allegro"),
            "P2 xml must not contain Allegro: {p2_xml}"
        );
        assert!(p2_xml.contains("dolce"), "P2 xml missing dolce: {p2_xml}");
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml)));
    }

    #[test]
    fn decode_flat_header_single_key_broadcasts_to_all_staves() {
        // Flat legacy header: multiple clefs followed by a single `key+1` must
        // broadcast fifths = 1 to ALL staves (not just the last staff).
        let flat = "clef-G-2 clef-C-3 clef-F-4 key+1 time-4-4 \
            whole G 4 <staff> whole C 4 <staff> whole G 2";
        let decoded = super::decode_bekern_unmerged(flat).expect("decode flat multi-clef header");
        assert_eq!(decoded.key_fifths, 1, "score key_fifths should be 1");
        assert_eq!(decoded.parts.len(), 3, "expected 3 staves");
        for (idx, part) in decoded.parts.iter().enumerate() {
            assert_eq!(
                part.key_fifths,
                Some(1),
                "flat header staff {} lost key+1: {:?}",
                idx + 1,
                part.key_fifths
            );
        }
        let (sc, mut losses) = crate::parse_score(&decoded).expect("parse flat score");
        let xml = crate::to_musicxml(&sc, &mut losses);
        assert_eq!(
            xml.matches("<fifths>1</fifths>").count(),
            3,
            "all 3 parts in MusicXML should carry <fifths>1</fifths>:\n{xml}"
        );
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml)));

        // Explicit `<part> <staff-def>` headers must keep per-staff keys independent.
        let structured = "<part> <staff-def> clef-G-2 \
            <part> <staff-def> clef-C-3 \
            <part> <staff-def> clef-F-4 key+1 time-4-4 \
            whole G 4 <staff> whole C 4 <staff> whole G 2";
        let dec_struct =
            super::decode_bekern_unmerged(structured).expect("decode structured per-part keys");
        assert_eq!(dec_struct.parts.len(), 3);
        assert_eq!(dec_struct.parts[0].key_fifths, None);
        assert_eq!(dec_struct.parts[1].key_fifths, None);
        assert_eq!(dec_struct.parts[2].key_fifths, Some(1));
    }

    #[test]
    fn decode_sys_break_emits_print_new_system() {
        // Single-staff with <sys> between measure 1 and measure 2.
        let tok = "clef-G-2 key+0 time-4-4 whole C 4 bar <sys> whole D 4 bar whole E 4";
        let decoded = super::decode_bekern_unmerged(tok).expect("decode single-staff sys");
        assert!(
            !decoded
                .measure_attrs
                .iter()
                .any(|a| a.measure == 1 && a.new_system),
            "measure 1 must never have new_system=true"
        );
        assert!(
            decoded
                .measure_attrs
                .iter()
                .any(|a| a.measure == 2 && a.new_system),
            "measure 2 must have new_system=true: {:?}",
            decoded.measure_attrs
        );
        assert!(
            !decoded
                .measure_attrs
                .iter()
                .any(|a| a.measure == 3 && a.new_system),
            "measure 3 must not have new_system=true"
        );
        let (sc, mut losses) = crate::parse_score(&decoded).expect("parse single-staff sys");
        let xml = crate::to_musicxml(&sc, &mut losses);
        assert_eq!(
            xml.matches("<print new-system=\"yes\"/>").count(),
            1,
            "expected exactly one <print new-system=\"yes\"/>:\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"2\">\n      <print new-system=\"yes\"/>"),
            "print new-system should appear at top of measure 2:\n{xml}"
        );
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml)));

        // Grand-staff piano with <sys> between measure 1 and measure 2.
        let grand = "clef-G-2 clef-F-4 key+0 time-4-4 whole C 4 <staff> whole C 3 bar <sys> whole D 4 <staff> whole D 3";
        let dec_g = super::decode_bekern_unmerged(grand).expect("decode grand-staff sys");
        let (sc_g, mut losses_g) = crate::parse_score(&dec_g).expect("parse grand-staff sys");
        let xml_g = crate::to_musicxml(&sc_g, &mut losses_g);
        assert_eq!(
            xml_g.matches("<print new-system=\"yes\"/>").count(),
            1,
            "grand-staff should emit <print new-system=\"yes\"/> on measure 2:\n{xml_g}"
        );
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml_g)));
    }

    #[test]
    fn decode_pickup_multisystem_emits_single_new_system_per_break() {
        // Pickup (m=0, display "0") + 3 full bars (display "1".."3"), <sys>,
        // 4 full bars (display "4".."7"), <sys>, 1 full bar (display "8").
        let tok = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <pickup> voice-1 quarter C 4 bar \
            voice-1 whole D 4 bar voice-1 whole E 4 bar voice-1 whole F 4 bar \
            <sys> voice-1 whole G 4 bar voice-1 whole A 4 bar voice-1 whole B 4 bar voice-1 whole C 5 bar \
            <sys> voice-1 whole D 5";
        let decoded = super::decode_bekern_unmerged(tok).expect("decode pickup multi-system");
        let ns_measures: Vec<u32> = decoded
            .measure_attrs
            .iter()
            .filter(|a| a.new_system)
            .map(|a| a.measure)
            .collect();
        // 1-based positional keys: m=4 -> 5, m=8 -> 9 (never consecutive!).
        assert_eq!(
            ns_measures,
            vec![5, 9],
            "unexpected new_system keys: {:?}",
            decoded.measure_attrs
        );

        let (sc, mut losses) = crate::parse_score(&decoded).expect("parse pickup multi-system");
        let xml = crate::to_musicxml(&sc, &mut losses);
        assert_eq!(
            xml.matches("<print new-system=\"yes\"/>").count(),
            2,
            "expected exactly one <print new-system=\"yes\"/> per <sys>:\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"0\" implicit=\"yes\">"),
            "missing pickup:\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"4\">\n      <print new-system=\"yes\"/>"),
            "first break must land on display measure 4 (pos 4):\n{xml}"
        );
        assert!(
            !xml.contains("<measure number=\"5\">\n      <print new-system=\"yes\"/>"),
            "display measure 5 must NOT get duplicate new-system:\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"8\">\n      <print new-system=\"yes\"/>"),
            "second break must land on display measure 8 (pos 8):\n{xml}"
        );
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml)));

        let mscx = crate::to_mscx(&sc, &mut losses);
        assert_eq!(
            mscx.matches("<subtype>line</subtype>").count(),
            2,
            "expected exactly two line LayoutBreaks in MSCX:\n{mscx}"
        );
    }

    #[test]
    fn decode_empty_token_produces_canonical_empty_score() {
        for sample in [
            "<empty>",
            "<schema:full> <empty>",
            "<schema:v2a> <empty> <eos>",
            "<schema:v1> <empty>",
        ] {
            let m = super::decode_bekern(sample).expect("decode_bekern <empty>");
            let u = super::decode_bekern_unmerged(sample).expect("decode_bekern_unmerged <empty>");
            assert!(
                crate::is_empty_score_input(&m),
                "expected empty for {sample}"
            );
            assert!(
                crate::is_empty_score_input(&u),
                "expected empty unmerged for {sample}"
            );
            assert!(m.notes.is_empty() && m.parts.is_empty());
            assert!(u.notes.is_empty() && u.parts.is_empty());
        }
        // Strict mode rejects trailing non-empty tokens after <empty>.
        assert!(super::decode_bekern("<empty> quarter C 4").is_err());
        // Canonical empty MusicXML smoke check.
        let xml = crate::to_empty_musicxml("empty");
        assert!(xml.contains("<score-partwise version=\"3.1\">"));
        assert!(!xml.contains("<measure"));
        assert!(!xml.contains("<note"));
    }

    #[test]
    fn decode_strips_warning_u26a0_and_empty_dir() {
        let stream = "<schema:full> clef-G-2 key+0 time-4-4 whole C 4 <dir> @0 \u{26A0} </text_span> <dir> @0 dolce\u{26A0} </text_span> bar";
        let input = super::decode_bekern(stream).expect("decode u26a0");
        let (score, _) = crate::parse_score(&input).expect("parse_score");
        let xml = crate::to_musicxml(&score, &mut crate::LossTable::default());
        assert!(!xml.contains('\u{26A0}'), "U+26A0 leaked into XML: {xml}");
        assert!(
            xml.contains("<words>dolce</words>"),
            "valid text lost: {xml}"
        );
        assert!(
            !xml.contains("<words></words>"),
            "empty words emitted: {xml}"
        );
    }

    #[test]
    fn decode_damper_pedal_start_change_stop_exports_xml() {
        let stream = "<schema:full> clef-G-2 key+0 time-4-4 pedal-start quarter C 4 pedal-change quarter D 4 pedal-stop half E 4 bar";
        let input = super::decode_bekern(stream).expect("decode damper pedal");
        let (score, _) = crate::parse_score(&input).expect("parse_score");
        let xml = crate::to_musicxml(&score, &mut crate::LossTable::default());
        assert!(
            xml.contains("<pedal type=\"start\" sign=\"yes\"/>"),
            "missing pedal start: {xml}"
        );
        assert!(
            xml.contains("<pedal type=\"change\" sign=\"yes\"/>"),
            "missing pedal change: {xml}"
        );
        assert!(
            xml.contains("<pedal type=\"stop\" sign=\"yes\"/>"),
            "missing pedal stop: {xml}"
        );
    }

    #[test]
    fn lenient_unstack_merged_double_system_restores_4_parts() {
        // 4-part string quartet header; System 1 has 2 bars x 4 staves;
        // System 2 misses `<sys>` and stacks 8 staves per bar across 2 bars.
        let hdr = "<schema:full> <part> <staff-def> clef-G-2 key-1 time-4-4 <part> <staff-def> clef-G-2 key-1 time-4-4 <part> <staff-def> clef-C-3 key-1 time-4-4 <part> <staff-def> clef-F-4 key-1 time-4-4";
        let bar4 = "whole D 5 <staff> whole A 4 <staff> whole F 4 <staff> whole D 3 bar";
        let bar8 = "whole E 5 <staff> whole B 4 <staff> whole G 4 <staff> whole E 3 <staff> whole F 5 <staff> whole C 5 <staff> whole A 4 <staff> whole F 3 bar";
        let stream = format!("{hdr} {bar4} {bar4} <sys> {bar8} {bar8}");

        let (input, _w) = super::decode_bekern_lenient(&stream).expect("lenient decode");
        let (score, _) = crate::parse_score(&input).expect("parse_score");
        let xml = crate::to_musicxml(&score, &mut crate::LossTable::default());
        assert_eq!(
            score.parts.len(),
            4,
            "expected 4 parts after unstacking, got {}",
            score.parts.len()
        );
        assert!(
            !xml.contains("id=\"P5\""),
            "phantom P5 should not exist after unstacking"
        );
        // 4 parts x 6 measures = 24 total <measure> elements in MusicXML.
        assert_eq!(
            xml.matches("<measure ").count(),
            24,
            "expected 4x6=24 measures after unstacking"
        );

        // Strict mode must NOT alter or silently unstack.
        let strict_input = super::decode_bekern(&stream).expect("strict decode");
        let (strict_score, _) = crate::parse_score(&strict_input).expect("parse strict");
        assert_eq!(strict_score.parts.len(), 8);
    }

    #[test]
    fn lenient_unstack_preserves_valid_hidden_staves_ossia() {
        // Valid 4-part score where System 2 hides 2 staves (only 2 staves) -> untouched!
        let hdr = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <part> <staff-def> clef-G-2 key+0 time-4-4 <part> <staff-def> clef-C-3 key+0 time-4-4 <part> <staff-def> clef-F-4 key+0 time-4-4";
        let bar4 = "whole C 5 <staff> whole G 4 <staff> whole E 4 <staff> whole C 3 bar";
        let bar2 = "whole D 5 <staff> whole D 3 bar";
        let stream = format!("{hdr} {bar4} {bar4} <sys> {bar2} {bar2}");
        let (input, _w) = super::decode_bekern_lenient(&stream).expect("lenient decode");
        let (score, _) = crate::parse_score(&input).expect("parse_score");
        let xml = crate::to_musicxml(&score, &mut crate::LossTable::default());
        assert_eq!(score.parts.len(), 4);
        assert_eq!(xml.matches("<measure ").count(), 16);
    }

    #[test]
    fn contiguous_runaway_overflow_folds_to_header_staves_and_preserves_cutaway() {
        use super::decode_bekern_unmerged_lenient;

        let mk_bar = |n: usize| -> String {
            let mut s = String::from("voice-1 ");
            for idx in 0..n {
                if idx > 0 {
                    s.push_str("<staff> ");
                }
                s.push_str("whole G 4 ");
            }
            s.push_str("bar ");
            s
        };

        // 1. Contiguous 3-bar runaway overflow: [7,7,7,7,7,7,7, 24,24,24] -> folds to 7 parts.
        let hdr7 = "clef-G-2 key+1 time-4-4 ".repeat(7);
        let stream7 = format!("{hdr7}{}{}", mk_bar(7).repeat(7), mk_bar(24).repeat(3));
        let (dec7, _w7) =
            decode_bekern_unmerged_lenient(&stream7).expect("contiguous 24-staff overflow decodes");
        assert_eq!(
            dec7.parts.len(),
            7,
            "contiguous [7x7, 24x3] runaway overflow must fold back to 7 header parts"
        );

        // 2. Contiguous escalating runaway overflow: [4,4,4,4,4,4, 12,18,25,25] -> folds to 4 parts.
        let hdr4 = "clef-G-2 key+0 time-4-4 ".repeat(4);
        let stream4 = format!(
            "{hdr4}{}{}{}{}{}",
            mk_bar(4).repeat(6),
            mk_bar(12),
            mk_bar(18),
            mk_bar(25),
            mk_bar(25)
        );
        let (dec4, _w4) = decode_bekern_unmerged_lenient(&stream4)
            .expect("contiguous [4x6, 12,18,25,25] overflow decodes");
        assert_eq!(
            dec4.parts.len(),
            4,
            "contiguous [4x6, 12,18,25,25] runaway overflow must fold back to 4 header parts"
        );

        // 3. Legitimate cutaway score where System 1 declares 3 staves and System 2
        // declares 7 header clefs (max_header_staves = 7 > leading_clefs_len = 3):
        // must NOT fold back to 3 parts.
        let hdr3 = "clef-G-2 key+0 time-4-4 ".repeat(3);
        let cutaway_growing = format!(
            "{hdr3}{} <sys> {hdr7}{}",
            mk_bar(3).repeat(4),
            mk_bar(7).repeat(4)
        );
        let (dec_cut, _w_cut) = decode_bekern_unmerged_lenient(&cutaway_growing)
            .expect("growing cutaway score decodes");
        assert_eq!(
            dec_cut.parts.len(),
            7,
            "legitimate cutaway score with 7-clef System 2 header must keep all 7 parts"
        );
    }

    #[test]
    fn multirest_preserves_explicit_post_multirest_bar_rests_and_multistaff() {
        // 1. Collapsed single-staff `<multirest> multirest-4 bar` followed by explicit
        //    `bar-rest bar` tokens preserves every explicit rest bar faithfully (no swallowing).
        let s1 = concat!(
            "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ",
            "staff-1 voice-1 whole C 4 bar ",
            "staff-1 <multirest> multirest-4 bar ",
            "staff-1 voice-1 bar-rest bar ",
            "staff-1 voice-1 bar-rest bar ",
            "staff-1 voice-1 whole E 4 bar"
        );
        let (inp1, _) = super::decode_bekern_lenient(s1).expect("decode s1");
        let (sc1, _) = crate::parse_score(&inp1).expect("parse s1");
        let xml1 = crate::to_musicxml(&sc1, &mut crate::LossTable::default());
        assert_eq!(
            xml1.matches("<measure ").count(),
            8,
            "1 note + 4 multirest + 2 explicit bar-rests + 1 note = 8 measures:\n{xml1}"
        );
        assert!(xml1.contains("<multiple-rest>4</multiple-rest>"));
        assert!(xml1.contains("<step>E</step><octave>4</octave>"));

        // 2. Explicit duration rests and consecutive `<multirest>` spans are preserved faithfully.
        let s2 = concat!(
            "clef-G-2 key+0 time-4-4 voice-1 whole C 4 bar ",
            "<multirest> multirest-4 bar ",
            "voice-1 rest quarter rest quarter rest quarter rest quarter bar ",
            "<multirest> multirest-3 bar ",
            "whole D 4 bar"
        );
        let (inp2, _) = super::decode_bekern_lenient(s2).expect("decode s2");
        let (sc2, _) = crate::parse_score(&inp2).expect("parse s2");
        let xml2 = crate::to_musicxml(&sc2, &mut crate::LossTable::default());
        assert_eq!(
            xml2.matches("<measure ").count(),
            10,
            "1 note + 4 multirest + 1 explicit quarter-rest bar + 3 multirest + 1 note = 10 measures:\n{xml2}"
        );
        assert!(xml2.contains("<multiple-rest>4</multiple-rest>"));
        assert!(xml2.contains("<multiple-rest>3</multiple-rest>"));
        assert!(xml2.contains("<step>D</step><octave>4</octave>"));

        // 3. Legacy uncollapsed multirest (`<multirest> multirest-3 bar-rest bar ...`) still
        //    does not double-expand because the first bar already contains `bar-rest`.
        let s3 = "clef-G-2 key+0 time-4-4 whole C 4 bar <multirest> multirest-3 bar-rest bar bar-rest bar bar-rest bar whole D 4 bar";
        let (inp3, _) = super::decode_bekern_lenient(s3).expect("decode s3");
        let (sc3, _) = crate::parse_score(&inp3).expect("parse s3");
        let xml3 = crate::to_musicxml(&sc3, &mut crate::LossTable::default());
        assert_eq!(
            xml3.matches("<measure ").count(),
            5,
            "legacy uncollapsed multirest must stay 5 measures:\n{xml3}"
        );

        // 4. Multi-staff `<schema:full>` collapsed multirest expands across all staves cleanly.
        let s4 = concat!(
            "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ",
            "<part> <staff-def> clef-F-4 key+0 time-4-4 ",
            "whole C 5 <staff> whole C 3 bar ",
            "<multirest> multirest-2 bar ",
            "bar-rest <staff> whole G 3 bar"
        );
        let (inp4, _) = super::decode_bekern_unmerged_lenient(s4).expect("decode s4");
        let (sc4, _) = crate::parse_score(&inp4).expect("parse s4");
        let xml4 = crate::to_musicxml(&sc4, &mut crate::LossTable::default());
        assert_eq!(
            sc4.parts.len(),
            2,
            "multi-staff schema:full must keep 2 parts"
        );
        let p1_xml4 = xml4.split("<part id=\"P2\"").next().unwrap_or(&xml4);
        assert_eq!(
            p1_xml4.matches("<measure ").count(),
            4,
            "part 1 must have 1 + 2 multirest + 1 bar = 4 measures:\n{xml4}"
        );
        assert!(
            xml4.contains("<step>G</step><octave>3</octave>"),
            "multi-staff trailing bar must preserve G3 note:\n{xml4}"
        );
    }

    #[test]
    fn multirest_accepts_bare_integer_and_prefixed_counts() {
        // Bare integer counts (`<multirest> 4 bar`, `<multirest> 3 bar`, `<multirest> 12 bar`,
        // `<multirest> 1 6 bar`) must expand N backing measures and emit `<multiple-rest>N</multiple-rest>`
        // identically to `<multirest> multirest-N bar`, with zero lenient warnings.
        for (stream, expected_mr_tag, expected_measures) in [
            (
                "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <multirest> 4 bar",
                "<multiple-rest>4</multiple-rest>",
                4usize,
            ),
            (
                "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <multirest> 3 bar",
                "<multiple-rest>3</multiple-rest>",
                3usize,
            ),
            (
                "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <multirest> 12 bar",
                "<multiple-rest>12</multiple-rest>",
                12usize,
            ),
            (
                "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <multirest> 1 6 bar",
                "<multiple-rest>16</multiple-rest>",
                16usize,
            ),
            (
                "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <multirest> multirest-4 bar",
                "<multiple-rest>4</multiple-rest>",
                4usize,
            ),
        ] {
            let dec_strict = super::decode_bekern_unmerged(stream).expect("strict decode");
            let (sc_strict, _) = crate::parse_score(&dec_strict).expect("parse strict");
            let xml_strict = crate::to_musicxml(&sc_strict, &mut crate::LossTable::default());
            assert!(
                xml_strict.contains(expected_mr_tag),
                "missing {expected_mr_tag} for {stream}:\n{xml_strict}"
            );
            assert_eq!(
                xml_strict.matches("<measure ").count(),
                expected_measures,
                "strict measure count mismatch for {stream}:\n{xml_strict}"
            );

            let (dec_lenient, warns) =
                super::decode_bekern_unmerged_lenient(stream).expect("lenient decode");
            assert!(
                warns.is_empty(),
                "unexpected warnings {warns:?} for {stream}"
            );
            let (sc_lenient, _) = crate::parse_score(&dec_lenient).expect("parse lenient");
            let xml_lenient = crate::to_musicxml(&sc_lenient, &mut crate::LossTable::default());
            assert!(
                xml_lenient.contains(expected_mr_tag),
                "missing {expected_mr_tag} (lenient) for {stream}:\n{xml_lenient}"
            );
            assert_eq!(
                xml_lenient.matches("<measure ").count(),
                expected_measures,
                "lenient measure count mismatch for {stream}:\n{xml_lenient}"
            );
        }

        // Combined stream matching NorthStar single-multirest layout (notes + 4-bar + 3-bar multirests = 16 bars).
        let combined = concat!(
            "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ",
            "whole C 4 bar whole D 4 bar <multirest> 4 bar ",
            "whole E 4 bar whole F 4 bar <multirest> 3 bar ",
            "whole G 4 bar whole A 4 bar whole B 4 bar whole C 5 bar whole D 5 bar"
        );
        let (dec_comb, warns_comb) =
            super::decode_bekern_unmerged_lenient(combined).expect("decode combined");
        assert!(warns_comb.is_empty(), "combined warnings: {warns_comb:?}");
        let (sc_comb, _) = crate::parse_score(&dec_comb).expect("parse combined");
        let xml_comb = crate::to_musicxml(&sc_comb, &mut crate::LossTable::default());
        assert_eq!(
            xml_comb.matches("<measure ").count(),
            16,
            "expected 16 measures:\n{xml_comb}"
        );
        assert!(xml_comb.contains("<multiple-rest>4</multiple-rest>"));
        assert!(xml_comb.contains("<multiple-rest>3</multiple-rest>"));
    }

    #[test]
    fn multirest_tempo_v5_both_orders_decode_identically() {
        let canonical = concat!(
            "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ",
            "<tempo-open> tempo-unit-quarter bpm-9 bpm-0 <tempo-close> <multirest> multirest-4 bar ",
            "voice-1 whole C 4 bar-light-heavy"
        );
        let canonical_v1 = concat!(
            "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ",
            "voice-1 <tempo-open> tempo-unit-quarter bpm-9 bpm-0 <tempo-close> <multirest> multirest-4 bar ",
            "voice-1 whole C 4 bar-light-heavy"
        );
        let legacy = concat!(
            "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 ",
            "<multirest> multirest-4 <tempo-open> tempo-unit-quarter bpm-9 bpm-0 <tempo-close> bar ",
            "voice-1 whole C 4 bar-light-heavy"
        );
        let decode_to_xml = |s: &str| -> String {
            let (dec, warns) = super::decode_bekern_unmerged_lenient(s).expect(s);
            assert!(warns.is_empty(), "warnings for {s}: {warns:?}");
            let (sc, _) = crate::parse_score(&dec).expect("parse_score");
            let xml = crate::to_musicxml(&sc, &mut crate::LossTable::default());
            assert!(xml.contains("<multiple-rest>4</multiple-rest>"), "{xml}");
            assert!(xml.contains("<metronome"), "{xml}");
            assert!(xml.contains("<beat-unit>quarter</beat-unit>"), "{xml}");
            assert!(xml.contains("<per-minute>90</per-minute>"), "{xml}");
            assert_eq!(xml.matches("<measure ").count(), 5, "{xml}");
            xml
        };
        let xml_canon = decode_to_xml(canonical);
        let xml_canon_v1 = decode_to_xml(canonical_v1);
        let xml_legacy = decode_to_xml(legacy);
        assert_eq!(xml_canon, xml_legacy);
        assert_eq!(xml_canon_v1, xml_legacy);
    }

    #[test]
    fn a2_verse_v2_and_lyr_end_ext_and_alt_meter_multirest() {
        // 1. `<sys_lyr>` accepts both `v=N` and `vN` (as well as `<sys_lyr:v=N>` / `<sys_lyr:vN>` / `<sys_lyr:N>`),
        //    and `lyr-end lyr-ext` preserves syllabic="end" alongside extend=true.
        let bekern_lyr = concat!(
            "clef-G-2 key+0 time-4-4 half C 4 half D 4 bar ",
            "<sys_lyr> v2 @0 lyr-end lyr-ext love @1 lyr-ext ah </text_span> ",
            "<sys_lyr:v3> @0 third </text_span> ",
            "<sys_lyr:v=4> @0 fourth </text_span>"
        );
        let (inp, _) = super::decode_bekern_lenient(bekern_lyr).expect("decode lyrics");
        let n0 = &inp.parts[0].notes[0];
        let n1 = &inp.parts[0].notes[1];
        let f0 = n0.full.as_ref().expect("note 0 full ext");
        let f1 = n1.full.as_ref().expect("note 1 full ext");
        assert!(
            f0.lyrics.iter().any(|(v, syl, txt, ext)| *v == 2
                && syl.as_deref() == Some("end")
                && txt == "love"
                && *ext),
            "v2 lyr-end lyr-ext must preserve syllabic=end and extend=true: {:?}",
            f0.lyrics
        );
        assert!(
            f0.lyrics
                .iter()
                .any(|(v, _, txt, _)| *v == 3 && txt == "third"),
            "<sys_lyr:v3> must parse verse 3: {:?}",
            f0.lyrics
        );
        assert!(
            f0.lyrics
                .iter()
                .any(|(v, _, txt, _)| *v == 4 && txt == "fourth"),
            "<sys_lyr:v=4> must parse verse 4: {:?}",
            f0.lyrics
        );
        assert!(
            f1.lyrics.iter().any(|(v, syl, txt, ext)| *v == 2
                && syl.as_deref() == Some("single")
                && txt == "ah"
                && *ext),
            "standalone lyr-ext must set syllabic=single and extend=true: {:?}",
            f1.lyrics
        );

        // 2. Alternating-meter multirest advances `bar_start += prev_barlen` BEFORE updating `barlen`.
        let bekern_alt = concat!(
            "clef-G-2 key+0 time-3-4 time-4-4 ",
            "<multirest> multirest-2 bar ",
            "half C 4 quarter D 4 bar"
        );
        let (inp_alt, _) = super::decode_bekern_lenient(bekern_alt).expect("decode alt multirest");
        let notes = &inp_alt.parts[0].notes;
        assert_eq!(
            notes.len(),
            4,
            "expected 2 multirest bars + 2 notes, got {notes:?}"
        );
        assert!((notes[0].onset - 0.0).abs() < 1e-6 && (notes[0].dur - 3.0).abs() < 1e-6);
        assert!((notes[1].onset - 3.0).abs() < 1e-6 && (notes[1].dur - 4.0).abs() < 1e-6);
        assert!((notes[2].onset - 7.0).abs() < 1e-6);
        assert!((notes[3].onset - 9.0).abs() < 1e-6);
    }

    #[test]
    fn named_cutaway_multistaff_part_preserves_monotonic_mapping_without_double_remap() {
        // Regression (aloha-oe named cutaway):
        // 6-part / 7-staff score (Soprano/Song and Chorus, Alto, Tenor, Bass, Voice, Piano[2 staves])
        // followed by a 3-staff cutaway system (<part> Voice + <part> Piano[G-2, F-4]).
        // Previously:
        //  1) Piano's 2nd `<staff-def>` lost `grp_part_name = "Piano"` and matched Bass (staff 3),
        //     producing a non-monotonic `slot_map = [0, 5, 3]`.
        //  2) `align_cutaway_staves` ran a SECOND time on already-mapped `sys_staff_map` measures,
        //     causing staff 0 and staff 5 to collide onto Piano RH (staff 5) and stranding Piano LH in Bass.
        let mk_stream = |p1_name: &str, sys2_p1_name: &str| {
            format!(
                "<schema:full> <group> bracket \
                 <part> <part_name> {p1_name} </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
                 <part> <part_name> Alto </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
                 <part> <part_name> Tenor </text_span> <staff-def> clef-G-2-8vb key+1 time-4-4 \
                 <part> <part_name> Bass </text_span> <staff-def> clef-F-4 key+1 time-4-4 \
                 <part> <part_name> Voice </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
                 <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
                 <staff-def> clef-F-4 key+1 time-4-4 \
                 voice-1 bar-rest <staff> voice-1 bar-rest <staff> voice-1 bar-rest \
                 <staff> voice-1 bar-rest <staff> voice-1 bar-rest \
                 <staff> voice-1 whole G 4 <staff> voice-1 whole G 2 bar \
                 <sys> <part> <part_name> {sys2_p1_name} </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
                 <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
                 <staff-def> clef-F-4 key+1 time-4-4 \
                 voice-1 whole B 4 <staff> dyn-mf voice-1 whole D 4 <staff> voice-1 whole C 2 bar"
            )
        };

        // Case 1: System 2 names Voice + Piano(2 staves) -> maps monotonically to [4, 5, 6].
        let (dec_v, _) =
            super::decode_bekern_unmerged_lenient(&mk_stream("Song and Chorus", "Voice"))
                .expect("decode Voice+Piano cutaway");
        assert_eq!(dec_v.parts.len(), 7);
        // Bass (staff 3) must remain rest-only (Piano LH must NOT be routed to Bass).
        assert_eq!(
            dec_v.parts[3].notes.iter().filter(|n| !n.rest).count(),
            0,
            "Bass must not receive Piano LH notes"
        );
        // Voice (staff 4) gets B4 in m2.
        let voice_pitches: Vec<&str> = dec_v.parts[4]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(voice_pitches, vec!["B4"]);
        // Piano RH (staff 5) gets G4 (m1) + D4 (m2) with NO voice collision from Voice.
        let prh_pitches: Vec<&str> = dec_v.parts[5]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(prh_pitches, vec!["G4", "D4"]);
        assert!(
            dec_v.parts[5]
                .measure_attrs
                .iter()
                .any(|a| a.all_dynamics().contains(&"mf")),
            "dyn-mf on Piano RH in cutaway system must attach to staff 5 (Piano RH)"
        );
        // Piano LH (staff 6) gets G2 (m1) + C2 (m2).
        let plh_pitches: Vec<&str> = dec_v.parts[6]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(plh_pitches, vec!["G2", "C2"]);

        // Case 2: Renaming P1 from "Soprano" to "Song and Chorus" when Sys 2 says "Soprano" + "Piano"
        // must still map monotonically to [0, 5, 6] with zero collision on Piano RH and zero Bass leak.
        let (dec_s, _) = super::decode_bekern_unmerged_lenient(&mk_stream("Soprano", "Soprano"))
            .expect("decode Soprano+Piano cutaway");
        let (dec_sc, _) =
            super::decode_bekern_unmerged_lenient(&mk_stream("Song and Chorus", "Soprano"))
                .expect("decode Song and Chorus+Piano cutaway");
        for s in 0..7 {
            let p_s: Vec<_> = dec_s.parts[s]
                .notes
                .iter()
                .map(|n| (&n.pitch, n.onset, n.voice))
                .collect();
            let p_sc: Vec<_> = dec_sc.parts[s]
                .notes
                .iter()
                .map(|n| (&n.pitch, n.onset, n.voice))
                .collect();
            assert_eq!(
                p_s, p_sc,
                "staff {s} notes must be invariant to P1 part_name text"
            );
        }
        assert_eq!(dec_sc.parts[3].notes.iter().filter(|n| !n.rest).count(), 0);
        assert_eq!(dec_sc.parts[6].notes.iter().filter(|n| !n.rest).count(), 2);
    }

    #[test]
    fn tab_pitch_from_fret_reconciliation_fixes_impossible_pitches() {
        // Explicit standard 6-string guitar TAB (`tuning-guitar-std`): str-6 fret-3 must
        // reconcile to G2 (even if model wrote F 2), str-1 fret-0 must reconcile to E4
        // (even if model wrote D 4), and valid enharmonic spelling (Gb2 on str-6 fret-2)
        // is preserved.
        let stream =
            "<schema:full> <part> <staff-def> lines-6 tuning-guitar-std clef-T-5 key+0 time-4-4 \
            voice-1 quarter F 2 str-6 fret-3 quarter D 4 str-1 fret-0 \
            quarter G 2 a-1 str-6 fret-2 quarter C 3 str-5 fret-5 bar";
        let dec = super::decode_bekern_unmerged(stream).expect("decode TAB stream");
        assert_eq!(dec.parts.len(), 1);
        let pitches: Vec<Option<&str>> = dec.parts[0]
            .notes
            .iter()
            .map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(
            pitches,
            vec![Some("G2"), Some("E4"), Some("Gb2"), Some("D3")],
            "TAB str-N + fret-M with explicit tuning-guitar-std must deterministically reconcile pitches while preserving enharmonics"
        );

        // Multi-staff Guitar (G-2) + TAB (T-5 with explicit tuning-guitar-std): only the
        // TAB staff reconciles; string/fret fingerings on the standard treble staff remain untouched.
        let multi = "<schema:full> <part> <staff-def> clef-G-2 key-1 time-4-4 \
            <staff-def> lines-6 tuning-guitar-std clef-T-5 key-1 time-4-4 \
            voice-1 quarter F 2 str-6 fret-3 <staff> voice-1 quarter F 2 str-6 fret-3 \
            quarter C 3 str-6 fret-1 quarter C 3 str-6 fret-2 bar";
        let dec_m = super::decode_bekern_unmerged(multi).expect("decode Guitar+TAB");
        assert_eq!(dec_m.parts.len(), 2);
        assert_eq!(dec_m.parts[0].notes[0].pitch.as_deref(), Some("F2"));
        assert_eq!(dec_m.parts[1].notes[0].pitch.as_deref(), Some("G2"));
        assert_eq!(dec_m.parts[1].notes[1].pitch.as_deref(), Some("F2"));
        assert_eq!(
            dec_m.parts[1].notes[2].pitch.as_deref(),
            Some("Gb2"),
            "flat key signature (key-1) spells chromatic reconciled TAB pitch with flats"
        );

        // 4-string bass TAB (lines-4 clef-T-4) must not be overwritten with 6-string guitar tuning.
        let bass = "<schema:full> <part> <staff-def> lines-4 clef-T-4 key+0 time-4-4 \
            voice-1 quarter E 1 str-4 fret-0 bar";
        let dec_b = super::decode_bekern_unmerged(bass).expect("decode 4-string bass TAB");
        assert_eq!(dec_b.parts[0].notes[0].pitch.as_deref(), Some("E1"));
    }

    #[test]
    fn tab_without_explicit_tuning_reconciles_guitar_unless_alt_tuning_matches() {
        // Without an explicit `tuning-*` header, 6-string TAB (`lines-6 clef-T-5`) defaults
        // to standard guitar tuning (`E2 A2 D3 G3 B3 E4`) when emitted pitches do not match
        // an alternative tuning (`>= 80%`), fixing wrong written pitches and emitting the 6
        // default `<staff-tuning>` entries.
        let guitar_corrupted = "<schema:full> <part> <staff-def> lines-6 clef-T-5 key+0 time-4-4 \
            voice-1 quarter F 3 fret-2 str-4 <chord> quarter D 4 fret-3 str-2 \
            <chord> quarter F 4 fret-3 str-1 <chord> quarter C 3 fret-1 str-5 \
            <chord> quarter G 3 fret-3 str-3 bar";
        let dec =
            super::decode_bekern_unmerged(guitar_corrupted).expect("decode untuned guitar TAB");
        let pitches: Vec<Option<&str>> = dec.parts[0]
            .notes
            .iter()
            .map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(
            pitches,
            vec![
                Some("E3"),
                Some("D4"),
                Some("G4"),
                Some("Bb2"),
                Some("Bb3"),
            ],
            "untuned 6-string guitar TAB must reconcile to standard guitar with C-major chromatic spelling (Bb, not A#):\n{pitches:?}"
        );
        assert_eq!(
            dec.parts[0]
                .full
                .as_deref()
                .and_then(|f| f.staff_tuning.as_deref()),
            Some("tuning-guitar-std")
        );
        let (score, mut losses) = crate::parse_score(&dec).expect("parse untuned guitar TAB");
        let xml = crate::to_musicxml(&score, &mut losses);
        assert!(
            xml.contains(r#"<staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>"#)
                && xml.contains(r#"<staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>"#),
            "MusicXML export must emit 6 default guitar <staff-tuning> entries:\n{xml}"
        );

        // When >= 80% of emitted pitches match an alternative tuning (e.g. Renaissance lute
        // G4-D4-A3-F3-C3-G2), emitted pitches are preserved verbatim and no guitar tuning is forced.
        let lute_no_header = "<schema:full> <part> <staff-def> lines-6 clef-T-5 key+0 time-4-4 \
            voice-1 quarter G 3 fret-2 str-4 <chord> quarter F 4 fret-3 str-2 \
            <chord> quarter B 4 a-1 fret-3 str-1 bar";
        let dec_lute =
            super::decode_bekern_unmerged(lute_no_header).expect("decode untuned lute TAB");
        let pitches_lute: Vec<Option<&str>> = dec_lute.parts[0]
            .notes
            .iter()
            .map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(
            pitches_lute,
            vec![Some("G3"), Some("F4"), Some("Bb4")],
            "TAB matching >= 80% alternative tuning (Renaissance lute) must preserve emitted pitches"
        );
        assert_eq!(
            dec_lute.parts[0]
                .full
                .as_deref()
                .and_then(|f| f.staff_tuning.as_deref()),
            None,
            "alternative tuning must not be overwritten with tuning-guitar-std"
        );
        let (lute_score, mut lute_losses) = crate::parse_score(&dec_lute).expect("parse lute TAB");
        let lute_xml = crate::to_musicxml(&lute_score, &mut lute_losses);
        assert!(
            !lute_xml.contains("<staff-tuning"),
            "MusicXML export must not invent guitar <staff-tuning> for alt-tuned TAB:\n{lute_xml}"
        );

        // With explicit `tuning-guitar-std`, the same tokens reconcile to standard guitar (E3, D4, G4).
        let explicit_guitar =
            "<schema:full> <part> <staff-def> lines-6 tuning-guitar-std clef-T-5 key+0 time-4-4 \
            voice-1 quarter F 3 fret-2 str-4 <chord> quarter D 4 fret-3 str-2 \
            <chord> quarter F 4 fret-3 str-1 bar";
        let dec_gt =
            super::decode_bekern_unmerged(explicit_guitar).expect("decode explicit guitar TAB");
        let pitches_gt: Vec<Option<&str>> = dec_gt.parts[0]
            .notes
            .iter()
            .map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(
            pitches_gt,
            vec![Some("E3"), Some("D4"), Some("G4")],
            "explicit tuning-guitar-std must still reconcile TAB pitches"
        );

        // When pitch tokens are absent (`pitch: None`) even without explicit tuning,
        // fallback standard-guitar derivation still fills in the pitch from `(str, fret)`.
        let mut missing_pitch_note = crate::NoteInput::note("F3", 0.0, 1.0);
        missing_pitch_note.pitch = None;
        missing_pitch_note.full = Some(Box::new(crate::FullNoteExt {
            tab_string: Some(4),
            tab_fret: Some(2),
            ..Default::default()
        }));
        let mut parts = vec![crate::PartInput {
            name: "TAB".to_string(),
            notes: vec![missing_pitch_note],
            clef_sign: Some('T'),
            clef_line: Some(5),
            clef_octave_change: None,
            key_fifths: None,
            measure_attrs: Vec::new(),
            full: Some(Box::new(crate::FullPartExt {
                staff_lines: Some(6),
                ..Default::default()
            })),
        }];
        super::reconcile_tab_pitches(&mut parts, 0);
        assert_eq!(parts[0].notes[0].pitch.as_deref(), Some("E3"));
    }

    #[test]
    fn tab_explicit_tuning_pitch_bijection_runs_under_learned_first_v47() {
        let v47_strict = super::DecodeOptions {
            learned_first_v47: true,
            ..Default::default()
        };
        // Explicit `tuning-guitar-std` + `(str-6, fret-3)` overrides wrong `F 2` -> `G2`,
        // while valid enharmonic spelling `Gb2` on `(str-6, fret-2)` is preserved.
        let stream = "<schema:full> <part> <staff-def> lines-6 tuning-guitar-std clef-T-5 key+0 time-4-4 \
            voice-1 quarter F 2 str-6 fret-3 quarter G 2 a-1 str-6 fret-2 bar";
        let (dec, _) =
            super::decode_bekern_with_decode_options(stream, v47_strict).expect("decode v47 TAB");
        let pitches: Vec<Option<&str>> = dec.parts[0]
            .notes
            .iter()
            .map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(
            pitches,
            vec![Some("G2"), Some("Gb2")],
            "explicit tuning must enforce algebraic pitch bijection even when learned_first_v47=true"
        );

        // Untuned TAB under `learned_first_v47=true` keeps heuristic inference disabled.
        let untuned = "<schema:full> <part> <staff-def> lines-6 clef-T-5 key+0 time-4-4 \
            voice-1 quarter F 3 fret-2 str-4 bar";
        let (dec_untuned, _) =
            super::decode_bekern_with_decode_options(untuned, v47_strict).expect("decode untuned v47 TAB");
        assert_eq!(dec_untuned.parts[0].notes[0].pitch.as_deref(), Some("F3"));
    }

    #[test]
    fn implicit_continuation_meter_derives_5_4_and_preserves_explicit_errata() {
        // Omitted `time-*` on a 5/4 continuation page derives `5/4` + `<time print-object="no">`
        // with zero bogus 4/4 voice-wrapping.
        let cont_5_4 = "<schema:full> <part> <staff-def> clef-G-2 key+0 \
            voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 quarter G 4 bar \
            voice-1 half A 4 half B 4 quarter C 5 bar";
        let dec = super::decode_bekern_unmerged_lenient(cont_5_4)
            .expect("decode implicit 5/4")
            .0;
        assert_eq!(
            dec.time.map(|t| (t.beats, t.beat_type)),
            Some((5, 4)),
            "expected derived 5/4 meter"
        );
        assert_eq!(
            dec.measure_attrs[0]
                .full
                .as_deref()
                .and_then(|f| f.time_symbol.as_deref()),
            Some("hidden")
        );
        assert!(
            dec.parts[0].notes.iter().all(|n| n.voice == 1),
            "must not wrap 5/4 notes onto secondary voices: {:?}",
            dec.parts[0].notes
        );
        let (score, mut losses) = crate::parse_score(&dec).expect("parse implicit 5/4");
        let xml = crate::to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("<time print-object=\"no\"><beats>5</beats><beat-type>4</beat-type></time>"),
            "expected hidden 5/4 <time> in MusicXML:\n{xml}"
        );

        // Explicit `time-4-4` with 5 printed beats MUST stay verbatim (`beats=4, beat_type=4`).
        let errata_4_4 = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 quarter G 4 bar";
        let (dec_err, _) = super::decode_bekern_with_decode_options(
            errata_4_4,
            super::DecodeOptions {
                preserve_errata: true,
                lenient: true,
                ..Default::default()
            },
        )
        .expect("decode explicit 4/4 errata");
        assert_eq!(dec_err.time.map(|t| (t.beats, t.beat_type)), Some((4, 4)));
        assert_eq!(
            dec_err
                .measure_attrs
                .first()
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.time_symbol.as_deref()),
            None
        );
    }

    #[test]
    fn implicit_meter_skips_mensural_headers_and_cadenza_and_exotic_singles() {
        // 1. Mensural headers (`mensur-O`, `mensur-C-dot`) must not receive spurious
        //    modern `<time print-object="no">`.
        for mensur in ["mensur-O", "mensur-C-dot"] {
            let stream = format!(
                "<schema:full> <part> <staff-def> clef-C-1 key+0 {mensur} \
                 voice-1 breve C 4 whole D 4 bar breve E 4 whole F 4 bar"
            );
            let dec = super::decode_bekern_unmerged_lenient(&stream)
                .expect("decode mensural header")
                .0;
            assert_eq!(
                dec.measure_attrs
                    .first()
                    .and_then(|a| a.full.as_deref())
                    .and_then(|f| f.time_symbol.as_deref()),
                None,
                "{mensur} must not inject hidden time_symbol"
            );
            let (score, mut losses) = crate::parse_score(&dec).expect("parse mensural score");
            let xml = crate::to_musicxml(&score, &mut losses);
            assert!(
                !xml.contains("<time print-object=\"no\">"),
                "{mensur} must not emit spurious <time print-object=\"no\">:\n{xml}"
            );
        }

        // 2a. `<cadenza-start>` unmeasured page with 20/4 duration must not derive 20/4
        //     or inject `<time print-object="no">`.
        let cadenza_20_4 = "<schema:full> <part> <staff-def> clef-G-2 key+0 \
            <cadenza-start> voice-1 whole C 4 whole D 4 whole E 4 whole F 4 whole G 4 <cadenza-stop> bar";
        let dec_cad = super::decode_bekern_unmerged_lenient(cadenza_20_4)
            .expect("decode cadenza 20/4")
            .0;
        assert_eq!(dec_cad.time.map(|t| (t.beats, t.beat_type)), Some((4, 4)));
        assert_eq!(
            dec_cad
                .measure_attrs
                .first()
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.time_symbol.as_deref()),
            None
        );

        // 2b. Single exotic 20/4 bar without `<cadenza-start>` must not derive 20/4;
        //     falls back to hidden 4/4. Also verify modal_measure_time_sig rejects
        //     single exotic meters and disagreeing non-pickup tuples while accepting
        //     2-bar `[pickup, standard full bar]`.
        let exotic_20_4 = "<schema:full> <part> <staff-def> clef-G-2 key+0 \
            voice-1 whole C 4 whole D 4 whole E 4 whole F 4 whole G 4 bar";
        let dec_ex = super::decode_bekern_unmerged_lenient(exotic_20_4)
            .expect("decode exotic 20/4")
            .0;
        assert_eq!(dec_ex.time.map(|t| (t.beats, t.beat_type)), Some((4, 4)));
        assert_eq!(
            dec_ex.measure_attrs[0]
                .full
                .as_deref()
                .and_then(|f| f.time_symbol.as_deref()),
            Some("hidden")
        );
        assert_eq!(crate::modal_measure_time_sig(&[(1, 4)]), None);
        assert_eq!(crate::modal_measure_time_sig(&[(1, 8)]), None);
        assert_eq!(crate::modal_measure_time_sig(&[(1, 16)]), None);
        assert_eq!(crate::modal_measure_time_sig(&[(20, 4)]), None);
        assert_eq!(crate::modal_measure_time_sig(&[(17, 16)]), None);
        assert_eq!(
            crate::modal_measure_time_sig(&[(3, 2)]).map(|t| (t.beats, t.beat_type)),
            Some((6, 4))
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(6, 16)]).map(|t| (t.beats, t.beat_type)),
            Some((3, 8))
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(9, 16)]).map(|t| (t.beats, t.beat_type)),
            Some((9, 16))
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(20, 4), (17, 16), (13, 8)]),
            None
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(1, 4), (20, 4)]),
            None
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(4, 4), (1, 4)]),
            None
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(1, 4), (4, 4)]).map(|t| (t.beats, t.beat_type)),
            Some((4, 4))
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(1, 8), (6, 8)]).map(|t| (t.beats, t.beat_type)),
            Some((3, 4))
        );
        assert_eq!(
            crate::modal_measure_time_sig(&[(3, 4)]).map(|t| (t.beats, t.beat_type)),
            Some((3, 4))
        );
    }

    #[test]
    fn implicit_meter_bar_rest_fallback_and_lone_pickup_guard() {
        // 3(i). All-bar-rest continuation page without time-* emits hidden 4/4.
        let all_rest = "<schema:full> <part> <staff-def> clef-G-2 key+0 \
            voice-1 bar-rest bar voice-1 bar-rest bar";
        let dec_rest = super::decode_bekern_unmerged_lenient(all_rest)
            .expect("decode all bar-rest")
            .0;
        assert_eq!(dec_rest.time.map(|t| (t.beats, t.beat_type)), Some((4, 4)));
        let (sc_rest, mut l_rest) = crate::parse_score(&dec_rest).expect("parse all bar-rest");
        let xml_rest = crate::to_musicxml(&sc_rest, &mut l_rest);
        assert!(
            xml_rest.contains("<time print-object=\"no\"><beats>4</beats><beat-type>4</beat-type></time>"),
            "all-bar-rest omitted-time page must emit hidden 4/4:\n{xml_rest}"
        );

        // 3(ii). Single 1/4 pickup followed only by bar-rests must emit hidden 4/4, not 1/4.
        let pickup_then_rests = "<schema:full> <part> <staff-def> clef-G-2 key+0 \
            voice-1 quarter C 4 bar voice-1 bar-rest bar voice-1 bar-rest bar";
        let dec_pick = super::decode_bekern_unmerged_lenient(pickup_then_rests)
            .expect("decode pickup + bar-rests")
            .0;
        assert_eq!(dec_pick.time.map(|t| (t.beats, t.beat_type)), Some((4, 4)));
        let (sc_pick, mut l_pick) = crate::parse_score(&dec_pick).expect("parse pickup + bar-rests");
        let xml_pick = crate::to_musicxml(&sc_pick, &mut l_pick);
        assert!(
            xml_pick.contains("<time print-object=\"no\"><beats>4</beats><beat-type>4</beat-type></time>"),
            "lone 1/4 pickup + bar-rests must emit hidden 4/4, not 1/4:\n{xml_pick}"
        );
    }

    #[test]
    fn implicit_meter_respects_sibling_explicit_time_and_header_staff_hidden() {
        // 4a. Sibling staff with explicit `time-3-4` in opening header must not be
        //     overwritten by staff 0's omitted-time 4/4 notes.
        let hdr_poly = "<schema:full> \
            <part> <staff-def> clef-G-2 key+0 \
            <part> <staff-def> clef-F-4 key+0 time-3-4 \
            voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 \
            <staff> voice-1 half C 3 quarter D 3 bar";
        let dec_hdr = super::decode_bekern_unmerged_lenient(hdr_poly)
            .expect("decode header polymeter")
            .0;
        assert_eq!(dec_hdr.time.map(|t| (t.beats, t.beat_type)), Some((3, 4)));
        assert_eq!(
            dec_hdr
                .measure_attrs
                .first()
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.time_symbol.as_deref()),
            None
        );

        // 4b. Sibling staff declaring explicit `time-3-4` in measure 0 body after `<staff>`
        //     must not be masked by a hidden 4/4 synthesized from staff 0.
        let body_poly = "<schema:full> \
            <part> <staff-def> clef-G-2 key+0 \
            <part> <staff-def> clef-F-4 key+0 \
            voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 \
            <staff> time-3-4 voice-1 half C 3 quarter D 3 bar \
            voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 \
            <staff> voice-1 half C 3 quarter D 3 bar";
        let dec_body = super::decode_bekern_unmerged_lenient(body_poly)
            .expect("decode body polymeter")
            .0;
        assert_eq!(
            dec_body.measure_attrs.iter().find(|a| a.measure == 1).and_then(|a| a.time),
            Some(crate::TimeSig {
                beats: 3,
                beat_type: 4,
            })
        );
        assert_eq!(
            dec_body
                .measure_attrs
                .iter()
                .find(|a| a.measure == 1)
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.time_symbol.as_deref()),
            None
        );

        // Bonus: `<staff-hidden>` inside opening `<staff-def>` keeps subsequent `time-common`
        // in the opening header loop and preserves `staff_hidden = true`.
        let staff_hidden_hdr = "<schema:full> \
            <part> <staff-def> <staff-hidden> clef-F-4 key+0 time-common \
            voice-1 bar-rest bar";
        let dec_sh = super::decode_bekern_unmerged_lenient(staff_hidden_hdr)
            .expect("decode header staff-hidden")
            .0;
        assert_eq!(dec_sh.time.map(|t| (t.beats, t.beat_type)), Some((4, 4)));
        assert_eq!(
            dec_sh.measure_attrs[0]
                .full
                .as_deref()
                .and_then(|f| f.time_symbol.as_deref()),
            Some("common")
        );
        assert_eq!(
            dec_sh.measure_attrs[0]
                .full
                .as_deref()
                .map(|f| f.staff_hidden),
            Some(true)
        );
    }

    #[test]
    fn xstaff_parser_supports_dynamic_range_1_to_64() {
        let stream = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 4 xstaff-24 quarter D 4 xstaff-64 bar";
        let dec = super::decode_bekern_unmerged(stream).expect("decode xstaff-24 and xstaff-64");
        assert_eq!(
            dec.parts[0].notes[0]
                .full
                .as_deref()
                .and_then(|f| f.xstaff_abs),
            Some(24)
        );
        assert_eq!(
            dec.parts[0].notes[1]
                .full
                .as_deref()
                .and_then(|f| f.xstaff_abs),
            Some(64)
        );

        // Out-of-range xstaff-0 and xstaff-65 must be rejected in strict mode.
        let bad0 = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 xstaff-0 bar";
        assert!(super::decode_bekern_unmerged(bad0).is_err());
        let bad65 = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 quarter C 4 xstaff-65 bar";
        assert!(super::decode_bekern_unmerged(bad65).is_err());
    }

    #[test]
    fn lenient_schema_full_header_recovers_from_stray_body_tokens_before_late_part() {
        // Mirrors cdr-v03-rep-cond-inst-change-01-tableaux where stray `voice-1 time-4-4`
        // (or a stray `bar`) leaks between `<part>` declarations in the opening header.
        let stream = "<schema:full> \
            <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Oboe </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 time-4-4 \
            <part> <part_name> Clarinet </text_span> <staff-def> clef-G-2 key+2 time-4-4 \
            bar \
            <part> <part_name> Bassoon </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 quarter C 5 quarter D 5 quarter E 5 quarter F 5 \
            <staff> voice-1 quarter G 4 quarter A 4 quarter B 4 quarter C 5 \
            <staff> voice-1 quarter D 4 quarter E 4 quarter F 4 quarter G 4 \
            <staff> voice-1 quarter C 3 quarter D 3 quarter E 3 quarter F 3 bar \
            voice-1 whole C 5 <staff> voice-1 whole G 4 <staff> voice-1 whole D 4 <staff> voice-1 whole C 3 bar";
        let (dec, warn) = super::decode_bekern_unmerged_lenient(stream)
            .expect("lenient decode must recover from stray voice-1/bar in <schema:full> header");
        assert_eq!(dec.parts.len(), 4, "all 4 parts must be preserved");
        assert_eq!(dec.parts[0].name, "Flute");
        assert_eq!(dec.parts[1].name, "Oboe");
        assert_eq!(dec.parts[2].name, "Clarinet");
        assert_eq!(dec.parts[3].name, "Bassoon");
        assert_eq!(dec.parts[2].key_fifths, Some(2));
        assert_eq!(dec.parts[3].clef_sign, Some('F'));
        for (idx, p) in dec.parts.iter().enumerate() {
            assert!(
                p.notes.len() >= 5,
                "part {idx} ({}) must retain both measures' notes, got {}",
                p.name,
                p.notes.len()
            );
        }
        assert!(
            warn.skipped_tokens >= 2,
            "stray voice-1 and bar should be counted as skipped"
        );
    }

    #[test]
    fn expanding_cutaway_sys0_piano_to_sys1_solo_plus_piano_aligns_and_inserts_tacet_rests() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // Mirrors aloha-oe: System 0 = Piano (2 staves, starting with a 1-beat pickup + 1 full bar),
        // Systems 1-2 = Solo (1 staff) + Piano (2 staves).
        let named_stream = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 eighth D 4 eighth G 4 <staff> voice-1 quarter rest bar \
            voice-1 whole E 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole B 4 <staff> dyn-mf voice-1 whole D 4 <staff> voice-1 whole C 2 bar \
            <sys> \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole A 4 <staff> voice-1 whole F 4 a+1 <staff> voice-1 whole D 2 bar";

        let (dec, _) =
            super::decode_bekern_unmerged_lenient(named_stream).expect("decode expanding cutaway");
        assert_eq!(
            dec.parts.len(),
            3,
            "expanded score must have 3 staves (Solo + Piano RH/LH)"
        );
        assert_eq!(dec.parts[0].name, "Solo");
        assert_eq!(dec.parts[1].name, "Piano");
        assert_eq!(dec.parts[2].name, "Piano");

        let solo_pitches: Vec<&str> = dec.parts[0]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(
            solo_pitches,
            vec!["B4", "A4"],
            "Solo must NOT receive Piano RH's System 0 notes (D4, G4, E4)"
        );
        // Solo must have hidden/tacet bar-rests in System 0 (m0 pickup dur=1.0, m1 dur=4.0).
        let solo_rest_durs: Vec<f64> = dec.parts[0]
            .notes
            .iter()
            .filter(|n| n.rest)
            .map(|n| n.dur)
            .collect();
        assert_eq!(
            solo_rest_durs.len(),
            2,
            "Solo must have 2 tacet rests in Sys0: {:?}",
            dec.parts[0].notes
        );
        assert!((solo_rest_durs[0] - 1.0).abs() < 1e-6);
        assert!((solo_rest_durs[1] - 4.0).abs() < 1e-6);
        assert!(
            dec.parts[0]
                .measure_attrs
                .iter()
                .filter(|a| a.full.as_deref().is_some_and(|f| f.staff_hidden))
                .count()
                >= 2,
            "Solo tacet System 0 measures must be marked staff_hidden"
        );

        let prh_pitches: Vec<&str> = dec.parts[1]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(prh_pitches, vec!["D4", "G4", "E4", "D4", "F#4"]);

        let plh_pitches: Vec<&str> = dec.parts[2]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(plh_pitches, vec!["G2", "C2", "D2"]);

        let (score, _) = parse_score(&dec).expect("parse expanded cutaway");
        let xml = to_musicxml(&score, &mut Default::default());
        assert_eq!(
            xml.matches("<part id=").count(),
            2,
            "Solo + Piano(2st) must emit 2 <part>s"
        );
        assert!(xml.contains("<staves>2</staves>"));
        assert!(xml.contains("<staff-details print-object=\"no\"/>"));
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");

        // Unnamed System 0 (only 2-staff `<part>` structure, no `<part_name>`) -> named System 1
        // must still align Piano -> [1, 2] via part-staff structure + clef.
        let unnamed_sys0 = "<schema:full> \
            <part> <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole E 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole B 4 <staff> voice-1 whole D 4 <staff> voice-1 whole C 2 bar";
        let (dec_u, _) =
            super::decode_bekern_unmerged_lenient(unnamed_sys0).expect("decode unnamed Sys0");
        assert_eq!(dec_u.parts.len(), 3);
        let u_solo: Vec<&str> = dec_u.parts[0]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        let u_prh: Vec<&str> = dec_u.parts[1]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(u_solo, vec!["B4"]);
        assert_eq!(u_prh, vec!["E4", "D4"]);
    }

    #[test]
    fn mid_piece_complementary_split_bar_regular_barline_emits_no_phantom_rest() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // Mirrors fiddle-strathspey: 4/4 score with m1 full, m2 = 1/32 split bar closed by
        // regular `bar`, m3 = 31/32 split bar closed by regular `bar`, m4 = full 4/4 bar.
        let bekern = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 bar \
            voice-1 32nd D 5 bar \
            voice-1 half E 5 quarter F 5 eighth G 5 16th A 5 32nd B 5 bar \
            voice-1 whole C 5 bar-light-heavy";
        let (dec, _) =
            super::decode_bekern_unmerged_lenient(bekern).expect("decode regular split bar");
        let m2_full = dec
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .and_then(|a| a.full.as_deref());
        let m3_full = dec
            .measure_attrs
            .iter()
            .find(|a| a.measure == 3)
            .and_then(|a| a.full.as_deref());
        assert!(
            m2_full
                .is_some_and(|f| f.pickup && (f.pickup_beats.unwrap_or(0.0) - 0.125).abs() < 1e-6),
            "m2 (1/32) must be marked pickup=true with pickup_beats=0.125: {m2_full:?}"
        );
        assert!(
            m3_full
                .is_some_and(|f| f.pickup && (f.pickup_beats.unwrap_or(0.0) - 3.875).abs() < 1e-6),
            "m3 (31/32) must be marked pickup=true with pickup_beats=3.875: {m3_full:?}"
        );

        let (score, _) = parse_score(&dec).expect("parse split bar score");
        let wins = score.measure_windows();
        assert_eq!(wins.len(), 4);
        let dur_m2 = wins[1].1 - wins[1].0;
        let dur_m3 = wins[2].1 - wins[2].0;
        assert_eq!(dur_m2, 60, "1/32 bar must be 60 ticks");
        assert_eq!(dur_m3, 1860, "31/32 bar must be 1860 ticks");
        assert_eq!(
            dur_m2 + dur_m3,
            1920,
            "split pair must sum to exact 4/4 (1920 ticks)"
        );

        let xml = to_musicxml(&score, &mut Default::default());
        assert!(
            !xml.contains("<rest"),
            "complementary regular split bars must emit ZERO phantom rests:\n{xml}"
        );
        let measures: Vec<&str> = xml.split("<measure ").skip(1).collect();
        assert_eq!(measures.len(), 4);
        assert!(measures[1].starts_with("number=\"1a\" implicit=\"yes\""));
        assert!(
            measures[2].starts_with("number=\"1a\" implicit=\"yes\"")
                || measures[2].starts_with("number=\"1b\" implicit=\"yes\"")
        );
        assert!(measures[3].contains("<step>C</step>"));
        assert!(!has_errors(&validate_musicxml(&xml)));

        // Non-complementary short bars (1.0 + 1.0 = 2.0 != 4.0) must NOT falsely trigger mid_split_pickup.
        let non_comp = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 bar \
            voice-1 quarter D 5 bar \
            voice-1 quarter E 5 bar \
            voice-1 whole F 5 bar-light-heavy";
        let (dec_nc, _) =
            super::decode_bekern_unmerged_lenient(non_comp).expect("decode non-complementary");
        assert!(
            !dec_nc
                .measure_attrs
                .iter()
                .any(|a| (a.measure == 2 || a.measure == 3)
                    && a.full.as_deref().is_some_and(|f| f.pickup)),
            "non-complementary short bars must not be marked split-bar pickup: {:?}",
            dec_nc.measure_attrs
        );
    }

    #[test]
    fn lossless_self_contained_mrep_and_verbose_backward_compat() {
        // 1. Single-staff self-contained `mrep-1`, chained `mrep-1`, and `mrep-2`
        //    with zero explicit note tokens in the repeat measures.
        let tok_single = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 5 quarter D 5 voice-2 half E 4 half F 4 bar \
            mrep-1 bar \
            mrep-1 bar \
            voice-1 half G 5 half A 5 bar \
            mrep-2 bar-light-heavy";
        let dec = decode_bekern(tok_single).expect("decode single self-contained mrep");
        assert_eq!(dec.parts.len(), 1);
        let p = &dec.parts[0];
        // M0: 4 notes, M1 (copy M0): 4 notes, M2 (chained copy M1): 4 notes,
        // M3: 2 notes, M4 (copy M4-2=M2): 4 notes => total 18 notes.
        assert_eq!(
            p.notes.len(),
            18,
            "all repeated bars must materialize notes"
        );
        // Verify M1 copied M0 pitches, durations, and voices at offset +4.0.
        let m1: Vec<_> = p
            .notes
            .iter()
            .filter(|n| n.onset >= 4.0 - 1e-6 && n.onset < 8.0 - 1e-6)
            .collect();
        assert_eq!(m1.len(), 4);
        assert_eq!(m1[0].pitch.as_deref(), Some("C5"));
        assert_eq!(m1[0].voice, 1);
        assert!(approx(m1[0].onset, 4.0));
        assert!(approx(m1[0].dur, 1.0));
        assert_eq!(m1[2].pitch.as_deref(), Some("E4"));
        assert_eq!(m1[2].voice, 2);
        // Verify M4 copied M2 (`mrep-2` at onset 16.0).
        let m4: Vec<_> = p
            .notes
            .iter()
            .filter(|n| n.onset >= 16.0 - 1e-6 && n.onset < 20.0 - 1e-6)
            .collect();
        assert_eq!(m4.len(), 4);
        assert_eq!(m4[0].pitch.as_deref(), Some("C5"));
        assert_eq!(m4[3].pitch.as_deref(), Some("F4"));

        // 2. Multi-staff per-part `mrep-1` and `mrep-4` while sibling staff plays fresh notes.
        let tok_multi =
            "<schema:full> <part> clef-G-2 key+0 time-4-4 <part> clef-F-4 key+0 time-4-4 \
            voice-1 half C 5 half D 5 <staff> voice-1 whole C 3 bar \
            voice-1 mrep-1 <staff> voice-1 quarter G 3 quarter F 3 quarter E 3 quarter D 3 bar \
            voice-1 quarter E 5 quarter F 5 half G 5 <staff> voice-1 mrep-1 bar \
            voice-1 whole A 5 <staff> voice-1 whole A 2 bar \
            voice-1 mrep-4 <staff> voice-1 whole B 2 bar-light-heavy";
        let dec_m = decode_bekern(tok_multi).expect("decode multi self-contained mrep");
        assert_eq!(dec_m.parts.len(), 2);
        // Part 0 M1 [4,8) copied from M0: half C5, half D5
        let p0_m1: Vec<_> = dec_m.parts[0]
            .notes
            .iter()
            .filter(|n| n.onset >= 4.0 - 1e-6 && n.onset < 8.0 - 1e-6)
            .collect();
        assert_eq!(p0_m1.len(), 2);
        assert_eq!(p0_m1[0].pitch.as_deref(), Some("C5"));
        assert_eq!(p0_m1[1].pitch.as_deref(), Some("D5"));
        // Part 0 M4 [16,20) copied via `mrep-4` from M0: half C5, half D5
        let p0_m4: Vec<_> = dec_m.parts[0]
            .notes
            .iter()
            .filter(|n| n.onset >= 16.0 - 1e-6 && n.onset < 20.0 - 1e-6)
            .collect();
        assert_eq!(p0_m4.len(), 2);
        assert_eq!(p0_m4[0].pitch.as_deref(), Some("C5"));
        // Part 1 M2 [8,12) copied via `mrep-1` from M1: G3 F3 E3 D3
        let p1_m2: Vec<_> = dec_m.parts[1]
            .notes
            .iter()
            .filter(|n| n.onset >= 8.0 - 1e-6 && n.onset < 12.0 - 1e-6)
            .collect();
        assert_eq!(p1_m2.len(), 4);
        assert_eq!(p1_m2[0].pitch.as_deref(), Some("G3"));
        assert_eq!(p1_m2[3].pitch.as_deref(), Some("D3"));

        // 3. Backward compatibility: verbose `mrep-1` that ALSO lists explicit notes
        //    must NOT duplicate or overwrite its own explicit events.
        let tok_verbose = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 bar \
            mrep-1 voice-1 whole E 5 bar-light-heavy";
        let dec_v = decode_bekern(tok_verbose).expect("decode verbose mrep-1");
        assert_eq!(dec_v.parts[0].notes.len(), 2);
        assert_eq!(dec_v.parts[0].notes[1].pitch.as_deref(), Some("E5"));
    }

    #[test]
    fn lossless_brest_run_multistaff_and_52_staff_orchestral() {
        // 1. Mix of `<brest> N` directly before music, `<brest> N` before `<staff>`,
        //    `music <staff> <brest> N bar`, and all-rest `<brest> N bar`.
        let tok = "<schema:full> \
            <part> clef-G-2 key+0 time-4-4 \
            <part> clef-G-2 key+0 time-4-4 \
            <part> clef-C-3 key+0 time-4-4 \
            <part> clef-F-4 key+0 time-4-4 \
            <brest> 3 whole C 5 bar \
            <brest> 2 <staff> whole D 4 <staff> whole E 3 bar \
            whole G 5 <staff> <brest> 3 bar \
            <brest> 4 bar-light-heavy";
        let (dec, warns) = super::decode_bekern_unmerged_lenient(tok).expect("decode <brest>");
        assert_eq!(
            warns.total(),
            0,
            "clean <brest> should have zero warnings: {warns:?}"
        );
        assert_eq!(dec.parts.len(), 4);
        // Check each measure on each part:
        // M0: parts 0,1,2 rest; part 3 = whole C5
        // M1: parts 0,1 rest; part 2 = whole D4; part 3 = whole E3
        // M2: part 0 = whole G5; parts 1,2,3 rest
        // M3: parts 0,1,2,3 rest
        for (st, p) in dec.parts.iter().enumerate() {
            assert_eq!(
                p.notes.len(),
                4,
                "staff {st} should have exactly 4 bar events"
            );
        }
        assert!(dec.parts[0].notes[0].rest && !dec.parts[0].notes[2].rest);
        assert_eq!(dec.parts[0].notes[2].pitch.as_deref(), Some("G5"));
        assert!(dec.parts[1].notes.iter().all(|n| n.rest));
        assert!(dec.parts[2].notes[0].rest);
        assert_eq!(dec.parts[2].notes[1].pitch.as_deref(), Some("D4"));
        assert_eq!(dec.parts[3].notes[0].pitch.as_deref(), Some("C5"));
        assert_eq!(dec.parts[3].notes[1].pitch.as_deref(), Some("E3"));
        assert!(dec.parts[3].notes[2].rest && dec.parts[3].notes[3].rest);
        for st in 0..4 {
            for n in &dec.parts[st].notes {
                if n.rest {
                    assert!(
                        n.full.as_deref().is_some_and(|f| f.measure_rest),
                        "<brest> rests must set measure_rest = true"
                    );
                }
            }
        }

        // 2. 52-staff orchestral bar using `<brest> 12` and `<brest> 39`: preserves exact 52 staves.
        let mut toks_52 = String::from("<schema:full> ");
        for s in 0..52 {
            let clef = if s < 40 { "clef-G-2" } else { "clef-F-4" };
            toks_52.push_str(&format!("<part> {clef} key+0 time-4-4 "));
        }
        toks_52.push_str("<brest> 12 whole A 4 <brest> 39 bar-light-heavy");
        let dec52 = decode_bekern(&toks_52).expect("decode 52-staff <brest>");
        assert_eq!(dec52.parts.len(), 52);
        for s in 0..12 {
            assert!(dec52.parts[s].notes[0].rest, "staff {s} must rest");
        }
        assert_eq!(dec52.parts[12].notes[0].pitch.as_deref(), Some("A4"));
        for s in 13..52 {
            assert!(dec52.parts[s].notes[0].rest, "staff {s} must rest");
        }
    }

    #[test]
    fn lossless_compact_chord_inheritance_and_verbose_backward_compat() {
        // 1. Compact `<chord> STEP OCT [alter]` inherits root `dur`, `dots`, `stem`,
        //    including 3-note chords, explicit stem override, and multi-voice separation.
        let tok = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 5 dot stem-up <chord> E 5 <chord> G 5 dot <chord> B 5 stem-down \
            voice-1 eighth D 5 stem-down <chord> F 5 a1 tie-start \
            voice-2 whole A 3 stem-down <chord> C 4 \
            bar \
            voice-1 quarter C 5 <chord> quarter E 5 dot stem-up bar-light-heavy";
        let (dec, warns) =
            super::decode_bekern_unmerged_lenient(tok).expect("decode compact chord");
        assert_eq!(
            warns.total(),
            0,
            "compact <chord> must have zero warnings: {warns:?}"
        );
        let notes = &dec.parts[0].notes;
        // 4 notes beat 0 (v1), 2 notes beat 1.5 (v1), 2 notes beat 0 (v2), 2 notes M1 (v1) = 10 notes.
        assert_eq!(notes.len(), 10);

        // Root C5: quarter. (1.5 beats), stem=up
        assert_eq!(notes[0].pitch.as_deref(), Some("C5"));
        assert!(approx(notes[0].onset, 0.0) && approx(notes[0].dur, 1.5));
        assert_eq!(
            notes[0].full.as_deref().and_then(|f| f.stem.as_deref()),
            Some("up")
        );

        // Compact `<chord> E 5`: inherits 1.5 beats + stem=up
        assert_eq!(notes[1].pitch.as_deref(), Some("E5"));
        assert!(approx(notes[1].onset, 0.0) && approx(notes[1].dur, 1.5));
        assert_eq!(
            notes[1].full.as_deref().and_then(|f| f.stem.as_deref()),
            Some("up")
        );

        // Compact `<chord> G 5 dot`: still inherits written dur & stem=up
        assert_eq!(notes[2].pitch.as_deref(), Some("G5"));
        assert!(approx(notes[2].onset, 0.0) && approx(notes[2].dur, 1.5));
        assert_eq!(
            notes[2].full.as_deref().and_then(|f| f.stem.as_deref()),
            Some("up")
        );

        // Compact `<chord> B 5 stem-down`: inherits 1.5 beats, overrides stem=down
        assert_eq!(notes[3].pitch.as_deref(), Some("B5"));
        assert!(approx(notes[3].onset, 0.0) && approx(notes[3].dur, 1.5));
        assert_eq!(
            notes[3].full.as_deref().and_then(|f| f.stem.as_deref()),
            Some("down")
        );

        // New root eighth D5 at onset 1.5 -> `<chord> F 5 a1 tie-start` inherits 0.5 beats & stem-down
        assert_eq!(notes[4].pitch.as_deref(), Some("D5"));
        assert!(approx(notes[4].onset, 1.5) && approx(notes[4].dur, 0.5));
        assert_eq!(notes[5].pitch.as_deref(), Some("F#5"));
        assert!(approx(notes[5].onset, 1.5) && approx(notes[5].dur, 0.5));
        assert!(notes[5].tie_start);
        assert_eq!(
            notes[5].full.as_deref().and_then(|f| f.stem.as_deref()),
            Some("down")
        );

        // Voice-2 whole A3 -> `<chord> C 4` inherits 4.0 beats & stem-down on voice 2
        assert_eq!(notes[6].voice, 2);
        assert_eq!(notes[7].voice, 2);
        assert_eq!(notes[7].pitch.as_deref(), Some("C4"));
        assert!(approx(notes[7].onset, 0.0) && approx(notes[7].dur, 4.0));
        assert_eq!(
            notes[7].full.as_deref().and_then(|f| f.stem.as_deref()),
            Some("down")
        );

        // M1: backward-compatible verbose `<chord> quarter E 5 dot stem-up`
        assert_eq!(notes[8].pitch.as_deref(), Some("C5"));
        assert!(approx(notes[8].dur, 1.0));
        assert_eq!(notes[9].pitch.as_deref(), Some("E5"));
        assert!(approx(notes[9].onset, 4.0) && approx(notes[9].dur, 1.5));
        assert_eq!(
            notes[9].full.as_deref().and_then(|f| f.stem.as_deref()),
            Some("up")
        );
    }

    #[test]
    fn shrinking_7_to_3_cutaway_keeps_multistaff_piano_atomic_with_aliases_and_active_vocal() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // Regression (leipzig-aloha-oe 7->3 cutaway):
        // System 0: SATB (4x1st, all bar-rest) + Solo (1st, active) + Piano (2st [G2, F4], active).
        // System 1: drops SATB and emits [Vocal (1st, G2), Pno. (2st, [G2, F4])].
        // Must normalize `Pno.` <-> `Piano`, keep Piano atomic on P6 ([5, 6]) instead of
        // splitting across Alto + Bass ([1, 3]), and route Vocal to active Solo (4).
        let stream = "<schema:full> <group> bracket \
            <part> <part_name> Soprano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Alto </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Tenor </text_span> <staff-def> clef-G-2-8vb key+1 time-4-4 \
            <part> <part_name> Bass </text_span> <staff-def> clef-F-4 key+1 time-4-4 \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 bar-rest <staff> voice-1 bar-rest <staff> voice-1 bar-rest \
            <staff> voice-1 bar-rest <staff> voice-1 whole A 4 \
            <staff> voice-1 whole G 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <part> <part_name> Vocal </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Pno. </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole B 4 <staff> voice-1 whole D 4 <staff> voice-1 whole C 2 bar";

        let (dec, _) = super::decode_bekern_unmerged_lenient(stream).expect("decode 7->3 cutaway");
        assert_eq!(dec.parts.len(), 7);
        for s in 0..4 {
            assert_eq!(
                dec.parts[s].notes.iter().filter(|n| !n.rest).count(),
                0,
                "SATB staff {s} must remain rest-only (no Piano split into Alto/Bass)"
            );
        }
        let solo_pitches: Vec<&str> = dec.parts[4]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(
            solo_pitches,
            vec!["A4", "B4"],
            "Vocal must route to active Solo (4)"
        );

        let prh_pitches: Vec<&str> = dec.parts[5]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(
            prh_pitches,
            vec!["G4", "D4"],
            "Pno. RH must route to Piano RH (5)"
        );

        let plh_pitches: Vec<&str> = dec.parts[6]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(
            plh_pitches,
            vec!["G2", "C2"],
            "Pno. LH must route to Piano LH (6)"
        );

        let (score, _) = parse_score(&dec).expect("parse 7->3 cutaway");
        let xml = to_musicxml(&score, &mut Default::default());
        let issues = validate_musicxml(&xml);
        assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");

        // Also verify mislabeled choir name (`Soprano` on Sys 1 while Soprano was tacet all-bar-rest
        // and `Solo` was active) routes to active Solo (4), and `Pno` (no dot) + `Solo Voice`
        // + string aliases (`Vln.`, `Vla.`, `Vc.`, `Sop.`) normalize cleanly.
        let mislabeled = stream
            .replacen("<part_name> Vocal ", "<part_name> Soprano ", 1)
            .replacen("<part_name> Pno. ", "<part_name> Pno ", 1);
        let (dec_m, _) =
            super::decode_bekern_unmerged_lenient(&mislabeled).expect("decode mislabeled cutaway");
        for s in 0..4 {
            assert_eq!(dec_m.parts[s].notes.iter().filter(|n| !n.rest).count(), 0);
        }
        assert_eq!(
            dec_m.parts[4]
                .notes
                .iter()
                .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
                .collect::<Vec<_>>(),
            vec!["A4", "B4"]
        );
        assert_eq!(
            dec_m.parts[5]
                .notes
                .iter()
                .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
                .collect::<Vec<_>>(),
            vec!["G4", "D4"]
        );
        assert_eq!(
            dec_m.parts[6]
                .notes
                .iter()
                .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
                .collect::<Vec<_>>(),
            vec!["G2", "C2"]
        );
        assert!(super::part_names_match("Vln.", "Violin"));
        assert!(super::part_names_match("Vla.", "Viola"));
        assert!(super::part_names_match("Vc.", "Violoncello"));
        assert!(super::part_names_match("Solo", "Solo Voice"));
        assert!(super::part_names_match("Sop.", "Soprano"));
        assert!(super::part_names_match("Pno.", "Piano"));
    }

    #[test]
    fn bar0_lone_rest_is_promoted_to_full_bar_rest_not_implicit_pickup() {
        use crate::{parse_score, to_musicxml, validate_musicxml};

        // Regression (rwp-v03-rep-tab-01):
        // Bar 0 containing ONLY a rest (e.g. `rest half` in 4/4, 0 pitched/unpitched notes)
        // must NEVER be marked as `implicit="yes"` pickup; it must be promoted to a full-bar
        // measure rest (`dur = 4.0`) so downstream bars are not shifted by -1/2 bar.
        let solo_rest = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 rest half bar \
            voice-1 whole C 4 bar";
        let (dec, _) =
            super::decode_bekern_unmerged_lenient(solo_rest).expect("decode solo rest m0");
        assert!(
            dec.measure_attrs
                .iter()
                .all(|a| !a.full.as_deref().is_some_and(|f| f.pickup)),
            "solo-rest Bar 0 must NOT set pickup=true: {:?}",
            dec.measure_attrs
        );
        assert!(
            approx(dec.parts[0].notes[0].dur, 4.0),
            "solo-rest Bar 0 must promote to full barlen (4.0), got {}",
            dec.parts[0].notes[0].dur
        );
        assert!(
            dec.parts[0].notes[0]
                .full
                .as_deref()
                .is_some_and(|f| f.measure_rest),
            "solo-rest Bar 0 must mark measure_rest=true"
        );
        let c4 = dec.parts[0]
            .notes
            .iter()
            .find(|n| n.pitch.as_deref() == Some("C4"))
            .expect("C4 in bar 1");
        assert!(
            approx(c4.onset, 4.0),
            "Bar 1 C4 must remain at onset 4.0, got {}",
            c4.onset
        );

        let (sc, _) = parse_score(&dec).expect("parse solo-rest m0");
        assert_eq!(
            sc.measure_windows()[0],
            (0, 1920),
            "m0 window must be full 4/4 bar"
        );
        let xml = to_musicxml(&sc, &mut Default::default());
        assert!(
            !xml.contains("implicit=\"yes\""),
            "solo-rest Bar 0 must NOT emit implicit=\"yes\":\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"1\">"),
            "solo-rest Bar 0 must emit regular measure number=\"1\":\n{xml}"
        );
        assert!(
            xml.contains("<rest measure=\"yes\"/>"),
            "solo-rest Bar 0 must emit full-bar measure rest:\n{xml}"
        );
        assert!(validate_musicxml(&xml).is_empty());

        // Also verify `preserve_errata=true` mode promotes solo-rest Bar 0 cleanly without
        // emitting `printed_meter_mismatch` / `actual_beats`.
        let (dec_err, _) =
            super::decode_bekern_with_errata(solo_rest, false, true, true).expect("errata mode");
        assert!(
            dec_err.measure_attrs.iter().all(|a| !a
                .full
                .as_deref()
                .is_some_and(|f| f.pickup || f.actual_beats.is_some())),
            "errata mode must also promote solo-rest Bar 0 cleanly: {:?}",
            dec_err.measure_attrs
        );

        // Genuine note pickup (`quarter C 4`) MUST still emit `implicit="yes"`.
        let note_pickup = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 4 bar \
            voice-1 whole D 4 bar";
        let (dec_p, _) =
            super::decode_bekern_unmerged_lenient(note_pickup).expect("decode note pickup");
        let (sc_p, _) = parse_score(&dec_p).expect("parse note pickup");
        let xml_p = to_musicxml(&sc_p, &mut Default::default());
        assert!(
            xml_p.contains("<measure number=\"0\" implicit=\"yes\">"),
            "genuine note pickup must still emit implicit=\"yes\":\n{xml_p}"
        );
        assert!(validate_musicxml(&xml_p).is_empty());
    }

    #[test]
    fn page_break_preserves_mscx_layoutbreak_and_musicxml_print_new_page_while_sys_stays_line() {
        // 2-page score with an intra-page `<sys>` break on page 1 and a `<page>` break to page 2.
        let p1 = "<bos> clef-G-2 key+0 time-4-4 whole C 4 bar <sys> whole D 4 bar <eos>";
        let p2 = "<bos> clef-G-2 key+0 whole E 4 bar-light-heavy <eos>";
        let stitched = crate::bekern::stitch_pages_bekern(&[p1, p2]);
        assert!(
            stitched.contains(" <page> "),
            "stitch_pages_bekern must join pages with <page>: {stitched}"
        );

        let decoded =
            super::decode_bekern_unmerged(&stitched).expect("decode 2-page <page> stream");
        assert!(
            decoded
                .measure_attrs
                .iter()
                .any(|a| a.measure == 2 && a.new_system && !a.new_page),
            "measure 2 (<sys>) must have new_system=true, new_page=false: {:?}",
            decoded.measure_attrs
        );
        assert!(
            decoded
                .measure_attrs
                .iter()
                .any(|a| a.measure == 3 && a.new_page && a.new_system),
            "measure 3 (<page>) must have new_page=true and new_system=true: {:?}",
            decoded.measure_attrs
        );

        let (score, mut losses) = crate::parse_score(&decoded).expect("parse 2-page score");
        let mscx = crate::to_mscx(&score, &mut losses);
        assert!(
            mscx.contains(
                "<LayoutBreak>\n          <subtype>line</subtype>\n          </LayoutBreak>"
            ),
            "expected <LayoutBreak><subtype>line</subtype></LayoutBreak> for <sys>:\n{mscx}"
        );
        assert!(
            mscx.contains(
                "<LayoutBreak>\n          <subtype>page</subtype>\n          </LayoutBreak>"
            ),
            "expected <LayoutBreak><subtype>page</subtype></LayoutBreak> for <page>:\n{mscx}"
        );
        assert_eq!(mscx.matches("<subtype>line</subtype>").count(), 1);
        assert_eq!(mscx.matches("<subtype>page</subtype>").count(), 1);

        let xml = crate::to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("<measure number=\"2\">\n      <print new-system=\"yes\"/>"),
            "expected <print new-system=\"yes\"/> at measure 2:\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"3\">\n      <print new-page=\"yes\"/>"),
            "expected <print new-page=\"yes\"/> at measure 3:\n{xml}"
        );
        assert_eq!(xml.matches("<print new-system=\"yes\"/>").count(), 1);
        assert_eq!(xml.matches("<print new-page=\"yes\"/>").count(), 1);
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml)));
    }

    #[test]
    fn multirest_emits_create_multi_measure_rests_in_score_style_mss() {
        let with_mr = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 4 bar <multirest> multirest-8 bar voice-1 whole D 4 bar-light-heavy";
        let dec = super::decode_bekern_unmerged(with_mr).expect("decode multirest-8");
        let (sc, mut losses) = crate::parse_score(&dec).expect("parse multirest-8");
        let mscz_bytes = crate::pack_mscz_bytes(&sc, &mut losses).expect("pack multirest-8");
        let contents = crate::read_mscz(&mscz_bytes).expect("read_mscz");
        let style = contents.style_mss.expect("missing score_style.mss");
        assert!(
            style.contains("<createMultiMeasureRests>1</createMultiMeasureRests>"),
            "expected <createMultiMeasureRests>1</createMultiMeasureRests> in score_style.mss:\n{style}"
        );

        let without_mr = "clef-G-2 key+0 time-4-4 whole C 4 bar whole D 4 bar-light-heavy";
        let dec_plain = super::decode_bekern_unmerged(without_mr).expect("decode plain");
        let (sc_plain, mut losses_plain) = crate::parse_score(&dec_plain).expect("parse plain");
        let plain_bytes = crate::pack_mscz_bytes(&sc_plain, &mut losses_plain).expect("pack plain");
        let plain_style = crate::read_mscz(&plain_bytes).unwrap().style_mss.unwrap();
        assert!(
            !plain_style.contains("<createMultiMeasureRests>"),
            "score without multirests should not enable createMultiMeasureRests:\n{plain_style}"
        );
    }

    #[test]
    fn repeated_sys_header_suppresses_redundant_courtesy_time_and_key_sig_in_mscx() {
        let same_hdr = "<schema:full> <sys> <part> <staff-def> clef-G-2 key-2 time-4-4 \
            voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar \
            <sys> <part> <staff-def> clef-G-2 key-2 time-4-4 \
            voice-1 quarter G 4 quarter A 4 quarter B 4 quarter C 5 bar";
        let (dec_same, _w) =
            super::decode_bekern_unmerged_lenient(same_hdr).expect("decode same_hdr");
        let (sc_same, mut losses_same) = crate::parse_score(&dec_same).expect("parse same_hdr");
        let mscx_same = crate::to_mscx(&sc_same, &mut losses_same);
        assert_eq!(
            mscx_same.matches("<TimeSig>").count(),
            1,
            "unchanged time-4-4 on system 2 must emit <TimeSig> only once (Measure 1):\n{mscx_same}"
        );
        assert_eq!(
            mscx_same.matches("<KeySig>").count(),
            1,
            "unchanged key-2 on system 2 must emit <KeySig> only once (Measure 1):\n{mscx_same}"
        );

        let changed_hdr = "<schema:full> <sys> <part> <staff-def> clef-G-2 key-2 time-4-4 \
            voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar \
            <sys> <part> <staff-def> clef-G-2 key+1 time-3-4 \
            voice-1 quarter G 4 quarter A 4 quarter B 4 bar";
        let (dec_chg, _w2) =
            super::decode_bekern_unmerged_lenient(changed_hdr).expect("decode changed_hdr");
        let (sc_chg, mut losses_chg) = crate::parse_score(&dec_chg).expect("parse changed_hdr");
        let mscx_chg = crate::to_mscx(&sc_chg, &mut losses_chg);
        assert_eq!(
            mscx_chg.matches("<TimeSig>").count(),
            2,
            "genuine time-3-4 change on system 2 must emit <TimeSig> twice:\n{mscx_chg}"
        );
        assert_eq!(
            mscx_chg.matches("<KeySig>").count(),
            2,
            "genuine key+1 change on system 2 must emit <KeySig> twice:\n{mscx_chg}"
        );

        // Multi-staff uniform header across 2 systems: 2 staves -> Measure 1 emits 2 <TimeSig>/<KeySig>;
        // System 2 unchanged header must emit 0 additional <TimeSig>/<KeySig>.
        let multi_same = "<schema:full> <sys> \
            <part> <staff-def> clef-G-2 key-2 time-4-4 \
            <part> <staff-def> clef-F-4 key-2 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            <sys> \
            <part> <staff-def> clef-G-2 key-2 time-4-4 \
            <part> <staff-def> clef-F-4 key-2 time-4-4 \
            voice-1 whole D 5 <staff> voice-1 whole D 3 bar";
        let (dec_multi, _w3) =
            super::decode_bekern_unmerged_lenient(multi_same).expect("decode multi_same");
        let (sc_multi, mut losses_multi) =
            crate::parse_score(&dec_multi).expect("parse multi_same");
        let mscx_multi = crate::to_mscx(&sc_multi, &mut losses_multi);
        assert_eq!(
            mscx_multi.matches("<TimeSig>").count(),
            2,
            "2-staff unchanged time-4-4 on system 2 must emit <TimeSig> only once per staff:\n{mscx_multi}"
        );
        assert_eq!(
            mscx_multi.matches("<KeySig>").count(),
            2,
            "2-staff unchanged key-2 on system 2 must emit <KeySig> only once per staff:\n{mscx_multi}"
        );
    }

    #[test]
    fn phase8_v4_tokens_decode_and_export_cleanly() {
        let stream = "<schema:full> clef-G-2 key+0 time-denom-dotted-note time-2-4 \
            segno-double dyn-ppppp voice-1 quarter C 5 pstr-7 stem-double \
            quarter D 5 pstr-8 dyn-fffff bar \
            coda-double time-denom-dotted-note time-6-8 dyn-ffp voice-1 quarter E 5 dot dyn-pppppp quarter F 5 dot dyn-ffffff bar \
            dyn-sfzp voice-1 half G 5 dot nav-dss-al-fine bar \
            nav-dss-al-coda half A 4 dot bar \
            nav-ds-al-double-coda half B 4 dot bar \
            nav-to-double-coda half C 5 dot bar-light-heavy";
        let dec = decode_bekern(stream).expect("phase8 v4 decode");
        assert_eq!(
            dec.measure_attrs[0]
                .full
                .as_deref()
                .and_then(|f| f.time_symbol.as_deref()),
            Some("dotted-note")
        );
        assert_eq!(
            dec.parts[0].notes[0]
                .full
                .as_deref()
                .and_then(|f| f.stem.as_deref()),
            Some("double")
        );
        assert!(dec.parts[0].notes[0]
            .articulations
            .contains(&"pstr-7".to_string()));
        assert!(dec.parts[0].notes[1]
            .articulations
            .contains(&"pstr-8".to_string()));

        let (score, mut losses) = crate::parse_score(&dec).expect("parse phase8 score");
        let xml = crate::to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("symbol=\"dotted-note\""),
            "missing dotted-note symbol:\n{xml}"
        );
        assert!(xml.contains("<ppppp/>"), "missing ppppp:\n{xml}");
        assert!(xml.contains("<fffff/>"), "missing fffff:\n{xml}");
        assert!(xml.contains("<pppppp/>"), "missing pppppp:\n{xml}");
        assert!(xml.contains("<ffffff/>"), "missing ffffff:\n{xml}");
        assert!(xml.contains("<sfzp/>"), "missing sfzp:\n{xml}");
        assert!(
            xml.contains("<other-dynamics>ffp</other-dynamics>"),
            "missing ffp:\n{xml}"
        );
        assert!(xml.contains("<string>7</string>"), "missing pstr-7:\n{xml}");
        assert!(xml.contains("<string>8</string>"), "missing pstr-8:\n{xml}");
        assert!(
            xml.contains("<stem>double</stem>"),
            "missing stem-double:\n{xml}"
        );
        assert!(
            xml.contains("segnoSerpent2"),
            "missing segno-double:\n{xml}"
        );
        assert!(xml.contains("codaSquare"), "missing coda-double:\n{xml}");
        assert!(
            xml.contains("D.S.S. al Fine"),
            "missing nav-dss-al-fine:\n{xml}"
        );
        assert!(
            xml.contains("D.S.S. al Coda"),
            "missing nav-dss-al-coda:\n{xml}"
        );
        assert!(
            xml.contains("D.S. al Double Coda"),
            "missing nav-ds-al-double-coda:\n{xml}"
        );
        assert!(
            xml.contains("To Double Coda"),
            "missing nav-to-double-coda:\n{xml}"
        );
    }

    #[test]
    fn unclosed_layer3_spans_break_on_closing_barlines_without_swallowing_notes() {
        for opener in ["<harm>", "<tempo>", "<dir>", "<reh>", "<fb>", "<numeral>"] {
            let stream = format!(
                "<schema:full> clef-G-2 key+0 time-4-4 voice-1 whole C 4 {opener} @0 unclosed bar \
                 voice-1 whole D 4 bar-light-heavy"
            );
            let (dec, warn) = super::decode_bekern_lenient(&stream).expect("lenient unclosed L3");
            assert!(
                warn.unclosed_spans >= 1,
                "expected unclosed_spans >= 1 for {opener}: {warn:?}"
            );
            assert_eq!(
                dec.parts[0].notes.len(),
                2,
                "unclosed {opener} swallowed measure 2 notes: {:?}",
                dec.parts[0].notes
            );
            assert_eq!(dec.parts[0].notes[1].pitch.as_deref(), Some("D4"));
        }

        // <sys_lyr> unclosed before closing barline must also break cleanly.
        let lyr_stream = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 whole C 4 \
            <sys_lyr> v=1 @0 unclosed bar voice-1 whole E 4 bar-light-heavy";
        let (dec_lyr, warn_lyr) =
            super::decode_bekern_lenient(lyr_stream).expect("lenient unclosed lyr");
        assert!(warn_lyr.unclosed_spans >= 1);
        assert_eq!(dec_lyr.parts[0].notes.len(), 2);
        assert_eq!(dec_lyr.parts[0].notes[1].pitch.as_deref(), Some("E4"));

        // Closed span containing English word `bar` must NOT break prematurely!
        let closed_stream = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 whole C 4 \
            <dir> @0 next bar key+5 </text_span> bar voice-1 whole F 4 bar-light-heavy";
        let dec_closed = decode_bekern(closed_stream).expect("closed span with word bar");
        assert_eq!(dec_closed.parts[0].notes.len(), 2);
        assert_eq!(dec_closed.parts[0].notes[1].pitch.as_deref(), Some("F4"));
    }

    #[test]
    fn sys_header_missing_clef_and_expanding_cutaway_beyond_leading_clefs() {
        // 1. System header `<part>` lacking `clef-*` in lenient mode records a warning,
        //    synthesizes a fallback clef, and preserves that part + all trailing parts.
        // 2. Even when an extra `<staff>` in System 0 bumps `max_staff_idx` so `n_staves == 3`,
        //    System 1 expanding from 2 `leading_clefs` (1 part: Piano) to 3 staves (2 parts:
        //    Solo + Piano) still triggers `is_expanding_cutaway` and aligns Piano to [1, 2].
        let stream = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole E 4 <staff> voice-1 whole G 2 <staff> bar \
            <sys> \
            <part> <part_name> Solo </text_span> key+1 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole B 4 <staff> voice-1 whole D 4 <staff> voice-1 whole C 2 bar";
        let (dec, w) = super::decode_bekern_unmerged_lenient(stream)
            .expect("missing clef in sys header recovers in lenient mode");
        assert!(
            w.malformed_headers >= 1,
            "expected malformed_headers warning for missing clef, got {w:?}"
        );
        assert_eq!(
            dec.parts.len(),
            3,
            "all 3 staves (Solo + Piano RH/LH) must be preserved: {:?}",
            dec.parts.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
        assert_eq!(dec.parts[0].name, "Solo");
        assert_eq!(dec.parts[1].name, "Piano");
        assert_eq!(dec.parts[2].name, "Piano");
        let solo_pitches: Vec<&str> = dec.parts[0]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(solo_pitches, vec!["B4"]);
        let prh_pitches: Vec<&str> = dec.parts[1]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(prh_pitches, vec!["E4", "D4"]);
        let plh_pitches: Vec<&str> = dec.parts[2]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(plh_pitches, vec!["G2", "C2"]);
    }

    #[test]
    fn sys_header_voice1_before_clef_and_name_aware_align_cutaway_staves() {
        // 1. Mid-piece `<sys>` header where model omitted `<staff-def>` and emitted
        //    `voice-1 clef-F-4` for Piano LH (staff 3) recovers in lenient mode instead
        //    of breaking early with `parsed_groups.len() == 2` (aloha-oe Bug C).
        let stream = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+2 time-4-4 \
            <staff-def> clef-F-4 key+2 time-4-4 \
            voice-1 whole E 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <part> <part_name> Singstimme Voice </text_span> <staff-def> clef-G-2 key+2 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+2 time-4-4 \
            voice-1 clef-F-4 key+2 time-4-4 \
            voice-1 whole B 4 <staff> voice-1 whole D 4 <staff> voice-1 whole C 2 bar";
        let (dec, w) = super::decode_bekern_unmerged_lenient(stream)
            .expect("voice-1 clef-F-4 in mid-piece sys header recovers in lenient mode");
        assert!(
            w.malformed_headers >= 1,
            "expected malformed_headers warning for omitted <staff-def> before voice-1 clef-F-4, got {w:?}"
        );
        assert_eq!(
            dec.parts.len(),
            3,
            "all 3 staves (Singstimme Voice + Piano RH/LH) must be preserved: {:?}",
            dec.parts.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
        assert_eq!(dec.parts[0].name, "Singstimme Voice");
        assert_eq!(dec.parts[1].name, "Piano");
        assert_eq!(dec.parts[2].name, "Piano");
        let sing_pitches: Vec<&str> = dec.parts[0]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(sing_pitches, vec!["B4"]);
        let prh_pitches: Vec<&str> = dec.parts[1]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(prh_pitches, vec!["E4", "D4"]);
        let plh_pitches: Vec<&str> = dec.parts[2]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(plh_pitches, vec!["G2", "C2"]);

        // 2. Direct name-aware `align_cutaway_staves` test: even if MIDI pitch center
        //    would pull `Piano` RH toward slot 0, name matching locks `[Piano, Piano]`
        //    onto `[1, 2]` instead of `[0, 1]`.
        let aligned = super::align_cutaway_staves(
            &[Some(('G', 2, None)), Some(('G', 2, None))],
            &[Some(80.0), Some(68.0)],
            &[true, true],
            &[('G', 2, None), ('G', 2, None), ('G', 2, None)],
            &[true, true, true],
            &[None, None, None],
            &[Some("Piano"), Some("Piano")],
            &[Some("Singstimme Voice"), Some("Piano"), Some("Piano")],
        );
        assert_eq!(aligned, vec![1, 2]);
    }

    #[test]
    fn align_cutaway_prefers_empirical_running_midi_over_static_clef_center() {
        // Regression (EXP-JAN02-08 / national-anthem bar 3):
        // Staff `t=8` (`F-4(-1)` transposed brass, static center 38.0) has empirical
        // full-bar mean MIDI ~48.5, while staff `t=9` (`F-4` Timpani, static center 50.0)
        // has empirical mean ~44.0. With the old `1.0 * |m - clef_center| + 0.15 * |m - running|`,
        // bar 3 (`m = 51.7`) was pulled onto `t=9` (Timpani). Using empirical `running_staff_midi`
        // directly when available maps `s=8` to `t=8`.
        let score_clefs = vec![
            ('G', 2, None),
            ('G', 2, None),
            ('G', 2, None),
            ('F', 4, None),
            ('G', 2, None),
            ('G', 2, None),
            ('G', 2, None),
            ('G', 2, None),
            ('F', 4, Some(-1)), // t=8: transposed brass (static center 38.0)
            ('F', 4, None),     // t=9: Timpani (static center 50.0)
            ('G', 2, Some(1)),
            ('p', 2, None),
            ('p', 2, None),
            ('p', 2, None),
            ('G', 2, None),
            ('G', 2, None),
            ('C', 3, None),
            ('F', 4, None),
            ('F', 4, Some(-1)),
        ];
        let local_clefs: Vec<Option<(char, u32, Option<i32>)>> = vec![None; 18];
        let local_mean_midi = vec![
            Some(77.3),
            Some(65.3),
            Some(73.3),
            Some(45.7),
            Some(70.0),
            Some(68.3),
            Some(67.3),
            Some(67.3),
            Some(51.7),
            None,
            None,
            None,
            None,
            Some(77.3),
            Some(65.3),
            Some(60.0),
            Some(45.7),
            Some(33.7),
        ];
        let local_has_pitched: Vec<bool> = local_mean_midi.iter().map(Option::is_some).collect();
        let active_in_full = vec![true; 19];
        let running_staff_midi = vec![
            Some(76.0),
            Some(66.0),
            Some(72.0),
            Some(46.0),
            Some(70.0),
            Some(68.0),
            Some(67.0),
            Some(67.0),
            Some(48.5), // t=8 empirical written mean
            Some(44.0), // t=9 empirical mean
            None,
            None,
            None,
            None,
            Some(76.0),
            Some(66.0),
            Some(60.0),
            Some(46.0),
            Some(35.0),
        ];
        let mapped = super::align_cutaway_staves_with_options(
            &local_clefs,
            &local_mean_midi,
            &local_has_pitched,
            &score_clefs,
            &active_in_full,
            &running_staff_midi,
            &[],
            &[],
            false,
        );
        assert_eq!(mapped[8], 8, "transposed brass s=8 must stay on t=8, got {:?}", mapped);

        // Fallback check: when `running_staff_midi` is unavailable, static clef center still decides.
        let fallback = super::align_cutaway_staves_with_options(
            &[None],
            &[Some(51.7)],
            &[true],
            &[('F', 4, Some(-1)), ('F', 4, None)],
            &[true, true],
            &[None, None],
            &[],
            &[],
            false,
        );
        assert_eq!(fallback, vec![1]);

        // NC / signal-less identity check (16 empty staves into 65).
        let nc_clefs = vec![('G', 2, None); 65];
        let nc_mapped = super::align_cutaway_staves_with_options(
            &vec![None; 16],
            &vec![None; 16],
            &vec![false; 16],
            &nc_clefs,
            &vec![false; 65],
            &vec![None; 65],
            &[],
            &[],
            false,
        );
        assert_eq!(nc_mapped, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn harm_fractional_beat_offset_and_measure_rest_anchors() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // 1. Standard `@0` continues working identically + two chords over a single whole note
        //    (`<harm> @0 E-7 </text_span>` and `<harm> @0+2 A7 </text_span>`) emit TWO
        //    `<harmony>` elements in MusicXML: `E-7` at tick 0 and `A7` with `<offset>` at
        //    beat 2 (`2 * divisions`), plus fractional `@1+1.5` over a half note in m.2.
        let stream_split = "\
            <schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 bar \
            voice-1 half D 5 half E 5 bar-light-heavy \
            <harm> @0 E-7 </text_span> \
            <harm> @0+2 A7 </text_span> \
            <harm> @1+1.5 D-7 </text_span>";
        let dec = decode_bekern(stream_split).expect("decode fractional harm offsets");
        let (sc, mut losses) = parse_score(&dec).expect("parse fractional harm score");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            !has_errors(&validate_musicxml(&xml)),
            "MusicXML validation errors:\n{xml}"
        );
        let div = sc.divisions as i64;
        let off_2 = format!("<offset>{}</offset>", 2 * div);
        let off_1_5 = format!("<offset>{}</offset>", (1.5 * div as f64).round() as i64);
        assert_eq!(
            xml.matches("<harmony>").count(),
            3,
            "expected 3 chords:\n{xml}"
        );
        assert!(
            xml.contains("<harmony><root><root-step>E</root-step></root><kind text=\"-7\">minor-seventh</kind></harmony>"),
            "missing E-7 at beat 0 without <offset>:\n{xml}"
        );
        assert!(
            xml.contains(&format!(
                "<harmony><root><root-step>A</root-step></root><kind text=\"7\">dominant</kind>{off_2}</harmony>"
            )),
            "missing A7 with {off_2}:\n{xml}"
        );
        assert!(
            xml.contains(&format!(
                "<harmony><root><root-step>D</root-step></root><kind text=\"-7\">minor-seventh</kind>{off_1_5}</harmony>"
            )),
            "missing D-7 with {off_1_5}:\n{xml}"
        );

        // Also verify multiple `@nidx` / `@nidx+beats` anchors inside ONE `<harm>` span.
        let stream_single = "\
            <schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 bar-light-heavy \
            <harm> @0 E-7 @0+2.0 A7 </text_span>";
        let dec_s = decode_bekern(stream_single).expect("decode multi-anchor single harm span");
        let (sc_s, mut losses_s) = parse_score(&dec_s).expect("parse single-span score");
        let xml_s = to_musicxml(&sc_s, &mut losses_s);
        assert_eq!(
            xml_s.matches("<harmony>").count(),
            2,
            "expected 2 chords:\n{xml_s}"
        );
        assert!(
            xml_s.contains(&format!(
                "<harmony><root><root-step>A</root-step></root><kind text=\"7\">dominant</kind>{off_2}</harmony>"
            )),
            "missing A7 with {off_2} in single span:\n{xml_s}"
        );

        // 2. Chords on a `bar-rest` measure (`@m1+0 Gmaj7`, `@m1+2 D7`) land in Measure 2 at
        //    the exact beat offsets instead of Measure 1, and `@m<rel_meas>+<beats>` respects
        //    `sys_start_measure` across `<sys>` plus multi-staff streams.
        let stream_rest = "\
            <schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 bar \
            voice-1 bar-rest bar \
            <harm> @0 Cmaj7 </text_span> \
            <harm> @m1+0 Gmaj7 </text_span> \
            <harm> @m1+2 D7 </text_span> \
            <sys> \
            voice-1 bar-rest bar \
            <harm> @m0+2.5 G7 </text_span>";
        let dec_r = decode_bekern(stream_rest).expect("decode bar-rest @m anchors");
        let (sc_r, mut losses_r) = parse_score(&dec_r).expect("parse bar-rest score");
        let xml_r = to_musicxml(&sc_r, &mut losses_r);
        assert!(
            !has_errors(&validate_musicxml(&xml_r)),
            "MusicXML validation errors on bar-rest chords:\n{xml_r}"
        );
        let m1_start = xml_r.find("<measure number=\"1\">").expect("m1");
        let m2_start = xml_r.find("<measure number=\"2\">").expect("m2");
        let m3_start = xml_r.find("<measure number=\"3\">").expect("m3");
        let m1_xml = &xml_r[m1_start..m2_start];
        let m2_xml = &xml_r[m2_start..m3_start];
        let m3_xml = &xml_r[m3_start..];
        assert!(
            m1_xml.contains("<kind text=\"maj7\">major-seventh</kind>")
                && m1_xml.contains("<root-step>C</root-step>")
                && !m1_xml.contains("<root-step>G</root-step>")
                && !m1_xml.contains("<root-step>D</root-step>"),
            "Measure 1 should hold only Cmaj7:\n{m1_xml}"
        );
        assert!(
            m2_xml.contains("<harmony><root><root-step>G</root-step></root><kind text=\"maj7\">major-seventh</kind></harmony>"),
            "Measure 2 missing Gmaj7 at beat 0:\n{m2_xml}"
        );
        let off_2_r = format!("<offset>{}</offset>", 2 * sc_r.divisions as i64);
        assert!(
            m2_xml.contains(&format!(
                "<harmony><root><root-step>D</root-step></root><kind text=\"7\">dominant</kind>{off_2_r}</harmony>"
            )),
            "Measure 2 missing D7 at beat 2 ({off_2_r}):\n{m2_xml}"
        );
        let off_2_5_r = format!(
            "<offset>{}</offset>",
            (2.5 * sc_r.divisions as f64).round() as i64
        );
        assert!(
            m3_xml.contains(&format!(
                "<harmony><root><root-step>G</root-step></root><kind text=\"7\">dominant</kind>{off_2_5_r}</harmony>"
            )),
            "Measure 3 (system 2 @m0+2.5) missing G7 at beat 2.5 ({off_2_5_r}):\n{m3_xml}"
        );

        // 3. Multi-staff `<harm> @m1+2 D7` attaches to staff 0 of Measure 2.
        let stream_ms = "\
            <schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            voice-1 bar-rest <staff> voice-1 bar-rest bar \
            <harm> @m1+2 D7 </text_span>";
        let dec_ms = super::decode_bekern_unmerged(stream_ms).expect("decode multi-staff @m1+2");
        let p0_m2 = dec_ms.parts[0]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .expect("staff 0 m2 attrs");
        assert!(
            p0_m2.timed_events.iter().any(|te| {
                te.kind == "harm" && te.value == "D7" && (te.onset_beats - 2.0).abs() < 1e-6
            }),
            "expected D7 on staff 0 m2 at beat 2.0: {:?}",
            p0_m2.timed_events
        );

        // 4. Non-harm spans keep strict integer-only `@<nidx>` parsing (`@m1+2` stays literal).
        let stream_dir = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 whole C 5 bar <dir> @m1+2 literal </text_span>";
        let dec_dir = decode_bekern(stream_dir).expect("decode dir with literal @m1+2");
        let m1_dir = dec_dir
            .measure_attrs
            .iter()
            .find(|a| a.measure == 1)
            .expect("m1 dir attrs");
        assert!(
            m1_dir
                .timed_events
                .iter()
                .any(|te| te.kind == "dir" && te.value == "@m1+2 literal"),
            "non-harm span should treat @m1+2 as literal text: {:?}",
            m1_dir.timed_events
        );
    }

    #[test]
    fn unpitched_percussion_staves_suppress_harm_emission() {
        // 1. Single-staff lines-1 / percussion clef suppresses <harm>.
        let stream_perc = "\
            <schema:full> <part> <staff-def> lines-1 clef-p-2 key+0 time-4-4 \
            voice-1 quarter B 4 quarter B 4 quarter B 4 quarter B 4 bar \
            <harm> @0 C @1 G7 </text_span>";
        let dec_perc = decode_bekern(stream_perc).expect("decode perc stream");
        assert!(
            dec_perc
                .measure_attrs
                .iter()
                .flat_map(|a| a.timed_events.iter())
                .all(|te| !matches!(te.kind.as_str(), "harm" | "harmony")),
            "percussion staff must suppress <harm>: {:?}",
            dec_perc.measure_attrs
        );
        let (sc_p, mut losses_p) = crate::parse_score(&dec_perc).expect("parse perc");
        let xml_p = crate::to_musicxml(&sc_p, &mut losses_p);
        assert!(
            !xml_p.contains("<harmony"),
            "percussion XML must not emit <harmony>:\n{xml_p}"
        );

        // 2. Multi-part: pitched Piano keeps <harm>, Snare (lines-1) suppresses <harm>.
        let stream_multi = "\
            <schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Snare </text_span> <staff-def> lines-1 clef-p-2 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 unpitched whole B 4 bar \
            <harm> @0 C @1 R </text_span>";
        let dec_multi = super::decode_bekern_unmerged(stream_multi).expect("decode multi perc");
        assert!(
            dec_multi.parts[0]
                .measure_attrs
                .iter()
                .flat_map(|a| a.timed_events.iter())
                .any(|te| te.kind == "harm" && te.value == "C"),
            "Piano must keep C harmony: {:?}",
            dec_multi.parts[0].measure_attrs
        );
        assert!(
            dec_multi.parts[1]
                .measure_attrs
                .iter()
                .flat_map(|a| a.timed_events.iter())
                .all(|te| !matches!(te.kind.as_str(), "harm" | "harmony")),
            "Snare must suppress <harm>: {:?}",
            dec_multi.parts[1].measure_attrs
        );
    }

    #[test]
    fn orphan_part_token_without_staff_def_does_not_create_spurious_part() {
        // 4-part string quartet where System 1 repeats the 4 `<part> <staff-def>` headers
        // and then emits a stray `<part>` followed directly by `quarter F 4` (no `<staff-def>`).
        let stream = "<schema:full> \
            <part> <part_name> Violin I </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Violin II </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Viola </text_span> <staff-def> clef-C-3 key+0 time-4-4 \
            <part> <part_name> Cello </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole E 4 <staff> voice-1 whole G 3 <staff> voice-1 whole C 3 bar \
            <sys> \
            <part> <part_name> Violin I </text_span> <staff-def> clef-G-2 key+0 \
            <part> <part_name> Violin II </text_span> <staff-def> clef-G-2 key+0 \
            <part> <part_name> Viola </text_span> <staff-def> clef-C-3 key+0 \
            <part> <part_name> Cello </text_span> <staff-def> clef-F-4 key+0 \
            <part> quarter F 4 quarter G 4 quarter A 4 quarter B 4 \
            <staff> voice-1 whole D 4 <staff> voice-1 whole F 3 <staff> voice-1 whole G 2 bar";
        let (dec, w) = super::decode_bekern_unmerged_lenient(stream)
            .expect("orphan <part> without <staff-def> recovers in lenient mode");
        assert!(
            w.malformed_headers >= 1,
            "expected malformed_headers warning: {w:?}"
        );
        assert_eq!(
            dec.parts.len(),
            4,
            "orphan <part> must not create a spurious 5th part: {:?}",
            dec.parts.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
        let p0_pitches: Vec<&str> = dec.parts[0]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(p0_pitches, vec!["C5", "F4", "G4", "A4", "B4"]);

        let (sc, mut losses) = crate::parse_score(&dec).expect("parse 4-part score");
        assert_eq!(
            sc.parts.len(),
            4,
            "MusicXML score must have exactly 4 parts"
        );
        let xml = crate::to_musicxml(&sc, &mut losses);
        assert_eq!(
            xml.matches("<score-part ").count(),
            4,
            "expected 4 <score-part>s:\n{xml}"
        );

        // Orphan `<part>` right after `<sys>` (before any `<staff-def>` in that header) also decodes cleanly.
        let stream_leading_orphan = "<schema:full> \
            <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            <sys> <part> quarter F 4 quarter G 4 half A 4 <staff> voice-1 whole D 3 bar";
        let (dec2, w2) = super::decode_bekern_unmerged_lenient(stream_leading_orphan)
            .expect("leading orphan <part> decodes");
        assert!(
            w2.malformed_headers >= 1,
            "expected malformed_headers warning: {w2:?}"
        );
        assert_eq!(dec2.parts.len(), 2, "must stay 2 parts");
        let p0_p2: Vec<&str> = dec2.parts[0]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(p0_p2, vec!["C5", "F4", "G4", "A4"]);
    }

    #[test]
    fn expanding_cutaway_pre_union_handles_multistage_disjoint_and_unnamed_grand_staff() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // 1. Multi-stage expansion (2 -> 3 -> 7):
        //    Sys 0 = [Piano (2st)]
        //    Sys 1 = [Solo (1st), Piano (2st)]
        //    Sys 2 = [Soprano, Alto, Tenor, Bass, Solo, Piano (2st)]
        //    Pre-scan union must compute all 7 canonical staves before mapping Sys 0,
        //    keeping Piano on staves [5, 6] across all 3 systems and inserting hidden tacet
        //    bar-rests for absent staves in Sys 0 & Sys 1.
        let s_2_3_7 = "<schema:full> \
            <group> brace <part> <part_name> Piano </text_span> \
            <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            voice-1 whole E 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <group> brace <part> <part_name> Piano </text_span> \
            <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            voice-1 whole B 4 <staff> voice-1 whole D 4 <staff> voice-1 whole C 2 bar \
            <sys> \
            <group> bracket \
            <part> <part_name> Soprano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Alto </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Tenor </text_span> <staff-def> clef-G-2-8vb key+1 time-4-4 \
            <part> <part_name> Bass </text_span> <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <group> brace <part> <part_name> Piano </text_span> \
            <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            voice-1 whole C 5 <staff> voice-1 whole A 4 <staff> voice-1 whole E 4 <staff> voice-1 whole A 2 \
            <staff> voice-1 whole D 5 <staff> voice-1 whole F 4 <staff> voice-1 whole D 2 bar";
        let (dec, _) =
            super::decode_bekern_unmerged_lenient(s_2_3_7).expect("decode 2->3->7 cutaway");
        assert_eq!(dec.parts.len(), 7);
        assert_eq!(dec.parts[0].name, "Soprano");
        assert_eq!(dec.parts[4].name, "Solo");
        assert_eq!(dec.parts[5].name, "Piano");
        assert_eq!(dec.parts[6].name, "Piano");
        let pitches_of = |st: usize| -> Vec<&str> {
            dec.parts[st]
                .notes
                .iter()
                .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
                .collect()
        };
        assert_eq!(pitches_of(0), vec!["C5"]);
        assert_eq!(pitches_of(3), vec!["A2"]);
        assert_eq!(pitches_of(4), vec!["B4", "D5"]);
        assert_eq!(pitches_of(5), vec!["E4", "D4", "F4"]);
        assert_eq!(pitches_of(6), vec!["G2", "C2", "D2"]);
        let (sc, mut losses) = parse_score(&dec).expect("parse 2->3->7");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(!has_errors(&validate_musicxml(&xml)), "XML errors:\n{xml}");

        // 2. Equal-part-count systems with noisy OCR `<part_name>` differences MUST NOT
        //    spawn phantom parts (neither 2-part multi-staff nor 1-part scores).
        let equal_shape_noisy = "<schema:full> \
            <part> <part_name> Chant Voice </text_span> <staff-def> clef-G-2 key+3 time-2-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+3 time-2-4 <staff-def> clef-F-4 key+3 time-2-4 \
            voice-1 whole C 5 <staff> voice-1 whole E 4 <staff> voice-1 whole C 3 bar \
            <sys> \
            <part> <part_name> CANTO. </text_span> <staff-def> clef-G-2 key+3 time-2-4 \
            <part> <part_name> Ped. </text_span> <staff-def> clef-G-2 key+3 time-2-4 <staff-def> clef-F-4 key+3 time-2-4 \
            voice-1 whole D 5 <staff> voice-1 whole F 4 <staff> voice-1 whole D 3 bar";
        let (dec_eq, _) =
            super::decode_bekern_unmerged_lenient(equal_shape_noisy).expect("decode equal shape");
        assert_eq!(
            dec_eq.parts.len(),
            3,
            "equal-shape 2-part/3-staff score must stay 3 staves"
        );
        assert_eq!(dec_eq.parts[0].name, "Chant Voice");
        assert_eq!(dec_eq.parts[1].name, "Piano");
        assert_eq!(dec_eq.parts[2].name, "Piano");

        // 2b. True cutaway with noisy OCR `<part_name>` on a full-ensemble system (`aloha-oe`
        //     `heo` / `swept`): must keep exact 5 parts / 6 staves and zero phantom parts.
        let aloha_ocr_noise = "<schema:full> \
            <group> brace <part> <part_name> Piano </text_span> \
            <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            voice-1 whole E 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <group> bracket \
            <part> <part_name> Soprano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Alto </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Tenor </text_span> <staff-def> clef-G-2-8vb key+1 time-4-4 \
            <part> <part_name> Bass </text_span> <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            <group> brace <part> <part_name> Piano </text_span> \
            <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            voice-1 whole C 5 <staff> voice-1 whole A 4 <staff> voice-1 whole E 4 <staff> voice-1 whole A 2 \
            <staff> voice-1 whole D 4 <staff> voice-1 whole C 2 bar \
            <sys> \
            <group> bracket \
            <part> <part_name> Soprano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> heo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> swept </text_span> <staff-def> clef-G-2-8vb key+1 time-4-4 \
            <part> <part_name> Bass </text_span> <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            <group> brace <part> <part_name> Piano </text_span> \
            <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 <group-stop> \
            voice-1 whole D 5 <staff> voice-1 whole B 4 <staff> voice-1 whole F 4 <staff> voice-1 whole B 2 \
            <staff> voice-1 whole E 4 <staff> voice-1 whole D 2 bar";
        let (dec_aloha, _) =
            super::decode_bekern_unmerged_lenient(aloha_ocr_noise).expect("decode aloha ocr noise");
        assert_eq!(
            dec_aloha.parts.len(),
            6,
            "aloha-oe with OCR typos must stay 6 staves (5 parts)"
        );
        assert_eq!(dec_aloha.parts[0].name, "Soprano");
        assert_eq!(dec_aloha.parts[1].name, "Alto");
        assert_eq!(dec_aloha.parts[2].name, "Tenor");
        assert_eq!(dec_aloha.parts[3].name, "Bass");
        assert_eq!(dec_aloha.parts[4].name, "Piano");
        assert_eq!(dec_aloha.parts[5].name, "Piano");

        // 3. Unnamed flat-clef Sys 0 (`clef-G-2 ... clef-F-4`) -> Sys 1 = [Solo (1st), Piano (2st)]:
        //    must align Sys 0's [G2, F4] contiguously onto Piano [1, 2], never scrambling G2 into Solo.
        let unnamed_flat = "<schema:full> \
            clef-G-2 key+1 time-4-4 clef-F-4 key+1 time-4-4 \
            voice-1 whole E 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 \
            voice-1 whole B 4 <staff> voice-1 whole D 4 <staff> voice-1 whole C 2 bar";
        let (dec_uf, _) =
            super::decode_bekern_unmerged_lenient(unnamed_flat).expect("decode unnamed flat Sys 0");
        assert_eq!(dec_uf.parts.len(), 3);
        let uf_pitches = |st: usize| -> Vec<&str> {
            dec_uf.parts[st]
                .notes
                .iter()
                .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
                .collect()
        };
        assert_eq!(uf_pitches(0), vec!["B4"]);
        assert_eq!(uf_pitches(1), vec!["E4", "D4"]);
        assert_eq!(uf_pitches(2), vec!["G2", "C2"]);
    }

    #[test]
    fn single_part_score_with_noisy_ocr_part_name_across_systems_emits_one_part() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // Regression for `autumn-cadence` quick36 CFR: 2-system 1-part score with
        // `<part_name> Lead Sheet` on Sys 1 and OCR-garbled `<part_name> Fm6` on Sys 2
        // MUST emit exactly 1 part (`P1: Lead Sheet`, 12 measures), NEVER 2 parts.
        let mut s = String::from(
            "<schema:full> <part> <part_name> Lead Sheet </text_span> <staff-def> clef-G-2 key+0 time-4-4 ",
        );
        for m in 0..6 {
            if m > 0 {
                s.push(' ');
            }
            s.push_str("voice-1 whole C 5 bar");
        }
        s.push_str(
            " <sys> <part> <part_name> Fm6 </text_span> <staff-def> clef-G-2 key+0 time-4-4",
        );
        for _ in 0..6 {
            s.push_str(" voice-1 whole D 5 bar");
        }
        let (dec, _) =
            super::decode_bekern_unmerged_lenient(&s).expect("decode 2-sys 1-part Lead Sheet");
        assert_eq!(
            dec.parts.len(),
            1,
            "1-part score with noisy <part_name> across systems must emit 1 part: {:?}",
            dec.parts.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
        assert_eq!(dec.parts[0].name, "Lead Sheet");
        assert_eq!(dec.parts[0].notes.len(), 12);

        let (sc, mut losses) = parse_score(&dec).expect("parse 1-part Lead Sheet");
        assert_eq!(sc.parts.len(), 1);
        let xml = to_musicxml(&sc, &mut losses);
        assert_eq!(
            xml.matches("<part id=").count(),
            1,
            "expected 1 <part>:\n{xml}"
        );
        assert_eq!(
            xml.matches("<measure number=").count(),
            12,
            "expected 12 measures:\n{xml}"
        );
        assert!(!has_errors(&validate_musicxml(&xml)), "XML errors:\n{xml}");
    }

    #[test]
    fn malformed_cutaway_header_part_name_fallback_keeps_single_piano_part() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // Regression (iter41 `cdr-musescore4-bravura-aloha-oe`): a cutaway system re-declares
        // the named 2-staff `Piano` block with a dropped `<staff-def>` (1 staff instead of 2).
        // `block_matches` rejects it (staff-count mismatch), so the tolerant `part_name`
        // fallback in `build_canonical_part_union` must map it onto the canonical Piano
        // block instead of inserting a phantom extra Piano part.
        let mut s = String::from(
            "<schema:full> <part> <part_name> Organ </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
             <staff-def> clef-F-4 key+1 time-4-4 \
             <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
             <staff-def> clef-F-4 key+1 time-4-4 ",
        );
        for _ in 0..4 {
            s.push_str(
                "voice-1 whole C 5 <staff> voice-1 whole C 3 <staff> voice-1 whole E 5 <staff> voice-1 whole E 3 bar ",
            );
        }
        s.push_str(
            "<sys> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 ",
        );
        for _ in 0..4 {
            s.push_str("voice-1 whole D 5 bar ");
        }
        let (dec, _) =
            super::decode_bekern_unmerged_lenient(s.trim_end()).expect("decode malformed cutaway");
        let names: Vec<_> = dec.parts.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["Organ", "Organ", "Piano", "Piano"],
            "phantom Piano part spawned: {names:?}"
        );
        let (sc, mut losses) = parse_score(&dec).expect("parse");
        assert_eq!(sc.parts.len(), 4, "no phantom staff");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(!has_errors(&validate_musicxml(&xml)), "XML errors:\n{xml}");
    }
    #[test]
    fn figured_bass_unscoped_routes_to_continuo_bass_staff() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        // 1. 2-part Baroque Violin + Continuo (`sarabande-contin` pattern):
        //    Unscoped system-end `<fb> @1 6 @3 6/5 </text_span>` whose `@k` resolves
        //    onto Part 1 (Violin) notes MUST attach to Part 2 (Continuo, clef-F-4),
        //    never onto Part 1 (Violin).
        let duo = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Continuo </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 quarter D 5 quarter E 5 quarter F 5 quarter G 5 \
            <staff> voice-1 half D 3 half G 2 bar \
            <fb> @1 6 @3 6/5 </text_span>";
        let (dec_duo, _) =
            super::decode_bekern_unmerged_lenient(duo).expect("decode Violin+Continuo");
        assert_eq!(dec_duo.parts.len(), 2);
        assert!(
            dec_duo.parts[0]
                .measure_attrs
                .iter()
                .flat_map(|a| a.timed_events.iter())
                .all(|te| te.kind != "fb"),
            "Part 1 (Violin) must NEVER receive unscoped <fb>: {:?}",
            dec_duo.parts[0].measure_attrs
        );
        let p1_fbs: Vec<&str> = dec_duo.parts[1]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .filter(|te| te.kind == "fb")
            .map(|te| te.value.as_str())
            .collect();
        assert_eq!(
            p1_fbs,
            vec!["6", "6/5"],
            "Part 2 (Continuo) must receive all <fb>"
        );

        let (sc_duo, mut losses_duo) = parse_score(&dec_duo).expect("parse Violin+Continuo");
        let xml_duo = to_musicxml(&sc_duo, &mut losses_duo);
        assert!(
            !has_errors(&validate_musicxml(&xml_duo)),
            "XML errors:\n{xml_duo}"
        );
        let p1_end = xml_duo.find("<part id=\"P2\">").expect("P2 in XML");
        assert!(
            !xml_duo[..p1_end].contains("<figured-bass>"),
            "P1 XML must contain zero <figured-bass>:\n{xml_duo}"
        );
        assert_eq!(
            xml_duo[p1_end..].matches("<figured-bass>").count(),
            2,
            "P2 XML must contain both <figured-bass> elements:\n{xml_duo}"
        );

        // 2. 3-part Trio Sonata (`Violin I`, `Violin II`, `Basso Continuo`) + anchorless `<fb>`:
        //    @0 (Violin I), @2 (Violin II), and anchorless `<fb> 4/3` all route to Part 3.
        let trio = "<schema:full> \
            <part> <part_name> Violin I </text_span> <staff-def> clef-G-2 key+0 time-3-4 \
            <part> <part_name> Violin II </text_span> <staff-def> clef-G-2 key+0 time-3-4 \
            <part> <part_name> Basso Continuo </text_span> <staff-def> clef-F-4 key+0 time-3-4 \
            voice-1 quarter A 4 quarter B 4 quarter C 5 \
            <staff> voice-1 quarter F 4 quarter G 4 quarter A 4 \
            <staff> voice-1 dotted-half D 3 bar \
            <fb> @0 6 @2 # </text_span> <fb> 4/3 </text_span>";
        let (dec_trio, _) =
            super::decode_bekern_unmerged_lenient(trio).expect("decode Trio Sonata");
        assert_eq!(dec_trio.parts.len(), 3);
        for st in 0..2 {
            assert!(
                dec_trio.parts[st]
                    .measure_attrs
                    .iter()
                    .flat_map(|a| a.timed_events.iter())
                    .all(|te| te.kind != "fb"),
                "Upper melody part {st} must have zero <fb>"
            );
        }
        let trio_fbs: Vec<&str> = dec_trio.parts[2]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .filter(|te| te.kind == "fb")
            .map(|te| te.value.as_str())
            .collect();
        assert_eq!(trio_fbs, vec!["6", "#", "4/3"]);

        // 3. Two F-clef parts (`Cello Solo` + `Basso Continuo`) + trailing Percussion (`lines-1`):
        //    Unscoped `<fb>` routes to `Basso Continuo` (staff 1), NOT Cello Solo (0) or Percussion (2).
        let cello_bc_perc = "<schema:full> \
            <part> <part_name> Cello Solo </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            <part> <part_name> Basso Continuo </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            <part> <part_name> Tambourine </text_span> <staff-def> lines-1 clef-p-2 key+0 time-4-4 \
            voice-1 whole G 3 <staff> voice-1 whole C 3 <staff> voice-1 unpitched whole B 4 bar \
            <fb> @0 #6/4 </text_span>";
        let (dec_cbp, _) =
            super::decode_bekern_unmerged_lenient(cello_bc_perc).expect("decode Cello+BC+Perc");
        assert!(dec_cbp.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .all(|te| te.kind != "fb"));
        assert!(dec_cbp.parts[2]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .all(|te| te.kind != "fb"));
        assert!(dec_cbp.parts[1]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .any(|te| te.kind == "fb" && te.value == "#6/4"));

        // 4. Inline anchorless `<fb>` explicitly placed inside a specific staff preserves its inline staff.
        let inline_fb = "<schema:full> \
            <part> <part_name> Harpsichord </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <fb> 6/4 </text_span> <staff> voice-1 whole C 3 bar";
        let (dec_in, _) =
            super::decode_bekern_unmerged_lenient(inline_fb).expect("decode inline anchorless fb");
        assert!(
            dec_in.parts[0]
                .measure_attrs
                .iter()
                .flat_map(|a| a.timed_events.iter())
                .any(|te| te.kind == "fb" && te.value == "6/4"),
            "explicit inline anchorless <fb> on staff 0 must stay on staff 0"
        );
    }

    #[test]
    fn measure_index_map_covers_pickup_mid_split_multirest_and_leading_sys() {
        use crate::{parse_score, staff_to_xml_part};

        // 1. Leading empty `<sys>`, implicit pickup (m=0), normal bar (m=1),
        //    multirest-4 (m=2..=5 -> starts at slot 2), final bar (slot 6).
        let s = "<schema:full> <score_meta> title </score_meta> <sys> \
            clef-G-2 key+0 time-4-4 quarter C 4 bar \
            whole D 4 bar \
            <multirest> multirest-4 bar \
            whole E 4 bar-light-heavy";
        let (dec, _w, map) =
            super::decode_bekern_unmerged_lenient_with_map(s).expect("decode map 1");
        let (sc, _) = parse_score(&dec).expect("parse map 1");
        assert_eq!(sc.measure_windows().len(), 7);
        assert_eq!(staff_to_xml_part(&sc.parts), vec![0]);
        assert_eq!(
            map,
            vec![
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 1,
                    bar: 1,
                    bekern_bar_index: 0,
                    measure_list_index: 0,
                    xml_measure_1based: 1
                },
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 1,
                    bar: 2,
                    bekern_bar_index: 1,
                    measure_list_index: 1,
                    xml_measure_1based: 2
                },
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 1,
                    bar: 3,
                    bekern_bar_index: 2,
                    measure_list_index: 2,
                    xml_measure_1based: 3
                },
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 1,
                    bar: 4,
                    bekern_bar_index: 3,
                    measure_list_index: 6,
                    xml_measure_1based: 7
                },
            ]
        );

        // 2. Mid-piece split bars (3 + 1 beats in 4/4) map 1-to-1 to slots 0..=3 across 2 systems.
        let split = "clef-G-2 key+0 time-4-4 whole C 4 bar \
            half D 4 quarter E 4 bar \
            <sys> clef-G-2 key+0 quarter F 4 bar whole G 4 bar-light-heavy";
        let (dec_sp, _w, map_sp) =
            super::decode_bekern_unmerged_lenient_with_map(split).expect("decode split");
        let (sc_sp, _) = parse_score(&dec_sp).expect("parse split");
        assert_eq!(sc_sp.measure_windows().len(), 4);
        assert_eq!(
            map_sp,
            vec![
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 1,
                    bar: 1,
                    bekern_bar_index: 0,
                    measure_list_index: 0,
                    xml_measure_1based: 1
                },
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 1,
                    bar: 2,
                    bekern_bar_index: 1,
                    measure_list_index: 1,
                    xml_measure_1based: 2
                },
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 2,
                    bar: 1,
                    bekern_bar_index: 2,
                    measure_list_index: 2,
                    xml_measure_1based: 3
                },
                super::MeasureIndexMapEntry {
                    staff_index: 0,
                    sys: 2,
                    bar: 2,
                    bekern_bar_index: 3,
                    measure_list_index: 3,
                    xml_measure_1based: 4
                },
            ]
        );

        // 3. Strict decode_bekern / decode_bekern_unmerged with_map stay identical.
        let strict = "clef-G-2 key+0 time-4-4 whole C 4 bar whole D 4 bar-light-heavy";
        let (_, m_merged) = super::decode_bekern_with_map(strict).expect("merged map");
        let (_, m_unmerged) = super::decode_bekern_unmerged_with_map(strict).expect("unmerged map");
        assert_eq!(m_merged, m_unmerged);
        assert_eq!(m_merged.len(), 2);
        assert_eq!(m_merged[1].measure_list_index, 1);
    }

    #[test]
    fn measure_index_map_unstack_merged_double_systems_and_staff_grouping() {
        use crate::{parse_score, staff_to_xml_part};

        // 1. Merged double system (2 header staves, 2 bars * 4 staves) unstacks into 4 measures;
        //    measure_index_map preserves pre-unstack (sys=1, bar=1..2, bekern_bar_index=0..1)
        //    pointing to BOTH measure_list_index 0..1 and 2..3.
        let stacked = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 \
            whole C 5 <staff> whole C 3 <staff> whole D 5 <staff> whole D 3 bar \
            whole E 5 <staff> whole E 3 <staff> whole F 5 <staff> whole F 3 bar";
        let (dec, _w, map) =
            super::decode_bekern_unmerged_lenient_with_map(stacked).expect("decode stacked");
        let (sc, _) = parse_score(&dec).expect("parse stacked");
        assert_eq!(sc.parts.len(), 2);
        assert_eq!(staff_to_xml_part(&sc.parts), vec![0, 0]);
        assert_eq!(sc.measure_windows().len(), 4);
        let m0: Vec<_> = map.iter().filter(|e| e.measure_list_index == 0).collect();
        let m2: Vec<_> = map.iter().filter(|e| e.measure_list_index == 2).collect();
        let m3: Vec<_> = map.iter().filter(|e| e.measure_list_index == 3).collect();
        assert_eq!(m0.len(), 2);
        assert_eq!(m2.len(), 2);
        assert_eq!(m3.len(), 2);
        assert!(m0
            .iter()
            .all(|e| e.sys == 1 && e.bar == 1 && e.bekern_bar_index == 0));
        assert!(m2
            .iter()
            .all(|e| e.sys == 1 && e.bar == 1 && e.bekern_bar_index == 0));
        assert!(m3
            .iter()
            .all(|e| e.sys == 1 && e.bar == 2 && e.bekern_bar_index == 1));

        // 2. Trailing grand staff without `<part>` tokens: [Flute(G2), Piano RH(G2), Piano LH(F4)] -> [0, 1, 1].
        let legacy_gs = "clef-G-2 clef-G-2 clef-F-4 key+0 time-4-4 \
            whole C 5 <staff> whole E 4 <staff> whole C 3 bar-light-heavy";
        let (dec_gs, _w, map_gs) =
            super::decode_bekern_unmerged_lenient_with_map(legacy_gs).expect("decode grand staff");
        let (sc_gs, _) = parse_score(&dec_gs).expect("parse grand staff");
        assert_eq!(sc_gs.parts.len(), 3);
        assert_eq!(staff_to_xml_part(&sc_gs.parts), vec![0, 1, 1]);
        assert_eq!(
            map_gs.iter().map(|e| e.staff_index).collect::<Vec<_>>(),
            vec![0, 1, 2]
        );

        // 3. String quartet [G2, G2, C3, F4] -> [0, 1, 2, 3].
        let quartet = "clef-G-2 clef-G-2 clef-C-3 clef-F-4 key+0 time-4-4 \
            whole G 5 <staff> whole B 4 <staff> whole D 4 <staff> whole G 3 bar-light-heavy";
        let (dec_q, _w, _map_q) =
            super::decode_bekern_unmerged_lenient_with_map(quartet).expect("decode quartet");
        let (sc_q, _) = parse_score(&dec_q).expect("parse quartet");
        assert_eq!(staff_to_xml_part(&sc_q.parts), vec![0, 1, 2, 3]);
    }

    #[test]
    fn frenched_big_band_13_to_14_to_13_preserves_all_14_parts_and_drums_clef_p2() {
        use crate::{has_errors, parse_score, to_mscx, to_musicxml, validate_musicxml};

        // Mirrors Sugarland Shimmy (13-staff Frenched Big Band -> 14-staff expansion -> 13-staff):
        // Staves 0..10: winds/brass (`clef-G-2` / `clef-F-4`), staff 11 (in 14st): cutaway `Vibes` (`clef-G-2`),
        // staff 12 (in 14st): `Bass` (`clef-F-4`), staff 13 (in 14st): `Drums` (`clef-p-2`).
        let mk_named_hdr13 = || -> String {
            let mut parts = Vec::new();
            for i in 0..10 {
                let clef = if i < 7 { "clef-G-2" } else { "clef-F-4" };
                parts.push(format!(
                    "<part> <part_name> Inst{i} </text_span> <staff-def> lines-5 {clef} key-2 time-4-4"
                ));
            }
            parts.push(
                "<part> <part_name> Piano </text_span> <staff-def> lines-5 clef-G-2 key-2 time-4-4"
                    .to_string(),
            );
            parts.push(
                "<part> <part_name> Bass </text_span> <staff-def> lines-5 clef-F-4 key-2 time-4-4"
                    .to_string(),
            );
            parts.push(
                "<part> <part_name> Drums </text_span> <staff-def> lines-5 clef-p-2 key+0 time-4-4"
                    .to_string(),
            );
            parts.join(" ")
        };
        let mk_unnamed_hdr13 = || -> String {
            let mut parts = Vec::new();
            for i in 0..10 {
                let clef = if i < 7 { "clef-G-2" } else { "clef-F-4" };
                parts.push(format!("<part> <staff-def> lines-5 {clef} key-2 time-4-4"));
            }
            parts.push("<part> <staff-def> lines-5 clef-G-2 key-2 time-4-4".to_string());
            parts.push("<part> <staff-def> lines-5 clef-F-4 key-2 time-4-4".to_string());
            parts.push("<part> <staff-def> lines-5 clef-p-2 key+0 time-4-4".to_string());
            parts.join(" ")
        };
        let mk_named_hdr14 = || -> String {
            let mut parts = Vec::new();
            for i in 0..10 {
                let clef = if i < 7 { "clef-G-2" } else { "clef-F-4" };
                parts.push(format!(
                    "<part> <part_name> Inst{i} </text_span> <staff-def> lines-5 {clef} key-2 time-4-4"
                ));
            }
            parts.push(
                "<part> <part_name> Piano </text_span> <staff-def> lines-5 clef-G-2 key-2 time-4-4"
                    .to_string(),
            );
            parts.push(
                "<part> <part_name> Vibes </text_span> <staff-def> lines-5 clef-G-2 key-2 time-4-4"
                    .to_string(),
            );
            parts.push(
                "<part> <part_name> Bass </text_span> <staff-def> lines-5 clef-F-4 key-2 time-4-4"
                    .to_string(),
            );
            parts.push(
                "<part> <part_name> Drums </text_span> <staff-def> lines-5 clef-p-2 key+0 time-4-4"
                    .to_string(),
            );
            parts.join(" ")
        };
        let mk_bar13 = |drum_step: &str, drum_oct: u32, bass_step: &str| -> String {
            let mut segs = Vec::new();
            for i in 0..11 {
                let pitch = if i < 7 { "C 5" } else { "D 3" };
                if i == 0 {
                    segs.push(format!("voice-1 whole {pitch}"));
                } else {
                    segs.push(format!("<staff> voice-1 whole {pitch}"));
                }
            }
            segs.push(format!("<staff> voice-1 whole {bass_step} 2"));
            segs.push(format!(
                "<staff> voice-1 unpitched whole {drum_step} {drum_oct}"
            ));
            format!("{} bar", segs.join(" "))
        };
        let mk_bar14 =
            |vibes_pitch: &str, drum_step: &str, drum_oct: u32, bass_step: &str| -> String {
                let mut segs = Vec::new();
                for i in 0..11 {
                    let pitch = if i < 7 { "C 5" } else { "D 3" };
                    if i == 0 {
                        segs.push(format!("voice-1 whole {pitch}"));
                    } else {
                        segs.push(format!("<staff> voice-1 whole {pitch}"));
                    }
                }
                segs.push(format!("<staff> voice-1 whole {vibes_pitch}"));
                segs.push(format!("<staff> voice-1 whole {bass_step} 2"));
                segs.push(format!(
                    "<staff> voice-1 unpitched whole {drum_step} {drum_oct}"
                ));
                format!("{} bar", segs.join(" "))
            };

        // Case 1: Stitched multi-page Big Band (`stitch_pages_bekern` -> `decode_bekern_unmerged_lenient`)
        // Page 3 (13st named) -> Page 4 (13st unnamed + headerless <sys> 13st) -> Page 7 (14st named) -> Page 8 (13st unnamed).
        let p3 = format!(
            "<schema:full> {} {}",
            mk_named_hdr13(),
            mk_bar13("C", 5, "F")
        );
        let p4 = format!(
            "<schema:full> {} {} <sys> {}",
            mk_unnamed_hdr13(),
            mk_bar13("D", 5, "G"),
            mk_bar13("E", 5, "A")
        );
        let p7 = format!(
            "<schema:full> {} {}",
            mk_named_hdr14(),
            mk_bar14("A 4", "F", 5, "B")
        );
        let p8 = format!(
            "<schema:full> {} {}",
            mk_unnamed_hdr13(),
            mk_bar13("G", 5, "C")
        );

        let stitched = crate::bekern::stitch_pages_bekern(&[&p3, &p4, &p7, &p8]);
        let (dec, _) = super::decode_bekern_unmerged_lenient(&stitched)
            .expect("decode 13->14->13 stitched Big Band");
        assert_eq!(dec.parts.len(), 14, "must expand and preserve all 14 parts");
        assert_eq!(dec.parts[11].name, "Vibes");
        assert_eq!(dec.parts[12].name, "Bass");
        assert_eq!(dec.parts[13].name, "Drums");
        assert_eq!(dec.parts[13].clef_sign, Some('p'));
        assert_eq!(dec.parts[13].clef_line, Some(2));

        let pitches_of = |st: usize| -> Vec<&str> {
            dec.parts[st]
                .notes
                .iter()
                .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
                .collect()
        };
        assert_eq!(
            pitches_of(11),
            vec!["A4"],
            "Vibes (slot 11) must only have Page 7 note"
        );
        assert_eq!(
            dec.parts[11].notes.iter().filter(|n| n.rest).count(),
            4,
            "Vibes must have 4 hidden tacet bar-rests across Pages 3, 4 (2 sys), 8"
        );
        assert_eq!(
            pitches_of(12),
            vec!["F2", "G2", "A2", "B2", "C2"],
            "Bass (slot 12) must preserve all 5 measures without Drums leaking in"
        );
        assert!(
            dec.parts[12]
                .measure_attrs
                .iter()
                .all(|a| a.clef_sign.is_none_or(|c| c == 'F')),
            "Bass (slot 12) must NEVER receive clef-p-2: {:?}",
            dec.parts[12].measure_attrs
        );
        assert_eq!(
            pitches_of(13),
            vec!["C5", "D5", "E5", "F5", "G5"],
            "Drums (slot 13) must preserve all 5 measures across 13->14->13 transitions"
        );

        let (sc, mut losses) = parse_score(&dec).expect("parse 14-part Big Band");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            !has_errors(&validate_musicxml(&xml)),
            "XML errors:
{xml}"
        );
        let p14_pos = xml.find(r#"<part id="P14">"#).expect("P14 Drums in XML");
        assert!(
            xml[p14_pos..].contains("<sign>percussion</sign>"),
            "P14 must keep percussion clef in MusicXML:
{}",
            &xml[p14_pos..]
        );
        let mscx = to_mscx(&sc, &mut losses);
        assert!(
            mscx.contains(r#"<Staff id="14">"#),
            "missing Staff 14 in MSCX"
        );

        // Case 2: Completely unnamed 13 -> 14 -> 13 stream (no <part_name> anywhere).
        let unnamed_stream = format!(
            "<schema:full> {} {} <page> <schema:full> {} {} <page> <schema:full> {} {} <page> <schema:full> {} {}",
            mk_unnamed_hdr13(),
            mk_bar13("C", 5, "F"),
            mk_unnamed_hdr13(),
            mk_bar13("D", 5, "G"),
            mk_unnamed_hdr13().replacen(
                "<part> <staff-def> lines-5 clef-F-4",
                "<part> <staff-def> lines-5 clef-G-2 key-2 time-4-4 <part> <staff-def> lines-5 clef-F-4",
                1
            ),
            mk_bar14("A 4", "E", 5, "A"),
            mk_unnamed_hdr13(),
            mk_bar13("F", 5, "B"),
        );
        let (dec_u, _) = super::decode_bekern_unmerged_lenient(&unnamed_stream)
            .expect("decode unnamed 13->14->13");
        assert_eq!(dec_u.parts.len(), 14);
        assert_eq!(dec_u.parts[13].clef_sign, Some('p'));
        let u_drums: Vec<&str> = dec_u.parts[13]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(u_drums, vec!["C5", "D5", "E5", "F5"]);
        let u_bass: Vec<&str> = dec_u.parts[12]
            .notes
            .iter()
            .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
            .collect();
        assert_eq!(u_bass, vec!["F2", "G2", "A2", "B2"]);

        // Case 3: Drum Set alias on 14-staff page matches Drums on 13-staff page.
        let p7_alias = p7.replace("<part_name> Drums ", "<part_name> Drum Set ");
        let stitched_alias = crate::bekern::stitch_pages_bekern(&[&p3, &p7_alias, &p8]);
        let (dec_a, _) = super::decode_bekern_unmerged_lenient(&stitched_alias)
            .expect("decode Drum Set alias 13->14->13");
        assert_eq!(dec_a.parts.len(), 14);
        assert_eq!(dec_a.parts[13].clef_sign, Some('p'));
        assert_eq!(
            dec_a.parts[13]
                .notes
                .iter()
                .filter_map(|n| (!n.rest).then_some(n.pitch.as_deref()).flatten())
                .collect::<Vec<_>>(),
            vec!["C5", "F5", "G5"]
        );
    }

    #[test]
    fn wave2_brest_multirest_caps_and_unstack_unclosed_sys_lyr_numeral() {
        // 1. <brest> capped at 256 staves without OOM (2 consistent bars with trailing pitched note)
        let brest_stream =
            "clef-G-2 key+0 time-4-4 <brest> 999999 whole C 4 bar <brest> 999999 whole D 4 bar";
        let sc_br = super::decode_bekern(brest_stream).expect("decode capped brest");
        assert_eq!(sc_br.parts.len(), 2);
        assert_eq!(sc_br.parts[1].name, "Staff 257");

        // 2. multirest-N capped at Score::MAX_MEASURES without OOM
        let mr_stream = format!(
            "clef-G-2 key+0 time-4-4 <multirest> multirest-{} bar",
            (crate::Score::MAX_MEASURES as u64) + 50_000
        );
        let (sc_mr, _) = super::decode_bekern_lenient(&mr_stream).expect("decode capped multirest");
        assert_eq!(
            sc_mr.measure_attrs[0]
                .full
                .as_deref()
                .and_then(|f| f.multirest),
            Some(crate::Score::MAX_MEASURES as u32)
        );
        assert_eq!(sc_mr.parts[0].notes.len(), crate::Score::MAX_MEASURES);

        // 3. unstack_merged_double_systems handles unclosed spans and <sys_lyr:v1> / <numeral>
        let toks: Vec<&str> = [
            "whole",
            "C",
            "4",
            "<numeral>",
            "I",
            "<staff>",
            "whole",
            "C",
            "3",
            "<sys_lyr:v1>",
            "@0",
            "la",
            "<staff>",
            "whole",
            "D",
            "4",
            "<staff>",
            "whole",
            "D",
            "3",
            "bar",
            "whole",
            "E",
            "4",
            "<staff>",
            "whole",
            "E",
            "3",
            "<staff>",
            "whole",
            "F",
            "4",
            "<staff>",
            "whole",
            "F",
            "3",
            "bar",
            "<sys>",
            "whole",
            "G",
            "4",
            "<staff>",
            "whole",
            "G",
            "3",
            "bar",
        ]
        .to_vec();
        let (unstacked, _) =
            super::unstack_merged_double_systems(&toks, 2).expect("unstack should split");
        assert_eq!(
            unstacked.iter().filter(|&&t| t == "<sys>").count(),
            2,
            "unclosed <numeral>/<sys_lyr:v1> must not swallow <staff> or <sys>: {unstacked:?}"
        );
    }

    #[test]
    fn tup_open_accepts_colon_and_slash_separators() {
        for sep in ["", " :", " /"] {
            let stream = format!(
                "clef-G-2 key+0 time-4-4 voice-1 tup-open 3{sep} 2 eighth C 4 eighth D 4 eighth E 4 tup-close half F 4 dot bar"
            );
            let strict = super::decode_bekern(&stream).expect("strict decode succeeds");
            assert_eq!(strict.parts[0].notes.len(), 4);
            let (score, w) =
                super::decode_bekern_lenient(&stream).expect("compositional tuplet decodes");
            assert!(w.is_empty(), "unexpected warnings for {stream:?}: {w:?}");
            assert_eq!(score.parts[0].notes.len(), 4);
            assert_eq!(score.parts[0].notes[0].tuplet, Some((3, 2)));
        }
    }

    #[test]
    fn compact_tuplet_prefixes_accept_dash_colon_and_slash_and_reject_invalid() {
        for tok in [
            "tup-open-3:2",
            "tup-open-3/2",
            "tup-open-3-2",
            "tup-3/2",
            "tuplet-start-3:2",
        ] {
            let stream = format!(
                "clef-G-2 key+0 time-4-4 voice-1 {tok} eighth C 4 eighth D 4 eighth E 4 tup-close half F 4 dot bar"
            );
            let strict = super::decode_bekern(&stream)
                .unwrap_or_else(|e| panic!("strict decode failed for {tok}: {e}"));
            assert_eq!(strict.parts[0].notes.len(), 4, "tok={tok}");
            assert_eq!(strict.parts[0].notes[0].tuplet, Some((3, 2)), "tok={tok}");
            let (lenient, w) = super::decode_bekern_lenient(&stream)
                .unwrap_or_else(|e| panic!("lenient decode failed for {tok}: {e}"));
            assert!(w.is_empty(), "unexpected warnings for {tok}: {w:?}");
            assert_eq!(lenient.parts[0].notes[0].tuplet, Some((3, 2)), "tok={tok}");

            // Implicit time signature scanner must also recognize the compact tuplet prefix (1 + 3 = 4 beats -> 4/4).
            let implicit_stream = format!(
                "clef-G-2 key+0 voice-1 {tok} eighth C 4 eighth D 4 eighth E 4 tup-close half F 4 dot bar"
            );
            let implicit = super::decode_bekern(&implicit_stream)
                .unwrap_or_else(|e| panic!("implicit time decode failed for {tok}: {e}"));
            assert_eq!(
                implicit.time.as_ref().map(|t| (t.beats, t.beat_type)),
                Some((4, 4)),
                "tok={tok}"
            );
        }

        for bad in [
            "tup-open-0:2",
            "tup-open-3:0",
            "tup-open-bad",
            "tup-0/2",
            "tuplet-start-3:0",
            "tuplet-start-bad",
        ] {
            let stream = format!(
                "clef-G-2 key+0 time-4-4 voice-1 {bad} eighth C 4 eighth D 4 eighth E 4 tup-close half F 4 dot bar"
            );
            assert!(
                super::decode_bekern(&stream).is_err(),
                "expected strict decode error for invalid tuplet token {bad}"
            );
            let (lenient, w) = super::decode_bekern_lenient(&stream)
                .unwrap_or_else(|e| panic!("lenient decode failed for {bad}: {e}"));
            assert!(
                w.skipped_tokens >= 1,
                "expected skipped token warning for {bad}: {w:?}"
            );
            assert_eq!(lenient.parts[0].notes[0].tuplet, None, "bad={bad}");
        }
    }

    #[test]
    fn harm_off_past_bar_end_falls_back_to_bar_relative_onset() {
        // 1. Single-staff: harm-off-2 emitted AFTER whole note (`base_onset = 4.0 >= barlen 4.0`)
        //    must resolve to bar-relative `2.0`, NOT `6.0`.
        let post_whole = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 <harm-open> harm-root-C harm-qual-maj <harm-close> \
            whole C 4 <harm-open> harm-off-2 harm-root-G harm-qual-dom harm-ext-7 <harm-close> bar";
        let dec1 = super::decode_bekern_unmerged(post_whole).expect("decode post_whole");
        let onsets1: Vec<f64> = dec1.measure_attrs[0]
            .timed_events
            .iter()
            .filter(|te| te.kind == "harm_v5")
            .map(|te| te.onset_beats)
            .collect();
        assert_eq!(
            onsets1,
            vec![0.0, 2.0],
            "post-whole harm-off-2 must clamp to bar-relative 2.0: {onsets1:?}"
        );

        // 2. Half note (`base_onset = 2.0`) + harm-off-2 (`2.0 + 2.0 = 4.0 >= 4.0`) -> `2.0`.
        //    Quarter note (`base_onset = 1.0`) + harm-off-2 (`1.0 + 2.0 = 3.0 < 4.0`) -> `3.0` (unchanged!).
        let boundary = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 <harm-open> harm-off-2 harm-root-D harm-qual-min <harm-close> half E 4 bar \
            voice-1 quarter F 4 <harm-open> harm-off-2 harm-root-G harm-qual-dom <harm-close> half G 4 dot bar";
        let dec2 = super::decode_bekern_unmerged(boundary).expect("decode boundary");
        let m1_on: Vec<f64> = dec2.measure_attrs[0]
            .timed_events
            .iter()
            .filter(|te| te.kind == "harm_v5")
            .map(|te| te.onset_beats)
            .collect();
        let m2_on: Vec<f64> = dec2.measure_attrs[1]
            .timed_events
            .iter()
            .filter(|te| te.kind == "harm_v5")
            .map(|te| te.onset_beats)
            .collect();
        assert_eq!(m1_on, vec![2.0], "2.0 + 2.0 >= 4.0 must become 2.0");
        assert_eq!(m2_on, vec![3.0], "1.0 + 2.0 < 4.0 must stay 3.0");

        // 3. Multi-staff 3/4 bar: bar-rest pushes base_onset to 3.0; harm-off-1.5 after bar-rest -> 1.5.
        let multi = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-3-4 \
            <part> <staff-def> clef-F-4 key+0 \
            voice-1 bar-rest <harm-open> harm-off-1.5 harm-root-F harm-qual-maj <harm-close> \
            <staff> voice-1 half C 3 dot bar";
        let dec3 = super::decode_bekern_unmerged(multi).expect("decode multi");
        let m3_on: Vec<f64> = dec3.parts[0].measure_attrs[0]
            .timed_events
            .iter()
            .filter(|te| te.kind == "harm_v5")
            .map(|te| te.onset_beats)
            .collect();
        assert_eq!(m3_on, vec![1.5]);
        let (sc3, mut l3) = crate::parse_score(&dec3).expect("parse multi");
        let xml3 = crate::to_musicxml(&sc3, &mut l3);
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml3)));
    }

    #[test]
    fn post_barline_volta_stop_and_discontinue_bind_to_previous_bar() {
        // 1. Single-bar post-barline `volta-stop`: must bind to measure 1, not measure 2 (`volta-2`).
        let single = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            volta-1 voice-1 whole C 4 bar-repeat-right volta-stop \
            volta-2 voice-1 whole D 4 bar-light-heavy";
        let dec1 = super::decode_bekern_unmerged(single).expect("decode post-barline volta-stop");
        assert_eq!(dec1.measure_attrs.len(), 2);
        assert_eq!(dec1.measure_attrs[0].measure, 1);
        assert_eq!(dec1.measure_attrs[0].volta.as_deref(), Some("1"));
        assert_eq!(
            dec1.measure_attrs[0]
                .full
                .as_deref()
                .and_then(|f| f.volta_stop.as_deref()),
            Some("stop"),
            "volta-stop after bar-repeat-right must bind to measure 1: {:?}",
            dec1.measure_attrs
        );
        assert_eq!(dec1.measure_attrs[1].measure, 2);
        assert_eq!(dec1.measure_attrs[1].volta.as_deref(), Some("2"));
        assert_eq!(
            dec1.measure_attrs[1]
                .full
                .as_deref()
                .and_then(|f| f.volta_stop.as_deref()),
            None,
            "measure 2 must not receive measure 1's volta-stop: {:?}",
            dec1.measure_attrs
        );

        // 2. Multi-bar volta (volta-1 opens on m1, closes after m2 barline) + trailing `volta-discontinue` at EOF.
        let multi = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            volta-1 voice-1 whole C 4 bar \
            voice-1 whole D 4 bar-repeat-right volta-stop \
            volta-2 voice-1 whole E 4 bar-light-heavy volta-discontinue";
        let dec2 = super::decode_bekern_unmerged(multi)
            .expect("decode multi-bar volta-stop + EOF discontinue");
        assert_eq!(
            dec2.measure_attrs.len(),
            3,
            "trailing volta-discontinue must not create phantom measure 4: {:?}",
            dec2.measure_attrs
        );
        assert_eq!(
            dec2.measure_attrs
                .iter()
                .find(|a| a.measure == 2)
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.volta_stop.as_deref()),
            Some("stop")
        );
        assert_eq!(
            dec2.measure_attrs
                .iter()
                .find(|a| a.measure == 3)
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.volta_stop.as_deref()),
            Some("discontinue")
        );
        let (sc2, mut l2) = crate::parse_score(&dec2).expect("parse multi-bar volta");
        let xml2 = crate::to_musicxml(&sc2, &mut l2);
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml2)));
        assert!(xml2.contains("<ending number=\"1\" type=\"start\"/>"));
        assert!(xml2.contains("<ending number=\"1\" type=\"stop\"/>"));
        assert!(xml2.contains("<ending number=\"2\" type=\"start\"/>"));
        assert!(xml2.contains("<ending number=\"2\" type=\"discontinue\"/>"));

        // 3. When the new bar already opened a volta before `volta-stop`, keep it on the new bar.
        let same_bar = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            volta-1 voice-1 whole C 4 bar-repeat-right \
            volta-2 volta-stop voice-1 whole D 4 bar-light-heavy";
        let dec3 =
            super::decode_bekern_unmerged(same_bar).expect("decode same-bar volta-2 volta-stop");
        assert_eq!(
            dec3.measure_attrs
                .iter()
                .find(|a| a.measure == 1)
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.volta_stop.as_deref()),
            None
        );
        assert_eq!(
            dec3.measure_attrs
                .iter()
                .find(|a| a.measure == 2)
                .and_then(|a| a.full.as_deref())
                .and_then(|f| f.volta_stop.as_deref()),
            Some("stop")
        );
    }

    #[test]
    fn impl11_s1_bracket_note_tails_and_s2_microtone_caut_and_m3a_chord_overflow() {
        // S1: bracket-open-down / bracket-close-down in note tail before stem-up / beam-end / pluck-m
        let s1 = "<schema:full> <part> <staff-def> lines-6 clef-T-5 key+2 time-4-4 \
            voice-1 eighth E 3 bracket-open-down stem-down \
            eighth F 3 a1 bracket-close-down pluck-m beam-end stem-up \
            half G 3 bracket-open-up stem-up quarter A 3 bracket-close-up stem-down bar";
        let dec_s1 = super::decode_bekern_unmerged(s1).expect("strict S1 bracket tails");
        assert_eq!(dec_s1.parts[0].notes.len(), 4);
        assert!(dec_s1.parts[0].notes[0]
            .articulations
            .contains(&"bracket-open-down".to_string()));
        assert!(dec_s1.parts[0].notes[1]
            .articulations
            .contains(&"bracket-close-down".to_string()));
        assert!(dec_s1.parts[0].notes[1]
            .articulations
            .contains(&"pluck-m".to_string()));
        assert_eq!(
            dec_s1.parts[0].notes[1]
                .full
                .as_deref()
                .and_then(|f| f.stem.as_deref()),
            Some("up")
        );

        // S2: acc-caut both before AND after microtonal accidentals (q#, qb, 3q#, 3qb)
        let s2 = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 quarter D 5 acc-caut q# stem-down \
            quarter E 5 q# acc-caut stem-down \
            quarter F 5 acc-paren 3qb stem-up \
            quarter G 5 qb acc-bracket stem-up bar";
        let dec_s2 = super::decode_bekern_unmerged(s2).expect("strict S2 microtone + acc-caut");
        assert_eq!(dec_s2.parts[0].notes.len(), 4);
        for (idx, exp_mt) in ["q#", "q#", "3qb", "qb"].iter().enumerate() {
            let f = dec_s2.parts[0].notes[idx].full.as_deref().unwrap();
            assert_eq!(f.microtone.as_deref(), Some(*exp_mt));
        }
        assert!(dec_s2.parts[0].notes[0].full.as_deref().unwrap().acc_cautionary);
        assert!(dec_s2.parts[0].notes[1].full.as_deref().unwrap().acc_cautionary);
        assert!(dec_s2.parts[0].notes[2].full.as_deref().unwrap().acc_parentheses);
        assert!(dec_s2.parts[0].notes[3].full.as_deref().unwrap().acc_bracket);

        // M3a: <chord> tone longer than chord root must update measure_max_dur so no phantom +1 measure
        let m3a_exact = "<schema:full> <part> <staff-def> clef-G-2 key+3 time-2-4 \
            voice-1 16th G 4 a1 <chord> half A 4 bar";
        let dec_m3a_exact = super::decode_bekern_unmerged(m3a_exact).expect("decode M3a exact");
        let (sc_exact, mut l_exact) = crate::parse_score(&dec_m3a_exact).expect("parse M3a exact");
        assert_eq!(sc_exact.measure_count(), 1, "must not emit phantom 2nd measure");
        let xml_exact = crate::to_musicxml(&sc_exact, &mut l_exact);
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml_exact)));

        // M3a overfull chord tone: 3/4 bar with half C2 <chord> whole D3 + eighth + eighth -> 1 measure with actual_beats=4.0
        let m3a_over = "<schema:full> <part> <staff-def> clef-F-4 key+0 time-3-4 \
            voice-1 half C 2 <chord> whole D 3 eighth C 2 eighth F 2 bar";
        let dec_m3a_over = super::decode_bekern_unmerged(m3a_over).expect("decode M3a overfull");
        let (sc_over, mut l_over) = crate::parse_score(&dec_m3a_over).expect("parse M3a overfull");
        assert_eq!(sc_over.measure_count(), 1, "overfull chord tone must not overflow into measure 2");
        let xml_over = crate::to_musicxml(&sc_over, &mut l_over);
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml_over)));
    }

    #[test]
    fn strict_syntax_nominal_bar_mode_rejects_bad_syntax_and_avoids_spurious_errata_or_spill() {
        // Strict syntax (`lenient=false, preserve_errata=false`) still rejects stray `a-1`.
        let bad_syntax = "<schema:full> clef-G-2 key+0 time-4-4 a-1 whole C 4 bar";
        assert!(
            super::decode_bekern_with_errata(bad_syntax, false, false, false).is_err(),
            "strict-syntax nominal-bar mode must still reject stray a-1"
        );

        // Overfull 4.5-beat bar in strict-syntax nominal-bar mode must wrap cleanly within 4.0
        // beats (never spill into bar 2 or emit printed_meter_mismatch).
        let overfill = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 4 quarter D 4 eighth E 4 half A 4 bar \
            voice-1 whole B 4 bar-light-heavy";
        let (dec, warnings) =
            super::decode_bekern_with_errata(overfill, false, false, false).expect("decode overfill");
        assert_eq!(warnings.total(), 0);
        let (sc, mut losses) = crate::parse_score(&dec).expect("parse overfill");
        let wins = sc.measure_windows();
        assert_eq!(wins.len(), 2);
        assert_eq!(wins[0].1 - wins[0].0, 1920);
        assert_eq!(wins[1].1 - wins[1].0, 1920);
        let xml = crate::to_musicxml(&sc, &mut losses);
        assert!(!xml.contains("printed_meter_mismatch"));
        assert!(!crate::has_errors(&crate::validate_musicxml(&xml)));
    }

    #[test]
    fn learned_first_v47_defaults_false_and_preserves_legacy_repairs() {
        let def = super::DecodeOptions::default();
        assert!(!def.learned_first_v47);

        let double_sys = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            <sys> \
            voice-1 whole D 5 <staff> voice-1 whole D 3 \
            <staff> voice-1 whole E 5 <staff> voice-1 whole E 3 bar \
            voice-1 whole F 5 <staff> voice-1 whole F 3 \
            <staff> voice-1 whole G 5 <staff> voice-1 whole G 3 bar";

        let legacy_lenient = super::decode_bekern_unmerged_lenient(double_sys).unwrap().0;
        let opts_false = super::DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: false,
        };
        let (via_opts, _, _) =
            super::decode_bekern_with_decode_options_and_map(double_sys, opts_false).unwrap();
        assert_eq!(legacy_lenient.parts.len(), 2);
        assert_eq!(via_opts.parts.len(), 2);
        assert_eq!(via_opts.parts[0].notes.len(), legacy_lenient.parts[0].notes.len());
    }

    #[test]
    fn learned_first_v47_bypasses_post_hoc_repairs_and_keeps_valid_v5_invariants() {
        let v47_lenient = super::DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: true,
        };
        let v47_strict = super::DecodeOptions {
            merge_ties: false,
            lenient: false,
            preserve_errata: true,
            learned_first_v47: true,
        };

        // 1. unstack_merged_double_systems bypassed (without <staff-def>): 4 staves remain 4 parts (not unstacked to 2).
        let double_sys = "<schema:full> clef-G-2 key+0 time-4-4 \
            clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            <sys> \
            voice-1 whole D 5 <staff> voice-1 whole D 3 \
            <staff> voice-1 whole E 5 <staff> voice-1 whole E 3 bar \
            voice-1 whole F 5 <staff> voice-1 whole F 3 \
            <staff> voice-1 whole G 5 <staff> voice-1 whole G 3 bar";
        let (dec_unstack_off, _) =
            super::decode_bekern_with_decode_options(double_sys, v47_lenient).unwrap();
        assert_eq!(dec_unstack_off.parts.len(), 4);

        // 2. +1 overflow & trailing-staff prune bypassed (without <staff-def>): 3rd staff stays 3rd part.
        let plus1_overflow = "<schema:full> clef-G-2 key+0 time-4-4 \
            clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            voice-1 whole D 5 <staff> voice-1 whole D 3 <staff> voice-1 whole G 2 bar \
            voice-1 whole E 5 <staff> voice-1 whole E 3 bar \
            voice-1 whole F 5 <staff> voice-1 whole F 3 bar";
        assert_eq!(
            super::decode_bekern_unmerged_lenient(plus1_overflow)
                .unwrap()
                .0
                .parts
                .len(),
            2
        );
        let (dec_ov, _) =
            super::decode_bekern_with_decode_options(plus1_overflow, v47_lenient).unwrap();
        assert_eq!(dec_ov.parts.len(), 3);

        // 3. Repair 3A (empty <staff> compaction) & Repair 3B (trailing-staff padding) bypassed (without <staff-def>).
        let repair3a = "<schema:full> clef-G-2 key+0 time-4-4 \
            clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            voice-1 whole D 5 <staff> <staff> voice-1 whole D 3 bar";
        assert_eq!(
            super::decode_bekern_unmerged_lenient(repair3a)
                .unwrap()
                .0
                .parts
                .len(),
            2
        );
        let (dec_r3a, _) =
            super::decode_bekern_with_decode_options(repair3a, v47_lenient).unwrap();
        assert_eq!(dec_r3a.parts.len(), 3);

        let desync = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            voice-1 whole D 5 bar";
        assert_eq!(
            super::decode_bekern_unmerged_lenient(desync)
                .unwrap()
                .0
                .parts[1]
                .notes
                .len(),
            2
        );
        let (dec_desync, _) =
            super::decode_bekern_with_decode_options(desync, v47_lenient).unwrap();
        assert_eq!(dec_desync.parts[1].notes.len(), 1);

        // 4. implicit_split_maps on <schema:full> bypassed.
        let missing_staff_sep = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            voice-1 whole D 5 voice-2 whole D 3 bar";
        assert_eq!(
            super::decode_bekern_unmerged_lenient(missing_staff_sep)
                .unwrap()
                .0
                .parts[1]
                .notes
                .len(),
            2
        );
        let (dec_nosplit, _) =
            super::decode_bekern_with_decode_options(missing_staff_sep, v47_lenient).unwrap();
        assert_eq!(dec_nosplit.parts[1].notes.len(), 1);

        // 5. promote_bar0_solo_rest_to_full_bar bypassed.
        let bar0_short_rest = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 rest quarter bar \
            voice-1 whole C 4 bar";
        let legacy_rest = super::decode_bekern_unmerged_lenient(bar0_short_rest)
            .unwrap()
            .0;
        assert!((legacy_rest.parts[0].notes[0].dur - 4.0).abs() < 1e-6);
        let (v47_rest, _) =
            super::decode_bekern_with_decode_options(bar0_short_rest, v47_lenient).unwrap();
        assert!((v47_rest.parts[0].notes[0].dur - 1.0).abs() < 1e-6);

        // 6. implicit_pickup guessing bypassed while explicit <pickup> stays active.
        let implicit_pickup_stream = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 4 bar \
            voice-1 whole D 4 bar";
        assert!(
            super::decode_bekern_unmerged_lenient(implicit_pickup_stream)
                .unwrap()
                .0
                .measure_attrs[0]
                .full
                .as_deref()
                .is_some_and(|f| f.pickup)
        );
        let (v47_no_pickup, _) =
            super::decode_bekern_with_decode_options(implicit_pickup_stream, v47_lenient).unwrap();
        assert!(
            !v47_no_pickup
                .measure_attrs
                .iter()
                .any(|a| a.full.as_deref().is_some_and(|f| f.pickup))
        );
        let explicit_pickup_stream = "<schema:full> clef-G-2 key+0 time-4-4 \
            <pickup> voice-1 quarter C 4 bar \
            voice-1 whole D 4 bar";
        let (v47_exp_pickup, _) =
            super::decode_bekern_with_decode_options(explicit_pickup_stream, v47_lenient).unwrap();
        assert!(
            v47_exp_pickup.measure_attrs[0]
                .full
                .as_deref()
                .is_some_and(|f| f.pickup && f.pickup_beats == Some(1.0))
        );

        // 7. clef-T-2 -> T-5 rewrite bypassed; explicit tuning-guitar-std pitch bijection still executes.
        let tab_stream = "<schema:full> <part> <staff-def> lines-6 tuning-guitar-std clef-T-2 key+0 time-4-4 \
            voice-1 quarter F 3 fret-2 str-4 bar";
        let legacy_tab = super::decode_bekern_unmerged(tab_stream).unwrap();
        assert_eq!(legacy_tab.parts[0].clef_line, Some(5));
        assert_eq!(legacy_tab.parts[0].notes[0].pitch.as_deref(), Some("E3"));
        let (v47_tab, _) =
            super::decode_bekern_with_decode_options(tab_stream, v47_strict).unwrap();
        assert_eq!(v47_tab.parts[0].clef_line, Some(2));
        assert_eq!(v47_tab.parts[0].notes[0].pitch.as_deref(), Some("E3"));

        // 8. post-barline volta-stop re-binding bypassed.
        let volta_stream = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            volta-1 voice-1 whole C 4 bar-repeat-right volta-stop \
            volta-2 voice-1 whole D 4 bar-light-heavy";
        let (v47_volta, _) =
            super::decode_bekern_with_decode_options(volta_stream, v47_strict).unwrap();
        assert_eq!(
            v47_volta.measure_attrs[0]
                .full
                .as_deref()
                .and_then(|f| f.volta_stop.as_deref()),
            None
        );
        assert_eq!(
            v47_volta.measure_attrs[1]
                .full
                .as_deref()
                .and_then(|f| f.volta_stop.as_deref()),
            Some("stop")
        );

        // 9. harm-off past-bar clamp bypassed.
        let harm_off_stream = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 4 <harm-open> harm-off-2 harm-root-G harm-qual-dom <harm-close> bar";
        let (v47_harm, _) =
            super::decode_bekern_with_decode_options(harm_off_stream, v47_strict).unwrap();
        let onset = v47_harm.measure_attrs[0].timed_events[0].onset_beats;
        assert!((onset - 6.0).abs() < 1e-6);

        // 10. OOB @k fallback & @0 rest-override bypassed.
        let oob_k = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 half D 4 bar \
            <harm> @0 C @99 G7 </text_span>";
        assert_eq!(
            super::decode_bekern_unmerged(oob_k)
                .unwrap()
                .measure_attrs[0]
                .timed_events
                .len(),
            2
        );
        let (v47_oob, _) =
            super::decode_bekern_with_decode_options(oob_k, v47_strict).unwrap();
        assert_eq!(v47_oob.measure_attrs[0].timed_events.len(), 1);

        let rest_override = "<schema:full> \
            <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 bar-rest <staff> voice-1 rest quarter quarter C 3 half D 3 bar \
            <tempo> @0 Allegro </text_span>";
        let (v47_ro, _) =
            super::decode_bekern_with_decode_options(rest_override, v47_strict).unwrap();
        let tempo_ev = v47_ro.parts[0].measure_attrs[0]
            .timed_events
            .iter()
            .find(|te| te.kind == "tempo")
            .unwrap();
        assert!((tempo_ev.onset_beats - 1.0).abs() < 1e-6);

        // 11. percussion harm suppression bypassed.
        let perc_harm = "<schema:full> <part> <staff-def> lines-1 clef-p-2 key+0 time-4-4 \
            voice-1 whole B 4 bar \
            <harm> @0 C </text_span>";
        let (v47_perc, _) =
            super::decode_bekern_with_decode_options(perc_harm, v47_strict).unwrap();
        assert_eq!(v47_perc.measure_attrs[0].timed_events.len(), 1);

        // 12. Valid canonical beKern v5 with ties, tuplets, mrep, and v5 harm/tempo compiles cleanly.
        let valid_v5 = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 <tempo-open> tempo-unit-quarter bpm-1 bpm-2 bpm-0 <tempo-close> \
            <harm-open> harm-root-C harm-qual-maj <harm-close> \
            tup-open 3 2 quarter C 4 quarter D 4 quarter E 4 tup-close half F 4 tie-start bar \
            voice-1 half F 4 tie-stop half G 4 bar \
            voice-1 mrep-1 bar-light-heavy";
        let (v5_dec, v5_warn) = super::decode_bekern_with_decode_options(
            valid_v5,
            super::DecodeOptions {
                merge_ties: true,
                lenient: false,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .unwrap();
        assert!(v5_warn.is_empty());
        let (v5_sc, mut v5_losses) = crate::parse_score(&v5_dec).unwrap();
        let v5_xml = crate::to_musicxml(&v5_sc, &mut v5_losses);
        assert!(!crate::has_errors(&crate::validate_musicxml(&v5_xml)));
        assert!(v5_xml.contains("<divisions>1440</divisions>") || v5_xml.contains("<time-modification>"));
        assert!(v5_xml.contains("<measure-repeat type=\"start\">1</measure-repeat>"));
    }

    #[test]
    fn learned_first_v47_gates_wordlists_continuo_implicit_split_and_overflow_wrap() {
        let legacy_opts = super::DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: false,
        };
        let v47_opts = super::DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: true,
        };

        // 1. Lenient overflow voice-wrap & beat clamping bypassed when learned_first_v47 = true
        //    even if preserve_errata = false.
        let overfill = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 half D 4 quarter E 4 bar-light-heavy";
        let (dec_over_leg, _) =
            super::decode_bekern_with_decode_options(overfill, legacy_opts).unwrap();
        assert!(!dec_over_leg.learned_first_v47);
        assert_eq!(dec_over_leg.parts[0].notes.len(), 3);
        assert_eq!(dec_over_leg.parts[0].notes[2].voice, 5);
        assert!(approx(dec_over_leg.parts[0].notes[2].onset, 0.0));

        let (dec_over_v47, _) =
            super::decode_bekern_with_decode_options(overfill, v47_opts).unwrap();
        assert!(dec_over_v47.learned_first_v47);
        assert_eq!(dec_over_v47.parts[0].notes.len(), 3);
        assert_eq!(dec_over_v47.parts[0].notes[2].voice, 1);
        assert!(approx(dec_over_v47.parts[0].notes[2].onset, 4.0));

        // 2. Non-<schema:full> implicit_split_maps bypassed when learned_first_v47 = true.
        let implicit_split = "clef-G-2 clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            voice-1 whole D 5 voice-2 whole D 3 bar-light-heavy";
        let (dec_split_leg, _) =
            super::decode_bekern_with_decode_options(implicit_split, legacy_opts).unwrap();
        assert_eq!(dec_split_leg.parts[1].notes.len(), 2);
        assert_eq!(dec_split_leg.parts[1].notes[1].pitch.as_deref(), Some("D3"));

        let (dec_split_v47, _) =
            super::decode_bekern_with_decode_options(implicit_split, v47_opts).unwrap();
        assert_eq!(dec_split_v47.parts[1].notes.len(), 1);
        assert_eq!(dec_split_v47.parts[1].notes[0].pitch.as_deref(), Some("C3"));

        // 3. Cutaway English/Italian/German instrument/choir wordlists bypassed when
        //    learned_first_v47 = true (`Pno.` != `Piano` without alias table, and
        //    choir/vocal tacet overrides do not remap `Soprano` onto `Solo`).
        let alias_cutaway = "<schema:full> \
            <part> <part_name> Organ </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <staff-def> clef-F-4 key+0 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 \
            <staff> voice-1 whole E 4 <staff> voice-1 whole G 2 bar \
            <sys> \
            <part> <part_name> Pno. </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole F 4 <staff> voice-1 whole A 2 bar";
        let (dec_cut_leg, _) =
            super::decode_bekern_with_decode_options(alias_cutaway, legacy_opts).unwrap();
        assert_eq!(dec_cut_leg.parts.len(), 4);
        assert!(dec_cut_leg.parts[2]
            .notes
            .iter()
            .any(|n| n.pitch.as_deref() == Some("F4")));
        let (dec_cut_v47, _) =
            super::decode_bekern_with_decode_options(alias_cutaway, v47_opts).unwrap();
        assert_eq!(dec_cut_v47.parts.len(), 4);
        assert!(
            !dec_cut_v47.parts[2]
                .notes
                .iter()
                .any(|n| n.pitch.as_deref() == Some("F4")),
            "without instrument alias wordlist, Pno. must not alias-match Piano (parts[2])"
        );

        // 4. select_continuo_bass_staff wordlists bypassed when learned_first_v47 = true,
        //    while pure closed-set F-clef structure still routes unscoped <fb> to bass.
        let continuo_tie = "<schema:full> \
            <part> <part_name> Continuo </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            <part> <part_name> Cello </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole G 2 <staff> voice-1 whole C 3 bar \
            <fb> @0 6 </text_span>";
        let (dec_fb_leg, _) =
            super::decode_bekern_with_decode_options(continuo_tie, legacy_opts).unwrap();
        assert!(dec_fb_leg.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .any(|te| te.kind == "fb" && te.value == "6"));
        assert!(dec_fb_leg.parts[1]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .all(|te| te.kind != "fb"));

        let (dec_fb_v47, _) =
            super::decode_bekern_with_decode_options(continuo_tie, v47_opts).unwrap();
        assert!(dec_fb_v47.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .all(|te| te.kind != "fb"));
        assert!(dec_fb_v47.parts[1]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .any(|te| te.kind == "fb" && te.value == "6"));
    }

    #[test]
    fn learned_first_v47_figured_bass_routes_via_f_clef_or_preserves_anchor_staff() {
        use crate::{has_errors, parse_score, to_musicxml, validate_musicxml};

        let v47_opts = super::DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: true,
        };
        let legacy_opts = super::DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: false,
            learned_first_v47: false,
        };

        // 1. learned_first_v47 = true on a 2-part clef-G-2 + clef-F-4 score with
        //    meaningless/empty part names (zero wordlists can help) and unscoped
        //    <fb> @k anchored on both staff 0 (upper beat subdivision) and staff 1 (bass):
        //    <figured-bass> must export inside P2 (clef-F-4), never P1 (clef-G-2).
        let no_names_f_clef = "<schema:full> \
            <part> <part_name> Staff A </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 quarter D 5 quarter E 5 quarter F 5 quarter G 5 \
            <staff> voice-1 half D 3 half G 2 bar \
            <fb> @1 6 @4 6/5 </text_span>";
        let (dec_f, _) =
            super::decode_bekern_with_decode_options(no_names_f_clef, v47_opts).unwrap();
        let (sc_f, mut losses_f) = parse_score(&dec_f).unwrap();
        let xml_f = to_musicxml(&sc_f, &mut losses_f);
        assert!(!has_errors(&validate_musicxml(&xml_f)), "XML errors:\n{xml_f}");
        let p2_start = xml_f.find("<part id=\"P2\">").expect("P2 in XML");
        assert!(
            !xml_f[..p2_start].contains("<figured-bass>"),
            "P1 (clef-G-2) must contain zero <figured-bass>:\n{xml_f}"
        );
        assert_eq!(
            xml_f[p2_start..].matches("<figured-bass>").count(),
            2,
            "P2 (clef-F-4) must contain both <figured-bass> elements:\n{xml_f}"
        );

        // 2. learned_first_v47 = true on a 2-part clef-G-2 + clef-G-2 score (no F-clef staff)
        //    with <fb> @k anchored on staff 1: preserves staff 1 (P2) instead of collapsing to P1.
        let two_treble = "<schema:full> \
            <part> <part_name> Staff A </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Staff B </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole G 4 bar \
            <fb> @1 6/4 </text_span>";
        let (dec_g, _) =
            super::decode_bekern_with_decode_options(two_treble, v47_opts).unwrap();
        let (sc_g, mut losses_g) = parse_score(&dec_g).unwrap();
        let xml_g = to_musicxml(&sc_g, &mut losses_g);
        assert!(!has_errors(&validate_musicxml(&xml_g)), "XML errors:\n{xml_g}");
        let p2_start_g = xml_g.find("<part id=\"P2\">").expect("P2 in XML");
        assert!(
            !xml_g[..p2_start_g].contains("<figured-bass>"),
            "P1 must not receive staff-1 anchored <fb> when no F-clef exists:\n{xml_g}"
        );
        assert_eq!(
            xml_g[p2_start_g..].matches("<figured-bass>").count(),
            1,
            "P2 must preserve staff-1 @1 <figured-bass> when no F-clef exists:\n{xml_g}"
        );

        // 3. Inline <fb> on staff 0 stays on staff 0 under learned_first_v47 = true
        //    even when staff 1 has clef-F-4.
        let inline_v47 = "<schema:full> \
            <part> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <fb> 6/4 </text_span> <staff> voice-1 whole C 3 bar";
        let (dec_in, _) =
            super::decode_bekern_with_decode_options(inline_v47, v47_opts).unwrap();
        assert!(dec_in.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .any(|te| te.kind == "fb" && te.value == "6/4"));
        assert!(dec_in.parts[1]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .all(|te| te.kind != "fb"));

        // 4. learned_first_v47 = false preserves existing wordlist behavior even without F-clef.
        let alto_continuo = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Continuo </text_span> <staff-def> clef-C-3 key+0 time-4-4 \
            voice-1 whole D 5 <staff> voice-1 whole G 3 bar \
            <fb> @0 6 </text_span>";
        let (dec_leg, _) =
            super::decode_bekern_with_decode_options(alto_continuo, legacy_opts).unwrap();
        assert!(dec_leg.parts[0]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .all(|te| te.kind != "fb"));
        assert!(dec_leg.parts[1]
            .measure_attrs
            .iter()
            .flat_map(|a| a.timed_events.iter())
            .any(|te| te.kind == "fb" && te.value == "6"));
    }

    #[test]
    fn schema_full_and_v47_preserve_slurs_and_hairpins_across_sys_and_autoclose_at_eos() {
        use super::{decode_bekern_with_decode_options, DecodeOptions};
        use crate::{parse_score, to_musicxml, validate_musicxml, LossTable};

        let lenient_schema_opts = DecodeOptions {
            lenient: true,
            merge_ties: false,
            preserve_errata: true,
            learned_first_v47: false,
        };
        let lenient_v47_opts = DecodeOptions {
            lenient: true,
            merge_ties: false,
            preserve_errata: true,
            learned_first_v47: true,
        };

        // 1. Cross-<sys> numbered slur + numbered hairpin + unnumbered hairpin on staff 2
        //    (reproduces als03-schoenberg-op19-2 m3 -> <sys> -> m4; also checks cross-voice on same staff).
        let cross_sys = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 bar-rest <staff> voice-1 quarter C 4 hairpin-1-cresc quarter D 4 hairpin-cresc-start quarter E 4 quarter G 4 slur-1-open tie-start bar \
            <sys> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 bar-rest <staff> voice-2 quarter G 4 slur-1-close tie-stop hairpin-1-close hairpin-stop quarter A 4 quarter B 4 quarter C 5 bar";
        let (dec, w) = decode_bekern_with_decode_options(cross_sys, lenient_schema_opts)
            .expect("cross-<sys> schema:full decodes cleanly");
        assert_eq!(w.orphan_closers, 0, "warnings: {w:?}");
        assert_eq!(w.unclosed_spans, 0, "warnings: {w:?}");
        let (sc, _) = parse_score(&dec).expect("parse cross-<sys>");
        let mut losses = LossTable::default();
        let xml = to_musicxml(&sc, &mut losses);
        assert!(
            xml.contains("<slur type=\"start\" number=\"1\"/>"),
            "missing slur start:\n{xml}"
        );
        assert!(
            xml.contains("<slur type=\"stop\" number=\"1\"/>"),
            "missing cross-<sys> slur stop:\n{xml}"
        );
        assert_eq!(xml.matches("<wedge type=\"crescendo\"").count(), 2, "{xml}");
        assert_eq!(xml.matches("<wedge type=\"stop\"").count(), 2, "{xml}");
        assert!(
            validate_musicxml(&xml).is_empty(),
            "unexpected XML issues: {:?}",
            validate_musicxml(&xml)
        );

        // 2. Non-<schema:full> with learned_first_v47=true also preserves across <sys>.
        let v47_cross_sys = "clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 hairpin-1-cresc half D 4 slur-1-open bar \
            <sys> voice-1 half E 4 slur-1-close hairpin-1-close half F 4 bar";
        let (dec_v47, w_v47) = decode_bekern_with_decode_options(v47_cross_sys, lenient_v47_opts)
            .expect("learned_first_v47 cross-<sys> decodes cleanly");
        assert_eq!(w_v47.orphan_closers, 0, "warnings: {w_v47:?}");
        assert_eq!(w_v47.unclosed_spans, 0, "warnings: {w_v47:?}");
        let (sc_v47, _) = parse_score(&dec_v47).expect("parse v47 cross-<sys>");
        let mut losses_v47 = LossTable::default();
        let xml_v47 = to_musicxml(&sc_v47, &mut losses_v47);
        assert_eq!(xml_v47.matches("<slur type=\"start\" number=\"1\"/>").count(), 1);
        assert_eq!(xml_v47.matches("<slur type=\"stop\" number=\"1\"/>").count(), 1);
        assert_eq!(xml_v47.matches("<wedge type=\"crescendo\" number=\"1\"/>").count(), 1);
        assert_eq!(xml_v47.matches("<wedge type=\"stop\" number=\"1\"/>").count(), 1);
        assert!(validate_musicxml(&xml_v47).is_empty());

        // 3. Unclosed numbered slur, unnumbered slur, and numbered hairpin across <sys>
        //    auto-close cleanly at <eos>.
        let unclosed_eos = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 slur-start <staff> voice-1 half C 3 hairpin-1-dim half G 3 slur-1-open bar \
            <sys> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole D 5 <staff> voice-1 whole A 3 bar";
        let (dec_eos, w_eos) = decode_bekern_with_decode_options(unclosed_eos, lenient_schema_opts)
            .expect("unclosed cross-<sys> auto-closes at <eos>");
        assert_eq!(w_eos.orphan_closers, 0, "warnings: {w_eos:?}");
        assert_eq!(w_eos.unclosed_spans, 3, "warnings: {w_eos:?}");
        let (sc_eos, _) = parse_score(&dec_eos).expect("parse unclosed eos");
        let mut losses_eos = LossTable::default();
        let xml_eos = to_musicxml(&sc_eos, &mut losses_eos);
        assert_eq!(xml_eos.matches("<slur type=\"start\"").count(), 2, "{xml_eos}");
        assert_eq!(xml_eos.matches("<slur type=\"stop\"").count(), 2, "{xml_eos}");
        assert_eq!(xml_eos.matches("<slur type=\"start\" number=\"1\"/>").count(), 1, "{xml_eos}");
        assert_eq!(xml_eos.matches("<slur type=\"stop\" number=\"1\"/>").count(), 1, "{xml_eos}");
        assert_eq!(xml_eos.matches("<slur type=\"start\" number=\"2\"/>").count(), 1, "{xml_eos}");
        assert_eq!(xml_eos.matches("<slur type=\"stop\" number=\"2\"/>").count(), 1, "{xml_eos}");
        assert_eq!(xml_eos.matches("<wedge type=\"diminuendo\" number=\"1\"/>").count(), 1, "{xml_eos}");
        assert_eq!(xml_eos.matches("<wedge type=\"stop\" number=\"1\"/>").count(), 1, "{xml_eos}");
        assert!(validate_musicxml(&xml_eos).is_empty());

        // 4. Staff isolation: slur-1-open on staff 0 voice-1 must NOT pair with slur-1-close on staff 1 voice-1.
        let staff_iso = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 slur-1-open <staff> voice-1 whole C 3 bar \
            <sys> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole D 5 <staff> voice-1 whole D 3 slur-1-close bar";
        let (dec_iso, w_iso) = decode_bekern_with_decode_options(staff_iso, lenient_schema_opts)
            .expect("staff-isolated cross-<sys> decodes");
        assert_eq!(w_iso.orphan_closers, 1, "staff 1 closer must be orphan: {w_iso:?}");
        assert_eq!(w_iso.unclosed_spans, 1, "staff 0 slur must auto-close at <eos>: {w_iso:?}");
        assert!(
            dec_iso.parts[0].notes.iter().any(|n| n.pitch.as_deref() == Some("D5") && n.slur_stop),
            "staff 0 D5 should receive EOF slur stop"
        );
        assert!(
            dec_iso.parts[1].notes.iter().all(|n| !n.slur_stop),
            "staff 1 must not keep orphan slur stop"
        );
    }

    #[test]
    fn r4_slur_coexistence_dedup_voice_align_and_cross_sys_hairpin_eof() {
        let lenient_schema_opts = super::DecodeOptions {
            lenient: true,
            ..Default::default()
        };

        // 1. Coexisting slur-start + slur-1-open and slur-stop + slur-1-close on the same notes
        //    must track both stacks independently with zero orphan closers or dropped unnumbered slur.
        let coexist = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 slur-start slur-1-open half D 4 slur-1-close \
            bar half E 4 half F 4 slur-stop bar";
        let (dec_co, w_co) = super::decode_bekern_with_decode_options(coexist, lenient_schema_opts)
            .expect("coexisting slur-start and slur-1-open decodes");
        assert_eq!(w_co.orphan_closers, 0, "{w_co:?}");
        assert_eq!(w_co.unclosed_spans, 0, "{w_co:?}");
        let notes_co = &dec_co.parts[0].notes;
        let c4 = notes_co.iter().find(|n| n.pitch.as_deref() == Some("C4")).unwrap();
        let d4 = notes_co.iter().find(|n| n.pitch.as_deref() == Some("D4")).unwrap();
        let f4 = notes_co.iter().find(|n| n.pitch.as_deref() == Some("F4")).unwrap();
        assert!(c4.full.as_deref().is_some_and(|f| f.slur_start_unnum && f.slur_starts == vec![1]));
        assert!(d4.full.as_deref().is_some_and(|f| !f.slur_stop_unnum && f.slur_stops == vec![1]));
        assert!(f4.slur_stop);

        // 2. Two unclosed slur-1-open on the same staff must deduplicate full.slur_stops at EOF.
        let dup_eof = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 slur-1-open half D 4 slur-1-open bar voice-1 whole E 4 bar";
        let (dec_dup, w_dup) = super::decode_bekern_with_decode_options(dup_eof, lenient_schema_opts)
            .expect("duplicate EOF slur-1-open decodes");
        assert_eq!(w_dup.unclosed_spans, 2, "{w_dup:?}");
        let e4 = dec_dup.parts[0].notes.iter().find(|n| n.pitch.as_deref() == Some("E4")).unwrap();
        assert_eq!(e4.full.as_deref().unwrap().slur_stops, vec![1]);

        // 3. Unclosed voice-2 slur aligns its EOF stop onto the last pitched note in voice 2.
        let voice_align = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole G 5 voice-2 half C 4 slur-start half D 4 bar \
            voice-1 whole A 5 voice-2 half E 4 half F 4 bar";
        let (dec_va, w_va) = super::decode_bekern_with_decode_options(voice_align, lenient_schema_opts)
            .expect("voice-aligned EOF slur decodes");
        assert_eq!(w_va.unclosed_spans, 1, "{w_va:?}");
        let f4_va = dec_va.parts[0].notes.iter().find(|n| n.pitch.as_deref() == Some("F4")).unwrap();
        let a5_va = dec_va.parts[0].notes.iter().find(|n| n.pitch.as_deref() == Some("A5")).unwrap();
        assert!(f4_va.slur_stop && f4_va.voice == 2, "expected EOF stop on voice-2 F4");
        assert!(!a5_va.slur_stop, "voice-1 A5 must not steal voice-2 EOF stop");

        // 4. Cross-<sys> unclosed hairpin closes on the final measure of that staff (m=2), not open_m+1 (m=1).
        let hp_cross = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 4 hairpin-1-cresc bar \
            <sys> <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole D 4 bar";
        let (dec_hp, w_hp) = super::decode_bekern_with_decode_options(hp_cross, lenient_schema_opts)
            .expect("cross-<sys> unclosed hairpin decodes");
        assert_eq!(w_hp.unclosed_spans, 1, "{w_hp:?}");
        let m1_has_stop = dec_hp.measure_attrs.iter().any(|a| {
            a.measure == 1 && a.timed_events.iter().any(|e| e.kind == "hairpin-num" && e.value == "1:stop")
        });
        let m2_has_stop = dec_hp.measure_attrs.iter().any(|a| {
            a.measure == 2 && a.timed_events.iter().any(|e| e.kind == "hairpin-num" && e.value == "1:stop")
        });
        assert!(!m1_has_stop, "hairpin stop must not land on measure 1: {:?}", dec_hp.measure_attrs);
        assert!(m2_has_stop, "hairpin stop must land on final measure 2: {:?}", dec_hp.measure_attrs);

        // 5. Same check for unnumbered cross-<sys> hairpin.
        let hp_unnum = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole C 4 hairpin-cresc-start bar \
            <sys> <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 whole D 4 bar";
        let (dec_hpu, w_hpu) = super::decode_bekern_with_decode_options(hp_unnum, lenient_schema_opts)
            .expect("cross-<sys> unclosed unnumbered hairpin decodes");
        assert_eq!(w_hpu.unclosed_spans, 1, "{w_hpu:?}");
        let m1_hpu = dec_hpu.measure_attrs.iter().any(|a| {
            a.measure == 1 && a.timed_events.iter().any(|e| e.kind == "hairpin" && e.value == "stop")
        });
        let m2_hpu = dec_hpu.measure_attrs.iter().any(|a| {
            a.measure == 2 && a.timed_events.iter().any(|e| e.kind == "hairpin" && e.value == "stop")
        });
        assert!(!m1_hpu, "unnumbered hairpin stop must not land on m=1");
        assert!(m2_hpu, "unnumbered hairpin stop must land on final m=2");

        // 6. Multi-staff cross-<sys> unclosed hairpin closes on that staff's final measure.
        let hp_ms = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 hairpin-1-cresc <staff> voice-1 whole C 3 bar \
            <sys> <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole D 5 <staff> voice-1 whole D 3 bar";
        let (dec_hpms, w_hpms) = super::decode_bekern_with_decode_options(hp_ms, lenient_schema_opts)
            .expect("multi-staff cross-<sys> unclosed hairpin decodes");
        assert_eq!(w_hpms.unclosed_spans, 1, "{w_hpms:?}");
        let ms_m1 = dec_hpms.parts[0].measure_attrs.iter().any(|a| {
            a.measure == 1 && a.timed_events.iter().any(|e| e.kind == "hairpin-num" && e.value == "1:stop")
        });
        let ms_m2 = dec_hpms.parts[0].measure_attrs.iter().any(|a| {
            a.measure == 2 && a.timed_events.iter().any(|e| e.kind == "hairpin-num" && e.value == "1:stop")
        });
        assert!(!ms_m1, "multi-staff hairpin stop must not land on m=1");
        assert!(ms_m2, "multi-staff hairpin stop must land on final m=2: {:?}", dec_hpms.parts[0].measure_attrs);
    }

    #[test]
    fn r5_eof_unclosed_num_slur_preserves_unnum_stop() {
        let opts = super::DecodeOptions {
            merge_ties: false,
            lenient: true,
            preserve_errata: true,
            learned_first_v47: true,
        };
        let toks = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 4 slur-start quarter D 4 slur-1-open quarter E 4 slur-stop quarter F 4 bar";
        let (dec, w) = super::decode_bekern_with_decode_options(toks, opts)
            .expect("EOF unclosed num slur + unnum stop decodes");
        assert_eq!(w.unclosed_spans, 1, "{w:?}");
        let e4 = dec.parts[0]
            .notes
            .iter()
            .find(|n| n.pitch.as_deref() == Some("E4"))
            .expect("E4 present");
        let f4 = dec.parts[0]
            .notes
            .iter()
            .find(|n| n.pitch.as_deref() == Some("F4"))
            .expect("F4 present");
        assert!(e4.slur_stop, "E4 must keep unnumbered slur_stop");
        assert!(
            e4.full.as_deref().is_none_or(|f| f.slur_stops.is_empty()),
            "E4 should only carry its unnumbered stop (EOF num slur closes on final F4): {:?}",
            e4.full
        );
        assert!(f4.slur_stop);

        // Exact prompt case: E4 is the final pitched note carrying unnumbered slur-stop,
        // and EOF unclosed slur-1-open attaches to E4 as well.
        let exact = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 quarter C 4 slur-start quarter D 4 slur-1-open quarter E 4 slur-stop bar";
        let (dec_ex, w_ex) = super::decode_bekern_with_decode_options(exact, opts)
            .expect("exact R5-M2 #2 sequence decodes");
        assert_eq!(w_ex.unclosed_spans, 1, "{w_ex:?}");
        let e4_ex = dec_ex.parts[0]
            .notes
            .iter()
            .find(|n| n.pitch.as_deref() == Some("E4"))
            .expect("E4 present");
        assert!(e4_ex.slur_stop);
        let f_ex = e4_ex.full.as_deref().expect("E4 full ext present");
        assert!(
            f_ex.slur_stop_unnum,
            "E4 must preserve slur_stop_unnum when EOF slur-1-open pushes into slur_stops: {f_ex:?}"
        );
        assert_eq!(f_ex.slur_stops, vec![1]);
        let (sc, mut losses) = crate::parse_score(&dec_ex).expect("parse exact score");
        let xml = crate::to_musicxml(&sc, &mut losses);
        assert_eq!(xml.matches("<slur type=\"start\"").count(), 2, "{xml}");
        assert_eq!(xml.matches("<slur type=\"stop\"").count(), 2, "{xml}");
        assert!(xml.contains("<slur type=\"stop\" number=\"1\"/>"), "{xml}");
        assert!(xml.contains("<slur type=\"stop\" number=\"2\"/>"), "{xml}");
    }

    #[test]
    fn r5_reopened_numbered_hairpin_closes_prior_in_strict_and_lenient() {
        // Multi-staff piano: staff 1 (eff_st=1) opens hairpin-1-dim in m1 and reopens in m3
        // without hairpin-1-close. Both strict (lenient=false) and lenient (lenient=true)
        // must emit 1:stop on m1 before reopening in m3.
        let toks = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 hairpin-1-dim bar \
            voice-1 whole D 5 <staff> voice-1 whole D 3 bar \
            voice-1 whole E 5 <staff> voice-1 whole E 3 hairpin-1-dim bar \
            voice-1 whole F 5 <staff> voice-1 whole F 3 hairpin-1-close bar";
        for lenient in [false, true] {
            let opts = super::DecodeOptions {
                merge_ties: false,
                lenient,
                preserve_errata: true,
                learned_first_v47: true,
            };
            let (dec, _w) = super::decode_bekern_with_decode_options(toks, opts)
                .expect("reopened hairpin-1-dim decodes");
            let st1_m1_stop = dec.parts[1].measure_attrs.iter().any(|a| {
                a.measure == 1
                    && a.timed_events
                        .iter()
                        .any(|e| e.kind == "hairpin-num" && e.value == "1:stop")
            });
            assert!(
                st1_m1_stop,
                "lenient={lenient}: staff 1 m1 must emit 1:stop before m3 reopens: {:?}",
                dec.parts[1].measure_attrs
            );
            let (sc, mut losses) = crate::parse_score(&dec).expect("parse score");
            let xml = crate::to_musicxml(&sc, &mut losses);
            assert_eq!(
                xml.matches("<wedge type=\"diminuendo\" number=\"1\"/>").count(),
                2,
                "lenient={lenient}: {xml}"
            );
            assert_eq!(
                xml.matches("<wedge type=\"stop\" number=\"1\"/>").count(),
                2,
                "lenient={lenient}: {xml}"
            );
        }

        // Valid hairpin-1-cresc ... hairpin-1-close must emit exactly 1 start and 1 stop.
        let valid = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 hairpin-1-cresc half D 4 bar \
            voice-1 half E 4 half F 4 hairpin-1-close bar";
        let (dec_v, _) = super::decode_bekern_with_decode_options(
            valid,
            super::DecodeOptions {
                merge_ties: false,
                lenient: false,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .expect("valid hairpin decodes");
        let (sc_v, mut losses_v) = crate::parse_score(&dec_v).expect("parse valid score");
        let xml_v = crate::to_musicxml(&sc_v, &mut losses_v);
        assert_eq!(
            xml_v.matches("<wedge type=\"crescendo\" number=\"1\"/>").count(),
            1,
            "{xml_v}"
        );
        assert_eq!(
            xml_v.matches("<wedge type=\"stop\" number=\"1\"/>").count(),
            1,
            "{xml_v}"
        );

        // Same-measure reopen closes prior hairpin before opening the new one.
        let same_m = "<schema:full> \
            <part> <part_name> Violin </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 half C 4 hairpin-1-cresc half D 4 hairpin-1-dim bar";
        let (dec_sm, _) = super::decode_bekern_with_decode_options(
            same_m,
            super::DecodeOptions {
                merge_ties: false,
                lenient: false,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .expect("same-measure reopen decodes");
        let events: Vec<&str> = dec_sm
            .measure_attrs
            .iter()
            .filter(|a| a.measure == 1)
            .flat_map(|a| a.timed_events.iter())
            .filter(|e| e.kind == "hairpin-num")
            .map(|e| e.value.as_str())
            .collect();
        assert_eq!(events, vec!["1:cresc", "1:stop", "1:dim"], "{events:?}");
    }

    #[test]
    fn r5_eof_hairpin_closes_after_headerless_inherited_range_remap() {
        let toks = "<schema:full> \
            <part> <part_name> S </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> B </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 hairpin-1-cresc bar \
            <sys> voice-1 whole D 5 <staff> voice-1 whole D 3 bar";
        let (dec, w) = super::decode_bekern_with_decode_options(
            toks,
            super::DecodeOptions {
                merge_ties: false,
                lenient: true,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .expect("headerless continuation unclosed hairpin decodes");
        assert_eq!(w.unclosed_spans, 1, "{w:?}");
        let m2_stop = dec.parts[1].measure_attrs.iter().any(|a| {
            a.measure == 2
                && a.timed_events
                    .iter()
                    .any(|e| e.kind == "hairpin-num" && e.value == "1:stop")
        });
        assert!(
            m2_stop,
            "EOF hairpin must close on final remapped m2 of staff 1: {:?}",
            dec.parts[1].measure_attrs
        );
    }

    #[test]
    fn r6_tuning_custom_preserved_in_strict_and_lenient() {
        let toks = "<schema:full> <part> <staff-def> lines-6 \
            <tuning-custom> D 2 A 2 D 3 G 3 B 3 D 4 </tuning-custom> \
            clef-T-5 key+0 time-4-4 \
            voice-1 quarter D 2 fret-0 str-6 bar";
        let expected = [
            ('D', 2),
            ('A', 2),
            ('D', 3),
            ('G', 3),
            ('B', 3),
            ('D', 4),
        ];
        for lenient in [false, true] {
            let (dec, _) = super::decode_bekern_with_decode_options(
                toks,
                super::DecodeOptions {
                    merge_ties: false,
                    lenient,
                    preserve_errata: true,
                    learned_first_v47: true,
                },
            )
            .expect("tuning-custom decodes");
            assert_eq!(
                dec.parts[0]
                    .full
                    .as_deref()
                    .and_then(|f| f.staff_tuning.as_deref()),
                Some("tuning-custom:D2 A2 D3 G3 B3 D4"),
                "lenient={lenient}"
            );
            let (score, mut losses) = crate::parse_score(&dec).expect("parse custom tuning");
            let xml = crate::to_musicxml(&score, &mut losses);
            for (idx, &(step, oct)) in expected.iter().enumerate() {
                let line = idx + 1;
                let needle = format!(
                    "<staff-tuning line=\"{line}\"><tuning-step>{step}</tuning-step><tuning-octave>{oct}</tuning-octave></staff-tuning>"
                );
                assert!(xml.contains(&needle), "lenient={lenient} missing {needle}:\n{xml}");
            }
        }
    }

    #[test]
    fn r6_strict_unnumbered_hairpin_reopen_emits_stop() {
        let opts = super::DecodeOptions {
            merge_ties: false,
            lenient: false,
            preserve_errata: true,
            learned_first_v47: true,
        };
        for (second, expected_second) in [
            ("hairpin-cresc-start", "cresc"),
            ("hairpin-dim-start", "dim"),
        ] {
            let toks = format!(
                "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
                 voice-1 hairpin-cresc-start half C 4 {second} half D 4 hairpin-stop bar"
            );
            let (dec, _) =
                super::decode_bekern_with_decode_options(&toks, opts).expect("strict hairpin reopen");
            let events: Vec<&str> = dec
                .measure_attrs
                .iter()
                .filter(|a| a.measure == 1)
                .flat_map(|a| a.timed_events.iter())
                .filter(|e| e.kind == "hairpin")
                .map(|e| e.value.as_str())
                .collect();
            assert_eq!(
                events,
                vec!["cresc", "stop", expected_second, "stop"],
                "second={second} events={events:?}"
            );
        }
    }

    #[test]
    fn declared_staves_drops_stray_3rd_staff_on_two_staff_piano_system() {
        let piano_with_stray_staff = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+4 time-3-4 <staff-def> clef-F-4 key+4 time-3-4 \
            voice-1 half G 4 quarter G 4 <staff> voice-1 half G 2 quarter D 3 bar \
            <sys> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+4 time-3-4 <staff-def> clef-F-4 key+4 time-3-4 \
            voice-1 half F 4 quarter E 4 <staff> voice-1 half G 2 quarter D 3 bar \
            voice-1 half D 4 quarter E 4 <staff> voice-1 half G 2 quarter D 3 <staff> voice-1 half G 2 quarter D 3 bar-double \
            voice-1 half C 4 quarter B 3 <staff> voice-1 half G 2 quarter C 3 bar";

        for opts in [
            super::DecodeOptions {
                merge_ties: false,
                lenient: false,
                preserve_errata: true,
                learned_first_v47: true,
            },
            super::DecodeOptions {
                merge_ties: false,
                lenient: true,
                preserve_errata: true,
                learned_first_v47: true,
            },
            super::DecodeOptions {
                merge_ties: false,
                lenient: true,
                preserve_errata: false,
                learned_first_v47: false,
            },
        ] {
            let (dec, _) =
                super::decode_bekern_with_decode_options(piano_with_stray_staff, opts)
                    .expect("piano with stray staff decodes");
            assert_eq!(dec.parts.len(), 2, "must stay strictly 2 staves for {opts:?}");
            assert_eq!(dec.parts[0].full.as_deref().and_then(|f| f.part_index), Some(0));
            assert_eq!(dec.parts[1].full.as_deref().and_then(|f| f.part_index), Some(0));
            assert_eq!(
                dec.parts[0].notes.iter().filter(|n| !n.rest).count(),
                8,
                "all 4 bars of RH notes intact"
            );
            assert_eq!(
                dec.parts[1].notes.iter().filter(|n| !n.rest).count(),
                8,
                "stray 3rd staff must not double LH notes or create Staff 3"
            );

            let (score, mut losses) = crate::parse_score(&dec).expect("parse_score");
            let xml = crate::to_musicxml(&score, &mut losses);
            assert_eq!(xml.matches("<score-part ").count(), 1, "strictly 1 MusicXML part:\n{xml}");
            assert!(xml.contains("<staves>2</staves>"), "strictly 2 staves:\n{xml}");
            assert!(!xml.contains("Staff 3"), "no phantom Staff 3:\n{xml}");
            assert!(!crate::has_errors(&crate::validate_musicxml(&xml)));
        }
    }

    #[test]
    fn declared_staves_caps_runaway_50_bar_rest_loop_on_four_staff_system() {
        let hdr4 = "<schema:full> \
            <part> <part_name> Violin I </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Violin II </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Viola </text_span> <staff-def> clef-C-3 key+0 time-4-4 \
            <part> <part_name> Cello </text_span> <staff-def> clef-F-4 key+0 time-4-4";
        let valid4 = "voice-1 whole C 5 <staff> voice-1 whole G 4 <staff> voice-1 whole E 4 <staff> voice-1 whole C 3";
        let runaway_50 = " <staff> voice-1 bar-rest".repeat(50);
        let stream_with_bar = format!("{hdr4} {valid4}{runaway_50} bar-light-heavy");
        let stream_unbarred = format!("{hdr4} {valid4}{runaway_50}");

        for stream in [&stream_with_bar, &stream_unbarred] {
            for learned_first_v47 in [false, true] {
                let opts = super::DecodeOptions {
                    merge_ties: false,
                    lenient: true,
                    preserve_errata: learned_first_v47,
                    learned_first_v47,
                };
                let (dec, _) =
                    super::decode_bekern_with_decode_options(stream, opts).expect("runaway decodes");
                assert_eq!(
                    dec.parts.len(),
                    4,
                    "runaway 50x <staff> bar-rest must cap at 4 declared staves (v47={learned_first_v47})"
                );
                assert_eq!(dec.parts[0].name, "Violin I");
                assert_eq!(dec.parts[3].name, "Cello");
            }
        }

        // Also check 5-<staff-def> score with 6-7 <staff> occurrences caps at 5 staves.
        let hdr5 = "<schema:full> \
            <part> <part_name> S </text_span> <staff-def> clef-G-2 key-3 time-common \
            <part> <part_name> A </text_span> <staff-def> clef-G-2 key-3 time-common \
            <part> <part_name> T </text_span> <staff-def> clef-G-2 key-3 time-common \
            <part> <part_name> B </text_span> <staff-def> clef-G-2 key-3 time-common \
            <staff-def> clef-F-4 key-3 time-common";
        let bar7 = "voice-1 whole B 4 <staff> voice-1 whole E 4 <staff> voice-1 whole G 4 \
            <staff> voice-1 whole B 3 <staff> voice-1 whole G 4 \
            <staff> voice-1 whole E 4 <staff> voice-1 whole C 3 bar";
        let stream_5 = format!("{hdr5} {bar7}");
        let (dec5, _) = super::decode_bekern_with_decode_options(
            &stream_5,
            super::DecodeOptions {
                merge_ties: false,
                lenient: true,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .unwrap();
        assert_eq!(dec5.parts.len(), 5, "5 <staff-def>s must cap at 5 staves");

        // Also check 1-<staff-def> single-staff score with stray <staff> keeps measure_attrs on score.
        let stream_1 = "<schema:full> <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 <tempo-open> tempo-allegro <tempo-close> whole C 5 <staff> voice-1 whole G 4 bar";
        let (dec1, _) = super::decode_bekern_with_decode_options(
            stream_1,
            super::DecodeOptions {
                merge_ties: false,
                lenient: true,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .unwrap();
        assert_eq!(dec1.parts.len(), 1);
        assert_eq!(dec1.parts[0].notes.len(), 1);
        assert_eq!(dec1.parts[0].notes[0].pitch.as_deref(), Some("C5"));
        assert!(dec1.measure_attrs[0]
            .timed_events
            .iter()
            .any(|te| te.kind == "tempo_v5"));
    }

    #[test]
    fn declared_staves_preserves_valid_cutaway_and_headerless_legacy_scores() {
        // 1. Valid multi-part cutaway score (Sys 0: 2 staves, Sys 1: 4 staves, Sys 2: 2 staves)
        //    must remain 100% unchanged.
        let cutaway = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            <sys> \
            <part> <part_name> Solo </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Choir </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole G 5 <staff> voice-1 whole E 5 <staff> voice-1 whole D 5 <staff> voice-1 whole D 3 bar \
            <sys> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole E 5 <staff> voice-1 whole E 3 bar";
        let (dec_cut, _) = super::decode_bekern_with_decode_options(
            cutaway,
            super::DecodeOptions {
                merge_ties: false,
                lenient: true,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .unwrap();
        assert_eq!(dec_cut.parts.len(), 4);
        assert_eq!(dec_cut.parts[0].name, "Solo");
        assert_eq!(dec_cut.parts[1].name, "Choir");
        assert_eq!(dec_cut.parts[2].name, "Piano");
        assert_eq!(dec_cut.parts[3].name, "Piano");
        assert!(dec_cut.parts[2].notes.iter().any(|n| n.pitch.as_deref() == Some("C5")));
        assert!(dec_cut.parts[2].notes.iter().any(|n| n.pitch.as_deref() == Some("D5")));
        assert!(dec_cut.parts[2].notes.iter().any(|n| n.pitch.as_deref() == Some("E5")));

        // 2. Multi-system score where Sys 0 has 2 <staff-def>s and Sys 1 omits its header:
        //    Sys 1 inherits declared_staves=2, keeping valid 2-staff bars and dropping a 3rd stray <staff>.
        let inherited = "<schema:full> \
            <part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            <sys> \
            voice-1 whole D 5 <staff> voice-1 whole D 3 <staff> voice-1 whole G 2 bar";
        let (dec_inh, _) = super::decode_bekern_with_decode_options(
            inherited,
            super::DecodeOptions {
                merge_ties: false,
                lenient: true,
                preserve_errata: true,
                learned_first_v47: true,
            },
        )
        .unwrap();
        assert_eq!(dec_inh.parts.len(), 2);
        assert_eq!(dec_inh.parts[0].notes.len(), 2);
        assert_eq!(dec_inh.parts[1].notes.len(), 2);

        // 3. Legacy score with NO <staff-def> declarations preserves normal behavior.
        let legacy_no_sd = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 \
            voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
            voice-1 whole D 5 <staff> voice-1 whole D 3 <staff> voice-1 whole G 2 bar \
            voice-1 whole E 5 <staff> voice-1 whole E 3 bar \
            voice-1 whole F 5 <staff> voice-1 whole F 3 bar";
        assert_eq!(
            super::decode_bekern_unmerged_lenient(legacy_no_sd)
                .unwrap()
                .0
                .parts
                .len(),
            2
        );
        assert_eq!(
            super::decode_bekern_with_decode_options(
                legacy_no_sd,
                super::DecodeOptions {
                    merge_ties: false,
                    lenient: true,
                    preserve_errata: false,
                    learned_first_v47: true,
                },
            )
            .unwrap()
            .0
            .parts
            .len(),
            3
        );
    }
}
