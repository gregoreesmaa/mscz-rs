//! Pure `bekern+` post-decode sanitization, cross-page header carryover,
//! and measure-by-measure compile fallback helpers.
//!
//! Pure `std` Rust (WASM-safe, zero external crates). Ports all logic from
//! `web/src/bekern_sanitize.ts` and `web/src/worker_compile_fallback.ts`
//! with behavioral parity.

use crate::token_class::{
    classify_bekern_token, is_acc_reg_body, is_alter_token, is_bar_close_token, is_boundary_stop,
    is_clef_token, is_custom_key_extra_acc, is_dangling_note_prefix, is_digit_token,
    is_duration_token, is_fb_body, is_fret_grid_token, is_full_header_extra_token,
    is_full_header_token, is_grace_token, is_group_symbol_or_none, is_harp_pedal_change_body,
    is_key_token, is_layer3_open_tag, is_lyric_open_tag, is_mod_token, is_octave_token,
    is_schema_token, is_signed_int_token, is_staff_lines_token, is_step_token, is_sys_sep,
    is_tempo_eq_op, is_tie_token, is_time_token, is_transpose_arg, is_tuning_custom_body_token,
    is_tup_atomic_multi, is_uint_1_to_24, is_valid_tup_ratio_int, parse_voice_num, CLS_BAR_CLOSE,
    CLS_BAR_LEFT, CLS_BAR_REST, CLS_CHORD, CLS_DUR, CLS_DYN_HAIR, CLS_EOS, CLS_GRACE, CLS_HEADER,
    CLS_MULTIREST, CLS_REST, CLS_SPECIAL, CLS_STAFF, CLS_SYS, CLS_TIME_KW, CLS_TUPLET_KW,
    CLS_TUPLET_START, CLS_TUPLET_STOP, CLS_TUP_CLOSE, CLS_TUP_OPEN, CLS_VOICE, LAYER3_CLOSE_TAG,
};
use crate::v5_canon::{
    harm_v5_canonical_tokens, is_harm_v5_token, is_tempo_v5_token, parse_harm_v5_tokens,
    parse_tempo_v5_tokens,
};

// ---------------------------------------------------------------------------
// 1. Single-system v1/v2 sanitizer (`sanitizeSingleSystem`)
// ---------------------------------------------------------------------------

/// Sanitize a single system's token slice in legacy v1/v2 `bekern+` mode.
pub fn sanitize_single_system(tokens: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seg: usize = 0;
    let mut seg_last: Vec<bool> = vec![false];
    let mut tuplet_depth: Vec<usize> = vec![0];
    let mut pending_tuplets: usize = 0;
    let mut last_voice_tok: Option<&str> = None;

    let grow_seg = |n: usize, seg_last: &mut Vec<bool>, tuplet_depth: &mut Vec<usize>| {
        while seg_last.len() < n {
            seg_last.push(false);
            tuplet_depth.push(0);
        }
    };

    let drain_tuplets = |seg: usize, pending: &mut usize, depth: &mut [usize]| {
        if *pending > 0 {
            depth[seg] += *pending;
            *pending = 0;
        }
    };

    let mut i = 0usize;
    let n = tokens.len();
    while i < n {
        let t = tokens[i];
        if t == "<harm-open>" || t == "<tempo-open>" {
            let close_tok = if t == "<harm-open>" {
                "<harm-close>"
            } else {
                "<tempo-close>"
            };
            out.push(t.to_string());
            i += 1;
            let mut span_closed = false;
            while i < n {
                let cur = tokens[i];
                if cur == close_tok {
                    out.push(cur.to_string());
                    i += 1;
                    span_closed = true;
                    break;
                }
                if cur == "<harm-open>"
                    || cur == "<tempo-open>"
                    || cur == "<staff>"
                    || is_bar_close_token(cur)
                {
                    out.push(close_tok.to_string());
                    span_closed = true;
                    break;
                }
                out.push(cur.to_string());
                i += 1;
            }
            if !span_closed {
                out.push(close_tok.to_string());
            }
            last_voice_tok = None;
            continue;
        }

        let cls = classify_bekern_token(t);

        if cls == 0 || (cls & (CLS_SPECIAL | CLS_EOS | CLS_SYS)) != 0 {
            i += 1;
            continue;
        }

        if (cls & CLS_HEADER) != 0 {
            if t == "time-open" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "time-close" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_digit_token(cur)
                        || is_uint_1_to_24(cur)
                        || cur == "time-plus"
                        || cur == "time-slash"
                    {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "key-custom-open" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "key-custom-close" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_step_token(cur)
                        || is_alter_token(cur)
                        || is_octave_token(cur)
                        || is_custom_key_extra_acc(cur)
                    {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "<tuning-custom>" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "</tuning-custom>" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_tuning_custom_body_token(cur) {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            out.push(t.to_string());
            last_voice_tok = None;
            i += 1;
            continue;
        }

        // Compositional v2 time signature: 'time' <num_digits> '/' <den_digits>
        if (cls & CLS_TIME_KW) != 0 {
            let mut j = i + 1;
            let mut num_toks: Vec<&str> = Vec::new();
            while j < n && is_digit_token(tokens[j]) && num_toks.len() < 2 {
                num_toks.push(tokens[j]);
                j += 1;
            }
            if !num_toks.is_empty() && j < n && tokens[j] == "/" {
                j += 1;
                let mut den_toks: Vec<&str> = Vec::new();
                while j < n && is_digit_token(tokens[j]) && den_toks.len() < 2 {
                    den_toks.push(tokens[j]);
                    j += 1;
                }
                if !den_toks.is_empty() {
                    out.push(t.to_string());
                    for nt in num_toks {
                        out.push(nt.to_string());
                    }
                    out.push("/".to_string());
                    for dt in den_toks {
                        out.push(dt.to_string());
                    }
                    last_voice_tok = None;
                    i = j;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        if (cls & CLS_BAR_CLOSE) != 0 {
            let is_mid = out.last().is_some_and(|s| s == "<bar-mid>");
            out.push(t.to_string());
            if !is_mid {
                seg = 0;
                seg_last = vec![false];
                tuplet_depth = vec![0];
                pending_tuplets = 0;
            }
            last_voice_tok = None;
            i += 1;
            continue;
        }

        if (cls & (CLS_BAR_LEFT | CLS_DYN_HAIR)) != 0 {
            if t == "<tempo-eq>" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "</tempo-eq>" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_duration_token(cur)
                        || is_digit_token(cur)
                        || is_uint_1_to_24(cur)
                        || matches!(cur, "dot" | "tup-open" | "tup-close" | ":" | "/")
                        || is_tempo_eq_op(cur)
                    {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "volta-open" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "volta-close" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_digit_token(cur)
                        || is_uint_1_to_24(cur)
                        || matches!(cur, "volta-comma" | "volta-dash")
                    {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "<fret-grid>" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "</fret-grid>" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_fret_grid_token(cur) {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "<harp-pedal-change>" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "</harp-pedal-change>" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_harp_pedal_change_body(cur) {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "<acc-reg>" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "</acc-reg>" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_acc_reg_body(cur) {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "<fb-open>" {
                out.push(t.to_string());
                i += 1;
                while i < n {
                    let cur = tokens[i];
                    if cur == "<fb-close>" {
                        out.push(cur.to_string());
                        i += 1;
                        break;
                    }
                    if is_fb_body(cur) {
                        out.push(cur.to_string());
                        i += 1;
                    } else {
                        break;
                    }
                }
                last_voice_tok = None;
                continue;
            }
            if t == "rep-count" || t == "capo" {
                out.push(t.to_string());
                i += 1;
                let mut dc = 0usize;
                while i < n && is_digit_token(tokens[i]) && dc < 2 {
                    out.push(tokens[i].to_string());
                    i += 1;
                    dc += 1;
                }
                last_voice_tok = None;
                continue;
            }
            out.push(t.to_string());
            last_voice_tok = None;
            i += 1;
            while i < n && (is_mod_token(tokens[i]) || is_tie_token(tokens[i])) {
                out.push(tokens[i].to_string());
                i += 1;
            }
            continue;
        }

        if (cls & CLS_VOICE) != 0 {
            if Some(t) != last_voice_tok {
                let vn = parse_voice_num(t) as usize;
                grow_seg(vn, &mut seg_last, &mut tuplet_depth);
                seg = vn - 1;
                out.push(t.to_string());
                last_voice_tok = Some(t);
            }
            i += 1;
            continue;
        }

        if (cls & CLS_TUPLET_START) != 0 {
            pending_tuplets += 1;
            out.push(t.to_string());
            last_voice_tok = None;
            i += 1;
            continue;
        }

        if (cls & CLS_TUPLET_KW) != 0 {
            let mut j = i + 1;
            let mut a_toks: Vec<&str> = Vec::new();
            while j < n && is_digit_token(tokens[j]) && a_toks.len() < 2 {
                a_toks.push(tokens[j]);
                j += 1;
            }
            if !a_toks.is_empty() && j < n && tokens[j] == "/" {
                j += 1;
                let mut n_toks: Vec<&str> = Vec::new();
                while j < n && is_digit_token(tokens[j]) && n_toks.len() < 2 {
                    n_toks.push(tokens[j]);
                    j += 1;
                }
                if !n_toks.is_empty() {
                    pending_tuplets += 1;
                    out.push(t.to_string());
                    for at in a_toks {
                        out.push(at.to_string());
                    }
                    out.push("/".to_string());
                    for nt in n_toks {
                        out.push(nt.to_string());
                    }
                    last_voice_tok = None;
                    i = j;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        if (cls & CLS_TUPLET_STOP) != 0 {
            if tuplet_depth[seg] > 0 {
                tuplet_depth[seg] -= 1;
                out.push(t.to_string());
                last_voice_tok = None;
            }
            i += 1;
            continue;
        }

        if (cls & CLS_TUP_OPEN) != 0 {
            pending_tuplets += 1;
            out.push(t.to_string());
            last_voice_tok = None;
            i += 1;
            let mut nd = 0usize;
            while i < n && is_digit_token(tokens[i]) && nd < 2 {
                out.push(tokens[i].to_string());
                i += 1;
                nd += 1;
            }
            if i < n && tokens[i] == "/" {
                out.push(tokens[i].to_string());
                i += 1;
                nd = 0;
                while i < n && is_digit_token(tokens[i]) && nd < 2 {
                    out.push(tokens[i].to_string());
                    i += 1;
                    nd += 1;
                }
            }
            continue;
        }

        if (cls & CLS_TUP_CLOSE) != 0 {
            if tuplet_depth[seg] > 0 {
                tuplet_depth[seg] -= 1;
                out.push(t.to_string());
                last_voice_tok = None;
            }
            i += 1;
            continue;
        }

        if (cls & CLS_STAFF) != 0 {
            if pending_tuplets == 0 && tuplet_depth.iter().all(|&d| d == 0) {
                out.push(t.to_string());
                last_voice_tok = None;
            }
            i += 1;
            continue;
        }

        if (cls & CLS_BAR_REST) != 0 {
            drain_tuplets(seg, &mut pending_tuplets, &mut tuplet_depth);
            seg_last[seg] = false;
            out.push(t.to_string());
            last_voice_tok = None;
            i += 1;
            continue;
        }

        if (cls & CLS_MULTIREST) != 0 {
            let mut j = i + 1;
            let mut cnt_toks: Vec<&str> = Vec::new();
            while j < n && is_digit_token(tokens[j]) && cnt_toks.len() < 3 {
                cnt_toks.push(tokens[j]);
                j += 1;
            }
            if !cnt_toks.is_empty() {
                drain_tuplets(seg, &mut pending_tuplets, &mut tuplet_depth);
                seg_last[seg] = false;
                out.push(t.to_string());
                for ct in cnt_toks {
                    out.push(ct.to_string());
                }
                last_voice_tok = None;
                i = j;
                continue;
            }
            i += 1;
            continue;
        }

        if (cls & CLS_REST) != 0 {
            if i + 1 < n && is_duration_token(tokens[i + 1]) {
                drain_tuplets(seg, &mut pending_tuplets, &mut tuplet_depth);
                seg_last[seg] = false;
                out.push(t.to_string());
                out.push(tokens[i + 1].to_string());
                i += 2;
                while i < n && tokens[i] == "dot" {
                    out.push(tokens[i].to_string());
                    i += 1;
                }
                while i < n && is_mod_token(tokens[i]) {
                    out.push(tokens[i].to_string());
                    i += 1;
                }
                last_voice_tok = None;
            } else {
                i += 1;
            }
            continue;
        }

        if (cls & (CLS_GRACE | CLS_CHORD | CLS_DUR)) != 0 {
            let mut j = i;
            let mut grace_tok: Option<&str> = None;
            let mut has_chord = false;
            if is_grace_token(tokens[j]) {
                grace_tok = Some(tokens[j]);
                j += 1;
            } else if tokens[j] == "chord" {
                has_chord = true;
                j += 1;
            }
            if j + 2 < n
                && is_duration_token(tokens[j])
                && is_step_token(tokens[j + 1])
                && is_octave_token(tokens[j + 2])
            {
                drain_tuplets(seg, &mut pending_tuplets, &mut tuplet_depth);
                if let Some(gt) = grace_tok {
                    out.push(gt.to_string());
                }
                if has_chord && seg_last[seg] {
                    out.push("chord".to_string());
                }
                out.push(tokens[j].to_string());
                out.push(tokens[j + 1].to_string());
                out.push(tokens[j + 2].to_string());
                j += 3;
                if j < n && is_alter_token(tokens[j]) {
                    out.push(tokens[j].to_string());
                    j += 1;
                }
                while j < n && tokens[j] == "dot" {
                    out.push(tokens[j].to_string());
                    j += 1;
                }
                while j < n && (is_mod_token(tokens[j]) || is_tie_token(tokens[j])) {
                    out.push(tokens[j].to_string());
                    j += 1;
                }
                seg_last[seg] = true;
                last_voice_tok = None;
                i = j;
            } else if j < n && is_duration_token(tokens[j]) {
                i = j + 1;
                if i < n && is_step_token(tokens[i]) {
                    i += 1;
                }
            } else {
                i += 1;
            }
            continue;
        }

        i += 1;
    }

    out
}

// ---------------------------------------------------------------------------
// 2. Full-schema sanitization & dangling-tail trimming
// ---------------------------------------------------------------------------

/// Strip dangling note/rest prefixes and incomplete `<dur> [<step>]` tails
/// from the end of `out` (mirror of `trimDanglingNoteTail`).
pub fn trim_dangling_note_tail(out: &mut Vec<String>) {
    while let Some(last) = out.last() {
        if is_dangling_note_prefix(last) {
            out.pop();
            continue;
        }
        let len = out.len();
        if is_step_token(last) && len >= 2 && is_duration_token(&out[len - 2]) {
            let is_rest_prefixed = matches!(
                len.checked_sub(3)
                    .and_then(|idx| out.get(idx))
                    .map(String::as_str),
                Some("rest" | "rest-hidden")
            );
            out.pop();
            if !is_rest_prefixed {
                out.pop();
                continue;
            }
            break;
        }
        if is_duration_token(last) {
            let is_rest_prefixed = matches!(
                len.checked_sub(2)
                    .and_then(|idx| out.get(idx))
                    .map(String::as_str),
                Some("rest" | "rest-hidden")
            );
            if is_rest_prefixed {
                break;
            }
            out.pop();
            continue;
        }
        break;
    }
}

fn is_sys_lyr_structural_token(tok: &str) -> bool {
    if matches!(
        tok,
        "lyr-single" | "lyr-beg" | "lyr-mid" | "lyr-end" | "lyr-ext"
    ) {
        return true;
    }
    if let Some(rest) = tok.strip_prefix('@') {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(rest) = tok.strip_prefix("v=").or_else(|| tok.strip_prefix('v')) {
        return !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Strip non-structural lyric words inside `<sys_lyr> ... </text_span>` spans
/// (`decode_guards.ts::stripSysLyrTextTokens`).
pub fn strip_sys_lyr_text_tokens(tokens: &[String]) -> Vec<String> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(tokens.len());
    let mut in_sys_lyr = false;
    for tok in tokens {
        if is_lyric_open_tag(tok) {
            in_sys_lyr = true;
            out.push(tok.clone());
            continue;
        }
        if in_sys_lyr {
            if tok == LAYER3_CLOSE_TAG || tok == "<sys>" || tok == "<page>" {
                in_sys_lyr = false;
                out.push(tok.clone());
            } else if is_sys_lyr_structural_token(tok) {
                out.push(tok.clone());
            }
            continue;
        }
        out.push(tok.clone());
    }
    out
}

/// Structural delimiters that unconditionally terminate an open Layer-3
/// `<text_span>` if encountered before `</text_span>` (never matched by
/// natural-language OCR prose words such as `"bar"`).
#[inline]
fn is_structural_text_span_delimiter(tok: &str) -> bool {
    matches!(
        tok,
        "<sys>"
            | "<page>"
            | "<eos>"
            | "<bos>"
            | "<pad>"
            | "<prev_state>"
            | "</prev_state>"
            | "<sys_header>"
            | "<sys_text>"
            | "<sys_lyr"
            | "<harm-open>"
            | "<tempo-open>"
            | "<score_meta>"
            | "</score_meta>"
            | "<part>"
            | "<staff-def>"
            | "<staff-ossia>"
            | "<group>"
            | "<group-stop>"
            | "<staff>"
            | "<brest>"
            | "<transpose>"
            | "<partial_bar>"
            | "<bar-mid>"
    ) || is_schema_token(tok)
        || is_layer3_open_tag(tok)
}

/// True when a Layer-3 span whose body begins at `start` has a matching
/// `</text_span>` before any structural delimiter (`<sys>`, `<page>`, `<eos>`,
/// `<sys_header>`, `<sys_lyr>`, `<sys_text>`, `<part>`, `<staff-def>`, etc.).
fn span_has_closer_before_structural_delimiter(toks: &[&str], start: usize) -> bool {
    let mut k = start;
    while k < toks.len() {
        let tk = toks[k];
        if tk == LAYER3_CLOSE_TAG {
            return true;
        }
        if is_structural_text_span_delimiter(tk) {
            return false;
        }
        k += 1;
    }
    false
}

/// Sanitize a `bekern-full` token stream (`sanitizeBekernFullTokens`).
pub fn sanitize_bekern_full_tokens(raw: &str, preserve_sys_lyr_text: bool) -> String {
    let mut toks: Vec<&str> = Vec::new();
    let mut in_prev_state = false;
    for t in raw.split_whitespace() {
        if t.is_empty() || matches!(t, "<bos>" | "<pad>" | "<eos>") {
            continue;
        }
        if t == "<prev_state>" {
            in_prev_state = true;
            continue;
        }
        if t == "</prev_state>" {
            in_prev_state = false;
            continue;
        }
        if in_prev_state {
            continue;
        }
        toks.push(t);
    }

    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let mut open_tuplets: usize = 0;
    let mut in_open_span = false;
    let mut in_open_span_has_closer = false;
    let mut in_harm_v5_span = false;
    let mut in_tempo_v5_span = false;
    let mut seen_score_meta = false;
    let n = toks.len();
    let mut i = 0usize;

    while i < n {
        let t = toks[i];

        if in_open_span
            && (is_structural_text_span_delimiter(t)
                || (!in_open_span_has_closer
                    && (is_boundary_stop(t)
                        || matches!(
                            t,
                            "<staff-def>"
                                | "<part>"
                                | "<group>"
                                | "<group-stop>"
                                | "<bar-mid>"
                                | "bar-repeat-left"
                        ))))
        {
            out.push(LAYER3_CLOSE_TAG.to_string());
            in_open_span = false;
            in_open_span_has_closer = false;
        }
        if t == "<sys>" || t == "<page>" {
            if in_harm_v5_span {
                out.push("<harm-close>".to_string());
                in_harm_v5_span = false;
            }
            if in_tempo_v5_span {
                out.push("<tempo-close>".to_string());
                in_tempo_v5_span = false;
            }
        }

        if t == "<harm-open>" {
            if in_open_span {
                out.push(LAYER3_CLOSE_TAG.to_string());
                in_open_span = false;
                in_open_span_has_closer = false;
            }
            if in_harm_v5_span {
                out.push("<harm-close>".to_string());
            }
            if in_tempo_v5_span {
                out.push("<tempo-close>".to_string());
                in_tempo_v5_span = false;
            }
            out.push(t.to_string());
            in_harm_v5_span = true;
            i += 1;
            continue;
        }
        if t == "<tempo-open>" {
            if in_open_span {
                out.push(LAYER3_CLOSE_TAG.to_string());
                in_open_span = false;
                in_open_span_has_closer = false;
            }
            if in_harm_v5_span {
                out.push("<harm-close>".to_string());
                in_harm_v5_span = false;
            }
            if in_tempo_v5_span {
                out.push("<tempo-close>".to_string());
            }
            out.push(t.to_string());
            in_tempo_v5_span = true;
            i += 1;
            continue;
        }
        if t == "<harm-close>" {
            if in_harm_v5_span {
                out.push(t.to_string());
                in_harm_v5_span = false;
            }
            i += 1;
            continue;
        }
        if t == "<tempo-close>" {
            if in_tempo_v5_span {
                out.push(t.to_string());
                in_tempo_v5_span = false;
            }
            i += 1;
            continue;
        }
        if in_harm_v5_span || in_tempo_v5_span {
            if is_boundary_stop(t) || is_layer3_open_tag(t) {
                out.push(
                    if in_harm_v5_span {
                        "<harm-close>"
                    } else {
                        "<tempo-close>"
                    }
                    .to_string(),
                );
                in_harm_v5_span = false;
                in_tempo_v5_span = false;
            } else {
                out.push(t.to_string());
                i += 1;
                continue;
            }
        }

        if is_layer3_open_tag(t) {
            if in_open_span {
                out.push(LAYER3_CLOSE_TAG.to_string());
            }
            out.push(t.to_string());
            in_open_span = true;
            in_open_span_has_closer = span_has_closer_before_structural_delimiter(&toks, i + 1);
            i += 1;
            continue;
        }
        if t == LAYER3_CLOSE_TAG {
            if in_open_span {
                out.push(t.to_string());
                in_open_span = false;
                in_open_span_has_closer = false;
            }
            i += 1;
            continue;
        }
        if in_open_span {
            out.push(t.to_string());
            i += 1;
            continue;
        }

        if t == "<score_meta>" {
            let at_initial_header = !seen_score_meta
                && !in_open_span
                && !in_harm_v5_span
                && !in_tempo_v5_span
                && out.iter().all(|prev| prev.starts_with("<schema:"));
            if at_initial_header {
                seen_score_meta = true;
                out.push(t.to_string());
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < n {
                let inner = toks[j];
                if inner == "</score_meta>" {
                    j += 1;
                    break;
                }
                if is_boundary_stop(inner)
                    || matches!(inner, "<part>" | "<staff-def>" | "<group>" | "<group-stop>")
                    || inner.starts_with("<schema:")
                {
                    break;
                }
                j += 1;
            }
            i = j;
            continue;
        }
        if t == "</score_meta>" {
            if seen_score_meta
                && out.iter().any(|x| x == "<score_meta>")
                && !out.iter().any(|x| x == "</score_meta>")
            {
                out.push(t.to_string());
            }
            i += 1;
            continue;
        }
        if t.starts_with("<schema:") {
            if out.is_empty() && !in_open_span && !in_harm_v5_span && !in_tempo_v5_span {
                out.push(t.to_string());
            }
            i += 1;
            continue;
        }

        if is_boundary_stop(t) {
            trim_dangling_note_tail(&mut out);
            if t != "<staff>" && out.last().is_none_or(|x| x != "<bar-mid>") {
                open_tuplets = 0;
            }
            out.push(t.to_string());
            i += 1;
            continue;
        }

        if t == "tup-open" {
            let mut j = i + 1;
            let mut a_parts: Vec<&str> = Vec::new();
            while j < n
                && (is_digit_token(toks[j]) || is_tup_atomic_multi(toks[j]))
                && a_parts.len() < 3
            {
                let cur_tok = toks[j];
                if a_parts.is_empty() && cur_tok == "0" {
                    break;
                }
                a_parts.push(cur_tok);
                j += 1;
                if is_tup_atomic_multi(cur_tok) {
                    break;
                }
            }
            if !a_parts.is_empty() && j < n && (toks[j] == ":" || toks[j] == "/") {
                let mut k = j + 1;
                let mut n_parts: Vec<&str> = Vec::new();
                while k < n
                    && (is_digit_token(toks[k]) || is_tup_atomic_multi(toks[k]))
                    && n_parts.len() < 3
                {
                    let cur_tok = toks[k];
                    if n_parts.is_empty() && cur_tok == "0" {
                        break;
                    }
                    n_parts.push(cur_tok);
                    k += 1;
                    if is_tup_atomic_multi(cur_tok) {
                        break;
                    }
                }
                let a_str = a_parts.concat();
                let n_str = n_parts.concat();
                if is_valid_tup_ratio_int(&a_str) && is_valid_tup_ratio_int(&n_str) {
                    out.push(format!("tup-open-{a_str}:{n_str}"));
                    open_tuplets += 1;
                    i = k;
                    continue;
                }
                i = k;
                continue;
            }
            let a = toks.get(i + 1).copied();
            let b = toks.get(i + 2).copied();
            if let (Some(a_tok), Some(b_tok)) = (a, b) {
                if is_valid_tup_ratio_int(a_tok) && is_valid_tup_ratio_int(b_tok) {
                    out.push("tup-open".to_string());
                    out.push(a_tok.to_string());
                    out.push(b_tok.to_string());
                    open_tuplets += 1;
                    i += 3;
                    continue;
                }
            }
            if a.is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())) {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if t == "<multirest>" {
            let mut j = i + 1;
            let mut d_parts: Vec<&str> = Vec::new();
            while j < n
                && (is_digit_token(toks[j]) || is_tup_atomic_multi(toks[j]))
                && d_parts.len() < 4
            {
                let cur_tok = toks[j];
                d_parts.push(cur_tok);
                j += 1;
                if is_tup_atomic_multi(cur_tok) {
                    break;
                }
            }
            out.push("<multirest>".to_string());
            if !d_parts.is_empty() {
                out.push(format!("multirest-{}", d_parts.concat()));
                i = j;
            } else {
                i += 1;
            }
            continue;
        }

        if t == "tuplet-start" || crate::decode_guards::parse_compact_tuplet_prefix(t).is_some() {
            open_tuplets += 1;
            out.push(t.to_string());
            i += 1;
            continue;
        }
        if t == "tup-close" || t == "tuplet-stop" {
            if open_tuplets > 0 {
                open_tuplets -= 1;
                out.push(t.to_string());
            }
            i += 1;
            continue;
        }
        out.push(t.to_string());
        i += 1;
    }

    if in_open_span {
        out.push(LAYER3_CLOSE_TAG.to_string());
    }
    if in_harm_v5_span {
        out.push("<harm-close>".to_string());
    }
    if in_tempo_v5_span {
        out.push("<tempo-close>".to_string());
    }
    trim_dangling_note_tail(&mut out);

    let final_out = if preserve_sys_lyr_text {
        out
    } else {
        strip_sys_lyr_text_tokens(&out)
    };
    final_out.join(" ")
}

/// Sanitize a `bekern+` token stream (`sanitizeBekernForMscz` in `bekern_sanitize.ts`).
pub fn sanitize_bekern_for_mscz(
    raw_text: &str,
    bekern_full: bool,
    preserve_sys_lyr_text: bool,
) -> String {
    let raw = raw_text.trim();
    if raw.is_empty() {
        return String::new();
    }
    if bekern_full {
        return sanitize_bekern_full_tokens(raw, preserve_sys_lyr_text);
    }

    let mut systems: Vec<(Option<&str>, String)> = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut next_sep: Option<&str> = None;
    let mut in_harm_v5 = false;
    let mut in_tempo_v5 = false;

    for tok in raw.split_whitespace() {
        if tok == "<harm-open>" {
            if in_tempo_v5 {
                cur.push("<tempo-close>");
                in_tempo_v5 = false;
            }
            if in_harm_v5 {
                cur.push("<harm-close>");
            }
            in_harm_v5 = true;
            cur.push(tok);
            continue;
        }
        if tok == "<tempo-open>" {
            if in_harm_v5 {
                cur.push("<harm-close>");
                in_harm_v5 = false;
            }
            if in_tempo_v5 {
                cur.push("<tempo-close>");
            }
            in_tempo_v5 = true;
            cur.push(tok);
            continue;
        }
        if tok == "<harm-close>" && in_harm_v5 {
            in_harm_v5 = false;
            cur.push(tok);
            continue;
        }
        if tok == "<tempo-close>" && in_tempo_v5 {
            in_tempo_v5 = false;
            cur.push(tok);
            continue;
        }
        if tok == "<sys>" || tok == "<page>" {
            if in_harm_v5 {
                cur.push("<harm-close>");
                in_harm_v5 = false;
            }
            if in_tempo_v5 {
                cur.push("<tempo-close>");
                in_tempo_v5 = false;
            }
            if !cur.is_empty() {
                let clean = sanitize_single_system(&cur);
                if !clean.is_empty() {
                    let sep = if systems.is_empty() { None } else { next_sep };
                    systems.push((sep, clean.join(" ")));
                    next_sep = Some(tok);
                } else if next_sep != Some("<page>") {
                    next_sep = Some(tok);
                }
                cur.clear();
            } else if !systems.is_empty() && next_sep != Some("<page>") {
                next_sep = Some(tok);
            }
        } else {
            cur.push(tok);
        }
    }

    if !cur.is_empty() {
        let clean = sanitize_single_system(&cur);
        if !clean.is_empty() {
            let sep = if systems.is_empty() { None } else { next_sep };
            systems.push((sep, clean.join(" ")));
        }
    }

    let mut res = String::new();
    for (idx, (sep, text)) in systems.iter().enumerate() {
        if idx > 0 {
            res.push(' ');
            res.push_str(sep.unwrap_or("<sys>"));
            res.push(' ');
        }
        res.push_str(text);
    }
    res
}

// ---------------------------------------------------------------------------
// 3. v5 harmony/tempo sanitization, span helpers, & compile-ready sanitizer
// ---------------------------------------------------------------------------

/// Canonicalize and sanitize `<harm-open>..<harm-close>` v5 spans via [`crate::v5_canon`].
///
/// - Auto-closes unclosed `<harm-open>` spans before `<sys>`, `<page>`,
///   `<staff>`, `<tempo-open>`, `<harm-open>`, barlines, or EOF.
/// - Drops empty/unparseable `<harm-open>..<harm-close>` spans and stray
///   v5 `harm-*` tokens appearing outside `<harm-open>..<harm-close>`.
/// - Preserves v4 note modifiers such as `harm-natural`.
pub fn sanitize_bekern_v5_harm_tokens(tokens: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    let n = tokens.len();
    while i < n {
        let t = tokens[i];
        if t == "<harm-open>" {
            i += 1;
            let mut inner: Vec<&str> = Vec::new();
            while i < n {
                let cur = tokens[i];
                if cur == "<harm-close>" {
                    i += 1;
                    break;
                }
                if cur == "<harm-open>"
                    || cur == "<tempo-open>"
                    || cur == "<staff>"
                    || is_sys_sep(cur)
                    || is_bar_close_token(cur)
                    || is_layer3_open_tag(cur)
                {
                    break;
                }
                if is_harm_v5_token(cur) {
                    inner.push(cur);
                }
                i += 1;
            }
            if let Ok(parsed) = parse_harm_v5_tokens(&inner, true) {
                out.push("<harm-open>".to_string());
                out.extend(harm_v5_canonical_tokens(&parsed, true));
                out.push("<harm-close>".to_string());
            }
            continue;
        }
        if is_harm_v5_token(t) {
            // Stray v5 harm token (including orphan <harm-close>) outside a span -> drop.
            i += 1;
            continue;
        }
        out.push(t.to_string());
        i += 1;
    }
    out
}

/// Canonicalize and sanitize `<tempo-open>..<tempo-close>` v5 spans via [`crate::v5_canon`].
///
/// - Auto-closes unclosed `<tempo-open>` spans before `<sys>`, `<page>`,
///   `<staff>`, `<harm-open>`, `<tempo-open>`, barlines, or EOF.
/// - Drops empty/unparseable `<tempo-open>..<tempo-close>` spans and stray
///   v5 tempo/BPM tokens appearing outside `<tempo-open>..<tempo-close>`.
/// - Preserves v4 `tempo-span-open`, `tempo-span-close`, and `<tempo-eq>`.
pub fn sanitize_bekern_v5_tempo_tokens(tokens: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    let n = tokens.len();
    while i < n {
        let t = tokens[i];
        if t == "<tempo-open>" {
            i += 1;
            let mut inner: Vec<&str> = Vec::new();
            while i < n {
                let cur = tokens[i];
                if cur == "<tempo-close>" {
                    i += 1;
                    break;
                }
                if cur == "<tempo-open>"
                    || cur == "<harm-open>"
                    || cur == "<staff>"
                    || is_sys_sep(cur)
                    || is_bar_close_token(cur)
                    || is_layer3_open_tag(cur)
                {
                    break;
                }
                if is_tempo_v5_token(cur) {
                    inner.push(cur);
                }
                i += 1;
            }
            if let Ok(parsed) = parse_tempo_v5_tokens(&inner, true) {
                let canon = parsed.canonical_tokens();
                if !canon.is_empty() {
                    out.push("<tempo-open>".to_string());
                    out.extend(canon);
                    out.push("<tempo-close>".to_string());
                }
            }
            continue;
        }
        if is_tempo_v5_token(t) {
            i += 1;
            continue;
        }
        out.push(t.to_string());
        i += 1;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BracketKind {
    Layer3,
    HarmV5,
    TempoV5,
    ScoreMeta,
    TimeExpr,
    KeyCustom,
    TuningCustom,
    Incipit,
    TempoEq,
    VoltaExpr,
    FretGrid,
    HarpPedalChange,
    AccReg,
    FbExpr,
}

impl BracketKind {
    fn from_open(tok: &str) -> Option<Self> {
        if is_layer3_open_tag(tok) {
            return Some(Self::Layer3);
        }
        match tok {
            "<harm-open>" => Some(Self::HarmV5),
            "<tempo-open>" => Some(Self::TempoV5),
            "<score_meta>" => Some(Self::ScoreMeta),
            "time-open" => Some(Self::TimeExpr),
            "key-custom-open" => Some(Self::KeyCustom),
            "<tuning-custom>" => Some(Self::TuningCustom),
            "<incipit-start>" => Some(Self::Incipit),
            "<tempo-eq>" => Some(Self::TempoEq),
            "volta-open" => Some(Self::VoltaExpr),
            "<fret-grid>" => Some(Self::FretGrid),
            "<harp-pedal-change>" => Some(Self::HarpPedalChange),
            "<acc-reg>" => Some(Self::AccReg),
            "<fb-open>" => Some(Self::FbExpr),
            _ => None,
        }
    }

    fn from_close(tok: &str) -> Option<Self> {
        match tok {
            LAYER3_CLOSE_TAG => Some(Self::Layer3),
            "<harm-close>" => Some(Self::HarmV5),
            "<tempo-close>" => Some(Self::TempoV5),
            "</score_meta>" => Some(Self::ScoreMeta),
            "time-close" => Some(Self::TimeExpr),
            "key-custom-close" => Some(Self::KeyCustom),
            "</tuning-custom>" => Some(Self::TuningCustom),
            "<incipit-stop>" => Some(Self::Incipit),
            "</tempo-eq>" => Some(Self::TempoEq),
            "volta-close" => Some(Self::VoltaExpr),
            "</fret-grid>" => Some(Self::FretGrid),
            "</harp-pedal-change>" => Some(Self::HarpPedalChange),
            "</acc-reg>" => Some(Self::AccReg),
            "<fb-close>" => Some(Self::FbExpr),
            _ => None,
        }
    }

    fn close_tag(self) -> &'static str {
        match self {
            Self::Layer3 => LAYER3_CLOSE_TAG,
            Self::HarmV5 => "<harm-close>",
            Self::TempoV5 => "<tempo-close>",
            Self::ScoreMeta => "</score_meta>",
            Self::TimeExpr => "time-close",
            Self::KeyCustom => "key-custom-close",
            Self::TuningCustom => "</tuning-custom>",
            Self::Incipit => "<incipit-stop>",
            Self::TempoEq => "</tempo-eq>",
            Self::VoltaExpr => "volta-close",
            Self::FretGrid => "</fret-grid>",
            Self::HarpPedalChange => "</harp-pedal-change>",
            Self::AccReg => "</acc-reg>",
            Self::FbExpr => "<fb-close>",
        }
    }

    fn is_span_interrupt(self, tok: &str) -> bool {
        if is_boundary_stop(tok)
            || matches!(
                tok,
                "<part>" | "<group>" | "<group-stop>" | "<staff-def>" | "<bar-mid>"
            )
        {
            return true;
        }
        Self::from_open(tok).is_some()
    }

    fn is_span_interrupt_with_closer(self, tok: &str, layer3_has_closer: bool) -> bool {
        if self == Self::Layer3 && layer3_has_closer {
            return is_structural_text_span_delimiter(tok);
        }
        self.is_span_interrupt(tok)
    }
}

/// Strip unclosed text/v5/compositional spans and orphan close tags.
///
/// Any span opened by a Layer-3 tag (`<dir>`, `<harm>`, `<sys_lyr>`, etc.),
/// `<harm-open>`, `<tempo-open>`, `<score_meta>`, or compositional bracket
/// (`time-open`, `key-custom-open`, etc.) that is not closed before a boundary
/// (`<sys>`, `<page>`, `<staff>`, barline, another open tag, or EOF) is removed
/// completely along with its partial body.
pub fn strip_unclosed_text_spans(tokens: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut active: Option<(BracketKind, bool, Vec<String>)> = None;

    for (idx, &t) in tokens.iter().enumerate() {
        if let Some((kind, has_closer, mut buf)) = active.take() {
            if BracketKind::from_close(t) == Some(kind) {
                buf.push(t.to_string());
                out.extend(buf);
                continue;
            }
            if kind.is_span_interrupt_with_closer(t, has_closer) {
                // Unclosed span interrupted -> discard buf, fall through to process `t`.
            } else if BracketKind::from_close(t).is_some() {
                // Mismatched orphan close tag inside an open span -> skip it and keep collecting.
                active = Some((kind, has_closer, buf));
                continue;
            } else {
                buf.push(t.to_string());
                active = Some((kind, has_closer, buf));
                continue;
            }
        }

        if let Some(kind) = BracketKind::from_open(t) {
            let has_closer = kind == BracketKind::Layer3
                && span_has_closer_before_structural_delimiter(tokens, idx + 1);
            active = Some((kind, has_closer, vec![t.to_string()]));
            continue;
        }
        if BracketKind::from_close(t).is_some() {
            // Orphan close tag outside any open span -> drop.
            continue;
        }
        out.push(t.to_string());
    }

    out
}

/// Auto-close any unclosed spans before structural boundaries or EOF, and drop
/// orphan close tags.
pub fn close_unclosed_spans(tokens: &[&str]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut active: Option<(BracketKind, bool)> = None;

    for (idx, &t) in tokens.iter().enumerate() {
        if let Some((kind, has_closer)) = active {
            if BracketKind::from_close(t) == Some(kind) {
                out.push(t.to_string());
                active = None;
                continue;
            }
            if kind.is_span_interrupt_with_closer(t, has_closer) {
                out.push(kind.close_tag().to_string());
                active = None;
                // Fall through to process `t`.
            } else if BracketKind::from_close(t).is_some() {
                // Mismatched close tag inside open span -> drop.
                continue;
            } else {
                out.push(t.to_string());
                continue;
            }
        }

        if let Some(kind) = BracketKind::from_open(t) {
            let has_closer = kind == BracketKind::Layer3
                && span_has_closer_before_structural_delimiter(tokens, idx + 1);
            out.push(t.to_string());
            active = Some((kind, has_closer));
            continue;
        }
        if BracketKind::from_close(t).is_some() {
            // Orphan close tag -> drop.
            continue;
        }
        out.push(t.to_string());
    }

    if let Some((kind, _)) = active {
        out.push(kind.close_tag().to_string());
    }
    out
}

fn clean_malformed_header_directives(tokens: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(tokens.len());
    let n = tokens.len();
    let mut i = 0usize;
    let mut in_text_span = false;

    while i < n {
        let t = tokens[i].as_str();
        if is_layer3_open_tag(t) {
            in_text_span = true;
            out.push(tokens[i].clone());
            i += 1;
            continue;
        }
        if in_text_span {
            if t == LAYER3_CLOSE_TAG {
                in_text_span = false;
            }
            out.push(tokens[i].clone());
            i += 1;
            continue;
        }

        if t == "<transpose>" {
            let mut j = i + 1;
            let mut args: Vec<&str> = Vec::new();
            while j < n && args.len() < 2 && is_transpose_arg(&tokens[j]) {
                args.push(&tokens[j]);
                j += 1;
            }
            if args.len() == 2 {
                out.push(tokens[i].clone());
                out.push(args[0].to_string());
                out.push(args[1].to_string());
            }
            // If < 2 args, drop malformed <transpose> and any lone partial arg.
            i = j;
            continue;
        }

        if t == "<group>" {
            let mut j = i + 1;
            let mut syms: Vec<&str> = Vec::new();
            while j < n && is_group_symbol_or_none(&tokens[j]) {
                syms.push(&tokens[j]);
                j += 1;
            }
            if !syms.is_empty() {
                out.push(tokens[i].clone());
                for s in syms {
                    out.push(s.to_string());
                }
            }
            // If no valid group symbol follows, drop dangling <group>.
            i = j;
            continue;
        }

        out.push(tokens[i].clone());
        i += 1;
    }

    out
}

fn prune_empty_systems_and_normalize_seps(tokens: &[String]) -> Vec<String> {
    let mut prefix: Vec<String> = Vec::new();
    let mut idx = 0usize;
    let n = tokens.len();

    if idx < n && is_schema_token(&tokens[idx]) {
        prefix.push(tokens[idx].clone());
        idx += 1;
    }
    if idx < n && tokens[idx] == "<score_meta>" {
        let mut meta_end = idx + 1;
        let mut found_close = false;
        while meta_end < n {
            if tokens[meta_end] == "</score_meta>" {
                found_close = true;
                meta_end += 1;
                break;
            }
            meta_end += 1;
        }
        if found_close {
            prefix.extend_from_slice(&tokens[idx..meta_end]);
            idx = meta_end;
        }
    }

    let mut systems: Vec<(Option<String>, Vec<String>)> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut pending_sep: Option<String> = None;

    for tok in &tokens[idx..] {
        if tok == "<sys>" || tok == "<page>" {
            if !cur.is_empty() {
                let sep = if systems.is_empty() {
                    if !prefix.is_empty() {
                        pending_sep.take()
                    } else {
                        None
                    }
                } else {
                    Some(pending_sep.take().unwrap_or_else(|| "<sys>".to_string()))
                };
                systems.push((sep, std::mem::take(&mut cur)));
                pending_sep = Some(tok.clone());
            } else if pending_sep.as_deref() != Some("<page>") {
                pending_sep = Some(tok.clone());
            }
        } else {
            cur.push(tok.clone());
        }
    }
    if !cur.is_empty() {
        let sep = if systems.is_empty() {
            if !prefix.is_empty() {
                pending_sep.take()
            } else {
                None
            }
        } else {
            Some(pending_sep.take().unwrap_or_else(|| "<sys>".to_string()))
        };
        systems.push((sep, cur));
    }

    let mut out = prefix;
    for (sep, body) in systems {
        if let Some(s) = sep {
            out.push(s);
        }
        out.extend(body);
    }
    out
}

/// Comprehensive compile-ready `bekern+` sanitizer:
/// - Runs `sanitize_bekern_for_mscz` (full or legacy v1/v2)
/// - Closes unclosed spans and removes orphan close tags
/// - Removes malformed `<transpose>` (fewer than 2 args) and dangling `<group>`
/// - Prunes empty systems and collapses duplicate `<sys>`/`<page>` separators
pub fn sanitize_bekern_for_compile(
    raw_text: &str,
    bekern_full: bool,
    preserve_sys_lyr_text: bool,
) -> String {
    let base = sanitize_bekern_for_mscz(raw_text, bekern_full, preserve_sys_lyr_text);
    if base.is_empty() {
        return String::new();
    }
    let refs: Vec<&str> = base.split_whitespace().collect();
    let closed = close_unclosed_spans(&refs);
    let hdr_clean = clean_malformed_header_directives(&closed);
    let pruned = prune_empty_systems_and_normalize_seps(&hdr_clean);
    pruned.join(" ")
}

// ---------------------------------------------------------------------------
// 4. Metrics: system/bar counts & header staff detection
// ---------------------------------------------------------------------------

/// Count non-empty decoded systems while skipping leading `<schema:*>`,
/// `<bos>`, `<eos>`, `<pad>`, and `<score_meta>...</score_meta>` (`countDecodedSystemsSkippingLeading`).
pub fn count_decoded_systems_skipping_leading(tokens: &[&str]) -> usize {
    let mut num_sys = 0usize;
    let mut seen_body = false;
    let mut in_meta = false;
    for &tok in tokens {
        if tok.starts_with("<schema:") || matches!(tok, "<bos>" | "<eos>" | "<pad>") {
            continue;
        }
        if tok == "<score_meta>" {
            in_meta = true;
            continue;
        }
        if in_meta {
            if tok == "</score_meta>" {
                in_meta = false;
            }
            continue;
        }
        if tok == "<sys>" || tok == "<page>" {
            if seen_body {
                num_sys += 1;
            }
            continue;
        }
        if !seen_body {
            seen_body = true;
            num_sys = num_sys.max(1);
        }
    }
    num_sys.max(1)
}

/// Count `(systems, bars)` in a `bekern+` string.
///
/// - Ignores `<schema:*>`, `<bos>`, `<eos>`, `<pad>`, `<prev_state>...</prev_state>`,
///   `<score_meta>...</score_meta>`, and span bodies.
/// - Returns `(0, 0)` when empty or metadata-only.
/// - Counts closing barlines (`is_bar_close_token(tok)`) that are not preceded by `<bar-mid>`.
pub fn count_systems_and_bars(bekern: &str) -> (usize, usize) {
    let mut systems = 0usize;
    let mut bars = 0usize;
    let mut cur_sys_has_body = false;
    let mut in_prev_state = false;
    let mut in_score_meta = false;
    let mut active_span: Option<(BracketKind, bool)> = None;
    let mut prev_body_tok: Option<&str> = None;
    let toks: Vec<&str> = bekern.split_whitespace().collect();

    for (idx, &tok) in toks.iter().enumerate() {
        if matches!(tok, "<bos>" | "<eos>" | "<pad>") || tok.starts_with("<schema:") {
            continue;
        }
        if tok == "<prev_state>" {
            in_prev_state = true;
            continue;
        }
        if tok == "</prev_state>" {
            in_prev_state = false;
            continue;
        }
        if in_prev_state {
            continue;
        }
        if tok == "<score_meta>" {
            in_score_meta = true;
            continue;
        }
        if tok == "</score_meta>" {
            in_score_meta = false;
            continue;
        }
        if in_score_meta {
            continue;
        }

        if let Some((kind, has_closer)) = active_span {
            if BracketKind::from_close(tok) == Some(kind) {
                active_span = None;
                continue;
            }
            if kind.is_span_interrupt_with_closer(tok, has_closer) {
                active_span = None;
            } else {
                continue;
            }
        }

        if tok == "<sys>" || tok == "<page>" {
            if cur_sys_has_body {
                systems += 1;
                cur_sys_has_body = false;
            }
            prev_body_tok = None;
            continue;
        }

        cur_sys_has_body = true;

        if let Some(kind) = BracketKind::from_open(tok) {
            let has_closer = kind == BracketKind::Layer3
                && span_has_closer_before_structural_delimiter(&toks, idx + 1);
            active_span = Some((kind, has_closer));
            prev_body_tok = Some(tok);
            continue;
        }

        if is_bar_close_token(tok) && prev_body_tok != Some("<bar-mid>") {
            bars += 1;
        }
        prev_body_tok = Some(tok);
    }

    if cur_sys_has_body {
        systems += 1;
    }

    (systems, bars)
}

/// Detect the number of staves declared in the opening system header of `bekern`.
///
/// Priority:
/// 1. Count `<staff-def>` declarations in the first system header.
/// 2. Else count valid non-cue clefs in the first system header.
/// 3. Else count `<staff>` separators + 1 in the first measure.
/// 4. Else return `1` if the stream has body tokens, or `0` if empty/metadata-only.
pub fn detect_header_staves(bekern: &str) -> usize {
    let raw = bekern.trim();
    if raw.is_empty() {
        return 0;
    }
    let toks: Vec<&str> = raw.split_whitespace().collect();
    let mut i = 0usize;
    if i < toks.len() && is_schema_token(toks[i]) {
        i += 1;
    }
    if i < toks.len() && toks[i] == "<score_meta>" {
        i += 1;
        while i < toks.len() {
            let done = toks[i] == "</score_meta>";
            i += 1;
            if done {
                break;
            }
        }
    }
    while i < toks.len() && matches!(toks[i], "<sys>" | "<page>" | "<bos>" | "<pad>") {
        i += 1;
    }
    if i >= toks.len() {
        return 0;
    }

    // Collect first system tokens up to <sys>/<page>/<eos>
    let mut sys_toks: Vec<&str> = Vec::new();
    while i < toks.len() {
        let t = toks[i];
        if matches!(t, "<sys>" | "<page>" | "<eos>") {
            break;
        }
        if !matches!(t, "<bos>" | "<pad>") {
            sys_toks.push(t);
        }
        i += 1;
    }
    if sys_toks.is_empty() {
        return 0;
    }

    let bekern_full = toks.first().is_some_and(|t| t.starts_with("<schema:full>"))
        || sys_toks.iter().any(|&t| {
            matches!(
                t,
                "<staff-def>" | "<part>" | "<group>" | "<group-stop>" | "<part_name>"
            )
        });
    let sys_text = sys_toks.join(" ");
    let split = split_system_into_header_and_measures(&sys_text, bekern_full);

    let staff_defs = split
        .header
        .iter()
        .filter(|t| t.as_str() == "<staff-def>")
        .count();
    if staff_defs > 0 {
        return staff_defs;
    }

    let clefs = split.header.iter().filter(|t| is_clef_token(t)).count();
    if clefs > 0 {
        return clefs;
    }

    if let Some(first_m) = split.measures.first() {
        let staff_seps = first_m.iter().filter(|t| t.as_str() == "<staff>").count();
        if staff_seps > 0 {
            return staff_seps + 1;
        }
    }

    if split.header.is_empty() && split.measures.is_empty() {
        0
    } else {
        1
    }
}

// ---------------------------------------------------------------------------
// 5. Multi-page streaming tail-state & cross-page header carryover
// ---------------------------------------------------------------------------

pub fn is_tail_special(tok: &str) -> bool {
    matches!(
        tok,
        "<pad>" | "<bos>" | "<eos>" | "<prev_state>" | "</prev_state>" | "<partial_bar>"
    )
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TailStateHeader {
    pub clef: Option<String>,
    pub key: Option<String>,
    pub times: Vec<String>,
}

pub fn infer_staff_count(chunks: &[Vec<String>]) -> usize {
    let m = chunks.len();
    if m <= 1 {
        return m;
    }

    let first_clefs: Vec<Option<&str>> = chunks
        .iter()
        .map(|ch| ch.iter().find(|t| is_clef_token(t)).map(String::as_str))
        .collect();
    let has_time: Vec<bool> = chunks
        .iter()
        .map(|ch| ch.iter().any(|t| is_time_token(t)))
        .collect();

    let mut distinct_clefs: Vec<&str> = Vec::new();
    for c in first_clefs.iter().flatten() {
        if !distinct_clefs.contains(c) {
            distinct_clefs.push(c);
        }
    }
    if distinct_clefs.len() <= 1 {
        return 1;
    }

    for p in 2..=m {
        if !m.is_multiple_of(p) {
            continue;
        }
        let mut ok = true;
        for i in 0..m {
            if let (Some(ci), Some(cp)) = (first_clefs[i], first_clefs[i % p]) {
                if ci != cp {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            return p;
        }
    }

    let mut lead_time = 0usize;
    for ht in has_time {
        if ht {
            lead_time += 1;
        } else {
            break;
        }
    }
    if lead_time >= 2 && m.is_multiple_of(lead_time) {
        return lead_time;
    }

    m
}

pub fn extract_single_staff_tail(chunks: &[Vec<String>]) -> Vec<String> {
    let mut active_clef: Option<String> = None;
    let mut active_key: Option<String> = None;
    let mut active_time: Vec<String> = Vec::new();
    let mut last_was_time: bool;
    let mut measures_since_time = 0usize;
    let mut open_ties: Vec<(String, String)> = Vec::new();
    let mut slur_depth = 0usize;
    let mut open_hairpin: Option<String> = None;
    let mut open_repeat = false;
    let mut has_bar_content = false;
    let mut in_text_span = false;

    let mut last_step: Option<String> = None;
    let mut last_pitch: Option<(String, String)> = None;

    for ch in chunks {
        last_was_time = false;
        let mut in_header_meta_block: Option<&str> = None;
        let mut prev_tok: Option<&str> = None;
        for tok_s in ch {
            let tok = tok_s.as_str();
            let prev = prev_tok;
            prev_tok = Some(tok);
            if in_text_span {
                if tok == LAYER3_CLOSE_TAG {
                    in_text_span = false;
                }
                continue;
            }
            if let Some(close_tag) = in_header_meta_block {
                if tok == close_tag {
                    in_header_meta_block = None;
                }
                continue;
            }
            match tok {
                "<incipit-start>" => {
                    in_header_meta_block = Some("<incipit-stop>");
                    last_was_time = false;
                    continue;
                }
                "<tuning-custom>" => {
                    in_header_meta_block = Some("</tuning-custom>");
                    last_was_time = false;
                    continue;
                }
                "<harm-open>" => {
                    in_header_meta_block = Some("<harm-close>");
                    last_was_time = false;
                    continue;
                }
                "<tempo-open>" => {
                    in_header_meta_block = Some("<tempo-close>");
                    last_was_time = false;
                    continue;
                }
                _ => {}
            }
            if is_layer3_open_tag(tok) {
                in_text_span = true;
                last_was_time = false;
                continue;
            }
            if tok == LAYER3_CLOSE_TAG || is_tail_special(tok) || tok.starts_with("<schema:") {
                last_was_time = false;
                continue;
            }
            if is_clef_token(tok) {
                active_clef = Some(tok.to_string());
                last_step = None;
                last_was_time = false;
                continue;
            }
            if is_key_token(tok) {
                active_key = Some(tok.to_string());
                last_step = None;
                last_was_time = false;
                continue;
            }
            if is_time_token(tok) {
                if last_was_time && active_time.len() == 1 && active_time[0] != tok {
                    active_time.push(tok.to_string());
                } else {
                    active_time = vec![tok.to_string()];
                    measures_since_time = 0;
                }
                last_was_time = true;
                last_step = None;
                continue;
            }
            last_was_time = false;
            if is_bar_close_token(tok) && prev != Some("<bar-mid>") {
                has_bar_content = false;
                measures_since_time += 1;
                if tok == "bar-repeat-right" {
                    open_repeat = false;
                }
                last_step = None;
                continue;
            }

            has_bar_content = true;

            match tok {
                "bar-repeat-left" => {
                    open_repeat = true;
                    last_step = None;
                    continue;
                }
                "hairpin-cresc-start" => {
                    open_hairpin = Some("hairpin-cresc-start".to_string());
                    last_step = None;
                    continue;
                }
                "hairpin-dim-start" => {
                    open_hairpin = Some("hairpin-dim-start".to_string());
                    last_step = None;
                    continue;
                }
                "hairpin-stop" => {
                    open_hairpin = None;
                    last_step = None;
                    continue;
                }
                "slur-start" => {
                    slur_depth += 1;
                    continue;
                }
                "slur-stop" => {
                    slur_depth = slur_depth.saturating_sub(1);
                    continue;
                }
                _ => {}
            }

            if is_step_token(tok) {
                last_step = Some(tok.to_string());
                continue;
            }
            if is_octave_token(tok) {
                if let Some(step) = last_step.take() {
                    last_pitch = Some((step, tok.to_string()));
                    continue;
                }
            }
            if tok == "tie-start" {
                if let Some(ref p) = last_pitch {
                    if !open_ties.contains(p) {
                        open_ties.push(p.clone());
                    }
                }
                continue;
            }
            if tok == "tie-stop" {
                if let Some(ref p) = last_pitch {
                    if let Some(pos) = open_ties.iter().position(|x| x == p) {
                        open_ties.remove(pos);
                    }
                }
                continue;
            }
            if !is_alter_token(tok) && tok != "dot" {
                last_step = None;
            }
        }
    }

    let mut out = Vec::new();
    if let Some(c) = active_clef {
        out.push(c);
    }
    if let Some(k) = active_key {
        out.push(k);
    }
    if active_time.len() == 2 && (measures_since_time % 2) == 1 {
        out.push(active_time[1].clone());
        out.push(active_time[0].clone());
    } else if !active_time.is_empty() {
        out.extend(active_time);
    }
    for (step, oct) in open_ties {
        out.push("tie-start".to_string());
        out.push(step);
        out.push(oct);
    }
    if slur_depth > 0 {
        out.push("slur-start".to_string());
    }
    if let Some(hp) = open_hairpin {
        out.push(hp);
    }
    if open_repeat {
        out.push("bar-repeat-left".to_string());
    }
    if has_bar_content {
        out.push("<partial_bar>".to_string());
    }
    out
}

pub fn extract_leading_score_meta_block(raw_tokens: &[&str]) -> Vec<String> {
    if raw_tokens.is_empty() {
        return Vec::new();
    }
    let mut start = 0usize;
    if raw_tokens.get(start).copied() == Some("<schema:full>") {
        start += 1;
    }
    if raw_tokens.get(start).copied() != Some("<score_meta>") {
        return Vec::new();
    }
    let Some(rel_end) = raw_tokens[start + 1..]
        .iter()
        .position(|&t| t == "</score_meta>")
    else {
        return Vec::new();
    };
    let end = start + 1 + rel_end;
    raw_tokens[start..=end]
        .iter()
        .map(|&s| s.to_string())
        .collect()
}

pub fn split_system_by_measure_local_staff(sys_toks: &[&str]) -> Vec<Vec<String>> {
    let is_header_struct = |t: &str| {
        matches!(
            t,
            "<group>" | "<part>" | "<staff-def>" | "<staff-ossia>" | "<transpose>"
        )
    };
    let mut header_blocks: Vec<Vec<String>> = Vec::new();
    let mut cur_hdr: Vec<String> = Vec::new();
    let mut idx = 0usize;
    let n = sys_toks.len();
    let mut in_span = false;

    while idx < n {
        let t = sys_toks[idx];
        if in_span {
            cur_hdr.push(t.to_string());
            if t == LAYER3_CLOSE_TAG {
                in_span = false;
            }
            idx += 1;
            continue;
        }
        if t == "<part_name>" {
            if !cur_hdr.is_empty() && cur_hdr.iter().any(|x| is_clef_token(x)) {
                header_blocks.push(std::mem::take(&mut cur_hdr));
            }
            cur_hdr.push(t.to_string());
            in_span = true;
            idx += 1;
            continue;
        }
        if matches!(
            t,
            "<tuning-custom>" | "<incipit-start>" | "<harm-open>" | "<tempo-open>"
        ) {
            let close_tok = match t {
                "<tuning-custom>" => "</tuning-custom>",
                "<incipit-start>" => "<incipit-stop>",
                "<harm-open>" => "<harm-close>",
                _ => "<tempo-close>",
            };
            cur_hdr.push(t.to_string());
            idx += 1;
            while idx < n {
                cur_hdr.push(sys_toks[idx].to_string());
                let done = sys_toks[idx] == close_tok;
                idx += 1;
                if done {
                    break;
                }
            }
            continue;
        }
        if is_header_struct(t)
            || is_staff_lines_token(t)
            || t.starts_with("tuning-")
            || is_group_symbol_or_none(t)
        {
            if (t == "<staff-def>" || t == "<part>")
                && !cur_hdr.is_empty()
                && cur_hdr.iter().any(|x| is_clef_token(x))
            {
                header_blocks.push(std::mem::take(&mut cur_hdr));
            }
            cur_hdr.push(t.to_string());
            idx += 1;
            continue;
        }
        if is_clef_token(t) {
            if !cur_hdr.is_empty() && cur_hdr.iter().any(|x| is_clef_token(x)) {
                header_blocks.push(std::mem::take(&mut cur_hdr));
            }
            cur_hdr.push(t.to_string());
            idx += 1;
            continue;
        }
        if is_key_token(t) || is_time_token(t) {
            cur_hdr.push(t.to_string());
            idx += 1;
            continue;
        }
        let prev_is_transpose = cur_hdr.last().is_some_and(|x| x == "<transpose>")
            || (cur_hdr.len() >= 2 && cur_hdr[cur_hdr.len() - 2] == "<transpose>");
        if prev_is_transpose {
            cur_hdr.push(t.to_string());
            idx += 1;
            continue;
        }
        break;
    }
    if !cur_hdr.is_empty() {
        header_blocks.push(cur_hdr);
    }

    struct MeasureGroup<'a> {
        staves: Vec<Vec<&'a str>>,
        close_bar: Option<&'a str>,
    }

    let body = &sys_toks[idx..];
    let mut measures: Vec<MeasureGroup<'_>> = Vec::new();
    let mut cur_staves: Vec<Vec<&str>> = vec![Vec::new()];
    in_span = false;
    let mut prev_body_tok: Option<&str> = None;
    let mut in_v5_close: Option<&str> = None;

    for &t in body {
        let prev = prev_body_tok;
        prev_body_tok = Some(t);
        if let Some(close_tok) = in_v5_close {
            if t == close_tok {
                in_v5_close = None;
            }
            continue;
        }
        if in_span {
            if t == LAYER3_CLOSE_TAG {
                in_span = false;
            }
            continue;
        }
        if t == "<harm-open>" || t == "<tempo-open>" {
            in_v5_close = Some(if t == "<harm-open>" {
                "<harm-close>"
            } else {
                "<tempo-close>"
            });
            continue;
        }
        if is_layer3_open_tag(t) {
            in_span = true;
            continue;
        }
        if t == LAYER3_CLOSE_TAG {
            continue;
        }
        if t == "<staff>" {
            cur_staves.push(Vec::new());
        } else if is_bar_close_token(t) && prev != Some("<bar-mid>") {
            measures.push(MeasureGroup {
                staves: std::mem::take(&mut cur_staves),
                close_bar: Some(t),
            });
            cur_staves = vec![Vec::new()];
        } else {
            if let Some(last) = cur_staves.last_mut() {
                last.push(t);
            }
        }
    }
    if cur_staves.iter().any(|s| !s.is_empty()) {
        measures.push(MeasureGroup {
            staves: cur_staves,
            close_bar: None,
        });
    }

    let mut n_staves = header_blocks.len().max(1);
    for m in &measures {
        if m.staves.len() > n_staves {
            n_staves = m.staves.len();
        }
    }
    let mut per_staff: Vec<Vec<String>> = vec![Vec::new(); n_staves];
    for (s, hb) in header_blocks.into_iter().enumerate() {
        per_staff[s].extend(hb);
    }
    for m in measures {
        for (s, staff_vec) in per_staff.iter_mut().enumerate() {
            if let Some(st_toks) = m.staves.get(s) {
                staff_vec.extend(st_toks.iter().map(|&x| x.to_string()));
            }
            if let Some(cb) = m.close_bar {
                staff_vec.push(cb.to_string());
            }
        }
    }
    per_staff
}

pub fn extract_page_tail_state(bekern_str: &str) -> Vec<String> {
    let raw = bekern_str.trim();
    if raw.is_empty() {
        return Vec::new();
    }
    let raw_tokens: Vec<&str> = raw.split_whitespace().collect();
    let leading_score_meta = extract_leading_score_meta_block(&raw_tokens);
    let mut tokens: Vec<&str> = Vec::new();
    let mut in_prev_state = false;
    let mut in_score_meta = false;

    for &tok in &raw_tokens {
        if tok == "<prev_state>" {
            in_prev_state = true;
            continue;
        }
        if tok == "</prev_state>" {
            in_prev_state = false;
            continue;
        }
        if tok == "<score_meta>" {
            in_score_meta = true;
            continue;
        }
        if tok == "</score_meta>" {
            in_score_meta = false;
            continue;
        }
        if in_prev_state || in_score_meta || tok == "<schema:full>" || is_tail_special(tok) {
            continue;
        }
        tokens.push(tok);
    }

    if tokens.is_empty() {
        return leading_score_meta;
    }

    let mut chunks: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for tok in tokens {
        if tok == "<sys>" {
            if !cur.is_empty() {
                chunks.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(tok.to_string());
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    if chunks.is_empty() {
        return leading_score_meta;
    }

    let uses_measure_local_staff = chunks.iter().any(|ch| ch.iter().any(|t| t == "<staff>"));
    let mut staff_chunks: Vec<Vec<Vec<String>>>;
    if uses_measure_local_staff {
        let mut per_sys: Vec<Vec<Vec<String>>> = Vec::with_capacity(chunks.len());
        let mut n_staves = 1usize;
        for ch in &chunks {
            let refs: Vec<&str> = ch.iter().map(String::as_str).collect();
            let split = split_system_by_measure_local_staff(&refs);
            if split.len() > n_staves {
                n_staves = split.len();
            }
            per_sys.push(split);
        }
        staff_chunks = vec![Vec::new(); n_staves];
        for s_list in per_sys {
            for (s, st) in s_list.into_iter().enumerate() {
                if !st.is_empty() {
                    staff_chunks[s].push(st);
                }
            }
        }
    } else {
        let n_staves = infer_staff_count(&chunks).max(1);
        staff_chunks = vec![Vec::new(); n_staves];
        for (i, ch) in chunks.into_iter().enumerate() {
            staff_chunks[i % n_staves].push(ch);
        }
    }

    let mut result = leading_score_meta;
    let mut has_staff_tail = false;
    for s_chunks in staff_chunks {
        let s_tail = extract_single_staff_tail(&s_chunks);
        if s_tail.is_empty() {
            continue;
        }
        if has_staff_tail {
            result.push("<staff>".to_string());
        }
        result.extend(s_tail);
        has_staff_tail = true;
    }
    result
}

pub fn parse_tail_state_headers(prev_tail_state: &[&str]) -> Vec<TailStateHeader> {
    let toks: Vec<&str> = prev_tail_state
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if toks.is_empty() {
        return Vec::new();
    }

    let mut staves: Vec<TailStateHeader> = Vec::new();
    let mut cur = TailStateHeader::default();
    let mut in_score_meta = false;
    let mut last_was_time = false;

    let flush =
        |staves: &mut Vec<TailStateHeader>, cur: &mut TailStateHeader, last_was_time: &mut bool| {
            if cur.clef.is_some() || cur.key.is_some() || !cur.times.is_empty() {
                staves.push(std::mem::take(cur));
            } else {
                *cur = TailStateHeader::default();
            }
            *last_was_time = false;
        };

    for t in toks {
        if t == "<score_meta>" {
            in_score_meta = true;
            continue;
        }
        if t == "</score_meta>" {
            in_score_meta = false;
            continue;
        }
        if in_score_meta {
            continue;
        }
        if t == "<staff>" || t == "<sys>" {
            flush(&mut staves, &mut cur, &mut last_was_time);
        } else if is_clef_token(t) {
            cur.clef = Some(t.to_string());
            last_was_time = false;
        } else if is_key_token(t) {
            cur.key = Some(t.to_string());
            last_was_time = false;
        } else if is_time_token(t) {
            if last_was_time && cur.times.len() == 1 && cur.times[0] != t {
                cur.times.push(t.to_string());
            } else {
                cur.times = vec![t.to_string()];
            }
            last_was_time = true;
        } else {
            last_was_time = false;
        }
    }
    flush(&mut staves, &mut cur, &mut last_was_time);
    staves
}

fn is_full_schema_structural_start(tok: &str) -> bool {
    matches!(
        tok,
        "<group>" | "<part>" | "<staff-def>" | "<staff>" | "<score_meta>"
    )
}

pub fn apply_cross_page_header_carryover(page_bekern: &str, prev_tail_state: &[&str]) -> String {
    let raw = page_bekern.trim();
    if raw.is_empty() {
        return String::new();
    }
    let prev_toks: Vec<&str> = prev_tail_state
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let prev_score_meta = extract_leading_score_meta_block(&prev_toks);
    let prev_staves = parse_tail_state_headers(&prev_toks);
    if prev_staves.is_empty() && prev_score_meta.is_empty() {
        return raw.to_string();
    }

    let raw_tokens: Vec<&str> = raw.split_whitespace().collect();
    let is_full_schema = raw_tokens.first().copied() == Some("<schema:full>");
    let mut prefix_toks: Vec<String> = Vec::new();
    let mut body_tokens: &[&str] = &raw_tokens;
    let mut had_leading_sys = false;

    if is_full_schema {
        let mut idx = 1usize;
        prefix_toks.push("<schema:full>".to_string());
        if raw_tokens.get(idx).copied() == Some("<score_meta>") {
            if let Some(rel_end) = raw_tokens[idx + 1..]
                .iter()
                .position(|&t| t == "</score_meta>")
            {
                let end = idx + 1 + rel_end;
                for &t in &raw_tokens[idx..=end] {
                    prefix_toks.push(t.to_string());
                }
                idx = end + 1;
            }
        } else if !prev_score_meta.is_empty() {
            prefix_toks.extend(prev_score_meta);
        }
        if raw_tokens.get(idx).copied() == Some("<sys>") {
            had_leading_sys = true;
            idx += 1;
        }
        body_tokens = &raw_tokens[idx..];
    }

    if prev_staves.is_empty() || body_tokens.is_empty() {
        if !is_full_schema {
            return raw.to_string();
        }
        let mut out = prefix_toks;
        if had_leading_sys {
            out.push("<sys>".to_string());
        }
        if !body_tokens.is_empty() {
            out.extend(body_tokens.iter().map(|&s| s.to_string()));
        }
        return out.join(" ");
    }

    struct RunningStaff {
        clef: Option<String>,
        key: Option<String>,
        times: Vec<String>,
        alt_parity: usize,
    }

    let mut running_staves: Vec<RunningStaff> = prev_staves
        .into_iter()
        .map(|s| RunningStaff {
            clef: s.clef,
            key: s.key,
            times: s.times,
            alt_parity: 0,
        })
        .collect();

    let body_joined = body_tokens.join(" ");
    let raw_systems: Vec<&str> = body_joined
        .split("<sys>")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if raw_systems.is_empty() {
        if !is_full_schema {
            return raw.to_string();
        }
        return if had_leading_sys {
            format!("{} <sys>", prefix_toks.join(" "))
        } else {
            prefix_toks.join(" ")
        };
    }

    let mut out_systems: Vec<String> = Vec::with_capacity(raw_systems.len());
    for sys_str in raw_systems {
        let toks: Vec<&str> = sys_str.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }

        let final_toks: Vec<String>;
        if is_full_schema && is_full_schema_structural_start(toks[0]) {
            let is_header_struct = |t: &str| {
                matches!(
                    t,
                    "<group>" | "<part>" | "<staff-def>" | "<staff-ossia>" | "<transpose>"
                )
            };
            let mut hdr_out: Vec<String> = Vec::new();
            let mut pos = 0usize;
            let mut staff_idx = 0usize;
            let mut block_lead: Vec<String> = Vec::new();
            let mut block_clef: Option<String> = None;
            let mut block_key: Option<String> = None;
            let mut block_times: Vec<String> = Vec::new();
            let mut last_was_time = false;
            let mut in_span = false;

            let flush_staff_header =
                |hdr_out: &mut Vec<String>,
                 staff_idx: &mut usize,
                 block_lead: &mut Vec<String>,
                 block_clef: &mut Option<String>,
                 block_key: &mut Option<String>,
                 block_times: &mut Vec<String>,
                 last_was_time: &mut bool,
                 running_staves: &mut [RunningStaff]| {
                    if block_lead.is_empty()
                        && block_clef.is_none()
                        && block_key.is_none()
                        && block_times.is_empty()
                    {
                        return;
                    }
                    let rs_idx = (*staff_idx).min(running_staves.len() - 1);
                    let st = &mut running_staves[rs_idx];
                    let eff_clef = block_clef.clone().or_else(|| st.clef.clone());
                    let eff_key = block_key.clone().or_else(|| st.key.clone());
                    let mut eff_times = if !block_times.is_empty() {
                        block_times.clone()
                    } else {
                        st.times.clone()
                    };
                    if block_times.is_empty() && eff_times.len() == 2 && st.alt_parity == 1 {
                        eff_times = vec![eff_times[1].clone(), eff_times[0].clone()];
                    }
                    hdr_out.append(block_lead);
                    if let Some(ref c) = eff_clef {
                        hdr_out.push(c.clone());
                    }
                    if let Some(ref k) = eff_key {
                        hdr_out.push(k.clone());
                    }
                    if !eff_times.is_empty() {
                        hdr_out.extend(eff_times);
                    }
                    if let Some(c) = eff_clef {
                        st.clef = Some(c);
                    }
                    if let Some(k) = eff_key {
                        st.key = Some(k);
                    }
                    if !block_times.is_empty() {
                        st.times = block_times.clone();
                        st.alt_parity = 0;
                    }
                    *staff_idx += 1;
                    *block_clef = None;
                    *block_key = None;
                    block_times.clear();
                    *last_was_time = false;
                };

            while pos < toks.len() {
                let t = toks[pos];
                if in_span {
                    block_lead.push(t.to_string());
                    if t == LAYER3_CLOSE_TAG {
                        in_span = false;
                    }
                    pos += 1;
                    continue;
                }
                if t == "<part_name>" {
                    if block_clef.is_some() || block_key.is_some() || !block_times.is_empty() {
                        flush_staff_header(
                            &mut hdr_out,
                            &mut staff_idx,
                            &mut block_lead,
                            &mut block_clef,
                            &mut block_key,
                            &mut block_times,
                            &mut last_was_time,
                            &mut running_staves,
                        );
                    }
                    block_lead.push(t.to_string());
                    in_span = true;
                    pos += 1;
                    continue;
                }
                if t == "<tuning-custom>" || t == "<incipit-start>" {
                    let close_tok = if t == "<tuning-custom>" {
                        "</tuning-custom>"
                    } else {
                        "<incipit-stop>"
                    };
                    block_lead.push(t.to_string());
                    pos += 1;
                    while pos < toks.len() {
                        block_lead.push(toks[pos].to_string());
                        let done = toks[pos] == close_tok;
                        pos += 1;
                        if done {
                            break;
                        }
                    }
                    continue;
                }
                if t == "<transpose>" {
                    block_lead.push(t.to_string());
                    pos += 1;
                    let mut n_args = 0usize;
                    while n_args < 3 && pos < toks.len() && is_transpose_arg(toks[pos]) {
                        block_lead.push(toks[pos].to_string());
                        pos += 1;
                        n_args += 1;
                    }
                    continue;
                }
                if is_header_struct(t)
                    || is_staff_lines_token(t)
                    || t.starts_with("tuning-")
                    || is_group_symbol_or_none(t)
                {
                    if (t == "<staff-def>" || t == "<part>")
                        && (block_clef.is_some() || block_key.is_some() || !block_times.is_empty())
                    {
                        flush_staff_header(
                            &mut hdr_out,
                            &mut staff_idx,
                            &mut block_lead,
                            &mut block_clef,
                            &mut block_key,
                            &mut block_times,
                            &mut last_was_time,
                            &mut running_staves,
                        );
                    }
                    block_lead.push(t.to_string());
                    pos += 1;
                    continue;
                }
                if is_clef_token(t) {
                    if block_clef.is_some() {
                        flush_staff_header(
                            &mut hdr_out,
                            &mut staff_idx,
                            &mut block_lead,
                            &mut block_clef,
                            &mut block_key,
                            &mut block_times,
                            &mut last_was_time,
                            &mut running_staves,
                        );
                    }
                    block_clef = Some(t.to_string());
                    last_was_time = false;
                    pos += 1;
                    continue;
                }
                if is_key_token(t) {
                    block_key = Some(t.to_string());
                    last_was_time = false;
                    pos += 1;
                    continue;
                }
                if is_time_token(t) {
                    if last_was_time && block_times.len() == 1 && block_times[0] != t {
                        block_times.push(t.to_string());
                    } else {
                        block_times = vec![t.to_string()];
                    }
                    last_was_time = true;
                    pos += 1;
                    continue;
                }
                break;
            }
            flush_staff_header(
                &mut hdr_out,
                &mut staff_idx,
                &mut block_lead,
                &mut block_clef,
                &mut block_key,
                &mut block_times,
                &mut last_was_time,
                &mut running_staves,
            );
            let mut combined = hdr_out;
            combined.extend(toks[pos..].iter().map(|&s| s.to_string()));
            final_toks = combined;

            let bar_count = toks[pos..]
                .iter()
                .filter(|&&t| is_bar_close_token(t))
                .count();
            if bar_count % 2 == 1 {
                for st in &mut running_staves {
                    if st.times.len() == 2 {
                        st.alt_parity ^= 1;
                    }
                }
            }
        } else {
            let sys_index = out_systems.len();
            let staff_len = running_staves.len();
            let staff = &mut running_staves[sys_index % staff_len];
            let mut header_end = 0usize;
            let mut lead_clef: Option<String> = None;
            let mut lead_key: Option<String> = None;
            let mut lead_times: Vec<String> = Vec::new();
            let mut last_was_time = false;

            while header_end < toks.len() {
                let t = toks[header_end];
                if is_clef_token(t) {
                    lead_clef = Some(t.to_string());
                    last_was_time = false;
                    header_end += 1;
                } else if is_key_token(t) {
                    lead_key = Some(t.to_string());
                    last_was_time = false;
                    header_end += 1;
                } else if is_time_token(t) {
                    if last_was_time && lead_times.len() == 1 && lead_times[0] != t {
                        lead_times.push(t.to_string());
                    } else {
                        lead_times = vec![t.to_string()];
                    }
                    last_was_time = true;
                    header_end += 1;
                } else {
                    break;
                }
            }

            if lead_clef.is_some() && lead_key.is_some() && !lead_times.is_empty() {
                final_toks = toks.iter().map(|&s| s.to_string()).collect();
            } else {
                let mut merged_header: Vec<String> = Vec::new();
                let eff_clef = lead_clef.or_else(|| staff.clef.clone());
                let eff_key = lead_key.or_else(|| staff.key.clone());
                let mut eff_times = if !lead_times.is_empty() {
                    lead_times
                } else {
                    staff.times.clone()
                };
                if merged_header.is_empty()
                    && eff_times.len() == 2
                    && staff.alt_parity == 1
                    && toks[..header_end].iter().all(|&t| !is_time_token(t))
                {
                    eff_times = vec![eff_times[1].clone(), eff_times[0].clone()];
                }
                if let Some(c) = eff_clef {
                    merged_header.push(c);
                }
                if let Some(k) = eff_key {
                    merged_header.push(k);
                }
                if !eff_times.is_empty() {
                    merged_header.extend(eff_times);
                }
                merged_header.extend(toks[header_end..].iter().map(|&s| s.to_string()));
                final_toks = merged_header;
            }

            let mut run_last_was_time = false;
            for t in &final_toks {
                if is_clef_token(t) {
                    staff.clef = Some(t.clone());
                    run_last_was_time = false;
                } else if is_key_token(t) {
                    staff.key = Some(t.clone());
                    run_last_was_time = false;
                } else if is_time_token(t) {
                    if run_last_was_time && staff.times.len() == 1 && staff.times[0] != *t {
                        staff.times.push(t.clone());
                    } else {
                        staff.times = vec![t.clone()];
                        staff.alt_parity = 0;
                    }
                    run_last_was_time = true;
                } else {
                    run_last_was_time = false;
                    if is_bar_close_token(t) && staff.times.len() == 2 {
                        staff.alt_parity ^= 1;
                    }
                }
            }
        }

        out_systems.push(final_toks.join(" "));
    }

    let carried_body = out_systems.join(" <sys> ");
    if !is_full_schema {
        return carried_body;
    }
    let head = prefix_toks.join(" ");
    if had_leading_sys {
        format!("{head} <sys> {carried_body}")
    } else {
        format!("{head} {carried_body}")
    }
}

// ---------------------------------------------------------------------------
// 6. Compile fallback header/system splitting & measure-by-measure recovery
// ---------------------------------------------------------------------------

pub fn strip_score_meta_from_header(header: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(header.len());
    let mut i = 0usize;
    while i < header.len() {
        if header[i] == "<score_meta>" {
            i += 1;
            while i < header.len() && header[i] != "</score_meta>" {
                i += 1;
            }
            i += 1;
            continue;
        }
        out.push(header[i].clone());
        i += 1;
    }
    out
}

pub fn extract_time_toks_from_header(header: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let n = header.len();
    let mut i = 0usize;
    while i < n {
        let t = header[i].as_str();
        if t == "time-open" {
            out.push(header[i].clone());
            i += 1;
            while i < n {
                out.push(header[i].clone());
                if header[i] == "time-close" {
                    break;
                }
                i += 1;
            }
        } else if t == "time" {
            let mut j = i + 1;
            let mut num_toks: Vec<&str> = Vec::new();
            while j < n && is_digit_token(&header[j]) && num_toks.len() < 2 {
                num_toks.push(&header[j]);
                j += 1;
            }
            if !num_toks.is_empty() && j < n && header[j] == "/" {
                j += 1;
                let mut den_toks: Vec<&str> = Vec::new();
                while j < n && is_digit_token(&header[j]) && den_toks.len() < 2 {
                    den_toks.push(&header[j]);
                    j += 1;
                }
                if !den_toks.is_empty() {
                    out.push(header[i].clone());
                    for nt in num_toks {
                        out.push(nt.to_string());
                    }
                    out.push("/".to_string());
                    for dt in den_toks {
                        out.push(dt.to_string());
                    }
                    i = j - 1;
                }
            }
        } else if is_time_token(t) {
            out.push(header[i].clone());
        }
        i += 1;
    }
    out
}

pub fn extract_key_toks_from_header(header: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let n = header.len();
    let mut i = 0usize;
    while i < n {
        let t = header[i].as_str();
        if t == "key-custom-open" {
            out.push(header[i].clone());
            i += 1;
            while i < n {
                out.push(header[i].clone());
                if header[i] == "key-custom-close" {
                    break;
                }
                i += 1;
            }
        } else if is_key_token(t) {
            out.push(header[i].clone());
        }
        i += 1;
    }
    out
}

pub fn replace_header_key_or_time(
    base_header: &[String],
    new_key_toks: &[String],
    new_time_toks: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    let mut key_inserted = false;
    let mut time_inserted = false;
    let n = base_header.len();
    let mut i = 0usize;
    while i < n {
        let t = base_header[i].as_str();
        if !new_key_toks.is_empty() && t == "key-custom-open" {
            if !key_inserted {
                out.extend_from_slice(new_key_toks);
                key_inserted = true;
            }
            i += 1;
            while i < n && base_header[i] != "key-custom-close" {
                i += 1;
            }
            i += 1;
            continue;
        }
        if !new_key_toks.is_empty() && is_key_token(t) {
            if !key_inserted {
                out.extend_from_slice(new_key_toks);
                key_inserted = true;
            }
            i += 1;
            continue;
        }
        if !new_time_toks.is_empty() && t == "time-open" {
            if !time_inserted {
                out.extend_from_slice(new_time_toks);
                time_inserted = true;
            }
            i += 1;
            while i < n && base_header[i] != "time-close" {
                i += 1;
            }
            i += 1;
            continue;
        }
        if !new_time_toks.is_empty() && t == "time" {
            let mut j = i + 1;
            let mut num_toks = 0usize;
            while j < n && is_digit_token(&base_header[j]) && num_toks < 2 {
                num_toks += 1;
                j += 1;
            }
            if num_toks > 0 && j < n && base_header[j] == "/" {
                j += 1;
                let mut den_toks = 0usize;
                while j < n && is_digit_token(&base_header[j]) && den_toks < 2 {
                    den_toks += 1;
                    j += 1;
                }
                if den_toks > 0 {
                    if !time_inserted {
                        out.extend_from_slice(new_time_toks);
                        time_inserted = true;
                    }
                    i = j;
                    continue;
                }
            }
        }
        if !new_time_toks.is_empty() && is_time_token(t) {
            if !time_inserted {
                out.extend_from_slice(new_time_toks);
                time_inserted = true;
            }
            i += 1;
            continue;
        }
        out.push(base_header[i].clone());
        i += 1;
    }
    if !new_key_toks.is_empty() && !key_inserted {
        out.extend_from_slice(new_key_toks);
    }
    if !new_time_toks.is_empty() && !time_inserted {
        out.extend_from_slice(new_time_toks);
    }
    out
}

pub fn merge_continuation_header(
    last_valid_header: &[String],
    cur_header: &[String],
) -> Vec<String> {
    if last_valid_header.is_empty() {
        return cur_header.to_vec();
    }
    if cur_header.is_empty() {
        return last_valid_header.to_vec();
    }
    let new_key_toks = extract_key_toks_from_header(cur_header);
    let new_time_toks = extract_time_toks_from_header(cur_header);
    if new_key_toks.is_empty() && new_time_toks.is_empty() {
        return last_valid_header.to_vec();
    }
    replace_header_key_or_time(last_valid_header, &new_key_toks, &new_time_toks)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedSystemHeaders {
    pub probe_header: Vec<String>,
    pub emit_header: Vec<String>,
    pub next_last_valid_header: Vec<String>,
}

pub fn resolve_system_fallback_headers(
    header: &[String],
    last_valid_header: &[String],
    bekern_full: bool,
    is_first_kept_system: bool,
) -> ResolvedSystemHeaders {
    let clean_header = strip_score_meta_from_header(header);
    let has_clef = clean_header.iter().any(|t| is_clef_token(t));
    let has_staff_def = clean_header.iter().any(|t| t == "<staff-def>");

    if has_clef {
        let carried_time = if extract_time_toks_from_header(&clean_header).is_empty()
            && !last_valid_header.is_empty()
        {
            extract_time_toks_from_header(last_valid_header)
        } else {
            Vec::new()
        };
        let mut probe_header = clean_header.clone();
        if !carried_time.is_empty() {
            probe_header.extend(carried_time);
        }

        let mut next_last_valid_header = probe_header.clone();
        if bekern_full && !has_staff_def && last_valid_header.iter().any(|t| t == "<staff-def>") {
            let prev_clefs: Vec<&str> = last_valid_header
                .iter()
                .filter(|t| is_clef_token(t))
                .map(String::as_str)
                .collect();
            let cur_clefs: Vec<&str> = clean_header
                .iter()
                .filter(|t| is_clef_token(t))
                .map(String::as_str)
                .collect();
            if !prev_clefs.is_empty() && prev_clefs.len() == cur_clefs.len() {
                let mut clef_cursor = 0usize;
                let with_clefs: Vec<String> = last_valid_header
                    .iter()
                    .map(|t| {
                        if is_clef_token(t) {
                            let c = cur_clefs[clef_cursor].to_string();
                            clef_cursor += 1;
                            c
                        } else {
                            t.clone()
                        }
                    })
                    .collect();
                next_last_valid_header = replace_header_key_or_time(
                    &with_clefs,
                    &extract_key_toks_from_header(&clean_header),
                    &extract_time_toks_from_header(&clean_header),
                );
                probe_header = next_last_valid_header.clone();
            }
        }

        let emit_header = if is_first_kept_system
            && bekern_full
            && !has_staff_def
            && last_valid_header.iter().any(|t| t == "<staff-def>")
        {
            next_last_valid_header.clone()
        } else {
            clean_header
        };

        return ResolvedSystemHeaders {
            probe_header,
            emit_header,
            next_last_valid_header,
        };
    }

    if !last_valid_header.is_empty() {
        let carried = merge_continuation_header(last_valid_header, &clean_header);
        return ResolvedSystemHeaders {
            probe_header: carried.clone(),
            emit_header: if is_first_kept_system {
                carried.clone()
            } else {
                clean_header
            },
            next_last_valid_header: carried,
        };
    }

    ResolvedSystemHeaders {
        probe_header: clean_header.clone(),
        emit_header: clean_header,
        next_last_valid_header: Vec::new(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitSystemResult {
    pub header: Vec<String>,
    pub measures: Vec<Vec<String>>,
}

pub fn split_system_into_header_and_measures(
    sys_text: &str,
    bekern_full: bool,
) -> SplitSystemResult {
    let toks: Vec<&str> = sys_text.split_whitespace().collect();
    let mut header: Vec<String> = Vec::new();
    let mut i = 0usize;
    let n = toks.len();

    while i < n {
        let tok = toks[i];
        let cls = classify_bekern_token(tok);
        if matches!(
            tok,
            "time-open" | "key-custom-open" | "<tuning-custom>" | "<incipit-start>"
        ) {
            let close_tok = match tok {
                "time-open" => "time-close",
                "key-custom-open" => "key-custom-close",
                "<tuning-custom>" => "</tuning-custom>",
                _ => "<incipit-stop>",
            };
            header.push(tok.to_string());
            i += 1;
            while i < n {
                header.push(toks[i].to_string());
                let done = toks[i] == close_tok;
                i += 1;
                if done {
                    break;
                }
            }
        } else if (cls & CLS_HEADER) != 0 {
            header.push(tok.to_string());
            i += 1;
        } else if bekern_full && tok == "<score_meta>" {
            header.push(tok.to_string());
            i += 1;
            while i < n {
                header.push(toks[i].to_string());
                let done = toks[i] == "</score_meta>";
                i += 1;
                if done {
                    break;
                }
            }
        } else if bekern_full && tok == "<part_name>" {
            header.push(tok.to_string());
            i += 1;
            while i < n {
                header.push(toks[i].to_string());
                let done = toks[i] == LAYER3_CLOSE_TAG;
                i += 1;
                if done {
                    break;
                }
            }
        } else if bekern_full && tok == "<transpose>" {
            header.push(tok.to_string());
            i += 1;
            let mut t_args = 0usize;
            while t_args < 2 && i < n && is_signed_int_token(toks[i]) {
                header.push(toks[i].to_string());
                i += 1;
                t_args += 1;
            }
        } else if bekern_full && tok == "capo" {
            header.push(tok.to_string());
            i += 1;
            let mut capo_digits = 0usize;
            while capo_digits < 2
                && i < n
                && !toks[i].is_empty()
                && toks[i].bytes().all(|b| b.is_ascii_digit())
            {
                header.push(toks[i].to_string());
                i += 1;
                capo_digits += 1;
            }
        } else if bekern_full
            && (is_full_header_token(tok)
                || is_full_header_extra_token(tok)
                || tok.starts_with("lines-")
                || tok.starts_with("tuning-")
                || tok.starts_with("name-")
                || tok.starts_with("trans-")
                || tok.starts_with("diat-")
                || tok.starts_with("chrom-"))
        {
            header.push(tok.to_string());
            i += 1;
        } else if (cls & CLS_TIME_KW) != 0 {
            let mut j = i + 1;
            let mut num_toks: Vec<&str> = Vec::new();
            while j < n && is_digit_token(toks[j]) && num_toks.len() < 2 {
                num_toks.push(toks[j]);
                j += 1;
            }
            if !num_toks.is_empty() && j < n && toks[j] == "/" {
                j += 1;
                let mut den_toks: Vec<&str> = Vec::new();
                while j < n && is_digit_token(toks[j]) && den_toks.len() < 2 {
                    den_toks.push(toks[j]);
                    j += 1;
                }
                if !den_toks.is_empty() {
                    header.push(tok.to_string());
                    for nt in num_toks {
                        header.push(nt.to_string());
                    }
                    header.push("/".to_string());
                    for dt in den_toks {
                        header.push(dt.to_string());
                    }
                    i = j;
                    continue;
                }
            }
            break;
        } else {
            break;
        }
    }

    let mut measures: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut active_span: Option<(BracketKind, bool)> = None;
    while i < n {
        let t = toks[i];
        let prev = if i > 0 { Some(toks[i - 1]) } else { None };
        if let Some((kind, has_closer)) = active_span {
            cur.push(t.to_string());
            if BracketKind::from_close(t) == Some(kind) {
                active_span = None;
                i += 1;
                continue;
            }
            if kind.is_span_interrupt_with_closer(t, has_closer) {
                active_span = None;
                if is_bar_close_token(t) && prev != Some("<bar-mid>") {
                    measures.push(std::mem::take(&mut cur));
                } else if let Some(new_kind) = BracketKind::from_open(t) {
                    let new_has_closer = new_kind == BracketKind::Layer3
                        && span_has_closer_before_structural_delimiter(&toks, i + 1);
                    active_span = Some((new_kind, new_has_closer));
                }
            }
            i += 1;
            continue;
        }
        if let Some(kind) = BracketKind::from_open(t) {
            let has_closer = kind == BracketKind::Layer3
                && span_has_closer_before_structural_delimiter(&toks, i + 1);
            active_span = Some((kind, has_closer));
            cur.push(t.to_string());
            i += 1;
            continue;
        }
        cur.push(t.to_string());
        if is_bar_close_token(t) && prev != Some("<bar-mid>") {
            measures.push(std::mem::take(&mut cur));
        }
        i += 1;
    }
    if !cur.is_empty() {
        measures.push(cur);
    }

    SplitSystemResult { header, measures }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasureFallbackResult {
    pub bekern: String,
    pub dropped_measures: usize,
    pub surviving_bar_indices: Vec<usize>,
}

/// Recover a failing sanitized `bekern+` stream measure-by-measure using the
/// provided `validate_syntax` probe (`compileBekernWithFallback` fallback loop).
pub fn recover_bekern_measure_by_measure<F>(
    sanitized: &str,
    bekern_full: bool,
    mut validate_syntax: F,
) -> Result<MeasureFallbackResult, String>
where
    F: FnMut(&str) -> bool,
{
    let eff_bekern_full = bekern_full || sanitized.trim_start().starts_with("<schema:full>");
    let mut score_prefix = String::new();
    let mut body_to_split = sanitized.to_string();

    if eff_bekern_full {
        let toks: Vec<&str> = sanitized.split_whitespace().collect();
        let mut p_idx = 0usize;
        if p_idx < toks.len() && toks[p_idx].starts_with("<schema:") {
            p_idx += 1;
        }
        if p_idx < toks.len() && toks[p_idx] == "<score_meta>" {
            if let Some(rel_end) = toks[p_idx + 1..].iter().position(|&t| t == "</score_meta>") {
                p_idx = p_idx + 1 + rel_end + 1;
            }
        }
        if p_idx > 0 {
            score_prefix = toks[..p_idx].join(" ");
            body_to_split = toks[p_idx..].join(" ");
        }
    }

    let mut raw_system_entries: Vec<(Option<&str>, String)> = Vec::new();
    let mut pending_sep: Option<&str> = None;
    let mut cur_toks: Vec<&str> = Vec::new();
    for tok in body_to_split.split_whitespace() {
        if tok == "<sys>" || tok == "<page>" {
            if !cur_toks.is_empty() {
                let sep = if raw_system_entries.is_empty() {
                    None
                } else {
                    Some(pending_sep.unwrap_or("<sys>"))
                };
                raw_system_entries.push((sep, cur_toks.join(" ")));
                cur_toks.clear();
                pending_sep = Some(tok);
            } else if !raw_system_entries.is_empty() && pending_sep != Some("<page>") {
                pending_sep = Some(tok);
            }
        } else {
            cur_toks.push(tok);
        }
    }
    if !cur_toks.is_empty() {
        let sep = if raw_system_entries.is_empty() {
            None
        } else {
            Some(pending_sep.unwrap_or("<sys>"))
        };
        raw_system_entries.push((sep, cur_toks.join(" ")));
    }

    let mut kept_systems: Vec<(String, String)> = Vec::new();
    let mut surviving_bar_indices: Vec<usize> = Vec::new();
    let mut global_bar_cursor = 0usize;
    let mut dropped_measures = 0usize;
    let mut carry_sep: Option<&str> = None;
    let mut last_valid_header: Vec<String> = Vec::new();

    for (sep, sys_text) in raw_system_entries {
        let split = split_system_into_header_and_measures(&sys_text, eff_bekern_full);
        let resolved = resolve_system_fallback_headers(
            &split.header,
            &last_valid_header,
            eff_bekern_full,
            kept_systems.is_empty(),
        );
        if !resolved.next_last_valid_header.is_empty()
            && split.header.iter().any(|t| is_clef_token(t))
        {
            last_valid_header = resolved.next_last_valid_header.clone();
        }
        let mut kept_measures: Vec<String> = Vec::new();
        for m_toks in split.measures {
            let cur_bar_idx = global_bar_cursor;
            global_bar_cursor += 1;
            let mut probe_vec = resolved.probe_header.clone();
            probe_vec.extend(m_toks.iter().cloned());
            let probe_body = probe_vec.join(" ");
            let probe = if eff_bekern_full && !probe_body.starts_with("<schema:full>") {
                format!("<schema:full> {probe_body}")
            } else {
                probe_body
            };
            if validate_syntax(&probe) {
                kept_measures.push(m_toks.join(" "));
                surviving_bar_indices.push(cur_bar_idx);
            } else {
                dropped_measures += 1;
            }
        }
        let eff_sep = if carry_sep == Some("<page>") {
            "<page>"
        } else {
            sep.or(carry_sep).unwrap_or("<sys>")
        };
        if !kept_measures.is_empty() {
            if !resolved.next_last_valid_header.is_empty() {
                last_valid_header = resolved.next_last_valid_header;
            }
            let mut sys_parts = resolved.emit_header;
            sys_parts.extend(kept_measures);
            kept_systems.push((eff_sep.to_string(), sys_parts.join(" ").trim().to_string()));
            carry_sep = None;
        } else if !kept_systems.is_empty() && sep == Some("<page>") {
            carry_sep = Some("<page>");
        }
    }

    let mut body_recovered = String::new();
    for (i, (sep, text)) in kept_systems.iter().enumerate() {
        if i > 0 {
            body_recovered.push(' ');
            body_recovered.push_str(sep);
            body_recovered.push(' ');
        }
        body_recovered.push_str(text);
    }
    if body_recovered.is_empty() {
        return Err("no valid measures survived measure-by-measure fallback".to_string());
    }
    let recovered = if score_prefix.is_empty() {
        body_recovered
    } else {
        format!("{score_prefix} {body_recovered}")
    };

    Ok(MeasureFallbackResult {
        bekern: recovered,
        dropped_measures,
        surviving_bar_indices,
    })
}

/// Extract the longest valid bar-aligned prefix of `bekern` accepted by `validate_syntax`.
///
/// Uses binary search over closing barline boundaries (outside of open spans)
/// after sanitizing each candidate prefix cleanly.
pub fn extract_best_valid_prefix<F>(
    bekern: &str,
    bekern_full: bool,
    mut validate_syntax: F,
) -> Option<String>
where
    F: FnMut(&str) -> bool,
{
    let cleaned = sanitize_bekern_for_compile(bekern, bekern_full, true);
    if cleaned.is_empty() {
        return None;
    }
    if validate_syntax(&cleaned) {
        return Some(cleaned);
    }

    let toks: Vec<&str> = cleaned.split_whitespace().collect();
    let mut cut_points: Vec<usize> = Vec::new();
    let mut active_span: Option<(BracketKind, bool)> = None;
    let mut prev_tok: Option<&str> = None;

    for (idx, &t) in toks.iter().enumerate() {
        if let Some((kind, has_closer)) = active_span {
            if BracketKind::from_close(t) == Some(kind) {
                active_span = None;
                prev_tok = Some(t);
                continue;
            }
            if kind.is_span_interrupt_with_closer(t, has_closer) {
                active_span = None;
            } else {
                prev_tok = Some(t);
                continue;
            }
        }
        if let Some(kind) = BracketKind::from_open(t) {
            let has_closer = kind == BracketKind::Layer3
                && span_has_closer_before_structural_delimiter(&toks, idx + 1);
            active_span = Some((kind, has_closer));
            prev_tok = Some(t);
            continue;
        }
        if is_bar_close_token(t) && prev_tok != Some("<bar-mid>") {
            cut_points.push(idx + 1);
        }
        prev_tok = Some(t);
    }

    if cut_points.is_empty() {
        return None;
    }

    let mut lo = 0usize;
    let mut hi = cut_points.len();
    let mut best: Option<String> = None;

    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let end = cut_points[mid];
        let slice_str = toks[..end].join(" ");
        let cand = sanitize_bekern_for_compile(&slice_str, bekern_full, true);
        if !cand.is_empty() && validate_syntax(&cand) {
            best = Some(cand);
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    best
}

/// Default validator backed by `crate::decode::decode_bekern_unmerged` + `crate::parse_score`.
pub fn validate_bekern_compile_syntax(bekern: &str) -> bool {
    let Ok(decoded) = crate::decode::decode_bekern_unmerged(bekern) else {
        return false;
    };
    if crate::is_empty_score_input(&decoded) {
        return true;
    }
    crate::parse_score(&decoded).is_ok()
}

/// Convenience wrapper for [`extract_best_valid_prefix`] using [`validate_bekern_compile_syntax`].
pub fn extract_best_valid_prefix_default(bekern: &str, bekern_full: bool) -> Option<String> {
    extract_best_valid_prefix(bekern, bekern_full, validate_bekern_compile_syntax)
}

fn trim_to_last_complete_bar_tokens(tokens: &[&str]) -> Vec<String> {
    let mut last_bar_end: Option<usize> = None;
    let mut active_span: Option<(BracketKind, bool)> = None;
    let mut prev_tok: Option<&str> = None;

    for (idx, &t) in tokens.iter().enumerate() {
        if let Some((kind, has_closer)) = active_span {
            if BracketKind::from_close(t) == Some(kind) {
                active_span = None;
                prev_tok = Some(t);
                continue;
            }
            if kind.is_span_interrupt_with_closer(t, has_closer) {
                active_span = None;
            } else {
                prev_tok = Some(t);
                continue;
            }
        }
        if let Some(kind) = BracketKind::from_open(t) {
            let has_closer = kind == BracketKind::Layer3
                && span_has_closer_before_structural_delimiter(tokens, idx + 1);
            active_span = Some((kind, has_closer));
            prev_tok = Some(t);
            continue;
        }
        if is_bar_close_token(t) && prev_tok != Some("<bar-mid>") {
            last_bar_end = Some(idx + 1);
        }
        prev_tok = Some(t);
    }

    match last_bar_end {
        Some(end) => tokens[..end].iter().map(|&s| s.to_string()).collect(),
        None => Vec::new(),
    }
}

/// Build an ordered list of fallback candidate token strings to try if full
/// compilation fails.
///
/// Order of candidates (deduplicated, non-empty):
/// 1. Compile-sanitized stream (preserving `<sys_lyr>` text)
/// 2. Compile-sanitized + canonicalized v5 `<harm-open>` and `<tempo-open>` spans
/// 3. Compile-sanitized with unclosed spans stripped instead of auto-closed
/// 4. Lyrics-Free fallback (stripping `<sys_lyr>` lyric text words)
/// 5. Trimmed to last complete closing barline (drops truncated trailing measure)
/// 6. First system only (drops corrupted continuation systems)
/// 7. Legacy v1/v2 core downgrade (`bekern_full = false`, when input was `bekern_full`)
pub fn build_compile_fallback_candidates(raw_bekern: &str, bekern_full: bool) -> Vec<String> {
    let raw = raw_bekern.trim();
    if raw.is_empty() {
        return Vec::new();
    }

    let mut candidates: Vec<String> = Vec::new();
    let mut push_unique = |s: String| {
        let trimmed = s.trim().to_string();
        if !trimmed.is_empty() && !candidates.contains(&trimmed) {
            candidates.push(trimmed);
        }
    };

    // 1. Standard compile-ready sanitization
    let primary = sanitize_bekern_for_compile(raw, bekern_full, true);
    push_unique(primary.clone());

    // 2. Canonicalize v5 harmony/tempo spans via v5_canon
    if !primary.is_empty() {
        let refs: Vec<&str> = primary.split_whitespace().collect();
        let harm_clean = sanitize_bekern_v5_harm_tokens(&refs);
        let harm_refs: Vec<&str> = harm_clean.iter().map(String::as_str).collect();
        let tempo_clean = sanitize_bekern_v5_tempo_tokens(&harm_refs);
        let v5_str = tempo_clean.join(" ");
        push_unique(sanitize_bekern_for_compile(&v5_str, bekern_full, true));
    }

    // 3. Strip unclosed spans completely instead of auto-closing them
    let raw_refs: Vec<&str> = raw.split_whitespace().collect();
    let stripped_unclosed = strip_unclosed_text_spans(&raw_refs).join(" ");
    push_unique(sanitize_bekern_for_compile(
        &stripped_unclosed,
        bekern_full,
        true,
    ));

    // 4. Lyrics-Free fallback (strip <sys_lyr> lyric text words)
    push_unique(sanitize_bekern_for_compile(raw, bekern_full, false));

    // 5. Trim to last complete closing barline
    if !primary.is_empty() {
        let p_refs: Vec<&str> = primary.split_whitespace().collect();
        let bar_trimmed = trim_to_last_complete_bar_tokens(&p_refs);
        if !bar_trimmed.is_empty() {
            push_unique(bar_trimmed.join(" "));
        }
    }

    // 6. First system only
    if !primary.is_empty() {
        let p_refs: Vec<&str> = primary.split_whitespace().collect();
        let mut first_sys_end = p_refs.len();
        let mut seen_non_prefix = false;
        let mut in_meta = false;
        for (idx, &t) in p_refs.iter().enumerate() {
            if t.starts_with("<schema:") {
                continue;
            }
            if t == "<score_meta>" {
                in_meta = true;
                continue;
            }
            if in_meta {
                if t == "</score_meta>" {
                    in_meta = false;
                }
                continue;
            }
            if (t == "<sys>" || t == "<page>") && seen_non_prefix {
                first_sys_end = idx;
                break;
            }
            if t != "<sys>" && t != "<page>" {
                seen_non_prefix = true;
            }
        }
        if first_sys_end < p_refs.len() {
            push_unique(p_refs[..first_sys_end].join(" "));
        }
    }

    // 7. Legacy v1/v2 core downgrade when input was bekern_full
    if bekern_full {
        push_unique(sanitize_bekern_for_compile(raw, false, false));
    }

    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_empty_and_preserves_valid_v1_v2_scores() {
        assert_eq!(sanitize_bekern_for_mscz("", false, false), "");
        assert_eq!(sanitize_bekern_for_mscz("   ", false, false), "");

        let valid = "clef-G-2 key+1 time-4-4 bar-repeat-left dyn-f stacc quarter G 4 a1 dot fermata chord quarter B 4 rest quarter dot stacc bar-rest bar <sys> clef-G-2 time 7 / 8 tuplet-start 3 / 2 eighth C 4 eighth D 4 eighth E 4 tuplet-stop bar multi-rest 1 6 bar-light-heavy";
        assert_eq!(sanitize_bekern_for_mscz(valid, false, false), valid);
    }

    #[test]
    fn drops_stray_tokens_dangling_prefixes_dup_voices_unmatched_tuplets_and_page_precedence() {
        let dirty = "<pad> <bos> clef-G-2 key+0 time 3 bar voice-1 voice-1 quarter F quarter G 4 chord rest bar tuplet-start 3 bar tuplet-stop <staff> tup-open 3 2 <staff> quarter C 4 tup-close multi-rest bar <page> <pad> <sys> clef-F-4 whole C 3 <eos>";
        let cleaned = sanitize_bekern_for_mscz(dirty, false, false);
        assert!(!cleaned.contains("<pad>"));
        assert!(!cleaned.contains("<bos>"));
        assert!(!cleaned.contains("<eos>"));
        assert!(!cleaned.contains("voice-1 voice-1"));
        assert!(!cleaned.contains("tuplet-stop"));
        assert!(cleaned.contains("<staff> tup-open 3 2 quarter C 4 tup-close"));
        assert!(!cleaned.contains("tup-open 3 2 <staff>"));
        assert!(cleaned.contains("<page> clef-F-4"));

        let trailing = "<sys> <pad> <sys> clef-G-2 quarter C 4 chord quarter D";
        assert_eq!(
            sanitize_bekern_for_mscz(trailing, false, false),
            "clef-G-2 quarter C 4"
        );

        let tup_slash =
            "clef-G-2 tup-open 3 / 2 voice-2 chord quarter C 4 quarter D 4 tup-close bar";
        assert_eq!(
            sanitize_bekern_for_mscz(tup_slash, false, false),
            "clef-G-2 tup-open 3 / 2 voice-2 quarter C 4 quarter D 4 tup-close bar"
        );
    }

    #[test]
    fn sanitizes_bekern_full_streams_prev_state_spans_tuplets_multirest_and_lyrics_free() {
        let raw = "<bos> <prev_state> clef-G-2 key+0 </prev_state> <schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 </text_span> <dir> Allegretto <tempo> @120 <sys> voice-1 tup-open 12 : 11 eighth C 4 tup-close tup-open 12 4 quarter D 4 tup-close tup-open 3 2 eighth E 4 eighth F 4 tup-close tup-close tup-open 3 : 0 tup-open 3 bar <multirest> 1 6 <multirest> 12 tuplet-start-3-2 eighth G 4 tuplet-stop <sys_lyr> v=1 @0 hello world lyr-beg </text_span> chord <staff> grace rest <tempo> @88";
        let out = sanitize_bekern_for_mscz(raw, true, false);

        assert!(!out.contains("<prev_state>"));
        assert!(!out.contains("<bos>"));
        assert!(out.contains("<dir> Allegretto </text_span> <tempo> @120 </text_span> <sys>"));
        assert!(out.contains("tup-open-12:11"));
        assert!(!out.contains("124"));
        assert!(out.contains("tup-open 3 2 eighth E 4 eighth F 4 tup-close"));
        assert!(!out.contains("tup-close tup-close"));
        assert!(!out.contains("3 : 0"));
        assert!(out.contains("<multirest> multirest-16 <multirest> multirest-12"));
        assert!(out.contains("tuplet-start-3-2 eighth G 4 tuplet-stop"));
        assert!(out.contains("<sys_lyr> v=1 @0 lyr-beg </text_span>"));
        assert!(!out.contains("hello"));
        assert!(!out.contains("chord <staff>"));
        assert!(out.ends_with("<tempo> @88 </text_span>"));

        assert_eq!(
            sanitize_bekern_for_mscz("<schema:full> quarter C 4 rest", true, false),
            "<schema:full> quarter C 4"
        );
        assert_eq!(
            sanitize_bekern_for_mscz("<dir> Dolce <page> quarter C 4", true, false),
            "<dir> Dolce </text_span> <page> quarter C 4"
        );

        let post_ocr = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <sys> quarter C 4 quarter D 4 <sys_lyr> v=1 @0 Gdy-bym lyr-beg @1 ja lyr-end </text_span> bar";
        let stripped = sanitize_bekern_for_mscz(post_ocr, true, false);
        assert!(stripped.contains("<sys_lyr> v=1 @0 lyr-beg @1 lyr-end </text_span>"));
        assert!(!stripped.contains("Gdy-bym"));
        assert_eq!(sanitize_bekern_for_mscz(post_ocr, true, true), post_ocr);
    }

    #[test]
    fn tracks_compact_tuplet_openers_and_rejects_invalid_prefixes() {
        for (opener, closer) in [
            ("tup-3-2", "tup-close"),
            ("tup-3:2", "tup-close"),
            ("tup-3/2", "tup-close"),
            ("tup-open-3-2", "tup-close"),
            ("tup-open-3:2", "tup-close"),
            ("tup-open-3/2", "tup-close"),
            ("tuplet-start-3-2", "tuplet-stop"),
            ("tuplet-start-3:2", "tuplet-stop"),
            ("tuplet-start-3/2", "tuplet-stop"),
            ("tuplet-start", "tuplet-stop"),
        ] {
            let raw = format!("<schema:full> {opener} eighth C 4 {closer}");
            assert_eq!(sanitize_bekern_for_mscz(&raw, true, false), raw);
        }

        let nested = "<schema:full> tup-3-2 tup-open-5:4 eighth C 4 tup-close tup-close tup-close";
        assert_eq!(
            sanitize_bekern_for_mscz(nested, true, false),
            "<schema:full> tup-3-2 tup-open-5:4 eighth C 4 tup-close tup-close"
        );

        for bogus in [
            "tup-0-2",
            "tup-3:0",
            "tup-open-0:2",
            "tup-open-bad",
            "tup-3:2:1",
            "tuplet-start-0-2",
            "tuplet-start-bad",
        ] {
            let raw = format!("<schema:full> {bogus} eighth C 4 tup-close");
            assert_eq!(
                sanitize_bekern_for_mscz(&raw, true, false),
                format!("<schema:full> {bogus} eighth C 4")
            );
        }

        assert_eq!(
            sanitize_bekern_for_mscz("<schema:full> tup-close eighth C 4", true, false),
            "<schema:full> eighth C 4"
        );
    }

    #[test]
    fn phase7_v4_ext_and_v5_spans_sanitization() {
        let full_dirty = "<schema:full> <group> square <part> <staff-ossia> clef-cue clef-G-2 key-cancel key-atonal time-open 2 time-slash 4 time-plus 3 time-slash 8 time-close key-custom-open B a-1 F a1-up key-custom-close <tempo-eq> quarter eq-equals quarter dot </tempo-eq> <numeral> I V6 <sys> tup-open 3 : 2 tup-open 5 : 4 maxima C 9 <bar-mid> bar-dashed quarter D 9 tup-close tup-close grace-after bar-mensurstrich grace-after-slash";
        let full_clean = sanitize_bekern_for_mscz(full_dirty, true, false);
        assert!(full_clean.contains("<numeral> I V6 </text_span>"));
        assert!(full_clean.contains("time-open 2 time-slash 4 time-plus 3 time-slash 8 time-close"));
        assert!(full_clean.contains("key-custom-open B a-1 F a1-up key-custom-close"));
        assert!(full_clean.contains("<tempo-eq> quarter eq-equals quarter dot </tempo-eq>"));
        assert!(full_clean.contains(
            "tup-open-3:2 tup-open-5:4 maxima C 9 <bar-mid> bar-dashed quarter D 9 tup-close tup-close"
        ));
        assert!(full_clean.contains("bar-mensurstrich"));
        assert!(!full_clean.contains("grace-after bar-mensurstrich"));
        assert!(!full_clean.ends_with("grace-after-slash"));

        let auto_closed = sanitize_bekern_for_mscz(
            "clef-G-2 <harm-open> harm-root-C <sys> clef-G-2 <tempo-open> tempo-allegro bar",
            true,
            false,
        );
        assert_eq!(
            auto_closed,
            "clef-G-2 <harm-open> harm-root-C <harm-close> <sys> clef-G-2 <tempo-open> tempo-allegro <tempo-close> bar"
        );
    }

    #[test]
    fn v5_harm_and_tempo_sanitizers_canonicalize_and_drop_orphans() {
        let harm_in: Vec<&str> =
            "clef-G-2 harm-root-D <harm-close> <harm-open> harm-root-C <sys> <harm-open> <harm-close> quarter C 4 harm-natural bar"
                .split_whitespace()
                .collect();
        let harm_out = sanitize_bekern_v5_harm_tokens(&harm_in);
        assert_eq!(
            harm_out.join(" "),
            "clef-G-2 <harm-open> harm-root-C harm-qual-maj <harm-close> <sys> quarter C 4 harm-natural bar"
        );

        let tempo_in: Vec<&str> =
            "clef-G-2 bpm-5 <tempo-close> <tempo-open> tempo-allegro tempo-unit-quarter bpm-1 bpm-2 bpm-0 bar <tempo-open> <tempo-close> tempo-span-open"
                .split_whitespace()
                .collect();
        let tempo_out = sanitize_bekern_v5_tempo_tokens(&tempo_in);
        assert_eq!(
            tempo_out.join(" "),
            "clef-G-2 <tempo-open> tempo-allegro tempo-unit-quarter bpm-1 bpm-2 bpm-0 <tempo-close> bar tempo-span-open"
        );
    }

    #[test]
    fn strip_unclosed_and_close_unclosed_spans() {
        let toks: Vec<&str> =
            "</text_span> clef-G-2 <dir> Allegro <sys> <harm> C7 </text_span> <tempo-open> tempo-allegro"
                .split_whitespace()
                .collect();
        assert_eq!(
            strip_unclosed_text_spans(&toks).join(" "),
            "clef-G-2 <sys> <harm> C7 </text_span>"
        );
        assert_eq!(
            close_unclosed_spans(&toks).join(" "),
            "clef-G-2 <dir> Allegro </text_span> <sys> <harm> C7 </text_span> <tempo-open> tempo-allegro <tempo-close>"
        );
    }

    #[test]
    fn sanitize_bekern_for_compile_cleans_malformed_transpose_group_empty_sys_and_orphans() {
        let dirty = "<schema:full> <group> <part> <staff-def> <transpose> -2 clef-G-2 key+0 time-4-4 time-close <sys> <sys> <group> brace <part> <staff-def> <transpose> -2 -3 clef-G-2 quarter C 4 bar <page> <sys>";
        let cleaned = sanitize_bekern_for_compile(dirty, true, true);
        assert!(!cleaned.contains("<transpose> -2 clef-G-2"));
        assert!(!cleaned.contains("time-close"));
        assert!(!cleaned.contains("<group> <part>"));
        assert!(cleaned.contains(
            "<group> brace <part> <staff-def> <transpose> -2 -3 clef-G-2 quarter C 4 bar"
        ));
        assert!(!cleaned.contains("<sys> <sys>"));
        assert!(!cleaned.ends_with("<sys>"));
        assert!(!cleaned.ends_with("<page>"));
    }

    #[test]
    fn count_systems_and_bars_and_detect_header_staves() {
        assert_eq!(count_systems_and_bars(""), (0, 0));
        assert_eq!(
            count_systems_and_bars("<schema:full> <score_meta> Title </score_meta> <bos>"),
            (0, 0)
        );
        assert_eq!(detect_header_staves(""), 0);

        let score = "<schema:full> <score_meta> S </score_meta> <group> brace <part> <staff-def> clef-G-2 key+0 time-4-4 <part> <staff-def> clef-F-4 key+0 time-4-4 quarter C 4 <bar-mid> bar-dashed quarter D 4 bar <staff> half C 3 half G 2 bar <sys> quarter E 4 bar-light-heavy";
        assert_eq!(count_systems_and_bars(score), (2, 3));
        assert_eq!(detect_header_staves(score), 2);

        let two_clef_v1 =
            "clef-G-2 key+0 time-4-4 clef-F-4 key+0 time-4-4 quarter C 4 <staff> quarter C 3 bar";
        assert_eq!(detect_header_staves(two_clef_v1), 2);

        let implicit_staff = "quarter C 4 <staff> quarter C 3 <staff> quarter C 2 bar";
        assert_eq!(detect_header_staves(implicit_staff), 3);

        assert_eq!(
            count_decoded_systems_skipping_leading(&[
                "<schema:full>",
                "<score_meta>",
                "Title",
                "</score_meta>",
                "<sys>",
                "clef-G-2",
                "bar",
                "<page>",
                "bar",
            ]),
            2
        );
    }

    #[test]
    fn extract_page_tail_state_and_cross_page_carryover() {
        assert!(extract_page_tail_state("").is_empty());
        assert!(extract_page_tail_state("<prev_state> clef-G-2 </prev_state> <pad>").is_empty());
        assert_eq!(
            extract_page_tail_state("<schema:full> <score_meta> Title </score_meta> <bos>"),
            vec!["<score_meta>", "Title", "</score_meta>"]
        );

        let page = "clef-G-2 key+1 time-4-4 bar-repeat-left hairpin-cresc-start slur-start quarter C 4 a1 tie-start quarter D 4 tie-start quarter C 4 tie-stop hairpin-dim-start hairpin-stop slur-stop <dir> espressivo </text_span>";
        assert_eq!(
            extract_page_tail_state(page),
            vec![
                "clef-G-2",
                "key+1",
                "time-4-4",
                "tie-start",
                "D",
                "4",
                "bar-repeat-left",
                "<partial_bar>"
            ]
        );

        let grand_two_staves = "clef-G-2 key+0 time-3-4 whole C 4 bar <sys> clef-F-4 key+0 time-3-4 whole G 2 bar <sys> clef-G-2 whole D 4 bar <sys> clef-F-4 whole A 2 bar";
        assert_eq!(
            extract_page_tail_state(grand_two_staves),
            vec!["clef-G-2", "key+0", "time-3-4", "<staff>", "clef-F-4", "key+0", "time-3-4"]
        );

        let full_local = "<schema:full> <score_meta> Symphony </score_meta> <group> brace <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key-1 time-3-4 time-2-4 <transpose> diat-0 chrom-0 <staff-def> lines-5 clef-F-4 key-1 time-3-4 quarter C 4 <staff> quarter C 3 bar";
        assert_eq!(
            extract_page_tail_state(full_local),
            vec![
                "<score_meta>",
                "Symphony",
                "</score_meta>",
                "clef-G-2",
                "key-1",
                "time-2-4",
                "time-3-4",
                "<staff>",
                "clef-F-4",
                "key-1",
                "time-3-4"
            ]
        );

        let p1_tail = [
            "<score_meta>",
            "Work",
            "</score_meta>",
            "clef-G-2",
            "key-1",
            "time-3-4",
            "time-2-4",
            "<staff>",
            "clef-F-4",
            "key-1",
            "time-4-4",
        ];
        let p2_full = "<schema:full> <sys> <group> brace <part> <part_name> P1 </text_span> <staff-def> lines-5 clef-G-2 <staff-def> clef-F-4 quarter C 4 <staff> whole C 3 bar <sys> clef-F-4 whole C 3 bar <sys> clef-G-2 whole D 4 bar";
        let carried = apply_cross_page_header_carryover(p2_full, &p1_tail);
        assert!(carried.contains("<schema:full> <score_meta> Work </score_meta> <sys>"));
        assert!(carried.contains("clef-G-2 key-1 time-3-4 time-2-4"));
        assert!(carried.contains("clef-F-4 key-1 time-4-4"));
        assert!(carried.contains("<sys> clef-G-2 key-1 time-2-4 time-3-4 whole D 4 bar"));
    }

    #[test]
    fn split_system_and_measure_by_measure_fallback_and_prefix() {
        let grand_staff_sys = "<group> brace <part> name-Piano <staff-def> lines-5 clef-G-2 key+0 time-4-4 <part> <staff-def> lines-5 clef-F-4 key+0 time-4-4 <group-stop> quarter C 4 <staff> quarter C 3 bar";
        let parsed = split_system_into_header_and_measures(grand_staff_sys, true);
        assert_eq!(
            parsed.header,
            vec![
                "<group>",
                "brace",
                "<part>",
                "name-Piano",
                "<staff-def>",
                "lines-5",
                "clef-G-2",
                "key+0",
                "time-4-4",
                "<part>",
                "<staff-def>",
                "lines-5",
                "clef-F-4",
                "key+0",
                "time-4-4",
                "<group-stop>"
            ]
        );
        assert_eq!(
            parsed.measures,
            vec![vec![
                "quarter", "C", "4", "<staff>", "quarter", "C", "3", "bar"
            ]]
        );

        let multi_staff_score = "<schema:full> <score_meta> Sugarland </score_meta> <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key-2 time-4-4 <part> <part_name> Bass </text_span> <staff-def> clef-F-4 key-2 time-4-4 quarter C 4 <staff> quarter C 3 bar BAD1 <staff> BAD1 bar <sys> quarter D 4 <staff> quarter D 3 bar <page> quarter E 4 <staff> quarter E 3 bar";
        let fb = recover_bekern_measure_by_measure(multi_staff_score, true, |probe| {
            probe.matches("<staff-def>").count() == 2 && !probe.contains("BAD1")
        })
        .expect("fallback succeeds");
        assert_eq!(fb.dropped_measures, 1);
        assert_eq!(fb.surviving_bar_indices, vec![0, 2, 3]);
        assert!(fb.bekern.contains("quarter C 4 <staff> quarter C 3 bar"));
        assert!(fb
            .bekern
            .contains("<sys> quarter D 4 <staff> quarter D 3 bar"));
        assert!(fb
            .bekern
            .contains("<page> quarter E 4 <staff> quarter E 3 bar"));

        // When System 1's measures are all dropped, System 2 retains System 1's <staff-def> header
        let sys1_dropped = "<schema:full> <part> <part_name> Trumpet </text_span> <staff-def> clef-G-2 key-2 time-3-4 BAD_SYS1 bar <sys> quarter D 4 quarter E 4 quarter F 4 bar <sys> time-4-4 quarter G 4 bar";
        let fb_sys1 = recover_bekern_measure_by_measure(sys1_dropped, true, |probe| {
            probe.contains("<staff-def>")
                && probe.contains("clef-G-2")
                && probe.contains("key-2")
                && !probe.contains("BAD_SYS1")
        })
        .expect("sys1 dropped fallback");
        assert_eq!(fb_sys1.dropped_measures, 1);
        assert!(fb_sys1.bekern.contains("<part> <part_name> Trumpet </text_span> <staff-def> clef-G-2 key-2 time-3-4 quarter D 4 quarter E 4 quarter F 4 bar"));
        assert!(fb_sys1.bekern.contains("<sys> time-4-4 quarter G 4 bar"));

        // <page> carried forward when intermediate system's measures are all dropped
        let page_carry = "<schema:full> <staff-def> clef-G-2 key+0 time-4-4 quarter C 4 bar <page> BAD_M bar <sys> quarter D 4 bar";
        let fb_page =
            recover_bekern_measure_by_measure(page_carry, true, |probe| !probe.contains("BAD_M"))
                .expect("page carry fallback");
        assert_eq!(fb_page.dropped_measures, 1);
        assert!(fb_page.bekern.contains("<page> quarter D 4 bar"));

        // All measures failing returns Err
        assert!(
            recover_bekern_measure_by_measure("clef-G-2 quarter F 4 bar", false, |_| false)
                .is_err()
        );

        // <bar-mid> bar-dashed does not split measure
        let mid_split = split_system_into_header_and_measures(
            "clef-G-2 key+0 time-4-4 maxima C 9 <bar-mid> bar-dashed quarter D 9 bar-mensurstrich",
            true,
        );
        assert_eq!(mid_split.measures.len(), 1);

        // extract_best_valid_prefix binary search over barlines
        let prefix_in =
            "clef-G-2 key+0 time-4-4 quarter C 4 bar quarter D 4 bar quarter F 4 bar quarter E 4 bar";
        let best_prefix = extract_best_valid_prefix(prefix_in, false, |cand| !cand.contains("F 4"))
            .expect("prefix found");
        assert_eq!(
            best_prefix,
            "clef-G-2 key+0 time-4-4 quarter C 4 bar quarter D 4 bar"
        );

        let full_prefix_in =
            "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar BAD1 bar quarter E 4 bar";
        let full_prefix =
            extract_best_valid_prefix(full_prefix_in, true, |cand| !cand.contains("BAD1"))
                .expect("full prefix found");
        assert_eq!(
            full_prefix,
            "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar"
        );

        // Real mscz-rs decoder prefix check
        let real_prefix = extract_best_valid_prefix_default(
            "clef-G-2 key+0 time-4-4 whole C 4 bar whole D 4 bar whole E",
            false,
        )
        .expect("real decoder prefix");
        assert_eq!(
            real_prefix,
            "clef-G-2 key+0 time-4-4 whole C 4 bar whole D 4 bar"
        );

        let cands = build_compile_fallback_candidates(
            "<schema:full> clef-G-2 key+0 time-4-4 <harm-open> harm-root-C <harm-close> whole C 4 bar <sys_lyr> v=1 @0 hello lyr-single </text_span> <sys> whole D 4 bar <dir> unclosed",
            true,
        );
        assert!(cands.len() >= 4);
        assert!(cands[0].contains("<dir> unclosed </text_span>"));
        assert!(cands.iter().any(|c| c.contains("harm-qual-maj")));
        assert!(cands.iter().any(|c| !c.contains("unclosed")));
        assert!(cands.iter().any(|c| !c.contains("hello")));

        let stripped = strip_sys_lyr_text_tokens(
            &[
                "<sys_lyr>",
                "v=1",
                "@0",
                "hello",
                "lyr-single",
                "</text_span>",
            ]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>(),
        );
        assert_eq!(
            stripped,
            vec!["<sys_lyr>", "v=1", "@0", "lyr-single", "</text_span>"]
        );
    }

    #[test]
    fn apply_cross_page_header_carryover_consumes_transpose_args_in_block_lead() {
        let prev_tail = [
            "<schema:full>",
            "<group>",
            "brace",
            "<part>",
            "<staff-def>",
            "lines-5",
            "<transpose>",
            "-2",
            "-2",
            "-1",
            "clef-G-2",
            "key-2",
            "time-3-4",
        ];
        let next_page = "<schema:full> <sys> <group> brace <part> <staff-def> lines-5 <transpose> -2 -2 -1 quarter C 4 bar";
        let out = apply_cross_page_header_carryover(next_page, &prev_tail);
        assert_eq!(
            out,
            "<schema:full> <sys> <group> brace <part> <staff-def> lines-5 <transpose> -2 -2 -1 clef-G-2 key-2 time-3-4 quarter C 4 bar"
        );
    }

    #[test]
    fn layer3_span_preserves_prose_bar_when_closed_and_recovers_when_unclosed() {
        // Hydrated German "Er-bar-men" splits across `@31 Er @32 bar @33 men`:
        // closed `<sys_lyr> ... </text_span>` must NOT prematurely close before "bar".
        let hydrated = "<schema:full> <part> <part_name> Ch </text_span> <staff-def> clef-G-2 key+3 time-common voice-1 quarter E 4 quarter F 4 a1 half G 4 a1 bar <sys_lyr> v=1 @0 lyr-beg @1 lyr-end Er @2 bar @3 men @4 lass </text_span> <sys> <part> <part_name> Ch </text_span> <staff-def> clef-G-2 key+3 time-common voice-1 whole A 4 bar-light-heavy";
        let san = sanitize_bekern_full_tokens(hydrated, true);
        assert!(
            san.contains(
                "<sys_lyr> v=1 @0 lyr-beg @1 lyr-end Er @2 bar @3 men @4 lass </text_span> <sys>"
            ),
            "prematurely closed lyric span on 'bar': {san}"
        );
        let compiled = sanitize_bekern_for_compile(hydrated, true, true);
        assert!(
            compiled.contains(
                "<sys_lyr> v=1 @0 lyr-beg @1 lyr-end Er @2 bar @3 men @4 lass </text_span> <sys>"
            ),
            "sanitize_bekern_for_compile prematurely closed lyric span on 'bar': {compiled}"
        );
        assert_eq!(count_systems_and_bars(&compiled), (2, 2));
        let score =
            crate::decode::decode_bekern_unmerged(&compiled).expect("strict decode succeeds");
        crate::parse_score(&score).expect("strict parse_score succeeds");

        // Also preserve "bar" inside <dir> ... </text_span>.
        let dir_bar =
            "<schema:full> clef-G-2 key+0 time-4-4 whole C 4 <dir> @0 next bar </text_span> bar";
        assert_eq!(sanitize_bekern_full_tokens(dir_bar, true), dir_bar);

        // Genuinely unclosed span without `</text_span>` before EOF or structural delimiter
        // MUST still inject `</text_span>` before the music barline / `<sys>`.
        let unclosed_before_bar =
            "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 <dir> dolce bar quarter D 4 bar";
        assert_eq!(
            sanitize_bekern_full_tokens(unclosed_before_bar, true),
            "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 <dir> dolce </text_span> bar quarter D 4 bar"
        );

        // Unclosed span followed by `bar` and a later closed span must still close the first span before `bar`.
        let unclosed_then_closed = "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 <dir> dolce bar quarter D 4 <dir> espressivo </text_span> bar";
        assert_eq!(
            sanitize_bekern_full_tokens(unclosed_then_closed, true),
            "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 <dir> dolce </text_span> bar quarter D 4 <dir> espressivo </text_span> bar"
        );

        // Unclosed span hitting <sys> directly still closes cleanly before <sys>.
        let unclosed_before_sys = "<schema:full> clef-G-2 key+0 time-4-4 whole C 4 bar <sys_lyr> v=1 @0 Er @1 men <sys> clef-G-2 whole D 4 bar";
        assert_eq!(
            sanitize_bekern_full_tokens(unclosed_before_sys, true),
            "<schema:full> clef-G-2 key+0 time-4-4 whole C 4 bar <sys_lyr> v=1 @0 Er @1 men </text_span> <sys> clef-G-2 whole D 4 bar"
        );
    }
}
