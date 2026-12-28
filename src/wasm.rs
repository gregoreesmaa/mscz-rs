//! WebAssembly FFI entrypoints for client-side `bekern+` -> MusicXML / `.mscz` compilation.
//!
//! Designed to compile cleanly to `wasm32-unknown-unknown` as a `cdylib` with
//! zero external JS/WASM toolchains (no `wasm-bindgen` required):
//!
//! ```bash
//! cargo rustc --release --target wasm32-unknown-unknown \
//!     --no-default-features --features wasm --crate-type cdylib
//! ```
//!
//! Callers allocate UTF-8 input buffers via [`wasm_alloc`], invoke
//! [`bekern_to_mscz`] or [`bekern_to_musicxml`], and read the resulting bytes
//! from [`wasm_result_ptr`] / [`wasm_result_len`] (or error text from
//! [`wasm_error_ptr`] / [`wasm_error_len`] when the returned length is `0`).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::slice;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Mutex, OnceLock};

use serde::{Deserialize, Serialize};

use crate::{
    decode,
    decode_guards::{
        compute_dynamic_max_bar_toks, compute_dynamic_max_bar_toks_with_override,
        detect_repetition_loop, detect_repetition_loop_with_meta, effective_max_bar_toks,
        evaluate_rewind_gate, should_suppress_early_eos, BarAnchorMonitor, BarErrors,
        BarRewindConfig, EarlyEosParams, MonitorArena, RepetitionLoopOptions, RewindCandidate,
        RewindGateInput, VocabMeta,
    },
    fsa::{
        BekernFsa, DecodeSelectOptions, FsaArena, FsaOptions, FsaStateSummary,
        SelectTokenStatsOptions, VocabIndex,
    },
    geometry,
    instrument::{apply_part_names, resolve_score_instruments},
    is_empty_score_input, ocr_metadata, ocr_regions, pack_mscz, pack_mscz_for_title, parse_score,
    sanitize, to_empty_mscx_with_meta, to_empty_musicxml_with_meta, to_mscx, to_musicxml,
    token_class::{
        self, is_bar_token, is_clef_token, is_group_symbol_or_none, is_header_start, is_key_token,
        is_time_token, is_transpose_arg,
    },
};

thread_local! {
    static LAST_RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn ffi_catch<T>(default: T, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "panic across FFI boundary".to_string()
            };
            LAST_RESULT.with(|r| r.borrow_mut().clear());
            LAST_ERROR.with(|e| *e.borrow_mut() = format!("FFI panic: {msg}").into_bytes());
            default
        }
    }
}

fn is_stitch_header_start(tok: &str) -> bool {
    is_header_start(tok) || matches!(tok, "key-custom-open" | "<tuning-custom>")
}

fn consume_delimited_span<'a>(sys: &[&'a str], start: usize, closer: &str) -> Vec<&'a str> {
    let mut span = vec![sys[start]];
    let mut i = start + 1;
    while i < sys.len() {
        let p = sys[i];
        if p == closer {
            span.push(p);
            break;
        }
        if is_bar_token(p) || p == "<staff>" || is_text_span_start(p) {
            break;
        }
        span.push(p);
        i += 1;
    }
    span
}

fn last_non_l3_token<'a>(toks: &[&'a str]) -> (Option<&'a str>, Option<&'a str>) {
    let mut prev: Option<&'a str> = None;
    let mut last: Option<&'a str> = None;
    let mut i = 0usize;
    while i < toks.len() {
        let t = toks[i];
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
        if is_text_span_start(t) && t != "<part_name>" {
            i += 1;
            while i < toks.len() {
                let p = toks[i];
                if p == "</text_span>" {
                    i += 1;
                    break;
                }
                if is_text_span_stop(p) {
                    break;
                }
                i += 1;
            }
            while i < toks.len()
                && toks[i]
                    .strip_prefix('@')
                    .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
            {
                i += 1;
            }
            continue;
        }
        prev = last;
        last = Some(t);
        i += 1;
    }
    (prev, last)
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

/// Stitch a UniOMR full-page `bekern+` token stream (which may contain `<sys>`
/// / `<page>` separators and `<bos>`/`<eos>`/`<pad>` special tokens) into a single
/// clean `bekern+` stream suitable for [`decode::decode_bekern_unmerged`].
///
/// - Drops `<bos>`, `<eos>`, `<pad>`.
/// - Splits on `<sys>` and `<page>` into per-system chunks, preserving `<page>` boundaries.
/// - Deduplicates unchanged leading courtesy headers (`clef-*`, per-staff `key*`,
///   `time-*`, `<transpose>`) and structural headers (`<group>`, `<part>`,
///   `<part_name> ... </text_span>`, `<staff-def>`) on subsequent systems while
///   preserving genuine mid-page changes.
/// - Inserts a `bar` separator between adjacent systems if the preceding system
///   did not end with a barline token.
pub fn stitch_uni_bekern(raw: &str) -> String {
    let mut all_toks: Vec<&str> = Vec::new();
    for tok in raw.split_whitespace() {
        match tok {
            "<bos>" | "<pad>" => continue,
            "<eos>" => break,
            _ => all_toks.push(tok),
        }
    }
    if all_toks.is_empty() {
        return String::new();
    }

    // Hoist leading `<schema:*>` and `<score_meta> ... </score_meta>` before
    // splitting on `<sys>` so `<schema:full> <score_meta>...</score_meta> <sys> ...`
    // never creates a 0-bar `systems[0]` or injects a phantom `"bar"`.
    let mut leading_prefix: Vec<&str> = Vec::new();
    let mut start_idx = 0usize;
    while start_idx < all_toks.len() {
        let tok = all_toks[start_idx];
        if matches!(tok, "<schema:full>" | "<schema:v1>" | "<schema:v2a>") {
            leading_prefix.push(tok);
            start_idx += 1;
        } else if tok == "<score_meta>" {
            leading_prefix.push(tok);
            start_idx += 1;
            while start_idx < all_toks.len() {
                let p = all_toks[start_idx];
                leading_prefix.push(p);
                start_idx += 1;
                if p == "</score_meta>" {
                    break;
                }
            }
        } else {
            break;
        }
    }

    let mut systems: Vec<(bool, Vec<&str>)> = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut cur_is_page = false;
    for &tok in &all_toks[start_idx..] {
        if tok == "<sys>" || tok == "<page>" {
            if !cur.is_empty() {
                systems.push((cur_is_page, std::mem::take(&mut cur)));
                cur_is_page = tok == "<page>";
            } else if !systems.is_empty() && tok == "<page>" {
                cur_is_page = true;
            }
        } else {
            cur.push(tok);
        }
    }
    if !cur.is_empty() {
        systems.push((cur_is_page, cur));
    }

    if systems.is_empty() {
        return leading_prefix.join(" ");
    }
    if systems.len() == 1 {
        let mut out = leading_prefix;
        out.extend_from_slice(&systems[0].1);
        return out.join(" ");
    }

    let mut out: Vec<&str> = leading_prefix;
    let mut active_clefs: Vec<&str> = Vec::new();
    let mut active_keys: Vec<Option<Vec<&str>>> = Vec::new();
    let mut active_transposes: Vec<Option<(&str, &str)>> = Vec::new();
    let mut active_time: Vec<&str> = Vec::new();

    for (sys_idx, (is_page, sys)) in systems.iter().enumerate() {
        let mut idx = 0usize;
        if sys_idx == 0 {
            while idx < sys.len() && is_stitch_header_start(sys[idx]) {
                let tok = sys[idx];
                if matches!(tok, "<schema:full>" | "<schema:v1>" | "<schema:v2a>") {
                    out.push(tok);
                    idx += 1;
                } else if tok == "<score_meta>" {
                    // Already hoisted if at start; skip duplicate.
                    idx += 1;
                    while idx < sys.len() {
                        let p = sys[idx];
                        idx += 1;
                        if p == "</score_meta>" {
                            break;
                        }
                    }
                } else if tok == "<group>" {
                    out.push(tok);
                    idx += 1;
                    if let Some(&sym) = sys.get(idx).filter(|&&s| is_group_symbol_or_none(s)) {
                        out.push(sym);
                        idx += 1;
                    }
                } else if tok == "<group-stop>" || tok == "<part>" || tok == "<staff-ossia>" {
                    out.push(tok);
                    idx += 1;
                } else if tok == "<part_name>" {
                    out.push(tok);
                    idx += 1;
                    while idx < sys.len() {
                        let ptk = sys[idx];
                        if ptk == "</text_span>" {
                            out.push(ptk);
                            idx += 1;
                            break;
                        }
                        if is_stitch_header_start(ptk) {
                            break;
                        }
                        out.push(ptk);
                        idx += 1;
                    }
                } else if tok == "<staff-def>" {
                    out.push(tok);
                    idx += 1;
                    if let Some(&ln) = sys.get(idx).filter(|s| {
                        s.starts_with("lines-") && s["lines-".len()..].parse::<u32>().is_ok()
                    }) {
                        out.push(ln);
                        idx += 1;
                    }
                    if sys.get(idx).copied() == Some("<tuning-custom>") {
                        let span = consume_delimited_span(sys, idx, "</tuning-custom>");
                        idx += span.len();
                        out.extend_from_slice(&span);
                    }
                } else if tok == "<tuning-custom>" {
                    let span = consume_delimited_span(sys, idx, "</tuning-custom>");
                    idx += span.len();
                    out.extend_from_slice(&span);
                } else if tok == "<transpose>" {
                    out.push(tok);
                    if let (Some(&dia), Some(&chr)) = (
                        sys.get(idx + 1).filter(|&&s| is_transpose_arg(s)),
                        sys.get(idx + 2).filter(|&&s| is_transpose_arg(s)),
                    ) {
                        out.push(dia);
                        out.push(chr);
                        if let Some(slot) = active_transposes.last_mut() {
                            *slot = Some((dia, chr));
                        } else {
                            active_transposes.push(Some((dia, chr)));
                        }
                        idx += 3;
                    } else {
                        idx += 1;
                    }
                } else if is_clef_token(tok) {
                    if !matches!(tok, "clef-cue" | "clef-after-barline" | "clef-hidden") {
                        active_clefs.push(tok);
                        active_keys.push(None);
                        active_transposes.push(None);
                    }
                    out.push(tok);
                    idx += 1;
                } else if tok == "key-custom-open" {
                    let span = consume_delimited_span(sys, idx, "key-custom-close");
                    idx += span.len();
                    out.extend_from_slice(&span);
                    if let Some(slot) = active_keys.last_mut() {
                        *slot = Some(span);
                    } else {
                        active_keys.push(Some(span));
                    }
                } else if is_key_token(tok) {
                    if let Some(slot) = active_keys.last_mut() {
                        *slot = Some(vec![tok]);
                    } else {
                        active_keys.push(Some(vec![tok]));
                    }
                    out.push(tok);
                    idx += 1;
                } else if tok == "time-open" {
                    let span = consume_delimited_span(sys, idx, "time-close");
                    idx += span.len();
                    out.extend_from_slice(&span);
                    active_time = span;
                } else if is_time_token(tok) {
                    let mut pair = vec![tok];
                    out.push(tok);
                    idx += 1;
                    if let Some(&t2) = sys.get(idx).filter(|&&s| is_time_token(s) && s != tok) {
                        pair.push(t2);
                        out.push(t2);
                        idx += 1;
                    }
                    active_time = pair;
                } else {
                    break;
                }
            }
        } else {
            let (prev_tok, last_tok) = last_non_l3_token(&out);
            if last_tok.is_some_and(|t| !is_bar_token(t) || prev_tok == Some("<bar-mid>")) {
                out.push("bar");
            }
            out.push(if *is_page { "<page>" } else { "<sys>" });
            // Strip unchanged courtesy headers at the start of system 2+,
            // supporting multi-staff clef/key/transpose sequences, cutaway
            // reduced/expanded systems, and `bekern-full` structural headers
            // while still emitting genuine mid-page changes.
            struct SysStaffHdr<'a> {
                prefix: Vec<&'a str>,
                clef: Option<&'a str>,
                key: Option<Vec<&'a str>>,
                transpose: Option<(&'a str, &'a str)>,
            }
            let mut sys_staves: Vec<SysStaffHdr<'_>> = Vec::new();
            let mut pending_prefix: Vec<&str> = Vec::new();
            let mut sys_time: Vec<&str> = Vec::new();
            while idx < sys.len() && is_stitch_header_start(sys[idx]) {
                let tok = sys[idx];
                if matches!(tok, "<schema:full>" | "<schema:v1>" | "<schema:v2a>") {
                    idx += 1;
                } else if tok == "<score_meta>" {
                    idx += 1;
                    while idx < sys.len() {
                        let p = sys[idx];
                        idx += 1;
                        if p == "</score_meta>" {
                            break;
                        }
                    }
                } else if tok == "<group>" {
                    pending_prefix.push(tok);
                    idx += 1;
                    if let Some(&s) = sys.get(idx).filter(|&&s| is_group_symbol_or_none(s)) {
                        pending_prefix.push(s);
                        idx += 1;
                    }
                } else if tok == "<group-stop>" || tok == "<part>" || tok == "<staff-ossia>" {
                    pending_prefix.push(tok);
                    idx += 1;
                } else if tok == "<part_name>" {
                    pending_prefix.push(tok);
                    idx += 1;
                    while idx < sys.len() {
                        let ptk = sys[idx];
                        if ptk == "</text_span>" {
                            pending_prefix.push(ptk);
                            idx += 1;
                            break;
                        }
                        if is_stitch_header_start(ptk) {
                            break;
                        }
                        pending_prefix.push(ptk);
                        idx += 1;
                    }
                } else if tok == "<staff-def>" {
                    pending_prefix.push(tok);
                    idx += 1;
                    if let Some(&ln) = sys.get(idx).filter(|s| {
                        s.starts_with("lines-") && s["lines-".len()..].parse::<u32>().is_ok()
                    }) {
                        pending_prefix.push(ln);
                        idx += 1;
                    }
                    if sys.get(idx).copied() == Some("<tuning-custom>") {
                        let span = consume_delimited_span(sys, idx, "</tuning-custom>");
                        idx += span.len();
                        pending_prefix.extend_from_slice(&span);
                    }
                } else if tok == "<tuning-custom>" {
                    let span = consume_delimited_span(sys, idx, "</tuning-custom>");
                    idx += span.len();
                    pending_prefix.extend_from_slice(&span);
                } else if tok == "<transpose>" {
                    if let (Some(&dia), Some(&chr)) = (
                        sys.get(idx + 1).filter(|&&s| is_transpose_arg(s)),
                        sys.get(idx + 2).filter(|&&s| is_transpose_arg(s)),
                    ) {
                        if let Some(last) = sys_staves.last_mut() {
                            last.transpose = Some((dia, chr));
                        } else {
                            sys_staves.push(SysStaffHdr {
                                prefix: std::mem::take(&mut pending_prefix),
                                clef: None,
                                key: None,
                                transpose: Some((dia, chr)),
                            });
                        }
                        idx += 3;
                    } else {
                        idx += 1;
                    }
                } else if is_clef_token(tok) {
                    if matches!(tok, "clef-cue" | "clef-after-barline" | "clef-hidden") {
                        pending_prefix.push(tok);
                    } else {
                        sys_staves.push(SysStaffHdr {
                            prefix: std::mem::take(&mut pending_prefix),
                            clef: Some(tok),
                            key: None,
                            transpose: None,
                        });
                    }
                    idx += 1;
                } else if tok == "key-custom-open" {
                    let span = consume_delimited_span(sys, idx, "key-custom-close");
                    idx += span.len();
                    if let Some(last) = sys_staves.last_mut() {
                        last.key = Some(span);
                    } else {
                        sys_staves.push(SysStaffHdr {
                            prefix: std::mem::take(&mut pending_prefix),
                            clef: None,
                            key: Some(span),
                            transpose: None,
                        });
                    }
                } else if is_key_token(tok) {
                    if let Some(last) = sys_staves.last_mut() {
                        last.key = Some(vec![tok]);
                    } else {
                        sys_staves.push(SysStaffHdr {
                            prefix: std::mem::take(&mut pending_prefix),
                            clef: None,
                            key: Some(vec![tok]),
                            transpose: None,
                        });
                    }
                    idx += 1;
                } else if tok == "time-open" {
                    let span = consume_delimited_span(sys, idx, "time-close");
                    idx += span.len();
                    if sys_time.is_empty() {
                        sys_time = span;
                    }
                } else if is_time_token(tok) {
                    let mut pair = vec![tok];
                    idx += 1;
                    if let Some(&t2) = sys.get(idx).filter(|&&s| is_time_token(s) && s != tok) {
                        pair.push(t2);
                        idx += 1;
                    }
                    if sys_time.is_empty() {
                        sys_time = pair;
                    }
                } else {
                    break;
                }
            }

            let prev_active_clefs_len = active_clefs.len();
            let time_changed = !sys_time.is_empty() && active_time != sys_time;
            if !sys_time.is_empty() {
                active_time = sys_time.clone();
            }

            if !sys_staves.is_empty() && sys_staves.len() < prev_active_clefs_len {
                // Reduced-staff cutaway system (including K_cut == 1): emit K_cut
                // headers verbatim without mutating `active_clefs[0..K_cut]` or
                // expanding to `n_staves`.
                for (st, sh) in sys_staves.iter().enumerate() {
                    out.extend_from_slice(&sh.prefix);
                    if let Some(c) = sh.clef {
                        out.push(c);
                    }
                    if let Some(ref k) = sh.key {
                        out.extend_from_slice(k);
                    }
                    if st == 0 && time_changed {
                        out.extend_from_slice(&sys_time);
                    }
                    if let Some((dia, chr)) = sh.transpose {
                        out.push("<transpose>");
                        out.push(dia);
                        out.push(chr);
                    }
                }
            } else {
                let expanded_staves = sys_staves.len() > prev_active_clefs_len;
                let n_staves = prev_active_clefs_len.max(sys_staves.len());
                if active_clefs.len() < n_staves {
                    active_clefs.resize(n_staves, "clef-G-2");
                }
                if active_keys.len() < n_staves {
                    active_keys.resize(n_staves, None);
                }
                if active_transposes.len() < n_staves {
                    active_transposes.resize(n_staves, None);
                }

                let mut any_staff_ge1_changed = false;
                let mut staff0_clef_changed = false;
                let mut staff0_key_changed = false;
                let mut staff0_tr_changed = false;

                for (st, sh) in sys_staves.iter().enumerate() {
                    let c_chg = sh.clef.is_some_and(|c| active_clefs[st] != c);
                    let k_chg = sh
                        .key
                        .as_ref()
                        .is_some_and(|k| active_keys[st].as_ref() != Some(k));
                    let tr_chg = sh
                        .transpose
                        .is_some_and(|tr| active_transposes[st] != Some(tr));
                    if let Some(c) = sh.clef {
                        active_clefs[st] = c;
                    }
                    if let Some(ref k) = sh.key {
                        active_keys[st] = Some(k.clone());
                    }
                    if let Some(tr) = sh.transpose {
                        active_transposes[st] = Some(tr);
                    }
                    if st == 0 {
                        staff0_clef_changed |= c_chg;
                        staff0_key_changed |= k_chg;
                        staff0_tr_changed |= tr_chg;
                    } else if c_chg || k_chg || tr_chg {
                        any_staff_ge1_changed = true;
                    }
                }

                let emit_full_run = expanded_staves
                    || (n_staves >= 2
                        && (any_staff_ge1_changed || staff0_key_changed || staff0_tr_changed));
                if emit_full_run {
                    for st in 0..n_staves {
                        if let Some(sh) = sys_staves.get(st) {
                            out.extend_from_slice(&sh.prefix);
                        }
                        out.push(active_clefs[st]);
                        if let Some(ref k) = active_keys[st] {
                            out.extend_from_slice(k);
                        }
                        if st == 0 && time_changed {
                            out.extend_from_slice(&sys_time);
                        }
                        if let Some((dia, chr)) = active_transposes[st] {
                            out.push("<transpose>");
                            out.push(dia);
                            out.push(chr);
                        }
                    }
                } else {
                    if staff0_clef_changed {
                        if let Some(c) = sys_staves.first().and_then(|s| s.clef) {
                            out.push(c);
                        }
                    }
                    if staff0_key_changed {
                        if let Some(k) = sys_staves.first().and_then(|s| s.key.as_ref()) {
                            out.extend_from_slice(k);
                        }
                    }
                    if time_changed {
                        out.extend_from_slice(&sys_time);
                    }
                    if staff0_tr_changed {
                        if let Some((dia, chr)) = sys_staves.first().and_then(|s| s.transpose) {
                            out.push("<transpose>");
                            out.push(dia);
                            out.push(chr);
                        }
                    }
                }
            }
        }

        // Emit remaining tokens of this system, tracking per-staff mid-system header changes.
        let mut body_staff = 0usize;
        while idx < sys.len() {
            let tok = sys[idx];
            if is_text_span_start(tok) {
                out.push(tok);
                idx += 1;
                while idx < sys.len() {
                    let ptk = sys[idx];
                    if ptk == "</text_span>" {
                        out.push(ptk);
                        idx += 1;
                        break;
                    }
                    if is_text_span_stop(ptk) {
                        break;
                    }
                    out.push(ptk);
                    idx += 1;
                }
                continue;
            }
            let prev_tok = idx.checked_sub(1).and_then(|p| sys.get(p).copied());
            if is_bar_token(tok) && prev_tok != Some("<bar-mid>") {
                body_staff = 0;
            } else if tok == "<staff>" {
                body_staff += 1;
            } else if is_clef_token(tok)
                && !matches!(tok, "clef-cue" | "clef-after-barline" | "clef-hidden")
            {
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
            } else if tok == "key-custom-open" {
                let span = consume_delimited_span(sys, idx, "key-custom-close");
                idx += span.len();
                out.extend_from_slice(&span);
                if body_staff >= active_keys.len() {
                    active_keys.resize(body_staff + 1, None);
                }
                active_keys[body_staff] = Some(span);
                continue;
            } else if is_key_token(tok) {
                if body_staff >= active_keys.len() {
                    active_keys.resize(body_staff + 1, None);
                }
                active_keys[body_staff] = Some(vec![tok]);
            } else if tok == "<tuning-custom>" {
                let span = consume_delimited_span(sys, idx, "</tuning-custom>");
                idx += span.len();
                out.extend_from_slice(&span);
                continue;
            } else if tok == "time-open" {
                let span = consume_delimited_span(sys, idx, "time-close");
                idx += span.len();
                out.extend_from_slice(&span);
                active_time = span;
                continue;
            } else if is_time_token(tok) {
                let mut pair = vec![tok];
                out.push(tok);
                idx += 1;
                if let Some(&t2) = sys.get(idx).filter(|&&s| is_time_token(s) && s != tok) {
                    pair.push(t2);
                    out.push(t2);
                    idx += 1;
                }
                active_time = pair;
                continue;
            } else if tok == "<transpose>" {
                if let (Some(&dia), Some(&chr)) = (
                    sys.get(idx + 1).filter(|&&s| is_transpose_arg(s)),
                    sys.get(idx + 2).filter(|&&s| is_transpose_arg(s)),
                ) {
                    if body_staff >= active_transposes.len() {
                        active_transposes.resize(body_staff + 1, None);
                    }
                    active_transposes[body_staff] = Some((dia, chr));
                    out.push(tok);
                    out.push(dia);
                    out.push(chr);
                    idx += 3;
                    continue;
                }
            }
            out.push(tok);
            idx += 1;
        }
    }

    out.join(" ")
}

/// Optional document-level bibliographic metadata applied before export.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScoreMetadata {
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub composer: Option<String>,
    pub lyricist: Option<String>,
    pub arranger: Option<String>,
    pub copyright: Option<String>,
    pub page_number: Option<String>,
}

impl ScoreMetadata {
    /// Parse `key=value` lines (UTF-8, `\n`-delimited) without JSON dependencies.
    ///
    /// Supported keys: `title`, `subtitle`, `composer`, `lyricist`, `arranger`,
    /// `copyright`, `page_number` (or `pageNumber`). Blank values are ignored.
    pub fn from_kv_lines(kv: &str) -> Self {
        let mut out = Self::default();
        for line in kv.lines() {
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                continue;
            };
            let val = raw_v.trim();
            if val.is_empty() {
                continue;
            }
            match raw_k.trim() {
                "title" => out.title = Some(val.to_string()),
                "subtitle" => out.subtitle = Some(val.to_string()),
                "composer" => out.composer = Some(val.to_string()),
                "lyricist" => out.lyricist = Some(val.to_string()),
                "arranger" => out.arranger = Some(val.to_string()),
                "copyright" => out.copyright = Some(val.to_string()),
                "page_number" | "pageNumber" => out.page_number = Some(val.to_string()),
                _ => {}
            }
        }
        out
    }

    pub fn apply_to(&self, input: &mut crate::ScoreInput) {
        if let Some(v) = self
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.title = Some(v.to_string());
        }
        if let Some(v) = self
            .subtitle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.subtitle = Some(v.to_string());
        }
        if let Some(v) = self
            .composer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.composer = Some(v.to_string());
        }
        if let Some(v) = self
            .lyricist
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.lyricist = Some(v.to_string());
        }
        if let Some(v) = self
            .arranger
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.arranger = Some(v.to_string());
        }
        if let Some(v) = self
            .copyright
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.copyright = Some(v.to_string());
        }
        if let Some(v) = self
            .page_number
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            input.page_number = Some(v.to_string());
        }
    }
}

fn is_generic_part_name(name: &str) -> bool {
    let t = name.trim();
    t.is_empty()
        || t.strip_prefix("Staff ")
            .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
        || t.strip_prefix("Part ")
            .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

fn bekern_text_has_schema_full(bekern_text: &str) -> bool {
    bekern_text
        .split_whitespace()
        .take(64)
        .any(|t| t == "<schema:full>")
}

fn resolve_named_instruments(decoded: &mut crate::ScoreInput, preserve_schema_transpose: bool) {
    if !decoded.parts.iter().any(|p| !is_generic_part_name(&p.name)) {
        return;
    }
    let saved_transposes: Option<Vec<Option<(Option<(i32, i32)>, Option<i32>)>>> =
        preserve_schema_transpose.then(|| {
            decoded
                .parts
                .iter()
                .map(|p| {
                    p.full
                        .as_deref()
                        .map(|f| (f.transpose, f.transpose_octave))
                })
                .collect()
        });
    let _ = resolve_score_instruments(decoded, &[]);
    if let Some(saved) = saved_transposes {
        for (part, prev) in decoded.parts.iter_mut().zip(saved) {
            if let Some(ext) = part.full.as_deref_mut() {
                match prev {
                    Some((tr, oct)) => {
                        ext.transpose = tr;
                        ext.transpose_octave = oct;
                    }
                    None => {
                        ext.transpose = None;
                        ext.transpose_octave = None;
                    }
                }
            }
        }
    }
}

fn compile_decoded_to_mscz_and_musicxml(
    mut decoded: crate::ScoreInput,
    preserve_schema_transpose: bool,
) -> Result<(Vec<u8>, String), String> {
    resolve_named_instruments(&mut decoded, preserve_schema_transpose);
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx_with_meta(title_str, &decoded);
        let mscz = pack_mscz_for_title(title_str, &mscx)?;
        let xml = to_empty_musicxml_with_meta(title_str, &decoded);
        return Ok((mscz, xml));
    }
    let (score, mut losses) = parse_score(&decoded)?;
    let mscx = to_mscx(&score, &mut losses);
    let mscz = pack_mscz(&score, &mscx)?;
    let xml = to_musicxml(&score, &mut losses);
    Ok((mscz, xml))
}

/// Compile a `bekern+` token string (single-system or `<sys>`-delimited
/// full-page stream) directly into both native MuseScore 4 `.mscz` archive
/// bytes and a MusicXML 3.1 document string while parsing [`crate::Score`] only once.
pub fn compile_bekern_to_mscz_and_musicxml(
    bekern_text: &str,
    title: Option<&str>,
) -> Result<(Vec<u8>, String), String> {
    let cleaned = stitch_uni_bekern(bekern_text);
    if cleaned.is_empty() {
        return Err("empty bekern token stream".to_string());
    }
    let mut decoded = decode::decode_bekern_with_errata(&cleaned, false, false, false)?.0;
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        decoded.title = Some(t.to_string());
    }
    compile_decoded_to_mscz_and_musicxml(decoded, bekern_text_has_schema_full(&cleaned))
}

/// Lenient counterpart to [`compile_bekern_to_mscz_and_musicxml`]: decodes directly
/// via `decode_bekern_unmerged_lenient` WITHOUT stripping `<sys>` boundaries first
/// (matching CLI `assembly-serialize bekern2musicxml --lenient`), so
/// `unstack_merged_double_systems`, `detect_isolated_overflow_modal_staves`, and
/// `implicit_pickup` recovery fire identically in WASM and CLI.
pub fn compile_bekern_to_mscz_and_musicxml_lenient(
    bekern_text: &str,
    title: Option<&str>,
) -> Result<(Vec<u8>, String), String> {
    compile_bekern_to_mscz_and_musicxml_with_metadata(
        bekern_text,
        &ScoreMetadata {
            title: title
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string),
            ..Default::default()
        },
        true,
    )
}

/// Compile `bekern+` into both `.mscz` and MusicXML 3.1 with full [`ScoreMetadata`].
///
/// Uses nominal-bar rest padding + voice-wrap (`preserve_errata = false`) in
/// both strict-syntax and lenient modes so noisy OMR duration slips do not emit
/// `printed_meter_mismatch` or poison sibling staves with `<forward>` padding.
pub fn compile_bekern_to_mscz_and_musicxml_with_metadata(
    bekern_text: &str,
    metadata: &ScoreMetadata,
    lenient: bool,
) -> Result<(Vec<u8>, String), String> {
    let mut decoded = if lenient {
        let trimmed = bekern_text.trim();
        if trimmed.is_empty() {
            return Err("empty bekern token stream".to_string());
        }
        decode::decode_bekern_unmerged_lenient(trimmed)?.0
    } else {
        let cleaned = stitch_uni_bekern(bekern_text);
        if cleaned.is_empty() {
            return Err("empty bekern token stream".to_string());
        }
        decode::decode_bekern_with_errata(&cleaned, false, false, false)?.0
    };
    metadata.apply_to(&mut decoded);
    compile_decoded_to_mscz_and_musicxml(decoded, bekern_text_has_schema_full(bekern_text))
}

/// Validate `bekern+` syntax by running `stitch_uni_bekern`,
/// `decode_bekern_with_errata(..., false, false, false)`, and `parse_score`
/// without XML or ZIP serialization.
pub fn validate_bekern_syntax_str(bekern_text: &str) -> Result<(), String> {
    let cleaned = stitch_uni_bekern(bekern_text);
    if cleaned.is_empty() {
        return Err("empty bekern token stream".to_string());
    }
    let decoded = decode::decode_bekern_with_errata(&cleaned, false, false, false)?.0;
    if is_empty_score_input(&decoded) {
        return Ok(());
    }
    let _ = parse_score(&decoded)?;
    Ok(())
}

/// Compile a `bekern+` token string (single-system or `<sys>`-delimited
/// full-page stream) directly into native MuseScore 4 `.mscz` archive bytes.
pub fn compile_bekern_to_mscz(bekern_text: &str, title: Option<&str>) -> Result<Vec<u8>, String> {
    let cleaned = stitch_uni_bekern(bekern_text);
    if cleaned.is_empty() {
        return Err("empty bekern token stream".to_string());
    }
    let mut decoded = decode::decode_bekern_with_errata(&cleaned, false, false, false)?.0;
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        decoded.title = Some(t.to_string());
    }
    resolve_named_instruments(&mut decoded, bekern_text_has_schema_full(&cleaned));
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx_with_meta(title_str, &decoded);
        return pack_mscz_for_title(title_str, &mscx);
    }
    let (score, mut losses) = parse_score(&decoded)?;
    let mscx = to_mscx(&score, &mut losses);
    pack_mscz(&score, &mscx)
}

/// Compile a `bekern+` token string into `.mscz` bytes with optional part names
/// (comma-separated) and optional concert-pitch header hint.
///
/// Opt-in instrument registry & concert-pitch guard resolution runs only when
/// `part_names` or `concert_pitch_hint` is non-empty (or parts already carry
/// non-generic instrument names).
pub fn compile_bekern_to_mscz_with_meta(
    bekern_text: &str,
    title: Option<&str>,
    part_names: Option<&str>,
    concert_pitch_hint: Option<&str>,
) -> Result<Vec<u8>, String> {
    let cleaned = stitch_uni_bekern(bekern_text);
    if cleaned.is_empty() {
        return Err("empty bekern token stream".to_string());
    }
    let mut decoded = decode::decode_bekern_with_errata(&cleaned, false, false, false)?.0;
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        decoded.title = Some(t.to_string());
    }
    let names_opt = part_names.map(str::trim).filter(|s| !s.is_empty());
    let hint_opt = concert_pitch_hint.map(str::trim).filter(|s| !s.is_empty());
    if let Some(names) = names_opt {
        apply_part_names(&mut decoded, names);
    }
    if names_opt.is_some() || hint_opt.is_some() {
        let hints: Vec<&str> = hint_opt.into_iter().collect();
        let _ = resolve_score_instruments(&mut decoded, &hints);
    } else {
        resolve_named_instruments(&mut decoded, bekern_text_has_schema_full(&cleaned));
    }
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx_with_meta(title_str, &decoded);
        return pack_mscz_for_title(title_str, &mscx);
    }
    let (score, mut losses) = parse_score(&decoded)?;
    let mscx = to_mscx(&score, &mut losses);
    pack_mscz(&score, &mscx)
}

/// Compile a `bekern+` token string (single-system or `<sys>`-delimited
/// full-page stream) directly into a MusicXML 3.1 document string.
pub fn compile_bekern_to_musicxml(
    bekern_text: &str,
    title: Option<&str>,
) -> Result<String, String> {
    let cleaned = stitch_uni_bekern(bekern_text);
    if cleaned.is_empty() {
        return Err("empty bekern token stream".to_string());
    }
    let mut decoded = decode::decode_bekern_with_errata(&cleaned, false, false, false)?.0;
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        decoded.title = Some(t.to_string());
    }
    resolve_named_instruments(&mut decoded, bekern_text_has_schema_full(&cleaned));
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        return Ok(to_empty_musicxml_with_meta(title_str, &decoded));
    }
    let (score, mut losses) = parse_score(&decoded)?;
    Ok(to_musicxml(&score, &mut losses))
}

fn set_result(bytes: Vec<u8>) -> usize {
    let len = bytes.len();
    LAST_ERROR.with(|e| e.borrow_mut().clear());
    LAST_RESULT.with(|r| *r.borrow_mut() = bytes);
    len
}

fn set_error(msg: String) -> usize {
    LAST_RESULT.with(|r| r.borrow_mut().clear());
    LAST_ERROR.with(|e| *e.borrow_mut() = msg.into_bytes());
    0
}

unsafe fn read_utf8_arg<'a>(ptr: *const u8, len: usize) -> Result<&'a str, String> {
    if len == 0 {
        return Ok("");
    }
    if ptr.is_null() {
        return Err("null input pointer".to_string());
    }
    if len > (isize::MAX as usize) / std::mem::size_of::<u8>() {
        return Err("input byte length exceeds isize::MAX".to_string());
    }
    let bytes = slice::from_raw_parts(ptr, len);
    std::str::from_utf8(bytes).map_err(|e| format!("invalid utf-8 input: {e}"))
}

/// Allocate `len` bytes in WASM linear memory for host-to-WASM string passing.
#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    ffi_catch(std::ptr::null_mut(), || {
        let size = len.max(1);
        let Ok(layout) = std::alloc::Layout::from_size_align(size, 1) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `size >= 1` and `align == 1` is a valid non-zero layout.
        unsafe { std::alloc::alloc(layout) }
    })
}

/// Free a buffer previously allocated by [`wasm_alloc`].
///
/// # Safety
/// `ptr` must have been returned by `wasm_alloc(len)` and not already freed.
#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    ffi_catch((), || {
        if !ptr.is_null() {
            let size = len.max(1);
            if let Ok(layout) = std::alloc::Layout::from_size_align(size, 1) {
                std::alloc::dealloc(ptr, layout);
            }
        }
    });
}

/// Release any heap capacity retained by the thread-local result and error buffers.
#[no_mangle]
pub extern "C" fn wasm_clear() {
    ffi_catch((), || {
        LAST_RESULT.with(|r| *r.borrow_mut() = Vec::new());
        LAST_ERROR.with(|e| *e.borrow_mut() = Vec::new());
        clear_vocab_caches();
    });
}

/// Convert UTF-8 `bekern+` text (and optional UTF-8 `title`) into `.mscz` bytes.
/// Returns the output byte length on success, or `0` on error (inspect
/// [`wasm_error_ptr`] / [`wasm_error_len`]).
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_mscz(
    bekern_ptr: *const u8,
    bekern_len: usize,
    title_ptr: *const u8,
    title_len: usize,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let title = match read_utf8_arg(title_ptr, title_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        match compile_bekern_to_mscz(bekern, title) {
            Ok(bytes) => set_result(bytes),
            Err(e) => set_error(e),
        }
    })
}

/// Convert UTF-8 `bekern+` text with optional `title`, comma-separated `part_names`,
/// and `concert_pitch_hint` into `.mscz` bytes.
/// Returns the output byte length on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_mscz_with_meta(
    bekern_ptr: *const u8,
    bekern_len: usize,
    title_ptr: *const u8,
    title_len: usize,
    part_names_ptr: *const u8,
    part_names_len: usize,
    hint_ptr: *const u8,
    hint_len: usize,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let title = match read_utf8_arg(title_ptr, title_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        let part_names = match read_utf8_arg(part_names_ptr, part_names_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        let hint = match read_utf8_arg(hint_ptr, hint_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        match compile_bekern_to_mscz_with_meta(bekern, title, part_names, hint) {
            Ok(bytes) => set_result(bytes),
            Err(e) => set_error(e),
        }
    })
}

/// Convert UTF-8 `bekern+` text (and optional UTF-8 `title`) into MusicXML 3.1 UTF-8 bytes.
/// Returns the output byte length on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_musicxml(
    bekern_ptr: *const u8,
    bekern_len: usize,
    title_ptr: *const u8,
    title_len: usize,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let title = match read_utf8_arg(title_ptr, title_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        match compile_bekern_to_musicxml(bekern, title) {
            Ok(xml) => set_result(xml.into_bytes()),
            Err(e) => set_error(e),
        }
    })
}

fn frame_mscz_and_musicxml(mscz: Vec<u8>, xml: String) -> usize {
    let mscz_len = match u32::try_from(mscz.len()) {
        Ok(n) => n,
        Err(_) => return set_error("mscz output exceeds u32 length".to_string()),
    };
    let xml_bytes = xml.into_bytes();
    let mut framed = Vec::with_capacity(4 + mscz.len() + xml_bytes.len());
    framed.extend_from_slice(&mscz_len.to_le_bytes());
    framed.extend_from_slice(&mscz);
    framed.extend_from_slice(&xml_bytes);
    set_result(framed)
}

/// Convert UTF-8 `bekern+` text (and optional UTF-8 `title`) into BOTH `.mscz`
/// and MusicXML 3.1 UTF-8 bytes in a single parse pass.
///
/// The result buffer is framed as:
/// `[u32_le mscz_len][mscz bytes][musicxml utf8 bytes]`.
/// Returns the total framed byte length on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_mscz_and_musicxml(
    bekern_ptr: *const u8,
    bekern_len: usize,
    title_ptr: *const u8,
    title_len: usize,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let title = match read_utf8_arg(title_ptr, title_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        match compile_bekern_to_mscz_and_musicxml(bekern, title) {
            Ok((mscz, xml)) => frame_mscz_and_musicxml(mscz, xml),
            Err(e) => set_error(e),
        }
    })
}

/// Lenient single-pass `bekern+` -> framed `(mscz_len_le_u32 || mscz_bytes || musicxml_utf8)`.
/// Mirrors `assembly-serialize bekern2musicxml --lenient`.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_mscz_and_musicxml_lenient(
    bekern_ptr: *const u8,
    bekern_len: usize,
    title_ptr: *const u8,
    title_len: usize,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let title = match read_utf8_arg(title_ptr, title_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        match compile_bekern_to_mscz_and_musicxml_lenient(bekern, title) {
            Ok((mscz, xml)) => frame_mscz_and_musicxml(mscz, xml),
            Err(e) => set_error(e),
        }
    })
}

/// Compile `bekern+` with `key=value\n` UTF-8 metadata block into framed
/// `(mscz_len_le_u32 || mscz_bytes || musicxml_utf8)`.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_mscz_and_musicxml_with_metadata(
    bekern_ptr: *const u8,
    bekern_len: usize,
    meta_kv_ptr: *const u8,
    meta_kv_len: usize,
    lenient: u32,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let meta_kv = match read_utf8_arg(meta_kv_ptr, meta_kv_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let metadata = ScoreMetadata::from_kv_lines(meta_kv);
        match compile_bekern_to_mscz_and_musicxml_with_metadata(bekern, &metadata, lenient != 0) {
            Ok((mscz, xml)) => frame_mscz_and_musicxml(mscz, xml),
            Err(e) => set_error(e),
        }
    })
}

fn format_measure_map_meta_json(
    used_lenient: bool,
    staff_to_xml_part: &[usize],
    measure_index_map: &[decode::MeasureIndexMapEntry],
) -> String {
    use std::fmt::Write as _;
    let mut out =
        String::with_capacity(64 + staff_to_xml_part.len() * 4 + measure_index_map.len() * 112);
    let _ = write!(
        out,
        "{{\"used_lenient\":{used_lenient},\"staff_to_xml_part\":["
    );
    for (i, &p) in staff_to_xml_part.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{p}");
    }
    out.push_str("],\"measure_index_map\":[");
    for (i, e) in measure_index_map.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"staff_index\":{},\"sys\":{},\"bar\":{},\"bekern_bar_index\":{},\"measure_list_index\":{},\"xml_measure_1based\":{}}}",
            e.staff_index,
            e.sys,
            e.bar,
            e.bekern_bar_index,
            e.measure_list_index,
            e.xml_measure_1based
        );
    }
    out.push_str("]}");
    out
}

/// Compile `bekern+` into `.mscz`, MusicXML 3.1, and deterministic JSON metadata
/// (`used_lenient`, `staff_to_xml_part`, `measure_index_map`).
///
/// Uses nominal-bar rest padding + voice-wrap (`preserve_errata = false`) in
/// both strict-syntax and lenient modes; use
/// [`compile_bekern_to_mscz_and_musicxml_with_metadata_v2_options`] with
/// `preserve_errata = true` for `bar_kv_rewind`-verified literal errata.
pub fn compile_bekern_to_mscz_and_musicxml_with_metadata_v2(
    bekern_text: &str,
    metadata: &ScoreMetadata,
    lenient: bool,
) -> Result<(Vec<u8>, String, String), String> {
    compile_bekern_to_mscz_and_musicxml_with_metadata_v2_options(
        bekern_text,
        metadata,
        lenient,
        false,
    )
}

/// Configurable counterpart to [`compile_bekern_to_mscz_and_musicxml_with_metadata_v2`]
/// with explicit `preserve_errata` control.
pub fn compile_bekern_to_mscz_and_musicxml_with_metadata_v2_options(
    bekern_text: &str,
    metadata: &ScoreMetadata,
    lenient: bool,
    preserve_errata: bool,
) -> Result<(Vec<u8>, String, String), String> {
    // Compiled in `learned_first_v47 = false` mode to keep all legacy callers bit-identical.
    compile_bekern_to_mscz_and_musicxml_with_metadata_v2_decode_options(
        bekern_text,
        metadata,
        lenient,
        preserve_errata,
        false,
    )
}

/// Configurable counterpart to [`compile_bekern_to_mscz_and_musicxml_with_metadata_v2`]
/// with explicit `preserve_errata` and `learned_first_v47` control.
pub fn compile_bekern_to_mscz_and_musicxml_with_metadata_v2_decode_options(
    bekern_text: &str,
    metadata: &ScoreMetadata,
    lenient: bool,
    preserve_errata: bool,
    learned_first_v47: bool,
) -> Result<(Vec<u8>, String, String), String> {
    let opts = decode::DecodeOptions {
        merge_ties: false,
        lenient,
        preserve_errata,
        learned_first_v47,
    };
    let (mut decoded, mut measure_index_map) = if lenient {
        let trimmed = bekern_text.trim();
        if trimmed.is_empty() {
            return Err("empty bekern token stream".to_string());
        }
        let (inp, _warnings, map) =
            decode::decode_bekern_with_decode_options_and_map(trimmed, opts)?;
        (inp, map)
    } else {
        let cleaned = stitch_uni_bekern(bekern_text);
        if cleaned.is_empty() {
            return Err("empty bekern token stream".to_string());
        }
        let (inp, _warnings, map) =
            decode::decode_bekern_with_decode_options_and_map(&cleaned, opts)?;
        (inp, map)
    };
    metadata.apply_to(&mut decoded);
    if !learned_first_v47 {
        resolve_named_instruments(&mut decoded, bekern_text_has_schema_full(bekern_text));
    }
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx_with_meta(title_str, &decoded);
        let mscz = pack_mscz_for_title(title_str, &mscx)?;
        let xml = to_empty_musicxml_with_meta(title_str, &decoded);
        let meta_json = format_measure_map_meta_json(lenient, &[], &[]);
        return Ok((mscz, xml, meta_json));
    }
    let (score, mut losses) = parse_score(&decoded)?;
    let staff_to_xml = crate::staff_to_xml_part(&score.parts);
    let windows_len = score.measure_windows().len();
    let parts_len = score.parts.len();
    measure_index_map.retain(|e| e.staff_index < parts_len && e.measure_list_index < windows_len);
    let mscx = to_mscx(&score, &mut losses);
    let mscz = pack_mscz(&score, &mscx)?;
    let xml = to_musicxml(&score, &mut losses);
    let meta_json = format_measure_map_meta_json(lenient, &staff_to_xml, &measure_index_map);
    Ok((mscz, xml, meta_json))
}

/// Opt-in `learned_first_v47` counterpart to
/// [`compile_bekern_to_mscz_and_musicxml_with_metadata_v2`] (bypasses post-hoc
/// model-masking repair heuristics and preserves literal errata when
/// `learned_first_v47 == true`, while keeping `learned_first_v47 == false`
/// bit-identical to legacy defaults).
pub fn compile_bekern_to_mscz_and_musicxml_with_metadata_v2_learned_v47(
    bekern_text: &str,
    metadata: &ScoreMetadata,
    lenient: bool,
    learned_first_v47: bool,
) -> Result<(Vec<u8>, String, String), String> {
    compile_bekern_to_mscz_and_musicxml_with_metadata_v2_decode_options(
        bekern_text,
        metadata,
        lenient,
        learned_first_v47,
        learned_first_v47,
    )
}

fn frame_mscz_and_musicxml_with_metadata_v2(
    mscz: Vec<u8>,
    xml: String,
    meta_json: String,
) -> usize {
    let mscz_len = match u32::try_from(mscz.len()) {
        Ok(n) => n,
        Err(_) => return set_error("mscz output exceeds u32 length".to_string()),
    };
    let xml_bytes = xml.into_bytes();
    let xml_len = match u32::try_from(xml_bytes.len()) {
        Ok(n) => n,
        Err(_) => return set_error("musicxml output exceeds u32 length".to_string()),
    };
    let meta_bytes = meta_json.into_bytes();
    let mut framed = Vec::with_capacity(8 + mscz.len() + xml_bytes.len() + meta_bytes.len());
    framed.extend_from_slice(&mscz_len.to_le_bytes());
    framed.extend_from_slice(&xml_len.to_le_bytes());
    framed.extend_from_slice(&mscz);
    framed.extend_from_slice(&xml_bytes);
    framed.extend_from_slice(&meta_bytes);
    set_result(framed)
}

/// Compile `bekern+` with `key=value\n` UTF-8 metadata block into framed
/// `(mscz_len_le_u32 || xml_len_le_u32 || mscz_bytes || xml_bytes || meta_json_utf8)`.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_mscz_and_musicxml_with_metadata_v2(
    bekern_ptr: *const u8,
    bekern_len: usize,
    meta_kv_ptr: *const u8,
    meta_kv_len: usize,
    lenient: u32,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let meta_kv = match read_utf8_arg(meta_kv_ptr, meta_kv_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let metadata = ScoreMetadata::from_kv_lines(meta_kv);
        match compile_bekern_to_mscz_and_musicxml_with_metadata_v2(bekern, &metadata, lenient != 0)
        {
            Ok((mscz, xml, meta_json)) => {
                frame_mscz_and_musicxml_with_metadata_v2(mscz, xml, meta_json)
            }
            Err(e) => set_error(e),
        }
    })
}

/// Compile `bekern+` with `key=value\n` UTF-8 metadata block and explicit
/// `learned_first_v47` sunset gate into framed
/// `(mscz_len_le_u32 || xml_len_le_u32 || mscz_bytes || xml_bytes || meta_json_utf8)`.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_to_mscz_and_musicxml_with_metadata_v2_learned_v47(
    bekern_ptr: *const u8,
    bekern_len: usize,
    meta_kv_ptr: *const u8,
    meta_kv_len: usize,
    lenient: u32,
    learned_first_v47: u32,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let meta_kv = match read_utf8_arg(meta_kv_ptr, meta_kv_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let metadata = ScoreMetadata::from_kv_lines(meta_kv);
        match compile_bekern_to_mscz_and_musicxml_with_metadata_v2_learned_v47(
            bekern,
            &metadata,
            lenient != 0,
            learned_first_v47 != 0,
        ) {
            Ok((mscz, xml, meta_json)) => {
                frame_mscz_and_musicxml_with_metadata_v2(mscz, xml, meta_json)
            }
            Err(e) => set_error(e),
        }
    })
}

/// Validate UTF-8 `bekern+` syntax without serializing `.mscx`/MusicXML/ZIP.
/// Returns `1` on success, or `0` on error (inspect [`wasm_error_ptr`] /
/// [`wasm_error_len`]).
///
/// # Safety
/// `bekern_ptr` must be valid for `bekern_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn validate_bekern_syntax(bekern_ptr: *const u8, bekern_len: usize) -> u32 {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        match validate_bekern_syntax_str(bekern) {
            Ok(()) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                1
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Stitch newline-separated per-page `bekern+` streams into a single `<page>`-joined
/// multi-page `bekern+` stream with carried-over headers.
/// Returns the output byte length on success, or `0` on error.
///
/// # Safety
/// `pages_ptr` must be valid for `pages_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn stitch_pages_bekern(pages_ptr: *const u8, pages_len: usize) -> usize {
    ffi_catch(0, || {
        let raw = match read_utf8_arg(pages_ptr, pages_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let pages: Vec<&str> = raw.split('\n').collect();
        let stitched = crate::bekern::stitch_pages_bekern(&pages);
        if stitched.is_empty() {
            return set_error("empty bekern pages".to_string());
        }
        set_result(stitched.into_bytes())
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OverlayInput {
    Array(Vec<crate::MeasureUncertaintyAnnotation>),
    Wrapped(crate::UncertaintyOverlay),
}

/// Parse an opt-in uncertainty overlay JSON string (array of annotations or
/// `{"annotations":[...]}` wrapper). Empty/whitespace input returns an empty overlay.
pub fn parse_uncertainty_overlay_json(json: &str) -> Result<crate::UncertaintyOverlay, String> {
    if json.trim().is_empty() {
        return Ok(crate::UncertaintyOverlay::default());
    }
    let annotations = match serde_json::from_str::<OverlayInput>(json)
        .map_err(|e| format!("invalid overlay JSON: {e}"))?
    {
        OverlayInput::Array(anns) => anns,
        OverlayInput::Wrapped(ov) => ov.annotations,
    };
    for ann in &annotations {
        if crate::UncertaintyLevel::parse(&ann.level).is_none() {
            return Err(format!(
                "invalid overlay JSON: unsupported level {:?} (expected \"amber\" or \"red\")",
                ann.level
            ));
        }
    }
    Ok(crate::UncertaintyOverlay { annotations })
}

fn expand_overlay_to_staves(
    parts: &[crate::Part],
    windows_len: usize,
    overlay: &crate::UncertaintyOverlay,
    fallback_part_measure_counts: Option<&[usize]>,
) -> crate::UncertaintyOverlay {
    let mut expanded = Vec::new();
    for ann in &overlay.annotations {
        if crate::UncertaintyLevel::parse(&ann.level).is_none()
            || ann.measure_list_index >= windows_len
        {
            continue;
        }
        match fallback_part_measure_counts {
            None => {
                // Primary v4_input branch: expand each MusicXML <part> ordinal onto
                // every matching staff whose `full.part_index == Some(flatPartIndex)`
                // (defaulting to `score_part_idx` when `part_index` is `None`).
                for (score_part_idx, part) in parts.iter().enumerate() {
                    let part_ordinal =
                        part.full
                            .as_deref()
                            .and_then(|f| f.part_index)
                            .unwrap_or(score_part_idx as u32) as usize;
                    if part_ordinal == ann.part_index {
                        expanded.push(crate::MeasureUncertaintyAnnotation {
                            part_index: score_part_idx,
                            measure_list_index: ann.measure_list_index,
                            level: ann.level.clone(),
                            label: ann.label.clone(),
                            note_hints: ann.note_hints.clone(),
                        });
                    }
                }
            }
            Some(counts) => {
                // Fallback `score_input_from_musicxml` branch: parts map 1-to-1 to
                // `<part>` ordinals; suppress measure-keyed annotations if measure
                // boundaries mismatch `Score::measure_windows()`.
                if ann.part_index < parts.len()
                    && counts.get(ann.part_index).copied() == Some(windows_len)
                {
                    expanded.push(ann.clone());
                }
            }
        }
    }
    crate::UncertaintyOverlay {
        annotations: expanded,
    }
}

fn build_musicxml_v4_input(xml: &str) -> Result<crate::ScoreInput, String> {
    let events = crate::musicxml_import::bekern_events(xml)?;
    let headers = crate::musicxml_import::staff_headers(xml)?;
    let (tokens, _) = crate::bekern::to_bekern_v4(&events, &headers)?;
    let joined = tokens.join(" ");
    let (mut input, _) = decode::decode_bekern_unmerged_lenient(&joined)?;
    if let Ok(meta) = crate::musicxml_import::score_input_from_musicxml(xml) {
        if input.title.is_none() {
            input.title = meta.title;
        }
        if input.subtitle.is_none() {
            input.subtitle = meta.subtitle;
        }
        if input.composer.is_none() {
            input.composer = meta.composer;
        }
        if input.lyricist.is_none() {
            input.lyricist = meta.lyricist;
        }
        if input.arranger.is_none() {
            input.arranger = meta.arranger;
        }
        if input.copyright.is_none() {
            input.copyright = meta.copyright;
        }
        if input.page_number.is_none() {
            input.page_number = meta.page_number;
        }
        for (idx, dst) in input.parts.iter_mut().enumerate() {
            let p_idx = dst
                .full
                .as_deref()
                .and_then(|f| f.part_index)
                .unwrap_or(idx as u32) as usize;
            if let Some(src) = meta.parts.get(p_idx) {
                if dst.name.starts_with("Staff ") && !src.name.is_empty() {
                    dst.name = src.name.clone();
                }
                if let Some(src_full) = src.full.as_deref() {
                    let dst_full = dst
                        .full
                        .get_or_insert_with(|| Box::new(crate::FullPartExt::default()));
                    if dst_full.short_name.is_none() {
                        dst_full.short_name = src_full.short_name.clone();
                    }
                    if dst_full.instrument_sound.is_none() {
                        dst_full.instrument_sound = src_full.instrument_sound.clone();
                    }
                    if dst_full.midi_program.is_none() {
                        dst_full.midi_program = src_full.midi_program;
                    }
                    if dst_full.transpose.is_none() {
                        dst_full.transpose = src_full.transpose;
                    }
                    if dst_full.transpose_octave.is_none() {
                        dst_full.transpose_octave = src_full.transpose_octave;
                    }
                }
            }
        }
    }
    Ok(input)
}

/// Compile a UTF-8 MusicXML 3.1 `<score-partwise>` document (and optional title)
/// directly into a native MuseScore 4 `.mscz` archive (100% unannotated).
pub fn compile_musicxml_to_mscz(xml: &str, title: Option<&str>) -> Result<Vec<u8>, String> {
    if xml.trim().is_empty() {
        return Err("empty MusicXML input".to_string());
    }
    let mut input = match build_musicxml_v4_input(xml) {
        Ok(inp) => inp,
        Err(_) => crate::musicxml_import::score_input_from_musicxml(xml)?,
    };
    if let Some(t) = title.map(str::trim).filter(|s| !s.is_empty()) {
        input.title = Some(t.to_string());
    }
    if is_empty_score_input(&input) {
        let t = input.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx_with_meta(t, &input);
        return pack_mscz_for_title(t, &mscx);
    }
    let (score, _warnings) = parse_score(&input)?;
    let mut losses = crate::LossTable::default();
    let mscx = to_mscx(&score, &mut losses);
    pack_mscz(&score, &mscx)
}

/// Compile a UTF-8 MusicXML 3.1 `<score-partwise>` document with an opt-in
/// [`crate::UncertaintyOverlay`] and [`ScoreMetadata`] into a native MuseScore 4
/// `.mscz` archive.
pub fn compile_musicxml_to_mscz_annotated(
    xml: &str,
    overlay: &crate::UncertaintyOverlay,
    metadata: &ScoreMetadata,
) -> Result<Vec<u8>, String> {
    if xml.trim().is_empty() {
        return Err("empty MusicXML input".to_string());
    }
    let (mut input, fallback_counts) = match build_musicxml_v4_input(xml) {
        Ok(inp) => (inp, None),
        Err(_) => {
            let (inp, counts) =
                crate::musicxml_import::score_input_from_musicxml_with_part_measure_counts(xml)?;
            (inp, Some(counts))
        }
    };
    metadata.apply_to(&mut input);
    if is_empty_score_input(&input) {
        let t = input.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx_with_meta(t, &input);
        return pack_mscz_for_title(t, &mscx);
    }
    let (score, _warnings) = parse_score(&input)?;
    let mut losses = crate::LossTable::default();
    let mscx = if overlay.annotations.is_empty() {
        to_mscx(&score, &mut losses)
    } else {
        let windows_len = score.measure_windows().len();
        let staff_overlay = expand_overlay_to_staves(
            &score.parts,
            windows_len,
            overlay,
            fallback_counts.as_deref(),
        );
        crate::to_mscx_annotated(&score, &mut losses, Some(&staff_overlay))
    };
    pack_mscz(&score, &mscx)
}

/// Convert UTF-8 MusicXML 3.1 text with an opt-in uncertainty overlay JSON and
/// `key=value\n` metadata block into native `.mscz` bytes.
/// Returns the output byte length on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn musicxml_to_mscz_annotated(
    xml_ptr: *const u8,
    xml_len: usize,
    overlay_json_ptr: *const u8,
    overlay_json_len: usize,
    meta_kv_ptr: *const u8,
    meta_kv_len: usize,
) -> usize {
    ffi_catch(0, || {
        let xml = match read_utf8_arg(xml_ptr, xml_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let overlay_json = match read_utf8_arg(overlay_json_ptr, overlay_json_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let meta_kv = match read_utf8_arg(meta_kv_ptr, meta_kv_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let overlay = match parse_uncertainty_overlay_json(overlay_json) {
            Ok(ov) => ov,
            Err(e) => return set_error(e),
        };
        let metadata = ScoreMetadata::from_kv_lines(meta_kv);
        match compile_musicxml_to_mscz_annotated(xml, &overlay, &metadata) {
            Ok(bytes) => set_result(bytes),
            Err(e) => set_error(e),
        }
    })
}

/// Convert UTF-8 MusicXML 3.1 text (and optional UTF-8 `title`) into native `.mscz` bytes.
/// Returns the output byte length on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn musicxml_to_mscz(
    xml_ptr: *const u8,
    xml_len: usize,
    title_ptr: *const u8,
    title_len: usize,
) -> usize {
    ffi_catch(0, || {
        let xml = match read_utf8_arg(xml_ptr, xml_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let title = match read_utf8_arg(title_ptr, title_len) {
            Ok(s) if !s.is_empty() => Some(s),
            Ok(_) => None,
            Err(e) => return set_error(e),
        };
        match compile_musicxml_to_mscz(xml, title) {
            Ok(bytes) => set_result(bytes),
            Err(e) => set_error(e),
        }
    })
}

/// Protocol ABI version exported by this `mscz` WASM/FFI binary.
#[no_mangle]
pub extern "C" fn mscz_abi_version() -> u32 {
    2
}

// ---------------------------------------------------------------------------
// Thread-Safe / WASM-Safe Arenas & Content-Hashed Vocabulary Caches
// ---------------------------------------------------------------------------

fn hash_vocab_tokens(tokens: &[String]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, &(tokens.len() as u64).to_le_bytes());
    for tok in tokens {
        mix(&mut h, &(tok.len() as u64).to_le_bytes());
        mix(&mut h, tok.as_bytes());
    }
    h
}

fn vocab_index_matches(idx: &VocabIndex, tokens: &[String]) -> bool {
    idx.len() == tokens.len()
        && tokens
            .iter()
            .enumerate()
            .all(|(i, t)| idx.token(i) == Some(t.as_str()))
}

fn vocab_meta_matches(meta: &VocabMeta, tokens: &[String]) -> bool {
    meta.len() == tokens.len()
        && tokens
            .iter()
            .enumerate()
            .all(|(i, t)| meta.token_str(i as u32) == t.as_str())
}

#[cfg(target_arch = "wasm32")]
thread_local! {
    static FSA_ARENA: RefCell<FsaArena> = RefCell::new(FsaArena::new());
    static MONITOR_ARENA: RefCell<MonitorArena> = RefCell::new(MonitorArena::new());
    static VOCAB_INDEX_CACHE: RefCell<HashMap<u64, Vec<Arc<VocabIndex>>>> =
        RefCell::new(HashMap::new());
    static VOCAB_META_CACHE: RefCell<HashMap<u64, Vec<Arc<VocabMeta>>>> =
        RefCell::new(HashMap::new());
}

#[cfg(not(target_arch = "wasm32"))]
static FSA_ARENA: OnceLock<Mutex<FsaArena>> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static MONITOR_ARENA: OnceLock<Mutex<MonitorArena>> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static VOCAB_INDEX_CACHE: OnceLock<Mutex<HashMap<u64, Vec<Arc<VocabIndex>>>>> = OnceLock::new();
#[cfg(not(target_arch = "wasm32"))]
static VOCAB_META_CACHE: OnceLock<Mutex<HashMap<u64, Vec<Arc<VocabMeta>>>>> = OnceLock::new();

fn with_fsa_arena<R>(f: impl FnOnce(&mut FsaArena) -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        FSA_ARENA.with(|cell| f(&mut cell.borrow_mut()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mutex = FSA_ARENA.get_or_init(|| Mutex::new(FsaArena::new()));
        let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

fn with_monitor_arena<R>(f: impl FnOnce(&mut MonitorArena) -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        MONITOR_ARENA.with(|cell| f(&mut cell.borrow_mut()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mutex = MONITOR_ARENA.get_or_init(|| Mutex::new(MonitorArena::new()));
        let mut guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

const MAX_VOCAB_CACHE_ENTRIES: usize = 8;

fn with_vocab_index_cache<R>(f: impl FnOnce(&mut HashMap<u64, Vec<Arc<VocabIndex>>>) -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        VOCAB_INDEX_CACHE.with(|c| f(&mut c.borrow_mut()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let m = VOCAB_INDEX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

fn with_vocab_meta_cache<R>(f: impl FnOnce(&mut HashMap<u64, Vec<Arc<VocabMeta>>>) -> R) -> R {
    #[cfg(target_arch = "wasm32")]
    {
        VOCAB_META_CACHE.with(|c| f(&mut c.borrow_mut()))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let m = VOCAB_META_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = m.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }
}

fn clear_vocab_caches() {
    with_vocab_index_cache(|map| map.clear());
    with_vocab_meta_cache(|map| map.clear());
}

fn insert_bounded_cache_entry<T>(
    map: &mut HashMap<u64, Vec<Arc<T>>>,
    h: u64,
    built: &Arc<T>,
    matches: impl Fn(&T) -> bool,
) {
    let already_cached = map
        .get(&h)
        .is_some_and(|bucket| bucket.iter().any(|v| matches(v)));
    if !already_cached {
        if map.values().map(Vec::len).sum::<usize>() >= MAX_VOCAB_CACHE_ENTRIES {
            map.clear();
        }
        map.entry(h).or_default().push(Arc::clone(built));
    }
}

fn get_or_build_vocab_index(tokens: &[String]) -> Result<Arc<VocabIndex>, String> {
    let h = hash_vocab_tokens(tokens);
    let find_cached = |map: &HashMap<u64, Vec<Arc<VocabIndex>>>| -> Option<Arc<VocabIndex>> {
        map.get(&h).and_then(|bucket| {
            bucket
                .iter()
                .find(|v| vocab_index_matches(v, tokens))
                .cloned()
        })
    };
    if let Some(hit) = with_vocab_index_cache(|map| find_cached(map)) {
        return Ok(hit);
    }

    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let built = VocabIndex::from_tokens(&refs)?;
    with_vocab_index_cache(|map| {
        insert_bounded_cache_entry(map, h, &built, |v| vocab_index_matches(v, tokens));
    });
    Ok(built)
}

fn get_or_build_vocab_meta(tokens: &[String]) -> Arc<VocabMeta> {
    let h = hash_vocab_tokens(tokens);
    let find_cached = |map: &HashMap<u64, Vec<Arc<VocabMeta>>>| -> Option<Arc<VocabMeta>> {
        map.get(&h).and_then(|bucket| {
            bucket
                .iter()
                .find(|v| vocab_meta_matches(v, tokens))
                .cloned()
        })
    };
    if let Some(hit) = with_vocab_meta_cache(|map| find_cached(map)) {
        return hit;
    }

    let built = Arc::new(VocabMeta::from_tokens(tokens));
    with_vocab_meta_cache(|map| {
        insert_bounded_cache_entry(map, h, &built, |v| vocab_meta_matches(v, tokens));
    });
    built
}

unsafe fn read_f32_slice<'a>(ptr: *const f32, len: usize) -> Result<&'a [f32], String> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err("null f32 input pointer".to_string());
    }
    if !(ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
        return Err("unaligned f32 input pointer".to_string());
    }
    if len > (isize::MAX as usize) / std::mem::size_of::<f32>() {
        return Err("f32 slice byte length exceeds isize::MAX".to_string());
    }
    Ok(slice::from_raw_parts(ptr, len))
}

unsafe fn read_u8_mut_slice<'a>(ptr: *mut u8, len: usize) -> Result<&'a mut [u8], String> {
    if len == 0 {
        return Ok(&mut []);
    }
    if ptr.is_null() {
        return Err("null mutable output pointer".to_string());
    }
    if len > (isize::MAX as usize) / std::mem::size_of::<u8>() {
        return Err("mutable output byte length exceeds isize::MAX".to_string());
    }
    Ok(slice::from_raw_parts_mut(ptr, len))
}

// ---------------------------------------------------------------------------
// JSON DTOs for C-ABI Endpoints
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(default)]
struct FsaOptionsDto {
    strict: bool,
    #[serde(alias = "allowPercussionTab")]
    allow_percussion_tab: bool,
    #[serde(alias = "maxTupletDepth")]
    max_tuplet_depth: usize,
    #[serde(alias = "enforceDeclaredStaffCap")]
    enforce_declared_staff_cap: bool,
    #[serde(alias = "enforceChordOrder")]
    enforce_chord_order: bool,
    #[serde(alias = "allowLegacyHarm")]
    allow_legacy_harm: bool,
    #[serde(alias = "banV5TempoWords")]
    ban_v5_tempo_words: bool,
    #[serde(alias = "syntaxOnly")]
    syntax_only: bool,
    #[serde(alias = "pureCfgRational")]
    pure_cfg_rational: bool,
}

impl Default for FsaOptionsDto {
    fn default() -> Self {
        let d = FsaOptions::default();
        Self {
            strict: d.strict,
            allow_percussion_tab: d.allow_percussion_tab,
            max_tuplet_depth: d.max_tuplet_depth,
            enforce_declared_staff_cap: d.enforce_declared_staff_cap,
            enforce_chord_order: d.enforce_chord_order,
            allow_legacy_harm: d.allow_legacy_harm,
            ban_v5_tempo_words: d.ban_v5_tempo_words,
            syntax_only: d.syntax_only,
            pure_cfg_rational: d.pure_cfg_rational,
        }
    }
}

impl From<FsaOptionsDto> for FsaOptions {
    fn from(d: FsaOptionsDto) -> Self {
        Self {
            strict: d.strict,
            allow_percussion_tab: d.allow_percussion_tab,
            max_tuplet_depth: d.max_tuplet_depth,
            enforce_declared_staff_cap: d.enforce_declared_staff_cap,
            enforce_chord_order: d.enforce_chord_order,
            allow_legacy_harm: d.allow_legacy_harm,
            ban_v5_tempo_words: d.ban_v5_tempo_words,
            syntax_only: d.syntax_only,
            pure_cfg_rational: d.pure_cfg_rational,
        }
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct DecodeSelectOptionsDto {
    #[serde(alias = "textGateProb")]
    text_gate_prob: Option<f32>,
    #[serde(alias = "modeGateConfThresh")]
    mode_gate_conf_thresh: f32,
    #[serde(alias = "curLen")]
    cur_len: Option<usize>,
    #[serde(alias = "maxLen")]
    max_len: Option<usize>,
}

impl Default for DecodeSelectOptionsDto {
    fn default() -> Self {
        let d = DecodeSelectOptions::default();
        Self {
            text_gate_prob: d.text_gate_prob,
            mode_gate_conf_thresh: d.mode_gate_conf_thresh,
            cur_len: d.cur_len,
            max_len: d.max_len,
        }
    }
}

impl From<DecodeSelectOptionsDto> for DecodeSelectOptions {
    fn from(d: DecodeSelectOptionsDto) -> Self {
        Self {
            text_gate_prob: d.text_gate_prob,
            mode_gate_conf_thresh: d.mode_gate_conf_thresh,
            cur_len: d.cur_len,
            max_len: d.max_len,
        }
    }
}

#[derive(Deserialize)]
#[serde(default)]
struct SelectTokenStatsOptionsDto {
    #[serde(alias = "tLogit")]
    t_logit: f32,
    #[serde(alias = "collectCandDeltas")]
    collect_cand_deltas: bool,
}

impl Default for SelectTokenStatsOptionsDto {
    fn default() -> Self {
        let d = SelectTokenStatsOptions::default();
        Self {
            t_logit: d.t_logit,
            collect_cand_deltas: d.collect_cand_deltas,
        }
    }
}

impl From<SelectTokenStatsOptionsDto> for SelectTokenStatsOptions {
    fn from(d: SelectTokenStatsOptionsDto) -> Self {
        Self {
            t_logit: d.t_logit,
            collect_cand_deltas: d.collect_cand_deltas,
        }
    }
}

#[derive(Serialize)]
struct TokenUncertaintyStatDto {
    best_id: usize,
    second_id: Option<usize>,
    margin: f32,
    top1_logit: f32,
    second_logit: f32,
    entropy: f32,
    top1_prob: f32,
    top2_prob: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    cand_deltas: Option<Vec<f32>>,
}

#[derive(Serialize)]
struct FsaStateSummaryDto<'a> {
    mode: u8,
    header_open: bool,
    in_text_span: bool,
    in_staff_def: bool,
    has_open_tuplet: bool,
    harm_state: u8,
    tempo_substate: u8,
    after_final_bar: bool,
    can_emit_sys: bool,
    can_emit_eos: bool,
    broken: bool,
    pos: u32,
    sys_count: u32,
    bars_in_system: u32,
    staves_in_bar: u32,
    sys_note_count: u32,
    text_span_tokens: u32,
    consec_dir_spans: u32,
    active_staff_spanners: u16,
    open_slur_mask: u8,
    open_hairpin_mask: u8,
    active_text_tag: Option<&'a str>,
    cycle_forbidden: Option<&'a str>,
    last_legal_count: usize,
    had_zero_legal_continuations: bool,
}

#[derive(Deserialize)]
#[serde(default)]
struct EarlyEosRequestDto {
    #[serde(alias = "emittedSystems")]
    emitted_systems: usize,
    #[serde(alias = "expectedSysCount")]
    expected_sys_count: Option<f64>,
    #[serde(alias = "isNegativeControl")]
    is_negative_control: bool,
    #[serde(alias = "eosMinSysGap")]
    eos_min_sys_gap: i32,
    #[serde(alias = "nTokens")]
    n_tokens: Option<usize>,
    #[serde(alias = "safetyMaxTokens")]
    safety_max_tokens: Option<usize>,
    #[serde(alias = "endedWithFinalBar")]
    ended_with_final_bar: bool,
    tokens: Option<Vec<String>>,
    #[serde(alias = "expectedFromSysCountPred")]
    expected_from_sys_count_pred: bool,
    #[serde(alias = "eosMinTokensPerSys")]
    eos_min_tokens_per_sys: usize,
}

impl Default for EarlyEosRequestDto {
    fn default() -> Self {
        Self {
            emitted_systems: 0,
            expected_sys_count: None,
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

#[derive(Deserialize, Default)]
#[serde(default)]
struct RepetitionLoopRequestDto {
    tokens: Vec<u32>,
    vocab: Option<Vec<String>>,
    window: Option<usize>,
    repeats: Option<usize>,
    #[serde(alias = "knownStaffDefCount")]
    known_staff_def_count: Option<usize>,
    #[serde(alias = "expectedSysCount")]
    expected_sys_count: Option<f64>,
    #[serde(alias = "emittedSystems")]
    emitted_systems: Option<usize>,
    #[serde(alias = "allowRestLoopSysBreak")]
    allow_rest_loop_sys_break: Option<bool>,
    #[serde(alias = "maxWindow")]
    max_window: Option<usize>,
    #[serde(alias = "period1MinRun")]
    period1_min_run: Option<usize>,
}

#[derive(Deserialize)]
#[serde(default)]
struct BarRewindConfigDto {
    enabled: bool,
    #[serde(alias = "maxRewindsPerPage")]
    max_rewinds_per_page: usize,
    #[serde(alias = "maxLoopRewindsPerPage")]
    max_loop_rewinds_per_page: usize,
    #[serde(alias = "maxBarToks")]
    max_bar_toks: usize,
    #[serde(alias = "maxLpDrop")]
    max_lp_drop: f64,
    #[serde(alias = "barRestToPitchedMaxLpDrop")]
    bar_rest_to_pitched_max_lp_drop: f64,
    #[serde(alias = "registerJumpSemitones")]
    register_jump_semitones: i32,
    #[serde(alias = "maxConsecRestBars")]
    max_consec_rest_bars: usize,
}

impl Default for BarRewindConfigDto {
    fn default() -> Self {
        let d = BarRewindConfig::default();
        Self {
            enabled: d.enabled,
            max_rewinds_per_page: d.max_rewinds_per_page,
            max_loop_rewinds_per_page: d.max_loop_rewinds_per_page,
            max_bar_toks: d.max_bar_toks,
            max_lp_drop: d.max_lp_drop,
            bar_rest_to_pitched_max_lp_drop: d.bar_rest_to_pitched_max_lp_drop,
            register_jump_semitones: d.register_jump_semitones,
            max_consec_rest_bars: d.max_consec_rest_bars,
        }
    }
}

impl From<BarRewindConfigDto> for BarRewindConfig {
    fn from(d: BarRewindConfigDto) -> Self {
        Self {
            enabled: d.enabled,
            max_rewinds_per_page: d.max_rewinds_per_page,
            max_loop_rewinds_per_page: d.max_loop_rewinds_per_page,
            max_bar_toks: d.max_bar_toks,
            max_lp_drop: d.max_lp_drop,
            bar_rest_to_pitched_max_lp_drop: d.bar_rest_to_pitched_max_lp_drop,
            register_jump_semitones: d.register_jump_semitones,
            max_consec_rest_bars: d.max_consec_rest_bars,
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct BarErrorsDto {
    #[serde(alias = "meterErr")]
    meter_err: f64,
    #[serde(alias = "staffErr")]
    staff_err: f64,
    #[serde(alias = "maxRegJump")]
    max_reg_jump: f64,
    #[serde(alias = "nStaves")]
    n_staves: usize,
    #[serde(alias = "conflictingStaves")]
    conflicting_staves: BTreeSet<usize>,
}

impl From<BarErrorsDto> for BarErrors {
    fn from(d: BarErrorsDto) -> Self {
        Self {
            meter_err: d.meter_err,
            staff_err: d.staff_err,
            max_reg_jump: d.max_reg_jump,
            n_staves: d.n_staves,
            conflicting_staves: d.conflicting_staves,
        }
    }
}

#[derive(Deserialize)]
struct RewindCandidateDto {
    tokens: Vec<u32>,
    #[serde(alias = "rawLp")]
    raw_lp: f64,
    #[serde(default)]
    errs: BarErrorsDto,
}

#[derive(Deserialize)]
struct RewindGateRequestDto {
    #[serde(alias = "failedTokens")]
    failed_tokens: Vec<u32>,
    #[serde(alias = "failedRawLp")]
    failed_raw_lp: f64,
    #[serde(default, alias = "failedErrs")]
    failed_errs: BarErrorsDto,
    candidates: Vec<RewindCandidateDto>,
    #[serde(default, alias = "sysIdx")]
    sys_idx: usize,
    #[serde(default, alias = "barIdx")]
    bar_idx: usize,
    #[serde(default, alias = "totalBars")]
    total_bars: usize,
    vocab: Vec<String>,
    #[serde(default)]
    config: BarRewindConfigDto,
}

fn parse_decode_select_opts(opts_str: &str) -> Result<DecodeSelectOptions, String> {
    let trimmed = opts_str.trim();
    if trimmed.is_empty() {
        return Ok(DecodeSelectOptions::default());
    }
    let dto: DecodeSelectOptionsDto = serde_json::from_str(trimmed)
        .map_err(|e| format!("invalid DecodeSelectOptions JSON: {e}"))?;
    Ok(dto.into())
}

// ---------------------------------------------------------------------------
// FSA C-ABI Exports (`fsa_*`)
// ---------------------------------------------------------------------------

/// Create a new [`BekernFsa`] instance in the arena from a JSON string array
/// vocabulary and optional `FsaOptions` JSON.
/// Returns a non-zero generational `u32` handle on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn fsa_new(
    vocab_json_ptr: *const u8,
    vocab_json_len: usize,
    opts_json_ptr: *const u8,
    opts_json_len: usize,
) -> u32 {
    ffi_catch(0, || {
        let vocab_json = match read_utf8_arg(vocab_json_ptr, vocab_json_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        let opts_json = match read_utf8_arg(opts_json_ptr, opts_json_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        let tokens: Vec<String> = match serde_json::from_str(vocab_json) {
            Ok(v) => v,
            Err(e) => {
                set_error(format!("invalid vocab JSON: {e}"));
                return 0;
            }
        };
        let opts: FsaOptions = if opts_json.trim().is_empty() {
            FsaOptions::default()
        } else {
            match serde_json::from_str::<FsaOptionsDto>(opts_json) {
                Ok(d) => d.into(),
                Err(e) => {
                    set_error(format!("invalid FsaOptions JSON: {e}"));
                    return 0;
                }
            }
        };
        let vocab = match get_or_build_vocab_index(&tokens) {
            Ok(v) => v,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        let fsa = BekernFsa::new(vocab, opts);
        match with_fsa_arena(|arena| arena.insert(fsa)) {
            Ok(h) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                h
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Clone an existing [`BekernFsa`] handle, sharing its cached `Arc<VocabIndex>`.
/// Returns a new non-zero handle on success, or `0` on error.
#[no_mangle]
pub extern "C" fn fsa_clone(handle: u32) -> u32 {
    ffi_catch(0, || {
        match with_fsa_arena(|arena| arena.clone_handle(handle)) {
            Ok(h) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                h
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Reset an [`BekernFsa`] instance to its initial state.
/// Returns `1` on success, or `0` on invalid handle.
#[no_mangle]
pub extern "C" fn fsa_reset(handle: u32) -> u32 {
    ffi_catch(0, || {
        match with_fsa_arena(|arena| {
            arena.get_mut(handle).map(|fsa| {
                fsa.reset();
            })
        }) {
            Ok(()) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                1
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Reset the current system state of an [`BekernFsa`] instance.
/// Returns `1` on success, or `0` on invalid handle.
#[no_mangle]
pub extern "C" fn fsa_reset_system(handle: u32) -> u32 {
    ffi_catch(0, || {
        match with_fsa_arena(|arena| {
            arena.get_mut(handle).map(|fsa| {
                fsa.reset_system();
            })
        }) {
            Ok(()) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                1
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Free an [`BekernFsa`] handle from the arena.
/// Returns `1` on success, or `0` on invalid/stale handle.
#[no_mangle]
pub extern "C" fn fsa_free(handle: u32) -> u32 {
    ffi_catch(0, || match with_fsa_arena(|arena| arena.remove(handle)) {
        Ok(_) => {
            LAST_ERROR.with(|e| e.borrow_mut().clear());
            1
        }
        Err(e) => {
            set_error(e);
            0
        }
    })
}

/// Advance an [`BekernFsa`] by vocabulary token ID `tok_id`.
/// Returns `1` on success, or `0` on error (invalid handle or illegal token ID).
#[no_mangle]
pub extern "C" fn fsa_step(handle: u32, tok_id: u32) -> u32 {
    ffi_catch(0, || {
        match with_fsa_arena(|arena| arena.get_mut(handle)?.step_id(tok_id as usize)) {
            Ok(()) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                1
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Advance an [`BekernFsa`] by UTF-8 token string.
/// Returns `1` on success, or `0` on error.
///
/// # Safety
/// `tok_ptr` must be valid for `tok_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn fsa_step_token(handle: u32, tok_ptr: *const u8, tok_len: usize) -> u32 {
    ffi_catch(0, || {
        let tok = match read_utf8_arg(tok_ptr, tok_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        match with_fsa_arena(|arena| arena.get_mut(handle)?.step_token(tok)) {
            Ok(()) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                1
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Check whether `<eos>` is legal for the current FSA state.
/// Negative `cur_len` or `max_len` are treated as `None`.
/// Returns `1` if legal, `0` if illegal (or on invalid handle; inspect `wasm_error_len()`).
#[no_mangle]
pub extern "C" fn fsa_can_emit_eos(handle: u32, cur_len: i32, max_len: i32) -> u32 {
    ffi_catch(0, || {
        let cur = if cur_len < 0 {
            None
        } else {
            Some(cur_len as usize)
        };
        let max = if max_len < 0 {
            None
        } else {
            Some(max_len as usize)
        };
        match with_fsa_arena(|arena| arena.get(handle).map(|fsa| fsa.can_emit_eos(cur, max))) {
            Ok(allowed) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                u32::from(allowed)
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Check whether `<sys>` is legal for the current FSA state.
/// Returns `1` if legal, `0` if illegal (or on invalid handle).
#[no_mangle]
pub extern "C" fn fsa_can_emit_sys(handle: u32) -> u32 {
    ffi_catch(0, || {
        match with_fsa_arena(|arena| arena.get(handle).map(|fsa| fsa.can_emit_sys())) {
            Ok(allowed) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                u32::from(allowed)
            }
            Err(e) => {
                set_error(e);
                0
            }
        }
    })
}

/// Populate caller-allocated `out_mask[..out_mask_len]` with `1` for legal token IDs
/// and `0` otherwise.
/// Returns `1` if `<eos>` is legal, `0` if `<eos>` is illegal, or `-1` on error.
///
/// # Safety
/// `out_mask_ptr` must be valid for `out_mask_len` writable bytes and `opts_ptr`
/// for `opts_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn fsa_allow_mask(
    handle: u32,
    out_mask_ptr: *mut u8,
    out_mask_len: usize,
    opts_ptr: *const u8,
    opts_len: usize,
) -> i32 {
    ffi_catch(-1, || {
        if out_mask_len == 0 {
            set_error("out_mask_len must be > 0".to_string());
            return -1;
        }
        let out_mask = match read_u8_mut_slice(out_mask_ptr, out_mask_len) {
            Ok(m) => m,
            Err(e) => {
                set_error(e);
                return -1;
            }
        };
        let opts_str = match read_utf8_arg(opts_ptr, opts_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return -1;
            }
        };
        let opts = match parse_decode_select_opts(opts_str) {
            Ok(o) => o,
            Err(e) => {
                set_error(e);
                return -1;
            }
        };
        out_mask.fill(0);
        match with_fsa_arena(|arena| {
            arena
                .get(handle)
                .map(|fsa| fsa.allowed_mask_into(out_mask, &opts))
        }) {
            Ok(eos_ok) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                i32::from(eos_ok)
            }
            Err(e) => {
                set_error(e);
                -1
            }
        }
    })
}

/// Select the highest-scoring legal token ID from `logits[..logits_len]` under FSA + guards.
/// Returns the selected token ID (`>= 0`) on success, or `-1` on error.
///
/// # Safety
/// `logits_ptr` must be valid for `logits_len` `f32` elements and `opts_ptr` for
/// `opts_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn fsa_select_next_token(
    handle: u32,
    logits_ptr: *const f32,
    logits_len: usize,
    opts_ptr: *const u8,
    opts_len: usize,
) -> i32 {
    ffi_catch(-1, || {
        if logits_len == 0 {
            set_error("logits_len must be > 0".to_string());
            return -1;
        }
        let logits = match read_f32_slice(logits_ptr, logits_len) {
            Ok(l) => l,
            Err(e) => {
                set_error(e);
                return -1;
            }
        };
        let opts_str = match read_utf8_arg(opts_ptr, opts_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return -1;
            }
        };
        let opts = match parse_decode_select_opts(opts_str) {
            Ok(o) => o,
            Err(e) => {
                set_error(e);
                return -1;
            }
        };
        match with_fsa_arena(|arena| {
            arena
                .get(handle)
                .map(|fsa| fsa.select_next_token(logits, &opts))
        }) {
            Ok(tok_id) => match i32::try_from(tok_id) {
                Ok(id) => {
                    LAST_ERROR.with(|e| e.borrow_mut().clear());
                    id
                }
                Err(_) => {
                    set_error("selected token ID exceeds i32::MAX".to_string());
                    -1
                }
            },
            Err(e) => {
                set_error(e);
                -1
            }
        }
    })
}

#[inline]
fn clamp_finite_f32(v: f32, pos_inf: f32, neg_inf: f32, nan_val: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_nan() {
        nan_val
    } else if v.is_sign_positive() {
        pos_inf
    } else {
        neg_inf
    }
}

/// Select the highest-scoring legal token ID and write lazy-softmax
/// `TokenUncertaintyStat` JSON to `LAST_RESULT`.
/// Returns output JSON byte length on success, or `0` on error.
///
/// # Safety
/// `logits_ptr` must be valid for `logits_len` `f32` elements, and option pointers
/// for their respective UTF-8 byte lengths.
#[no_mangle]
pub unsafe extern "C" fn fsa_select_next_token_with_stats(
    handle: u32,
    logits_ptr: *const f32,
    logits_len: usize,
    opts_ptr: *const u8,
    opts_len: usize,
    stats_opts_ptr: *const u8,
    stats_opts_len: usize,
) -> usize {
    ffi_catch(0, || {
        if logits_len == 0 {
            return set_error("logits_len must be > 0".to_string());
        }
        let logits = match read_f32_slice(logits_ptr, logits_len) {
            Ok(l) => l,
            Err(e) => return set_error(e),
        };
        let opts_str = match read_utf8_arg(opts_ptr, opts_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let stats_opts_str = match read_utf8_arg(stats_opts_ptr, stats_opts_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let opts = match parse_decode_select_opts(opts_str) {
            Ok(o) => o,
            Err(e) => return set_error(e),
        };
        let stats_opts: SelectTokenStatsOptions = if stats_opts_str.trim().is_empty() {
            SelectTokenStatsOptions::default()
        } else {
            match serde_json::from_str::<SelectTokenStatsOptionsDto>(stats_opts_str) {
                Ok(d) => d.into(),
                Err(e) => return set_error(format!("invalid SelectTokenStatsOptions JSON: {e}")),
            }
        };
        let stat = match with_fsa_arena(|arena| {
            arena
                .get(handle)
                .map(|fsa| fsa.select_next_token_with_stats(logits, &opts, &stats_opts))
        }) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let dto = TokenUncertaintyStatDto {
            best_id: stat.best_id,
            second_id: stat.second_id,
            margin: clamp_finite_f32(stat.margin, 1e30, -1e30, 1e30),
            top1_logit: clamp_finite_f32(stat.top1_logit, 1e30, -1e30, -1e30),
            second_logit: clamp_finite_f32(stat.second_logit, 1e30, -1e30, -1e30),
            entropy: clamp_finite_f32(stat.entropy, 0.0, 0.0, 0.0),
            top1_prob: clamp_finite_f32(stat.top1_prob, 1.0, 0.0, 0.0),
            top2_prob: clamp_finite_f32(stat.top2_prob, 1.0, 0.0, 0.0),
            cand_deltas: stat.cand_deltas.map(|v| {
                v.into_iter()
                    .map(|d| clamp_finite_f32(d, 1e30, -1e30, 0.0))
                    .collect()
            }),
        };
        match serde_json::to_string(&dto) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize TokenUncertaintyStat: {e}")),
        }
    })
}

/// Query the current [`BekernFsa`] state.
/// If `out_summary_ptr` is non-null, writes `FsaStateSummary` into it.
/// Also writes a JSON summary to `LAST_RESULT` and returns its byte length,
/// or `0` on invalid handle.
///
/// # Safety
/// If `out_summary_ptr` is non-null, it must point to writable memory of at least
/// `size_of::<FsaStateSummary>()` bytes.
#[no_mangle]
pub unsafe extern "C" fn fsa_query_state(
    handle: u32,
    out_summary_ptr: *mut FsaStateSummary,
) -> usize {
    ffi_catch(0, || {
        let res = with_fsa_arena(|arena| {
            let fsa = arena.get(handle)?;
            let summary = fsa.state_summary();
            if !out_summary_ptr.is_null() {
                std::ptr::write_unaligned(out_summary_ptr, summary);
            }
            let dto = FsaStateSummaryDto {
                mode: summary.mode,
                header_open: summary.header_open != 0,
                in_text_span: summary.in_text_span != 0,
                in_staff_def: summary.in_staff_def != 0,
                has_open_tuplet: summary.has_open_tuplet != 0,
                harm_state: summary.harm_state,
                tempo_substate: summary.tempo_substate,
                after_final_bar: summary.after_final_bar != 0,
                can_emit_sys: summary.can_emit_sys != 0,
                can_emit_eos: summary.can_emit_eos != 0,
                broken: summary.broken != 0,
                pos: summary.pos,
                sys_count: summary.sys_count,
                bars_in_system: summary.bars_in_system,
                staves_in_bar: summary.staves_in_bar,
                sys_note_count: summary.sys_note_count,
                text_span_tokens: summary.text_span_tokens,
                consec_dir_spans: summary.consec_dir_spans,
                active_staff_spanners: summary.active_staff_spanners,
                open_slur_mask: summary.open_slur_mask,
                open_hairpin_mask: summary.open_hairpin_mask,
                active_text_tag: fsa.active_text_tag(),
                cycle_forbidden: fsa.cycle_forbidden(),
                last_legal_count: fsa.last_legal_count(),
                had_zero_legal_continuations: fsa.had_zero_legal_continuations(),
            };
            serde_json::to_string(&dto)
                .map_err(|e| format!("failed to serialize FsaStateSummary: {e}"))
        });
        match res {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(e),
        }
    })
}

/// Return the number of legal continuations observed in the most recent
/// `fsa_allow_mask`, `fsa_select_next_token`, or `fsa_select_next_token_with_stats` call
/// (`0` when the mask was empty or all legal logits were `-inf`/NaN).
/// Returns `-1` on invalid handle.
#[no_mangle]
pub extern "C" fn fsa_last_legal_count(handle: u32) -> i32 {
    ffi_catch(-1, || {
        match with_fsa_arena(|arena| arena.get(handle).map(|fsa| fsa.last_legal_count())) {
            Ok(cnt) => match i32::try_from(cnt) {
                Ok(v) => {
                    LAST_ERROR.with(|e| e.borrow_mut().clear());
                    v
                }
                Err(_) => {
                    set_error("last_legal_count exceeds i32::MAX".to_string());
                    -1
                }
            },
            Err(e) => {
                set_error(e);
                -1
            }
        }
    })
}

/// Return `1` if the most recent `fsa_allow_mask`, `fsa_select_next_token`, or
/// `fsa_select_next_token_with_stats` call observed zero legal continuations
/// (empty mask or all legal logits `-inf`/NaN), `0` otherwise, or `-1` on invalid handle.
#[no_mangle]
pub extern "C" fn fsa_had_zero_legal_continuations(handle: u32) -> i32 {
    ffi_catch(-1, || {
        match with_fsa_arena(|arena| {
            arena
                .get(handle)
                .map(|fsa| fsa.had_zero_legal_continuations())
        }) {
            Ok(had_zero) => {
                LAST_ERROR.with(|e| e.borrow_mut().clear());
                i32::from(had_zero)
            }
            Err(e) => {
                set_error(e);
                -1
            }
        }
    })
}

// ---------------------------------------------------------------------------
// OCR Metadata C-ABI Exports (`ocr_*`)
// ---------------------------------------------------------------------------

unsafe fn run_ocr_pred(
    text_ptr: *const u8,
    text_len: usize,
    pred: impl FnOnce(&str) -> bool,
) -> u32 {
    ffi_catch(0, || {
        let text = match read_utf8_arg(text_ptr, text_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        LAST_ERROR.with(|e| e.borrow_mut().clear());
        u32::from(pred(text))
    })
}

/// Sanitize raw OCR text and write UTF-8 result into `LAST_RESULT`.
/// Note: returns `0` both for empty sanitized output (`wasm_error_len() == 0`)
/// and for UTF-8/pointer error (`wasm_error_len() > 0`).
///
/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_sanitize_text(text_ptr: *const u8, text_len: usize) -> usize {
    ffi_catch(0, || {
        let text = match read_utf8_arg(text_ptr, text_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        set_result(ocr_metadata::sanitize_ocr_text(text).into_bytes())
    })
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_musical_tempo_marking(text_ptr: *const u8, text_len: usize) -> u32 {
    run_ocr_pred(text_ptr, text_len, ocr_metadata::is_musical_tempo_marking)
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_in_score_directive(text_ptr: *const u8, text_len: usize) -> u32 {
    run_ocr_pred(
        text_ptr,
        text_len,
        ocr_metadata::is_in_score_performance_directive,
    )
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_score_type_label(text_ptr: *const u8, text_len: usize) -> u32 {
    run_ocr_pred(text_ptr, text_len, ocr_metadata::is_score_type_label)
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_part_or_score_type_label(
    text_ptr: *const u8,
    text_len: usize,
) -> u32 {
    run_ocr_pred(
        text_ptr,
        text_len,
        ocr_metadata::is_part_or_score_type_label,
    )
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_grade_or_duration(text_ptr: *const u8, text_len: usize) -> u32 {
    run_ocr_pred(text_ptr, text_len, ocr_metadata::is_grade_or_duration_text)
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_copyright_text(text_ptr: *const u8, text_len: usize) -> u32 {
    run_ocr_pred(text_ptr, text_len, ocr_metadata::is_copyright_text)
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_by_composer(text_ptr: *const u8, text_len: usize) -> u32 {
    run_ocr_pred(text_ptr, text_len, ocr_metadata::is_by_composer)
}

/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_is_non_metadata_margin_noise(
    text_ptr: *const u8,
    text_len: usize,
) -> u32 {
    run_ocr_pred(
        text_ptr,
        text_len,
        ocr_metadata::is_non_metadata_margin_noise,
    )
}

/// Validate OCR text for a Layer-3 or metadata tag (`<harm>`, `<reh>`, `<part_name>`, etc.).
/// Returns `1` if valid, `0` if invalid or on UTF-8 error.
///
/// # Safety
/// Input pointers must be valid for their respective byte lengths.
#[no_mangle]
pub unsafe extern "C" fn ocr_validate_text_for_tag(
    tag_ptr: *const u8,
    tag_len: usize,
    text_ptr: *const u8,
    text_len: usize,
    fixed_geom: u32,
) -> u32 {
    ffi_catch(0, || {
        let tag = match read_utf8_arg(tag_ptr, tag_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        let text = match read_utf8_arg(text_ptr, text_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        LAST_ERROR.with(|e| e.borrow_mut().clear());
        u32::from(ocr_metadata::validate_ocr_text_for_tag_with_opts(
            tag,
            text,
            fixed_geom != 0,
        ))
    })
}

/// Split a multi-chord OCR text box into chord tokens, writing JSON (`null` or `[...]`)
/// into `LAST_RESULT`. Returns byte length on success, or `0` on error.
///
/// # Safety
/// `text_ptr` must be valid for `text_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_split_multi_chord_tokens(
    text_ptr: *const u8,
    text_len: usize,
    lenient: u32,
) -> usize {
    ffi_catch(0, || {
        let text = match read_utf8_arg(text_ptr, text_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let split = if lenient != 0 {
            ocr_metadata::split_multi_chord_tokens_lenient(text)
        } else {
            ocr_metadata::split_multi_chord_tokens(text)
        };
        match serde_json::to_string(&split) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize split_multi_chord_tokens: {e}")),
        }
    })
}

/// Extract page-level bibliographic & layout metadata from JSON request.
/// Returns output JSON byte length on success, or `0` on error.
///
/// # Safety
/// `req_ptr` must be valid for `req_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_extract_page_metadata_json(
    req_ptr: *const u8,
    req_len: usize,
) -> usize {
    ffi_catch(0, || {
        let req = match read_utf8_arg(req_ptr, req_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        match ocr_metadata::extract_page_metadata_json(req) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(e),
        }
    })
}

/// Merge an array of per-page metadata JSON objects into a score-level metadata JSON object.
/// Returns output JSON byte length on success, or `0` on error.
///
/// # Safety
/// `pages_ptr` must be valid for `pages_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn ocr_merge_page_metadata_json(
    pages_ptr: *const u8,
    pages_len: usize,
) -> usize {
    ffi_catch(0, || {
        let pages = match read_utf8_arg(pages_ptr, pages_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        match ocr_metadata::merge_page_metadata_json(pages) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(e),
        }
    })
}

/// Inject OCR metadata JSON into a MusicXML 3.1/4.0 document.
/// Returns updated MusicXML byte length on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective UTF-8 byte lengths.
#[no_mangle]
pub unsafe extern "C" fn ocr_inject_metadata_into_musicxml(
    xml_ptr: *const u8,
    xml_len: usize,
    meta_ptr: *const u8,
    meta_len: usize,
    overwrite: u32,
) -> usize {
    ffi_catch(0, || {
        let xml = match read_utf8_arg(xml_ptr, xml_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let meta = match read_utf8_arg(meta_ptr, meta_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        match ocr_metadata::inject_metadata_into_musicxml(xml, meta, overwrite != 0) {
            Ok(out) => set_result(out.into_bytes()),
            Err(e) => set_error(e),
        }
    })
}

// ---------------------------------------------------------------------------
// Sanitize & Token Class C-ABI Exports (`bekern_*`)
// ---------------------------------------------------------------------------

/// Classify a `bekern+` token into a `TC_*` bitmask (`crate::token_class`).
///
/// # Safety
/// `tok_ptr` must be valid for `tok_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn bekern_classify_token(tok_ptr: *const u8, tok_len: usize) -> u32 {
    ffi_catch(0, || {
        let tok = match read_utf8_arg(tok_ptr, tok_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        LAST_ERROR.with(|e| e.borrow_mut().clear());
        token_class::classify_bekern_token(tok)
    })
}

/// Sanitize a raw `bekern+` stream for compilation and write UTF-8 result into `LAST_RESULT`.
///
/// # Safety
/// `raw_ptr` must be valid for `raw_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn bekern_sanitize_for_compile(
    raw_ptr: *const u8,
    raw_len: usize,
    bekern_full: u32,
    preserve_sys_lyr_text: u32,
) -> usize {
    ffi_catch(0, || {
        let raw = match read_utf8_arg(raw_ptr, raw_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let out = sanitize::sanitize_bekern_for_compile(
            raw,
            bekern_full != 0,
            preserve_sys_lyr_text != 0,
        );
        set_result(out.into_bytes())
    })
}

/// Build ordered deduplicated fallback candidate `bekern+` strings as JSON array.
/// Returns output JSON byte length on success, or `0` on error.
///
/// # Safety
/// `raw_ptr` must be valid for `raw_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn bekern_build_compile_fallback_candidates_json(
    raw_ptr: *const u8,
    raw_len: usize,
    bekern_full: u32,
) -> usize {
    ffi_catch(0, || {
        let raw = match read_utf8_arg(raw_ptr, raw_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let cands = sanitize::build_compile_fallback_candidates(raw, bekern_full != 0);
        match serde_json::to_string(&cands) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize fallback candidates: {e}")),
        }
    })
}

/// Extract per-staff tail header state tokens from a `bekern+` page as a JSON string array.
/// Returns output JSON byte length on success, or `0` on error.
///
/// # Safety
/// `bekern_ptr` must be valid for `bekern_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn bekern_extract_page_tail_state_json(
    bekern_ptr: *const u8,
    bekern_len: usize,
) -> usize {
    ffi_catch(0, || {
        let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let tail = sanitize::extract_page_tail_state(bekern);
        match serde_json::to_string(&tail) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize page tail state: {e}")),
        }
    })
}

/// Apply cross-page header carryover using a JSON string array `prev_tail_json`
/// (empty/`"null"` treated as empty).
/// Returns updated `bekern+` UTF-8 byte length on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective UTF-8 byte lengths.
#[no_mangle]
pub unsafe extern "C" fn bekern_apply_cross_page_header_carryover(
    page_ptr: *const u8,
    page_len: usize,
    prev_tail_json_ptr: *const u8,
    prev_tail_json_len: usize,
) -> usize {
    ffi_catch(0, || {
        let page = match read_utf8_arg(page_ptr, page_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let tail_json = match read_utf8_arg(prev_tail_json_ptr, prev_tail_json_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let trimmed = tail_json.trim();
        let prev_tail: Vec<String> = if trimmed.is_empty() || trimmed == "null" {
            Vec::new()
        } else {
            match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => return set_error(format!("invalid prev_tail JSON array: {e}")),
            }
        };
        let refs: Vec<&str> = prev_tail.iter().map(String::as_str).collect();
        let out = sanitize::apply_cross_page_header_carryover(page, &refs);
        set_result(out.into_bytes())
    })
}

// ---------------------------------------------------------------------------
// Decode Guards & BarAnchorMonitor C-ABI Exports (`guard_*` / `monitor_*`)
// ---------------------------------------------------------------------------

/// Compute dynamic per-bar token budget. Non-positive `base_cap` or negative
/// `per_staff_extra` fall back to defaults (`64`, `28`). When `per_staff_extra == 0`
/// and `base_cap > 0`, returns `base_cap` as an explicit override.
#[no_mangle]
pub extern "C" fn guard_compute_dynamic_max_bar_toks(
    num_staves: u32,
    base_cap: i32,
    per_staff_extra: i32,
) -> u32 {
    ffi_catch(0, || {
        if per_staff_extra == 0 && base_cap > 0 {
            return compute_dynamic_max_bar_toks_with_override(
                num_staves as usize,
                Some(base_cap as usize),
            ) as u32;
        }
        let base = if base_cap > 0 {
            Some(base_cap as usize)
        } else {
            None
        };
        let extra = if per_staff_extra >= 0 {
            Some(per_staff_extra as usize)
        } else {
            None
        };
        compute_dynamic_max_bar_toks(num_staves as usize, base, extra) as u32
    })
}

/// Compute effective per-bar token budget scaling with staff count and dense system mode.
#[no_mangle]
pub extern "C" fn guard_effective_max_bar_toks(
    num_staves: u32,
    in_dense_system: u32,
    base_max_bar_toks: u32,
) -> u32 {
    ffi_catch(0, || {
        effective_max_bar_toks(
            num_staves as usize,
            in_dense_system != 0,
            base_max_bar_toks as usize,
        ) as u32
    })
}

/// Evaluate premature `<eos>` suppression from JSON parameters.
/// Returns `1` to suppress `<eos>`, `0` to allow `<eos>`, or `-1` on error.
///
/// # Safety
/// `req_ptr` must be valid for `req_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn guard_should_suppress_early_eos_json(
    req_ptr: *const u8,
    req_len: usize,
) -> i32 {
    ffi_catch(-1, || {
        let req_str = match read_utf8_arg(req_ptr, req_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return -1;
            }
        };
        let dto: EarlyEosRequestDto = match serde_json::from_str(req_str) {
            Ok(d) => d,
            Err(e) => {
                set_error(format!("invalid EarlyEosParams JSON: {e}"));
                return -1;
            }
        };
        let tok_refs: Option<Vec<&str>> = dto
            .tokens
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let params = EarlyEosParams {
            emitted_systems: dto.emitted_systems,
            expected_sys_count: dto.expected_sys_count,
            is_negative_control: dto.is_negative_control,
            eos_min_sys_gap: dto.eos_min_sys_gap,
            n_tokens: dto.n_tokens,
            safety_max_tokens: dto.safety_max_tokens,
            ended_with_final_bar: dto.ended_with_final_bar,
            tokens: tok_refs.as_deref(),
            expected_from_sys_count_pred: dto.expected_from_sys_count_pred,
            eos_min_tokens_per_sys: dto.eos_min_tokens_per_sys,
        };
        LAST_ERROR.with(|e| e.borrow_mut().clear());
        i32::from(should_suppress_early_eos(&params))
    })
}

/// Detect trailing token/bar repetition loops from JSON input.
/// Supports pure token-ID mode (`tokens`, optional `window`, `repeats`) as well as
/// vocabulary-aware mode (when `vocab` is supplied).
/// Returns output `RepetitionLoopResult` JSON byte length, or `0` on error.
///
/// # Safety
/// `req_ptr` must be valid for `req_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn guard_detect_repetition_loop_json(
    req_ptr: *const u8,
    req_len: usize,
) -> usize {
    ffi_catch(0, || {
        let req_str = match read_utf8_arg(req_ptr, req_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let dto: RepetitionLoopRequestDto = match serde_json::from_str(req_str) {
            Ok(d) => d,
            Err(e) => return set_error(format!("invalid RepetitionLoopRequest JSON: {e}")),
        };
        let res = if let Some(ref vocab) = dto.vocab.filter(|v| !v.is_empty()) {
            let meta = get_or_build_vocab_meta(vocab);
            let defaults = RepetitionLoopOptions::default();
            let opts = RepetitionLoopOptions {
                known_staff_def_count: dto.known_staff_def_count,
                expected_sys_count: dto.expected_sys_count,
                emitted_systems: dto.emitted_systems,
                allow_rest_loop_sys_break: dto
                    .allow_rest_loop_sys_break
                    .unwrap_or(defaults.allow_rest_loop_sys_break),
                max_window: dto.max_window.or(dto.window).unwrap_or(defaults.max_window),
                period1_min_run: dto.period1_min_run.unwrap_or(defaults.period1_min_run),
            };
            detect_repetition_loop_with_meta(&dto.tokens, &meta, &opts)
        } else {
            detect_repetition_loop(&dto.tokens, dto.window.or(dto.max_window), dto.repeats)
        };
        match serde_json::to_string(&res) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize RepetitionLoopResult: {e}")),
        }
    })
}

/// Evaluate candidate bar rollouts against the bar-KV rewind acceptance gate.
/// Returns output `RewindGateResult` JSON byte length, or `0` on error.
///
/// # Safety
/// `req_ptr` must be valid for `req_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn guard_evaluate_rewind_gate_json(
    req_ptr: *const u8,
    req_len: usize,
) -> usize {
    ffi_catch(0, || {
        let req_str = match read_utf8_arg(req_ptr, req_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let dto: RewindGateRequestDto = match serde_json::from_str(req_str) {
            Ok(d) => d,
            Err(e) => return set_error(format!("invalid RewindGateRequest JSON: {e}")),
        };
        let meta = get_or_build_vocab_meta(&dto.vocab);
        let cfg: BarRewindConfig = dto.config.into();
        let failed_errs: BarErrors = dto.failed_errs.into();
        let cands: Vec<RewindCandidate<'_>> = dto
            .candidates
            .iter()
            .map(|c| RewindCandidate {
                tokens: &c.tokens,
                raw_lp: c.raw_lp,
                errs: BarErrors {
                    meter_err: c.errs.meter_err,
                    staff_err: c.errs.staff_err,
                    max_reg_jump: c.errs.max_reg_jump,
                    n_staves: c.errs.n_staves,
                    conflicting_staves: c.errs.conflicting_staves.clone(),
                },
            })
            .collect();
        let input = RewindGateInput {
            failed_tokens: &dto.failed_tokens,
            failed_raw_lp: dto.failed_raw_lp,
            failed_errs: &failed_errs,
            candidates: &cands,
            sys_idx: dto.sys_idx,
            bar_idx: dto.bar_idx,
            total_bars: dto.total_bars,
        };
        let res = evaluate_rewind_gate(&input, &meta, &cfg);
        match serde_json::to_string(&res) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize RewindGateResult: {e}")),
        }
    })
}

/// Create a new [`BarAnchorMonitor`] in the monitor arena from a JSON string array
/// vocabulary and optional `BarRewindConfig` JSON.
/// Returns a non-zero generational `u32` handle on success, or `0` on error.
///
/// # Safety
/// Input pointers must be valid for their respective UTF-8 byte lengths.
#[no_mangle]
pub unsafe extern "C" fn monitor_new(
    vocab_json_ptr: *const u8,
    vocab_json_len: usize,
    cfg_json_ptr: *const u8,
    cfg_json_len: usize,
) -> u32 {
    ffi_catch(0, || {
        let vocab_json = match read_utf8_arg(vocab_json_ptr, vocab_json_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        let cfg_json = match read_utf8_arg(cfg_json_ptr, cfg_json_len) {
            Ok(s) => s,
            Err(e) => {
                set_error(e);
                return 0;
            }
        };
        let tokens: Vec<String> = match serde_json::from_str(vocab_json) {
            Ok(v) => v,
            Err(e) => {
                set_error(format!("invalid vocab JSON: {e}"));
                return 0;
            }
        };
        let cfg: BarRewindConfig = if cfg_json.trim().is_empty() {
            BarRewindConfig::default()
        } else {
            match serde_json::from_str::<BarRewindConfigDto>(cfg_json) {
                Ok(d) => d.into(),
                Err(e) => {
                    set_error(format!("invalid BarRewindConfig JSON: {e}"));
                    return 0;
                }
            }
        };
        let meta = get_or_build_vocab_meta(&tokens);
        let monitor = BarAnchorMonitor::new((*meta).clone(), cfg);
        let handle = with_monitor_arena(|arena| arena.insert(monitor));
        if handle == 0 {
            set_error("monitor arena capacity exhausted".to_string());
        } else {
            LAST_ERROR.with(|e| e.borrow_mut().clear());
        }
        handle
    })
}

/// Free a [`BarAnchorMonitor`] handle from the arena.
/// Returns `1` on success, or `0` on invalid/stale handle.
#[no_mangle]
pub extern "C" fn monitor_free(handle: u32) -> u32 {
    ffi_catch(0, || {
        let removed = with_monitor_arena(|arena| arena.remove(handle));
        if removed {
            LAST_ERROR.with(|e| e.borrow_mut().clear());
            1
        } else {
            set_error(format!("invalid or stale monitor handle {handle:#x}"));
            0
        }
    })
}

/// Reset a [`BarAnchorMonitor`] handle in-place, preserving its `VocabMeta` and `BarRewindConfig`.
/// Returns `1` on success, or `0` on invalid/stale handle.
#[no_mangle]
pub extern "C" fn monitor_reset(handle: u32) -> u32 {
    ffi_catch(0, || {
        let ok = with_monitor_arena(|arena| {
            if let Some(mon) = arena.get_mut(handle) {
                let fresh = BarAnchorMonitor::new(mon.meta.clone(), mon.cfg.clone());
                *mon = fresh;
                true
            } else {
                false
            }
        });
        if ok {
            LAST_ERROR.with(|e| e.borrow_mut().clear());
            1
        } else {
            set_error(format!("invalid or stale monitor handle {handle:#x}"));
            0
        }
    })
}

/// Advance a [`BarAnchorMonitor`] by one decoded token and write `MonitorStepResult` JSON
/// into `LAST_RESULT`. Negative `out_len` is treated as `None`.
/// Returns JSON byte length on success, or `0` on error.
#[no_mangle]
pub extern "C" fn monitor_step_json(
    handle: u32,
    tok_id: u32,
    kv_len: usize,
    out_len: i32,
    logprob: f64,
    margin: f64,
    second_id: i32,
) -> usize {
    ffi_catch(0, || {
        let out_len_opt = if out_len < 0 {
            None
        } else {
            Some(out_len as usize)
        };
        let step_res = with_monitor_arena(|arena| {
            arena
                .get_mut(handle)
                .map(|mon| mon.step(tok_id, kv_len, out_len_opt, logprob, margin, second_id))
        });
        let Some(res) = step_res else {
            return set_error(format!("invalid or stale monitor handle {handle:#x}"));
        };
        match serde_json::to_string(&res) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize MonitorStepResult: {e}")),
        }
    })
}

// ---------------------------------------------------------------------------
// OCR Regions & Page Geometry C-ABI Exports (`prose_*` / `geom_*`)
// ---------------------------------------------------------------------------

/// Decode `ProseLayoutHead` heatmap logits + box regressions into JSON `Vec<ProseRegion>`.
/// Returns JSON byte length on success, or `0` on error.
///
/// # Safety
/// `cls_logits_ptr` and `box_regs_ptr` must be valid for `cls_len` and `box_len`
/// `f32` elements respectively; `opts_ptr` must be valid for `opts_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn prose_decode_regions_json(
    cls_logits_ptr: *const f32,
    cls_len: usize,
    box_regs_ptr: *const f32,
    box_len: usize,
    num_classes: usize,
    grid_h: usize,
    grid_w: usize,
    opts_ptr: *const u8,
    opts_len: usize,
) -> usize {
    ffi_catch(0, || {
        let cls_logits = match read_f32_slice(cls_logits_ptr, cls_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let box_regs = match read_f32_slice(box_regs_ptr, box_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let opts_json = match read_utf8_arg(opts_ptr, opts_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        match ocr_regions::decode_prose_regions_json(
            cls_logits,
            box_regs,
            num_classes,
            grid_h,
            grid_w,
            opts_json,
        ) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(e),
        }
    })
}

/// Decode `ProseLayoutHead` heatmap logits, box regressions, and optional orientation
/// logits into JSON `Vec<ProseRegion>`.
/// Returns JSON byte length on success, or `0` on error.
///
/// # Safety
/// `cls_logits_ptr`, `box_regs_ptr`, and `orient_logits_ptr` must be valid for
/// `cls_len`, `box_len`, and `orient_len` `f32` elements respectively; `opts_ptr`
/// must be valid for `opts_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn prose_decode_regions_with_orient_json(
    cls_logits_ptr: *const f32,
    cls_len: usize,
    box_regs_ptr: *const f32,
    box_len: usize,
    orient_logits_ptr: *const f32,
    orient_len: usize,
    num_classes: usize,
    grid_h: usize,
    grid_w: usize,
    opts_ptr: *const u8,
    opts_len: usize,
) -> usize {
    ffi_catch(0, || {
        let cls_logits = match read_f32_slice(cls_logits_ptr, cls_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let box_regs = match read_f32_slice(box_regs_ptr, box_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let orient_logits = match read_f32_slice(orient_logits_ptr, orient_len) {
            Ok([]) => None,
            Ok(s) => Some(s),
            Err(e) => return set_error(e),
        };
        let opts_json = match read_utf8_arg(opts_ptr, opts_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        let trimmed = opts_json.trim();
        let opts: ocr_regions::DecodeProseOptions = if trimmed.is_empty() {
            ocr_regions::DecodeProseOptions::default()
        } else {
            match serde_json::from_str(trimmed) {
                Ok(o) => o,
                Err(e) => return set_error(format!("invalid DecodeProseOptions JSON: {e}")),
            }
        };
        if let Some(ref pct) = opts.per_class_thresh {
            if pct.len() != num_classes {
                return set_error(format!(
                    "Expected per_class_thresh of length {num_classes}, got {}",
                    pct.len()
                ));
            }
        }
        let regions = ocr_regions::decode_prose_heatmap_boxes_with_orient(
            cls_logits,
            box_regs,
            orient_logits,
            num_classes,
            grid_h,
            grid_w,
            &opts,
        );
        match serde_json::to_string(&regions) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(format!("failed to serialize ProseRegion JSON: {e}")),
        }
    })
}

/// Plan page geometry (Gear-1/Gear-2 trigger, Mode-A/Mode-B bands, tile grid) from
/// JSON [`geometry::PageGeometryRequest`].
/// Returns serialized [`geometry::PageGeometryPlan`] JSON byte length, or `0` on error.
///
/// # Safety
/// `req_ptr` must be valid for `req_len` UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn geom_plan_page_geometry_json(req_ptr: *const u8, req_len: usize) -> usize {
    ffi_catch(0, || {
        let req_json = match read_utf8_arg(req_ptr, req_len) {
            Ok(s) => s,
            Err(e) => return set_error(e),
        };
        match geometry::plan_page_geometry_json(req_json) {
            Ok(json) => set_result(json.into_bytes()),
            Err(e) => set_error(e),
        }
    })
}

/// Pointer to the most recent successful output buffer.
#[no_mangle]
pub extern "C" fn wasm_result_ptr() -> *const u8 {
    LAST_RESULT.with(|r| r.borrow().as_ptr())
}

/// Byte length of the most recent successful output buffer.
#[no_mangle]
pub extern "C" fn wasm_result_len() -> usize {
    LAST_RESULT.with(|r| r.borrow().len())
}

/// Pointer to the most recent UTF-8 error message.
#[no_mangle]
pub extern "C" fn wasm_error_ptr() -> *const u8 {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// Byte length of the most recent UTF-8 error message.
#[no_mangle]
pub extern "C" fn wasm_error_len() -> usize {
    LAST_ERROR.with(|e| e.borrow().len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{has_errors, validate_mscz, validate_musicxml};

    #[test]
    fn wasm_single_system_bekern_to_mscz_and_musicxml() {
        let bekern = "clef-G-2 key-1 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar half G 4 half C 5 bar-light-heavy";
        let mscz_bytes = compile_bekern_to_mscz(bekern, Some("Browser Test")).unwrap();
        let issues = validate_mscz(&mscz_bytes);
        assert!(!has_errors(&issues), "mscz validation errors: {issues:?}");

        let xml = compile_bekern_to_musicxml(bekern, Some("Browser Test")).unwrap();
        let xml_issues = validate_musicxml(&xml);
        assert!(
            !has_errors(&xml_issues),
            "musicxml validation errors: {xml_issues:?}"
        );
        assert!(xml.contains("Browser Test"));
    }

    #[test]
    fn wasm_multisystem_sys_stitch_dedups_courtesy_headers() {
        let bekern = "<bos> clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 <sys> clef-G-2 key+0 time-4-4 half G 4 half A 4 bar-light-heavy <eos>";
        let stitched = stitch_uni_bekern(bekern);
        assert_eq!(
            stitched,
            "clef-G-2 key+0 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar <sys> half G 4 half A 4 bar-light-heavy"
        );
        let mscz_bytes = compile_bekern_to_mscz(bekern, None).unwrap();
        assert!(!has_errors(&validate_mscz(&mscz_bytes)));
    }

    #[test]
    fn wasm_empty_input_reports_error() {
        let err = compile_bekern_to_mscz("   <bos> <eos>  ", None).unwrap_err();
        assert!(err.contains("empty"));
    }

    #[test]
    fn wasm_stitch_pages_bekern_compiles_multipage_score() {
        let p1 = "<bos> clef-G-2 key-1 time-3-4 quarter F 4 half A 4 bar <eos>";
        let p2 = "<bos> clef-G-2 key-1 quarter C 5 half F 5 bar-light-heavy <eos>";
        let joined = format!("{p1}\n{p2}");
        let len = unsafe { stitch_pages_bekern(joined.as_ptr(), joined.len()) };
        assert!(len > 0);
        let stitched = unsafe {
            let slice = slice::from_raw_parts(wasm_result_ptr(), wasm_result_len());
            std::str::from_utf8(slice).unwrap().to_string()
        };
        assert_eq!(
            stitched,
            "clef-G-2 key-1 time-3-4 quarter F 4 half A 4 bar <page> clef-G-2 key-1 time-3-4 quarter C 5 half F 5 bar-light-heavy"
        );
        let mscz_bytes = compile_bekern_to_mscz(&stitched, Some("Two-Page Waltz")).unwrap();
        assert!(!has_errors(&validate_mscz(&mscz_bytes)));
    }

    #[test]
    fn wasm_fused_bekern_to_mscz_and_musicxml_framing() {
        let bekern = "clef-G-2 key-1 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar half G 4 half C 5 bar-light-heavy";
        let title = "Fused Test";
        let total_len = unsafe {
            bekern_to_mscz_and_musicxml(bekern.as_ptr(), bekern.len(), title.as_ptr(), title.len())
        };
        assert!(total_len > 4);
        let framed =
            unsafe { slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec() };
        assert_eq!(framed.len(), total_len);
        let mscz_len = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        assert!(mscz_len > 0 && 4 + mscz_len < framed.len());
        let mscz_bytes = &framed[4..4 + mscz_len];
        let xml = std::str::from_utf8(&framed[4 + mscz_len..]).unwrap();

        assert!(!has_errors(&validate_mscz(mscz_bytes)));
        assert!(!has_errors(&validate_musicxml(xml)));
        assert_eq!(
            mscz_bytes,
            compile_bekern_to_mscz(bekern, Some(title)).unwrap()
        );
        assert_eq!(
            xml,
            compile_bekern_to_musicxml(bekern, Some(title)).unwrap()
        );
    }

    #[test]
    fn wasm_validate_bekern_syntax_accepts_valid_and_rejects_malformed() {
        let valid = "clef-G-2 key+0 time-4-4 quarter C 4 half D 4 quarter E 4 bar-light-heavy";
        let ok = unsafe { validate_bekern_syntax(valid.as_ptr(), valid.len()) };
        assert_eq!(ok, 1);
        assert_eq!(wasm_error_len(), 0);

        let bad = "clef-G-2 key+0 time-4-4 F quarter C 4 bar";
        let err = unsafe { validate_bekern_syntax(bad.as_ptr(), bad.len()) };
        assert_eq!(err, 0);
        let msg = unsafe {
            let s = slice::from_raw_parts(wasm_error_ptr(), wasm_error_len());
            std::str::from_utf8(s).unwrap().to_string()
        };
        assert!(msg.contains("unexpected token"), "got: {msg}");
    }

    #[test]
    fn wasm_bekern_to_mscz_with_meta_resolves_transposition_and_concert_hint() {
        let bekern = "clef-G-2 key+1 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar-light-heavy";
        let mscz_tr =
            compile_bekern_to_mscz_with_meta(bekern, Some("Alto Solo"), Some("Alto Sax 1"), None)
                .unwrap();
        let contents_tr = crate::read_mscz(&mscz_tr).unwrap();
        assert!(contents_tr.mscx.contains("<shortName>A. Sax.</shortName>"));
        assert!(contents_tr
            .mscx
            .contains("<transposeDiatonic>-5</transposeDiatonic>"));
        assert!(contents_tr
            .mscx
            .contains("<transposeChromatic>-9</transposeChromatic>"));
        assert!(contents_tr.mscx.contains("<program value=\"65\"/>"));

        let mscz_c = compile_bekern_to_mscz_with_meta(
            bekern,
            Some("Alto Concert"),
            Some("Alto Sax 1"),
            Some("Concert Pitch"),
        )
        .unwrap();
        let contents_c = crate::read_mscz(&mscz_c).unwrap();
        assert!(contents_c.mscx.contains("<shortName>A. Sax.</shortName>"));
        assert!(!contents_c.mscx.contains("<transposeChromatic>"));
    }

    #[test]
    fn wasm_stitch_uni_bekern_per_staff_keys_and_bekern_full_headers() {
        let raw = "<bos> <schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <staff> voice-1 whole D 4 bar <sys> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole E 5 <staff> voice-1 whole F 4 bar-light-heavy <eos>";
        let stitched = stitch_uni_bekern(raw);
        // Courtesy structural headers, per-staff keys, and opening transpose on system 2 are deduplicated.
        assert_eq!(
            stitched.matches("<group>").count(),
            1,
            "stitched: {stitched}"
        );
        assert_eq!(
            stitched.matches("<part>").count(),
            2,
            "stitched: {stitched}"
        );
        assert_eq!(stitched.matches("key+0").count(), 1, "stitched: {stitched}");
        assert_eq!(stitched.matches("key+2").count(), 1, "stitched: {stitched}");
        assert_eq!(
            stitched.matches("<transpose>").count(),
            1,
            "stitched: {stitched}"
        );
        let (mscz, xml) = compile_bekern_to_mscz_and_musicxml(raw, Some("Full Multi")).unwrap();
        assert!(!has_errors(&validate_mscz(&mscz)));
        assert!(!has_errors(&validate_musicxml(&xml)));
    }

    #[test]
    fn wasm_schema_full_never_injects_transpose_from_ocr_part_name() {
        // Concert-pitch Clarinet without <transpose> in <schema:full> must keep written pitch
        let clarinet_concert = "<schema:full> <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 voice-1 whole C 5 bar-light-heavy";
        let (_mscz, xml) =
            compile_bekern_to_mscz_and_musicxml(clarinet_concert, Some("Concert Clarinet"))
                .unwrap();
        assert!(!xml.contains("<transpose>"), "unexpected transpose in: {xml}");
        assert!(xml.contains("<instrument-sound>"));

        // Explicit <transpose> from OMR on P1 + mislabeled P2 must preserve P1 and never fabricate P2 transpose
        let weber_like = "<schema:full> <part> <part_name> Bb Clarinet </text_span> <staff-def> clef-G-2 key+0 time-4-4 <transpose> -1 -2 <part> <part_name> Bb Clarinet </text_span> <staff-def> clef-G-2 key-2 time-4-4 voice-1 whole C 5 <staff> voice-1 whole F 4 bar-light-heavy";
        let (_mscz2, xml2, _meta2) = compile_bekern_to_mscz_and_musicxml_with_metadata_v2(
            weber_like,
            &ScoreMetadata::default(),
            true,
        )
        .unwrap();
        assert_eq!(xml2.matches("<transpose>").count(), 1, "xml2:\n{xml2}");
    }

    #[test]
    fn wasm_empty_zero_note_score_compiles_to_valid_mscz_and_musicxml() {
        let bekern = "clef-G-2 key+0 time-4-4";
        let mscz = compile_bekern_to_mscz(bekern, Some("Abstained")).unwrap();
        let contents = crate::read_mscz(&mscz).unwrap();
        assert!(contents.mscx.contains("<museScore"));
        assert!(contents
            .mscx
            .contains("<metaTag name=\"workTitle\">Abstained</metaTag>"));
        let mscz_meta =
            compile_bekern_to_mscz_with_meta(bekern, Some("Abstained"), None, None).unwrap();
        assert_eq!(crate::read_mscz(&mscz_meta).unwrap().mscx, contents.mscx);
        let (mscz_f, xml_f) =
            compile_bekern_to_mscz_and_musicxml(bekern, Some("Abstained")).unwrap();
        assert_eq!(crate::read_mscz(&mscz_f).unwrap().mscx, contents.mscx);
        assert!(xml_f.contains("<work-title>Abstained</work-title>"));
        assert!(validate_bekern_syntax_str(bekern).is_ok());
    }

    #[test]
    fn wasm_stitch_bar_rest_repeat_left_and_text_span_guards() {
        // 1. bar-rest and bar-repeat-left are not closing barlines:
        //    - system ending in bar-rest gets a `bar` inserted before next system
        //    - bar-rest on staff 1 does not reset body_staff to 0
        let raw_bar = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 voice-1 whole C 5 <staff> bar-rest clef-G-2 <sys> clef-G-2 key+0 clef-G-2 key+0 voice-1 whole D 5 <staff> voice-1 whole E 4 bar-light-heavy";
        let stitched_bar = stitch_uni_bekern(raw_bar);
        assert!(
            stitched_bar.contains("bar-rest clef-G-2 bar "),
            "expected bar inserted after system not ending in closing barline: {stitched_bar}"
        );
        // Staff 1 changed to clef-G-2 in system 1, so system 2's courtesy clef-G-2 clef-G-2 is deduplicated.
        assert_eq!(
            stitched_bar.matches("clef-G-2").count(),
            2,
            "staff 1 clef change after bar-rest should be tracked on staff 1: {stitched_bar}"
        );

        let raw_rep = "clef-G-2 key+0 time-4-4 bar-repeat-left <sys> clef-G-2 key+0 whole C 4 bar-light-heavy";
        let stitched_rep = stitch_uni_bekern(raw_rep);
        assert!(
            stitched_rep.contains("bar-repeat-left bar "),
            "bar-repeat-left must not suppress inter-system bar: {stitched_rep}"
        );

        // 2. Layer-3 text spans with words like `keyboard`, `key+5`, `clef-F-4`, `time-3-4`
        //    are emitted verbatim and do not corrupt active header tracking.
        let raw_txt = "clef-G-2 key+0 time-4-4 whole C 4 <dir> key+5 clef-F-4 time-3-4 </text_span> <sys_lyr> @0 keyboard </text_span> bar <sys> clef-G-2 key+0 time-4-4 whole D 4 bar-light-heavy";
        let stitched_txt = stitch_uni_bekern(raw_txt);
        assert!(
            stitched_txt.contains("<dir> key+5 clef-F-4 time-3-4 </text_span>"),
            "text span must be emitted verbatim: {stitched_txt}"
        );
        assert!(
            stitched_txt.contains("<sys_lyr> @0 keyboard </text_span>"),
            "lyric span must be emitted verbatim: {stitched_txt}"
        );
        // System 2's courtesy header (clef-G-2 key+0 time-4-4) must still be deduplicated.
        assert_eq!(
            stitched_txt.matches("key+0").count(),
            1,
            "text span corrupted active_keys: {stitched_txt}"
        );
        assert_eq!(
            stitched_txt.matches("time-4-4").count(),
            1,
            "text span corrupted active_time: {stitched_txt}"
        );

        // 3. English word `bar` inside a Layer-3 text span must not prematurely break out.
        let raw_word_bar = "clef-G-2 key+0 time-4-4 whole C 4 <dir> @0 next bar key+5 </text_span> bar <sys> clef-G-2 key+0 time-4-4 whole D 4 bar-light-heavy";
        let stitched_word_bar = stitch_uni_bekern(raw_word_bar);
        assert!(
            stitched_word_bar.contains("<dir> @0 next bar key+5 </text_span>"),
            "text span containing `bar` must be emitted verbatim: {stitched_word_bar}"
        );
        assert_eq!(
            stitched_word_bar.matches("key+0").count(),
            1,
            "word `bar` inside text span prematurely broke out and corrupted active_keys: {stitched_word_bar}"
        );
    }

    #[test]
    fn compile_musicxml_to_mscz_packs_multipart_with_piano() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Combined</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Vocal</part-name></score-part>
    <score-part id="P2"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>480</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1920</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>480</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>1920</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>1920</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1920</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"#;
        let bytes = compile_musicxml_to_mscz(xml, Some("My Combined Score"))
            .expect("compile_musicxml_to_mscz should succeed");
        assert!(
            bytes.len() > 100 && &bytes[0..2] == b"PK",
            "expected valid ZIP/.mscz"
        );
        let issues = crate::validate_mscz(&bytes);
        assert!(issues.is_empty(), "unexpected mscz issues: {issues:?}");
    }

    #[test]
    fn compile_bekern_lenient_recovers_orphan_accidental() {
        // Strict compile rejects stray `a-1` before a note; lenient skips it cleanly.
        let bekern = "clef-G-2 key+0 time-4-4 a-1 quarter C 4 half D 4 quarter E 4 bar-light-heavy";
        assert!(
            compile_bekern_to_mscz_and_musicxml(bekern, Some("Strict")).is_err(),
            "strict compile should reject stray a-1"
        );
        let (mscz, xml) = compile_bekern_to_mscz_and_musicxml_lenient(bekern, Some("Lenient"))
            .expect("lenient compile should succeed");
        assert!(mscz.len() > 100 && &mscz[0..2] == b"PK");
        assert!(xml.contains("<step>C</step>"));
    }

    #[test]
    fn wasm_stitch_uni_bekern_preserves_page_and_sys_boundaries() {
        let raw = "<bos> clef-G-2 key+0 time-4-4 whole C 4 bar <sys> clef-G-2 key+0 whole D 4 bar <page> clef-G-2 key+0 time-4-4 whole E 4 bar-light-heavy <eos>";
        let stitched = stitch_uni_bekern(raw);
        assert_eq!(
            stitched,
            "clef-G-2 key+0 time-4-4 whole C 4 bar <sys> whole D 4 bar <page> whole E 4 bar-light-heavy"
        );
        let (mscz_bytes, xml) = compile_bekern_to_mscz_and_musicxml(raw, Some("Page Break Test"))
            .expect("compile_bekern_to_mscz_and_musicxml");
        let contents = crate::read_mscz(&mscz_bytes).expect("read_mscz");
        assert!(contents.mscx.contains("<subtype>line</subtype>"));
        assert!(contents.mscx.contains("<subtype>page</subtype>"));
        assert!(xml.contains("<print new-system=\"yes\"/>"));
        assert!(xml.contains("<print new-page=\"yes\"/>"));
    }

    #[test]
    fn wasm_with_metadata_kv_emits_all_fields_in_mscz_and_musicxml() {
        let bekern = "clef-G-2 key+0 time-4-4 whole C 4 bar-light-heavy";
        let kv = concat!(
            "title=Autumn Leaves & <Stars>\n",
            "subtitle=Op. 12 \"Nocturne\"\n",
            "composer=J. Doe\n",
            "lyricist=A. Poet\n",
            "arranger=B. Arranger\n",
            "copyright=© 2026 Public Domain\n",
            "page_number=7\n",
        );
        let framed_len = unsafe {
            bekern_to_mscz_and_musicxml_with_metadata(
                bekern.as_ptr(),
                bekern.len(),
                kv.as_ptr(),
                kv.len(),
                1,
            )
        };
        assert!(framed_len > 4);
        let framed =
            unsafe { std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec() };
        let mscz_len = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        let mscz_bytes = &framed[4..4 + mscz_len];
        let xml = std::str::from_utf8(&framed[4 + mscz_len..]).expect("utf-8 musicxml");

        assert!(xml.contains("<work-title>Autumn Leaves &amp; &lt;Stars&gt;</work-title>"));
        assert!(xml.contains("<movement-title>Autumn Leaves &amp; &lt;Stars&gt;</movement-title>"));
        assert!(xml.contains("<creator type=\"composer\">J. Doe</creator>"));
        assert!(xml.contains("<creator type=\"lyricist\">A. Poet</creator>"));
        assert!(xml.contains("<creator type=\"arranger\">B. Arranger</creator>"));
        assert!(xml.contains("<rights>© 2026 Public Domain</rights>"));
        assert!(xml.contains("<credit-type>subtitle</credit-type>"));
        assert!(xml.contains("<credit-words>Op. 12 &quot;Nocturne&quot;</credit-words>"));
        assert!(xml.contains("<credit-type>page number</credit-type>"));
        assert!(xml.contains("<credit-words>7</credit-words>"));

        let contents = crate::read_mscz(mscz_bytes).expect("read_mscz");
        assert!(contents
            .mscx
            .contains("<metaTag name=\"workTitle\">Autumn Leaves &amp; &lt;Stars&gt;</metaTag>"));
        assert!(contents
            .mscx
            .contains("<metaTag name=\"subtitle\">Op. 12 &quot;Nocturne&quot;</metaTag>"));
        assert!(contents
            .mscx
            .contains("<metaTag name=\"composer\">J. Doe</metaTag>"));
        assert!(contents
            .mscx
            .contains("<metaTag name=\"lyricist\">A. Poet</metaTag>"));
        assert!(contents
            .mscx
            .contains("<metaTag name=\"arranger\">B. Arranger</metaTag>"));
        assert!(contents
            .mscx
            .contains("<metaTag name=\"copyright\">© 2026 Public Domain</metaTag>"));
        assert!(contents
            .mscx
            .contains("<metaTag name=\"pageNumber\">7</metaTag>"));
        assert!(contents.mscx.contains("<oddFooterC>$C</oddFooterC>"));
        assert!(contents
            .mscx
            .contains("<pageNumberOffset>6</pageNumberOffset>"));
        wasm_clear();
    }

    #[test]
    fn wasm_with_metadata_v2_frames_mscz_xml_and_measure_map() {
        let bekern = concat!(
            "<schema:full> <score_meta> title </score_meta> <sys> ",
            "<part> <part_name> Piano </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 ",
            "<staff-def> lines-5 clef-F-4 key+0 time-4-4 ",
            "<part> <part_name> Trumpet </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 ",
            "voice-1 quarter C 5 <staff> voice-1 quarter C 3 <staff> voice-1 quarter G 4 bar ",
            "voice-1 whole D 5 <staff> voice-1 whole D 3 <staff> voice-1 whole A 4 bar ",
            "<multirest> multirest-4 bar ",
            "voice-1 whole E 5 <staff> voice-1 whole E 3 <staff> voice-1 whole B 4 bar-light-heavy"
        );
        let kv = "title=V2 Map Test\n";
        let framed_len = unsafe {
            bekern_to_mscz_and_musicxml_with_metadata_v2(
                bekern.as_ptr(),
                bekern.len(),
                kv.as_ptr(),
                kv.len(),
                1,
            )
        };
        assert!(framed_len > 8);
        let framed =
            unsafe { std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec() };
        assert_eq!(framed.len(), framed_len);
        let mscz_len = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        let xml_len = u32::from_le_bytes([framed[4], framed[5], framed[6], framed[7]]) as usize;
        assert!(8 + mscz_len + xml_len < framed.len());

        let mscz_bytes = &framed[8..8 + mscz_len];
        let xml = std::str::from_utf8(&framed[8 + mscz_len..8 + mscz_len + xml_len])
            .expect("utf-8 musicxml");
        let meta_json =
            std::str::from_utf8(&framed[8 + mscz_len + xml_len..]).expect("utf-8 meta json");

        assert!(!has_errors(&validate_mscz(mscz_bytes)));
        assert!(!has_errors(&validate_musicxml(xml)));
        let contents = crate::read_mscz(mscz_bytes).expect("read_mscz");
        assert!(!contents.mscx.contains("<StaffText>"));
        assert!(!contents.mscx.contains("<color "));

        let (mscz_v1, xml_v1) = compile_bekern_to_mscz_and_musicxml_with_metadata(
            bekern,
            &ScoreMetadata::from_kv_lines(kv),
            true,
        )
        .expect("v1 compile");
        assert_eq!(mscz_bytes, mscz_v1.as_slice());
        assert_eq!(xml, xml_v1);

        let meta: serde_json::Value = serde_json::from_str(meta_json).expect("valid meta json");
        assert_eq!(meta["used_lenient"], true);
        assert_eq!(meta["staff_to_xml_part"], serde_json::json!([0, 0, 1]));
        let map = meta["measure_index_map"]
            .as_array()
            .expect("measure_index_map array");
        assert_eq!(map.len(), 12, "4 bars * 3 staves = 12 entries: {map:?}");
        // Leading empty `<sys>` after `<schema:full> <score_meta>...</score_meta>` must stay sys=1.
        assert_eq!(map[0]["sys"], 1);
        assert_eq!(map[0]["bar"], 1);
        assert_eq!(map[0]["bekern_bar_index"], 0);
        assert_eq!(map[0]["measure_list_index"], 0);
        assert_eq!(map[0]["xml_measure_1based"], 1);
        // Bar 3 is multirest-4 starting at measure_list_index=2; bar 4 jumps to slot 6!
        let bar3: Vec<_> = map.iter().filter(|e| e["bekern_bar_index"] == 2).collect();
        assert_eq!(bar3.len(), 3);
        assert!(bar3
            .iter()
            .all(|e| e["measure_list_index"] == 2 && e["xml_measure_1based"] == 3));
        let bar4: Vec<_> = map.iter().filter(|e| e["bekern_bar_index"] == 3).collect();
        assert_eq!(bar4.len(), 3);
        assert!(bar4
            .iter()
            .all(|e| e["measure_list_index"] == 6 && e["xml_measure_1based"] == 7));
        wasm_clear();
    }

    #[test]
    fn wasm_with_metadata_v2_strict_and_empty_score() {
        let bekern = "clef-G-2 key+0 time-4-4 whole C 4 bar-light-heavy";
        let framed_len = unsafe {
            bekern_to_mscz_and_musicxml_with_metadata_v2(
                bekern.as_ptr(),
                bekern.len(),
                std::ptr::null(),
                0,
                0,
            )
        };
        assert!(framed_len > 8);
        let framed =
            unsafe { std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec() };
        let mscz_len = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        let xml_len = u32::from_le_bytes([framed[4], framed[5], framed[6], framed[7]]) as usize;
        let meta_json = std::str::from_utf8(&framed[8 + mscz_len + xml_len..]).unwrap();
        let meta: serde_json::Value = serde_json::from_str(meta_json).unwrap();
        assert_eq!(meta["used_lenient"], false);
        assert_eq!(meta["staff_to_xml_part"], serde_json::json!([0]));
        assert_eq!(meta["measure_index_map"].as_array().unwrap().len(), 1);

        let empty = "clef-G-2 key+0 time-4-4";
        let e_len = unsafe {
            bekern_to_mscz_and_musicxml_with_metadata_v2(
                empty.as_ptr(),
                empty.len(),
                std::ptr::null(),
                0,
                0,
            )
        };
        assert!(e_len > 8);
        let e_framed =
            unsafe { std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec() };
        let e_mscz =
            u32::from_le_bytes([e_framed[0], e_framed[1], e_framed[2], e_framed[3]]) as usize;
        let e_xml =
            u32::from_le_bytes([e_framed[4], e_framed[5], e_framed[6], e_framed[7]]) as usize;
        let e_meta: serde_json::Value =
            serde_json::from_str(std::str::from_utf8(&e_framed[8 + e_mscz + e_xml..]).unwrap())
                .unwrap();
        assert_eq!(e_meta["used_lenient"], false);
        assert_eq!(e_meta["staff_to_xml_part"], serde_json::json!([]));
        assert_eq!(e_meta["measure_index_map"], serde_json::json!([]));
        wasm_clear();
    }

    #[test]
    fn musicxml_to_mscz_annotated_expands_multistaff_and_keeps_default_clean() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>MultiStaff Overlay</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
    <score-part id="P2"><part-name>Trumpet</part-name></score-part>
  </part-list>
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
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>960</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <note><rest/><duration>960</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>1920</duration></backup>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>480</duration><voice>2</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>480</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1920</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>1920</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>1920</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>1920</duration><voice>5</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>480</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1920</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>1920</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;

        // 1. Default compile_musicxml_to_mscz MUST be 100% unannotated.
        let clean_bytes = compile_musicxml_to_mscz(xml, Some("Clean")).expect("clean compile");
        let clean_mscx = crate::read_mscz(&clean_bytes).expect("read clean").mscx;
        assert!(!clean_mscx.contains("<color "));
        assert!(!clean_mscx.contains("<StaffText>"));
        assert!(!has_errors(&validate_mscz(&clean_bytes)));

        // 2. Empty overlay_json via C-ABI also stays 100% unannotated.
        let meta_kv = "title=Meta Override\ncomposer=Test\n";
        let empty_len = unsafe {
            musicxml_to_mscz_annotated(
                xml.as_ptr(),
                xml.len(),
                std::ptr::null(),
                0,
                meta_kv.as_ptr(),
                meta_kv.len(),
            )
        };
        assert!(empty_len > 0);
        let empty_bytes =
            unsafe { slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec() };
        let empty_mscx = crate::read_mscz(&empty_bytes).expect("read empty").mscx;
        assert!(!empty_mscx.contains("<color "));
        assert!(!empty_mscx.contains("<StaffText>"));
        assert!(empty_mscx.contains("<metaTag name=\"workTitle\">Meta Override</metaTag>"));
        assert!(empty_mscx.contains("<metaTag name=\"composer\">Test</metaTag>"));

        // 3. Annotated C-ABI: part_index=0 (Piano, 2 staves) m=0 amber, part_index=1 (Trumpet, 1 staff) m=1 red.
        let overlay_json = r#"{"annotations":[{"part_index":0,"measure_list_index":0,"level":"amber","note_hints":["C5","D5"]},{"part_index":1,"measure_list_index":1,"level":"red","label":"A4 / Bb4"}]}"#;
        let out_len = unsafe {
            musicxml_to_mscz_annotated(
                xml.as_ptr(),
                xml.len(),
                overlay_json.as_ptr(),
                overlay_json.len(),
                meta_kv.as_ptr(),
                meta_kv.len(),
            )
        };
        assert!(out_len > 0, "expected valid annotated mscz bytes");
        let ann_bytes =
            unsafe { slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec() };
        let issues = validate_mscz(&ann_bytes);
        assert!(
            !has_errors(&issues),
            "annotated mscz validation failed: {issues:?}"
        );

        let ann_mscx = crate::read_mscz(&ann_bytes).expect("read annotated").mscx;
        // Split top-level `<Score> ... <Staff id="1"> ... <Staff id="2"> ... <Staff id="3">`.
        let score_body = ann_mscx.split("<VBox>").nth(1).unwrap_or(&ann_mscx);
        let staff_chunks: Vec<&str> = ann_mscx.split("\n    <Staff id=\"").skip(1).collect();
        // Skip Part-definition `<Staff id="` (indented 6 spaces, not 4); take only Score's 4-space `<Staff id="`.
        assert_eq!(
            staff_chunks.len(),
            3,
            "expected 3 score staves (Piano RH, Piano LH, Trumpet): {score_body}"
        );
        let s1_measures: Vec<&str> = staff_chunks[0].split("<Measure>").skip(1).collect();
        let s2_measures: Vec<&str> = staff_chunks[1].split("<Measure>").skip(1).collect();
        let s3_measures: Vec<&str> = staff_chunks[2].split("<Measure>").skip(1).collect();
        assert_eq!(s1_measures.len(), 2);
        assert_eq!(s2_measures.len(), 2);
        assert_eq!(s3_measures.len(), 2);

        // Both Piano staves annotated amber in measure 0 only.
        assert!(s1_measures[0].contains("<color r=\"217\" g=\"119\" b=\"6\" a=\"255\"/>"));
        assert!(s1_measures[0].contains("<text>? C5 / D5</text>"));
        assert_eq!(s1_measures[0].matches("<StaffText>").count(), 1);
        assert!(!s1_measures[1].contains("<color "));
        assert!(!s1_measures[1].contains("<StaffText>"));

        assert!(s2_measures[0].contains("<color r=\"217\" g=\"119\" b=\"6\" a=\"255\"/>"));
        assert!(s2_measures[0].contains("<text>? C5 / D5</text>"));
        assert_eq!(s2_measures[0].matches("<StaffText>").count(), 1);
        assert!(!s2_measures[1].contains("<color "));
        assert!(!s2_measures[1].contains("<StaffText>"));

        // Hidden spacer rests in Piano RH m=0 must NOT have <color>.
        for rest_seg in s1_measures[0].split("<Rest>").skip(1) {
            let body = rest_seg.split("</Rest>").next().unwrap();
            if body.contains("<visible>0</visible>") {
                assert!(!body.contains("<color "), "hidden rest colored: {body}");
            } else {
                assert!(
                    body.contains("<color r=\"217\" g=\"119\" b=\"6\" a=\"255\"/>"),
                    "visible rest uncolored: {body}"
                );
            }
        }

        // Only Trumpet annotated red in measure 1 only.
        assert!(!s3_measures[0].contains("<color "));
        assert!(!s3_measures[0].contains("<StaffText>"));
        assert!(s3_measures[1].contains("<color r=\"234\" g=\"88\" b=\"12\" a=\"255\"/>"));
        assert!(s3_measures[1].contains("<text>? A4 / Bb4</text>"));
        assert_eq!(s3_measures[1].matches("<StaffText>").count(), 1);

        // 4. Invalid overlay JSON level reports error (returns 0).
        let bad_json = r#"[{"part_index":0,"measure_list_index":0,"level":"purple"}]"#;
        let bad_len = unsafe {
            musicxml_to_mscz_annotated(
                xml.as_ptr(),
                xml.len(),
                bad_json.as_ptr(),
                bad_json.len(),
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(bad_len, 0);
        let err_msg = unsafe {
            std::str::from_utf8(slice::from_raw_parts(wasm_error_ptr(), wasm_error_len()))
                .unwrap()
                .to_string()
        };
        assert!(
            err_msg.contains("unsupported level"),
            "unexpected error: {err_msg}"
        );
        wasm_clear();
    }

    #[test]
    fn fallback_expand_overlay_suppresses_mismatched_measure_counts() {
        let mk_part = |name: &str| crate::Part {
            name: name.to_string(),
            groups: Vec::new(),
            voices: vec![1],
            end_ticks: 3840,
            clef_sign: None,
            clef_line: None,
            clef_octave_change: None,
            key_fifths: None,
            measure_attrs: Vec::new(),
            full: None,
        };
        let parts = vec![mk_part("Flute"), mk_part("Horn")];
        let ov = crate::UncertaintyOverlay {
            annotations: vec![
                crate::MeasureUncertaintyAnnotation {
                    part_index: 0,
                    measure_list_index: 1,
                    level: "amber".to_string(),
                    label: None,
                    note_hints: vec!["C5".to_string()],
                },
                crate::MeasureUncertaintyAnnotation {
                    part_index: 1,
                    measure_list_index: 1,
                    level: "red".to_string(),
                    label: Some("G4 / A4".to_string()),
                    note_hints: vec![],
                },
            ],
        };
        // Part 0 matches windows_len=4; part 1 mismatched (3 != 4) -> suppressed.
        let expanded = expand_overlay_to_staves(&parts, 4, &ov, Some(&[4, 3]));
        assert_eq!(expanded.annotations.len(), 1);
        assert_eq!(expanded.annotations[0].part_index, 0);
        assert_eq!(expanded.annotations[0].measure_list_index, 1);
    }

    #[test]
    fn parse_uncertainty_overlay_json_handles_array_unicode_and_errors() {
        let arr = r#"[ { "part_index": 0, "measure_list_index": 2, "level": "red", "label": "F\u00234 \u2192 G4", "extra": [1, true, null, -3.5e2] } ]"#;
        let ov = parse_uncertainty_overlay_json(arr).expect("parse array overlay");
        assert_eq!(ov.annotations.len(), 1);
        assert_eq!(ov.annotations[0].label.as_deref(), Some("F#4 → G4"));
        assert_eq!(ov.annotations[0].measure_list_index, 2);

        assert!(parse_uncertainty_overlay_json(
            r#"[{"part_index":-1,"measure_list_index":0,"level":"amber"}]"#
        )
        .is_err());
        assert!(parse_uncertainty_overlay_json(
            r#"[{"part_index":0,"measure_list_index":0.5,"level":"amber"}]"#
        )
        .is_err());
        assert!(
            parse_uncertainty_overlay_json(r#"[{"part_index":0,"measure_list_index":0}]"#).is_err()
        );
        assert!(parse_uncertainty_overlay_json(r#"[] trailing"#).is_err());
    }

    unsafe fn read_last_result_str() -> String {
        let bytes = slice::from_raw_parts(wasm_result_ptr(), wasm_result_len());
        std::str::from_utf8(bytes).unwrap().to_string()
    }

    unsafe fn read_last_error_str() -> String {
        let bytes = slice::from_raw_parts(wasm_error_ptr(), wasm_error_len());
        std::str::from_utf8(bytes).unwrap().to_string()
    }

    #[test]
    fn c_abi_abi_version_and_fsa_lifecycle() {
        assert_eq!(mscz_abi_version(), 2);

        let vocab = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<schema:full>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "whole",
            "C",
            "4",
            "bar",
            "bar-light-heavy",
        ];
        let vocab_json = serde_json::to_string(&vocab).unwrap();
        let opts_json = r#"{"strict":true}"#;
        let h1 = unsafe {
            fsa_new(
                vocab_json.as_ptr(),
                vocab_json.len(),
                opts_json.as_ptr(),
                opts_json.len(),
            )
        };
        assert_ne!(h1, 0, "fsa_new failed: {}", unsafe {
            read_last_error_str()
        });

        // Second fsa_new hits content-hashed VocabIndex cache cleanly
        let h_cached =
            unsafe { fsa_new(vocab_json.as_ptr(), vocab_json.len(), std::ptr::null(), 0) };
        assert_ne!(h_cached, 0);
        assert_eq!(fsa_free(h_cached), 1);

        // Step through a valid 4/4 measure
        let schema_id = 4u32;
        assert_eq!(fsa_step(h1, schema_id), 1);
        for tok in ["clef-G-2", "key+0", "time-4-4", "whole", "C", "4"] {
            assert_eq!(
                unsafe { fsa_step_token(h1, tok.as_ptr(), tok.len()) },
                1,
                "failed on {tok}: {}",
                unsafe { read_last_error_str() }
            );
        }

        // Query mask & select next token
        let mut mask = vec![0u8; vocab.len()];
        let eos_allowed =
            unsafe { fsa_allow_mask(h1, mask.as_mut_ptr(), mask.len(), std::ptr::null(), 0) };
        assert!(eos_allowed >= 0);
        assert_eq!(mask[11], 1, "bar should be legal after full 4/4 measure");

        let mut logits = vec![-10.0f32; vocab.len()];
        logits[11] = 8.5; // bar
        logits[12] = 4.0; // bar-light-heavy
        let best = unsafe {
            fsa_select_next_token(h1, logits.as_ptr(), logits.len(), std::ptr::null(), 0)
        };
        assert_eq!(best, 11);

        let stat_len = unsafe {
            fsa_select_next_token_with_stats(
                h1,
                logits.as_ptr(),
                logits.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
            )
        };
        assert!(stat_len > 0);
        let stat_json: serde_json::Value =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(stat_json["best_id"], 11);
        assert!(stat_json["margin"].as_f64().unwrap() > 4.0);

        // Step bar and clone handle
        assert_eq!(fsa_step(h1, 11), 1);
        assert_eq!(fsa_can_emit_eos(h1, -1, -1), 1);
        let _sys_ok = fsa_can_emit_sys(h1);

        let mut summary = FsaStateSummary::default();
        let q_len = unsafe { fsa_query_state(h1, &mut summary as *mut FsaStateSummary) };
        assert!(q_len > 0);
        assert!(summary.pos >= 8);
        assert_eq!(summary.can_emit_eos, 1);
        let q_json: serde_json::Value =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(q_json["pos"], summary.pos);

        let h2 = fsa_clone(h1);
        assert_ne!(h2, 0);
        assert_ne!(h2, h1);

        assert_eq!(fsa_reset_system(h2), 1);
        assert_eq!(fsa_reset(h2), 1);
        let mut reset_summary = FsaStateSummary::default();
        assert!(unsafe { fsa_query_state(h2, &mut reset_summary as *mut FsaStateSummary) } > 0);
        assert_eq!(reset_summary.pos, 0);

        // Free and verify stale handle rejection
        assert_eq!(fsa_free(h1), 1);
        assert_eq!(fsa_free(h2), 1);
        assert_eq!(fsa_free(h1), 0);
        assert!(!unsafe { read_last_error_str() }.is_empty());
        wasm_clear();
    }

    #[test]
    fn c_abi_ocr_metadata_and_classifiers() {
        let dirty = "  <dir> Ma\u{0308}ßig @3 </text_span>  ";
        let san_len = unsafe { ocr_sanitize_text(dirty.as_ptr(), dirty.len()) };
        assert!(san_len > 0);
        assert_eq!(unsafe { read_last_result_str() }, "Mäßig");

        let tempo = "Allegro moderato";
        assert_eq!(
            unsafe { ocr_is_musical_tempo_marking(tempo.as_ptr(), tempo.len()) },
            1
        );
        let dir = "pizz.";
        assert_eq!(
            unsafe { ocr_is_in_score_directive(dir.as_ptr(), dir.len()) },
            1
        );
        let score_lbl = "Full Score";
        assert_eq!(
            unsafe { ocr_is_score_type_label(score_lbl.as_ptr(), score_lbl.len()) },
            1
        );
        let part_lbl = "Clarinet in Bb";
        assert_eq!(
            unsafe { ocr_is_part_or_score_type_label(part_lbl.as_ptr(), part_lbl.len()) },
            1
        );
        let grade = "Grade 3";
        assert_eq!(
            unsafe { ocr_is_grade_or_duration(grade.as_ptr(), grade.len()) },
            1
        );
        let copy = "Copyright © 2024";
        assert_eq!(
            unsafe { ocr_is_copyright_text(copy.as_ptr(), copy.len()) },
            1
        );
        let comp = "by J. S. Bach";
        assert_eq!(unsafe { ocr_is_by_composer(comp.as_ptr(), comp.len()) }, 1);
        let margin = "RLRR";
        assert_eq!(
            unsafe { ocr_is_non_metadata_margin_noise(margin.as_ptr(), margin.len()) },
            1
        );

        let tag = "<harm>";
        let chord = "Cmaj7";
        assert_eq!(
            unsafe {
                ocr_validate_text_for_tag(tag.as_ptr(), tag.len(), chord.as_ptr(), chord.len(), 0)
            },
            1
        );

        let multi = "Am7 D7 Gmaj7";
        let split_len = unsafe { ocr_split_multi_chord_tokens(multi.as_ptr(), multi.len(), 0) };
        assert!(split_len > 0);
        let split_vec: Vec<String> =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(split_vec, vec!["Am7", "D7", "Gmaj7"]);

        let req = r#"{
            "mode": "browser",
            "prose_regions": [
                {"cls": "title", "score": 0.95, "bbox_norm": [0.2, 0.05, 0.8, 0.12], "text": "Moonlight Sonata"},
                {"cls": "composer", "score": 0.92, "bbox_norm": [0.65, 0.12, 0.95, 0.18], "text": "L. van Beethoven"}
            ]
        }"#;
        let meta_len = unsafe { ocr_extract_page_metadata_json(req.as_ptr(), req.len()) };
        assert!(meta_len > 0, "extract failed: {}", unsafe {
            read_last_error_str()
        });
        let meta_json = unsafe { read_last_result_str() };
        let parsed_meta: serde_json::Value = serde_json::from_str(&meta_json).unwrap();
        assert_eq!(parsed_meta["title"], "Moonlight Sonata");
        assert_eq!(parsed_meta["composer"], "L. van Beethoven");

        let pages_json = format!("[{meta_json}]");
        let merged_len =
            unsafe { ocr_merge_page_metadata_json(pages_json.as_ptr(), pages_json.len()) };
        assert!(merged_len > 0);
        let merged_json = unsafe { read_last_result_str() };

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><note><rest/><duration>4</duration></note></measure></part></score-partwise>"#;
        let inj_len = unsafe {
            ocr_inject_metadata_into_musicxml(
                xml.as_ptr(),
                xml.len(),
                merged_json.as_ptr(),
                merged_json.len(),
                1,
            )
        };
        assert!(inj_len > 0);
        let updated_xml = unsafe { read_last_result_str() };
        assert!(updated_xml.contains("Moonlight Sonata"));
        assert!(updated_xml.contains("L. van Beethoven"));
        wasm_clear();
    }

    #[test]
    fn c_abi_bekern_sanitize_and_token_class() {
        let dur_tok = "quarter";
        assert_ne!(
            unsafe { bekern_classify_token(dur_tok.as_ptr(), dur_tok.len()) },
            0
        );

        let raw = "<bos> <schema:full> clef-G-2 key+0 time-4-4 quarter C 4 bar <dir> mf </text_span> <eos>";
        let san_len = unsafe { bekern_sanitize_for_compile(raw.as_ptr(), raw.len(), 1, 1) };
        assert!(san_len > 0);
        let sanitized = unsafe { read_last_result_str() };
        assert!(!sanitized.contains("<bos>"));
        assert!(!sanitized.contains("<eos>"));
        assert!(sanitized.contains("quarter"));

        let cand_len =
            unsafe { bekern_build_compile_fallback_candidates_json(raw.as_ptr(), raw.len(), 1) };
        assert!(cand_len > 0);
        let cands: Vec<String> = serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert!(!cands.is_empty());

        let page1 = "clef-G-2 key-1 time-3-4 quarter F 4 half A 4 bar";
        let tail_len = unsafe { bekern_extract_page_tail_state_json(page1.as_ptr(), page1.len()) };
        assert!(tail_len > 0);
        let tail_json = unsafe { read_last_result_str() };
        let tail_vec: Vec<String> = serde_json::from_str(&tail_json).unwrap();
        assert!(tail_vec.contains(&"clef-G-2".to_string()));
        assert!(tail_vec.contains(&"key-1".to_string()));

        let page2 = "quarter C 5 half F 5 bar-light-heavy";
        let carry_len = unsafe {
            bekern_apply_cross_page_header_carryover(
                page2.as_ptr(),
                page2.len(),
                tail_json.as_ptr(),
                tail_json.len(),
            )
        };
        assert!(carry_len > 0);
        let carried = unsafe { read_last_result_str() };
        assert!(carried.contains("clef-G-2"));
        assert!(carried.contains("key-1"));
        assert!(carried.contains("time-3-4"));
        wasm_clear();
    }

    #[test]
    fn c_abi_decode_guards_and_monitor() {
        assert_eq!(guard_compute_dynamic_max_bar_toks(1, -1, -1), 64);
        assert_eq!(guard_compute_dynamic_max_bar_toks(4, -1, -1), 112);
        assert_eq!(guard_effective_max_bar_toks(4, 1, 64), 192);

        let eos_req = r#"{"emitted_systems":1,"expected_sys_count":4.0,"n_tokens":80}"#;
        assert_eq!(
            unsafe { guard_should_suppress_early_eos_json(eos_req.as_ptr(), eos_req.len()) },
            1
        );

        let loop_req = r#"{"tokens":[1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4,1,2,3,4],"window":8,"repeats":4}"#;
        let loop_len =
            unsafe { guard_detect_repetition_loop_json(loop_req.as_ptr(), loop_req.len()) };
        assert!(loop_len > 0);
        let loop_res: serde_json::Value =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(loop_res["detected"], true);
        assert_eq!(loop_res["period"], 4);

        let vocab = [
            "<pad>", "<bos>", "<eos>", "<sys>", "clef-G-2", "key+0", "time-4-4", "whole", "C", "4",
            "bar", "bar-rest",
        ];
        let vocab_json = serde_json::to_string(&vocab).unwrap();
        let gate_req = serde_json::json!({
            "failed_tokens": [11, 10],
            "failed_raw_lp": -2.0,
            "failed_errs": {"meter_err": 4.0},
            "candidates": [{
                "tokens": [7, 8, 9, 10],
                "raw_lp": -2.4,
                "errs": {"meter_err": 0.0, "staff_err": 0.0, "max_reg_jump": 0.0, "n_staves": 1}
            }],
            "vocab": vocab,
            "config": {"enabled": true}
        })
        .to_string();
        let gate_len =
            unsafe { guard_evaluate_rewind_gate_json(gate_req.as_ptr(), gate_req.len()) };
        assert!(gate_len > 0);
        let gate_res: serde_json::Value =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(gate_res["accepted"], true);
        assert_eq!(gate_res["tokens"], serde_json::json!([7, 8, 9, 10]));

        // Monitor lifecycle
        let mon_cfg = r#"{"enabled":true}"#;
        let mh = unsafe {
            monitor_new(
                vocab_json.as_ptr(),
                vocab_json.len(),
                mon_cfg.as_ptr(),
                mon_cfg.len(),
            )
        };
        assert_ne!(mh, 0);
        for (idx, tok_id) in [4u32, 5, 6, 7, 8, 9, 10].iter().enumerate() {
            let step_len = monitor_step_json(mh, *tok_id, idx + 1, (idx + 1) as i32, -0.1, 2.5, 0);
            assert!(step_len > 0);
            let step_json: serde_json::Value =
                serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
            assert_eq!(step_json["action"], "continue");
        }
        assert_eq!(monitor_reset(mh), 1);
        assert_eq!(monitor_free(mh), 1);
        assert_eq!(monitor_free(mh), 0);
        wasm_clear();
    }

    #[test]
    fn c_abi_prose_decode_regions_json() {
        let num_classes = 12usize;
        let grid_h = 4usize;
        let grid_w = 4usize;
        let mut cls_logits = vec![-10.0f32; grid_h * grid_w * num_classes];
        let mut box_regs = vec![0.0f32; grid_h * grid_w * 4];
        // Cell (1, 2), class 0 ("title") in planar [C, H, W] cls_logits
        let cell = grid_w + 2;
        cls_logits[cell] = 5.0;
        box_regs[cell * 4..cell * 4 + 4].copy_from_slice(&[0.2, 0.05, 0.8, 0.15]);

        let opts = r#"{"score_thresh":0.5,"box_layout":"nhwc","box_decode_mode":"boxes_norm"}"#;
        let out_len = unsafe {
            prose_decode_regions_json(
                cls_logits.as_ptr(),
                cls_logits.len(),
                box_regs.as_ptr(),
                box_regs.len(),
                num_classes,
                grid_h,
                grid_w,
                opts.as_ptr(),
                opts.len(),
            )
        };
        assert!(
            out_len > 0,
            "prose_decode_regions_json failed: {}",
            unsafe { read_last_error_str() }
        );
        let regions: Vec<serde_json::Value> =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0]["cls"], "title");
        wasm_clear();
    }

    #[test]
    fn c_abi_geom_plan_page_geometry_json() {
        let req = r#"{
            "img_w": 2480,
            "img_h": 3508,
            "sp_px": 14.0,
            "num_staves": 24,
            "staff_centers_y": [
                250.0, 350.0, 450.0, 550.0, 650.0, 750.0, 850.0, 950.0, 1050.0, 1150.0, 1250.0, 1350.0,
                1750.0, 1850.0, 1950.0, 2050.0, 2150.0, 2250.0, 2350.0, 2450.0, 2550.0, 2650.0, 2750.0, 2850.0
            ],
            "system_bands_y": [
                [200.0, 1500.0],
                [1700.0, 3000.0]
            ]
        }"#;
        let out_len = unsafe { geom_plan_page_geometry_json(req.as_ptr(), req.len()) };
        assert!(
            out_len > 0,
            "geom_plan_page_geometry_json failed: {}",
            unsafe { read_last_error_str() }
        );
        let plan: serde_json::Value =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(plan["needs_gear2"], true);
        assert!(plan["bands"].as_array().is_some_and(|b| !b.is_empty()));
        wasm_clear();
    }

    #[test]
    fn c_abi_consolidated_round1_fixes_verification() {
        // 1. stitch_uni_bekern consumes time-open..time-close, key-custom-open..key-custom-close,
        //    <tuning-custom>..</tuning-custom>, group-none, key-atonal, and <transpose> diat/chrom args.
        let v4_stream = "<bos> <schema:full> <group> group-none <part> <staff-def> lines-6 <tuning-custom> E 2 A 2 D 3 G 3 B 3 E 4 </tuning-custom> clef-G-2 key-custom-open F 4 a1 key-custom-close time-open 5 / 8 time-close <transpose> diat-1 chrom-2 quarter C 4 bar <sys> <group> group-none <part> <staff-def> lines-6 <tuning-custom> E 2 A 2 D 3 G 3 B 3 E 4 </tuning-custom> clef-G-2 key-custom-open F 4 a1 key-custom-close time-open 5 / 8 time-close <transpose> diat-1 chrom-2 quarter D 4 bar-light-heavy <eos>";
        let stitched = stitch_uni_bekern(v4_stream);
        assert!(stitched.contains("<tuning-custom> E 2 A 2 D 3 G 3 B 3 E 4 </tuning-custom>"));
        assert!(stitched.contains("time-open 5 / 8 time-close"));
        assert!(stitched.contains("key-custom-open F 4 a1 key-custom-close"));
        // System 2 unchanged courtesy headers should be stripped cleanly
        assert_eq!(stitched.matches("time-open").count(), 1);
        assert_eq!(stitched.matches("key-custom-open").count(), 1);

        // Non-active clef modifiers (clef-cue, clef-after-barline, clef-hidden) and
        // non-time-sig time-* tokens must not corrupt active_clefs / active_time.
        let cue_stream = "<bos> clef-G-2 key+0 time-4-4 quarter C 4 clef-cue clef-F-4 clef-hidden time-single bar <sys> clef-G-2 key+0 time-4-4 quarter D 4 bar-light-heavy <eos>";
        let cue_stitched = stitch_uni_bekern(cue_stream);
        assert_eq!(
            cue_stitched,
            "clef-G-2 key+0 time-4-4 quarter C 4 clef-cue clef-F-4 clef-hidden time-single bar <sys> clef-G-2 quarter D 4 bar-light-heavy"
        );

        // 2. guard_compute_dynamic_max_bar_toks: -1 uses default per_staff_extra=28; 0 overrides
        assert_eq!(guard_compute_dynamic_max_bar_toks(14, 150, -1), 392);
        assert_eq!(guard_compute_dynamic_max_bar_toks(14, 150, 0), 150);

        // 3. fsa_select_next_token_with_stats with all -inf legal logits picks a legal token
        //    (not <pad>) and emits finite JSON numbers (never JSON null for margin/logits)
        let vocab = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<sys>",
            "<schema:full>",
            "clef-G-2",
            "key+0",
            "time-4-4",
            "whole",
            "C",
            "4",
            "bar",
        ];
        let vocab_json = serde_json::to_string(&vocab).unwrap();
        let h = unsafe { fsa_new(vocab_json.as_ptr(), vocab_json.len(), std::ptr::null(), 0) };
        assert_ne!(h, 0);
        assert_eq!(fsa_step(h, 4), 1); // <schema:full> -> next legal tokens are clef-G-2 etc., NOT <pad>
        let all_neg_inf = vec![f32::NEG_INFINITY; vocab.len()];
        let picked = unsafe {
            fsa_select_next_token(
                h,
                all_neg_inf.as_ptr(),
                all_neg_inf.len(),
                std::ptr::null(),
                0,
            )
        };
        assert!(picked > 0, "expected legal token > 0, got {picked}");
        let stat_len = unsafe {
            fsa_select_next_token_with_stats(
                h,
                all_neg_inf.as_ptr(),
                all_neg_inf.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
            )
        };
        assert!(stat_len > 0);
        let stat_str = unsafe { read_last_result_str() };
        let stat_val: serde_json::Value = serde_json::from_str(&stat_str).unwrap();
        assert!(stat_val["margin"].is_f64());
        assert!(stat_val["top1_logit"].is_f64());
        assert!(stat_val["second_logit"].is_f64());
        assert_eq!(fsa_free(h), 1);

        // 4. prose_decode_regions_with_orient_json decodes orientation degrees
        let num_classes = 12usize;
        let grid_h = 4usize;
        let grid_w = 4usize;
        let hw = grid_h * grid_w;
        let mut cls_logits = vec![-10.0f32; hw * num_classes];
        let mut box_regs = vec![0.0f32; hw * 4];
        let mut orient_logits = vec![-2.0f32; hw * 3];
        let cell = grid_w + 2;
        cls_logits[cell] = 5.0;
        box_regs[cell * 4..cell * 4 + 4].copy_from_slice(&[0.2, 0.05, 0.8, 0.15]);
        orient_logits[cell * 3 + 1] = 4.0; // 90 deg
        let opts = r#"{"score_thresh":0.5,"box_layout":"nhwc","box_decode_mode":"boxes_norm"}"#;
        let p_len = unsafe {
            prose_decode_regions_with_orient_json(
                cls_logits.as_ptr(),
                cls_logits.len(),
                box_regs.as_ptr(),
                box_regs.len(),
                orient_logits.as_ptr(),
                orient_logits.len(),
                num_classes,
                grid_h,
                grid_w,
                opts.as_ptr(),
                opts.len(),
            )
        };
        assert!(p_len > 0);
        let regions: Vec<serde_json::Value> =
            serde_json::from_str(&unsafe { read_last_result_str() }).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0]["orientation_deg"], 90);

        // 5. ffi_catch catches panics and populates LAST_ERROR
        let caught = ffi_catch(0usize, || -> usize { panic!("boom test") });
        assert_eq!(caught, 0);
        assert!(unsafe { read_last_error_str() }.contains("boom test"));
        wasm_clear();
    }

    #[test]
    fn ffi_slice_readers_reject_lengths_exceeding_isize_max() {
        let dummy_u8 = 1u8;
        let dummy_f32 = 1.0f32;
        let mut dummy_mut = 0u8;
        let bad_u8_len = (isize::MAX as usize) + 1;
        let bad_f32_len = (isize::MAX as usize) / std::mem::size_of::<f32>() + 1;

        assert!(unsafe { read_utf8_arg(&dummy_u8 as *const u8, bad_u8_len) }.is_err());
        assert!(unsafe { read_f32_slice(&dummy_f32 as *const f32, bad_f32_len) }.is_err());
        assert!(unsafe { read_u8_mut_slice(&mut dummy_mut as *mut u8, bad_u8_len) }.is_err());
    }

    #[test]
    fn vocab_caches_cap_at_8_entries_and_wasm_clear_empties_them() {
        let mut map: HashMap<u64, Vec<Arc<usize>>> = HashMap::new();
        for i in 0..8u64 {
            let item = Arc::new(i as usize);
            insert_bounded_cache_entry(&mut map, i, &item, |v| *v == i as usize);
        }
        assert_eq!(map.values().map(Vec::len).sum::<usize>(), 8);
        // 9th distinct entry triggers clear-on-capacity before insert.
        let ninth = Arc::new(99usize);
        insert_bounded_cache_entry(&mut map, 99, &ninth, |v| *v == 99);
        assert_eq!(map.values().map(Vec::len).sum::<usize>(), 1);

        // End-to-end cache population + wasm_clear() clears both global caches.
        let toks: Vec<String> = vec!["<pad>", "<bos>", "<eos>", "quarter", "C", "4", "bar"]
            .into_iter()
            .map(String::from)
            .collect();
        let _ = get_or_build_vocab_index(&toks).unwrap();
        let _ = get_or_build_vocab_meta(&toks);
        wasm_clear();
        assert_eq!(with_vocab_index_cache(|m| m.len()), 0);
        assert_eq!(with_vocab_meta_cache(|m| m.len()), 0);
    }

    #[test]
    fn empty_score_compilation_preserves_full_score_metadata() {
        let meta = ScoreMetadata {
            title: Some("Abstained Work".to_string()),
            subtitle: Some("Op. 9".to_string()),
            composer: Some("A. Composer".to_string()),
            lyricist: Some("B. Lyricist".to_string()),
            arranger: Some("C. Arranger".to_string()),
            copyright: Some("Copyright 2026".to_string()),
            page_number: Some("4".to_string()),
        };
        let (mscz, xml) = compile_bekern_to_mscz_and_musicxml_with_metadata(
            "clef-G-2 key+0 time-4-4",
            &meta,
            false,
        )
        .unwrap();
        let mscx = crate::read_mscz(&mscz).unwrap().mscx;
        for needle in [
            "<metaTag name=\"workTitle\">Abstained Work</metaTag>",
            "<metaTag name=\"subtitle\">Op. 9</metaTag>",
            "<metaTag name=\"composer\">A. Composer</metaTag>",
            "<metaTag name=\"lyricist\">B. Lyricist</metaTag>",
            "<metaTag name=\"arranger\">C. Arranger</metaTag>",
            "<metaTag name=\"copyright\">Copyright 2026</metaTag>",
            "<metaTag name=\"pageNumber\">4</metaTag>",
        ] {
            assert!(mscx.contains(needle), "missing {needle} in:\n{mscx}");
        }
        for needle in [
            "<work-title>Abstained Work</work-title>",
            "<creator type=\"composer\">A. Composer</creator>",
            "<creator type=\"lyricist\">B. Lyricist</creator>",
            "<creator type=\"arranger\">C. Arranger</creator>",
            "<rights>Copyright 2026</rights>",
            "<credit-type>subtitle</credit-type>",
            "<credit-type>page number</credit-type>",
        ] {
            assert!(xml.contains(needle), "missing {needle} in:\n{xml}");
        }
    }

    #[test]
    fn wasm_v2_preserves_all_bar_rest_multipart_and_harmony_pages_while_empty_nmhr_abstains() {
        let meta = ScoreMetadata {
            title: Some("Chord Chart".to_string()),
            ..Default::default()
        };
        // Piano grand-staff all-bar-rest with <harm-open>, D.S., and <dir>
        let piano_tacet = "<schema:full> <part> <part_name> Piano </text_span> \
            <staff-def> clef-G-2 key+0 time-12-8 <staff-def> clef-F-4 key+0 time-12-8 \
            voice-1 <harm-open> harm-root-C harm-qual-maj <harm-close> bar-rest <staff> voice-1 bar-rest bar \
            D.S. voice-1 bar-rest <staff> voice-1 bar-rest bar-light-heavy <dir> @0 Coda </text_span>";
        let (mscz, xml, meta_json) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2(piano_tacet, &meta, false)
                .unwrap();
        assert!(!has_errors(&validate_mscz(&mscz)));
        assert!(!has_errors(&validate_musicxml(&xml)));
        assert_eq!(xml.matches("<part id=").count(), 1);
        assert!(xml.contains("<staves>2</staves>"));
        assert_eq!(xml.matches("<measure ").count(), 2);
        assert!(xml.contains("<harmony>"));
        assert!(xml.contains("<words>Coda</words>"));
        assert!(!meta_json.contains(r#""measure_index_map":[]"#), "{meta_json}");

        // 2-part all-bar-rest page preserves both parts and all measures
        let duo_tacet = "<schema:full> \
            <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            <part> <part_name> Oboe </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
            voice-1 bar-rest <staff> voice-1 bar-rest bar \
            voice-1 bar-rest <staff> voice-1 bar-rest bar-light-heavy";
        let (_mscz2, xml2, meta2) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2(duo_tacet, &meta, false).unwrap();
        assert!(!has_errors(&validate_musicxml(&xml2)));
        assert_eq!(xml2.matches("<part id=").count(), 2);
        assert_eq!(xml2.matches("<measure ").count(), 4);
        assert!(meta2.contains(r#""staff_to_xml_part":[0,1]"#), "{meta2}");

        // Empty / NMHR inputs
        assert!(compile_bekern_to_mscz_and_musicxml_with_metadata_v2("", &meta, false).is_err());
        assert!(compile_bekern_to_mscz_and_musicxml_with_metadata_v2("   ", &meta, false).is_err());
        assert!(
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2("<bos> <eos>", &meta, false)
                .is_err()
        );
        let (_mscz_bos_l, xml_bos_l, meta_bos_l) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2("<bos> <eos>", &meta, true)
                .unwrap();
        assert!(!xml_bos_l.contains("<measure"));
        assert!(meta_bos_l.contains(r#""staff_to_xml_part":[]"#), "{meta_bos_l}");
        let (_mscz_e, xml_e, meta_e) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2("<schema:full> <empty>", &meta, false)
                .unwrap();
        assert!(!xml_e.contains("<measure"));
        assert!(meta_e.contains(r#""staff_to_xml_part":[]"#), "{meta_e}");
    }

    #[test]
    fn parse_uncertainty_overlay_json_accepts_wrapped_and_empty_object() {
        let wrapped = r#"{"annotations":[{"part_index":0,"measure_list_index":1,"level":"AMBER","label":null}]}"#;
        let ov = parse_uncertainty_overlay_json(wrapped).unwrap();
        assert_eq!(ov.annotations.len(), 1);
        assert_eq!(ov.annotations[0].label, None);

        let empty_obj = parse_uncertainty_overlay_json("{}").unwrap();
        assert!(empty_obj.annotations.is_empty());

        let bad_level =
            r#"{"annotations":[{"part_index":0,"measure_list_index":0,"level":"blue"}]}"#;
        assert!(parse_uncertainty_overlay_json(bad_level)
            .unwrap_err()
            .contains("unsupported level"));
    }

    #[test]
    fn wasm_v2_pads_underfull_bars_and_wraps_overfills_without_spurious_errata() {
        let meta = ScoreMetadata {
            title: Some("Chorale & Concerto".to_string()),
            ..Default::default()
        };

        // 1. Bach BWV 66.6 pattern: 4-part <schema:full> with 1-beat pickup and 3-beat final bar
        // missing explicit `rest-hidden` tokens. Default WASM compile (`lenient = false`) must
        // keep `used_lenient = false` and pad all 4 voices with quarter rests (`<rest/>`).
        let bach_underfill = "<schema:full> \
            <part> <part_name> Soprano </text_span> <staff-def> clef-G-2 key+3 time-common \
            <part> <part_name> Alto </text_span> <staff-def> clef-G-2 key+3 time-common \
            <part> <part_name> Tenor </text_span> <staff-def> clef-F-4 key+3 time-common \
            <part> <part_name> Bass </text_span> <staff-def> clef-F-4 key+3 time-common \
            <pickup> voice-1 quarter C 5 <pickup> <staff> voice-1 quarter E 4 \
            <pickup> <staff> voice-1 quarter A 3 <pickup> <staff> voice-1 quarter A 3 bar \
            voice-1 half F 4 quarter F 4 <staff> voice-1 half D 4 quarter C 4 \
            <staff> voice-1 half B 3 quarter A 3 <staff> voice-1 half D 3 quarter F 3 bar-light-heavy";

        let (mscz_b, xml_b, meta_b_json) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2(bach_underfill, &meta, false)
                .expect("bach underfill compiles");
        assert!(!has_errors(&validate_mscz(&mscz_b)));
        assert!(!has_errors(&validate_musicxml(&xml_b)));
        let meta_b: serde_json::Value = serde_json::from_str(&meta_b_json).unwrap();
        assert_eq!(meta_b["used_lenient"], false);
        assert!(
            !xml_b.contains("printed_meter_mismatch"),
            "default WASM compile must not emit printed_meter_mismatch:\n{xml_b}"
        );
        assert_eq!(
            xml_b.matches("<rest/>").count(),
            4,
            "all 4 parts must receive 1-beat padding rest in final bar:\n{xml_b}"
        );

        // Explicit opt-in `preserve_errata = true` still isolates the 3-beat final bar.
        let (_mscz_err, xml_err, _meta_err) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2_options(
                bach_underfill,
                &meta,
                false,
                true,
            )
            .expect("explicit errata bach compiles");
        assert!(xml_err.contains("printed_meter_mismatch"));
        assert_eq!(xml_err.matches("<rest/>").count(), 0);

        // 2. Bois-pais-amadis pattern: 4-staff <schema:full> where staff 0 has an OMR overfill
        // (4.5 beats in 4/4). Default WASM compile wraps voice 1 cleanly within 4.0 beats and
        // must never poison sibling staves with `<forward>` or `printed_meter_mismatch`.
        let amadis_overfill = "<schema:full> \
            <part> <part_name> Clave I </text_span> <staff-def> clef-G-2 key-2 time-4-4 \
            <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key-2 time-4-4 \
            <part> <part_name> Oboe </text_span> <staff-def> clef-G-2 key-2 time-4-4 \
            <part> <part_name> Bassoon </text_span> <staff-def> clef-F-4 key-2 time-4-4 \
            voice-1 half F 5 quarter B 5 quarter B 5 eighth C 5 \
            <staff> voice-1 whole F 4 <staff> voice-1 bar-rest <staff> voice-1 whole B 2 bar \
            voice-1 whole G 5 <staff> voice-1 whole G 4 <staff> voice-1 bar-rest <staff> voice-1 whole B 2 bar-light-heavy";

        let (mscz_a, xml_a, meta_a_json) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2(amadis_overfill, &meta, false)
                .expect("amadis overfill compiles");
        assert!(!has_errors(&validate_mscz(&mscz_a)));
        assert!(!has_errors(&validate_musicxml(&xml_a)));
        let meta_a: serde_json::Value = serde_json::from_str(&meta_a_json).unwrap();
        assert_eq!(meta_a["used_lenient"], false);
        assert!(!xml_a.contains("printed_meter_mismatch"));
        // Sibling parts (P2..P4) must NOT receive `<forward>` errata padding (only P1's wrapped
        // secondary voice uses `<forward>` to sum cleanly to 4.0 beats).
        for (idx, part_xml) in xml_a.split("<part ").skip(2).enumerate() {
            assert!(
                !part_xml.contains("<forward>"),
                "sibling part P{} must not get <forward> errata padding:\n{part_xml}",
                idx + 2
            );
        }
        // Verify m2 is intact (no barline spill from m1 overfill).
        assert!(xml_a.contains("<step>G</step>"));

        // Explicit opt-in `preserve_errata = true` still isolates the 4.5-beat overfill.
        let (_mscz_ae, xml_ae, _meta_ae) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2_options(
                amadis_overfill,
                &meta,
                false,
                true,
            )
            .expect("explicit errata amadis compiles");
        assert!(xml_ae.contains("printed_meter_mismatch"));
        assert!(xml_ae.contains("<forward>"));
    }

    #[test]
    fn wasm_v2_learned_v47_opt_in_gates_post_hoc_repairs_and_keeps_legacy_default() {
        let meta = ScoreMetadata::default();
        let bar0_short_rest = "<schema:full> clef-G-2 key+0 time-4-4 \
            voice-1 rest quarter bar \
            voice-1 whole C 4 bar-light-heavy";

        // Default v2 keeps legacy promotion (full-measure rest in m1).
        let (_mscz_leg, xml_leg, _) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2(bar0_short_rest, &meta, true)
                .expect("legacy v2 compiles");
        assert!(xml_leg.contains("<rest measure=\"yes\"/>"));

        // Opt-in learned_first_v47 = true bypasses bar-0 solo-rest promotion.
        let (mscz_v47, xml_v47, _) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2_learned_v47(
                bar0_short_rest,
                &meta,
                true,
                true,
            )
            .expect("learned_v47 compiles");
        assert!(!has_errors(&validate_mscz(&mscz_v47)));
        assert!(!has_errors(&validate_musicxml(&xml_v47)));
        assert!(!xml_v47.contains("<rest measure=\"yes\"/>"));

        // learned_first_v47=false matches v2 bit-for-bit on named-instrument resolution,
        // whereas learned_first_v47=true skips resolve_named_instruments and preserves errata.
        let clarinet_errata = "<part> <part_name> Clarinet in Bb </text_span> \
            <staff-def> clef-G-2 key+2 time-4-4 \
            voice-1 half C 5 quarter D 5 quarter E 5 eighth F 5 bar-light-heavy";
        let (mscz_cl_v2, xml_cl_v2, meta_cl_v2) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2(clarinet_errata, &meta, true)
                .expect("v2 clarinet compiles");
        let (mscz_cl_leg, xml_cl_leg, meta_cl_leg) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2_learned_v47(
                clarinet_errata,
                &meta,
                true,
                false,
            )
            .expect("v2_learned_v47=false clarinet compiles");
        assert_eq!(mscz_cl_v2, mscz_cl_leg);
        assert_eq!(xml_cl_v2, xml_cl_leg);
        assert_eq!(meta_cl_v2, meta_cl_leg);
        assert!(
            xml_cl_leg.contains("<transpose>"),
            "legacy v2 must resolve Clarinet in Bb transpose:\n{xml_cl_leg}"
        );
        assert!(!xml_cl_leg.contains("printed_meter_mismatch"));

        let (_mscz_cl_v47, xml_cl_v47, _) =
            compile_bekern_to_mscz_and_musicxml_with_metadata_v2_learned_v47(
                clarinet_errata,
                &meta,
                true,
                true,
            )
            .expect("v2_learned_v47=true clarinet compiles");
        assert!(
            !xml_cl_v47.contains("<transpose>"),
            "learned_first_v47=true must NOT run resolve_named_instruments:\n{xml_cl_v47}"
        );
        assert!(
            xml_cl_v47.contains("printed_meter_mismatch"),
            "learned_first_v47=true must preserve literal 4.5-beat errata:\n{xml_cl_v47}"
        );
    }

    #[test]
    fn wasm_fsa_pure_cfg_rational_and_zero_legal_getters() {
        let vocab = [
            "<pad>",
            "<bos>",
            "<eos>",
            "<schema:full>",
            "<part>",
            "<dir>",
            "</text_span>",
            "whole",
            "C",
            "4",
            "bar",
        ];
        let vocab_json = serde_json::to_string(&vocab).unwrap();
        let opts_json = r#"{"strict":true,"pureCfgRational":true}"#;
        let h = unsafe {
            fsa_new(
                vocab_json.as_ptr(),
                vocab_json.len(),
                opts_json.as_ptr(),
                opts_json.len(),
            )
        };
        assert_ne!(h, 0);

        // Normal logits -> non-zero legal count
        let finite_logits = vec![0.0f32; vocab.len()];
        let picked = unsafe {
            fsa_select_next_token(
                h,
                finite_logits.as_ptr(),
                finite_logits.len(),
                std::ptr::null(),
                0,
            )
        };
        assert!(picked >= 0);
        assert!(fsa_last_legal_count(h) > 0);
        assert_eq!(fsa_had_zero_legal_continuations(h), 0);

        // All -inf logits -> 0 legal continuations signaled via getters and query_state JSON
        let neg_inf_logits = vec![f32::NEG_INFINITY; vocab.len()];
        let picked_inf = unsafe {
            fsa_select_next_token(
                h,
                neg_inf_logits.as_ptr(),
                neg_inf_logits.len(),
                std::ptr::null(),
                0,
            )
        };
        assert!(picked_inf >= 0);
        assert_eq!(fsa_last_legal_count(h), 0);
        assert_eq!(fsa_had_zero_legal_continuations(h), 1);

        let q_len = unsafe { fsa_query_state(h, std::ptr::null_mut()) };
        assert!(q_len > 0);
        let q_str = unsafe { read_last_result_str() };
        let q_val: serde_json::Value = serde_json::from_str(&q_str).unwrap();
        assert_eq!(q_val["last_legal_count"], 0);
        assert_eq!(q_val["had_zero_legal_continuations"], true);

        // Empty mask after <part> (missing <staff-def> / <part_name> in vocab)
        assert_eq!(fsa_step(h, 3), 1); // <schema:full>
        assert_eq!(fsa_step(h, 4), 1); // <part>
        let mut mask = vec![0u8; vocab.len()];
        let rc = unsafe {
            fsa_allow_mask(
                h,
                mask.as_mut_ptr(),
                mask.len(),
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(fsa_last_legal_count(h), 0);
        assert_eq!(fsa_had_zero_legal_continuations(h), 1);

        assert_eq!(fsa_free(h), 1);
        assert_eq!(fsa_last_legal_count(h), -1);
        assert_eq!(fsa_had_zero_legal_continuations(h), -1);
    }
}
