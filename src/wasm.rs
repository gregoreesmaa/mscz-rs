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
use std::slice;

use crate::{
    decode,
    instrument::{apply_part_names, resolve_score_instruments},
    is_empty_score_input, pack_mscz, pack_mscz_for_title, parse_score, to_empty_mscx,
    to_empty_musicxml, to_mscx, to_musicxml,
};

thread_local! {
    static LAST_RESULT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static LAST_ERROR: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn is_key_token(tok: &str) -> bool {
    tok.strip_prefix("key")
        .is_some_and(|r| r.parse::<i32>().is_ok())
}

fn is_header_start(tok: &str) -> bool {
    tok.starts_with("clef-")
        || is_key_token(tok)
        || tok.starts_with("time-")
        || matches!(
            tok,
            "<schema:full>"
                | "<schema:v1>"
                | "<schema:v2a>"
                | "<score_meta>"
                | "<group>"
                | "<part>"
                | "<part_name>"
                | "<staff-def>"
                | "<transpose>"
        )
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

fn is_bar_token(tok: &str) -> bool {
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
    let mut active_keys: Vec<Option<&str>> = Vec::new();
    let mut active_transposes: Vec<Option<(&str, &str)>> = Vec::new();
    let mut active_time: Vec<&str> = Vec::new();

    for (sys_idx, (is_page, sys)) in systems.iter().enumerate() {
        let mut idx = 0usize;
        if sys_idx == 0 {
            while idx < sys.len() && is_header_start(sys[idx]) {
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
                    if let Some(&sym) = sys
                        .get(idx)
                        .filter(|&&s| matches!(s, "brace" | "bracket" | "barline"))
                    {
                        out.push(sym);
                        idx += 1;
                    }
                } else if tok == "<part>" {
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
                        if matches!(
                            ptk,
                            "<group>" | "<part>" | "<staff-def>" | "<transpose>"
                        ) || ptk.starts_with("clef-")
                            || ptk.starts_with("time-")
                            || is_key_token(ptk)
                        {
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
                } else if tok == "<transpose>" {
                    out.push(tok);
                    if let (Some(&dia), Some(&chr)) = (
                        sys.get(idx + 1).filter(|s| s.parse::<i32>().is_ok()),
                        sys.get(idx + 2).filter(|s| s.parse::<i32>().is_ok()),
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
                } else if tok.starts_with("clef-") {
                    active_clefs.push(tok);
                    active_keys.push(None);
                    active_transposes.push(None);
                    out.push(tok);
                    idx += 1;
                } else if is_key_token(tok) {
                    if let Some(slot) = active_keys.last_mut() {
                        *slot = Some(tok);
                    } else {
                        active_keys.push(Some(tok));
                    }
                    out.push(tok);
                    idx += 1;
                } else if tok.starts_with("time-") {
                    let mut pair = vec![tok];
                    out.push(tok);
                    idx += 1;
                    if let Some(&t2) = sys.get(idx).filter(|s| s.starts_with("time-") && **s != tok) {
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
                key: Option<&'a str>,
                transpose: Option<(&'a str, &'a str)>,
            }
            let mut sys_staves: Vec<SysStaffHdr<'_>> = Vec::new();
            let mut pending_prefix: Vec<&str> = Vec::new();
            let mut sys_time: Vec<&str> = Vec::new();
            while idx < sys.len() && is_header_start(sys[idx]) {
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
                    if let Some(&s) = sys
                        .get(idx)
                        .filter(|&&s| matches!(s, "brace" | "bracket" | "barline"))
                    {
                        pending_prefix.push(s);
                        idx += 1;
                    }
                } else if tok == "<part>" {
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
                        if matches!(
                            ptk,
                            "<group>" | "<part>" | "<staff-def>" | "<transpose>"
                        ) || ptk.starts_with("clef-")
                            || ptk.starts_with("time-")
                            || is_key_token(ptk)
                        {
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
                } else if tok == "<transpose>" {
                    if let (Some(&dia), Some(&chr)) = (
                        sys.get(idx + 1).filter(|s| s.parse::<i32>().is_ok()),
                        sys.get(idx + 2).filter(|s| s.parse::<i32>().is_ok()),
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
                } else if tok.starts_with("clef-") {
                    sys_staves.push(SysStaffHdr {
                        prefix: std::mem::take(&mut pending_prefix),
                        clef: Some(tok),
                        key: None,
                        transpose: None,
                    });
                    idx += 1;
                } else if is_key_token(tok) {
                    if let Some(last) = sys_staves.last_mut() {
                        last.key = Some(tok);
                    } else {
                        sys_staves.push(SysStaffHdr {
                            prefix: std::mem::take(&mut pending_prefix),
                            clef: None,
                            key: Some(tok),
                            transpose: None,
                        });
                    }
                    idx += 1;
                } else if tok.starts_with("time-") {
                    let mut pair = vec![tok];
                    idx += 1;
                    if let Some(&t2) = sys.get(idx).filter(|s| s.starts_with("time-") && **s != tok) {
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
                    if let Some(k) = sh.key {
                        out.push(k);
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
                    let k_chg = sh.key.is_some_and(|k| active_keys[st] != Some(k));
                    let tr_chg = sh.transpose.is_some_and(|tr| active_transposes[st] != Some(tr));
                    if let Some(c) = sh.clef {
                        active_clefs[st] = c;
                    }
                    if let Some(k) = sh.key {
                        active_keys[st] = Some(k);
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
                        if let Some(k) = active_keys[st] {
                            out.push(k);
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
                        if let Some(k) = sys_staves.first().and_then(|s| s.key) {
                            out.push(k);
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
            } else if tok.starts_with("clef-") {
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
            } else if is_key_token(tok) {
                if body_staff >= active_keys.len() {
                    active_keys.resize(body_staff + 1, None);
                }
                active_keys[body_staff] = Some(tok);
            } else if tok.starts_with("time-") {
                let mut pair = vec![tok];
                out.push(tok);
                idx += 1;
                if let Some(&t2) = sys.get(idx).filter(|s| s.starts_with("time-") && **s != tok) {
                    pair.push(t2);
                    out.push(t2);
                    idx += 1;
                }
                active_time = pair;
                continue;
            } else if tok == "<transpose>" {
                if let (Some(&dia), Some(&chr)) = (
                    sys.get(idx + 1).filter(|s| s.parse::<i32>().is_ok()),
                    sys.get(idx + 2).filter(|s| s.parse::<i32>().is_ok()),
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
        if let Some(v) = self.title.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            input.title = Some(v.to_string());
        }
        if let Some(v) = self.subtitle.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            input.subtitle = Some(v.to_string());
        }
        if let Some(v) = self.composer.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            input.composer = Some(v.to_string());
        }
        if let Some(v) = self.lyricist.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            input.lyricist = Some(v.to_string());
        }
        if let Some(v) = self.arranger.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            input.arranger = Some(v.to_string());
        }
        if let Some(v) = self.copyright.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            input.copyright = Some(v.to_string());
        }
        if let Some(v) = self.page_number.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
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

fn resolve_named_instruments(decoded: &mut crate::ScoreInput) {
    if decoded.parts.iter().any(|p| !is_generic_part_name(&p.name)) {
        let _ = resolve_score_instruments(decoded, &[]);
    }
}

fn compile_decoded_to_mscz_and_musicxml(
    mut decoded: crate::ScoreInput,
) -> Result<(Vec<u8>, String), String> {
    resolve_named_instruments(&mut decoded);
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx(title_str);
        let mscz = pack_mscz_for_title(title_str, &mscx)?;
        let xml = to_empty_musicxml(title_str);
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
    let mut decoded = decode::decode_bekern_unmerged(&cleaned)?;
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        decoded.title = Some(t.to_string());
    }
    compile_decoded_to_mscz_and_musicxml(decoded)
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
        decode::decode_bekern_unmerged(&cleaned)?
    };
    metadata.apply_to(&mut decoded);
    compile_decoded_to_mscz_and_musicxml(decoded)
}

/// Validate `bekern+` syntax by running `stitch_uni_bekern`,
/// `decode_bekern_unmerged`, and `parse_score` without XML or ZIP serialization.
pub fn validate_bekern_syntax_str(bekern_text: &str) -> Result<(), String> {
    let cleaned = stitch_uni_bekern(bekern_text);
    if cleaned.is_empty() {
        return Err("empty bekern token stream".to_string());
    }
    let decoded = decode::decode_bekern_unmerged(&cleaned)?;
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
    let mut decoded = decode::decode_bekern_unmerged(&cleaned)?;
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        decoded.title = Some(t.to_string());
    }
    resolve_named_instruments(&mut decoded);
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx(title_str);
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
    let mut decoded = decode::decode_bekern_unmerged(&cleaned)?;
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
        resolve_named_instruments(&mut decoded);
    }
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx(title_str);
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
    let mut decoded = decode::decode_bekern_unmerged(&cleaned)?;
    if let Some(t) = title.map(str::trim).filter(|t| !t.is_empty()) {
        decoded.title = Some(t.to_string());
    }
    resolve_named_instruments(&mut decoded);
    if is_empty_score_input(&decoded) {
        return Ok(to_empty_musicxml(
            decoded.title.as_deref().unwrap_or("Untitled"),
        ));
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
    let bytes = slice::from_raw_parts(ptr, len);
    std::str::from_utf8(bytes).map_err(|e| format!("invalid utf-8 input: {e}"))
}

/// Allocate `len` bytes in WASM linear memory for host-to-WASM string passing.
#[no_mangle]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    let size = len.max(1);
    let Ok(layout) = std::alloc::Layout::from_size_align(size, 1) else {
        return std::ptr::null_mut();
    };
    // SAFETY: `size >= 1` and `align == 1` is a valid non-zero layout.
    unsafe { std::alloc::alloc(layout) }
}

/// Free a buffer previously allocated by [`wasm_alloc`].
///
/// # Safety
/// `ptr` must have been returned by `wasm_alloc(len)` and not already freed.
#[no_mangle]
pub unsafe extern "C" fn wasm_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let size = len.max(1);
        if let Ok(layout) = std::alloc::Layout::from_size_align(size, 1) {
            std::alloc::dealloc(ptr, layout);
        }
    }
}

/// Release any heap capacity retained by the thread-local result and error buffers.
#[no_mangle]
pub extern "C" fn wasm_clear() {
    LAST_RESULT.with(|r| *r.borrow_mut() = Vec::new());
    LAST_ERROR.with(|e| *e.borrow_mut() = Vec::new());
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
}

fn format_measure_map_meta_json(
    used_lenient: bool,
    staff_to_xml_part: &[usize],
    measure_index_map: &[decode::MeasureIndexMapEntry],
) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(
        64 + staff_to_xml_part.len() * 4 + measure_index_map.len() * 112,
    );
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
pub fn compile_bekern_to_mscz_and_musicxml_with_metadata_v2(
    bekern_text: &str,
    metadata: &ScoreMetadata,
    lenient: bool,
) -> Result<(Vec<u8>, String, String), String> {
    let (mut decoded, mut measure_index_map) = if lenient {
        let trimmed = bekern_text.trim();
        if trimmed.is_empty() {
            return Err("empty bekern token stream".to_string());
        }
        let (inp, _warnings, map) = decode::decode_bekern_unmerged_lenient_with_map(trimmed)?;
        (inp, map)
    } else {
        let cleaned = stitch_uni_bekern(bekern_text);
        if cleaned.is_empty() {
            return Err("empty bekern token stream".to_string());
        }
        decode::decode_bekern_unmerged_with_map(&cleaned)?
    };
    metadata.apply_to(&mut decoded);
    resolve_named_instruments(&mut decoded);
    if is_empty_score_input(&decoded) {
        let title_str = decoded.title.as_deref().unwrap_or("Untitled");
        let mscx = to_empty_mscx(title_str);
        let mscz = pack_mscz_for_title(title_str, &mscx)?;
        let xml = to_empty_musicxml(title_str);
        let meta_json = format_measure_map_meta_json(lenient, &[], &[]);
        return Ok((mscz, xml, meta_json));
    }
    let (score, mut losses) = parse_score(&decoded)?;
    let staff_to_xml = crate::staff_to_xml_part(&score.parts);
    let windows_len = score.measure_windows().len();
    let parts_len = score.parts.len();
    measure_index_map
        .retain(|e| e.staff_index < parts_len && e.measure_list_index < windows_len);
    let mscx = to_mscx(&score, &mut losses);
    let mscz = pack_mscz(&score, &mscx)?;
    let xml = to_musicxml(&score, &mut losses);
    let meta_json = format_measure_map_meta_json(lenient, &staff_to_xml, &measure_index_map);
    Ok((mscz, xml, meta_json))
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
    let bekern = match read_utf8_arg(bekern_ptr, bekern_len) {
        Ok(s) => s,
        Err(e) => return set_error(e),
    };
    let meta_kv = match read_utf8_arg(meta_kv_ptr, meta_kv_len) {
        Ok(s) => s,
        Err(e) => return set_error(e),
    };
    let metadata = ScoreMetadata::from_kv_lines(meta_kv);
    match compile_bekern_to_mscz_and_musicxml_with_metadata_v2(bekern, &metadata, lenient != 0) {
        Ok((mscz, xml, meta_json)) => {
            frame_mscz_and_musicxml_with_metadata_v2(mscz, xml, meta_json)
        }
        Err(e) => set_error(e),
    }
}

/// Validate UTF-8 `bekern+` syntax without serializing `.mscx`/MusicXML/ZIP.
/// Returns `1` on success, or `0` on error (inspect [`wasm_error_ptr`] /
/// [`wasm_error_len`]).
///
/// # Safety
/// `bekern_ptr` must be valid for `bekern_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn validate_bekern_syntax(
    bekern_ptr: *const u8,
    bekern_len: usize,
) -> u32 {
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
}

/// Stitch newline-separated per-page `bekern+` streams into a single `<page>`-joined
/// multi-page `bekern+` stream with carried-over headers.
/// Returns the output byte length on success, or `0` on error.
///
/// # Safety
/// `pages_ptr` must be valid for `pages_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn stitch_pages_bekern(
    pages_ptr: *const u8,
    pages_len: usize,
) -> usize {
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
}

/// Zero-dependency recursive-descent parser for opt-in `overlay_json`.
/// Accepts either `[ { ... }, ... ]` or `{ "annotations": [ { ... }, ... ] }`.
struct OverlayJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> OverlayJsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), String> {
        self.skip_ws();
        if self.peek() == Some(b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!(
                "invalid overlay JSON: expected '{}' at byte {}",
                b as char, self.pos
            ))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.peek() != Some(b'"') {
            return Err(format!(
                "invalid overlay JSON: expected string at byte {}",
                self.pos
            ));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .bytes
                    .get(self.pos)
                    .ok_or_else(|| "invalid overlay JSON: unterminated escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let combined = 0x10000
                                        + (((code as u32 - 0xD800) << 10)
                                            | (low as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(combined) {
                                        out.push(ch);
                                    }
                                } else {
                                    return Err(
                                        "invalid overlay JSON: invalid low surrogate".to_string(),
                                    );
                                }
                            } else {
                                return Err(
                                    "invalid overlay JSON: unpaired high surrogate".to_string(),
                                );
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        } else {
                            return Err("invalid overlay JSON: invalid unicode scalar".to_string());
                        }
                    }
                    _ => {
                        return Err(format!(
                            "invalid overlay JSON: unsupported escape '\\{}'",
                            esc as char
                        ));
                    }
                }
            } else if b < 0x20 {
                return Err("invalid overlay JSON: unescaped control character".to_string());
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|e| format!("invalid overlay JSON utf-8: {e}"))?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("invalid overlay JSON: unterminated string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "invalid overlay JSON: truncated \\u escape".to_string())?;
        let s = std::str::from_utf8(slice)
            .map_err(|_| "invalid overlay JSON: non-ascii \\u escape".to_string())?;
        let val = u16::from_str_radix(s, 16)
            .map_err(|_| "invalid overlay JSON: invalid hex in \\u escape".to_string())?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_usize(&mut self) -> Result<usize, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!(
                "invalid overlay JSON: expected non-negative integer at byte {}",
                self.pos
            ));
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(format!(
                "invalid overlay JSON: expected integer, found float at byte {}",
                self.pos
            ));
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        s.parse::<usize>()
            .map_err(|_| format!("invalid overlay JSON: integer out of range {s:?}"))
    }

    fn consume_literal(&mut self, lit: &[u8]) -> bool {
        self.skip_ws();
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            true
        } else {
            false
        }
    }

    fn skip_value(&mut self) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect_byte(b':')?;
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(format!(
                                "invalid overlay JSON: expected ',' or '}}' at byte {}",
                                self.pos
                            ));
                        }
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    self.skip_ws();
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => {
                            return Err(format!(
                                "invalid overlay JSON: expected ',' or ']' at byte {}",
                                self.pos
                            ));
                        }
                    }
                }
            }
            Some(b't') if self.consume_literal(b"true") => Ok(()),
            Some(b'f') if self.consume_literal(b"false") => Ok(()),
            Some(b'n') if self.consume_literal(b"null") => Ok(()),
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                if self.peek() == Some(b'-') {
                    self.pos += 1;
                }
                let digits_start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                if self.pos == digits_start {
                    return Err(format!(
                        "invalid overlay JSON: malformed number at byte {start}"
                    ));
                }
                if self.peek() == Some(b'.') {
                    self.pos += 1;
                    let frac_start = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == frac_start {
                        return Err(format!(
                            "invalid overlay JSON: malformed fraction at byte {start}"
                        ));
                    }
                }
                if matches!(self.peek(), Some(b'e' | b'E')) {
                    self.pos += 1;
                    if matches!(self.peek(), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    let exp_start = self.pos;
                    while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == exp_start {
                        return Err(format!(
                            "invalid overlay JSON: malformed exponent at byte {start}"
                        ));
                    }
                }
                Ok(())
            }
            _ => Err(format!(
                "invalid overlay JSON: unexpected token at byte {}",
                self.pos
            )),
        }
    }

    fn parse_string_array(&mut self) -> Result<Vec<String>, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_string()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(items);
                }
                _ => {
                    return Err(format!(
                        "invalid overlay JSON: expected ',' or ']' in note_hints at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_annotation(&mut self) -> Result<crate::MeasureUncertaintyAnnotation, String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut part_index: Option<usize> = None;
        let mut measure_list_index: Option<usize> = None;
        let mut level: Option<String> = None;
        let mut label: Option<String> = None;
        let mut note_hints: Vec<String> = Vec::new();
        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "part_index" => part_index = Some(self.parse_usize()?),
                    "measure_list_index" => measure_list_index = Some(self.parse_usize()?),
                    "level" => level = Some(self.parse_string()?),
                    "label" => {
                        if self.consume_literal(b"null") {
                            label = None;
                        } else {
                            label = Some(self.parse_string()?);
                        }
                    }
                    "note_hints" => {
                        if self.consume_literal(b"null") {
                            note_hints.clear();
                        } else {
                            note_hints = self.parse_string_array()?;
                        }
                    }
                    _ => self.skip_value()?,
                }
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => {
                        return Err(format!(
                            "invalid overlay JSON: expected ',' or '}}' in annotation at byte {}",
                            self.pos
                        ));
                    }
                }
            }
        }
        self.expect_byte(b'}')?;
        let part_index =
            part_index.ok_or_else(|| "invalid overlay JSON: missing part_index".to_string())?;
        let measure_list_index = measure_list_index
            .ok_or_else(|| "invalid overlay JSON: missing measure_list_index".to_string())?;
        let level = level.ok_or_else(|| "invalid overlay JSON: missing level".to_string())?;
        if crate::UncertaintyLevel::parse(&level).is_none() {
            return Err(format!(
                "invalid overlay JSON: unsupported level {level:?} (expected \"amber\" or \"red\")"
            ));
        }
        Ok(crate::MeasureUncertaintyAnnotation {
            part_index,
            measure_list_index,
            level,
            label,
            note_hints,
        })
    }

    fn parse_annotation_array(&mut self) -> Result<Vec<crate::MeasureUncertaintyAnnotation>, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut anns = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(anns);
        }
        loop {
            anns.push(self.parse_annotation()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(anns);
                }
                _ => {
                    return Err(format!(
                        "invalid overlay JSON: expected ',' or ']' at byte {}",
                        self.pos
                    ));
                }
            }
        }
    }

    fn parse_overlay(&mut self) -> Result<crate::UncertaintyOverlay, String> {
        self.skip_ws();
        let annotations = match self.peek() {
            None => Vec::new(),
            Some(b'[') => self.parse_annotation_array()?,
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                let mut anns = Vec::new();
                if self.peek() != Some(b'}') {
                    loop {
                        let key = self.parse_string()?;
                        self.expect_byte(b':')?;
                        if key == "annotations" {
                            anns = self.parse_annotation_array()?;
                        } else {
                            self.skip_value()?;
                        }
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b'}') => break,
                            _ => {
                                return Err(format!(
                                    "invalid overlay JSON: expected ',' or '}}' at byte {}",
                                    self.pos
                                ));
                            }
                        }
                    }
                }
                self.expect_byte(b'}')?;
                anns
            }
            _ => {
                return Err(format!(
                    "invalid overlay JSON: expected '[' or '{{' at byte {}",
                    self.pos
                ));
            }
        };
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!(
                "invalid overlay JSON: trailing bytes at byte {}",
                self.pos
            ));
        }
        Ok(crate::UncertaintyOverlay { annotations })
    }
}

/// Parse an opt-in uncertainty overlay JSON string (array of annotations or
/// `{"annotations":[...]}` wrapper). Empty/whitespace input returns an empty overlay.
pub fn parse_uncertainty_overlay_json(json: &str) -> Result<crate::UncertaintyOverlay, String> {
    if json.trim().is_empty() {
        return Ok(crate::UncertaintyOverlay::default());
    }
    OverlayJsonParser::new(json).parse_overlay()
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
                    let part_ordinal = part
                        .full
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
        let mscx = to_empty_mscx(t);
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
        let mscx = to_empty_mscx(t);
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
        let framed = unsafe {
            slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec()
        };
        assert_eq!(framed.len(), total_len);
        let mscz_len = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        assert!(mscz_len > 0 && 4 + mscz_len < framed.len());
        let mscz_bytes = &framed[4..4 + mscz_len];
        let xml = std::str::from_utf8(&framed[4 + mscz_len..]).unwrap();

        assert!(!has_errors(&validate_mscz(mscz_bytes)));
        assert!(!has_errors(&validate_musicxml(xml)));
        assert_eq!(mscz_bytes, compile_bekern_to_mscz(bekern, Some(title)).unwrap());
        assert_eq!(xml, compile_bekern_to_musicxml(bekern, Some(title)).unwrap());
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
        let mscz_tr = compile_bekern_to_mscz_with_meta(
            bekern,
            Some("Alto Solo"),
            Some("Alto Sax 1"),
            None,
        )
        .unwrap();
        let contents_tr = crate::read_mscz(&mscz_tr).unwrap();
        assert!(contents_tr.mscx.contains("<shortName>A. Sax.</shortName>"));
        assert!(contents_tr.mscx.contains("<transposeDiatonic>-5</transposeDiatonic>"));
        assert!(contents_tr.mscx.contains("<transposeChromatic>-9</transposeChromatic>"));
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
        assert_eq!(stitched.matches("<group>").count(), 1, "stitched: {stitched}");
        assert_eq!(stitched.matches("<part>").count(), 2, "stitched: {stitched}");
        assert_eq!(stitched.matches("key+0").count(), 1, "stitched: {stitched}");
        assert_eq!(stitched.matches("key+2").count(), 1, "stitched: {stitched}");
        assert_eq!(stitched.matches("<transpose>").count(), 1, "stitched: {stitched}");
        let (mscz, xml) = compile_bekern_to_mscz_and_musicxml(raw, Some("Full Multi")).unwrap();
        assert!(!has_errors(&validate_mscz(&mscz)));
        assert!(!has_errors(&validate_musicxml(&xml)));
    }

    #[test]
    fn wasm_empty_zero_note_score_compiles_to_valid_mscz_and_musicxml() {
        let bekern = "clef-G-2 key+0 time-4-4";
        let mscz = compile_bekern_to_mscz(bekern, Some("Abstained")).unwrap();
        let contents = crate::read_mscz(&mscz).unwrap();
        assert!(contents.mscx.contains("<museScore"));
        assert!(contents.mscx.contains("<metaTag name=\"workTitle\">Abstained</metaTag>"));
        let mscz_meta = compile_bekern_to_mscz_with_meta(bekern, Some("Abstained"), None, None).unwrap();
        assert_eq!(crate::read_mscz(&mscz_meta).unwrap().mscx, contents.mscx);
        let (mscz_f, xml_f) = compile_bekern_to_mscz_and_musicxml(bekern, Some("Abstained")).unwrap();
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
        assert!(bytes.len() > 100 && &bytes[0..2] == b"PK", "expected valid ZIP/.mscz");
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
        let framed = unsafe {
            std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec()
        };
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
        assert!(contents.mscx.contains("<metaTag name=\"workTitle\">Autumn Leaves &amp; &lt;Stars&gt;</metaTag>"));
        assert!(contents.mscx.contains("<metaTag name=\"subtitle\">Op. 12 &quot;Nocturne&quot;</metaTag>"));
        assert!(contents.mscx.contains("<metaTag name=\"composer\">J. Doe</metaTag>"));
        assert!(contents.mscx.contains("<metaTag name=\"lyricist\">A. Poet</metaTag>"));
        assert!(contents.mscx.contains("<metaTag name=\"arranger\">B. Arranger</metaTag>"));
        assert!(contents.mscx.contains("<metaTag name=\"copyright\">© 2026 Public Domain</metaTag>"));
        assert!(contents.mscx.contains("<metaTag name=\"pageNumber\">7</metaTag>"));
        assert!(contents.mscx.contains("<oddFooterC>$C</oddFooterC>"));
        assert!(contents.mscx.contains("<pageNumberOffset>6</pageNumberOffset>"));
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
        let framed = unsafe {
            std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec()
        };
        assert_eq!(framed.len(), framed_len);
        let mscz_len = u32::from_le_bytes([framed[0], framed[1], framed[2], framed[3]]) as usize;
        let xml_len = u32::from_le_bytes([framed[4], framed[5], framed[6], framed[7]]) as usize;
        assert!(8 + mscz_len + xml_len < framed.len());

        let mscz_bytes = &framed[8..8 + mscz_len];
        let xml = std::str::from_utf8(&framed[8 + mscz_len..8 + mscz_len + xml_len])
            .expect("utf-8 musicxml");
        let meta_json = std::str::from_utf8(&framed[8 + mscz_len + xml_len..])
            .expect("utf-8 meta json");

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
        let map = meta["measure_index_map"].as_array().expect("measure_index_map array");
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
        assert!(bar3.iter().all(|e| e["measure_list_index"] == 2 && e["xml_measure_1based"] == 3));
        let bar4: Vec<_> = map.iter().filter(|e| e["bekern_bar_index"] == 3).collect();
        assert_eq!(bar4.len(), 3);
        assert!(bar4.iter().all(|e| e["measure_list_index"] == 6 && e["xml_measure_1based"] == 7));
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
        let framed = unsafe {
            std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec()
        };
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
        let e_framed = unsafe {
            std::slice::from_raw_parts(wasm_result_ptr(), wasm_result_len()).to_vec()
        };
        let e_mscz = u32::from_le_bytes([e_framed[0], e_framed[1], e_framed[2], e_framed[3]]) as usize;
        let e_xml = u32::from_le_bytes([e_framed[4], e_framed[5], e_framed[6], e_framed[7]]) as usize;
        let e_meta: serde_json::Value =
            serde_json::from_str(std::str::from_utf8(&e_framed[8 + e_mscz + e_xml..]).unwrap()).unwrap();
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
        assert!(!has_errors(&issues), "annotated mscz validation failed: {issues:?}");

        let ann_mscx = crate::read_mscz(&ann_bytes).expect("read annotated").mscx;
        // Split top-level `<Score> ... <Staff id="1"> ... <Staff id="2"> ... <Staff id="3">`.
        let score_body = ann_mscx.split("<VBox>").nth(1).unwrap_or(&ann_mscx);
        let staff_chunks: Vec<&str> = ann_mscx.split("\n    <Staff id=\"").skip(1).collect();
        // Skip Part-definition `<Staff id="` (indented 6 spaces, not 4); take only Score's 4-space `<Staff id="`.
        assert_eq!(staff_chunks.len(), 3, "expected 3 score staves (Piano RH, Piano LH, Trumpet): {score_body}");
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
                assert!(body.contains("<color r=\"217\" g=\"119\" b=\"6\" a=\"255\"/>"), "visible rest uncolored: {body}");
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
        assert!(err_msg.contains("unsupported level"), "unexpected error: {err_msg}");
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

        assert!(parse_uncertainty_overlay_json(r#"[{"part_index":-1,"measure_list_index":0,"level":"amber"}]"#).is_err());
        assert!(parse_uncertainty_overlay_json(r#"[{"part_index":0,"measure_list_index":0.5,"level":"amber"}]"#).is_err());
        assert!(parse_uncertainty_overlay_json(r#"[{"part_index":0,"measure_list_index":0}]"#).is_err());
        assert!(parse_uncertainty_overlay_json(r#"[] trailing"#).is_err());
    }
}
