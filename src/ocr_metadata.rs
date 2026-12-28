//! Unified OCR lexicons, tag validators, page metadata extractor & MusicXML injector.
//!
//! Pure std Rust + `serde` (`serde_json` gated behind
//! `#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]`),
//! with zero `regex` or `unicode-normalization` dependencies so `.wasm` stays
//! small. Unifies the superset of rules from:
//! - `contracts/ocr_metadata_filters.json`
//! - `schemas/page_metadata.schema.json`
//! - `tmp-train/mvd/ocr_lexicons.py`
//! - `tmp-train/mvd/ocr_page_metadata.py`
//! - `web/src/page_metadata.ts`
//! - `web/src/ocr_engine.ts`

use serde::{Deserialize, Serialize};

pub const TEXT_SPAN_CLOSE_TOKEN: &str = "</text_span>";

// ---------------------------------------------------------------------------
// Character / Word / Pattern Helpers (zero-regex pure std)
// ---------------------------------------------------------------------------

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_combining_mark(c: char) -> bool {
    let cp = c as u32;
    (0x0300..=0x036F).contains(&cp)
        || (0x1AB0..=0x1AFF).contains(&cp)
        || (0x1DC0..=0x1DFF).contains(&cp)
        || (0x20D0..=0x20FF).contains(&cp)
        || (0xFE20..=0xFE2F).contains(&cp)
}

/// Normalize common NFD `(base, combining_mark)` pairs to precomposed NFC so
/// Estonian/German/French/Slavic/Hungarian/Romanian titles & tempo words retain
/// their accents without pulling in `unicode-normalization`.
fn combine_nfd_pair(base: char, mark: char) -> Option<char> {
    match (base, mark) {
        // Grave \u0300
        ('A', '\u{0300}') => Some('À'),
        ('E', '\u{0300}') => Some('È'),
        ('I', '\u{0300}') => Some('Ì'),
        ('O', '\u{0300}') => Some('Ò'),
        ('U', '\u{0300}') => Some('Ù'),
        ('a', '\u{0300}') => Some('à'),
        ('e', '\u{0300}') => Some('è'),
        ('i', '\u{0300}') => Some('ì'),
        ('o', '\u{0300}') => Some('ò'),
        ('u', '\u{0300}') => Some('ù'),
        // Acute \u0301
        ('A', '\u{0301}') => Some('Á'),
        ('C', '\u{0301}') => Some('Ć'),
        ('E', '\u{0301}') => Some('É'),
        ('I', '\u{0301}') => Some('Í'),
        ('L', '\u{0301}') => Some('Ĺ'),
        ('N', '\u{0301}') => Some('Ń'),
        ('O', '\u{0301}') => Some('Ó'),
        ('R', '\u{0301}') => Some('Ŕ'),
        ('S', '\u{0301}') => Some('Ś'),
        ('U', '\u{0301}') => Some('Ú'),
        ('Y', '\u{0301}') => Some('Ý'),
        ('Z', '\u{0301}') => Some('Ź'),
        ('a', '\u{0301}') => Some('á'),
        ('c', '\u{0301}') => Some('ć'),
        ('e', '\u{0301}') => Some('é'),
        ('i', '\u{0301}') => Some('í'),
        ('l', '\u{0301}') => Some('ĺ'),
        ('n', '\u{0301}') => Some('ń'),
        ('o', '\u{0301}') => Some('ó'),
        ('r', '\u{0301}') => Some('ŕ'),
        ('s', '\u{0301}') => Some('ś'),
        ('u', '\u{0301}') => Some('ú'),
        ('y', '\u{0301}') => Some('ý'),
        ('z', '\u{0301}') => Some('ź'),
        // Circumflex \u0302
        ('A', '\u{0302}') => Some('Â'),
        ('C', '\u{0302}') => Some('Ĉ'),
        ('E', '\u{0302}') => Some('Ê'),
        ('G', '\u{0302}') => Some('Ĝ'),
        ('H', '\u{0302}') => Some('Ĥ'),
        ('I', '\u{0302}') => Some('Î'),
        ('J', '\u{0302}') => Some('Ĵ'),
        ('O', '\u{0302}') => Some('Ô'),
        ('S', '\u{0302}') => Some('Ŝ'),
        ('U', '\u{0302}') => Some('Û'),
        ('W', '\u{0302}') => Some('Ŵ'),
        ('Y', '\u{0302}') => Some('Ŷ'),
        ('a', '\u{0302}') => Some('â'),
        ('c', '\u{0302}') => Some('ĉ'),
        ('e', '\u{0302}') => Some('ê'),
        ('g', '\u{0302}') => Some('ĝ'),
        ('h', '\u{0302}') => Some('ĥ'),
        ('i', '\u{0302}') => Some('î'),
        ('j', '\u{0302}') => Some('ĵ'),
        ('o', '\u{0302}') => Some('ô'),
        ('s', '\u{0302}') => Some('ŝ'),
        ('u', '\u{0302}') => Some('û'),
        ('w', '\u{0302}') => Some('ŵ'),
        ('y', '\u{0302}') => Some('ŷ'),
        // Tilde \u0303
        ('A', '\u{0303}') => Some('Ã'),
        ('I', '\u{0303}') => Some('Ĩ'),
        ('N', '\u{0303}') => Some('Ñ'),
        ('O', '\u{0303}') => Some('Õ'),
        ('U', '\u{0303}') => Some('Ũ'),
        ('a', '\u{0303}') => Some('ã'),
        ('i', '\u{0303}') => Some('ĩ'),
        ('n', '\u{0303}') => Some('ñ'),
        ('o', '\u{0303}') => Some('õ'),
        ('u', '\u{0303}') => Some('ũ'),
        // Macron \u0304
        ('A', '\u{0304}') => Some('Ā'),
        ('E', '\u{0304}') => Some('Ē'),
        ('I', '\u{0304}') => Some('Ī'),
        ('O', '\u{0304}') => Some('Ō'),
        ('U', '\u{0304}') => Some('Ū'),
        ('a', '\u{0304}') => Some('ā'),
        ('e', '\u{0304}') => Some('ē'),
        ('i', '\u{0304}') => Some('ī'),
        ('o', '\u{0304}') => Some('ō'),
        ('u', '\u{0304}') => Some('ū'),
        // Breve \u0306
        ('A', '\u{0306}') => Some('Ă'),
        ('G', '\u{0306}') => Some('Ğ'),
        ('a', '\u{0306}') => Some('ă'),
        ('g', '\u{0306}') => Some('ğ'),
        ('И', '\u{0306}') => Some('Й'),
        ('и', '\u{0306}') => Some('й'),
        // Dot above \u0307
        ('E', '\u{0307}') => Some('Ė'),
        ('Z', '\u{0307}') => Some('Ż'),
        ('e', '\u{0307}') => Some('ė'),
        ('z', '\u{0307}') => Some('ż'),
        // Diaeresis / Umlaut \u0308
        ('A', '\u{0308}') => Some('Ä'),
        ('E', '\u{0308}') => Some('Ë'),
        ('I', '\u{0308}') => Some('Ï'),
        ('O', '\u{0308}') => Some('Ö'),
        ('U', '\u{0308}') => Some('Ü'),
        ('Y', '\u{0308}') => Some('Ÿ'),
        ('a', '\u{0308}') => Some('ä'),
        ('e', '\u{0308}') => Some('ë'),
        ('i', '\u{0308}') => Some('ï'),
        ('o', '\u{0308}') => Some('ö'),
        ('u', '\u{0308}') => Some('ü'),
        ('y', '\u{0308}') => Some('ÿ'),
        ('Е', '\u{0308}') => Some('Ё'),
        ('е', '\u{0308}') => Some('ё'),
        // Ring above \u030A
        ('A', '\u{030A}') => Some('Å'),
        ('U', '\u{030A}') => Some('Ů'),
        ('a', '\u{030A}') => Some('å'),
        ('u', '\u{030A}') => Some('ů'),
        // Double acute \u030B
        ('O', '\u{030B}') => Some('Ő'),
        ('U', '\u{030B}') => Some('Ű'),
        ('o', '\u{030B}') => Some('ő'),
        ('u', '\u{030B}') => Some('ű'),
        // Caron \u030C
        ('C', '\u{030C}') => Some('Č'),
        ('D', '\u{030C}') => Some('Ď'),
        ('E', '\u{030C}') => Some('Ě'),
        ('N', '\u{030C}') => Some('Ň'),
        ('R', '\u{030C}') => Some('Ř'),
        ('S', '\u{030C}') => Some('Š'),
        ('T', '\u{030C}') => Some('Ť'),
        ('Z', '\u{030C}') => Some('Ž'),
        ('c', '\u{030C}') => Some('č'),
        ('d', '\u{030C}') => Some('ď'),
        ('e', '\u{030C}') => Some('ě'),
        ('n', '\u{030C}') => Some('ň'),
        ('r', '\u{030C}') => Some('ř'),
        ('s', '\u{030C}') => Some('š'),
        ('t', '\u{030C}') => Some('ť'),
        ('z', '\u{030C}') => Some('ž'),
        // Comma below \u0326 / Cedilla \u0327 / Ogonek \u0328
        ('S', '\u{0326}') => Some('Ș'),
        ('T', '\u{0326}') => Some('Ț'),
        ('s', '\u{0326}') => Some('ș'),
        ('t', '\u{0326}') => Some('ț'),
        ('C', '\u{0327}') => Some('Ç'),
        ('S', '\u{0327}') => Some('Ş'),
        ('T', '\u{0327}') => Some('Ţ'),
        ('c', '\u{0327}') => Some('ç'),
        ('s', '\u{0327}') => Some('ş'),
        ('t', '\u{0327}') => Some('ţ'),
        ('A', '\u{0328}') => Some('Ą'),
        ('E', '\u{0328}') => Some('Ę'),
        ('I', '\u{0328}') => Some('Į'),
        ('U', '\u{0328}') => Some('Ų'),
        ('a', '\u{0328}') => Some('ą'),
        ('e', '\u{0328}') => Some('ę'),
        ('i', '\u{0328}') => Some('į'),
        ('u', '\u{0328}') => Some('ų'),
        _ => None,
    }
}

fn is_zero_width_or_format_char(c: char) -> bool {
    matches!(
        c,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{200E}' | '\u{200F}' | '\u{FEFF}'
    )
}

/// Normalize OCR output to clean single-space UTF-8 without control chars,
/// stray combining marks, raw `<...>` bekern tags, or `@N` anchor tokens.
pub fn sanitize_ocr_text(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    // 1. Fold known NFD pairs -> NFC, strip stray combining marks & control chars
    let mut normalized = String::with_capacity(text.len());
    let mut prev_char: Option<char> = None;
    for ch in text.chars() {
        if is_combining_mark(ch) {
            if let Some(base) = prev_char {
                if let Some(combined) = combine_nfd_pair(base, ch) {
                    prev_char = Some(combined);
                }
            }
            continue;
        }
        if let Some(p) = prev_char.take() {
            normalized.push(p);
        }
        if ch == '\n' || ch == '\r' || ch == '\t' {
            normalized.push(' ');
        } else if ch.is_control() || is_zero_width_or_format_char(ch) {
            continue;
        } else {
            prev_char = Some(ch);
        }
    }
    if let Some(p) = prev_char {
        normalized.push(p);
    }

    // 2. Strip </text_span> and <...> tags
    let no_close = normalized.replace(TEXT_SPAN_CLOSE_TOKEN, " ");
    let mut stripped_tags = String::with_capacity(no_close.len());
    let bytes = no_close.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_end) = no_close[i + 1..].find('>') {
                if !no_close[i + 1..i + 1 + rel_end].contains('<') {
                    stripped_tags.push(' ');
                    i = i + 1 + rel_end + 1;
                    continue;
                }
            }
        }
        let ch = no_close[i..].chars().next().unwrap();
        stripped_tags.push(ch);
        i += ch.len_utf8();
    }

    // 3. Strip standalone `@N` anchor tokens and collapse whitespace
    let mut out = String::with_capacity(stripped_tags.len());
    for tok in stripped_tags.split_whitespace() {
        if let Some(rest) = tok.strip_prefix('@') {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                continue;
            }
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

/// Fold Latin/Estonian/German/French/Slavic/Hungarian/Romanian accented letters
/// to ASCII lowercase (including `ß -> ss`), and lowercase Cyrillic/Greek cleanly
/// without requiring `unicode-normalization`.
fn fold_accents_lower(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if is_combining_mark(ch) {
            continue;
        }
        match ch {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ä' | 'à' | 'á' | 'â' | 'ã' | 'å' | 'ā' | 'ă' | 'ą' | 'Ä' | 'À' | 'Á' | 'Â' | 'Ã'
            | 'Å' | 'Ā' | 'Ă' | 'Ą' => out.push('a'),
            'æ' | 'Æ' => out.push_str("ae"),
            'ç' | 'ć' | 'č' | 'ĉ' | 'ċ' | 'Ç' | 'Ć' | 'Č' | 'Ĉ' | 'Ċ' => out.push('c'),
            'ď' | 'đ' | 'Ď' | 'Đ' => out.push('d'),
            'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' | 'È' | 'É' | 'Ê' | 'Ë' | 'Ē'
            | 'Ĕ' | 'Ė' | 'Ę' | 'Ě' => out.push('e'),
            'ĝ' | 'ğ' | 'ġ' | 'ģ' | 'Ĝ' | 'Ğ' | 'Ġ' | 'Ģ' => out.push('g'),
            'ĥ' | 'ħ' | 'Ĥ' | 'Ħ' => out.push('h'),
            'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' | 'Ì' | 'Í' | 'Î' | 'Ï' | 'Ĩ'
            | 'Ī' | 'Ĭ' | 'Į' | 'İ' => out.push('i'),
            'ĵ' | 'Ĵ' => out.push('j'),
            'ķ' | 'Ķ' => out.push('k'),
            'ĺ' | 'ļ' | 'ľ' | 'ŀ' | 'ł' | 'Ĺ' | 'Ļ' | 'Ľ' | 'Ŀ' | 'Ł' => out.push('l'),
            'ñ' | 'ń' | 'ņ' | 'ň' | 'Ñ' | 'Ń' | 'Ņ' | 'Ň' => out.push('n'),
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö'
            | 'Ø' | 'Ō' | 'Ŏ' | 'Ő' => out.push('o'),
            'œ' | 'Œ' => out.push_str("oe"),
            'ŕ' | 'ŗ' | 'ř' | 'Ŕ' | 'Ŗ' | 'Ř' => out.push('r'),
            'ś' | 'ŝ' | 'ş' | 'š' | 'ș' | 'Ś' | 'Ŝ' | 'Ş' | 'Š' | 'Ș' => out.push('s'),
            'ţ' | 'ť' | 'ŧ' | 'ț' | 'Ţ' | 'Ť' | 'Ŧ' | 'Ț' => out.push('t'),
            'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' | 'Ù' | 'Ú' | 'Û' | 'Ü'
            | 'Ũ' | 'Ū' | 'Ŭ' | 'Ů' | 'Ű' | 'Ų' => out.push('u'),
            'ŵ' | 'Ŵ' => out.push('w'),
            'ý' | 'ÿ' | 'ŷ' | 'Ý' | 'Ÿ' | 'Ŷ' => out.push('y'),
            'ź' | 'ż' | 'ž' | 'Ź' | 'Ż' | 'Ž' => out.push('z'),
            _ => {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

fn contains_word_ci(lower_haystack: &str, lower_word: &str) -> bool {
    if lower_word.is_empty() {
        return false;
    }
    for (idx, _) in lower_haystack.match_indices(lower_word) {
        let before_ok = lower_haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        let after_ok = lower_haystack[idx + lower_word.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_word_char(c));
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// Match a sequence of lowercase words separated by `>= 1` whitespace, with
/// outer word boundaries.
fn find_word_phrase_ci(lower_haystack: &str, words: &[&str]) -> Option<(usize, usize)> {
    if words.is_empty() {
        return None;
    }
    let first = words[0];
    for (start, _) in lower_haystack.match_indices(first) {
        let before_ok = lower_haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        if !before_ok {
            continue;
        }
        let mut cursor = start + first.len();
        let mut matched = true;
        for &w in &words[1..] {
            let rest = &lower_haystack[cursor..];
            let ws_len = rest
                .char_indices()
                .take_while(|&(_, c)| c.is_whitespace())
                .last()
                .map(|(i, c)| i + c.len_utf8())
                .unwrap_or(0);
            if ws_len == 0 {
                matched = false;
                break;
            }
            cursor += ws_len;
            if !lower_haystack[cursor..].starts_with(w) {
                matched = false;
                break;
            }
            cursor += w.len();
        }
        if matched {
            let after_ok = lower_haystack[cursor..]
                .chars()
                .next()
                .is_none_or(|c| !is_word_char(c));
            if after_ok {
                return Some((start, cursor));
            }
        }
    }
    None
}

fn contains_phrase_ci(lower_haystack: &str, words: &[&str]) -> bool {
    find_word_phrase_ci(lower_haystack, words).is_some()
}

fn is_musical_note_glyph_char(c: char) -> bool {
    let o = c as u32;
    (0x2669..=0x266F).contains(&o)
        || (0x1D157..=0x1D164).contains(&o)
        || (0xE0A0..=0xE0FF).contains(&o)
        || (0xE1D0..=0xE1FF).contains(&o)
        || (0xECA0..=0xECBF).contains(&o)
}

fn is_metronome_eq(s: &str) -> bool {
    let b = s.as_bytes();
    for (i, &ch) in b.iter().enumerate() {
        if ch == b'=' {
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            let d_start = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let d_len = j - d_start;
            if (2..=3).contains(&d_len) {
                let after_ok = s[j..].chars().next().is_none_or(|c| !is_word_char(c));
                if after_ok {
                    return true;
                }
            }
        }
    }
    false
}

fn has_tempo_metronome_pattern(clean: &str) -> bool {
    let lower = clean.to_lowercase();
    let chars: Vec<(usize, char)> = lower.char_indices().collect();

    // 1. Note glyph followed by optional '.' + '=' / '≈'
    for (idx, &(_, ch)) in chars.iter().enumerate() {
        if is_musical_note_glyph_char(ch) {
            let mut k = idx + 1;
            if k < chars.len() && chars[k].1 == '.' {
                k += 1;
            }
            while k < chars.len() && chars[k].1.is_whitespace() {
                k += 1;
            }
            if k < chars.len() && (chars[k].1 == '=' || chars[k].1 == '≈') {
                return true;
            }
        }
    }

    // 2. [whqes].? [=≈] (ca.?)? \d{2,3} OR bare [=≈] (ca.?)? \d{2,3}
    for (idx, &(byte_i, ch)) in chars.iter().enumerate() {
        if ch == '=' || ch == '≈' {
            let before_ok = if idx == 0 {
                true
            } else {
                let prev = chars[idx - 1].1;
                !prev.is_ascii_alphanumeric() || {
                    // check \b[whqes]\.?\s*[=≈]
                    let before_eq = lower[..byte_i].trim_end();
                    let base = before_eq.strip_suffix('.').unwrap_or(before_eq);
                    base.chars().next_back().is_some_and(|c| {
                        matches!(c, 'w' | 'h' | 'q' | 'e' | 's')
                            && base[..base.len() - 1]
                                .chars()
                                .next_back()
                                .is_none_or(|p| !is_word_char(p))
                    })
                }
            };
            if before_ok {
                let mut rest = lower[byte_i + ch.len_utf8()..].trim_start();
                if let Some(after_c) = rest.strip_prefix("ca.") {
                    rest = after_c.trim_start();
                } else if let Some(after_c) = rest.strip_prefix("ca") {
                    if after_c.starts_with(|c: char| c.is_whitespace() || c.is_ascii_digit()) {
                        rest = after_c.trim_start();
                    }
                } else if let Some(after_c) = rest.strip_prefix("c.") {
                    rest = after_c.trim_start();
                }
                let d_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
                if (2..=3).contains(&d_len)
                    && rest[d_len..]
                        .chars()
                        .next()
                        .is_none_or(|c| !is_word_char(c))
                {
                    return true;
                }
            }
        }
    }

    // 3. \b(bpm|m.m.|m. m.)\s*[:=]?\s*(note\s*[=≈]\s*)?\d{2,3}\b or \b\d{2,3}\s*bpm\b
    for prefix in &["bpm", "m.m.", "m. m.", "mm"] {
        for (start, _) in lower.match_indices(prefix) {
            let before_ok = lower[..start]
                .chars()
                .next_back()
                .is_none_or(|c| !is_word_char(c));
            if !before_ok {
                continue;
            }
            let mut rest = lower[start + prefix.len()..].trim_start();
            if let Some(r) = rest.strip_prefix(':').or_else(|| rest.strip_prefix('=')) {
                rest = r.trim_start();
            }
            if let Some(first_c) = rest.chars().next() {
                if is_musical_note_glyph_char(first_c) {
                    let after_note = rest[first_c.len_utf8()..].trim_start();
                    if let Some(r) = after_note
                        .strip_prefix('=')
                        .or_else(|| after_note.strip_prefix('≈'))
                    {
                        rest = r.trim_start();
                    }
                }
            }
            let d_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if (2..=3).contains(&d_len)
                && rest[d_len..]
                    .chars()
                    .next()
                    .is_none_or(|c| !is_word_char(c))
            {
                return true;
            }
        }
    }

    for (start, _) in lower.match_indices("bpm") {
        let after_ok = lower[start + 3..]
            .chars()
            .next()
            .is_none_or(|c| !is_word_char(c));
        if !after_ok {
            continue;
        }
        let before = lower[..start].trim_end();
        let d_len = before
            .bytes()
            .rev()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if (2..=3).contains(&d_len)
            && before[..before.len() - d_len]
                .chars()
                .next_back()
                .is_none_or(|c| !is_word_char(c))
        {
            return true;
        }
    }

    // 4. c. 120 / ca. 132 / circa 120 / approx. 120 (must NOT be followed by :dd like c. 3:35)
    for kw in &["circa", "approx.", "approx", "ca.", "ca", "c."] {
        for (start, _) in lower.match_indices(kw) {
            let before_ok = lower[..start]
                .chars()
                .next_back()
                .is_none_or(|c| c.is_whitespace() || matches!(c, '(' | '['));
            if !before_ok {
                continue;
            }
            let mut rest = lower[start + kw.len()..].trim_start();
            if let Some(r) = rest.strip_prefix('=') {
                rest = r.trim_start();
            }
            let d_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
            if (2..=3).contains(&d_len) {
                let mut after = &rest[d_len..];
                // optional range -132
                let trimmed_dash = after.trim_start();
                if let Some(r) = trimmed_dash
                    .strip_prefix('-')
                    .or_else(|| trimmed_dash.strip_prefix('–'))
                {
                    let r = r.trim_start();
                    let d2 = r.bytes().take_while(|b| b.is_ascii_digit()).count();
                    if (2..=3).contains(&d2) {
                        after = &r[d2..];
                    }
                }
                let after_trim = after.trim_start();
                if after_trim.starts_with(':') {
                    continue;
                }
                if after
                    .chars()
                    .next()
                    .is_none_or(|c| c.is_whitespace() || matches!(c, ')' | ']' | ',' | ';'))
                {
                    return true;
                }
            }
        }
    }

    false
}

// ---------------------------------------------------------------------------
// 1. Tempo Marking Classifier
// ---------------------------------------------------------------------------

const TEMPO_PHRASES: &[&str] = &[
    "in-1",
    "in-2",
    "in-3",
    "in-4",
    "in-one",
    "in-two",
    "in-three",
    "in-four",
    "a-piacere",
    "colla-voce",
    "colla-parte",
    "senza-misura",
    "con-brio",
    "con-fuoco",
    "con-moto",
    "con-spirito",
    "con-amore",
    "con-anima",
    "con-grazia",
    "con-espressione",
    "con-slancio",
    "laid-back",
    "with-energy",
    "with-solemnity",
    "with-feeling",
    "with-spirit",
    "with-vigor",
    "with-fire",
    "with-expression",
    "with-motion",
    "with-drive",
    "not-too-fast",
    "not-too-slow",
    "not-too-quickly",
    "l'istesso tempo",
    "lo stesso tempo",
    "istesso tempo",
    "a tempo",
    "in tempo",
    "tempo primo",
    "tempo giusto",
    "tempo comodo",
    "tempo commodo",
    "tempo rubato",
    "tempo ordinario",
    "tempo i",
    "tempo ii",
    "tempo 1",
    "tempo 2",
    "tempo-di-marcia",
    "tempo-di-valse",
    "tempo-di-valzer",
    "tempo-di-menuetto",
    "tempo-di-minuetto",
    "tempo-di-bolero",
    "tempo-di-gavotta",
    "tempo-di-polacca",
    "tempo-di-tango",
    "tempo-di-siciliana",
    "tempo-di-ballo",
    "tempo-di-bossa",
    "tempo-di-swing",
    "half-time shuffle",
    "half-time feel",
    "double-time feel",
    "double-time",
    "half-time",
    "2-beat feel",
    "two-beat feel",
    "even 8ths",
    "even eighths",
    "straight 8ths",
    "straight eighths",
    "swung 8ths",
    "swing 8ths",
    "straight 16ths",
    "straight sixteenths",
    "swung sixteenths",
    "swung 16ths",
    "bossa nova",
    "afro-cuban",
    "jazz waltz",
    "slow blues",
    "medium blues",
    "fast blues",
    "med-up swing",
    "medium-up swing",
    "med-up",
    "medium-up",
    "up-tempo",
    "uptempo",
    "med swin6",
    "med swing",
    "im-zeitmass",
    "nicht zu schnell",
    "nicht zu rasch",
    "nicht zu langsam",
    "un-peu-retenu",
    "sans-lenteur",
    "avec-mouvement",
    "mouvement-de-valse",
    "mouvement de marche",
    "не торопясь",
    "не слишком быстро",
    "не слишком медленно",
    "nie za szybko",
    "nu prea repede",
];

const TEMPO_HEAD_WORDS: &[&str] = &[
    // Italian
    "adagio",
    "adagietto",
    "adagissimo",
    "allegro",
    "allegretto",
    "allegrissimo",
    "andante",
    "andantino",
    "moderato",
    "largo",
    "larghetto",
    "larghissimo",
    "lento",
    "presto",
    "prestissimo",
    "prestamente",
    "vivace",
    "vivacissimo",
    "vivo",
    "grave",
    "maestoso",
    "agitato",
    "animato",
    "appassionato",
    "mosso",
    "rubato",
    "sostenuto",
    "scherzando",
    "tranquillo",
    "giocoso",
    "cantabile",
    "comodo",
    "commodo",
    "energico",
    "espressivo",
    "grazioso",
    "pesante",
    "risoluto",
    "ritardando",
    "ritard",
    "rit",
    "rallentando",
    "rall",
    "accelerando",
    "accel",
    "stringendo",
    "allargando",
    "morendo",
    "calando",
    "smorzando",
    "tempo",
    // German
    "bewegt",
    "lebhaft",
    "massig",
    "ruhig",
    "schnell",
    "langsam",
    "rasch",
    "feierlich",
    "gemachlich",
    "getragen",
    "munter",
    "fliessend",
    "heiter",
    "ernst",
    "kraftig",
    "frisch",
    "gehend",
    "geschwind",
    "majestatisch",
    "zeitmass",
    // French
    "modere",
    "moderement",
    "lent",
    "lentement",
    "vif",
    "vite",
    "anime",
    "doucement",
    "calme",
    "gai",
    "joyeux",
    "triste",
    "largement",
    "retenu",
    "cedez",
    "lenteur",
    "mouvement",
    "vivement",
    // English
    "slowly",
    "moderately",
    "quickly",
    "lively",
    "freely",
    "briskly",
    "gently",
    "broadly",
    "calmly",
    "expressively",
    "solemnly",
    "cheerfully",
    "quietly",
    "gracefully",
    "energetically",
    "steadily",
    "majestically",
    "deliberately",
    "bright",
    "brisk",
    "moderate",
    "relaxed",
    "easy",
    "slow",
    "fast",
    "medium",
    "med",
    // Jazz / Pop / Latin
    "swing",
    "bossa",
    "samba",
    "afro-cuban",
    "cuban",
    "ballad",
    "shuffle",
    "bebop",
    "latin",
    "uptempo",
    "up-tempo",
    "med-up",
    "medium-up",
    "funk",
    "soul",
    "gospel",
    "rock",
    "ragtime",
    "groove",
    "blues",
    "waltz",
    "mambo",
    "cha",
    "rumba",
    "rhumba",
    "bolero",
    "tango",
    "salsa",
    "reggae",
    "ska",
    "pop",
    "motown",
    "stride",
    "dixieland",
    "boogie",
    "woogie",
    "jump",
    "stomp",
    "polka",
    "marcia",
    "half-time",
    "double-time",
    "cut-time",
    "alla-breve",
    "laid-back",
    "2-beat",
    "two-beat",
    "in-1",
    "in-2",
    "in-3",
    "in-4",
    "in-one",
    "in-two",
    "in-three",
    "in-four",
    "8ths",
    "eighths",
    "16ths",
    "sixteenths",
    "driving",
    // Compound Classical / Multilingual heads
    "alla-marcia",
    "alla-march",
    "di-marcia",
    "di-march",
    "march-tempo",
    "colla-voce",
    "colla-parte",
    "a-piacere",
    "senza-misura",
    "piu-mosso",
    "meno-mosso",
    "con-brio",
    "con-fuoco",
    "con-moto",
    "con-spirito",
    "con-amore",
    "con-anima",
    "con-grazia",
    "con-espressione",
    "con-slancio",
    "im-zeitmass",
    "ausdrucksvoll",
    "un-peu-retenu",
    "sans-lenteur",
    "mouvement-de-valse",
    "avec-mouvement",
    "with-energy",
    "with-feeling",
    "with-solemnity",
    "with-spirit",
    "with-vigor",
    "with-fire",
    "with-expression",
    "with-motion",
    "with-drive",
    "not-too-fast",
    "not-too-slow",
    "not-too-quickly",
    "tempo-di-valse",
    "tempo-di-valzer",
    "tempo-di-menuetto",
    "tempo-di-minuetto",
    "tempo-di-bolero",
    "tempo-di-tango",
    "tempo-di-polacca",
    "tempo-di-gavotta",
    "tempo-di-marcia",
    "tempo-di-siciliana",
    "tempo-di-ballo",
    "tempo-di-bossa",
    "tempo-di-swing",
    // Estonian
    "aeglaselt",
    "kiiresti",
    "moodukalt",
    "elavalt",
    "vabalt",
    "pidulikult",
    "rahulikult",
    "hoogsalt",
    "roomsalt",
    "kurbalt",
    "valjendusrikkalt",
    "kergelt",
    "tosiselt",
    "suursuguselt",
    "liikuvalt",
    // Slavic / Hungarian / Romanian
    "медленно",
    "быстро",
    "умеренно",
    "живо",
    "скоро",
    "весело",
    "торжественно",
    "спокойно",
    "подвижно",
    "сдержанно",
    "протяжно",
    "плавно",
    "бодро",
    "powoli",
    "wolno",
    "szybko",
    "umiarkowanie",
    "zywo",
    "wesolo",
    "uroczyscie",
    "spokojnie",
    "zwawо",
    "zwawo",
    "pomalu",
    "rychle",
    "mirne",
    "zive",
    "vesele",
    "klidne",
    "slavnostne",
    "volne",
    "zvolna",
    "lassan",
    "gyorsan",
    "mersekelten",
    "elenken",
    "vidaman",
    "unnepelyesen",
    "nyugodtan",
    "szabadon",
    "rar",
    "repede",
    "moderat",
    "vioi",
    "vesel",
    "solemn",
    "linistit",
];

const TEMPO_LEADING_MODIFIERS: &[&str] = &[
    "molto",
    "poco",
    "un",
    "piu",
    "meno",
    "non",
    "troppo",
    "quasi",
    "sehr",
    "ziemlich",
    "etwas",
    "nicht",
    "zu",
    "im",
    "mit",
    "tres",
    "assez",
    "peu",
    "sans",
    "avec",
    "en",
    "plus",
    "a",
    "in",
    "tempo",
    "l'istesso",
    "istesso",
    "l",
    "lo",
    "stesso",
    "med",
    "med-up",
    "medium",
    "medium-up",
    "slow",
    "fast",
    "moderate",
    "bright",
    "easy",
    "relaxed",
    "jazz",
    "latin",
    "afro",
    "straight",
    "even",
    "swung",
    "up",
    "up-tempo",
    "half",
    "double",
    "half-time",
    "double-time",
    "laid",
    "laid-back",
    "2-beat",
    "two-beat",
    "not",
    "too",
    "with",
    "very",
    "rather",
    "somewhat",
    "vaga",
    "mitte",
    "liiga",
    "usna",
    "pisut",
    "veidi",
    "очень",
    "не",
    "слишком",
    "довольно",
    "слегка",
    "bardzo",
    "dosc",
    "nie",
    "za",
    "velmi",
    "dosti",
    "nagyon",
    "kisse",
    "foarte",
    "putin",
    "nu",
    "prea",
];

const TEMPO_MODIFIERS: &[&str] = &[
    "a",
    "alla",
    "and",
    "assai",
    "ben",
    "brio",
    "cantabile",
    "col",
    "comodo",
    "commodo",
    "con",
    "de",
    "di",
    "dolce",
    "e",
    "ed",
    "energico",
    "espr",
    "espressivo",
    "et",
    "fuoco",
    "giocoso",
    "giusto",
    "grandioso",
    "grazia",
    "grazioso",
    "in",
    "ma",
    "marcato",
    "marcia",
    "meno",
    "mesto",
    "molto",
    "morendo",
    "mosso",
    "moto",
    "nicht",
    "non",
    "ordinario",
    "pesante",
    "piu",
    "poco",
    "primo",
    "quasi",
    "risoluto",
    "rubato",
    "scherzando",
    "sehr",
    "semplice",
    "sempre",
    "senza",
    "sostenuto",
    "spirito",
    "spiritoso",
    "subito",
    "tenuto",
    "tranquillo",
    "tres",
    "troppo",
    "un",
    "und",
    "valse",
    "valzer",
    "menuetto",
    "minuetto",
    "polacca",
    "gavotta",
    "veloce",
    "vivo",
    "zu",
    "etwas",
    "rasch",
    "feierlich",
    "gemachlich",
    "zeitmass",
    "ausdrucksvoll",
    "fliessend",
    "assez",
    "retenu",
    "anime",
    "vite",
    "doucement",
    "calme",
    "gai",
    "vaga",
    "ja",
    "aeglaselt",
    "kiiresti",
    "moodukalt",
    "elavalt",
    "vabalt",
    "pidulikult",
    "rahulikult",
    "hoogsalt",
    "roomsalt",
    "kurbalt",
    "valjendusrikkalt",
    "nova",
    "tempo",
    "feel",
    "groove",
    "time",
    "beat",
    "8ths",
    "eighths",
    "16ths",
    "sixteenths",
    "swing",
    "bossa",
    "samba",
    "cuban",
    "afro",
    "mambo",
    "cha",
    "rumba",
    "rhumba",
    "bolero",
    "tango",
    "salsa",
    "reggae",
    "ska",
    "soul",
    "gospel",
    "pop",
    "motown",
    "ragtime",
    "stride",
    "dixieland",
    "boogie",
    "woogie",
    "jump",
    "stomp",
    "polka",
    "waltz",
    "blues",
    "ballad",
    "shuffle",
    "med",
    "medium",
    "slow",
    "fast",
    "up",
    "straight",
    "even",
    "swung",
    "driving",
    "gently",
    "expressively",
    "up-tempo",
    "half-time",
    "double-time",
    "cut-time",
    "alla-breve",
    "2-beat",
    "two-beat",
    "in-2",
    "in-4",
    "laid-back",
    "alla-marcia",
    "alla-march",
    "di-marcia",
    "di-march",
    "march-tempo",
    "colla-voce",
    "a-piacere",
    "senza-misura",
    "piu-mosso",
    "meno-mosso",
    "con-brio",
    "con-fuoco",
    "con-moto",
    "im-zeitmass",
    "un-peu-retenu",
    "sans-lenteur",
    "mouvement-de-valse",
    "avec-mouvement",
    "with-energy",
    "with-feeling",
    "with-solemnity",
    "not-too-fast",
    "not-too-slow",
    "l'istesso",
    "istesso",
    "i",
    "ii",
    "1",
    "2",
    "libero",
    "solemnity",
    "energy",
    "feeling",
    "и",
];

fn normalize_tempo_words(raw: &str) -> Vec<String> {
    let folded = fold_accents_lower(raw)
        .replace(['’', '‘', '`'], "'")
        .replace(".-", "-");
    let mut spaced = String::with_capacity(folded.len());
    for ch in folded.chars() {
        if matches!(
            ch,
            '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '-' | '–' | '—' | '/'
        ) {
            spaced.push(' ');
        } else {
            spaced.push(ch);
        }
    }
    let words: Vec<&str> = spaced.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }

    // Join multi-word compound tempo expressions
    const TRIPLES: &[([&str; 3], &str)] = &[
        (["tempo", "di", "valse"], "tempo-di-valse"),
        (["tempo", "di", "valzer"], "tempo-di-valzer"),
        (["tempo", "di", "menuetto"], "tempo-di-menuetto"),
        (["tempo", "di", "minuetto"], "tempo-di-minuetto"),
        (["tempo", "di", "bolero"], "tempo-di-bolero"),
        (["tempo", "di", "tango"], "tempo-di-tango"),
        (["tempo", "di", "polacca"], "tempo-di-polacca"),
        (["tempo", "di", "gavotta"], "tempo-di-gavotta"),
        (["tempo", "di", "marcia"], "tempo-di-marcia"),
        (["tempo", "di", "siciliana"], "tempo-di-siciliana"),
        (["tempo", "di", "ballo"], "tempo-di-ballo"),
        (["tempo", "di", "bossa"], "tempo-di-bossa"),
        (["tempo", "di", "swing"], "tempo-di-swing"),
        (["un", "peu", "retenu"], "un-peu-retenu"),
        (["mouvement", "de", "valse"], "mouvement-de-valse"),
        (["not", "too", "fast"], "not-too-fast"),
        (["not", "too", "slow"], "not-too-slow"),
        (["not", "too", "quickly"], "not-too-quickly"),
    ];
    const PAIRS: &[([&str; 2], &str)] = &[
        (["2", "beat"], "2-beat"),
        (["two", "beat"], "two-beat"),
        (["in", "1"], "in-1"),
        (["in", "2"], "in-2"),
        (["in", "3"], "in-3"),
        (["in", "4"], "in-4"),
        (["in", "one"], "in-one"),
        (["in", "two"], "in-two"),
        (["in", "three"], "in-three"),
        (["in", "four"], "in-four"),
        (["cut", "time"], "cut-time"),
        (["alla", "breve"], "alla-breve"),
        (["half", "time"], "half-time"),
        (["double", "time"], "double-time"),
        (["up", "tempo"], "up-tempo"),
        (["med", "up"], "med-up"),
        (["medium", "up"], "medium-up"),
        (["laid", "back"], "laid-back"),
        (["afro", "cuban"], "afro-cuban"),
        (["alla", "marcia"], "alla-marcia"),
        (["alla", "march"], "alla-march"),
        (["di", "marcia"], "di-marcia"),
        (["di", "march"], "di-march"),
        (["march", "tempo"], "march-tempo"),
        (["colla", "voce"], "colla-voce"),
        (["colla", "parte"], "colla-parte"),
        (["a", "piacere"], "a-piacere"),
        (["senza", "misura"], "senza-misura"),
        (["piu", "mosso"], "piu-mosso"),
        (["meno", "mosso"], "meno-mosso"),
        (["con", "brio"], "con-brio"),
        (["con", "fuoco"], "con-fuoco"),
        (["con", "moto"], "con-moto"),
        (["con", "spirito"], "con-spirito"),
        (["con", "amore"], "con-amore"),
        (["con", "anima"], "con-anima"),
        (["con", "grazia"], "con-grazia"),
        (["con", "espressione"], "con-espressione"),
        (["con", "slancio"], "con-slancio"),
        (["im", "zeitmass"], "im-zeitmass"),
        (["sans", "lenteur"], "sans-lenteur"),
        (["avec", "mouvement"], "avec-mouvement"),
        (["with", "energy"], "with-energy"),
        (["with", "feeling"], "with-feeling"),
        (["with", "solemnity"], "with-solemnity"),
        (["with", "spirit"], "with-spirit"),
        (["with", "vigor"], "with-vigor"),
        (["with", "fire"], "with-fire"),
        (["with", "expression"], "with-expression"),
        (["with", "motion"], "with-motion"),
        (["with", "drive"], "with-drive"),
    ];

    let mut out = Vec::with_capacity(words.len());
    let mut i = 0usize;
    while i < words.len() {
        if i + 2 < words.len() {
            if let Some((_, joined)) = TRIPLES
                .iter()
                .find(|(p, _)| words[i] == p[0] && words[i + 1] == p[1] && words[i + 2] == p[2])
            {
                out.push((*joined).to_string());
                i += 3;
                continue;
            }
        }
        if i + 1 < words.len() {
            if let Some((_, joined)) = PAIRS
                .iter()
                .find(|(p, _)| words[i] == p[0] && words[i + 1] == p[1])
            {
                out.push((*joined).to_string());
                i += 2;
                continue;
            }
        }
        out.push(words[i].to_string());
        i += 1;
    }
    out
}

fn is_ordinal_or_beat_fraction(w: &str) -> bool {
    let base = w.strip_suffix('s').unwrap_or(w);
    for suf in &["th", "st", "nd", "rd"] {
        if let Some(prefix) = base.strip_suffix(suf) {
            if !prefix.is_empty() && prefix.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

fn lookup_tempo_word(w: &str, set: &[&str]) -> bool {
    if set.contains(&w) {
        return true;
    }
    // OCR digit-confusion normalization ONLY on >=2 alpha words (never 8ths/16ths/in-2/2-beat)
    if !w.contains('-')
        && w.bytes().any(|b| matches!(b, b'0' | b'1' | b'5' | b'6'))
        && !w.bytes().all(|b| b.is_ascii_digit())
        && !is_ordinal_or_beat_fraction(w)
        && w.bytes().filter(|b| b.is_ascii_lowercase()).count() >= 2
    {
        let fixed: String = w
            .chars()
            .map(|c| match c {
                '6' => 'g',
                '5' => 's',
                '0' => 'o',
                '1' => 'i',
                other => other,
            })
            .collect();
        return set.contains(&fixed.as_str());
    }
    false
}

fn matches_tempo_word_sequence(raw: &str) -> bool {
    let words = normalize_tempo_words(raw);
    if words.is_empty() {
        return false;
    }
    let joined = words.join(" ");
    if TEMPO_PHRASES.contains(&joined.as_str()) {
        return true;
    }

    if words[0] == "tempo" && words.len() <= 6 {
        return words.iter().skip(1).all(|w| {
            lookup_tempo_word(w, TEMPO_HEAD_WORDS)
                || lookup_tempo_word(w, TEMPO_MODIFIERS)
                || lookup_tempo_word(w, TEMPO_LEADING_MODIFIERS)
        });
    }
    if words.len() >= 2 && words[0] == "a" && words[1] == "tempo" && words.len() <= 5 {
        return words.iter().skip(2).all(|w| {
            lookup_tempo_word(w, TEMPO_HEAD_WORDS)
                || lookup_tempo_word(w, TEMPO_MODIFIERS)
                || lookup_tempo_word(w, TEMPO_LEADING_MODIFIERS)
        });
    }

    let mut idx = 0usize;
    while idx < words.len() && lookup_tempo_word(&words[idx], TEMPO_LEADING_MODIFIERS) {
        idx += 1;
    }
    if idx >= words.len() {
        return words.iter().any(|w| lookup_tempo_word(w, TEMPO_HEAD_WORDS));
    }
    if !lookup_tempo_word(&words[idx], TEMPO_HEAD_WORDS) {
        return false;
    }
    for w in &words[idx + 1..] {
        if !lookup_tempo_word(w, TEMPO_HEAD_WORDS) && !lookup_tempo_word(w, TEMPO_MODIFIERS) {
            return false;
        }
    }
    true
}

fn strip_paren_and_bracket_groups(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut paren_depth = 0usize;
    let mut brack_depth = 0usize;
    for ch in s.chars() {
        match ch {
            '(' => {
                paren_depth += 1;
                out.push(' ');
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                out.push(' ');
            }
            '[' => {
                brack_depth += 1;
                out.push(' ');
            }
            ']' => {
                brack_depth = brack_depth.saturating_sub(1);
                out.push(' ');
            }
            _ if paren_depth == 0 && brack_depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

/// Return true if `text` is a standard musical tempo marking or metronome
/// indication (covering Jazz/Pop/Latin, Classical Italian/German/French/English/
/// Estonian/Slavic/Hungarian/Romanian, and BPM/metronome equations).
pub fn is_musical_tempo_marking(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    if is_grade_or_duration_text(&clean) || is_copyright_text(&clean) {
        return false;
    }
    if has_tempo_metronome_pattern(&clean) {
        return true;
    }
    let without_parens = strip_paren_and_bracket_groups(&clean);
    if matches_tempo_word_sequence(&without_parens) {
        return true;
    }
    let unwrapped: String = clean
        .chars()
        .map(|c| {
            if matches!(c, '(' | ')' | '[' | ']') {
                ' '
            } else {
                c
            }
        })
        .collect();
    if unwrapped != without_parens && matches_tempo_word_sequence(&unwrapped) {
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// 2. In-Score Performance Directives
// ---------------------------------------------------------------------------

const IN_SCORE_DIRECTIVES: &[&str] = &[
    "shake",
    "harmon mute",
    "in harmon mute",
    "harmon",
    "straight mute",
    "cup mute",
    "bucket mute",
    "plunger mute wah",
    "plunger mute",
    "plunger",
    "ready plunger",
    "wah-wah mute",
    "hat mute",
    "in hat",
    "in stand",
    "into stand",
    "mute",
    "muted",
    "open",
    "solo",
    "end solo",
    "end of solo",
    "solo ad lib",
    "ad lib",
    "ad libitum",
    "big fill",
    "pick up fill",
    "pick-up fill",
    "fill",
    "cont ad lib",
    "cont. ad lib",
    "long fall off",
    "long fall",
    "fall off",
    "short fall",
    "fall",
    "doit",
    "rip",
    "scoop",
    "flip",
    "smear",
    "bend",
    "time",
    "in time",
    "backbeat",
    "brass",
    "low brass",
    "ww",
    "saxes",
    "reeds",
    "woodwinds",
    "trumpets",
    "trombones",
    "rhythm",
    "ensemble",
    "tutti",
    "soli",
    "unis",
    "unison",
    "unisono",
    "divisi",
    "div",
    "shout",
    "shout chorus",
    "tacet",
    "play",
    "vamp",
    "cue",
    "cues",
    "opt",
    "optional",
    "simile",
    "sim",
    "rim shot",
    "cross stick",
    "sidestick",
    "brushes",
    "sticks",
    "mallets",
    "a 2",
    "a2",
    "d.c. al fine",
    "d.c. al coda",
    "d.s. al fine",
    "d.s. al coda",
    "dc al fine",
    "dc al coda",
    "ds al fine",
    "ds al coda",
    "d.c",
    "d.s",
    "dc",
    "ds",
    "da capo",
    "da capo al fine",
    "da capo al coda",
    "dal segno",
    "dal segno al fine",
    "dal segno al coda",
    "to coda",
    "to double coda",
    "al fine",
    "al coda",
    "fine",
    "coda",
    "segno",
    "v.s",
    "volti subito",
    "attacca",
    "8va",
    "8va bassa",
    "8vb",
    "15ma",
    "15mb",
    "loco",
    "ped",
    "con pedale",
    "senza pedale",
    "una corda",
    "tre corde",
    "con sord",
    "con sordino",
    "con sordini",
    "senza sord",
    "senza sordino",
    "senza sordini",
    "sordino",
    "sordini",
    "pizz",
    "pizzicato",
    "arco",
    "col legno",
    "sul ponticello",
    "sul tasto",
    "spiccato",
    "trem",
    "tremolo",
    "gliss",
    "glissando",
    "vibr",
    "vibrato",
    "non vibrato",
    "senza vibrato",
    "let ring",
    "l.v",
    "lasciar vibrare",
    "laissez vibrer",
    "cresc",
    "crescendo",
    "decresc",
    "decrescendo",
    "dim",
    "dimin",
    "diminuendo",
    "espr",
    "espress",
    "espressivo",
    "dolce",
    "legato",
    "staccato",
    "stacc",
    "marcato",
    "marc",
    "tenuto",
    "ten",
    "sempre",
    "subito",
];

fn matches_in_score_directive_pattern(norm_spaced: &str) -> bool {
    let words: Vec<&str> = norm_spaced.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    // (1st|2nd|3rd|4th) (time|x) only
    if words.len() == 3
        && matches!(words[0], "1st" | "2nd" | "3rd" | "4th")
        && matches!(words[1], "time" | "x")
        && words[2] == "only"
    {
        return true;
    }
    // (8va|8vb|15ma|15mb) (bassa)?
    if matches!(words[0], "8va" | "8vb" | "15ma" | "15mb")
        && (words.len() == 1 || (words.len() == 2 && words[1] == "bassa"))
    {
        return true;
    }
    // (harmon|straight|cup|bucket|plunger|hat|wah-wah|wahwah) mute
    if words.len() == 2
        && words[1] == "mute"
        && matches!(
            words[0],
            "harmon" | "straight" | "cup" | "bucket" | "plunger" | "hat" | "wah-wah" | "wahwah"
        )
    {
        return true;
    }
    // end (of)? solo / solo ad lib.? / vamp (till|until) cue
    if norm_spaced == "end solo"
        || norm_spaced == "end of solo"
        || norm_spaced == "solo ad lib"
        || norm_spaced == "solo ad lib."
        || norm_spaced == "vamp till cue"
        || norm_spaced == "vamp until cue"
    {
        return true;
    }
    // (con|senza) sord(ino|ini)?
    if words.len() == 2
        && matches!(words[0], "con" | "senza")
        && matches!(words[1], "sord" | "sord." | "sordino" | "sordini")
    {
        return true;
    }
    // Navigation: D.C. / D.S. / Da Capo / Dal Segno [al fine/coda/segno], To [double] coda, Al fine/coda/segno
    let no_dots = norm_spaced.replace('.', " ");
    let nw: Vec<&str> = no_dots.split_whitespace().collect();
    if nw == ["d", "c"]
        || nw == ["d", "s"]
        || nw == ["dc"]
        || nw == ["ds"]
        || nw == ["da", "capo"]
        || nw == ["dal", "segno"]
        || nw == ["to", "coda"]
        || nw == ["to", "double", "coda"]
        || nw == ["al", "fine"]
        || nw == ["al", "coda"]
        || nw == ["al", "segno"]
    {
        return true;
    }
    if nw.len() >= 3
        && matches!(nw[nw.len() - 2], "al")
        && matches!(nw[nw.len() - 1], "fine" | "coda" | "segno")
    {
        let head = &nw[..nw.len() - 2];
        if head == ["d", "c"]
            || head == ["d", "s"]
            || head == ["dc"]
            || head == ["ds"]
            || head == ["da", "capo"]
            || head == ["dal", "segno"]
        {
            return true;
        }
    }
    false
}

/// Return true if `text` is an in-score performance, mute, navigation, or
/// articulation directive that must never leak into bibliographic metadata.
pub fn is_in_score_performance_directive(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    let norm = clean.trim_matches(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\''
            )
    });
    if norm.is_empty() {
        return false;
    }
    let norm_spaced = norm
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if IN_SCORE_DIRECTIVES.contains(&norm_spaced.as_str()) {
        return true;
    }
    // Collapse ". " -> "." and strip trailing "."
    let collapsed_dots = norm_spaced.replace(". ", ".");
    let nodot = collapsed_dots.trim_end_matches('.');
    if IN_SCORE_DIRECTIVES.contains(&nodot) {
        return true;
    }
    // Replace [.!?:;,-]+ with space (TS noDots)
    let no_punct: String = norm_spaced
        .chars()
        .map(|c| {
            if matches!(c, '.' | '!' | '?' | ':' | ';' | ',' | '-') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let no_punct_spaced = no_punct.split_whitespace().collect::<Vec<_>>().join(" ");
    if IN_SCORE_DIRECTIVES.contains(&no_punct_spaced.as_str()) {
        return true;
    }
    let no_dots_collapsed: String = norm_spaced
        .replace('.', "")
        .trim_end_matches(['!', '?', ':', ';', ',', '-'])
        .trim()
        .to_string();
    if IN_SCORE_DIRECTIVES.contains(&no_dots_collapsed.as_str()) {
        return true;
    }
    matches_in_score_directive_pattern(&norm_spaced)
}

// ---------------------------------------------------------------------------
// 3. Part & Score Type Labels
// ---------------------------------------------------------------------------

fn is_pitch_key_token(tok: &str) -> bool {
    let mut chars = tok.chars();
    let Some(step) = chars.next() else {
        return false;
    };
    if !matches!(step, 'A'..='G' | 'a'..='g') {
        return false;
    }
    let rest: String = chars.collect();
    if rest.is_empty() {
        return true;
    }
    let lower = rest.to_lowercase();
    matches!(
        lower.as_str(),
        "#" | "b" | "♯" | "♭" | "flat" | "-flat" | "sharp" | "-sharp"
    )
}

fn is_transposition_key_name(tok: &str) -> bool {
    let lower = tok.to_lowercase();
    if is_pitch_key_token(&lower) {
        return true;
    }
    matches!(
        lower.as_str(),
        "do" | "ut"
            | "fa"
            | "sib"
            | "si♭"
            | "si"
            | "mib"
            | "mi♭"
            | "mi"
            | "lab"
            | "la♭"
            | "la"
            | "concert"
    )
}

/// Return true if `text` is a score-type header (e.g. `Full Score`,
/// `Conductor Score`, `Lead Sheet`, `Score in C`, `Transposed Score`).
pub fn is_score_type_label(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    let trimmed = clean.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '.' | ',' | ';' | ':' | '(' | ')' | '[' | ']')
    });
    if trimmed.is_empty() || trimmed.len() > 64 {
        return false;
    }
    let lower = trimmed.to_lowercase();
    if matches!(
        lower.as_str(),
        "partitur"
            | "dirigierpartitur"
            | "klavierauszug"
            | "partition"
            | "conducteur"
            | "partitura"
            | "partituur"
            | "lead sheet"
            | "fake book"
            | "score"
    ) {
        return true;
    }

    let words: Vec<&str> = lower.split_whitespace().collect();
    // Optional trailing "in <key>"
    let core: &[&str] = if words.len() >= 3
        && words[words.len() - 2] == "in"
        && is_transposition_key_name(words[words.len() - 1])
    {
        &words[..words.len() - 2]
    } else {
        &words
    };
    if core.is_empty() {
        return false;
    }
    let core_joined = core.join(" ");
    if core_joined == "score" || core_joined == "lead sheet" || core_joined == "fake book" {
        return true;
    }
    // "<key> score"
    if core.len() == 2 && core[1] == "score" && is_pitch_key_token(core[0]) {
        return true;
    }
    // "<adj> score" / "<adj> lead sheet" / "<adj> fake book"
    const SCORE_ADJS: &[&str] = &[
        "full",
        "conductor",
        "conductor's",
        "condensed",
        "short",
        "study",
        "miniature",
        "pocket",
        "vocal",
        "chorus",
        "rhythm",
        "transposed",
        "concert",
        "piano-vocal",
        "piano/vocal",
        "piano-conductor",
        "piano/conductor",
    ];
    if core.len() >= 2 {
        let (prefix_words, tail) = if core.len() >= 3
            && ((core[core.len() - 2] == "lead" && core[core.len() - 1] == "sheet")
                || (core[core.len() - 2] == "fake" && core[core.len() - 1] == "book"))
        {
            (&core[..core.len() - 2], true)
        } else if core[core.len() - 1] == "score" {
            (&core[..core.len() - 1], true)
        } else {
            (&[][..], false)
        };
        if tail && !prefix_words.is_empty() {
            let pj = prefix_words.join(" ");
            if SCORE_ADJS.contains(&pj.as_str())
                || (prefix_words.len() == 2
                    && prefix_words[0] == "piano"
                    && matches!(prefix_words[1], "vocal" | "conductor"))
            {
                return true;
            }
        }
    }
    false
}

const PART_LABEL_PREFIX_ADJS: &[&str] = &[
    "1st",
    "2nd",
    "3rd",
    "4th",
    "5th",
    "solo",
    "lead",
    "principal",
    "aux",
    "aux.",
    "auxiliary",
    "electric",
    "acoustic",
    "upright",
    "string",
    "double",
    "bass",
    "alto",
    "tenor",
    "baritone",
    "bari",
    "soprano",
    "sopranino",
    "french",
    "english",
    "spanish",
    "concert",
    "rhythm",
];

const PART_LABEL_INSTRUMENTS: &[&str] = &[
    "flute",
    "flutes",
    "fl",
    "fl.",
    "piccolo",
    "picc",
    "picc.",
    "oboe",
    "oboes",
    "clarinet",
    "clarinets",
    "clar",
    "clar.",
    "bassoon",
    "bsn",
    "bsn.",
    "contrabassoon",
    "horn",
    "horns",
    "hn",
    "hn.",
    "trumpet",
    "trumpets",
    "tpt",
    "tpt.",
    "trp",
    "trp.",
    "cornet",
    "flugelhorn",
    "trombone",
    "trombones",
    "tbn",
    "tbn.",
    "trb",
    "trb.",
    "euphonium",
    "baritone",
    "tuba",
    "sax",
    "saxophone",
    "saxophones",
    "violin",
    "violins",
    "vln",
    "vln.",
    "viola",
    "violas",
    "vla",
    "vla.",
    "cello",
    "cellos",
    "violoncello",
    "vc",
    "vc.",
    "vcl",
    "vcl.",
    "contrabass",
    "bass",
    "guitar",
    "guitars",
    "gtr",
    "gtr.",
    "piano",
    "pno",
    "pno.",
    "piano-conductor",
    "piano/conductor",
    "keyboard",
    "keyboards",
    "kbd",
    "kbd.",
    "synth",
    "synthesizer",
    "organ",
    "accordion",
    "harmonica",
    "harp",
    "timpani",
    "timp",
    "timp.",
    "percussion",
    "perc",
    "perc.",
    "drums",
    "drumset",
    "mallets",
    "mallet",
    "vibraphone",
    "vibes",
    "xylophone",
    "marimba",
    "glockenspiel",
    "voice",
    "vocal",
    "vocals",
    "soprano",
    "alto",
    "tenor",
    "satb",
    "sab",
    "ssa",
    "ssaa",
    "ttbb",
    "choir",
    "chorus",
    "strings",
    "woodwinds",
    "reeds",
];

fn is_part_trailing_qualifier(tok: &str) -> bool {
    if matches!(
        tok,
        "1" | "2"
            | "3"
            | "4"
            | "5"
            | "6"
            | "7"
            | "8"
            | "9"
            | "i"
            | "ii"
            | "iii"
            | "iv"
            | "v"
            | "vi"
            | "vii"
            | "viii"
            | "a"
            | "b"
            | "c"
            | "d"
            | "t.c."
            | "tc"
            | "b.c."
            | "bc"
            | "solo"
            | "part"
    ) {
        return true;
    }
    if is_pitch_key_token(tok) {
        return true;
    }
    // Ranges like 1-2, 1/2
    let parts: Vec<&str> = tok.split(['-', '/']).collect();
    if parts.len() == 2
        && parts[0].len() == 1
        && parts[1].len() == 1
        && matches!(parts[0].as_bytes()[0], b'1'..=b'4')
        && matches!(parts[1].as_bytes()[0], b'1'..=b'4')
    {
        return true;
    }
    false
}

/// Return true if `text` is an instrument part label or score-type header
/// (e.g. `Bb Clarinet`, `1st Trumpet in Bb`, `Alto Sax 1`, `Full Score`).
pub fn is_part_or_score_type_label(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    let trimmed = clean.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '.' | ',' | ';' | ':' | '(' | ')' | '[' | ']')
    });
    if trimmed.is_empty() || trimmed.len() > 64 {
        return false;
    }
    if is_score_type_label(trimmed) {
        return true;
    }
    let lower = trimmed.to_lowercase();
    if matches!(
        lower.as_str(),
        "piano/vocal"
            | "piano-vocal"
            | "piano/vocal/guitar"
            | "piano-vocal-guitar"
            | "p/v"
            | "p/v/g"
            | "part"
            | "parts"
    ) {
        return true;
    }

    let words: Vec<&str> = lower.split_whitespace().collect();
    if words.len() == 2 && words[0] == "part" && is_part_trailing_qualifier(words[1]) {
        return true;
    }

    // Consume leading adjectives and optional pitch key before an instrument root
    for inst_idx in 0..words.len() {
        let mut ok_prefix = true;
        let mut seen_key = false;
        let mut p = 0usize;
        while p < inst_idx {
            if p + 1 < inst_idx && words[p] == "bass" && words[p + 1] == "baritone" {
                p += 2;
                continue;
            }
            if PART_LABEL_PREFIX_ADJS.contains(&words[p]) {
                p += 1;
                continue;
            }
            if !seen_key && is_pitch_key_token(words[p]) {
                seen_key = true;
                p += 1;
                continue;
            }
            ok_prefix = false;
            break;
        }
        if !ok_prefix {
            continue;
        }

        // Check 1-word or 2-word instrument name starting at inst_idx
        let tail_start = if inst_idx + 1 < words.len()
            && ((words[inst_idx] == "drum" && words[inst_idx + 1] == "set")
                || (words[inst_idx] == "double" && words[inst_idx + 1] == "bass")
                || (words[inst_idx] == "piano"
                    && matches!(words[inst_idx + 1], "conductor" | "vocal")))
        {
            inst_idx + 2
        } else if PART_LABEL_INSTRUMENTS.contains(&words[inst_idx]) {
            inst_idx + 1
        } else {
            continue;
        };

        // Check trailing qualifiers from tail_start..words.len()
        let mut q = tail_start;
        let mut ok_tail = true;
        while q < words.len() {
            if q + 1 < words.len() && words[q] == "in" && is_transposition_key_name(words[q + 1]) {
                q += 2;
                continue;
            }
            if q + 1 < words.len()
                && words[q] == "(in"
                && is_transposition_key_name(words[q + 1].trim_end_matches(')'))
            {
                q += 2;
                continue;
            }
            if q + 2 < words.len()
                && matches!(words[q], "1" | "2" | "3" | "4")
                && matches!(words[q + 1], "&" | "and" | "/" | "-")
                && matches!(words[q + 2], "1" | "2" | "3" | "4")
            {
                q += 3;
                continue;
            }
            if is_part_trailing_qualifier(words[q]) {
                q += 1;
                continue;
            }
            ok_tail = false;
            break;
        }
        if ok_tail {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// 4. Grade / Duration & Opus / Catalog Labels
// ---------------------------------------------------------------------------

fn parse_grade_level_token(tok: &str) -> bool {
    let mut s = tok;
    // Strip trailing parenthetical if any (already handled by outer caller, but safe)
    if let Some(idx) = s.find('(') {
        s = s[..idx].trim();
    }
    s = s.trim_end_matches(['+', '-']);
    if s.is_empty() {
        return false;
    }
    // Roman numeral I..VIII
    if s.chars().all(|c| matches!(c, 'i' | 'v' | 'x')) {
        return true;
    }
    // Digit(s) with optional .digit or -digit range
    let parts: Vec<&str> = s.split(['.', '-', '–', '/']).collect();
    if parts.len() <= 2
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return true;
    }
    false
}

fn looks_like_duration_value(raw: &str) -> bool {
    let mut s = raw.trim().to_lowercase();
    for prefix in &["approx.", "approx", "ca.", "ca", "c."] {
        if let Some(after) = s.strip_prefix(prefix) {
            if after.is_empty()
                || after.starts_with(|c: char| c.is_whitespace() || c.is_ascii_digit())
            {
                s = after.trim_start().to_string();
                break;
            }
        }
    }
    if s.is_empty() {
        return false;
    }
    // mm:ss or hh:mm:ss with optional min/sec/'
    let colon_parts: Vec<&str> = s
        .trim_end_matches(|c: char| {
            c.is_whitespace()
                || matches!(
                    c,
                    'm' | 'i' | 'n' | 'u' | 't' | 'e' | 's' | 'c' | '.' | '\''
                )
        })
        .split(':')
        .map(str::trim)
        .collect();
    if (2..=3).contains(&colon_parts.len())
        && colon_parts
            .iter()
            .all(|p| (1..=2).contains(&p.len()) && p.bytes().all(|b| b.is_ascii_digit()))
    {
        return true;
    }
    // N min / N' / N m N s
    let d_len = s.bytes().take_while(|b| b.is_ascii_digit()).count();
    if d_len > 0 {
        let mut after = &s[d_len..];
        if let Some(r) = after.strip_prefix('.') {
            let d2 = r.bytes().take_while(|b| b.is_ascii_digit()).count();
            if d2 > 0 {
                after = &r[d2..];
            }
        }
        let unit = after.trim_start();
        if unit.starts_with("min")
            || unit.starts_with("sec")
            || unit.starts_with('\'')
            || unit.starts_with('’')
            || unit.starts_with('′')
            || (unit.starts_with('m')
                && unit[1..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_digit()))
        {
            return true;
        }
    }
    false
}

/// Return true if `text` is a difficulty/grade or performance-duration badge
/// (e.g. `Grade 5+ (Professional)`, `Duration: c. 3:35`, `c. 3:35`).
pub fn is_grade_or_duration_text(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    let trimmed =
        clean.trim_matches(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']'));
    if trimmed.is_empty() || trimmed.len() > 80 {
        return false;
    }
    let lower = trimmed.to_lowercase();

    // 1. Grade / Level
    for kw in &["grade", "gr.", "gr", "level"] {
        if let Some(rest) = lower.strip_prefix(kw) {
            if rest.starts_with(|c: char| c.is_whitespace() || c == ':' || c == '=') {
                let val =
                    rest.trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '=');
                // Optional trailing parenthetical like "(Professional)"
                let val_head = val.split('(').next().unwrap_or(val).trim();
                if parse_grade_level_token(val_head) {
                    return true;
                }
            }
        }
    }

    // 2. Difficulty: ...
    if let Some(rest) = lower.strip_prefix("difficulty") {
        let r = rest.trim_start();
        if let Some(val) = r.strip_prefix(':').or_else(|| r.strip_prefix('=')) {
            let val = val.trim();
            if (2..=30).contains(&val.len()) {
                return true;
            }
        }
    }

    // 3. (approx.)? (duration|dur.|time|length|playing time|performance time) [: =]? <duration>
    let body = if let Some(after) = lower
        .strip_prefix("approx.")
        .or_else(|| lower.strip_prefix("approx"))
    {
        after.trim_start()
    } else {
        lower.as_str()
    };
    for kw in &[
        "playing time",
        "performance time",
        "approx. time",
        "approx time",
        "duration",
        "dur.",
        "dur",
        "length",
        "time",
    ] {
        if let Some(rest) = body.strip_prefix(kw) {
            if rest.starts_with(|c: char| c.is_whitespace() || c == ':' || c == '=') {
                let val =
                    rest.trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '=');
                if looks_like_duration_value(val) {
                    return true;
                }
            }
        }
    }

    // 4. Bare duration value (c. 3:35, ca. 4:10, 3' 20")
    looks_like_duration_value(&lower)
}

fn is_opus_or_catalog_label(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    let trimmed =
        clean.trim_matches(|c: char| c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']'));
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_lowercase();
    const CAT_PREFIXES: &[&str] = &[
        "opus.", "opus", "op.", "op", "no.", "no", "nr.", "nr", "bwv", "kv", "k.", "k", "hob.",
        "hob", "rv", "woo", "s.", "s",
    ];
    for p in CAT_PREFIXES {
        if let Some(rest) = lower.strip_prefix(p) {
            let needs_space = !p.ends_with('.');
            if needs_space && !rest.starts_with(|c: char| c.is_whitespace() || c.is_ascii_digit()) {
                continue;
            }
            let tail = rest.trim_start();
            if tail.is_empty() {
                return false;
            }
            let ok = tail.chars().all(|c| {
                c.is_ascii_digit()
                    || matches!(c, 'i' | 'v' | 'x' | ',' | '.' | '/' | '-' | ' ')
                    || matches!(c, 'n' | 'o' | 'r') // for "No." / "Nr." inside "Op. 27, No. 2"
            }) && tail
                .chars()
                .any(|c| c.is_ascii_digit() || matches!(c, 'i' | 'v' | 'x'));
            if ok {
                return true;
            }
        }
    }
    false
}

fn is_subtitle_catalog_or_dedication_text(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    if is_opus_or_catalog_label(&clean) {
        return true;
    }
    let lower = clean.to_lowercase();
    for kw in &[
        "movement ",
        "mvt.",
        "mvt ",
        "mov.",
        "mov ",
        "part ",
        "act ",
        "scene ",
    ] {
        if let Some(rest) = lower.strip_prefix(kw) {
            let r = rest.trim();
            if !r.is_empty()
                && r.chars()
                    .all(|c| c.is_ascii_digit() || matches!(c, 'i' | 'v' | 'x'))
            {
                return true;
            }
        }
    }
    if lower.starts_with("dedicated to ") || lower.starts_with("in memory of ") {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("from ") {
        let r = rest.trim_start();
        if r.starts_with('"') || r.starts_with('“') {
            return true;
        }
        let r2 = r.strip_prefix("the ").unwrap_or(r);
        for media in &[
            "video game",
            "motion picture",
            "film",
            "movie",
            "musical",
            "opera",
            "suite",
            "ballet",
            "tv series",
        ] {
            if r2.starts_with(media) {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// 5. Copyright & Attribution Classifiers
// ---------------------------------------------------------------------------

/// Safe union of Python & TS copyright cues WITHOUT bare `edition` or bare
/// `published`, so `"Urtext Edition"` is preserved cleanly!
pub fn is_copyright_text(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    if clean.contains('©') {
        return true;
    }
    let lower = clean.to_lowercase();
    if lower.contains("(c)")
        || lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("www.")
    {
        return true;
    }
    const WORDS: &[&str] = &[
        "copyright",
        "renewed",
        "verlag",
        "inc",
        "ltd",
        "gmbh",
        "llc",
        "public",
        "cc0",
        "cc-by",
        "imslp",
        "creativecommons",
        "schirmer",
        "peters",
        "breitkopf",
        "enoch",
        "chappell",
        "boosey",
        "schott",
    ];
    for w in WORDS {
        if *w == "public" {
            if contains_phrase_ci(&lower, &["public", "domain"]) {
                return true;
            }
        } else if contains_word_ci(&lower, w) {
            return true;
        }
    }
    const PHRASES: &[&[&str]] = &[
        &["all", "rights", "reserved"],
        &["international", "copyright"],
        &["published", "by"],
        &["printed", "in"],
        &["music", "publishers"],
        &["music", "sales"],
        &["hal", "leonard"],
        &["creative", "commons"],
    ];
    for ph in PHRASES {
        if contains_phrase_ci(&lower, ph) {
            return true;
        }
    }
    false
}

fn is_cc_or_pd_paren_tag(inner: &str) -> bool {
    let low = inner.trim().to_lowercase();
    if low.is_empty() {
        return false;
    }
    low.starts_with("cc0")
        || low.starts_with("cc-zero")
        || low.starts_with("cc zero")
        || low.starts_with("cc-by")
        || low.starts_with("cc by")
        || low.starts_with("pdm")
        || low == "public domain"
        || low == "pd"
        || low.starts_with("pd-")
        || low.starts_with("pd ")
}

fn strip_cc_or_pd_bracketed_tags(clean: &str) -> String {
    let mut out = String::with_capacity(clean.len());
    let mut i = 0usize;
    while i < clean.len() {
        let ch = clean[i..].chars().next().unwrap();
        if ch == '(' || ch == '[' {
            let close = if ch == '(' { ')' } else { ']' };
            if let Some(rel_end) = clean[i + 1..].find(close) {
                let inner = &clean[i + 1..i + 1 + rel_end];
                if is_cc_or_pd_paren_tag(inner) {
                    i += 1 + rel_end + 1;
                    continue;
                }
            }
        }
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_strong_rights_boilerplate(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    if clean.contains('©') {
        return true;
    }
    let lower = clean.to_lowercase();
    if lower.contains("(c)") {
        return true;
    }
    const WORDS: &[&str] = &[
        "copyright",
        "renewed",
        "published",
        "verlag",
        "edition",
        "imslp",
        "schirmer",
        "peters",
        "breitkopf",
        "enoch",
        "chappell",
        "boosey",
        "schott",
    ];
    for w in WORDS {
        if contains_word_ci(&lower, w) {
            return true;
        }
    }
    const PHRASES: &[&[&str]] = &[
        &["all", "rights", "reserved"],
        &["international", "copyright"],
        &["printed", "in"],
        &["public", "domain"],
        &["creative", "commons"],
        &["music", "sales"],
        &["hal", "leonard"],
    ];
    for ph in PHRASES {
        if contains_phrase_ci(&lower, ph) {
            return true;
        }
    }
    false
}

fn is_bare_cc_license(text: &str) -> bool {
    let mut s = text.trim();
    if s.starts_with('(') || s.starts_with('[') {
        s = s[1..].trim_start();
    }
    if s.ends_with(')') || s.ends_with(']') {
        s = s[..s.len() - 1].trim_end();
    }
    let low = s.to_lowercase();
    let mut rest = low.as_str();
    for pref in [
        "licensed under",
        "licenced under",
        "license under",
        "licence under",
        "licensed",
        "licenced",
        "license",
        "licence",
    ] {
        if let Some(r) = rest.strip_prefix(pref) {
            if r.is_empty() || r.starts_with(|c: char| c.is_whitespace() || matches!(c, ':' | '-'))
            {
                rest = r.trim_start();
                if let Some(r2) = rest.strip_prefix(':').or_else(|| rest.strip_prefix('-')) {
                    rest = r2.trim_start();
                }
                break;
            }
        }
    }
    let Some(after_cc) = rest.strip_prefix("cc") else {
        return false;
    };
    if let Some(r) = after_cc.strip_prefix('0') {
        rest = r;
    } else {
        let r = after_cc.trim_start();
        let r = r
            .strip_prefix('-')
            .or_else(|| r.strip_prefix('.'))
            .unwrap_or(r);
        let r = r.trim_start();
        let Some(after_by) = r.strip_prefix("by") else {
            return false;
        };
        rest = after_by
            .trim_start_matches(|c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '.'));
    }
    // Optional trailing version like -1.0 / 4.0 if not already consumed
    let r_ver = rest.trim_start();
    let r_ver = r_ver
        .strip_prefix('-')
        .or_else(|| r_ver.strip_prefix('.'))
        .unwrap_or(r_ver)
        .trim_start();
    for ver in ["1.0", "2.0", "3.0", "4.0"] {
        if let Some(after_ver) = r_ver.strip_prefix(ver) {
            if after_ver.is_empty() || after_ver.starts_with(char::is_whitespace) {
                rest = after_ver;
                break;
            }
        }
    }
    // Optional trailing license words
    loop {
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            return true;
        }
        if trimmed.len() == rest.len() {
            return false;
        }
        let mut matched = false;
        for kw in [
            "universal",
            "public domain",
            "dedication",
            "license",
            "unported",
            "international",
        ] {
            if let Some(after_kw) = trimmed.strip_prefix(kw) {
                if after_kw.is_empty() || after_kw.starts_with(char::is_whitespace) {
                    rest = after_kw;
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            return false;
        }
    }
}

/// Mirror of Python `_is_non_credit_copyright` and TS `isNonCreditCopyrightText`.
pub fn is_non_credit_copyright(text: &str, is_top_credit: bool) -> bool {
    if !is_copyright_text(text) {
        return false;
    }
    if !is_top_credit {
        return true;
    }
    is_strong_rights_boilerplate(text) || is_bare_cc_license(text)
}

/// Like [`is_copyright_text`], except parenthetical/bracketed license tags such
/// as `(CC0-1.0)` or `(CC-BY-4.0)` on a credit string (e.g.
/// `"NorthStar Eval-Only Procedural (CC0-1.0)."` in `top_right`) are stripped
/// (even when followed by trailing text/punctuation) before testing, so
/// top-right composer credits are never dropped as copyright.
pub fn is_copyright_excluding_trailing_cc_tag(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    let stripped = strip_cc_or_pd_bracketed_tags(&clean);
    if stripped.len() != clean.len() && stripped.chars().any(char::is_alphanumeric) {
        return is_copyright_text(stripped.trim());
    }
    is_copyright_text(&clean)
}

const BY_COMPOSER_STOPWORDS: &[&str] = &[
    "the",
    "a",
    "an",
    "my",
    "myself",
    "yourself",
    "himself",
    "herself",
    "itself",
    "ourselves",
    "themselves",
    "all",
    "your",
    "our",
    "his",
    "her",
    "its",
    "their",
    "this",
    "that",
    "these",
    "those",
    "some",
    "any",
    "no",
    "every",
    "one",
    "two",
    "three",
    "and",
    "or",
    "but",
    "for",
    "nor",
    "yet",
    "so",
    "in",
    "on",
    "at",
    "to",
    "of",
    "with",
    "from",
    "heart",
    "chance",
    "design",
    "faith",
    "grace",
    "hand",
    "hands",
    "law",
    "mistake",
    "night",
    "day",
    "side",
    "step",
    "time",
    "way",
    "now",
    "then",
    "far",
    "near",
    "request",
    "means",
    "memory",
    "sight",
    "name",
    "candlelight",
    "moonlight",
];

const BY_COMPOSER_PARTICLES: &[&str] = &[
    "&", "and", "van", "von", "de", "da", "di", "du", "del", "della", "des", "der", "den", "ter",
    "la", "le", "af", "av",
];

fn strip_trailing_lifespan(s: &str) -> &str {
    let trimmed = s.trim_end();
    if let Some(before_paren) = trimmed.strip_suffix(')') {
        if let Some(open_idx) = before_paren.rfind('(') {
            let inner = before_paren[open_idx + 1..].trim();
            // Match 1[4-9]\d{2} [-–—] (1[4-9]\d{2} | 20\d{2} | present)?
            if let Some(dash_pos) = inner.find(['-', '–', '—']) {
                let left = inner[..dash_pos].trim();
                let dash_len = inner[dash_pos..].chars().next().unwrap().len_utf8();
                let right = inner[dash_pos + dash_len..].trim();
                let left_ok = left.len() == 4
                    && left.bytes().all(|b| b.is_ascii_digit())
                    && left.starts_with('1')
                    && matches!(left.as_bytes()[1], b'4'..=b'9');
                let right_ok = right.is_empty()
                    || right.eq_ignore_ascii_case("present")
                    || (right.len() == 4
                        && right.bytes().all(|b| b.is_ascii_digit())
                        && ((right.starts_with('1')
                            && matches!(right.as_bytes()[1], b'4'..=b'9'))
                            || right.starts_with("20")));
                if left_ok && right_ok {
                    return before_paren[..open_idx].trim_end();
                }
            }
        }
    }
    trimmed
}

fn is_valid_by_name_part(part: &str) -> bool {
    if part.is_empty() {
        return false;
    }
    let mut chars = part.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_uppercase() {
        return false;
    }
    part.chars()
        .all(|c| c.is_alphanumeric() || matches!(c, '.' | '\'' | '’' | '-'))
        && part.chars().any(|c| c.is_alphabetic())
}

/// Return true for `By <Person Name>` attribution while blocking prose titles
/// like `"By Myself"`, `"By Heart"`, `"By the River"`, or `"By Design"`.
pub fn is_by_composer(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    let lower_head: String = clean.chars().take(3).collect::<String>().to_lowercase();
    let after_by = if lower_head.starts_with("by:") {
        &clean[3..]
    } else if lower_head.starts_with("by")
        && clean[2..].chars().next().is_some_and(char::is_whitespace)
    {
        &clean[2..]
    } else {
        return false;
    };
    let rest_raw = after_by.trim_start();
    if rest_raw.is_empty() {
        return false;
    }
    let rest = strip_trailing_lifespan(rest_raw)
        .trim_matches(|c: char| c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':'));
    if rest.is_empty() {
        return false;
    }
    if is_copyright_text(&clean)
        || is_in_score_performance_directive(rest)
        || is_part_or_score_type_label(rest)
        || is_grade_or_duration_text(rest)
        || is_musical_tempo_marking(rest)
    {
        return false;
    }

    let tokens: Vec<&str> = rest
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| matches!(c, ',' | ';' | ':')))
        .filter(|t| !t.is_empty())
        .collect();
    if !(1..=7).contains(&tokens.len()) {
        return false;
    }
    let first_low = tokens[0].trim_end_matches('.').to_lowercase();
    if BY_COMPOSER_STOPWORDS.contains(&first_low.as_str()) {
        return false;
    }

    let mut non_particle_count = 0usize;
    for (idx, &tok) in tokens.iter().enumerate() {
        let low = tok.trim_end_matches('.').to_lowercase();
        if idx > 0 && BY_COMPOSER_PARTICLES.contains(&low.as_str()) {
            continue;
        }
        if idx == 0 && BY_COMPOSER_STOPWORDS.contains(&low.as_str()) {
            return false;
        }
        if tok.contains('/') {
            let halves: Vec<&str> = tok.split('/').collect();
            if halves.iter().any(|h| !is_valid_by_name_part(h)) {
                return false;
            }
            non_particle_count += 1;
            continue;
        }
        if !is_valid_by_name_part(tok) {
            return false;
        }
        non_particle_count += 1;
    }
    non_particle_count >= 1
}

// ---------------------------------------------------------------------------
// 6. OCR Gibberish, Archival Colorbar & Margin Noise Filters
// ---------------------------------------------------------------------------

fn is_gibberish_vowel(c: char) -> bool {
    matches!(
        c,
        'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'A' | 'E' | 'I' | 'O' | 'U' | 'Y'
            | 'à'..='æ' | 'è'..='ï' | 'ò'..='ö' | 'ø'..='ü' | 'ý' | 'ÿ'
            | 'À'..='Æ' | 'È'..='Ï' | 'Ò'..='Ö' | 'Ø'..='Ü' | 'Ý' | 'Ÿ'
            | 'œ' | 'Œ' | 'ě' | 'ů' | 'Ě' | 'Ů'
            | 'ą' | 'Ą' | 'ę' | 'Ę' | 'ă' | 'Ă' | 'ő' | 'Ő' | 'ű' | 'Ű'
            | 'ā' | 'ē' | 'ī' | 'ō' | 'ū' | 'Ā' | 'Ē' | 'Ī' | 'Ō' | 'Ū'
            | 'ė' | 'Ė' | 'į' | 'Į' | 'ų' | 'Ų'
            | 'а' | 'е' | 'ё' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я' | 'і' | 'ї' | 'є' | 'ѣ'
            | 'А' | 'Е' | 'Ё' | 'И' | 'О' | 'У' | 'Ы' | 'Э' | 'Ю' | 'Я' | 'І' | 'Ї' | 'Є' | 'Ѣ'
    )
}

fn has_internal_dot_mixed_gibberish(s: &str) -> bool {
    let b = s.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'.' && i >= 3 {
            let mut left = 0usize;
            while left < i && b[i - 1 - left].is_ascii_lowercase() {
                left += 1;
            }
            if left >= 3 {
                let mut right = 0usize;
                while i + 1 + right < b.len() && b[i + 1 + right].is_ascii_alphabetic() {
                    right += 1;
                }
                if (1..=4).contains(&right)
                    && s[i + 1 + right..]
                        .chars()
                        .next()
                        .is_none_or(|c| !is_word_char(c))
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Return true for staff-line OCR gibberish such as `"tddjlnd.Jd"`.
pub fn looks_like_ocr_gibberish(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return true;
    }
    if has_internal_dot_mixed_gibberish(&clean) {
        return true;
    }
    let mut alpha_runs: Vec<Vec<char>> = Vec::new();
    let mut cur: Vec<char> = Vec::new();
    for ch in clean.chars() {
        if ch.is_alphabetic() {
            cur.push(ch);
        } else if !cur.is_empty() {
            alpha_runs.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        alpha_runs.push(cur);
    }
    if alpha_runs.is_empty() {
        return false;
    }
    for run in &alpha_runs {
        if run.len() >= 5 && !run.iter().any(|&c| is_gibberish_vowel(c)) {
            return true;
        }
    }
    let total_alpha: usize = alpha_runs.iter().map(Vec::len).sum();
    let has_any_vowel = alpha_runs
        .iter()
        .any(|r| r.iter().any(|&c| is_gibberish_vowel(c)));
    if total_alpha >= 4
        && !has_any_vowel
        && !(alpha_runs.len() == 1
            && alpha_runs[0].len() <= 4
            && alpha_runs[0].iter().all(|c| c.is_uppercase()))
    {
        return true;
    }
    false
}

fn contains_cid_token(s: &str) -> bool {
    let lower = s.to_lowercase();
    for (idx, _) in lower.match_indices("cid") {
        let before_ok = lower[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        if !before_ok {
            continue;
        }
        let after = &lower[idx + 3..];
        let d_len = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if d_len > 0 && after[d_len..].trim_start().starts_with(':') {
            return true;
        }
    }
    false
}

#[inline]
fn is_margin_noise_symbol_char(c: char) -> bool {
    matches!(
        c,
        '<' | '>' | '|' | '~' | '^' | '*' | '_' | '=' | '+' | '\\' | '/' | '{' | '}' | '[' | ']'
    )
}

/// Return true if OCR text is non-linguistic garbage / music-symbol noise.
pub fn is_non_linguistic_ocr_noise(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() || contains_cid_token(&clean) || looks_like_ocr_gibberish(&clean) {
        return true;
    }
    let n_alpha = clean.chars().filter(|c| c.is_alphabetic()).count();
    if n_alpha < 2 {
        return true;
    }
    let n_digit = clean.chars().filter(|c| c.is_ascii_digit()).count();
    let n_alnum = n_alpha + n_digit;
    let n_nonspace = clean.chars().filter(|c| !c.is_whitespace()).count();
    if n_nonspace == 0 {
        return true;
    }
    let n_sym = n_nonspace.saturating_sub(n_alnum);

    let mut max_alpha_run = 0usize;
    let mut cur_run = 0usize;
    for ch in clean.chars() {
        if ch.is_alphabetic() {
            cur_run += 1;
            max_alpha_run = max_alpha_run.max(cur_run);
        } else {
            cur_run = 0;
        }
    }

    if max_alpha_run <= 1 {
        let is_spaced_abbrev = n_alpha >= 4
            && !clean.chars().any(is_margin_noise_symbol_char)
            && clean.split_whitespace().all(|t| {
                let s = t.trim_end_matches('.');
                s.chars().count() == 1 && s.chars().next().is_some_and(char::is_uppercase)
            });
        if !is_spaced_abbrev {
            return true;
        }
    }

    let char_len = clean.chars().count();
    if (n_alnum as f64 / char_len as f64) < 0.45 {
        return true;
    }
    if (n_alnum as f64 / n_nonspace as f64) < 0.55 {
        return true;
    }
    if n_alpha < 3
        && ((n_sym as f64 / n_nonspace as f64) > 0.30
            || clean.chars().any(is_margin_noise_symbol_char))
    {
        return true;
    }
    if max_alpha_run < 3 {
        if clean.chars().any(is_margin_noise_symbol_char) || clean.ends_with([':', ';', '=']) {
            return true;
        }
        if n_alpha <= 3
            && n_digit >= 1
            && clean
                .split_whitespace()
                .any(|t| t.chars().count() == 1 && t.chars().next().is_some_and(char::is_lowercase))
        {
            return true;
        }
        let all_alpha_lower = clean
            .chars()
            .filter(|c| c.is_alphabetic())
            .all(char::is_lowercase);
        if n_alpha <= 3 && all_alpha_lower && n_sym >= 1 {
            return true;
        }
    }
    false
}

const ARCHIVAL_COLORBAR_WORDS: &[&str] = &[
    "yellow",
    "magenta",
    "cyan",
    "white",
    "black",
    "red",
    "green",
    "gren",
    "maggnta",
    "blue",
    "brown",
    "violet",
    "orange",
    "kodak",
    "tiffen",
    "agfa",
    "x-rite",
    "colorchecker",
    "qpcard",
    "grayscale",
    "greyscale",
    "gray",
    "grey",
    "scale",
    "control",
    "patches",
    "patch",
    "inch",
    "inches",
    "cm",
    "mm",
    "q-13",
    "q-14",
    "q13",
    "q14",
    "3-color",
    "separation",
    "guide",
    "color",
    "colour",
];

const ARCHIVAL_COLORBAR_CORE: &[&str] = &[
    "yellow",
    "magenta",
    "maggnta",
    "cyan",
    "white",
    "black",
    "gren",
    "inches",
    "kodak",
    "tiffen",
    "agfa",
    "x-rite",
    "colorchecker",
    "qpcard",
    "grayscale",
    "greyscale",
    "q-13",
    "q-14",
    "q13",
    "q14",
    "3-color",
];

/// Return true if `text` is Kodak/archival color-bar or calibration-chart noise.
pub fn is_archival_colorbar_text(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    let lower = clean.to_lowercase();
    if contains_word_ci(&lower, "kodak")
        || contains_word_ci(&lower, "grayscale")
        || contains_word_ci(&lower, "greyscale")
        || contains_word_ci(&lower, "q13")
        || contains_word_ci(&lower, "q14")
        || contains_phrase_ci(&lower, &["color", "patches"])
        || contains_phrase_ci(&lower, &["color", "control", "patches"])
        || contains_phrase_ci(&lower, &["gray", "scale"])
        || contains_phrase_ci(&lower, &["grey", "scale"])
        || contains_phrase_ci(&lower, &["separation", "guide"])
        || contains_phrase_ci(&lower, &["q", "13"])
        || contains_phrase_ci(&lower, &["q", "14"])
        || lower.contains("q-13")
        || lower.contains("q-14")
    {
        return true;
    }

    let alpha_words: Vec<String> = lower
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| {
                matches!(
                    c,
                    '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '"' | '\''
                )
            })
            .to_string()
        })
        .filter(|w| !w.is_empty() && w.chars().any(|c| c.is_alphabetic()))
        .collect();
    if alpha_words.is_empty() {
        return false;
    }
    if alpha_words.len() == 1 {
        return ARCHIVAL_COLORBAR_CORE.contains(&alpha_words[0].as_str());
    }
    alpha_words
        .iter()
        .all(|w| ARCHIVAL_COLORBAR_WORDS.contains(&w.as_str()))
        && alpha_words
            .iter()
            .any(|w| ARCHIVAL_COLORBAR_CORE.contains(&w.as_str()))
}

const CLOSED_SET_DYNAMICS: &[&str] = &[
    "p", "pp", "ppp", "pppp", "f", "ff", "fff", "ffff", "mp", "mf", "fp", "pf", "sf", "sfz", "sfp",
    "sfpp", "sffz", "fz", "rf", "rfz",
];

const MARGIN_META_DIRECTIVE_CORE_WORDS: &[&str] = &[
    "cresc",
    "crescendo",
    "dim",
    "dimin",
    "diminuendo",
    "decresc",
    "decrescendo",
    "espress",
    "espr",
    "espressivo",
    "rit",
    "ritard",
    "ritardando",
    "rall",
    "rallentando",
    "accel",
    "accelerando",
    "pizz",
    "arco",
    "dolce",
    "legato",
    "staccato",
    "marcato",
    "tenuto",
    "sempre",
    "subito",
    "simile",
    "sim",
    "tacet",
    "divisi",
    "div",
    "unis",
    "trem",
    "gliss",
    "vibr",
    "smorz",
    "smorzando",
    "morendo",
    "calando",
    "rubato",
    "stringendo",
    "allargando",
    "sord",
    "sordino",
    "sordini",
    "tempo",
];

const MARGIN_META_DIRECTIVE_MODIFIERS: &[&str] = &[
    "a", "al", "con", "e", "ed", "molto", "piu", "più", "poco", "senza", "sub",
];

fn is_sticking_run(s: &str) -> bool {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() == 1 {
        let w = words[0];
        return w.len() >= 3 && w.bytes().all(|b| b == b'R' || b == b'L');
    }
    words.len() >= 2
        && words
            .iter()
            .all(|w| w.len() >= 2 && w.bytes().all(|b| b == b'R' || b == b'L'))
}

/// Return true if margin-fallback OCR text is non-metadata noise (including
/// `alnum_stripped.len() <= 2` like `"A1"`, archival colorbars, sticking runs,
/// closed-set dynamics, and bare musical directives).
pub fn is_non_metadata_margin_noise(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() || clean.chars().count() <= 2 {
        return true;
    }
    let alnum_stripped: String = clean
        .chars()
        .filter(|c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']' | '-'
                )
        })
        .collect();
    if alnum_stripped.chars().count() <= 2 {
        return true;
    }
    if is_non_linguistic_ocr_noise(&clean)
        || is_archival_colorbar_text(&clean)
        || is_metronome_eq(&clean)
        || is_sticking_run(&clean)
    {
        return true;
    }
    let lower = clean.to_lowercase();
    if CLOSED_SET_DYNAMICS.contains(&lower.as_str()) {
        return true;
    }
    let words: Vec<&str> = lower
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| {
                matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | '(' | ')' | '[' | ']')
            })
        })
        .filter(|w| !w.is_empty())
        .collect();
    if !words.is_empty()
        && words.iter().all(|w| {
            MARGIN_META_DIRECTIVE_CORE_WORDS.contains(w)
                || MARGIN_META_DIRECTIVE_MODIFIERS.contains(w)
        })
        && words
            .iter()
            .any(|w| MARGIN_META_DIRECTIVE_CORE_WORDS.contains(w))
    {
        return true;
    }
    false
}

/// Extract a clean page number string `1..=999` (or `1..=4000` with explicit
/// `Page`/`Pg.`/`p.`/`Seite`/`S.` prefix).
pub fn parse_page_number(text: &str) -> Option<String> {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() || clean.len() > 16 || is_copyright_text(&clean) {
        return None;
    }
    let lower = clean.to_lowercase();
    for prefix in &["page", "pg.", "pg", "pp.", "pp", "p.", "p", "seite", "s."] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let needs_space = !prefix.ends_with('.');
            if needs_space && !rest.starts_with(char::is_whitespace) {
                continue;
            }
            let r = rest
                .trim()
                .trim_start_matches(['-', '–', '—', ' '])
                .trim_end_matches(['-', '–', '—', ' ']);
            if (1..=4).contains(&r.len()) && r.bytes().all(|b| b.is_ascii_digit()) {
                if let Ok(v) = r.parse::<u32>() {
                    if (1..=4000).contains(&v) {
                        return Some(v.to_string());
                    }
                }
            }
            return None;
        }
    }
    let bare = clean.trim_matches(|c: char| c.is_whitespace() || matches!(c, '-' | '–' | '—'));
    if (1..=3).contains(&bare.len()) && bare.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(v) = bare.parse::<u32>() {
            if (1..=999).contains(&v) {
                return Some(v.to_string());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 7. Chord Symbol Validators & Multi-Chord Splitters
// ---------------------------------------------------------------------------

/// Return true if `s` matches the canonical chord-symbol grammar (`HARM_CHORD_RE`).
pub fn is_valid_harm_chord(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    if matches!(s, "N.C." | "NC" | "N.C" | "NC.") {
        return true;
    }
    let b = s.as_bytes();
    if !matches!(b[0], b'A'..=b'G') {
        return false;
    }
    let mut pos = 1usize;
    if let Some(ch) = s[pos..].chars().next() {
        if matches!(ch, '#' | 'b' | '♯' | '♭') {
            pos += ch.len_utf8();
        }
    }

    // Quality token candidates matching:
    // (?:(?:min|m|-)(?:[Mm]aj|ma|M|\u0394|\u2206)|[Mm]aj|min|ma|mi|dim|aug|sus|add|dom|alt|m|M|\u0394|\u2206|\u00b0|\u00f8|\+|-)?
    // Try every matching quality prefix (including empty quality `pos`) so backtracking
    // matches regex semantics (e.g. "Cmadd9" falls back from "ma" to "m" + "add9").
    const QUALS: &[&str] = &[
        "minMaj", "minmaj", "minma", "minM", "minΔ", "min∆", "mMaj", "mmaj", "mma", "mM", "mΔ",
        "m∆", "-Maj", "-maj", "-ma", "-M", "-Δ", "-∆", "Maj", "maj", "min", "ma", "mi", "dim",
        "aug", "sus", "add", "dom", "alt", "m", "M", "Δ", "∆", "°", "ø", "+", "-",
    ];
    for &q in QUALS {
        if s[pos..].starts_with(q) && match_harm_ext_and_tail(s, pos + q.len()) {
            return true;
        }
    }
    match_harm_ext_and_tail(s, pos)
}

fn match_harm_ext_and_tail(s: &str, mut p: usize) -> bool {
    // Optional (sus[24]?|add[0-9]{1,2})?
    if let Some(rest) = s[p..].strip_prefix("sus") {
        p += 3;
        if rest.starts_with('2') || rest.starts_with('4') {
            p += 1;
        }
    } else if let Some(rest) = s[p..].strip_prefix("add") {
        let d = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=2).contains(&d) {
            p += 3 + d;
        }
    }

    // Optional [0-9]{1,2} followed by 0+ modifiers
    let d_len = s[p..].bytes().take_while(|b| b.is_ascii_digit()).count();
    if d_len > 2 {
        return false;
    }
    if d_len >= 1 {
        p += d_len;
        loop {
            let rem = &s[p..];
            if rem.starts_with("alt") {
                p += 3;
            } else if let Some(r) = rem.strip_prefix("sus") {
                p += 3;
                if r.starts_with('2') || r.starts_with('4') {
                    p += 1;
                }
            } else if let Some(r) = rem.strip_prefix("add") {
                let d = r.bytes().take_while(|b| b.is_ascii_digit()).count();
                if (1..=2).contains(&d) {
                    p += 3 + d;
                } else {
                    break;
                }
            } else if let Some(c) = rem.chars().next() {
                if matches!(c, '#' | 'b' | '♯' | '♭' | '+' | '-') {
                    let after_c = &rem[c.len_utf8()..];
                    let d = after_c.bytes().take_while(|b| b.is_ascii_digit()).count();
                    if (1..=2).contains(&d) {
                        p += c.len_utf8() + d;
                        continue;
                    }
                    break;
                } else if c == '/' {
                    let after_s = &rem[1..];
                    let d = after_s.bytes().take_while(|b| b.is_ascii_digit()).count();
                    if (1..=2).contains(&d) {
                        p += 1 + d;
                        continue;
                    }
                    break;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }

    // Optional ([^()]{1,12})
    if s[p..].starts_with('(') {
        if let Some(close_rel) = s[p + 1..].find(')') {
            let inner = &s[p + 1..p + 1 + close_rel];
            let c_len = inner.chars().count();
            if (1..=12).contains(&c_len) && !inner.contains('(') {
                p += 1 + close_rel + 1;
            } else {
                return false;
            }
        } else {
            return false;
        }
    }

    // Optional /[A-G][#b♯♭]?
    if let Some(rem) = s[p..].strip_prefix('/') {
        let mut chars = rem.chars();
        let Some(root) = chars.next() else {
            return false;
        };
        if !matches!(root, 'A'..='G') {
            return false;
        }
        p += 2;
        if let Some(acc) = chars.next() {
            if matches!(acc, '#' | 'b' | '♯' | '♭') {
                p += acc.len_utf8();
            }
        }
    }

    p == s.len()
}

fn strip_volta_prefix(clean: &str) -> &str {
    let b = clean.as_bytes();
    if b.len() >= 3
        && matches!(b[0], b'1'..=b'4')
        && b[1] == b'.'
        && clean[2..].chars().next().is_some_and(char::is_whitespace)
    {
        return clean[2..].trim_start();
    }
    clean
}

/// Normalize OCR chord candidate by stripping leading volta prefixes (`1. B7`)
/// and collapsing internal whitespace (`Bb 6` -> `Bb6`).
pub fn normalize_harm_chord_candidate(text: &str) -> String {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return String::new();
    }
    let no_volta = strip_volta_prefix(&clean).trim();
    if no_volta.is_empty() || no_volta.chars().count() > 20 {
        return String::new();
    }
    let compact: String = no_volta.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() || compact.chars().count() > 16 {
        return String::new();
    }
    compact
}

/// Split a box containing 2-4 space-separated strict chord symbols into tokens.
pub fn split_multi_chord_tokens(text: &str) -> Option<Vec<String>> {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return None;
    }
    let no_volta = strip_volta_prefix(&clean).trim();
    if no_volta.is_empty() {
        return None;
    }
    let raw_tokens: Vec<String> = no_volta
        .split(' ')
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    if !(2..=4).contains(&raw_tokens.len()) {
        return None;
    }
    for tok in &raw_tokens {
        if tok.chars().count() > 16
            || !tok.bytes().next().is_some_and(|b| matches!(b, b'A'..=b'G'))
            || !is_valid_harm_chord(tok)
        {
            return None;
        }
    }
    Some(raw_tokens)
}

fn is_multi_chord_prose_word(tok: &str) -> bool {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    let rest: Vec<char> = chars.collect();
    rest.len() >= 2 && rest.iter().all(|c| c.is_ascii_lowercase())
}

/// Lenient TypeScript-parity multi-chord splitter allowing mixed annotations
/// as long as valid chord symbols dominate (`>= 2` chords, `>= 3 * prose_words`,
/// and `>= 50%` of raw tokens).
pub fn split_multi_chord_tokens_lenient(text: &str) -> Option<Vec<String>> {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return None;
    }
    let no_volta = {
        let stripped = strip_volta_prefix(&clean);
        if stripped
            .bytes()
            .next()
            .is_some_and(|b| matches!(b, b'A'..=b'G'))
        {
            stripped
        } else {
            clean.as_str()
        }
    };
    let raw_tokens: Vec<&str> = no_volta.split(' ').filter(|s| !s.is_empty()).collect();
    if raw_tokens.len() < 2 {
        return None;
    }
    let mut valid_tokens = Vec::new();
    let mut prose_word_count = 0usize;
    for tok in &raw_tokens {
        if tok.chars().count() <= 16
            && tok.bytes().next().is_some_and(|b| matches!(b, b'A'..=b'G'))
            && is_valid_harm_chord(tok)
        {
            valid_tokens.push((*tok).to_string());
        } else if is_multi_chord_prose_word(tok) {
            prose_word_count += 1;
        }
    }
    if valid_tokens.len() < 2 {
        return None;
    }
    if prose_word_count > 0 && valid_tokens.len() < 3 * prose_word_count {
        return None;
    }
    if valid_tokens.len() * 2 < raw_tokens.len() {
        return None;
    }
    Some(valid_tokens)
}

fn is_explicit_single_chord_for_part_filter(compact: &str) -> bool {
    if compact.is_empty() || compact.chars().count() > 16 || !is_valid_harm_chord(compact) {
        return false;
    }
    if matches!(compact, "N.C." | "NC" | "N.C" | "NC.") {
        return true;
    }
    // Single bare letter [A-G] without accidental/quality/digits/slash is NOT explicit
    if compact.len() == 1 {
        return false;
    }
    // E.g. Bb, F#, Am7, G/B, Cmaj7, F°
    true
}

/// Return true if `text` is an explicit chord symbol (or multi-chord line) that
/// should be excluded from `<part_name>` / margin attribution.
pub fn is_explicit_chord_symbol_for_part_filter(text: &str) -> bool {
    if let Some(multi) = split_multi_chord_tokens_lenient(text) {
        if multi
            .iter()
            .any(|t| is_explicit_single_chord_for_part_filter(t))
        {
            return true;
        }
    }
    let compact: String = sanitize_ocr_text(text)
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    is_explicit_single_chord_for_part_filter(&compact)
}

// ---------------------------------------------------------------------------
// 8. Tag-Specific Precision Validator & Misc Lexicon Helpers
// ---------------------------------------------------------------------------

fn is_boilerplate_filename(clean: &str) -> bool {
    let lower = clean.to_lowercase();
    for ext in &[".mxl", ".musicxml", ".xml", ".pdf", ".mscz", ".mscx"] {
        for (idx, _) in lower.match_indices(ext) {
            let after_ok = lower[idx + ext.len()..]
                .chars()
                .next()
                .is_none_or(|c| !is_word_char(c));
            if after_ok {
                return true;
            }
        }
    }
    false
}

fn is_boilerplate_text(clean: &str) -> bool {
    if clean.contains('©') {
        return true;
    }
    let lower = clean.to_lowercase();
    if lower.contains("http://") || lower.contains("https://") || lower.contains("www.") {
        return true;
    }
    for w in &["copyright", "imslp", "musescore"] {
        if contains_word_ci(&lower, w) {
            return true;
        }
    }
    const PHRASES: &[&[&str]] = &[
        &["all", "rights", "reserved"],
        &["published", "by"],
        &["printed", "in"],
        &["composed", "by"],
        &["arranged", "by"],
        &["arr.", "by"],
        &["words", "by"],
        &["music", "by"],
        &["lyrics", "by"],
        &["edited", "by"],
        &["transcribed", "by"],
        &["engraved", "by"],
        &["public", "domain"],
    ];
    for ph in PHRASES {
        if contains_phrase_ci(&lower, ph) {
            return true;
        }
    }
    // page \d+ or p. \d+
    for (kw, need_ws) in &[("page", true), ("p.", false)] {
        for (idx, _) in lower.match_indices(kw) {
            let before_ok = lower[..idx]
                .chars()
                .next_back()
                .is_none_or(|c| !is_word_char(c));
            if !before_ok {
                continue;
            }
            let after = &lower[idx + kw.len()..];
            if *need_ws && !after.starts_with(char::is_whitespace) {
                continue;
            }
            let after_ws = after.trim_start();
            let d_len = after_ws.bytes().take_while(|b| b.is_ascii_digit()).count();
            if d_len > 0
                && after_ws[d_len..]
                    .chars()
                    .next()
                    .is_none_or(|c| !is_word_char(c))
            {
                return true;
            }
        }
    }
    // Lifespan range 1[5-9]\d{2} - [12]\d{3}
    for (idx, _) in lower.match_indices('-') {
        if check_year_range_around(&lower, idx, 1) {
            return true;
        }
    }
    for (idx, _) in lower.match_indices('–') {
        if check_year_range_around(&lower, idx, '–'.len_utf8()) {
            return true;
        }
    }
    for (idx, _) in lower.match_indices('—') {
        if check_year_range_around(&lower, idx, '—'.len_utf8()) {
            return true;
        }
    }
    false
}

fn check_year_range_around(s: &str, dash_idx: usize, dash_len: usize) -> bool {
    let left = s[..dash_idx].trim_end();
    let right = s[dash_idx + dash_len..].trim_start();
    let lb = left.as_bytes();
    let rb = right.as_bytes();
    if lb.len() < 4 || rb.len() < 4 {
        return false;
    }
    let l4 = &lb[lb.len() - 4..];
    let r4 = &rb[..4];
    let l_ok = l4.iter().all(u8::is_ascii_digit)
        && l4[0] == b'1'
        && matches!(l4[1], b'5'..=b'9')
        && left[..lb.len() - 4]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
    let r_ok = r4.iter().all(u8::is_ascii_digit)
        && matches!(r4[0], b'1' | b'2')
        && right[4..].chars().next().is_none_or(|c| !is_word_char(c));
    l_ok && r_ok
}

const NON_REHEARSAL_MUSICAL_TOKENS: &[&str] = &[
    "8va",
    "8vb",
    "15ma",
    "15mb",
    "tr",
    "a2",
    "a 2",
    "div",
    "unis",
    "sim",
    "simile",
    "arco",
    "pizz",
    "rit",
    "ritard",
    "rall",
    "accel",
    "dim",
    "cresc",
    "decresc",
    "fine",
    "d.c",
    "d.s",
    "dc",
    "ds",
    "dolce",
    "espr",
    "espress",
    "espressivo",
    "marc",
    "marcato",
    "legato",
    "stacc",
    "staccato",
    "ten",
    "tenuto",
    "sotto",
    "sempre",
    "molto",
    "poco",
    "tutti",
    "largo",
    "adagio",
    "lento",
    "grave",
    "presto",
    "vivo",
    "mosso",
    "solo",
    "coda",
    "segno",
    "tacet",
    "loco",
    "ped",
    "muted",
    "open",
    "bis",
    "vivace",
    "mäßig",
    "massig",
    "mässig",
    "bewegt",
    "ruhig",
    "rasch",
    "modéré",
    "modere",
    "animé",
    "anime",
    "lent",
    "vif",
    "vite",
    "calme",
    "gai",
    "freely",
    "lively",
    "gently",
    "vabalt",
    "swing",
    "bossa",
    "rock",
    "fast",
    "slow",
    "rubato",
    "funk",
    "soul",
    "gospel",
    "samba",
    "blues",
    "groove",
];

fn is_reh_repeat_volta_nav(inner: &str) -> bool {
    let low = inner.trim().to_lowercase();
    if low.is_empty() {
        return false;
    }
    // 2x, x2
    if let Some(d) = low.strip_suffix(['x', '×']).map(str::trim) {
        if !d.is_empty() && !d.starts_with('0') && d.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    if let Some(d) = low.strip_prefix(['x', '×']).map(str::trim) {
        if !d.is_empty() && !d.starts_with('0') && d.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    // 1st., 2nd., 1., 1., 2.
    let no_dot = low.trim_end_matches('.');
    for suf in &["st", "nd", "rd", "th"] {
        if let Some(d) = no_dot.strip_suffix(suf) {
            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    if low.ends_with('.') {
        let parts: Vec<&str> = low
            .split([',', '-', ' '])
            .filter(|p| !p.is_empty())
            .collect();
        if !parts.is_empty()
            && parts.iter().all(|p| {
                p.strip_suffix('.').is_some_and(|d| {
                    !d.is_empty() && !d.starts_with('0') && d.bytes().all(|b| b.is_ascii_digit())
                })
            })
        {
            return true;
        }
    }
    matches!(
        low.as_str(),
        "repeat" | "rep" | "rep." | "v.s." | "v.s" | "vs"
    ) || matches_in_score_directive_pattern(&low)
}

fn is_reh_section_word(s: &str) -> bool {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.is_empty() {
        return false;
    }
    let mut i = 0usize;
    const INSTS: &[&str] = &[
        "guitar",
        "piano",
        "sax",
        "saxophone",
        "trumpet",
        "horn",
        "drum",
        "bass",
        "organ",
        "vocal",
        "violin",
        "flute",
    ];
    if INSTS.contains(&words[i]) {
        i += 1;
        if i >= words.len() {
            return false;
        }
    }
    let sec = words[i]
        .strip_prefix("pre-")
        .or_else(|| words[i].strip_prefix("post-"))
        .or_else(|| words[i].strip_prefix("pre"))
        .or_else(|| words[i].strip_prefix("post"))
        .unwrap_or(words[i]);
    const SECTIONS: &[&str] = &[
        "solo",
        "chorus",
        "verse",
        "bridge",
        "intro",
        "outro",
        "vamp",
        "trio",
        "refrain",
        "interlude",
        "finale",
        "prelude",
        "tag",
    ];
    if !SECTIONS.contains(&sec) {
        return false;
    }
    i += 1;
    if i == words.len() {
        return true;
    }
    // Optional trailing label like A, B, 1, II, x2, A & B
    let tail = &words[i..];
    tail.iter().all(|t| {
        t.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '&' | '-'))
    })
}

fn is_reh_multiword_allow(inner: &str) -> bool {
    let lower = inner.trim().to_lowercase();
    if is_reh_section_word(&lower) {
        return true;
    }
    if let Some((a, b)) = lower.split_once('-') {
        return is_reh_section_word(a.trim()) && is_reh_section_word(b.trim());
    }
    false
}

fn is_top_left_section_header(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if is_reh_multiword_allow(trimmed) {
        return true;
    }
    let sec_clean = trimmed.trim_matches(|c: char| matches!(c, ' ' | '.' | ':' | '-'));
    let low = sec_clean.to_lowercase();
    if matches!(
        low.as_str(),
        "intro"
            | "chorus"
            | "verse"
            | "trio"
            | "refrain"
            | "bridge"
            | "outro"
            | "interlude"
            | "finale"
            | "prelude"
            | "overture"
            | "coda"
            | "scherzo"
            | "menuetto"
            | "minuet"
    ) {
        return true;
    }
    if let Some(rest) = low.strip_prefix("verse") {
        let trimmed_rest = rest.trim_start();
        if rest.len() > trimmed_rest.len()
            && !trimmed_rest.is_empty()
            && trimmed_rest.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    if let Some(inner) = sec_clean
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .or_else(|| {
            sec_clean
                .strip_prefix('(')
                .and_then(|s| s.strip_suffix(')'))
        })
    {
        if (1..=4).contains(&inner.len()) && inner.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return true;
        }
    }
    false
}

fn is_reh_chord_false_positive(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    // \d+\. or \d+\s*/\s*\d+
    if let Some(d) = s.strip_suffix('.') {
        if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    if let Some((l, r)) = s.split_once('/') {
        let lt = l.trim();
        let rt = r.trim();
        if !lt.is_empty()
            && !rt.is_empty()
            && lt.bytes().all(|b| b.is_ascii_digit())
            && rt.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    if s.chars().count() <= 1 {
        return false;
    }
    // Rehearsal subsection labels like A1, A2, B2, C5, C8, C10, C12.
    // Only standard chord-extension numbers {6, 7, 9, 11, 13} fall through to chord matching.
    let b = s.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'A'..=b'G') && b[1..].iter().all(u8::is_ascii_digit) {
        let ext = s[1..].parse::<u64>().ok();
        if !matches!(ext, Some(6 | 7 | 9 | 11 | 13)) {
            return false;
        }
    }
    is_valid_harm_chord(s)
}

fn is_reh_dynamic_token(inner: &str) -> bool {
    let nodot = inner.trim_end_matches('.');
    if nodot.is_empty() {
        return false;
    }
    // Single-letter dynamics (f, p) are lowercase; uppercase F/P are rehearsal letters.
    if nodot == "f" || nodot == "p" {
        return true;
    }
    let low = nodot.to_lowercase();
    low != "f" && low != "p" && CLOSED_SET_DYNAMICS.contains(&low.as_str())
}

fn is_reh_non_rehearsal_token(inner: &str) -> bool {
    let nodot = inner.trim_end_matches('.');
    let b = nodot.as_bytes();
    // Uppercase letter + digits (e.g. A1, A2, B2) are rehearsal labels, not orchestral 'a2'.
    if b.len() >= 2 && b[0].is_ascii_uppercase() && b[1..].iter().all(u8::is_ascii_digit) {
        return false;
    }
    let low = nodot.to_lowercase();
    NON_REHEARSAL_MUSICAL_TOKENS.contains(&low.as_str())
}

fn has_reh_prose_noise(inner: &str) -> bool {
    inner.contains("//") || inner.contains("***") || inner.trim_end().ends_with(['?', '!'])
}

fn has_reh_embedded_repeat(inner: &str) -> bool {
    // Matches `\b[1-9]\d*\s*[x\u00d7]\b` (case-insensitive).
    for (idx, ch) in inner.char_indices() {
        if !matches!(ch, '1'..='9') {
            continue;
        }
        let prev_ok = inner[..idx].chars().next_back().is_none_or(|c| !is_word_char(c));
        if !prev_ok {
            continue;
        }
        let mut rest = &inner[idx + ch.len_utf8()..];
        let d_len = rest.bytes().take_while(u8::is_ascii_digit).count();
        rest = &rest[d_len..];
        let ws_trimmed = rest.trim_start();
        let Some(x_ch) = ws_trimmed.chars().next() else {
            continue;
        };
        if !matches!(x_ch, 'x' | 'X' | '×') {
            continue;
        }
        let after_x = &ws_trimmed[x_ch.len_utf8()..];
        if after_x.chars().next().is_none_or(|c| !is_word_char(c)) {
            return true;
        }
    }
    false
}

fn has_reh_embedded_ending(inner: &str) -> bool {
    // Matches `\b\d+(?:st|nd|rd|th)\s+ending\b` (case-insensitive).
    let lower = inner.to_lowercase();
    for (idx, _) in lower.match_indices("ending") {
        let after = &lower[idx + "ending".len()..];
        if !after.chars().next().is_none_or(|c| !is_word_char(c)) {
            continue;
        }
        let before = &lower[..idx];
        let before_ws = before.trim_end();
        // Require at least one whitespace char before "ending".
        if before_ws.len() == before.len() {
            continue;
        }
        let Some(pre_ord) = ["st", "nd", "rd", "th"]
            .iter()
            .find_map(|suf| before_ws.strip_suffix(suf))
        else {
            continue;
        };
        let mut dig_start = pre_ord.len();
        for (i, c) in pre_ord.char_indices().rev() {
            if c.is_ascii_digit() {
                dig_start = i;
            } else {
                break;
            }
        }
        if dig_start == pre_ord.len() {
            continue;
        }
        let prev_ok = pre_ord[..dig_start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        if prev_ok {
            return true;
        }
    }
    false
}

fn has_reh_structured_delim(clean: &str) -> bool {
    clean
        .chars()
        .any(|c| matches!(c, '-' | ':' | '/' | '+' | '(' | ')'))
}

fn is_reh_roman_prefix(clean: &str) -> bool {
    // Matches `^[IVXLCDM]+\.\s+\S`.
    let Some((head, tail)) = clean.split_once('.') else {
        return false;
    };
    if head.is_empty()
        || !head
            .chars()
            .all(|c| matches!(c, 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M'))
    {
        return false;
    }
    let Some(first) = tail.chars().next() else {
        return false;
    };
    first.is_whitespace() && !tail.trim_start().is_empty()
}

fn is_reh_ordinal_prefix(clean: &str) -> bool {
    // Matches `^\d+(?:st|nd|rd|th)\s+[A-Za-z]`.
    let d_len = clean.bytes().take_while(u8::is_ascii_digit).count();
    if d_len == 0 {
        return false;
    }
    let after_digits = &clean[d_len..];
    let Some(after_suf) = ["st", "nd", "rd", "th"]
        .iter()
        .find_map(|suf| after_digits.strip_prefix(suf))
    else {
        return false;
    };
    let Some(first) = after_suf.chars().next() else {
        return false;
    };
    if !first.is_whitespace() {
        return false;
    }
    after_suf
        .trim_start()
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic())
}

fn is_reh_dotted_label(clean: &str) -> bool {
    // Matches `^[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)+$`.
    if !clean.contains('.') {
        return false;
    }
    clean
        .split('.')
        .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_ascii_alphanumeric()))
}

fn is_valid_reh_text(clean: &str) -> bool {
    if is_boilerplate_text(clean) {
        return false;
    }
    let is_boxed = (clean.starts_with('[') && clean.ends_with(']'))
        || (clean.starts_with('(') && clean.ends_with(')'));
    let inner = if is_boxed {
        clean[1..clean.len() - 1].trim()
    } else {
        clean
    };
    if inner.is_empty() || !inner.chars().any(char::is_alphanumeric) {
        return false;
    }
    if inner.contains('_') || has_reh_prose_noise(inner) {
        return false;
    }
    if is_reh_dynamic_token(inner) || is_reh_non_rehearsal_token(inner) {
        return false;
    }
    if is_reh_repeat_volta_nav(inner) || is_musical_tempo_marking(inner) {
        return false;
    }
    if is_reh_chord_false_positive(inner) {
        return false;
    }
    if !is_reh_multiword_allow(inner)
        && (has_reh_embedded_repeat(inner) || has_reh_embedded_ending(inner))
    {
        return false;
    }
    if inner.is_ascii() && inner.bytes().all(|b| b.is_ascii_digit()) {
        return matches!(inner.parse::<u64>(), Ok(1..=9999));
    }
    if is_boxed {
        return clean.chars().count() <= 32;
    }
    if clean.chars().count() <= 6 {
        return true;
    }
    if clean.chars().count() <= 32 && clean.contains(' ') && is_reh_multiword_allow(clean) {
        return true;
    }
    if clean.chars().count() <= 36
        && clean.split_whitespace().count() <= 6
        && inner.chars().filter(|c| c.is_alphanumeric()).count() >= 2
        && (has_reh_structured_delim(clean)
            || is_reh_roman_prefix(clean)
            || is_reh_ordinal_prefix(clean)
            || is_reh_dotted_label(clean))
    {
        return true;
    }
    false
}

fn is_dir_repeat_count(clean: &str) -> bool {
    let low = clean.trim().to_lowercase();
    if let Some(d) = low.strip_suffix(['x', '×']).map(str::trim) {
        return (1..=2).contains(&d.len())
            && !d.starts_with('0')
            && d.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(d) = low.strip_prefix(['x', '×']).map(str::trim) {
        return (1..=2).contains(&d.len())
            && !d.starts_with('0')
            && d.bytes().all(|b| b.is_ascii_digit());
    }
    if low.ends_with('.') {
        let parts: Vec<&str> = low
            .split([',', '-', ' '])
            .filter(|p| !p.is_empty())
            .collect();
        return !parts.is_empty()
            && parts.iter().all(|p| {
                p.strip_suffix('.').is_some_and(|d| {
                    (1..=2).contains(&d.len())
                        && !d.starts_with('0')
                        && d.bytes().all(|b| b.is_ascii_digit())
                })
            });
    }
    false
}

fn is_part_name_forbidden(clean: &str) -> bool {
    let lower = clean.to_lowercase();
    let trimmed = lower.trim_end_matches('.');
    if matches!(
        trimmed,
        "ped"
            | "con ped"
            | "senza ped"
            | "una corda"
            | "tre corde"
            | "cresc"
            | "decresc"
            | "dim"
            | "dimin"
            | "rit"
            | "ritard"
            | "rall"
            | "accel"
            | "a tempo"
            | "espressivo"
            | "espr"
            | "dolce"
            | "legato"
            | "marcato"
    ) || lower == "ped. *"
        || lower == "ped.*"
    {
        return true;
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if let Some(&last) = words.last() {
        if CLOSED_SET_DYNAMICS.contains(&last) {
            const DYN_MODS: &[&str] = &[
                "sempre",
                "subito",
                "sub",
                "sub.",
                "molto",
                "poco",
                "piu",
                "più",
                "meno",
                "assai",
                "ben",
                "marcato",
                "espr",
                "espr.",
                "espressivo",
                "dolce",
                "cantabile",
                "tenuto",
            ];
            if words[..words.len() - 1]
                .iter()
                .all(|w| DYN_MODS.contains(w))
            {
                return true;
            }
        }
    }
    false
}

fn is_valid_part_name_hyphen_token(raw_tok: &str) -> bool {
    let tok = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
    let Some((left, right)) = tok.split_once('-') else {
        return true;
    };
    if left.is_empty()
        || right.is_empty()
        || !left.chars().any(char::is_alphabetic)
        || !right.chars().any(char::is_alphabetic)
    {
        return true;
    }
    // Pitch hyphen: B-flat, E-flat, C-Trumpet
    if is_pitch_key_token(left)
        && (right.eq_ignore_ascii_case("flat")
            || right.eq_ignore_ascii_case("sharp")
            || right.chars().next().is_some_and(char::is_uppercase))
    {
        return true;
    }
    // Reduplication: Tam-tam
    if left.eq_ignore_ascii_case(right) {
        return true;
    }
    // Capitalized compound: Alto-Sax
    if left.chars().next().is_some_and(char::is_uppercase)
        && right.chars().next().is_some_and(char::is_uppercase)
    {
        return true;
    }
    // Known prefix: mezzo-soprano, contra-bass, etc.
    matches!(
        left.to_lowercase().as_str(),
        "mezzo" | "counter" | "contra" | "sub" | "glock"
    )
}

fn is_pure_dynamic_lyric_token(text: &str) -> bool {
    let raw = text.trim();
    if raw.is_empty() {
        return false;
    }
    let has_bar_punct = raw
        .chars()
        .any(|c| matches!(c, '|' | '/' | '\\' | '[' | ']'));
    let stripped = raw.trim_matches(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '|' | '/'
                    | '\\'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '.'
                    | ','
                    | ';'
                    | ':'
                    | '!'
                    | '-'
                    | '–'
                    | '—'
                    | '_'
            )
    });
    if stripped.is_empty() {
        return false;
    }
    let low = stripped.to_lowercase();
    if CLOSED_SET_DYNAMICS.contains(&low.as_str()) {
        if low != "p" && low != "f" {
            return true;
        }
        return has_bar_punct;
    }
    false
}

fn is_lyric_shorthand(clean: &str) -> bool {
    let low = clean.to_lowercase();
    matches!(low.as_str(), "//" | "//." | "bis" | "bis." | "etc" | "etc.")
}

fn is_bare_measure_num(clean: &str) -> bool {
    let base = clean.strip_suffix('.').unwrap_or(clean);
    (1..=3).contains(&base.len()) && base.bytes().all(|b| b.is_ascii_digit())
}

fn is_fretboard_glyph(clean: &str) -> bool {
    clean.chars().count() >= 4
        && clean
            .chars()
            .all(|c| matches!(c, 'x' | 'X' | 'o' | 'O' | '0'..='9' | '|' | '-' | ' '))
}

pub fn is_lyric_open_tag(tok: &str) -> bool {
    tok == "<sys_lyr>" || (tok.starts_with("<sys_lyr:") && tok.ends_with('>'))
}

pub fn canonical_open_tag(tok: &str) -> &str {
    if is_lyric_open_tag(tok) {
        "<sys_lyr>"
    } else {
        tok
    }
}

/// Strict tag-specific precision validator for OCR text before injecting into a
/// Layer-3 `bekern` text span (`<harm>`, `<reh>`, `<part_name>`, `<title>`,
/// `<composer>`, `<tempo>`, `<dir>`, `<sys_lyr>` / `<sys_lyr:*>`, fallback).
pub fn validate_ocr_text_for_tag(tag: &str, text: &str) -> bool {
    validate_ocr_text_for_tag_with_opts(tag, text, false)
}

/// Same as [`validate_ocr_text_for_tag`] with optional `fixed_geom` filename guard.
pub fn validate_ocr_text_for_tag_with_opts(tag: &str, text: &str, _fixed_geom: bool) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    if is_boilerplate_filename(&clean) {
        return false;
    }

    let canon = canonical_open_tag(tag);
    match canon {
        "<harm>" => {
            let compact = normalize_harm_chord_candidate(&clean);
            !compact.is_empty() && is_valid_harm_chord(&compact)
        }
        "<reh>" => is_valid_reh_text(&clean),
        "<part_name>" => {
            if clean.chars().count() > 48
                || is_boilerplate_text(&clean)
                || CLOSED_SET_DYNAMICS.contains(&clean.to_lowercase().as_str())
                || is_part_name_forbidden(&clean)
            {
                return false;
            }
            let words: Vec<&str> = clean.split_whitespace().collect();
            if words.len() >= 2 {
                if words.len() > 6 {
                    return false;
                }
                if words[0].chars().next().is_some_and(char::is_lowercase)
                    && !is_part_or_score_type_label(&clean)
                {
                    return false;
                }
                if words.iter().any(|w| !is_valid_part_name_hyphen_token(w)) {
                    return false;
                }
            }
            clean.chars().filter(|c| c.is_alphabetic()).count() >= 2
        }
        "<title>" | "<composer>" => {
            if clean.chars().count() > 96 || is_boilerplate_text(&clean) {
                return false;
            }
            clean.chars().filter(|c| c.is_alphabetic()).count() >= 2
        }
        "<dir>" | "<tempo>" => {
            if clean.chars().count() > 80
                || is_boilerplate_text(&clean)
                || CLOSED_SET_DYNAMICS.contains(&clean.to_lowercase().as_str())
            {
                return false;
            }
            if canon == "<tempo>" && (is_metronome_eq(&clean) || is_musical_tempo_marking(&clean)) {
                return true;
            }
            if canon == "<dir>" && is_dir_repeat_count(&clean) {
                return true;
            }
            let alpha = clean.chars().filter(|c| c.is_alphabetic()).count();
            let alnum = clean.chars().filter(|c| c.is_alphanumeric()).count();
            alpha >= 2 && alnum >= 2
        }
        "<sys_lyr>" => {
            if is_boilerplate_text(&clean)
                || is_pure_dynamic_lyric_token(&clean)
                || is_bare_measure_num(&clean)
                || is_fretboard_glyph(&clean)
            {
                return false;
            }
            if is_lyric_shorthand(&clean) {
                return true;
            }
            clean.chars().any(char::is_alphabetic)
        }
        _ => clean.chars().any(char::is_alphanumeric),
    }
}

/// Return true if an OCR-verified `<part_name>` indicates a transposing instrument or key.
pub fn part_name_has_transposition_qualifier(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return false;
    }
    let lower = clean.to_lowercase();
    if contains_word_ci(&lower, "concert") || lower.contains("(c)") || lower.contains("( c )") {
        return false;
    }
    for prep in &["in ", "en ", "em "] {
        for (idx, _) in lower.match_indices(prep) {
            if idx > 0
                && lower[..idx]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                continue;
            }
            let after = lower[idx + prep.len()..].trim_start();
            let tok = after.split_whitespace().next().unwrap_or("");
            let tok_clean = tok.trim_end_matches(['.', ',', ';', ':', ')', ']']);
            if matches!(tok_clean, "c" | "do" | "ut") {
                return false;
            }
            if is_transposition_key_name(tok_clean) {
                return true;
            }
        }
    }
    let words: Vec<&str> = lower.split_whitespace().collect();
    if words.iter().any(|w| {
        matches!(
            *w,
            "bb" | "b♭"
                | "eb"
                | "e♭"
                | "ab"
                | "a♭"
                | "db"
                | "d♭"
                | "gb"
                | "g♭"
                | "sib"
                | "si♭"
                | "mib"
                | "mi♭"
                | "lab"
                | "la♭"
                | "altsaxophon"
                | "tenorsaxophon"
                | "baritonsaxophon"
                | "sopransaxophon"
        )
    }) {
        return true;
    }
    if contains_phrase_ci(&lower, &["french", "horn"])
        || contains_phrase_ci(&lower, &["english", "horn"])
        || contains_phrase_ci(&lower, &["cor", "anglais"])
        || contains_phrase_ci(&lower, &["corno", "inglese"])
        || contains_phrase_ci(&lower, &["basset", "horn"])
        || lower.contains("englischhorn")
        || lower.contains("englisch horn")
    {
        return true;
    }
    for prefix in &[
        "soprano",
        "sopranino",
        "alto",
        "tenor",
        "baritone",
        "bari",
        "bass",
    ] {
        for sax in &["sax", "saxophone", "saxofon", "saxophon"] {
            if contains_phrase_ci(&lower, &[prefix, sax]) {
                return true;
            }
        }
    }
    false
}

/// Normalize a `<part_name>` string for OMR-vs-OCR disagreement comparison.
pub fn normalize_part_name_for_cmp(text: &str) -> String {
    let clean = sanitize_ocr_text(text).to_lowercase();
    let mut out = String::with_capacity(clean.len());
    let mut need_space = false;
    for ch in clean.chars() {
        if ch.is_alphanumeric() || matches!(ch, '♭' | '♯') {
            if need_space && !out.is_empty() {
                out.push(' ');
            }
            out.push(ch);
            need_space = false;
        } else {
            need_space = true;
        }
    }
    out
}

/// Return true if `tok` closes/advances a measure (excludes `bar-rest`,
/// `bar-rest-hidden`, `bar-repeat-left`, `<bar-mid>`).
pub fn is_closing_bar_token(tok: Option<&str>, prev_tok: Option<&str>) -> bool {
    let Some(t) = tok else {
        return false;
    };
    if t.is_empty() || t == "<bar-mid>" || prev_tok == Some("<bar-mid>") {
        return false;
    }
    t == "bar"
        || t == "="
        || (t.starts_with("bar-")
            && !matches!(t, "bar-rest" | "bar-rest-hidden" | "bar-repeat-left"))
}

// ---------------------------------------------------------------------------
// 9. Attribution Cue Matching & Splitting (shared by Phase 1 / 2 / MusicXML)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttrRole {
    Composer,
    Lyricist,
    Arranger,
    ComposerAndLyricist,
}

impl AttrRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::Composer => "composer",
            Self::Lyricist => "lyricist",
            Self::Arranger => "arranger",
            Self::ComposerAndLyricist => "composer+lyricist",
        }
    }
}

fn has_combined_words_music_cue(text: &str) -> bool {
    let lower = fold_accents_lower(text);
    contains_phrase_ci(&lower, &["words", "&", "music"])
        || contains_phrase_ci(&lower, &["words", "and", "music"])
        || contains_phrase_ci(&lower, &["music", "&", "words"])
        || contains_phrase_ci(&lower, &["music", "and", "words"])
        || contains_phrase_ci(&lower, &["music", "&", "lyrics"])
        || contains_phrase_ci(&lower, &["music", "and", "lyrics"])
        || contains_phrase_ci(&lower, &["lyrics", "&", "music"])
        || contains_phrase_ci(&lower, &["lyrics", "and", "music"])
        || contains_phrase_ci(&lower, &["paroles", "et", "musique"])
        || contains_phrase_ci(&lower, &["musique", "et", "paroles"])
        || contains_phrase_ci(&lower, &["text", "&", "musik"])
        || contains_phrase_ci(&lower, &["text", "und", "musik"])
        || contains_phrase_ci(&lower, &["musik", "&", "text"])
        || contains_phrase_ci(&lower, &["musik", "und", "text"])
        || contains_phrase_ci(&lower, &["sonad", "ja", "viis"])
        || contains_phrase_ci(&lower, &["sonad", "ja", "muusika"])
        || contains_phrase_ci(&lower, &["viis", "ja", "sonad"])
        || contains_phrase_ci(&lower, &["muusika", "ja", "sonad"])
        || lower.contains("words & music")
        || lower.contains("music & words")
        || lower.contains("lyrics & music")
        || lower.contains("music & lyrics")
}

fn is_trad_anon_composer(text: &str) -> bool {
    let t = text
        .trim_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '.'))
        .to_lowercase();
    matches!(t.as_str(), "traditional" | "trad" | "anonymous" | "anon")
}

/// Ordered longest-first attribution cue prefixes for multi-cue splitting & role classification.
fn find_attr_cues(clean: &str) -> Vec<(usize, AttrRole)> {
    let lower = fold_accents_lower(clean);
    let mut hits: Vec<(usize, usize, AttrRole)> = Vec::new();

    // Helper: scan for multi-word or single-word cue at word boundary
    let cues: &[(&[&str], bool, AttrRole)] = &[
        // Combined words & music
        (
            &["words", "&", "music"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["words", "and", "music"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["music", "&", "words"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["music", "and", "words"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["music", "&", "lyrics"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["music", "and", "lyrics"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["lyrics", "&", "music"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["lyrics", "and", "music"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["paroles", "et", "musique"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["musique", "et", "paroles"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["text", "&", "musik"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["text", "und", "musik"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["musik", "&", "text"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["musik", "und", "text"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["sonad", "ja", "viis"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["sonad", "ja", "muusika"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["viis", "ja", "sonad"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        (
            &["muusika", "ja", "sonad"],
            false,
            AttrRole::ComposerAndLyricist,
        ),
        // Arranger cues
        (&["arranged", "by"], false, AttrRole::Arranger),
        (&["arr.", "by"], false, AttrRole::Arranger),
        (&["arr", "by"], false, AttrRole::Arranger),
        (&["arrange", "par"], false, AttrRole::Arranger),
        (&["arrangement", "by"], false, AttrRole::Arranger),
        (&["arrangement", "de"], false, AttrRole::Arranger),
        (&["arrangement", "par"], false, AttrRole::Arranger),
        (&["arranger:"], true, AttrRole::Arranger),
        (&["arr.:"], true, AttrRole::Arranger),
        (&["arr:"], true, AttrRole::Arranger),
        (&["arr."], false, AttrRole::Arranger),
        (&["orchestrated", "by"], false, AttrRole::Arranger),
        (&["orch.", "by"], false, AttrRole::Arranger),
        (&["orch", "by"], false, AttrRole::Arranger),
        (&["orch.:"], true, AttrRole::Arranger),
        (&["orch."], false, AttrRole::Arranger),
        (&["transcribed", "by"], false, AttrRole::Arranger),
        (&["transcrit", "par"], false, AttrRole::Arranger),
        (&["transcr.", "by"], false, AttrRole::Arranger),
        (&["transcr.:"], true, AttrRole::Arranger),
        (&["transcr."], false, AttrRole::Arranger),
        (&["adapted", "by"], false, AttrRole::Arranger),
        (&["adapte", "par"], false, AttrRole::Arranger),
        (&["adapt.", "by"], false, AttrRole::Arranger),
        (&["adapt.:"], true, AttrRole::Arranger),
        (&["adapt."], false, AttrRole::Arranger),
        (&["edited", "by"], false, AttrRole::Arranger),
        (&["editor:"], true, AttrRole::Arranger),
        (&["ed.", "by"], false, AttrRole::Arranger),
        (&["ed.:"], true, AttrRole::Arranger),
        (&["ed."], false, AttrRole::Arranger),
        (&["bearbeitet", "von"], false, AttrRole::Arranger),
        (&["bearbeitung:"], true, AttrRole::Arranger),
        (&["bearb.", "von"], false, AttrRole::Arranger),
        (&["bearb.:"], true, AttrRole::Arranger),
        (&["bearb."], false, AttrRole::Arranger),
        (&["harmonized", "by"], false, AttrRole::Arranger),
        (&["harm.", "by"], false, AttrRole::Arranger),
        (&["setting", "by"], false, AttrRole::Arranger),
        (&["set", "by"], false, AttrRole::Arranger),
        (&["seade:"], true, AttrRole::Arranger),
        (&["arranzeering:"], true, AttrRole::Arranger),
        (&["seadnud"], false, AttrRole::Arranger),
        // Lyricist cues
        (&["lyrics", "by"], false, AttrRole::Lyricist),
        (&["lyric", "by"], false, AttrRole::Lyricist),
        (&["words", "by"], false, AttrRole::Lyricist),
        (&["word", "by"], false, AttrRole::Lyricist),
        (&["text", "by"], false, AttrRole::Lyricist),
        (&["text", "von"], false, AttrRole::Lyricist),
        (&["texte", "de"], false, AttrRole::Lyricist),
        (&["paroles", "de"], false, AttrRole::Lyricist),
        (&["paroles", "par"], false, AttrRole::Lyricist),
        (&["poem", "by"], false, AttrRole::Lyricist),
        (&["libretto", "by"], false, AttrRole::Lyricist),
        (&["verse", "by"], false, AttrRole::Lyricist),
        (&["gedicht", "von"], false, AttrRole::Lyricist),
        (&["worte", "von"], false, AttrRole::Lyricist),
        (&["lyrics:"], true, AttrRole::Lyricist),
        (&["words:"], true, AttrRole::Lyricist),
        (&["text:"], true, AttrRole::Lyricist),
        (&["texte:"], true, AttrRole::Lyricist),
        (&["paroles:"], true, AttrRole::Lyricist),
        (&["poem:"], true, AttrRole::Lyricist),
        (&["poet:"], true, AttrRole::Lyricist),
        (&["libretto:"], true, AttrRole::Lyricist),
        (&["verse:"], true, AttrRole::Lyricist),
        (&["sonad:"], true, AttrRole::Lyricist),
        (&["tekst:"], true, AttrRole::Lyricist),
        // Composer cues
        (&["composed", "by"], false, AttrRole::Composer),
        (&["music", "by"], false, AttrRole::Composer),
        (&["musik", "von"], false, AttrRole::Composer),
        (&["musique", "de"], false, AttrRole::Composer),
        (&["music:"], true, AttrRole::Composer),
        (&["composer:"], true, AttrRole::Composer),
        (&["musik:"], true, AttrRole::Composer),
        (&["komponist:"], true, AttrRole::Composer),
        (&["musique:"], true, AttrRole::Composer),
        (&["compositeur:"], true, AttrRole::Composer),
        (&["viis:"], true, AttrRole::Composer),
        (&["muusika:"], true, AttrRole::Composer),
        (&["helilooja:"], true, AttrRole::Composer),
        (&["traditional"], false, AttrRole::Composer),
        (&["trad."], false, AttrRole::Composer),
        (&["anonymous"], false, AttrRole::Composer),
        (&["anon."], false, AttrRole::Composer),
    ];

    // Note: clean vs folded byte offsets can differ for accented chars (e.g. "Sõnad" -> "sonad").
    // Walk `clean` char-by-char and track byte offsets in both `clean` and `lower` if needed;
    // even simpler: build a mapping from `lower` byte offset -> `clean` byte offset.
    let mut lower_to_clean_byte: Vec<usize> = vec![0; lower.len() + 1];
    let mut l_pos = 0usize;
    for (c_pos, ch) in clean.char_indices() {
        let folded_ch = fold_accents_lower(&clean[c_pos..c_pos + ch.len_utf8()]);
        for _ in 0..folded_ch.len() {
            if l_pos < lower_to_clean_byte.len() {
                lower_to_clean_byte[l_pos] = c_pos;
                l_pos += 1;
            }
        }
    }
    if l_pos < lower_to_clean_byte.len() {
        lower_to_clean_byte[l_pos] = clean.len();
    }

    for &(words, has_colon_suffix, role) in cues {
        if words.len() == 1 && has_colon_suffix {
            let pat = words[0];
            let stem = pat.trim_end_matches(':');
            for (idx, _) in lower.match_indices(stem) {
                let before_ok = lower[..idx]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !is_word_char(c));
                if !before_ok {
                    continue;
                }
                let after = &lower[idx + stem.len()..];
                let ws = after
                    .bytes()
                    .take_while(|b| b.is_ascii_whitespace())
                    .count();
                if after[ws..].starts_with(':') {
                    let end = idx + stem.len() + ws + 1;
                    let orig_start = *lower_to_clean_byte.get(idx).unwrap_or(&idx);
                    let orig_end = *lower_to_clean_byte.get(end).unwrap_or(&clean.len());
                    hits.push((orig_start, orig_end, role));
                }
            }
        } else if words.len() == 1 {
            let pat = words[0];
            for (idx, _) in lower.match_indices(pat) {
                let before_ok = lower[..idx]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !is_word_char(c));
                let end = idx + pat.len();
                let after_ok = if pat.ends_with('.') {
                    lower[end..]
                        .chars()
                        .next()
                        .is_none_or(|c| c.is_whitespace() || matches!(c, ':' | ',' | ';'))
                } else {
                    lower[end..].chars().next().is_none_or(|c| !is_word_char(c))
                };
                if before_ok && after_ok {
                    let orig_start = *lower_to_clean_byte.get(idx).unwrap_or(&idx);
                    let orig_end = *lower_to_clean_byte.get(end).unwrap_or(&clean.len());
                    hits.push((orig_start, orig_end, role));
                }
            }
        } else if let Some((s, e)) = find_word_phrase_ci(&lower, words) {
            let orig_start = *lower_to_clean_byte.get(s).unwrap_or(&s);
            let orig_end = *lower_to_clean_byte.get(e).unwrap_or(&clean.len());
            hits.push((orig_start, orig_end, role));
        }
    }

    // Also handle "&" vs "and" with no spaces around ":" already covered, and deduplicate overlapping spans
    hits.sort_by_key(|h| (h.0, std::cmp::Reverse(h.1)));
    let mut non_overlapping: Vec<(usize, usize, AttrRole)> = Vec::new();
    for (s, e, r) in hits {
        if let Some(&(_, prev_e, _)) = non_overlapping.last() {
            if s < prev_e {
                continue;
            }
        }
        non_overlapping.push((s, e, r));
    }
    non_overlapping
        .into_iter()
        .map(|(s, _, r)| (s, r))
        .collect()
}

fn has_explicit_attribution_cue(text: &str) -> bool {
    has_combined_words_music_cue(text) || !find_attr_cues(text).is_empty()
}

fn classify_single_attribution(text: &str, default_role: AttrRole) -> AttrRole {
    if has_combined_words_music_cue(text) {
        return AttrRole::ComposerAndLyricist;
    }
    let cues = find_attr_cues(text);
    if cues.iter().any(|(_, r)| *r == AttrRole::Arranger) {
        return AttrRole::Arranger;
    }
    if cues.iter().any(|(_, r)| *r == AttrRole::Lyricist) {
        return AttrRole::Lyricist;
    }
    if cues.iter().any(|(_, r)| *r == AttrRole::Composer)
        || is_trad_anon_composer(text)
        || is_by_composer(text)
    {
        return AttrRole::Composer;
    }
    default_role
}

// ---------------------------------------------------------------------------
// 10. Structured Metadata Extraction, Merging & MusicXML Injection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetadataSourceKind {
    ProseHead,
    MarginOcr,
    Bekern,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BrowserMetadataSources {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<MetadataSourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<MetadataSourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub composer: Option<MetadataSourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lyricist: Option<MetadataSourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arranger: Option<MetadataSourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tempo: Option<MetadataSourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copyright: Option<MetadataSourceKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_number: Option<MetadataSourceKind>,
}

impl BrowserMetadataSources {
    fn is_empty(&self) -> bool {
        self.title.is_none()
            && self.subtitle.is_none()
            && self.composer.is_none()
            && self.lyricist.is_none()
            && self.arranger.is_none()
            && self.tempo.is_none()
            && self.copyright.is_none()
            && self.page_number.is_none()
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BrowserPageMetadata {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub composer: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lyricist: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arranger: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tempo: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub copyright: Option<String>,
    #[serde(
        default,
        alias = "page_number",
        skip_serializing_if = "Option::is_none"
    )]
    pub page_number: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sources: Option<BrowserMetadataSources>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PythonMetadataRegion {
    pub cls: String,
    pub role: String,
    pub text: String,
    pub conf: f64,
    pub bbox: [f64; 4],
    pub source: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PythonPageMetadata {
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub composer: Option<String>,
    pub lyricist: Option<String>,
    pub arranger: Option<String>,
    pub lyricist_arranger: Option<String>,
    pub copyright: Option<String>,
    pub page_number: Option<String>,
    pub tempo: Option<String>,
    pub part_name: Option<String>,
    pub regions: Vec<PythonMetadataRegion>,
    pub used_margin_fallback: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct OcrRegionInput {
    #[serde(default)]
    pub cls: String,
    #[serde(default)]
    pub bbox: Option<Vec<f64>>,
    #[serde(default, alias = "bboxNorm")]
    pub bbox_norm: Option<Vec<f64>>,
    #[serde(default, alias = "ocr_conf")]
    pub conf: Option<f64>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub omr_draft: Option<String>,
    #[serde(default)]
    pub is_dummy_bbox: Option<bool>,
    #[serde(default)]
    pub span_idx: Option<usize>,
    #[serde(default)]
    pub span_index: Option<usize>,
    #[serde(default)]
    pub has_musical_anchor: Option<bool>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct OcrDetectionInput {
    #[serde(default)]
    pub bbox: Option<Vec<f64>>,
    #[serde(default, alias = "normBbox", alias = "norm_bbox")]
    pub norm_bbox: Option<Vec<f64>>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub conf: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ExtractPageMetadataOptions {
    #[serde(default, alias = "confThresh")]
    pub conf_thresh: Option<f64>,
    #[serde(default, alias = "topMarginMaxY")]
    pub top_margin_max_y: Option<f64>,
    #[serde(default, alias = "bottomMarginMinY")]
    pub bottom_margin_min_y: Option<f64>,
    #[serde(default, alias = "systemBands", alias = "sys_y_norms")]
    pub system_bands: Option<Vec<[f64; 2]>>,
    #[serde(default, alias = "staffCentersNorm")]
    pub staff_centers_norm: Option<Vec<f64>>,
    #[serde(default, alias = "staffHeightNorm")]
    pub staff_height_norm: Option<f64>,
    #[serde(default, alias = "spPx")]
    pub sp_px: Option<f64>,
    #[serde(default, alias = "pageHeightPx")]
    pub page_height_px: Option<f64>,
    #[serde(default, alias = "proseLayoutTrained")]
    pub prose_layout_trained: Option<bool>,
    #[serde(default, alias = "staffY0")]
    pub staff_y0: Option<f64>,
    #[serde(default, alias = "staffY1")]
    pub staff_y1: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ExtractPageMetadataRequest {
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(
        default,
        alias = "proseRegions",
        alias = "ocr_regions",
        alias = "ocrRegions"
    )]
    pub prose_regions: Vec<OcrRegionInput>,
    #[serde(
        default,
        alias = "ocrDetections",
        alias = "page_dets",
        alias = "pageDets"
    )]
    pub ocr_detections: Vec<OcrDetectionInput>,
    #[serde(default, alias = "bekernTokens")]
    pub bekern_tokens: Vec<String>,
    #[serde(default)]
    pub options: Option<ExtractPageMetadataOptions>,
    #[serde(flatten)]
    pub flat_options: ExtractPageMetadataOptions,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct PageMetadataInput {
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub subtitle: Option<String>,
    #[serde(default)]
    pub composer: Option<String>,
    #[serde(default)]
    pub lyricist: Option<String>,
    #[serde(default)]
    pub arranger: Option<String>,
    #[serde(default)]
    pub lyricist_arranger: Option<String>,
    #[serde(default, alias = "rights", alias = "copyright_footer")]
    pub copyright: Option<String>,
    #[serde(default, alias = "pageNumber")]
    pub page_number: Option<String>,
    #[serde(default, alias = "partName")]
    pub part_name: Option<String>,
    #[serde(default)]
    pub tempo: Option<String>,
}

#[inline]
fn clamp01(v: f64) -> f64 {
    if !v.is_finite() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

fn is_dummy_bbox(bb: &[f64]) -> bool {
    if bb.len() != 4 || bb.iter().any(|v| !v.is_finite()) {
        return true;
    }
    let (x0, y0, x1, y1) = (bb[0], bb[1], bb[2], bb[3]);
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 1e-4 || h <= 1e-4 || (w * h) < 1e-5 {
        return true;
    }
    if x0 <= 1e-4 && y0 <= 1e-4 && y1 <= 0.055 && (x1 <= 0.105 || x1 >= 0.999) {
        return true;
    }
    false
}

fn box_inter_area(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    (ix1 - ix0).max(0.0) * (iy1 - iy0).max(0.0)
}

fn box_iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let inter = box_inter_area(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union > 1e-12 {
        inter / union
    } else {
        0.0
    }
}

fn box_containment(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let inter = box_inter_area(a, b);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let min_area = area_a.min(area_b);
    if min_area > 1e-12 {
        inter / min_area
    } else {
        0.0
    }
}

#[derive(Debug, Clone)]
struct NormBox {
    bbox: [f64; 4],
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    text: String,
    conf: f64,
}

impl NormBox {
    fn from_bbox_text(bb: [f64; 4], text: String, conf: f64) -> Self {
        let nb = [
            clamp01(bb[0]),
            clamp01(bb[1]),
            clamp01(bb[2]),
            clamp01(bb[3]),
        ];
        Self {
            bbox: nb,
            cx: 0.5 * (nb[0] + nb[2]),
            cy: 0.5 * (nb[1] + nb[3]),
            w: (nb[2] - nb[0]).max(1e-4),
            h: (nb[3] - nb[1]).max(1e-4),
            text,
            conf: clamp01(conf),
        }
    }
}

fn normalize_det(d: &OcrDetectionInput) -> Option<NormBox> {
    let raw = d
        .norm_bbox
        .as_deref()
        .filter(|b| b.len() >= 4)
        .or_else(|| {
            d.bbox
                .as_deref()
                .filter(|b| b.len() >= 4 && b[..4].iter().all(|&v| v <= 1.01))
        })?;
    let text = sanitize_ocr_text(d.text.as_deref().unwrap_or(""));
    if text.is_empty() {
        return None;
    }
    Some(NormBox::from_bbox_text(
        [raw[0], raw[1], raw[2], raw[3]],
        text,
        d.conf.unwrap_or(0.9),
    ))
}

fn is_valid_prose_text(s: &str, min_alpha: usize, max_len: usize) -> bool {
    if s.is_empty() || s.chars().count() > max_len {
        return false;
    }
    if is_metronome_eq(s) || is_bare_measure_num(s) {
        return false;
    }
    if CLOSED_SET_DYNAMICS.contains(&s.to_lowercase().as_str()) {
        return false;
    }
    if is_subtitle_catalog_or_dedication_text(s) {
        return true;
    }
    s.chars().filter(|c| c.is_alphabetic()).count() >= min_alpha
}

fn is_bare_metronome_fragment(text: &str) -> bool {
    let clean = sanitize_ocr_text(text);
    if clean.is_empty() {
        return true;
    }
    if clean.chars().any(is_musical_note_glyph_char) {
        return false;
    }
    let trimmed = clean.trim_matches(|c: char| {
        c.is_whitespace() || matches!(c, '(' | ')' | '[' | ']' | '.' | ',' | ';' | ':' | '_' | '-')
    });
    if let Some(rest) = trimmed
        .strip_prefix('=')
        .or_else(|| trimmed.strip_prefix('≈'))
    {
        let r = rest.trim();
        return (1..=3).contains(&r.len()) && r.bytes().all(|b| b.is_ascii_digit());
    }
    (1..=3).contains(&trimmed.len()) && trimmed.bytes().all(|b| b.is_ascii_digit())
}

fn is_prose_metadata_cls(cls: &str) -> bool {
    matches!(
        cls,
        "title"
            | "subtitle"
            | "composer"
            | "lyricist_arranger"
            | "copyright_footer"
            | "page_number"
            | "header_footer"
    )
}

fn is_musical_prose_cls(cls: &str) -> bool {
    matches!(
        cls,
        "part_label"
            | "lyric_block"
            | "tempo_prose"
            | "verbal_directive_comment"
            | "section_header"
            | "chord_symbol"
    )
}

fn estimate_staff_height_norm(opts: &ExtractPageMetadataOptions, staff_centers: &[f64]) -> f64 {
    if let Some(sh) = opts.staff_height_norm {
        if sh.is_finite() && sh > 0.0 {
            return clamp01(sh);
        }
    }
    if let (Some(sp), Some(ph)) = (opts.sp_px, opts.page_height_px) {
        if sp.is_finite() && ph.is_finite() && sp > 0.0 && ph > 0.0 {
            return ((4.0 * sp) / ph).clamp(0.01, 0.08);
        }
    }
    if staff_centers.len() >= 2 {
        let mut min_gap = f64::INFINITY;
        for w in staff_centers.windows(2) {
            let g = w[1] - w[0];
            if g > 0.01 && g < min_gap {
                min_gap = g;
            }
        }
        if min_gap.is_finite() && min_gap <= 0.14 {
            return (0.45 * min_gap).clamp(0.018, 0.05);
        }
    }
    0.035
}

fn estimate_margin_bounds(
    regions: &[OcrRegionInput],
    opts: &ExtractPageMetadataOptions,
    dets: &[NormBox],
) -> (f64, f64) {
    let mut top_max = opts.top_margin_max_y.unwrap_or(0.14);
    let mut bot_min = opts.bottom_margin_min_y.unwrap_or(0.88);

    if opts.top_margin_max_y.is_none() || opts.bottom_margin_min_y.is_none() {
        let mut max_musical_y = f64::NEG_INFINITY;
        let mut min_chord_lyric_y = f64::INFINITY;
        for r in regions {
            if r.is_dummy_bbox.unwrap_or(false) || !is_musical_prose_cls(r.cls.trim()) {
                continue;
            }
            let Some(bb) = r
                .bbox
                .as_deref()
                .filter(|b| b.len() >= 4)
                .or_else(|| r.bbox_norm.as_deref().filter(|b| b.len() >= 4))
            else {
                continue;
            };
            if is_dummy_bbox(&bb[..4]) {
                continue;
            }
            let y0 = clamp01(bb[1]);
            let y1 = clamp01(bb[3]);
            if (r.cls == "chord_symbol" || r.cls == "lyric_block")
                && y0 > 0.05
                && y0 < min_chord_lyric_y
            {
                min_chord_lyric_y = y0;
            }
            if y1 > max_musical_y {
                max_musical_y = y1;
            }
        }
        for d in dets {
            if d.bbox[1] > 0.05
                && d.bbox[1] < 0.25
                && is_explicit_chord_symbol_for_part_filter(&d.text)
                && d.bbox[1] < min_chord_lyric_y
            {
                min_chord_lyric_y = d.bbox[1];
            }
        }

        if opts.bottom_margin_min_y.is_none()
            && max_musical_y.is_finite()
            && max_musical_y > 0.72
            && max_musical_y < 0.96
        {
            bot_min = (max_musical_y - 0.005).clamp(0.82, 0.92);
        }

        let mut staff_centers: Vec<f64> = opts
            .staff_centers_norm
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|&v| v.is_finite() && v > 0.04 && v <= 1.0)
            .collect();
        staff_centers.sort_by(|a, b| a.total_cmp(b));

        let raw_sys0_top = opts
            .system_bands
            .as_deref()
            .and_then(|sb| sb.first())
            .map(|b| b[0])
            .unwrap_or(f64::NAN);
        let has_valid_sys0_top = raw_sys0_top.is_finite() && raw_sys0_top > 0.04;
        let staff_h = estimate_staff_height_norm(opts, &staff_centers);
        let above_staff1_buf = 0.025_f64.max(0.9 * staff_h);

        if opts.top_margin_max_y.is_none() {
            if !staff_centers.is_empty() {
                let staff1_top = staff_centers[0] - 0.5 * staff_h;
                top_max = (staff1_top - above_staff1_buf).clamp(0.0, 0.32);
            } else if has_valid_sys0_top {
                let has_explicit_scale = opts.staff_height_norm.is_some_and(|v| v > 0.0)
                    || (opts.sp_px.is_some_and(|v| v > 0.0)
                        && opts.page_height_px.is_some_and(|v| v > 0.0));
                top_max = if has_explicit_scale {
                    (raw_sys0_top - above_staff1_buf).clamp(0.0, 0.32)
                } else {
                    raw_sys0_top.min(0.32)
                };
            } else {
                top_max = 0.14;
                if min_chord_lyric_y.is_finite() {
                    top_max = top_max.min(min_chord_lyric_y);
                }
            }
        }
        if opts.bottom_margin_min_y.is_none() {
            if let Some(last_bot) = opts
                .system_bands
                .as_deref()
                .and_then(|sb| sb.last())
                .map(|b| b[1])
            {
                if last_bot > 0.75 && last_bot < 0.95 {
                    bot_min = bot_min.min((last_bot - 0.005).max(0.82));
                }
            }
        }
    }

    if let Some(sy0) = opts.staff_y0 {
        if sy0 >= 0.04 {
            top_max = (sy0 - 0.004).clamp(0.05, 0.45);
        }
    }
    if let Some(sy1) = opts.staff_y1 {
        if (0.72..=0.96).contains(&sy1) {
            bot_min = bot_min.max((sy1 + 0.004).min(0.96));
        }
    }
    (clamp01(top_max), clamp01(bot_min))
}

fn group_margin_dets_into_lines(dets: &[NormBox]) -> Vec<NormBox> {
    if dets.is_empty() {
        return Vec::new();
    }
    let mut items: Vec<&NormBox> = dets.iter().collect();
    items.sort_by(|a, b| {
        a.cy.total_cmp(&b.cy)
            .then_with(|| a.bbox[0].total_cmp(&b.bbox[0]))
    });

    let mut groups: Vec<Vec<&NormBox>> = Vec::new();
    for item in items {
        let mut placed = false;
        for grp in groups.iter_mut().rev() {
            let gy0 = grp.iter().map(|g| g.bbox[1]).fold(f64::INFINITY, f64::min);
            let gy1 = grp
                .iter()
                .map(|g| g.bbox[3])
                .fold(f64::NEG_INFINITY, f64::max);
            let gcy = 0.5 * (gy0 + gy1);
            let gh = (gy1 - gy0).max(1e-4);
            let y_tol = 0.012_f64.max(0.55 * item.h.min(gh));
            if (item.cy - gcy).abs() > y_tol {
                continue;
            }
            let gx0 = grp.iter().map(|g| g.bbox[0]).fold(f64::INFINITY, f64::min);
            let gx1 = grp
                .iter()
                .map(|g| g.bbox[2])
                .fold(f64::NEG_INFINITY, f64::max);
            let ov_x = item.bbox[2].min(gx1) - item.bbox[0].max(gx0);
            let min_w = item.w.min((gx1 - gx0).max(1e-4));
            if ov_x > 0.35 * min_w {
                continue;
            }
            let gap_x = (item.bbox[0] - gx1).max(gx0 - item.bbox[2]).max(0.0);
            let max_gap_x = 0.032_f64.min(0.012_f64.max(1.15 * item.h.max(gh)));
            if gap_x <= max_gap_x {
                grp.push(item);
                placed = true;
                break;
            }
        }
        if !placed {
            groups.push(vec![item]);
        }
    }

    let mut lines = Vec::with_capacity(groups.len());
    for mut grp in groups {
        grp.sort_by(|a, b| a.bbox[0].total_cmp(&b.bbox[0]));
        let joined = sanitize_ocr_text(
            &grp.iter()
                .map(|g| g.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
        );
        if joined.is_empty() {
            continue;
        }
        let x0 = grp.iter().map(|g| g.bbox[0]).fold(f64::INFINITY, f64::min);
        let y0 = grp.iter().map(|g| g.bbox[1]).fold(f64::INFINITY, f64::min);
        let x1 = grp
            .iter()
            .map(|g| g.bbox[2])
            .fold(f64::NEG_INFINITY, f64::max);
        let y1 = grp
            .iter()
            .map(|g| g.bbox[3])
            .fold(f64::NEG_INFINITY, f64::max);
        let avg_conf = grp.iter().map(|g| g.conf).sum::<f64>() / grp.len() as f64;
        lines.push(NormBox::from_bbox_text([x0, y0, x1, y1], joined, avg_conf));
    }
    lines
}

struct MetaAccumulator {
    title: Option<String>,
    subtitle: Option<String>,
    composer: Option<String>,
    lyricist: Option<String>,
    arranger: Option<String>,
    lyricist_arranger: Option<String>,
    tempo: Option<String>,
    copyright: Option<String>,
    page_number: Option<String>,
    part_name: Option<String>,
    sources: BrowserMetadataSources,
    regions: Vec<PythonMetadataRegion>,
    used_margin_fallback: bool,
}

impl MetaAccumulator {
    fn new() -> Self {
        Self {
            title: None,
            subtitle: None,
            composer: None,
            lyricist: None,
            arranger: None,
            lyricist_arranger: None,
            tempo: None,
            copyright: None,
            page_number: None,
            part_name: None,
            sources: BrowserMetadataSources::default(),
            regions: Vec::new(),
            used_margin_fallback: false,
        }
    }

    fn assign_attribution(
        &mut self,
        text: &str,
        source_kind: MetadataSourceKind,
        default_role: AttrRole,
    ) -> AttrRole {
        let clean = sanitize_ocr_text(text);
        if clean.is_empty() {
            return default_role;
        }
        let cues = find_attr_cues(&clean);
        let mut segments: Vec<String> = Vec::new();
        if cues.len() >= 2 {
            for idx in 0..cues.len() {
                let start = if idx == 0 { 0 } else { cues[idx].0 };
                let end = if idx + 1 < cues.len() {
                    cues[idx + 1].0
                } else {
                    clean.len()
                };
                let seg = clean[start..end].trim_matches(|c: char| {
                    c.is_whitespace() || matches!(c, ';' | ',' | '·' | '/' | '|')
                });
                if !seg.is_empty() {
                    segments.push(seg.to_string());
                }
            }
        } else if cues.len() == 1 && cues[0].0 > 0 {
            let prefix = clean[..cues[0].0].trim_matches(|c: char| {
                c.is_whitespace() || matches!(c, ';' | ',' | '·' | '/' | '|')
            });
            let tail = clean[cues[0].0..].trim_matches(|c: char| {
                c.is_whitespace() || matches!(c, ';' | ',' | '·' | '/' | '|')
            });
            if !prefix.is_empty() && !tail.is_empty() && is_trad_anon_composer(prefix) {
                segments.push(prefix.to_string());
                segments.push(tail.to_string());
            }
        }

        if segments.len() >= 2 {
            let mut first_role = default_role;
            let mut first_set = false;
            for seg in segments {
                if is_in_score_performance_directive(&seg)
                    || is_part_or_score_type_label(&seg)
                    || is_grade_or_duration_text(&seg)
                {
                    continue;
                }
                let role = classify_single_attribution(&seg, default_role);
                if !first_set {
                    first_role = role;
                    first_set = true;
                }
                self.set_attr_role(seg, source_kind, role);
            }
            return first_role;
        }

        let role = classify_single_attribution(&clean, default_role);
        self.set_attr_role(clean, source_kind, role);
        role
    }

    fn set_attr_role(&mut self, seg: String, source_kind: MetadataSourceKind, role: AttrRole) {
        match role {
            AttrRole::ComposerAndLyricist => {
                if self.composer.is_none() {
                    self.composer = Some(seg.clone());
                    self.sources.composer = Some(source_kind);
                }
                if self.lyricist.is_none() {
                    self.lyricist = Some(seg);
                    self.sources.lyricist = Some(source_kind);
                }
            }
            AttrRole::Composer => {
                if self.composer.is_none() {
                    self.composer = Some(seg);
                    self.sources.composer = Some(source_kind);
                }
            }
            AttrRole::Arranger => {
                if self.lyricist_arranger.is_none() {
                    self.lyricist_arranger = Some(seg.clone());
                }
                if self.arranger.is_none() {
                    self.arranger = Some(seg);
                    self.sources.arranger = Some(source_kind);
                }
            }
            AttrRole::Lyricist => {
                if self.lyricist_arranger.is_none() {
                    self.lyricist_arranger = Some(seg.clone());
                }
                if self.lyricist.is_none() {
                    self.lyricist = Some(seg);
                    self.sources.lyricist = Some(source_kind);
                }
            }
        }
    }

    fn into_browser(self) -> BrowserPageMetadata {
        let sources = if self.sources.is_empty() {
            None
        } else {
            Some(self.sources)
        };
        BrowserPageMetadata {
            title: self.title,
            subtitle: self.subtitle,
            composer: self.composer,
            lyricist: self.lyricist,
            arranger: self.arranger,
            tempo: self.tempo,
            copyright: self.copyright,
            page_number: self.page_number,
            sources,
        }
    }

    fn into_python(self) -> PythonPageMetadata {
        PythonPageMetadata {
            title: self.title,
            subtitle: self.subtitle,
            composer: self.composer,
            lyricist: self.lyricist,
            arranger: self.arranger,
            lyricist_arranger: self.lyricist_arranger,
            copyright: self.copyright,
            page_number: self.page_number,
            tempo: self.tempo,
            part_name: self.part_name,
            regions: self.regions,
            used_margin_fallback: self.used_margin_fallback,
        }
    }
}

fn resolve_region_text(
    reg: &OcrRegionInput,
    dets: &[NormBox],
    used_det: &mut [bool],
) -> Option<(String, f64)> {
    let bb_opt = reg
        .bbox
        .as_deref()
        .filter(|b| b.len() >= 4)
        .or_else(|| reg.bbox_norm.as_deref().filter(|b| b.len() >= 4));
    let direct = sanitize_ocr_text(
        reg.text
            .as_deref()
            .or(reg.omr_draft.as_deref())
            .unwrap_or(""),
    );
    if !direct.is_empty() {
        if let Some(bb) = bb_opt {
            let bb4 = [
                clamp01(bb[0]),
                clamp01(bb[1]),
                clamp01(bb[2]),
                clamp01(bb[3]),
            ];
            for (i, d) in dets.iter().enumerate() {
                if !used_det[i]
                    && (box_iou(&bb4, &d.bbox) >= 0.25 || box_containment(&bb4, &d.bbox) >= 0.55)
                {
                    used_det[i] = true;
                }
            }
        }
        return Some((direct, clamp01(reg.conf.unwrap_or(0.9))));
    }
    let bb = bb_opt?;
    let bb4 = [
        clamp01(bb[0]),
        clamp01(bb[1]),
        clamp01(bb[2]),
        clamp01(bb[3]),
    ];
    let mut matched: Vec<usize> = dets
        .iter()
        .enumerate()
        .filter(|(i, d)| {
            !used_det[*i]
                && (box_iou(&bb4, &d.bbox) >= 0.25 || box_containment(&bb4, &d.bbox) >= 0.55)
        })
        .map(|(i, _)| i)
        .collect();
    if matched.is_empty() {
        return None;
    }
    matched.sort_by(|&a, &b| {
        let da = &dets[a];
        let db = &dets[b];
        if (da.cy - db.cy).abs() > 0.015 {
            da.cy.total_cmp(&db.cy)
        } else {
            da.bbox[0].total_cmp(&db.bbox[0])
        }
    });
    for &i in &matched {
        used_det[i] = true;
    }
    let joined = sanitize_ocr_text(
        &matched
            .iter()
            .map(|&i| dets[i].text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
    );
    if joined.is_empty() {
        return None;
    }
    let mean_conf = matched.iter().map(|&i| dets[i].conf).sum::<f64>() / matched.len() as f64;
    Some((joined, clamp01(mean_conf)))
}

fn extract_bekern_span_texts(tokens: &[String]) -> (Option<String>, Option<String>) {
    let mut title: Option<String> = None;
    let mut composer: Option<String> = None;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i].as_str();
        if tok != "<title>" && tok != "<composer>" {
            i += 1;
            continue;
        }
        let mut words: Vec<&str> = Vec::new();
        let mut j = i + 1;
        while j < tokens.len() && tokens[j] != TEXT_SPAN_CLOSE_TOKEN {
            let w = tokens[j].as_str();
            let is_anchor = w
                .strip_prefix('@')
                .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
            let is_verse = w
                .strip_prefix("v=")
                .or_else(|| w.strip_prefix('v'))
                .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()));
            if !is_anchor && !is_verse {
                words.push(w.strip_prefix("txt_").unwrap_or(w));
            }
            j += 1;
        }
        let text = sanitize_ocr_text(&words.join(" "));
        if !text.is_empty()
            && is_valid_prose_text(&text, 2, 120)
            && !is_copyright_excluding_trailing_cc_tag(&text)
            && parse_page_number(&text).is_none()
            && !is_part_or_score_type_label(&text)
            && !is_grade_or_duration_text(&text)
        {
            if tok == "<title>" && title.is_none() {
                title = Some(text);
            } else if tok == "<composer>"
                && composer.is_none()
                && !is_musical_tempo_marking(&text)
                && !is_in_score_performance_directive(&text)
                && !is_subtitle_catalog_or_dedication_text(&text)
            {
                composer = Some(text);
            }
        }
        i = j;
    }
    (title, composer)
}

fn extract_page_metadata_core(
    prose_regions: &[OcrRegionInput],
    ocr_detections: &[OcrDetectionInput],
    bekern_tokens: &[String],
    opts: &ExtractPageMetadataOptions,
    copyright_joiner: &str,
) -> MetaAccumulator {
    let conf_thresh = opts.conf_thresh.unwrap_or(0.35);
    let dets: Vec<NormBox> = ocr_detections
        .iter()
        .filter_map(normalize_det)
        .filter(|d| d.conf >= conf_thresh)
        .collect();
    let (top_margin_max_y, bottom_margin_min_y) =
        estimate_margin_bounds(prose_regions, opts, &dets);

    let mut acc = MetaAccumulator::new();
    let mut used_det = vec![false; dets.len()];

    let mut musical_bboxes: Vec<[f64; 4]> = Vec::new();
    let mut tempo_prose_bboxes: Vec<[f64; 4]> = Vec::new();
    let mut lyric_corridor_bboxes: Vec<[f64; 4]> = Vec::new();
    for r in prose_regions {
        if r.is_dummy_bbox.unwrap_or(false) {
            continue;
        }
        let cls = r.cls.trim();
        let Some(bb) = r
            .bbox
            .as_deref()
            .filter(|b| b.len() >= 4)
            .or_else(|| r.bbox_norm.as_deref().filter(|b| b.len() >= 4))
        else {
            continue;
        };
        if is_dummy_bbox(&bb[..4]) {
            continue;
        }
        let clamped = [
            clamp01(bb[0]),
            clamp01(bb[1]),
            clamp01(bb[2]),
            clamp01(bb[3]),
        ];
        if is_musical_prose_cls(cls) {
            if cls == "tempo_prose" {
                tempo_prose_bboxes.push(clamped);
            } else {
                musical_bboxes.push(clamped);
                if cls == "lyric_block" {
                    let is_anchored = r.has_musical_anchor.unwrap_or(false)
                        || r.span_idx.is_some()
                        || r.span_index.is_some();
                    if opts.prose_layout_trained != Some(false) || is_anchored {
                        lyric_corridor_bboxes.push(clamped);
                    }
                }
            }
        }
    }
    for (i, d) in dets.iter().enumerate() {
        for mbb in &musical_bboxes {
            if box_iou(&d.bbox, mbb) >= 0.35 || box_containment(&d.bbox, mbb) >= 0.65 {
                used_det[i] = true;
                break;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Phase 1: ProseLayoutHead regions
    // -----------------------------------------------------------------------
    let mut sorted_prose: Vec<(usize, &OcrRegionInput, f64, [f64; 4])> = prose_regions
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| {
            if r.is_dummy_bbox.unwrap_or(false) {
                return None;
            }
            let cls = r.cls.trim();
            if !is_prose_metadata_cls(cls) {
                return None;
            }
            let is_anchored = r.has_musical_anchor.unwrap_or(false)
                || r.span_idx.is_some()
                || r.span_index.is_some();
            if opts.prose_layout_trained == Some(false) && !is_anchored {
                return None;
            }
            let bb = r
                .bbox
                .as_deref()
                .filter(|b| b.len() >= 4)
                .or_else(|| r.bbox_norm.as_deref().filter(|b| b.len() >= 4))?;
            if is_dummy_bbox(&bb[..4]) {
                return None;
            }
            let bb4 = [
                clamp01(bb[0]),
                clamp01(bb[1]),
                clamp01(bb[2]),
                clamp01(bb[3]),
            ];
            Some((idx, r, clamp01(r.conf.unwrap_or(0.9)), bb4))
        })
        .collect();
    sorted_prose.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let mut processed_meta_boxes: Vec<[f64; 4]> = Vec::new();
    let mut title_bottom_y = 0.0_f64;
    let mut has_prose_title_top = false;
    let mut has_prose_composer_top = false;
    let mut has_prose_copyright_bot = false;
    let mut copyright_parts: Vec<String> = Vec::new();

    for (_, r, _, bb4) in &sorted_prose {
        let cls = r.cls.trim();
        if cls == "copyright_footer" && bb4[1] < 0.72 {
            continue;
        }
        let Some((text, conf)) = resolve_region_text(r, &dets, &mut used_det) else {
            continue;
        };
        if conf < conf_thresh || contains_cid_token(&text) || is_archival_colorbar_text(&text) {
            continue;
        }
        processed_meta_boxes.push(*bb4);
        let cy = 0.5 * (bb4[1] + bb4[3]);
        let cx = 0.5 * (bb4[0] + bb4[2]);
        let mut role_assigned = cls.to_string();

        if cls == "title" && acc.title.is_none() {
            if is_valid_prose_text(&text, 2, 120)
                && !is_copyright_excluding_trailing_cc_tag(&text)
                && parse_page_number(&text).is_none()
                && !is_part_or_score_type_label(&text)
                && !is_grade_or_duration_text(&text)
                && !is_by_composer(&text)
                && !is_musical_tempo_marking(&text)
            {
                acc.title = Some(text.clone());
                acc.sources.title = Some(MetadataSourceKind::ProseHead);
                title_bottom_y = title_bottom_y.max(bb4[3]);
                if cy <= (top_margin_max_y + 0.04).max(0.28) {
                    has_prose_title_top = true;
                }
            }
        } else if cls == "subtitle" && acc.subtitle.is_none() {
            if is_valid_prose_text(&text, 2, 120)
                && !is_copyright_excluding_trailing_cc_tag(&text)
                && parse_page_number(&text).is_none()
                && !is_in_score_performance_directive(&text)
                && !is_part_or_score_type_label(&text)
                && !is_grade_or_duration_text(&text)
                && !is_by_composer(&text)
                && !is_musical_tempo_marking(&text)
            {
                acc.subtitle = Some(text.clone());
                acc.sources.subtitle = Some(MetadataSourceKind::ProseHead);
            } else if is_musical_tempo_marking(&text)
                && !is_bare_metronome_fragment(&text)
                && acc.tempo.is_none()
                && cy <= (top_margin_max_y + 0.14).max(0.45)
            {
                acc.tempo = Some(text.clone());
                acc.sources.tempo = Some(MetadataSourceKind::ProseHead);
                role_assigned = "tempo".to_string();
            }
        } else if cls == "composer" {
            let is_top_right_credit =
                cy <= (top_margin_max_y + 0.04).max(0.28) && (bb4[0] >= 0.45 || cx >= 0.55);
            if is_valid_prose_text(&text, 2, 96)
                && !is_non_credit_copyright(&text, is_top_right_credit)
                && parse_page_number(&text).is_none()
                && !is_in_score_performance_directive(&text)
                && !is_part_or_score_type_label(&text)
                && !is_grade_or_duration_text(&text)
            {
                if is_subtitle_catalog_or_dedication_text(&text)
                    && !has_explicit_attribution_cue(&text)
                {
                    if acc.subtitle.is_none() {
                        acc.subtitle = Some(text.clone());
                        acc.sources.subtitle = Some(MetadataSourceKind::ProseHead);
                        role_assigned = "subtitle".to_string();
                    }
                } else {
                    let has_cue = has_explicit_attribution_cue(&text)
                        || is_by_composer(&text)
                        || is_trad_anon_composer(&text);
                    if has_cue || !is_musical_tempo_marking(&text) {
                        let r_kind = acc.assign_attribution(
                            &text,
                            MetadataSourceKind::ProseHead,
                            AttrRole::Composer,
                        );
                        role_assigned = r_kind.as_str().to_string();
                        if cy <= (top_margin_max_y + 0.04).max(0.28) {
                            has_prose_composer_top = true;
                        }
                    } else if !is_bare_metronome_fragment(&text)
                        && acc.tempo.is_none()
                        && cy <= (top_margin_max_y + 0.14).max(0.45)
                    {
                        acc.tempo = Some(text.clone());
                        acc.sources.tempo = Some(MetadataSourceKind::ProseHead);
                        role_assigned = "tempo".to_string();
                    }
                }
            }
        } else if cls == "lyricist_arranger" {
            let is_top_right_credit =
                cy <= (top_margin_max_y + 0.04).max(0.28) && (bb4[0] >= 0.45 || cx >= 0.55);
            if is_valid_prose_text(&text, 2, 96)
                && !is_non_credit_copyright(&text, is_top_right_credit)
                && parse_page_number(&text).is_none()
                && !is_in_score_performance_directive(&text)
                && !is_part_or_score_type_label(&text)
                && !is_grade_or_duration_text(&text)
            {
                if is_subtitle_catalog_or_dedication_text(&text)
                    && !has_explicit_attribution_cue(&text)
                {
                    if acc.subtitle.is_none() {
                        acc.subtitle = Some(text.clone());
                        acc.sources.subtitle = Some(MetadataSourceKind::ProseHead);
                        role_assigned = "subtitle".to_string();
                    }
                } else {
                    let has_cue = has_explicit_attribution_cue(&text)
                        || is_by_composer(&text)
                        || is_trad_anon_composer(&text);
                    if has_cue || !is_musical_tempo_marking(&text) {
                        let r_kind = acc.assign_attribution(
                            &text,
                            MetadataSourceKind::ProseHead,
                            AttrRole::Lyricist,
                        );
                        role_assigned = r_kind.as_str().to_string();
                        if cy <= (top_margin_max_y + 0.04).max(0.28) && acc.composer.is_some() {
                            has_prose_composer_top = true;
                        }
                    }
                }
            }
        } else if cls == "copyright_footer" {
            if text.chars().count() <= 220
                && text.chars().filter(|c| c.is_alphabetic()).count() >= 2
                && parse_page_number(&text).is_none()
            {
                if !copyright_parts.contains(&text) {
                    copyright_parts.push(text.clone());
                }
                if cy >= (bottom_margin_min_y - 0.04).min(0.72) || is_copyright_text(&text) {
                    has_prose_copyright_bot = true;
                }
                role_assigned = "copyright".to_string();
            }
        } else if cls == "page_number" && acc.page_number.is_none() {
            if let Some(pn) = parse_page_number(&text) {
                acc.page_number = Some(pn);
                acc.sources.page_number = Some(MetadataSourceKind::ProseHead);
            }
        } else if cls == "header_footer" {
            if cy >= bottom_margin_min_y {
                if let Some(pn) = parse_page_number(&text) {
                    if acc.page_number.is_none() {
                        acc.page_number = Some(pn);
                        acc.sources.page_number = Some(MetadataSourceKind::ProseHead);
                    }
                    role_assigned = "page_number".to_string();
                } else {
                    if !copyright_parts.contains(&text) {
                        copyright_parts.push(text.clone());
                    }
                    has_prose_copyright_bot = true;
                    role_assigned = "copyright".to_string();
                }
            } else if cy <= top_margin_max_y {
                if let Some(pn) = parse_page_number(&text) {
                    if acc.page_number.is_none() {
                        acc.page_number = Some(pn);
                        acc.sources.page_number = Some(MetadataSourceKind::ProseHead);
                    }
                    role_assigned = "page_number".to_string();
                } else if (cx - 0.5).abs() <= 0.16 {
                    if acc.title.is_none() {
                        acc.title = Some(text.clone());
                        acc.sources.title = Some(MetadataSourceKind::ProseHead);
                        has_prose_title_top = true;
                        role_assigned = "title".to_string();
                    } else if acc.subtitle.is_none() {
                        acc.subtitle = Some(text.clone());
                        acc.sources.subtitle = Some(MetadataSourceKind::ProseHead);
                        role_assigned = "subtitle".to_string();
                    }
                } else if cx >= 0.58 {
                    let r_kind = acc.assign_attribution(
                        &text,
                        MetadataSourceKind::ProseHead,
                        AttrRole::Composer,
                    );
                    role_assigned = r_kind.as_str().to_string();
                    if acc.composer.is_some() {
                        has_prose_composer_top = true;
                    }
                }
            }
        }

        acc.regions.push(PythonMetadataRegion {
            cls: cls.to_string(),
            role: role_assigned,
            text,
            conf,
            bbox: *bb4,
            source: "prose_layout_head".to_string(),
        });
    }

    if !copyright_parts.is_empty() && acc.copyright.is_none() {
        acc.copyright = Some(copyright_parts.join(copyright_joiner));
        acc.sources.copyright = Some(MetadataSourceKind::ProseHead);
    }

    // Phase 1 tempo_prose pass
    let mut tempo_prose_regions: Vec<(usize, &OcrRegionInput, f64, f64, [f64; 4])> = prose_regions
        .iter()
        .enumerate()
        .filter_map(|(idx, r)| {
            if r.is_dummy_bbox.unwrap_or(false) || r.cls.trim() != "tempo_prose" {
                return None;
            }
            let bb = r
                .bbox
                .as_deref()
                .filter(|b| b.len() >= 4)
                .or_else(|| r.bbox_norm.as_deref().filter(|b| b.len() >= 4));
            let (y0, bb4) = match bb {
                Some(b) if !is_dummy_bbox(&b[..4]) => (
                    clamp01(b[1]),
                    [clamp01(b[0]), clamp01(b[1]), clamp01(b[2]), clamp01(b[3])],
                ),
                _ => (0.0, [0.0, 0.0, 0.0, 0.0]),
            };
            Some((idx, r, y0, clamp01(r.conf.unwrap_or(0.9)), bb4))
        })
        .collect();
    tempo_prose_regions.sort_by(|a, b| {
        a.2.total_cmp(&b.2)
            .then_with(|| b.3.total_cmp(&a.3))
            .then_with(|| a.0.cmp(&b.0))
    });

    let tempo_top_ceiling = (top_margin_max_y + 0.12).max(0.35);
    for (_, r, y0, _, bb4) in tempo_prose_regions {
        if y0 > tempo_top_ceiling {
            continue;
        }
        let Some((text, conf)) = resolve_region_text(r, &dets, &mut used_det) else {
            continue;
        };
        if conf < conf_thresh
            || is_copyright_excluding_trailing_cc_tag(&text)
            || parse_page_number(&text).is_some()
            || is_in_score_performance_directive(&text)
            || is_part_or_score_type_label(&text)
            || is_grade_or_duration_text(&text)
            || is_explicit_chord_symbol_for_part_filter(&text)
            || is_bare_metronome_fragment(&text)
            || has_explicit_attribution_cue(&text)
            || is_by_composer(&text)
            || is_trad_anon_composer(&text)
        {
            continue;
        }
        if is_subtitle_catalog_or_dedication_text(&text) {
            if acc.subtitle.is_none() {
                acc.subtitle = Some(text);
                acc.sources.subtitle = Some(MetadataSourceKind::ProseHead);
            }
            continue;
        }
        if acc.tempo.is_none()
            && (is_musical_tempo_marking(&text)
                || (is_valid_prose_text(&text, 2, 80) && !is_non_metadata_margin_noise(&text)))
        {
            acc.tempo = Some(text.clone());
            acc.sources.tempo = Some(MetadataSourceKind::ProseHead);
            acc.regions.push(PythonMetadataRegion {
                cls: "tempo_prose".to_string(),
                role: "tempo".to_string(),
                text,
                conf,
                bbox: bb4,
                source: "prose_layout_head".to_string(),
            });
            break;
        }
    }
    for (i, d) in dets.iter().enumerate() {
        if used_det[i] {
            continue;
        }
        for tbb in &tempo_prose_bboxes {
            if box_iou(&d.bbox, tbb) >= 0.35 || box_containment(&d.bbox, tbb) >= 0.65 {
                used_det[i] = true;
                break;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Phase 2: Top/Bottom Margin OCR Fallback
    // -----------------------------------------------------------------------
    let need_top_fallback = !(has_prose_title_top && has_prose_composer_top && acc.tempo.is_some());
    let need_bot_fallback = !has_prose_copyright_bot || acc.page_number.is_none();
    let mut top_raw: Vec<NormBox> = Vec::new();
    let mut bot_raw: Vec<NormBox> = Vec::new();
    for (i, d) in dets.iter().enumerate() {
        if used_det[i] || is_archival_colorbar_text(&d.text) {
            continue;
        }
        if processed_meta_boxes
            .iter()
            .any(|pb| box_iou(&d.bbox, pb) >= 0.35 || box_containment(&d.bbox, pb) >= 0.60)
        {
            continue;
        }
        let in_lyric_corridor = lyric_corridor_bboxes.iter().any(|lb| {
            box_iou(&d.bbox, lb) >= 0.15
                || box_containment(&d.bbox, lb) >= 0.40
                || ((lb[1] - 0.010) <= d.cy
                    && d.cy <= (lb[3] + 0.025)
                    && d.bbox[2] > lb[0]
                    && d.bbox[0] < lb[2])
        });
        if in_lyric_corridor {
            continue;
        }
        if need_top_fallback
            && (d.cy <= top_margin_max_y
                || (d.bbox[1] < top_margin_max_y && d.bbox[3] <= top_margin_max_y + 0.02))
        {
            top_raw.push(d.clone());
        } else if need_bot_fallback
            && (d.cy >= bottom_margin_min_y || d.bbox[1] >= bottom_margin_min_y - 0.02)
        {
            bot_raw.push(d.clone());
        }
    }

    let top_lines = group_margin_dets_into_lines(&top_raw);
    let bot_lines = group_margin_dets_into_lines(&bot_raw);
    if !top_lines.is_empty() || !bot_lines.is_empty() {
        acc.used_margin_fallback = true;
    }

    // 2a. Corner page numbers first
    let mut top_used = vec![false; top_lines.len()];
    let mut bot_used = vec![false; bot_lines.len()];
    if acc.page_number.is_none() {
        let mut found = false;
        for (i, d) in bot_lines.iter().enumerate() {
            let in_bot_center = d.cx >= 0.40 && d.cx <= 0.60 && d.text.len() <= 10;
            let in_corner = d.cx <= 0.16 || d.cx >= 0.84;
            if (in_corner || in_bot_center) && d.h <= 0.055 {
                if let Some(pn) = parse_page_number(&d.text) {
                    acc.page_number = Some(pn.clone());
                    acc.sources.page_number = Some(MetadataSourceKind::MarginOcr);
                    acc.regions.push(PythonMetadataRegion {
                        cls: "page_number".to_string(),
                        role: "page_number".to_string(),
                        text: pn,
                        conf: d.conf,
                        bbox: d.bbox,
                        source: "margin_fallback".to_string(),
                    });
                    bot_used[i] = true;
                    found = true;
                    break;
                }
            }
        }
        if !found {
            for (i, d) in top_lines.iter().enumerate() {
                let in_corner = d.cx <= 0.16 || d.cx >= 0.84;
                if in_corner && d.h <= 0.055 {
                    if let Some(pn) = parse_page_number(&d.text) {
                        acc.page_number = Some(pn.clone());
                        acc.sources.page_number = Some(MetadataSourceKind::MarginOcr);
                        acc.regions.push(PythonMetadataRegion {
                            cls: "page_number".to_string(),
                            role: "page_number".to_string(),
                            text: pn,
                            conf: d.conf,
                            bbox: d.bbox,
                            source: "margin_fallback".to_string(),
                        });
                        top_used[i] = true;
                        break;
                    }
                }
            }
        }
    }

    // 2b. Top-margin classification
    let mut copyright_from_top_fallback = false;
    let mut max_top_candidate_h = 0.0_f64;
    for (i, d) in top_lines.iter().enumerate() {
        if top_used[i] {
            continue;
        }
        if parse_page_number(&d.text).is_some()
            || is_copyright_excluding_trailing_cc_tag(&d.text)
            || is_part_or_score_type_label(&d.text)
            || is_grade_or_duration_text(&d.text)
            || is_explicit_chord_symbol_for_part_filter(&d.text)
            || is_in_score_performance_directive(&d.text)
            || is_musical_tempo_marking(&d.text)
            || is_non_metadata_margin_noise(&d.text)
        {
            continue;
        }
        if d.h > max_top_candidate_h {
            max_top_candidate_h = d.h;
        }
    }

    let mut top_right_attr: Vec<usize> = Vec::new();
    let mut top_left_attr: Vec<usize> = Vec::new();
    let mut top_center_lines: Vec<usize> = Vec::new();
    let mut top_tempo_cands: Vec<usize> = Vec::new();
    let mut subtitle_catalog_cands: Vec<usize> = Vec::new();

    for (i, d) in top_lines.iter().enumerate() {
        if top_used[i] {
            continue;
        }
        if let Some(pn) = parse_page_number(&d.text) {
            if acc.page_number.is_none() {
                acc.page_number = Some(pn);
                acc.sources.page_number = Some(MetadataSourceKind::MarginOcr);
            }
            top_used[i] = true;
            continue;
        }
        let spans_center = d.bbox[0] < 0.45 && d.bbox[2] > 0.55;
        // Geometry-first top banner copyright guard: top-right credits (x0 >= 0.45 or cx >= 0.55)
        // are NEVER hijacked as copyright_footer even if carrying "(CC0-1.0)".
        let is_top_right_credit = !spans_center && (d.bbox[0] >= 0.45 || d.cx >= 0.55);
        let is_top_banner_geom = !(d.bbox[0] >= 0.45 || d.cx >= 0.55)
            && (d.cx - 0.5).abs() <= 0.16
            && d.w >= 0.45
            && d.cy <= 0.08;
        if is_top_banner_geom && is_copyright_text(&d.text) {
            if acc.copyright.is_none() {
                acc.copyright = Some(d.text.clone());
                acc.sources.copyright = Some(MetadataSourceKind::MarginOcr);
                copyright_from_top_fallback = true;
            }
            acc.regions.push(PythonMetadataRegion {
                cls: "copyright_footer".to_string(),
                role: "copyright".to_string(),
                text: d.text.clone(),
                conf: d.conf,
                bbox: d.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[i] = true;
            continue;
        }
        let is_credit_eligible =
            is_top_right_credit || has_explicit_attribution_cue(&d.text) || is_by_composer(&d.text);
        if is_non_credit_copyright(&d.text, is_credit_eligible) {
            continue;
        }
        if is_grade_or_duration_text(&d.text) {
            continue;
        }
        if is_part_or_score_type_label(&d.text) {
            if !is_score_type_label(&d.text)
                && acc.part_name.is_none()
                && validate_ocr_text_for_tag("<part_name>", &d.text)
            {
                acc.part_name = Some(d.text.clone());
                acc.regions.push(PythonMetadataRegion {
                    cls: "part_label".to_string(),
                    role: "part_name".to_string(),
                    text: d.text.clone(),
                    conf: d.conf,
                    bbox: d.bbox,
                    source: "margin_fallback".to_string(),
                });
            }
            continue;
        }
        if is_explicit_chord_symbol_for_part_filter(&d.text) {
            continue;
        }

        let is_centered_zone = spans_center || (d.cx > 0.40 && d.cx < 0.60);
        let is_directive = is_in_score_performance_directive(&d.text);

        if is_subtitle_catalog_or_dedication_text(&d.text) && !has_explicit_attribution_cue(&d.text)
        {
            if is_centered_zone || (d.cx >= 0.22 && d.cx <= 0.78) {
                top_center_lines.push(i);
            } else {
                subtitle_catalog_cands.push(i);
            }
            continue;
        }

        if has_explicit_attribution_cue(&d.text) && !is_directive {
            if !spans_center && (d.cx >= 0.60 || (d.bbox[2] >= 0.72 && d.cx > 0.52) || d.cx >= 0.55)
            {
                top_right_attr.push(i);
            } else if !spans_center && (d.cx <= 0.40 || (d.bbox[0] <= 0.28 && d.cx < 0.48)) {
                top_left_attr.push(i);
            } else {
                top_center_lines.push(i);
            }
            continue;
        }

        let is_boxed_or_metro = (d.text.starts_with('(') && d.text.ends_with(')'))
            || (d.text.starts_with('[') && d.text.ends_with(']'))
            || has_tempo_metronome_pattern(&d.text);
        if is_musical_tempo_marking(&d.text)
            && !is_bare_metronome_fragment(&d.text)
            && !is_directive
            && (!is_centered_zone || is_boxed_or_metro)
        {
            top_tempo_cands.push(i);
            continue;
        }

        if !is_valid_prose_text(&d.text, 2, 120) || is_non_metadata_margin_noise(&d.text) {
            continue;
        }
        if is_directive {
            if is_centered_zone && acc.title.is_none() {
                top_center_lines.push(i);
            }
            continue;
        }

        if !spans_center
            && (d.cx >= 0.60
                || (d.bbox[2] >= 0.72 && d.cx > 0.52)
                || d.cx >= 0.55
                || (is_top_right_credit && is_copyright_text(&d.text)))
        {
            if !is_musical_tempo_marking(&d.text) && !is_opus_or_catalog_label(&d.text) {
                top_right_attr.push(i);
            }
        } else if !spans_center && (d.cx <= 0.40 || (d.bbox[0] <= 0.28 && d.cx < 0.48)) {
            let would_hijack_tallest_title = acc.title.is_none()
                && max_top_candidate_h > 0.0
                && d.h >= 0.85 * max_top_candidate_h
                && d.cx >= 0.25
                && d.cx <= 0.75;
            if (is_by_composer(&d.text) && !would_hijack_tallest_title)
                || is_trad_anon_composer(&d.text)
            {
                acc.assign_attribution(&d.text, MetadataSourceKind::MarginOcr, AttrRole::Composer);
                acc.regions.push(PythonMetadataRegion {
                    cls: "composer".to_string(),
                    role: "composer".to_string(),
                    text: d.text.clone(),
                    conf: d.conf,
                    bbox: d.bbox,
                    source: "margin_fallback".to_string(),
                });
                top_used[i] = true;
            } else if is_by_composer(&d.text) && would_hijack_tallest_title {
                top_center_lines.push(i);
            } else if !is_musical_tempo_marking(&d.text) && !is_opus_or_catalog_label(&d.text) {
                top_left_attr.push(i);
            }
        } else if (d.cx >= 0.22 && d.cx <= 0.78) || spans_center {
            top_center_lines.push(i);
        }
    }

    // Top-center -> height-first title scoring + subtitle/below-title attribution
    // (processed before top-right & top-left, matching ocr_page_metadata.py).
    let sys0_top = opts
        .system_bands
        .as_deref()
        .and_then(|sb| sb.first())
        .map(|b| b[0]);
    let has_staff_centers = opts
        .staff_centers_norm
        .as_deref()
        .is_some_and(|sc| !sc.is_empty());
    let mut valid_top_center: Vec<usize> = top_center_lines
        .into_iter()
        .filter(|&idx| {
            let d = &top_lines[idx];
            if has_staff_centers {
                d.cy <= top_margin_max_y || d.bbox[1] < top_margin_max_y
            } else if let Some(s0) = sys0_top.filter(|&v| v.is_finite() && v > 0.04) {
                d.bbox[1] < s0
            } else {
                true
            }
        })
        .collect();

    let is_title_eligible = |t: &str| {
        !is_by_composer(t)
            && !is_trad_anon_composer(t)
            && !has_explicit_attribution_cue(t)
            && !is_in_score_performance_directive(t)
    };
    let max_centered_h = valid_top_center
        .iter()
        .filter(|&&idx| is_title_eligible(&top_lines[idx].text))
        .map(|&idx| top_lines[idx].h)
        .fold(0.0_f64, f64::max);
    let max_centered_h = if max_centered_h > 0.0 {
        max_centered_h
    } else {
        valid_top_center
            .iter()
            .map(|&idx| top_lines[idx].h)
            .fold(0.0_f64, f64::max)
    };

    valid_top_center.sort_by(|&a, &b| {
        let da = &top_lines[a];
        let db = &top_lines[b];
        let elig_a = u8::from(is_title_eligible(&da.text));
        let elig_b = u8::from(is_title_eligible(&db.text));
        if elig_a != elig_b {
            return elig_b.cmp(&elig_a);
        }
        let tier_a = u8::from(da.h >= 0.85 * max_centered_h);
        let tier_b = u8::from(db.h >= 0.85 * max_centered_h);
        if tier_a != tier_b {
            return tier_b.cmp(&tier_a);
        }
        if (da.bbox[1] - db.bbox[1]).abs() > 0.008 {
            return da.bbox[1].total_cmp(&db.bbox[1]);
        }
        let span_a = if da.bbox[0] < 0.45 && da.bbox[2] > 0.55 {
            0.15
        } else {
            0.0
        };
        let span_b = if db.bbox[0] < 0.45 && db.bbox[2] > 0.55 {
            0.15
        } else {
            0.0
        };
        let score_a = da.h * 8.0 + da.w.min(0.45) * 0.6 + span_a - (da.cx - 0.5).abs() * 1.2;
        let score_b = db.h * 8.0 + db.w.min(0.45) * 0.6 + span_b - (db.cx - 0.5).abs() * 1.2;
        score_b
            .total_cmp(&score_a)
            .then_with(|| da.cy.total_cmp(&db.cy))
    });

    for &idx in &valid_top_center {
        let d = &top_lines[idx];
        if acc.title.is_none()
            && is_title_eligible(&d.text)
            && !is_subtitle_catalog_or_dedication_text(&d.text)
        {
            acc.title = Some(d.text.clone());
            acc.sources.title = Some(MetadataSourceKind::MarginOcr);
            title_bottom_y = d.bbox[3];
            acc.regions.push(PythonMetadataRegion {
                cls: "title".to_string(),
                role: "title".to_string(),
                text: d.text.clone(),
                conf: d.conf,
                bbox: d.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[idx] = true;
            break;
        }
    }

    let mut sub_cands: Vec<usize> = valid_top_center
        .iter()
        .copied()
        .filter(|&idx| !top_used[idx] && top_lines[idx].cy >= title_bottom_y - 0.01)
        .collect();
    sub_cands.sort_by(|&a, &b| top_lines[a].cy.total_cmp(&top_lines[b].cy));
    for sub_idx in sub_cands {
        let cand = &top_lines[sub_idx];
        if acc.title.as_deref() == Some(cand.text.as_str()) {
            continue;
        }
        if is_in_score_performance_directive(&cand.text)
            || is_part_or_score_type_label(&cand.text)
            || is_grade_or_duration_text(&cand.text)
            || parse_page_number(&cand.text).is_some()
        {
            continue;
        }
        if has_explicit_attribution_cue(&cand.text) {
            let def_r = if find_attr_cues(&cand.text)
                .iter()
                .any(|(_, r)| *r == AttrRole::Arranger)
            {
                AttrRole::Arranger
            } else if find_attr_cues(&cand.text)
                .iter()
                .any(|(_, r)| *r == AttrRole::Lyricist)
            {
                AttrRole::Lyricist
            } else {
                AttrRole::Composer
            };
            let assigned = acc.assign_attribution(&cand.text, MetadataSourceKind::MarginOcr, def_r);
            let cls_label = if assigned == AttrRole::Composer {
                "composer"
            } else {
                "lyricist_arranger"
            };
            acc.regions.push(PythonMetadataRegion {
                cls: cls_label.to_string(),
                role: assigned.as_str().to_string(),
                text: cand.text.clone(),
                conf: cand.conf,
                bbox: cand.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[sub_idx] = true;
            continue;
        }
        if (is_by_composer(&cand.text) || is_trad_anon_composer(&cand.text))
            && acc.composer.is_none()
        {
            acc.composer = Some(cand.text.clone());
            acc.sources.composer = Some(MetadataSourceKind::MarginOcr);
            acc.regions.push(PythonMetadataRegion {
                cls: "composer".to_string(),
                role: "composer".to_string(),
                text: cand.text.clone(),
                conf: cand.conf,
                bbox: cand.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[sub_idx] = true;
            continue;
        }
        if acc.subtitle.is_none() {
            acc.subtitle = Some(cand.text.clone());
            acc.sources.subtitle = Some(MetadataSourceKind::MarginOcr);
            acc.regions.push(PythonMetadataRegion {
                cls: "subtitle".to_string(),
                role: "subtitle".to_string(),
                text: cand.text.clone(),
                conf: cand.conf,
                bbox: cand.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[sub_idx] = true;
        }
    }

    if acc.subtitle.is_none() && !subtitle_catalog_cands.is_empty() {
        subtitle_catalog_cands.sort_by(|&a, &b| top_lines[a].cy.total_cmp(&top_lines[b].cy));
        let sub_idx = subtitle_catalog_cands[0];
        let d = &top_lines[sub_idx];
        acc.subtitle = Some(d.text.clone());
        acc.sources.subtitle = Some(MetadataSourceKind::MarginOcr);
        acc.regions.push(PythonMetadataRegion {
            cls: "subtitle".to_string(),
            role: "subtitle".to_string(),
            text: d.text.clone(),
            conf: d.conf,
            bbox: d.bbox,
            source: "margin_fallback".to_string(),
        });
        top_used[sub_idx] = true;
    }

    // Top-right -> composer, then arranger/lyricist (always before top-left)
    top_right_attr.sort_by(|&a, &b| top_lines[a].cy.total_cmp(&top_lines[b].cy));
    for &idx in &top_right_attr {
        let d = &top_lines[idx];
        let has_cue = has_explicit_attribution_cue(&d.text);
        let is_attr_cue = has_cue || is_by_composer(&d.text) || is_trad_anon_composer(&d.text);
        if has_prose_composer_top && !is_attr_cue {
            continue;
        }
        if has_cue {
            let def_r = if acc.composer.is_none() {
                AttrRole::Composer
            } else {
                AttrRole::Lyricist
            };
            let assigned = acc.assign_attribution(&d.text, MetadataSourceKind::MarginOcr, def_r);
            let cls_label = if assigned == AttrRole::Composer {
                "composer"
            } else {
                "lyricist_arranger"
            };
            acc.regions.push(PythonMetadataRegion {
                cls: cls_label.to_string(),
                role: assigned.as_str().to_string(),
                text: d.text.clone(),
                conf: d.conf,
                bbox: d.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[idx] = true;
        } else if acc.composer.is_none() {
            let assigned =
                acc.assign_attribution(&d.text, MetadataSourceKind::MarginOcr, AttrRole::Composer);
            let cls_label = if assigned == AttrRole::Composer {
                "composer"
            } else {
                "lyricist_arranger"
            };
            acc.regions.push(PythonMetadataRegion {
                cls: cls_label.to_string(),
                role: assigned.as_str().to_string(),
                text: d.text.clone(),
                conf: d.conf,
                bbox: d.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[idx] = true;
        } else if acc.arranger.is_none() && acc.lyricist.is_none() {
            let assigned =
                acc.assign_attribution(&d.text, MetadataSourceKind::MarginOcr, AttrRole::Lyricist);
            acc.regions.push(PythonMetadataRegion {
                cls: "lyricist_arranger".to_string(),
                role: assigned.as_str().to_string(),
                text: d.text.clone(),
                conf: d.conf,
                bbox: d.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[idx] = true;
        }
    }

    // Top-left attribution fallback
    top_left_attr.sort_by(|&a, &b| top_lines[a].cy.total_cmp(&top_lines[b].cy));
    for &idx in &top_left_attr {
        let d = &top_lines[idx];
        if has_explicit_attribution_cue(&d.text) {
            let def_r = if find_attr_cues(&d.text)
                .iter()
                .any(|(_, r)| *r == AttrRole::Arranger)
            {
                AttrRole::Arranger
            } else {
                AttrRole::Lyricist
            };
            let assigned = acc.assign_attribution(&d.text, MetadataSourceKind::MarginOcr, def_r);
            let cls_label = if assigned == AttrRole::Composer {
                "composer"
            } else {
                "lyricist_arranger"
            };
            acc.regions.push(PythonMetadataRegion {
                cls: cls_label.to_string(),
                role: assigned.as_str().to_string(),
                text: d.text.clone(),
                conf: d.conf,
                bbox: d.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[idx] = true;
            continue;
        }
        let is_paren = (d.text.starts_with('(') && d.text.ends_with(')'))
            || (d.text.starts_with('[') && d.text.ends_with(']'));
        if d.text.chars().count() <= 2
            || is_paren
            || is_in_score_performance_directive(&d.text)
            || is_part_or_score_type_label(&d.text)
            || is_grade_or_duration_text(&d.text)
            || is_top_left_section_header(&d.text)
        {
            continue;
        }
        if acc.lyricist.is_none() {
            let assigned =
                acc.assign_attribution(&d.text, MetadataSourceKind::MarginOcr, AttrRole::Lyricist);
            acc.regions.push(PythonMetadataRegion {
                cls: "lyricist_arranger".to_string(),
                role: assigned.as_str().to_string(),
                text: d.text.clone(),
                conf: d.conf,
                bbox: d.bbox,
                source: "margin_fallback".to_string(),
            });
            top_used[idx] = true;
        }
    }

    // Top-margin tempo fallback
    if acc.tempo.is_none() && !top_tempo_cands.is_empty() {
        top_tempo_cands.sort_by(|&a, &b| {
            let da = &top_lines[a];
            let db = &top_lines[b];
            let left_a = if da.cx <= 0.45 { 0u8 } else { 1u8 };
            let left_b = if db.cx <= 0.45 { 0u8 } else { 1u8 };
            left_a.cmp(&left_b).then_with(|| da.cy.total_cmp(&db.cy))
        });
        let best_idx = top_tempo_cands[0];
        let d = &top_lines[best_idx];
        acc.tempo = Some(d.text.clone());
        acc.sources.tempo = Some(MetadataSourceKind::MarginOcr);
        acc.regions.push(PythonMetadataRegion {
            cls: "tempo_prose".to_string(),
            role: "tempo".to_string(),
            text: d.text.clone(),
            conf: d.conf,
            bbox: d.bbox,
            source: "margin_fallback".to_string(),
        });
    }

    // 2c. Bottom-margin copyright / publisher footer
    if !has_prose_copyright_bot && (acc.copyright.is_none() || copyright_from_top_fallback) {
        let mut copy_cands: Vec<usize> = bot_lines
            .iter()
            .enumerate()
            .filter(|(i, d)| {
                !bot_used[*i]
                    && parse_page_number(&d.text).is_none()
                    && !is_non_metadata_margin_noise(&d.text)
                    && !is_in_score_performance_directive(&d.text)
                    && !is_part_or_score_type_label(&d.text)
                    && !is_grade_or_duration_text(&d.text)
                    && (is_copyright_text(&d.text)
                        || (d.w >= 0.18
                            && d.text.chars().filter(|c| c.is_alphabetic()).count() >= 4))
            })
            .map(|(i, _)| i)
            .collect();
        copy_cands.sort_by(|&a, &b| {
            let da = &bot_lines[a];
            let db = &bot_lines[b];
            if (da.cy - db.cy).abs() > 0.02 {
                da.cy.total_cmp(&db.cy)
            } else {
                da.bbox[0].total_cmp(&db.bbox[0])
            }
        });
        if !copy_cands.is_empty() {
            let mut lines: Vec<String> = Vec::new();
            for idx in copy_cands {
                let d = &bot_lines[idx];
                if !lines.contains(&d.text) {
                    lines.push(d.text.clone());
                }
                acc.regions.push(PythonMetadataRegion {
                    cls: "copyright_footer".to_string(),
                    role: "copyright".to_string(),
                    text: d.text.clone(),
                    conf: d.conf,
                    bbox: d.bbox,
                    source: "margin_fallback".to_string(),
                });
            }
            acc.copyright = Some(lines.join(copyright_joiner));
            acc.sources.copyright = Some(MetadataSourceKind::MarginOcr);
        }
    }

    // -----------------------------------------------------------------------
    // Phase 3: Final fallback from bekern <title> / <composer> spans
    // -----------------------------------------------------------------------
    let (bk_title, bk_composer) = extract_bekern_span_texts(bekern_tokens);
    if acc.title.is_none() {
        if let Some(t) = bk_title {
            acc.title = Some(t);
            acc.sources.title = Some(MetadataSourceKind::Bekern);
        }
    }
    if acc.composer.is_none() {
        if let Some(c) = bk_composer {
            acc.composer = Some(c);
            acc.sources.composer = Some(MetadataSourceKind::Bekern);
        }
    }

    acc
}

/// Merge metadata extracted across multiple pages into a single score-level
/// [`BrowserPageMetadata`] record (Page 1 takes priority).
pub fn merge_page_metadata(pages: &[Option<BrowserPageMetadata>]) -> BrowserPageMetadata {
    let mut merged = BrowserPageMetadata::default();
    let mut sources = BrowserMetadataSources::default();
    let page0_has_title = pages
        .first()
        .and_then(|p| p.as_ref())
        .and_then(|p| p.title.as_deref())
        .is_some_and(|t| !t.trim().is_empty());

    for (page_idx, page_opt) in pages.iter().enumerate() {
        let Some(p) = page_opt else {
            continue;
        };
        let is_cont = page_idx > 0 && page0_has_title;
        let p_src = p.sources.as_ref();

        if merged.title.is_none() {
            if let Some(v) = p.title.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                merged.title = Some(v.to_string());
                sources.title = p_src.and_then(|s| s.title);
            }
        }
        if merged.subtitle.is_none() {
            if let Some(v) = p
                .subtitle
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let skip = is_cont
                    && p_src.and_then(|s| s.subtitle) == Some(MetadataSourceKind::MarginOcr);
                if !skip {
                    merged.subtitle = Some(v.to_string());
                    sources.subtitle = p_src.and_then(|s| s.subtitle);
                }
            }
        }
        if merged.composer.is_none() {
            if let Some(v) = p
                .composer
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let skip = is_cont
                    && p_src.and_then(|s| s.composer) == Some(MetadataSourceKind::MarginOcr)
                    && !(has_explicit_attribution_cue(v)
                        || is_by_composer(v)
                        || is_trad_anon_composer(v));
                if !skip {
                    merged.composer = Some(v.to_string());
                    sources.composer = p_src.and_then(|s| s.composer);
                }
            }
        }
        if merged.lyricist.is_none() {
            if let Some(v) = p
                .lyricist
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let skip = is_cont
                    && p_src.and_then(|s| s.lyricist) == Some(MetadataSourceKind::MarginOcr)
                    && !(has_explicit_attribution_cue(v)
                        || is_by_composer(v)
                        || is_trad_anon_composer(v));
                if !skip {
                    merged.lyricist = Some(v.to_string());
                    sources.lyricist = p_src.and_then(|s| s.lyricist);
                }
            }
        }
        if merged.arranger.is_none() {
            if let Some(v) = p
                .arranger
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let skip = is_cont
                    && p_src.and_then(|s| s.arranger) == Some(MetadataSourceKind::MarginOcr)
                    && !(has_explicit_attribution_cue(v)
                        || is_by_composer(v)
                        || is_trad_anon_composer(v));
                if !skip {
                    merged.arranger = Some(v.to_string());
                    sources.arranger = p_src.and_then(|s| s.arranger);
                }
            }
        }
        if merged.tempo.is_none() {
            if let Some(v) = p.tempo.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                merged.tempo = Some(v.to_string());
                sources.tempo = p_src.and_then(|s| s.tempo);
            }
        }
        if merged.copyright.is_none() {
            if let Some(v) = p
                .copyright
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                merged.copyright = Some(v.to_string());
                sources.copyright = p_src.and_then(|s| s.copyright);
            }
        }
        if merged.page_number.is_none() {
            if let Some(v) = p
                .page_number
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                merged.page_number = Some(v.to_string());
                sources.page_number = p_src.and_then(|s| s.page_number);
            }
        }
    }

    if !sources.is_empty() {
        merged.sources = Some(sources);
    }
    merged
}

// ---------------------------------------------------------------------------
// 11. Pure-Std MusicXML DTD-Ordered Metadata Injector
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct XmlElemSpan<'a> {
    local_name: &'a str,
    start: usize,
    open_end: usize,
    end: usize,
    is_self_closing: bool,
    attrs: &'a str,
}

fn find_tag_close_gt(s: &str, from: usize) -> Option<(usize, bool)> {
    let b = s.as_bytes();
    let mut i = from;
    let mut quote: Option<u8> = None;
    while i < b.len() {
        let ch = b[i];
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
        } else if ch == b'"' || ch == b'\'' {
            quote = Some(ch);
        } else if ch == b'>' {
            let mut k = i;
            while k > from && b[k - 1].is_ascii_whitespace() {
                k -= 1;
            }
            let self_close = k > from && b[k - 1] == b'/';
            return Some((i + 1, self_close));
        }
        i += 1;
    }
    None
}

fn find_matching_close_tag(
    s: &str,
    open_end: usize,
    full_tag_name: &str,
) -> Option<(usize, usize)> {
    let b = s.as_bytes();
    let mut i = open_end;
    let mut depth = 1usize;
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if s[i..].starts_with("<!--") {
            let end_c = s[i + 4..].find("-->")?;
            i = i + 4 + end_c + 3;
            continue;
        }
        if s[i..].starts_with("<![CDATA[") {
            let end_c = s[i + 9..].find("]]>")?;
            i = i + 9 + end_c + 3;
            continue;
        }
        if s[i..].starts_with("<?") {
            let end_c = s[i + 2..].find("?>")?;
            i = i + 2 + end_c + 2;
            continue;
        }
        if s[i + 1..].starts_with('/') {
            let name_start = i + 2;
            let gt_rel = s[name_start..].find('>')?;
            let close_name = s[name_start..name_start + gt_rel].trim();
            let close_end = name_start + gt_rel + 1;
            if close_name == full_tag_name {
                depth -= 1;
                if depth == 0 {
                    return Some((i, close_end));
                }
            }
            i = close_end;
            continue;
        } else if !s[i + 1..].starts_with('!') {
            let name_start = i + 1;
            let mut name_end = name_start;
            while name_end < b.len()
                && !b[name_end].is_ascii_whitespace()
                && b[name_end] != b'>'
                && b[name_end] != b'/'
            {
                name_end += 1;
            }
            let tag_name = &s[name_start..name_end];
            let (next_pos, is_sc) = find_tag_close_gt(s, name_end)?;
            if !is_sc && tag_name == full_tag_name {
                depth += 1;
            }
            i = next_pos;
            continue;
        }
        i += 1;
    }
    None
}

fn direct_children_of(s: &str, body_start: usize, body_end: usize) -> Vec<XmlElemSpan<'_>> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let mut i = body_start;
    while i < body_end {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if s[i..body_end].starts_with("<!--") {
            if let Some(rel) = s[i + 4..body_end].find("-->") {
                i = i + 4 + rel + 3;
                continue;
            }
            break;
        }
        if s[i..body_end].starts_with("<![CDATA[") {
            if let Some(rel) = s[i + 9..body_end].find("]]>") {
                i = i + 9 + rel + 3;
                continue;
            }
            break;
        }
        if s[i..body_end].starts_with("<?") {
            if let Some(rel) = s[i + 2..body_end].find("?>") {
                i = i + 2 + rel + 2;
                continue;
            }
            break;
        }
        if s[i + 1..body_end].starts_with('/') || s[i + 1..body_end].starts_with('!') {
            if let Some(rel) = s[i..body_end].find('>') {
                i += rel + 1;
                continue;
            }
            break;
        }
        let name_start = i + 1;
        let mut name_end = name_start;
        while name_end < body_end
            && !b[name_end].is_ascii_whitespace()
            && b[name_end] != b'>'
            && b[name_end] != b'/'
        {
            name_end += 1;
        }
        let full_name = &s[name_start..name_end];
        let local_name = full_name.rsplit_once(':').map_or(full_name, |(_, l)| l);
        let Some((open_end, is_sc)) = find_tag_close_gt(s, name_end) else {
            break;
        };
        let attrs_end = if is_sc { open_end - 2 } else { open_end - 1 };
        let attrs = if attrs_end >= name_end {
            &s[name_end..attrs_end]
        } else {
            ""
        };
        if is_sc {
            out.push(XmlElemSpan {
                local_name,
                start: i,
                open_end,
                end: open_end,
                is_self_closing: true,
                attrs,
            });
            i = open_end;
        } else if let Some((_, close_end)) = find_matching_close_tag(s, open_end, full_name) {
            out.push(XmlElemSpan {
                local_name,
                start: i,
                open_end,
                end: close_end,
                is_self_closing: false,
                attrs,
            });
            i = close_end;
        } else {
            break;
        }
    }
    out
}

fn find_score_partwise_body(s: &str) -> Option<(usize, usize)> {
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'<' {
            i += 1;
            continue;
        }
        if s[i..].starts_with("<!--") {
            let rel = s[i + 4..].find("-->")?;
            i = i + 4 + rel + 3;
            continue;
        }
        if s[i..].starts_with("<?") {
            let rel = s[i + 2..].find("?>")?;
            i = i + 2 + rel + 2;
            continue;
        }
        if s[i..].starts_with("<!") {
            let rel = s[i + 2..].find('>')?;
            i = i + 2 + rel + 1;
            continue;
        }
        if !s[i + 1..].starts_with('/') {
            let name_start = i + 1;
            let mut name_end = name_start;
            while name_end < b.len()
                && !b[name_end].is_ascii_whitespace()
                && b[name_end] != b'>'
                && b[name_end] != b'/'
            {
                name_end += 1;
            }
            let full_name = &s[name_start..name_end];
            let local = full_name.rsplit_once(':').map_or(full_name, |(_, l)| l);
            let (open_end, is_sc) = find_tag_close_gt(s, name_end)?;
            if local == "score-partwise" && !is_sc {
                let (close_start, _) = find_matching_close_tag(s, open_end, full_name)?;
                return Some((open_end, close_start));
            }
            i = open_end;
            continue;
        }
        i += 1;
    }
    None
}

fn xml_attr_value(attrs: &str, attr_name: &str) -> Option<String> {
    let mut i = 0usize;
    let b = attrs.as_bytes();
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        let k_start = i;
        while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'=' {
            i += 1;
        }
        let key = &attrs[k_start..i];
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < b.len() && b[i] == b'=' {
            i += 1;
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < b.len() && (b[i] == b'"' || b[i] == b'\'') {
                let q = b[i];
                i += 1;
                let v_start = i;
                while i < b.len() && b[i] != q {
                    i += 1;
                }
                let val = &attrs[v_start..i];
                if i < b.len() {
                    i += 1;
                }
                if key == attr_name {
                    return Some(unescape_xml(val));
                }
            }
        }
    }
    None
}

fn unescape_xml(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < s.len() {
        if s.as_bytes()[i] == b'&' {
            if let Some(semi_rel) = s[i + 1..].find(';') {
                let ent = &s[i + 1..i + 1 + semi_rel];
                let decoded = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                        u32::from_str_radix(&ent[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    _ if ent.starts_with('#') => {
                        ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += 1 + semi_rel + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn span_inner_range(s: &str, span: &XmlElemSpan<'_>) -> Option<(usize, usize)> {
    if span.is_self_closing {
        return None;
    }
    let close_start = s[span.open_end..span.end].rfind('<')? + span.open_end;
    Some((span.open_end, close_start))
}

fn span_text_clean(s: &str, span: &XmlElemSpan<'_>) -> String {
    let Some((a, b)) = span_inner_range(s, span) else {
        return String::new();
    };
    sanitize_ocr_text(&unescape_xml(&s[a..b]))
}

#[allow(clippy::too_many_arguments)]
fn replace_or_populate_elem_text(
    xml: &mut String,
    span_start: usize,
    span_open_end: usize,
    span_end: usize,
    is_self_closing: bool,
    tag_name: &str,
    attrs: &str,
    escaped_val: &str,
) {
    if is_self_closing {
        let replacement = format!("<{tag_name}{attrs}>{escaped_val}</{tag_name}>");
        xml.replace_range(span_start..span_end, &replacement);
    } else if let Some(close_rel) = xml[span_open_end..span_end].rfind('<') {
        let close_start = span_open_end + close_rel;
        xml.replace_range(span_open_end..close_start, escaped_val);
    }
}

fn dtd_insert_pos(
    xml: &str,
    body_start: usize,
    body_end: usize,
    order: &[&str],
    target_local: &str,
) -> usize {
    let target_rank = order
        .iter()
        .position(|&x| x == target_local)
        .unwrap_or(order.len());
    for child in direct_children_of(xml, body_start, body_end) {
        let c_rank = order
            .iter()
            .position(|&x| x == child.local_name)
            .unwrap_or(order.len());
        if c_rank > target_rank {
            // Back up to start of line whitespace before child.start if any
            let line_start = xml[body_start..child.start]
                .rfind('\n')
                .map_or(child.start, |nl| {
                    let after_nl = body_start + nl + 1;
                    if xml[after_nl..child.start]
                        .bytes()
                        .all(|b| b == b' ' || b == b'\t')
                    {
                        after_nl
                    } else {
                        child.start
                    }
                });
            return line_start;
        }
    }
    body_end
}

fn is_placeholder_title(s: &str) -> bool {
    matches!(
        s.trim().to_lowercase().as_str(),
        "" | "untitled" | "untitled score" | "score" | "abstained"
    )
}

fn is_placeholder_part_name(s: &str) -> bool {
    let low = s.trim().to_lowercase();
    if matches!(low.as_str(), "" | "untitled" | "empty" | "music") {
        return true;
    }
    if let Some(d) = low.strip_prefix('p') {
        if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
            return true;
        }
    }
    for prefix in &["part", "staff"] {
        if let Some(rest) = low.strip_prefix(prefix) {
            let d = rest.trim();
            if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

const MUSICXML_TOP_ORDER: &[&str] = &[
    "work",
    "movement-number",
    "movement-title",
    "identification",
    "defaults",
    "credit",
    "part-list",
    "part",
];

const MUSICXML_IDENT_ORDER: &[&str] = &[
    "creator",
    "rights",
    "encoding",
    "source",
    "relation",
    "miscellaneous",
];

/// Inject metadata into MusicXML 3.1/4.0 `<score-partwise>` preserving preamble,
/// `xmlns`/version attributes, DTD element ordering, `overwrite` semantics,
/// single-part placeholder `<part-name>` backfill, and bar-1 tempo `<direction>`.
pub fn inject_metadata_into_musicxml_struct(
    xml: &str,
    meta: &PageMetadataInput,
    overwrite: bool,
) -> String {
    if xml.is_empty() {
        return String::new();
    }
    let title = sanitize_ocr_text(meta.title.as_deref().unwrap_or(""));
    let subtitle = sanitize_ocr_text(meta.subtitle.as_deref().unwrap_or(""));
    let composer = sanitize_ocr_text(meta.composer.as_deref().unwrap_or(""));
    let mut lyricist = sanitize_ocr_text(meta.lyricist.as_deref().unwrap_or(""));
    let mut arranger = sanitize_ocr_text(meta.arranger.as_deref().unwrap_or(""));
    let raw_la = sanitize_ocr_text(meta.lyricist_arranger.as_deref().unwrap_or(""));
    if !raw_la.is_empty() && lyricist.is_empty() && arranger.is_empty() {
        if classify_single_attribution(&raw_la, AttrRole::Lyricist) == AttrRole::Arranger {
            arranger = raw_la;
        } else {
            lyricist = raw_la;
        }
    }
    let copyright = sanitize_ocr_text(meta.copyright.as_deref().unwrap_or(""));
    let page_number = sanitize_ocr_text(meta.page_number.as_deref().unwrap_or(""));
    let part_name = sanitize_ocr_text(meta.part_name.as_deref().unwrap_or(""));
    let tempo = sanitize_ocr_text(meta.tempo.as_deref().unwrap_or(""));

    if title.is_empty()
        && subtitle.is_empty()
        && composer.is_empty()
        && lyricist.is_empty()
        && arranger.is_empty()
        && copyright.is_empty()
        && page_number.is_empty()
        && part_name.is_empty()
        && tempo.is_empty()
    {
        return xml.to_string();
    }

    if find_score_partwise_body(xml).is_none() {
        return xml.to_string();
    }
    let mut out = xml.to_string();

    // 1. <work><work-title>
    let mut title_for_credit = String::new();
    if !title.is_empty() {
        let escaped = crate::escape_xml(&title);
        if let Some((body_s, body_e)) = find_score_partwise_body(&out) {
            let children = direct_children_of(&out, body_s, body_e);
            if let Some(work_span) = children.iter().find(|c| c.local_name == "work") {
                if work_span.is_self_closing {
                    let rep = format!("<work><work-title>{escaped}</work-title></work>");
                    let (ws, we) = (work_span.start, work_span.end);
                    out.replace_range(ws..we, &rep);
                    title_for_credit = title.clone();
                } else if let Some((wb_s, wb_e)) = span_inner_range(&out, work_span) {
                    let work_children = direct_children_of(&out, wb_s, wb_e);
                    if let Some(wt) = work_children.iter().find(|c| c.local_name == "work-title") {
                        let cur_wt = span_text_clean(&out, wt);
                        if overwrite || is_placeholder_title(&cur_wt) {
                            let (s, oe, e, sc, attrs) = (
                                wt.start,
                                wt.open_end,
                                wt.end,
                                wt.is_self_closing,
                                wt.attrs.to_string(),
                            );
                            replace_or_populate_elem_text(
                                &mut out,
                                s,
                                oe,
                                e,
                                sc,
                                "work-title",
                                &attrs,
                                &escaped,
                            );
                            title_for_credit = title.clone();
                        } else {
                            title_for_credit = cur_wt;
                        }
                    } else {
                        let ins_pos = dtd_insert_pos(
                            &out,
                            wb_s,
                            wb_e,
                            &["work-number", "work-title", "opus"],
                            "work-title",
                        );
                        let snippet = format!("    <work-title>{escaped}</work-title>\n  ");
                        out.insert_str(ins_pos, &snippet);
                        title_for_credit = title.clone();
                    }
                }
            } else {
                let ins_pos = dtd_insert_pos(&out, body_s, body_e, MUSICXML_TOP_ORDER, "work");
                let snippet =
                    format!("  <work>\n    <work-title>{escaped}</work-title>\n  </work>\n");
                out.insert_str(ins_pos, &snippet);
                title_for_credit = title.clone();
            }
        }
    }

    // 2. <identification><creator ...> and <rights>
    let mut eff_composer = composer.clone();
    let mut eff_lyricist = lyricist.clone();
    let mut eff_arranger = arranger.clone();
    let mut eff_rights = copyright.clone();
    if !composer.is_empty() || !lyricist.is_empty() || !arranger.is_empty() || !copyright.is_empty()
    {
        if let Some((body_s, body_e)) = find_score_partwise_body(&out) {
            let children = direct_children_of(&out, body_s, body_e);
            if children.iter().all(|c| c.local_name != "identification") {
                let ins_pos =
                    dtd_insert_pos(&out, body_s, body_e, MUSICXML_TOP_ORDER, "identification");
                out.insert_str(ins_pos, "  <identification>\n  </identification>\n");
            }
        }
        for (role_name, val, eff_slot) in [
            ("composer", composer.as_str(), &mut eff_composer),
            ("lyricist", lyricist.as_str(), &mut eff_lyricist),
            ("arranger", arranger.as_str(), &mut eff_arranger),
        ] {
            if val.is_empty() {
                continue;
            }
            let escaped = crate::escape_xml(val);
            if let Some((body_s, body_e)) = find_score_partwise_body(&out) {
                if let Some(ident) = direct_children_of(&out, body_s, body_e)
                    .into_iter()
                    .find(|c| c.local_name == "identification")
                {
                    if ident.is_self_closing {
                        let (is, ie) = (ident.start, ident.end);
                        let rep = format!(
                            "<identification>\n    <creator type=\"{role_name}\">{escaped}</creator>\n  </identification>"
                        );
                        out.replace_range(is..ie, &rep);
                    } else if let Some((ib_s, ib_e)) = span_inner_range(&out, &ident) {
                        let id_children = direct_children_of(&out, ib_s, ib_e);
                        let existing = id_children.iter().find(|c| {
                            c.local_name == "creator"
                                && xml_attr_value(c.attrs, "type")
                                    .is_some_and(|t| t.trim().eq_ignore_ascii_case(role_name))
                        });
                        if let Some(cr) = existing {
                            let cur_txt = span_text_clean(&out, cr);
                            if overwrite || cur_txt.is_empty() {
                                let (s, oe, e, sc, attrs) = (
                                    cr.start,
                                    cr.open_end,
                                    cr.end,
                                    cr.is_self_closing,
                                    cr.attrs.to_string(),
                                );
                                replace_or_populate_elem_text(
                                    &mut out, s, oe, e, sc, "creator", &attrs, &escaped,
                                );
                            } else {
                                *eff_slot = cur_txt;
                            }
                        } else {
                            let ins_pos =
                                dtd_insert_pos(&out, ib_s, ib_e, MUSICXML_IDENT_ORDER, "creator");
                            let snippet = format!(
                                "    <creator type=\"{role_name}\">{escaped}</creator>\n  "
                            );
                            out.insert_str(ins_pos, &snippet);
                        }
                    }
                }
            }
        }
        if !copyright.is_empty() {
            let escaped = crate::escape_xml(&copyright);
            if let Some((body_s, body_e)) = find_score_partwise_body(&out) {
                if let Some(ident) = direct_children_of(&out, body_s, body_e)
                    .into_iter()
                    .find(|c| c.local_name == "identification")
                {
                    if ident.is_self_closing {
                        let (is, ie) = (ident.start, ident.end);
                        let rep = format!(
                            "<identification>\n    <rights>{escaped}</rights>\n  </identification>"
                        );
                        out.replace_range(is..ie, &rep);
                    } else if let Some((ib_s, ib_e)) = span_inner_range(&out, &ident) {
                        let id_children = direct_children_of(&out, ib_s, ib_e);
                        if let Some(r_el) = id_children.iter().find(|c| c.local_name == "rights") {
                            let cur_r = span_text_clean(&out, r_el);
                            if overwrite || cur_r.is_empty() {
                                let (s, oe, e, sc, attrs) = (
                                    r_el.start,
                                    r_el.open_end,
                                    r_el.end,
                                    r_el.is_self_closing,
                                    r_el.attrs.to_string(),
                                );
                                replace_or_populate_elem_text(
                                    &mut out, s, oe, e, sc, "rights", &attrs, &escaped,
                                );
                            } else {
                                eff_rights = cur_r;
                            }
                        } else {
                            let ins_pos =
                                dtd_insert_pos(&out, ib_s, ib_e, MUSICXML_IDENT_ORDER, "rights");
                            let snippet = format!("    <rights>{escaped}</rights>\n  ");
                            out.insert_str(ins_pos, &snippet);
                        }
                    }
                }
            }
        }
    }

    // 3. <credit page="1"> entries
    let title_credit = if !title.is_empty() && !overwrite {
        title_for_credit
    } else {
        title
    };
    let credit_specs = [
        ("title", title_credit.as_str()),
        ("subtitle", subtitle.as_str()),
        ("composer", eff_composer.as_str()),
        ("lyricist", eff_lyricist.as_str()),
        ("arranger", eff_arranger.as_str()),
        ("rights", eff_rights.as_str()),
        ("page number", page_number.as_str()),
    ];
    for (ct_name, ct_val) in credit_specs {
        if ct_val.is_empty() {
            continue;
        }
        let escaped = crate::escape_xml(ct_val);
        if let Some((body_s, body_e)) = find_score_partwise_body(&out) {
            let children = direct_children_of(&out, body_s, body_e);
            let mut matched_credit: Option<(usize, usize, usize, usize)> = None;
            for cred in children
                .iter()
                .filter(|c| c.local_name == "credit" && !c.is_self_closing)
            {
                let page_ok = xml_attr_value(cred.attrs, "page")
                    .is_none_or(|p| p.trim().is_empty() || p.trim() == "1");
                if !page_ok {
                    continue;
                }
                if let Some((cb_s, cb_e)) = span_inner_range(&out, cred) {
                    let cred_kids = direct_children_of(&out, cb_s, cb_e);
                    if let Some(ct_el) = cred_kids.iter().find(|k| k.local_name == "credit-type") {
                        let ct_norm = span_text_clean(&out, ct_el)
                            .to_lowercase()
                            .replace('-', " ");
                        if ct_norm == ct_name {
                            matched_credit = Some((cred.start, cb_s, cb_e, cred.end));
                            break;
                        }
                    }
                }
            }
            if let Some((_, cb_s, cb_e, _)) = matched_credit {
                let cred_kids = direct_children_of(&out, cb_s, cb_e);
                if let Some(cw_el) = cred_kids.iter().find(|k| k.local_name == "credit-words") {
                    let cur_cw = span_text_clean(&out, cw_el);
                    if overwrite || is_placeholder_title(&cur_cw) {
                        let (s, oe, e, sc, attrs) = (
                            cw_el.start,
                            cw_el.open_end,
                            cw_el.end,
                            cw_el.is_self_closing,
                            cw_el.attrs.to_string(),
                        );
                        replace_or_populate_elem_text(
                            &mut out,
                            s,
                            oe,
                            e,
                            sc,
                            "credit-words",
                            &attrs,
                            &escaped,
                        );
                    }
                } else {
                    let snippet = format!("    <credit-words>{escaped}</credit-words>\n  ");
                    out.insert_str(cb_e, &snippet);
                }
            } else {
                let ins_pos = dtd_insert_pos(&out, body_s, body_e, MUSICXML_TOP_ORDER, "credit");
                let snippet = format!(
                    "  <credit page=\"1\">\n    <credit-type>{ct_name}</credit-type>\n    <credit-words>{escaped}</credit-words>\n  </credit>\n"
                );
                out.insert_str(ins_pos, &snippet);
            }
        }
    }

    // 4. Single-part placeholder <part-name> backfill
    if !part_name.is_empty() {
        let escaped = crate::escape_xml(&part_name);
        if let Some((body_s, body_e)) = find_score_partwise_body(&out) {
            if let Some(part_list) = direct_children_of(&out, body_s, body_e)
                .into_iter()
                .find(|c| c.local_name == "part-list" && !c.is_self_closing)
            {
                if let Some((pl_s, pl_e)) = span_inner_range(&out, &part_list) {
                    let pl_kids = direct_children_of(&out, pl_s, pl_e);
                    let score_parts: Vec<XmlElemSpan<'_>> = pl_kids
                        .into_iter()
                        .filter(|k| k.local_name == "score-part" && !k.is_self_closing)
                        .collect();
                    if score_parts.len() == 1 {
                        let sp = &score_parts[0];
                        if let Some((sp_s, sp_e)) = span_inner_range(&out, sp) {
                            let sp_kids = direct_children_of(&out, sp_s, sp_e);
                            if let Some(pn_el) =
                                sp_kids.iter().find(|k| k.local_name == "part-name")
                            {
                                let cur_pn = span_text_clean(&out, pn_el);
                                if overwrite || is_placeholder_part_name(&cur_pn) {
                                    let (s, oe, e, sc, attrs) = (
                                        pn_el.start,
                                        pn_el.open_end,
                                        pn_el.end,
                                        pn_el.is_self_closing,
                                        pn_el.attrs.to_string(),
                                    );
                                    replace_or_populate_elem_text(
                                        &mut out,
                                        s,
                                        oe,
                                        e,
                                        sc,
                                        "part-name",
                                        &attrs,
                                        &escaped,
                                    );
                                }
                            } else {
                                let ins_pos = sp_kids
                                    .iter()
                                    .find(|k| k.local_name == "identification")
                                    .map_or(sp_s, |id_el| id_el.end);
                                let snippet = format!("\n      <part-name>{escaped}</part-name>");
                                out.insert_str(ins_pos, &snippet);
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Bar-1 <direction><direction-type><words> for OCR tempo
    let has_notehead_sym = tempo.chars().any(is_musical_note_glyph_char);
    let tempo_is_junk = tempo.is_empty()
        || is_boilerplate_filename(&tempo)
        || (!has_notehead_sym && is_bare_metronome_fragment(&tempo))
        || (!has_notehead_sym && tempo.chars().all(|c| !c.is_alphabetic()))
        || (tempo.chars().filter(|c| c.is_alphabetic()).count() < 2
            && !is_musical_tempo_marking(&tempo));
    if !tempo_is_junk {
        let tempo_norm = tempo.to_lowercase();
        let escaped_tempo = crate::escape_xml(&tempo);
        if let Some((body_s, body_e)) = find_score_partwise_body(&out) {
            if let Some(part_el) = direct_children_of(&out, body_s, body_e)
                .into_iter()
                .find(|c| c.local_name == "part" && !c.is_self_closing)
            {
                if let Some((pb_s, pb_e)) = span_inner_range(&out, &part_el) {
                    if let Some(m1_el) = direct_children_of(&out, pb_s, pb_e)
                        .into_iter()
                        .find(|c| c.local_name == "measure" && !c.is_self_closing)
                    {
                        if let Some((mb_s, mb_e)) = span_inner_range(&out, &m1_el) {
                            let m1_body = &out[mb_s..mb_e];
                            let mut already_present = false;
                            // Scan all <words>...</words> inside measure 1
                            let mut search_pos = 0usize;
                            while let Some(rel) = m1_body[search_pos..].find("<words") {
                                let w_start = search_pos + rel;
                                if let Some((w_oe, is_sc)) = find_tag_close_gt(m1_body, w_start + 6)
                                {
                                    if !is_sc {
                                        if let Some((w_cs, w_ce)) =
                                            find_matching_close_tag(m1_body, w_oe, "words")
                                        {
                                            let w_txt = sanitize_ocr_text(&unescape_xml(
                                                &m1_body[w_oe..w_cs],
                                            ))
                                            .to_lowercase();
                                            let w_clean =
                                                w_txt.trim_end_matches(['.', ',', ':', ';']);
                                            let t_clean =
                                                tempo_norm.trim_end_matches(['.', ',', ':', ';']);
                                            if !w_txt.is_empty()
                                                && (w_txt == tempo_norm
                                                    || contains_whole_word_phrase(&w_txt, t_clean)
                                                    || contains_whole_word_phrase(
                                                        &tempo_norm,
                                                        w_clean,
                                                    ))
                                            {
                                                already_present = true;
                                                break;
                                            }
                                            search_pos = w_ce;
                                            continue;
                                        }
                                    }
                                    search_pos = w_oe;
                                } else {
                                    break;
                                }
                            }
                            if !already_present {
                                let m1_kids = direct_children_of(&out, mb_s, mb_e);
                                let mut ins_pos = mb_s;
                                for child in m1_kids {
                                    if matches!(child.local_name, "print" | "attributes") {
                                        ins_pos = child.end;
                                    } else {
                                        break;
                                    }
                                }
                                let dir_block = format!(
                                    "\n      <direction placement=\"above\">\n        <direction-type>\n          <words>{escaped_tempo}</words>\n        </direction-type>\n      </direction>"
                                );
                                out.insert_str(ins_pos, &dir_block);
                            }
                        }
                    }
                }
            }
        }
    }

    out
}

fn contains_whole_word_phrase(haystack: &str, needle: &str) -> bool {
    let needle = needle.trim();
    if needle.chars().filter(|c| c.is_alphanumeric()).count() < 2 {
        return false;
    }
    let starts_alnum = needle.chars().next().is_some_and(char::is_alphanumeric);
    let ends_alnum = needle
        .chars()
        .next_back()
        .is_some_and(char::is_alphanumeric);
    for (idx, _) in haystack.match_indices(needle) {
        let before_ok = !starts_alnum
            || haystack[..idx]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_alphanumeric());
        let after_ok = !ends_alnum
            || haystack[idx + needle.len()..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
    }
    false
}

/// Extract browser-format (`camelCase`) page metadata from structured inputs
/// without requiring `serde_json`.
pub fn extract_page_metadata_browser(
    prose_regions: &[OcrRegionInput],
    ocr_detections: &[OcrDetectionInput],
    bekern_tokens: &[String],
    opts: &ExtractPageMetadataOptions,
) -> BrowserPageMetadata {
    extract_page_metadata_core(prose_regions, ocr_detections, bekern_tokens, opts, " · ")
        .into_browser()
}

/// Extract Python-format (`snake_case` with regions) page metadata from
/// structured inputs without requiring `serde_json`.
pub fn extract_page_metadata_python(
    prose_regions: &[OcrRegionInput],
    ocr_detections: &[OcrDetectionInput],
    bekern_tokens: &[String],
    opts: &ExtractPageMetadataOptions,
) -> PythonPageMetadata {
    extract_page_metadata_core(prose_regions, ocr_detections, bekern_tokens, opts, " ")
        .into_python()
}

// ---------------------------------------------------------------------------
// 12. JSON Pipeline Entrypoints (gated on wasm / ffi / cli / test)
// ---------------------------------------------------------------------------

/// Extract page-level bibliographic & layout metadata from JSON input.
///
/// Supports `"mode": "browser"` (default, camelCase [`BrowserPageMetadata`])
/// and `"mode": "python"` (snake_case [`PythonPageMetadata`]).
#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]
pub fn extract_page_metadata_json(json_input: &str) -> Result<String, String> {
    let req: ExtractPageMetadataRequest = serde_json::from_str(json_input)
        .map_err(|e| format!("invalid extract_page_metadata JSON: {e}"))?;
    let is_python = req
        .mode
        .as_deref()
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("python"));

    let mut opts = req.flat_options;
    if let Some(nested) = req.options {
        if nested.conf_thresh.is_some() {
            opts.conf_thresh = nested.conf_thresh;
        }
        if nested.top_margin_max_y.is_some() {
            opts.top_margin_max_y = nested.top_margin_max_y;
        }
        if nested.bottom_margin_min_y.is_some() {
            opts.bottom_margin_min_y = nested.bottom_margin_min_y;
        }
        if nested.system_bands.is_some() {
            opts.system_bands = nested.system_bands;
        }
        if nested.staff_centers_norm.is_some() {
            opts.staff_centers_norm = nested.staff_centers_norm;
        }
        if nested.staff_height_norm.is_some() {
            opts.staff_height_norm = nested.staff_height_norm;
        }
        if nested.sp_px.is_some() {
            opts.sp_px = nested.sp_px;
        }
        if nested.page_height_px.is_some() {
            opts.page_height_px = nested.page_height_px;
        }
        if nested.prose_layout_trained.is_some() {
            opts.prose_layout_trained = nested.prose_layout_trained;
        }
        if nested.staff_y0.is_some() {
            opts.staff_y0 = nested.staff_y0;
        }
        if nested.staff_y1.is_some() {
            opts.staff_y1 = nested.staff_y1;
        }
    }
    if is_python && opts.conf_thresh.is_none() {
        opts.conf_thresh = Some(0.50);
    }

    let joiner = if is_python { " " } else { " · " };
    let acc = extract_page_metadata_core(
        &req.prose_regions,
        &req.ocr_detections,
        &req.bekern_tokens,
        &opts,
        joiner,
    );
    if is_python {
        serde_json::to_string(&acc.into_python())
            .map_err(|e| format!("failed to serialize PythonPageMetadata: {e}"))
    } else {
        serde_json::to_string(&acc.into_browser())
            .map_err(|e| format!("failed to serialize BrowserPageMetadata: {e}"))
    }
}

/// Merge an array of per-page metadata JSON objects into a single score-level
/// [`BrowserPageMetadata`] JSON string.
#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]
pub fn merge_page_metadata_json(pages_json: &str) -> Result<String, String> {
    let pages: Vec<Option<BrowserPageMetadata>> =
        serde_json::from_str(pages_json).map_err(|e| format!("invalid pages JSON array: {e}"))?;
    let merged = merge_page_metadata(&pages);
    serde_json::to_string(&merged).map_err(|e| format!("failed to serialize merged metadata: {e}"))
}

/// Inject OCR metadata JSON (`BrowserPageMetadata` or `PythonPageMetadata`) into
/// a MusicXML 3.1/4.0 document, preserving DTD order, `xmlns`, and `overwrite` semantics.
#[cfg(any(feature = "wasm", feature = "ffi", feature = "cli", test))]
pub fn inject_metadata_into_musicxml(
    xml: &str,
    meta_json: &str,
    overwrite: bool,
) -> Result<String, String> {
    let trimmed = meta_json.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(xml.to_string());
    }
    let meta: PageMetadataInput =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid metadata JSON: {e}"))?;
    Ok(inject_metadata_into_musicxml_struct(xml, &meta, overwrite))
}

// ---------------------------------------------------------------------------
// 13. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_ocr_text_strips_tags_anchors_controls_and_nfd_marks() {
        assert_eq!(
            sanitize_ocr_text("  <dir>  Allegro\n\t @3  </text_span>  "),
            "Allegro"
        );
        assert_eq!(
            sanitize_ocr_text("Ma\u{0308}ßig\u{200B} bewegt\x00 @12"),
            "Mäßig bewegt"
        );
        assert_eq!(
            sanitize_ocr_text("S\u{006F}\u{0303}nad:\u{0301} Debora"),
            "Sõnad: Debora"
        );
    }

    #[test]
    fn tempo_markings_positive_and_negative_parity() {
        let positives = [
            "(MED. SWING)",
            "(MED.SWING)",
            "(MED.SWIN6)",
            "(MEDIUM SWING)",
            "MED. SWING",
            "Med.-Up Swing",
            "Medium-Up Swing",
            "Medium Swing",
            "Fast Swing",
            "Bright Swing",
            "Fast Bebop",
            "Slow Ballad",
            "Even 8ths",
            "Straight 8ths",
            "Straight 16ths",
            "Even Eighths",
            "Swung Sixteenths",
            "In 2",
            "In 4",
            "2-Beat Feel",
            "Two-Beat Feel",
            "Half-Time Shuffle",
            "Double-Time Feel",
            "Bossa Nova",
            "Medium Bossa",
            "Samba",
            "Afro-Cuban",
            "Funk",
            "Soul",
            "Gospel",
            "Shuffle",
            "Jazz Waltz",
            "Slow Blues",
            "Ragtime",
            "Groove",
            "Uptempo",
            "Not too fast",
            "Not too slow",
            "Laid back",
            "Laid-back",
            "With energy",
            "With feeling",
            "With solemnity",
            "Gently",
            "Adagio",
            "(Adagio)",
            "Adagio (ma non troppo)",
            "Allegro ma non troppo",
            "Allegro assai",
            "Andante cantabile",
            "(Moderato)",
            "L'istesso tempo",
            "Rubato",
            "Colla voce",
            "A piacere",
            "Senza misura",
            "Con brio",
            "Con fuoco",
            "Più mosso",
            "Meno mosso",
            "Scherzando",
            "Tranquillo",
            "Pesante",
            "Giocoso",
            "Tempo comodo",
            "Commodo",
            "Tempo di marcia",
            "A tempo",
            "Tempo rubato",
            "Mäßig bewegt",
            "Nicht zu schnell",
            "Nicht zu rasch",
            "Rasch",
            "Feierlich",
            "Gemächlich",
            "Im Zeitmaß",
            "Zeitmaß",
            "Etwas bewegt",
            "Fließend",
            "Modéré",
            "Très vif",
            "Un peu retenu",
            "Sans lenteur",
            "Mouvement de valse",
            "Animé",
            "Assez animé",
            "Vite",
            "Doucement",
            "Avec mouvement",
            "Calme",
            "Gai",
            "Slowly and expressively",
            "Freely",
            "Lively",
            "Aeglaselt",
            "Väga aeglaselt",
            "Kiiresti",
            "Mõõdukalt",
            "Moodukalt",
            "Elavalt",
            "Vabalt",
            "Pidulikult",
            "Rahulikult",
            "Hoogsalt",
            "Rõõmsalt",
            "Kurbalt",
            "Väljendusrikkalt",
            "q = 120",
            "h = 140",
            "♩ = 120",
            "c. 120",
            "ca. 132",
            "120 BPM",
            "BPM 120",
            "M.M. 128",
            "Medium Swing (♩ = 120)",
            "медленно",
            "не слишком быстро",
            "powoli",
            "pomalu",
            "lassan",
            "liniștit",
        ];
        for p in positives {
            assert!(is_musical_tempo_marking(p), "expected tempo true for {p:?}");
        }

        let negatives = [
            "Waltz for Debby",
            "Slow Boat to China",
            "Fast Car",
            "Blues March",
            "Wedding March",
            "Adagio for Strings",
            "Tempo of My Heart",
            "Tempo Perdido",
            "A tempo of love",
            "Meditation",
            "Medley",
            "Nocturne",
            "Scherzo",
            "Prelude",
            "Slowly from the Heart",
            "Blues in the Night",
            "Swing Low Sweet Chariot",
            "(Les Feuilles Mortes)",
            "BY GEORGE SHEARING",
            "By Myself",
            "By Heart",
            "John Swing",
            "Op. 27, No. 2",
            "Bb Clarinet",
            "Grade 5+",
            "Duration: c. 3:35",
            "Time",
            "Traditional",
            "Words by Paul Verlaine",
        ];
        for n in negatives {
            assert!(
                !is_musical_tempo_marking(n),
                "expected tempo false for {n:?}"
            );
        }
    }

    #[test]
    fn in_score_directives_and_part_labels_and_grade_duration() {
        for d in [
            "SHAKE",
            "HARMON MUTE",
            "PLUNGER",
            "OPEN",
            "LONG FALL OFF",
            "BIG FILL",
            "AD LIB.",
            "D.C. AL FINE",
            "D.S. AL CODA",
            "TO DOUBLE CODA",
            "8VA BASSA",
            "CON SORD.",
            "SENZA SORDINO",
            "PIZZ.",
            "DIVISI",
            "TACET",
            "TUTTI",
            "CUE",
        ] {
            assert!(is_in_score_performance_directive(d), "directive {d:?}");
        }
        for nd in [
            "CONCEPTION",
            "Waltz for Debby",
            "George Shearing",
            "Medium Swing",
            "Bb Clarinet",
            "Full Score",
        ] {
            assert!(
                !is_in_score_performance_directive(nd),
                "not directive {nd:?}"
            );
        }

        for p in [
            "Bb Clarinet",
            "1st Bb Trumpet",
            "1st Trumpet in Bb",
            "Alto Sax 1",
            "Horn in F",
            "Trombone 2",
            "Piano",
            "Drums",
            "Violin I",
            "Cello",
        ] {
            assert!(is_part_or_score_type_label(p), "part {p:?}");
            assert!(!is_score_type_label(p), "not score_type {p:?}");
        }
        for st in [
            "Full Score",
            "Conductor Score",
            "Lead Sheet",
            "Score in C",
            "Transposed Score",
        ] {
            assert!(is_score_type_label(st), "score_type {st:?}");
            assert!(is_part_or_score_type_label(st), "part_or_score {st:?}");
        }
        for np in [
            "Prelude in C",
            "CONCEPTION",
            "Waltz for Debby",
            "Arthur Schwartz",
            "Nocturne in Eb",
        ] {
            assert!(!is_part_or_score_type_label(np), "not part {np:?}");
        }

        for gd in [
            "Grade 5+",
            "Grade 3.5",
            "Level 2",
            "Grade 5+ (Professional)",
            "Duration: c. 3:35",
            "Playing Time: 4:10",
            "Time: 3:20",
            "c. 3:35",
            "ca. 4:10",
        ] {
            assert!(is_grade_or_duration_text(gd), "grade/dur {gd:?}");
        }
        for ngd in [
            "Nocturne",
            "Allegro",
            "Op. 27, No. 2",
            "Time",
            "Backbeat",
            "Grade A",
        ] {
            assert!(!is_grade_or_duration_text(ngd), "not grade/dur {ngd:?}");
        }
    }

    #[test]
    fn copyright_urtext_and_cc0_top_right_guards() {
        assert!(!is_copyright_text("Urtext Edition"));
        assert!(!is_copyright_text("Revised Urtext Edition"));
        assert!(!is_copyright_text("Published"));
        assert!(is_copyright_text(
            "© 1950 (Renewed 1978) SCREEN GEMS-EMI MUSIC INC."
        ));
        assert!(is_copyright_text("(c) 2020 Music Publishers"));
        assert!(is_copyright_text("Published by Schott"));
        assert!(is_copyright_text(
            "CC0 1.0 Universal Public Domain Dedication"
        ));
        assert!(!is_copyright_text("P. I. Tchaikovsky (1840-1893)"));
        assert!(!is_copyright_text("1812 Overture"));

        // Trailing CC0 tag excluded for top-right credit, kept for real copyright
        assert!(!is_copyright_excluding_trailing_cc_tag(
            "NorthStar Eval-Only Procedural (CC0-1.0)"
        ));
        assert!(!is_copyright_excluding_trailing_cc_tag(
            "NorthStar Eval-Only Procedural (CC0-1.0)."
        ));
        assert!(!is_copyright_excluding_trailing_cc_tag(
            "NorthStar Eval-Only Procedural (CC0-1.0) / 2026"
        ));
        assert!(!is_copyright_excluding_trailing_cc_tag(
            "NorthStar Eval-Only Procedural [CC-BY-4.0], ed. Smith"
        ));
        assert!(is_copyright_excluding_trailing_cc_tag("(CC0-1.0)."));
        assert!(is_copyright_excluding_trailing_cc_tag(
            "CC0 1.0 Universal Public Domain Dedication"
        ));
        assert!(is_copyright_excluding_trailing_cc_tag(
            "© 2020 Music Publishers (CC0-1.0)"
        ));
        assert!(!is_non_credit_copyright(
            "NorthStar Eval-Only Procedural CC0-1.0",
            true
        ));
        assert!(is_non_credit_copyright(
            "NorthStar Eval-Only Procedural CC0-1.0",
            false
        ));
        assert!(is_non_credit_copyright("CC0-1.0", true));
        assert!(is_non_credit_copyright("© 2020 Author (CC0-1.0)", true));
    }

    #[test]
    fn by_composer_and_noise_filters() {
        for pos in [
            "BY GEORGE SHEARING",
            "By George Shearing",
            "by J. S. Bach",
            "By Ludwig van Beethoven",
            "By Lennon & McCartney",
            "By Harry Connick, Jr.",
            "By: Strauss (1864-1949)",
        ] {
            assert!(is_by_composer(pos), "by_composer {pos:?}");
        }
        for neg in [
            "By Myself",
            "By and By",
            "By the River",
            "By Heart",
            "By Chance",
            "By Request",
            "By Design",
            "By a Waterfall",
            "By All Means",
            "By Candlelight",
            "By Moonlight",
        ] {
            assert!(!is_by_composer(neg), "not by_composer {neg:?}");
        }

        for noise in [
            "",
            "A",
            "A1",
            "(A1)",
            "42",
            "= 120",
            "RLRL",
            "RLRLL RLRLL",
            "pp",
            "ff",
            "mf",
            "sfz",
            "cresc.",
            "dim.",
            "poco a poco cresc.",
            "rit.",
            "molto rit.",
            "dolce",
            "Yellow",
            "Color Control Patches",
            "tddjlnd.Jd",
            "cid1:1",
            "> e",
            "p > e",
        ] {
            assert!(is_non_metadata_margin_noise(noise), "noise {noise:?}");
        }
        for ok in [
            "CONCEPTION",
            "Nocturne",
            "F. Chopin",
            "BY GEORGE SHEARING",
            "Allegro ma non troppo",
            "Words by Ira Gershwin",
            "White Christmas",
        ] {
            assert!(!is_non_metadata_margin_noise(ok), "not noise {ok:?}");
        }
    }

    #[test]
    fn tag_validators_and_multi_chord_splitters() {
        assert!(validate_ocr_text_for_tag("<harm>", "Cm7(b9)/G"));
        assert!(validate_ocr_text_for_tag("<harm>", "Cmadd9"));
        assert!(validate_ocr_text_for_tag("<harm>", "A-Maj7"));
        assert!(validate_ocr_text_for_tag("<harm>", "CmMaj7"));
        assert!(validate_ocr_text_for_tag("<harm>", "1. B7"));
        assert!(!validate_ocr_text_for_tag("<harm>", "5. B7"));
        assert!(validate_ocr_text_for_tag("<harm>", "Bb 6"));
        assert!(validate_ocr_text_for_tag("<harm>", "N.C."));
        assert!(!validate_ocr_text_for_tag("<harm>", "CONCEPTION"));

        assert!(validate_ocr_text_for_tag("<reh>", "A"));
        assert!(validate_ocr_text_for_tag("<reh>", "[A1]"));
        assert!(validate_ocr_text_for_tag("<reh>", "Guitar Solo"));
        assert!(!validate_ocr_text_for_tag("<reh>", "Cmaj7"));
        assert!(!validate_ocr_text_for_tag("<reh>", "D.C. al Fine"));
        assert!(!validate_ocr_text_for_tag("<reh>", "pp"));

        // Q42 structural <reh> parity (commit 883a508)
        for valid_reh in [
            "1",
            "38",
            "F",
            "P",
            "[F]",
            "(P)",
            "A2",
            "[A2]",
            "C5",
            "A5",
            "C8",
            "C10",
            "C12",
            "[Couplet]",
            "Octave down (altisimo G)",
            "Basic tune:",
            "Decorated:",
            "B-SiBemol",
            "D-romanian Flute",
            "Instr - Brass",
            "1: Dukkha",
            "Repeat + no clef change",
            "Verse A / B",
            "B (Chorus)",
            "C (Addl. verses, basic melody)",
            "I. Little Red Riding Hood",
            "II. The Wolf",
            "III. The Wolf and Red Meet",
            "1st Part",
            "2nd Part",
            "3rd Part",
            "No. 30: diminished 3rd",
            "A.1.2.3",
        ] {
            assert!(
                validate_ocr_text_for_tag("<reh>", valid_reh),
                "expected valid <reh>: {valid_reh:?}"
            );
        }
        for bad_reh in [
            "",
            "   ",
            "</text_span>",
            "@0",
            "(",
            "\u{2019}",
            "...",
            "---",
            "[]",
            "[.]",
            "_____________////________________////______________",
            "[THIS_IS_OVER_16_C]",
            "0",
            "1234567",
            "f",
            "p",
            "f.",
            "p.",
            "[f]",
            "(p)",
            "pp",
            "mf",
            "sfz",
            "a2",
            "a 2",
            "rit.",
            "Solo",
            "C7",
            "Cm7",
            "Bb6",
            "Dm",
            "N.C.",
            "1.",
            "1/4",
            "2nd",
            "x4",
            "To Coda",
            "Allegro",
            "Copyright 1950",
            "// Là su per le montagne, fra boschi e valli d'or,",
            "Was there e'er such a lassie as I?",
            "************** repete",
            "Note: Everyone else plays samba, thirdo sticks to original notes for 16 ba",
            "This is an overly long prose sentence that is not a rehearsal label.",
            "Jeannie",
            "Section 1",
            "score.pdf",
        ] {
            assert!(
                !validate_ocr_text_for_tag("<reh>", bad_reh),
                "expected invalid <reh>: {bad_reh:?}"
            );
        }
        assert!(!validate_ocr_text_for_tag_with_opts(
            "<reh>",
            "   </text_span>  ",
            true
        ));
        assert!(!validate_ocr_text_for_tag_with_opts(
            "<reh>",
            "score.pdf",
            true
        ));
        assert!(validate_ocr_text_for_tag_with_opts(
            "<reh>",
            "[Couplet]",
            true
        ));

        assert!(validate_ocr_text_for_tag(
            "<part_name>",
            "1st Trumpet in Bb"
        ));
        assert!(validate_ocr_text_for_tag("<part_name>", "B-flat Clarinet"));
        assert!(!validate_ocr_text_for_tag("<part_name>", "sempre pp"));
        assert!(!validate_ocr_text_for_tag("<part_name>", "score.musicxml"));

        assert!(validate_ocr_text_for_tag("<tempo>", "♩ = 120"));
        assert!(validate_ocr_text_for_tag("<tempo>", "Mäßig bewegt"));
        assert!(validate_ocr_text_for_tag("<dir>", "2x"));
        assert!(!validate_ocr_text_for_tag("<dir>", "ff"));

        assert!(validate_ocr_text_for_tag("<sys_lyr:1>", "1. Amazing"));
        assert!(validate_ocr_text_for_tag("<sys_lyr>", "bis."));
        assert!(!validate_ocr_text_for_tag("<sys_lyr>", "|pp"));
        assert!(!validate_ocr_text_for_tag("<sys_lyr>", "x00210"));

        assert_eq!(
            split_multi_chord_tokens("1. Cmaj7 Am7 Dm7 G7"),
            Some(vec![
                "Cmaj7".into(),
                "Am7".into(),
                "Dm7".into(),
                "G7".into()
            ])
        );
        assert_eq!(split_multi_chord_tokens("Cmaj7 solo Dm7"), None);
        assert_eq!(
            split_multi_chord_tokens_lenient("Cmaj7 Am7 Dm7 solo"),
            Some(vec!["Cmaj7".into(), "Am7".into(), "Dm7".into()])
        );
    }

    #[test]
    fn extract_page_metadata_handles_contract_scenarios_and_cc0_top_right() {
        // Scenario 1: Conception Real Book + OCR digit confusion
        let input = r#"{
            "mode": "python",
            "prose_regions": [],
            "ocr_detections": [
                { "bbox": [0.102, 0.047, 0.148, 0.081], "text": "86", "conf": 1.0 },
                { "bbox": [0.091, 0.072, 0.250, 0.135], "text": "(MED.SWIN6)", "conf": 0.89 },
                { "bbox": [0.358, 0.061, 0.688, 0.127], "text": "CONCEPTION", "conf": 1.0 },
                { "bbox": [0.758, 0.078, 0.988, 0.109], "text": "BY GEORGE SHEARING", "conf": 0.999 },
                { "bbox": [0.352, 0.907, 0.678, 0.927], "text": "© 1950 (Renewed 1978) SCREEN GEMS-EMI MUSIC INC.", "conf": 0.984 }
            ],
            "system_bands": [[0.145, 0.235], [0.235, 0.325]]
        }"#;
        let res: PythonPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(input).unwrap()).unwrap();
        assert_eq!(res.title.as_deref(), Some("CONCEPTION"));
        assert_eq!(res.composer.as_deref(), Some("BY GEORGE SHEARING"));
        assert_eq!(res.tempo.as_deref(), Some("(MED.SWIN6)"));
        assert_eq!(res.page_number.as_deref(), Some("86"));
        assert_eq!(
            res.copyright.as_deref(),
            Some("© 1950 (Renewed 1978) SCREEN GEMS-EMI MUSIC INC.")
        );
        assert!(res.used_margin_fallback);

        // Scenario 2: Top-right composer credit with (CC0-1.0) NOT dropped as copyright
        let cc0_input = r#"{
            "mode": "python",
            "prose_regions": [],
            "ocr_detections": [
                { "bbox": [0.233, 0.047, 0.767, 0.074], "text": "Autumn Cadence Lead Sheet I", "conf": 0.996 },
                { "bbox": [0.593, 0.095, 0.931, 0.110], "text": "NorthStar Eval-Only Procedural (CC0-1.0)", "conf": 0.989 },
                { "bbox": [0.229, 0.118, 0.354, 0.134], "text": "Medium Swing", "conf": 0.999 },
                { "bbox": [0.341, 0.939, 0.658, 0.952], "text": "CC0 1.0 Universal Public Domain Dedication", "conf": 0.998 }
            ],
            "system_bands": [[0.17, 0.25], [0.44, 0.52]]
        }"#;
        let cc0_res: PythonPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(cc0_input).unwrap()).unwrap();
        assert_eq!(
            cc0_res.title.as_deref(),
            Some("Autumn Cadence Lead Sheet I")
        );
        assert_eq!(
            cc0_res.composer.as_deref(),
            Some("NorthStar Eval-Only Procedural (CC0-1.0)")
        );
        assert_eq!(cc0_res.tempo.as_deref(), Some("Medium Swing"));
        assert_eq!(
            cc0_res.copyright.as_deref(),
            Some("CC0 1.0 Universal Public Domain Dedication")
        );

        // Scenario 3: By Myself stopword title, By George Shearing centered below title, Urtext Edition subtitle
        let by_myself_input = r#"{
            "mode": "browser",
            "prose_regions": [],
            "ocr_detections": [
                { "bbox": [0.35, 0.04, 0.65, 0.08], "text": "By Myself", "conf": 0.99 },
                { "bbox": [0.35, 0.09, 0.65, 0.11], "text": "Urtext Edition", "conf": 0.97 },
                { "bbox": [0.70, 0.10, 0.94, 0.13], "text": "By Strauss", "conf": 0.95 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let bm_res: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(by_myself_input).unwrap()).unwrap();
        assert_eq!(bm_res.title.as_deref(), Some("By Myself"));
        assert_eq!(bm_res.subtitle.as_deref(), Some("Urtext Edition"));
        assert_eq!(bm_res.composer.as_deref(), Some("By Strauss"));

        // Scenario 4: Multi-cue + Trad. arr. + Estonian attribution + Phase 3 bekern fallback
        let multi_input = r#"{
            "mode": "browser",
            "prose_regions": [],
            "ocr_detections": [
                { "bbox": [0.20, 0.09, 0.80, 0.12], "text": "Words: Jane Doe / Music: John Smith / Arr.: Bob", "conf": 0.95 },
                { "bbox": [0.55, 0.125, 0.94, 0.145], "text": "Muusika: Raimond Valgre; Sõnad: Debora Vaarandi", "conf": 0.95 }
            ],
            "bekern_tokens": ["<title>", "Saaremaa", "Valss", "</text_span>", "bar"],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let m_res: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(multi_input).unwrap()).unwrap();
        assert_eq!(m_res.title.as_deref(), Some("Saaremaa Valss"));
        assert_eq!(m_res.lyricist.as_deref(), Some("Words: Jane Doe"));
        assert_eq!(m_res.composer.as_deref(), Some("Music: John Smith"));
        assert_eq!(m_res.arranger.as_deref(), Some("Arr.: Bob"));
        assert_eq!(
            m_res.sources.as_ref().and_then(|s| s.title),
            Some(MetadataSourceKind::Bekern)
        );
    }

    #[test]
    fn merge_page_metadata_skips_uncued_continuation_margin_noise() {
        let pages_json = r#"[
            {
                "title": "Dichterliebe",
                "composer": "Robert Schumann",
                "sources": { "title": "prose_head", "composer": "prose_head" }
            },
            {
                "subtitle": "Noise Header",
                "lyricist": "Page Header Left",
                "arranger": "Arr. by Someone",
                "copyright": "© 2025",
                "sources": {
                    "subtitle": "margin_ocr",
                    "lyricist": "margin_ocr",
                    "arranger": "margin_ocr",
                    "copyright": "margin_ocr"
                }
            }
        ]"#;
        let merged: BrowserPageMetadata =
            serde_json::from_str(&merge_page_metadata_json(pages_json).unwrap()).unwrap();
        assert_eq!(merged.title.as_deref(), Some("Dichterliebe"));
        assert_eq!(merged.composer.as_deref(), Some("Robert Schumann"));
        assert_eq!(merged.subtitle, None);
        assert_eq!(merged.lyricist, None);
        assert_eq!(merged.arranger.as_deref(), Some("Arr. by Someone"));
        assert_eq!(merged.copyright.as_deref(), Some("© 2025"));
    }

    #[test]
    fn inject_metadata_into_musicxml_respects_dtd_xmlns_overwrite_part_name_and_tempo() {
        let xml = concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 4.0 Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">\n",
            "<score-partwise version=\"4.0\" xmlns=\"http://www.musicxml.org/ns/musicxml\">\n",
            "  <work>\n",
            "    <work-title>Untitled</work-title>\n",
            "  </work>\n",
            "  <part-list>\n",
            "    <score-part id=\"P1\">\n",
            "      <part-name>Part 1</part-name>\n",
            "    </score-part>\n",
            "  </part-list>\n",
            "  <part id=\"P1\">\n",
            "    <measure number=\"1\">\n",
            "      <attributes><divisions>1</divisions></attributes>\n",
            "      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>\n",
            "    </measure>\n",
            "  </part>\n",
            "</score-partwise>\n",
        );
        let meta = r#"{
            "title": "Autumn Cadence",
            "subtitle": "Urtext Edition",
            "composer": "By Strauss",
            "copyright": "CC0-1.0",
            "page_number": "1",
            "part_name": "Bb Clarinet",
            "tempo": "Medium Swing"
        }"#;
        let out = inject_metadata_into_musicxml(xml, meta, false).unwrap();
        assert!(out.contains("xmlns=\"http://www.musicxml.org/ns/musicxml\""));
        assert!(out.contains("<work-title>Autumn Cadence</work-title>"));
        assert!(out.contains("<creator type=\"composer\">By Strauss</creator>"));
        assert!(out.contains("<rights>CC0-1.0</rights>"));
        assert!(out.contains("<part-name>Bb Clarinet</part-name>"));
        assert!(out.contains("<words>Medium Swing</words>"));

        // Verify DTD order: <work> < <identification> < <credit> < <part-list> < <part>
        let pos_work = out.find("<work>").unwrap();
        let pos_ident = out.find("<identification>").unwrap();
        let pos_credit = out.find("<credit ").unwrap();
        let pos_part_list = out.find("<part-list>").unwrap();
        let pos_part = out.find("<part ").unwrap();
        assert!(
            pos_work < pos_ident
                && pos_ident < pos_credit
                && pos_credit < pos_part_list
                && pos_part_list < pos_part
        );

        // Verify overwrite=false preserves non-placeholder title & composer, while overwrite=true replaces
        let meta2 = r#"{"title": "New Title", "composer": "Other Composer"}"#;
        let kept = inject_metadata_into_musicxml(&out, meta2, false).unwrap();
        assert!(kept.contains("<work-title>Autumn Cadence</work-title>"));
        assert!(kept.contains("<creator type=\"composer\">By Strauss</creator>"));

        let replaced = inject_metadata_into_musicxml(&out, meta2, true).unwrap();
        assert!(replaced.contains("<work-title>New Title</work-title>"));
        assert!(replaced.contains("<creator type=\"composer\">Other Composer</creator>"));
    }

    #[test]
    fn remaining_contract_scenarios_and_stacked_title_subtitle() {
        // by_and_by_stopword_title_not_composer
        let s4 = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.35, 0.04, 0.65, 0.09], "text": "By and By", "conf": 0.99 },
                { "bbox": [0.70, 0.10, 0.94, 0.13], "text": "C. A. Tindley", "conf": 0.95 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r4: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s4).unwrap()).unwrap();
        assert_eq!(r4.title.as_deref(), Some("By and By"));
        assert_eq!(r4.composer.as_deref(), Some("C. A. Tindley"));
        assert_eq!(r4.subtitle, None);

        // by_george_shearing_centered_below_title
        let s5 = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.30, 0.03, 0.70, 0.075], "text": "CONCEPTION", "conf": 0.99 },
                { "bbox": [0.34, 0.09, 0.66, 0.12], "text": "BY GEORGE SHEARING", "conf": 0.96 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r5: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s5).unwrap()).unwrap();
        assert_eq!(r5.title.as_deref(), Some("CONCEPTION"));
        assert_eq!(r5.composer.as_deref(), Some("BY GEORGE SHEARING"));
        assert_eq!(r5.subtitle, None);
        assert_eq!(r5.lyricist, None);

        // combined_words_and_music_sets_both
        let s6 = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.30, 0.03, 0.70, 0.08], "text": "Night and Day", "conf": 0.98 },
                { "bbox": [0.60, 0.09, 0.94, 0.12], "text": "Words & Music by Cole Porter", "conf": 0.95 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r6: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s6).unwrap()).unwrap();
        assert_eq!(r6.title.as_deref(), Some("Night and Day"));
        assert_eq!(r6.composer.as_deref(), Some("Words & Music by Cole Porter"));
        assert_eq!(r6.lyricist.as_deref(), Some("Words & Music by Cole Porter"));

        // trad_arr_split
        let s8 = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.30, 0.03, 0.70, 0.07], "text": "Greensleeves", "conf": 0.98 },
                { "bbox": [0.68, 0.09, 0.94, 0.12], "text": "Trad. arr. Sammy Nestico", "conf": 0.95 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r8: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s8).unwrap()).unwrap();
        assert_eq!(r8.title.as_deref(), Some("Greensleeves"));
        assert_eq!(r8.composer.as_deref(), Some("Trad."));
        assert_eq!(r8.arranger.as_deref(), Some("arr. Sammy Nestico"));

        // multilingual_estonian_attribution
        let s9 = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.30, 0.03, 0.70, 0.08], "text": "Saaremaa Valss", "conf": 0.98 },
                { "bbox": [0.55, 0.09, 0.94, 0.12], "text": "Muusika: Raimond Valgre; Sõnad: Debora Vaarandi", "conf": 0.95 },
                { "bbox": [0.05, 0.09, 0.35, 0.12], "text": "Seade: T. Kõrvits", "conf": 0.94 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r9: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s9).unwrap()).unwrap();
        assert_eq!(r9.title.as_deref(), Some("Saaremaa Valss"));
        assert_eq!(r9.composer.as_deref(), Some("Muusika: Raimond Valgre"));
        assert_eq!(r9.lyricist.as_deref(), Some("Sõnad: Debora Vaarandi"));
        assert_eq!(r9.arranger.as_deref(), Some("Seade: T. Kõrvits"));

        // non_copyright_lifespan_and_year_titles (ProseLayoutHead Phase 1)
        let s10 = r#"{
            "mode": "python",
            "prose_regions": [
                { "cls": "title", "bbox": [0.25, 0.03, 0.75, 0.08], "conf": 0.96, "text": "1812 Overture" },
                { "cls": "composer", "bbox": [0.65, 0.09, 0.94, 0.12], "conf": 0.95, "text": "P. I. Tchaikovsky (1840-1893)" }
            ],
            "ocr_detections": [],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r10: PythonPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s10).unwrap()).unwrap();
        assert_eq!(r10.title.as_deref(), Some("1812 Overture"));
        assert_eq!(
            r10.composer.as_deref(),
            Some("P. I. Tchaikovsky (1840-1893)")
        );
        assert_eq!(r10.copyright, None);
        assert!(!r10.used_margin_fallback);

        // directives_blocked_in_margin_fallback
        let s11 = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.30, 0.03, 0.70, 0.07], "text": "Big Band Chart", "conf": 0.98 },
                { "bbox": [0.38, 0.08, 0.62, 0.11], "text": "HARMON MUTE", "conf": 0.95 },
                { "bbox": [0.70, 0.09, 0.92, 0.12], "text": "LONG FALL OFF", "conf": 0.95 },
                { "bbox": [0.05, 0.09, 0.25, 0.12], "text": "BIG FILL", "conf": 0.95 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r11: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s11).unwrap()).unwrap();
        assert_eq!(r11.title.as_deref(), Some("Big Band Chart"));
        assert_eq!(r11.subtitle, None);
        assert_eq!(r11.composer, None);
        assert_eq!(r11.lyricist, None);
        assert_eq!(r11.arranger, None);
        assert_eq!(r11.tempo, None);

        // part_and_grade_labels_blocked
        let s12 = r#"{
            "mode": "python",
            "ocr_detections": [
                { "bbox": [0.04, 0.03, 0.22, 0.06], "text": "1st Trumpet in Bb", "conf": 0.96 },
                { "bbox": [0.28, 0.03, 0.72, 0.08], "text": "Real Title", "conf": 0.98 },
                { "bbox": [0.72, 0.09, 0.94, 0.12], "text": "Grade 5+", "conf": 0.95 },
                { "bbox": [0.05, 0.10, 0.28, 0.13], "text": "Duration: c. 3:35", "conf": 0.95 }
            ],
            "system_bands": [[0.18, 0.45]]
        }"#;
        let r12: PythonPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(s12).unwrap()).unwrap();
        assert_eq!(r12.title.as_deref(), Some("Real Title"));
        assert_eq!(r12.part_name.as_deref(), Some("1st Trumpet in Bb"));
        assert_eq!(r12.subtitle, None);
        assert_eq!(r12.composer, None);
        assert_eq!(r12.tempo, None);

        // Stacked Title + Subtitle not merged & bottom copyright wins over top banner
        let stacked = r#"{
            "mode": "python",
            "ocr_detections": [
                { "bbox": [0.10, 0.015, 0.90, 0.035], "text": "Original out of Copyright (1915, G. Schirmer).", "conf": 0.97 },
                { "bbox": [0.369, 0.051, 0.607, 0.073], "text": "II. Aus meinen Tränen sprießen", "conf": 0.993 },
                { "bbox": [0.415, 0.064, 0.560, 0.083], "text": "Dichterliebe, Op. 48", "conf": 0.994 },
                { "bbox": [0.798, 0.041, 0.916, 0.060], "text": "Robert Schumann", "conf": 0.981 },
                { "bbox": [0.30, 0.935, 0.70, 0.955], "text": "CC0 1.0 Universal Public Domain Dedication", "conf": 0.995 }
            ],
            "system_bands": [[0.18, 0.26], [0.46, 0.54]]
        }"#;
        let rs: PythonPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(stacked).unwrap()).unwrap();
        assert_eq!(rs.title.as_deref(), Some("II. Aus meinen Tränen sprießen"));
        assert_eq!(rs.subtitle.as_deref(), Some("Dichterliebe, Op. 48"));
        assert_eq!(rs.composer.as_deref(), Some("Robert Schumann"));
        assert_eq!(
            rs.copyright.as_deref(),
            Some("CC0 1.0 Universal Public Domain Dedication")
        );
    }

    #[test]
    fn helpers_and_musicxml_edge_cases() {
        assert!(part_name_has_transposition_qualifier("Bb Clarinet"));
        assert!(part_name_has_transposition_qualifier("Horn in F"));
        assert!(part_name_has_transposition_qualifier("Alto Saxophone"));
        assert!(!part_name_has_transposition_qualifier("Trumpet in C"));
        assert!(!part_name_has_transposition_qualifier("Flute (Concert)"));
        assert!(!part_name_has_transposition_qualifier("Violin A"));
        assert!(!part_name_has_transposition_qualifier("Violin_in A"));
        assert!(part_name_has_transposition_qualifier("Klarinetten in A"));
        assert!(part_name_has_transposition_qualifier("Klarinetten en Bb"));
        assert!(part_name_has_transposition_qualifier("Violin in A"));
        assert!(part_name_has_transposition_qualifier("in Bb"));

        assert_eq!(
            normalize_part_name_for_cmp("1st B♭ Trumpet!"),
            "1st b♭ trumpet"
        );
        assert!(is_closing_bar_token(Some("bar"), None));
        assert!(!is_closing_bar_token(Some("bar-rest"), None));
        assert!(!is_closing_bar_token(Some("bar"), Some("<bar-mid>")));

        assert_eq!(parse_page_number("Page 12"), Some("12".into()));
        assert_eq!(parse_page_number("- 86 -"), Some("86".into()));
        assert_eq!(parse_page_number("© 1999"), None);

        // MusicXML 3.1 (no xmlns), self-closing <part-name/>, already-present tempo skipped, lyricist_arranger -> arranger
        let xml31 = concat!(
            "<score-partwise version=\"3.1\">\n",
            "  <part-list>\n",
            "    <score-part id=\"P1\">\n",
            "      <part-name/>\n",
            "    </score-part>\n",
            "  </part-list>\n",
            "  <part id=\"P1\">\n",
            "    <measure number=\"1\">\n",
            "      <direction><direction-type><words>Allegro</words></direction-type></direction>\n",
            "    </measure>\n",
            "  </part>\n",
            "</score-partwise>",
        );
        let meta = r#"{
            "title": "Test",
            "lyricist_arranger": "Arr. by Smith",
            "part_name": "Alto Sax",
            "tempo": "Allegro"
        }"#;
        let out = inject_metadata_into_musicxml(xml31, meta, false).unwrap();
        assert!(out.contains("<creator type=\"arranger\">Arr. by Smith</creator>"));
        assert!(out.contains("<part-name>Alto Sax</part-name>"));
        assert_eq!(out.matches("<words>").count(), 1);
    }

    #[test]
    fn inject_metadata_handles_non_ascii_utf8_content_without_panic() {
        let xml = concat!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
            "<!-- Kommentar mit Ümlaut € -->\n",
            "<score-partwise version=\"3.1\">\n",
            "  <work><work-title>Alte Überschrift</work-title></work>\n",
            "  <identification>\n",
            "    <creator type=\"composer\">Frédéric Chopin</creator>\n",
            "    <rights>© 1900 Edition</rights>\n",
            "  </identification>\n",
            "  <part-list>\n",
            "    <score-part id=\"P1\"><part-name>Flöte</part-name></score-part>\n",
            "  </part-list>\n",
            "  <part id=\"P1\">\n",
            "    <measure number=\"1\">\n",
            "      <direction><direction-type><words>Mäßig bewegt</words></direction-type></direction>\n",
            "    </measure>\n",
            "  </part>\n",
            "</score-partwise>",
        );
        let meta = r#"{
            "title": "Mäßig",
            "composer": "Antonín Dvořák",
            "copyright": "© 1947"
        }"#;
        let out = inject_metadata_into_musicxml(xml, meta, true).unwrap();
        assert!(out.contains("<work-title>Mäßig</work-title>"));
        assert!(out.contains("<creator type=\"composer\">Antonín Dvořák</creator>"));
        assert!(out.contains("<rights>© 1947</rights>"));
        assert!(out.contains("<words>Mäßig bewegt</words>"));
    }

    #[test]
    fn check_year_range_around_multibyte_utf8_no_panic() {
        assert!(!is_boilerplate_text("ä123-1900"));
        assert!(!is_boilerplate_text("1850-123ä"));
        assert!(!is_boilerplate_text("ä123–1900"));
        assert!(!is_boilerplate_text("1850—123ä"));
        assert!(is_boilerplate_text("ä 1850-1900"));
    }

    #[test]
    fn inject_metadata_tempo_dedup_reverse_whole_word_boundary() {
        let mk_xml = |existing_words: &str| {
            format!(
                concat!(
                    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
                    "<score-partwise version=\"3.1\">\n",
                    "  <part-list><score-part id=\"P1\"><part-name>P1</part-name></score-part></part-list>\n",
                    "  <part id=\"P1\">\n",
                    "    <measure number=\"1\">\n",
                    "      <direction><direction-type><words>{}</words></direction-type></direction>\n",
                    "    </measure>\n",
                    "  </part>\n",
                    "</score-partwise>"
                ),
                existing_words
            )
        };

        // Existing <words>Allegro</words> suppresses injecting "Allegro ma non troppo".
        let out_allegro = inject_metadata_into_musicxml(
            &mk_xml("Allegro"),
            r#"{"tempo": "Allegro ma non troppo"}"#,
            false,
        )
        .unwrap();
        assert_eq!(out_allegro.matches("<words>").count(), 1);
        assert!(!out_allegro.contains("Allegro ma non troppo"));

        // Existing <words>rit</words> must NOT match "With spirit" on substring alone.
        let out_rit =
            inject_metadata_into_musicxml(&mk_xml("rit"), r#"{"tempo": "With spirit"}"#, false)
                .unwrap();
        assert_eq!(out_rit.matches("<words>").count(), 2);
        assert!(out_rit.contains("<words>With spirit</words>"));

        // Existing <words>With spirit</words> must NOT match "rit" on substring alone.
        let out_spirit =
            inject_metadata_into_musicxml(&mk_xml("With spirit"), r#"{"tempo": "rit"}"#, false)
                .unwrap();
        assert_eq!(out_spirit.matches("<words>").count(), 2);
        assert!(out_spirit.contains("<words>rit</words>"));
    }

    #[test]
    fn find_attr_cues_maps_end_offsets_across_multibyte_utf8() {
        let s = "Sõnad ja viis: Jaan Tamm, Arr. by Mari";
        let cues = find_attr_cues(s);
        assert_eq!(cues.len(), 2, "expected 2 cues, got {cues:?}");
        assert_eq!(cues[0], (0, AttrRole::ComposerAndLyricist));
        assert!(s.is_char_boundary(cues[1].0));
        assert_eq!(&s[cues[1].0..], "Arr. by Mari");
        assert_eq!(cues[1].1, AttrRole::Arranger);

        // Ensure `ß -> ss` expansion before a cue does not cause overlap false positive
        let s2 = "Straße words by Max";
        let cues2 = find_attr_cues(s2);
        assert_eq!(cues2.len(), 1);
        assert!(s2.is_char_boundary(cues2[0].0));
        assert_eq!(&s2[cues2[0].0..], "words by Max");
    }

    #[test]
    fn wave3_ocr_metadata_cc_top_right_tempo_prose_and_top_left_section_headers() {
        // 1. Top-right composer/lyricist credits with CC0 tags & trailing text/punctuation
        //    are preserved in both Phase 1 (composer) and Phase 2b (margin_ocr), while
        //    bare CC0 and strong boilerplate remain blocked.
        let cc_phase1 = r#"{
            "mode": "python",
            "prose_regions": [
                { "cls": "composer", "bbox": [0.60, 0.06, 0.94, 0.10], "conf": 0.96, "text": "NorthStar Eval (CC0-1.0)." },
                { "cls": "lyricist_arranger", "bbox": [0.60, 0.11, 0.94, 0.14], "conf": 0.95, "text": "Words by Jane Doe CC-BY-4.0" }
            ],
            "ocr_detections": [],
            "system_bands": [[0.20, 0.45]]
        }"#;
        let r_p1: PythonPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(cc_phase1).unwrap()).unwrap();
        assert_eq!(r_p1.composer.as_deref(), Some("NorthStar Eval (CC0-1.0)."));
        assert_eq!(
            r_p1.lyricist.as_deref(),
            Some("Words by Jane Doe CC-BY-4.0")
        );

        let cc_phase2 = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.30, 0.04, 0.70, 0.08], "text": "My Piece", "conf": 0.99 },
                { "bbox": [0.46, 0.09, 0.60, 0.11], "text": "Eval Composer (CC0-1.0) / 2026", "conf": 0.96 }
            ],
            "system_bands": [[0.20, 0.45]]
        }"#;
        let r_p2: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(cc_phase2).unwrap()).unwrap();
        assert_eq!(
            r_p2.composer.as_deref(),
            Some("Eval Composer (CC0-1.0) / 2026")
        );

        // 2. tempo_prose rejects attribution cues, by_composer, and trad/anon
        let tempo_attr = r#"{
            "mode": "python",
            "prose_regions": [
                { "cls": "tempo_prose", "bbox": [0.08, 0.10, 0.35, 0.13], "conf": 0.95, "text": "By George Shearing" },
                { "cls": "tempo_prose", "bbox": [0.08, 0.14, 0.35, 0.17], "conf": 0.95, "text": "Words by Ira Gershwin" },
                { "cls": "tempo_prose", "bbox": [0.08, 0.18, 0.35, 0.21], "conf": 0.95, "text": "Traditional" },
                { "cls": "tempo_prose", "bbox": [0.08, 0.22, 0.35, 0.25], "conf": 0.95, "text": "Allegro moderato" }
            ],
            "ocr_detections": [],
            "system_bands": [[0.28, 0.50]]
        }"#;
        let r_tp: PythonPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(tempo_attr).unwrap()).unwrap();
        assert_eq!(r_tp.tempo.as_deref(), Some("Allegro moderato"));

        // 3. Top-left section headers are filtered before assigning lyricist
        for sec in [
            "Chorus",
            "Intro",
            "Verse 1",
            "Bridge",
            "Guitar Solo",
            "Coda",
            "Menuetto",
            "Verse 2:",
        ] {
            let tl_sec = serde_json::json!({
                "mode": "browser",
                "ocr_detections": [
                    { "bbox": [0.30, 0.04, 0.70, 0.08], "text": "Song Title", "conf": 0.99 },
                    { "bbox": [0.65, 0.09, 0.94, 0.12], "text": "Jane Composer", "conf": 0.96 },
                    { "bbox": [0.06, 0.10, 0.24, 0.13], "text": sec, "conf": 0.95 }
                ],
                "system_bands": [[0.20, 0.45]]
            })
            .to_string();
            let r_sec: BrowserPageMetadata =
                serde_json::from_str(&extract_page_metadata_json(&tl_sec).unwrap()).unwrap();
            assert_eq!(
                r_sec.lyricist, None,
                "section header {sec:?} must not become lyricist"
            );
        }

        // Genuine top-left lyricist name still passes
        let tl_lyr = r#"{
            "mode": "browser",
            "ocr_detections": [
                { "bbox": [0.30, 0.04, 0.70, 0.08], "text": "Song Title", "conf": 0.99 },
                { "bbox": [0.65, 0.09, 0.94, 0.12], "text": "George Gershwin", "conf": 0.96 },
                { "bbox": [0.06, 0.10, 0.26, 0.13], "text": "Ira Gershwin", "conf": 0.95 }
            ],
            "system_bands": [[0.20, 0.45]]
        }"#;
        let r_lyr: BrowserPageMetadata =
            serde_json::from_str(&extract_page_metadata_json(tl_lyr).unwrap()).unwrap();
        assert_eq!(r_lyr.lyricist.as_deref(), Some("Ira Gershwin"));
    }
}
