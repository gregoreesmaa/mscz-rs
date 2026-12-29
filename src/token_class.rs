//! Unified `bekern+` (v1/v2/v3/v4/v5) token classification helpers.
//!
//! Pure `std` Rust (WASM-safe, zero external crates). Consolidates token
//! predicates and the 29-bit `CLS_*` bitmask table shared across
//! `bekern_fsa`, `bekern_sanitize`, `worker_compile_fallback`, and `wasm`.

use crate::v5_canon::{is_harm_v5_token, is_tempo_v5_token};

// ---------------------------------------------------------------------------
// FSA token class bitmask constants (matches `bekern_fsa.ts`)
// ---------------------------------------------------------------------------

pub const CLS_SPECIAL: u32 = 1 << 0;
pub const CLS_EOS: u32 = 1 << 1;
pub const CLS_SYS: u32 = 1 << 2;
pub const CLS_HEADER: u32 = 1 << 3;
pub const CLS_BAR_CLOSE: u32 = 1 << 4;
pub const CLS_BAR_LEFT: u32 = 1 << 5;
pub const CLS_VOICE: u32 = 1 << 6;
pub const CLS_TUPLET_START: u32 = 1 << 7;
pub const CLS_TUPLET_STOP: u32 = 1 << 8;
pub const CLS_DYN_HAIR: u32 = 1 << 9;
pub const CLS_GRACE: u32 = 1 << 10;
pub const CLS_CHORD: u32 = 1 << 11;
pub const CLS_DUR: u32 = 1 << 12;
pub const CLS_REST: u32 = 1 << 13;
pub const CLS_BAR_REST: u32 = 1 << 14;
pub const CLS_STEP: u32 = 1 << 15;
pub const CLS_OCT: u32 = 1 << 16;
pub const CLS_ALTER: u32 = 1 << 17;
pub const CLS_DOT: u32 = 1 << 18;
pub const CLS_MOD: u32 = 1 << 19;
pub const CLS_TIE: u32 = 1 << 20;
pub const CLS_TIME_KW: u32 = 1 << 21;
pub const CLS_TUPLET_KW: u32 = 1 << 22;
pub const CLS_SLASH: u32 = 1 << 23;
pub const CLS_DIGIT: u32 = 1 << 24;
pub const CLS_MULTIREST: u32 = 1 << 25;
pub const CLS_TUP_OPEN: u32 = 1 << 26;
pub const CLS_TUP_CLOSE: u32 = 1 << 27;
pub const CLS_STAFF: u32 = 1 << 28;

pub const LAYER3_CLOSE_TAG: &str = "</text_span>";

// ---------------------------------------------------------------------------
// Core musical & structural token predicates
// ---------------------------------------------------------------------------

#[inline]
pub fn is_special_token(tok: &str) -> bool {
    matches!(tok, "<pad>" | "<bos>")
}

#[inline]
pub fn is_eos_token(tok: &str) -> bool {
    tok == "<eos>"
}

#[inline]
pub fn is_sys_sep(tok: &str) -> bool {
    matches!(tok, "<sys>" | "<page>")
}

#[inline]
pub fn is_schema_token(tok: &str) -> bool {
    tok.starts_with("<schema:") && tok.ends_with('>')
}

/// Valid `bekern+` duration token (`maxima` .. `256th`).
#[inline]
pub fn is_duration_token(tok: &str) -> bool {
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

/// Valid grace note prefix token.
#[inline]
pub fn is_grace_token(tok: &str) -> bool {
    matches!(
        tok,
        "grace" | "grace-slash" | "grace-after" | "grace-after-slash"
    )
}

/// Valid diatonic pitch step (`A`..`G`).
#[inline]
pub fn is_step_token(tok: &str) -> bool {
    matches!(tok, "A" | "B" | "C" | "D" | "E" | "F" | "G")
}

/// Valid octave token (`-1` or `0`..`9`).
#[inline]
pub fn is_octave_token(tok: &str) -> bool {
    matches!(
        tok,
        "-1" | "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9"
    )
}

/// Single ASCII decimal digit (`0`..`9`).
#[inline]
pub fn is_digit_token(tok: &str) -> bool {
    tok.len() == 1 && tok.as_bytes()[0].is_ascii_digit()
}

/// Valid denominator first digit in compositional `time <N> / <D>`.
#[inline]
pub fn is_time_den_digit(tok: &str) -> bool {
    matches!(tok, "1" | "2" | "3" | "4" | "6" | "8")
}

/// Unsigned decimal integer in `1..=24` (`"1"`..`"24"`).
#[inline]
pub fn is_uint_1_to_24(tok: &str) -> bool {
    if tok.is_empty() || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if tok.starts_with('0') {
        return false;
    }
    tok.parse::<u32>().is_ok_and(|n| (1..=24).contains(&n))
}

/// Atomic multi-digit tuplet integer `"10"`..`"24"`.
#[inline]
pub fn is_tup_atomic_multi(tok: &str) -> bool {
    if tok.len() != 2 || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    tok.parse::<u32>().is_ok_and(|n| (10..=24).contains(&n))
}

/// Positive integer in `1..=128` without leading zero (`isValidTupRatioInt`).
#[inline]
pub fn is_valid_tup_ratio_int(tok: &str) -> bool {
    if tok.is_empty() || tok.starts_with('0') || !tok.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    tok.parse::<u32>().is_ok_and(|n| (1..=128).contains(&n))
}

/// Signed ASCII integer matching `/^[+-]?\d+$/`.
#[inline]
pub fn is_signed_int_token(tok: &str) -> bool {
    let rest = tok.strip_prefix(['+', '-']).unwrap_or(tok);
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

/// Valid `<transpose>` argument token (`-2`, `+1`, `0`, or symbolic `diat-*` / `chrom-*` / `trans-*`).
#[inline]
pub fn is_transpose_arg(tok: &str) -> bool {
    is_signed_int_token(tok)
        || tok
            .strip_prefix("diat-")
            .or_else(|| tok.strip_prefix("chrom-"))
            .or_else(|| tok.strip_prefix("trans-"))
            .is_some_and(is_signed_int_token)
}

/// Valid capo marker (`capo` or `capo-1`..`capo-24`).
#[inline]
pub fn is_capo_token(tok: &str) -> bool {
    tok == "capo"
        || tok
            .strip_prefix("capo-")
            .and_then(|r| {
                if r.starts_with('0') {
                    None
                } else {
                    r.parse::<u32>().ok()
                }
            })
            .is_some_and(|n| (1..=24).contains(&n))
}

/// Valid key signature token (`key+0`, `key-2`, `key1`, `key-atonal`, `key-hidden`).
#[inline]
pub fn is_key_token(tok: &str) -> bool {
    if matches!(tok, "key-atonal" | "key-hidden") {
        return true;
    }
    let Some(rest) = tok.strip_prefix("key") else {
        return false;
    };
    is_signed_int_token(rest)
}

/// Valid clef token (`clef-G-2`, `clef-F-4-8vb`, `clef-p-1`, `clef-none`, `clef-hidden`, etc.).
#[inline]
pub fn is_clef_token(tok: &str) -> bool {
    if matches!(tok, "clef-none" | "clef-hidden") {
        return true;
    }
    let Some(rest) = tok.strip_prefix("clef-") else {
        return false;
    };
    let mut parts = rest.split('-');
    let Some(sign) = parts.next() else {
        return false;
    };
    let Some(line) = parts.next() else {
        return false;
    };
    let oct = parts.next();
    if parts.next().is_some() {
        return false;
    }
    if sign != "TAB" && (sign.len() != 1 || !sign.is_ascii()) {
        return false;
    }
    if line.is_empty() || !line.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if let Some(o) = oct {
        if !matches!(o, "8vb" | "8va" | "15ma" | "15mb") {
            return false;
        }
    }
    true
}

/// Valid time signature token (`time-4-4`, `time-common`, `time-cut`, `time-senza-misura`, `time-hidden`).
#[inline]
pub fn is_time_token(tok: &str) -> bool {
    if matches!(
        tok,
        "time-common" | "time-cut" | "time-senza-misura" | "time-hidden"
    ) {
        return true;
    }
    let Some(rest) = tok.strip_prefix("time-") else {
        return false;
    };
    let Some((num_s, den_s)) = rest.split_once('-') else {
        return false;
    };
    if den_s.contains('-') {
        return false;
    }
    if num_s.is_empty()
        || den_s.is_empty()
        || !num_s.bytes().all(|b| b.is_ascii_digit())
        || !den_s.bytes().all(|b| b.is_ascii_digit())
    {
        return false;
    }
    let num = num_s.parse::<u32>().ok().unwrap_or(0);
    let den = den_s.parse::<u32>().ok().unwrap_or(0);
    num > 0 && den > 0
}

/// Exact closing barline token set (`BAR_CLOSE_SET` in `bekern_fsa.ts`).
#[inline]
pub fn is_bar_close_token(tok: &str) -> bool {
    matches!(
        tok,
        "bar"
            | "bar-light-heavy"
            | "bar-repeat-right"
            | "bar-double"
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

/// Barline separator predicate matching `wasm.rs::is_bar_token`.
///
/// Returns `true` for `"bar"` and any `"bar-*"` token except `"bar-rest"`,
/// `"bar-rest-hidden"`, and `"bar-repeat-left"`.
#[inline]
pub fn is_bar_token(tok: &str) -> bool {
    tok == "bar"
        || (tok.starts_with("bar-")
            && tok != "bar-rest"
            && tok != "bar-rest-hidden"
            && tok != "bar-repeat-left")
}

/// Valid staff-group symbol covering all 6 canonical group symbols.
#[inline]
pub fn is_group_symbol(tok: &str) -> bool {
    matches!(
        tok,
        "brace" | "bracket" | "barline" | "square" | "line" | "group-none"
    )
}

/// Lenient staff-group symbol check also accepting legacy `"none"`.
#[inline]
pub fn is_group_symbol_or_none(tok: &str) -> bool {
    is_group_symbol(tok) || tok == "none"
}

/// Parse 1-based voice number from `voice-N` (returns `0` if invalid).
#[inline]
pub fn parse_voice_num(tok: &str) -> u32 {
    let Some(rest) = tok.strip_prefix("voice-") else {
        return 0;
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return 0;
    }
    rest.parse::<u32>().ok().filter(|&n| n >= 1).unwrap_or(0)
}

#[inline]
pub fn is_voice_token(tok: &str) -> bool {
    parse_voice_num(tok) > 0
}

#[inline]
pub fn is_valid_tuplet_start(tok: &str) -> bool {
    crate::decode_guards::parse_compact_tuplet_prefix(tok).is_some()
}

/// Header-start token predicate (parity with `wasm.rs::is_header_start`,
/// plus `key-atonal`/`key-hidden`, `<group-stop>`, `<staff-ossia>`).
#[inline]
pub fn is_header_start(tok: &str) -> bool {
    is_clef_token(tok)
        || is_key_token(tok)
        || is_time_token(tok)
        || tok == "time-open"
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
                | "<staff-ossia>"
                | "<transpose>"
        )
}

/// Open tag for a Layer-3 lyric span (`<sys_lyr>` or `<sys_lyr:...>`).
#[inline]
pub fn is_lyric_open_tag(tok: &str) -> bool {
    tok == "<sys_lyr>" || (tok.starts_with("<sys_lyr:") && tok.ends_with('>'))
}

/// Open tag for any Layer-3 text span (`BF_TEXT_OPEN_SET` + `<sys_lyr:...>`).
#[inline]
pub fn is_layer3_open_tag(tok: &str) -> bool {
    is_lyric_open_tag(tok)
        || matches!(
            tok,
            "<harm>" | "<tempo>" | "<dir>" | "<reh>" | "<fb>" | "<part_name>" | "<numeral>"
        )
}

#[inline]
pub fn is_alter_token(tok: &str) -> bool {
    matches!(
        tok,
        "a-2"
            | "a-1"
            | "a1"
            | "a2"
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
    )
}

#[inline]
pub fn is_tie_token(tok: &str) -> bool {
    matches!(tok, "tie-start" | "tie-stop")
}

#[inline]
pub fn is_dyn_token(tok: &str) -> bool {
    matches!(
        tok,
        "dyn-pp"
            | "dyn-p"
            | "dyn-mp"
            | "dyn-mf"
            | "dyn-f"
            | "dyn-ff"
            | "dyn-ppp"
            | "dyn-fff"
            | "dyn-pppp"
            | "dyn-ffff"
            | "dyn-ppppp"
            | "dyn-fffff"
            | "dyn-fp"
            | "dyn-ffp"
            | "dyn-sf"
            | "dyn-sfz"
            | "dyn-sfp"
            | "dyn-sfpp"
            | "dyn-fz"
            | "dyn-rf"
            | "dyn-rfz"
            | "dyn-sffz"
            | "dyn-pf"
            | "dyn-n"
            | "dyn-sp"
            | "dyn-spp"
            | "dyn-sff"
    )
}

#[inline]
pub fn is_hairpin_token(tok: &str) -> bool {
    matches!(
        tok,
        "hairpin-cresc-start"
            | "hairpin-dim-start"
            | "hairpin-stop"
            | "hairpin-niente"
            | "hairpin-in"
            | "hairpin-out"
            | "hairpin-dashed"
            | "hairpin-dotted"
            | "hairpin-cresc-line"
            | "hairpin-dim-line"
    )
}

#[inline]
pub fn is_ottava_token(tok: &str) -> bool {
    matches!(tok, "ottava-8va" | "ottava-8vb" | "ottava-stop")
}

#[inline]
pub fn is_volta_token(tok: &str) -> bool {
    matches!(
        tok,
        "volta-1"
            | "volta-2"
            | "volta-3"
            | "volta-4"
            | "volta-5"
            | "volta-6"
            | "volta-7"
            | "volta-8"
            | "volta-stop"
            | "volta-discontinue"
    )
}

#[inline]
pub fn is_v4_header_mod(tok: &str) -> bool {
    matches!(
        tok,
        "<caut>"
            | "clef-cue"
            | "clef-after-barline"
            | "key-cancel"
            | "key-custom-open"
            | "time-open"
            | "time-single"
            | "time-denom-note"
            | "time-denom-dotted-note"
            | "time-rel-paren"
            | "time-rel-bracket"
            | "time-rel-equals"
            | "time-rel-slash"
            | "square"
            | "line"
            | "group-none"
            | "<staff-ossia>"
            | "lines-7"
            | "lines-8"
            | "<tuning-custom>"
            | "</tuning-custom>"
            | "<incipit-start>"
            | "<incipit-stop>"
            | "mensur-O"
            | "mensur-O-dot"
            | "mensur-C-dot"
            | "mensur-O-slash"
            | "mensur-C-rev"
            | "mensur-C-rev-slash"
            | "mensur-O-slash-dot"
    )
}

#[inline]
pub fn is_custom_key_extra_acc(tok: &str) -> bool {
    matches!(
        tok,
        "a0" | "q#"
            | "qb"
            | "3q#"
            | "3qb"
            | "acc-ficta"
            | "acc-edit"
            | "acc-caut"
            | "acc-paren"
            | "acc-bracket"
    )
}

#[inline]
pub fn is_tuning_custom_extra_acc(tok: &str) -> bool {
    matches!(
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
    )
}

#[inline]
pub fn is_tempo_eq_op(tok: &str) -> bool {
    matches!(
        tok,
        "eq-equals"
            | "eq-approx"
            | "eq-range"
            | "feel-swing"
            | "feel-straight"
            | "feel-double-time"
            | "feel-half-time"
    )
}

#[inline]
pub fn is_harp_pedal_slot(tok: &str) -> bool {
    matches!(tok, "harp-flat" | "harp-nat" | "harp-sharp")
}

#[inline]
pub fn is_harp_pedal_change_note(tok: &str) -> bool {
    matches!(
        tok,
        "harp-A" | "harp-B" | "harp-C" | "harp-D" | "harp-E" | "harp-F" | "harp-G"
    )
}

#[inline]
pub fn is_harp_pedal_change_body(tok: &str) -> bool {
    is_harp_pedal_change_note(tok) || is_harp_pedal_slot(tok)
}

#[inline]
pub fn is_acc_reg_body(tok: &str) -> bool {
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

#[inline]
pub fn is_fb_strict_body(tok: &str) -> bool {
    if let Some(rest) = tok.strip_prefix("fb-") {
        if let Ok(n) = rest.parse::<u32>() {
            if n <= 13 && (!rest.starts_with('0') || rest == "0") {
                return true;
            }
        }
    }
    matches!(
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
    )
}

#[inline]
pub fn is_fb_body(tok: &str) -> bool {
    is_fb_strict_body(tok)
        || matches!(
            tok,
            "<edit-bracket>" | "<edit-paren>" | "fb-ext-start" | "fb-ext-stop"
        )
}

#[inline]
pub fn is_fret_grid_body(tok: &str) -> bool {
    matches!(
        tok,
        "fg-open"
            | "fg-mute"
            | "fg-dot"
            | "fg-barre-open"
            | "fg-barre-close"
            | "fg-first"
            | "fret-x"
    )
}

#[inline]
pub fn is_fret_grid_token(tok: &str) -> bool {
    is_fret_grid_body(tok)
        || is_digit_token(tok)
        || is_uint_1_to_24(tok)
        || tok.starts_with("fret-")
        || tok.starts_with("str-")
        || tok.starts_with("pstr-")
        || tok.starts_with("fing-")
}

#[inline]
pub fn is_tuning_custom_body_token(tok: &str) -> bool {
    is_step_token(tok)
        || is_alter_token(tok)
        || is_octave_token(tok)
        || is_digit_token(tok)
        || is_uint_1_to_24(tok)
        || is_tuning_custom_extra_acc(tok)
        || is_pstr_or_str_1_to_8(tok)
}

#[inline]
fn is_pstr_or_str_1_to_8(tok: &str) -> bool {
    let rest = tok
        .strip_prefix("pstr-")
        .or_else(|| tok.strip_prefix("str-"));
    rest.is_some_and(|r| r.len() == 1 && (b'1'..=b'8').contains(&r.as_bytes()[0]))
}

#[inline]
pub fn is_v4_boundary_dir(tok: &str) -> bool {
    is_fb_strict_body(tok)
        || is_acc_reg_body(tok)
        || is_harp_pedal_change_note(tok)
        || matches!(
            tok,
            "<group-stop>"
                | "brep-1"
                | "brep-2"
                | "brep-stop"
                | "mrep-3"
                | "mrep-8"
                | "mrep-stop"
                | "rep-count"
                | "<slash-rhythm-start>"
                | "slash-except-voice"
                | "brep-except-voice"
                | "volta-open"
                | "volta-comma"
                | "volta-dash"
                | "volta-close"
                | "<bar-mid>"
                | "<cadenza-start>"
                | "<cadenza-stop>"
                | "<ossia-start>"
                | "<ossia-stop>"
                | "<staff-split>"
                | "<staff-merge>"
                | "staff-div-up"
                | "staff-div-down"
                | "staff-div-updown"
                | "<fret-grid>"
                | "</fret-grid>"
                | "fg-open"
                | "fg-mute"
                | "fg-dot"
                | "fg-barre-open"
                | "fg-barre-close"
                | "fg-first"
                | "<tempo-eq>"
                | "eq-equals"
                | "eq-approx"
                | "eq-range"
                | "feel-swing"
                | "feel-straight"
                | "feel-double-time"
                | "feel-half-time"
                | "<kicks-open>"
                | "<kicks-close>"
                | "beam-span-open"
                | "beam-span-close"
                | "tup-span-open"
                | "tup-span-close"
                | "tup-norm"
                | "tup-bracket-no"
                | "tup-curved"
                | "tup-show-both"
                | "tup-show-none"
                | "dashes-open"
                | "dashes-close"
                | "<textline-open>"
                | "<textline-close>"
                | "tempo-span-open"
                | "tempo-span-close"
                | "bracket-open-up"
                | "bracket-open-down"
                | "bracket-close-up"
                | "bracket-close-down"
                | "pedal-line-start"
                | "pedal-line-change"
                | "pedal-line-stop"
                | "pedal-half"
                | "pedal-line-half"
                | "pedal-bounce"
                | "fb-ext-start"
                | "fb-ext-stop"
                | "<fb-open>"
                | "<fb-close>"
                | "<acc-reg>"
                | "</acc-reg>"
                | "pvoice-H"
                | "pvoice-N"
                | "pvoice-plain"
                | "pvoice-stop"
                | "reh-box"
                | "reh-circle"
                | "reh-bracket"
                | "palm-mute-open"
                | "palm-mute-close"
                | "let-ring-open"
                | "let-ring-close"
                | "capo"
                | "barre-open"
                | "barre-close"
                | "<harp-pedal>"
                | "harp-flat"
                | "harp-nat"
                | "harp-sharp"
                | "<harp-pedal-change>"
                | "</harp-pedal-change>"
                | "cluster-sq"
                | "cluster-rd"
                | "cluster-open"
                | "cluster-close"
                | "custos"
                | "lig-open"
                | "lig-close"
                | "colored-start"
                | "colored-stop"
                | "nav-dc-al-fine"
                | "nav-dc-al-coda"
                | "nav-ds-al-fine"
                | "nav-ds-al-coda"
                | "nav-to-coda"
                | "segno-double"
                | "coda-double"
                | "nav-dss-al-fine"
                | "nav-dss-al-coda"
                | "nav-to-double-coda"
                | "perc-damp"
                | "perc-damp-all"
                | "tuning-bass-4"
                | "tuning-bass-5"
                | "tuning-dropd"
                | "tuning-ukulele"
                | "tuning-banjo-5"
        )
}

#[inline]
pub fn is_mod_token(tok: &str) -> bool {
    matches!(
        tok,
        "slur-start"
            | "slur-stop"
            | "slur-in"
            | "slur-out"
            | "slur-dotted"
            | "slur-dashed"
            | "stacc"
            | "accent"
            | "tenuto"
            | "fermata"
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
            | "art-espressivo"
            | "art-scoop"
            | "art-plop"
            | "art-doit"
            | "art-falloff"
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
            | "jazz-flip"
            | "jazz-smear"
            | "jazz-bend"
            | "breath-tick"
            | "tremolo-unmeasured"
            | "tremolo-4"
            | "tremolo-buzz"
            | "tremolo-2n-1"
            | "tremolo-2n-2"
            | "tremolo-2n-3"
            | "tremolo-2n-4"
            | "tremolo-2n-unmeasured"
            | "slide-open"
            | "slide-close"
            | "tie-lv"
            | "tie-dashed"
            | "tie-dotted"
            | "tie-repeat"
            | "tie-in"
            | "tie-out"
            | "fermata-inv"
            | "fermata-angled"
            | "fermata-square"
            | "fermata-angled-inv"
            | "fermata-square-inv"
            | "nh-paren"
            | "nh-filled"
            | "nh-hollow"
            | "nh-slashed"
            | "nh-circled"
            | "nh-cross"
            | "nh-inv-triangle"
            | "nh-cluster"
            | "nh-none"
            | "acc-bracket"
            | "acc-ficta"
            | "acc-edit"
            | "stem-none"
            | "stem-sprech"
            | "stem-double"
            | "beam-break-1"
            | "beam-break-2"
            | "beam-feather-accel"
            | "beam-feather-rit"
            | "tech-stopped"
            | "tech-open"
            | "tech-half-muted"
            | "tech-harmon-closed"
            | "tech-harmon-open"
            | "tech-harmon-half"
            | "tech-snap-pizz"
            | "tech-thumb"
            | "tech-open-string"
            | "harm-natural"
            | "harm-artificial"
            | "harm-touching"
            | "fing-0"
            | "fing-sub"
            | "fing-alt"
            | "tech-heel"
            | "tech-toe"
            | "tech-double-tongue"
            | "tech-triple-tongue"
            | "arp-non-top"
            | "arp-non-bot"
            | "arp-xstaff"
            | "xstaff-stem-span"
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
            | "pstr-1"
            | "pstr-2"
            | "pstr-3"
            | "pstr-4"
            | "pstr-5"
            | "pstr-6"
            | "pstr-7"
            | "pstr-8"
            | "str-7"
            | "str-8"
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
            | "orn-turn-slash"
            | "orn-trill-prefix-up"
            | "orn-trill-prefix-dn"
            | "orn-prall-mordent"
            | "orn-prall-long"
            | "orn-chord-slash"
            | "orn-hook-before"
            | "orn-hook-after"
            | "jazz-turn"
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
            | "stick-R"
            | "stick-L"
            | "stick-B"
            | "stick-K"
            | "perc-rimshot"
            | "perc-choke"
            | "perc-flam"
            | "perc-drag"
            | "perc-bell"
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
            | "cue"
            | "xstaff-up"
            | "xstaff-down"
    )
}

#[inline]
pub fn is_dangling_note_prefix(tok: &str) -> bool {
    matches!(
        tok,
        "chord"
            | "<chord>"
            | "grace"
            | "grace-slash"
            | "grace-after"
            | "grace-after-slash"
            | "unpitched"
            | "rest"
            | "rest-hidden"
            | "tup-open"
    )
}

#[inline]
pub fn is_boundary_stop(tok: &str) -> bool {
    tok == "<staff>"
        || tok == "<sys>"
        || tok == "<page>"
        || tok == "<partial_bar>"
        || is_bar_close_token(tok)
}

#[inline]
pub fn is_full_header_token(tok: &str) -> bool {
    matches!(
        tok,
        "<schema:full>"
            | "<schema:v1>"
            | "<schema:v2a>"
            | "<score_meta>"
            | "<group>"
            | "<group-stop>"
            | "<part>"
            | "<staff-def>"
            | "<staff-ossia>"
            | "<transpose>"
    )
}

#[inline]
pub fn is_full_header_extra_token(tok: &str) -> bool {
    matches!(
        tok,
        "brace"
            | "bracket"
            | "barline"
            | "square"
            | "line"
            | "group-none"
            | "none"
            | "<staff-hidden>"
            | "<staff-split>"
            | "<staff-merge>"
    )
}

#[inline]
pub fn is_staff_lines_token(tok: &str) -> bool {
    tok.strip_prefix("lines-")
        .is_some_and(|r| !r.is_empty() && r.bytes().all(|b| b.is_ascii_digit()))
}

#[inline]
pub fn is_v5_harm_token(tok: &str) -> bool {
    is_harm_v5_token(tok)
}

#[inline]
pub fn is_v5_tempo_token(tok: &str) -> bool {
    is_tempo_v5_token(tok)
}

/// Mirror of `bekern_fsa.ts::classifyBekernToken`.
pub fn classify_bekern_token(tok: &str) -> u32 {
    if is_special_token(tok) {
        return CLS_SPECIAL;
    }
    if is_eos_token(tok) {
        return CLS_EOS;
    }
    if tok == "<sys>" {
        return CLS_SYS;
    }
    if is_clef_token(tok) || is_key_token(tok) || is_time_token(tok) || is_v4_header_mod(tok) {
        return CLS_HEADER;
    }
    if tok == "time" {
        return CLS_TIME_KW;
    }
    if is_bar_close_token(tok) {
        return CLS_BAR_CLOSE;
    }
    if tok == "bar-repeat-left" {
        return CLS_BAR_LEFT;
    }
    if is_voice_token(tok) {
        return CLS_VOICE;
    }
    if is_valid_tuplet_start(tok) {
        return CLS_TUPLET_START;
    }
    if tok == "tuplet-start" {
        return CLS_TUPLET_KW;
    }
    if tok == "tuplet-stop" {
        return CLS_TUPLET_STOP;
    }
    if tok == "tup-open" {
        return CLS_TUP_OPEN;
    }
    if tok == "tup-close" {
        return CLS_TUP_CLOSE;
    }
    if tok == "<staff>" {
        return CLS_STAFF;
    }
    if is_ottava_token(tok) || is_volta_token(tok) || is_v4_boundary_dir(tok) {
        return CLS_DYN_HAIR;
    }
    if tok == "/" {
        return CLS_SLASH;
    }
    if tok == "multi-rest" {
        return CLS_MULTIREST;
    }
    if is_dyn_token(tok) || is_hairpin_token(tok) {
        return CLS_DYN_HAIR;
    }
    if is_grace_token(tok) {
        return CLS_GRACE;
    }
    if tok == "chord" {
        return CLS_CHORD;
    }
    if is_duration_token(tok) {
        return CLS_DUR;
    }
    if tok == "rest" || tok == "rest-hidden" {
        return CLS_REST;
    }
    if tok == "bar-rest" || tok == "bar-rest-hidden" {
        return CLS_BAR_REST;
    }
    if is_step_token(tok) {
        return CLS_STEP;
    }
    if is_octave_token(tok) {
        return if is_digit_token(tok) {
            CLS_OCT | CLS_DIGIT
        } else {
            CLS_OCT
        };
    }
    if is_alter_token(tok) {
        return CLS_ALTER;
    }
    if tok == "dot" {
        return CLS_DOT;
    }
    if is_mod_token(tok) {
        return CLS_MOD;
    }
    if is_tie_token(tok) {
        return CLS_TIE;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_token_classification() {
        for valid in [
            "key+0",
            "key+1",
            "key-1",
            "key-5",
            "key0",
            "key12",
            "key-atonal",
            "key-hidden",
        ] {
            assert!(is_key_token(valid), "expected valid key: {valid}");
        }
        for invalid in [
            "",
            "key",
            "key+",
            "key-",
            "key+abc",
            "key+-1",
            "key-other",
            "clef-G-2",
        ] {
            assert!(!is_key_token(invalid), "expected invalid key: {invalid}");
        }
    }

    #[test]
    fn clef_token_classification() {
        for valid in [
            "clef-G-2",
            "clef-F-4",
            "clef-C-3",
            "clef-G-2-8vb",
            "clef-F-4-8va",
            "clef-F-4-15mb",
            "clef-G-2-15ma",
            "clef-p-1",
            "clef-p-2",
            "clef-none",
            "clef-hidden",
        ] {
            assert!(is_clef_token(valid), "expected valid clef: {valid}");
        }
        for invalid in [
            "clef-G",
            "clef-GG-2",
            "clef-G-x",
            "clef-G-2-16va",
            "clef-G-2-3-4",
            "clef-cue",
            "clef-after-barline",
            "G-2",
        ] {
            assert!(!is_clef_token(invalid), "expected invalid clef: {invalid}");
        }
    }

    #[test]
    fn time_token_classification() {
        for valid in [
            "time-4-4",
            "time-3-4",
            "time-6-8",
            "time-12-8",
            "time-common",
            "time-cut",
            "time-senza-misura",
            "time-hidden",
        ] {
            assert!(is_time_token(valid), "expected valid time: {valid}");
        }
        for invalid in [
            "time-0-4",
            "time-4-0",
            "time-a-4",
            "time-4",
            "time-4-4-2",
            "time",
            "time-open",
            "time-plus",
        ] {
            assert!(!is_time_token(invalid), "expected invalid time: {invalid}");
        }
    }

    #[test]
    fn bar_and_group_symbol_classification() {
        for bar in [
            "bar",
            "bar-light-heavy",
            "bar-repeat-right",
            "bar-double",
            "bar-repeat-both",
            "bar-dashed",
            "bar-dotted",
            "bar-none",
            "bar-tick",
            "bar-short",
            "bar-heavy",
            "bar-heavy-light",
            "bar-heavy-heavy",
            "bar-mensurstrich",
        ] {
            assert!(is_bar_close_token(bar), "expected bar close: {bar}");
            assert!(is_bar_token(bar), "expected bar token: {bar}");
        }
        for non_bar in ["bar-rest", "bar-rest-hidden", "bar-repeat-left", "quarter"] {
            assert!(!is_bar_close_token(non_bar));
            assert!(!is_bar_token(non_bar));
        }

        // All 6 group symbols
        for sym in [
            "brace",
            "bracket",
            "barline",
            "square",
            "line",
            "group-none",
        ] {
            assert!(is_group_symbol(sym), "expected group symbol: {sym}");
            assert!(is_group_symbol_or_none(sym));
        }
        assert!(!is_group_symbol("none"));
        assert!(is_group_symbol_or_none("none"));
        assert!(!is_group_symbol("other"));
    }

    #[test]
    fn header_transpose_capo_step_duration_and_layer3() {
        for h in [
            "<schema:full>",
            "<schema:v1>",
            "<schema:v2a>",
            "<score_meta>",
            "<group>",
            "<group-stop>",
            "<part>",
            "<part_name>",
            "<staff-def>",
            "<staff-ossia>",
            "<transpose>",
            "clef-G-2",
            "key+1",
            "key-atonal",
            "time-4-4",
            "time-open",
        ] {
            assert!(is_header_start(h), "expected header start: {h}");
        }
        assert!(!is_header_start("quarter"));
        assert!(!is_header_start("time"));
        assert!(!is_header_start("clef-cue"));
        assert!(!is_header_start("clef-after-barline"));
        assert!(!is_header_start("time-single"));
        assert!(!is_header_start("time-slash"));
        assert!(!is_header_start("time-rel-equals"));

        for targ in ["-2", "+2", "0", "12", "diat-0", "chrom--1", "trans-0"] {
            assert!(is_transpose_arg(targ), "expected transpose arg: {targ}");
        }
        for bad in ["quarter", "bar", "diat-", ""] {
            assert!(!is_transpose_arg(bad), "expected non-transpose arg: {bad}");
        }

        assert!(is_capo_token("capo"));
        assert!(is_capo_token("capo-1"));
        assert!(is_capo_token("capo-24"));
        assert!(!is_capo_token("capo-0"));
        assert!(!is_capo_token("capo-25"));
        assert!(!is_capo_token("capo-x"));

        for step in ["A", "B", "C", "D", "E", "F", "G"] {
            assert!(is_step_token(step));
        }
        assert!(!is_step_token("H"));
        assert!(!is_step_token("a"));

        for dur in [
            "maxima", "longa", "breve", "whole", "half", "quarter", "eighth", "16th", "32nd",
            "64th", "128th", "256th",
        ] {
            assert!(is_duration_token(dur));
        }
        assert!(!is_duration_token("512th"));

        for open in [
            "<sys_lyr>",
            "<sys_lyr:0>",
            "<sys_lyr:v2>",
            "<harm>",
            "<tempo>",
            "<dir>",
            "<reh>",
            "<fb>",
            "<part_name>",
            "<numeral>",
        ] {
            assert!(is_layer3_open_tag(open), "expected L3 open tag: {open}");
        }
        assert!(!is_layer3_open_tag("</text_span>"));
        assert!(!is_layer3_open_tag("<harm-open>"));
        assert!(!is_layer3_open_tag("<sys_lyr"));
    }

    #[test]
    fn classify_bekern_token_parity_and_v5_delegation() {
        assert_eq!(classify_bekern_token("<pad>"), CLS_SPECIAL);
        assert_eq!(classify_bekern_token("<bos>"), CLS_SPECIAL);
        assert_eq!(classify_bekern_token("<eos>"), CLS_EOS);
        assert_eq!(classify_bekern_token("<sys>"), CLS_SYS);
        assert_eq!(classify_bekern_token("clef-G-2-8vb"), CLS_HEADER);
        assert_eq!(classify_bekern_token("key-atonal"), CLS_HEADER);
        assert_eq!(classify_bekern_token("time-senza-misura"), CLS_HEADER);
        assert_eq!(classify_bekern_token("time"), CLS_TIME_KW);
        assert_eq!(classify_bekern_token("bar-mensurstrich"), CLS_BAR_CLOSE);
        assert_eq!(classify_bekern_token("bar-repeat-left"), CLS_BAR_LEFT);
        assert_eq!(classify_bekern_token("voice-3"), CLS_VOICE);
        assert_eq!(classify_bekern_token("voice-0"), 0);
        assert_eq!(classify_bekern_token("tuplet-start-3-2"), CLS_TUPLET_START);
        assert_eq!(classify_bekern_token("tuplet-start-0-2"), 0);
        assert_eq!(classify_bekern_token("tuplet-start"), CLS_TUPLET_KW);
        assert_eq!(classify_bekern_token("tuplet-stop"), CLS_TUPLET_STOP);
        assert_eq!(classify_bekern_token("tup-open"), CLS_TUP_OPEN);
        assert_eq!(classify_bekern_token("tup-close"), CLS_TUP_CLOSE);
        assert_eq!(classify_bekern_token("<staff>"), CLS_STAFF);
        assert_eq!(classify_bekern_token("/"), CLS_SLASH);
        assert_eq!(classify_bekern_token("multi-rest"), CLS_MULTIREST);
        assert_eq!(classify_bekern_token("dyn-sfpp"), CLS_DYN_HAIR);
        assert_eq!(classify_bekern_token("ottava-8va"), CLS_DYN_HAIR);
        assert_eq!(classify_bekern_token("volta-8"), CLS_DYN_HAIR);
        assert_eq!(classify_bekern_token("grace-after-slash"), CLS_GRACE);
        assert_eq!(classify_bekern_token("chord"), CLS_CHORD);
        assert_eq!(classify_bekern_token("256th"), CLS_DUR);
        assert_eq!(classify_bekern_token("rest-hidden"), CLS_REST);
        assert_eq!(classify_bekern_token("bar-rest"), CLS_BAR_REST);
        assert_eq!(classify_bekern_token("bar-rest-hidden"), CLS_BAR_REST);
        assert_eq!(classify_bekern_token("stem-double"), CLS_MOD);
        assert_eq!(classify_bekern_token("time-denom-dotted-note"), CLS_HEADER);
        assert!(is_mod_token("stem-double"));
        assert!(is_v4_header_mod("time-denom-dotted-note"));
        assert_eq!(classify_bekern_token("C"), CLS_STEP);
        assert_eq!(classify_bekern_token("-1"), CLS_OCT);
        assert_eq!(classify_bekern_token("4"), CLS_OCT | CLS_DIGIT);
        assert_eq!(classify_bekern_token("a0#"), CLS_ALTER);
        assert_eq!(classify_bekern_token("dot"), CLS_DOT);
        assert_eq!(classify_bekern_token("art-detached-legato"), CLS_MOD);
        assert_eq!(classify_bekern_token("tie-start"), CLS_TIE);
        assert_eq!(classify_bekern_token("unknown-tok"), 0);

        assert!(is_v5_harm_token("<harm-open>"));
        assert!(is_v5_harm_token("harm-qual-maj"));
        assert!(!is_v5_harm_token("harm-natural"));
        assert!(is_v5_tempo_token("<tempo-open>"));
        assert!(is_v5_tempo_token("tempo-allegro"));
        assert!(!is_v5_tempo_token("tempo-span-open"));
    }

    #[test]
    fn is_clef_token_accepts_tab_sign() {
        assert!(is_clef_token("clef-TAB-2"));
        assert!(is_clef_token("clef-TAB-4"));
        assert!(is_clef_token("clef-TAB-5"));
        assert!(is_clef_token("clef-TAB-6"));
        assert!(is_clef_token("clef-G-2"));
        assert!(is_clef_token("clef-F-4-8vb"));
        assert!(!is_clef_token("clef-FOO-2"));
        assert!(!is_clef_token("clef-TAB"));
    }

    #[test]
    fn is_valid_tuplet_start_and_classify_accept_compact_forms_only() {
        for tok in [
            "tuplet-start-3-2",
            "tuplet-start-3:2",
            "tuplet-start-3/2",
            "tup-open-5-4",
            "tup-open-5:4",
            "tup-open-3/2",
            "tup-7-4",
            "tup-7:4",
            "tup-3/2",
        ] {
            assert!(is_valid_tuplet_start(tok), "expected valid: {tok}");
            assert_eq!(classify_bekern_token(tok), CLS_TUPLET_START, "tok={tok}");
        }

        assert!(!is_valid_tuplet_start("tuplet-start"));
        assert_eq!(classify_bekern_token("tuplet-start"), CLS_TUPLET_KW);
        assert!(!is_valid_tuplet_start("tup-open"));
        assert_eq!(classify_bekern_token("tup-open"), CLS_TUP_OPEN);
        assert!(!is_valid_tuplet_start("tup-close"));
        assert_eq!(classify_bekern_token("tup-close"), CLS_TUP_CLOSE);

        for invalid in [
            "tuplet-start-0-2",
            "tuplet-start-3:0",
            "tuplet-start-bad",
            "tuplet-start-1:2-3",
            "tup-open-0:2",
            "tup-open-3:0",
            "tup-open-bad",
            "tup-0-2",
            "tup-3:0",
            "tup-3:2:1",
            "tup-norm",
            "tup-span-open",
        ] {
            assert!(!is_valid_tuplet_start(invalid), "expected invalid: {invalid}");
        }
        for unknown in [
            "tuplet-start-0-2",
            "tuplet-start-3:0",
            "tuplet-start-bad",
            "tuplet-start-1:2-3",
            "tup-open-0:2",
            "tup-open-3:0",
            "tup-open-bad",
            "tup-0-2",
            "tup-3:0",
            "tup-3:2:1",
        ] {
            assert_eq!(classify_bekern_token(unknown), 0, "tok={unknown}");
        }
    }
}
