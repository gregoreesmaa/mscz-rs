#![cfg(feature = "bekern")]

use std::collections::BTreeSet;
use std::path::Path;

use mscz::decode::decode_bekern_unmerged_lenient;
use serde::Deserialize;

#[derive(Deserialize)]
struct Ontology {
    v3_vocab_size: usize,
    v4_vocab_size: usize,
    tokens: Vec<OntologyToken>,
}

#[derive(Deserialize)]
struct OntologyToken {
    token: String,
    layer: i32,
    role: String,
    dialects: Vec<String>,
    v3_id: Option<usize>,
    v4_id: Option<usize>,
}

/// Control / prompt-only tokens that are stripped before decode or never emitted
/// as standalone musical events.
const EXEMPT_CONTROL_TOKENS: &[&str] =
    &["<pad>", "<bos>", "<eos>", "<prev_state>", "</prev_state>"];

/// Legacy unparameterized `v3` TAB tokens superseded by `str-1..6` / `fret-0..24`
/// (pruned in `v4` via `V4_PRUNED_LEGACY_TOKENS`).
const EXEMPT_V3_LEGACY_TOKENS: &[&str] = &["str", "fret"];

/// Explicit, code-reviewed ledger of `v4` tokens not yet decoded by `mscz-rs`.
/// Any newly added `v4` token or regression will fail this test unless explicitly
/// decoded cleanly (0 skipped tokens) or reviewed here.
const EXPECTED_V4_UNSUPPORTED_LEDGER: &[&str] = &[
    "</acc-reg>",
    "</harp-pedal-change>",
    "</tuning-custom>",
    "<acc-reg>",
    "<edit-bracket>",
    "<edit-paren>",
    "<fb-close>",
    "<fb-open>",
    "<harp-pedal-change>",
    "<incipit-start>",
    "<incipit-stop>",
    "<tuning-custom>",
    "acc-chord-7",
    "acc-chord-aug",
    "acc-chord-dim",
    "acc-chord-maj",
    "acc-chord-min",
    "acc-counterbass",
    "acc-reg-bass",
    "acc-reg-free",
    "acc-reg-high",
    "acc-reg-low",
    "acc-reg-mid-1",
    "acc-reg-mid-2",
    "acc-reg-mid-3",
    "aleatoric-box-close",
    "aleatoric-box-open",
    "aleatoric-line-arrow",
    "aleatoric-line-stop",
    "aleatoric-line-wavy",
    "art-rip",
    "barre-half-close",
    "barre-half-open",
    "beater-brush",
    "beater-hand",
    "beater-hard",
    "beater-med",
    "beater-snare",
    "beater-soft",
    "beater-timp",
    "beater-tri",
    "beater-wood",
    "dur-line-close",
    "dur-line-open",
    "fb-#",
    "fb-##",
    "fb-0",
    "fb-1",
    "fb-10",
    "fb-11",
    "fb-12",
    "fb-13",
    "fb-2",
    "fb-3",
    "fb-4",
    "fb-5",
    "fb-6",
    "fb-7",
    "fb-8",
    "fb-9",
    "fb-b",
    "fb-backslash",
    "fb-bb",
    "fb-bracket-close",
    "fb-bracket-open",
    "fb-ext-start",
    "fb-ext-stop",
    "fb-nat",
    "fb-paren-close",
    "fb-paren-open",
    "fb-plus",
    "fb-row",
    "fb-slash",
    "fret-x",
    "harm-pinch",
    "harm-tap",
    "harp-A",
    "harp-B",
    "harp-C",
    "harp-D",
    "harp-E",
    "harp-F",
    "harp-G",
    "jazz-turn",
    "mensur-C-rev",
    "mensur-C-rev-slash",
    "mensur-O-slash",
    "mensur-O-slash-dot",
    "orn-chord-slash",
    "orn-haydn",
    "orn-hook-after",
    "orn-hook-before",
    "orn-prall-long",
    "orn-prall-mordent",
    "orn-trill-prefix-dn",
    "orn-trill-prefix-up",
    "orn-turn-slash",
    "orn-turn-vert",
    "perc-scrape-in",
    "perc-scrape-out",
    "perc-scrape-rim",
    "perc-swirl",
    "perc-zone-center",
    "perc-zone-edge",
    "perc-zone-normal",
    "pluck-c",
    "slide-in-above",
    "slide-in-below",
    "slide-out-down",
    "slide-out-up",
    "tech-golpe",
    "tech-pop",
    "tech-slap",
    "tech-tap",
    "vibrato-close",
    "vibrato-open",
    "vibrato-wide-close",
    "vibrato-wide-open",
    "voice-line-close",
    "voice-line-open",
    "whammy-close",
    "whammy-dip",
    "whammy-dive",
    "whammy-open",
    "xstaff-stem-span",
];

fn wrap_token_for_decode(tok: &str, role: &str) -> String {
    match role {
        "schema" => format!("{tok} clef-G-2 key+0 time-4-4 whole C 4 bar"),
        "special" => {
            if tok == "<sys>" {
                "<schema:full> clef-G-2 key+0 time-4-4 whole C 4 bar <sys> clef-G-2 key+0 time-4-4 whole D 4 bar".to_string()
            } else {
                format!("{tok} <schema:full> clef-G-2 key+0 time-4-4 whole C 4 bar")
            }
        }
        "pitch_step" => format!("<schema:full> clef-G-2 key+0 time-4-4 quarter {tok} 4 half C 4 quarter C 4 bar"),
        "pitch_octave" => format!("<schema:full> clef-G-2 key+0 time-4-4 quarter C {tok} half C 4 quarter C 4 bar"),
        "duration" => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} C 4 bar"),
        "rest" => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} quarter whole C 4 bar"),
        "bar_rest" => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} bar"),
        "dot" => format!("<schema:full> clef-G-2 key+0 time-4-4 half C 4 {tok} quarter C 4 bar"),
        "alter" | "microtone" => {
            format!("<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 {tok} half C 4 quarter C 4 bar")
        }
        "chord_marker" => {
            format!("<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 {tok} quarter E 4 half C 4 quarter C 4 bar")
        }
        "grace" => {
            if tok.starts_with("grace-after") {
                format!("<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 {tok} 16th D 4 half C 4 quarter C 4 bar")
            } else {
                format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} 16th D 4 whole C 4 bar")
            }
        }
        "tie" => match tok {
            "tie-start" | "tie-stop" => {
                "<schema:full> clef-G-2 key+0 time-4-4 whole C 4 tie-start bar whole C 4 tie-stop bar".to_string()
            }
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 {tok} bar"),
        },
        "slur" => match tok {
            "slur-start" | "slur-stop" => {
                "<schema:full> clef-G-2 key+0 time-4-4 half C 4 slur-start half D 4 slur-stop bar".to_string()
            }
            t if t.starts_with("slur-") && t.ends_with("-open") => {
                let ch = t.strip_prefix("slur-").unwrap().strip_suffix("-open").unwrap();
                format!("<schema:full> clef-G-2 key+0 time-4-4 half C 4 {t} half D 4 slur-{ch}-close bar")
            }
            t if t.starts_with("slur-") && t.ends_with("-close") => {
                let ch = t.strip_prefix("slur-").unwrap().strip_suffix("-close").unwrap();
                format!("<schema:full> clef-G-2 key+0 time-4-4 half C 4 slur-{ch}-open half D 4 {t} bar")
            }
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 half C 4 {tok} half D 4 bar"),
        },
        "hairpin" => match tok {
            "hairpin-stop" => {
                "<schema:full> clef-G-2 key+0 time-4-4 hairpin-cresc-start half C 4 hairpin-stop half D 4 bar".to_string()
            }
            t if t.starts_with("hairpin-") && t.ends_with("-close") => {
                let ch = t.strip_prefix("hairpin-").unwrap().strip_suffix("-close").unwrap();
                format!("<schema:full> clef-G-2 key+0 time-4-4 hairpin-{ch}-cresc half C 4 {t} half D 4 bar")
            }
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar"),
        },
        "clef" => {
            if matches!(tok, "clef-cue" | "clef-after-barline") {
                format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} clef-F-4 whole C 4 bar")
            } else {
                format!("<schema:full> {tok} key+0 time-4-4 whole C 4 bar")
            }
        }
        "key_signature" => match tok {
            "key-custom-open" | "key-custom-close" => {
                "<schema:full> clef-G-2 key-custom-open F a1 key-custom-close time-4-4 whole C 4 bar".to_string()
            }
            _ => format!("<schema:full> clef-G-2 {tok} time-4-4 whole C 4 bar"),
        },
        "time_signature" => match tok {
            "time-open" => "<schema:full> clef-G-2 key+0 time-open 3 time-slash 4 time-close whole C 4 bar".to_string(),
            _ => format!("<schema:full> clef-G-2 key+0 {tok} whole C 4 bar"),
        },
        "time_modifier" => format!("<schema:full> clef-G-2 key+0 {tok} time-4-4 whole C 4 bar"),
        "time_expr" => match tok {
            "time-open" | "time-close" | "time-slash" => {
                "<schema:full> clef-G-2 key+0 time-open 3 time-slash 4 time-close whole C 4 bar".to_string()
            }
            "time-plus" => {
                "<schema:full> clef-G-2 key+0 time-open 3 time-plus 2 time-slash 8 time-close whole C 4 bar".to_string()
            }
            _ => format!("<schema:full> clef-G-2 key+0 {tok} whole C 4 bar"),
        },
        "barline" => {
            if tok == "bar-repeat-left" {
                format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar")
            } else if tok == "<bar-mid>" {
                "<schema:full> clef-G-2 key+0 time-4-4 half C 4 <bar-mid> bar-dashed half D 4 bar".to_string()
            } else {
                format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 {tok}")
            }
        }
        "voice" => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar"),
        "staff_lines" | "tab_tuning" => match tok {
            "<tuning-custom>" | "</tuning-custom>" => {
                "<schema:full> <part> <staff-def> <tuning-custom> E 2 A 2 </tuning-custom> clef-G-2 key+0 time-4-4 whole C 4 bar".to_string()
            }
            _ => format!("<schema:full> <part> <staff-def> {tok} clef-G-2 key+0 time-4-4 whole C 4 bar"),
        },
        "tuplet" => match tok {
            "tuplet-stop" => "<schema:full> clef-G-2 key+0 time-4-4 tuplet-start-3-2 quarter C 4 quarter D 4 quarter E 4 tuplet-stop half F 4 bar".to_string(),
            "tup-open" | "tup-close" => "<schema:full> clef-G-2 key+0 time-4-4 tup-open 3 : 2 quarter C 4 quarter D 4 quarter E 4 tup-close half F 4 bar".to_string(),
            "tup-norm" | "tup-span-open" | "tup-span-close" | "tup-bracket-no" | "tup-curved" | "tup-show-both" | "tup-show-none" => {
                format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 {tok} bar")
            }
            t if t.starts_with("tuplet-start-") => format!("<schema:full> clef-G-2 key+0 time-4-4 {t} quarter C 4 quarter D 4 quarter E 4 tuplet-stop half F 4 bar"),
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar"),
        },
        "tuplet_or_ratio_colon" => {
            "<schema:full> clef-G-2 key+0 time-4-4 tup-open 3 : 2 quarter C 4 quarter D 4 quarter E 4 tup-close half F 4 bar".to_string()
        }
        "numeric_argument" => {
            if tok.starts_with('+') || tok.starts_with('-') || tok == "0" {
                format!("<schema:full> <part> <staff-def> clef-G-2 <transpose> {tok} 0 key+0 time-4-4 whole C 4 bar")
            } else {
                format!("<schema:full> clef-G-2 key+0 time-4-4 tup-open {tok} : 2 quarter C 4 quarter D 4 quarter E 4 tup-close half F 4 bar")
            }
        }
        "text_span_open" => format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 {tok} @0 </text_span> bar"),
        "text_span_close" => "<schema:full> clef-G-2 key+0 time-4-4 whole C 4 <dir> @0 </text_span> bar".to_string(),
        "layer3_anchor" | "layer3_verse" | "layer3_lyric_marker" => {
            format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 <sys_lyr> @0 v=1 lyr-beg {tok} </text_span> bar")
        }
        "percussion" => {
            if tok == "unpitched" {
                "<schema:full> clef-G-2 key+0 time-4-4 unpitched whole C 4 bar".to_string()
            } else {
                format!("<schema:full> clef-G-2 key+0 time-4-4 unpitched whole C 4 {tok} bar")
            }
        }
        "structure" => match tok {
            "<staff>" => "<schema:full> clef-G-2 clef-F-4 key+0 time-4-4 whole C 4 <staff> whole C 3 bar".to_string(),
            "<group>" | "brace" | "bracket" | "barline" | "square" | "line" | "group-none" => {
                let sym = if tok == "<group>" { "bracket" } else { tok };
                format!("<schema:full> <group> {sym} <part> <staff-def> clef-G-2 key+0 time-4-4 whole C 4 bar")
            }
            "<transpose>" => "<schema:full> <part> <staff-def> clef-G-2 <transpose> -1 -2 key+0 time-4-4 whole C 4 bar".to_string(),
            "<partial_bar>" => "<schema:full> clef-G-2 key+0 time-4-4 quarter C 4 <partial_bar>".to_string(),
            "<cadenza-start>" | "<cadenza-stop>" => {
                "<schema:full> clef-G-2 key+0 time-4-4 <cadenza-start> whole C 4 <cadenza-stop> bar".to_string()
            }
            "<kicks-open>" | "<kicks-close>" => {
                "<schema:full> clef-G-2 key+0 time-4-4 <kicks-open> whole C 4 <kicks-close> bar".to_string()
            }
            "<incipit-start>" | "<incipit-stop>" => {
                "<schema:full> <incipit-start> clef-G-2 key+0 time-4-4 whole C 4 bar <incipit-stop> clef-G-2 key+0 time-4-4 whole C 4 bar".to_string()
            }
            "<ossia-start>" | "<ossia-stop>" => {
                "<schema:full> clef-G-2 key+0 time-4-4 <ossia-start> whole C 4 <ossia-stop> bar".to_string()
            }
            _ => format!("<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar"),
        },
        "repeat_or_slash" => match tok {
            "<multirest>" => "<schema:full> clef-G-2 key+0 time-4-4 <multirest> multirest-4 bar-rest bar".to_string(),
            "rep-count" => "<schema:full> clef-G-2 key+0 time-4-4 rep-count 4 whole C 4 bar".to_string(),
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar"),
        },
        "volta" => match tok {
            "volta-open" | "volta-comma" | "volta-close" | "volta-dash" => {
                "<schema:full> clef-G-2 key+0 time-4-4 volta-open 1 volta-dash 2 volta-comma 3 volta-close whole C 4 bar".to_string()
            }
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar"),
        },
        "tempo_eq" => match tok {
            "<tempo-eq>" | "</tempo-eq>" => {
                "<schema:full> clef-G-2 key+0 time-4-4 <tempo-eq> quarter eq-equals 1 2 0 </tempo-eq> whole C 4 bar".to_string()
            }
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 <tempo-eq> quarter {tok} 1 2 0 </tempo-eq> whole C 4 bar"),
        },
        "fret_grid" => format!("<schema:full> clef-G-2 key+0 time-4-4 <fret-grid> {tok} </fret-grid> whole C 4 bar"),
        "harp_pedal" => {
            if tok == "<harp-pedal>" {
                "<schema:full> clef-G-2 key+0 time-4-4 <harp-pedal> harp-nat harp-flat harp-nat harp-nat harp-sharp harp-nat harp-nat whole C 4 bar".to_string()
            } else if matches!(tok, "harp-flat" | "harp-nat" | "harp-sharp") {
                format!("<schema:full> clef-G-2 key+0 time-4-4 <harp-pedal> {tok} harp-nat harp-nat harp-nat harp-nat harp-nat harp-nat whole C 4 bar")
            } else {
                format!("<schema:full> clef-G-2 key+0 time-4-4 <harp-pedal-change> {tok} </harp-pedal-change> whole C 4 bar")
            }
        }
        "accordion" => {
            if tok == "<acc-reg>" || tok == "</acc-reg>" || tok.starts_with("acc-reg-") {
                format!("<schema:full> clef-G-2 key+0 time-4-4 <acc-reg> {tok} </acc-reg> whole C 4 bar")
            } else {
                format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 {tok} bar")
            }
        }
        "figured_bass" => format!("<schema:full> clef-G-2 key+0 time-4-4 <fb-open> {tok} <fb-close> whole C 4 bar"),
        "spanner" => match tok {
            "arp-up" | "arp-down" | "arp-non" | "arp-non-top" | "arp-non-bot" | "arp-xstaff" | "xstaff-stem-span"
            | "trill-line-open" | "trill-line-close" | "gliss-open" | "gliss-close" => {
                format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 {tok} bar")
            }
            _ => format!("<schema:full> clef-G-2 key+0 time-4-4 {tok} whole C 4 bar"),
        },
        _ => format!("<schema:full> clef-G-2 key+0 time-4-4 whole C 4 {tok} bar"),
    }
}

#[test]
fn ontology_v3_and_v4_exhaustiveness_gate() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let ontology_path = manifest_dir.join("../sheet-music-converter/ontology/bekern_ontology.json");
    if !ontology_path.exists() {
        eprintln!(
            "Skipping ontology_exhaustiveness (standalone checkout; missing {})",
            ontology_path.display()
        );
        return;
    }

    let raw = std::fs::read_to_string(&ontology_path).expect("read bekern_ontology.json");
    let ont: Ontology = serde_json::from_str(&raw).expect("parse bekern_ontology.json");

    let exempt_control: BTreeSet<&str> = EXEMPT_CONTROL_TOKENS.iter().copied().collect();
    let exempt_v3_legacy: BTreeSet<&str> = EXEMPT_V3_LEGACY_TOKENS.iter().copied().collect();

    let v3_tokens: Vec<&OntologyToken> = ont
        .tokens
        .iter()
        .filter(|t| t.dialects.iter().any(|d| d == "v3"))
        .collect();
    assert_eq!(
        v3_tokens.len(),
        ont.v3_vocab_size,
        "v3 token count mismatch in ontology JSON"
    );
    let v3_ids: BTreeSet<usize> = v3_tokens.iter().filter_map(|t| t.v3_id).collect();
    assert_eq!(
        v3_ids.len(),
        ont.v3_vocab_size,
        "v3_id must be unique and contiguous"
    );
    assert_eq!(*v3_ids.iter().max().unwrap(), ont.v3_vocab_size - 1);

    let mut v3_failures: Vec<String> = Vec::new();
    for entry in &v3_tokens {
        if exempt_control.contains(entry.token.as_str())
            || exempt_v3_legacy.contains(entry.token.as_str())
        {
            continue;
        }
        let stream = wrap_token_for_decode(&entry.token, &entry.role);
        match decode_bekern_unmerged_lenient(&stream) {
            Ok((_score, warnings)) => {
                if warnings.skipped_tokens != 0 {
                    v3_failures.push(format!(
                        "{} (role={}, layer={}): skipped_tokens={} in {:?}",
                        entry.token, entry.role, entry.layer, warnings.skipped_tokens, stream
                    ));
                }
            }
            Err(err) => {
                v3_failures.push(format!(
                    "{} (role={}, layer={}): decode error {} in {:?}",
                    entry.token, entry.role, entry.layer, err, stream
                ));
            }
        }
    }

    assert!(
        v3_failures.is_empty(),
        "Non-exempt v3 tokens failed clean decode ({}):\n{}",
        v3_failures.len(),
        v3_failures.join("\n")
    );

    // Track exact v4 coverage ledger so no silent regressions occur when tokens are added.
    let v4_tokens: Vec<&OntologyToken> = ont
        .tokens
        .iter()
        .filter(|t| t.dialects.iter().any(|d| d == "v4"))
        .collect();
    assert_eq!(
        v4_tokens.len(),
        ont.v4_vocab_size,
        "v4 token count mismatch in ontology JSON"
    );
    let v4_ids: BTreeSet<usize> = v4_tokens.iter().filter_map(|t| t.v4_id).collect();
    assert_eq!(
        v4_ids.len(),
        ont.v4_vocab_size,
        "v4_id must be unique and contiguous"
    );
    assert_eq!(*v4_ids.iter().max().unwrap(), ont.v4_vocab_size - 1);

    let mut v4_skipped: BTreeSet<String> = BTreeSet::new();
    for entry in &v4_tokens {
        if exempt_control.contains(entry.token.as_str()) {
            continue;
        }
        let stream = wrap_token_for_decode(&entry.token, &entry.role);
        match decode_bekern_unmerged_lenient(&stream) {
            Ok((_score, warnings)) => {
                if warnings.skipped_tokens != 0 {
                    v4_skipped.insert(entry.token.clone());
                }
            }
            Err(_) => {
                v4_skipped.insert(entry.token.clone());
            }
        }
    }

    let expected_v4_skipped: BTreeSet<String> = EXPECTED_V4_UNSUPPORTED_LEDGER
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let unexpected_regressions: Vec<&String> =
        v4_skipped.difference(&expected_v4_skipped).collect();
    let newly_supported: Vec<&String> = expected_v4_skipped.difference(&v4_skipped).collect();
    assert!(
        unexpected_regressions.is_empty() && newly_supported.is_empty(),
        "v4 coverage ledger drifted!\nUnexpectedly skipped/failed tokens ({}): {:?}\nNewly supported tokens to graduate from EXPECTED_V4_UNSUPPORTED_LEDGER ({}): {:?}",
        unexpected_regressions.len(),
        unexpected_regressions,
        newly_supported.len(),
        newly_supported
    );
}
