#![cfg(feature = "bekern")]

use mscz::bekern::{to_bekern_v4, to_bekern_v5};
use mscz::decode::{decode_bekern, decode_bekern_unmerged, decode_bekern_unmerged_lenient};
use mscz::musicxml_import::{bekern_events, staff_headers};
use mscz::v5_canon::{
    canonicalize_harmony_to_v5, canonicalize_tempo_items_v5, harm_v5_canonical_tokens,
    parse_harm_v5_tokens, parse_tempo_v5_tokens, TempoV5Routing,
};
use mscz::{
    has_errors, pack_mscz, parse_score, to_mscx, to_musicxml, validate_mscz, validate_musicxml,
    LossTable,
};

#[test]
fn v5_real_book_and_unicode_chords_canonicalize_losslessly() {
    let cases: &[(&str, &[&str])] = &[
        ("A-7", &["harm-root-A", "harm-qual-min", "harm-ext-7"]),
        ("E-", &["harm-root-E", "harm-qual-min"]),
        (
            "F#-7b5",
            &["harm-root-F", "harm-acc-#", "harm-qual-halfdim"],
        ),
        (
            "B7b9",
            &["harm-root-B", "harm-qual-dom", "harm-ext-7", "harm-alt-b9"],
        ),
        ("Gmaj7", &["harm-root-G", "harm-qual-maj", "harm-ext-7"]),
        ("N.C.", &["harm-nc"]),
        (
            "C/E",
            &["harm-root-C", "harm-qual-maj", "harm-slash", "harm-root-E"],
        ),
        (
            "G7(#9b13)",
            &[
                "harm-root-G",
                "harm-qual-dom",
                "harm-ext-7",
                "harm-alt-#9",
                "harm-alt-b13",
            ],
        ),
        (
            "G7(b13,#9)",
            &[
                "harm-root-G",
                "harm-qual-dom",
                "harm-ext-7",
                "harm-alt-#9",
                "harm-alt-b13",
            ],
        ),
        // Unicode normalization: ▵, ⌀, ˚, △
        ("C▵7", &["harm-root-C", "harm-qual-maj", "harm-ext-7"]),
        ("C△", &["harm-root-C", "harm-qual-maj", "harm-ext-7"]),
        ("GΔ", &["harm-root-G", "harm-qual-maj", "harm-ext-7"]),
        ("F#⌀7", &["harm-root-F", "harm-acc-#", "harm-qual-halfdim"]),
        ("Dø", &["harm-root-D", "harm-qual-halfdim"]),
        ("D˚7", &["harm-root-D", "harm-qual-dim", "harm-ext-7"]),
        (
            "C♭maj7",
            &["harm-root-C", "harm-acc-b", "harm-qual-maj", "harm-ext-7"],
        ),
        (
            "F♯m7♭5",
            &["harm-root-F", "harm-acc-#", "harm-qual-halfdim"],
        ),
        // Extended qualities & modifiers
        ("C6/9", &["harm-root-C", "harm-qual-maj", "harm-ext-69"]),
        (
            "Cm(maj7)",
            &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"],
        ),
        ("Bbsus4", &["harm-root-B", "harm-acc-b", "harm-qual-sus4"]),
        ("Csus2", &["harm-root-C", "harm-qual-sus2"]),
        ("E7sus4", &["harm-root-E", "harm-qual-sus4", "harm-ext-7"]),
        (
            "G7alt",
            &["harm-root-G", "harm-qual-dom", "harm-ext-7", "harm-alt-alt"],
        ),
        ("Cadd9", &["harm-root-C", "harm-qual-maj", "harm-add-9"]),
        ("D(no3)", &["harm-root-D", "harm-qual-maj", "harm-omit-3"]),
        ("C5", &["harm-root-C", "harm-qual-pow"]),
        ("Gped", &["harm-root-G", "harm-qual-ped"]),
        ("Caug7", &["harm-root-C", "harm-qual-aug", "harm-ext-7"]),
        ("C7#5", &["harm-root-C", "harm-qual-aug", "harm-ext-7"]),
        (
            "Bb13#11",
            &[
                "harm-root-B",
                "harm-acc-b",
                "harm-qual-dom",
                "harm-ext-13",
                "harm-alt-#11",
            ],
        ),
        ("C7#5#5", &["harm-root-C", "harm-qual-aug", "harm-ext-7"]),
        ("CMi7", &["harm-root-C", "harm-qual-min", "harm-ext-7"]),
        ("CMin7", &["harm-root-C", "harm-qual-min", "harm-ext-7"]),
        ("C6add9", &["harm-root-C", "harm-qual-maj", "harm-ext-69"]),
        (
            "Dm7b5add9",
            &["harm-root-D", "harm-qual-halfdim", "harm-add-9"],
        ),
    ];

    for &(raw, expected) in cases {
        let parsed = canonicalize_harmony_to_v5(raw, 0.0)
            .unwrap_or_else(|| panic!("failed to canonicalize chord {raw:?}"));
        let toks = harm_v5_canonical_tokens(&parsed, true);
        let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
        assert_eq!(tok_refs.as_slice(), expected, "chord {raw:?}");
        // Verify FSA accepts emitted tokens.
        parse_harm_v5_tokens(&tok_refs, false)
            .unwrap_or_else(|e| panic!("FSA rejected {raw:?} ({toks:?}): {e}"));
    }

    // Dirty PDMX leaks must be rejected (never coerced into bogus chords).
    for leak in [
        "CI",
        "CV",
        "Cii",
        "C.bVII",
        "CSolM",
        "CRe7",
        "CMiM",
        "Andante",
        "Ctacet",
        "C?",
        "CQuestão",
    ] {
        assert!(
            canonicalize_harmony_to_v5(leak, 0.0).is_none(),
            "dirty leak {leak:?} must be rejected"
        );
    }
}

#[test]
fn v5_harm_fsa_rejects_invalid_and_preserves_legacy_compat() {
    // Empty span
    assert!(parse_harm_v5_tokens(&[], false).is_err());
    // Extension after halfdim forbidden
    assert!(
        parse_harm_v5_tokens(&["harm-root-D", "harm-qual-halfdim", "harm-ext-7"], false).is_err()
    );
    // Out-of-order modifiers forbidden
    assert!(parse_harm_v5_tokens(
        &[
            "harm-root-G",
            "harm-qual-dom",
            "harm-ext-7",
            "harm-alt-b13",
            "harm-alt-#9"
        ],
        false
    )
    .is_err());
    // Strict decode fails on unclosed <harm-open> and orphan <harm-close>
    assert!(decode_bekern(
        "<schema:full> clef-G-2 key+0 time-4-4 <harm-open> harm-root-C harm-qual-maj whole C 4 bar"
    )
    .is_err());
    assert!(
        decode_bekern("<schema:full> clef-G-2 key+0 time-4-4 <harm-close> whole C 4 bar").is_err()
    );

    // Lenient mode recovers cleanly
    let (dec, w) = decode_bekern_unmerged_lenient(
        "<schema:full> clef-G-2 key+0 time-4-4 <harm-close> <harm-open> harm-root-C harm-qual-maj <harm-close> whole C 4 bar",
    )
    .expect("lenient recover");
    assert_eq!(w.orphan_closers, 1);
    assert!(dec.measure_attrs[0]
        .timed_events
        .iter()
        .any(|te| te.kind == "harm_v5"));

    // Legacy <harm> @0 ... </text_span> still works 100% identically!
    let legacy =
        "<schema:full> clef-G-2 key+0 time-4-4 voice-1 whole C 4 bar <harm> @0 C6/9 </text_span>";
    let dec_leg = decode_bekern(legacy).expect("decode legacy <harm>");
    let (sc, mut losses) = parse_score(&dec_leg).expect("parse legacy");
    let xml = to_musicxml(&sc, &mut losses);
    assert!(
        xml.contains("<harmony><root><root-step>C</root-step></root><kind text=\"6/9\">major-sixth</kind></harmony>"),
        "legacy C6/9 XML changed:\n{xml}"
    );
}

#[test]
fn v5_harm_off_2_and_sub_note_turnaround_roundtrip() {
    let xml_in = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step>E</root-step></root><kind>minor-seventh</kind></harmony>
      <harmony><root><root-step>A</root-step></root><kind>dominant</kind><offset>8</offset></harmony>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>D</root-step></root><kind>minor-seventh</kind></harmony>
      <harmony><root><root-step>G</root-step></root><kind>dominant</kind><offset>8</offset></harmony>
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#;

    let events = bekern_events(xml_in).expect("events");
    let headers = staff_headers(xml_in).expect("headers");
    let (v5_toks, _) = to_bekern_v5(&events, &headers).expect("to_bekern_v5");
    let v5_str = v5_toks.join(" ");

    assert!(
        !v5_str.contains("<harm>"),
        "v5 must emit zero legacy <harm>:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-E harm-qual-min harm-ext-7 <harm-close> <harm-open> harm-off-2 harm-root-A harm-qual-dom harm-ext-7 <harm-close>"),
        "expected Em7 + harm-off-2 A7 before whole C 5:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-D harm-qual-min harm-ext-7 <harm-close> <harm-open> harm-off-2 harm-root-G harm-qual-dom harm-ext-7 <harm-close>"),
        "expected Dm7 + harm-off-2 G7 before bar-rest:\n{v5_str}"
    );

    // Decode v5 -> MusicXML & verify exact <offset> on A7 and G7.
    let dec = decode_bekern_unmerged(&v5_str).expect("decode v5");
    let (sc, mut losses) = parse_score(&dec).expect("parse v5");
    let xml_out = to_musicxml(&sc, &mut losses);
    assert!(
        !has_errors(&validate_musicxml(&xml_out)),
        "XML errors:\n{xml_out}"
    );
    let off2 = format!("<offset>{}</offset>", 2 * sc.divisions as i64);
    assert_eq!(
        xml_out.matches(&off2).count(),
        2,
        "expected 2 beat-2 offsets:\n{xml_out}"
    );
    assert!(
        xml_out.contains(&format!(
            "<harmony><root><root-step>A</root-step></root><kind text=\"7\">dominant</kind>{off2}</harmony>"
        )),
        "missing A7 with {off2}:\n{xml_out}"
    );

    // Verify to_mscx emits <location><fractions>-1/2</fractions></location> for mid-note harm-off-2
    // over whole C 5 and bar-rest, and restores cursor with +1/2.
    let mut mscx_losses = LossTable::default();
    let mscx = to_mscx(&sc, &mut mscx_losses);
    assert!(
        mscx.contains("<location>\n            <fractions>-1/2</fractions>\n            </location>\n          <Harmony>\n            <root>17</root>\n            <name>7</name>"),
        "missing mid-note -1/2 <location> before A7 in MSCX:\n{mscx}"
    );
    assert!(
        mscx.contains("<location>\n            <fractions>-1/2</fractions>\n            </location>\n          <Harmony>\n            <root>15</root>\n            <name>7</name>"),
        "missing mid-note -1/2 <location> before G7 on bar-rest in MSCX:\n{mscx}"
    );
    assert_eq!(
        mscx.matches("<fractions>-1/2</fractions>").count(),
        2,
        "expected 2 backward -1/2 locations:\n{mscx}"
    );
    assert_eq!(
        mscx.matches("<fractions>1/2</fractions>").count(),
        2,
        "expected 2 forward +1/2 cursor restorations:\n{mscx}"
    );
    let mscz = pack_mscz(&sc, &mscx).expect("pack mscz");
    assert!(!has_errors(&validate_mscz(&mscz)), "MSCZ validation errors");
}

#[test]
fn v5_metronomes_and_tempo_words_and_prose_fallback() {
    // 1. half=112
    let r_half = canonicalize_tempo_items_v5(&["half=112"]);
    assert_eq!(r_half.len(), 1);
    let TempoV5Routing::Native(p_half) = &r_half[0] else {
        panic!("expected native half=112");
    };
    assert_eq!(
        p_half.canonical_tokens(),
        vec!["tempo-unit-half", "bpm-1", "bpm-1", "bpm-2"]
    );

    // 2. quarter.=84 (quarter-dot=84)
    let r_qdot = canonicalize_tempo_items_v5(&["quarter.=84"]);
    let TempoV5Routing::Native(p_qdot) = &r_qdot[0] else {
        panic!("expected native quarter.=84");
    };
    assert_eq!(
        p_qdot.canonical_tokens(),
        vec!["tempo-unit-quarter-dot", "bpm-8", "bpm-4"]
    );

    // 3. ca. 96
    let r_ca = canonicalize_tempo_items_v5(&["quarter=ca. 96"]);
    let TempoV5Routing::Native(p_ca) = &r_ca[0] else {
        panic!("expected native ca. 96");
    };
    assert_eq!(
        p_ca.canonical_tokens(),
        vec!["tempo-unit-quarter", "bpm-ca", "bpm-9", "bpm-6"]
    );

    // 4. 108-120
    let r_rng = canonicalize_tempo_items_v5(&["quarter=108-120"]);
    let TempoV5Routing::Native(p_rng) = &r_rng[0] else {
        panic!("expected native 108-120");
    };
    assert_eq!(
        p_rng.canonical_tokens(),
        vec![
            "tempo-unit-quarter",
            "bpm-1",
            "bpm-0",
            "bpm-8",
            "bpm-dash",
            "bpm-1",
            "bpm-2",
            "bpm-0"
        ]
    );

    // 5. Standard tempo words: Allegro ma non troppo, Med. Jazz, Tempo Di Marcia
    let r_it = canonicalize_tempo_items_v5(&["Allegro ma non troppo"]);
    let TempoV5Routing::Native(p_it) = &r_it[0] else {
        panic!("expected native Allegro ma non troppo");
    };
    assert_eq!(
        p_it.canonical_tokens(),
        vec!["tempo-allegro", "tempo-ma", "tempo-non", "tempo-troppo"]
    );
    assert_eq!(
        p_it.format_words().as_deref(),
        Some("Allegro ma non troppo")
    );

    let r_jazz = canonicalize_tempo_items_v5(&["Med. Jazz"]);
    let TempoV5Routing::Native(p_jazz) = &r_jazz[0] else {
        panic!("expected native Med. Jazz");
    };
    assert_eq!(p_jazz.canonical_tokens(), vec!["tempo-med", "tempo-jazz"]);
    assert_eq!(p_jazz.format_words().as_deref(), Some("Med. Jazz"));

    let r_marcia = canonicalize_tempo_items_v5(&["Tempo Di Marcia"]);
    let TempoV5Routing::Native(p_marcia) = &r_marcia[0] else {
        panic!("expected native Tempo Di Marcia");
    };
    assert_eq!(p_marcia.canonical_tokens(), vec!["tempo-di-marcia"]);
    assert_eq!(p_marcia.format_words().as_deref(), Some("Tempo di marcia"));

    // 6. Parenthesized closed-set tempo words match natively (aligned with Python trim_matches `,;:()[]`)
    let r_paren_native = canonicalize_tempo_items_v5(&["Modéré (sans lenteur)"]);
    assert_eq!(
        r_paren_native,
        vec![TempoV5Routing::Native(mscz::v5_canon::ParsedTempoV5 {
            word_tokens: vec!["tempo-modere", "tempo-sans", "tempo-lenteur"],
            metronome: None,
        })]
    );

    // 7. Unusual prose fallback (alone and paired with native metronome)
    let r_prose = canonicalize_tempo_items_v5(&["Through the mist"]);
    assert_eq!(
        r_prose,
        vec![TempoV5Routing::Prose("Through the mist".to_string())]
    );

    let r_split = canonicalize_tempo_items_v5(&["Through the mist", "quarter=84"]);
    assert_eq!(r_split.len(), 1);
    match &r_split[0] {
        TempoV5Routing::Split {
            native_met,
            prose_words,
        } => {
            assert_eq!(
                native_met.canonical_tokens(),
                vec!["tempo-unit-quarter", "bpm-8", "bpm-4"]
            );
            assert_eq!(prose_words, "Through the mist");
        }
        other => panic!("expected Split routing, got {other:?}"),
    }

    // 7. Corrupt fragments dropped + metric modulation routed to <tempo-eq>
    assert!(canonicalize_tempo_items_v5(&[".5", "T", "quarter="]).is_empty());
    let r_eq = canonicalize_tempo_items_v5(&["♪ = ♪"]);
    assert_eq!(
        r_eq,
        vec![TempoV5Routing::TempoEq(
            "eighth eq-equals eighth".to_string()
        )]
    );

    // 8. Strict tempo FSA accepts 420..500 and rejects invalid spans (> 500 BPM)
    assert!(parse_tempo_v5_tokens(&[], false).is_err());
    assert!(
        parse_tempo_v5_tokens(&["tempo-unit-quarter", "bpm-0", "bpm-9", "bpm-0"], false).is_err()
    );
    assert!(parse_tempo_v5_tokens(
        &[
            "tempo-unit-quarter",
            "bpm-1",
            "bpm-2",
            "bpm-0",
            "bpm-dash",
            "bpm-1",
            "bpm-0",
            "bpm-0"
        ],
        false
    )
    .is_err());
    assert!(
        parse_tempo_v5_tokens(&["tempo-unit-eighth", "bpm-4", "bpm-4", "bpm-0"], false).is_ok()
    );
    assert!(
        parse_tempo_v5_tokens(&["tempo-unit-eighth", "bpm-5", "bpm-0", "bpm-0"], false).is_ok()
    );
    assert!(
        parse_tempo_v5_tokens(&["tempo-unit-quarter", "bpm-5", "bpm-0", "bpm-1"], false).is_err()
    );

    // 9. TEMPO-999 multi-language expansion, 40 zero-cost normalization aliases, and BPM 420..500
    let r_de = canonicalize_tempo_items_v5(&["Mäßig bewegt, doch nicht zu schnell"]);
    assert_eq!(
        r_de,
        vec![TempoV5Routing::Native(mscz::v5_canon::ParsedTempoV5 {
            word_tokens: vec![
                "tempo-massig",
                "tempo-bewegt",
                "tempo-doch",
                "tempo-nicht",
                "tempo-zu",
                "tempo-schnell",
            ],
            metronome: None,
        })]
    );
    let r_fr = canonicalize_tempo_items_v5(&["Très modéré, sans lenteur"]);
    assert_eq!(
        r_fr,
        vec![TempoV5Routing::Native(mscz::v5_canon::ParsedTempoV5 {
            word_tokens: vec!["tempo-tres", "tempo-modere", "tempo-sans", "tempo-lenteur",],
            metronome: None,
        })]
    );
    let r_alias =
        canonicalize_tempo_items_v5(&["L’istesso tempo, commodo, appassionata, fröhlich"]);
    assert_eq!(
        r_alias,
        vec![TempoV5Routing::Native(mscz::v5_canon::ParsedTempoV5 {
            word_tokens: vec![
                "tempo-l-istesso",
                "tempo-tempo",
                "tempo-comodo",
                "tempo-appassionato",
                "tempo-frohlich",
            ],
            metronome: None,
        })]
    );
    let r_sub = canonicalize_tempo_items_v5(&["eighth=approx. 460"]);
    assert_eq!(
        r_sub,
        vec![TempoV5Routing::Native(mscz::v5_canon::ParsedTempoV5 {
            word_tokens: vec![],
            metronome: Some(mscz::v5_canon::ParsedMetronomeV5 {
                unit: mscz::v5_canon::TempoUnit::Eighth,
                circa: true,
                bpm1: 460,
                bpm2: None,
            }),
        })]
    );
    let r_about = canonicalize_tempo_items_v5(&["Medium-Up Swing quarter=about 240"]);
    assert!(
        matches!(r_about.as_slice(), [TempoV5Routing::Native(p)] if p.word_tokens == ["tempo-medium-up", "tempo-swing"] && p.metronome.is_some_and(|m| m.circa && m.bpm1 == 240))
    );
    let r_around = canonicalize_tempo_items_v5(&["quarter=around 132"]);
    assert!(
        matches!(r_around.as_slice(), [TempoV5Routing::Native(p)] if p.metronome.is_some_and(|m| m.circa && m.bpm1 == 132))
    );
}

#[test]
fn v5_full_musicxml_to_bekern_v5_to_musicxml_and_mscz_roundtrip() {
    let xml_in = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Melody</part-name></score-part>
    <score-part id="P2"><part-name>Bass</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><words>Allegro ma non troppo</words></direction-type>
        <direction-type><metronome><beat-unit>half</beat-unit><per-minute>112</per-minute></metronome></direction-type>
        <sound tempo="224"/>
      </direction>
      <harmony><root><root-step>A</root-step></root><kind text="-7">minor-seventh</kind></harmony>
      <harmony><root><root-step>E</root-step></root><kind text="-">minor</kind><offset>8</offset></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <direction placement="above">
        <direction-type><words>Med. Jazz</words></direction-type>
        <direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>84</per-minute></metronome></direction-type>
        <sound tempo="126"/>
      </direction>
      <harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="-7b5">half-diminished</kind></harmony>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>B</root-step></root><kind text="7">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="3">
      <direction placement="above">
        <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>ca. 96</per-minute></metronome></direction-type>
        <sound tempo="96"/>
      </direction>
      <harmony><root><root-step>G</root-step></root><kind text="maj7">major-seventh</kind></harmony>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step text="">C</root-step></root><kind text="N.C.">none</kind></harmony>
      <note><rest/><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="4">
      <direction placement="above">
        <direction-type><words>Through the mist</words></direction-type>
        <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>108-120</per-minute></metronome></direction-type>
        <sound tempo="114"/>
      </direction>
      <harmony><root><root-step>C</root-step></root><kind>major</kind><bass><bass-step>E</bass-step></bass></harmony>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>G</root-step></root><kind text="7(#9b13)">dominant</kind><degree><degree-value>9</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree><degree><degree-value>13</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>F</step><alter>1</alter><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>A</step><octave>2</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2"><note><pitch><step>F</step><alter>1</alter><octave>2</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note></measure>
    <measure number="3"><note><pitch><step>G</step><octave>2</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note></measure>
    <measure number="4"><note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note></measure>
  </part>
</score-partwise>"#;

    let events = bekern_events(xml_in).expect("import events");
    let headers = staff_headers(xml_in).expect("import headers");

    // Verify v4 still uses legacy <harm>/<tempo> (backward compat)
    let (v4_toks, _) = to_bekern_v4(&events, &headers).expect("to_bekern_v4");
    let v4_str = v4_toks.join(" ");
    assert!(v4_str.contains("<harm>"));
    assert!(v4_str.contains("<tempo>"));
    assert!(!v4_str.contains("<harm-open>"));
    assert!(!v4_str.contains("<tempo-open>"));

    // Verify v5 emits native <harm-open>..<harm-close> & <tempo-open>..<tempo-close>,
    // zero <harm>, and routes ONLY "Through the mist" to <tempo> while keeping 108-120 native!
    let (v5_toks, _) = to_bekern_v5(&events, &headers).expect("to_bekern_v5");
    let v5_str = v5_toks.join(" ");
    assert!(
        !v5_str.contains("<harm>"),
        "v5 must not emit legacy <harm>:\n{v5_str}"
    );
    assert!(v5_str.contains("<tempo-open> tempo-allegro tempo-ma tempo-non tempo-troppo tempo-unit-half bpm-1 bpm-1 bpm-2 <tempo-close>"), "m1 tempo:\n{v5_str}");
    assert!(
        v5_str.contains(
            "<tempo-open> tempo-med tempo-jazz tempo-unit-quarter-dot bpm-8 bpm-4 <tempo-close>"
        ),
        "m2 tempo:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<tempo-open> tempo-unit-quarter bpm-ca bpm-9 bpm-6 <tempo-close>"),
        "m3 tempo:\n{v5_str}"
    );
    assert!(v5_str.contains("<tempo-open> tempo-unit-quarter bpm-1 bpm-0 bpm-8 bpm-dash bpm-1 bpm-2 bpm-0 <tempo-close>"), "m4 native metronome:\n{v5_str}");
    assert!(
        v5_str.contains("<tempo> @"),
        "m4 unusual prose fallback:\n{v5_str}"
    );
    assert!(
        v5_str.contains("Through the mist"),
        "m4 prose text:\n{v5_str}"
    );
    assert!(v5_str.contains("<harm-open> harm-root-A harm-qual-min harm-ext-7 <harm-close> <harm-open> harm-off-2 harm-root-E harm-qual-min <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-root-F harm-acc-# harm-qual-halfdim <harm-close>"));
    assert!(v5_str
        .contains("<harm-open> harm-root-B harm-qual-dom harm-ext-7 harm-alt-b9 <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-root-G harm-qual-maj harm-ext-7 <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-nc <harm-close>"));
    assert!(v5_str
        .contains("<harm-open> harm-root-C harm-qual-maj harm-slash harm-root-E <harm-close>"));
    assert!(v5_str.contains(
        "<harm-open> harm-root-G harm-qual-dom harm-ext-7 harm-alt-#9 harm-alt-b13 <harm-close>"
    ));

    // Decode v5 -> MusicXML 3.1 + MSCX + MSCZ
    let dec = decode_bekern_unmerged(&v5_str).expect("decode v5");
    let (sc, mut losses) = parse_score(&dec).expect("parse v5");
    let xml_out = to_musicxml(&sc, &mut losses);
    assert!(
        !has_errors(&validate_musicxml(&xml_out)),
        "XML errors:\n{xml_out}"
    );

    // Verify MusicXML 3.1 contains all rich harmony & tempo elements!
    assert!(xml_out.contains("<direction-type><words>Allegro ma non troppo</words></direction-type><direction-type><metronome><beat-unit>half</beat-unit><per-minute>112</per-minute></metronome></direction-type>"));
    assert!(xml_out.contains("<sound tempo=\"224\"/>"));
    assert!(xml_out.contains("<direction-type><words>Med. Jazz</words></direction-type><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>84</per-minute></metronome></direction-type>"));
    assert!(xml_out.contains("<sound tempo=\"126\"/>"));
    assert!(xml_out.contains("<per-minute>ca. 96</per-minute>"));
    assert!(xml_out.contains("<sound tempo=\"96\"/>"));
    assert!(xml_out.contains("<per-minute>108-120</per-minute>"));
    assert!(xml_out.contains("<sound tempo=\"114\"/>"));
    assert!(xml_out.contains("<words>Through the mist</words>"));
    assert!(xml_out.contains("<kind text=\"m7b5\">half-diminished</kind>"));
    assert!(xml_out.contains("<degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>"));
    assert!(xml_out.contains("<degree><degree-value>9</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree><degree><degree-value>13</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>"));
    assert!(xml_out.contains("<kind text=\"N.C.\">none</kind>"));
    assert!(xml_out.contains("<bass><bass-step>E</bass-step></bass>"));

    // Verify MSCX + MSCZ valid
    let mut mscx_losses = LossTable::default();
    let mscx = to_mscx(&sc, &mut mscx_losses);
    assert!(
        mscx.contains("<sym>metNoteHalfUp</sym> = 112"),
        "MSCX half=112:\n{mscx}"
    );
    assert!(
        mscx.contains("<sym>metNoteQuarterUp</sym><sym>metAugmentationDot</sym> = 84"),
        "MSCX quarter.=84:\n{mscx}"
    );
    assert!(mscx.contains("<Harmony>\n            <name>N.C.</name>\n            </Harmony>"));
    assert!(mscx.contains("<Harmony>\n            <root>14</root>\n            <base>18</base>\n            </Harmony>"));
    let mscz = pack_mscz(&sc, &mscx).expect("pack mscz");
    assert!(!has_errors(&validate_mscz(&mscz)), "MSCZ validation errors");

    // Roundtrip MusicXML -> bekern v5 again: must produce IDENTICAL v5 token stream!
    let rt_events = bekern_events(&xml_out).expect("re-import events");
    let rt_headers = staff_headers(&xml_out).expect("re-import headers");
    let (rt_v5_toks, _) = to_bekern_v5(&rt_events, &rt_headers).expect("re-emit v5");
    assert_eq!(
        rt_v5_toks, v5_toks,
        "MusicXML -> v5 -> MusicXML -> v5 must be bit-identical!"
    );
}

#[test]
fn v5_r2_chord_tempo_edge_cases_and_musicxml_roundtrip_idempotency() {
    use mscz::v5_canon::{
        HarmExt, HarmMod, HarmQuality, ParsedMetronomeV5, ParsedTempoV5, TempoUnit, TempoV5Routing,
    };

    // 1. "quarter = 16" must parse as 16 BPM (not <tempo-eq> quarter = 16th), while "quarter = 16th" is <tempo-eq>.
    assert_eq!(
        canonicalize_tempo_items_v5(&["quarter = 16"]),
        vec![TempoV5Routing::Native(ParsedTempoV5 {
            word_tokens: vec![],
            metronome: Some(ParsedMetronomeV5 {
                unit: TempoUnit::Quarter,
                circa: false,
                bpm1: 16,
                bpm2: None,
            }),
        })]
    );
    assert_eq!(
        canonicalize_tempo_items_v5(&["quarter = 16th"]),
        vec![TempoV5Routing::TempoEq(
            "quarter eq-equals 16th".to_string()
        )]
    );

    // 2. Cmadd* ("ma" vs "madd"), C7+* ("7+" vs "7+9"), Calt(b5), C7(sus2)/(sus4), and ext->add folding.
    for (lbl, exp) in [
        ("Cmadd9", vec!["harm-root-C", "harm-qual-min", "harm-add-9"]),
        ("Cmadd4", vec!["harm-root-C", "harm-qual-min", "harm-add-4"]),
        ("Cmadd2", vec!["harm-root-C", "harm-qual-min", "harm-add-2"]),
        (
            "Cmadd11",
            vec!["harm-root-C", "harm-qual-min", "harm-add-11"],
        ),
        (
            "Cmadd13",
            vec!["harm-root-C", "harm-qual-min", "harm-add-13"],
        ),
        ("C7+5", vec!["harm-root-C", "harm-qual-aug", "harm-ext-7"]),
        (
            "C7+9",
            vec!["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-alt-#9"],
        ),
        (
            "C7+11",
            vec!["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-alt-#11"],
        ),
        (
            "Calt(b5)",
            vec![
                "harm-root-C",
                "harm-qual-dom",
                "harm-ext-7",
                "harm-alt-b5",
                "harm-alt-alt",
            ],
        ),
        (
            "C7(sus4)",
            vec!["harm-root-C", "harm-qual-sus4", "harm-ext-7"],
        ),
        (
            "C7(sus2)",
            vec!["harm-root-C", "harm-qual-sus2", "harm-ext-7"],
        ),
        (
            "C6/9add9",
            vec!["harm-root-C", "harm-qual-maj", "harm-ext-69"],
        ),
        ("C6add6", vec!["harm-root-C", "harm-qual-maj", "harm-ext-6"]),
        ("C9add9", vec!["harm-root-C", "harm-qual-dom", "harm-ext-9"]),
        (
            "C11add11",
            vec!["harm-root-C", "harm-qual-dom", "harm-ext-11"],
        ),
        (
            "C13add13",
            vec!["harm-root-C", "harm-qual-dom", "harm-ext-13"],
        ),
    ] {
        let p = canonicalize_harmony_to_v5(lbl, 0.0)
            .unwrap_or_else(|| panic!("expected valid v5 parse for {lbl}"));
        let got = harm_v5_canonical_tokens(&p, false);
        assert_eq!(got, exp, "mismatch for {lbl}");
    }
    let p_sus2 = canonicalize_harmony_to_v5("C7(sus2)", 0.0).unwrap();
    assert_eq!(p_sus2.qual, HarmQuality::Sus2);
    assert_eq!(p_sus2.ext, Some(HarmExt::Ext7));
    let p_alt = canonicalize_harmony_to_v5("Calt(b5)", 0.0).unwrap();
    assert_eq!(p_alt.mods, vec![HarmMod::AltB5, HarmMod::AltAlt]);

    // 3. MusicXML -> v5 -> MusicXML -> v5 idempotency for C6/9, Cm(maj9), C9sus4, Caug9, Cdim9.
    let xml_chords = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step>C</root-step></root><kind text="6/9">major-sixth</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="m(maj9)">major-minor</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>C</root-step></root><kind text="9sus4">suspended-fourth</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="aug9">augmented-seventh</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="dim9">diminished-seventh</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#;
    let ev1 = bekern_events(xml_chords).expect("ev1");
    let hd1 = staff_headers(xml_chords).expect("hd1");
    let (v5_1, _) = to_bekern_v5(&ev1, &hd1).expect("v5_1");
    let v5_1_str = v5_1.join(" ");
    assert!(
        !v5_1_str.contains("harm-add-9"),
        "redundant harm-add-9 leaked:\n{v5_1_str}"
    );
    let dec1 = decode_bekern_unmerged(&v5_1_str).expect("dec1");
    let (sc1, mut l1) = parse_score(&dec1).expect("sc1");
    let xml_rt = to_musicxml(&sc1, &mut l1);
    let ev2 = bekern_events(&xml_rt).expect("ev2");
    let hd2 = staff_headers(&xml_rt).expect("hd2");
    let (v5_2, _) = to_bekern_v5(&ev2, &hd2).expect("v5_2");
    assert_eq!(
        v5_1, v5_2,
        "C6/9, Cm(maj9), C9sus4, Caug9, Cdim9 must round-trip idempotently"
    );
}

#[test]
fn v5_r3_dom6_musicxml_valid_and_precomposed_unicode_tempo_units() {
    use mscz::v5_canon::{ParsedMetronomeV5, ParsedTempoV5, TempoUnit, TempoV5Routing};

    // 1. HarmQuality::Dom + Ext6 / Ext69 emits valid MusicXML 3.1 major-sixth (+ add 9)
    let bekern_dom6 = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
        <harm-open> harm-root-C harm-qual-dom harm-ext-6 <harm-close> half C 4 \
        <harm-open> harm-root-G harm-qual-dom harm-ext-69 <harm-close> half D 4 bar";
    let dec = decode_bekern_unmerged(bekern_dom6).expect("decode dom6/69");
    let (sc, mut losses) = parse_score(&dec).expect("parse dom6/69");
    let xml = to_musicxml(&sc, &mut losses);
    assert!(!has_errors(&validate_musicxml(&xml)), "XML errors:\n{xml}");
    assert!(
        xml.contains("<kind text=\"6\">major-sixth</kind>"),
        "xml:\n{xml}"
    );
    assert!(
        xml.contains("<kind text=\"6/9\">major-sixth</kind>")
            && xml.contains("<degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree>"),
        "xml:\n{xml}"
    );

    // 2. Precomposed Unicode metronome symbols U+1D15E (𝅗𝅥), U+1D15F (𝅘𝅥), U+1D160 (𝅘𝅥𝅮) (+ dot)
    for (expr, exp_unit) in [
        ("\u{1D15E} = 72", TempoUnit::Half),
        ("\u{1D15E}. = 54", TempoUnit::HalfDot),
        ("\u{1D15F} = 120", TempoUnit::Quarter),
        ("\u{1D15F}. = 84", TempoUnit::QuarterDot),
        ("\u{1D160} = 144", TempoUnit::Eighth),
        ("\u{1D160}. = 96", TempoUnit::EighthDot),
    ] {
        let got = canonicalize_tempo_items_v5(&[expr]);
        assert!(
            matches!(
                got.as_slice(),
                [TempoV5Routing::Native(ParsedTempoV5 { metronome: Some(ParsedMetronomeV5 { unit, .. }), .. })]
                if *unit == exp_unit
            ),
            "Failed precomposed tempo {expr:?} -> {got:?}"
        );
    }
}

#[test]
fn v5_r4_dim_aug_minmaj_roundtrip_add_alt_sync_and_tempo_ca_dot() {
    use mscz::v5_canon::{
        HarmMod, HarmQuality, ParsedMetronomeV5, ParsedTempoV5, TempoUnit, TempoV5Routing,
    };

    // 1. Dim/Aug/MinMaj extensions, add[b#+-](5|9|11|13), -b5/-(b5), m(M7)/-(M7)
    for (lbl, exp) in [
        ("Cdim6", vec!["harm-root-C", "harm-qual-dim", "harm-ext-6"]),
        (
            "Cdim6/9",
            vec!["harm-root-C", "harm-qual-dim", "harm-ext-69"],
        ),
        ("Cdim9", vec!["harm-root-C", "harm-qual-dim", "harm-ext-9"]),
        (
            "Cdim11",
            vec!["harm-root-C", "harm-qual-dim", "harm-ext-11"],
        ),
        (
            "Cdim13",
            vec!["harm-root-C", "harm-qual-dim", "harm-ext-13"],
        ),
        ("Caug6", vec!["harm-root-C", "harm-qual-aug", "harm-ext-6"]),
        (
            "Caug6/9",
            vec!["harm-root-C", "harm-qual-aug", "harm-ext-69"],
        ),
        (
            "Caug11",
            vec!["harm-root-C", "harm-qual-aug", "harm-ext-11"],
        ),
        (
            "Caug13",
            vec!["harm-root-C", "harm-qual-aug", "harm-ext-13"],
        ),
        (
            "Cm(maj6)",
            vec!["harm-root-C", "harm-qual-minmaj", "harm-ext-6"],
        ),
        (
            "Cm(maj6/9)",
            vec!["harm-root-C", "harm-qual-minmaj", "harm-ext-69"],
        ),
        (
            "Cm(maj7)6/9",
            vec!["harm-root-C", "harm-qual-minmaj", "harm-ext-69"],
        ),
        (
            "Cm(M7)",
            vec!["harm-root-C", "harm-qual-minmaj", "harm-ext-7"],
        ),
        (
            "C-(M7)",
            vec!["harm-root-C", "harm-qual-minmaj", "harm-ext-7"],
        ),
        (
            "C7addb9",
            vec!["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-alt-b9"],
        ),
        (
            "Cmaj7add#11",
            vec!["harm-root-C", "harm-qual-maj", "harm-ext-7", "harm-alt-#11"],
        ),
        (
            "Caddb5",
            vec!["harm-root-C", "harm-qual-maj", "harm-alt-b5"],
        ),
        (
            "C7add#5",
            vec!["harm-root-C", "harm-qual-aug", "harm-ext-7"],
        ),
        (
            "C7add+9",
            vec!["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-alt-#9"],
        ),
        (
            "C7add-13",
            vec!["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-alt-b13"],
        ),
        ("C-b5", vec!["harm-root-C", "harm-qual-min", "harm-alt-b5"]),
        (
            "C-(b5)",
            vec!["harm-root-C", "harm-qual-min", "harm-alt-b5"],
        ),
    ] {
        let p = canonicalize_harmony_to_v5(lbl, 0.0)
            .unwrap_or_else(|| panic!("expected valid v5 parse for {lbl}"));
        assert_eq!(
            harm_v5_canonical_tokens(&p, false),
            exp,
            "mismatch for {lbl}"
        );
    }
    let p_min_b5 = canonicalize_harmony_to_v5("C-b5", 0.0).unwrap();
    assert_eq!(p_min_b5.qual, HarmQuality::Min);
    assert_eq!(p_min_b5.mods, vec![HarmMod::AltB5]);

    // 2. Full MusicXML -> v5 -> MusicXML -> v5 roundtrip for Dim/Aug/MinMaj extensions & addb9/add#11
    let bekern_ext = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
        <harm-open> harm-root-C harm-qual-dim harm-ext-6 <harm-close> quarter C 4 \
        <harm-open> harm-root-C harm-qual-dim harm-ext-69 <harm-close> quarter D 4 \
        <harm-open> harm-root-C harm-qual-dim harm-ext-9 <harm-close> quarter E 4 \
        <harm-open> harm-root-C harm-qual-dim harm-ext-11 <harm-close> quarter F 4 bar \
        <harm-open> harm-root-C harm-qual-dim harm-ext-13 <harm-close> quarter G 4 \
        <harm-open> harm-root-C harm-qual-aug harm-ext-6 <harm-close> quarter A 4 \
        <harm-open> harm-root-C harm-qual-aug harm-ext-69 <harm-close> quarter B 4 \
        <harm-open> harm-root-C harm-qual-aug harm-ext-11 <harm-close> quarter C 5 bar \
        <harm-open> harm-root-C harm-qual-aug harm-ext-13 <harm-close> quarter D 5 \
        <harm-open> harm-root-C harm-qual-minmaj harm-ext-6 <harm-close> quarter E 5 \
        <harm-open> harm-root-C harm-qual-minmaj harm-ext-69 <harm-close> quarter F 5 \
        <harm-open> harm-root-C harm-qual-dom harm-ext-7 harm-alt-b9 <harm-close> quarter G 5 bar";
    let dec = decode_bekern_unmerged(bekern_ext).expect("decode ext");
    let (sc, mut losses) = parse_score(&dec).expect("parse ext");
    let xml = to_musicxml(&sc, &mut losses);
    assert!(!has_errors(&validate_musicxml(&xml)), "XML errors:\n{xml}");
    assert!(
        xml.contains("<kind text=\"m(maj6)\">major-minor</kind>"),
        "xml:\n{xml}"
    );
    assert!(
        xml.contains("<kind text=\"m(maj6/9)\">major-minor</kind>"),
        "xml:\n{xml}"
    );
    let ev1 = bekern_events(&xml).expect("ev1");
    let hd1 = staff_headers(&xml).expect("hd1");
    let (v5_1, _) = to_bekern_v5(&ev1, &hd1).expect("v5_1");
    let dec2 = decode_bekern_unmerged(&v5_1.join(" ")).expect("dec2");
    let (sc2, mut l2) = parse_score(&dec2).expect("sc2");
    let xml2 = to_musicxml(&sc2, &mut l2);
    let ev2 = bekern_events(&xml2).expect("ev2");
    let hd2 = staff_headers(&xml2).expect("hd2");
    let (v5_2, _) = to_bekern_v5(&ev2, &hd2).expect("v5_2");
    assert_eq!(
        v5_1, v5_2,
        "Dim/Aug/MinMaj extension roundtrip must be bit-identical"
    );
    assert!(v5_1.iter().any(|t| t == "harm-ext-69") && v5_1.iter().any(|t| t == "harm-ext-13"));

    // 3. Leading `ca.` before unit & trailing `.` on BPM
    assert_eq!(
        canonicalize_tempo_items_v5(&["Med. Jazz ca. quarter=96"]),
        vec![TempoV5Routing::Native(ParsedTempoV5 {
            word_tokens: vec!["tempo-med", "tempo-jazz"],
            metronome: Some(ParsedMetronomeV5 {
                unit: TempoUnit::Quarter,
                circa: true,
                bpm1: 96,
                bpm2: None,
            }),
        })]
    );
    assert_eq!(
        canonicalize_tempo_items_v5(&["Allegro (♩ = 120)."]),
        vec![TempoV5Routing::Native(ParsedTempoV5 {
            word_tokens: vec!["tempo-allegro"],
            metronome: Some(ParsedMetronomeV5 {
                unit: TempoUnit::Quarter,
                circa: false,
                bpm1: 120,
                bpm2: None,
            }),
        })]
    );
}

#[test]
fn v5_r5_m_before_mods_1deg_tempo_to_mscx_midbar_chords_and_empty_voices_perc_harm() {
    use mscz::mscx_import::import_mscx;
    use mscz::v5_canon::{ParsedTempoV5, TempoV5Routing};
    use mscz::{FullPartExt, MeasureAttr, PartInput, ScoreInput, TimeSig, TimedEvent};

    // 1. parse_harm_prefix keeps m/M before b5/b9/sus4/no3/alt
    for (lbl, exp) in [
        ("Cmb5", vec!["harm-root-C", "harm-qual-min", "harm-alt-b5"]),
        ("Dmb9", vec!["harm-root-D", "harm-qual-min", "harm-alt-b9"]),
        ("Cmsus4", vec!["harm-root-C", "harm-qual-min"]),
        ("Cmno3", vec!["harm-root-C", "harm-qual-min", "harm-omit-3"]),
        (
            "Cmalt",
            vec!["harm-root-C", "harm-qual-min", "harm-alt-alt"],
        ),
        ("CMb5", vec!["harm-root-C", "harm-qual-maj", "harm-alt-b5"]),
    ] {
        let p = canonicalize_harmony_to_v5(lbl, 0.0)
            .unwrap_or_else(|| panic!("expected valid v5 parse for {lbl}"));
        assert_eq!(
            harm_v5_canonical_tokens(&p, false),
            exp,
            "mismatch for {lbl}"
        );
    }

    // 2. "1° Tempo" / "1º Tempo" / "1o Tempo" -> tempo-tempo-i
    for raw in ["1° Tempo", "1º Tempo", "1o Tempo"] {
        assert_eq!(
            canonicalize_tempo_items_v5(&[raw]),
            vec![TempoV5Routing::Native(ParsedTempoV5 {
                word_tokens: vec!["tempo-tempo-i"],
                metronome: None,
            })],
            "tempo failed for {raw}"
        );
    }

    // 3. to_mscx preserves mid-bar chords (tick > 0) over sustaining whole, bar-rest, and mrep-1
    let bek_sustain = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
        voice-1 <harm-open> harm-root-C harm-qual-maj <harm-close> \
        <harm-open> harm-off-2 harm-root-G harm-qual-dom harm-ext-7 <harm-close> whole C 4 bar \
        <harm-open> harm-root-D harm-qual-min harm-ext-7 <harm-close> \
        <harm-open> harm-off-2 harm-root-G harm-qual-dom harm-ext-7 <harm-close> bar-rest bar \
        <harm-open> harm-root-A harm-qual-min <harm-close> \
        <harm-open> harm-off-2 harm-root-E harm-qual-dom harm-ext-7 <harm-close> mrep-1 bar";
    let dec = decode_bekern_unmerged(bek_sustain).expect("decode sustain");
    let (sc, mut losses) = parse_score(&dec).expect("parse sustain");
    let mscx = to_mscx(&sc, &mut losses);
    assert_eq!(
        mscx.matches("<Harmony>").count(),
        6,
        "expected 6 <Harmony> in MSCX:\n{mscx}"
    );
    let re_sc_in = import_mscx(&mscx).expect("import_mscx");
    let mut harm_pairs: Vec<(u32, f64, String)> = Vec::new();
    for ma in &re_sc_in.parts[0].measure_attrs {
        for te in &ma.timed_events {
            if te.kind == "harmony" {
                harm_pairs.push((ma.measure, te.onset_beats, te.value.clone()));
            }
        }
    }
    assert_eq!(
        harm_pairs.len(),
        6,
        "expected 6 imported harmonies: {harm_pairs:?}"
    );
    assert!(harm_pairs
        .iter()
        .any(|(m, on, v)| *m == 1 && (*on - 2.0).abs() < 1e-4 && v == "G7"));
    assert!(harm_pairs
        .iter()
        .any(|(m, on, v)| *m == 2 && (*on - 2.0).abs() < 1e-4 && v == "G7"));
    assert!(harm_pairs
        .iter()
        .any(|(m, on, v)| *m == 3 && (*on - 2.0).abs() < 1e-4 && v == "E7"));

    // 4. to_musicxml percussion harm suppression runs even when voices.is_empty()
    let perc_empty = ScoreInput {
        divisions: 480,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        parts: vec![PartInput {
            name: "Drums".to_string(),
            clef_sign: Some('p'),
            clef_line: Some(2),
            key_fifths: Some(0),
            notes: vec![mscz::NoteInput {
                rest: true,
                onset: 4.0,
                dur: 4.0,
                ..Default::default()
            }],
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                timed_events: vec![TimedEvent {
                    onset_beats: 0.0,
                    kind: "harm".to_string(),
                    value: "C7".to_string(),
                }],
                ..Default::default()
            }],
            full: Some(Box::new(FullPartExt {
                staff_lines: Some(1),
                ..Default::default()
            })),
            ..Default::default()
        }],
        ..Default::default()
    };
    let (perc_sc, mut perc_l) = parse_score(&perc_empty).expect("parse perc_empty");
    let perc_xml = to_musicxml(&perc_sc, &mut perc_l);
    assert!(
        !perc_xml.contains("<harmony"),
        "voices.is_empty() percussion measure must suppress <harmony>:\n{perc_xml}"
    );
}

#[test]
fn v5_exhaustive_harmony_canonicalizer_and_musicxml_roundtrip() {
    let cases: &[(&str, &[&str])] = &[
        // 1. omit3 / omit5 / omit1 (must not hit `o` = Dim)
        ("Comit3", &["harm-root-C", "harm-qual-maj", "harm-omit-3"]),
        ("Comit5", &["harm-root-C", "harm-qual-maj", "harm-omit-5"]),
        ("Comit1", &["harm-root-C", "harm-qual-maj", "harm-omit-1"]),
        ("C(omit3)", &["harm-root-C", "harm-qual-maj", "harm-omit-3"]),
        (
            "Cm7omit5",
            &["harm-root-C", "harm-qual-min", "harm-ext-7", "harm-omit-5"],
        ),
        (
            "C7(omit5)",
            &["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-omit-5"],
        ),
        // 2. Unicode normalization: ▲, ∅, −
        ("C▲", &["harm-root-C", "harm-qual-maj", "harm-ext-7"]),
        ("C▲9", &["harm-root-C", "harm-qual-maj", "harm-ext-9"]),
        ("Cm▲", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        ("C−▲", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        (
            "C+(▲)",
            &["harm-root-C", "harm-qual-maj", "harm-ext-7", "harm-alt-#5"],
        ),
        ("D∅", &["harm-root-D", "harm-qual-halfdim"]),
        ("D∅7", &["harm-root-D", "harm-qual-halfdim"]),
        (
            "F#−7b5",
            &["harm-root-F", "harm-acc-#", "harm-qual-halfdim"],
        ),
        ("C−7", &["harm-root-C", "harm-qual-min", "harm-ext-7"]),
        // 3. Major / MinMaj shorthands
        ("C7M", &["harm-root-C", "harm-qual-maj", "harm-ext-7"]),
        ("C(maj7)", &["harm-root-C", "harm-qual-maj", "harm-ext-7"]),
        ("C(maj)", &["harm-root-C", "harm-qual-maj"]),
        (
            "C+(maj7)",
            &["harm-root-C", "harm-qual-maj", "harm-ext-7", "harm-alt-#5"],
        ),
        (
            "C+(M7)",
            &["harm-root-C", "harm-qual-maj", "harm-ext-7", "harm-alt-#5"],
        ),
        ("CmΔ", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        ("C-Δ", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        ("CminΔ7", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        ("CminM7", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        (
            "Cmin(M7)",
            &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"],
        ),
        (
            "CMin(M7)",
            &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"],
        ),
        (
            "Cmi(maj7)",
            &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"],
        ),
        ("Cm+7", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        ("Cm(♮7)", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        ("Cm7M", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        // 4. Parenthesized tensions, slash-separated alterations, pedal variants
        (
            "Cm7(11)",
            &["harm-root-C", "harm-qual-min", "harm-ext-7", "harm-add-11"],
        ),
        (
            "C7(9)",
            &["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-add-9"],
        ),
        (
            "C7(13)",
            &["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-add-13"],
        ),
        ("C(9)", &["harm-root-C", "harm-qual-maj", "harm-add-9"]),
        ("C(6/9)", &["harm-root-C", "harm-qual-maj", "harm-ext-69"]),
        ("C7/9", &["harm-root-C", "harm-qual-dom", "harm-ext-9"]),
        ("Cm7/9", &["harm-root-C", "harm-qual-min", "harm-ext-9"]),
        ("Cmaj7/9", &["harm-root-C", "harm-qual-maj", "harm-ext-9"]),
        (
            "C7/b9",
            &["harm-root-C", "harm-qual-dom", "harm-ext-7", "harm-alt-b9"],
        ),
        (
            "C7(b9/#11)",
            &[
                "harm-root-C",
                "harm-qual-dom",
                "harm-ext-7",
                "harm-alt-b9",
                "harm-alt-#11",
            ],
        ),
        ("C(ped)", &["harm-root-C", "harm-qual-ped"]),
        ("C ped.", &["harm-root-C", "harm-qual-ped"]),
        ("C pedal", &["harm-root-C", "harm-qual-ped"]),
        ("CO", &["harm-root-C", "harm-qual-dim"]),
        ("CO7", &["harm-root-C", "harm-qual-dim", "harm-ext-7"]),
        // 5. Unambiguous German roots & basses (and Asus4/Esus4 non-collision)
        ("H", &["harm-root-B", "harm-qual-maj"]),
        ("Hm7", &["harm-root-B", "harm-qual-min", "harm-ext-7"]),
        (
            "Cis7",
            &["harm-root-C", "harm-acc-#", "harm-qual-dom", "harm-ext-7"],
        ),
        ("Disdim", &["harm-root-D", "harm-acc-#", "harm-qual-dim"]),
        (
            "Fism7",
            &["harm-root-F", "harm-acc-#", "harm-qual-min", "harm-ext-7"],
        ),
        (
            "Gis7",
            &["harm-root-G", "harm-acc-#", "harm-qual-dom", "harm-ext-7"],
        ),
        ("Ais", &["harm-root-A", "harm-acc-#", "harm-qual-maj"]),
        (
            "Es7",
            &["harm-root-E", "harm-acc-b", "harm-qual-dom", "harm-ext-7"],
        ),
        (
            "Asmaj7",
            &["harm-root-A", "harm-acc-b", "harm-qual-maj", "harm-ext-7"],
        ),
        (
            "Des/F",
            &[
                "harm-root-D",
                "harm-acc-b",
                "harm-qual-maj",
                "harm-slash",
                "harm-root-F",
            ],
        ),
        (
            "Ges7",
            &["harm-root-G", "harm-acc-b", "harm-qual-dom", "harm-ext-7"],
        ),
        (
            "C/H",
            &["harm-root-C", "harm-qual-maj", "harm-slash", "harm-root-B"],
        ),
        (
            "C/Fis",
            &[
                "harm-root-C",
                "harm-qual-maj",
                "harm-slash",
                "harm-root-F",
                "harm-acc-#",
            ],
        ),
        (
            "C/Es",
            &[
                "harm-root-C",
                "harm-qual-maj",
                "harm-slash",
                "harm-root-E",
                "harm-acc-b",
            ],
        ),
        ("Asus4", &["harm-root-A", "harm-qual-sus4"]),
        ("Esus4", &["harm-root-E", "harm-qual-sus4"]),
        // 6. Solfège roots & basses (without breaking CMi7 or dirty leaks)
        ("Do7", &["harm-root-C", "harm-qual-dom", "harm-ext-7"]),
        ("Utm7", &["harm-root-C", "harm-qual-min", "harm-ext-7"]),
        ("Ré7", &["harm-root-D", "harm-qual-dom", "harm-ext-7"]),
        ("Rém7", &["harm-root-D", "harm-qual-min", "harm-ext-7"]),
        ("Rem7", &["harm-root-D", "harm-qual-min", "harm-ext-7"]),
        ("Mi7", &["harm-root-E", "harm-qual-dom", "harm-ext-7"]),
        ("Mim7", &["harm-root-E", "harm-qual-min", "harm-ext-7"]),
        (
            "Fa#m7",
            &["harm-root-F", "harm-acc-#", "harm-qual-min", "harm-ext-7"],
        ),
        ("SolM", &["harm-root-G", "harm-qual-maj"]),
        ("Lam7", &["harm-root-A", "harm-qual-min", "harm-ext-7"]),
        (
            "Sibmaj7",
            &["harm-root-B", "harm-acc-b", "harm-qual-maj", "harm-ext-7"],
        ),
        ("Sim7", &["harm-root-B", "harm-qual-min", "harm-ext-7"]),
        (
            "C/Sol",
            &["harm-root-C", "harm-qual-maj", "harm-slash", "harm-root-G"],
        ),
        (
            "C/Ré",
            &["harm-root-C", "harm-qual-maj", "harm-slash", "harm-root-D"],
        ),
        (
            "C/Mi",
            &["harm-root-C", "harm-qual-maj", "harm-slash", "harm-root-E"],
        ),
        ("CMi7", &["harm-root-C", "harm-qual-min", "harm-ext-7"]),
    ];

    for &(raw, expected) in cases {
        let parsed = canonicalize_harmony_to_v5(raw, 0.0)
            .unwrap_or_else(|| panic!("failed to canonicalize chord {raw:?}"));
        let toks = harm_v5_canonical_tokens(&parsed, false);
        let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
        assert_eq!(tok_refs.as_slice(), expected, "chord {raw:?}");
        parse_harm_v5_tokens(&tok_refs, false)
            .unwrap_or_else(|e| panic!("FSA rejected {raw:?} ({toks:?}): {e}"));
    }

    // Dirty leaks & prose must still be rejected.
    for leak in ["CSolM", "CRe7", "CMiM", "Solo", "solo", "C79", "CQuestão"] {
        assert!(
            canonicalize_harmony_to_v5(leak, 0.0).is_none(),
            "dirty leak {leak:?} must be rejected"
        );
    }

    // End-to-end MusicXML -> bekern_v5 -> decode -> MusicXML -> bekern_v5 roundtrip
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step text="">C</root-step></root><kind text="No Chord">none</kind></harmony>
      <note><rest/><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>B</root-step></root><kind text="Hm7">minor-seventh</kind></harmony>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="B">major</kind></harmony>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="Fism7">minor-seventh</kind></harmony>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="2">
      <harmony><root><root-step>G</root-step></root><kind text="SolM">major</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">minor-seventh</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>D</root-step></root><kind text="7" use-symbols="yes">half-diminished</kind></harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>G</root-step></root><kind text="7-9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="3">
      <harmony><root><root-step>C</root-step></root><kind text="7+">augmented-seventh</kind><degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>A</root-step></root><kind text="omit3">major</kind><degree><degree-value>3</degree-value><degree-alter>0</degree-alter><degree-type>subtract</degree-type></degree></harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>E</root-step></root><kind text="O">diminished</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="m7(11)">minor-seventh</kind><degree><degree-value>11</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>"#;

    let ev1 = bekern_events(xml).expect("ev1");
    let hd1 = staff_headers(xml).expect("hd1");
    let (v5_1, _) = to_bekern_v5(&ev1, &hd1).expect("v5_1");
    let v5_str = v5_1.join(" ");
    assert!(
        v5_str.contains("<harm-open> harm-nc <harm-close>"),
        "No Chord dropped:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-B harm-qual-min harm-ext-7 <harm-close>"),
        "Hm7:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-B harm-acc-b harm-qual-maj <harm-close>"),
        "German B:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-F harm-acc-# harm-qual-min harm-ext-7 <harm-close>"),
        "Fism7:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-G harm-qual-maj <harm-close>"),
        "SolM:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-C harm-qual-min harm-ext-7 <harm-close>"),
        "use-symbols minor-seventh:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-D harm-qual-halfdim <harm-close>"),
        "use-symbols half-dim:\n{v5_str}"
    );
    assert!(
        v5_str
            .contains("<harm-open> harm-root-G harm-qual-dom harm-ext-7 harm-alt-b9 <harm-close>"),
        "7-9:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-C harm-qual-aug harm-ext-7 <harm-close>"),
        "7+:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-A harm-qual-maj harm-omit-3 <harm-close>"),
        "omit3:\n{v5_str}"
    );
    assert!(
        v5_str.contains("<harm-open> harm-root-E harm-qual-dim <harm-close>"),
        "O dim:\n{v5_str}"
    );
    assert!(
        v5_str
            .contains("<harm-open> harm-root-C harm-qual-min harm-ext-7 harm-add-11 <harm-close>"),
        "m7(11):\n{v5_str}"
    );

    let dec = decode_bekern_unmerged(&v5_str).expect("decode");
    let (sc, mut l) = parse_score(&dec).expect("parse");
    let xml2 = to_musicxml(&sc, &mut l);
    assert!(
        !has_errors(&validate_musicxml(&xml2)),
        "XML errors:\n{xml2}"
    );
    let ev2 = bekern_events(&xml2).expect("ev2");
    let hd2 = staff_headers(&xml2).expect("hd2");
    let (v5_2, _) = to_bekern_v5(&ev2, &hd2).expect("v5_2");
    assert_eq!(
        v5_1, v5_2,
        "exhaustive harmony roundtrip must be bit-identical"
    );
}

fn assert_v5_harm(raw: &str, expected: &[&str]) {
    let parsed = canonicalize_harmony_to_v5(raw, 0.0)
        .unwrap_or_else(|| panic!("failed to canonicalize chord {raw:?}"));
    let toks = harm_v5_canonical_tokens(&parsed, false);
    let tok_refs: Vec<&str> = toks.iter().map(String::as_str).collect();
    assert_eq!(tok_refs.as_slice(), expected, "chord {raw:?}");
    parse_harm_v5_tokens(&tok_refs, false)
        .unwrap_or_else(|e| panic!("FSA rejected {raw:?} ({toks:?}): {e}"));
}

#[test]
fn v5_generalized_solfege_german_english_collision_matrix() {
    // 1. English chords starting with Solfege/German substrings must NOT be mangled.
    let english_collisions: &[(&str, &[&str])] = &[
        ("Fadd2", &["harm-root-F", "harm-qual-maj", "harm-add-2"]),
        ("Fadd4", &["harm-root-F", "harm-qual-maj", "harm-add-4"]),
        ("fadd4", &["harm-root-F", "harm-qual-maj", "harm-add-4"]),
        ("Fadd6", &["harm-root-F", "harm-qual-maj", "harm-ext-6"]),
        ("Fadd9", &["harm-root-F", "harm-qual-maj", "harm-add-9"]),
        ("Fadd11", &["harm-root-F", "harm-qual-maj", "harm-add-11"]),
        ("Fadd13", &["harm-root-F", "harm-qual-maj", "harm-add-13"]),
        ("Faug", &["harm-root-F", "harm-qual-aug"]),
        ("Faug7", &["harm-root-F", "harm-qual-aug", "harm-ext-7"]),
        (
            "Falt",
            &["harm-root-F", "harm-qual-dom", "harm-ext-7", "harm-alt-alt"],
        ),
        ("Domit3", &["harm-root-D", "harm-qual-maj", "harm-omit-3"]),
        ("Domit5", &["harm-root-D", "harm-qual-maj", "harm-omit-5"]),
        ("domit3", &["harm-root-D", "harm-qual-maj", "harm-omit-3"]),
        ("Esus2", &["harm-root-E", "harm-qual-sus2"]),
        ("Esus4", &["harm-root-E", "harm-qual-sus4"]),
        ("E7sus4", &["harm-root-E", "harm-qual-sus4", "harm-ext-7"]),
        ("Asus2", &["harm-root-A", "harm-qual-sus2"]),
        ("Asus4", &["harm-root-A", "harm-qual-sus4"]),
        ("Aaug", &["harm-root-A", "harm-qual-aug"]),
        ("Aadd9", &["harm-root-A", "harm-qual-maj", "harm-add-9"]),
        (
            "Aalt",
            &["harm-root-A", "harm-qual-dom", "harm-ext-7", "harm-alt-alt"],
        ),
        ("Ddim", &["harm-root-D", "harm-qual-dim"]),
        ("Ddim7", &["harm-root-D", "harm-qual-dim", "harm-ext-7"]),
        // Bb5 (Bb + 5) vs B(b5) (B + b5) and 7-5 / m7-5
        ("Bb5", &["harm-root-B", "harm-acc-b", "harm-qual-pow"]),
        ("B(b5)", &["harm-root-B", "harm-qual-maj", "harm-alt-b5"]),
        (
            "B7(b5)",
            &["harm-root-B", "harm-qual-dom", "harm-ext-7", "harm-alt-b5"],
        ),
        (
            "B7-5",
            &["harm-root-B", "harm-qual-dom", "harm-ext-7", "harm-alt-b5"],
        ),
        ("Bm7-5", &["harm-root-B", "harm-qual-halfdim"]),
        // English minor chords starting with `mi`/`min`
        ("Cmin7", &["harm-root-C", "harm-qual-min", "harm-ext-7"]),
        ("Emin7", &["harm-root-E", "harm-qual-min", "harm-ext-7"]),
        ("EMi7", &["harm-root-E", "harm-qual-min", "harm-ext-7"]),
    ];
    for &(raw, expected) in english_collisions {
        assert_v5_harm(raw, expected);
    }

    // Non-chord prose & dirty leaks must be rejected.
    for leak in [
        "Solo",
        "solo",
        "GSolo",
        "Andante",
        "Tacet",
        "Fine",
        "CSolM",
        "CRe7",
        "CMiM",
        "EFa7",
        "DDo7",
        "C79",
        "CQuestão",
    ] {
        assert!(
            canonicalize_harmony_to_v5(leak, 0.0).is_none(),
            "non-chord prose/leak {leak:?} must be rejected"
        );
    }

    // 2. Genuine Solfege & German chords
    let genuine_solfege_german: &[(&str, &[&str])] = &[
        // Solfege
        ("Do", &["harm-root-C", "harm-qual-maj"]),
        (
            "Do#m7",
            &["harm-root-C", "harm-acc-#", "harm-qual-min", "harm-ext-7"],
        ),
        ("Ré", &["harm-root-D", "harm-qual-maj"]),
        ("Re7", &["harm-root-D", "harm-qual-dom", "harm-ext-7"]),
        ("Mi", &["harm-root-E", "harm-qual-maj"]),
        ("Mim7", &["harm-root-E", "harm-qual-min", "harm-ext-7"]),
        ("Fa", &["harm-root-F", "harm-qual-maj"]),
        (
            "Fa#m7b5",
            &["harm-root-F", "harm-acc-#", "harm-qual-halfdim"],
        ),
        ("Sol", &["harm-root-G", "harm-qual-maj"]),
        ("Sol7", &["harm-root-G", "harm-qual-dom", "harm-ext-7"]),
        ("La", &["harm-root-A", "harm-qual-maj"]),
        ("Lam7", &["harm-root-A", "harm-qual-min", "harm-ext-7"]),
        ("Si", &["harm-root-B", "harm-qual-maj"]),
        (
            "Sib7",
            &["harm-root-B", "harm-acc-b", "harm-qual-dom", "harm-ext-7"],
        ),
        // German
        ("H", &["harm-root-B", "harm-qual-maj"]),
        ("Hm7", &["harm-root-B", "harm-qual-min", "harm-ext-7"]),
        ("H7", &["harm-root-B", "harm-qual-dom", "harm-ext-7"]),
        ("Fis", &["harm-root-F", "harm-acc-#", "harm-qual-maj"]),
        (
            "Fism7",
            &["harm-root-F", "harm-acc-#", "harm-qual-min", "harm-ext-7"],
        ),
        (
            "Cis7",
            &["harm-root-C", "harm-acc-#", "harm-qual-dom", "harm-ext-7"],
        ),
        ("Es", &["harm-root-E", "harm-acc-b", "harm-qual-maj"]),
        (
            "Esmaj7",
            &["harm-root-E", "harm-acc-b", "harm-qual-maj", "harm-ext-7"],
        ),
        (
            "As7",
            &["harm-root-A", "harm-acc-b", "harm-qual-dom", "harm-ext-7"],
        ),
        ("Des", &["harm-root-D", "harm-acc-b", "harm-qual-maj"]),
        ("Ges", &["harm-root-G", "harm-acc-b", "harm-qual-maj"]),
    ];
    for &(raw, expected) in genuine_solfege_german {
        assert_v5_harm(raw, expected);
    }

    // 3. No Chord variants
    for nc in ["No Chord", "no chord", "N.C.", "NC", "n.c.", "NoChord"] {
        assert_v5_harm(nc, &["harm-nc"]);
    }

    // 4. Parameterized matrix across multiple roots for omit, Unicode symbols, and shorthands
    let roots: &[(&str, &[&str])] = &[
        ("C", &["harm-root-C"]),
        ("F#", &["harm-root-F", "harm-acc-#"]),
        ("F♯", &["harm-root-F", "harm-acc-#"]),
        ("Bb", &["harm-root-B", "harm-acc-b"]),
        ("B♭", &["harm-root-B", "harm-acc-b"]),
        ("Eb", &["harm-root-E", "harm-acc-b"]),
        ("G", &["harm-root-G"]),
    ];
    for &(root_txt, root_toks) in roots {
        let mut cases: Vec<(String, Vec<&str>)> = Vec::new();
        for (sfx, tail) in [
            ("omit1", &["harm-qual-maj", "harm-omit-1"][..]),
            ("omit3", &["harm-qual-maj", "harm-omit-3"]),
            ("omit5", &["harm-qual-maj", "harm-omit-5"]),
            ("Δ", &["harm-qual-maj", "harm-ext-7"]),
            ("△", &["harm-qual-maj", "harm-ext-7"]),
            ("▲", &["harm-qual-maj", "harm-ext-7"]),
            ("▵", &["harm-qual-maj", "harm-ext-7"]),
            ("ø", &["harm-qual-halfdim"]),
            ("Ø", &["harm-qual-halfdim"]),
            ("∅", &["harm-qual-halfdim"]),
            ("⌀", &["harm-qual-halfdim"]),
            ("°", &["harm-qual-dim"]),
            ("º", &["harm-qual-dim"]),
            ("o", &["harm-qual-dim"]),
            ("O", &["harm-qual-dim"]),
            ("−7", &["harm-qual-min", "harm-ext-7"]),
            ("–7", &["harm-qual-min", "harm-ext-7"]),
            ("—7", &["harm-qual-min", "harm-ext-7"]),
            ("7M", &["harm-qual-maj", "harm-ext-7"]),
            ("(maj7)", &["harm-qual-maj", "harm-ext-7"]),
            ("m7(11)", &["harm-qual-min", "harm-ext-7", "harm-add-11"]),
            ("+(maj7)", &["harm-qual-maj", "harm-ext-7", "harm-alt-#5"]),
            ("7/9", &["harm-qual-dom", "harm-ext-9"]),
            ("7/b9", &["harm-qual-dom", "harm-ext-7", "harm-alt-b9"]),
            ("7/♭9", &["harm-qual-dom", "harm-ext-7", "harm-alt-b9"]),
            ("m(♮7)", &["harm-qual-minmaj", "harm-ext-7"]),
            ("(ped)", &["harm-qual-ped"]),
        ] {
            let mut exp = root_toks.to_vec();
            exp.extend_from_slice(tail);
            cases.push((format!("{root_txt}{sfx}"), exp));
        }
        for (raw, exp) in &cases {
            assert_v5_harm(raw, exp);
        }
    }
}

#[test]
fn v5_full_musicxml_to_bekern_matrix_with_volta2_fadd4() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><root><root-step>F</root-step></root><kind text="Fadd2">major</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step></root><kind text="Fadd6">major</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step></root><kind text="Fadd9">major</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step></root><kind text="Fadd11">major</kind><degree><degree-value>11</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="1" type="start"/></barline>
      <harmony><root><root-step>F</root-step></root><kind text="Fadd13">major</kind><degree><degree-value>13</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step></root><kind text="Faug7">augmented-seventh</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step></root><kind text="Falt">dominant</kind></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>D</root-step></root><kind text="Domit3">major</kind></harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <barline location="right"><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
    <measure number="3">
      <barline location="left"><ending number="2" type="start"/></barline>
      <harmony><root><root-step>F</root-step></root><kind text="Fadd4">major</kind><degree><degree-value>4</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>E</root-step></root><kind text="Esus2">suspended-second</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>E</root-step></root><kind text="E7sus4">suspended-fourth</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>A</root-step></root><kind text="Asus4">suspended-fourth</kind></harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <barline location="right"><ending number="2" type="stop"/></barline>
    </measure>
    <measure number="4">
      <harmony><root><root-step>A</root-step></root><kind text="aug">augmented</kind></harmony>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>D</root-step></root><kind text="dim7">diminished-seventh</kind></harmony>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="Bb5">power</kind></harmony>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>G</root-step></root><kind text="7(b5)">dominant</kind><degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="5">
      <harmony><root><root-step>E</root-step></root><kind text="Emin7">minor-seventh</kind></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="Fa#m7b5">half-diminished</kind></harmony>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>E</root-step><root-alter>-1</root-alter></root><kind text="Esmaj7">major-seventh</kind></harmony>
      <note><pitch><step>E</step><alter>-1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>G</root-step></root><kind text="Solo">major</kind></harmony>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="6">
      <harmony><root><root-step>C</root-step></root><kind text="6" use-symbols="yes">suspended-fourth</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="7M">major-seventh</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="+(maj7)">major-seventh</kind><degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="7/b9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="7">
      <harmony><root><root-step>C</root-step></root><kind text="(ped)">pedal</kind></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>F</root-step></root><kind text="Fomit5">major</kind><degree><degree-value>5</degree-value><degree-alter>0</degree-alter><degree-type>subtract</degree-type></degree></harmony>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><root><root-step>C</root-step></root><kind text="7/9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
      <harmony><kind text="N.C.">none</kind></harmony>
      <note><rest/><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>"#;

    let ev1 = bekern_events(xml).expect("ev1");
    let hd1 = staff_headers(xml).expect("hd1");
    let (v5_1, _) = to_bekern_v5(&ev1, &hd1).expect("v5_1");
    let v5_str = v5_1.join(" ");

    // Volta-2 bar must preserve Fadd4 as F major add4 (never Fa + dd4 or dropped).
    assert!(
        v5_str.contains("volta-2 <harm-open> harm-root-F harm-qual-maj harm-add-4 <harm-close>"),
        "volta-2 Fadd4 missing or mangled:\n{v5_str}"
    );
    for expected_span in [
        "<harm-open> harm-root-F harm-qual-maj harm-add-2 <harm-close>",
        "<harm-open> harm-root-F harm-qual-maj harm-ext-6 <harm-close>",
        "<harm-open> harm-root-F harm-qual-maj harm-add-9 <harm-close>",
        "<harm-open> harm-root-F harm-qual-maj harm-add-11 <harm-close>",
        "<harm-open> harm-root-F harm-qual-maj harm-add-13 <harm-close>",
        "<harm-open> harm-root-F harm-qual-aug harm-ext-7 <harm-close>",
        "<harm-open> harm-root-F harm-qual-dom harm-ext-7 harm-alt-alt <harm-close>",
        "<harm-open> harm-root-D harm-qual-maj harm-omit-3 <harm-close>",
        "<harm-open> harm-root-E harm-qual-sus2 <harm-close>",
        "<harm-open> harm-root-E harm-qual-sus4 harm-ext-7 <harm-close>",
        "<harm-open> harm-root-A harm-qual-sus4 <harm-close>",
        "<harm-open> harm-root-A harm-qual-aug <harm-close>",
        "<harm-open> harm-root-D harm-qual-dim harm-ext-7 <harm-close>",
        "<harm-open> harm-root-B harm-acc-b harm-qual-pow <harm-close>",
        "<harm-open> harm-root-G harm-qual-dom harm-ext-7 harm-alt-b5 <harm-close>",
        "<harm-open> harm-root-E harm-qual-min harm-ext-7 <harm-close>",
        "<harm-open> harm-root-F harm-acc-# harm-qual-halfdim <harm-close>",
        "<harm-open> harm-root-E harm-acc-b harm-qual-maj harm-ext-7 <harm-close>",
        "<harm-open> harm-root-C harm-qual-sus4 harm-ext-6 <harm-close>",
        "<harm-open> harm-root-C harm-qual-maj harm-ext-7 <harm-close>",
        "<harm-open> harm-root-C harm-qual-maj harm-ext-7 harm-alt-#5 <harm-close>",
        "<harm-open> harm-root-C harm-qual-dom harm-ext-7 harm-alt-b9 <harm-close>",
        "<harm-open> harm-root-C harm-qual-ped <harm-close>",
        "<harm-open> harm-root-F harm-qual-maj harm-omit-5 <harm-close>",
        "<harm-open> harm-root-C harm-qual-dom harm-ext-9 <harm-close>",
        "<harm-open> harm-nc <harm-close>",
    ] {
        assert!(
            v5_str.contains(expected_span),
            "missing expected harmony span {expected_span:?} in:\n{v5_str}"
        );
    }
    assert!(
        !v5_str.contains("harm-root-G harm-qual-dim"),
        "`Solo` must never strip `Sol` into Gdim:\n{v5_str}"
    );

    let dec = decode_bekern_unmerged(&v5_str).expect("decode");
    let (sc, mut l) = parse_score(&dec).expect("parse");
    let xml2 = to_musicxml(&sc, &mut l);
    assert!(
        !has_errors(&validate_musicxml(&xml2)),
        "XML errors:\n{xml2}"
    );
    let ev2 = bekern_events(&xml2).expect("ev2");
    let hd2 = staff_headers(&xml2).expect("hd2");
    let (v5_2, _) = to_bekern_v5(&ev2, &hd2).expect("v5_2");
    assert_eq!(
        v5_1, v5_2,
        "volta-2 + full collision matrix roundtrip must be bit-identical"
    );
}
