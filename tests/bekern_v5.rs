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
        ("F#-7b5", &["harm-root-F", "harm-acc-#", "harm-qual-halfdim"]),
        ("B7b9", &["harm-root-B", "harm-qual-dom", "harm-ext-7", "harm-alt-b9"]),
        ("Gmaj7", &["harm-root-G", "harm-qual-maj", "harm-ext-7"]),
        ("N.C.", &["harm-nc"]),
        ("C/E", &["harm-root-C", "harm-qual-maj", "harm-slash", "harm-root-E"]),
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
        ("C♭maj7", &["harm-root-C", "harm-acc-b", "harm-qual-maj", "harm-ext-7"]),
        ("F♯m7♭5", &["harm-root-F", "harm-acc-#", "harm-qual-halfdim"]),
        // Extended qualities & modifiers
        ("C6/9", &["harm-root-C", "harm-qual-maj", "harm-ext-69"]),
        ("Cm(maj7)", &["harm-root-C", "harm-qual-minmaj", "harm-ext-7"]),
        ("Bbsus4", &["harm-root-B", "harm-acc-b", "harm-qual-sus4"]),
        ("Csus2", &["harm-root-C", "harm-qual-sus2"]),
        ("E7sus4", &["harm-root-E", "harm-qual-sus4", "harm-ext-7"]),
        ("G7alt", &["harm-root-G", "harm-qual-dom", "harm-ext-7", "harm-alt-alt"]),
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
    for leak in ["CI", "CV", "Cii", "C.bVII", "CSolM", "CRe7", "Andante", "Ctacet", "C?", "CQuestão"] {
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
    assert!(parse_harm_v5_tokens(&["harm-root-D", "harm-qual-halfdim", "harm-ext-7"], false).is_err());
    // Out-of-order modifiers forbidden
    assert!(
        parse_harm_v5_tokens(
            &["harm-root-G", "harm-qual-dom", "harm-ext-7", "harm-alt-b13", "harm-alt-#9"],
            false
        )
        .is_err()
    );
    // Strict decode fails on unclosed <harm-open> and orphan <harm-close>
    assert!(decode_bekern("<schema:full> clef-G-2 key+0 time-4-4 <harm-open> harm-root-C harm-qual-maj whole C 4 bar").is_err());
    assert!(decode_bekern("<schema:full> clef-G-2 key+0 time-4-4 <harm-close> whole C 4 bar").is_err());

    // Lenient mode recovers cleanly
    let (dec, w) = decode_bekern_unmerged_lenient(
        "<schema:full> clef-G-2 key+0 time-4-4 <harm-close> <harm-open> harm-root-C harm-qual-maj <harm-close> whole C 4 bar",
    )
    .expect("lenient recover");
    assert_eq!(w.orphan_closers, 1);
    assert!(dec.measure_attrs[0].timed_events.iter().any(|te| te.kind == "harm_v5"));

    // Legacy <harm> @0 ... </text_span> still works 100% identically!
    let legacy = "<schema:full> clef-G-2 key+0 time-4-4 voice-1 whole C 4 bar <harm> @0 C6/9 </text_span>";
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

    assert!(!v5_str.contains("<harm>"), "v5 must emit zero legacy <harm>:\n{v5_str}");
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
    assert!(!has_errors(&validate_musicxml(&xml_out)), "XML errors:\n{xml_out}");
    let off2 = format!("<offset>{}</offset>", 2 * sc.divisions as i64);
    assert_eq!(xml_out.matches(&off2).count(), 2, "expected 2 beat-2 offsets:\n{xml_out}");
    assert!(
        xml_out.contains(&format!(
            "<harmony><root><root-step>A</root-step></root><kind text=\"7\">dominant</kind>{off2}</harmony>"
        )),
        "missing A7 with {off2}:\n{xml_out}"
    );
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
        vec!["tempo-unit-quarter", "bpm-1", "bpm-0", "bpm-8", "bpm-dash", "bpm-1", "bpm-2", "bpm-0"]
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
    assert_eq!(p_it.format_words().as_deref(), Some("Allegro ma non troppo"));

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

    // 6. Unusual prose fallback (alone and paired with native metronome)
    let r_prose = canonicalize_tempo_items_v5(&["Modéré (sans lenteur)"]);
    assert_eq!(
        r_prose,
        vec![TempoV5Routing::Prose("Modéré (sans lenteur)".to_string())]
    );

    let r_split = canonicalize_tempo_items_v5(&["Modéré (sans lenteur)", "quarter=84"]);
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
            assert_eq!(prose_words, "Modéré (sans lenteur)");
        }
        other => panic!("expected Split routing, got {other:?}"),
    }

    // 7. Corrupt fragments dropped + metric modulation routed to <tempo-eq>
    assert!(canonicalize_tempo_items_v5(&[".5", "T", "quarter="]).is_empty());
    let r_eq = canonicalize_tempo_items_v5(&["♪ = ♪"]);
    assert_eq!(r_eq, vec![TempoV5Routing::TempoEq("eighth eq-equals eighth".to_string())]);

    // 8. Strict tempo FSA accepts 420..500 and rejects invalid spans (> 500 BPM)
    assert!(parse_tempo_v5_tokens(&[], false).is_err());
    assert!(parse_tempo_v5_tokens(&["tempo-unit-quarter", "bpm-0", "bpm-9", "bpm-0"], false).is_err());
    assert!(
        parse_tempo_v5_tokens(
            &["tempo-unit-quarter", "bpm-1", "bpm-2", "bpm-0", "bpm-dash", "bpm-1", "bpm-0", "bpm-0"],
            false
        )
        .is_err()
    );
    assert!(
        parse_tempo_v5_tokens(&["tempo-unit-eighth", "bpm-4", "bpm-4", "bpm-0"], false).is_ok()
    );
    assert!(
        parse_tempo_v5_tokens(&["tempo-unit-eighth", "bpm-5", "bpm-0", "bpm-0"], false).is_ok()
    );
    assert!(
        parse_tempo_v5_tokens(
            &["tempo-unit-quarter", "bpm-5", "bpm-0", "bpm-1"],
            false
        )
        .is_err()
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
            word_tokens: vec![
                "tempo-tres",
                "tempo-modere",
                "tempo-sans",
                "tempo-lenteur",
            ],
            metronome: None,
        })]
    );
    let r_alias = canonicalize_tempo_items_v5(&["L’istesso tempo, commodo, appassionata, fröhlich"]);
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
    assert!(matches!(r_about.as_slice(), [TempoV5Routing::Native(p)] if p.word_tokens == ["tempo-medium-up", "tempo-swing"] && p.metronome.is_some_and(|m| m.circa && m.bpm1 == 240)));
    let r_around = canonicalize_tempo_items_v5(&["quarter=around 132"]);
    assert!(matches!(r_around.as_slice(), [TempoV5Routing::Native(p)] if p.metronome.is_some_and(|m| m.circa && m.bpm1 == 132)));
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
        <direction-type><words>Modéré (sans lenteur)</words></direction-type>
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
    // zero <harm>, and routes ONLY "Modéré (sans lenteur)" to <tempo> while keeping 108-120 native!
    let (v5_toks, _) = to_bekern_v5(&events, &headers).expect("to_bekern_v5");
    let v5_str = v5_toks.join(" ");
    assert!(!v5_str.contains("<harm>"), "v5 must not emit legacy <harm>:\n{v5_str}");
    assert!(v5_str.contains("<tempo-open> tempo-allegro tempo-ma tempo-non tempo-troppo tempo-unit-half bpm-1 bpm-1 bpm-2 <tempo-close>"), "m1 tempo:\n{v5_str}");
    assert!(v5_str.contains("<tempo-open> tempo-med tempo-jazz tempo-unit-quarter-dot bpm-8 bpm-4 <tempo-close>"), "m2 tempo:\n{v5_str}");
    assert!(v5_str.contains("<tempo-open> tempo-unit-quarter bpm-ca bpm-9 bpm-6 <tempo-close>"), "m3 tempo:\n{v5_str}");
    assert!(v5_str.contains("<tempo-open> tempo-unit-quarter bpm-1 bpm-0 bpm-8 bpm-dash bpm-1 bpm-2 bpm-0 <tempo-close>"), "m4 native metronome:\n{v5_str}");
    assert!(v5_str.contains("<tempo> @"), "m4 unusual prose fallback:\n{v5_str}");
    assert!(v5_str.contains("Modéré (sans lenteur)"), "m4 prose text:\n{v5_str}");
    assert!(v5_str.contains("<harm-open> harm-root-A harm-qual-min harm-ext-7 <harm-close> <harm-open> harm-off-2 harm-root-E harm-qual-min <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-root-F harm-acc-# harm-qual-halfdim <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-root-B harm-qual-dom harm-ext-7 harm-alt-b9 <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-root-G harm-qual-maj harm-ext-7 <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-nc <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-root-C harm-qual-maj harm-slash harm-root-E <harm-close>"));
    assert!(v5_str.contains("<harm-open> harm-root-G harm-qual-dom harm-ext-7 harm-alt-#9 harm-alt-b13 <harm-close>"));

    // Decode v5 -> MusicXML 3.1 + MSCX + MSCZ
    let dec = decode_bekern_unmerged(&v5_str).expect("decode v5");
    let (sc, mut losses) = parse_score(&dec).expect("parse v5");
    let xml_out = to_musicxml(&sc, &mut losses);
    assert!(!has_errors(&validate_musicxml(&xml_out)), "XML errors:\n{xml_out}");

    // Verify MusicXML 3.1 contains all rich harmony & tempo elements!
    assert!(xml_out.contains("<direction-type><words>Allegro ma non troppo</words></direction-type><direction-type><metronome><beat-unit>half</beat-unit><per-minute>112</per-minute></metronome></direction-type>"));
    assert!(xml_out.contains("<sound tempo=\"224\"/>"));
    assert!(xml_out.contains("<direction-type><words>Med. Jazz</words></direction-type><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>84</per-minute></metronome></direction-type>"));
    assert!(xml_out.contains("<sound tempo=\"126\"/>"));
    assert!(xml_out.contains("<per-minute>ca. 96</per-minute>"));
    assert!(xml_out.contains("<sound tempo=\"96\"/>"));
    assert!(xml_out.contains("<per-minute>108-120</per-minute>"));
    assert!(xml_out.contains("<sound tempo=\"114\"/>"));
    assert!(xml_out.contains("<words>Modéré (sans lenteur)</words>"));
    assert!(xml_out.contains("<kind text=\"m7b5\">half-diminished</kind>"));
    assert!(xml_out.contains("<degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>"));
    assert!(xml_out.contains("<degree><degree-value>9</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree><degree><degree-value>13</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>"));
    assert!(xml_out.contains("<kind text=\"N.C.\">none</kind>"));
    assert!(xml_out.contains("<bass><bass-step>E</bass-step></bass>"));

    // Verify MSCX + MSCZ valid
    let mut mscx_losses = LossTable::default();
    let mscx = to_mscx(&sc, &mut mscx_losses);
    assert!(mscx.contains("<sym>metNoteHalfUp</sym> = 112"), "MSCX half=112:\n{mscx}");
    assert!(mscx.contains("<sym>metNoteQuarterUp</sym><sym>metAugmentationDot</sym> = 84"), "MSCX quarter.=84:\n{mscx}");
    assert!(mscx.contains("<Harmony>\n            <name>N.C.</name>\n            </Harmony>"));
    assert!(mscx.contains("<Harmony>\n            <root>14</root>\n            <base>18</base>\n            </Harmony>"));
    let mscz = pack_mscz(&sc, &mscx).expect("pack mscz");
    assert!(!has_errors(&validate_mscz(&mscz)), "MSCZ validation errors");

    // Roundtrip MusicXML -> bekern v5 again: must produce IDENTICAL v5 token stream!
    let rt_events = bekern_events(&xml_out).expect("re-import events");
    let rt_headers = staff_headers(&xml_out).expect("re-import headers");
    let (rt_v5_toks, _) = to_bekern_v5(&rt_events, &rt_headers).expect("re-emit v5");
    assert_eq!(rt_v5_toks, v5_toks, "MusicXML -> v5 -> MusicXML -> v5 must be bit-identical!");
}
