//! Untrusted-input security and edge-case hardening tests.

use std::io::{Cursor, Write};

use mscz::{
    has_errors, is_empty_score_input, pack_mscz_bytes, parse_score, read_mscz, to_musicxml,
    validate_mscz, validate_musicxml, FullMeasureExt, MeasureAttr, NoteInput, PartInput,
    ScoreInput, TimeSig, TimedEvent, MAX_MSCZ_ENTRY_BYTES,
};

// ---------------------------------------------------------------------------
// 1. Untrusted / malformed MusicXML + multi-byte UTF-8
// ---------------------------------------------------------------------------

#[test]
fn validate_musicxml_untrusted_malformed_and_utf8_no_panic() {
    let cases = [
        "",
        "not xml at all",
        "<?xml version=\"1.0\"?>",
        "<score-partwise version=\"3.1\">",
        // Multi-byte UTF-8 right around `<score-partwise` (+200 byte window) and `&` (+8 byte window)
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"3.1\"><!-- 🎼🎵🎶🎹🎻🎺🎸🥁🎷 — “curly quotes” &amp; Ümläuts öäüß naïve café résumé 日本語 한국어 -->",
        // Unescaped `&` immediately followed by multi-byte UTF-8 emojis/umlauts/curly quotes
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"3.1\"><work><work-title>&🎼</work-title></work></score-partwise>",
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"3.1\"><work><work-title>&“ö”</work-title></work></score-partwise>",
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"3.1\"><work><work-title>&",
        // Unclosed <measure>
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"3.1\"><part id=\"P1\"><measure number=\"1\"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note>",
        // Adversarial overflow values in divisions / beats / duration
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"3.1\"><part id=\"P1\"><measure number=\"1\"><attributes><divisions>9223372036854775807</divisions><time><beats>9223372036854775807</beats><beat-type>4</beat-type></time></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>9223372036854775807</duration></note><note><pitch><step>D</step><octave>4</octave></pitch><duration>9223372036854775807</duration></note></measure></part></score-partwise>",
        // Garbage tags with multi-byte UTF-8 right after `<`
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<score-partwise version=\"3.1\"><part id=\"P1\"><measure number=\"1\"><🎼/><ü><“note”><duration>bad</duration></measure></part></score-partwise>",
    ];

    for (idx, xml) in cases.iter().enumerate() {
        let issues = validate_musicxml(xml);
        assert!(
            !issues.is_empty(),
            "case {idx} should produce at least one validation issue"
        );
    }
}

#[test]
fn validate_musicxml_valid_multibyte_utf8_and_note_attrs() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Frühlingslied — “Café” 🎼 &amp; naïve</work-title></work>
  <part-list><score-part id="P1"><part-name>Sänger 🎵</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note default-x="10">
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>8</duration>
        <lyric><text>Schön “la” 🎶</text></lyric>
      </note>
      <note default-x="42.5">
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>8</duration>
      </note>
    </measure>
  </part>
</score-partwise>"#;

    let issues = validate_musicxml(xml);
    assert!(
        !has_errors(&issues),
        "valid UTF-8 + attributed <note> should have no errors: {issues:?}"
    );
}

#[test]
fn validate_musicxml_unclosed_note_and_attributed_note_missing_pitch() {
    // Unclosed <note> at end of measure must not panic.
    let unclosed = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>1</beats><beat-type>4</beat-type></time></attributes>
      <note default-x="10"><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration>
    </measure>
  </part>
</score-partwise>"#;
    let _ = validate_musicxml(unclosed);

    // <note default-x="10"> without <step>/<octave> or <rest/> must be caught.
    let missing_pitch = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>1</beats><beat-type>4</beat-type></time></attributes>
      <note default-x="10"><duration>1</duration></note>
    </measure>
  </part>
</score-partwise>"#;
    let issues = validate_musicxml(missing_pitch);
    assert!(
        issues.iter().any(|i| i.code == "xml-pitch"),
        "expected xml-pitch error for attributed <note> missing pitch, got {issues:?}"
    );
}

// ---------------------------------------------------------------------------
// 2. Pickup <Measure len="1/4"> validation in .mscz
// ---------------------------------------------------------------------------

#[test]
fn validate_mscz_accepts_pickup_measure_with_len_attribute() {
    let mscx = r#"<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Staff id="1">
      <Measure len="1/4">
        <voice>
          <Chord>
            <durationType>quarter</durationType>
            <Note><pitch>60</pitch><tpc>14</tpc></Note>
          </Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>
"#;
    let bytes = build_raw_mscz("pickup.mscx", mscx.as_bytes(), None);
    let issues = validate_mscz(&bytes);
    assert!(
        !has_errors(&issues),
        "pickup <Measure len=\"1/4\"> should validate cleanly, got {issues:?}"
    );
    let contents = read_mscz(&bytes).expect("read_mscz should succeed on pickup measure");
    assert!(contents.mscx.contains("<Measure len=\"1/4\">"));
}

// ---------------------------------------------------------------------------
// 3. parse_score numeric & structural hardening
// ---------------------------------------------------------------------------

#[test]
fn parse_score_rejects_non_finite_negative_zero_and_huge_values() {
    let bad_notes = [
        ("NaN onset", NoteInput::note("C4", f64::NAN, 1.0)),
        ("NaN dur", NoteInput::note("C4", 0.0, f64::NAN)),
        ("+Infinity onset", NoteInput::note("C4", f64::INFINITY, 1.0)),
        (
            "-Infinity onset",
            NoteInput::note("C4", f64::NEG_INFINITY, 1.0),
        ),
        ("+Infinity dur", NoteInput::note("C4", 0.0, f64::INFINITY)),
        (
            "-Infinity dur",
            NoteInput::note("C4", 0.0, f64::NEG_INFINITY),
        ),
        ("negative onset", NoteInput::note("C4", -0.25, 1.0)),
        ("zero dur", NoteInput::note("C4", 0.0, 0.0)),
        ("negative dur", NoteInput::note("C4", 0.0, -1.0)),
        ("huge onset 1e15", NoteInput::note("C4", 1e15, 1.0)),
        ("huge dur 1e15", NoteInput::note("C4", 0.0, 1e15)),
        ("onset just over 1e7", NoteInput::note("C4", 1e7 + 1.0, 1.0)),
        ("dur just over 1e7", NoteInput::note("C4", 0.0, 1e7 + 1.0)),
        (
            "tiny dur rounding to 0 ticks",
            NoteInput::note("C4", 0.0, 1e-12),
        ),
    ];

    for (label, note) in bad_notes {
        let input = ScoreInput {
            notes: vec![note],
            ..Default::default()
        };
        let res = parse_score(&input);
        assert!(res.is_err(), "expected Err for {label}, got Ok");
    }
}

// ---------------------------------------------------------------------------
// 4. Truncated / corrupted zip bytes & zip-bomb size guard
// ---------------------------------------------------------------------------

#[test]
fn read_and_validate_mscz_handle_truncated_and_corrupted_bytes() {
    // Build a real valid .mscz, then test every prefix truncation and byte corruption.
    let input = ScoreInput {
        title: Some("Corrupt Test".into()),
        notes: vec![NoteInput::note("C4", 0.0, 4.0)],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).unwrap();
    let valid = pack_mscz_bytes(&score, &mut losses).unwrap();
    assert!(!has_errors(&validate_mscz(&valid)));

    // Empty and garbage inputs
    for garbage in [
        &b""[..],
        &b"PK"[..],
        &b"PK\x03\x04"[..],
        &b"PK\x03\x04\x14\x00\x00\x00\x08\x00"[..],
        &b"not a zip file at all"[..],
    ] {
        assert!(read_mscz(garbage).is_err());
        assert!(has_errors(&validate_mscz(garbage)));
    }

    // Truncated at various offsets
    for cut in [1, 16, valid.len() / 3, valid.len() / 2, valid.len() - 1] {
        let slice = &valid[..cut];
        assert!(
            read_mscz(slice).is_err(),
            "truncated zip at {cut} bytes should fail read_mscz"
        );
        assert!(
            has_errors(&validate_mscz(slice)),
            "truncated zip at {cut} bytes should report error in validate_mscz"
        );
    }

    // Corrupted middle payload bytes
    let mut corrupted = valid.clone();
    let mid = corrupted.len() / 2;
    let end = (mid + 8).min(corrupted.len());
    for b in &mut corrupted[mid.saturating_sub(8)..end] {
        *b ^= 0xFF;
    }
    assert!(read_mscz(&corrupted).is_err());
    assert!(has_errors(&validate_mscz(&corrupted)));
}

#[test]
fn read_and_validate_mscz_reject_zip_bomb_entries() {
    let over_limit = (MAX_MSCZ_ENTRY_BYTES + 1024) as usize;
    let mscx_bomb = build_deflated_bomb_mscz("bomb.mscx", over_limit, None);
    let err = read_mscz(&mscx_bomb).expect_err("zip bomb .mscx must be rejected by read_mscz");
    assert!(
        err.contains("exceeds maximum uncompressed size"),
        "unexpected error message: {err}"
    );
    let issues = validate_mscz(&mscx_bomb);
    assert!(
        has_errors(&issues),
        "zip bomb .mscx must be rejected by validate_mscz: {issues:?}"
    );

    let mss_bomb = build_deflated_bomb_mscz("ok.mscx", 0, Some(("score_style.mss", over_limit)));
    let err = read_mscz(&mss_bomb).expect_err("zip bomb .mss must be rejected by read_mscz");
    assert!(
        err.contains("exceeds maximum uncompressed size"),
        "unexpected error message: {err}"
    );
    let issues = validate_mscz(&mss_bomb);
    assert!(
        has_errors(&issues),
        "zip bomb .mss must be rejected by validate_mscz: {issues:?}"
    );
}

// ---------------------------------------------------------------------------
// 5. Empty score, empty part, and microtone flat preservation
// ---------------------------------------------------------------------------

#[test]
fn empty_score_and_empty_part_handling() {
    // Completely empty score
    let empty = ScoreInput::default();
    assert!(is_empty_score_input(&empty));
    assert!(parse_score(&empty).is_err());

    // Score with only empty parts
    let all_empty_parts = ScoreInput {
        parts: vec![
            PartInput {
                name: "Violin".into(),
                notes: vec![],
                ..Default::default()
            },
            PartInput {
                name: "Cello".into(),
                notes: vec![],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    assert!(is_empty_score_input(&all_empty_parts));
    assert!(parse_score(&all_empty_parts).is_err());

    // Score with one empty part and one populated part: empty part is skipped cleanly
    let mixed = ScoreInput {
        parts: vec![
            PartInput {
                name: "Silent".into(),
                notes: vec![],
                ..Default::default()
            },
            PartInput {
                name: "Piano".into(),
                notes: vec![NoteInput::note("C4", 0.0, 4.0)],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    assert!(!is_empty_score_input(&mixed));
    let (score, mut losses) = parse_score(&mixed).expect("mixed parts should parse");
    assert_eq!(score.parts.len(), 1);
    assert_eq!(score.parts[0].name, "Piano");
    let xml = to_musicxml(&score, &mut losses);
    assert!(!has_errors(&validate_musicxml(&xml)));
}

#[test]
fn microtone_flat_spelling_preserved_in_parse_and_musicxml() {
    let input = ScoreInput {
        notes: vec![NoteInput::note("Bb4+10c", 0.0, 4.0)],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).expect("Bb4+10c should parse");
    let note = &score.parts[0].groups[0].members[0];
    assert_eq!(note.step, 'B');
    assert_eq!(note.alter, -1);
    assert_eq!(note.octave, 4);
    assert_eq!(note.midi, 70);
    assert!(
        losses
            .entries
            .iter()
            .any(|e| e.kind == "pitch-microtone-rounded"),
        "expected microtone rounding loss entry"
    );

    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains("<step>B</step>"));
    assert!(xml.contains("<alter>-1</alter>"));
    assert!(xml.contains("<octave>4</octave>"));
    assert!(!has_errors(&validate_musicxml(&xml)));
}

// ---------------------------------------------------------------------------
// 6. R1 hardening regressions (voice/tuplet bounds, XML escaping, grand-staff
//    transpose, mixed-subdivision tuplet, mscx_import, instrument k_ref,
//    post-sys <group>/<transpose>, staff-scoped skipped_* maps)
// ---------------------------------------------------------------------------

#[cfg(feature = "bekern")]
#[test]
fn voice_and_tuplet_bounds_prevent_oom_and_overflow() {
    let huge_voice = "clef-G-2 key+0 time-4-4 voice-1000000000 quarter C 4 bar";
    assert!(mscz::decode::decode_bekern_unmerged(huge_voice).is_err());
    let (decoded, warnings) = mscz::decode::decode_bekern_unmerged_lenient(huge_voice).unwrap();
    assert!(warnings.skipped_tokens >= 1);
    let total_notes: usize =
        decoded.notes.len() + decoded.parts.iter().map(|p| p.notes.len()).sum::<usize>();
    assert_eq!(total_notes, 1);

    let over_cap_voice = "clef-G-2 key+0 time-4-4 voice-65 quarter C 4 bar";
    assert!(mscz::decode::decode_bekern_unmerged(over_cap_voice).is_err());

    for bad_tup in [
        "clef-G-2 key+0 time-4-4 tuplet-start-999999999-1 quarter C 4 tuplet-stop bar",
        "clef-G-2 key+0 time-4-4 tup-open-200:1 quarter C 4 tup-close bar",
        "clef-G-2 key+0 time-4-4 tup-open 200 1 quarter C 4 tup-close bar",
    ] {
        assert!(
            mscz::decode::decode_bekern_unmerged(bad_tup).is_err(),
            "expected strict error for {bad_tup}"
        );
        let (_, w) = mscz::decode::decode_bekern_unmerged_lenient(bad_tup).unwrap();
        assert!(w.skipped_tokens >= 1);
    }
}

#[cfg(feature = "bekern")]
#[test]
fn post_sys_multistaff_header_handles_group_and_transpose() {
    let stream = "<schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <staff> voice-1 whole D 4 bar <sys> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole E 5 <staff> voice-1 whole F 4 bar";
    let decoded = mscz::decode::decode_bekern_unmerged(stream).expect("post-sys group+transpose");
    assert_eq!(decoded.parts.len(), 2);
    assert_eq!(
        decoded.parts[1].full.as_deref().and_then(|f| f.transpose),
        Some((-1, -2))
    );
    // Courtesy repeat of opening transpose on system 2 should not create a spurious mid-piece change.
    assert!(decoded.parts[1].measure_attrs.iter().all(|a| a
        .full
        .as_deref()
        .and_then(|f| f.transpose)
        .is_none()));
}

#[test]
fn musicxml_escapes_dynamic_allowlist_and_note_metadata_and_grand_staff_transpose() {
    let mut n = NoteInput::note("C4", 0.0, 4.0);
    n.full = Some(Box::new(mscz::FullNoteExt {
        stem: Some("up<x>".into()),
        notehead: Some("diamond&1".into()),
        beam: Some("begin\"1".into()),
        lyrics: vec![(1, Some("single<y>".into()), "la&ti".into(), false)],
        ..Default::default()
    }));
    let input = ScoreInput {
        parts: vec![
            PartInput {
                name: "RH".into(),
                clef_sign: Some('G'),
                clef_line: Some(2),
                full: Some(Box::new(mscz::FullPartExt {
                    group_symbol: Some("brace<g>".into()),
                    ..Default::default()
                })),
                measure_attrs: vec![
                    mscz::MeasureAttr {
                        measure: 1,
                        dynamic: Some("fz<bad>&".into()),
                        ..Default::default()
                    },
                    mscz::MeasureAttr {
                        measure: 2,
                        full: Some(Box::new(mscz::FullMeasureExt {
                            transpose: Some((-1, -2)),
                            ..Default::default()
                        })),
                        ..Default::default()
                    },
                ],
                notes: vec![n, NoteInput::note("D4", 4.0, 4.0)],
                ..Default::default()
            },
            PartInput {
                name: "LH".into(),
                clef_sign: Some('F'),
                clef_line: Some(4),
                notes: vec![
                    NoteInput::note("C3", 0.0, 4.0),
                    NoteInput::note("G2", 4.0, 4.0),
                ],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).unwrap();
    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains("<other-dynamics>fz&lt;bad&gt;&amp;</other-dynamics>"));
    assert!(xml.contains("<stem>up&lt;x&gt;</stem>"));
    assert!(xml.contains("<notehead>diamond&amp;1</notehead>"));
    assert!(xml.contains("<beam number=\"1\">begin&quot;1</beam>"));
    assert!(xml.contains("<syllabic>single&lt;y&gt;</syllabic>"));
    assert!(xml.contains("<group-symbol>brace&lt;g&gt;</group-symbol>"));
    assert!(
        xml.contains("<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>"),
        "grand-staff measure 2 must emit mid-piece transpose: {xml}"
    );
}

#[test]
fn mscx_mixed_subdivision_tuplet_uses_true_unit_base() {
    // 3:2 eighth-triplet containing [quarter, 16th, 16th] = 3 eighths written -> 1 beat performed.
    let mut n1 = NoteInput::note("C4", 0.0, 2.0 / 3.0);
    n1.tuplet = Some((3, 2));
    let mut n2 = NoteInput::note("D4", 2.0 / 3.0, 1.0 / 6.0);
    n2.tuplet = Some((3, 2));
    let mut n3 = NoteInput::note("E4", 5.0 / 6.0, 1.0 / 6.0);
    n3.tuplet = Some((3, 2));
    let n4 = NoteInput::note("F4", 1.0, 3.0);
    let input = ScoreInput {
        notes: vec![n1, n2, n3, n4],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).unwrap();
    let mscx = mscz::to_mscx(&score, &mut losses);
    assert_eq!(
        mscx.matches("<Tuplet>").count(),
        1,
        "expected 1 Tuplet:\n{mscx}"
    );
    assert_eq!(mscx.matches("<endTuplet/>").count(), 1);
    assert!(
        mscx.contains("<baseNote>eighth</baseNote>"),
        "mscx:\n{mscx}"
    );
}

#[test]
fn mscx_import_clamps_dots_combines_nested_tuplets_and_parses_instrument_change() {
    let mscx = r#"<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Division>480</Division>
    <Part id="1">
      <Staff><StaffType group="pitched"><name>stdNormal</name></StaffType></Staff>
      <Instrument><longName>Flute</longName></Instrument>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <InstrumentChange>
            <Instrument>
              <longName>Clarinet in Bb</longName>
              <transposeDiatonic>-1</transposeDiatonic>
              <transposeChromatic>-2</transposeChromatic>
            </Instrument>
            <text>To Clarinet in Bb</text>
          </InstrumentChange>
          <Tuplet><normalNotes>2</normalNotes><actualNotes>3</actualNotes><baseNote>eighth</baseNote></Tuplet>
          <Tuplet><normalNotes>2</normalNotes><actualNotes>3</actualNotes><baseNote>16th</baseNote></Tuplet>
          <Chord><dots>99</dots><durationType>eighth</durationType><Note><pitch>60</pitch><tpc>14</tpc></Note></Chord>
          <endTuplet/>
          <endTuplet/>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>"#;
    let imported = mscz::mscx_import::import_mscx(mscx).expect("import mscx");
    let part = &imported.parts[0];
    assert_eq!(part.notes.len(), 1);
    assert!(part.notes[0].dur.is_finite() && part.notes[0].dur > 0.0);
    assert_eq!(part.notes[0].tuplet, Some((9, 4)));
    let mf = part.measure_attrs[0]
        .full
        .as_deref()
        .expect("FullMeasureExt for InstrumentChange");
    assert!(mf.inst_change);
    assert_eq!(mf.inst_change_name.as_deref(), Some("Clarinet in Bb"));
    assert_eq!(mf.transpose, Some((-1, -2)));
}

#[test]
fn instrument_k_ref_ignores_unmatched_parts() {
    let mut score = ScoreInput {
        parts: vec![
            PartInput {
                name: "ZzzUnknownPart99".into(),
                key_fifths: Some(3),
                notes: vec![NoteInput::note("A4", 0.0, 4.0)],
                ..Default::default()
            },
            PartInput {
                name: "Clarinet in Bb".into(),
                key_fifths: Some(2),
                notes: vec![NoteInput::note("D4", 0.0, 4.0)],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let summary = mscz::instrument::resolve_score_instruments(&mut score, &[]);
    assert_eq!(summary.reference_key_fifths, None);
    assert_eq!(summary.matched_parts, 1);
}

#[cfg(feature = "wasm")]
#[test]
fn r2_wasm_sys2_staff1_change_emits_full_header_run_without_leaking_to_staff0() {
    // System 2 changes staff 1's clef, key, and transpose while staff 0 is unchanged.
    let raw = "<bos> <schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <staff> voice-1 whole D 4 bar <sys> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-F-4 key-1 <transpose> -2 -3 voice-1 whole E 5 <staff> voice-1 whole F 3 bar-light-heavy <eos>";
    let stitched = mscz::wasm::stitch_uni_bekern(raw);
    let score_in = mscz::decode::decode_bekern_unmerged(&stitched).unwrap();
    assert_eq!(score_in.parts.len(), 2);
    // Staff 0 must NOT receive staff 1's clef-F-4, key-1, or transpose (-2, -3).
    let p0_m2 = score_in.parts[0]
        .measure_attrs
        .iter()
        .find(|a| a.measure == 2);
    assert_ne!(
        p0_m2.and_then(|a| a.clef_sign),
        Some('F'),
        "staff 1 clef leaked onto staff 0: {stitched}"
    );
    assert_ne!(
        p0_m2.and_then(|a| a.key_fifths),
        Some(-1),
        "staff 1 key leaked onto staff 0: {stitched}"
    );
    assert_ne!(
        p0_m2
            .and_then(|a| a.full.as_deref())
            .and_then(|f| f.transpose),
        Some((-2, -3)),
        "staff 1 transpose leaked onto staff 0: {stitched}"
    );
    // Staff 1 MUST receive clef-F-4, key-1, and transpose (-2, -3) on measure 2.
    let p1_m2 = score_in.parts[1]
        .measure_attrs
        .iter()
        .find(|a| a.measure == 2)
        .expect("staff 1 measure 2 attrs missing");
    assert_eq!(p1_m2.clef_sign, Some('F'));
    assert_eq!(p1_m2.key_fifths, Some(-1));
    assert_eq!(
        p1_m2.full.as_deref().and_then(|f| f.transpose),
        Some((-2, -3))
    );
}

#[cfg(feature = "bekern")]
#[test]
fn r2_stitch_pages_bekern_full_preserves_schema_and_per_staff_headers() {
    let p1 = "<bos> <schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <staff> voice-1 whole D 4 bar <eos>";
    let p2 = "<bos> <schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole E 5 <staff> voice-1 whole F 4 bar-light-heavy <eos>";
    let stitched = mscz::bekern::stitch_pages_bekern(&[p1, p2]);
    let parts: Vec<&str> = stitched.split(" <page> ").collect();
    assert_eq!(parts.len(), 2, "stitched: {stitched}");
    assert!(
        parts[1].starts_with("<schema:full> "),
        "Page 2 must start with <schema:full>, never injected scalar key: {}",
        parts[1]
    );
    assert!(
        parts[1].contains("key+0 time-4-4"),
        "Page 2 should carry time-4-4 on staff 0: {}",
        parts[1]
    );
    assert!(
        parts[1].contains("key+2 <transpose> -1 -2"),
        "Page 2 should keep staff 1 key+2 and transpose: {}",
        parts[1]
    );
    let score_in = mscz::decode::decode_bekern_unmerged(&stitched).unwrap();
    assert_eq!(score_in.parts.len(), 2);
}

#[cfg(feature = "bekern")]
#[test]
fn r2_decode_active_transposes_and_part_name_stop_guard() {
    // Clarinet switches Bb (-1,-2) -> A (-2,-3) in m2, then System 2 (m3) returns to Bb (-1,-2)
    // and System 3 (m4) repeats courtesy Bb (-1,-2) which should NOT re-emit a change.
    // Also includes an unclosed body `<part_name> Flute <staff>` to verify the body stop-token guard.
    let bekern = "<schema:full> <part> clef-G-2 key+0 time-4-4 <part> <part_name> Clarinet </text_span> clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <part_name> Flute <staff> voice-1 whole D 4 bar voice-1 whole E 5 <staff> <inst-change> <transpose> -2 -3 voice-1 whole F 4 bar <sys> clef-G-2 key+0 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole G 5 <staff> voice-1 whole A 4 bar <sys> clef-G-2 key+0 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <staff> voice-1 whole B 4 bar-light-heavy";
    let score_in = mscz::decode::decode_bekern_unmerged(bekern).unwrap();
    assert_eq!(score_in.parts.len(), 2);
    // Body <part_name> unclosed before <staff> must stop at <staff> and not swallow staff 1's notes.
    assert_eq!(score_in.parts[0].name, "Flute");
    assert_eq!(score_in.parts[1].name, "Clarinet");
    assert_eq!(score_in.parts[1].notes.len(), 4);
    // m2: switch to A (-2, -3)
    assert_eq!(
        score_in.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 2)
            .and_then(|a| a.full.as_deref())
            .and_then(|f| f.transpose),
        Some((-2, -3))
    );
    // m3: return to Bb (-1, -2) MUST be emitted (not suppressed by leading_part_ext == (-1, -2))
    assert_eq!(
        score_in.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 3)
            .and_then(|a| a.full.as_deref())
            .and_then(|f| f.transpose),
        Some((-1, -2))
    );
    // m4: courtesy repeat of Bb (-1, -2) should NOT emit a redundant transpose change
    assert_eq!(
        score_in.parts[1]
            .measure_attrs
            .iter()
            .find(|a| a.measure == 4)
            .and_then(|a| a.full.as_deref())
            .and_then(|f| f.transpose),
        None
    );
}

#[test]
fn r2_parse_score_caps_xml_escaping_and_mscx_instrument_change() {
    // Cap divisions > 8_168_160 and beats > 256 and invalid measure_attrs.time
    let mut bad_div = ScoreInput {
        divisions: 8_168_161,
        notes: vec![NoteInput::note("C4", 0.0, 4.0)],
        ..Default::default()
    };
    assert!(parse_score(&bad_div).is_err());
    bad_div.divisions = 480;
    bad_div.time = Some(TimeSig {
        beats: 300,
        beat_type: 4,
    });
    assert!(parse_score(&bad_div).is_err());
    bad_div.time = Some(TimeSig {
        beats: 4,
        beat_type: 4,
    });
    bad_div.measure_attrs.push(MeasureAttr {
        measure: 1,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 7,
        }),
        ..Default::default()
    });
    assert!(parse_score(&bad_div).is_err());

    // Validate/escape hairpin-num & volta <ending number="..."> + standalone beat-0 & mid-bar <InstrumentChange> in to_mscx
    let score_in = ScoreInput {
        divisions: 480,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        parts: vec![PartInput {
            name: "Clarinet".to_string(),
            notes: vec![
                NoteInput::note("C4", 0.0, 2.0),
                NoteInput::note("D4", 2.0, 2.0),
                NoteInput::note("E4", 4.0, 4.0),
            ],
            measure_attrs: vec![
                MeasureAttr {
                    measure: 1,
                    volta: Some("1\"<x>".to_string()),
                    timed_events: vec![
                        TimedEvent {
                            onset_beats: 0.0,
                            kind: "hairpin-num".to_string(),
                            value: "1\"evil:cresc".to_string(),
                        },
                        TimedEvent {
                            onset_beats: 0.0,
                            kind: "hairpin-num".to_string(),
                            value: "2:cresc".to_string(),
                        },
                        TimedEvent {
                            onset_beats: 2.0,
                            kind: "inst-change".to_string(),
                            value: "Bass Clarinet".to_string(),
                        },
                        TimedEvent {
                            onset_beats: 2.0,
                            kind: "transpose".to_string(),
                            value: "-8:-14".to_string(),
                        },
                    ],
                    ..Default::default()
                },
                MeasureAttr {
                    measure: 2,
                    full: Some(Box::new(FullMeasureExt {
                        transpose: Some((0, 0)),
                        ..Default::default()
                    })),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&score_in).unwrap();
    let xml = mscz::to_musicxml(&score, &mut losses);
    assert!(
        !xml.contains("1\"evil"),
        "invalid hairpin-num must be rejected: {xml}"
    );
    assert!(
        xml.contains("number=\"2\""),
        "valid hairpin-num must be emitted: {xml}"
    );
    assert!(
        xml.contains("number=\"1&quot;&lt;x&gt;\""),
        "volta number must be XML-escaped: {xml}"
    );
    assert!(!has_errors(&validate_musicxml(&xml)));

    let mscx = mscz::to_mscx(&score, &mut losses);
    assert!(
        mscx.contains("<InstrumentChange>"),
        "to_mscx must emit <InstrumentChange>: {mscx}"
    );
    assert!(
        mscx.contains("<transposeChromatic>-14</transposeChromatic>"),
        "mid-bar transpose missing: {mscx}"
    );
    assert!(
        mscx.contains("<transposeChromatic>0</transposeChromatic>"),
        "standalone beat-0 transpose missing: {mscx}"
    );

    // Round-trip mid-bar <InstrumentChange> and C-instrument return swap (no transpose tags) through mscx_import
    let mscx_c_return = r#"<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Part id="1">
      <Staff id="1"><StaffType group="pitched"><numOfLines>5</numOfLines></StaffType></Staff>
      <trackName>Clarinet</trackName>
      <Instrument>
        <longName>Clarinet</longName>
        <transposeDiatonic>-1</transposeDiatonic>
        <transposeChromatic>-2</transposeChromatic>
      </Instrument>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <Chord><durationType>half</durationType><Note><pitch>60</pitch><tpc>14</tpc></Note></Chord>
          <InstrumentChange>
            <Instrument><longName>Piccolo</longName><transposeDiatonic>7</transposeDiatonic><transposeChromatic>12</transposeChromatic></Instrument>
            <text>To Piccolo</text>
          </InstrumentChange>
          <Chord><durationType>half</durationType><Note><pitch>62</pitch><tpc>16</tpc></Note></Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <InstrumentChange>
            <Instrument><longName>Flute</longName></Instrument>
            <text>To Flute</text>
          </InstrumentChange>
          <Chord><durationType>whole</durationType><Note><pitch>64</pitch><tpc>18</tpc></Note></Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>"#;
    let imported = mscz::mscx_import::import_mscx(mscx_c_return).unwrap();
    let m1 = imported.parts[0]
        .measure_attrs
        .iter()
        .find(|a| a.measure == 1)
        .expect("m1 attrs");
    assert!(
        m1.timed_events
            .iter()
            .any(|te| te.kind == "inst-change" && (te.onset_beats - 2.0).abs() < 1e-6),
        "mid-bar <InstrumentChange> must emit TimedEvent: {:?}",
        m1.timed_events
    );
    assert!(
        m1.timed_events.iter().any(|te| te.kind == "transpose"
            && te.value == "7:12"
            && (te.onset_beats - 2.0).abs() < 1e-6),
        "mid-bar <InstrumentChange> transpose TimedEvent missing: {:?}",
        m1.timed_events
    );
    let m2 = imported.parts[0]
        .measure_attrs
        .iter()
        .find(|a| a.measure == 2)
        .expect("m2 attrs");
    assert_eq!(
        m2.full.as_deref().and_then(|f| f.transpose),
        Some((0, 0)),
        "C-instrument return swap without transpose tags must default mf.transpose = Some((0, 0))"
    );
}

#[test]
fn max_measures_dos_rejected_on_single_note() {
    // 1-note adversarial input: onset 1e7 beats in 1/32 time (~80,000,000 measures -> 1.28 GB OOM without cap).
    let input = ScoreInput {
        divisions: 480,
        time: Some(TimeSig {
            beats: 1,
            beat_type: 32,
        }),
        parts: vec![PartInput {
            name: "Piano".to_string(),
            notes: vec![NoteInput::note("C4", 1e7, 0.125)],
            ..Default::default()
        }],
        ..Default::default()
    };
    let err = parse_score(&input).expect_err("expected MAX_MEASURES rejection");
    assert!(
        err.contains("maximum") && err.contains("measures"),
        "unexpected error: {err}"
    );
}

#[test]
fn score_stem_capped_and_wasm_alloc_free_clear() {
    let long_title = "A".repeat(200);
    let stem = mscz::score_stem(&long_title);
    assert!(stem.len() <= 64, "stem len {} > 64", stem.len());
    assert_eq!(stem.len(), 64);

    #[cfg(feature = "wasm")]
    {
        let ptr = mscz::wasm::wasm_alloc(64);
        assert!(!ptr.is_null());
        unsafe {
            mscz::wasm::wasm_free(ptr, 64);
        }
        let zptr = mscz::wasm::wasm_alloc(0);
        assert!(!zptr.is_null());
        unsafe {
            mscz::wasm::wasm_free(zptr, 0);
        }
        mscz::wasm::wasm_clear();
        assert_eq!(mscz::wasm::wasm_result_len(), 0);
        assert_eq!(mscz::wasm::wasm_error_len(), 0);
    }
}

#[cfg(feature = "bekern")]
#[test]
fn tied_note_layer3_at_index_lyric_preserved_and_duplicate_tie_start_flushed() {
    // 1. Layer-3 @0 lyric anchored on the head of a tied note must survive tie merging.
    let bekern = "<schema:full> clef-G-2 key+0 time-4-4 half C 4 tie-start half C 4 tie-stop <sys_lyr> @0 Hel- </text_span> bar-light-heavy";
    let decoded = mscz::decode::decode_bekern(bekern).expect("decode tied lyric");
    assert_eq!(decoded.parts[0].notes.len(), 1);
    assert!((decoded.parts[0].notes[0].dur - 4.0).abs() < 1e-6);
    assert_eq!(decoded.parts[0].notes[0].lyric.as_deref(), Some("Hel-"));

    // 2. Duplicate unclosed `tie-start` must flush the earlier note instead of silently dropping it.
    let dup = "clef-G-2 key+0 time-4-4 quarter C 4 tie-start quarter C 4 tie-start half C 4 tie-stop bar-light-heavy";
    let decoded_dup = mscz::decode::decode_bekern(dup).expect("decode duplicate tie-start");
    assert_eq!(
        decoded_dup.parts[0].notes.len(),
        2,
        "earlier unclosed tie-start should be flushed, not discarded: {:?}",
        decoded_dup.parts[0].notes
    );
    assert!((decoded_dup.parts[0].notes[0].dur - 1.0).abs() < 1e-6);
    assert!((decoded_dup.parts[0].notes[1].dur - 3.0).abs() < 1e-6);
}

#[cfg(feature = "bekern")]
#[test]
fn unclosed_part_name_breaks_on_header_tokens_and_lenient_numbered_slurs() {
    // Unclosed `<part_name> Flute clef-G-2 ...` must stop at `clef-G-2` and never swallow system 1.
    let bekern =
        "<schema:full> <part> <part_name> Flute clef-G-2 key+0 time-4-4 whole C 5 bar-light-heavy";
    let (decoded, warnings) = mscz::decode::decode_bekern_lenient(bekern).expect("lenient decode");
    assert_eq!(decoded.parts[0].name, "Flute");
    assert_eq!(decoded.parts[0].notes.len(), 1);
    assert_eq!(decoded.parts[0].notes[0].pitch.as_deref(), Some("C5"));
    assert!(warnings.unclosed_spans >= 1);

    // Lenient per-number slur tracking: orphan `slur-2-close` pruned, matched `slur-2-open`..`slur-2-close` kept,
    // unclosed `slur-3-open` counted as unclosed span.
    let slurs = "clef-G-2 key+0 time-4-4 quarter C 4 slur-2-close quarter D 4 slur-2-open quarter E 4 slur-2-close quarter F 4 slur-3-open bar-light-heavy";
    let (dec_s, w_s) = mscz::decode::decode_bekern_lenient(slurs).expect("lenient numbered slurs");
    assert_eq!(dec_s.parts[0].notes.len(), 4);
    assert!(
        dec_s.parts[0].notes[0]
            .full
            .as_deref()
            .is_none_or(|f| f.slur_stops.is_empty()),
        "orphan slur-2-close must be pruned"
    );
    assert_eq!(
        dec_s.parts[0].notes[2]
            .full
            .as_deref()
            .map(|f| f.slur_stops.as_slice()),
        Some(&[2u8][..]),
        "matched slur-2-close must be preserved"
    );
    assert_eq!(w_s.orphan_closers, 1);
    assert_eq!(w_s.unclosed_spans, 1);
}

#[test]
fn mscx_irregular_pickup_transposing_actual_key_tpc2_and_percussion() {
    let input = ScoreInput {
        divisions: 480,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        parts: vec![
            PartInput {
                name: "Clarinet in Bb".to_string(),
                clef_sign: Some('G'),
                clef_line: Some(2),
                key_fifths: Some(2), // D major written -> C major concert
                full: Some(Box::new(mscz::FullPartExt {
                    transpose: Some((-1, -2)),
                    ..Default::default()
                })),
                notes: vec![
                    NoteInput::note("D4", 0.0, 1.0), // written D4 -> concert C4 (MIDI 60, tpc 14, tpc2 16)
                    NoteInput::note("E4", 4.0, 4.0),
                ],
                measure_attrs: vec![MeasureAttr {
                    measure: 1,
                    full: Some(Box::new(FullMeasureExt {
                        pickup: true,
                        pickup_beats: Some(1.0),
                        ..Default::default()
                    })),
                    ..Default::default()
                }],
                ..Default::default()
            },
            PartInput {
                name: "Snare Drum".to_string(),
                clef_sign: Some('P'),
                clef_line: Some(3),
                notes: vec![NoteInput::rest(0.0, 1.0), NoteInput::note("C5", 4.0, 4.0)],
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).unwrap();
    let mscx = mscz::to_mscx(&score, &mut losses);
    // Pickup measure emits <Measure len="1/4"> + <irregular>1</irregular> + reduced measure-rest duration
    assert!(
        mscx.contains("<Measure len=\"1/4\">"),
        "missing irregular len:\n{mscx}"
    );
    assert!(
        mscx.contains("<irregular>1</irregular>"),
        "missing <irregular>:\n{mscx}"
    );
    assert!(
        mscx.contains("<duration>1/4</duration>"),
        "missing reduced measure-rest duration:\n{mscx}"
    );
    // Transposing Clarinet in Bb: <Staff id="1"> in <Part>, <concertKey>0</concertKey>, <actualKey>2</actualKey>,
    // concert <pitch>60</pitch>, concert <tpc>14</tpc>, written <tpc2>16</tpc2>
    assert!(
        mscx.contains("<Staff id=\"1\">\n        <StaffType group=\"pitched\">"),
        "missing Staff id in Part:\n{mscx}"
    );
    assert!(
        mscx.contains("<concertKey>0</concertKey>\n            <actualKey>2</actualKey>"),
        "missing actualKey:\n{mscx}"
    );
    assert!(
        mscx.contains(
            "<pitch>60</pitch>\n              <tpc>14</tpc>\n              <tpc2>16</tpc2>"
        ),
        "missing tpc2:\n{mscx}"
    );
    // Percussion staff type
    assert!(
        mscx.contains("<StaffType group=\"percussion\">"),
        "missing percussion StaffType:\n{mscx}"
    );
    // Packed .mscz passes upgraded validate_mscz
    let bytes = pack_mscz_bytes(&score, &mut losses).unwrap();
    let issues = validate_mscz(&bytes);
    assert!(!has_errors(&issues), "validate_mscz errors: {issues:?}");
}

#[test]
fn musicxml_key_sig_accidental_suppression_mid_part_divisions_and_arbitrary_volta() {
    // 1. Key-signature accidental suppression: in G major (key_fifths = 1),
    //    F#4 is diatonic (no <accidental>), F4 emits <accidental>natural</accidental>,
    //    and a subsequent F#4 in the SAME measure re-emits <accidental>sharp</accidental>.
    let input = ScoreInput {
        divisions: 480,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        key_fifths: 1,
        parts: vec![PartInput {
            name: "Violin".to_string(),
            notes: vec![
                NoteInput::note("F#4", 0.0, 1.0),
                NoteInput::note("F4", 1.0, 1.0),
                NoteInput::note("F#4", 2.0, 1.0),
                NoteInput::note("G4", 3.0, 1.0),
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).unwrap();
    let xml = to_musicxml(&score, &mut losses);
    assert_eq!(
        xml.matches("<accidental>sharp</accidental>").count(),
        1,
        "first diatonic F#4 must suppress redundant sharp; only post-natural F#4 emits sharp:\n{xml}"
    );
    assert_eq!(
        xml.matches("<accidental>natural</accidental>").count(),
        1,
        "F4 in G major must emit natural:\n{xml}"
    );

    // 2. Mid-part <divisions> change + <backup>/<forward> in parse_document preserves exact beat onsets
    //    and arbitrary volta `<ending number="3" type="start"/>` imports cleanly.
    let mxml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <barline location="left"><ending number="3" type="start"/></barline>
      <attributes><divisions>4</divisions></attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <backup><duration>8</duration></backup>
      <forward><duration>4</duration></forward>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type></note>
      <barline location="right"><ending number="3" type="stop"/></barline>
    </measure>
  </part>
</score-partwise>"#;
    let imported = mscz::musicxml_import::score_input_from_musicxml(mxml).unwrap();
    let notes = &imported.parts[0].notes;
    assert_eq!(notes.len(), 3);
    assert!((notes[0].onset - 0.0).abs() < 1e-6 && (notes[0].dur - 4.0).abs() < 1e-6);
    assert!((notes[1].onset - 4.0).abs() < 1e-6 && (notes[1].dur - 2.0).abs() < 1e-6);
    assert!((notes[2].onset - 5.0).abs() < 1e-6 && (notes[2].dur - 1.0).abs() < 1e-6);

    #[cfg(feature = "bekern")]
    {
        let evs = mscz::musicxml_import::bekern_events(mxml).unwrap();
        assert!(
            evs.iter().any(|e| e.volta.as_deref() == Some("volta-3")),
            "expected arbitrary volta-3 on measure 2: {evs:?}"
        );
    }
}

#[test]
fn container_xml_traversal_rejected_and_mscz_structure_validated() {
    let valid_mscx = b"<?xml version=\"1.0\"?><museScore version=\"4.20\"><Score><Part id=\"1\"><Staff id=\"1\"/></Part><Staff id=\"1\"><Measure/></Staff></Score></museScore>";

    // Path traversal (`..`) and absolute path (`/`) must be rejected by both read_mscz and validate_mscz.
    for bad_path in ["../evil.mscx", "/etc/passwd.mscx", "sub/../../evil.mscx"] {
        let bytes = build_raw_mscz(bad_path, valid_mscx, None);
        assert!(
            read_mscz(&bytes).is_err(),
            "read_mscz should reject {bad_path}"
        );
        let issues = validate_mscz(&bytes);
        assert!(
            has_errors(&issues),
            "validate_mscz should reject {bad_path}: {issues:?}"
        );
    }

    // Malformed / unclosed XML in .mscx must fail validate_mscz.
    let unclosed_mscx =
        b"<?xml version=\"1.0\"?><museScore version=\"4.20\"><Score><Measure></Score></museScore>";
    let bad_xml_bytes = build_raw_mscz("score.mscx", unclosed_mscx, None);
    let xml_issues = validate_mscz(&bad_xml_bytes);
    assert!(
        has_errors(&xml_issues),
        "validate_mscz should reject mismatched XML tags: {xml_issues:?}"
    );

    // <Part>/<Staff> count mismatch must fail validate_mscz.
    let mismatch_mscx = b"<?xml version=\"1.0\"?><museScore version=\"4.20\"><Score><Part id=\"1\"><Staff id=\"1\"/></Part><Part id=\"2\"><Staff id=\"2\"/></Part><Staff id=\"1\"><Measure/></Staff></Score></museScore>";
    let mismatch_bytes = build_raw_mscz("score.mscx", mismatch_mscx, None);
    let mismatch_issues = validate_mscz(&mismatch_bytes);
    assert!(
        has_errors(&mismatch_issues),
        "validate_mscz should reject Part/Staff mismatch: {mismatch_issues:?}"
    );
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn build_raw_mscz(mscx_name: &str, mscx_bytes: &[u8], style: Option<(&str, &[u8])>) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        let style_root = style
            .map(|(name, _)| format!("\n    <rootfile full-path=\"{name}\"/>"))
            .unwrap_or_default();
        let container = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<container>\n  <rootfiles>\n    <rootfile full-path=\"{mscx_name}\"/>{style_root}\n  </rootfiles>\n</container>\n"
        );
        zip.start_file("META-INF/container.xml", opts).unwrap();
        zip.write_all(container.as_bytes()).unwrap();
        zip.start_file(mscx_name, opts).unwrap();
        zip.write_all(mscx_bytes).unwrap();
        if let Some((name, data)) = style {
            zip.start_file(name, opts).unwrap();
            zip.write_all(data).unwrap();
        }
        zip.finish().unwrap();
    }
    buf.into_inner()
}

fn build_deflated_bomb_mscz(
    mscx_name: &str,
    mscx_bomb_bytes: usize,
    style_bomb: Option<(&str, usize)>,
) -> Vec<u8> {
    let mut buf = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .compression_level(Some(1));
        let style_root = style_bomb
            .map(|(name, _)| format!("\n    <rootfile full-path=\"{name}\"/>"))
            .unwrap_or_default();
        let container = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<container>\n  <rootfiles>\n    <rootfile full-path=\"{mscx_name}\"/>{style_root}\n  </rootfiles>\n</container>\n"
        );
        zip.start_file("META-INF/container.xml", opts).unwrap();
        zip.write_all(container.as_bytes()).unwrap();

        let chunk = [b' '; 64 * 1024];
        zip.start_file(mscx_name, opts).unwrap();
        if mscx_bomb_bytes > 0 {
            let mut rem = mscx_bomb_bytes;
            while rem > 0 {
                let n = rem.min(chunk.len());
                zip.write_all(&chunk[..n]).unwrap();
                rem -= n;
            }
        } else {
            zip.write_all(
                b"<?xml version=\"1.0\"?><museScore version=\"4.20\"><Score><Staff id=\"1\"><Measure></Measure></Staff></Score></museScore>",
            )
            .unwrap();
        }

        if let Some((name, size)) = style_bomb {
            zip.start_file(name, opts).unwrap();
            let mut rem = size;
            while rem > 0 {
                let n = rem.min(chunk.len());
                zip.write_all(&chunk[..n]).unwrap();
                rem -= n;
            }
        }

        zip.finish().unwrap();
    }
    buf.into_inner()
}

#[cfg(feature = "bekern")]
#[test]
fn errata_underfill_with_sibling_bar_rest_isolates_measure_and_no_shift() {
    let bekern = "<schema:full> clef-G-2 time-4-4 clef-F-4 time-4-4 half C 4 dot eighth D 4 <staff> bar-rest bar whole C 4 <staff> bar-rest bar";
    let input = mscz::decode::decode_bekern(bekern).unwrap();
    let (score, _) = mscz::parse_score(&input).unwrap();
    let wins = score.measure_windows();
    assert!(((wins[0].1 - wins[0].0) as f64 / score.divisions as f64 - 3.5).abs() < 1e-6);
    assert!(((wins[1].1 - wins[1].0) as f64 / score.divisions as f64 - 4.0).abs() < 1e-6);
    let mut xml_losses = mscz::LossTable::default();
    let xml = mscz::to_musicxml(&score, &mut xml_losses);
    assert!(xml.contains("printed_meter_mismatch"));
    assert!(!mscz::has_errors(&mscz::validate_musicxml(&xml)));
    let mut mscx_losses = mscz::LossTable::default();
    assert!(!mscz::to_mscx(&score, &mut mscx_losses).contains("<Measure len=\"0/1\">"));
}

#[cfg(feature = "wasm")]
#[test]
fn cutaway_reduced_and_expanded_staves_and_tempo_at_bar2_staff0() {
    let p1 = "<schema:full> <score_meta> title Foo </score_meta> <part> <part_name> Fl </text_span> <staff-def> clef-G-2 time-4-4 <part> <part_name> Vc </text_span> <staff-def> clef-F-4 time-4-4 bar-rest <staff> whole C 3 bar whole G 4 <staff> whole C 3 bar <tempo> @0 Allegretto </text_span>";
    let p2 = "<schema:full> <score_meta> title Foo </score_meta> <part> <part_name> Fl </text_span> <staff-def> clef-G-2 whole A 4 bar";
    let stitched = mscz::wasm::stitch_uni_bekern(&format!("{p1} <sys> {p2}"));
    assert!(stitched.starts_with("<schema:full> <score_meta>"));
    assert!(stitched.contains("<sys>"));
    let input = mscz::decode::decode_bekern(&stitched).unwrap();
    let (score, _) = mscz::parse_score(&input).unwrap();
    assert_eq!(score.measure_count(), 3);
    let mut losses = mscz::LossTable::default();
    assert!(mscz::to_musicxml(&score, &mut losses).contains("Allegretto")); // Bar-2 Staff-0 @0 must stay at Bar 2
}

#[cfg(feature = "bekern")]
#[test]
fn resume1_overflow_folding_and_multirest_17_tuplet_eof_flush() {
    let overflow = "<schema:full> clef-G-2 time-4-4 whole C 4 bar whole D 4 <staff> whole E 4 bar";
    assert_eq!(
        mscz::decode::decode_bekern(overflow).unwrap().parts.len(),
        1
    );
    let multirest = "<schema:full> clef-G-2 time-4-4 <multirest> multirest-4 bar whole C 4 bar";
    let mr_in = mscz::decode::decode_bekern(multirest).unwrap();
    let (mr_score, _) = mscz::parse_score(&mr_in).unwrap();
    assert_eq!(mr_score.measure_count(), 5);
    let tup17 = "<schema:full> clef-G-2 time-4-4 tup-open 17 : 16 ".to_owned()
        + &"16th C 4 ".repeat(17)
        + "tup-close";
    let t_in = mscz::decode::decode_bekern(&tup17).unwrap();
    let (s17, _) = mscz::parse_score(&t_in).unwrap();
    assert_eq!(s17.measure_count(), 1);
    assert!(s17.divisions <= 8_168_160);
}

#[cfg(feature = "bekern")]
#[test]
fn alternating_dual_meter_and_cross_page_partial_bar_at_remap() {
    // Alternating dual meter `time-3-4 time-2-4` alternates 3.0 and 2.0 beats per measure.
    let alt =
        "<schema:full> clef-G-2 time-3-4 time-2-4 half C 4 dot bar half D 4 bar half E 4 dot bar";
    let alt_in = mscz::decode::decode_bekern(alt).unwrap();
    let (alt_score, _) = mscz::parse_score(&alt_in).unwrap();
    let wins = alt_score.measure_windows();
    assert_eq!(wins.len(), 3);
    assert!(((wins[0].1 - wins[0].0) as f64 / alt_score.divisions as f64 - 3.0).abs() < 1e-6);
    assert!(((wins[1].1 - wins[1].0) as f64 / alt_score.divisions as f64 - 2.0).abs() < 1e-6);
    assert!(((wins[2].1 - wins[2].0) as f64 / alt_score.divisions as f64 - 3.0).abs() < 1e-6);

    // Cross-page `<partial_bar>` merges partial staves, remaps `@i`, and omits empty S1.
    let p1 = "<schema:full> clef-G-2 time-4-4 whole C 4 bar <partial_bar> half D 4 <dir> @1 p </text_span>";
    let p2 = "<schema:full> clef-G-2 <partial_bar> half E 4 bar <dir> @0 f </text_span>";
    let stitched = mscz::bekern::stitch_pages_bekern(&[p1, p2]);
    assert!(
        !stitched.contains("<sys>") && !stitched.contains("<page>"),
        "empty S1 must be omitted: {stitched}"
    );
    assert!(
        stitched.contains("@2 f"),
        "hoisted @0 must remap to @(1 + 1 + 0) = @2: {stitched}"
    );
    let dec = mscz::decode::decode_bekern(&stitched).unwrap();
    let (sc, _) = mscz::parse_score(&dec).unwrap();
    assert_eq!(sc.measure_count(), 2);
}

#[cfg(feature = "bekern")]
#[test]
fn lenient_mode_uses_nominal_rest_padding_and_voice_wrap_while_opt_in_preserves_errata() {
    // Underfill (3.5 beats in 4/4) with sibling bar-rest:
    // default lenient must NOT emit printed_meter_mismatch or poison sibling with <forward>.
    let underfill = "<schema:full> clef-G-2 time-4-4 clef-F-4 time-4-4 half C 4 dot eighth D 4 <staff> bar-rest bar whole C 4 <staff> bar-rest bar";
    let (len_in, _) = mscz::decode::decode_bekern_unmerged_lenient(underfill).unwrap();
    let (len_score, _) = mscz::parse_score(&len_in).unwrap();
    let len_wins = len_score.measure_windows();
    assert_eq!(len_wins.len(), 2);
    assert!(
        ((len_wins[0].1 - len_wins[0].0) as f64 / len_score.divisions as f64 - 4.0).abs() < 1e-6
    );
    let mut losses = mscz::LossTable::default();
    let len_xml = mscz::to_musicxml(&len_score, &mut losses);
    assert!(
        !len_xml.contains("printed_meter_mismatch"),
        "default lenient decode must not emit printed_meter_mismatch: {len_xml}"
    );
    assert!(
        !len_xml.contains("<forward>"),
        "default lenient decode must not poison sibling staves with <forward>: {len_xml}"
    );
    assert!(!mscz::has_errors(&mscz::validate_musicxml(&len_xml)));

    // Opt-in preserve_errata=true in lenient mode preserves literal errata isolation.
    let (err_in, _) =
        mscz::decode::decode_bekern_with_errata(underfill, false, true, true).unwrap();
    let (err_score, _) = mscz::parse_score(&err_in).unwrap();
    let err_wins = err_score.measure_windows();
    assert!(
        ((err_wins[0].1 - err_wins[0].0) as f64 / err_score.divisions as f64 - 3.5).abs() < 1e-6
    );
    let mut err_losses = mscz::LossTable::default();
    let err_xml = mscz::to_musicxml(&err_score, &mut err_losses);
    assert!(err_xml.contains("printed_meter_mismatch"));
    assert!(!mscz::has_errors(&mscz::validate_musicxml(&err_xml)));

    // Overfill (5.0 beats in 4/4) in default lenient mode wraps onto a fresh voice at beat 0
    // and keeps nominal 4.0-beat measure windows without printed_meter_mismatch.
    let overfill = "<schema:full> clef-G-2 time-4-4 quarter C 4 quarter D 4 quarter E 4 quarter F 4 quarter G 4 bar whole A 4 bar";
    let (ov_in, _) = mscz::decode::decode_bekern_unmerged_lenient(overfill).unwrap();
    let (ov_score, _) = mscz::parse_score(&ov_in).unwrap();
    let ov_wins = ov_score.measure_windows();
    assert_eq!(ov_wins.len(), 2);
    assert!(((ov_wins[0].1 - ov_wins[0].0) as f64 / ov_score.divisions as f64 - 4.0).abs() < 1e-6);
    let mut ov_losses = mscz::LossTable::default();
    let ov_xml = mscz::to_musicxml(&ov_score, &mut ov_losses);
    assert!(!ov_xml.contains("printed_meter_mismatch"));
    assert!(!mscz::has_errors(&mscz::validate_musicxml(&ov_xml)));
}

#[cfg(feature = "bekern")]
#[test]
fn split_repeat_half_bar_syncs_bar_start_and_measure_windows_without_wiped_notes_or_shift() {
    // 4/4 score:
    //   m1: 4.0 beats (C4)
    //   m2 (split half 1): 3.5 beats (D4 + E4) followed by `bar-repeat-right`
    //   m3 (split half 2): 0.5 beats (F4) followed by `bar`
    //   m4: 4.0 beats (G4)
    //   m5: 4.0 beats (A4)
    let bekern = "<schema:full> clef-G-2 time-4-4 \
        whole C 4 bar \
        half D 4 dot eighth E 4 bar-repeat-right \
        eighth F 4 bar \
        whole G 4 bar \
        whole A 4 bar";

    for (label, input) in [
        (
            "lenient-default",
            mscz::decode::decode_bekern_unmerged_lenient(bekern)
                .unwrap()
                .0,
        ),
        (
            "lenient-preserve-errata",
            mscz::decode::decode_bekern_with_errata(bekern, false, true, true)
                .unwrap()
                .0,
        ),
        (
            "strict",
            mscz::decode::decode_bekern_unmerged(bekern).unwrap(),
        ),
    ] {
        let (score, _) = mscz::parse_score(&input).unwrap();
        let wins = score.measure_windows();
        assert_eq!(wins.len(), 5, "{label}: expected 5 measures, got {wins:?}");
        let mut losses = mscz::LossTable::default();
        let xml = mscz::to_musicxml(&score, &mut losses);
        assert!(
            !mscz::has_errors(&mscz::validate_musicxml(&xml)),
            "{label}: validation failed: {:?}",
            mscz::validate_musicxml(&xml)
        );
        // Half 2's F4 must NOT be wiped into a measure rest, and m4/m5 must keep G4/A4!
        let measures: Vec<&str> = xml.split("<measure ").skip(1).collect();
        assert_eq!(measures.len(), 5, "{label}: expected 5 XML measures");
        assert!(
            measures[0].contains("<step>C</step>"),
            "{label}: m1 missing C4"
        );
        assert!(
            measures[1].contains("<step>D</step>") && measures[1].contains("<step>E</step>"),
            "{label}: m2 missing D4/E4"
        );
        assert!(
            measures[2].contains("<step>F</step>"),
            "{label}: m3 (split half 2) wiped! xml={}",
            measures[2]
        );
        assert!(
            !measures[2].contains("measure=\"yes\""),
            "{label}: m3 must not be a measure rest! xml={}",
            measures[2]
        );
        assert!(
            measures[3].contains("<step>G</step>"),
            "{label}: m4 shifted/missing G4! xml={}",
            measures[3]
        );
        assert!(
            measures[4].contains("<step>A</step>"),
            "{label}: m5 shifted/missing A4! xml={}",
            measures[4]
        );
    }
}

#[cfg(feature = "bekern")]
#[test]
fn resume1_preserves_full_page_sixth_staff_but_folds_mid_system_overflow() {
    // rwp-beach-prayer pattern: <part> tokens, K=5 declared clefs, genuine 6th staff
    // (Piano LH missing its leading clef) starting at m0 and present in >= 50% of bars.
    let beach_prayer = "<schema:full> \
        <part> <staff-def> clef-G-2 time-4-4 \
        <part> <staff-def> clef-G-2 time-4-4 \
        <part> <staff-def> clef-C-3 time-4-4 \
        <part> <staff-def> clef-F-4 time-4-4 \
        <part> <staff-def> clef-G-2 time-4-4 \
        whole C 5 <staff> whole G 4 <staff> whole E 4 <staff> whole C 3 <staff> whole E 4 <staff> whole C 2 bar \
        whole D 5 <staff> whole A 4 <staff> whole F 4 <staff> whole D 3 <staff> whole F 4 <staff> whole D 2 bar \
        whole E 5 <staff> whole B 4 <staff> whole G 4 <staff> whole E 3 <staff> whole G 4 <staff> whole E 2 bar \
        whole F 5 <staff> whole C 5 <staff> whole A 4 <staff> whole F 3 <staff> whole A 4 <staff> whole F 2 bar";
    let (bp_in, _) = mscz::decode::decode_bekern_unmerged_lenient(beach_prayer).unwrap();
    assert_eq!(
        bp_in.parts.len(),
        6,
        "genuine 6th staff present from m0 across >=50% of measures must be preserved, got {} parts",
        bp_in.parts.len()
    );

    // debussy-berceuse-heroique pattern: K=2 declared clefs, mid-system voice-split overflow
    // starting at m5 (first_over_m = 4 > 0, not a system break) must still fold onto K-1.
    let berceuse = "<schema:full> clef-G-2 time-4-4 clef-F-4 time-4-4 \
        whole C 4 <staff> whole C 3 bar \
        whole D 4 <staff> whole D 3 bar \
        whole E 4 <staff> whole E 3 bar \
        whole F 4 <staff> whole F 3 bar \
        whole G 4 <staff> whole G 3 <staff> whole B 2 bar \
        whole A 4 <staff> whole A 3 <staff> whole C 3 bar";
    let (bh_in, _) = mscz::decode::decode_bekern_unmerged_lenient(berceuse).unwrap();
    assert_eq!(
        bh_in.parts.len(),
        2,
        "mid-system overflow starting at m5 must fold into K=2 parts, got {} parts",
        bh_in.parts.len()
    );
}

#[cfg(feature = "bekern")]
#[test]
fn duplicate_verse_text_lyrics_on_same_notehead_are_deduplicated_in_export() {
    // bekern path: identical (verse=1, text="boom") emitted twice on @0 plus distinct verse 2.
    let bekern = "<schema:full> clef-G-2 time-4-4 whole C 4 bar \
        <sys_lyr> v=1 @0 boom </text_span> \
        <sys_lyr> v=1 @0 boom </text_span> \
        <sys_lyr> v=2 @0 tap </text_span>";
    let (dec, _) = mscz::decode::decode_bekern_unmerged_lenient(bekern).unwrap();
    let (score, _) = mscz::parse_score(&dec).unwrap();
    let mut losses = mscz::LossTable::default();
    let xml = mscz::to_musicxml(&score, &mut losses);
    assert_eq!(
        xml.matches("<text>boom</text>").count(),
        1,
        "duplicate (verse=1, boom) must be deduplicated in MusicXML: {xml}"
    );
    assert_eq!(
        xml.matches("<text>tap</text>").count(),
        1,
        "distinct verse 2 lyric must be preserved in MusicXML: {xml}"
    );
    let mscx = mscz::to_mscx(&score, &mut losses);
    assert_eq!(
        mscx.matches("<text>boom</text>").count(),
        1,
        "duplicate (verse=1, boom) must be deduplicated in MSCX: {mscx}"
    );
    assert_eq!(
        mscx.matches("<text>tap</text>").count(),
        1,
        "distinct verse 2 lyric must be preserved in MSCX: {mscx}"
    );

    // Direct ScoreInput path: manually duplicated entries in FullNoteExt::lyrics.
    let mut direct = dec.clone();
    if let Some(p) = direct.parts.first_mut() {
        if let Some(n) = p.notes.first_mut() {
            let f = n
                .full
                .get_or_insert_with(|| Box::new(mscz::FullNoteExt::default()));
            f.lyrics
                .push((1, Some("single".to_string()), "boom".to_string(), false));
            f.lyrics.push((1, None, "boom".to_string(), false));
        }
    }
    let (d_score, _) = mscz::parse_score(&direct).unwrap();
    let mut d_losses = mscz::LossTable::default();
    let d_xml = mscz::to_musicxml(&d_score, &mut d_losses);
    assert_eq!(
        d_xml.matches("<text>boom</text>").count(),
        1,
        "direct ScoreInput duplicate (verse, text) must be deduplicated in MusicXML: {d_xml}"
    );
    let d_mscx = mscz::to_mscx(&d_score, &mut d_losses);
    assert_eq!(
        d_mscx.matches("<text>boom</text>").count(),
        1,
        "direct ScoreInput duplicate (verse, text) must be deduplicated in MSCX: {d_mscx}"
    );
}

#[cfg(feature = "bekern")]
#[test]
fn bar_overflow_note_never_spills_across_explicit_bar_token() {
    // Reproduces hwm-clean-hw-schubert-d810: 4/4 bar totaling 4.5 beats (half A4 starts at
    // beat 2.5 and ends at 4.5) followed by an explicit `bar` token and measure 2.
    let bekern = "<schema:full> clef-G-2 time-4-4 \
        voice-1 quarter C 4 quarter D 4 eighth E 4 half A 4 bar \
        voice-1 quarter B 4 quarter C 5 half D 5 bar";
    // In default lenient (`preserve_errata = false`) mode, an ordinary OMR duration overfill
    // wraps cleanly onto a non-colliding voice within the nominal 4.0-beat window (never
    // misclassifying the bar as a pickup or promoting `actual_beats = 4.5`).
    let (dec, _) = mscz::decode::decode_bekern_unmerged_lenient(bekern).unwrap();
    let (score, _) = mscz::parse_score(&dec).unwrap();
    let wins = score.measure_windows();
    assert_eq!(wins.len(), 2, "expected 2 measures, got {wins:?}");
    let m1_beats = (wins[0].1 - wins[0].0) as f64 / score.divisions as f64;
    let m2_beats = (wins[1].1 - wins[1].0) as f64 / score.divisions as f64;
    assert!(
        (m1_beats - 4.0).abs() < 1e-6,
        "lenient overfull bar must keep nominal 4.0-beat window via voice-wrap, got {m1_beats}"
    );
    assert!(
        (m2_beats - 4.0).abs() < 1e-6,
        "measure 2 must remain nominal 4.0 beats, got {m2_beats}"
    );

    let mut losses = mscz::LossTable::default();
    let xml = mscz::to_musicxml(&score, &mut losses);
    assert!(!xml.contains("printed_meter_mismatch"));
    let measures: Vec<&str> = xml.split("<measure ").skip(1).collect();
    assert_eq!(measures.len(), 2);
    assert!(
        !measures[0].contains("<tie "),
        "half A4 must NOT be chopped/tied across explicit bar token:\n{}",
        measures[0]
    );
    assert!(
        measures[0].contains("<step>A</step>") && measures[0].contains("<type>half</type>"),
        "measure 1 must preserve intact half A4:\n{}",
        measures[0]
    );
    assert!(
        !measures[1].contains("<step>A</step>"),
        "measure 2 must NOT receive spilled A4 from measure 1:\n{}",
        measures[1]
    );
    assert!(
        measures[1].contains("<step>B</step>")
            && measures[1].contains("<step>C</step>")
            && measures[1].contains("<step>D</step>"),
        "measure 2 must preserve B4, C5, D5 intact:\n{}",
        measures[1]
    );
    assert!(
        !mscz::has_errors(&mscz::validate_musicxml(&xml)),
        "validation errors: {:?}",
        mscz::validate_musicxml(&xml)
    );

    // With opt-in `preserve_errata = true`, literal 4.5-beat overfill is isolated as `actual_beats = 4.5`.
    let (dec_err, _) = mscz::decode::decode_bekern_with_errata(bekern, false, true, true).unwrap();
    let (score_err, _) = mscz::parse_score(&dec_err).unwrap();
    let wins_err = score_err.measure_windows();
    assert_eq!(wins_err.len(), 2);
    let m1_err_beats = (wins_err[0].1 - wins_err[0].0) as f64 / score_err.divisions as f64;
    assert!(
        (m1_err_beats - 4.5).abs() < 1e-6,
        "preserve_errata=true overfull bar must isolate actual_beats=4.5, got {m1_err_beats}"
    );
}

#[cfg(feature = "bekern")]
#[test]
fn harm_and_dir_anchors_and_inline_spans_align_to_exact_note_onset() {
    // 1. End-of-system `@k` anchors (foster-leadsheet pattern: half rest + half D5,
    //    then bar-repeat-left + half. C5 + quarter A4, then quarter Bb4 + ...).
    let bekern_anchored = "<schema:full> clef-G-2 key+0 time-4-4 \
        voice-1 rest half half D 5 bar \
        bar-repeat-left voice-1 half C 5 dot quarter A 4 bar \
        voice-1 quarter B 4 a-1 quarter A 4 half G 4 bar \
        <dir> @0 N.C. </text_span> \
        <harm> @1 F </text_span> \
        <harm> @3 Bb </text_span>";
    let (dec, _) = mscz::decode::decode_bekern_unmerged_lenient(bekern_anchored).unwrap();
    let (score, _) = mscz::parse_score(&dec).unwrap();
    let xml = mscz::to_musicxml(&score, &mut mscz::LossTable::default());
    let measures: Vec<&str> = xml.split("<measure ").skip(1).collect();
    assert_eq!(measures.len(), 3);
    // m1: N.C. direction sits after half rest and BEFORE half D5 (beat 2.0).
    let rest_pos = measures[0].find("<rest/>").expect("m1 rest");
    let dir_pos = measures[0].find("<words>N.C.</words>").expect("m1 N.C.");
    let d5_pos = measures[0].find("<step>D</step>").expect("m1 D5");
    assert!(
        rest_pos < dir_pos && dir_pos < d5_pos,
        "N.C. must sit at onset of D5 (beat 2.0):\n{}",
        measures[0]
    );
    // m2: <harmony>F</harmony> sits BEFORE half. C5 (beat 0.0, NOT shifted to 3/4!).
    let harm_f_pos = measures[1].find("<harmony>").expect("m2 harmony F");
    let c5_pos = measures[1].find("<step>C</step>").expect("m2 C5");
    assert!(
        harm_f_pos < c5_pos,
        "harmony F must precede half. C5 at beat 0:\n{}",
        measures[1]
    );
    // m3: <harmony>Bb</harmony> sits BEFORE quarter Bb4 (beat 0.0, NOT shifted to 1/4!).
    let harm_bb_pos = measures[2].find("<harmony>").expect("m3 harmony Bb");
    let bb4_pos = measures[2].find("<step>B</step>").expect("m3 Bb4");
    assert!(
        harm_bb_pos < bb4_pos,
        "harmony Bb must precede quarter Bb4 at beat 0:\n{}",
        measures[2]
    );

    // 2. Inline unanchored `<harm>` and `<dir>` mid-measure must attach to the current
    //    cursor onset (not teleport back to measure 1 beat 0).
    let bekern_inline = "<schema:full> clef-G-2 key+0 time-4-4 \
        voice-1 whole C 4 bar \
        voice-1 <harm> G7 </text_span> half D 4 <harm> C </text_span> <dir> dolce </text_span> half E 4 bar";
    let (dec_in, _) = mscz::decode::decode_bekern_unmerged_lenient(bekern_inline).unwrap();
    let (score_in, _) = mscz::parse_score(&dec_in).unwrap();
    let xml_in = mscz::to_musicxml(&score_in, &mut mscz::LossTable::default());
    let meas_in: Vec<&str> = xml_in.split("<measure ").skip(1).collect();
    assert_eq!(meas_in.len(), 2);
    assert!(
        !meas_in[0].contains("<harmony>") && !meas_in[0].contains("dolce"),
        "m1 must not receive inline m2 spans:\n{}",
        meas_in[0]
    );
    let g7_pos = meas_in[1].find("<root-step>G</root-step>").expect("m2 G7");
    let d4_pos = meas_in[1].find("<step>D</step>").expect("m2 D4");
    let c_pos = meas_in[1].find("<root-step>C</root-step>").expect("m2 C");
    let dolce_pos = meas_in[1].find("<words>dolce</words>").expect("m2 dolce");
    let e4_pos = meas_in[1].find("<step>E</step>").expect("m2 E4");
    assert!(
        g7_pos < d4_pos
            && d4_pos < c_pos
            && c_pos < e4_pos
            && d4_pos < dolce_pos
            && dolce_pos < e4_pos
    );
    assert!(!mscz::has_errors(&mscz::validate_musicxml(&xml_in)));

    // 3. `@k` pointing to a tie-continuation slot in `merge_ties = true` mode snaps to
    //    the tie head rather than teleporting to measure 1 beat 0.
    let bekern_tie = "<schema:full> clef-G-2 key+0 time-4-4 \
        voice-1 whole C 4 bar \
        voice-1 half D 4 tie-start half D 4 tie-stop bar \
        <harm> @2 G </text_span>";
    let (dec_tie, _) = mscz::decode::decode_bekern_lenient(bekern_tie).unwrap();
    let m2_has_g = dec_tie
        .measure_attrs
        .iter()
        .find(|a| a.measure == 2)
        .is_some_and(|a| {
            a.timed_events
                .iter()
                .any(|te| te.kind == "harm" && te.value == "G")
        });
    assert!(
        m2_has_g,
        "harm anchored to swallowed tie-stop @2 must stay on m2 (not teleport to m1): {:?}",
        dec_tie.measure_attrs
    );
}

#[cfg(feature = "bekern")]
#[test]
fn mid_piece_repeat_adjacent_short_bar_emits_no_phantom_rest_padding() {
    // Mirrors single-staff fiddle-strathspey & oneills-tune repeat-split bars:
    //  - m1: opening 1/8 pickup
    //  - m2: full 4/4
    //  - m3: 3.5-beat bar before `bar-repeat-right`
    //  - m4 (after <sys>): complementary 0.5-beat anacrusis bar
    //  - m5: 1/32nd bar before `bar-repeat-both`
    //  - m6: 1/8th bar immediately after `bar-repeat-both` (inherits repeat-left)
    //  - m7: full 4/4
    //  - m8: 1/8th bar starting with `bar-repeat-left`
    let bekern = "<schema:full> clef-G-2 key+0 time-4-4 \
        voice-1 eighth E 5 bar \
        voice-1 whole C 5 bar \
        voice-1 half D 5 quarter E 5 eighth F 5 bar-repeat-right \
        <sys> \
        voice-1 eighth G 5 bar \
        voice-1 32nd G 5 bar-repeat-both \
        voice-1 eighth A 4 bar \
        voice-1 whole A 4 bar \
        bar-repeat-left voice-1 eighth C 5 bar";
    let (dec, _) = mscz::decode::decode_bekern_unmerged_lenient(bekern).unwrap();
    let (score, _) = mscz::parse_score(&dec).unwrap();
    let xml = mscz::to_musicxml(&score, &mut mscz::LossTable::default());
    assert!(
        !xml.contains("<rest"),
        "single-staff repeat-split partial bars must emit ZERO phantom rests:\n{xml}"
    );
    let wins = score.measure_windows();
    assert_eq!(wins.len(), 8, "expected 8 measures, got {wins:?}");
    let durs: Vec<i64> = wins.iter().map(|&(a, b)| b - a).collect();
    assert_eq!(
        durs,
        vec![240, 1920, 1680, 240, 60, 240, 1920, 240],
        "exact measure tick durations must preserve every partial split bar"
    );
    assert!(
        !mscz::has_errors(&mscz::validate_musicxml(&xml)),
        "validation errors: {:?}",
        mscz::validate_musicxml(&xml)
    );
}

#[cfg(feature = "bekern")]
#[test]
fn final_bar_light_heavy_complementing_pickup_is_not_marked_implicit() {
    // Reproduces bach-bwv66.6 regression: a final `bar-light-heavy` measure complementing
    // an opening pickup must NOT be marked `pickup = true` (`implicit="yes"`).
    let bekern = "<schema:full> clef-G-2 key+0 time-4-4 \
        voice-1 quarter A 4 bar \
        voice-1 whole B 4 bar \
        voice-1 half C 5 quarter D 5 bar-light-heavy";
    let (dec, _) = mscz::decode::decode_bekern_unmerged_lenient(bekern).unwrap();
    let m3_is_pickup = dec
        .measure_attrs
        .iter()
        .find(|a| a.measure == 3)
        .and_then(|a| a.full.as_deref())
        .is_some_and(|f| f.pickup);
    assert!(
        !m3_is_pickup,
        "final bar-light-heavy measure must NOT be marked pickup/implicit"
    );
}

#[cfg(feature = "bekern")]
#[test]
fn multi_staff_short_bar_at_double_or_repeat_is_not_marked_pickup() {
    // Reproduces bois-pais-amadis-jean-ba regression: multi-staff conductor scores with
    // non-complementary underfilled bars ending on `bar-double` or `bar-repeat-right`
    // must NOT be marked `pickup = true` (`implicit="yes"`).
    let bekern = "<schema:full> <part> clef-G-2 key+0 time-4-4 <part> clef-F-4 key+0 time-4-4 \
        voice-1 whole C 5 <staff> voice-1 whole C 3 bar \
        voice-1 half D 5 quarter E 5 <staff> voice-1 half D 3 quarter E 3 bar-double \
        voice-1 half E 5 quarter F 5 <staff> voice-1 half E 3 quarter F 3 bar-repeat-right \
        voice-1 whole F 5 <staff> voice-1 whole F 3 bar";
    let (dec, _) = mscz::decode::decode_bekern_unmerged_lenient(bekern).unwrap();
    for m in [2u32, 3u32] {
        let is_pickup = dec
            .measure_attrs
            .iter()
            .find(|a| a.measure == m)
            .and_then(|a| a.full.as_deref())
            .is_some_and(|f| f.pickup);
        assert!(
            !is_pickup,
            "multi-staff measure {m} must NOT be marked pickup/implicit"
        );
    }
}
