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

#[test]
fn voice_and_tuplet_bounds_prevent_oom_and_overflow() {
    let huge_voice = "clef-G-2 key+0 time-4-4 voice-1000000000 quarter C 4 bar";
    assert!(mscz::decode::decode_bekern_unmerged(huge_voice).is_err());
    let (decoded, warnings) = mscz::decode::decode_bekern_unmerged_lenient(huge_voice).unwrap();
    assert!(warnings.skipped_tokens >= 1);
    let total_notes: usize = decoded.notes.len() + decoded.parts.iter().map(|p| p.notes.len()).sum::<usize>();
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

#[test]
fn post_sys_multistaff_header_handles_group_and_transpose() {
    let stream = "<schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <staff> voice-1 whole D 4 bar <sys> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole E 5 <staff> voice-1 whole F 4 bar";
    let decoded = mscz::decode::decode_bekern_unmerged(stream).expect("post-sys group+transpose");
    assert_eq!(decoded.parts.len(), 2);
    assert_eq!(
        decoded.parts[1]
            .full
            .as_deref()
            .and_then(|f| f.transpose),
        Some((-1, -2))
    );
    // Courtesy repeat of opening transpose on system 2 should not create a spurious mid-piece change.
    assert!(
        decoded.parts[1]
            .measure_attrs
            .iter()
            .all(|a| a.full.as_deref().and_then(|f| f.transpose).is_none())
    );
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
    assert_eq!(mscx.matches("<Tuplet>").count(), 1, "expected 1 Tuplet:\n{mscx}");
    assert_eq!(mscx.matches("<endTuplet/>").count(), 1);
    assert!(mscx.contains("<baseNote>eighth</baseNote>"), "mscx:\n{mscx}");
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
    let p0_m2 = score_in.parts[0].measure_attrs.iter().find(|a| a.measure == 2);
    assert_ne!(p0_m2.and_then(|a| a.clef_sign), Some('F'), "staff 1 clef leaked onto staff 0: {stitched}");
    assert_ne!(p0_m2.and_then(|a| a.key_fifths), Some(-1), "staff 1 key leaked onto staff 0: {stitched}");
    assert_ne!(
        p0_m2.and_then(|a| a.full.as_deref()).and_then(|f| f.transpose),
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
    assert_eq!(p1_m2.full.as_deref().and_then(|f| f.transpose), Some((-2, -3)));
}

#[test]
fn r2_stitch_pages_bekern_full_preserves_schema_and_per_staff_headers() {
    let p1 = "<bos> <schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole C 5 <staff> voice-1 whole D 4 bar <eos>";
    let p2 = "<bos> <schema:full> <group> bracket <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 <part> <part_name> Clarinet </text_span> <staff-def> lines-5 clef-G-2 key+2 <transpose> -1 -2 voice-1 whole E 5 <staff> voice-1 whole F 4 bar-light-heavy <eos>";
    let stitched = mscz::bekern::stitch_pages_bekern(&[p1, p2]);
    let parts: Vec<&str> = stitched.split(" <sys> ").collect();
    assert_eq!(parts.len(), 2, "stitched: {stitched}");
    assert!(
        parts[1].starts_with("<schema:full> "),
        "Page 2 must start with <schema:full>, never injected scalar key: {}",
        parts[1]
    );
    assert!(parts[1].contains("key+0 time-4-4"), "Page 2 should carry time-4-4 on staff 0: {}", parts[1]);
    assert!(parts[1].contains("key+2 <transpose> -1 -2"), "Page 2 should keep staff 1 key+2 and transpose: {}", parts[1]);
    let score_in = mscz::decode::decode_bekern_unmerged(&stitched).unwrap();
    assert_eq!(score_in.parts.len(), 2);
}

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
    // Cap divisions > 16384 and beats > 256 and invalid measure_attrs.time
    let mut bad_div = ScoreInput {
        divisions: 20_000,
        notes: vec![NoteInput::note("C4", 0.0, 4.0)],
        ..Default::default()
    };
    assert!(parse_score(&bad_div).is_err());
    bad_div.divisions = 480;
    bad_div.time = Some(TimeSig { beats: 300, beat_type: 4 });
    assert!(parse_score(&bad_div).is_err());
    bad_div.time = Some(TimeSig { beats: 4, beat_type: 4 });
    bad_div.measure_attrs.push(MeasureAttr {
        measure: 1,
        time: Some(TimeSig { beats: 4, beat_type: 7 }),
        ..Default::default()
    });
    assert!(parse_score(&bad_div).is_err());

    // Validate/escape hairpin-num & volta <ending number="..."> + standalone beat-0 & mid-bar <InstrumentChange> in to_mscx
    let score_in = ScoreInput {
        divisions: 480,
        time: Some(TimeSig { beats: 4, beat_type: 4 }),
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
    assert!(!xml.contains("1\"evil"), "invalid hairpin-num must be rejected: {xml}");
    assert!(xml.contains("number=\"2\""), "valid hairpin-num must be emitted: {xml}");
    assert!(xml.contains("number=\"1&quot;&lt;x&gt;\""), "volta number must be XML-escaped: {xml}");
    assert!(!has_errors(&validate_musicxml(&xml)));

    let mscx = mscz::to_mscx(&score, &mut losses);
    assert!(mscx.contains("<InstrumentChange>"), "to_mscx must emit <InstrumentChange>: {mscx}");
    assert!(mscx.contains("<transposeChromatic>-14</transposeChromatic>"), "mid-bar transpose missing: {mscx}");
    assert!(mscx.contains("<transposeChromatic>0</transposeChromatic>"), "standalone beat-0 transpose missing: {mscx}");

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
    let m1 = imported.parts[0].measure_attrs.iter().find(|a| a.measure == 1).expect("m1 attrs");
    assert!(
        m1.timed_events.iter().any(|te| te.kind == "inst-change" && (te.onset_beats - 2.0).abs() < 1e-6),
        "mid-bar <InstrumentChange> must emit TimedEvent: {:?}",
        m1.timed_events
    );
    assert!(
        m1.timed_events.iter().any(|te| te.kind == "transpose" && te.value == "7:12" && (te.onset_beats - 2.0).abs() < 1e-6),
        "mid-bar <InstrumentChange> transpose TimedEvent missing: {:?}",
        m1.timed_events
    );
    let m2 = imported.parts[0].measure_attrs.iter().find(|a| a.measure == 2).expect("m2 attrs");
    assert_eq!(
        m2.full.as_deref().and_then(|f| f.transpose),
        Some((0, 0)),
        "C-instrument return swap without transpose tags must default mf.transpose = Some((0, 0))"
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
