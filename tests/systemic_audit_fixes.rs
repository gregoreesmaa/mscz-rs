#![cfg(all(feature = "bekern", any(feature = "wasm", feature = "ffi")))]

use mscz::bekern::{stitch_pages_bekern, to_bekern_v4};
use mscz::decode::{decode_bekern_unmerged, decode_bekern_unmerged_lenient};
use mscz::musicxml_import::{bekern_events, score_input_from_musicxml, staff_headers};
use mscz::wasm::{
    compile_bekern_to_mscz, compile_bekern_to_mscz_and_musicxml, compile_bekern_to_musicxml,
    stitch_uni_bekern,
};
use mscz::{
    has_errors, parse_score, read_mscz, to_mscx, to_musicxml, validate_mscz, validate_musicxml,
    FullMeasureExt, FullNoteExt, FullPartExt, MeasureAttr, NoteInput, PartInput, ScoreInput,
    TimeSig,
};

#[test]
fn wasm_resolves_non_generic_part_names_across_all_entrypoints() {
    let bekern = "<schema:full> <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 \
                  <part> <part_name> Alto Sax </text_span> <staff-def> lines-5 clef-G-2 key+3 \
                  voice-1 whole C 5 <staff> voice-1 whole A 4 bar-light-heavy";

    let (mscz, xml) =
        compile_bekern_to_mscz_and_musicxml(bekern, Some("WASM Band")).expect("fused compile");
    assert!(!has_errors(&validate_mscz(&mscz)));
    assert!(!has_errors(&validate_musicxml(&xml)));

    let contents = read_mscz(&mscz).expect("read_mscz");
    assert!(
        contents.mscx.contains("wind.flutes.flute"),
        "expected flute instrumentId in mscx:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<program value=\"73\"/>"),
        "expected flute MIDI program 73 (0-based 74-1) in mscx:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("wind.reed.saxophone.alto"),
        "expected alto sax instrumentId in mscx:\n{}",
        contents.mscx
    );
    // Zero-Computer-Parsing OCR rule: <schema:full> preserves model-emitted <transpose>
    // (here absent) rather than fabricating pitch transpositions from <part_name> OCR text.
    assert!(
        !contents
            .mscx
            .contains("<transposeChromatic>"),
        "must not synthesize transpose from <part_name> on <schema:full>:\n{}",
        contents.mscx
    );
    assert!(xml.contains("<instrument-sound>wind.flutes.flute</instrument-sound>"));
    assert!(xml.contains("<midi-program>74</midi-program>"));
    assert!(!xml.contains("<transpose>"));

    // Explicit model-emitted <transpose> in <schema:full> IS preserved alongside OCR metadata.
    let explicit_tr = "<schema:full> <part> <part_name> Flute </text_span> <staff-def> lines-5 clef-G-2 key+0 time-4-4 \
                       <part> <part_name> Alto Sax </text_span> <staff-def> lines-5 clef-G-2 key+3 <transpose> -5 -9 \
                       voice-1 whole C 5 <staff> voice-1 whole A 4 bar-light-heavy";
    let (_mscz_tr, xml_tr) =
        compile_bekern_to_mscz_and_musicxml(explicit_tr, Some("WASM Band Explicit"))
            .expect("fused compile with explicit transpose");
    assert!(xml_tr.contains("<chromatic>-9</chromatic>"));
    assert!(xml_tr.contains("<instrument-sound>wind.reed.saxophone.alto</instrument-sound>"));

    let mscz_only = compile_bekern_to_mscz(bekern, Some("WASM Band")).expect("mscz compile");
    assert_eq!(read_mscz(&mscz_only).unwrap().mscx, contents.mscx);

    let xml_only = compile_bekern_to_musicxml(bekern, Some("WASM Band")).expect("xml compile");
    assert_eq!(xml_only, xml);
}

#[test]
fn wasm_stitch_handles_numeral_span_and_bar_mid() {
    // 1. `<numeral>` containing words like `key+4` / `bar` must stay verbatim and not corrupt state.
    let raw_num = "clef-G-2 key+0 time-4-4 whole C 4 <numeral> @0 I64 key+4 bar </text_span> bar \
                   <sys> clef-G-2 key+0 time-4-4 whole D 4 bar-light-heavy";
    let stitched_num = stitch_uni_bekern(raw_num);
    assert!(
        stitched_num.contains("<numeral> @0 I64 key+4 bar </text_span>"),
        "numeral span must stay intact: {stitched_num}"
    );
    assert_eq!(
        stitched_num.matches("key+0").count(),
        1,
        "system 2 courtesy key+0 should still dedup: {stitched_num}"
    );

    // 2. `<bar-mid> bar` on staff 1 must not reset body_staff to 0 or suppress inter-system `bar`.
    let raw_mid = "clef-G-2 key+0 time-4-4 clef-F-4 key+0 voice-1 whole C 5 <staff> voice-1 half C 3 <bar-mid> bar clef-G-2 half D 4 \
                   <sys> clef-G-2 key+0 clef-G-2 key+0 voice-1 whole E 5 <staff> voice-1 whole G 4 bar-light-heavy";
    let stitched_mid = stitch_uni_bekern(raw_mid);
    assert!(
        stitched_mid.contains("half D 4 bar <sys>"),
        "missing closing bar after system without closing barline: {stitched_mid}"
    );
    assert_eq!(
        stitched_mid.matches("clef-G-2").count(),
        2,
        "staff 1 clef change after `<bar-mid> bar` must still track on staff 1: {stitched_mid}"
    );

    // 3. `<bar-mid> bar` immediately at end of system must still insert a closing `bar` before `<sys>`.
    let raw_end_mid = "clef-G-2 key+0 time-4-4 half C 4 <bar-mid> bar <sys> clef-G-2 key+0 whole D 4 bar-light-heavy";
    let stitched_end_mid = stitch_uni_bekern(raw_end_mid);
    assert!(
        stitched_end_mid.contains("<bar-mid> bar bar <sys>"),
        "expected closing bar after trailing `<bar-mid> bar`: {stitched_end_mid}"
    );
}

#[test]
fn pickup_measure_numbering_stays_at_one_for_bar_1_across_all_staff_counts() {
    for n_staves in [1usize, 2, 3] {
        let mut parts = Vec::new();
        for s in 0..n_staves {
            parts.push(PartInput {
                name: format!("Staff {}", s + 1),
                notes: vec![
                    NoteInput::note("C4", 0.0, 1.0),
                    NoteInput::note("D4", 1.0, 4.0),
                    NoteInput::note("E4", 5.0, 4.0),
                ],
                clef_sign: Some(if s + 1 == n_staves && n_staves > 1 {
                    'F'
                } else {
                    'G'
                }),
                clef_line: Some(if s + 1 == n_staves && n_staves > 1 {
                    4
                } else {
                    2
                }),
                ..Default::default()
            });
        }
        let mut score_in = ScoreInput {
            title: Some(format!("Pickup {n_staves}-staff")),
            time: Some(TimeSig {
                beats: 4,
                beat_type: 4,
            }),
            measure_attrs: vec![MeasureAttr {
                measure: 1,
                full: Some(Box::new(FullMeasureExt {
                    pickup: true,
                    ..Default::default()
                })),
                ..Default::default()
            }],
            parts,
            ..Default::default()
        };
        if n_staves >= 2 {
            score_in.parts[0].full = Some(Box::new(FullPartExt {
                group_symbol: Some("brace".to_string()),
                ..Default::default()
            }));
            score_in.parts[n_staves - 1].full = Some(Box::new(FullPartExt {
                group_stop: true,
                ..Default::default()
            }));
        }
        let (sc, mut losses) = parse_score(&score_in).expect("parse pickup score");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(!has_errors(&validate_musicxml(&xml)));
        assert!(
            xml.contains("<measure number=\"0\" implicit=\"yes\">"),
            "{n_staves}-staff missing pickup bar 0:\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"1\">"),
            "{n_staves}-staff bar 1 after pickup must be number=\"1\":\n{xml}"
        );
        assert!(
            xml.contains("<measure number=\"2\">"),
            "{n_staves}-staff bar 2 after pickup must be number=\"2\":\n{xml}"
        );
        assert!(
            !xml.contains("<measure number=\"3\">"),
            "{n_staves}-staff should not have measure number=\"3\":\n{xml}"
        );
    }
}

#[test]
fn mscx_sparse_staggered_voices_preserve_ties_and_slurs() {
    // Measure 1 (beats 0..4): voice 1 only.
    // Measure 2 (beats 4..8): voice 1 + voice 2 enters with tie & slur start.
    // Measure 3 (beats 8..12): voice 1 + voice 2 resolves tie & slur stop.
    let mut v2_start = NoteInput::note("E4", 4.0, 4.0);
    v2_start.voice = 2;
    v2_start.tie_start = true;
    v2_start.slur_start = true;

    let mut v2_end = NoteInput::note("E4", 8.0, 4.0);
    v2_end.voice = 2;
    v2_end.tie_stop = true;
    v2_end.slur_stop = true;

    let score_in = ScoreInput {
        title: Some("Fugue Sparse Voice".to_string()),
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        parts: vec![PartInput {
            name: "Keyboard".to_string(),
            notes: vec![
                NoteInput::note("C5", 0.0, 4.0),
                NoteInput::note("D5", 4.0, 4.0),
                NoteInput::note("C5", 8.0, 4.0),
                v2_start,
                v2_end,
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    let (sc, mut losses) = parse_score(&score_in).expect("parse sparse voice");
    let mscx = to_mscx(&sc, &mut losses);
    assert!(
        mscx.contains("<Spanner type=\"Tie\">"),
        "expected Tie spanner for staggered voice 2:\n{mscx}"
    );
    assert!(
        mscx.contains("<Spanner type=\"Slur\">"),
        "expected Slur spanner for staggered voice 2:\n{mscx}"
    );
}

#[test]
fn repeat_both_and_percussion_lines_and_stem_and_hairpins() {
    // 1. `repeat-both` closes volta in MusicXML and emits endRepeat + next-bar startRepeat in MSCX.
    let bekern_rep = "clef-G-2 key+0 time-4-4 whole C 4 bar \
                      volta-1 whole D 4 bar-repeat-both \
                      volta-2 whole E 4 bar-light-heavy";
    let dec_rep = decode_bekern_unmerged(bekern_rep).expect("decode repeat-both");
    let (sc_rep, mut losses_rep) = parse_score(&dec_rep).expect("parse repeat-both");
    let xml_rep = to_musicxml(&sc_rep, &mut losses_rep);
    assert!(!has_errors(&validate_musicxml(&xml_rep)));
    assert!(
        xml_rep.contains("<ending number=\"1\" type=\"stop\"/>"),
        "repeat-both should close volta 1 with type=\"stop\":\n{xml_rep}"
    );
    let mscx_rep = to_mscx(&sc_rep, &mut losses_rep);
    assert_eq!(mscx_rep.matches("<endRepeat>2</endRepeat>").count(), 1);
    assert_eq!(mscx_rep.matches("<startRepeat/>").count(), 1);

    // 2. 1-line and 3-line percussion + 'X' clef in MSCX.
    let perc_in = ScoreInput {
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        parts: vec![
            PartInput {
                name: "Snare".to_string(),
                clef_sign: Some('p'),
                clef_line: Some(2),
                notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                full: Some(Box::new(FullPartExt {
                    staff_lines: Some(1),
                    ..Default::default()
                })),
                ..Default::default()
            },
            PartInput {
                name: "Toms".to_string(),
                clef_sign: Some('X'),
                clef_line: Some(2),
                notes: vec![NoteInput::note("C5", 0.0, 4.0)],
                full: Some(Box::new(FullPartExt {
                    staff_lines: Some(3),
                    ..Default::default()
                })),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let (sc_perc, mut losses_perc) = parse_score(&perc_in).expect("parse perc");
    let mscx_perc = to_mscx(&sc_perc, &mut losses_perc);
    assert!(mscx_perc.contains("<name>perc1Line</name>"));
    assert!(mscx_perc.contains("<lines>1</lines>"));
    assert!(mscx_perc.contains("<name>perc3Line</name>"));
    assert!(mscx_perc.contains("<lines>3</lines>"));
    assert_eq!(
        mscx_perc
            .matches("<concertClefType>PERC</concertClefType>")
            .count(),
        2
    );

    // 3. Invalid `<stem>sprechgesang</stem>` is never emitted; valid `<stem>up</stem>` is emitted.
    let mut sprech_note = NoteInput::note("C4", 0.0, 4.0);
    sprech_note.full = Some(Box::new(FullNoteExt {
        stem: Some("stem-sprech".to_string()),
        ..Default::default()
    }));
    let sprech_in = ScoreInput {
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        parts: vec![PartInput {
            name: "Voice".to_string(),
            notes: vec![sprech_note],
            ..Default::default()
        }],
        ..Default::default()
    };
    let (sc_sp, mut losses_sp) = parse_score(&sprech_in).expect("parse sprech");
    let xml_sp = to_musicxml(&sc_sp, &mut losses_sp);
    assert!(!has_errors(&validate_musicxml(&xml_sp)));
    assert!(
        !xml_sp.contains("sprechgesang"),
        "invalid stem enum:\n{xml_sp}"
    );
    assert!(xml_sp.contains("<stem>up</stem>"));

    // 4. `hairpin-in` + `hairpin-niente` and `hairpin-out` + `hairpin-dashed`.
    let bekern_hp = "clef-G-2 key+0 time-4-4 hairpin-in hairpin-niente quarter C 4 hairpin-stop quarter D 4 \
                     hairpin-out hairpin-dashed quarter E 4 hairpin-stop quarter F 4 bar-light-heavy";
    let (dec_hp, w_hp) = decode_bekern_unmerged_lenient(bekern_hp).expect("decode hp");
    assert_eq!(
        w_hp.orphan_closers, 0,
        "stop should not be dropped: {w_hp:?}"
    );
    assert_eq!(
        w_hp.unclosed_spans, 0,
        "in/out should be closed cleanly: {w_hp:?}"
    );
    let (sc_hp, mut losses_hp) = parse_score(&dec_hp).expect("parse hp");
    let xml_hp = to_musicxml(&sc_hp, &mut losses_hp);
    assert!(
        xml_hp.contains("<wedge type=\"crescendo\" niente=\"yes\"/>"),
        "{xml_hp}"
    );
    assert!(
        xml_hp.contains("<wedge type=\"diminuendo\" line-type=\"dashed\"/>"),
        "{xml_hp}"
    );
    assert_eq!(
        xml_hp.matches("<wedge type=\"stop\"/>").count(),
        2,
        "{xml_hp}"
    );
}

#[test]
fn cross_bar_tied_accidental_suppressed_and_compound_accidental_canonicalized() {
    // Bar 1: F#4 tied across barline to Bar 2 F#4 (unmerged `tie-stop`), followed by untied F#4 in Bar 2.
    let bekern_tie = "clef-G-2 key+0 time-4-4 half C 4 half F 4 a1 tie-start bar \
                      half F 4 a1 tie-stop half F 4 a1 bar-light-heavy";
    let dec_tie = decode_bekern_unmerged(bekern_tie).expect("decode tied accidental");
    let (sc_tie, mut losses_tie) = parse_score(&dec_tie).expect("parse tied accidental");
    let xml_tie = to_musicxml(&sc_tie, &mut losses_tie);
    assert!(!has_errors(&validate_musicxml(&xml_tie)));

    // Measure 2 should have NO `<accidental>` on the first (tied) F#4, and ONE `<accidental>sharp</accidental>`
    // on the second (untied) F#4!
    let m2_start = xml_tie.find("<measure number=\"2\">").expect("measure 2");
    let m2 = &xml_tie[m2_start..];
    let notes: Vec<&str> = m2.split("<note>").skip(1).collect();
    assert_eq!(notes.len(), 2, "expected 2 notes in measure 2:\n{m2}");
    assert!(
        !notes[0].contains("<accidental"),
        "tied continuation note across barline must suppress <accidental>:\n{}",
        notes[0]
    );
    assert!(
        notes[1].contains("<accidental>sharp</accidental>"),
        "untied F#4 after tied continuation must emit <accidental>sharp</accidental>:\n{}",
        notes[1]
    );

    // `natural-sharp` / `natural-flat` <-> `a0#` / `a0b` round-trip via musicxml_import -> bekern_v4 -> decode -> musicxml.
    let src_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <note><pitch><step>F</step><alter>1</alter><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><accidental>natural-sharp</accidental></note>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><accidental>natural-flat</accidental></note>
    </measure>
  </part>
</score-partwise>"#;
    let imported = score_input_from_musicxml(src_xml).expect("import compound acc");
    let (sc_imp, mut losses_imp) = parse_score(&imported).expect("parse imported");
    let reexported = to_musicxml(&sc_imp, &mut losses_imp);
    assert!(reexported.contains("<accidental>natural-sharp</accidental>"));
    assert!(reexported.contains("<accidental>natural-flat</accidental>"));

    let hdrs = staff_headers(src_xml).expect("staff headers");
    let evs = bekern_events(src_xml).expect("bekern events");
    let (bk_toks, _) = to_bekern_v4(&evs, &hdrs).expect("to_bekern_v4");
    let bk_str = bk_toks.join(" ");
    assert!(
        bk_str.contains("a0#"),
        "expected a0# in bekern_v4: {bk_str}"
    );
    assert!(
        bk_str.contains("a0b"),
        "expected a0b in bekern_v4: {bk_str}"
    );
    assert!(
        !bk_str.contains("natural-sharp"),
        "invalid bekern token leaked: {bk_str}"
    );
    let dec_bk = decode_bekern_unmerged(&bk_str).expect("decode v4 compound acc");
    let (sc_bk, mut losses_bk) = parse_score(&dec_bk).expect("parse v4 compound acc");
    let xml_bk = to_musicxml(&sc_bk, &mut losses_bk);
    assert!(xml_bk.contains("<accidental>natural-sharp</accidental>"));
    assert!(xml_bk.contains("<accidental>natural-flat</accidental>"));
}

#[test]
fn decode_lenient_hairpin_lines_volta_guards_and_partial_bar_grace_remap() {
    // 1. `cresc-line` / `dim-line` keep their `hairpin-stop`.
    let raw_hp = "clef-G-2 key+0 time-4-4 hairpin-cresc-line quarter C 4 hairpin-stop quarter D 4 \
                  hairpin-dim-line quarter E 4 hairpin-stop quarter F 4 bar-light-heavy";
    let (dec_hp, w_hp) = decode_bekern_unmerged_lenient(raw_hp).expect("lenient decode hp");
    assert_eq!(
        w_hp.orphan_closers, 0,
        "cresc-line/dim-line stop dropped: {w_hp:?}"
    );
    assert_eq!(
        w_hp.unclosed_spans, 0,
        "cresc-line/dim-line left open: {w_hp:?}"
    );
    assert_eq!(w_hp.skipped_tokens, 0, "unexpected skipped token: {w_hp:?}");
    let (sc_hp, mut l_hp) = parse_score(&dec_hp).expect("parse hp");
    let xml_hp = to_musicxml(&sc_hp, &mut l_hp);
    assert_eq!(
        xml_hp.matches("<wedge type=\"stop\"/>").count(),
        2,
        "{xml_hp}"
    );

    // 2. Orphan `volta-comma` / `volta-close` are ignored rather than setting `volta="comma"|"close"`.
    let raw_volta = "clef-G-2 key+0 time-4-4 volta-comma volta-close whole G 4 bar-light-heavy";
    let (dec_volta, _) = decode_bekern_unmerged_lenient(raw_volta).expect("lenient decode volta");
    assert!(
        dec_volta.measure_attrs.iter().all(|a| a.volta.is_none()),
        "orphan volta-comma/volta-close must not set volta: {:?}",
        dec_volta.measure_attrs
    );

    // 2. Cross-page `<partial_bar>` with grace notes remaps `@i` indices accurately.
    let p1 = "<schema:full> clef-G-2 key+0 time-4-4 \
              quarter C 4 quarter D 4 bar \
              <partial_bar> grace eighth E 4 quarter F 4 <sys_lyr> @0 One @1 Two @3 Three </text_span>";
    let p2 = "<schema:full> clef-G-2 key+0 time-4-4 \
              <partial_bar> grace eighth G 4 quarter A 4 quarter B 4 bar-light-heavy \
              <sys_lyr> @1 Four @2 Five </text_span>";
    let stitched = stitch_pages_bekern(&[p1, p2]);
    let dec_st = decode_bekern_unmerged(&stitched).expect("decode stitched partial bar");
    let (sc_st, mut losses_st) = parse_score(&dec_st).expect("parse stitched partial bar");
    let xml_st = to_musicxml(&sc_st, &mut losses_st);
    assert!(!has_errors(&validate_musicxml(&xml_st)));
    assert!(
        xml_st.contains("<text>Four</text>") && xml_st.contains("<text>Five</text>"),
        "cross-page @i lyric anchors with grace notes must survive remap:\n{xml_st}"
    );
}

#[test]
fn tab_default_6str_guitar_reconciliation_and_c_major_chromatic_spelling() {
    // Untuned 6-string guitar TAB (no explicit `tuning-*` token): wrong model pitches
    // reconcile to standard guitar tuning (E2 A2 D3 G3 B3 E4) with C-major chromatic spelling
    // (`C, C#, D, Eb, E, F, F#, G, G#, A, Bb, B` for `key+0`), and emit 6 `<staff-tuning>` lines.
    let bekern = "<schema:full> <part> <staff-def> lines-6 clef-T-5 key+0 time-4-4 \
        voice-1 quarter G 2 a+1 str-6 fret-3 \
        quarter C 3 a+1 str-5 fret-1 \
        quarter D 3 str-4 fret-1 \
        quarter G 3 a+1 str-3 fret-3 bar";
    let (dec, _) = decode_bekern_unmerged_lenient(bekern).expect("decode untuned 6-str TAB");
    let pitches: Vec<Option<&str>> = dec.parts[0]
        .notes
        .iter()
        .map(|n| n.pitch.as_deref())
        .collect();
    assert_eq!(
        pitches,
        vec![Some("G2"), Some("Bb2"), Some("Eb3"), Some("Bb3")],
        "C-major chromatic spelling must emit Eb/Bb (not D#/A#) and reconcile G#2->G2"
    );
    let (sc, mut losses) = parse_score(&dec).expect("parse TAB");
    let xml = to_musicxml(&sc, &mut losses);
    assert!(!has_errors(&validate_musicxml(&xml)));
    assert_eq!(
        xml.matches("<staff-tuning ").count(),
        6,
        "missing 6 default <staff-tuning>:\n{xml}"
    );
    assert!(xml.contains(r#"<staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>"#));
    assert!(xml.contains(r#"<staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>"#));
}

#[test]
fn harmony_major_triad_emits_major_kind_and_nc_emits_none() {
    let bekern = "<schema:full> clef-G-2 key+0 time-4-4 \
        voice-1 quarter C 4 quarter D 4 quarter E 4 quarter F 4 bar \
        voice-1 quarter G 4 quarter A 4 half B 4 bar \
        <harm> @0 C @1 Cmaj @2 CM @3 C(maj) @4 N.C. </text_span>";
    let (dec, _) = decode_bekern_unmerged_lenient(bekern).expect("decode harmony stream");
    let (sc, mut losses) = parse_score(&dec).expect("parse harmony stream");
    let xml = to_musicxml(&sc, &mut losses);
    assert!(!has_errors(&validate_musicxml(&xml)));
    assert!(
        xml.contains(
            "<harmony><root><root-step>C</root-step></root><kind text=\"\">major</kind></harmony>"
        ),
        "{xml}"
    );
    assert!(xml.contains("<harmony><root><root-step>C</root-step></root><kind text=\"maj\">major</kind></harmony>"), "{xml}");
    assert!(
        xml.contains(
            "<harmony><root><root-step>C</root-step></root><kind text=\"M\">major</kind></harmony>"
        ),
        "{xml}"
    );
    assert!(xml.contains("<harmony><root><root-step>C</root-step></root><kind text=\"(maj)\">major</kind></harmony>"), "{xml}");
    assert!(xml.contains("<harmony><root><root-step text=\"\">C</root-step></root><kind text=\"N.C.\">none</kind></harmony>"), "{xml}");

    // Round-trip N.C. back through MusicXML importer cleanly as "N.C." (not "CN.C.").
    let re_events = bekern_events(&xml).expect("re-import harmony events");
    let re_harms: Vec<String> = re_events
        .iter()
        .filter_map(|ev| ev.full.as_ref())
        .flat_map(|f| {
            f.text_spans
                .iter()
                .filter(|(k, _)| k == "<harm>")
                .map(|(_, v)| v.clone())
        })
        .collect();
    assert_eq!(
        re_harms,
        vec!["C", "Cmaj", "CM", "C(maj)", "N.C."],
        "harmonies including N.C. must round-trip cleanly: {re_harms:?}"
    );
}

#[test]
fn mid_piece_incomplete_split_bar_and_light_heavy_split_preserve_durations() {
    // Mirrors fiddle-strathspey:
    //  m1: 1/8 opening pickup
    //  m2: 4/4 full bar
    //  m3: 1/32 standalone mid-piece split bar (zero rests)
    //  m4: 4/4 full bar
    //  m5: 3.5-beat bar closed by non-final `bar-light-heavy`
    //  m6: 0.5-beat complementary anacrusis bar
    //  m7: 4/4 final bar
    let bekern = "<schema:full> clef-G-2 key+0 time-4-4 \
        voice-1 eighth E 5 bar \
        voice-1 whole C 5 bar \
        voice-1 32nd B 4 bar \
        voice-1 whole A 4 bar \
        voice-1 half D 5 quarter E 5 eighth F 5 bar-light-heavy \
        voice-1 eighth G 5 bar \
        voice-1 whole C 5 bar-light-heavy";
    let (dec, _) = decode_bekern_unmerged_lenient(bekern).expect("decode split bars");
    let (sc, mut losses) = parse_score(&dec).expect("parse split bars");
    let wins = sc.measure_windows();
    let durs: Vec<i64> = wins.iter().map(|&(a, b)| b - a).collect();
    assert_eq!(
        durs,
        vec![240, 1920, 60, 1920, 1680, 240, 1920],
        "split bars must preserve exact tick durations without rest padding"
    );
    let xml = to_musicxml(&sc, &mut losses);
    assert!(
        !xml.contains("<rest"),
        "split bars must emit zero phantom rests:\n{xml}"
    );
    assert!(!has_errors(&validate_musicxml(&xml)));
}

#[test]
fn all_bar_rest_score_preserves_measures_and_measure_rests_in_strict_and_lenient() {
    let bekern =
        "<schema:full> <part> <part_name> Flute </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
        <part> <part_name> Oboe </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
        bar-rest <staff> bar-rest bar \
        bar-rest <staff> bar-rest bar \
        bar-rest <staff> bar-rest bar-light-heavy";
    // Both lenient and strict modes must preserve all 3 <measure>s across 2 <part>s with <rest measure="yes"/>.
    let (dec_len, _) = decode_bekern_unmerged_lenient(bekern).expect("lenient decode all-bar-rest");
    assert!(!mscz::is_empty_score_input(&dec_len));
    let (sc, mut losses) = parse_score(&dec_len).expect("parse all-bar-rest score (lenient)");
    let xml = to_musicxml(&sc, &mut losses);
    assert_eq!(xml.matches("<part id=").count(), 2);
    assert_eq!(
        xml.matches("<measure ").count(),
        6,
        "expected 3 measures x 2 parts:\n{xml}"
    );
    assert_eq!(
        xml.matches(r#"<rest measure="yes"/>"#).count(),
        6,
        "expected 6 measure rests:\n{xml}"
    );
    assert!(!has_errors(&validate_musicxml(&xml)));

    let dec_strict = decode_bekern_unmerged(bekern).expect("strict decode all-bar-rest");
    assert!(!mscz::is_empty_score_input(&dec_strict));
    let (sc_s, mut losses_s) = parse_score(&dec_strict).expect("parse all-bar-rest score (strict)");
    let xml_s = to_musicxml(&sc_s, &mut losses_s);
    assert_eq!(xml_s.matches("<part id=").count(), 2);
    assert_eq!(xml_s.matches("<measure ").count(), 6);
    assert_eq!(xml_s.matches(r#"<rest measure="yes"/>"#).count(), 6);
    assert!(!has_errors(&validate_musicxml(&xml_s)));
}

#[test]
fn impl9_all_bar_rest_and_multirest_pages_with_harmonies_and_dirs_preserve_parts_and_bars() {
    // 1. Single-part chord/direction tacet page with <harm-open>, D.S., <dir>, and bar-rest
    let single = "<schema:full> <part> <part_name> Guitar </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
        voice-1 <harm-open> harm-root-G harm-qual-dom <harm-close> bar-rest bar \
        D.S. voice-1 bar-rest bar-light-heavy <dir> @0 Coda </text_span>";
    let dec_single = decode_bekern_unmerged(single).expect("decode single bar-rest");
    assert!(!mscz::is_empty_score_input(&dec_single));
    let (sc_single, mut l_single) = parse_score(&dec_single).expect("parse single bar-rest");
    let xml_single = to_musicxml(&sc_single, &mut l_single);
    assert!(!has_errors(&validate_musicxml(&xml_single)));
    assert_eq!(xml_single.matches("<part id=").count(), 1);
    assert_eq!(xml_single.matches("<measure ").count(), 2);
    assert_eq!(xml_single.matches(r#"<rest measure="yes"/>"#).count(), 2);
    assert!(xml_single.contains("<harmony>"), "{xml_single}");
    assert!(xml_single.contains("<words>Coda</words>"), "{xml_single}");

    // 2. Single-part bar-rest-hidden and <multirest> multirest-1 / multirest-4 pages
    for (tok_stream, expected_bars) in [
        ("<schema:full> clef-G-2 key+0 time-4-4 voice-1 bar-rest-hidden bar voice-1 bar-rest-hidden bar", 2usize),
        ("<schema:full> clef-G-2 key+0 time-4-4 <multirest> multirest-1 bar", 1usize),
        ("<schema:full> clef-G-2 key+0 time-4-4 <multirest> multirest-4 bar", 4usize),
    ] {
        let dec = decode_bekern_unmerged(tok_stream).expect("decode hidden/multirest");
        assert!(!mscz::is_empty_score_input(&dec), "must be non-empty: {tok_stream}");
        let (sc, mut losses) = parse_score(&dec).expect("parse hidden/multirest");
        let xml = to_musicxml(&sc, &mut losses);
        assert!(!has_errors(&validate_musicxml(&xml)));
        assert_eq!(xml.matches("<measure ").count(), expected_bars, "{tok_stream}\n{xml}");
    }

    // 3. 4-part (SATB / quartet) all-bar-rest page with <harm-open> and <dir>
    let four_part = "<schema:full> \
        <part> <part_name> Violin I </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
        <part> <part_name> Violin II </text_span> <staff-def> clef-G-2 key+0 time-4-4 \
        <part> <part_name> Viola </text_span> <staff-def> clef-C-3 key+0 time-4-4 \
        <part> <part_name> Cello </text_span> <staff-def> clef-F-4 key+0 time-4-4 \
        voice-1 <harm-open> harm-root-C harm-qual-maj <harm-close> bar-rest <staff> voice-1 bar-rest <staff> voice-1 bar-rest <staff> voice-1 bar-rest bar \
        voice-1 bar-rest <staff> voice-1 bar-rest <staff> voice-1 bar-rest <staff> voice-1 bar-rest bar-light-heavy <dir> @0 Tacet </text_span>";
    let dec4 = decode_bekern_unmerged(four_part).expect("decode 4-part all-bar-rest");
    assert!(!mscz::is_empty_score_input(&dec4));
    let (sc4, mut l4) = parse_score(&dec4).expect("parse 4-part all-bar-rest");
    let xml4 = to_musicxml(&sc4, &mut l4);
    assert!(!has_errors(&validate_musicxml(&xml4)));
    assert_eq!(xml4.matches("<part id=").count(), 4);
    assert_eq!(xml4.matches("<measure ").count(), 8);
    assert_eq!(xml4.matches(r#"<rest measure="yes"/>"#).count(), 8);
    assert!(xml4.contains("<harmony>"), "{xml4}");
    assert!(xml4.contains("<words>Tacet</words>"), "{xml4}");

    // 4. Genuine empty / NMHR inputs still abstain cleanly to empty score
    for empty_stream in ["", "   ", "\n\t ", "<empty>", "<schema:full> <empty>"] {
        let dec_e = decode_bekern_unmerged(empty_stream).expect("decode empty NMHR");
        assert!(
            mscz::is_empty_score_input(&dec_e),
            "empty/NMHR stream {empty_stream:?} must still be empty"
        );
        let xml_e = mscz::to_empty_musicxml("Empty");
        assert!(!xml_e.contains("<measure"));
    }
    for empty_lenient in ["", "   ", "<bos> <eos>", "<bos> <pad> <eos>", "<empty>"] {
        let (dec_e, _) = decode_bekern_unmerged_lenient(empty_lenient).expect("decode empty lenient");
        assert!(
            mscz::is_empty_score_input(&dec_e),
            "lenient empty/NMHR stream {empty_lenient:?} must still be empty"
        );
    }
}
