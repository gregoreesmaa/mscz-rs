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
    assert!(
        contents.mscx.contains("<transposeChromatic>-9</transposeChromatic>"),
        "expected alto sax transposition in mscx:\n{}",
        contents.mscx
    );
    assert!(xml.contains("<instrument-sound>wind.flutes.flute</instrument-sound>"));
    assert!(xml.contains("<midi-program>74</midi-program>"));
    assert!(xml.contains("<chromatic>-9</chromatic>"));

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
    assert_eq!(mscx_perc.matches("<concertClefType>PERC</concertClefType>").count(), 2);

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
    assert!(!xml_sp.contains("sprechgesang"), "invalid stem enum:\n{xml_sp}");
    assert!(xml_sp.contains("<stem>up</stem>"));

    // 4. `hairpin-in` + `hairpin-niente` and `hairpin-out` + `hairpin-dashed`.
    let bekern_hp = "clef-G-2 key+0 time-4-4 hairpin-in hairpin-niente quarter C 4 hairpin-stop quarter D 4 \
                     hairpin-out hairpin-dashed quarter E 4 hairpin-stop quarter F 4 bar-light-heavy";
    let (dec_hp, w_hp) = decode_bekern_unmerged_lenient(bekern_hp).expect("decode hp");
    assert_eq!(w_hp.orphan_closers, 0, "stop should not be dropped: {w_hp:?}");
    assert_eq!(w_hp.unclosed_spans, 0, "in/out should be closed cleanly: {w_hp:?}");
    let (sc_hp, mut losses_hp) = parse_score(&dec_hp).expect("parse hp");
    let xml_hp = to_musicxml(&sc_hp, &mut losses_hp);
    assert!(xml_hp.contains("<wedge type=\"crescendo\" niente=\"yes\"/>"), "{xml_hp}");
    assert!(xml_hp.contains("<wedge type=\"diminuendo\" line-type=\"dashed\"/>"), "{xml_hp}");
    assert_eq!(xml_hp.matches("<wedge type=\"stop\"/>").count(), 2, "{xml_hp}");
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
    assert!(bk_str.contains("a0#"), "expected a0# in bekern_v4: {bk_str}");
    assert!(bk_str.contains("a0b"), "expected a0b in bekern_v4: {bk_str}");
    assert!(!bk_str.contains("natural-sharp"), "invalid bekern token leaked: {bk_str}");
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
    assert_eq!(w_hp.orphan_closers, 0, "cresc-line/dim-line stop dropped: {w_hp:?}");
    assert_eq!(w_hp.unclosed_spans, 0, "cresc-line/dim-line left open: {w_hp:?}");
    assert_eq!(w_hp.skipped_tokens, 0, "unexpected skipped token: {w_hp:?}");
    let (sc_hp, mut l_hp) = parse_score(&dec_hp).expect("parse hp");
    let xml_hp = to_musicxml(&sc_hp, &mut l_hp);
    assert_eq!(xml_hp.matches("<wedge type=\"stop\"/>").count(), 2, "{xml_hp}");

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
