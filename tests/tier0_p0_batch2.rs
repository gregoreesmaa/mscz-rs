#![cfg(feature = "bekern")]

use mscz::{
    decode::decode_bekern_unmerged_lenient, musicxml_import::bekern_events, parse_score, to_mscx,
    to_musicxml, LossTable,
};

#[cfg(feature = "wasm")]
#[test]
fn rw23_wasm_lenient_preserves_sys_and_unstack_merged_double_systems() {
    // 2 systems: sys 1 has 4 staves, sys 2 has 8 staves (merged double-system).
    // Lenient WASM decode must preserve `<sys>` so `unstack_merged_double_systems` fires
    // and keeps 4 parts instead of inflating to 8 parts!
    let hdr = "<schema:full> \
               <part> <staff-def> clef-G-2 key+0 time-4-4 \
               <part> <staff-def> clef-G-2 key+0 time-4-4 \
               <part> <staff-def> clef-C-3 key+0 time-4-4 \
               <part> <staff-def> clef-F-4 key+0 time-4-4";
    let s4 = "quarter C 4 quarter D 4 half E 4 \
              <staff> whole G 4 \
              <staff> whole C 4 \
              <staff> whole C 3 bar";
    let s8_mid = "whole C 5 \
              <staff> whole G 4 \
              <staff> whole E 4 \
              <staff> whole C 3 \
              <staff> whole D 5 \
              <staff> whole A 4 \
              <staff> whole F 4 \
              <staff> whole D 3 bar";
    let s8_end = "whole C 5 \
              <staff> whole G 4 \
              <staff> whole E 4 \
              <staff> whole C 3 \
              <staff> whole D 5 \
              <staff> whole A 4 \
              <staff> whole F 4 \
              <staff> whole D 3 bar-light-heavy";
    let full = format!("{hdr} {s4} <sys> {s4} <sys> {s8_mid} {s8_end}");
    let (mscz, xml) =
        mscz::wasm::compile_bekern_to_mscz_and_musicxml_lenient(&full, Some("Quartet"))
            .expect("wasm lenient compile should succeed");
    assert!(mscz.len() > 100 && &mscz[0..2] == b"PK");
    let part_count = xml.matches("<part id=").count();
    assert_eq!(
        part_count, 4,
        "expected 4 unstacked quartet parts, got {part_count}"
    );
}

#[test]
fn rw23_to_mscx_emits_expressive_text_acciaccatura_multiverse_layoutbreak_and_arts() {
    let bekern = "\
        <schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
        <tempo> Allegro </text_span> <reh> A </text_span> <dir> espressivo </text_span> \
        dyn-mf grace-slash eighth B 4 quarter C 5 accent art-staccatissimo art-trill art-mordent art-turn art-tremolo art-arpeggiate \
        <sys_lyr> @0 la </text_span> <sys_lyr:2> @0 do </text_span> \
        quarter D 5 half E 5 bar \
        <sys> whole F 5 bar-light-heavy";
    let (input, _w) = decode_bekern_unmerged_lenient(bekern).expect("decode should succeed");
    let (score, mut losses) = parse_score(&input).expect("parse_score should succeed");
    let mscx = to_mscx(&score, &mut losses);

    assert!(mscx.contains("<Tempo>"), "missing <Tempo> in mscx");
    assert!(mscx.contains("Allegro"), "missing tempo text in mscx");
    assert!(
        mscx.contains("<RehearsalMark>"),
        "missing <RehearsalMark> in mscx"
    );
    assert!(
        mscx.contains("<StaffText>"),
        "missing <StaffText> (<dir>) in mscx"
    );
    assert!(mscx.contains("espressivo"), "missing dir text in mscx");
    assert!(mscx.contains("<Dynamic>"), "missing <Dynamic> in mscx");
    assert!(
        mscx.contains("<acciaccatura/>"),
        "expected <acciaccatura/> for grace-slash"
    );
    assert!(mscx.contains("<Lyrics>"), "missing <Lyrics> in mscx");
    assert!(
        mscx.contains("<LayoutBreak>"),
        "missing <LayoutBreak> on new_system"
    );
    assert!(mscx.contains("articAccentAbove"), "missing accent");
    assert!(
        mscx.contains("articStaccatissimoAbove"),
        "missing staccatissimo"
    );
    assert!(mscx.contains("ornamentTrill"), "missing trill");
    assert!(mscx.contains("ornamentMordent"), "missing mordent");
    assert!(mscx.contains("ornamentTurn"), "missing turn");
    assert!(mscx.contains("<Tremolo>"), "missing <Tremolo>");
    assert!(mscx.contains("<Arpeggio>"), "missing <Arpeggio>");
}

#[test]
fn rw07_two_piano_4staff_and_organ_3staff_grouping() {
    // 1. Two-Piano 4-staff: two `<part>`s, each with 2 `<staff-def>`s -> TWO `<staves>2</staves>` parts!
    let two_piano = "\
        <schema:full> \
        <part> <part_name> Piano 1 </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
        <part> <part_name> Piano 2 </text_span> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4 \
        whole C 5 <staff> whole C 3 <staff> whole E 5 <staff> whole E 3 bar-light-heavy";
    let (inp_2p, _) = decode_bekern_unmerged_lenient(two_piano).expect("decode 2-piano");
    let (sc_2p, mut l_2p) = parse_score(&inp_2p).expect("parse 2-piano");
    let xml_2p = to_musicxml(&sc_2p, &mut l_2p);
    assert_eq!(
        xml_2p.matches("<part id=").count(),
        2,
        "2-piano must emit 2 <part>s"
    );
    assert_eq!(
        xml_2p.matches("<staves>2</staves>").count(),
        2,
        "both pianos must have <staves>2</staves>"
    );

    // 2. 3-Staff Organ: one `<part>` with 3 `<staff-def>`s -> ONE `<staves>3</staves>` part + xstaff-3 preserved!
    let organ3 = "\
        <schema:full> \
        <part> <part_name> Organ </text_span> \
        <staff-def> clef-G-2 key+0 time-4-4 \
        <staff-def> clef-F-4 key+0 time-4-4 \
        <staff-def> clef-F-4 key+0 time-4-4 \
        whole C 5 <staff> whole G 3 xstaff-down <staff> whole C 2 bar-light-heavy";
    let (inp_org, _) = decode_bekern_unmerged_lenient(organ3).expect("decode 3-staff organ");
    let (sc_org, mut l_org) = parse_score(&inp_org).expect("parse 3-staff organ");
    let xml_org = to_musicxml(&sc_org, &mut l_org);
    assert_eq!(
        xml_org.matches("<part id=").count(),
        1,
        "3-staff organ must emit 1 <part>"
    );
    assert!(
        xml_org.contains("<staves>3</staves>"),
        "3-staff organ must emit <staves>3</staves>"
    );
    assert!(
        xml_org.contains("<staff>3</staff>"),
        "xstaff-down from staff 2 must reach staff 3 (not clamped to 2)"
    );
}

#[test]
fn rw11_rw19_mid_piece_split_repeat_implicit_pickup() {
    // 4/4 bar 1 = 4 beats, bar 2 = 3 beats ending on bar-repeat-right, bar 3 = 1 beat complementary anacrusis, bar 4 = 4 beats
    let bekern = "\
        clef-G-2 key+0 time-4-4 \
        whole C 4 bar \
        half D 4 quarter E 4 bar-repeat-right \
        quarter F 4 bar \
        whole G 4 bar-light-heavy";
    let (inp, _) = decode_bekern_unmerged_lenient(bekern).expect("decode split repeat");
    let m2_pk = inp
        .measure_attrs
        .iter()
        .find(|a| a.measure == 2)
        .and_then(|a| a.full.as_deref())
        .is_some_and(|f| f.pickup);
    let m3_pk = inp
        .measure_attrs
        .iter()
        .find(|a| a.measure == 3)
        .and_then(|a| a.full.as_deref())
        .is_some_and(|f| f.pickup);
    assert!(
        m2_pk,
        "measure 2 (3-beat pre-repeat half-bar) must be marked pickup=true"
    );
    assert!(
        m3_pk,
        "measure 3 (1-beat post-repeat complementary anacrusis) must be marked pickup=true"
    );
}

#[test]
fn rw15_rw20_nh_slash_canonical_and_volta3_normalized() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <barline location="left"><ending number="3" type="start"/></barline>
      <note>
        <pitch><step>F</step><alter>1</alter><octave>4</octave></pitch>
        <duration>16</duration>
        <type>whole</type>
        <notehead>slash</notehead>
      </note>
      <barline location="right"><ending number="3" type="stop"/></barline>
    </measure>
  </part>
</score-partwise>"#;
    let evs = bekern_events(xml).expect("bekern_events should succeed");
    assert_eq!(evs.len(), 1);
    let ev = &evs[0];
    // nh-slash must be canonical unpitched ('B', 4, 0) with zero pitched accidental leak!
    assert_eq!(
        ev.pitch,
        Some(('B', 4, 0)),
        "nh-slash must canonicalize to ('B', 4, 0)"
    );
    assert!(ev
        .full
        .as_deref()
        .is_some_and(|f| f.unpitched && f.notehead.as_deref() == Some("nh-slash")));
    // encode_full / to_bekern_full must normalize volta-3 to in-vocab volta-2 (never OOV volta-3!)
    let headers = mscz::musicxml_import::staff_headers(xml).expect("staff_headers");
    let (toks, _) = mscz::bekern::to_bekern_full(&evs, &headers).expect("to_bekern_full");
    assert!(
        toks.iter().any(|t| t == "volta-2"),
        "volta-3 must normalize to volta-2 in bekern output: {toks:?}"
    );
    assert!(
        !toks.iter().any(|t| t == "volta-3"),
        "OOV volta-3 must never be emitted: {toks:?}"
    );
    let _ = LossTable::default();
}

#[test]
fn rw23_unstack_system0_double_and_triple_merged_systems_zero_false_positives() {
    use mscz::decode::{decode_bekern, decode_bekern_lenient};

    let q_hdr = "<schema:full> \
        <part> <staff-def> clef-G-2 key+0 time-4-4 \
        <part> <staff-def> clef-G-2 key+0 time-4-4 \
        <part> <staff-def> clef-C-3 key+0 time-4-4 \
        <part> <staff-def> clef-F-4 key+0 time-4-4";
    let bar4 = "whole C 5 <staff> whole G 4 <staff> whole E 4 <staff> whole C 3 bar";
    let bar8 = "whole C 5 <staff> whole G 4 <staff> whole E 4 <staff> whole C 3 \
                <staff> whole D 5 <staff> whole A 4 <staff> whole F 4 <staff> whole D 3 bar";
    let bar12 = "whole C 5 <staff> whole G 4 <staff> whole E 4 <staff> whole C 3 \
                 <staff> whole D 5 <staff> whole A 4 <staff> whole F 4 <staff> whole D 3 \
                 <staff> whole E 5 <staff> whole B 4 <staff> whole G 4 <staff> whole E 3 bar";

    // 1. System 0 double-merged (2*K = 8 staves, NO <sys> at all) -> unstacks to 4 parts x 4 measures.
    let sys0_2k = format!("{q_hdr} {bar8} {bar8}");
    let (inp, _) = decode_bekern_lenient(&sys0_2k).expect("sys0 2*K lenient");
    let (sc, _) = parse_score(&inp).expect("parse sys0 2*K");
    let xml = to_musicxml(&sc, &mut LossTable::default());
    assert_eq!(sc.parts.len(), 4, "sys0 2*K must unstack to 4 parts");
    assert_eq!(
        xml.matches("<measure ").count(),
        16,
        "sys0 2*K must yield 4x4=16 measures"
    );
    // Strict mode must not alter.
    let (strict_sc, _) =
        parse_score(&decode_bekern(&sys0_2k).expect("strict")).expect("parse strict");
    assert_eq!(strict_sc.parts.len(), 8);

    // 2. System 0 triple-merged (3*K = 6 staves for 2-staff piano, NO <sys>) -> 1 grand-staff part x 6 measures.
    let p_hdr = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 <staff-def> clef-F-4 key+0 time-4-4";
    let bar6 = "whole C 5 <staff> whole C 3 \
                <staff> whole D 5 <staff> whole D 3 \
                <staff> whole E 5 <staff> whole E 3 bar";
    let sys0_3k = format!("{p_hdr} {bar6} {bar6}");
    let (inp_p, _) = decode_bekern_lenient(&sys0_3k).expect("sys0 3*K lenient");
    let (sc_p, _) = parse_score(&inp_p).expect("parse sys0 3*K");
    let xml_p = to_musicxml(&sc_p, &mut LossTable::default());
    assert_eq!(
        sc_p.parts.len(),
        2,
        "piano sys0 3*K must unstack to 2 staves"
    );
    assert_eq!(
        xml_p.matches("<part id=").count(),
        1,
        "grand-staff piano must emit 1 <part>"
    );
    assert_eq!(
        xml_p.matches("<measure ").count(),
        6,
        "piano sys0 3*K must yield 6 measures"
    );

    // 3. Later system triple-merged (3*K = 12 staves) -> 4 parts x (2 + 6) = 32 measures.
    let later_3k = format!("{q_hdr} {bar4} {bar4} <sys> {bar12} {bar12}");
    let (inp_l3, _) = decode_bekern_lenient(&later_3k).expect("later 3*K lenient");
    let (sc_l3, _) = parse_score(&inp_l3).expect("parse later 3*K");
    let xml_l3 = to_musicxml(&sc_l3, &mut LossTable::default());
    assert_eq!(sc_l3.parts.len(), 4, "later 3*K must unstack to 4 parts");
    assert_eq!(
        xml_l3.matches("<measure ").count(),
        32,
        "later 3*K must yield 4x8=32 measures"
    );

    // 4. Zero false positives: omitted-header non-multiple (2 header clefs, 3 staves/bar) stays 3 staves.
    let non_mult = "clef-G-2 clef-F-4 key+0 time-4-4 \
        whole C 5 <staff> whole G 4 <staff> whole C 3 bar \
        whole D 5 <staff> whole A 4 <staff> whole D 3 bar";
    let (inp_nm, _) = decode_bekern_lenient(non_mult).expect("non-multiple lenient");
    let (sc_nm, _) = parse_score(&inp_nm).expect("parse non-multiple");
    assert_eq!(
        sc_nm.parts.len(),
        3,
        "non-multiple 3 staves with 2 header clefs must remain untouched"
    );

    // 5. Zero false positives: valid 4-part score stays 4 parts x 4 measures = 16.
    let valid_4 = format!("{q_hdr} {bar4} {bar4} <sys> {bar4} {bar4}");
    let (inp_v4, _) = decode_bekern_lenient(&valid_4).expect("valid 4-part");
    let (sc_v4, _) = parse_score(&inp_v4).expect("parse valid 4-part");
    let xml_v4 = to_musicxml(&sc_v4, &mut LossTable::default());
    assert_eq!(sc_v4.parts.len(), 4);
    assert_eq!(xml_v4.matches("<measure ").count(), 16);
}

#[test]
fn rw23_parse_score_auto_voice_split_preserves_overlapping_notes() {
    #![cfg(feature = "bekern")]

    use mscz::{has_errors, validate_musicxml, NoteInput, ScoreInput};

    // 1. Held whole note + 4 quarter notes in same voice 1 -> auto-split to voice 2, 0 dropped notes!
    let input = ScoreInput {
        notes: vec![
            NoteInput::note("C4", 0.0, 4.0),
            NoteInput::note("E4", 0.0, 1.0),
            NoteInput::note("F4", 1.0, 1.0),
            NoteInput::note("G4", 2.0, 1.0),
            NoteInput::note("A4", 3.0, 1.0),
        ],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).expect("parse_score");
    assert!(
        !losses
            .entries
            .iter()
            .any(|e| e.kind == "note-dropped-overlap"),
        "pitched overlapping notes must not be dropped: {:?}",
        losses.entries
    );
    assert_eq!(
        losses
            .entries
            .iter()
            .filter(|e| e.kind == "voice-auto-split")
            .count(),
        4,
        "all 4 overlapping quarter notes should record voice-auto-split info"
    );
    assert_eq!(
        score.parts[0].voices,
        vec![1, 2],
        "sequential quarter notes should reuse one split voice"
    );
    let total_notes: usize = score.parts[0].groups.iter().map(|g| g.members.len()).sum();
    assert_eq!(total_notes, 5, "all 5 notes must be preserved");
    let xml = to_musicxml(&score, &mut losses);
    let issues = validate_musicxml(&xml);
    assert!(
        !has_errors(&issues),
        "MusicXML validation failed: {issues:?}"
    );

    // 2. Overlapping chord (E4+G4) interleaved between whole-note chord (C4+C5), with existing voice 2 (A3).
    //    E4+G4 must land together as a chord in voice 3 (never colliding with declared voice 2),
    //    and C4+C5 must remain a single whole-note chord in voice 1!
    let mut n_v2 = NoteInput::note("A3", 0.0, 4.0);
    n_v2.voice = 2;
    let input2 = ScoreInput {
        notes: vec![
            NoteInput::note("C4", 0.0, 4.0),
            NoteInput::note("E4", 0.0, 1.0),
            NoteInput::note("G4", 0.0, 1.0),
            NoteInput::note("C5", 0.0, 4.0),
            n_v2,
        ],
        ..Default::default()
    };
    let (sc2, l2) = parse_score(&input2).expect("parse_score chord+v2");
    assert!(!l2.entries.iter().any(|e| e.kind == "note-dropped-overlap"));
    assert_eq!(sc2.parts[0].voices, vec![1, 2, 3]);
    let v1_groups: Vec<_> = sc2.parts[0]
        .groups
        .iter()
        .filter(|g| g.voice == 1)
        .collect();
    let v2_groups: Vec<_> = sc2.parts[0]
        .groups
        .iter()
        .filter(|g| g.voice == 2)
        .collect();
    let v3_groups: Vec<_> = sc2.parts[0]
        .groups
        .iter()
        .filter(|g| g.voice == 3)
        .collect();
    assert_eq!(v1_groups.len(), 1);
    assert_eq!(
        v1_groups[0].members.len(),
        2,
        "C4+C5 must merge into voice-1 chord"
    );
    assert_eq!(v2_groups.len(), 1);
    assert_eq!(
        v2_groups[0].members.len(),
        1,
        "declared voice-2 A3 must remain isolated"
    );
    assert_eq!(v3_groups.len(), 1);
    assert_eq!(
        v3_groups[0].members.len(),
        2,
        "E4+G4 must merge into voice-3 chord"
    );

    // 3. Fully covered redundant rest still drops with note-dropped-overlap (no phantom rest voice).
    let input3 = ScoreInput {
        notes: vec![NoteInput::note("C4", 0.0, 4.0), NoteInput::rest(0.0, 1.0)],
        ..Default::default()
    };
    let (sc3, l3) = parse_score(&input3).expect("parse_score covered rest");
    assert_eq!(sc3.parts[0].voices, vec![1]);
    assert!(l3.entries.iter().any(|e| e.kind == "note-dropped-overlap"));
}

#[test]
fn mscx_sanitizes_incomplete_tuplets_and_enforces_exact_measure_capacity() {
    #![cfg(feature = "bekern")]

    use mscz::{parse_score, to_mscx, FullMeasureExt, MeasureAttr, NoteInput, ScoreInput, TimeSig};

    // 1. Lone degenerate 16th-triplet (like Soolo_Trumpet m43) + valid 3:2 eighth-triplet
    //    in the next measure: the lone incomplete tuplet must NOT emit `<Tuplet>` (which
    //    causes MuseScore 4 `[2009] Incomplete measure`), while the complete 3:2 eighth
    //    triplet in measure 2 MUST still emit `<Tuplet>...</Tuplet>...<endTuplet/>`.
    let mut lone_tup = NoteInput::note("C5", 0.0, 1.0 / 6.0);
    lone_tup.tuplet = Some((3, 2));
    let mut t1 = NoteInput::note("D5", 4.0, 1.0 / 3.0);
    t1.tuplet = Some((3, 2));
    let mut t2 = NoteInput::note("E5", 4.0 + 1.0 / 3.0, 1.0 / 3.0);
    t2.tuplet = Some((3, 2));
    let mut t3 = NoteInput::note("F5", 4.0 + 2.0 / 3.0, 1.0 / 3.0);
    t3.tuplet = Some((3, 2));

    let input = ScoreInput {
        divisions: 48,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        notes: vec![
            lone_tup,
            NoteInput::note("G4", 1.0 / 6.0, 3.0),
            NoteInput::note("A4", 3.0 + 1.0 / 6.0, 0.5),
            NoteInput::note("B4", 3.5 + 1.0 / 6.0, 1.0 / 3.0),
            t1,
            t2,
            t3,
            NoteInput::note("G5", 5.0, 3.0),
        ],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).expect("parse_score tuplets");
    let mscx = to_mscx(&score, &mut losses);

    let measures: Vec<&str> = mscx.split("<Measure").skip(1).collect();
    assert_eq!(measures.len(), 2, "expected 2 measures, got:\n{mscx}");
    assert!(
        !measures[0].contains("<Tuplet>"),
        "incomplete lone 16th-triplet must be unwrapped without <Tuplet>:\n{}",
        measures[0]
    );
    assert_eq!(
        measures[1].matches("<Tuplet>").count(),
        1,
        "complete 3:2 eighth-triplet in measure 2 must still emit <Tuplet>:\n{}",
        measures[1]
    );
    assert_eq!(
        measures[1].matches("<endTuplet/>").count(),
        1,
        "complete <Tuplet> must close with <endTuplet/>:\n{}",
        measures[1]
    );

    // 2. Short voice 0 (only 2 beats in a 4/4 measure) must be padded to exact 4/4,
    //    and overflowing notes in voice 2 must never exceed the 4/4 measure capacity.
    let mut v2_a = NoteInput::note("C3", 0.0, 3.0);
    v2_a.voice = 2;
    let mut v2_b = NoteInput::note("D3", 3.0, 2.0); // overflows m1 into m2 if unsplit, or tests exact 4/4
    v2_b.voice = 2;
    let input_pad = ScoreInput {
        divisions: 48,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        notes: vec![NoteInput::note("E4", 0.0, 2.0), v2_a, v2_b],
        ..Default::default()
    };
    let (score_pad, mut losses_pad) = parse_score(&input_pad).expect("parse_score pad");
    let mscx_pad = to_mscx(&score_pad, &mut losses_pad);
    let m_pad: Vec<&str> = mscx_pad.split("<Measure").skip(1).collect();
    assert!(!m_pad.is_empty());
    // Voice 0 of measure 1 has a half note + padded half rest = exact 4/4.
    let v0_m1 = m_pad[0].split("<voice>").nth(1).expect("voice 0 in m1");
    assert!(
        v0_m1.contains("<Rest>") && v0_m1.contains("<durationType>half</durationType>"),
        "short voice 0 must be padded with exact half rest:\n{v0_m1}"
    );
    assert_eq!(
        mscx_pad.matches("<Tuplet>").count(),
        mscx_pad.matches("<endTuplet/>").count(),
        "every <Tuplet> must match an <endTuplet/>"
    );

    // 3. Irregular pickup measure (`1/4` before a `4/4` bar) emits `<Measure len="1/4">`
    //    with `<irregular>1</irregular>` and exact `1/4` voice duration.
    let mut pickup_score = ScoreInput {
        divisions: 48,
        time: Some(TimeSig {
            beats: 4,
            beat_type: 4,
        }),
        notes: vec![
            NoteInput::note("C5", 0.0, 1.0),
            NoteInput::note("D5", 1.0, 4.0),
        ],
        ..Default::default()
    };
    pickup_score.measure_attrs.push(MeasureAttr {
        measure: 1,
        full: Some(Box::new(FullMeasureExt {
            pickup: true,
            pickup_beats: Some(1.0),
            ..Default::default()
        })),
        ..Default::default()
    });
    let (sc_pick, mut l_pick) = parse_score(&pickup_score).expect("parse_score pickup");
    let mscx_pick = to_mscx(&sc_pick, &mut l_pick);
    assert!(
        mscx_pick.contains("<Measure len=\"1/4\">")
            && mscx_pick.contains("<irregular>1</irregular>"),
        "pickup measure must emit <Measure len=\"1/4\"> + <irregular>1</irregular>:\n{mscx_pick}"
    );
}
