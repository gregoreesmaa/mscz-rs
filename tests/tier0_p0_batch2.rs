use mscz::{
    decode::{decode_bekern_unmerged_lenient},
    musicxml_import::bekern_events,
    parse_score, to_mscx, to_musicxml, LossTable,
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
    let (mscz, xml) = mscz::wasm::compile_bekern_to_mscz_and_musicxml_lenient(&full, Some("Quartet"))
        .expect("wasm lenient compile should succeed");
    assert!(mscz.len() > 100 && &mscz[0..2] == b"PK");
    let part_count = xml.matches("<part id=").count();
    assert_eq!(part_count, 4, "expected 4 unstacked quartet parts, got {part_count}");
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
    assert!(mscx.contains("<RehearsalMark>"), "missing <RehearsalMark> in mscx");
    assert!(mscx.contains("<StaffText>"), "missing <StaffText> (<dir>) in mscx");
    assert!(mscx.contains("espressivo"), "missing dir text in mscx");
    assert!(mscx.contains("<Dynamic>"), "missing <Dynamic> in mscx");
    assert!(mscx.contains("<acciaccatura/>"), "expected <acciaccatura/> for grace-slash");
    assert!(mscx.contains("<Lyrics>"), "missing <Lyrics> in mscx");
    assert!(mscx.contains("<LayoutBreak>"), "missing <LayoutBreak> on new_system");
    assert!(mscx.contains("articAccentAbove"), "missing accent");
    assert!(mscx.contains("articStaccatissimoAbove"), "missing staccatissimo");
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
    assert_eq!(xml_2p.matches("<part id=").count(), 2, "2-piano must emit 2 <part>s");
    assert_eq!(xml_2p.matches("<staves>2</staves>").count(), 2, "both pianos must have <staves>2</staves>");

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
    assert_eq!(xml_org.matches("<part id=").count(), 1, "3-staff organ must emit 1 <part>");
    assert!(xml_org.contains("<staves>3</staves>"), "3-staff organ must emit <staves>3</staves>");
    assert!(xml_org.contains("<staff>3</staff>"), "xstaff-down from staff 2 must reach staff 3 (not clamped to 2)");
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
    let m2_pk = inp.measure_attrs.iter().find(|a| a.measure == 2).and_then(|a| a.full.as_deref()).is_some_and(|f| f.pickup);
    let m3_pk = inp.measure_attrs.iter().find(|a| a.measure == 3).and_then(|a| a.full.as_deref()).is_some_and(|f| f.pickup);
    assert!(m2_pk, "measure 2 (3-beat pre-repeat half-bar) must be marked pickup=true");
    assert!(m3_pk, "measure 3 (1-beat post-repeat complementary anacrusis) must be marked pickup=true");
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
    assert_eq!(ev.pitch, Some(('B', 4, 0)), "nh-slash must canonicalize to ('B', 4, 0)");
    assert!(ev.full.as_deref().is_some_and(|f| f.unpitched && f.notehead.as_deref() == Some("nh-slash")));
    // encode_full / to_bekern_full must normalize volta-3 to in-vocab volta-2 (never OOV volta-3!)
    let headers = mscz::musicxml_import::staff_headers(xml).expect("staff_headers");
    let (toks, _) = mscz::bekern::to_bekern_full(&evs, &headers).expect("to_bekern_full");
    assert!(toks.iter().any(|t| t == "volta-2"), "volta-3 must normalize to volta-2 in bekern output: {toks:?}");
    assert!(!toks.iter().any(|t| t == "volta-3"), "OOV volta-3 must never be emitted: {toks:?}");
    let _ = LossTable::default();
}
