//! Focused regression tests for R2 P0/P1 root-cause fixes across `decode`,
//! `bekern`, `wasm`, `musicxml_import`, and `mscx_import`.

#[cfg(feature = "bekern")]
use mscz::{
    bekern::{stitch_pages_bekern, to_bekern_v4},
    decode::{
        decode_bekern, decode_bekern_lenient, decode_bekern_unmerged,
        decode_bekern_unmerged_lenient,
    },
    has_errors,
    mscx_import::import_mscx,
    musicxml_import::{bekern_events, score_input_from_musicxml, staff_headers},
    parse_score, read_mscz, to_mscx, to_musicxml, validate_mscz, validate_musicxml,
};

#[cfg(feature = "bekern")]
#[test]
fn lenient_overfill_isolates_to_wrapped_voice_without_sibling_rest_poisoning() {
    // 15-staff orchestral score in 4/4 where staff 0 overfills bar 1 by 0.5 beats
    // (quarter+quarter+eighth+half = 4.5 beats). In lenient (`preserve_errata = false`)
    // mode, bar 1 must remain 4.0 beats (no <Measure len="9/8">, no <forward> or
    // printed_meter_mismatch poisoning any of the 14 sibling staves).
    let hdr = "clef-G-2 key+0 time-4-4 ".repeat(15);
    let over_s0 = "voice-1 quarter C 5 quarter D 5 eighth E 5 half A 5 ";
    let sibling_bar = "<staff> voice-1 whole G 4 ".repeat(14);
    let bar1 = format!("{over_s0}{sibling_bar}bar ");
    let bar2 = format!(
        "voice-1 whole C 5 {}bar-light-heavy",
        "<staff> voice-1 whole G 4 ".repeat(14)
    );
    let stream = format!("<schema:full> {hdr}{bar1}{bar2}");

    let (dec, _) = decode_bekern_unmerged_lenient(&stream).expect("decode 15-staff overfill");
    assert_eq!(dec.parts.len(), 15);
    assert!(
        dec.measure_attrs
            .iter()
            .all(|a| a.full.as_deref().and_then(|f| f.actual_beats).is_none()),
        "lenient mode must never promote ordinary overfills to actual_beats: {:?}",
        dec.measure_attrs
    );

    let (score, mut losses) = parse_score(&dec).expect("parse score");
    let wins = score.measure_windows();
    assert_eq!(wins.len(), 2);
    assert_eq!(
        wins[0].1 - wins[0].0,
        1920,
        "bar 1 must stay 4/4 (1920 ticks)"
    );
    assert_eq!(
        wins[1].1 - wins[1].0,
        1920,
        "bar 2 must stay 4/4 (1920 ticks)"
    );

    let xml = to_musicxml(&score, &mut losses);
    assert!(!xml.contains("printed_meter_mismatch"));
    for (idx, part_xml) in xml.split("<part ").skip(2).enumerate() {
        assert!(
            !part_xml.contains("<forward>") && !part_xml.contains("<rest"),
            "sibling part P{} must not get <forward> or rest padding:\n{part_xml}",
            idx + 2
        );
    }
    assert!(!has_errors(&validate_musicxml(&xml)));

    let mscx = to_mscx(&score, &mut losses);
    assert!(
        !mscx.contains("<Measure len="),
        "must not emit <Measure len=\"9/8\"> in lenient mode:\n{mscx}"
    );
}

#[cfg(feature = "bekern")]
#[test]
fn phantom_zero_note_staves_strip_66_to_15_and_multipage_16_to_15_preserving_cutaway() {
    let hdr15 = (0..15)
        .map(|i| {
            format!("<part> <part_name> Inst{i} </text_span> <staff-def> clef-G-2 key+0 time-4-4")
        })
        .collect::<Vec<_>>()
        .join(" ");

    // 1. 1-bar runaway `<staff> bar-rest` loop (15 real + 51 phantom = 66 slots -> 15 parts).
    let real_15 = (0..15)
        .map(|i| {
            if i == 0 {
                "voice-1 whole C 5".to_string()
            } else {
                "<staff> voice-1 whole G 4".to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    let phantom_51 = " <staff> bar-rest".repeat(51);
    let stream_66 = format!("<schema:full> {hdr15} {real_15}{phantom_51} bar-light-heavy");
    let (dec_66, _) = decode_bekern_unmerged_lenient(&stream_66).expect("decode 66-staff runaway");
    assert_eq!(
        dec_66.parts.len(),
        15,
        "66 phantom staves must strip cleanly back to 15"
    );

    // 2. Multi-page 16-staff runaway bars above a 15-staff header (Page 1 has 15 staves,
    //    Page 2+3 have 16-staff bars with bar-rest on staff 15 -> folds to 15 parts).
    let bar_15 = format!("{real_15} bar ");
    let bar_16_phantom = format!("{real_15} <staff> bar-rest bar ");
    let stream_mp = format!(
        "<schema:full> {hdr15} {}<page> {}<page> {}",
        bar_15.repeat(2),
        bar_16_phantom.repeat(3),
        bar_16_phantom.repeat(3)
    );
    let (dec_mp, _) =
        decode_bekern_unmerged_lenient(&stream_mp).expect("decode multi-page 16-staff runaway");
    assert_eq!(
        dec_mp.parts.len(),
        15,
        "multi-page 16-staff phantom bars must fold to 15"
    );

    // 3. Genuine cutaway orchestral expansion (System 2 header explicitly declares 16 staves)
    //    must preserve all 16 parts.
    let hdr16 = (0..16)
        .map(|i| {
            format!("<part> <part_name> Inst{i} </text_span> <staff-def> clef-G-2 key+0 time-4-4")
        })
        .collect::<Vec<_>>()
        .join(" ");
    let real_16 = (0..16)
        .map(|i| {
            if i == 0 {
                "voice-1 whole C 5".to_string()
            } else {
                "<staff> voice-1 whole G 4".to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    let cutaway_16 =
        format!("<schema:full> {hdr15} {bar_15}<sys> {hdr16} {real_16} bar-light-heavy");
    let (dec_cut, _) = decode_bekern_unmerged_lenient(&cutaway_16).expect("decode 15->16 cutaway");
    assert_eq!(
        dec_cut.parts.len(),
        16,
        "genuine 15->16 cutaway expansion must keep 16 parts"
    );
}

#[cfg(feature = "wasm")]
#[test]
fn compile_musicxml_to_mscz_preserves_harmony_dynamics_repeats_voltas_tuplets_slurs_grace_lyrics() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <work><work-title>Koondpartituur</work-title></work>
  <part-list>
    <score-part id="P1"><part-name>Vocal</part-name></score-part>
    <score-part id="P2"><part-name>Bass</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>480</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <barline location="left"><bar-style>heavy-light</bar-style><ending number="1" type="start"/><repeat direction="forward"/></barline>
      <harmony><root><root-step>C</root-step></root><kind text="maj7">major-seventh</kind></harmony>
      <direction><direction-type><dynamics><mf/></dynamics></direction-type></direction>
      <note><grace slash="yes"/><pitch><step>B</step><octave>4</octave></pitch><voice>1</voice><type>eighth</type></note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch><duration>480</duration><voice>1</voice><type>quarter</type>
        <notations><slur type="start" number="1"/></notations>
        <lyric number="1"><syllabic>single</syllabic><text>La</text></lyric>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch><duration>320</duration><voice>1</voice><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><tuplet type="start"/></notations>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch><duration>320</duration><voice>1</voice><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
      </note>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch><duration>320</duration><voice>1</voice><type>quarter</type>
        <time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>
        <notations><tuplet type="stop"/><slur type="stop" number="1"/></notations>
      </note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>480</duration><voice>1</voice><type>quarter</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>480</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <barline location="left"><bar-style>heavy-light</bar-style><ending number="1" type="start"/><repeat direction="forward"/></barline>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1920</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><ending number="1" type="stop"/><repeat direction="backward"/></barline>
    </measure>
  </part>
</score-partwise>"#;

    let mscz_bytes =
        mscz::wasm::compile_musicxml_to_mscz(xml, None).expect("compile_musicxml_to_mscz succeeds");
    assert!(validate_mscz(&mscz_bytes).is_empty());
    let contents = read_mscz(&mscz_bytes).expect("read_mscz");
    assert!(
        contents.mscx.contains("<Harmony>"),
        "missing <Harmony>:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<Dynamic>"),
        "missing <Dynamic>:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<startRepeat/>"),
        "missing <startRepeat/>:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<endRepeat>"),
        "missing <endRepeat>:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<Spanner type=\"Volta\">"),
        "missing Volta:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<Tuplet>"),
        "missing <Tuplet>:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<Spanner type=\"Slur\">"),
        "missing Slur:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<acciaccatura/>"),
        "missing grace note:\n{}",
        contents.mscx
    );
    assert!(
        contents.mscx.contains("<Lyrics>"),
        "missing <Lyrics>:\n{}",
        contents.mscx
    );
    assert!(
        contents
            .mscx
            .contains("<concertClefType>F</concertClefType>"),
        "missing bass clef:\n{}",
        contents.mscx
    );
}

#[cfg(feature = "bekern")]
#[test]
fn ontology_bar_rest_hidden_volta_dash_repeat_both_prev_state_banjo5_grace_slash_slur6_and_carried_time(
) {
    // 1. bar-rest-hidden is not a barline and sets measure_rest=true & hidden_rest=true.
    let brh = "<schema:full> <prev_state> clef-F-4 key-3 </prev_state> \
        clef-G-2 key+0 time-4-4 voice-1 bar-rest-hidden bar voice-1 whole C 4 bar-light-heavy";
    let dec_brh = decode_bekern_unmerged(brh).expect("decode bar-rest-hidden + prev_state");
    assert_eq!(
        dec_brh.parts[0].clef_sign,
        Some('G'),
        "<prev_state> must be skipped cleanly"
    );
    assert_eq!(
        dec_brh.parts[0].notes.len(),
        2,
        "bar-rest-hidden must not terminate bar early"
    );
    let brh_full = dec_brh.parts[0].notes[0]
        .full
        .as_deref()
        .expect("full ext on bar-rest-hidden");
    assert!(brh_full.measure_rest && brh_full.hidden_rest);

    // 2. volta-open 1 volta-dash 3 volta-close joins into "1-3"; bare volta-dash is excluded
    //    from bare `strip_prefix("volta-")` (errors in strict mode, skipped in lenient mode).
    let vd = "<schema:full> clef-G-2 key+0 time-4-4 \
        volta-open 1 volta-dash 3 volta-close voice-1 whole C 4 bar-repeat-both \
        voice-1 whole D 4 bar-repeat-both";
    let dec_vd = decode_bekern_unmerged(vd).expect("decode volta-dash + bar-repeat-both");
    assert_eq!(dec_vd.measure_attrs[0].volta.as_deref(), Some("1-3"));
    assert_eq!(
        dec_vd.measure_attrs[0].barline_right.as_deref(),
        Some("repeat-both")
    );
    assert_eq!(
        dec_vd.measure_attrs[1].barline_left.as_deref(),
        Some("repeat-left")
    );
    assert_eq!(
        dec_vd.measure_attrs[1].barline_right.as_deref(),
        Some("repeat-both")
    );
    assert!(
        !dec_vd.measure_attrs.iter().any(|a| a.measure == 3),
        "bar-repeat-both at EOF must not create out-of-bounds measure 3: {:?}",
        dec_vd.measure_attrs
    );
    let bare_vd = "<schema:full> clef-G-2 key+0 time-4-4 volta-dash voice-1 whole D 4 bar";
    assert!(
        decode_bekern_unmerged(bare_vd).is_err(),
        "bare volta-dash must not parse as volta=\"dash\""
    );
    let (dec_bare_vd, _) =
        decode_bekern_unmerged_lenient(bare_vd).expect("lenient skips bare volta-dash");
    assert!(
        dec_bare_vd.measure_attrs.iter().all(|a| a.volta.is_none()),
        "bare volta-dash must never set volta: {:?}",
        dec_bare_vd.measure_attrs
    );

    // 3. tuning-banjo-5, grace_slash propagation on chord, slur 5..=6, dyadic 256th divisions LCM,
    //    and 4/5-string bass TAB reconciliation.
    let tab_and_orn = "<schema:full> <part> <staff-def> lines-5 tuning-banjo-5 clef-T-5 key+0 time-4-4 \
        voice-1 grace-slash eighth C 4 <chord> eighth E 4 quarter G 4 slur-5-open quarter D 4 slur-6-open \
        quarter G 4 str-5 fret-0 slur-6-close slur-5-close 256th A 4 256th A 4 128th A 4 64th A 4 32nd A 4 16th A 4 eighth A 4 bar";
    let dec_t = decode_bekern_unmerged(tab_and_orn)
        .expect("decode banjo-5 + grace-slash chord + slur-6 + 256th");
    assert_eq!(
        dec_t.divisions % 64,
        0,
        "divisions {} must divide 64 for 256th notes",
        dec_t.divisions
    );
    assert!(dec_t.parts[0].notes[0]
        .full
        .as_deref()
        .is_some_and(|f| f.grace_slash));
    assert!(
        dec_t.parts[0].notes[1]
            .full
            .as_deref()
            .is_some_and(|f| f.grace_slash),
        "chord tone must inherit grace_slash"
    );
    assert_eq!(
        dec_t.parts[0].notes[4].pitch.as_deref(),
        Some("G4"),
        "banjo-5 str-5 fret-0 -> G4"
    );
    assert!(dec_t.parts[0].notes[2]
        .full
        .as_deref()
        .is_some_and(|f| f.slur_starts == vec![5]));
    assert!(dec_t.parts[0].notes[3]
        .full
        .as_deref()
        .is_some_and(|f| f.slur_starts == vec![6]));

    // 4. 4-string & 5-string untuned bass TAB pitch reconciliation when pitch wrong/missing.
    let bass4 = "<schema:full> <part> <staff-def> lines-4 clef-T-4 key+0 time-4-4 voice-1 quarter F 2 str-4 fret-0 bar";
    let dec_b4 = decode_bekern_unmerged(bass4).expect("decode 4-str bass");
    assert_eq!(dec_b4.parts[0].notes[0].pitch.as_deref(), Some("E1"));
    let bass5 = "<schema:full> <part> <staff-def> lines-5 clef-T-5 key+0 time-4-4 voice-1 quarter F 2 str-5 fret-0 bar";
    let dec_b5 = decode_bekern_unmerged(bass5).expect("decode 5-str bass");
    assert_eq!(dec_b5.parts[0].notes[0].pitch.as_deref(), Some("B0"));

    // 5. emit_carried_time must NOT swap `time-hidden time-4-4` across pages as alternating meter.
    let p1 = "<schema:full> clef-G-2 key+0 time-hidden time-4-4 whole C 4 bar";
    let p2 = "<schema:full> whole D 4 bar-light-heavy";
    let stitched = stitch_pages_bekern(&[p1, p2]);
    assert!(
        !stitched.contains("time-4-4 time-hidden"),
        "time-hidden time-4-4 must never be swapped across odd-bar page boundary: {stitched}"
    );
}

#[cfg(feature = "bekern")]
#[test]
fn musicxml_and_mscx_import_p0_fixes() {
    // 1. MusicXML import: per-measure divisions, cross-staff chord home_staff, <offset> on
    //    <harmony>/<direction>, kind="none" -> N.C., eff_pickup, and slur 1..=6.
    let mxml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
    </measure>
    <measure number="2">
      <attributes><divisions>480</divisions></attributes>
      <harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <harmony><kind>none</kind></harmony>
      <harmony><root><root-step>G</root-step></root><kind>dominant</kind><offset>960</offset></harmony>
      <direction><direction-type><words>poco</words></direction-type><offset>960</offset></direction>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch><duration>960</duration><voice>1</voice><type>half</type><staff>1</staff>
        <notations><slur type="start" number="6"/></notations>
      </note>
      <note>
        <chord/><pitch><step>G</step><octave>3</octave></pitch><duration>960</duration><voice>1</voice><type>half</type><staff>2</staff>
      </note>
      <note>
        <pitch><step>D</step><octave>4</octave></pitch><duration>960</duration><voice>1</voice><type>half</type><staff>1</staff>
        <notations><slur type="stop" number="6"/></notations>
      </note>
    </measure>
  </part>
</score-partwise>"#;

    let inp = score_input_from_musicxml(mxml).expect("score_input_from_musicxml");
    assert!(inp.measure_attrs[0]
        .full
        .as_deref()
        .is_some_and(|f| f.pickup));

    let evs = bekern_events(mxml).expect("bekern_events");
    let e4_spans = &evs[1].full.as_deref().expect("e4 full").text_spans;
    assert!(
        e4_spans.iter().any(|(k, v)| k == "<harm>" && v == "N.C."),
        "kind=none without root-step must parse as N.C.: {e4_spans:?}"
    );
    // Measure 1 note has duration 2 at divisions=2 -> 1.0 beat (not 2/480).
    assert!(
        (evs[0].dur_beats - 1.0).abs() < 1e-6,
        "m1 duration must use m1 divisions=2, got {}",
        evs[0].dur_beats
    );
    // Cross-staff chord tone keeps home_staff-1 (0) and carries xstaff=+1.
    let chord_ev = &evs[2];
    assert_eq!(
        chord_ev.staff, 0,
        "cross-staff chord must keep home_staff-1"
    );
    assert_eq!(chord_ev.xstaff, Some(1));
    // G7 and "poco" with <offset>960</offset> attach to beat 2.0 (evs[3], D4), not beat 0.0 (evs[1], E4).
    let d4_spans = &evs[3].full.as_deref().expect("d4 full").text_spans;
    assert!(
        d4_spans.iter().any(|(k, v)| k == "<harm>" && v == "G7"),
        "offset=960 harmony missing on beat 2: {d4_spans:?}"
    );
    assert!(
        d4_spans.iter().any(|(k, v)| k == "<dir>" && v == "poco"),
        "offset=960 dir missing on beat 2: {d4_spans:?}"
    );
    // Slur number 6 preserved without clamping to 4.
    assert!(evs[1]
        .full
        .as_deref()
        .is_some_and(|f| f.numbered_slurs.contains(&"slur-6-open".to_string())));

    let hds = staff_headers(mxml).expect("staff_headers");
    let (toks, _) = to_bekern_v4(&evs, &hds).expect("to_bekern_v4");
    let dec = decode_bekern(&toks.join(" ")).expect("decode_bekern roundtrip");
    assert_eq!(dec.parts.len(), 2);

    // 2. MSCX import: measure rest, 15ma->ottava-15, Measure len & irregular, RehearsalMark,
    //    Spanner Pedal, Tremolo, and MIDI program 0 -> 1.
    let mscx = r#"<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <Division>480</Division>
    <Part>
      <Staff id="1"/>
      <trackName>Piano</trackName>
      <Instrument>
        <Channel><program value="0"/></Channel>
      </Instrument>
    </Part>
    <Staff id="1">
      <Measure len="1/4">
        <irregular>1</irregular>
        <voice>
          <Clef><concertClefType>G</concertClefType></Clef>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <RehearsalMark><text>A</text></RehearsalMark>
          <Spanner type="Ottava"><Ottava><subtype>15ma</subtype></Ottava><next><location><measures>1</measures></location></next></Spanner>
          <Spanner type="Pedal"><Pedal/><next><location><measures>1</measures></location></next></Spanner>
          <Chord>
            <durationType>quarter</durationType>
            <Tremolo><subtype>r16</subtype></Tremolo>
            <Note><pitch>60</pitch><tpc>14</tpc></Note>
          </Chord>
        </voice>
      </Measure>
      <Measure>
        <voice>
          <Spanner type="Ottava"><prev><location><measures>-1</measures></location></prev></Spanner>
          <Spanner type="Pedal"><prev><location><measures>-1</measures></location></prev></Spanner>
          <Rest><durationType>measure</durationType><duration>4/4</duration></Rest>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>"#;

    let mscx_in = import_mscx(mscx).expect("import_mscx");
    let p0 = &mscx_in.parts[0];
    assert_eq!(
        p0.full.as_deref().and_then(|f| f.midi_program),
        Some(1),
        "MIDI program 0 must map to 1"
    );
    assert!(p0.notes[0].articulations.contains(&"tremolo-2".to_string()));
    assert!(p0.notes[1].full.as_deref().is_some_and(|f| f.measure_rest));
    let m1 = p0.measure_attrs.iter().find(|a| a.measure == 1).unwrap();
    assert!(m1
        .full
        .as_deref()
        .is_some_and(|f| f.pickup && (f.pickup_beats.unwrap_or(0.0) - 1.0).abs() < 1e-6));
    assert!(m1
        .timed_events
        .iter()
        .any(|te| te.kind == "reh" && te.value == "A"));
    assert!(m1
        .timed_events
        .iter()
        .any(|te| te.kind == "ottava-15" && te.value == "15ma"));
    assert!(m1
        .timed_events
        .iter()
        .any(|te| te.kind == "pedal" && te.value == "start"));
    let m2 = p0.measure_attrs.iter().find(|a| a.measure == 2).unwrap();
    assert!(m2
        .timed_events
        .iter()
        .any(|te| te.kind == "ottava-15" && te.value == "stop"));
    assert!(m2
        .timed_events
        .iter()
        .any(|te| te.kind == "pedal" && te.value == "stop"));
}

#[cfg(feature = "bekern")]
#[test]
fn pickup_with_tacet_bar_rest_staves_never_pads_trailing_rests() {
    // Repro: multi-staff 3/4 score with 1-beat <pickup> on melodic staves and
    // `bar-rest` on tacet percussion staves (e.g., National Anthem conductor score).
    // The tacet `bar-rest` must snap to the 1-beat pickup duration and NEVER inflate
    // measure 0 to 3/4 with synthetic trailing half rests.
    let stream = "\
<schema:full> \
<part> <part_name> Flute 1 </text_span> <staff-def> clef-G-2 key-2 time-3-4 \
<part> <part_name> Glockenspiel </text_span> <staff-def> clef-G-2 key+0 time-3-4 \
<pickup> voice-1 eighth F 5 dot beam-start stem-down 16th D 5 beam-end stem-down \
<pickup> <staff> voice-1 bar-rest \
bar \
voice-1 quarter B 4 a-1 stem-down quarter D 5 stem-down quarter F 5 stem-down \
<staff> voice-1 bar-rest \
bar";

    let (input, _w) = decode_bekern_lenient(stream).expect("decode pickup with bar-rest");
    let (score, mut losses) = parse_score(&input).expect("parse_score");
    let xml = to_musicxml(&score, &mut losses);
    let issues = validate_musicxml(&xml);
    assert!(
        !has_errors(&issues),
        "expected zero MusicXML validation errors, got {issues:?}\n{xml}"
    );
    assert!(
        xml.contains("<measure number=\"0\" implicit=\"yes\">"),
        "expected implicit pickup measure 0:\n{xml}"
    );
    // Extract part P1 measure 0 and verify NO synthetic trailing half rest (960 ticks).
    let p1_start = xml.find("<part id=\"P1\">").expect("P1");
    let p1_m0_start = xml[p1_start..]
        .find("<measure number=\"0\" implicit=\"yes\">")
        .expect("P1 m0")
        + p1_start;
    let p1_m0_end = xml[p1_m0_start..].find("</measure>").expect("P1 m0 end") + p1_m0_start;
    let p1_m0 = &xml[p1_m0_start..p1_m0_end];
    assert!(
        !p1_m0.contains("<rest"),
        "melodic pickup measure must NOT be padded with synthetic trailing <rest/>:\n{p1_m0}"
    );
    assert!(
        !p1_m0.contains("<duration>960</duration>"),
        "melodic pickup measure must NOT contain half-rest padding:\n{p1_m0}"
    );
    // Extract part P2 measure 0 and verify bar-rest snapped to 480 ticks (1 beat), not 1440 (3 beats).
    let p2_start = xml.find("<part id=\"P2\">").expect("P2");
    let p2_m0_start = xml[p2_start..]
        .find("<measure number=\"0\" implicit=\"yes\">")
        .expect("P2 m0")
        + p2_start;
    let p2_m0_end = xml[p2_m0_start..].find("</measure>").expect("P2 m0 end") + p2_m0_start;
    let p2_m0 = &xml[p2_m0_start..p2_m0_end];
    assert!(
        p2_m0.contains("<duration>480</duration>"),
        "tacet bar-rest in 1-beat pickup must snap to 480 ticks:\n{p2_m0}"
    );
    assert!(
        !p2_m0.contains("<duration>1440</duration>"),
        "tacet bar-rest in 1-beat pickup must NOT remain 1440 ticks:\n{p2_m0}"
    );

    // Also verify implicit bar-0 pickup (without explicit <pickup> token) with tacet bar-rest.
    let stream_implicit = stream.replace("<pickup> ", "");
    let (input2, _w2) = decode_bekern_lenient(&stream_implicit).expect("decode implicit pickup");
    let (score2, mut losses2) = parse_score(&input2).expect("parse_score implicit");
    let xml2 = to_musicxml(&score2, &mut losses2);
    assert!(!has_errors(&validate_musicxml(&xml2)));
    let p1_s2 = xml2.find("<part id=\"P1\">").expect("P1");
    let p1_m0_s2 = xml2[p1_s2..]
        .find("<measure number=\"0\" implicit=\"yes\">")
        .expect("P1 m0")
        + p1_s2;
    let p1_m0_e2 = xml2[p1_m0_s2..].find("</measure>").expect("P1 m0 end") + p1_m0_s2;
    assert!(
        !xml2[p1_m0_s2..p1_m0_e2].contains("<rest"),
        "implicit bar-0 pickup with tacet bar-rest must NOT pad melodic staff:\n{}",
        &xml2[p1_m0_s2..p1_m0_e2]
    );
}

#[cfg(feature = "bekern")]
#[test]
fn midpiece_split_bar_halves_receive_distinct_measure_numbers() {
    // Repro: mid-piece split bar (3/4 ending on bar-light-heavy + 1/4 pickup) after m=3
    // must NOT duplicate `number="3a"` on both halves; consecutive implicit halves must
    // receive distinct measure numbers (`3a`, `3b`) across single-staff and multi-staff parts.
    let stream = "\
<schema:full> \
<part> <part_name> Soprano </text_span> <staff-def> clef-G-2 key+1 time-4-4 \
<part> <part_name> Piano </text_span> <staff-def> clef-G-2 key+1 time-4-4 <staff-def> clef-F-4 key+1 time-4-4 \
<pickup> voice-1 rest quarter <pickup> <staff> voice-1 quarter D 4 <staff> voice-1 rest quarter bar \
voice-1 bar-rest <staff> voice-1 whole G 4 <staff> voice-1 whole G 3 bar \
voice-1 bar-rest <staff> voice-1 whole A 4 <staff> voice-1 whole A 3 bar \
voice-1 bar-rest <staff> voice-1 whole B 4 <staff> voice-1 whole B 3 bar \
voice-1 rest half dot <staff> voice-1 half G 4 dot <staff> voice-1 half G 3 dot bar-light-heavy \
voice-1 quarter D 4 <staff> voice-1 rest quarter <staff> voice-1 rest quarter bar \
voice-1 whole G 4 <staff> voice-1 whole G 4 <staff> voice-1 whole G 3 bar";

    let (input, _w) = decode_bekern_lenient(stream).expect("decode split bar");
    let (score, mut losses) = parse_score(&input).expect("parse_score");
    let xml = to_musicxml(&score, &mut losses);
    let issues = validate_musicxml(&xml);
    assert!(
        !has_errors(&issues),
        "expected zero MusicXML validation errors, got {issues:?}\n{xml}"
    );
    // Check both single-staff P1 (Soprano) and 2-staff P2 (Piano) have strictly unique measure numbers.
    for pid in ["P1", "P2"] {
        let p_start = xml.find(&format!("<part id=\"{pid}\">")).expect(pid);
        let p_end = xml[p_start..].find("</part>").expect("part end") + p_start;
        let part_xml = &xml[p_start..p_end];
        let nums: Vec<&str> = part_xml
            .match_indices("<measure number=\"")
            .map(|(idx, _)| {
                let rest = &part_xml[idx + "<measure number=\"".len()..];
                &rest[..rest.find('"').unwrap()]
            })
            .collect();
        assert_eq!(
            nums,
            vec!["0", "1", "2", "3", "3a", "3b", "4"],
            "part {pid} measure numbers must be unique and sequential without duplicate '3a': {nums:?}"
        );
    }
}

#[cfg(feature = "bekern")]
#[test]
fn damper_pedal_stop_emits_sign_yes_at_canonical_cursor_onset() {
    // Sign-based damper pedal (`pedal-start` / `pedal-change` / `pedal-stop`) must emit
    // `sign="yes"` consistently on all three types (while `pedal-line-stop` keeps
    // `line="yes" sign="no"`), and `pedal-stop` remains anchored at the canonical pre-note
    // voice cursor onset.
    let stream = "\
<schema:full> clef-F-4 key+0 time-2-4 \
pedal-start voice-1 half B 2 tie-start bar \
voice-1 quarter B 2 tie-stop pedal-stop eighth A 2 eighth B 2 bar \
pedal-line-start voice-1 quarter C 3 pedal-line-stop quarter D 3 bar";

    let (input, _w) = decode_bekern_lenient(stream).expect("decode pedal stream");
    let (score, mut losses) = parse_score(&input).expect("parse_score");
    let xml = to_musicxml(&score, &mut losses);
    let issues = validate_musicxml(&xml);
    assert!(
        !has_errors(&issues),
        "expected zero MusicXML validation errors, got {issues:?}\n{xml}"
    );
    assert!(
        xml.contains("<pedal type=\"start\" sign=\"yes\"/>"),
        "expected pedal start sign=\"yes\":\n{xml}"
    );
    assert!(
        xml.contains("<pedal type=\"stop\" sign=\"yes\"/>"),
        "expected pedal stop sign=\"yes\":\n{xml}"
    );
    assert!(
        xml.contains("<pedal type=\"stop\" line=\"yes\" sign=\"no\"/>"),
        "expected pedal-line-stop to preserve line=\"yes\" sign=\"no\":\n{xml}"
    );
    // Verify <pedal type="stop" sign="yes"/> sits after quarter B2 and before eighth A2 in m=2.
    let m2_start = xml.find("<measure number=\"2\">").expect("m2");
    let m2_end = xml[m2_start..].find("</measure>").expect("m2 end") + m2_start;
    let m2 = &xml[m2_start..m2_end];
    let b2_pos = m2.find("<step>B</step>").expect("B2");
    let ped_pos = m2
        .find("<pedal type=\"stop\" sign=\"yes\"/>")
        .expect("pedal stop");
    let a2_pos = m2.find("<step>A</step>").expect("A2");
    assert!(
        b2_pos < ped_pos && ped_pos < a2_pos,
        "pedal-stop must be placed at onset=1.0 (after quarter B2, before eighth A2):\n{m2}"
    );
}
