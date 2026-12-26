//! Comprehensive 4-layer `bekern-full` (Iter 16 Pillar 1) emission, decoding,
//! MusicXML round-trip, and strict `v1`/`v2` backward-compatibility tests.

#![cfg(feature = "bekern")]

use mscz::{
    bekern::{to_bekern, to_bekern_full, to_bekern_v2, to_bekern_with_dialect, BekernDialect},
    decode::{decode_bekern, decode_bekern_lenient, decode_bekern_unmerged},
    has_errors,
    musicxml_import::{bekern_events, staff_headers},
    parse_score, to_musicxml, validate_musicxml,
};

const LAYER0_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <part-group type="start" number="1"><group-symbol>bracket</group-symbol></part-group>
    <score-part id="P1"><part-name>Bb Clarinet</part-name></score-part>
    <part-group type="stop" number="1"/>
  </part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>2</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <staff-details><staff-lines>5</staff-lines></staff-details>
        <transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <direction placement="above"><direction-type><segno/></direction-type></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><instrument id="P1-I1"/></note>
    </measure>
    <measure number="1">
      <attributes>
        <measure-style><multiple-rest>4</multiple-rest></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>16</duration><voice>1</voice></note>
    </measure>
    <measure number="2">
      <attributes>
        <measure-style><measure-repeat type="start">1</measure-repeat></measure-style>
      </attributes>
      <direction placement="above"><direction-type><coda/></direction-type></direction>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><instrument id="P1-I2"/></note>
    </measure>
    <measure number="3">
      <attributes>
        <measure-style><measure-repeat type="start">2</measure-repeat></measure-style>
      </attributes>
      <direction placement="above"><direction-type><words>D.C.</words></direction-type><sound dacapo="yes"/></direction>
      <direction placement="above"><direction-type><words>D.S.</words></direction-type><sound dalsegno="yes"/></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice></note>
    </measure>
    <measure number="4">
      <attributes>
        <measure-style><measure-repeat type="start">4</measure-repeat></measure-style>
      </attributes>
      <direction placement="above"><direction-type><words>Fine</words></direction-type><sound fine="yes"/></direction>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#;

#[test]
fn bekern_full_layer0_structure_multipart_navigation_roundtrip() {
    let headers = staff_headers(LAYER0_XML).unwrap();
    let events = bekern_events(LAYER0_XML).unwrap();
    let (toks, skipped) = to_bekern_full(&events, &headers).unwrap();
    assert_eq!(skipped, 0);
    assert_eq!(toks[0], "<schema:full>");

    let s = toks.join(" ");
    for expected in [
        "<group> bracket",
        "<part>",
        "<staff-def>",
        "<transpose> -1 -2",
        "<pickup>",
        "<multirest> multirest-4",
        "mrep-1",
        "mrep-2",
        "mrep-4",
        "<inst-change>",
        "Segno",
        "Coda",
        "D.C.",
        "D.S.",
        "Fine",
    ] {
        assert!(
            s.contains(expected),
            "missing Layer 0 token {expected:?} in: {s}"
        );
    }

    // Round-trip decode -> parse_score -> to_musicxml
    let input = decode_bekern_unmerged(&s).expect("decode Layer 0 full stream");
    assert_eq!(
        input.parts[0]
            .full
            .as_deref()
            .and_then(|f| f.group_symbol.as_deref()),
        Some("bracket")
    );
    assert_eq!(
        input.parts[0].full.as_deref().and_then(|f| f.transpose),
        Some((-1, -2))
    );
    let (score, mut losses) = parse_score(&input).expect("parse Layer 0 score");
    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains("<group-symbol>bracket</group-symbol>"));
    assert!(xml.contains("<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>"));
    assert!(xml.contains("implicit=\"yes\""));
    assert!(xml.contains("<multiple-rest>4</multiple-rest>"));
    assert!(xml.contains("<measure-repeat type=\"start\">1</measure-repeat>"));
    assert!(xml.contains("<measure-repeat type=\"start\">2</measure-repeat>"));
    assert!(xml.contains("<measure-repeat type=\"start\">4</measure-repeat>"));
    assert!(xml.contains("<segno/>"));
    assert!(xml.contains("<coda/>"));
    assert!(xml.contains("dacapo=\"yes\""));
    assert!(xml.contains("dalsegno=\"yes\""));
    assert!(xml.contains("fine=\"yes\""));
    let issues = validate_musicxml(&xml);
    assert!(!has_errors(&issues), "Layer 0 MusicXML errors: {issues:?}");
}

const LAYER1_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Extended</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>44</divisions>
        <staves>2</staves>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note>
        <grace slash="yes"/>
        <pitch><step>B</step><octave>4</octave></pitch>
        <voice>1</voice><type>eighth</type><staff>1</staff>
      </note>
      <note>
        <pitch><step>C</step><alter>0.5</alter><octave>4</octave></pitch>
        <duration>22</duration><voice>1</voice><type>eighth</type>
        <accidental cautionary="yes">quarter-sharp</accidental>
        <stem>up</stem><staff>1</staff><beam number="1">begin</beam>
      </note>
      <note>
        <chord/>
        <pitch><step>E</step><alter>-0.5</alter><octave>4</octave></pitch>
        <duration>22</duration><voice>1</voice><type>eighth</type>
        <accidental parentheses="yes">quarter-flat</accidental>
        <staff>1</staff>
      </note>
      <note>
        <pitch><step>F</step><alter>1.5</alter><octave>4</octave></pitch>
        <duration>22</duration><voice>1</voice><type>eighth</type>
        <stem>down</stem><staff>1</staff><beam number="1">continue</beam>
      </note>
      <note>
        <pitch><step>G</step><alter>-1.5</alter><octave>4</octave></pitch>
        <duration>22</duration><voice>1</voice><type>eighth</type>
        <staff>1</staff><beam number="1">end</beam>
      </note>
      <note>
        <pitch><step>A</step><octave>4</octave></pitch>
        <duration>22</duration><voice>1</voice><type>eighth</type>
        <accidental>natural</accidental>
        <staff>1</staff><beam number="1">backward hook</beam>
        <notations><technical><string>2</string><fret>5</fret><bend><bend-alter>2</bend-alter></bend><hammer-on type="start"/></technical></notations>
      </note>
      <note>
        <pitch><step>B</step><octave>4</octave></pitch>
        <duration>22</duration><voice>1</voice><type>eighth</type>
        <staff>2</staff><beam number="1">forward hook</beam>
      </note>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>44</duration><voice>1</voice><type>quarter</type>
        <notehead>x</notehead><staff>1</staff>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>8</duration><voice>1</voice><type>16th</type>
        <time-modification><actual-notes>11</actual-notes><normal-notes>8</normal-notes></time-modification>
        <staff>1</staff>
        <notations><tuplet type="start" number="1"/></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>4</octave></pitch>
        <duration>8</duration><voice>1</voice><type>16th</type>
        <time-modification><actual-notes>11</actual-notes><normal-notes>8</normal-notes></time-modification>
        <staff>1</staff>
        <notations><tuplet type="stop" number="1"/></notations>
      </note>
      <note><unpitched><display-step>E</display-step><display-octave>5</display-octave></unpitched><duration>44</duration><voice>1</voice><type>quarter</type><notehead>diamond</notehead><staff>1</staff></note>
      <note><unpitched><display-step>F</display-step><display-octave>5</display-octave></unpitched><duration>44</duration><voice>1</voice><type>quarter</type><notehead>slash</notehead><staff>1</staff></note>
      <note><unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched><duration>22</duration><voice>1</voice><type>eighth</type><notehead>triangle</notehead><staff>1</staff></note>
      <note><unpitched><display-step>A</display-step><display-octave>5</display-octave></unpitched><duration>22</duration><voice>1</voice><type>eighth</type><notehead>circle-x</notehead><staff>1</staff></note>
      <note><unpitched><display-step>B</display-step><display-octave>5</display-octave></unpitched><duration>22</duration><voice>1</voice><type>eighth</type><notehead>square</notehead><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>"#;

#[test]
fn bekern_full_layer1_core_extensions_roundtrip() {
    let headers = staff_headers(LAYER1_XML).unwrap();
    let events = bekern_events(LAYER1_XML).unwrap();
    let (toks, _) = to_bekern_full(&events, &headers).unwrap();
    let s = toks.join(" ");

    for expected in [
        "<schema:full>",
        "grace-slash",
        "q#",
        "qb",
        "3q#",
        "3qb",
        "a0",
        "acc-caut",
        "acc-paren",
        "<chord>",
        "stem-up",
        "stem-down",
        "beam-start",
        "beam-cont",
        "beam-end",
        "beam-hook-l",
        "beam-hook-r",
        "unpitched",
        "nh-x",
        "nh-diamond",
        "nh-slash",
        "nh-triangle",
        "nh-circle-x",
        "nh-square",
        "str-2",
        "fret-5",
        "bend",
        "hopo",
        "xstaff-2",
        "tup-open-11:8",
        "tup-close",
    ] {
        assert!(
            s.contains(expected),
            "missing Layer 1 token {expected:?} in: {s}"
        );
    }

    let input = decode_bekern_unmerged(&s).expect("decode Layer 1 full stream");
    let (score, mut losses) = parse_score(&input).expect("parse Layer 1 score");
    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains("<grace slash=\"yes\"/>"));
    assert!(xml.contains("<alter>0.5</alter>"));
    assert!(xml.contains("<alter>-0.5</alter>"));
    assert!(xml.contains("<alter>1.5</alter>"));
    assert!(xml.contains("<alter>-1.5</alter>"));
    assert!(xml.contains("cautionary=\"yes\">quarter-sharp</accidental>"));
    assert!(xml.contains("parentheses=\"yes\">quarter-flat</accidental>"));
    assert!(xml.contains("<accidental>natural</accidental>"));
    assert!(xml.contains("<stem>up</stem>"));
    assert!(xml.contains("<stem>down</stem>"));
    assert!(xml.contains("<beam number=\"1\">begin</beam>"));
    assert!(xml.contains("<beam number=\"1\">continue</beam>"));
    assert!(xml.contains("<beam number=\"1\">end</beam>"));
    assert!(xml.contains("<beam number=\"1\">backward hook</beam>"));
    assert!(xml.contains("<beam number=\"1\">forward hook</beam>"));
    assert!(xml.contains(
        "<unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>"
    ));
    assert!(xml.contains("<notehead>x</notehead>"));
    assert!(xml.contains("<notehead>diamond</notehead>"));
    assert!(xml.contains("<notehead>slash</notehead>"));
    assert!(xml.contains("<notehead>triangle</notehead>"));
    assert!(xml.contains("<notehead>circle-x</notehead>"));
    assert!(xml.contains("<notehead>square</notehead>"));
    assert!(xml.contains("<string>2</string><fret>5</fret>"));
    assert!(xml.contains("<bend>"));
    assert!(xml.contains("<hammer-on"));
    assert!(xml.contains("<actual-notes>11</actual-notes><normal-notes>8</normal-notes>"));
    let issues = validate_musicxml(&xml);
    assert!(!has_errors(&issues), "Layer 1 MusicXML errors: {issues:?}");
}

const LAYER2_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Expressive</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><octave-shift type="down" size="15"/></direction-type></direction>
      <direction placement="below"><direction-type><pedal type="start" sostenuto="yes"/></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="crescendo" number="2"/></direction-type></direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <notations>
          <slur type="start" number="2"/>
          <articulations><strong-accent/><breath-mark/></articulations>
          <ornaments><inverted-mordent/><tremolo type="single">1</tremolo><wavy-line type="start"/></ornaments>
          <technical><fingering>1</fingering><harmonic/></technical>
          <arpeggiate direction="up"/>
          <glissando type="start"/>
        </notations>
      </note>
      <direction placement="above"><direction-type><octave-shift type="stop" size="15"/></direction-type></direction>
      <direction placement="below"><direction-type><pedal type="stop" sostenuto="yes"/></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="stop" number="2"/></direction-type></direction>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <notations>
          <slur type="stop" number="2"/>
          <slur type="start" number="4"/>
          <articulations><caesura/></articulations>
          <ornaments><mordent/><tremolo type="single">2</tremolo><wavy-line type="stop"/></ornaments>
          <technical><fingering>3</fingering></technical>
          <arpeggiate direction="down"/>
          <glissando type="stop"/>
        </notations>
      </note>
      <direction placement="below"><direction-type><octave-shift type="up" size="15"/></direction-type></direction>
      <direction placement="below"><direction-type><pedal type="start" soft="yes"/></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="diminuendo" number="3"/></direction-type></direction>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <notations>
          <ornaments><turn/><tremolo type="single">3</tremolo></ornaments>
          <technical><fingering>5</fingering></technical>
          <non-arpeggiate type="bottom"/>
        </notations>
      </note>
      <direction placement="below"><direction-type><octave-shift type="stop" size="15"/></direction-type></direction>
      <direction placement="below"><direction-type><pedal type="stop" soft="yes"/></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="stop" number="3"/></direction-type></direction>
      <note>
        <pitch><step>F</step><octave>5</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <notations>
          <slur type="stop" number="4"/>
          <ornaments><inverted-turn/><tremolo type="start">3</tremolo></ornaments>
        </notations>
      </note>
    </measure>
  </part>
</score-partwise>"#;

#[test]
fn bekern_full_layer2_lossless_expressive_split_roundtrip() {
    let headers = staff_headers(LAYER2_XML).unwrap();
    let events = bekern_events(LAYER2_XML).unwrap();
    let (toks, _) = to_bekern_full(&events, &headers).unwrap();
    let s = toks.join(" ");

    for expected in [
        "marcato",
        "mordent-up",
        "mordent-lo",
        "turn",
        "turn-inv",
        "tremolo-1",
        "tremolo-2",
        "tremolo-3",
        "tremolo-2n",
        "15ma-open",
        "15ma-close",
        "15mb-open",
        "15mb-close",
        "pedal-sost-open",
        "pedal-sost-close",
        "pedal-uc-open",
        "pedal-uc-close",
        "arp-up",
        "arp-down",
        "arp-non",
        "trill-line-open",
        "trill-line-close",
        "gliss-open",
        "gliss-close",
        "slur-2-open",
        "slur-2-close",
        "slur-4-open",
        "slur-4-close",
        "hairpin-2-cresc",
        "hairpin-2-close",
        "hairpin-3-dim",
        "hairpin-3-close",
        "breath",
        "caesura",
        "fing-1",
        "fing-3",
        "fing-5",
        "harmonics",
    ] {
        assert!(
            s.contains(expected),
            "missing Layer 2 token {expected:?} in: {s}"
        );
    }

    let input = decode_bekern_unmerged(&s).expect("decode Layer 2 full stream");
    let (score, mut losses) = parse_score(&input).expect("parse Layer 2 score");
    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains("<strong-accent/>"));
    assert!(xml.contains("<inverted-mordent/>"));
    assert!(xml.contains("<mordent/>"));
    assert!(xml.contains("<turn/>"));
    assert!(xml.contains("<inverted-turn/>"));
    assert!(xml.contains("<tremolo type=\"single\">1</tremolo>"));
    assert!(xml.contains("<tremolo type=\"single\">2</tremolo>"));
    assert!(xml.contains("<tremolo type=\"single\">3</tremolo>"));
    assert!(xml.contains("<tremolo type=\"start\">3</tremolo>"));
    assert!(xml.contains("<octave-shift type=\"down\" size=\"15\"/>"));
    assert!(xml.contains("<octave-shift type=\"up\" size=\"15\"/>"));
    assert!(xml.contains("<pedal type=\"sostenuto\"/>"));
    assert!(xml.contains("<pedal type=\"stop\" sostenuto=\"yes\"/>"));
    assert!(xml.contains("<words>una corda</words>"));
    assert!(xml.contains("<words>tre corde</words>"));
    assert!(!xml.contains("type=\"sost\""));
    assert!(!xml.contains("soft=\"yes\""));
    assert!(xml.contains("<arpeggiate direction=\"up\"/>"));
    assert!(xml.contains("<arpeggiate direction=\"down\"/>"));
    assert!(xml.contains("<non-arpeggiate"));
    assert!(xml.contains("<wavy-line type=\"start\"/>"));
    assert!(xml.contains("<wavy-line type=\"stop\"/>"));
    assert!(xml.contains("<glissando type=\"start\""));
    assert!(xml.contains("<glissando type=\"stop\"/>"));
    assert!(xml.contains("<slur type=\"start\" number=\"2\"/>"));
    assert!(xml.contains("<slur type=\"stop\" number=\"4\"/>"));
    assert!(xml.contains("<wedge type=\"crescendo\" number=\"2\"/>"));
    assert!(xml.contains("<wedge type=\"diminuendo\" number=\"3\"/>"));
    assert!(xml.contains("<breath-mark/>"));
    assert!(xml.contains("<caesura/>"));
    assert!(xml.contains("<fingering>1</fingering>"));
    assert!(xml.contains("<harmonic/>"));
    let issues = validate_musicxml(&xml);
    assert!(!has_errors(&issues), "Layer 2 MusicXML errors: {issues:?}");
}

const LAYER3_XML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Vocal</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><rehearsal>A</rehearsal></direction-type></direction>
      <direction placement="above"><direction-type><words>Allegro ma non troppo</words></direction-type><sound tempo="120"/></direction>
      <harmony><root><root-step>C</root-step></root><kind text="Cmaj7">major-seventh</kind></harmony>
      <figured-bass><figure><figure-number>6</figure-number></figure><figure><figure-number>4</figure-number></figure></figured-bass>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <lyric number="1"><syllabic>begin</syllabic><text>Früh</text></lyric>
        <lyric number="2"><syllabic>single</syllabic><text>Spring</text><extend/></lyric>
      </note>
      <direction placement="below"><direction-type><words>dolce espressivo</words></direction-type></direction>
      <note>
        <pitch><step>D</step><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <lyric number="1"><syllabic>middle</syllabic><text>lings</text></lyric>
      </note>
      <note>
        <pitch><step>E</step><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <lyric number="1"><syllabic>end</syllabic><text>lied</text></lyric>
      </note>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <lyric number="1"><syllabic>single</syllabic><text>ah</text><extend/></lyric>
      </note>
    </measure>
  </part>
</score-partwise>"#;

#[test]
fn bekern_full_layer3_anchored_lyrics_and_text_spans_roundtrip() {
    let headers = staff_headers(LAYER3_XML).unwrap();
    let events = bekern_events(LAYER3_XML).unwrap();
    let (toks, _) = to_bekern_full(&events, &headers).unwrap();
    let s = toks.join(" ");

    // Lyrics & text spans must appear AFTER the final `bar` token (end-of-system).
    let bar_pos = s
        .find(" bar ")
        .expect("bar token before end-of-system text");
    let tail = &s[bar_pos..];
    for expected in [
        "<sys_lyr> v=1",
        "@0 lyr-beg Früh",
        "@1 lyr-mid lings",
        "@2 lyr-end lied",
        "@3 lyr-ext ah",
        "<sys_lyr> v=2",
        "@0 lyr-ext Spring",
        "<reh> @0 A </text_span>",
        "<tempo> @0 Allegro ma non troppo </text_span>",
        "<harm> @0 Cmaj7 </text_span>",
        "<fb> @0 6/4 </text_span>",
        "<dir> @1 dolce espressivo </text_span>",
    ] {
        assert!(
            tail.contains(expected),
            "missing Layer 3 end-of-system span {expected:?} in tail: {tail}"
        );
    }

    let input = decode_bekern_unmerged(&s).expect("decode Layer 3 full stream");
    assert_eq!(input.parts[0].notes[0].lyric.as_deref(), Some("Früh"));
    let (score, mut losses) = parse_score(&input).expect("parse Layer 3 score");
    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains("<lyric number=\"1\"><syllabic>begin</syllabic><text>Früh</text></lyric>"));
    assert!(xml.contains(
        "<lyric number=\"2\"><syllabic>single</syllabic><text>Spring</text><extend/></lyric>"
    ));
    assert!(
        xml.contains("<lyric number=\"1\"><syllabic>middle</syllabic><text>lings</text></lyric>")
    );
    assert!(xml.contains("<lyric number=\"1\"><syllabic>end</syllabic><text>lied</text></lyric>"));
    assert!(xml.contains("<rehearsal>A</rehearsal>"));
    assert!(xml.contains("<words>Allegro ma non troppo</words>"));
    assert!(xml.contains("<words>dolce espressivo</words>"));
    assert!(xml.contains("<harmony><root><root-step>C</root-step></root><kind text=\"maj7\">major-seventh</kind></harmony>"));
    assert!(xml.contains("<figure><figure-number>6</figure-number></figure><figure><figure-number>4</figure-number></figure>"));
    let issues = validate_musicxml(&xml);
    assert!(!has_errors(&issues), "Layer 3 MusicXML errors: {issues:?}");
}

#[test]
fn bekern_v1_and_v2_strict_backward_compatibility() {
    for xml in [LAYER0_XML, LAYER1_XML, LAYER2_XML, LAYER3_XML] {
        let headers = staff_headers(xml).unwrap();
        let events = bekern_events(xml).unwrap();

        let (v1_a, g1_a) = to_bekern(&events, &headers).unwrap();
        let (v1_b, g1_b) = to_bekern_with_dialect(&events, &headers, BekernDialect::V1).unwrap();
        assert_eq!(v1_a, v1_b);
        assert_eq!(g1_a, g1_b);

        let (v2_a, g2_a) = to_bekern_v2(&events, &headers).unwrap();
        let (v2_b, g2_b) = to_bekern_with_dialect(&events, &headers, BekernDialect::V2).unwrap();
        assert_eq!(v2_a, v2_b);
        assert_eq!(g2_a, g2_b);

        for (label, stream) in [("v1", v1_a.join(" ")), ("v2", v2_a.join(" "))] {
            for forbidden in [
                "<schema:full>",
                "<part>",
                "<staff-def>",
                "<group>",
                "<transpose>",
                "<pickup>",
                "<multirest>",
                "<chord>",
                "tup-open-11:8",
                "marcato",
                "mordent-up",
                "15ma-open",
                "<sys_lyr",
                "</text_span>",
            ] {
                assert!(
                    !stream.contains(forbidden),
                    "{label} leaked bekern-full token {forbidden:?}: {stream}"
                );
            }
        }
    }
}

#[test]
fn regression_r1_slur_open_close_no_panic() {
    let stream = "<schema:full> clef-G-2 key0 time-4-4 voice-1 quarter C 4 slur-open quarter D 4 slur-close bar";
    // Strict mode returns Err rather than panicking on OOB slice.
    assert!(decode_bekern_unmerged(stream).is_err());
    // Lenient mode recovers cleanly without panicking.
    let (input, warnings) = decode_bekern_lenient(stream).expect("lenient decode");
    assert_eq!(input.parts[0].notes.len(), 2);
    assert!(warnings.skipped_tokens >= 2);
}

#[test]
fn regression_r1_numbered_hairpin_single_wedge() {
    let stream = "<schema:full> clef-G-2 key0 time-4-4 hairpin-2-cresc voice-1 quarter C 4 hairpin-2-close quarter D 4 bar";
    let input = decode_bekern_unmerged(stream).expect("decode numbered hairpin");
    let (score, mut losses) = parse_score(&input).expect("parse score");
    let xml = to_musicxml(&score, &mut losses);
    assert_eq!(
        xml.matches("<wedge ").count(),
        2,
        "expected exactly 2 <wedge> elements (cresc + stop), got:\n{xml}"
    );
    assert!(xml.contains("<wedge type=\"crescendo\" number=\"2\"/>"));
    assert!(xml.contains("<wedge type=\"stop\" number=\"2\"/>"));
}

#[test]
fn regression_r1_at_index_alignment_with_grace_and_merged_ties() {
    // System notes in encoder order:
    //   @0 = grace B4 (dropped by merge_ties=true)
    //   @1 = C4 tie-start (swallowed by merge_ties=true)
    //   @2 = C4 tie-stop (emitted as merged C4)
    //   @3 = D4 (target of lyric "world")
    let stream = "<schema:full> clef-G-2 key0 time-4-4 voice-1 grace eighth B 4 quarter C 4 tie-start quarter C 4 tie-stop quarter D 4 bar <sys_lyr> v=1 @3 world </text_span>";
    let input = decode_bekern(stream).expect("decode with merge_ties=true");
    let notes = &input.parts[0].notes;
    assert_eq!(notes.len(), 2, "expected merged C4 + D4");
    assert_eq!(notes[0].pitch.as_deref(), Some("C4"));
    assert_eq!(notes[0].lyric, None);
    assert_eq!(notes[1].pitch.as_deref(), Some("D4"));
    assert_eq!(notes[1].lyric.as_deref(), Some("world"));
}

#[test]
fn regression_r1_to_coda_stays_direction_and_xml_entities_roundtrip() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Strings &amp; Winds</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><words>To Coda</words></direction-type></direction>
      <direction placement="below"><direction-type><words>dolce &amp; espressivo</words></direction-type></direction>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>16</duration><voice>1</voice><type>whole</type>
        <lyric number="1"><syllabic>single</syllabic><text>A &amp; B</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>"#;
    let headers = staff_headers(xml).unwrap();
    let events = bekern_events(xml).unwrap();
    let (toks, _) = to_bekern_full(&events, &headers).unwrap();
    let s = toks.join(" ");
    assert!(
        !s.contains("<inst-change>"),
        "To Coda must not be <inst-change>: {s}"
    );
    assert!(
        s.contains("<dir> @0 To Coda </text_span>"),
        "missing To Coda dir: {s}"
    );
    assert!(
        s.contains("<dir> @0 dolce & espressivo </text_span>"),
        "unescaped & dir: {s}"
    );
    assert!(
        s.contains("<sys_lyr> v=1 @0 A & B </text_span>"),
        "plain single lyric without lyr-end: {s}"
    );

    let input = decode_bekern_unmerged(&s).expect("decode entity stream");
    let (score, mut losses) = parse_score(&input).expect("parse entity score");
    let out_xml = to_musicxml(&score, &mut losses);
    assert!(out_xml.contains("<words>To Coda</words>"));
    assert!(out_xml.contains("<words>dolce &amp; espressivo</words>"));
    assert!(out_xml.contains("<text>A &amp; B</text>"));
    assert!(
        !out_xml.contains("&amp;amp;"),
        "double-escaped entity in:\n{out_xml}"
    );
}

#[test]
fn regression_r1_part_group_stop_and_distinct_part_index() {
    // Two distinct parts (G2 Violin + F4 Cello) with explicit <part> markers must NOT
    // merge into a single piano grand staff, and <part-group> must emit matching stop.
    let stream = "<schema:full> <group> bracket <part> <staff-def> lines-5 clef-G-2 key0 time-4-4 <part> <staff-def> lines-5 clef-F-4 key0 time-4-4 voice-1 whole C 5 <staff> voice-1 whole C 3 bar";
    let input = decode_bekern_unmerged(stream).expect("decode two distinct parts");
    let (score, mut losses) = parse_score(&input).expect("parse two parts");
    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains(
        "<part-group type=\"start\" number=\"1\"><group-symbol>bracket</group-symbol></part-group>"
    ));
    assert!(xml.contains("<part-group type=\"stop\" number=\"1\"/>"));
    assert!(xml.contains("<part id=\"P1\">"));
    assert!(xml.contains("<part id=\"P2\">"));
    assert!(
        !xml.contains("<staves>2</staves>"),
        "distinct parts must not merge into grand staff"
    );
    let issues = validate_musicxml(&xml);
    assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
}

#[test]
fn regression_r1_15ma_15mb_close_tremolo_toggle_pickup_and_dual_accent() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>G</step><octave>4</octave></pitch>
        <duration>4</duration><voice>1</voice><type>quarter</type>
        <notations><articulations><accent/><strong-accent/></articulations></notations>
      </note>
    </measure>
    <measure number="1">
      <direction placement="above"><direction-type><octave-shift type="down" size="15"/></direction-type></direction>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>8</duration><voice>1</voice><type>half</type>
        <notations><ornaments><tremolo type="start">3</tremolo></ornaments></notations>
      </note>
      <direction placement="above"><direction-type><octave-shift type="stop" size="15"/></direction-type></direction>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>8</duration><voice>1</voice><type>half</type>
        <notations><ornaments><tremolo type="stop">3</tremolo></ornaments></notations>
      </note>
    </measure>
  </part>
</score-partwise>"#;
    let headers = staff_headers(xml).unwrap();
    let events = bekern_events(xml).unwrap();
    let (toks, _) = to_bekern_full(&events, &headers).unwrap();
    let s = toks.join(" ");
    assert!(s.contains("15ma-open"));
    assert!(s.contains("15ma-close"));
    assert!(
        s.contains("accent") && s.contains("marcato"),
        "both accent and marcato must be preserved: {s}"
    );

    let input = decode_bekern_unmerged(&s).expect("decode stream");
    let (score, mut losses) = parse_score(&input).expect("parse score");
    let out_xml = to_musicxml(&score, &mut losses);
    assert!(out_xml.contains("<tremolo type=\"start\">3</tremolo>"));
    assert!(out_xml.contains("<tremolo type=\"stop\">3</tremolo>"));
    assert!(out_xml.contains("<accent/>") && out_xml.contains("<strong-accent/>"));
    // Pickup measure (measure 0) must NOT be padded with a trailing rest.
    let m0_end = out_xml.find("</measure>").expect("first measure end");
    assert!(
        !out_xml[..m0_end].contains("<rest/>"),
        "pickup measure must not have trailing rest padding:\n{}",
        &out_xml[..m0_end]
    );
    let issues = validate_musicxml(&out_xml);
    assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
}

#[test]
fn regression_r2_lines_zero_rejected_and_15_stop_compat() {
    // 1. `<staff-def> lines-0` must be rejected (strict decode fails on unconsumed `lines-0`).
    let bad_lines = "<staff-def> lines-0 clef-G-2 key0 time-4-4 quarter C 4";
    let err = decode_bekern_unmerged(bad_lines)
        .expect_err("`lines-0` must not be accepted as a valid staff line count");
    assert!(
        err.contains("lines-0"),
        "expected error on `lines-0`, got: {err}"
    );

    // 2. `"15-stop"` compat alias decodes identically to `"15ma-close"` / `"15mb-close"`.
    let compat_stream = "clef-G-2 key0 time-4-4 15ma-open half C 5 15-stop half E 5";
    let input = decode_bekern_unmerged(compat_stream).expect("decode 15-stop compat stream");
    let (score, mut losses) = parse_score(&input).expect("parse score");
    let out_xml = to_musicxml(&score, &mut losses);
    assert!(
        out_xml.contains("<octave-shift type=\"down\" size=\"15\"/>"),
        "expected 15ma open in MusicXML:\n{out_xml}"
    );
    assert!(
        out_xml.contains("<octave-shift type=\"stop\" size=\"15\"/>"),
        "expected 15-stop to emit size=15 stop in MusicXML:\n{out_xml}"
    );
    let issues = validate_musicxml(&out_xml);
    assert!(!has_errors(&issues), "MusicXML errors: {issues:?}");
}

#[test]
fn regression_r1_measures_slice_dedups_beat0_header_changes() {
    // Measure 2 introduces a beat-0 clef, key, and time change.
    // When slicing `--measures 2..3`, `staff_headers_at_measure(xml, 2)`
    // already carries clef-F-4, key2#, time-3-4 in the opening StaffHeader,
    // so `to_bekern_full` / `to_bekern_v2` must NOT re-emit them at beat 0
    // of measure 2, while preserving measure 3's subsequent changes.
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <attributes>
        <key><fifths>2</fifths></key>
        <time><beats>3</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
    <measure number="3">
      <attributes>
        <key><fifths>0</fifths></key>
      </attributes>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
  </part>
</score-partwise>"#;
    let headers = mscz::musicxml_import::staff_headers_at_measure(xml, 2).unwrap();
    let events: Vec<_> = bekern_events(xml)
        .unwrap()
        .into_iter()
        .filter(|e| e.measure >= 2 && e.measure <= 3)
        .collect();
    let (toks, _) = to_bekern_full(&events, &headers).unwrap();
    let stream = toks.join(" ");
    // Header emits clef-F-4, key+2, time-3-4 ONCE; measure 2 beat 0 must NOT duplicate them.
    assert_eq!(
        toks.iter().filter(|t| t.as_str() == "clef-F-4").count(),
        1,
        "clef-F-4 duplicated in slice: {stream}"
    );
    assert_eq!(
        toks.iter().filter(|t| t.as_str() == "key+2").count(),
        1,
        "key+2 duplicated in slice: {stream}"
    );
    assert_eq!(
        toks.iter().filter(|t| t.as_str() == "time-3-4").count(),
        1,
        "time-3-4 duplicated in slice: {stream}"
    );
    // Measure 3's key change back to key+0 MUST still be emitted.
    assert_eq!(
        toks.iter().filter(|t| t.as_str() == "key+0").count(),
        1,
        "measure 3 key+0 missing in slice: {stream}"
    );
}

#[test]
fn bekern_v4_all_117_tokens_roundtrip_and_v3_backward_compat() {
    use mscz::bekern::to_bekern_v4;
    use std::collections::HashSet;

    const PHASE6_V4_TOKENS: [&str; 117] = [
        // A. Meters & Time Signatures (7)
        "time-common",
        "time-cut",
        "time-senza-misura",
        "time-open",
        "time-plus",
        "time-slash",
        "time-close",
        // B. Barlines & Voltas (13)
        "bar-repeat-both",
        "bar-dashed",
        "bar-dotted",
        "bar-none",
        "bar-tick",
        "bar-short",
        "bar-heavy",
        "bar-heavy-light",
        "bar-heavy-heavy",
        "volta-3",
        "volta-4",
        "volta-stop",
        "volta-discontinue",
        // C. Clefs & Structural / Spatial (6)
        "clef-p-1",
        "clef-p-3",
        "clef-F-4-15mb",
        "clef-none",
        "<group-stop>",
        "rest-hidden",
        // D. Noteheads, Accidentals, Stems & Durations (15)
        "nh-paren",
        "nh-filled",
        "nh-hollow",
        "nh-slashed",
        "nh-circled",
        "nh-cross",
        "nh-inv-triangle",
        "nh-cluster",
        "nh-none",
        "acc-bracket",
        "a0#",
        "a0b",
        "stem-none",
        "256th",
        "longa",
        // E. Beat Repeats, Measure Repeats & Slash Modes (6)
        "brep-1",
        "brep-2",
        "brep-stop",
        "mrep-3",
        "mrep-8",
        "<slash-rhythm-start>",
        // F. Articulations & Jazz / BigBand Inflections (11)
        "art-detached-legato",
        "art-spiccato",
        "art-scoop",
        "art-plop",
        "art-doit",
        "art-falloff",
        "orn-shake",
        "jazz-flip",
        "jazz-smear",
        "jazz-bend",
        "breath-tick",
        // G. Ornaments, Tremolos, Slides, Ties & Fermatas (13)
        "tremolo-unmeasured",
        "tremolo-4",
        "slide-open",
        "slide-close",
        "tie-lv",
        "tie-dashed",
        "slur-dashed",
        "orn-turn-delayed",
        "orn-turn-delayed-inv",
        "orn-schleifer",
        "fermata-inv",
        "fermata-angled",
        "fermata-square",
        // H. Dynamics, Hairpins, Spanners & Pedal Lines (12)
        "dyn-pppp",
        "dyn-ffff",
        "dyn-rf",
        "dyn-sfpp",
        "dyn-pf",
        "dyn-n",
        "hairpin-niente",
        "dashes-open",
        "dashes-close",
        "pedal-line-start",
        "pedal-line-change",
        "pedal-line-stop",
        // I. Navigation (5)
        "nav-dc-al-fine",
        "nav-dc-al-coda",
        "nav-ds-al-fine",
        "nav-ds-al-coda",
        "nav-to-coda",
        // J. Technical — Brass, Percussion, Strings, Keyboard, Guitar/Folk (29)
        "tech-stopped",
        "tech-open",
        "tech-half-muted",
        "tech-snap-pizz",
        "tech-thumb",
        "tech-open-string",
        "fing-0",
        "tech-heel",
        "tech-toe",
        "tech-double-tongue",
        "tech-triple-tongue",
        "perc-damp",
        "perc-damp-all",
        "arp-non-top",
        "arp-non-bot",
        "strum-down",
        "strum-up",
        "pluck-p",
        "pluck-i",
        "pluck-m",
        "pluck-a",
        "ho-open",
        "ho-close",
        "po-open",
        "po-close",
        "tuning-bass-4",
        "tuning-bass-5",
        "tuning-dropd",
        "tuning-ukulele",
    ];
    let v4_set: HashSet<&str> = PHASE6_V4_TOKENS.iter().copied().collect();
    assert_eq!(v4_set.len(), 117);

    let mut seen_v4: HashSet<String> = HashSet::new();

    // Fixture 1: Categories A, B, C (clefs, <group-stop>, rest-hidden), E, H, I
    let xml_abcehi = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <part-group type="start" number="1"><group-symbol>bracket</group-symbol></part-group>
    <score-part id="P1"><part-name>Winds</part-name></score-part>
    <part-group type="stop" number="1"/>
    <score-part id="P2"><part-name>Perc1</part-name></score-part>
    <score-part id="P3"><part-name>Perc3</part-name></score-part>
    <score-part id="P4"><part-name>Contra</part-name></score-part>
    <score-part id="P5"><part-name>Hidden</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>64</divisions>
        <key><fifths>0</fifths></key>
        <time symbol="common"><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below"><direction-type><dynamics><pppp/></dynamics></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="crescendo" niente="yes"/></direction-type></direction>
      <direction placement="below"><direction-type><dashes type="start"/></direction-type></direction>
      <direction placement="below"><direction-type><pedal type="start" line="yes" sign="no"/></direction-type></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>128</duration><voice>1</voice><type>half</type></note>
      <direction placement="below"><direction-type><dynamics><ffff/></dynamics></direction-type></direction>
      <direction placement="below"><direction-type><pedal type="change" line="yes" sign="no"/></direction-type></direction>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>128</duration><voice>1</voice><type>half</type></note>
      <backup><duration>256</duration></backup>
      <note print-object="no"><rest/><duration>128</duration><voice>2</voice><type>half</type></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>128</duration><voice>2</voice><type>half</type></note>
      <barline location="right"><bar-style>heavy-heavy</bar-style><repeat direction="backward"/><repeat direction="forward"/></barline>
    </measure>
    <measure number="2">
      <attributes>
        <time symbol="cut"><beats>2</beats><beat-type>2</beat-type></time>
        <measure-style><beat-repeat type="start" slashes="1"/></measure-style>
      </attributes>
      <direction placement="below"><direction-type><dynamics><rf/></dynamics></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="stop"/></direction-type></direction>
      <direction placement="below"><direction-type><dashes type="stop"/></direction-type></direction>
      <direction placement="below"><direction-type><pedal type="stop" line="yes" sign="no"/></direction-type></direction>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>256</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><bar-style>dashed</bar-style><ending number="3" type="start"/></barline>
    </measure>
    <measure number="3">
      <attributes>
        <time><senza-misura/></time>
        <measure-style><beat-repeat type="start" slashes="2"/></measure-style>
      </attributes>
      <direction placement="below"><direction-type><dynamics><sfpp/></dynamics></direction-type></direction>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>256</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><bar-style>dotted</bar-style><ending number="3" type="stop"/></barline>
    </measure>
    <measure number="4">
      <attributes>
        <time><beats>3+2+2</beats><beat-type>8</beat-type></time>
        <measure-style><beat-repeat type="stop"/></measure-style>
      </attributes>
      <direction placement="below"><direction-type><dynamics><pf/></dynamics></direction-type></direction>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>224</duration><voice>1</voice><type>half</type><dot/><dot/></note>
      <barline location="right"><bar-style>none</bar-style><ending number="4" type="start"/></barline>
    </measure>
    <measure number="5">
      <attributes>
        <time><beats>5</beats><beat-type>2</beat-type></time>
        <measure-style><measure-repeat type="start">3</measure-repeat></measure-style>
      </attributes>
      <direction placement="below"><direction-type><dynamics><n/></dynamics></direction-type></direction>
      <note><rest measure="yes"/><duration>640</duration><voice>1</voice></note>
      <barline location="right"><bar-style>tick</bar-style><ending number="4" type="discontinue"/></barline>
    </measure>
    <measure number="6">
      <attributes>
        <measure-style><measure-repeat type="stop"/></measure-style>
      </attributes>
      <attributes>
        <measure-style><measure-repeat type="start">8</measure-repeat></measure-style>
      </attributes>
      <direction placement="above"><direction-type><words>D.C. al Fine</words></direction-type><sound dacapo="yes" fine="yes"/></direction>
      <note><rest measure="yes"/><duration>640</duration><voice>1</voice></note>
      <barline location="right"><bar-style>short</bar-style></barline>
    </measure>
    <measure number="7">
      <attributes>
        <measure-style><measure-repeat type="stop"/></measure-style>
      </attributes>
      <attributes>
        <measure-style><slash type="start" use-stems="yes"/></measure-style>
      </attributes>
      <direction placement="above"><direction-type><words>D.C. al Coda</words></direction-type><sound dacapo="yes" tocoda="yes"/></direction>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>512</duration><voice>1</voice><type>breve</type></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>128</duration><voice>1</voice><type>half</type></note>
      <barline location="right"><bar-style>heavy</bar-style></barline>
    </measure>
    <measure number="8">
      <attributes><measure-style><slash type="stop"/></measure-style></attributes>
      <direction placement="above"><direction-type><words>D.S. al Fine</words></direction-type><sound dalsegno="yes" fine="yes"/></direction>
      <note><rest measure="yes"/><duration>640</duration><voice>1</voice></note>
      <barline location="right"><bar-style>heavy-light</bar-style></barline>
    </measure>
    <measure number="9">
      <direction placement="above"><direction-type><words>D.S. al Coda</words></direction-type><sound dalsegno="yes" tocoda="yes"/></direction>
      <note><rest measure="yes"/><duration>640</duration><voice>1</voice></note>
      <barline location="right"><bar-style>heavy-heavy</bar-style></barline>
    </measure>
    <measure number="10">
      <direction placement="above"><direction-type><words>To Coda</words></direction-type><sound tocoda="yes"/></direction>
      <note><rest measure="yes"/><duration>640</duration><voice>1</voice></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1"><attributes><divisions>64</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>percussion</sign><line>1</line></clef></attributes><note><unpitched><display-step>E</display-step><display-octave>4</display-octave></unpitched><duration>256</duration><voice>1</voice><type>whole</type></note></measure>
    <measure number="2"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="4"><note><rest measure="yes"/><duration>224</duration><voice>1</voice></note></measure>
    <measure number="5"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="6"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="7"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="8"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="9"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="10"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
  </part>
  <part id="P3">
    <measure number="1"><attributes><divisions>64</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>percussion</sign><line>3</line></clef></attributes><note><unpitched><display-step>E</display-step><display-octave>4</display-octave></unpitched><duration>256</duration><voice>1</voice><type>whole</type></note></measure>
    <measure number="2"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="4"><note><rest measure="yes"/><duration>224</duration><voice>1</voice></note></measure>
    <measure number="5"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="6"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="7"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="8"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="9"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="10"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
  </part>
  <part id="P4">
    <measure number="1"><attributes><divisions>64</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>F</sign><line>4</line><clef-octave-change>-2</clef-octave-change></clef></attributes><note><pitch><step>C</step><octave>2</octave></pitch><duration>256</duration><voice>1</voice><type>whole</type></note></measure>
    <measure number="2"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="4"><note><rest measure="yes"/><duration>224</duration><voice>1</voice></note></measure>
    <measure number="5"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="6"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="7"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="8"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="9"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="10"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
  </part>
  <part id="P5">
    <measure number="1"><attributes><divisions>64</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>none</sign></clef></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>256</duration><voice>1</voice><type>whole</type></note></measure>
    <measure number="2"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="3"><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
    <measure number="4"><note><rest measure="yes"/><duration>224</duration><voice>1</voice></note></measure>
    <measure number="5"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="6"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="7"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="8"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="9"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
    <measure number="10"><note><rest measure="yes"/><duration>640</duration><voice>1</voice></note></measure>
  </part>
</score-partwise>"#;

    let h1 = staff_headers(xml_abcehi).unwrap();
    let e1 = bekern_events(xml_abcehi).unwrap();
    let (toks_v4_1, _) = to_bekern_v4(&e1, &h1).unwrap();
    for t in &toks_v4_1 {
        if v4_set.contains(t.as_str()) {
            seen_v4.insert(t.clone());
        }
    }
    let dec1 = decode_bekern_unmerged(&toks_v4_1.join(" ")).expect("decode abcehi v4");
    let (sc1, mut l1) = parse_score(&dec1).expect("parse abcehi v4");
    let xml1 = to_musicxml(&sc1, &mut l1);
    let iss1 = validate_musicxml(&xml1);
    assert!(!has_errors(&iss1), "abcehi v4 MusicXML errors: {iss1:?}");
    assert!(xml1.contains("<time symbol=\"common\">"));
    assert!(xml1.contains("<time symbol=\"cut\">"));
    assert!(xml1.contains("<senza-misura/>"));
    assert!(xml1.contains("<beats>3+2+2</beats>"));
    assert!(xml1.contains("<part-group type=\"stop\" number=\"1\"/>"));
    assert!(
        xml1.contains("<note print-object=\"no\" print-spacing=\"yes\">\n        <rest/>"),
        "expected MusicXML 3.1 note-level print-object=\"no\" hidden rest"
    );
    assert!(xml1.contains("<ending number=\"3\" type=\"start\"/>"));
    assert!(xml1.contains("<ending number=\"4\" type=\"start\"/>"));
    assert!(xml1.contains("<ending number=\"3\" type=\"stop\"/>"));
    assert!(xml1.contains("<ending number=\"4\" type=\"discontinue\"/>"));
    assert!(xml1.contains("niente=\"yes\""));
    assert!(xml1.contains("<dashes type=\"start\"/>"));
    assert!(xml1.contains("<pedal type=\"start\" line=\"yes\" sign=\"no\"/>"));
    assert!(xml1.contains("<words>D.C. al Fine</words>"));
    assert!(xml1.contains("<words>To Coda</words>"));
    assert!(xml1.contains("<slash type=\"start\" use-stems=\"yes\"/>"));
    assert!(xml1.contains("<beat-repeat type=\"start\" slashes=\"1\"/>"));
    assert!(xml1.contains("<measure-repeat type=\"start\">3</measure-repeat>"));

    // v3 backwards compatibility on `xml_abcehi` (replace 5/2 with 4/4 for v3 closed time table? No, to_bekern_full doesn't reject 5/2, it emits time-5-2):
    let (toks_v3_1, _) = to_bekern_full(&e1, &h1).unwrap();
    for t in &toks_v3_1 {
        assert!(
            !v4_set.contains(t.as_str()),
            "to_bekern_full leaked v4 token {t:?} in: {}",
            toks_v3_1.join(" ")
        );
    }

    // Fixture 2: Categories D, F, G, J (noteheads, accidentals, stems, 256th/longa,
    // articulations/jazz, ornaments/tremolos/slides/ties/fermatas, technical, damp, tunings)
    let xml_dfgj = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Lead</part-name></score-part>
    <score-part id="P2"><part-name>Bass4</part-name></score-part>
    <score-part id="P3"><part-name>Bass5</part-name></score-part>
    <score-part id="P4"><part-name>DropD</part-name></score-part>
    <score-part id="P5"><part-name>Uke</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>64</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>1</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><damp/></direction-type></direction>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>1024</duration><voice>1</voice><type>long</type>
        <stem>none</stem>
        <notehead parentheses="yes" filled="yes">slashed</notehead>
        <notations>
          <articulations><detached-legato/><spiccato/><scoop/><plop/><doit/><falloff/><breath-mark>tick</breath-mark></articulations>
          <ornaments><shake/><tremolo type="unmeasured">0</tremolo><delayed-turn/><schleifer/></ornaments>
          <technical><flip/><smear/><brass-bend/><stopped/><open/><half-muted/><snap-pizzicato/><thumb-position/><open-string/><fingering>0</fingering><heel/><toe/><double-tongue/><triple-tongue/><arrow><arrow-direction>down</arrow-direction></arrow><pluck>p</pluck><hammer-on number="1" type="start">H</hammer-on><pull-off number="1" type="start">P</pull-off></technical>
          <fermata type="inverted"/>
          <non-arpeggiate type="top"/>
          <slide type="start"/>
          <tied type="let-ring"/>
          <slur type="start" number="1" line-type="dashed"/>
        </notations>
      </note>
    </measure>
    <measure number="2">
      <attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction placement="above"><direction-type><damp-all/></direction-type></direction>
      <note>
        <pitch><step>F</step><alter>1</alter><octave>4</octave></pitch>
        <duration>1</duration><voice>1</voice><type>256th</type>
        <accidental bracket="yes">natural-sharp</accidental>
        <notehead filled="no">circled</notehead>
        <notations>
          <ornaments><tremolo type="single">4</tremolo><delayed-inverted-turn/></ornaments>
          <technical><arrow><arrow-direction>up</arrow-direction></arrow><pluck>i</pluck><hammer-on number="1" type="stop"/><pull-off number="1" type="stop"/></technical>
          <fermata>angled</fermata>
          <non-arpeggiate type="bottom"/>
          <slide type="stop"/>
          <tied type="start" line-type="dashed"/>
          <slur type="stop" number="1"/>
        </notations>
      </note>
      <note>
        <pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch>
        <duration>1</duration><voice>1</voice><type>256th</type>
        <accidental>natural-flat</accidental>
        <notehead>cross</notehead>
        <notations><technical><pluck>m</pluck></technical><fermata>square</fermata><tied type="stop"/></notations>
      </note>
      <note><rest/><duration>2</duration><voice>1</voice><type>128th</type></note>
      <note><rest/><duration>4</duration><voice>1</voice><type>64th</type></note>
      <note><rest/><duration>8</duration><voice>1</voice><type>32nd</type></note>
      <note><rest/><duration>16</duration><voice>1</voice><type>16th</type></note>
      <note><rest/><duration>32</duration><voice>1</voice><type>eighth</type></note>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>64</duration><voice>1</voice><type>quarter</type>
        <notehead>inverted triangle</notehead>
        <notations><technical><pluck>a</pluck></technical></notations>
      </note>
      <note>
        <pitch><step>D</step><octave>5</octave></pitch>
        <duration>64</duration><voice>1</voice><type>quarter</type>
        <notehead>cluster</notehead>
      </note>
      <note>
        <pitch><step>E</step><octave>5</octave></pitch>
        <duration>64</duration><voice>1</voice><type>quarter</type>
        <notehead>none</notehead>
      </note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>64</divisions><time><beats>4</beats><beat-type>1</beat-type></time><clef><sign>TAB</sign><line>5</line></clef>
        <staff-details><staff-lines>4</staff-lines>
          <staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>1</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>1</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <note><pitch><step>E</step><octave>1</octave></pitch><duration>1024</duration><voice>1</voice><type>long</type><notations><technical><string>4</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2"><attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
  </part>
  <part id="P3">
    <measure number="1">
      <attributes>
        <divisions>64</divisions><time><beats>4</beats><beat-type>1</beat-type></time><clef><sign>TAB</sign><line>5</line></clef>
        <staff-details><staff-lines>5</staff-lines>
          <staff-tuning line="1"><tuning-step>B</tuning-step><tuning-octave>0</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>E</tuning-step><tuning-octave>1</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>A</tuning-step><tuning-octave>1</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>D</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>G</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <note><pitch><step>B</step><octave>0</octave></pitch><duration>1024</duration><voice>1</voice><type>long</type><notations><technical><string>5</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2"><attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
  </part>
  <part id="P4">
    <measure number="1">
      <attributes>
        <divisions>64</divisions><time><beats>4</beats><beat-type>1</beat-type></time><clef><sign>TAB</sign><line>5</line></clef>
        <staff-details><staff-lines>6</staff-lines>
          <staff-tuning line="1"><tuning-step>D</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <note><pitch><step>D</step><octave>2</octave></pitch><duration>1024</duration><voice>1</voice><type>long</type><notations><technical><string>6</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2"><attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
  </part>
  <part id="P5">
    <measure number="1">
      <attributes>
        <divisions>64</divisions><time><beats>4</beats><beat-type>1</beat-type></time><clef><sign>TAB</sign><line>5</line></clef>
        <staff-details><staff-lines>4</staff-lines>
          <staff-tuning line="1"><tuning-step>G</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>C</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>A</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1024</duration><voice>1</voice><type>long</type><notations><technical><string>4</string><fret>0</fret></technical></notations></note>
    </measure>
    <measure number="2"><attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes><note><rest measure="yes"/><duration>256</duration><voice>1</voice></note></measure>
  </part>
</score-partwise>"#;

    let h2 = staff_headers(xml_dfgj).unwrap();
    let e2 = bekern_events(xml_dfgj).unwrap();
    let (toks_v4_2, _) = to_bekern_v4(&e2, &h2).unwrap();
    for t in &toks_v4_2 {
        if v4_set.contains(t.as_str()) {
            seen_v4.insert(t.clone());
        }
    }
    let dec2 = decode_bekern_unmerged(&toks_v4_2.join(" ")).expect("decode dfgj v4");
    let (sc2, mut l2) = parse_score(&dec2).expect("parse dfgj v4");
    let xml2 = to_musicxml(&sc2, &mut l2);
    let iss2 = validate_musicxml(&xml2);
    assert!(!has_errors(&iss2), "dfgj v4 MusicXML errors: {iss2:?}");
    assert!(xml2.contains("<type>long</type>"));
    assert!(xml2.contains("<type>256th</type>"));
    assert!(xml2.contains("parentheses=\"yes\""));
    assert!(xml2.contains("filled=\"yes\""));
    assert!(xml2.contains("filled=\"no\""));
    assert!(xml2.contains("<accidental bracket=\"yes\">natural-sharp</accidental>"));
    assert!(xml2.contains("<accidental>natural-flat</accidental>"));
    assert!(xml2.contains("<stem>none</stem>"));
    assert!(xml2.contains("<detached-legato/>"));
    assert!(xml2.contains("<spiccato/>"));
    assert!(xml2.contains("<scoop/>"));
    assert!(xml2.contains("<plop/>"));
    assert!(xml2.contains("<doit/>"));
    assert!(xml2.contains("<falloff/>"));
    assert!(xml2.contains("<breath-mark>tick</breath-mark>"));
    assert!(xml2.contains("<shake/>"));
    assert!(xml2.contains("<tremolo type=\"unmeasured\">0</tremolo>"));
    assert!(xml2.contains("<tremolo type=\"single\">4</tremolo>"));
    assert!(xml2.contains("<delayed-turn/>"));
    assert!(xml2.contains("<delayed-inverted-turn/>"));
    assert!(xml2.contains("<schleifer/>"));
    assert!(xml2.contains("<fermata type=\"inverted\"/>"));
    assert!(xml2.contains("<fermata>angled</fermata>"));
    assert!(xml2.contains("<fermata>square</fermata>"));
    assert!(xml2.contains("<non-arpeggiate type=\"top\"/>"));
    assert!(xml2.contains("<non-arpeggiate type=\"bottom\"/>"));
    assert!(xml2.contains("<slide type=\"start\"/>"));
    assert!(xml2.contains("<slide type=\"stop\"/>"));
    assert!(xml2.contains("<tied type=\"let-ring\"/>"));
    assert!(xml2.contains("line-type=\"dashed\""));
    assert!(xml2.contains("<damp/>"));
    assert!(xml2.contains("<damp-all/>"));
    assert!(xml2.contains("<fingering>0</fingering>"));
    assert!(xml2.contains("<stopped/>"));
    assert!(xml2.contains("<open/>"));
    assert!(xml2.contains("<half-muted/>"));
    assert!(xml2.contains("<snap-pizzicato/>"));
    assert!(xml2.contains("<thumb-position/>"));
    assert!(xml2.contains("<open-string/>"));
    assert!(xml2.contains("<heel/>"));
    assert!(xml2.contains("<toe/>"));
    assert!(xml2.contains("<double-tongue/>"));
    assert!(xml2.contains("<triple-tongue/>"));
    assert!(xml2.contains("<arrow><arrow-direction>down</arrow-direction></arrow>"));
    assert!(xml2.contains("<arrow><arrow-direction>up</arrow-direction></arrow>"));
    assert!(xml2.contains("<pluck>p</pluck>"));
    assert!(xml2.contains("<pluck>i</pluck>"));
    assert!(xml2.contains("<pluck>m</pluck>"));
    assert!(xml2.contains("<pluck>a</pluck>"));
    assert!(xml2.contains("<hammer-on number=\"1\" type=\"start\">H</hammer-on>"));
    assert!(xml2.contains("<pull-off number=\"1\" type=\"stop\"/>"));

    // Verify ALL 117 PHASE6_V4_TOKENS were emitted by `to_bekern_v4`:
    let missing: Vec<&&str> = PHASE6_V4_TOKENS
        .iter()
        .filter(|t| !seen_v4.contains(**t))
        .collect();
    assert!(
        missing.is_empty(),
        "missing PHASE6_V4_TOKENS in to_bekern_v4 round-trip: {missing:?}"
    );

    // v3 backwards compatibility on `xml_dfgj` (excluding longa/256th durations which fail closed in v3):
    let xml_v3_compat = xml_dfgj
        .replace(
            "<duration>1024</duration><voice>1</voice><type>long</type>",
            "<duration>256</duration><voice>1</voice><type>whole</type>",
        )
        .replace(
            "<duration>1</duration><voice>1</voice><type>256th</type>",
            "<duration>8</duration><voice>1</voice><type>32nd</type>",
        )
        .replace(
            "<duration>63</duration><voice>1</voice><type>eighth</type><dot/><dot/><dot/>",
            "<duration>56</duration><voice>1</voice><type>eighth</type><dot/><dot/>",
        )
        .replace(
            "<beats>4</beats><beat-type>1</beat-type>",
            "<beats>4</beats><beat-type>4</beat-type>",
        );
    let h3 = staff_headers(&xml_v3_compat).unwrap();
    let e3 = bekern_events(&xml_v3_compat).unwrap();
    let (toks_v3_2, _) = to_bekern_full(&e3, &h3).unwrap();
    for t in &toks_v3_2 {
        assert!(
            !v4_set.contains(t.as_str()),
            "to_bekern_full leaked v4 token {t:?} in: {}",
            toks_v3_2.join(" ")
        );
    }
}

#[test]
fn bekern_v4_bonus_4_bug_fixes() {
    use mscz::{mscx_import::import_mscx, to_mscx};

    // Bug fix 1: `to_mscx` emits `art-soft-accent`, `breath`, `breath-tick`, `caesura` (no silent drop).
    let stream1 = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
        voice-1 quarter C 4 art-soft-accent breath quarter D 4 breath-tick quarter E 4 caesura quarter F 4 bar";
    let inp1 = decode_bekern_unmerged(stream1).expect("decode bugfix 1");
    let (sc1, mut l1) = parse_score(&inp1).expect("parse bugfix 1");
    let mscx1 = to_mscx(&sc1, &mut l1);
    assert!(
        mscx1.contains("<subtype>articSoftAccentAbove</subtype>"),
        "missing soft-accent in mscx:\n{mscx1}"
    );
    assert!(
        mscx1.contains("<symbol>breathMarkComma</symbol>"),
        "missing breath in mscx:\n{mscx1}"
    );
    assert!(
        mscx1.contains("<symbol>breathMarkTick</symbol>"),
        "missing breath-tick in mscx:\n{mscx1}"
    );
    assert!(
        mscx1.contains("<symbol>caesura</symbol>"),
        "missing caesura in mscx:\n{mscx1}"
    );

    // Bug fix 2: `to_musicxml` emits `<pedal type="sostenuto"/>` + `<pedal type="stop" sostenuto="yes"/>` (never `type="sost"`).
    let stream2 = "<schema:full> <part> <staff-def> clef-G-2 key+0 time-4-4 \
        voice-1 pedal-sost-open half C 4 pedal-sost-close half D 4 bar";
    let inp2 = decode_bekern_unmerged(stream2).expect("decode bugfix 2");
    let (sc2, mut l2) = parse_score(&inp2).expect("parse bugfix 2");
    let xml2 = to_musicxml(&sc2, &mut l2);
    assert!(
        xml2.contains("<pedal type=\"sostenuto\"/>"),
        "missing sostenuto start:\n{xml2}"
    );
    assert!(
        xml2.contains("<pedal type=\"stop\" sostenuto=\"yes\"/>"),
        "missing sostenuto stop:\n{xml2}"
    );
    assert!(
        !xml2.contains("type=\"sost\""),
        "invalid type=\"sost\" emitted:\n{xml2}"
    );

    // Bug fix 3: `import_mscx` maps `Marcato` to `"marcato"` (not `"accent"`).
    let mscx3 = r#"<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.00">
  <Score>
    <Part>
      <Staff id="1"><Clef><concertClefType>G</concertClefType></Clef></Staff>
      <trackName>Flute</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <Chord>
            <durationType>whole</durationType>
            <Articulation><subtype>articMarcatoAbove</subtype></Articulation>
            <Note><pitch>72</pitch><tpc>14</tpc></Note>
          </Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>"#;
    let imp3 = import_mscx(mscx3).expect("import_mscx marcato");
    let note3 = &imp3.parts[0].notes[0];
    assert!(
        note3.articulations.iter().any(|a| a == "marcato"),
        "expected marcato articulation, got: {:?}",
        note3.articulations
    );
    assert!(
        !note3.articulations.iter().any(|a| a == "accent"),
        "marcato must not map to accent: {:?}",
        note3.articulations
    );

    // Bug fix 4: `musicxml_import::parse_barline` reads `<segno/>` and `<coda/>` inside `<barline>`.
    let xml4 = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <barline location="left"><segno/></barline>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
      <barline location="right"><coda/></barline>
    </measure>
  </part>
</score-partwise>"#;
    let h4 = staff_headers(xml4).unwrap();
    let e4 = bekern_events(xml4).unwrap();
    let (toks4, _) = to_bekern_full(&e4, &h4).unwrap();
    let s4 = toks4.join(" ");
    assert!(s4.contains("Segno"), "missing Segno from barline in: {s4}");
    assert!(s4.contains("Coda"), "missing Coda from barline in: {s4}");
}

#[test]
fn bekern_v4_sys_header_and_stitch_compat() {
    use mscz::bekern::stitch_pages_bekern;

    let sys_stream = "<schema:full> <group> bracket <part> <staff-def> lines-5 clef-G-2 key+0 time-common <group-stop> \
        <part> <staff-def> lines-4 tuning-bass-4 clef-T-5 key+0 time-common \
        voice-1 whole C 5 <staff> voice-1 whole E 1 str-4 fret-0 bar \
        <sys> <group> bracket <part> <staff-def> lines-5 clef-G-2 key+0 time-open 3 time-plus 2 time-slash 8 time-close <group-stop> \
        <part> <staff-def> lines-4 tuning-bass-4 clef-T-5 key+0 time-open 3 time-plus 2 time-slash 8 time-close \
        voice-1 half C 5 eighth D 5 <staff> voice-1 half E 1 str-4 fret-0 eighth E 1 str-4 fret-0 bar";
    let dec = decode_bekern_unmerged(sys_stream).expect("decode sys v4 stream");
    let (sc, mut losses) = parse_score(&dec).expect("parse sys v4 score");
    let xml = to_musicxml(&sc, &mut losses);
    let issues = validate_musicxml(&xml);
    assert!(!has_errors(&issues), "sys v4 MusicXML errors: {issues:?}");
    assert!(xml.contains("<time symbol=\"common\">"));
    assert!(xml.contains("<beats>3+2</beats>"));
    assert!(xml.contains("<part-group type=\"stop\" number=\"1\"/>"));

    let p1 = "<schema:full> <group> bracket <part> <staff-def> lines-5 clef-G-2 key+0 time-open 3 time-plus 2 time-slash 8 time-close <group-stop> voice-1 half C 5 eighth D 5 bar";
    let p2 = "<schema:full> voice-1 half E 5 eighth F 5 bar-light-heavy";
    let stitched = stitch_pages_bekern(&[p1, p2]);
    assert!(
        stitched.contains("time-open 3 time-plus 2 time-slash 8 time-close"),
        "stitch dropped time-open: {stitched}"
    );
    assert!(
        stitched.contains("<group-stop>"),
        "stitch dropped <group-stop>: {stitched}"
    );
}

#[test]
fn ms4_combined_articulations_decompose_without_dropping_second_mark() {
    use mscz::mscx_import::import_mscx;

    let mscx = r#"<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Division>480</Division>
    <Part>
      <Staff id="1"><Clef><concertClefType>G</concertClefType></Clef></Staff>
      <trackName>Violin</trackName>
    </Part>
    <Staff id="1">
      <Measure>
        <voice>
          <TimeSig><sigN>4</sigN><sigD>4</sigD></TimeSig>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articAccentStaccatoAbove</subtype></Articulation>
            <Note><pitch>72</pitch><tpc>14</tpc></Note>
          </Chord>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articAccentStaccatoBelow</subtype></Articulation>
            <Note><pitch>74</pitch><tpc>16</tpc></Note>
          </Chord>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articMarcatoStaccatoAbove</subtype></Articulation>
            <Note><pitch>76</pitch><tpc>18</tpc></Note>
          </Chord>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articMarcatoStaccatoBelow</subtype></Articulation>
            <Note><pitch>77</pitch><tpc>13</tpc></Note>
          </Chord>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articMarcatoTenutoAbove</subtype></Articulation>
            <Note><pitch>79</pitch><tpc>15</tpc></Note>
          </Chord>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articMarcatoTenutoBelow</subtype></Articulation>
            <Note><pitch>81</pitch><tpc>17</tpc></Note>
          </Chord>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articTenutoAccentAbove</subtype></Articulation>
            <Note><pitch>83</pitch><tpc>19</tpc></Note>
          </Chord>
          <Chord>
            <durationType>eighth</durationType>
            <Articulation><subtype>articTenutoAccentBelow</subtype></Articulation>
            <Note><pitch>84</pitch><tpc>14</tpc></Note>
          </Chord>
        </voice>
      </Measure>
    </Staff>
  </Score>
</museScore>"#;

    let imported = import_mscx(mscx).expect("import combined MS4 articulations");
    let notes = &imported.parts[0].notes;
    assert_eq!(notes.len(), 8);
    assert_eq!(notes[0].articulations, vec!["accent", "stacc"]);
    assert_eq!(notes[1].articulations, vec!["accent", "stacc"]);
    assert_eq!(notes[2].articulations, vec!["marcato", "stacc"]);
    assert_eq!(notes[3].articulations, vec!["marcato", "stacc"]);
    assert_eq!(notes[4].articulations, vec!["marcato", "tenuto"]);
    assert_eq!(notes[5].articulations, vec!["marcato", "tenuto"]);
    assert_eq!(notes[6].articulations, vec!["tenuto", "accent"]);
    assert_eq!(notes[7].articulations, vec!["tenuto", "accent"]);
}

#[test]
fn bekern_v4_p0_p1_extended_roundtrip_and_v3_zero_leak() {
    let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <part-group type="start" number="1"><group-symbol>square</group-symbol></part-group>
    <score-part id="P1"><part-name>Flute</part-name></score-part>
    <score-part id="P2"><part-name>Guitar</part-name></score-part>
    <part-group type="stop" number="1"/>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths><cancel>0</cancel><key-step>B</key-step><key-alter>-1</key-alter><key-step>F</key-step><key-alter>1</key-alter></key>
        <time><beats>2</beats><beat-type>4</beat-type><beats>3</beats><beat-type>8</beat-type></time>
        <clef size="cue"><sign>G</sign><line>2</line></clef>
        <staff-divide type="up"/>
      </attributes>
      <direction placement="above"><direction-type><rehearsal enclosure="square">A</rehearsal></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="crescendo" line-type="dashed"/></direction-type></direction>
      <direction placement="above"><direction-type><principal-voice type="start" symbol="Hauptstimme"/></direction-type></direction>
      <direction placement="above"><direction-type><bracket type="start" line-end="up"/></direction-type></direction>
      <direction placement="above"><direction-type><metronome><metronome-note><metronome-type>quarter</metronome-type><metronome-dot/></metronome-note><metronome-relation>equals</metronome-relation><metronome-note><metronome-type>half</metronome-type></metronome-note></metronome></direction-type></direction>
      <note><pitch><step>C</step><alter>1</alter><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><accidental editorial="yes">sharp-up</accidental><stem>sprechgesang</stem><notations><slur type="start" number="1" line-type="dotted"/><tied type="start" line-type="dotted"/><ornaments><tremolo type="start">2</tremolo><accidental-mark placement="above">sharp</accidental-mark></ornaments><technical><harmonic><natural/></harmonic><harmon-mute><harmon-closed>half</harmon-closed></harmon-mute><fingering substitution="yes">2</fingering></technical></notations></note>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><notations><slur type="stop" number="1"/><ornaments><tremolo type="stop">2</tremolo></ornaments></notations></note>
      <barline location="middle"><bar-style>dashed</bar-style></barline>
      <direction placement="below"><direction-type><wedge type="stop"/></direction-type></direction>
      <direction placement="below"><direction-type><wedge type="diminuendo" line-type="dotted"/></direction-type></direction>
      <direction placement="above"><direction-type><principal-voice type="stop" symbol="none"/></direction-type></direction>
      <direction placement="above"><direction-type><bracket type="stop" line-end="up"/></direction-type></direction>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type><beam number="1" fan="accel">begin</beam></note>
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>16th</type><beam number="1">continue</beam><beam number="2">begin</beam></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>eighth</type><beam number="1" fan="rit">end</beam></note>
      <note><rest><display-step>G</display-step><display-octave>4</display-octave></rest><duration>2</duration><voice>1</voice><type>eighth</type></note>
      <note><grace steal-time-previous="50"/><pitch><step>A</step><octave>5</octave></pitch><voice>1</voice><type>eighth</type></note>
      <direction placement="below"><direction-type><wedge type="stop"/></direction-type></direction>
    </measure>
    <measure number="2">
      <attributes>
        <time symbol="single-number"><beats>3</beats><beat-type>4</beat-type></time>
        <measure-style><measure-repeat type="start">1</measure-repeat></measure-style>
      </attributes>
      <barline location="left"><ending number="1,2" type="start"/></barline>
      <direction placement="above"><direction-type><rehearsal enclosure="circle">B</rehearsal></direction-type></direction>
      <direction placement="below"><direction-type><harp-pedals>
        <pedal-tuning><pedal-step>D</pedal-step><pedal-alter>-1</pedal-alter></pedal-tuning>
        <pedal-tuning><pedal-step>C</pedal-step><pedal-alter>0</pedal-alter></pedal-tuning>
        <pedal-tuning><pedal-step>B</pedal-step><pedal-alter>0</pedal-alter></pedal-tuning>
        <pedal-tuning><pedal-step>E</pedal-step><pedal-alter>0</pedal-alter></pedal-tuning>
        <pedal-tuning><pedal-step>F</pedal-step><pedal-alter>1</pedal-alter></pedal-tuning>
        <pedal-tuning><pedal-step>G</pedal-step><pedal-alter>0</pedal-alter></pedal-tuning>
        <pedal-tuning><pedal-step>A</pedal-step><pedal-alter>-1</pedal-alter></pedal-tuning>
      </harp-pedals></direction-type></direction>
      <note><rest measure="yes"/><duration>12</duration><voice>1</voice></note>
      <barline location="right"><ending number="1,2" type="stop"/><repeat direction="backward" times="3"/></barline>
    </measure>
    <measure number="3">
      <attributes>
        <time><beats>8</beats><beat-type>1</beat-type></time>
        <measure-style><measure-repeat type="stop"/></measure-style>
      </attributes>
      <barline location="left"><ending number="5" type="start"/></barline>
      <direction placement="above"><direction-type><rehearsal enclosure="bracket">C</rehearsal></direction-type></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>128</duration><voice>1</voice><type>maxima</type></note>
      <barline location="right"><ending number="5" type="discontinue"/></barline>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>2</beats><beat-type>4</beat-type><beats>3</beats><beat-type>8</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <harmony><frame><frame-strings>6</frame-strings><frame-frets>4</frame-frets><first-fret>1</first-fret><frame-note><string>5</string><fret>3</fret></frame-note><frame-note><string>4</string><fret>2</fret></frame-note><frame-note><string>3</string><fret>0</fret></frame-note><frame-note><string>2</string><fret>1</fret></frame-note><frame-note><string>1</string><fret>0</fret></frame-note></frame></harmony>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>14</duration><voice>1</voice><type>half</type><dot/><dot/><notations><technical><harmonic><artificial/></harmonic><bend><bend-alter>2</bend-alter><pre-bend/><release/></bend></technical></notations></note>
    </measure>
    <measure number="2">
      <attributes><time symbol="single-number"><beats>3</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
    <measure number="3">
      <attributes><time><beats>8</beats><beat-type>1</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>128</duration><voice>1</voice><type>maxima</type></note>
    </measure>
  </part>
</score-partwise>"#;

    let headers = staff_headers(xml).expect("staff_headers");
    let events = bekern_events(xml).expect("bekern_events");

    // 1. V4 tokenization must preserve all P0/P1 constructs.
    let (v4_toks, _) =
        to_bekern_with_dialect(&events, &headers, BekernDialect::FullV4).expect("to_bekern_v4");
    let v4_str = v4_toks.join(" ");
    for needle in [
        "<group> square",
        "key-cancel",
        "key-custom-open B a-1 F a1 key-custom-close",
        "time-open 2 time-slash 4 time-plus 3 time-slash 8 time-close",
        "clef-cue",
        "staff-div-up",
        "reh-box",
        "reh-circle",
        "reh-bracket",
        "hairpin-dashed",
        "hairpin-dotted",
        "pvoice-H",
        "pvoice-stop",
        "bracket-open-up",
        "bracket-close-up",
        "<tempo-eq> quarter dot eq-equals half </tempo-eq>",
        "<harp-pedal> harp-flat harp-nat harp-nat harp-nat harp-sharp harp-nat harp-flat",
        "<fret-grid> fg-first 1 fg-mute fg-dot 3 fg-dot 2 fg-open fg-dot 1 fg-open </fret-grid>",
        "<bar-mid> bar-dashed",
        "a1-up",
        "acc-edit",
        "stem-sprech",
        "slur-dotted",
        "tie-dotted",
        "tremolo-2n-2",
        "orn-acc-up-#",
        "harm-natural",
        "harm-artificial",
        "tech-harmon-half",
        "fing-sub",
        "beam-feather-accel",
        "beam-feather-rit",
        "beam-break-1",
        "rest eighth G 4",
        "grace-after",
        "time-single",
        "mrep-1",
        "mrep-stop",
        "volta-open 1 volta-comma 2 volta-close",
        "volta-5",
        "rep-count 3",
        "maxima",
        "bend-full",
        "bend-pre",
        "bend-release",
    ] {
        assert!(
            v4_str.contains(needle),
            "v4 stream missing `{needle}`:\n{v4_str}"
        );
    }

    // 2. Full round-trip: v4 -> decode_bekern_unmerged -> parse_score -> to_musicxml -> validate_musicxml
    let dec = decode_bekern_unmerged(&v4_str).expect("decode_bekern_unmerged v4");
    let (sc, mut losses) = parse_score(&dec).expect("parse_score v4");
    let out_xml = to_musicxml(&sc, &mut losses);
    let issues = validate_musicxml(&out_xml);
    assert!(
        !has_errors(&issues),
        "round-trip MusicXML validation errors: {issues:?}\n{out_xml}"
    );
    for xml_needle in [
        "<group-symbol>square</group-symbol>",
        "<beats>2</beats><beat-type>4</beat-type><beats>3</beats><beat-type>8</beat-type>",
        "<time symbol=\"single-number\"><beats>3</beats><beat-type>4</beat-type></time>",
        "<rehearsal enclosure=\"square\">A</rehearsal>",
        "<rehearsal enclosure=\"circle\">B</rehearsal>",
        "<rehearsal enclosure=\"bracket\">C</rehearsal>",
        "<barline location=\"middle\"><bar-style>dashed</bar-style></barline>",
        "<ending number=\"1,2\" type=\"start\"/>",
        "<ending number=\"5\" type=\"start\"/>",
        "<measure-repeat type=\"stop\"/>",
        "<type>maxima</type>",
        "<rest><display-step>G</display-step><display-octave>4</display-octave></rest>",
        "<accidental editorial=\"yes\">sharp-up</accidental>",
        "<stem>up</stem>",
        "line-type=\"dotted\"",
        "line-type=\"dashed\"",
        "<tremolo type=\"start\">2</tremolo>",
        "<accidental-mark placement=\"above\">sharp</accidental-mark>",
        "<harmonic><natural/></harmonic>",
        "<harmonic><artificial/></harmonic>",
        "<harmon-mute><harmon-closed>half</harmon-closed></harmon-mute>",
        "<fingering substitution=\"yes\"/>",
        "fan=\"accel\"",
        "<beam number=\"2\">begin</beam>",
        "<grace steal-time-previous=\"50\"/>",
        "<harp-pedals>",
        "<frame>",
        "<metronome-note>",
        "<principal-voice type=\"start\" symbol=\"Hauptstimme\"/>",
        "<bracket type=\"start\" line-end=\"up\"/>",
        "<staff-divide type=\"up\"/>",
        "<cancel>0</cancel>",
        "<key-step>B</key-step><key-alter>-1</key-alter>",
        "<bend><bend-alter>2</bend-alter><pre-bend/><release/></bend>",
    ] {
        assert!(
            out_xml.contains(xml_needle),
            "round-trip MusicXML missing `{xml_needle}`:\n{out_xml}"
        );
    }

    // 3. `to_bekern_full` (`v3` 760-vocab) zero-leak test:
    // (a) `maxima` (32 beats) must be rejected by v3 rather than leaking `maxima`.
    assert!(
        to_bekern_full(&events, &headers).is_err(),
        "v3 must reject `maxima` duration instead of emitting v4-only `maxima`"
    );
    // (b) Clamp >=16-beat notes to `breve` (8 beats) and verify zero v4 tokens leak on all other events.
    let mut v3_events = events.clone();
    for ev in &mut v3_events {
        if ev.dur_beats >= 16.0 {
            ev.dur_beats = 8.0;
        }
    }
    let (v3_toks, _) = to_bekern_full(&v3_events, &headers).expect("to_bekern_full zero-leak");
    let v3_str = v3_toks.join(" ");
    for v4_only in [
        "square",
        "key-cancel",
        "key-custom-open",
        "clef-cue",
        "staff-div-up",
        "reh-box",
        "reh-circle",
        "reh-bracket",
        "hairpin-dashed",
        "hairpin-dotted",
        "pvoice-H",
        "pvoice-stop",
        "bracket-open-up",
        "<tempo-eq>",
        "<harp-pedal>",
        "<fret-grid>",
        "<bar-mid>",
        "a1-up",
        "acc-edit",
        "stem-sprech",
        "slur-dotted",
        "tie-dotted",
        "tremolo-2n-2",
        "orn-acc-up-#",
        "harm-natural",
        "harm-artificial",
        "tech-harmon-half",
        "fing-sub",
        "beam-feather-accel",
        "beam-break-1",
        "grace-after",
        "time-single",
        "mrep-stop",
        "volta-open",
        "volta-5",
        "rep-count",
        "maxima",
        "bend-full",
        "bend-pre",
        "bend-release",
    ] {
        assert!(
            !v3_toks.iter().any(|t| t == v4_only),
            "v3 zero-leak violation: found `{v4_only}` in:\n{v3_str}"
        );
    }
}
