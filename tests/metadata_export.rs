use mscz::{
    has_errors, mscx_import::import_mscx, musicxml_import::score_input_from_musicxml,
    pack_mscz_bytes, parse_score, read_mscz, to_mscx, to_musicxml, to_musicxml_version,
    validate_mscz, validate_musicxml, LossTable, MusicXmlVersion, ScoreBuilder, ScoreInput,
};

#[test]
fn score_input_json_backwards_compatibility_and_full_metadata() {
    let legacy_json = r#"{
        "title": "Legacy Piece",
        "composer": "Anon",
        "notes": [
            { "pitch": "C4", "onset": 0.0, "dur": 4.0 }
        ]
    }"#;
    let legacy: ScoreInput = serde_json::from_str(legacy_json).expect("legacy JSON parses");
    assert_eq!(legacy.title.as_deref(), Some("Legacy Piece"));
    assert_eq!(legacy.composer.as_deref(), Some("Anon"));
    assert_eq!(legacy.subtitle, None);
    assert_eq!(legacy.lyricist, None);
    assert_eq!(legacy.arranger, None);
    assert_eq!(legacy.copyright, None);
    assert_eq!(legacy.page_number, None);

    let reserialized = serde_json::to_string(&legacy).expect("serialize legacy");
    assert!(!reserialized.contains("subtitle"));
    assert!(!reserialized.contains("lyricist"));
    assert!(!reserialized.contains("arranger"));
    assert!(!reserialized.contains("copyright"));
    assert!(!reserialized.contains("page_number"));

    let full_json = r#"{
        "title": "Evening Hymn",
        "subtitle": "Op. 4, No. 2",
        "composer": "C. Composer",
        "lyricist": "L. Poet",
        "arranger": "A. Arranger",
        "copyright": "© 2026 Public Domain",
        "page_number": "3",
        "notes": [
            { "pitch": "G4", "onset": 0.0, "dur": 4.0 }
        ]
    }"#;
    let full: ScoreInput = serde_json::from_str(full_json).expect("full JSON parses");
    assert_eq!(full.subtitle.as_deref(), Some("Op. 4, No. 2"));
    assert_eq!(full.lyricist.as_deref(), Some("L. Poet"));
    assert_eq!(full.arranger.as_deref(), Some("A. Arranger"));
    assert_eq!(full.copyright.as_deref(), Some("© 2026 Public Domain"));
    assert_eq!(full.page_number.as_deref(), Some("3"));
}

#[test]
fn full_metadata_exports_cleanly_in_musicxml_31_40_and_mscx_mscz() {
    let (score, mut losses) = ScoreBuilder::new("Frühlingslied & <Dawn>")
        .subtitle("Op. 10, No. 1 \"Spring's Awakening\"")
        .composer("F. Mendelssohn & Co.")
        .lyricist("H. Heine <poet>")
        .arranger("G. Arranger")
        .copyright("© 1844 / CC0 'Public Domain'")
        .page_number("12")
        .part("Piano", |p| p.note("C4", 0.0, 4.0))
        .build()
        .expect("build score with metadata");

    for version in [MusicXmlVersion::V31, MusicXmlVersion::V40] {
        let mut l = LossTable::default();
        let xml = to_musicxml_version(&score, version, &mut l);
        let issues = validate_musicxml(&xml);
        assert!(
            !has_errors(&issues),
            "MusicXML {version:?} validation failed: {issues:?}\n{xml}"
        );

        assert!(
            xml.contains("<work><work-title>Frühlingslied &amp; &lt;Dawn&gt;</work-title></work>")
        );
        assert!(xml.contains("<movement-title>Frühlingslied &amp; &lt;Dawn&gt;</movement-title>"));
        assert!(xml.contains("<creator type=\"composer\">F. Mendelssohn &amp; Co.</creator>"));
        assert!(xml.contains("<creator type=\"lyricist\">H. Heine &lt;poet&gt;</creator>"));
        assert!(xml.contains("<creator type=\"arranger\">G. Arranger</creator>"));
        assert!(xml.contains("<rights>© 1844 / CC0 &apos;Public Domain&apos;</rights>"));

        assert!(xml.contains(
            "<credit page=\"1\">\n    <credit-type>title</credit-type>\n    <credit-words>Frühlingslied &amp; &lt;Dawn&gt;</credit-words>\n  </credit>"
        ));
        assert!(xml.contains(
            "<credit page=\"1\">\n    <credit-type>subtitle</credit-type>\n    <credit-words>Op. 10, No. 1 &quot;Spring&apos;s Awakening&quot;</credit-words>\n  </credit>"
        ));
        assert!(xml.contains(
            "<credit page=\"1\">\n    <credit-type>composer</credit-type>\n    <credit-words>F. Mendelssohn &amp; Co.</credit-words>\n  </credit>"
        ));
        assert!(xml.contains(
            "<credit page=\"1\">\n    <credit-type>lyricist</credit-type>\n    <credit-words>H. Heine &lt;poet&gt;</credit-words>\n  </credit>"
        ));
        assert!(xml.contains(
            "<credit page=\"1\">\n    <credit-type>arranger</credit-type>\n    <credit-words>G. Arranger</credit-words>\n  </credit>"
        ));
        assert!(xml.contains(
            "<credit page=\"1\">\n    <credit-type>rights</credit-type>\n    <credit-words>© 1844 / CC0 &apos;Public Domain&apos;</credit-words>\n  </credit>"
        ));
        assert!(xml.contains(
            "<credit page=\"1\">\n    <credit-type>page number</credit-type>\n    <credit-words>12</credit-words>\n  </credit>"
        ));

        // DTD ordering check: work -> movement-title -> identification -> credit -> part-list
        let p_work = xml.find("<work>").unwrap();
        let p_mov = xml.find("<movement-title>").unwrap();
        let p_id = xml.find("<identification>").unwrap();
        let p_cred = xml.find("<credit ").unwrap();
        let p_plist = xml.find("<part-list>").unwrap();
        assert!(p_work < p_mov && p_mov < p_id && p_id < p_cred && p_cred < p_plist);
    }

    let mscx = to_mscx(&score, &mut losses);
    assert!(mscx.contains("<metaTag name=\"workTitle\">Frühlingslied &amp; &lt;Dawn&gt;</metaTag>"));
    assert!(mscx.contains(
        "<metaTag name=\"subtitle\">Op. 10, No. 1 &quot;Spring&apos;s Awakening&quot;</metaTag>"
    ));
    assert!(mscx.contains("<metaTag name=\"composer\">F. Mendelssohn &amp; Co.</metaTag>"));
    assert!(mscx.contains("<metaTag name=\"lyricist\">H. Heine &lt;poet&gt;</metaTag>"));
    assert!(mscx.contains("<metaTag name=\"arranger\">G. Arranger</metaTag>"));
    assert!(mscx
        .contains("<metaTag name=\"copyright\">© 1844 / CC0 &apos;Public Domain&apos;</metaTag>"));
    assert!(mscx.contains("<metaTag name=\"pageNumber\">12</metaTag>"));

    assert!(mscx
        .contains("<style>title</style>\n          <text>Frühlingslied &amp; &lt;Dawn&gt;</text>"));
    assert!(mscx.contains(
        "<style>subtitle</style>\n          <text>Op. 10, No. 1 &quot;Spring&apos;s Awakening&quot;</text>"
    ));
    assert!(
        mscx.contains("<style>composer</style>\n          <text>F. Mendelssohn &amp; Co.</text>")
    );
    assert!(mscx.contains("<style>lyricist</style>\n          <text>H. Heine &lt;poet&gt;</text>"));

    assert!(mscx.contains("<showFooter>1</showFooter>"));
    assert!(mscx.contains("<oddFooterC>$C</oddFooterC>"));
    assert!(mscx.contains("<evenFooterC>$C</evenFooterC>"));
    assert!(mscx.contains("<showHeader>1</showHeader>"));
    assert!(mscx.contains("<pageNumberOffset>11</pageNumberOffset>"));

    let mscz_bytes = pack_mscz_bytes(&score, &mut losses).expect("pack_mscz_bytes");
    let mscz_issues = validate_mscz(&mscz_bytes);
    assert!(
        mscz_issues.is_empty(),
        "unexpected .mscz validation issues: {mscz_issues:?}"
    );
    let contents = read_mscz(&mscz_bytes).expect("read_mscz");
    assert_eq!(contents.mscx, mscx);
}

#[test]
fn metadata_roundtrips_through_musicxml_and_mscx_importers() {
    let (score, mut losses) = ScoreBuilder::new("Morning Song")
        .subtitle("Andante cantabile")
        .composer("Clara Schumann")
        .lyricist("Friedrich Rückert")
        .arranger("Solo Piano Transcription")
        .copyright("OpenScore CC0")
        .page_number("iv")
        .part("Voice", |p| p.note("E4", 0.0, 4.0))
        .build()
        .expect("build score");

    let xml = to_musicxml(&score, &mut losses);
    let xml_reimported = score_input_from_musicxml(&xml).expect("musicxml import");
    assert_eq!(xml_reimported.title.as_deref(), Some("Morning Song"));
    assert_eq!(
        xml_reimported.subtitle.as_deref(),
        Some("Andante cantabile")
    );
    assert_eq!(xml_reimported.composer.as_deref(), Some("Clara Schumann"));
    assert_eq!(
        xml_reimported.lyricist.as_deref(),
        Some("Friedrich Rückert")
    );
    assert_eq!(
        xml_reimported.arranger.as_deref(),
        Some("Solo Piano Transcription")
    );
    assert_eq!(xml_reimported.copyright.as_deref(), Some("OpenScore CC0"));
    assert_eq!(xml_reimported.page_number.as_deref(), Some("iv"));

    let mscx = to_mscx(&score, &mut losses);
    assert!(mscx.contains("<oddHeaderR>iv</oddHeaderR>"));
    assert!(mscx.contains("<evenHeaderL>iv</evenHeaderL>"));
    let mscx_reimported = import_mscx(&mscx).expect("mscx import");
    assert_eq!(mscx_reimported.title.as_deref(), Some("Morning Song"));
    assert_eq!(
        mscx_reimported.subtitle.as_deref(),
        Some("Andante cantabile")
    );
    assert_eq!(mscx_reimported.composer.as_deref(), Some("Clara Schumann"));
    assert_eq!(
        mscx_reimported.lyricist.as_deref(),
        Some("Friedrich Rückert")
    );
    assert_eq!(
        mscx_reimported.arranger.as_deref(),
        Some("Solo Piano Transcription")
    );
    assert_eq!(mscx_reimported.copyright.as_deref(), Some("OpenScore CC0"));
    assert_eq!(mscx_reimported.page_number.as_deref(), Some("iv"));
}

#[test]
fn musicxml_importer_distinguishes_creator_types_on_cc0_fixture() {
    let fixture = include_str!("fixtures/ds0001.musicxml");
    let imported = score_input_from_musicxml(fixture).expect("ds0001 imports");
    assert_eq!(imported.title.as_deref(), Some("Just for Today"));
    assert_eq!(imported.composer.as_deref(), Some("Jane Bingham Abbott"));
    assert_eq!(imported.lyricist.as_deref(), Some("Samuel Wilberforce"));
    assert!(imported
        .arranger
        .as_deref()
        .is_some_and(|a| a.contains("IMSLP #412044")));
    assert_eq!(imported.copyright.as_deref(), Some("OpenScore (CC0)"));
}

#[test]
fn untitled_and_blank_optional_metadata_emit_no_empty_tags() {
    let input = ScoreInput {
        title: None,
        subtitle: Some("   ".to_string()),
        composer: Some("".to_string()),
        lyricist: Some("\t\n".to_string()),
        arranger: None,
        copyright: Some(" ".to_string()),
        page_number: Some("".to_string()),
        notes: vec![mscz::NoteInput::note("C4", 0.0, 4.0)],
        ..Default::default()
    };
    let (score, mut losses) = parse_score(&input).expect("parse_score");
    let xml = to_musicxml(&score, &mut losses);
    assert!(xml.contains("<work><work-title>Untitled</work-title></work>"));
    assert!(!xml.contains("<movement-title>"));
    assert!(!xml.contains("<identification>"));
    assert!(!xml.contains("<credit "));
    assert!(!has_errors(&validate_musicxml(&xml)));

    let mscx = to_mscx(&score, &mut losses);
    assert!(mscx.contains("<metaTag name=\"workTitle\">Untitled</metaTag>"));
    assert!(!mscx.contains("<metaTag name=\"subtitle\">"));
    assert!(!mscx.contains("<metaTag name=\"composer\">"));
    assert!(!mscx.contains("<metaTag name=\"lyricist\">"));
    assert!(!mscx.contains("<metaTag name=\"arranger\">"));
    assert!(!mscx.contains("<metaTag name=\"copyright\">"));
    assert!(!mscx.contains("<metaTag name=\"pageNumber\">"));
    assert!(!mscx.contains("<Style>"));
    assert!(!mscx.contains("<style>subtitle</style>"));
    assert!(!mscx.contains("<style>composer</style>"));
    assert!(!mscx.contains("<style>lyricist</style>"));
}
