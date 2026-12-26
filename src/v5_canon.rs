//! `beKern v5` closed-set native harmony (`<harm-open>..<harm-close>`) and
//! metronome/tempo (`<tempo-open>..<tempo-close>`) canonicalization, FSA
//! validation, MusicXML 3.1 emission, and MuseScore 4 `.mscx` rendering.

use std::fmt::Write as _;

use crate::write_escaped_xml;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn tpc_of(step: char, alter: i32) -> i32 {
    let base = match step.to_ascii_uppercase() {
        'F' => 13,
        'C' => 14,
        'G' => 15,
        'D' => 16,
        'A' => 17,
        'E' => 18,
        'B' => 19,
        _ => 14,
    };
    base + alter * 7
}

fn format_bpm_val(bpm: f64) -> String {
    if (bpm - bpm.round()).abs() < 1e-6 {
        format!("{}", bpm.round() as i64)
    } else {
        let s = format!("{bpm:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

// ---------------------------------------------------------------------------
// 1. Native beKern v5 Harmony (`CHORD-1`, 56 tokens)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarmQuality {
    Maj,
    Dom,
    Min,
    MinMaj,
    Dim,
    HalfDim,
    Aug,
    Sus2,
    Sus4,
    Pow,
    Ped,
}

impl HarmQuality {
    pub fn from_token(tok: &str) -> Option<Self> {
        match tok {
            "harm-qual-maj" => Some(Self::Maj),
            "harm-qual-dom" => Some(Self::Dom),
            "harm-qual-min" => Some(Self::Min),
            "harm-qual-minmaj" => Some(Self::MinMaj),
            "harm-qual-dim" => Some(Self::Dim),
            "harm-qual-halfdim" => Some(Self::HalfDim),
            "harm-qual-aug" => Some(Self::Aug),
            "harm-qual-sus2" => Some(Self::Sus2),
            "harm-qual-sus4" => Some(Self::Sus4),
            "harm-qual-pow" => Some(Self::Pow),
            "harm-qual-ped" => Some(Self::Ped),
            _ => None,
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Maj => "harm-qual-maj",
            Self::Dom => "harm-qual-dom",
            Self::Min => "harm-qual-min",
            Self::MinMaj => "harm-qual-minmaj",
            Self::Dim => "harm-qual-dim",
            Self::HalfDim => "harm-qual-halfdim",
            Self::Aug => "harm-qual-aug",
            Self::Sus2 => "harm-qual-sus2",
            Self::Sus4 => "harm-qual-sus4",
            Self::Pow => "harm-qual-pow",
            Self::Ped => "harm-qual-ped",
        }
    }

    fn allows_ext(self) -> bool {
        !matches!(self, Self::HalfDim | Self::Pow | Self::Ped)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarmExt {
    Ext6,
    Ext69,
    Ext7,
    Ext9,
    Ext11,
    Ext13,
}

impl HarmExt {
    pub fn from_token(tok: &str) -> Option<Self> {
        match tok {
            "harm-ext-6" => Some(Self::Ext6),
            "harm-ext-69" => Some(Self::Ext69),
            "harm-ext-7" => Some(Self::Ext7),
            "harm-ext-9" => Some(Self::Ext9),
            "harm-ext-11" => Some(Self::Ext11),
            "harm-ext-13" => Some(Self::Ext13),
            _ => None,
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Ext6 => "harm-ext-6",
            Self::Ext69 => "harm-ext-69",
            Self::Ext7 => "harm-ext-7",
            Self::Ext9 => "harm-ext-9",
            Self::Ext11 => "harm-ext-11",
            Self::Ext13 => "harm-ext-13",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HarmMod {
    AltB5 = 1,
    AltSharp5 = 2,
    AltB9 = 3,
    AltSharp9 = 4,
    AltSharp11 = 5,
    AltB13 = 6,
    AltAlt = 7,
    Add2 = 8,
    Add4 = 9,
    Add6 = 10,
    Add9 = 11,
    Add11 = 12,
    Add13 = 13,
    Omit1 = 14,
    Omit3 = 15,
    Omit5 = 16,
}

impl HarmMod {
    pub fn from_token(tok: &str) -> Option<Self> {
        match tok {
            "harm-alt-b5" => Some(Self::AltB5),
            "harm-alt-#5" => Some(Self::AltSharp5),
            "harm-alt-b9" => Some(Self::AltB9),
            "harm-alt-#9" => Some(Self::AltSharp9),
            "harm-alt-#11" => Some(Self::AltSharp11),
            "harm-alt-b13" => Some(Self::AltB13),
            "harm-alt-alt" => Some(Self::AltAlt),
            "harm-add-2" => Some(Self::Add2),
            "harm-add-4" => Some(Self::Add4),
            "harm-add-6" => Some(Self::Add6),
            "harm-add-9" => Some(Self::Add9),
            "harm-add-11" => Some(Self::Add11),
            "harm-add-13" => Some(Self::Add13),
            "harm-omit-1" => Some(Self::Omit1),
            "harm-omit-3" => Some(Self::Omit3),
            "harm-omit-5" => Some(Self::Omit5),
            _ => None,
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::AltB5 => "harm-alt-b5",
            Self::AltSharp5 => "harm-alt-#5",
            Self::AltB9 => "harm-alt-b9",
            Self::AltSharp9 => "harm-alt-#9",
            Self::AltSharp11 => "harm-alt-#11",
            Self::AltB13 => "harm-alt-b13",
            Self::AltAlt => "harm-alt-alt",
            Self::Add2 => "harm-add-2",
            Self::Add4 => "harm-add-4",
            Self::Add6 => "harm-add-6",
            Self::Add9 => "harm-add-9",
            Self::Add11 => "harm-add-11",
            Self::Add13 => "harm-add-13",
            Self::Omit1 => "harm-omit-1",
            Self::Omit3 => "harm-omit-3",
            Self::Omit5 => "harm-omit-5",
        }
    }

    fn text_frag(self) -> &'static str {
        match self {
            Self::AltB5 => "b5",
            Self::AltSharp5 => "#5",
            Self::AltB9 => "b9",
            Self::AltSharp9 => "#9",
            Self::AltSharp11 => "#11",
            Self::AltB13 => "b13",
            Self::AltAlt => "alt",
            Self::Add2 => "add2",
            Self::Add4 => "add4",
            Self::Add6 => "add6",
            Self::Add9 => "add9",
            Self::Add11 => "add11",
            Self::Add13 => "add13",
            Self::Omit1 => "(no1)",
            Self::Omit3 => "(no3)",
            Self::Omit5 => "(no5)",
        }
    }

    fn musicxml_degree(self) -> Option<(u8, i8, &'static str)> {
        match self {
            Self::AltB5 => Some((5, -1, "alter")),
            Self::AltSharp5 => Some((5, 1, "alter")),
            Self::AltB9 => Some((9, -1, "alter")),
            Self::AltSharp9 => Some((9, 1, "alter")),
            Self::AltSharp11 => Some((11, 1, "alter")),
            Self::AltB13 => Some((13, -1, "alter")),
            Self::AltAlt => None,
            Self::Add2 => Some((2, 0, "add")),
            Self::Add4 => Some((4, 0, "add")),
            Self::Add6 => Some((6, 0, "add")),
            Self::Add9 => Some((9, 0, "add")),
            Self::Add11 => Some((11, 0, "add")),
            Self::Add13 => Some((13, 0, "add")),
            Self::Omit1 => Some((1, 0, "subtract")),
            Self::Omit3 => Some((3, 0, "subtract")),
            Self::Omit5 => Some((5, 0, "subtract")),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedHarmV5 {
    pub offset_beats: Option<f64>,
    pub no_chord: bool,
    pub root_step: char,
    pub root_alter: i32,
    pub root_explicit_nat: bool,
    pub qual: HarmQuality,
    pub ext: Option<HarmExt>,
    pub mods: Vec<HarmMod>,
    pub bass: Option<(char, i32, bool)>,
}

fn parse_harm_offset_tok(tok: &str) -> Option<f64> {
    match tok {
        "harm-off-0.5" => Some(0.5),
        "harm-off-1" => Some(1.0),
        "harm-off-1.5" => Some(1.5),
        "harm-off-2" => Some(2.0),
        "harm-off-2.5" => Some(2.5),
        "harm-off-3" => Some(3.0),
        "harm-off-3.5" => Some(3.5),
        _ => None,
    }
}

fn harm_offset_tok(off: f64) -> Option<&'static str> {
    let snapped = ((off * 2.0).round() as i32).clamp(0, 7);
    match snapped {
        1 => Some("harm-off-0.5"),
        2 => Some("harm-off-1"),
        3 => Some("harm-off-1.5"),
        4 => Some("harm-off-2"),
        5 => Some("harm-off-2.5"),
        6 => Some("harm-off-3"),
        7 => Some("harm-off-3.5"),
        _ => None,
    }
}

fn parse_harm_root_tok(tok: &str) -> Option<char> {
    match tok {
        "harm-root-A" => Some('A'),
        "harm-root-B" => Some('B'),
        "harm-root-C" => Some('C'),
        "harm-root-D" => Some('D'),
        "harm-root-E" => Some('E'),
        "harm-root-F" => Some('F'),
        "harm-root-G" => Some('G'),
        _ => None,
    }
}

fn parse_harm_acc_tok(tok: &str) -> Option<(i32, bool)> {
    match tok {
        "harm-acc-#" => Some((1, false)),
        "harm-acc-b" => Some((-1, false)),
        "harm-acc-nat" => Some((0, true)),
        "harm-acc-##" => Some((2, false)),
        "harm-acc-bb" => Some((-2, false)),
        _ => None,
    }
}

fn acc_token_for(alter: i32, explicit_nat: bool) -> Option<&'static str> {
    match alter {
        1 => Some("harm-acc-#"),
        -1 => Some("harm-acc-b"),
        2 => Some("harm-acc-##"),
        -2 => Some("harm-acc-bb"),
        0 if explicit_nat => Some("harm-acc-nat"),
        _ => None,
    }
}

pub fn is_harm_v5_token(tok: &str) -> bool {
    matches!(
        tok,
        "<harm-open>" | "<harm-close>" | "harm-nc" | "harm-slash"
    ) || parse_harm_offset_tok(tok).is_some()
        || parse_harm_root_tok(tok).is_some()
        || parse_harm_acc_tok(tok).is_some()
        || HarmQuality::from_token(tok).is_some()
        || HarmExt::from_token(tok).is_some()
        || HarmMod::from_token(tok).is_some()
}

/// Parse inner tokens between `<harm-open>` and `<harm-close>` strictly (or leniently).
pub fn parse_harm_v5_tokens(toks: &[&str], lenient: bool) -> Result<ParsedHarmV5, String> {
    let mut i = 0usize;
    let mut offset_beats = None;
    if let Some(&t) = toks.get(i) {
        if let Some(off) = parse_harm_offset_tok(t) {
            offset_beats = Some(off);
            i += 1;
        }
    }
    let Some(&first) = toks.get(i) else {
        return Err("empty <harm-open>..<harm-close> span".to_string());
    };
    if first == "harm-nc" {
        i += 1;
        if i < toks.len() && !lenient {
            return Err(format!("unexpected token {:?} after harm-nc", toks[i]));
        }
        return Ok(ParsedHarmV5 {
            offset_beats,
            no_chord: true,
            root_step: 'C',
            root_alter: 0,
            root_explicit_nat: false,
            qual: HarmQuality::Maj,
            ext: None,
            mods: Vec::new(),
            bass: None,
        });
    }
    let Some(root_step) = parse_harm_root_tok(first) else {
        return Err(format!("expected harm-root-* or harm-nc, got {first:?}"));
    };
    i += 1;
    let mut root_alter = 0;
    let mut root_explicit_nat = false;
    if let Some(&t) = toks.get(i) {
        if let Some((alt, nat)) = parse_harm_acc_tok(t) {
            root_alter = alt;
            root_explicit_nat = nat;
            i += 1;
        }
    }
    let qual = match toks.get(i).and_then(|&t| HarmQuality::from_token(t)) {
        Some(q) => {
            i += 1;
            q
        }
        None if lenient => HarmQuality::Maj,
        None => {
            return Err(format!(
                "expected harm-qual-* after root, got {:?}",
                toks.get(i)
            ));
        }
    };
    let mut ext = None;
    if let Some(&t) = toks.get(i) {
        if let Some(e) = HarmExt::from_token(t) {
            if !qual.allows_ext() && !lenient {
                return Err(format!("harm-ext-* forbidden after {}", qual.token()));
            }
            if qual.allows_ext() {
                ext = Some(e);
            }
            i += 1;
        }
    }
    let mut mods: Vec<HarmMod> = Vec::new();
    let mut last_rank = 0u8;
    while let Some(&t) = toks.get(i) {
        let Some(m) = HarmMod::from_token(t) else {
            break;
        };
        let rank = m as u8;
        if !lenient {
            if rank <= last_rank {
                return Err(format!("out-of-order or duplicate harmony modifier {t:?}"));
            }
            if mods.len() >= 4 {
                return Err("too many harmony modifiers (max 4)".to_string());
            }
        }
        if !mods.contains(&m) && mods.len() < 4 {
            mods.push(m);
        }
        last_rank = last_rank.max(rank);
        i += 1;
    }
    if lenient {
        mods.sort();
        mods.dedup();
        mods.truncate(4);
    }
    let mut bass = None;
    if toks.get(i).copied() == Some("harm-slash") {
        i += 1;
        match toks.get(i).and_then(|&t| parse_harm_root_tok(t)) {
            Some(bstep) => {
                i += 1;
                let (balt, bnat) = if let Some(&t) = toks.get(i) {
                    if let Some(res) = parse_harm_acc_tok(t) {
                        i += 1;
                        res
                    } else {
                        (0, false)
                    }
                } else {
                    (0, false)
                };
                bass = Some((bstep, balt, bnat));
            }
            None if lenient => {}
            None => {
                return Err(format!(
                    "expected bass harm-root-* after harm-slash, got {:?}",
                    toks.get(i)
                ));
            }
        }
    }
    if i < toks.len() && !lenient {
        return Err(format!("unexpected trailing harmony token {:?}", toks[i]));
    }
    Ok(ParsedHarmV5 {
        offset_beats,
        no_chord: false,
        root_step,
        root_alter,
        root_explicit_nat,
        qual,
        ext,
        mods,
        bass,
    })
}

pub fn harm_v5_canonical_tokens(p: &ParsedHarmV5, include_offset: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(10);
    if include_offset {
        if let Some(off) = p.offset_beats {
            if let Some(tok) = harm_offset_tok(off) {
                out.push(tok.to_string());
            }
        }
    }
    if p.no_chord {
        out.push("harm-nc".to_string());
        return out;
    }
    out.push(format!("harm-root-{}", p.root_step));
    if let Some(acc) = acc_token_for(p.root_alter, p.root_explicit_nat) {
        out.push(acc.to_string());
    }
    out.push(p.qual.token().to_string());
    if let Some(ext) = p.ext {
        out.push(ext.token().to_string());
    }
    for m in &p.mods {
        out.push(m.token().to_string());
    }
    if let Some((bstep, balt, bnat)) = p.bass {
        out.push("harm-slash".to_string());
        out.push(format!("harm-root-{bstep}"));
        if let Some(acc) = acc_token_for(balt, bnat) {
            out.push(acc.to_string());
        }
    }
    out
}

/// Map a parsed `beKern v5` harmony to `(kind_enum, kind_text, extra_degrees)`.
fn harm_v5_musicxml_fields(
    p: &ParsedHarmV5,
) -> (&'static str, String, Vec<(u8, i8, &'static str)>) {
    let mut degrees: Vec<(u8, i8, &'static str)> = Vec::new();
    let (kind_enum, mut text): (&'static str, String) = match (p.qual, p.ext) {
        (HarmQuality::Maj, None) => ("major", String::new()),
        (HarmQuality::Maj, Some(HarmExt::Ext6)) => ("major-sixth", "6".to_string()),
        (HarmQuality::Maj, Some(HarmExt::Ext69)) => {
            degrees.push((9, 0, "add"));
            ("major-sixth", "6/9".to_string())
        }
        (HarmQuality::Maj, Some(HarmExt::Ext7)) => ("major-seventh", "maj7".to_string()),
        (HarmQuality::Maj, Some(HarmExt::Ext9)) => ("major-ninth", "maj9".to_string()),
        (HarmQuality::Maj, Some(HarmExt::Ext11)) => ("major-11th", "maj11".to_string()),
        (HarmQuality::Maj, Some(HarmExt::Ext13)) => ("major-13th", "maj13".to_string()),

        (HarmQuality::Dom, None) => ("dominant", "7".to_string()),
        (HarmQuality::Dom, Some(HarmExt::Ext6)) => ("major-sixth", "6".to_string()),
        (HarmQuality::Dom, Some(HarmExt::Ext69)) => {
            degrees.push((9, 0, "add"));
            ("major-sixth", "6/9".to_string())
        }
        (HarmQuality::Dom, Some(HarmExt::Ext7)) => ("dominant", "7".to_string()),
        (HarmQuality::Dom, Some(HarmExt::Ext9)) => ("dominant-ninth", "9".to_string()),
        (HarmQuality::Dom, Some(HarmExt::Ext11)) => ("dominant-11th", "11".to_string()),
        (HarmQuality::Dom, Some(HarmExt::Ext13)) => ("dominant-13th", "13".to_string()),

        (HarmQuality::Min, None) => ("minor", "m".to_string()),
        (HarmQuality::Min, Some(HarmExt::Ext6)) => ("minor-sixth", "m6".to_string()),
        (HarmQuality::Min, Some(HarmExt::Ext69)) => {
            degrees.push((9, 0, "add"));
            ("minor-sixth", "m6/9".to_string())
        }
        (HarmQuality::Min, Some(HarmExt::Ext7)) => ("minor-seventh", "m7".to_string()),
        (HarmQuality::Min, Some(HarmExt::Ext9)) => ("minor-ninth", "m9".to_string()),
        (HarmQuality::Min, Some(HarmExt::Ext11)) => ("minor-11th", "m11".to_string()),
        (HarmQuality::Min, Some(HarmExt::Ext13)) => ("minor-13th", "m13".to_string()),

        (HarmQuality::MinMaj, None | Some(HarmExt::Ext7)) => ("major-minor", "m(maj7)".to_string()),
        (HarmQuality::MinMaj, Some(HarmExt::Ext6)) => {
            degrees.push((6, 0, "add"));
            ("major-minor", "m(maj6)".to_string())
        }
        (HarmQuality::MinMaj, Some(HarmExt::Ext69)) => {
            degrees.push((6, 0, "add"));
            degrees.push((9, 0, "add"));
            ("major-minor", "m(maj6/9)".to_string())
        }
        (HarmQuality::MinMaj, Some(HarmExt::Ext9)) => {
            degrees.push((9, 0, "add"));
            ("major-minor", "m(maj9)".to_string())
        }
        (HarmQuality::MinMaj, Some(HarmExt::Ext11)) => {
            degrees.push((11, 0, "add"));
            ("major-minor", "m(maj11)".to_string())
        }
        (HarmQuality::MinMaj, Some(HarmExt::Ext13)) => {
            degrees.push((13, 0, "add"));
            ("major-minor", "m(maj13)".to_string())
        }

        (HarmQuality::Dim, None) => ("diminished", "dim".to_string()),
        (HarmQuality::Dim, Some(HarmExt::Ext7)) => ("diminished-seventh", "dim7".to_string()),
        (HarmQuality::Dim, Some(HarmExt::Ext6)) => {
            degrees.push((6, 0, "add"));
            ("diminished", "dim6".to_string())
        }
        (HarmQuality::Dim, Some(HarmExt::Ext69)) => {
            degrees.push((6, 0, "add"));
            degrees.push((9, 0, "add"));
            ("diminished", "dim6/9".to_string())
        }
        (HarmQuality::Dim, Some(HarmExt::Ext9)) => {
            degrees.push((9, 0, "add"));
            ("diminished-seventh", "dim9".to_string())
        }
        (HarmQuality::Dim, Some(HarmExt::Ext11)) => {
            degrees.push((11, 0, "add"));
            ("diminished-seventh", "dim11".to_string())
        }
        (HarmQuality::Dim, Some(HarmExt::Ext13)) => {
            degrees.push((13, 0, "add"));
            ("diminished-seventh", "dim13".to_string())
        }

        (HarmQuality::HalfDim, _) => ("half-diminished", "m7b5".to_string()),

        (HarmQuality::Aug, None) => ("augmented", "aug".to_string()),
        (HarmQuality::Aug, Some(HarmExt::Ext7)) => ("augmented-seventh", "aug7".to_string()),
        (HarmQuality::Aug, Some(HarmExt::Ext6)) => {
            degrees.push((6, 0, "add"));
            ("augmented", "aug6".to_string())
        }
        (HarmQuality::Aug, Some(HarmExt::Ext69)) => {
            degrees.push((6, 0, "add"));
            degrees.push((9, 0, "add"));
            ("augmented", "aug6/9".to_string())
        }
        (HarmQuality::Aug, Some(HarmExt::Ext9)) => {
            degrees.push((9, 0, "add"));
            ("augmented-seventh", "aug9".to_string())
        }
        (HarmQuality::Aug, Some(HarmExt::Ext11)) => {
            degrees.push((11, 0, "add"));
            ("augmented-seventh", "aug11".to_string())
        }
        (HarmQuality::Aug, Some(HarmExt::Ext13)) => {
            degrees.push((13, 0, "add"));
            ("augmented-seventh", "aug13".to_string())
        }

        (HarmQuality::Sus2, None) => ("suspended-second", "sus2".to_string()),
        (HarmQuality::Sus2, Some(HarmExt::Ext6)) => {
            degrees.push((6, 0, "add"));
            ("suspended-second", "6sus2".to_string())
        }
        (HarmQuality::Sus2, Some(HarmExt::Ext69)) => {
            degrees.push((6, 0, "add"));
            degrees.push((9, 0, "add"));
            ("suspended-second", "6/9sus2".to_string())
        }
        (HarmQuality::Sus2, Some(HarmExt::Ext7)) => {
            degrees.push((7, 0, "add"));
            ("suspended-second", "7sus2".to_string())
        }
        (HarmQuality::Sus2, Some(HarmExt::Ext9)) => {
            degrees.push((9, 0, "add"));
            ("suspended-second", "9sus2".to_string())
        }
        (HarmQuality::Sus2, Some(HarmExt::Ext11)) => {
            degrees.push((11, 0, "add"));
            ("suspended-second", "11sus2".to_string())
        }
        (HarmQuality::Sus2, Some(HarmExt::Ext13)) => {
            degrees.push((13, 0, "add"));
            ("suspended-second", "13sus2".to_string())
        }

        (HarmQuality::Sus4, None) => ("suspended-fourth", "sus4".to_string()),
        (HarmQuality::Sus4, Some(HarmExt::Ext6)) => {
            degrees.push((6, 0, "add"));
            ("suspended-fourth", "6sus4".to_string())
        }
        (HarmQuality::Sus4, Some(HarmExt::Ext69)) => {
            degrees.push((6, 0, "add"));
            degrees.push((9, 0, "add"));
            ("suspended-fourth", "6/9sus4".to_string())
        }
        (HarmQuality::Sus4, Some(HarmExt::Ext7)) => {
            degrees.push((7, 0, "add"));
            ("suspended-fourth", "7sus4".to_string())
        }
        (HarmQuality::Sus4, Some(HarmExt::Ext9)) => {
            degrees.push((9, 0, "add"));
            ("suspended-fourth", "9sus4".to_string())
        }
        (HarmQuality::Sus4, Some(HarmExt::Ext11)) => {
            degrees.push((11, 0, "add"));
            ("suspended-fourth", "11sus4".to_string())
        }
        (HarmQuality::Sus4, Some(HarmExt::Ext13)) => {
            degrees.push((13, 0, "add"));
            ("suspended-fourth", "13sus4".to_string())
        }

        (HarmQuality::Pow, _) => ("power", "5".to_string()),
        (HarmQuality::Ped, _) => ("pedal", "ped".to_string()),
    };

    for m in &p.mods {
        text.push_str(m.text_frag());
        if let Some(deg) = m.musicxml_degree() {
            if !degrees.contains(&deg) {
                degrees.push(deg);
            }
        }
    }
    (kind_enum, text, degrees)
}

pub fn write_harm_v5_musicxml(
    out: &mut String,
    p: &ParsedHarmV5,
    offset_ticks: Option<i64>,
    staff_num: Option<u32>,
) {
    if p.no_chord {
        out.push_str("      <harmony><root><root-step text=\"\">C</root-step></root><kind text=\"N.C.\">none</kind>");
    } else {
        let (kind_enum, kind_text, degrees) = harm_v5_musicxml_fields(p);
        out.push_str("      <harmony><root><root-step>");
        out.push(p.root_step);
        out.push_str("</root-step>");
        if p.root_alter != 0 {
            let _ = write!(out, "<root-alter>{}</root-alter>", p.root_alter);
        }
        out.push_str("</root><kind text=\"");
        write_escaped_xml(out, &kind_text);
        let _ = write!(out, "\">{kind_enum}</kind>");
        if let Some((bstep, balt, _)) = p.bass {
            out.push_str("<bass><bass-step>");
            out.push(bstep);
            out.push_str("</bass-step>");
            if balt != 0 {
                let _ = write!(out, "<bass-alter>{balt}</bass-alter>");
            }
            out.push_str("</bass>");
        }
        for (val, alt, dtype) in degrees {
            let _ = write!(
                out,
                "<degree><degree-value>{val}</degree-value><degree-alter>{alt}</degree-alter><degree-type>{dtype}</degree-type></degree>"
            );
        }
    }
    if let Some(off) = offset_ticks.filter(|&o| o != 0) {
        let _ = write!(out, "<offset>{off}</offset>");
    }
    if let Some(st) = staff_num {
        let _ = write!(out, "<staff>{st}</staff>");
    }
    out.push_str("</harmony>\n");
}

pub fn write_harm_v5_mscx(out: &mut String, p: &ParsedHarmV5) {
    out.push_str("          <Harmony>\n");
    if p.no_chord {
        out.push_str("            <name>N.C.</name>\n");
        out.push_str("            </Harmony>\n");
        return;
    }
    let _ = writeln!(
        out,
        "            <root>{}</root>",
        tpc_of(p.root_step, p.root_alter)
    );
    let (_, kind_text, _) = harm_v5_musicxml_fields(p);
    if !kind_text.is_empty() {
        out.push_str("            <name>");
        write_escaped_xml(out, &kind_text);
        out.push_str("</name>\n");
    }
    if let Some((bstep, balt, _)) = p.bass {
        let _ = writeln!(out, "            <base>{}</base>", tpc_of(bstep, balt));
    }
    out.push_str("            </Harmony>\n");
}

pub fn normalize_harmony_unicode(s: &str) -> String {
    let pre = s
        .replace('𝄫', "bb")
        .replace('𝄪', "##")
        .replace('♭', "b")
        .replace('♯', "#")
        .replace('♮', "n")
        .replace("ø7", "m7b5")
        .replace("Ø7", "m7b5")
        .replace("⌀7", "m7b5")
        .replace("∅7", "m7b5")
        .replace(['ø', 'Ø', '⌀', '∅'], "m7b5")
        .replace(['°', 'º', '˚'], "dim")
        .replace(['−', '–', '—'], "-")
        .replace("Ré", "Re")
        .replace("RÉ", "RE")
        .replace("ré", "re");
    if !pre.contains(['^', 'Δ', '∆', '△', '▵', '▲']) {
        return pre;
    }
    let mut norm = String::with_capacity(pre.len() + 8);
    let mut it = pre.char_indices().peekable();
    while let Some((_, ch)) = it.next() {
        if matches!(ch, '^' | 'Δ' | '∆' | '△' | '▵' | '▲') {
            let next_is_digit = it.peek().is_some_and(|&(_, nc)| nc.is_ascii_digit());
            if next_is_digit {
                norm.push_str("maj");
            } else {
                norm.push_str("maj7");
            }
        } else {
            norm.push(ch);
        }
    }
    norm
}

fn strip_outer_decorative_delims(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        if let Some(inner) = cur.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
            // Only strip outer parens if they balance across the whole string.
            let mut depth = 0i32;
            let mut closed_early = false;
            for (idx, ch) in inner.char_indices() {
                if ch == '(' {
                    depth += 1;
                } else if ch == ')' {
                    depth -= 1;
                    if depth < 0 && idx < inner.len() {
                        closed_early = true;
                        break;
                    }
                }
            }
            if !closed_early && depth == 0 {
                cur = inner.trim();
                continue;
            }
        }
        if let Some(inner) = cur.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            if !inner.contains('[') && !inner.contains(']') {
                cur = inner.trim();
                continue;
            }
        }
        break;
    }
    cur
}

fn parse_v5_accidental(rem: &str, allow_bare_n_before_qual: bool) -> (i32, bool, &str) {
    if let Some(r) = rem.strip_prefix("##") {
        (2, false, r)
    } else if let Some(r) = rem.strip_prefix("bb") {
        (-2, false, r)
    } else if let Some(r) = rem.strip_prefix('#') {
        (1, false, r)
    } else if let Some(r) = rem.strip_prefix('b') {
        (-1, false, r)
    } else if let Some(r) = rem.strip_prefix("nat") {
        (0, true, r)
    } else if let Some(r) = rem.strip_prefix('n').filter(|r| {
        r.is_empty()
            || (allow_bare_n_before_qual
                && (r.starts_with('/')
                    || r.starts_with('(')
                    || r.starts_with(['m', 'M', 'd', 'a', 's', 'p', '-', '+'])
                    || r.as_bytes().first().is_some_and(|b| b.is_ascii_digit())))
    }) {
        (0, true, r)
    } else {
        (0, false, rem)
    }
}

fn parse_v5_pitch_prefix(
    s: &str,
    allow_bare_n_before_qual: bool,
) -> Option<(char, i32, bool, &str)> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Solfege at root/bass start (`Do`/`Ut`/`Re`/`Mi`/`Fa`/`Sol`/`La`/`Si`).
    for &(pfx, step) in &[
        ("sol", 'G'),
        ("do", 'C'),
        ("ut", 'C'),
        ("re", 'D'),
        ("mi", 'E'),
        ("fa", 'F'),
        ("la", 'A'),
        ("si", 'B'),
    ] {
        if trimmed
            .get(..pfx.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(pfx))
        {
            // Never treat English "min..." as Solfege Mi + n...
            if pfx == "mi"
                && trimmed
                    .get(..3)
                    .is_some_and(|p| p.eq_ignore_ascii_case("min"))
            {
                continue;
            }
            // Never treat English Fadd*/Faug*/Falt*, Domit*, or Solo as Solfege Fa/Do/Sol.
            if pfx == "fa"
                && trimmed.get(..4).is_some_and(|p| {
                    p.eq_ignore_ascii_case("fadd")
                        || p.eq_ignore_ascii_case("faug")
                        || p.eq_ignore_ascii_case("falt")
                })
            {
                continue;
            }
            if pfx == "do"
                && trimmed
                    .get(..5)
                    .is_some_and(|p| p.eq_ignore_ascii_case("domit"))
            {
                continue;
            }
            if pfx == "sol"
                && trimmed
                    .get(..4)
                    .is_some_and(|p| p.eq_ignore_ascii_case("solo"))
            {
                continue;
            }
            let rem = &trimmed[pfx.len()..];
            let (alter, explicit_nat, tail) = parse_v5_accidental(rem, allow_bare_n_before_qual);
            return Some((step, alter, explicit_nat, tail));
        }
    }

    // 2. Unambiguous German roots (`Cis`..`His`, `Ces`..`Ges`, `Es`/`As`, `H`).
    for &(pfx, step, alter) in &[
        ("cisis", 'C', 2),
        ("disis", 'D', 2),
        ("eisis", 'E', 2),
        ("fisis", 'F', 2),
        ("gisis", 'G', 2),
        ("aisis", 'A', 2),
        ("hisis", 'B', 2),
        ("ceses", 'C', -2),
        ("deses", 'D', -2),
        ("eses", 'E', -2),
        ("feses", 'F', -2),
        ("geses", 'G', -2),
        ("asas", 'A', -2),
        ("ases", 'A', -2),
        ("heses", 'B', -2),
        ("beses", 'B', -2),
        ("cis", 'C', 1),
        ("dis", 'D', 1),
        ("eis", 'E', 1),
        ("fis", 'F', 1),
        ("gis", 'G', 1),
        ("ais", 'A', 1),
        ("his", 'B', 1),
        ("ces", 'C', -1),
        ("des", 'D', -1),
        ("fes", 'F', -1),
        ("ges", 'G', -1),
        ("hes", 'B', -1),
        ("bes", 'B', -1),
        ("es", 'E', -1),
        ("as", 'A', -1),
    ] {
        if trimmed
            .get(..pfx.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(pfx))
        {
            let rem = &trimmed[pfx.len()..];
            if matches!(pfx, "es" | "as")
                && rem.get(..2).is_some_and(|u| u.eq_ignore_ascii_case("us"))
            {
                continue;
            }
            return Some((step, alter, false, rem));
        }
    }
    if let Some(rem) = trimmed.strip_prefix(['H', 'h']) {
        if !rem.get(..3).is_some_and(|u| u.eq_ignore_ascii_case("alf")) {
            let (alter, explicit_nat, tail) = parse_v5_accidental(rem, allow_bare_n_before_qual);
            return Some(('B', alter, explicit_nat, tail));
        }
    }

    // 3. Standard [A-G] root/bass.
    let mut chars = trimmed.chars();
    let first = chars.next()?;
    let step = first.to_ascii_uppercase();
    if !matches!(step, 'A'..='G') {
        return None;
    }
    let (alter, explicit_nat, tail) = parse_v5_accidental(chars.as_str(), allow_bare_n_before_qual);
    Some((step, alter, explicit_nat, tail))
}

fn parse_v5_pitch_class(s: &str) -> Option<(char, i32, bool)> {
    let (step, alter, explicit_nat, tail) = parse_v5_pitch_prefix(s, false)?;
    tail.is_empty().then_some((step, alter, explicit_nat))
}

fn is_dirty_harmony_leak(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.contains(['?', '*']) {
        return true;
    }
    // Roman numerals / solfege / common prose leaks (before root stripping).
    let lower = trimmed.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "i" | "ii"
            | "iii"
            | "iv"
            | "v"
            | "vi"
            | "vii"
            | "andante"
            | "allegro"
            | "adagio"
            | "lento"
            | "moderato"
            | "fin"
            | "fine"
            | "solo"
            | "tacet"
            | "crit."
            | "ctacet"
            | "r"
            | "l"
    ) {
        return true;
    }
    // Dirty PDMX prefixes like `CI`, `CV`, `Cii`, `C.bVII`, `CSolM`, `CRe7`, `Ctacet`, `Crit.`, `CQuestão`.
    if let Some(after_root) =
        trimmed.strip_prefix(|c: char| matches!(c.to_ascii_uppercase(), 'A'..='G'))
    {
        let is_mi_chord = after_root.starts_with("Mi")
            && (after_root == "Mi"
                || after_root.starts_with("Min")
                || matches!(
                    after_root.as_bytes().get(2),
                    Some(b'6' | b'7' | b'9' | b'1' | b'(' | b'-' | b'/' | b' ')
                )
                || after_root.starts_with("Mib5"));
        if after_root.starts_with('.')
            || matches!(
                after_root,
                "I" | "II" | "III" | "IV" | "V" | "VI" | "VII" | "ii" | "iii" | "iv" | "vi" | "vii"
            )
            || after_root.starts_with("Sol")
            || after_root.starts_with("Re")
            || (after_root.starts_with("Mi") && !is_mi_chord)
            || after_root.starts_with("Fa")
            || after_root.starts_with("La")
            || after_root.starts_with("Si")
            || after_root.starts_with("Do")
            || after_root.eq_ignore_ascii_case("tacet")
            || after_root.eq_ignore_ascii_case("rit.")
            || after_root.contains("Quest")
        {
            return true;
        }
    }
    false
}

/// Canonicalize any printed/MusicXML chord string into a `ParsedHarmV5` (or `None`
/// if it is a non-chord dirty leak such as Roman numerals, solfege, or prose).
pub fn canonicalize_harmony_to_v5(raw: &str, offset_beats: f64) -> Option<ParsedHarmV5> {
    let trimmed = strip_outer_decorative_delims(raw);
    if trimmed.is_empty() {
        return None;
    }
    let off = (offset_beats >= 0.25).then(|| ((offset_beats * 2.0).round() / 2.0).clamp(0.5, 3.5));

    let low = trimmed.to_ascii_lowercase();
    if matches!(low.as_str(), "n.c." | "nc" | "n.c" | "no chord" | "nochord") {
        return Some(ParsedHarmV5 {
            offset_beats: off,
            no_chord: true,
            root_step: 'C',
            root_alter: 0,
            root_explicit_nat: false,
            qual: HarmQuality::Maj,
            ext: None,
            mods: Vec::new(),
            bass: None,
        });
    }

    let norm = normalize_harmony_unicode(trimmed);
    if is_dirty_harmony_leak(&norm) || !norm.is_ascii() {
        return None;
    }

    let (root_step, root_alter, root_explicit_nat, rest) = parse_v5_pitch_prefix(&norm, true)?;

    let (mid_raw, bass) = if let Some(slash_idx) = rest.rfind('/') {
        let cand = rest[slash_idx + 1..].trim();
        if let Some(parsed_bass) = parse_v5_pitch_class(cand) {
            (rest[..slash_idx].trim(), Some(parsed_bass))
        } else {
            (rest.trim(), None)
        }
    } else {
        (rest.trim(), None)
    };

    let mid = mid_raw.trim();
    let (mut qual, mut ext, mut rem, initial_mods) = parse_harm_prefix(mid)?;

    let mut mods = initial_mods;
    let mut s = rem;
    let mut paren_depth: i32 = 0;
    while !s.is_empty() {
        let mut saw_delim = false;
        while let Some(c) = s.chars().next() {
            if c.is_ascii_whitespace() || matches!(c, ',' | '(' | ')' | '/') {
                if matches!(c, ',' | '(' | '/') {
                    saw_delim = true;
                }
                if c == '(' {
                    paren_depth += 1;
                } else if c == ')' {
                    paren_depth = (paren_depth - 1).max(0);
                }
                s = &s[c.len_utf8()..];
            } else {
                break;
            }
        }
        if s.is_empty() {
            break;
        }
        let lower_s = s.to_ascii_lowercase();
        if let Some(r) = lower_s
            .strip_prefix("addb13")
            .or_else(|| lower_s.strip_prefix("add-13"))
        {
            mods.push(HarmMod::AltB13);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("add#11")
            .or_else(|| lower_s.strip_prefix("add+11"))
        {
            mods.push(HarmMod::AltSharp11);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("add#9")
            .or_else(|| lower_s.strip_prefix("add+9"))
        {
            mods.push(HarmMod::AltSharp9);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("addb9")
            .or_else(|| lower_s.strip_prefix("add-9"))
        {
            mods.push(HarmMod::AltB9);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("add#5")
            .or_else(|| lower_s.strip_prefix("add+5"))
        {
            mods.push(HarmMod::AltSharp5);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("addb5")
            .or_else(|| lower_s.strip_prefix("add-5"))
        {
            mods.push(HarmMod::AltB5);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("add13") {
            mods.push(HarmMod::Add13);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("add11") {
            mods.push(HarmMod::Add11);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("add9") {
            mods.push(HarmMod::Add9);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("add6") {
            mods.push(HarmMod::Add6);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("add4") {
            mods.push(HarmMod::Add4);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("add2") {
            mods.push(HarmMod::Add2);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("add7") {
            if matches!(qual, HarmQuality::Sus2 | HarmQuality::Sus4) && ext.is_none() {
                ext = Some(HarmExt::Ext7);
            }
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("add5")
            .or_else(|| lower_s.strip_prefix("add3"))
        {
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("no1")
            .or_else(|| lower_s.strip_prefix("omit1"))
        {
            mods.push(HarmMod::Omit1);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("no3")
            .or_else(|| lower_s.strip_prefix("omit3"))
        {
            mods.push(HarmMod::Omit3);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("no5")
            .or_else(|| lower_s.strip_prefix("omit5"))
        {
            mods.push(HarmMod::Omit5);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("alt") {
            mods.push(HarmMod::AltAlt);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("b13")
            .or_else(|| lower_s.strip_prefix("-13"))
        {
            mods.push(HarmMod::AltB13);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("#11")
            .or_else(|| lower_s.strip_prefix("+11"))
        {
            mods.push(HarmMod::AltSharp11);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("#9")
            .or_else(|| lower_s.strip_prefix("+9"))
        {
            mods.push(HarmMod::AltSharp9);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("b9")
            .or_else(|| lower_s.strip_prefix("-9"))
        {
            mods.push(HarmMod::AltB9);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("#5")
            .or_else(|| lower_s.strip_prefix("+5"))
        {
            mods.push(HarmMod::AltSharp5);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("b5")
            .or_else(|| lower_s.strip_prefix("-5"))
        {
            mods.push(HarmMod::AltB5);
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s.strip_prefix("sus2") {
            if matches!(qual, HarmQuality::Dom | HarmQuality::Maj) {
                qual = HarmQuality::Sus2;
            }
            s = &s[s.len() - r.len()..];
        } else if let Some(r) = lower_s
            .strip_prefix("sus4")
            .or_else(|| lower_s.strip_prefix("sus"))
        {
            if matches!(qual, HarmQuality::Dom | HarmQuality::Maj) {
                qual = HarmQuality::Sus4;
            }
            s = &s[s.len() - r.len()..];
        } else if s.starts_with('+') && ext == Some(HarmExt::Ext7) && qual == HarmQuality::Dom {
            qual = HarmQuality::Aug;
            s = &s[1..];
        } else if (saw_delim || paren_depth > 0)
            && lower_s.starts_with("13")
            && !lower_s
                .as_bytes()
                .get(2)
                .is_some_and(|b| b.is_ascii_digit())
        {
            mods.push(HarmMod::Add13);
            s = &s[2..];
        } else if (saw_delim || paren_depth > 0)
            && lower_s.starts_with("11")
            && !lower_s
                .as_bytes()
                .get(2)
                .is_some_and(|b| b.is_ascii_digit())
        {
            mods.push(HarmMod::Add11);
            s = &s[2..];
        } else if (saw_delim || paren_depth > 0)
            && lower_s.starts_with('9')
            && !lower_s
                .as_bytes()
                .get(1)
                .is_some_and(|b| b.is_ascii_digit())
        {
            mods.push(HarmMod::Add9);
            s = &s[1..];
        } else if (saw_delim || paren_depth > 0)
            && lower_s.starts_with('6')
            && !lower_s
                .as_bytes()
                .get(1)
                .is_some_and(|b| b.is_ascii_digit())
        {
            mods.push(HarmMod::Add6);
            s = &s[1..];
        } else if (saw_delim || paren_depth > 0)
            && lower_s.starts_with('4')
            && !lower_s
                .as_bytes()
                .get(1)
                .is_some_and(|b| b.is_ascii_digit())
        {
            mods.push(HarmMod::Add4);
            s = &s[1..];
        } else if (saw_delim || paren_depth > 0)
            && lower_s.starts_with('2')
            && !lower_s
                .as_bytes()
                .get(1)
                .is_some_and(|b| b.is_ascii_digit())
        {
            mods.push(HarmMod::Add2);
            s = &s[1..];
        } else {
            return None;
        }
    }

    mods.sort();
    mods.dedup();

    // §4.3 Redundancy folding.
    if qual == HarmQuality::Min && ext == Some(HarmExt::Ext7) && mods.contains(&HarmMod::AltB5) {
        qual = HarmQuality::HalfDim;
        ext = None;
        mods.retain(|&m| m != HarmMod::AltB5);
    }
    if matches!(qual, HarmQuality::Maj | HarmQuality::Min)
        && ext.is_none()
        && mods.contains(&HarmMod::Add6)
    {
        ext = Some(HarmExt::Ext6);
        mods.retain(|&m| m != HarmMod::Add6);
    }
    if matches!(qual, HarmQuality::Maj | HarmQuality::Min)
        && ext == Some(HarmExt::Ext6)
        && mods.contains(&HarmMod::Add9)
    {
        ext = Some(HarmExt::Ext69);
        mods.retain(|&m| m != HarmMod::Add9);
    }
    if qual == HarmQuality::Dom
        && ext == Some(HarmExt::Ext7)
        && mods.as_slice() == [HarmMod::AltSharp5]
    {
        qual = HarmQuality::Aug;
        mods.clear();
    }
    if !qual.allows_ext() {
        ext = None;
    }
    match ext {
        Some(HarmExt::Ext6) => mods.retain(|&m| m != HarmMod::Add6),
        Some(HarmExt::Ext69) => mods.retain(|&m| !matches!(m, HarmMod::Add6 | HarmMod::Add9)),
        Some(HarmExt::Ext9) => mods.retain(|&m| m != HarmMod::Add9),
        Some(HarmExt::Ext11) => mods.retain(|&m| m != HarmMod::Add11),
        Some(HarmExt::Ext13) => mods.retain(|&m| m != HarmMod::Add13),
        _ => {}
    }

    mods.truncate(4);

    // Keep unused `rem` warning clean.
    let _ = &mut rem;

    Some(ParsedHarmV5 {
        offset_beats: off,
        no_chord: false,
        root_step,
        root_alter,
        root_explicit_nat,
        qual,
        ext,
        mods,
        bass,
    })
}

fn parse_harm_prefix(mid: &str) -> Option<(HarmQuality, Option<HarmExt>, &str, Vec<HarmMod>)> {
    if mid.is_empty() {
        return Some((HarmQuality::Maj, None, "", Vec::new()));
    }
    // Augmented Major 7th (`+(maj7)`, `+(M7)`, `aug(maj7)`, etc.) -> Maj + Ext7 + #5.
    for pfx in ["+(maj9)", "aug(maj9)", "+maj9", "augmaj9"] {
        if mid
            .get(..pfx.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(pfx))
        {
            return Some((
                HarmQuality::Maj,
                Some(HarmExt::Ext9),
                &mid[pfx.len()..],
                vec![HarmMod::AltSharp5],
            ));
        }
    }
    for pfx in [
        "+(maj7)",
        "aug(maj7)",
        "+maj7",
        "augmaj7",
        "+(maj)",
        "aug(maj)",
    ] {
        if mid
            .get(..pfx.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(pfx))
        {
            return Some((
                HarmQuality::Maj,
                Some(HarmExt::Ext7),
                &mid[pfx.len()..],
                vec![HarmMod::AltSharp5],
            ));
        }
    }
    for (pfx, ext) in [
        ("+(M9)", HarmExt::Ext9),
        ("aug(M9)", HarmExt::Ext9),
        ("+M9", HarmExt::Ext9),
        ("augM9", HarmExt::Ext9),
        ("+(M7)", HarmExt::Ext7),
        ("aug(M7)", HarmExt::Ext7),
        ("+M7", HarmExt::Ext7),
        ("augM7", HarmExt::Ext7),
        ("+(M)", HarmExt::Ext7),
        ("aug(M)", HarmExt::Ext7),
    ] {
        if let Some(rem) = mid.strip_prefix(pfx) {
            return Some((HarmQuality::Maj, Some(ext), rem, vec![HarmMod::AltSharp5]));
        }
    }
    // Order matters: longest / most specific prefixes first, preserving case for `M` vs `m`.
    let table: &[(&str, HarmQuality, Option<HarmExt>, bool)] = &[
        // Minor-major
        (
            "m(maj7)6/9",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext69),
            false,
        ),
        (
            "m(maj7)69",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext69),
            false,
        ),
        (
            "m(maj6/9)",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext69),
            false,
        ),
        (
            "min(maj6/9)",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext69),
            false,
        ),
        ("mmaj6/9", HarmQuality::MinMaj, Some(HarmExt::Ext69), false),
        ("m(maj69)", HarmQuality::MinMaj, Some(HarmExt::Ext69), false),
        (
            "min(maj69)",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext69),
            false,
        ),
        ("mmaj69", HarmQuality::MinMaj, Some(HarmExt::Ext69), false),
        (
            "-(maj6/9)",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext69),
            false,
        ),
        ("-maj6/9", HarmQuality::MinMaj, Some(HarmExt::Ext69), false),
        ("m(M6/9)", HarmQuality::MinMaj, Some(HarmExt::Ext69), true),
        ("-(M6/9)", HarmQuality::MinMaj, Some(HarmExt::Ext69), true),
        ("mM6/9", HarmQuality::MinMaj, Some(HarmExt::Ext69), true),
        ("-M6/9", HarmQuality::MinMaj, Some(HarmExt::Ext69), true),
        ("m/maj6/9", HarmQuality::MinMaj, Some(HarmExt::Ext69), false),
        ("m(maj13)", HarmQuality::MinMaj, Some(HarmExt::Ext13), false),
        (
            "min(maj13)",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext13),
            false,
        ),
        ("mmaj13", HarmQuality::MinMaj, Some(HarmExt::Ext13), false),
        ("m(M13)", HarmQuality::MinMaj, Some(HarmExt::Ext13), true),
        ("min(M13)", HarmQuality::MinMaj, Some(HarmExt::Ext13), true),
        ("minM13", HarmQuality::MinMaj, Some(HarmExt::Ext13), true),
        ("-(M13)", HarmQuality::MinMaj, Some(HarmExt::Ext13), true),
        ("m/maj13", HarmQuality::MinMaj, Some(HarmExt::Ext13), false),
        ("m(maj11)", HarmQuality::MinMaj, Some(HarmExt::Ext11), false),
        (
            "min(maj11)",
            HarmQuality::MinMaj,
            Some(HarmExt::Ext11),
            false,
        ),
        ("mmaj11", HarmQuality::MinMaj, Some(HarmExt::Ext11), false),
        ("m(M11)", HarmQuality::MinMaj, Some(HarmExt::Ext11), true),
        ("min(M11)", HarmQuality::MinMaj, Some(HarmExt::Ext11), true),
        ("minM11", HarmQuality::MinMaj, Some(HarmExt::Ext11), true),
        ("-(M11)", HarmQuality::MinMaj, Some(HarmExt::Ext11), true),
        ("m/maj11", HarmQuality::MinMaj, Some(HarmExt::Ext11), false),
        ("m(maj7)/9", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("mmaj7/9", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("m(maj9)", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("min(maj9)", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("mi(maj9)", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("mmaj9", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("mimaj9", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("-(maj9)", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("-maj9", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("m(M9)", HarmQuality::MinMaj, Some(HarmExt::Ext9), true),
        ("min(M9)", HarmQuality::MinMaj, Some(HarmExt::Ext9), true),
        ("minM9", HarmQuality::MinMaj, Some(HarmExt::Ext9), true),
        ("-(M9)", HarmQuality::MinMaj, Some(HarmExt::Ext9), true),
        ("m/maj9", HarmQuality::MinMaj, Some(HarmExt::Ext9), false),
        ("m(maj7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("min(maj7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("mi(maj7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("minmaj7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("mmaj7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("mimaj7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m(M7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("min(M7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("Min(M7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("mi(M7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("Mi(M7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("mM7", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("minM7", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("MinM7", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("miM7", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("MiM7", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("-(maj7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("-maj7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("-(M7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("-M7", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("m/maj7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m7M", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("min7M", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("-7M", HarmQuality::MinMaj, Some(HarmExt::Ext7), true),
        ("m(+7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m+7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("min+7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("-+7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m(nat7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("min(nat7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("-(nat7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m(n7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("min(n7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("-(n7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("mn7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m(#7)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m#7", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("m(maj6)", HarmQuality::MinMaj, Some(HarmExt::Ext6), false),
        ("min(maj6)", HarmQuality::MinMaj, Some(HarmExt::Ext6), false),
        ("mmaj6", HarmQuality::MinMaj, Some(HarmExt::Ext6), false),
        ("-(maj6)", HarmQuality::MinMaj, Some(HarmExt::Ext6), false),
        ("-maj6", HarmQuality::MinMaj, Some(HarmExt::Ext6), false),
        ("m(M6)", HarmQuality::MinMaj, Some(HarmExt::Ext6), true),
        ("-(M6)", HarmQuality::MinMaj, Some(HarmExt::Ext6), true),
        ("mM6", HarmQuality::MinMaj, Some(HarmExt::Ext6), true),
        ("-M6", HarmQuality::MinMaj, Some(HarmExt::Ext6), true),
        ("m/maj6", HarmQuality::MinMaj, Some(HarmExt::Ext6), false),
        ("m(maj)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("min(maj)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("mi(maj)", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("minmaj", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("mmaj", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        ("-maj", HarmQuality::MinMaj, Some(HarmExt::Ext7), false),
        // Half-diminished
        ("halfdim", HarmQuality::HalfDim, None, false),
        ("m7(b5)", HarmQuality::HalfDim, None, false),
        ("min7(b5)", HarmQuality::HalfDim, None, false),
        ("-7(b5)", HarmQuality::HalfDim, None, false),
        ("m7b5", HarmQuality::HalfDim, None, false),
        ("m7-5", HarmQuality::HalfDim, None, false),
        ("min7b5", HarmQuality::HalfDim, None, false),
        ("-7b5", HarmQuality::HalfDim, None, false),
        // 6/9
        ("maj6/9", HarmQuality::Maj, Some(HarmExt::Ext69), false),
        ("maj69", HarmQuality::Maj, Some(HarmExt::Ext69), false),
        ("M6/9", HarmQuality::Maj, Some(HarmExt::Ext69), true),
        ("m6/9", HarmQuality::Min, Some(HarmExt::Ext69), false),
        ("min6/9", HarmQuality::Min, Some(HarmExt::Ext69), false),
        ("-6/9", HarmQuality::Min, Some(HarmExt::Ext69), false),
        ("m69", HarmQuality::Min, Some(HarmExt::Ext69), false),
        ("min69", HarmQuality::Min, Some(HarmExt::Ext69), false),
        ("-69", HarmQuality::Min, Some(HarmExt::Ext69), false),
        ("6/9", HarmQuality::Maj, Some(HarmExt::Ext69), false),
        ("69", HarmQuality::Maj, Some(HarmExt::Ext69), false),
        // Suspended
        ("13sus4", HarmQuality::Sus4, Some(HarmExt::Ext13), false),
        ("13sus2", HarmQuality::Sus2, Some(HarmExt::Ext13), false),
        ("13sus", HarmQuality::Sus4, Some(HarmExt::Ext13), false),
        ("11sus4", HarmQuality::Sus4, Some(HarmExt::Ext11), false),
        ("11sus2", HarmQuality::Sus2, Some(HarmExt::Ext11), false),
        ("11sus", HarmQuality::Sus4, Some(HarmExt::Ext11), false),
        ("9sus4", HarmQuality::Sus4, Some(HarmExt::Ext9), false),
        ("9sus2", HarmQuality::Sus2, Some(HarmExt::Ext9), false),
        ("9sus", HarmQuality::Sus4, Some(HarmExt::Ext9), false),
        ("7sus4", HarmQuality::Sus4, Some(HarmExt::Ext7), false),
        ("7sus2", HarmQuality::Sus2, Some(HarmExt::Ext7), false),
        ("7sus", HarmQuality::Sus4, Some(HarmExt::Ext7), false),
        ("6sus4", HarmQuality::Sus4, Some(HarmExt::Ext6), false),
        ("6sus2", HarmQuality::Sus2, Some(HarmExt::Ext6), false),
        ("sus47", HarmQuality::Sus4, Some(HarmExt::Ext7), false),
        ("sus7", HarmQuality::Sus4, Some(HarmExt::Ext7), false),
        ("sus4", HarmQuality::Sus4, None, false),
        ("sus2", HarmQuality::Sus2, None, false),
        ("sus", HarmQuality::Sus4, None, false),
        // Major extensions
        ("maj7/9", HarmQuality::Maj, Some(HarmExt::Ext9), false),
        ("M7/9", HarmQuality::Maj, Some(HarmExt::Ext9), true),
        ("maj13", HarmQuality::Maj, Some(HarmExt::Ext13), false),
        ("M13", HarmQuality::Maj, Some(HarmExt::Ext13), true),
        ("ma13", HarmQuality::Maj, Some(HarmExt::Ext13), false),
        ("maj11", HarmQuality::Maj, Some(HarmExt::Ext11), false),
        ("M11", HarmQuality::Maj, Some(HarmExt::Ext11), true),
        ("ma11", HarmQuality::Maj, Some(HarmExt::Ext11), false),
        ("maj9", HarmQuality::Maj, Some(HarmExt::Ext9), false),
        ("M9", HarmQuality::Maj, Some(HarmExt::Ext9), true),
        ("ma9", HarmQuality::Maj, Some(HarmExt::Ext9), false),
        ("maj7", HarmQuality::Maj, Some(HarmExt::Ext7), false),
        ("M7", HarmQuality::Maj, Some(HarmExt::Ext7), true),
        ("7M", HarmQuality::Maj, Some(HarmExt::Ext7), true),
        ("ma7", HarmQuality::Maj, Some(HarmExt::Ext7), false),
        ("maj6", HarmQuality::Maj, Some(HarmExt::Ext6), false),
        ("M6", HarmQuality::Maj, Some(HarmExt::Ext6), true),
        ("(maj13)", HarmQuality::Maj, Some(HarmExt::Ext13), false),
        ("(maj11)", HarmQuality::Maj, Some(HarmExt::Ext11), false),
        ("(maj9)", HarmQuality::Maj, Some(HarmExt::Ext9), false),
        ("(maj7)", HarmQuality::Maj, Some(HarmExt::Ext7), false),
        ("(maj6)", HarmQuality::Maj, Some(HarmExt::Ext6), false),
        ("(M13)", HarmQuality::Maj, Some(HarmExt::Ext13), true),
        ("(M11)", HarmQuality::Maj, Some(HarmExt::Ext11), true),
        ("(M9)", HarmQuality::Maj, Some(HarmExt::Ext9), true),
        ("(M7)", HarmQuality::Maj, Some(HarmExt::Ext7), true),
        ("(M6)", HarmQuality::Maj, Some(HarmExt::Ext6), true),
        ("(maj)", HarmQuality::Maj, None, false),
        ("(M)", HarmQuality::Maj, None, true),
        ("maj", HarmQuality::Maj, None, false),
        ("ma", HarmQuality::Maj, None, false),
        ("M", HarmQuality::Maj, None, true),
        // Minor extensions
        ("min7/9", HarmQuality::Min, Some(HarmExt::Ext9), false),
        ("mi7/9", HarmQuality::Min, Some(HarmExt::Ext9), false),
        ("m7/9", HarmQuality::Min, Some(HarmExt::Ext9), true),
        ("-7/9", HarmQuality::Min, Some(HarmExt::Ext9), false),
        ("min13", HarmQuality::Min, Some(HarmExt::Ext13), false),
        ("mi13", HarmQuality::Min, Some(HarmExt::Ext13), false),
        ("m13", HarmQuality::Min, Some(HarmExt::Ext13), true),
        ("-13", HarmQuality::Min, Some(HarmExt::Ext13), false),
        ("min11", HarmQuality::Min, Some(HarmExt::Ext11), false),
        ("mi11", HarmQuality::Min, Some(HarmExt::Ext11), false),
        ("m11", HarmQuality::Min, Some(HarmExt::Ext11), true),
        ("-11", HarmQuality::Min, Some(HarmExt::Ext11), false),
        ("min9", HarmQuality::Min, Some(HarmExt::Ext9), false),
        ("mi9", HarmQuality::Min, Some(HarmExt::Ext9), false),
        ("m9", HarmQuality::Min, Some(HarmExt::Ext9), true),
        ("-9", HarmQuality::Min, Some(HarmExt::Ext9), false),
        ("min7", HarmQuality::Min, Some(HarmExt::Ext7), false),
        ("mi7", HarmQuality::Min, Some(HarmExt::Ext7), false),
        ("m7", HarmQuality::Min, Some(HarmExt::Ext7), true),
        ("-7", HarmQuality::Min, Some(HarmExt::Ext7), false),
        ("min6", HarmQuality::Min, Some(HarmExt::Ext6), false),
        ("mi6", HarmQuality::Min, Some(HarmExt::Ext6), false),
        ("m6", HarmQuality::Min, Some(HarmExt::Ext6), true),
        ("-6", HarmQuality::Min, Some(HarmExt::Ext6), false),
        ("min", HarmQuality::Min, None, false),
        ("mi", HarmQuality::Min, None, false),
        ("m", HarmQuality::Min, None, true),
        ("-", HarmQuality::Min, None, false),
        // Diminished / Augmented
        ("dim6/9", HarmQuality::Dim, Some(HarmExt::Ext69), false),
        ("dim69", HarmQuality::Dim, Some(HarmExt::Ext69), false),
        ("o6/9", HarmQuality::Dim, Some(HarmExt::Ext69), false),
        ("o69", HarmQuality::Dim, Some(HarmExt::Ext69), false),
        ("dim13", HarmQuality::Dim, Some(HarmExt::Ext13), false),
        ("o13", HarmQuality::Dim, Some(HarmExt::Ext13), false),
        ("dim11", HarmQuality::Dim, Some(HarmExt::Ext11), false),
        ("o11", HarmQuality::Dim, Some(HarmExt::Ext11), false),
        ("dim9", HarmQuality::Dim, Some(HarmExt::Ext9), false),
        ("o9", HarmQuality::Dim, Some(HarmExt::Ext9), false),
        ("dim7", HarmQuality::Dim, Some(HarmExt::Ext7), false),
        ("o7", HarmQuality::Dim, Some(HarmExt::Ext7), false),
        ("dim6", HarmQuality::Dim, Some(HarmExt::Ext6), false),
        ("o6", HarmQuality::Dim, Some(HarmExt::Ext6), false),
        ("dim", HarmQuality::Dim, None, false),
        ("o", HarmQuality::Dim, None, false),
        ("aug6/9", HarmQuality::Aug, Some(HarmExt::Ext69), false),
        ("aug69", HarmQuality::Aug, Some(HarmExt::Ext69), false),
        ("+6/9", HarmQuality::Aug, Some(HarmExt::Ext69), false),
        ("+69", HarmQuality::Aug, Some(HarmExt::Ext69), false),
        ("aug13", HarmQuality::Aug, Some(HarmExt::Ext13), false),
        ("+13", HarmQuality::Aug, Some(HarmExt::Ext13), false),
        ("aug11", HarmQuality::Aug, Some(HarmExt::Ext11), false),
        ("+11", HarmQuality::Aug, Some(HarmExt::Ext11), false),
        ("aug9", HarmQuality::Aug, Some(HarmExt::Ext9), false),
        ("+9", HarmQuality::Aug, Some(HarmExt::Ext9), false),
        ("aug7", HarmQuality::Aug, Some(HarmExt::Ext7), false),
        ("+7", HarmQuality::Aug, Some(HarmExt::Ext7), false),
        ("7+", HarmQuality::Aug, Some(HarmExt::Ext7), false),
        ("aug6", HarmQuality::Aug, Some(HarmExt::Ext6), false),
        ("+6", HarmQuality::Aug, Some(HarmExt::Ext6), false),
        ("aug", HarmQuality::Aug, None, false),
        ("+", HarmQuality::Aug, None, false),
        // Dominant
        ("dom7", HarmQuality::Dom, Some(HarmExt::Ext7), false),
        ("7/9", HarmQuality::Dom, Some(HarmExt::Ext9), false),
        ("13", HarmQuality::Dom, Some(HarmExt::Ext13), false),
        ("11", HarmQuality::Dom, Some(HarmExt::Ext11), false),
        ("9", HarmQuality::Dom, Some(HarmExt::Ext9), false),
        ("7", HarmQuality::Dom, Some(HarmExt::Ext7), false),
        // Other qualities
        ("(pedal.)", HarmQuality::Ped, None, false),
        ("(pedal)", HarmQuality::Ped, None, false),
        ("(ped.)", HarmQuality::Ped, None, false),
        ("(ped)", HarmQuality::Ped, None, false),
        ("pedal.", HarmQuality::Ped, None, false),
        ("pedal", HarmQuality::Ped, None, false),
        ("ped.", HarmQuality::Ped, None, false),
        ("ped", HarmQuality::Ped, None, false),
        ("6", HarmQuality::Maj, Some(HarmExt::Ext6), false),
        ("5", HarmQuality::Pow, None, false),
        ("4", HarmQuality::Sus4, None, false),
        ("2", HarmQuality::Sus2, None, false),
    ];

    for &(pat, qual, ext, case_sensitive) in table {
        let matched = if case_sensitive {
            mid.strip_prefix(pat)
        } else if mid.len() >= pat.len() && mid[..pat.len()].eq_ignore_ascii_case(pat) {
            Some(&mid[pat.len()..])
        } else {
            None
        };
        if let Some(rem) = matched {
            // Check `omit` before `o` (`Dim`), and do not match `m` on `ma...`,
            // `ma` on `madd...`, `7+` on `7+5/7+9/7+11`, `7/9` on `7/99`,
            // or `-` on `-5` (b5) / `-9` (b9) / `-13` (b13) unless exact minor.
            if pat == "o" && mid.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("omit")) {
                continue;
            }
            if pat == "-" && rem.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                continue;
            }
            if pat == "ma"
                && rem
                    .get(..2)
                    .is_some_and(|p| p.eq_ignore_ascii_case("dd") || p.eq_ignore_ascii_case("lt"))
            {
                continue;
            }
            if (pat == "7+" || pat.ends_with("/9"))
                && rem.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
            {
                continue;
            }
            if (pat == "m" || pat == "M") && rem.starts_with(|c: char| c.is_ascii_alphabetic()) {
                let rem_low = rem.to_ascii_lowercase();
                let is_valid_mod = rem_low.starts_with("add")
                    || rem_low.starts_with("no")
                    || rem_low.starts_with("omit")
                    || rem_low.starts_with("sus")
                    || rem_low.starts_with("alt")
                    || rem_low.starts_with("b5")
                    || rem_low.starts_with("b9")
                    || rem_low.starts_with("b13");
                if !is_valid_mod {
                    continue;
                }
            }
            return Some((qual, ext, rem, Vec::new()));
        }
    }

    if mid.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("alt")) {
        return Some((
            HarmQuality::Dom,
            Some(HarmExt::Ext7),
            &mid[3..],
            vec![HarmMod::AltAlt],
        ));
    }
    let low = mid.to_ascii_lowercase();
    if low.starts_with('(')
        || low.starts_with("add")
        || low.starts_with("no")
        || low.starts_with("omit")
        || low.starts_with("b5")
        || low.starts_with("#5")
        || low.starts_with("b9")
        || low.starts_with("#9")
        || low.starts_with("#11")
        || low.starts_with("b13")
    {
        return Some((HarmQuality::Maj, None, mid, Vec::new()));
    }
    None
}

// ---------------------------------------------------------------------------
// 2. Native beKern v5 Metronome & Tempo (`TEMPO-1`, 355 tokens)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TempoUnit {
    Whole,
    HalfDot,
    Half,
    QuarterDot,
    Quarter,
    EighthDot,
    Eighth,
    SixteenthDot,
    Sixteenth,
}

impl TempoUnit {
    pub fn from_token(tok: &str) -> Option<Self> {
        match tok {
            "tempo-unit-whole" => Some(Self::Whole),
            "tempo-unit-half-dot" => Some(Self::HalfDot),
            "tempo-unit-half" => Some(Self::Half),
            "tempo-unit-quarter-dot" => Some(Self::QuarterDot),
            "tempo-unit-quarter" => Some(Self::Quarter),
            "tempo-unit-eighth-dot" => Some(Self::EighthDot),
            "tempo-unit-eighth" => Some(Self::Eighth),
            "tempo-unit-16th-dot" => Some(Self::SixteenthDot),
            "tempo-unit-16th" => Some(Self::Sixteenth),
            _ => None,
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Self::Whole => "tempo-unit-whole",
            Self::HalfDot => "tempo-unit-half-dot",
            Self::Half => "tempo-unit-half",
            Self::QuarterDot => "tempo-unit-quarter-dot",
            Self::Quarter => "tempo-unit-quarter",
            Self::EighthDot => "tempo-unit-eighth-dot",
            Self::Eighth => "tempo-unit-eighth",
            Self::SixteenthDot => "tempo-unit-16th-dot",
            Self::Sixteenth => "tempo-unit-16th",
        }
    }

    pub fn beat_unit_xml(self) -> &'static str {
        match self {
            Self::Whole => "whole",
            Self::HalfDot | Self::Half => "half",
            Self::QuarterDot | Self::Quarter => "quarter",
            Self::EighthDot | Self::Eighth => "eighth",
            Self::SixteenthDot | Self::Sixteenth => "16th",
        }
    }

    pub fn dots(self) -> usize {
        match self {
            Self::HalfDot | Self::QuarterDot | Self::EighthDot | Self::SixteenthDot => 1,
            _ => 0,
        }
    }

    pub fn quarter_mult(self) -> f64 {
        match self {
            Self::Whole => 4.0,
            Self::HalfDot => 3.0,
            Self::Half => 2.0,
            Self::QuarterDot => 1.5,
            Self::Quarter => 1.0,
            Self::EighthDot => 0.75,
            Self::Eighth => 0.5,
            Self::SixteenthDot => 0.375,
            Self::Sixteenth => 0.25,
        }
    }

    pub fn mscx_sym(self) -> &'static str {
        match self {
            Self::Whole => "metNoteWhole",
            Self::HalfDot | Self::Half => "metNoteHalfUp",
            Self::QuarterDot | Self::Quarter => "metNoteQuarterUp",
            Self::EighthDot | Self::Eighth => "metNote8thUp",
            Self::SixteenthDot | Self::Sixteenth => "metNote16thUp",
        }
    }
}

pub const TEMPO_WORD_TOKENS: &[&str] = &[
    // (A) Core Italian Primary Tempos (14)
    "tempo-grave",
    "tempo-largo",
    "tempo-larghetto",
    "tempo-lento",
    "tempo-adagio",
    "tempo-andante",
    "tempo-andantino",
    "tempo-moderato",
    "tempo-allegretto",
    "tempo-allegro",
    "tempo-vivace",
    "tempo-vivo",
    "tempo-presto",
    "tempo-prestissimo",
    // (B) Italian Modifiers, Connectors & Character (30)
    "tempo-maestoso",
    "tempo-molto",
    "tempo-poco",
    "tempo-non",
    "tempo-troppo",
    "tempo-tanto",
    "tempo-ma",
    "tempo-assai",
    "tempo-con",
    "tempo-moto",
    "tempo-brio",
    "tempo-fuoco",
    "tempo-spirito",
    "tempo-e",
    "tempo-piu",
    "tempo-meno",
    "tempo-subito",
    "tempo-quasi",
    "tempo-mosso",
    "tempo-cantabile",
    "tempo-espressivo",
    "tempo-sostenuto",
    "tempo-grazioso",
    "tempo-animato",
    "tempo-tranquillo",
    "tempo-agitato",
    "tempo-giusto",
    "tempo-comodo",
    "tempo-dolce",
    "tempo-appassionato",
    // (C) Structural / Tempo-Return & Pacing (9)
    "tempo-a-tempo",
    "tempo-tempo-i",
    "tempo-in-tempo",
    "tempo-alla-breve",
    "tempo-di-marcia",
    "tempo-rubato",
    "tempo-rit",
    "tempo-rall",
    "tempo-accel",
    // (D) Jazz / Big Band / Pop / Dance Styles (15)
    "tempo-swing",
    "tempo-med",
    "tempo-medium",
    "tempo-slow",
    "tempo-fast",
    "tempo-bright",
    "tempo-jazz",
    "tempo-ballad",
    "tempo-bossa",
    "tempo-latin",
    "tempo-waltz",
    "tempo-funk",
    "tempo-rock",
    "tempo-shuffle",
    "tempo-march",
    // (E) High-Frequency German/French Core (5)
    "tempo-langsam",
    "tempo-massig",
    "tempo-bewegt",
    "tempo-ruhig",
    "tempo-lent",
    // (F) TEMPO-999 German Expansion (74)
    "tempo-und",
    "tempo-nicht",
    "tempo-sehr",
    "tempo-etwas",
    "tempo-ziemlich",
    "tempo-zu",
    "tempo-geschwind",
    "tempo-lebhaft",
    "tempo-schnell",
    "tempo-mit",
    "tempo-doch",
    "tempo-zart",
    "tempo-rasch",
    "tempo-munter",
    "tempo-bewegung",
    "tempo-leise",
    "tempo-innig",
    "tempo-frisch",
    "tempo-ausdrucksvoll",
    "tempo-sanft",
    "tempo-lieblich",
    "tempo-leidenschaftlich",
    "tempo-feierlich",
    "tempo-getragen",
    "tempo-angenehm",
    "tempo-drangend",
    "tempo-frohlich",
    "tempo-leicht",
    "tempo-fliessend",
    "tempo-zuruckhaltend",
    "tempo-marschtempo",
    "tempo-feurig",
    "tempo-gehalten",
    "tempo-kraftig",
    "tempo-schleppend",
    "tempo-breit",
    "tempo-einfach",
    "tempo-lebendig",
    "tempo-unruhig",
    "tempo-langsamer",
    "tempo-lebhafter",
    "tempo-breiter",
    "tempo-bewegter",
    "tempo-immer",
    "tempo-aber",
    "tempo-zartlich",
    "tempo-sturmisch",
    "tempo-wiegend",
    "tempo-heiter",
    "tempo-anmutig",
    "tempo-klagend",
    "tempo-ruhevoll",
    "tempo-ausserst",
    "tempo-ruhiger",
    "tempo-zierlich",
    "tempo-schwebend",
    "tempo-belebt",
    "tempo-still",
    "tempo-heimlich",
    "tempo-schwer",
    "tempo-sanfter",
    "tempo-sanfte",
    "tempo-gehende",
    "tempo-warnend",
    "tempo-inniger",
    "tempo-empfindung",
    "tempo-leidenschaft",
    "tempo-traumend",
    "tempo-schwarmerisch",
    "tempo-schwermutig",
    "tempo-wehmutig",
    "tempo-lassig",
    "tempo-majestatisch",
    "tempo-erhaben",
    // (G) TEMPO-999 French Expansion (48)
    "tempo-et",
    "tempo-un",
    "tempo-tres",
    "tempo-assez",
    "tempo-peu",
    "tempo-plus",
    "tempo-moins",
    "tempo-modere",
    "tempo-moderement",
    "tempo-anime",
    "tempo-animez",
    "tempo-vite",
    "tempo-lentement",
    "tempo-sans",
    "tempo-lenteur",
    "tempo-soutenu",
    "tempo-calme",
    "tempo-vif",
    "tempo-decide",
    "tempo-leger",
    "tempo-gracieux",
    "tempo-gracieusement",
    "tempo-de",
    "tempo-pas",
    "tempo-trop",
    "tempo-retenu",
    "tempo-cedez",
    "tempo-mouvement",
    "tempo-mouvemente",
    "tempo-largement",
    "tempo-avec",
    "tempo-doux",
    "tempo-bien",
    "tempo-simplement",
    "tempo-charme",
    "tempo-souplesse",
    "tempo-marche",
    "tempo-valse",
    "tempo-prelude",
    "tempo-menuet",
    "tempo-rondeau",
    "tempo-hate",
    "tempo-reveur",
    "tempo-libre",
    "tempo-toujours",
    "tempo-souplement",
    "tempo-infiniment",
    "tempo-caressant",
    // (H) TEMPO-999 Italian & Classical Expansion (82)
    "tempo-tempo",
    "tempo-espressione",
    "tempo-ed",
    "tempo-di",
    "tempo-a",
    "tempo-in",
    "tempo-spiritoso",
    "tempo-leggiero",
    "tempo-grazia",
    "tempo-grazie",
    "tempo-pesante",
    "tempo-anima",
    "tempo-teneramente",
    "tempo-ritenuto",
    "tempo-allargando",
    "tempo-energico",
    "tempo-tardante",
    "tempo-l-istesso",
    "tempo-scherzando",
    "tempo-marcato",
    "tempo-doloroso",
    "tempo-deciso",
    "tempo-semplice",
    "tempo-calando",
    "tempo-marziale",
    "tempo-mesto",
    "tempo-sempre",
    "tempo-ben",
    "tempo-risoluto",
    "tempo-giocoso",
    "tempo-stringendo",
    "tempo-lirico",
    "tempo-stretto",
    "tempo-stretta",
    "tempo-lusinghando",
    "tempo-tenerezza",
    "tempo-placido",
    "tempo-amore",
    "tempo-misterioso",
    "tempo-legato",
    "tempo-stentate",
    "tempo-piacere",
    "tempo-furioso",
    "tempo-brillante",
    "tempo-nobilmente",
    "tempo-grandioso",
    "tempo-gusto",
    "tempo-capriccioso",
    "tempo-amoroso",
    "tempo-senza",
    "tempo-calmo",
    "tempo-calmato",
    "tempo-primo",
    "tempo-tosto",
    "tempo-tenuto",
    "tempo-affettuoso",
    "tempo-affetto",
    "tempo-tristezza",
    "tempo-triste",
    "tempo-funebre",
    "tempo-melancolico",
    "tempo-delicatissimo",
    "tempo-rigore",
    "tempo-bizarro",
    "tempo-vita",
    "tempo-minore",
    "tempo-aria",
    "tempo-marcia",
    "tempo-alla",
    "tempo-ad",
    "tempo-libitum",
    "tempo-lentezza",
    "tempo-duolo",
    "tempo-disperando",
    "tempo-mistico",
    "tempo-posato",
    "tempo-ritmico",
    "tempo-courante",
    "tempo-sarabande",
    "tempo-gigue",
    "tempo-trio",
    "tempo-dim",
    // (I) TEMPO-999 English / BigBand / Jazz / Pop Expansion (55)
    "tempo-medium-up",
    "tempo-up-tempo",
    "tempo-laid-back",
    "tempo-blues",
    "tempo-bebop",
    "tempo-samba",
    "tempo-groove",
    "tempo-groovy",
    "tempo-relaxed",
    "tempo-straight",
    "tempo-even",
    "tempo-driving",
    "tempo-steady",
    "tempo-lively",
    "tempo-with",
    "tempo-slowly",
    "tempo-slower",
    "tempo-faster",
    "tempo-freely",
    "tempo-free",
    "tempo-lightly",
    "tempo-light",
    "tempo-brisk",
    "tempo-briskly",
    "tempo-broadly",
    "tempo-gently",
    "tempo-flowing",
    "tempo-solemnly",
    "tempo-majestically",
    "tempo-boldly",
    "tempo-gracefully",
    "tempo-animation",
    "tempo-energetic",
    "tempo-moderate",
    "tempo-moderately",
    "tempo-very",
    "tempo-around",
    "tempo-about",
    "tempo-crisply",
    "tempo-regally",
    "tempo-cheerfully",
    "tempo-mysterious",
    "tempo-fanfare",
    "tempo-air",
    "tempo-expression",
    "tempo-and",
    "tempo-the",
    "tempo-time",
    "tempo-soft",
    "tempo-jolly",
    "tempo-deliberate",
    "tempo-romantic",
    "tempo-walking",
    "tempo-bpm",
    "tempo-hip-hop",
];

fn lookup_tempo_word_token(tok: &str) -> Option<&'static str> {
    TEMPO_WORD_TOKENS.iter().copied().find(|&w| w == tok)
}

fn parse_bpm_digit(tok: &str) -> Option<u32> {
    match tok {
        "bpm-0" => Some(0),
        "bpm-1" => Some(1),
        "bpm-2" => Some(2),
        "bpm-3" => Some(3),
        "bpm-4" => Some(4),
        "bpm-5" => Some(5),
        "bpm-6" => Some(6),
        "bpm-7" => Some(7),
        "bpm-8" => Some(8),
        "bpm-9" => Some(9),
        _ => None,
    }
}

pub fn is_tempo_v5_token(tok: &str) -> bool {
    matches!(
        tok,
        "<tempo-open>" | "<tempo-close>" | "bpm-ca" | "bpm-dash"
    ) || TempoUnit::from_token(tok).is_some()
        || parse_bpm_digit(tok).is_some()
        || lookup_tempo_word_token(tok).is_some()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedMetronomeV5 {
    pub unit: TempoUnit,
    pub circa: bool,
    pub bpm1: u32,
    pub bpm2: Option<u32>,
}

impl ParsedMetronomeV5 {
    pub fn per_minute_string(&self) -> String {
        let mut s = String::new();
        if self.circa {
            s.push_str("ca. ");
        }
        let _ = write!(s, "{}", self.bpm1);
        if let Some(b2) = self.bpm2 {
            let _ = write!(s, "-{b2}");
        }
        s
    }

    pub fn quarter_bpm(&self) -> f64 {
        let bpm_mid = match self.bpm2 {
            Some(b2) => (self.bpm1 as f64 + b2 as f64) * 0.5,
            None => self.bpm1 as f64,
        };
        bpm_mid * self.unit.quarter_mult()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTempoV5 {
    pub word_tokens: Vec<&'static str>,
    pub metronome: Option<ParsedMetronomeV5>,
}

impl ParsedTempoV5 {
    pub fn canonical_tokens(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.word_tokens.len() + 10);
        for &w in &self.word_tokens {
            out.push(w.to_string());
        }
        if let Some(m) = &self.metronome {
            out.push(m.unit.token().to_string());
            if m.circa {
                out.push("bpm-ca".to_string());
            }
            for ch in m.bpm1.to_string().chars() {
                out.push(format!("bpm-{ch}"));
            }
            if let Some(b2) = m.bpm2 {
                out.push("bpm-dash".to_string());
                for ch in b2.to_string().chars() {
                    out.push(format!("bpm-{ch}"));
                }
            }
        }
        out
    }

    pub fn format_words(&self) -> Option<String> {
        if self.word_tokens.is_empty() {
            return None;
        }
        let mut parts = Vec::with_capacity(self.word_tokens.len());
        for (idx, &tok) in self.word_tokens.iter().enumerate() {
            parts.push(render_tempo_word(tok, idx == 0));
        }
        Some(parts.join(" "))
    }
}

fn render_tempo_word(tok: &str, is_first: bool) -> String {
    match tok {
        "tempo-a-tempo" => "a tempo".to_string(),
        "tempo-in-tempo" => "in tempo".to_string(),
        "tempo-alla-breve" => "alla breve".to_string(),
        "tempo-rit" => "rit.".to_string(),
        "tempo-rall" => "rall.".to_string(),
        "tempo-accel" => "accel.".to_string(),
        "tempo-tempo-i" => "Tempo I".to_string(),
        "tempo-di-marcia" => {
            if is_first {
                "Tempo di marcia".to_string()
            } else {
                "di marcia".to_string()
            }
        }
        "tempo-med" => "Med.".to_string(),
        "tempo-piu" => "più".to_string(),
        "tempo-massig" => "Mässig".to_string(),
        "tempo-l-istesso" => {
            if is_first {
                "L'istesso".to_string()
            } else {
                "l'istesso".to_string()
            }
        }
        "tempo-dim" => "dim.".to_string(),
        "tempo-bpm" => "BPM".to_string(),
        "tempo-swing" | "tempo-jazz" | "tempo-ballad" | "tempo-bossa" | "tempo-latin"
        | "tempo-waltz" | "tempo-funk" | "tempo-rock" | "tempo-shuffle" | "tempo-march" => {
            let base = tok.strip_prefix("tempo-").unwrap_or(tok);
            let mut chars = base.chars();
            match chars.next() {
                Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        }
        _ => {
            let base = tok.strip_prefix("tempo-").unwrap_or(tok);
            if is_first {
                let mut chars = base.chars();
                match chars.next() {
                    Some(c) => format!("{}{}", c.to_ascii_uppercase(), chars.as_str()),
                    None => String::new(),
                }
            } else {
                base.to_string()
            }
        }
    }
}

fn parse_bpm_digits(toks: &[&str], idx: &mut usize) -> Result<u32, String> {
    let Some(d1) = toks.get(*idx).and_then(|&t| parse_bpm_digit(t)) else {
        return Err(format!("expected bpm-1..9, got {:?}", toks.get(*idx)));
    };
    if d1 == 0 {
        return Err("BPM cannot start with bpm-0".to_string());
    }
    *idx += 1;
    let Some(d2) = toks.get(*idx).and_then(|&t| parse_bpm_digit(t)) else {
        return Err("BPM must have at least 2 digits".to_string());
    };
    *idx += 1;
    let mut val = d1 * 10 + d2;
    if let Some(d3) = toks.get(*idx).and_then(|&t| parse_bpm_digit(t)) {
        val = val * 10 + d3;
        *idx += 1;
    }
    if !(10..=500).contains(&val) {
        return Err(format!("BPM {val} outside [10, 500]"));
    }
    Ok(val)
}

pub fn parse_tempo_v5_tokens(toks: &[&str], lenient: bool) -> Result<ParsedTempoV5, String> {
    if toks.is_empty() {
        return Err("empty <tempo-open>..<tempo-close> span".to_string());
    }
    let mut i = 0usize;
    let mut word_tokens: Vec<&'static str> = Vec::new();
    while let Some(&t) = toks.get(i) {
        let Some(w) = lookup_tempo_word_token(t) else {
            break;
        };
        if word_tokens.len() >= 8 {
            if !lenient {
                return Err("tempo word sequence exceeds 8 tokens".to_string());
            }
        } else {
            word_tokens.push(w);
        }
        i += 1;
    }
    let mut metronome = None;
    if let Some(&t) = toks.get(i) {
        if let Some(unit) = TempoUnit::from_token(t) {
            i += 1;
            let mut circa = false;
            if toks.get(i).copied() == Some("bpm-ca") {
                circa = true;
                i += 1;
            }
            match parse_bpm_digits(toks, &mut i) {
                Ok(bpm1) => {
                    let mut bpm2 = None;
                    if toks.get(i).copied() == Some("bpm-dash") {
                        i += 1;
                        match parse_bpm_digits(toks, &mut i) {
                            Ok(b2) => {
                                if b2 <= bpm1 && !lenient {
                                    return Err(format!(
                                        "BPM range upper bound {b2} must exceed {bpm1}"
                                    ));
                                }
                                if b2 > bpm1 {
                                    bpm2 = Some(b2);
                                }
                            }
                            Err(e) if !lenient => return Err(e),
                            Err(_) => {}
                        }
                    }
                    metronome = Some(ParsedMetronomeV5 {
                        unit,
                        circa,
                        bpm1,
                        bpm2,
                    });
                }
                Err(e) if !lenient => return Err(e),
                Err(_) => {
                    if word_tokens.is_empty() {
                        return Err("malformed metronome in <tempo-open>".to_string());
                    }
                }
            }
        }
    }
    if i < toks.len() && !lenient {
        return Err(format!("unexpected tempo token {:?}", toks[i]));
    }
    if word_tokens.is_empty() && metronome.is_none() {
        return Err("empty tempo span".to_string());
    }
    Ok(ParsedTempoV5 {
        word_tokens,
        metronome,
    })
}

pub fn write_tempo_v5_musicxml(
    out: &mut String,
    p: &ParsedTempoV5,
    offset_ticks: Option<i64>,
    staff_num: Option<u32>,
) {
    out.push_str("      <direction placement=\"above\">");
    if let Some(words) = p.format_words() {
        out.push_str("<direction-type><words>");
        write_escaped_xml(out, &words);
        out.push_str("</words></direction-type>");
    }
    if let Some(m) = &p.metronome {
        let _ = write!(
            out,
            "<direction-type><metronome><beat-unit>{}</beat-unit>",
            m.unit.beat_unit_xml()
        );
        for _ in 0..m.unit.dots() {
            out.push_str("<beat-unit-dot/>");
        }
        out.push_str("<per-minute>");
        write_escaped_xml(out, &m.per_minute_string());
        out.push_str("</per-minute></metronome></direction-type>");
    }
    if let Some(off) = offset_ticks.filter(|&o| o != 0) {
        let _ = write!(out, "<offset>{off}</offset>");
    }
    if let Some(st) = staff_num {
        let _ = write!(out, "<staff>{st}</staff>");
    }
    if let Some(m) = &p.metronome {
        let _ = write!(
            out,
            "<sound tempo=\"{}\"/>",
            format_bpm_val(m.quarter_bpm())
        );
    }
    out.push_str("</direction>\n");
}

pub fn write_tempo_v5_mscx(out: &mut String, p: &ParsedTempoV5) {
    let words = p.format_words();
    if let Some(m) = &p.metronome {
        let bps = m.quarter_bpm() / 60.0;
        let bps_raw = format!("{bps:.5}");
        let bps_str = bps_raw.trim_end_matches('0').trim_end_matches('.');
        out.push_str("          <Tempo>\n");
        let _ = writeln!(out, "            <tempo>{bps_str}</tempo>");
        out.push_str("            <followText>1</followText>\n");
        out.push_str("            <text>");
        if let Some(w) = words {
            write_escaped_xml(out, &w);
            out.push(' ');
        }
        let _ = write!(out, "<sym>{}</sym>", m.unit.mscx_sym());
        for _ in 0..m.unit.dots() {
            out.push_str("<sym>metAugmentationDot</sym>");
        }
        out.push_str(" = ");
        write_escaped_xml(out, &m.per_minute_string());
        out.push_str("</text>\n            </Tempo>\n");
    } else if let Some(w) = words {
        out.push_str("          <Tempo>\n            <text>");
        write_escaped_xml(out, &w);
        out.push_str("</text>\n            </Tempo>\n");
    }
}

// ---------------------------------------------------------------------------
// 3. Tempo Canonicalization & 3-Way Routing (TEMPO-1 §4.3)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TempoV5Routing {
    Native(ParsedTempoV5),
    Split {
        native_met: ParsedTempoV5,
        prose_words: String,
    },
    Prose(String),
    TempoEq(String),
    Drop,
}

fn parse_tempo_unit_str(s: &str, allow_digits: bool) -> Option<TempoUnit> {
    let t = s.trim();
    if !allow_digits && matches!(t, "1" | "2." | "2" | "4." | "4" | "8." | "8" | "16." | "16") {
        return None;
    }
    match t {
        "whole" | "w" | "1" | "𝅝" => Some(TempoUnit::Whole),
        "half." | "h." | "2." | "𝅗𝅥." | "\u{1D15E}." => Some(TempoUnit::HalfDot),
        "half" | "h" | "2" | "𝅗𝅥" | "\u{1D15E}" => Some(TempoUnit::Half),
        "quarter." | "q." | "4." | "♩." | "\u{1D15F}." => Some(TempoUnit::QuarterDot),
        "quarter" | "q" | "4" | "♩" | "\u{1D15F}" => Some(TempoUnit::Quarter),
        "eighth." | "e." | "8." | "♪." | "\u{1D160}." => Some(TempoUnit::EighthDot),
        "eighth" | "e" | "8" | "♪" | "\u{1D160}" => Some(TempoUnit::Eighth),
        "16th." | "s." | "16." | "𝅘𝅥𝅯." => Some(TempoUnit::SixteenthDot),
        "16th" | "s" | "16" | "𝅘𝅥𝅯" => Some(TempoUnit::Sixteenth),
        _ => None,
    }
}

fn unit_to_tempo_eq_tokens(u: TempoUnit) -> &'static [&'static str] {
    match u {
        TempoUnit::Whole => &["whole"],
        TempoUnit::HalfDot => &["half", "dot"],
        TempoUnit::Half => &["half"],
        TempoUnit::QuarterDot => &["quarter", "dot"],
        TempoUnit::Quarter => &["quarter"],
        TempoUnit::EighthDot => &["eighth", "dot"],
        TempoUnit::Eighth => &["eighth"],
        TempoUnit::SixteenthDot => &["16th", "dot"],
        TempoUnit::Sixteenth => &["16th"],
    }
}

fn strip_approx_prefix(s: &str) -> (&str, bool) {
    let trimmed = s.trim();
    for pfx in [
        "circa.", "circa ", "approx.", "approx ", "about ", "around ", "ca.", "ca ", "c.",
    ] {
        if trimmed
            .get(..pfx.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(pfx))
        {
            return (trimmed[pfx.len()..].trim(), true);
        }
    }
    (trimmed, false)
}

fn strip_approx_suffix(s: &str) -> (&str, bool) {
    let trimmed = s.trim_end();
    for sfx in [
        "circa.", "circa", "approx.", "approx", "about", "around", "ca.", "ca", "c.",
    ] {
        if trimmed.len() >= sfx.len()
            && trimmed[trimmed.len() - sfx.len()..].eq_ignore_ascii_case(sfx)
        {
            let before = &trimmed[..trimmed.len() - sfx.len()];
            if before.is_empty() || before.ends_with(char::is_whitespace) {
                return (before.trim_end(), true);
            }
        }
    }
    (trimmed, false)
}

fn parse_bpm_rhs(rhs: &str) -> Option<(bool, u32, Option<u32>)> {
    let (mut s, circa) = strip_approx_prefix(rhs);
    s = s.trim_end_matches('.').trim();
    if s.is_empty() {
        return None;
    }
    let norm = s.replace(['–', '—'], "-");
    if let Some((a, b)) = norm.split_once('-') {
        let b1 = parse_exact_bpm_int(a.trim())?;
        let b2 = parse_exact_bpm_int(b.trim())?;
        if b2 > b1 {
            Some((circa, b1, Some(b2)))
        } else {
            None
        }
    } else {
        let b1 = parse_exact_bpm_int(norm.trim())?;
        Some((circa, b1, None))
    }
}

fn parse_exact_bpm_int(s: &str) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let clean = s.strip_suffix(".0").unwrap_or(s).trim_end_matches('.');
    if clean.is_empty() || !clean.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let v: u32 = clean.parse().ok()?;
    (10..=500).contains(&v).then_some(v)
}

fn parse_metronome_rhs_or_paren(s: &str) -> Option<ParsedMetronomeV5> {
    let t = s.trim();
    if let Some((lhs, rhs)) = t.split_once('=') {
        let (lhs_unit, pre_circa) = strip_approx_prefix(lhs);
        let unit = if lhs_unit.is_empty() {
            TempoUnit::Quarter
        } else {
            parse_tempo_unit_str(lhs_unit, true)?
        };
        let (rhs_circa, bpm1, bpm2) = parse_bpm_rhs(rhs)?;
        return Some(ParsedMetronomeV5 {
            unit,
            circa: pre_circa || rhs_circa,
            bpm1,
            bpm2,
        });
    }
    // Check `"ca. 56-63"`, `"56-63"`, `"ca. 96"`, `"120"` (quarter default).
    let (circa, bpm1, bpm2) = parse_bpm_rhs(t)?;
    if circa || bpm2.is_some() || (20..=300).contains(&bpm1) {
        return Some(ParsedMetronomeV5 {
            unit: TempoUnit::Quarter,
            circa,
            bpm1,
            bpm2,
        });
    }
    None
}

fn match_tempo_words(raw: &str) -> Option<Vec<&'static str>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Some(Vec::new());
    }
    let mut toks: Vec<&'static str> = Vec::new();
    let raw_words: Vec<&str> = trimmed.split_whitespace().collect();
    let mut idx = 0usize;
    while idx < raw_words.len() {
        let clean = |w: &str| -> String {
            w.trim_matches([',', ';', ':', '(', ')', '[', ']'])
                .replace('’', "'")
                .replace(['ä', 'Ä', 'à', 'â', 'á', 'À', 'Â', 'Á'], "a")
                .replace(['ö', 'Ö', 'ô', 'ò', 'ó', 'Ô', 'Ò', 'Ó'], "o")
                .replace(['ü', 'Ü', 'ù', 'ú', 'û', 'Ù', 'Ú', 'Û'], "u")
                .replace(['é', 'è', 'ê', 'ë', 'É', 'È', 'Ê', 'Ë'], "e")
                .replace(['î', 'ï', 'ì', 'í', 'Î', 'Ï', 'Ì', 'Í'], "i")
                .replace(['ç', 'Ç'], "c")
                .replace(['ß', 'ẞ'], "ss")
                .to_ascii_lowercase()
        };
        let w0 = clean(raw_words[idx]);
        // Multi-word matches (3-word then 2-word).
        if idx + 2 < raw_words.len() {
            let w1 = clean(raw_words[idx + 1]);
            let w2 = clean(raw_words[idx + 2]);
            let three = format!(
                "{} {} {}",
                w0.trim_end_matches('.'),
                w1.trim_end_matches('.'),
                w2.trim_end_matches('.')
            );
            if three == "tempo di marcia" {
                toks.push("tempo-di-marcia");
                idx += 3;
                continue;
            }
        }
        if idx + 1 < raw_words.len() {
            let w1 = clean(raw_words[idx + 1]);
            let two = format!("{} {}", w0.trim_end_matches('.'), w1.trim_end_matches('.'));
            let multi = match two.as_str() {
                "a tempo" => Some("tempo-a-tempo"),
                "tempo i" | "tempo 1" | "tempo primo" | "1° tempo" | "1º tempo" | "1o tempo"
                | "tempo 1°" | "tempo 1º" => Some("tempo-tempo-i"),
                "in tempo" => Some("tempo-in-tempo"),
                "alla breve" => Some("tempo-alla-breve"),
                "di marcia" => Some("tempo-di-marcia"),
                "medium up" => Some("tempo-medium-up"),
                "up tempo" => Some("tempo-up-tempo"),
                "laid back" => Some("tempo-laid-back"),
                "hip hop" => Some("tempo-hip-hop"),
                _ => None,
            };
            if let Some(mtok) = multi {
                toks.push(mtok);
                idx += 2;
                continue;
            }
        }
        let w0_no_dot = w0.trim_end_matches('.');
        let single = match w0.as_str() {
            // Zero-cost spelling, umlaut-digraph, apostrophe & musical abbreviation aliases
            "piu" => Some("tempo-piu"),
            "massig" | "maessig" => Some("tempo-massig"),
            "froehlich" => Some("tempo-frohlich"),
            "draengend" => Some("tempo-drangend"),
            "zurueckhaltend" => Some("tempo-zuruckhaltend"),
            "kraeftig" => Some("tempo-kraftig"),
            "zaertlich" => Some("tempo-zartlich"),
            "stuermisch" => Some("tempo-sturmisch"),
            "aeusserst" => Some("tempo-ausserst"),
            "traeumend" => Some("tempo-traumend"),
            "schwaermerisch" => Some("tempo-schwarmerisch"),
            "schwermuetig" => Some("tempo-schwermutig"),
            "wehmuetig" => Some("tempo-wehmutig"),
            "laessig" => Some("tempo-lassig"),
            "majestaetisch" => Some("tempo-majestatisch"),
            "commodo" => Some("tempo-comodo"),
            "appassionata" => Some("tempo-appassionato"),
            "l'istesso" | "listesso" => Some("tempo-l-istesso"),
            "leggero" | "legg." | "legg" => Some("tempo-leggiero"),
            "espress." | "espress" | "espr." | "espr" => Some("tempo-espressivo"),
            "sost." | "sost" => Some("tempo-sostenuto"),
            "tranq." | "tranq" => Some("tempo-tranquillo"),
            "graz." | "graz" => Some("tempo-grazioso"),
            "allarg." | "allarg" => Some("tempo-allargando"),
            "string." | "string" => Some("tempo-stringendo"),
            "riten." | "riten" => Some("tempo-ritenuto"),
            "marc." | "marc" => Some("tempo-marcato"),
            "ten." => Some("tempo-tenuto"),
            "mod." => Some("tempo-moderato"),
            "dimin." | "dimin" | "diminuendo" => Some("tempo-dim"),
            "stentato" => Some("tempo-stentate"),
            "bizzarro" => Some("tempo-bizarro"),
            "cal." => Some("tempo-calando"),
            "rub." => Some("tempo-rubato"),
            "anim." => Some("tempo-animato"),
            "dol." => Some("tempo-dolce"),
            "lib." => Some("tempo-libitum"),
            "med." | "med" => Some("tempo-med"),
            "1°tempo" | "1ºtempo" => Some("tempo-tempo-i"),
            "rit." | "rit" | "ritard." | "ritard" | "ritardando" => Some("tempo-rit"),
            "rall." | "rall" | "rallentando" => Some("tempo-rall"),
            "accel." | "accel" | "accelerando" => Some("tempo-accel"),
            "laidback" => Some("tempo-laid-back"),
            "uptempo" => Some("tempo-up-tempo"),
            "hiphop" => Some("tempo-hip-hop"),
            "mediumup" => Some("tempo-medium-up"),
            _ => {
                // Only strip trailing `.` on exact dictionary matches if not a typo like `allrgretto.`
                let cand = format!("tempo-{w0_no_dot}");
                lookup_tempo_word_token(&cand)
            }
        };
        let tok = single?;
        if toks.len() >= 8 {
            return None;
        }
        toks.push(tok);
        idx += 1;
    }
    Some(toks)
}

fn is_corrupt_tempo_fragment(s: &str) -> bool {
    let t = s.trim();
    if t.is_empty() {
        return true;
    }
    if t.starts_with('.') && t[1..].bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    if t.ends_with('=') && parse_tempo_unit_str(&t[..t.len() - 1], true).is_some() {
        return true;
    }
    if t.len() == 1 && !t.chars().all(|c| c.is_ascii_digit()) {
        return true;
    }
    false
}

/// Canonicalize a `<tempo>` string (or a paired list of `<tempo>` strings at the same onset).
pub fn canonicalize_tempo_items_v5(items: &[&str]) -> Vec<TempoV5Routing> {
    let mut word_items: Vec<&str> = Vec::new();
    let mut met_items: Vec<ParsedMetronomeV5> = Vec::new();
    let mut out: Vec<TempoV5Routing> = Vec::new();

    for &raw in items {
        let t = raw.trim();
        if is_corrupt_tempo_fragment(t) {
            continue;
        }
        // Check metric modulation (`unit = unit`).
        if let Some((lhs, rhs)) = t.split_once('=') {
            if let (Some(u1), Some(u2)) = (
                parse_tempo_unit_str(lhs, true),
                parse_tempo_unit_str(rhs, false),
            ) {
                let mut eq = Vec::new();
                eq.extend_from_slice(unit_to_tempo_eq_tokens(u1));
                eq.push("eq-equals");
                eq.extend_from_slice(unit_to_tempo_eq_tokens(u2));
                out.push(TempoV5Routing::TempoEq(eq.join(" ")));
                continue;
            }
        }
        // Pure metronome?
        if let Some(m) = parse_metronome_rhs_or_paren(t) {
            met_items.push(m);
            continue;
        }
        // Parenthesized metronome suffix: `"Lento (ca. 56-63)"`, `"Allegro (132)"`, `"Allegro (♩ = 120)."`.
        let t_paren = t.trim_end_matches('.').trim_end();
        if let Some(stripped) = t_paren.strip_suffix(')') {
            if let Some(open_idx) = stripped.rfind('(') {
                let before = stripped[..open_idx].trim();
                let inside = stripped[open_idx + 1..].trim();
                if let Some(m) = parse_metronome_rhs_or_paren(inside) {
                    if before.is_empty() {
                        met_items.push(m);
                    } else if let Some(wtoks) = match_tempo_words(before) {
                        out.push(TempoV5Routing::Native(ParsedTempoV5 {
                            word_tokens: wtoks,
                            metronome: Some(m),
                        }));
                    } else {
                        out.push(TempoV5Routing::Split {
                            native_met: ParsedTempoV5 {
                                word_tokens: Vec::new(),
                                metronome: Some(m),
                            },
                            prose_words: before.to_string(),
                        });
                    }
                    continue;
                }
            }
        }
        // Inline `words unit=bpm` or `words ca. unit=bpm` (e.g. `"Allegro ♩ = 132"`, `"Med. Jazz ca. quarter=96"`).
        if let Some(eq_pos) = t.find('=') {
            let before_eq = t[..eq_pos].trim_end();
            let after_eq = t[eq_pos + 1..].trim_start();
            if let Some((last_ws, unit_tok)) = before_eq
                .rsplit_once(char::is_whitespace)
                .map(|(a, b)| (Some(a.trim()), b))
                .or(Some((None, before_eq)))
            {
                if let (Some(unit), Some((rhs_circa, bpm1, bpm2))) = (
                    parse_tempo_unit_str(unit_tok, true),
                    parse_bpm_rhs(after_eq),
                ) {
                    let (clean_words, pre_circa) = match last_ws.filter(|s| !s.is_empty()) {
                        Some(w) => {
                            let (stripped_w, c) = strip_approx_suffix(w);
                            ((!stripped_w.is_empty()).then_some(stripped_w), c)
                        }
                        None => (None, false),
                    };
                    let m = ParsedMetronomeV5 {
                        unit,
                        circa: pre_circa || rhs_circa,
                        bpm1,
                        bpm2,
                    };
                    match clean_words {
                        None => met_items.push(m),
                        Some(wpart) => {
                            if let Some(wtoks) = match_tempo_words(wpart) {
                                out.push(TempoV5Routing::Native(ParsedTempoV5 {
                                    word_tokens: wtoks,
                                    metronome: Some(m),
                                }));
                            } else {
                                out.push(TempoV5Routing::Split {
                                    native_met: ParsedTempoV5 {
                                        word_tokens: Vec::new(),
                                        metronome: Some(m),
                                    },
                                    prose_words: wpart.to_string(),
                                });
                            }
                        }
                    }
                    continue;
                }
            }
        }
        word_items.push(t);
    }

    // Pair standalone words + metronome at the same onset when present.
    if !met_items.is_empty() && !word_items.is_empty() {
        let joined_words = word_items.join(" ");
        let first_met = met_items.remove(0);
        if let Some(wtoks) = match_tempo_words(&joined_words) {
            out.push(TempoV5Routing::Native(ParsedTempoV5 {
                word_tokens: wtoks,
                metronome: Some(first_met),
            }));
        } else {
            out.push(TempoV5Routing::Split {
                native_met: ParsedTempoV5 {
                    word_tokens: Vec::new(),
                    metronome: Some(first_met),
                },
                prose_words: joined_words,
            });
        }
        for m in met_items {
            out.push(TempoV5Routing::Native(ParsedTempoV5 {
                word_tokens: Vec::new(),
                metronome: Some(m),
            }));
        }
    } else {
        for w in word_items {
            if let Some(wtoks) = match_tempo_words(w) {
                if !wtoks.is_empty() {
                    out.push(TempoV5Routing::Native(ParsedTempoV5 {
                        word_tokens: wtoks,
                        metronome: None,
                    }));
                }
            } else {
                out.push(TempoV5Routing::Prose(w.to_string()));
            }
        }
        for m in met_items {
            out.push(TempoV5Routing::Native(ParsedTempoV5 {
                word_tokens: Vec::new(),
                metronome: Some(m),
            }));
        }
    }
    out
}
