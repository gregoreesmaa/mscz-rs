//! Conductor-score instrument registry, multilingual alias matching, and
//! opt-in automatic concert-pitch guard.
//!
//! Pure-Rust, zero external crates, WASM-safe.
//!
//! Design contract:
//! - Model-emitted [`crate::FullPartExt::transpose`] is always respected as the
//!   source of truth unless an explicit concert-pitch override is active.
//! - [`resolve_score_instruments`] is strictly **opt-in** (invoked when callers
//!   supply part names, header hints, or explicitly request instrument inference).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{FullPartExt, ScoreInput};

/// Written-to-sounding transposition specification matching MusicXML 3.1
/// `<transpose>` semantics.
///
/// Total written-to-sounding shift (as used in MuseScore 4 `.mscx`
/// `<transposeDiatonic>` / `<transposeChromatic>`):
/// - `total_diatonic() = diatonic + 7 * octave_change`
/// - `total_chromatic() = chromatic + 12 * octave_change`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct TransposeSpec {
    /// Diatonic steps within the octave (e.g. `-1` for Bb, `-5` for Eb Alto Sax, `-4` for Horn in F).
    pub diatonic: i32,
    /// Chromatic semitones within the octave (e.g. `-2` for Bb, `-9` for Eb Alto Sax, `-7` for Horn in F).
    pub chromatic: i32,
    /// Additional octave shift (e.g. `-1` for Tenor/Bari Sax & Contrabass, `+1` for Piccolo, `+2` for Glockenspiel).
    pub octave_change: i32,
}

impl TransposeSpec {
    /// Concert pitch (untransposed, same octave).
    pub const CONCERT: Self = Self {
        diatonic: 0,
        chromatic: 0,
        octave_change: 0,
    };

    /// Construct a new [`TransposeSpec`].
    pub const fn new(diatonic: i32, chromatic: i32, octave_change: i32) -> Self {
        Self {
            diatonic,
            chromatic,
            octave_change,
        }
    }

    /// Total written-to-sounding diatonic shift including octaves.
    pub const fn total_diatonic(self) -> i32 {
        self.diatonic + 7 * self.octave_change
    }

    /// Total written-to-sounding chromatic shift in semitones including octaves.
    pub const fn total_chromatic(self) -> i32 {
        self.chromatic + 12 * self.octave_change
    }

    /// True if this represents zero transposition (concert pitch, same octave).
    pub const fn is_concert(self) -> bool {
        self.diatonic == 0 && self.chromatic == 0 && self.octave_change == 0
    }

    /// True if this is a pure octave-transposing C-instrument (e.g. Piccolo `+12`,
    /// Contrabass/Guitar `-12`, Glockenspiel `+24`).
    pub const fn is_pure_octave(self) -> bool {
        self.diatonic == 0 && self.chromatic == 0 && self.octave_change != 0
    }

    /// Expected written-minus-concert key-signature delta in circle-of-fifths
    /// steps, normalized to `-5..=6`.
    ///
    /// Examples:
    /// - Bb instruments (`chromatic = -2`): `+2` fifths (written D major sounds C major).
    /// - Eb instruments (`chromatic = -9` or `+3`): `+3` fifths (written A major sounds C major).
    /// - F instruments (`chromatic = -7`): `+1` fifth (written G major sounds C major).
    /// - A instruments (`chromatic = -3`): `-3` fifths (written Eb major sounds C major).
    /// - D instruments (`chromatic = +2` or `-10`): `-2` fifths (written Bb major sounds C major).
    /// - C / octave-only instruments (`chromatic = 0`): `0`.
    pub const fn expected_key_delta_fifths(self) -> i32 {
        let r = ((-self.chromatic) * 7).rem_euclid(12);
        if r > 6 {
            r - 12
        } else {
            r
        }
    }
}

/// Canonical instrument specification in the built-in registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstrumentSpec {
    pub id: &'static str,
    pub canonical_name: &'static str,
    pub short_name: &'static str,
    pub musicxml_sound: &'static str,
    /// 1-based General MIDI program number (`1..=128`).
    pub midi_program: u8,
    pub transpose: TransposeSpec,
    pub is_unpitched: bool,
    /// Confirmed C-instrument (including pure-octave C-instruments) eligible to
    /// establish the score's reference concert key `K_ref`.
    pub is_c_reference: bool,
    /// Lowercase ASCII normalized aliases (EN/DE/FR/IT/NL + standard abbreviations).
    pub aliases: &'static [&'static str],
}

/// Summary returned by [`resolve_score_instruments`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResolveSummary {
    /// True if concert pitch was explicitly requested or inferred via cross-part key-signature check.
    pub concert_pitch_detected: bool,
    /// Reference concert key in fifths inferred from C-instruments (if available).
    pub reference_key_fifths: Option<i32>,
    /// Number of parts matched to a canonical [`InstrumentSpec`].
    pub matched_parts: usize,
}

/// Built-in canonical instrument registry (48 instruments: saxes, brass,
/// woodwinds, strings, keys, plucked, mallet/percussion, voices).
pub static INSTRUMENT_REGISTRY: &[InstrumentSpec] = &[
    // --- Saxophones ---
    InstrumentSpec {
        id: "soprano-sax",
        canonical_name: "Soprano Saxophone",
        short_name: "S. Sax.",
        musicxml_sound: "wind.reed.saxophone.soprano",
        midi_program: 65,
        transpose: TransposeSpec::new(-1, -2, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "soprano sax",
            "soprano saxophone",
            "sopranosax",
            "sopransax",
            "sopransaxophon",
            "sax soprano",
            "saxophone soprano",
            "saxofono soprano",
            "bb soprano sax",
            "s sax",
            "ssx",
            "sop sax",
        ],
    },
    InstrumentSpec {
        id: "alto-sax",
        canonical_name: "Alto Saxophone",
        short_name: "A. Sax.",
        musicxml_sound: "wind.reed.saxophone.alto",
        midi_program: 66,
        transpose: TransposeSpec::new(-5, -9, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "alto sax",
            "alto saxophone",
            "altosax",
            "altsax",
            "altsaxophon",
            "alt sax",
            "alt saxophon",
            "sax alto",
            "saxophone alto",
            "saxofono contralto",
            "sax contralto",
            "eb alto sax",
            "eb alto saxophone",
            "a sax",
            "asx",
            "altosaxofoon",
            "altsaxofoon",
        ],
    },
    InstrumentSpec {
        id: "tenor-sax",
        canonical_name: "Tenor Saxophone",
        short_name: "T. Sax.",
        musicxml_sound: "wind.reed.saxophone.tenor",
        midi_program: 67,
        transpose: TransposeSpec::new(-1, -2, -1),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "tenor sax",
            "tenor saxophone",
            "tenorsax",
            "tenorsaxophon",
            "tenor saxophon",
            "sax tenor",
            "saxophone tenor",
            "saxofono tenore",
            "sax tenore",
            "bb tenor sax",
            "bb tenor saxophone",
            "t sax",
            "tsx",
            "tenorsaxofoon",
        ],
    },
    InstrumentSpec {
        id: "baritone-sax",
        canonical_name: "Baritone Saxophone",
        short_name: "B. Sax.",
        musicxml_sound: "wind.reed.saxophone.baritone",
        midi_program: 68,
        transpose: TransposeSpec::new(-5, -9, -1),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "baritone sax",
            "baritone saxophone",
            "bari sax",
            "barisax",
            "baritonsax",
            "baritonsaxophon",
            "bariton sax",
            "sax baryton",
            "saxophone baryton",
            "saxofono baritono",
            "sax baritono",
            "eb baritone sax",
            "eb baritone saxophone",
            "b sax",
            "bsx",
            "baritonsaxofoon",
        ],
    },
    // --- Brass ---
    InstrumentSpec {
        id: "trumpet-c",
        canonical_name: "Trumpet in C",
        short_name: "C Tpt.",
        musicxml_sound: "brass.trumpet.c",
        midi_program: 57,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "trumpet in c",
            "c trumpet",
            "tpt in c",
            "c tpt",
            "trompete in c",
            "c trompete",
            "trompette en ut",
            "tromba in do",
            "trompet in c",
        ],
    },
    InstrumentSpec {
        id: "trumpet-d",
        canonical_name: "Trumpet in D",
        short_name: "D Tpt.",
        musicxml_sound: "brass.trumpet.d",
        midi_program: 57,
        transpose: TransposeSpec::new(1, 2, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "trumpet in d",
            "d trumpet",
            "tpt in d",
            "trompete in d",
            "d trompete",
            "trompette en re",
            "tromba in re",
        ],
    },
    InstrumentSpec {
        id: "trumpet-eb",
        canonical_name: "Trumpet in Eb",
        short_name: "Eb Tpt.",
        musicxml_sound: "brass.trumpet.eflat",
        midi_program: 57,
        transpose: TransposeSpec::new(2, 3, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "trumpet in eb",
            "eb trumpet",
            "tpt in eb",
            "trompete in es",
            "es trompete",
            "trompette en mib",
            "tromba in mib",
        ],
    },
    InstrumentSpec {
        id: "trumpet-bb",
        canonical_name: "Trumpet in Bb",
        short_name: "Tpt.",
        musicxml_sound: "brass.trumpet.bflat",
        midi_program: 57,
        transpose: TransposeSpec::new(-1, -2, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "trumpet",
            "trumpet in bb",
            "bb trumpet",
            "b flat trumpet",
            "tpt",
            "tpt in bb",
            "bb tpt",
            "trp",
            "trpt",
            "trompete",
            "trompete in b",
            "b trompete",
            "trompette",
            "trompette en sib",
            "tromba",
            "tromba in sib",
            "trompet",
            "trompet in bes",
        ],
    },
    InstrumentSpec {
        id: "cornet-bb",
        canonical_name: "Cornet in Bb",
        short_name: "Cnt.",
        musicxml_sound: "brass.cornet",
        midi_program: 57,
        transpose: TransposeSpec::new(-1, -2, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "cornet",
            "cornet in bb",
            "bb cornet",
            "cnt",
            "kornett",
            "cornet a pistons",
            "cornetto",
        ],
    },
    InstrumentSpec {
        id: "flugelhorn-bb",
        canonical_name: "Flugelhorn",
        short_name: "Flhn.",
        musicxml_sound: "brass.flugelhorn",
        midi_program: 57,
        transpose: TransposeSpec::new(-1, -2, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "flugelhorn",
            "fluegelhorn",
            "flugel",
            "flhn",
            "flh",
            "bugle",
            "bugel",
            "flicorno",
        ],
    },
    InstrumentSpec {
        id: "horn-eb",
        canonical_name: "Horn in Eb",
        short_name: "Hn. (Eb)",
        musicxml_sound: "brass.french-horn",
        midi_program: 61,
        transpose: TransposeSpec::new(-5, -9, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "horn in eb",
            "eb horn",
            "french horn in eb",
            "horn in es",
            "es horn",
            "cor en mib",
            "corno in mib",
        ],
    },
    InstrumentSpec {
        id: "horn-d",
        canonical_name: "Horn in D",
        short_name: "Hn. (D)",
        musicxml_sound: "brass.french-horn",
        midi_program: 61,
        transpose: TransposeSpec::new(-6, -10, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "horn in d",
            "d horn",
            "french horn in d",
            "cor en re",
            "corno in re",
        ],
    },
    InstrumentSpec {
        id: "horn-bb",
        canonical_name: "Horn in Bb",
        short_name: "Hn. (Bb)",
        musicxml_sound: "brass.french-horn",
        midi_program: 61,
        transpose: TransposeSpec::new(-1, -2, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "horn in bb",
            "bb horn",
            "french horn in bb",
            "horn in b",
            "b horn",
            "cor en sib",
            "corno in sib",
        ],
    },
    InstrumentSpec {
        id: "horn-f",
        canonical_name: "Horn in F",
        short_name: "Hn.",
        musicxml_sound: "brass.french-horn",
        midi_program: 61,
        transpose: TransposeSpec::new(-4, -7, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "horn",
            "horn in f",
            "f horn",
            "french horn",
            "french horn in f",
            "hn",
            "hn in f",
            "hrn",
            "waldhorn",
            "cor",
            "cor en fa",
            "corno",
            "corno in fa",
            "hoorn",
            "hoorn in f",
        ],
    },
    InstrumentSpec {
        id: "trombone",
        canonical_name: "Trombone",
        short_name: "Tbn.",
        musicxml_sound: "brass.trombone",
        midi_program: 58,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "trombone",
            "tenor trombone",
            "bass trombone",
            "tbn",
            "trb",
            "posaune",
            "pos",
            "bassposaune",
        ],
    },
    InstrumentSpec {
        id: "euphonium",
        canonical_name: "Euphonium",
        short_name: "Euph.",
        musicxml_sound: "brass.euphonium",
        midi_program: 59,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "euphonium",
            "euph",
            "baritone horn",
            "baritone",
            "tenorhorn",
            "tenorhoorn",
            "barytonhorn",
        ],
    },
    InstrumentSpec {
        id: "tuba",
        canonical_name: "Tuba",
        short_name: "Tba.",
        musicxml_sound: "brass.tuba",
        midi_program: 59,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "tuba",
            "tba",
            "bass tuba",
            "contrabass tuba",
            "sousaphone",
            "basstuba",
        ],
    },
    // --- Woodwinds ---
    InstrumentSpec {
        id: "piccolo",
        canonical_name: "Piccolo",
        short_name: "Picc.",
        musicxml_sound: "wind.flutes.flute.piccolo",
        midi_program: 73,
        transpose: TransposeSpec::new(0, 0, 1),
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "piccolo",
            "picc",
            "piccolo flute",
            "piccoloflote",
            "flauto piccolo",
            "ottavino",
            "kleine flote",
            "petite flute",
        ],
    },
    InstrumentSpec {
        id: "flute",
        canonical_name: "Flute",
        short_name: "Fl.",
        musicxml_sound: "wind.flutes.flute",
        midi_program: 74,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "flute",
            "fl",
            "flote",
            "querflote",
            "flauto",
            "fluit",
            "dwarsfluit",
            "concert flute",
        ],
    },
    InstrumentSpec {
        id: "oboe",
        canonical_name: "Oboe",
        short_name: "Ob.",
        musicxml_sound: "wind.reed.oboe",
        midi_program: 69,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["oboe", "ob", "hautbois", "hobo"],
    },
    InstrumentSpec {
        id: "english-horn",
        canonical_name: "English Horn",
        short_name: "E. Hn.",
        musicxml_sound: "wind.reed.english-horn",
        midi_program: 70,
        transpose: TransposeSpec::new(-4, -7, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "english horn",
            "english horn in f",
            "cor anglais",
            "cor anglais in f",
            "englischhorn",
            "englisch horn",
            "corno inglese",
            "althobo",
            "engelse hoorn",
            "e hn",
            "eh",
        ],
    },
    InstrumentSpec {
        id: "bass-clarinet",
        canonical_name: "Bass Clarinet",
        short_name: "B. Cl.",
        musicxml_sound: "wind.reed.clarinet.bass",
        midi_program: 72,
        transpose: TransposeSpec::new(-1, -2, -1),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "bass clarinet",
            "bass clarinet in bb",
            "bb bass clarinet",
            "b cl",
            "bcl",
            "bassklarinette",
            "bassklarinette in b",
            "clarinette basse",
            "clarinetto basso",
            "basklarinet",
        ],
    },
    InstrumentSpec {
        id: "clarinet-a",
        canonical_name: "Clarinet in A",
        short_name: "Cl. (A)",
        musicxml_sound: "wind.reed.clarinet.a",
        midi_program: 72,
        transpose: TransposeSpec::new(-2, -3, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "clarinet in a",
            "a clarinet",
            "cl in a",
            "klarinette in a",
            "a klarinette",
            "clarinette en la",
            "clarinetto in la",
            "klarinet in a",
        ],
    },
    InstrumentSpec {
        id: "clarinet-eb",
        canonical_name: "Clarinet in Eb",
        short_name: "Eb Cl.",
        musicxml_sound: "wind.reed.clarinet.eflat",
        midi_program: 72,
        transpose: TransposeSpec::new(2, 3, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "clarinet in eb",
            "eb clarinet",
            "cl in eb",
            "klarinette in es",
            "es klarinette",
            "petite clarinette",
            "clarinette en mib",
            "clarinetto in mib",
            "es klarinet",
        ],
    },
    InstrumentSpec {
        id: "clarinet-bb",
        canonical_name: "Clarinet in Bb",
        short_name: "Cl.",
        musicxml_sound: "wind.reed.clarinet.bflat",
        midi_program: 72,
        transpose: TransposeSpec::new(-1, -2, 0),
        is_unpitched: false,
        is_c_reference: false,
        aliases: &[
            "clarinet",
            "clarinet in bb",
            "bb clarinet",
            "b flat clarinet",
            "cl",
            "cl in bb",
            "bb cl",
            "klarinette",
            "klarinette in b",
            "b klarinette",
            "clarinette",
            "clarinette en sib",
            "clarinetto",
            "clarinetto in sib",
            "klarinet",
            "klarinet in bes",
        ],
    },
    InstrumentSpec {
        id: "bassoon",
        canonical_name: "Bassoon",
        short_name: "Bsn.",
        musicxml_sound: "wind.reed.bassoon",
        midi_program: 71,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["bassoon", "bsn", "fagott", "fagotto", "basson", "fagot"],
    },
    // --- Strings ---
    InstrumentSpec {
        id: "violin",
        canonical_name: "Violin",
        short_name: "Vln.",
        musicxml_sound: "strings.violin",
        midi_program: 41,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "violin", "vln", "vl", "violine", "violon", "violino", "viool", "geige",
        ],
    },
    InstrumentSpec {
        id: "viola",
        canonical_name: "Viola",
        short_name: "Vla.",
        musicxml_sound: "strings.viola",
        midi_program: 42,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["viola", "vla", "bratsche", "altviool"],
    },
    InstrumentSpec {
        id: "cello",
        canonical_name: "Violoncello",
        short_name: "Vc.",
        musicxml_sound: "strings.cello",
        midi_program: 43,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["cello", "violoncello", "vc", "vlc", "violoncelle"],
    },
    InstrumentSpec {
        id: "contrabass",
        canonical_name: "Contrabass",
        short_name: "Cb.",
        musicxml_sound: "strings.contrabass",
        midi_program: 44,
        transpose: TransposeSpec::new(0, 0, -1),
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "contrabass",
            "double bass",
            "string bass",
            "upright bass",
            "acoustic bass",
            "cb",
            "db",
            "kontrabass",
            "contrebasse",
            "contrabbasso",
            "contrabas",
        ],
    },
    InstrumentSpec {
        id: "bass-guitar",
        canonical_name: "Bass",
        short_name: "Bass",
        musicxml_sound: "pluck.bass.electric",
        midi_program: 34,
        transpose: TransposeSpec::new(0, 0, -1),
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "bass",
            "bass guitar",
            "electric bass",
            "e bass",
            "el bass",
            "basgitaar",
            "basso elettrico",
            "basse electrique",
        ],
    },
    // --- Keys & Plucked ---
    InstrumentSpec {
        id: "piano",
        canonical_name: "Piano",
        short_name: "Pno.",
        musicxml_sound: "keyboard.piano",
        midi_program: 1,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "piano",
            "pno",
            "pf",
            "klavier",
            "pianoforte",
            "keyboard",
            "keys",
            "electric piano",
        ],
    },
    InstrumentSpec {
        id: "organ",
        canonical_name: "Organ",
        short_name: "Org.",
        musicxml_sound: "keyboard.organ",
        midi_program: 20,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["organ", "org", "orgel", "orgue", "organo"],
    },
    InstrumentSpec {
        id: "harpsichord",
        canonical_name: "Harpsichord",
        short_name: "Hpd.",
        musicxml_sound: "keyboard.harpsichord",
        midi_program: 7,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["harpsichord", "cembalo", "clavecin", "klavecimbel"],
    },
    InstrumentSpec {
        id: "harp",
        canonical_name: "Harp",
        short_name: "Hp.",
        musicxml_sound: "pluck.harp",
        midi_program: 47,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["harp", "hp", "harfe", "harpe", "arpa"],
    },
    InstrumentSpec {
        id: "guitar",
        canonical_name: "Guitar",
        short_name: "Gtr.",
        musicxml_sound: "pluck.guitar",
        midi_program: 25,
        transpose: TransposeSpec::new(0, 0, -1),
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "guitar",
            "gtr",
            "gitarre",
            "guitare",
            "chitarra",
            "gitaar",
            "acoustic guitar",
            "electric guitar",
            "classical guitar",
            "rhythm guitar",
        ],
    },
    // --- Mallet & Percussion ---
    InstrumentSpec {
        id: "glockenspiel",
        canonical_name: "Glockenspiel",
        short_name: "Glk.",
        musicxml_sound: "pitched-percussion.glockenspiel",
        midi_program: 10,
        transpose: TransposeSpec::new(0, 0, 2),
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "glockenspiel",
            "glock",
            "glk",
            "bells",
            "orchestra bells",
            "campanelli",
            "klokkenspel",
        ],
    },
    InstrumentSpec {
        id: "xylophone",
        canonical_name: "Xylophone",
        short_name: "Xyl.",
        musicxml_sound: "pitched-percussion.xylophone",
        midi_program: 14,
        transpose: TransposeSpec::new(0, 0, 1),
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["xylophone", "xyl", "xylophon", "xilofono", "xylofoon"],
    },
    InstrumentSpec {
        id: "vibraphone",
        canonical_name: "Vibraphone",
        short_name: "Vib.",
        musicxml_sound: "pitched-percussion.vibraphone",
        midi_program: 12,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "vibraphone",
            "vibes",
            "vib",
            "vibraphon",
            "vibrafono",
            "vibrafoon",
        ],
    },
    InstrumentSpec {
        id: "marimba",
        canonical_name: "Marimba",
        short_name: "Mrb.",
        musicxml_sound: "pitched-percussion.marimba",
        midi_program: 13,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["marimba", "mrb"],
    },
    InstrumentSpec {
        id: "timpani",
        canonical_name: "Timpani",
        short_name: "Timp.",
        musicxml_sound: "drum.timpani",
        midi_program: 48,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["timpani", "timp", "pauken", "timbales", "pauken"],
    },
    InstrumentSpec {
        id: "drumset",
        canonical_name: "Drumset",
        short_name: "Dr.",
        musicxml_sound: "drum.group.set",
        midi_program: 1,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: true,
        is_c_reference: false,
        aliases: &[
            "drumset",
            "drum set",
            "drums",
            "drum kit",
            "dr",
            "schlagzeug",
            "batterie",
            "percussion",
            "perc",
            "schlagwerk",
            "slagwerk",
        ],
    },
    // --- Voices ---
    InstrumentSpec {
        id: "voice",
        canonical_name: "Voice",
        short_name: "Vo.",
        musicxml_sound: "voice.vocals",
        midi_program: 53,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &[
            "voice",
            "vocal",
            "vocals",
            "singstimme",
            "gesang",
            "voix",
            "voce",
            "zang",
            "choir",
            "chorus",
            "satb",
        ],
    },
    InstrumentSpec {
        id: "soprano",
        canonical_name: "Soprano",
        short_name: "S.",
        musicxml_sound: "voice.soprano",
        midi_program: 53,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["soprano", "sopran", "sop", "sopraan"],
    },
    InstrumentSpec {
        id: "mezzo-soprano",
        canonical_name: "Mezzo-Soprano",
        short_name: "Mz.",
        musicxml_sound: "voice.mezzo-soprano",
        midi_program: 53,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["mezzo soprano", "mezzosoprano", "mezzo"],
    },
    InstrumentSpec {
        id: "alto",
        canonical_name: "Alto",
        short_name: "A.",
        musicxml_sound: "voice.alto",
        midi_program: 53,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["alto", "alt", "contralto"],
    },
    InstrumentSpec {
        id: "tenor",
        canonical_name: "Tenor",
        short_name: "T.",
        musicxml_sound: "voice.tenor",
        midi_program: 53,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["tenor", "ten"],
    },
    InstrumentSpec {
        id: "baritone-voice",
        canonical_name: "Baritone",
        short_name: "Bar.",
        musicxml_sound: "voice.baritone",
        midi_program: 53,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["baritone voice", "bariton", "baryton"],
    },
    InstrumentSpec {
        id: "bass-voice",
        canonical_name: "Bass",
        short_name: "B.",
        musicxml_sound: "voice.bass",
        midi_program: 53,
        transpose: TransposeSpec::CONCERT,
        is_unpitched: false,
        is_c_reference: true,
        aliases: &["bass voice", "vocal bass", "bass-baritone", "bass baritone"],
    },
];

/// Non-instrument score header phrases that should never match an instrument.
const NON_INSTRUMENT_HEADERS: &[&str] = &[
    "partituur",
    "score",
    "full score",
    "conductor",
    "conductor score",
    "partitur",
    "partition",
    "partitura",
    "condensed score",
    "short score",
    "transposed score",
    "concert pitch",
    "score in c",
    "c score",
    "klingend",
    "klingende partitur",
    "partitur in c",
    "en ut",
    "partition en ut",
    "in do",
    "partitura in do",
    "concert score",
];

/// Phrases indicating an explicit score-wide concert-pitch layout.
const CONCERT_PITCH_HINTS: &[&str] = &[
    "concert pitch",
    "score in c",
    "c score",
    "klingend",
    "klingende partitur",
    "partitur in c",
    "en ut",
    "partition en ut",
    "in do",
    "partitura in do",
    "concert score",
    "in c score",
];

fn fold_char(c: char, out: &mut String) {
    match c {
        '♭' => out.push('b'),
        '♯' => out.push('#'),
        'ä' | 'á' | 'à' | 'â' | 'ã' | 'å' | 'Ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Å' => {
            out.push('a')
        }
        'ö' | 'ó' | 'ò' | 'ô' | 'õ' | 'ø' | 'Ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ø' => {
            out.push('o')
        }
        'ü' | 'ú' | 'ù' | 'û' | 'Ü' | 'Ú' | 'Ù' | 'Û' => out.push('u'),
        'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => out.push('e'),
        'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => out.push('i'),
        'ñ' | 'Ñ' => out.push('n'),
        'ç' | 'Ç' => out.push('c'),
        'ß' => out.push_str("ss"),
        c if c.is_ascii_alphanumeric() => out.push(c.to_ascii_lowercase()),
        _ => out.push(' '),
    }
}

fn is_part_number_token(tok: &str) -> bool {
    if tok.is_empty() {
        return false;
    }
    if tok.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    matches!(
        tok,
        "1st" | "2nd" | "3rd" | "4th" | "i" | "ii" | "iii" | "iv" | "v" | "vi"
    )
}

/// Normalize a raw label (lowercase, diacritic-folded, punctuation-stripped,
/// single-spaced, trailing part numbers/Roman numerals stripped).
pub fn normalize_label(raw: &str) -> String {
    let mut folded = String::with_capacity(raw.len());
    for c in raw.chars() {
        fold_char(c, &mut folded);
    }
    let mut toks: Vec<&str> = folded.split_whitespace().collect();
    while let Some(&last) = toks.last() {
        if is_part_number_token(last) {
            toks.pop();
            // Also drop connector left dangling between numbers (e.g. "Horn in F 1 & 2").
            if let Some(&prev) = toks.last() {
                if matches!(prev, "and" | "und" | "et" | "e" | "en") && toks.len() > 1 {
                    let before = toks[toks.len() - 2];
                    if is_part_number_token(before) {
                        toks.pop();
                    }
                }
            }
        } else {
            break;
        }
    }
    toks.join(" ")
}

/// Return true if `raw` is a non-instrument header word (`"Partituur"`, `"Full Score"`, etc.).
pub fn is_non_instrument_header(raw: &str) -> bool {
    let norm = normalize_label(raw);
    norm.is_empty() || NON_INSTRUMENT_HEADERS.contains(&norm.as_str())
}

/// Return true if `hint` explicitly requests a concert-pitch score.
pub fn is_concert_pitch_hint(hint: &str) -> bool {
    let norm = normalize_label(hint);
    if norm.is_empty() {
        return false;
    }
    CONCERT_PITCH_HINTS
        .iter()
        .any(|&h| norm == h || norm.contains(h))
}

/// Return true if a part label explicitly overrides that part to concert pitch
/// (e.g. `"Alto Sax (C)"`, `"Trumpet in C"`, `"Tenor Sax concert"`).
pub fn has_part_concert_override(raw: &str) -> bool {
    let raw_lc = raw.to_ascii_lowercase();
    if raw_lc.contains("(c)")
        || raw_lc.contains("(in c)")
        || raw_lc.contains("(concert)")
        || raw_lc.contains("[c]")
    {
        return true;
    }
    let norm = normalize_label(raw);
    norm.ends_with(" in c")
        || norm.ends_with(" concert")
        || norm.ends_with(" concert pitch")
        || norm.ends_with(" klingend")
        || norm.ends_with(" en ut")
        || norm.ends_with(" in do")
}

/// Strip a trailing per-part concert override suffix so the base instrument can
/// still be recognized (e.g. `"Alto Sax (C)"` -> `"alto sax"`).
fn strip_part_concert_suffix(norm: &str) -> &str {
    for suffix in [
        " concert pitch",
        " concert",
        " klingend",
        " in c",
        " en ut",
        " in do",
        " c",
    ] {
        if let Some(stripped) = norm.strip_suffix(suffix) {
            if !stripped.trim().is_empty() {
                return stripped.trim();
            }
        }
    }
    norm
}

fn levenshtein_bounded(a: &str, b: &str, max_dist: usize) -> Option<usize> {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len().abs_diff(bb.len()) > max_dist {
        return None;
    }
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        let mut row_min = curr[0];
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            let v = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
            curr[j + 1] = v;
            if v < row_min {
                row_min = v;
            }
        }
        if row_min > max_dist {
            return None;
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let d = prev[bb.len()];
    (d <= max_dist).then_some(d)
}

/// Match a raw part/instrument label against [`INSTRUMENT_REGISTRY`].
///
/// Handles case, diacritics, punctuation, multilingual aliases (EN/DE/FR/IT/NL),
/// trailing part numbers (`"Alto Sax 1"`, `"Tpt. 2"`, `"Horn in F 1-2"`), and
/// bounded OCR typo tolerance. Returns `None` for non-instrument header words.
pub fn match_instrument(raw: &str) -> Option<&'static InstrumentSpec> {
    if is_non_instrument_header(raw) {
        return None;
    }
    let norm = normalize_label(raw);
    if norm.is_empty() {
        return None;
    }

    // Pass 1: exact alias match on full normalized label.
    for spec in INSTRUMENT_REGISTRY {
        if spec.aliases.contains(&norm.as_str()) {
            return Some(spec);
        }
    }

    // Pass 1b: if per-part concert override is present (e.g. "Alto Sax (C)"),
    // match the base instrument name.
    if has_part_concert_override(raw) {
        let base = strip_part_concert_suffix(&norm);
        for spec in INSTRUMENT_REGISTRY {
            if spec.aliases.contains(&base) {
                return Some(spec);
            }
        }
    }

    // Pass 2: longest token-aligned alias contained in normalized label
    // (e.g. "Solo Alto Saxophone" -> "alto saxophone", "Bb Trumpet Solo" -> "bb trumpet").
    let mut best_contain: Option<(&'static InstrumentSpec, usize)> = None;
    let padded = format!(" {norm} ");
    for spec in INSTRUMENT_REGISTRY {
        for &alias in spec.aliases {
            if alias.len() < 3 {
                continue;
            }
            let needle = format!(" {alias} ");
            if padded.contains(&needle) {
                let len = alias.len();
                if best_contain.is_none_or(|(_, best)| len > best) {
                    best_contain = Some((spec, len));
                }
            }
        }
    }
    if let Some((spec, _)) = best_contain {
        return Some(spec);
    }

    // Pass 3: bounded OCR typo tolerance (Levenshtein distance <= 1 for len >= 5,
    // <= 2 for len >= 9).
    let max_dist = if norm.len() >= 9 {
        2
    } else if norm.len() >= 5 {
        1
    } else {
        0
    };
    if max_dist > 0 {
        let mut best_fuzzy: Option<(&'static InstrumentSpec, usize, usize)> = None;
        for spec in INSTRUMENT_REGISTRY {
            for &alias in spec.aliases {
                if alias.len() < 5 {
                    continue;
                }
                if let Some(d) = levenshtein_bounded(&norm, alias, max_dist) {
                    let score_better = match best_fuzzy {
                        None => true,
                        Some((_, best_d, best_len)) => {
                            d < best_d || (d == best_d && alias.len() > best_len)
                        }
                    };
                    if score_better {
                        best_fuzzy = Some((spec, d, alias.len()));
                    }
                }
            }
        }
        if let Some((spec, _, _)) = best_fuzzy {
            return Some(spec);
        }
    }

    None
}

fn modal_key(keys: &[i32]) -> Option<i32> {
    if keys.is_empty() {
        return None;
    }
    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for &k in keys {
        *counts.entry(k).or_insert(0) += 1;
    }
    let mut best_k = keys[0];
    let mut best_c = 0usize;
    for &k in keys {
        let c = counts[&k];
        if c > best_c {
            best_c = c;
            best_k = k;
        }
    }
    Some(best_k)
}

/// Parse a mid-piece instrument-change cue (e.g. `"To Flute"`, `"Switch to Clarinet in Bb"`,
/// `"Mut. in Cor Anglais"`, `"Muta in English Horn"`) into its canonical [`InstrumentSpec`].
pub fn parse_inst_change_cue(text: &str) -> Option<&'static InstrumentSpec> {
    let norm = normalize_label(text);
    for prefix in [
        "switch to ",
        "change to ",
        "muta in ",
        "mut in ",
        "to ",
        "take ",
        "nimmt ",
        "prends ",
    ] {
        if let Some(rest) = norm.strip_prefix(prefix) {
            if let Some(spec) = match_instrument(rest) {
                return Some(spec);
            }
        }
    }
    match_instrument(&norm)
}

/// Apply optional comma-separated part names to `score.parts` in order.
/// Blank entries keep the existing part name.
pub fn apply_part_names(score: &mut ScoreInput, csv_names: &str) {
    for (part, raw_name) in score.parts.iter_mut().zip(csv_names.split(',')) {
        let trimmed = raw_name.trim();
        if !trimmed.is_empty() {
            part.name = trimmed.to_string();
        }
    }
}

/// Opt-in conductor-score instrument resolution and automatic concert-pitch guard.
///
/// 1. Matches each part's `name` against [`INSTRUMENT_REGISTRY`], filling
///    missing `short_name`, `instrument_sound`, and `midi_program` on [`FullPartExt`].
/// 2. Checks `page_hints` for explicit concert-pitch overrides (`"Concert Pitch"`,
///    `"Score in C"`, `"Klingend"`, `"Partitur in C"`, `"En ut"`, `"In Do"`),
///    and per-part overrides (`"in C"`, `"(C)"`, `"concert"`).
/// 3. Infers the reference concert key `K_ref` from confirmed C-instruments
///    (fallback: modal non-transposing part key). For each transposing part with
///    `expected_delta != 0`:
///    - If `(part_key - K_ref).rem_euclid(12) == expected_delta.rem_euclid(12)` ->
///      applies full [`TransposeSpec`].
///    - If `(part_key - K_ref).rem_euclid(12) == 0` -> concert pitch detected ->
///      emits NO chromatic/diatonic `<transpose>` (pure-octave C-instruments like
///      Piccolo `+12`, Contrabass/Bass `-12`, Guitar `-12`, Glockenspiel `+24`
///      still retain their octave shift).
/// 4. If `FullPartExt.transpose` was already explicitly set (e.g. emitted by a
///    neural OMR model), it is preserved unless an explicit concert-pitch override
///    is active.
pub fn resolve_score_instruments(score: &mut ScoreInput, page_hints: &[&str]) -> ResolveSummary {
    let score_concert_override = page_hints.iter().any(|h| is_concert_pitch_hint(h));

    let mut matched: Vec<Option<&'static InstrumentSpec>> = score
        .parts
        .iter()
        .map(|p| match_instrument(&p.name))
        .collect();

    // Disambiguate bare "bass" -> vocal `voice.bass` (CONCERT, zero transpose)
    // ONLY when sibling parts in the score include vocal parts
    // (soprano, alto, tenor, voice, choir, chorus).
    if let Some(bass_voice_spec) = INSTRUMENT_REGISTRY
        .iter()
        .find(|s| s.musicxml_sound == "voice.bass")
    {
        for idx in 0..score.parts.len() {
            if normalize_label(&score.parts[idx].name) == "bass" {
                let has_vocal_sibling = matched.iter().enumerate().any(|(j, spec)| {
                    j != idx && spec.is_some_and(|s| s.musicxml_sound.starts_with("voice."))
                });
                if has_vocal_sibling {
                    matched[idx] = Some(bass_voice_spec);
                }
            }
        }
    }

    let part_keys: Vec<i32> = score
        .parts
        .iter()
        .map(|p| {
            p.key_fifths
                .or_else(|| {
                    p.measure_attrs
                        .iter()
                        .find(|a| a.measure == 1)
                        .and_then(|a| a.key_fifths)
                })
                .unwrap_or(score.key_fifths)
        })
        .collect();

    // Infer reference concert key K_ref from confirmed C-instruments,
    // falling back to modal key of non-transposing pitched parts.
    let c_keys: Vec<i32> = matched
        .iter()
        .zip(part_keys.iter())
        .filter_map(|(spec, &k)| spec.filter(|s| s.is_c_reference).map(|_| k))
        .collect();

    let k_ref = modal_key(&c_keys).or_else(|| {
        let non_transposing: Vec<i32> = matched
            .iter()
            .zip(part_keys.iter())
            .filter_map(|(spec, &k)| match spec {
                Some(s) if !s.is_unpitched && s.transpose.expected_key_delta_fifths() == 0 => {
                    Some(k)
                }
                _ => None,
            })
            .collect();
        modal_key(&non_transposing)
    });

    let mut summary = ResolveSummary {
        concert_pitch_detected: score_concert_override,
        reference_key_fifths: k_ref,
        matched_parts: 0,
    };

    for (idx, part) in score.parts.iter_mut().enumerate() {
        let Some(spec) = matched[idx] else {
            continue;
        };
        summary.matched_parts += 1;

        let part_concert_override = has_part_concert_override(&part.name);
        let explicit_concert = score_concert_override || part_concert_override;
        let part_key = part_keys[idx];

        let ext = part
            .full
            .get_or_insert_with(|| Box::new(FullPartExt::default()));

        if ext.short_name.is_none() {
            ext.short_name = Some(spec.short_name.to_string());
        }
        if ext.instrument_sound.is_none() {
            ext.instrument_sound = Some(spec.musicxml_sound.to_string());
        }
        if ext.midi_program.is_none() && !spec.is_unpitched {
            ext.midi_program = Some(spec.midi_program);
        }

        let has_explicit_transpose = ext.transpose.is_some() || ext.transpose_octave.is_some();

        if explicit_concert {
            if spec.transpose.is_pure_octave() {
                ext.transpose = None;
                ext.transpose_octave = Some(spec.transpose.octave_change);
            } else {
                ext.transpose = None;
                ext.transpose_octave = None;
            }
            continue;
        }

        if has_explicit_transpose {
            // Preserve model/caller-provided transposition as source of truth.
            continue;
        }

        let expected_delta = spec.transpose.expected_key_delta_fifths();
        if expected_delta != 0 {
            if let Some(ref_k) = k_ref {
                let diff = (part_key - ref_k).rem_euclid(12);
                if diff == expected_delta.rem_euclid(12) {
                    ext.transpose = Some((spec.transpose.diatonic, spec.transpose.chromatic));
                    ext.transpose_octave =
                        (spec.transpose.octave_change != 0).then_some(spec.transpose.octave_change);
                } else if diff == 0 {
                    // Concert pitch detected via cross-part key-signature agreement.
                    summary.concert_pitch_detected = true;
                    ext.transpose = None;
                    ext.transpose_octave = None;
                } else {
                    // Non-standard key difference (e.g. classical horn without key sig):
                    // fall back to the instrument's canonical transposition.
                    ext.transpose = Some((spec.transpose.diatonic, spec.transpose.chromatic));
                    ext.transpose_octave =
                        (spec.transpose.octave_change != 0).then_some(spec.transpose.octave_change);
                }
            } else {
                ext.transpose = Some((spec.transpose.diatonic, spec.transpose.chromatic));
                ext.transpose_octave =
                    (spec.transpose.octave_change != 0).then_some(spec.transpose.octave_change);
            }
        } else if spec.transpose.is_pure_octave() {
            ext.transpose_octave = Some(spec.transpose.octave_change);
        }
    }

    summary
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        mscx_import::import_mscx, musicxml_import::score_input_from_musicxml, parse_score, to_mscx,
        to_musicxml, NoteInput, PartInput,
    };

    fn dummy_part(name: &str, key_fifths: Option<i32>) -> PartInput {
        PartInput {
            name: name.to_string(),
            notes: vec![NoteInput::note("C4", 0.0, 4.0)],
            key_fifths,
            ..Default::default()
        }
    }

    #[test]
    fn transpose_spec_math() {
        let tenor = TransposeSpec::new(-1, -2, -1);
        assert_eq!(tenor.total_diatonic(), -8);
        assert_eq!(tenor.total_chromatic(), -14);
        assert_eq!(tenor.expected_key_delta_fifths(), 2);

        let bari = TransposeSpec::new(-5, -9, -1);
        assert_eq!(bari.total_diatonic(), -12);
        assert_eq!(bari.total_chromatic(), -21);
        assert_eq!(bari.expected_key_delta_fifths(), 3);

        let horn_f = TransposeSpec::new(-4, -7, 0);
        assert_eq!(horn_f.expected_key_delta_fifths(), 1);

        let cl_a = TransposeSpec::new(-2, -3, 0);
        assert_eq!(cl_a.expected_key_delta_fifths(), -3);

        let picc = TransposeSpec::new(0, 0, 1);
        assert!(picc.is_pure_octave());
        assert_eq!(picc.total_diatonic(), 7);
        assert_eq!(picc.total_chromatic(), 12);
        assert_eq!(picc.expected_key_delta_fifths(), 0);
    }

    #[test]
    fn multilingual_and_ocr_alias_matching() {
        assert_eq!(match_instrument("Alto Sax 1").unwrap().id, "alto-sax");
        assert_eq!(match_instrument("Altsax").unwrap().id, "alto-sax");
        assert_eq!(match_instrument("Tpt. 2").unwrap().id, "trumpet-bb");
        assert_eq!(match_instrument("Trompete in B").unwrap().id, "trumpet-bb");
        assert_eq!(match_instrument("Cor en Fa").unwrap().id, "horn-f");
        assert_eq!(match_instrument("Horn in F 1-2").unwrap().id, "horn-f");
        assert_eq!(
            match_instrument("Klarinette in A").unwrap().id,
            "clarinet-a"
        );
        assert_eq!(match_instrument("Cor Anglais").unwrap().id, "english-horn");
        assert_eq!(match_instrument("Glockenspiel").unwrap().id, "glockenspiel");
        // OCR typo tolerance
        assert_eq!(match_instrument("Trunpet").unwrap().id, "trumpet-bb");
        assert_eq!(match_instrument("Tromborie").unwrap().id, "trombone");
        // Non-instrument header words ignored
        assert!(match_instrument("Partituur").is_none());
        assert!(match_instrument("Full Score").is_none());
        assert!(match_instrument("Conductor").is_none());
        assert!(match_instrument("Partitur").is_none());
        assert!(match_instrument("Score").is_none());
    }

    #[test]
    fn big_band_transposed_score_resolves_all_transpositions() {
        // Concert Bb major (-2 fifths):
        // Alto/Bari Sax (Eb): +3 -> +1 (G major)
        // Tenor Sax / Bb Trumpet (Bb): +2 -> 0 (C major)
        // Piano / Bass / Drums: -2 (Bb major)
        let mut score = ScoreInput {
            title: Some("Big Band Swing".into()),
            key_fifths: -2,
            parts: vec![
                dummy_part("Alto Sax 1", Some(1)),
                dummy_part("Tenor Sax 1", Some(0)),
                dummy_part("Baritone Sax", Some(1)),
                dummy_part("Trumpet 1", Some(0)),
                dummy_part("Piano", Some(-2)),
                dummy_part("Bass", Some(-2)),
                dummy_part("Drums", Some(0)),
            ],
            ..Default::default()
        };

        let summary = resolve_score_instruments(&mut score, &[]);
        assert!(!summary.concert_pitch_detected);
        assert_eq!(summary.reference_key_fifths, Some(-2));
        assert_eq!(summary.matched_parts, 7);

        let alto = score.parts[0].full.as_deref().unwrap();
        assert_eq!(alto.transpose, Some((-5, -9)));
        assert_eq!(alto.transpose_octave, None);
        assert_eq!(alto.short_name.as_deref(), Some("A. Sax."));
        assert_eq!(alto.midi_program, Some(66));

        let tenor = score.parts[1].full.as_deref().unwrap();
        assert_eq!(tenor.transpose, Some((-1, -2)));
        assert_eq!(tenor.transpose_octave, Some(-1));

        let bari = score.parts[2].full.as_deref().unwrap();
        assert_eq!(bari.transpose, Some((-5, -9)));
        assert_eq!(bari.transpose_octave, Some(-1));

        let tpt = score.parts[3].full.as_deref().unwrap();
        assert_eq!(tpt.transpose, Some((-1, -2)));
        assert_eq!(tpt.transpose_octave, None);

        let pno = score.parts[4].full.as_deref().unwrap();
        assert_eq!(pno.transpose, None);
        assert_eq!(pno.transpose_octave, None);

        let bass = score.parts[5].full.as_deref().unwrap();
        assert_eq!(bass.transpose, None);
        assert_eq!(bass.transpose_octave, Some(-1));

        let drums = score.parts[6].full.as_deref().unwrap();
        assert_eq!(drums.transpose, None);
        assert_eq!(drums.midi_program, None);
    }

    #[test]
    fn big_band_concert_pitch_auto_detected_via_key_signatures() {
        // Same big band, but all parts share concert key -2 (Bb major):
        // zero chromatic transposition for saxes/trumpet, Bass STILL -12!
        let mut score = ScoreInput {
            title: Some("Big Band Concert".into()),
            key_fifths: -2,
            parts: vec![
                dummy_part("Alto Sax 1", Some(-2)),
                dummy_part("Tenor Sax 1", Some(-2)),
                dummy_part("Baritone Sax", Some(-2)),
                dummy_part("Trumpet 1", Some(-2)),
                dummy_part("Piano", Some(-2)),
                dummy_part("Bass", Some(-2)),
                dummy_part("Drums", Some(0)),
            ],
            ..Default::default()
        };

        let summary = resolve_score_instruments(&mut score, &[]);
        assert!(summary.concert_pitch_detected);
        assert_eq!(summary.reference_key_fifths, Some(-2));

        for idx in 0..5 {
            let ext = score.parts[idx].full.as_deref().unwrap();
            assert_eq!(ext.transpose, None, "part {idx} should have no transpose");
            assert_eq!(
                ext.transpose_octave, None,
                "part {idx} should have no octave transpose"
            );
            assert!(ext.short_name.is_some());
            assert!(ext.instrument_sound.is_some());
        }
        // Bass retains pure octave shift (-12)
        let bass = score.parts[5].full.as_deref().unwrap();
        assert_eq!(bass.transpose, None);
        assert_eq!(bass.transpose_octave, Some(-1));
    }

    #[test]
    fn explicit_concert_pitch_header_override() {
        let mut score = ScoreInput {
            title: Some("Orchestra".into()),
            key_fifths: 0,
            parts: vec![
                dummy_part("Piccolo", Some(0)),
                dummy_part("Horn in F", Some(1)),
                dummy_part("Clarinet in A", Some(-3)),
                dummy_part("Contrabass", Some(0)),
            ],
            ..Default::default()
        };
        let summary = resolve_score_instruments(&mut score, &["Score in C"]);
        assert!(summary.concert_pitch_detected);
        // Piccolo retains +12, Contrabass retains -12; Horn & Clarinet stripped to concert.
        assert_eq!(
            score.parts[0].full.as_deref().unwrap().transpose_octave,
            Some(1)
        );
        assert_eq!(score.parts[1].full.as_deref().unwrap().transpose, None);
        assert_eq!(score.parts[2].full.as_deref().unwrap().transpose, None);
        assert_eq!(
            score.parts[3].full.as_deref().unwrap().transpose_octave,
            Some(-1)
        );
    }

    #[test]
    fn preserves_explicit_model_transpose_without_concert_override() {
        let mut part = dummy_part("Alto Sax 1", Some(-2));
        part.full = Some(Box::new(FullPartExt {
            transpose: Some((-5, -9)),
            ..Default::default()
        }));
        let mut score = ScoreInput {
            key_fifths: -2,
            parts: vec![part, dummy_part("Piano", Some(-2))],
            ..Default::default()
        };
        resolve_score_instruments(&mut score, &[]);
        // Model's explicit transpose is preserved!
        assert_eq!(
            score.parts[0].full.as_deref().unwrap().transpose,
            Some((-5, -9))
        );
    }

    #[test]
    fn orchestral_musicxml_and_mscx_roundtrip() {
        let mut score_in = ScoreInput {
            title: Some("Symphony".into()),
            key_fifths: 0,
            parts: vec![
                dummy_part("Piccolo", Some(0)),
                dummy_part("Clarinet in A", Some(-3)),
                dummy_part("Horn in F 1-2", Some(1)),
                dummy_part("Contrabass", Some(0)),
            ],
            ..Default::default()
        };
        resolve_score_instruments(&mut score_in, &[]);

        let (score, mut losses) = parse_score(&score_in).unwrap();
        let xml = to_musicxml(&score, &mut losses);
        assert!(xml.contains("<part-abbreviation>Picc.</part-abbreviation>"));
        assert!(xml.contains("<instrument-sound>wind.flutes.flute.piccolo</instrument-sound>"));
        assert!(xml.contains("<midi-program>73</midi-program>"));
        assert!(xml.contains("<octave-change>1</octave-change>"));
        assert!(xml.contains("<diatonic>-2</diatonic><chromatic>-3</chromatic>"));
        assert!(xml.contains("<diatonic>-4</diatonic><chromatic>-7</chromatic>"));
        assert!(xml.contains("<octave-change>-1</octave-change>"));

        let imported_xml = score_input_from_musicxml(&xml).unwrap();
        assert_eq!(
            imported_xml.parts[0]
                .full
                .as_deref()
                .and_then(|f| f.short_name.as_deref()),
            Some("Picc.")
        );
        assert_eq!(
            imported_xml.parts[0]
                .full
                .as_deref()
                .and_then(|f| f.transpose_octave),
            Some(1)
        );
        assert_eq!(
            imported_xml.parts[1]
                .full
                .as_deref()
                .and_then(|f| f.transpose),
            Some((-2, -3))
        );

        let mscx = to_mscx(&score, &mut losses);
        assert!(mscx.contains("<shortName>Picc.</shortName>"));
        assert!(mscx.contains("<instrumentId>wind.flutes.flute.piccolo</instrumentId>"));
        assert!(mscx.contains("<transposeDiatonic>7</transposeDiatonic>"));
        assert!(mscx.contains("<transposeChromatic>12</transposeChromatic>"));
        assert!(mscx.contains("<program value=\"72\"/>"));
        assert!(mscx.contains("<transposeDiatonic>-4</transposeDiatonic>"));
        assert!(mscx.contains("<transposeChromatic>-7</transposeChromatic>"));
        assert!(mscx.contains("<transposeDiatonic>-7</transposeDiatonic>"));
        assert!(mscx.contains("<transposeChromatic>-12</transposeChromatic>"));

        let imported_mscx = import_mscx(&mscx).unwrap();
        assert_eq!(
            imported_mscx.parts[0]
                .full
                .as_deref()
                .and_then(|f| f.short_name.as_deref()),
            Some("Picc.")
        );
        assert_eq!(
            imported_mscx.parts[0]
                .full
                .as_deref()
                .and_then(|f| f.transpose),
            Some((7, 12))
        );
        assert_eq!(
            imported_mscx.parts[2]
                .full
                .as_deref()
                .and_then(|f| f.transpose),
            Some((-4, -7))
        );
        assert_eq!(
            imported_mscx.parts[3]
                .full
                .as_deref()
                .and_then(|f| f.transpose),
            Some((-7, -12))
        );
    }

    #[test]
    fn single_part_solo_instrument_resolves_transposition() {
        let mut solo = ScoreInput {
            title: Some("Solo Etude".into()),
            key_fifths: 1,
            parts: vec![dummy_part("Alto Sax", Some(1))],
            ..Default::default()
        };
        let summary = resolve_score_instruments(&mut solo, &[]);
        assert!(!summary.concert_pitch_detected);
        assert_eq!(summary.matched_parts, 1);
        let ext = solo.parts[0].full.as_deref().unwrap();
        assert_eq!(ext.transpose, Some((-5, -9)));
        assert_eq!(ext.short_name.as_deref(), Some("A. Sax."));
        assert_eq!(ext.midi_program, Some(66));
    }

    #[test]
    fn mid_piece_inst_change_and_transpose_roundtrip() {
        assert_eq!(parse_inst_change_cue("To Flute").unwrap().id, "flute");
        assert_eq!(
            parse_inst_change_cue("Switch to Clarinet in Bb")
                .unwrap()
                .id,
            "clarinet-bb"
        );
        assert_eq!(
            parse_inst_change_cue("Mut. in Cor Anglais").unwrap().id,
            "english-horn"
        );

        let mut part = PartInput {
            name: "Alto Sax 1".into(),
            notes: vec![
                NoteInput::note("C4", 0.0, 4.0),
                NoteInput::note("D4", 4.0, 4.0),
            ],
            key_fifths: Some(1),
            measure_attrs: vec![crate::MeasureAttr {
                measure: 2,
                full: Some(Box::new(crate::FullMeasureExt {
                    inst_change: true,
                    inst_change_name: Some("Flute".into()),
                    transpose: Some((0, 0)),
                    ..Default::default()
                })),
                ..Default::default()
            }],
            ..Default::default()
        };
        // Also test switching to a transposing instrument (English Horn -4,-7)
        let mut part2 = PartInput {
            name: "Oboe".into(),
            notes: vec![
                NoteInput::note("C4", 0.0, 4.0),
                NoteInput::note("D4", 4.0, 4.0),
            ],
            key_fifths: Some(0),
            measure_attrs: vec![crate::MeasureAttr {
                measure: 2,
                full: Some(Box::new(crate::FullMeasureExt {
                    inst_change: true,
                    inst_change_name: Some("English Horn".into()),
                    transpose: Some((-4, -7)),
                    ..Default::default()
                })),
                ..Default::default()
            }],
            ..Default::default()
        };
        part.full = Some(Box::new(FullPartExt {
            transpose: Some((-5, -9)),
            ..Default::default()
        }));
        part2.full = Some(Box::new(FullPartExt::default()));

        let score_in = ScoreInput {
            title: Some("Doubling Test".into()),
            parts: vec![part, part2],
            ..Default::default()
        };
        let (score, mut losses) = parse_score(&score_in).unwrap();
        let xml = to_musicxml(&score, &mut losses);
        assert!(
            xml.contains("<transpose><diatonic>-4</diatonic><chromatic>-7</chromatic></transpose>")
        );
        let mscx = to_mscx(&score, &mut losses);
        assert!(mscx.contains("<InstrumentChange>"));
        assert!(mscx.contains("<text>To Flute</text>"));
        assert!(mscx.contains("<text>To English Horn</text>"));
        assert!(mscx.contains("<transposeDiatonic>-4</transposeDiatonic>"));
        assert!(mscx.contains("<transposeChromatic>-7</transposeChromatic>"));
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn bekern_full_preserves_octave_change_transpositions() {
        use crate::{
            bekern::to_bekern_full,
            decode::decode_bekern,
            musicxml_import::{bekern_events, staff_headers},
        };
        let mut score_in = ScoreInput {
            title: Some("Octave Transpose".into()),
            parts: vec![
                dummy_part("Piccolo", Some(0)),
                dummy_part("Tenor Sax 1", Some(2)),
                dummy_part("Baritone Sax", Some(3)),
                dummy_part("Contrabass", Some(0)),
            ],
            ..Default::default()
        };
        resolve_score_instruments(&mut score_in, &[]);
        let (score, mut losses) = parse_score(&score_in).unwrap();
        let xml = to_musicxml(&score, &mut losses);

        let headers = staff_headers(&xml).unwrap();
        assert_eq!(
            headers[0].full.as_deref().and_then(|f| f.transpose),
            Some((7, 12))
        );
        assert_eq!(
            headers[1].full.as_deref().and_then(|f| f.transpose),
            Some((-8, -14))
        );
        assert_eq!(
            headers[2].full.as_deref().and_then(|f| f.transpose),
            Some((-12, -21))
        );
        assert_eq!(
            headers[3].full.as_deref().and_then(|f| f.transpose),
            Some((-7, -12))
        );

        let events = bekern_events(&xml).unwrap();
        let (toks, _) = to_bekern_full(&events, &headers).unwrap();
        let stream = toks.join(" ");
        assert!(stream.contains("<transpose> 7 12"));
        assert!(stream.contains("<transpose> -8 -14"));
        assert!(stream.contains("<transpose> -12 -21"));
        assert!(stream.contains("<transpose> -7 -12"));

        // Decode back and verify MusicXML + MSCX preserve exact octave shifts!
        let decoded = decode_bekern(&stream).unwrap();
        let (rt_score, mut rt_losses) = parse_score(&decoded).unwrap();
        let rt_xml = to_musicxml(&rt_score, &mut rt_losses);
        assert!(rt_xml.contains(
            "<diatonic>0</diatonic><chromatic>0</chromatic><octave-change>1</octave-change>"
        ));
        assert!(rt_xml.contains(
            "<diatonic>-1</diatonic><chromatic>-2</chromatic><octave-change>-1</octave-change>"
        ));
        assert!(rt_xml.contains(
            "<diatonic>-5</diatonic><chromatic>-9</chromatic><octave-change>-1</octave-change>"
        ));
        assert!(rt_xml.contains(
            "<diatonic>0</diatonic><chromatic>0</chromatic><octave-change>-1</octave-change>"
        ));
        let rt_mscx = to_mscx(&rt_score, &mut rt_losses);
        assert!(rt_mscx.contains("<transposeDiatonic>-8</transposeDiatonic>"));
        assert!(rt_mscx.contains("<transposeChromatic>-14</transposeChromatic>"));
        assert!(rt_mscx.contains("<transposeDiatonic>-12</transposeDiatonic>"));
        assert!(rt_mscx.contains("<transposeChromatic>-21</transposeChromatic>"));
    }

    #[test]
    fn vocal_bass_disambiguation_only_with_vocal_siblings() {
        // 1. SATB choir: bare "Bass" -> vocal `voice.bass` (CONCERT, zero transpose).
        let mut satb = ScoreInput {
            title: Some("SATB".into()),
            parts: vec![
                dummy_part("Soprano", Some(0)),
                dummy_part("Alto", Some(0)),
                dummy_part("Tenor", Some(0)),
                dummy_part("Bass", Some(0)),
            ],
            ..Default::default()
        };
        let summary = resolve_score_instruments(&mut satb, &[]);
        assert_eq!(summary.matched_parts, 4);
        let bass_ext = satb.parts[3].full.as_deref().unwrap();
        assert_eq!(bass_ext.instrument_sound.as_deref(), Some("voice.bass"));
        assert_eq!(bass_ext.midi_program, Some(53));
        assert_eq!(bass_ext.transpose, None);
        assert_eq!(bass_ext.transpose_octave, None);

        // 2. Band with saxophones + bare "Bass": "Alto Sax" / "Tenor Sax" are NOT vocal siblings,
        //    so "Bass" stays electric bass (`pluck.bass.electric`, -1 octave).
        let mut band = ScoreInput {
            title: Some("Jazz Band".into()),
            parts: vec![
                dummy_part("Piano", Some(0)),
                dummy_part("Alto Sax", Some(3)),
                dummy_part("Tenor Sax", Some(2)),
                dummy_part("Bass", Some(0)),
            ],
            ..Default::default()
        };
        resolve_score_instruments(&mut band, &[]);
        let band_bass = band.parts[3].full.as_deref().unwrap();
        assert_eq!(
            band_bass.instrument_sound.as_deref(),
            Some("pluck.bass.electric")
        );
        assert_eq!(band_bass.transpose_octave, Some(-1));

        // 3. Choir + explicit "Bass Guitar" + "Contrabass": explicit names stay instrumental.
        let mut choir_band = ScoreInput {
            title: Some("Choir + Rhythm".into()),
            parts: vec![
                dummy_part("Choir", Some(0)),
                dummy_part("Bass Guitar", Some(0)),
                dummy_part("Contrabass", Some(0)),
                dummy_part("Glockenspiel", Some(0)),
            ],
            ..Default::default()
        };
        resolve_score_instruments(&mut choir_band, &[]);
        assert_eq!(
            choir_band.parts[1]
                .full
                .as_deref()
                .unwrap()
                .instrument_sound
                .as_deref(),
            Some("pluck.bass.electric")
        );
        assert_eq!(
            choir_band.parts[1]
                .full
                .as_deref()
                .unwrap()
                .transpose_octave,
            Some(-1)
        );
        assert_eq!(
            choir_band.parts[2]
                .full
                .as_deref()
                .unwrap()
                .instrument_sound
                .as_deref(),
            Some("strings.contrabass")
        );
        assert_eq!(
            choir_band.parts[2]
                .full
                .as_deref()
                .unwrap()
                .transpose_octave,
            Some(-1)
        );
        assert_eq!(
            choir_band.parts[3]
                .full
                .as_deref()
                .unwrap()
                .transpose_octave,
            Some(2)
        );

        // 4. Solo bare "Bass" (no vocal siblings): stays electric bass (-1 octave).
        let mut solo_bass = ScoreInput {
            title: Some("Solo Bass".into()),
            parts: vec![dummy_part("Bass", Some(0))],
            ..Default::default()
        };
        resolve_score_instruments(&mut solo_bass, &[]);
        assert_eq!(
            solo_bass.parts[0]
                .full
                .as_deref()
                .unwrap()
                .instrument_sound
                .as_deref(),
            Some("pluck.bass.electric")
        );
        assert_eq!(
            solo_bass.parts[0].full.as_deref().unwrap().transpose_octave,
            Some(-1)
        );
    }
}
