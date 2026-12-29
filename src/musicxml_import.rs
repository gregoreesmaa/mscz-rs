//! MusicXML Partwise 3.1 -> [`ScoreInput`] reference adapter.
//!
//! Ground-truth `.musicxml` (e.g. MuseScore exports) becomes the note-list
//! JSON that `mscz ser` compares against. Ties merge into single logical
//! notes; page breaks split per-page inputs.
//!
//! Scope: pitched notes, rests, chords, backup/forward voices, ties,
//! per-part divisions, first time/key signature wins. Grace notes are
//! skipped; `<print new-page>` tracks pagination; a tie chain crossing a
//! page break merges onto its start page.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::{
    FullMeasureExt, FullNoteExt, FullPartExt, MeasureAttr, NoteInput, PartInput, ScoreInput,
    TimeSig, SCORE_DIVISIONS,
};

/// One page of a paginated import: 1-based page number plus its note list.
#[derive(Debug, Clone)]
pub struct PageScore {
    pub page: u32,
    pub input: ScoreInput,
}

/// Whole-score import: all pages concatenated in document order.
pub fn score_input_from_musicxml(xml: &str) -> Result<ScoreInput, String> {
    score_input_from_musicxml_with_part_measure_counts(xml).map(|(input, _)| input)
}

/// Whole-score import that also returns each MusicXML `<part>`'s logical measure
/// count (including expanded unbacked `<multiple-rest>` slots) for safe fallback
/// measure-boundary verification.
pub fn score_input_from_musicxml_with_part_measure_counts(
    xml: &str,
) -> Result<(ScoreInput, Vec<usize>), String> {
    let doc = parse_document(xml)?;
    if doc.parts.iter().all(|p| p.notes.is_empty()) {
        return Err("no notes found".to_string());
    }
    let counts: Vec<usize> = doc.parts.iter().map(|p| p.logical_measure_count).collect();
    let mut pages = score_inputs_from_doc(doc);
    if pages.is_empty() {
        return Err("no notes found".to_string());
    }
    let first = pages.remove(0);
    let mut head = first.input;
    for p in pages {
        for (dst, src) in head.parts.iter_mut().zip(p.input.parts.iter()) {
            dst.notes.extend(src.notes.iter().cloned());
        }
    }
    Ok((head, counts))
}

/// Per-page import split at `<print new-page="yes">` markers.
pub fn score_inputs_by_page(xml: &str) -> Result<Vec<PageScore>, String> {
    let doc = parse_document(xml)?;
    if doc.parts.iter().all(|p| p.notes.is_empty()) {
        return Err("no notes found".to_string());
    }
    Ok(score_inputs_from_doc(doc))
}

fn score_inputs_from_doc(doc: Doc) -> Vec<PageScore> {
    // Collect page numbers in order of first appearance.
    let mut order: Vec<u32> = Vec::new();
    for part in &doc.parts {
        for n in &part.notes {
            if !order.contains(&n.page) {
                order.push(n.page);
            }
        }
    }
    order.sort();
    order
        .into_iter()
        .map(|page| {
            let parts = doc
                .parts
                .iter()
                .map(|p| {
                    let full = if p.short_name.is_some()
                        || p.instrument_sound.is_some()
                        || p.midi_program.is_some()
                        || p.transpose.is_some()
                        || p.transpose_octave.is_some()
                    {
                        Some(Box::new(FullPartExt {
                            short_name: p.short_name.clone(),
                            instrument_sound: p.instrument_sound.clone(),
                            midi_program: p.midi_program,
                            transpose: p.transpose,
                            transpose_octave: p.transpose_octave,
                            ..Default::default()
                        }))
                    } else {
                        None
                    };
                    PartInput {
                        name: p.name.clone(),
                        notes: p
                            .notes
                            .iter()
                            .filter(|n| n.page == page)
                            .map(|n| n.note.clone())
                            .collect(),
                        key_fifths: p.key_fifths,
                        full,
                        ..Default::default()
                    }
                })
                .collect();
            PageScore {
                page,
                input: ScoreInput {
                    title: doc.title.clone(),
                    subtitle: doc.subtitle.clone(),
                    composer: doc.composer.clone(),
                    lyricist: doc.lyricist.clone(),
                    arranger: doc.arranger.clone(),
                    copyright: doc.copyright.clone(),
                    page_number: doc.page_number.clone(),
                    // House tick grid (beats are grid-independent, so the
                    // file's divisions only matter for ticks_to_beats).
                    divisions: SCORE_DIVISIONS,
                    time: Some(doc.time),
                    key_fifths: doc.key_fifths,
                    parts,
                    notes: Vec::new(),
                    part_name: None,
                    measure_attrs: doc.measure_attrs.clone(),
                    learned_first_v47: false,
                },
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Internal parse model (ticks; converted to beats at the end)
// ---------------------------------------------------------------------------

struct RawNote {
    page: u32,
    note: NoteInput,
}

struct DocPart {
    name: String,
    divisions: u32,
    notes: Vec<RawNote>,
    key_fifths: Option<i32>,
    short_name: Option<String>,
    instrument_sound: Option<String>,
    midi_program: Option<u8>,
    transpose: Option<(i32, i32)>,
    transpose_octave: Option<i32>,
    logical_measure_count: usize,
}

struct Doc {
    title: Option<String>,
    subtitle: Option<String>,
    composer: Option<String>,
    lyricist: Option<String>,
    arranger: Option<String>,
    copyright: Option<String>,
    page_number: Option<String>,
    time: TimeSig,
    key_fifths: i32,
    parts: Vec<DocPart>,
    measure_attrs: Vec<MeasureAttr>,
}

fn push_normalized_xml_char(out: &mut String, ch: char) {
    match ch {
        '\u{200b}' | '\u{feff}' | '\u{00ad}' => {}
        '\u{00a0}' => out.push(' '),
        _ => out.push(ch),
    }
}

/// Unescape standard XML character entities (`&lt;`, `&gt;`, `&quot;`, `&apos;`,
/// `&amp;`) and decimal/hex numeric character references (`&#NNN;`, `&#xHHH;`),
/// while stripping zero-width characters (`\u{200b}`, `\u{feff}`, `\u{00ad}`)
/// and normalizing non-breaking spaces (`\u{00a0}`) to ASCII spaces.
pub(crate) fn unescape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi_rel) = s[i + 1..].find(';') {
                let entity = &s[i + 1..i + 1 + semi_rel];
                let decoded: Option<char> = match entity {
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "amp" => Some('&'),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        u32::from_str_radix(&entity[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    _ if entity.starts_with('#') => {
                        entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(ch) = decoded {
                    push_normalized_xml_char(&mut out, ch);
                    i += 1 + semi_rel + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        push_normalized_xml_char(&mut out, ch);
        i += ch.len_utf8();
    }
    out
}

#[inline]
fn is_tag_boundary(b: Option<u8>) -> bool {
    matches!(b, Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/'))
}

/// Text of the first `<tag ...>text</tag>` occurrence, trimmed and XML-unescaped.
fn tag_text(s: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut pos = 0;
    while let Some(rel) = s[pos..].find(&open) {
        let start = pos + rel;
        let after_name = start + open.len();
        if !is_tag_boundary(s.as_bytes().get(after_name).copied()) {
            pos = after_name;
            continue;
        }
        let gt = start + s[start..].find('>')?;
        if s[start..=gt].ends_with("/>") {
            pos = gt + 1;
            continue;
        }
        let body_start = gt + 1;
        let end = body_start + s[body_start..].find(&close)?;
        return Some(unescape_xml(&s[body_start..end]).trim().to_string());
    }
    None
}

/// True when `<tag .../>` or `<tag ...>` opens inside `s`.
fn has_open(s: &str, tag: &str) -> bool {
    let open = format!("<{tag}");
    let mut pos = 0;
    while let Some(rel) = s[pos..].find(&open) {
        let after_name = pos + rel + open.len();
        if is_tag_boundary(s.as_bytes().get(after_name).copied()) {
            return true;
        }
        pos = after_name;
    }
    false
}

/// Split `s` into element bodies for `<name ...>...</name>` in order.
fn elements<'a>(s: &'a str, name: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut rest = s;
    let open = format!("<{name}");
    let close = format!("</{name}>");
    while let Some(start) = rest.find(&open) {
        let after_name = start + open.len();
        if !is_tag_boundary(rest.as_bytes().get(after_name).copied()) {
            rest = &rest[after_name..];
            continue;
        }
        let body_start = match rest[start..].find('>') {
            Some(q) => start + q + 1,
            None => break,
        };
        if rest[start..body_start].ends_with("/>") {
            rest = &rest[body_start..];
            continue;
        }
        let end = match rest[body_start..].find(&close) {
            Some(q) => body_start + q,
            None => break,
        };
        out.push(&rest[start..end]);
        rest = &rest[end + close.len()..];
    }
    out
}

fn accidental_suffix(alter: i32) -> Result<&'static str, String> {
    match alter {
        0 => Ok(""),
        1 => Ok("#"),
        2 => Ok("##"),
        -1 => Ok("b"),
        -2 => Ok("bb"),
        _ => Err(format!("unsupported alter {alter}")),
    }
}

fn parse_document(xml: &str) -> Result<Doc, String> {
    if !xml.contains("<score-partwise") {
        return Err("not a score-partwise document".to_string());
    }
    // Part metadata from the part list: (name, short_name, instrument_sound, midi_program).
    type PartMetaEntry = (String, Option<String>, Option<String>, Option<u8>);
    let mut part_meta: HashMap<String, PartMetaEntry> = HashMap::new();
    for sp in elements(xml, "score-part") {
        let open_end = sp.find('>').unwrap_or(sp.len());
        if let Some(id) = attr_value(&sp[..open_end], "id") {
            let name = tag_text(sp, "part-name").unwrap_or_else(|| "Part".to_string());
            let short_name = tag_text(sp, "part-abbreviation").filter(|s| !s.is_empty());
            let instrument_sound = tag_text(sp, "instrument-sound").filter(|s| !s.is_empty());
            let midi_program = tag_text(sp, "midi-program")
                .and_then(|v| v.parse::<u8>().ok())
                .filter(|&p| (1..=128).contains(&p));
            part_meta.insert(id, (name, short_name, instrument_sound, midi_program));
        }
    }
    let header = xml.split("<part-list").next().unwrap_or(xml);
    let mut title = tag_text(header, "movement-title")
        .or_else(|| tag_text(header, "work-title"))
        .filter(|s| !s.is_empty());
    let mut subtitle: Option<String> = None;
    let mut composer: Option<String> = None;
    let mut lyricist: Option<String> = None;
    let mut arranger: Option<String> = None;
    let mut copyright = tag_text(header, "rights").filter(|s| !s.is_empty());
    let mut page_number: Option<String> = None;

    for cr in elements(header, "creator") {
        if let Some(gt) = cr.find('>') {
            let val = unescape_xml(&cr[gt + 1..]).trim().to_string();
            if val.is_empty() {
                continue;
            }
            let kind = attr_value(&cr[..=gt], "type")
                .unwrap_or_default()
                .to_ascii_lowercase();
            match kind.as_str() {
                "composer" | "" if composer.is_none() => composer = Some(val),
                "lyricist" if lyricist.is_none() => lyricist = Some(val),
                "arranger" if arranger.is_none() => arranger = Some(val),
                _ => {}
            }
        }
    }
    for cred in elements(header, "credit") {
        let Some(ctype) = tag_text(cred, "credit-type") else {
            continue;
        };
        let words: Vec<String> = elements(cred, "credit-words")
            .into_iter()
            .filter_map(|cw| {
                cw.find('>')
                    .map(|gt| unescape_xml(&cw[gt + 1..]).trim().to_string())
            })
            .filter(|s| !s.is_empty())
            .collect();
        if words.is_empty() {
            continue;
        }
        let val = words.join(" ");
        match ctype.to_ascii_lowercase().as_str() {
            "title" if title.is_none() => title = Some(val),
            "subtitle" if subtitle.is_none() => subtitle = Some(val),
            "composer" if composer.is_none() => composer = Some(val),
            "lyricist" if lyricist.is_none() => lyricist = Some(val),
            "arranger" if arranger.is_none() => arranger = Some(val),
            "rights" if copyright.is_none() => copyright = Some(val),
            "page number" | "page_number" if page_number.is_none() => page_number = Some(val),
            _ => {}
        }
    }

    let mut doc = Doc {
        title,
        subtitle,
        composer,
        lyricist,
        arranger,
        copyright,
        page_number,
        time: TimeSig {
            beats: 4,
            beat_type: 4,
        },
        key_fifths: 0,
        parts: Vec::new(),
        measure_attrs: Vec::new(),
    };
    let mut measure_attrs_map: std::collections::BTreeMap<u32, MeasureAttr> =
        std::collections::BTreeMap::new();
    let mut first_header = true;
    for part in elements(xml, "part") {
        let open_end = part.find('>').unwrap_or(part.len());
        let id = attr_value(&part[..open_end], "id").unwrap_or_default();
        let (name, short_name, instrument_sound, midi_program) = part_meta
            .remove(&id)
            .unwrap_or_else(|| ("Part".to_string(), None, None, None));
        let mut dp = DocPart {
            name,
            divisions: 480,
            notes: Vec::new(),
            key_fifths: None,
            short_name,
            instrument_sound,
            midi_program,
            transpose: None,
            transpose_octave: None,
            logical_measure_count: 0,
        };
        let mut page: u32 = 1;
        let mut cursor_beats: f64 = 0.0; // part-level absolute beats (divisions-independent)
                                         // Pending tie chains keyed by (staff, voice, step, alter, octave).
                                         // Staff-qualified: two staves sharing a voice number tie the same
                                         // pitch independently (cross-staff unison); voice-only keying
                                         // collides them and drops a chain.
        let mut ties: HashMap<(u32, u32, char, i32, i32), usize> = HashMap::new();
        // Nominal-grid start of the current measure, in beats. Short
        // measures (pickups) must not drag later measures off the grid:
        // score order and durations are grid-independent, but absolute
        // onsets have to sit on nominal bar lines to stay comparable.
        let mut nominal_beats: f64 = 0.0;
        let mut beats: u32 = 4;
        let mut beat_type: u32 = 4;
        let part_measures: Vec<&str> = elements(part, "measure");
        let mut logical_m: u32 = 1;
        for (mi, &meas) in part_measures.iter().enumerate() {
            let open_end = meas.find('>').unwrap_or(meas.len());
            let is_pickup = attr_value(&meas[..open_end], "implicit").as_deref() == Some("yes");
            let cur_mnum =
                attr_value(&meas[..open_end], "number").and_then(|s| s.parse::<i64>().ok());
            let mut items = measure_items(meas);
            let mut meas_multirest: Option<u32> = None;
            let mut meas_time_change: Option<TimeSig> = None;
            // The signature in effect for this measure sets its nominal
            // length; attributes normally lead the measure body.
            for it in &items {
                if let Item::Attributes(a) = it {
                    if let Some(t) = a.time {
                        if t.beats != beats || t.beat_type != beat_type {
                            meas_time_change = Some(t);
                        }
                        beats = t.beats;
                        beat_type = t.beat_type;
                    }
                    if let Some(mr) = a.multirest.filter(|&n| n >= 2) {
                        meas_multirest = Some(mr);
                    }
                }
            }
            if logical_m > 1 {
                if let Some(t) = meas_time_change {
                    measure_attrs_map
                        .entry(logical_m)
                        .or_insert_with(|| MeasureAttr {
                            measure: logical_m,
                            ..Default::default()
                        })
                        .time = Some(t);
                }
            }
            let barlen_beats = (beats as f64 * 4.0 / beat_type.max(1) as f64).max(0.0);
            let mstart_beats = cursor_beats.max(nominal_beats);
            let bar_end_beats = mstart_beats + barlen_beats;
            let mut mend_beats = mstart_beats;
            // Single document-time cursor in beats (MusicXML 3.1 model):
            // `<note>`, `<backup>`, and `<forward>` move this single cursor
            // and convert tick deltas using the active `dp.divisions` so
            // mid-part `<divisions>` changes never corrupt earlier onsets.
            let mut cur_beats = mstart_beats;
            let mut last_onset_beats = mstart_beats;
            for it in items.drain(..) {
                match it {
                    Item::Attributes(a) => {
                        if let Some(d) = a.divisions {
                            if d > 0 {
                                dp.divisions = d;
                            }
                        }
                        if first_header {
                            if let Some(t) = a.time {
                                doc.time = t;
                            }
                            if let Some(k) = a.key_fifths {
                                doc.key_fifths = k;
                            }
                        }
                        if dp.key_fifths.is_none() {
                            if let Some(k) = a.key_fifths {
                                dp.key_fifths = Some(k);
                            }
                        }
                        if dp.transpose.is_none() && dp.transpose_octave.is_none() {
                            if let Some((dia, chr, oct)) = a.transpose_raw {
                                if dia != 0 || chr != 0 {
                                    dp.transpose = Some((dia, chr));
                                }
                                dp.transpose_octave = oct.filter(|&o| o != 0);
                            }
                        }
                    }
                    Item::NewPage(n) => {
                        page = n;
                    }
                    Item::NewSystem => {}
                    Item::Direction(_)
                    | Item::SoundTempo { .. }
                    | Item::Barline(_)
                    | Item::Harmony { .. }
                    | Item::FretGrid { .. }
                    | Item::FiguredBass { .. } => {}
                    Item::Backup(d) => {
                        cur_beats = (cur_beats - ticks_to_beats(d, dp.divisions)).max(mstart_beats);
                    }
                    Item::Forward(d) => {
                        cur_beats += ticks_to_beats(d, dp.divisions);
                        mend_beats = mend_beats.max(cur_beats);
                    }
                    Item::Note(n) => {
                        if n.grace {
                            continue;
                        }
                        let dur = n.duration.ok_or("note without duration")?;
                        let dur_beats = ticks_to_beats(dur, dp.divisions);
                        let voice = n.voice;
                        let start_beats = if n.chord { last_onset_beats } else { cur_beats };
                        if !n.chord {
                            last_onset_beats = start_beats;
                            cur_beats = start_beats + dur_beats;
                        }
                        // Staff-qualified: tie chains merge per (staff, voice, pitch),
                        // so cross-staff unisons sharing a voice number merge
                        // independently instead of colliding.
                        let staff = n.staff.unwrap_or(1).max(1);
                        let key = n.pitch.map(|(st, al, oc)| (staff, voice, st, al, oc));
                        let is_stop = n.tie_stop;
                        let is_start = n.tie_start;
                        if is_stop {
                            if let Some(k) = key {
                                if let Some(&idx) = ties.get(&k) {
                                    dp.notes[idx].note.dur += dur_beats;
                                    mend_beats = mend_beats.max(start_beats + dur_beats);
                                    if !is_start {
                                        ties.remove(&k);
                                    }
                                    continue;
                                }
                            }
                        }
                        let (pitch, rest) = match n.pitch {
                            Some((st, al, oc)) => {
                                mend_beats = mend_beats.max(start_beats + dur_beats);
                                (Some(format!("{st}{}{oc}", accidental_suffix(al)?)), false)
                            }
                            None => (None, true),
                        };
                        // Bar-overflow spacing rests (e.g. Finale's trailing
                        // `print-object="no"` rests starting at or past the
                        // nominal bar end) advance `cur_beats` so `<backup>` rewinds
                        // cleanly, but must not be emitted or push the next
                        // measure off the nominal barline grid.
                        if rest && n.print_object_no && start_beats >= bar_end_beats - 1e-9 {
                            continue;
                        }
                        let emit_dur_beats = if rest {
                            if n.print_object_no && start_beats + dur_beats > bar_end_beats + 1e-9 {
                                (bar_end_beats - start_beats).max(0.0)
                            } else {
                                dur_beats
                            }
                        } else {
                            dur_beats
                        };
                        if rest && !n.print_object_no {
                            mend_beats = mend_beats.max(start_beats + emit_dur_beats);
                        }
                        if emit_dur_beats <= 1e-9 {
                            continue;
                        }
                        let rest_disp = n.full.as_deref().and_then(|f| f.rest_display);
                        let acc_comp = n.full.as_deref().and_then(|f| f.acc_compound.clone());
                        dp.notes.push(RawNote {
                            page,
                            note: NoteInput {
                                pitch,
                                rest,
                                onset: start_beats,
                                dur: emit_dur_beats,
                                voice,
                                full: (n.measure_rest || rest_disp.is_some() || acc_comp.is_some())
                                    .then(|| {
                                        Box::new(FullNoteExt {
                                            measure_rest: n.measure_rest,
                                            rest_display: rest_disp,
                                            acc_compound: acc_comp,
                                            ..Default::default()
                                        })
                                    }),
                                ..Default::default()
                            },
                        });
                        let idx = dp.notes.len() - 1;
                        if is_start {
                            if let Some(k) = key {
                                ties.insert(k, idx);
                            }
                        }
                    }
                }
            }
            first_header = false;
            let actual = crate::snap_actual_beats((mend_beats - mstart_beats).max(0.0));
            let has_meter_mismatch = meas.contains("printed_meter_mismatch");
            let eff_pickup = is_pickup
                || (mi == 0
                    && !has_meter_mismatch
                    && actual > 1e-6
                    && actual < barlen_beats - 1e-6);
            if eff_pickup {
                if actual > 1e-6 && actual < barlen_beats - 1e-6 {
                    let f = measure_attrs_map
                        .entry(logical_m)
                        .or_insert_with(|| MeasureAttr {
                            measure: logical_m,
                            ..Default::default()
                        })
                        .full
                        .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                    f.pickup = true;
                    f.pickup_beats = Some(f.pickup_beats.map_or(actual, |prev| prev.max(actual)));
                }
                cursor_beats = mend_beats.max(cursor_beats);
                nominal_beats += barlen_beats;
            } else if actual > 1e-6
                && (actual > barlen_beats + 1e-6
                    || (has_meter_mismatch && (actual - barlen_beats).abs() > 1e-6))
            {
                let f = measure_attrs_map
                    .entry(logical_m)
                    .or_insert_with(|| MeasureAttr {
                        measure: logical_m,
                        ..Default::default()
                    })
                    .full
                    .get_or_insert_with(|| Box::new(FullMeasureExt::default()));
                f.actual_beats = Some(f.actual_beats.map_or(actual, |prev| prev.max(actual)));
                cursor_beats = mstart_beats + actual;
                nominal_beats += actual;
            } else {
                cursor_beats = mend_beats.max(cursor_beats);
                nominal_beats += barlen_beats;
            }
            logical_m += 1;

            // Pre-expand unbacked `<multiple-rest>cnt` strictly when unbacked:
            // next `<measure>`'s `@number` jumps by `>= cnt`, OR `0` pure-rest
            // `<measure>`s follow `<multiple-rest>cnt` (at EOF or before a pitched bar).
            if let Some(cnt) = meas_multirest {
                let next_meas = part_measures.get(mi + 1).copied();
                let next_jumps = next_meas
                    .and_then(|nm| {
                        let e = nm.find('>').unwrap_or(nm.len());
                        attr_value(&nm[..e], "number").and_then(|s| s.parse::<i64>().ok())
                    })
                    .zip(cur_mnum)
                    .is_some_and(|(next_n, cur_n)| next_n - cur_n >= cnt as i64);
                let zero_pure_rest_follows = match next_meas {
                    None => true,
                    Some(nm) => nm.contains("<step>") || nm.contains("<display-step>"),
                };
                if next_jumps || zero_pure_rest_follows {
                    for _ in 1..cnt {
                        let slot_start = cursor_beats.max(nominal_beats);
                        dp.notes.push(RawNote {
                            page,
                            note: NoteInput {
                                pitch: None,
                                rest: true,
                                onset: slot_start,
                                dur: barlen_beats,
                                voice: 1,
                                full: Some(Box::new(FullNoteExt {
                                    measure_rest: true,
                                    ..Default::default()
                                })),
                                ..Default::default()
                            },
                        });
                        cursor_beats = slot_start + barlen_beats;
                        nominal_beats += barlen_beats;
                        logical_m += 1;
                    }
                }
            }
        }
        dp.logical_measure_count = (logical_m - 1) as usize;
        doc.parts.push(dp);
    }
    doc.measure_attrs = measure_attrs_map.into_values().collect();
    if doc.parts.is_empty() {
        return Err("no parts found".to_string());
    }
    Ok(doc)
}

fn ticks_to_beats(ticks: i64, divisions: u32) -> f64 {
    ticks as f64 / divisions as f64
}

pub(crate) fn attr_value(s: &str, attr: &str) -> Option<String> {
    if attr.is_empty() {
        return None;
    }
    let bytes = s.as_bytes();
    let mut pos = 0;
    while let Some(rel) = s[pos..].find(attr) {
        let start = pos + rel;
        let after_name = start + attr.len();
        // Require preceding ASCII whitespace so `text=` does not match
        // `context=` and `number=` does not match `page-number=`.
        let preceded_by_ws = start > 0 && bytes[start - 1].is_ascii_whitespace();
        if preceded_by_ws {
            let mut i = after_name;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'=' {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                    let quote = bytes[i];
                    let val_start = i + 1;
                    if let Some(end_rel) = s[val_start..].find(quote as char) {
                        return Some(s[val_start..val_start + end_rel].to_string());
                    }
                    return None;
                }
            }
        }
        pos = after_name;
    }
    None
}

struct NoteEv {
    pitch: Option<(char, i32, i32)>,
    duration: Option<i64>,
    voice: u32,
    staff: Option<u32>,
    chord: bool,
    grace: bool,
    /// `<type>` text of a grace note (`None` for real notes); the
    /// engraved display value, since grace notes carry no `<duration>`.
    grace_type: Option<String>,
    tie_start: bool,
    tie_stop: bool,
    /// Slur spanner endpoints from `<notations><slur type=...>`.
    slur_start: bool,
    slur_stop: bool,
    /// Closed-subset modifiers in fixed order (`stacc`, `accent`,
    /// `tenuto`, `fermata`); unknown children are ignored, never errors.
    articulations: Vec<String>,
    /// Extended `bekern+v2` articulations/ornaments/technical marks (`art-*`).
    v2_articulations: Vec<String>,
    /// Cue-sized note (`<cue/>`).
    cue: bool,
    /// `(actual, normal)` from `<time-modification>`; `None` = straight.
    tuplet_ratio: Option<(u32, u32)>,
    /// Tuplet `number` attribute of a `<tuplet type="start">` marker.
    tuplet_start: Option<u32>,
    /// Tuplet `number` attribute of a `<tuplet type="stop">` marker.
    tuplet_stop: Option<u32>,
    /// Whole-bar rest (`<rest measure="yes"/>`).
    measure_rest: bool,
    /// True when `<note print-object="no">` (e.g. Finale/music21 invisible spacing rest).
    print_object_no: bool,
    /// Optional `bekern-full` (Layers 1–3) note-level extensions.
    full: Option<Box<FullBekernNoteExt>>,
    /// Instrument ID (`<instrument id="..."/>`) for mid-score `<inst-change>` detection.
    instrument_id: Option<String>,
}

/// Measure-level dynamic mark (`dyn-pp` … `dyn-ff`, `dyn-sfz`), extended
/// `bekern+v2` dynamic mark, hairpin wedge event, and octave-shift event.
#[derive(Default)]
struct DirEv {
    dynamic: Option<String>,
    v2_dynamic: Option<String>,
    notation_dynamic: Option<String>,
    wedge: Option<String>,
    ottava: Option<String>,
    /// Numbered hairpin for `bekern-full` (`hairpin-1..3-cresc|dim|close`).
    full_hairpin: Option<String>,
    /// 15ma / 15mb octave-shift for `bekern-full` (`15ma-open`, `15mb-open`, `15-stop`).
    ottava_15: Option<String>,
    /// Sostenuto / una-corda pedal for `bekern-full`.
    pedal: Option<String>,
    /// Navigation markers (`Segno`, `Coda`, `D.C.`, `D.S.`, `Fine`).
    navigation: Vec<String>,
    /// Mid-score instrument change detected from direction.
    inst_change: Option<String>,
    /// Layer 3 anchored text spans (`("<tempo>"|"<dir>"|"<reh>", text)`).
    text_spans: Vec<(String, String)>,
    /// `bekern_v4` extended dynamics (`dyn-pppp`, `dyn-ffff`, `dyn-rf`, `dyn-sfpp`, `dyn-pf`, `dyn-n`).
    v4_dynamic: Option<String>,
    /// `bekern_v4` direction tokens (`hairpin-niente`, `dashes-open`, `dashes-close`,
    /// `pedal-line-start`, `pedal-line-change`, `pedal-line-stop`, `perc-damp`, `perc-damp-all`,
    /// `nav-dc-al-fine`, `nav-dc-al-coda`, `nav-ds-al-fine`, `nav-ds-al-coda`, `nav-to-coda`).
    v4_directions: Vec<String>,
    /// Musical-tick `<offset>` relative to current cursor (`0` when absent).
    offset: i64,
    /// Optional 1-based part-local `<staff>` target (`None` when absent).
    staff: Option<u32>,
    /// True when `<direction placement="above">`.
    placement_above: bool,
    /// True when this direction contains `<sound tempo="..."/>` or `<metronome>`.
    has_tempo_marker: bool,
    /// Index in `text_spans` of the fallback `<words>` `<dir>` span eligible for
    /// structural co-located `<tempo>` promotion at `(measure, onset)`.
    words_dir_span_idx: Option<usize>,
    /// True when this direction's fallback `<words>` `<dir>` span is eligible for
    /// opening-measure (`measure == 1 && onset == 0`) `<tempo>` promotion
    /// (`placement="above"` and not in `is_non_tempo_dir`).
    opening_above_tempo_eligible: bool,
}

/// A `<barline>` element: `left` is the `location="left"` attribute,
/// `middle` is `location="middle"`, `style` the `<bar-style>` text, `repeat`
/// the `<repeat>` direction, `volta` the `<ending number="..." type="start"/>` token.
struct BarEv {
    left: bool,
    middle: bool,
    style: Option<String>,
    repeat: Option<String>,
    repeat_times: Option<u32>,
    volta: Option<String>,
    volta_stop: Option<&'static str>,
    navigation: Vec<String>,
}

struct AttrEv {
    divisions: Option<u32>,
    time: Option<TimeSig>,
    time_symbol: Option<String>,
    time_beats_expr: Option<String>,
    key_fifths: Option<i32>,
    staves: Option<u32>,
    /// `(part-local staff number, sign, line, clef_octave_change)` in document order.
    clefs: Vec<(u32, char, u32, Option<i32>)>,
    /// Staff lines count (`<staff-details><staff-lines>N</staff-lines></staff-details>`).
    staff_lines: Option<u32>,
    /// Named TAB staff tuning (`"tuning-guitar-std"`, `"tuning-lute-ren"`, `"tuning-bass-4"`,
    /// `"tuning-bass-5"`, `"tuning-dropd"`, `"tuning-ukulele"`).
    staff_tuning: Option<String>,
    /// Part-local 1-based staff numbers carrying `<staff-details ... print-object="no"/>`.
    staff_hidden: Vec<u32>,
    /// Total transposition `(diatonic + 7*oct, chromatic + 12*oct)` from `<transpose>`.
    transpose: Option<(i32, i32)>,
    /// Raw MusicXML `<transpose>` components `(diatonic, chromatic, octave_change)`.
    transpose_raw: Option<(i32, i32, Option<i32>)>,
    /// Multi-measure rest count (`<measure-style><multiple-rest>N</multiple-rest>`).
    multirest: Option<u32>,
    /// Measure repeat transition (`Some(Some(N))` for `<measure-repeat type="start">N`,
    /// `Some(None)` for `<measure-repeat type="stop"/>`, `None` when absent).
    measure_repeat: Option<Option<u32>>,
    /// Slash notation transition (`Some(true)` for `<measure-style><slash type="start"/>`,
    /// `Some(false)` for `<slash type="stop"/>`, `None` when absent).
    slash_style: Option<bool>,
    /// Stemmed rhythmic-slash notation (`use-stems="yes"` on `<slash type="start"/>`).
    slash_use_stems: bool,
    /// Intra-bar beat repeat (`Some(1)` = `brep-1`, `Some(2)` = `brep-2`, `Some(0)` = `brep-stop`).
    beat_repeat: Option<u8>,
    /// `bekern_v4` attribute-anchored direction tokens (`key-cancel`, `key-custom:...`,
    /// `key-atonal`, `key-hidden`, `clef-cue`, `clef-after-barline`, `clef-hidden`,
    /// `staff-div-*`, `time-hidden`, `time-rel-*`).
    v4_directions: Vec<String>,
}

/// Engraved beats for a grace `<type>`; grace notes carry no duration,
/// so an absent or unknown type defaults to the common eighth.
fn grace_beats(note_type: &Option<String>) -> f64 {
    match note_type.as_deref() {
        Some("maxima") => 32.0,
        Some("long") => 16.0,
        Some("breve") => 8.0,
        Some("whole") => 4.0,
        Some("half") => 2.0,
        Some("quarter") => 1.0,
        Some("eighth") => 0.5,
        Some("16th") => 0.25,
        Some("32nd") => 0.125,
        Some("64th") => 0.0625,
        Some("128th") => 0.03125,
        Some("256th") => 0.015625,
        _ => 0.5,
    }
}

/// Right-barline token for a parsed `<barline>`: repeat direction wins
/// over style (mirroring the renderer's repeat-first mapping, so the
/// pair is idempotent); plain styles emit no token.
fn right_barline_token(b: &BarEv) -> Option<String> {
    if b.left || b.middle {
        return None;
    }
    if b.repeat.as_deref() == Some("backward") || b.repeat.as_deref() == Some("both") {
        Some("bar-repeat-right".to_string())
    } else if b.style.as_deref() == Some("light-heavy") {
        Some("bar-light-heavy".to_string())
    } else if b.style.as_deref() == Some("light-light") {
        Some("bar-double".to_string())
    } else {
        None
    }
}

/// `bekern_v4` extended right-barline token (includes `bar-repeat-both`, `bar-dashed`,
/// `bar-dotted`, `bar-none`, `bar-tick`, `bar-short`, `bar-heavy`, `bar-heavy-light`, `bar-heavy-heavy`).
fn v4_right_barline_token(b: &BarEv) -> Option<String> {
    if b.left || b.middle {
        return None;
    }
    if b.repeat.as_deref() == Some("both") {
        return Some("bar-repeat-both".to_string());
    }
    if b.repeat.as_deref() == Some("backward") {
        return None;
    }
    match b.style.as_deref() {
        Some("dashed") => Some("bar-dashed".to_string()),
        Some("dotted") => Some("bar-dotted".to_string()),
        Some("none") => Some("bar-none".to_string()),
        Some("tick") => Some("bar-tick".to_string()),
        Some("short") => Some("bar-short".to_string()),
        Some("heavy") => Some("bar-heavy".to_string()),
        Some("heavy-light") => Some("bar-heavy-light".to_string()),
        Some("heavy-heavy") => Some("bar-heavy-heavy".to_string()),
        _ => None,
    }
}

/// Left-barline token: only a forward repeat opens a measure.
fn left_barline_token(b: &BarEv) -> Option<String> {
    if b.left && !b.middle && b.repeat.as_deref() == Some("forward") {
        Some("bar-repeat-left".to_string())
    } else {
        None
    }
}

/// One pitched note event in the reference scorer's event model:
/// measure ordinal, onset within the measure (beats), MIDI pitch,
/// duration (beats), document-global staff index, step, alter.
/// Rests and grace notes are not emitted; chord tones share the
/// previous onset; backup/forward move a per-measure cursor.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreEvent {
    pub measure: u32,
    pub onset: f64,
    pub midi: i32,
    pub dur: f64,
    pub staff: u32,
    pub step: char,
    pub alter: i32,
}

/// Optional `bekern-full` (Layer 0) staff-header metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FullStaffHeaderExt {
    pub part_index: u32,
    pub part_id: Option<String>,
    pub part_name: Option<String>,
    pub staff_lines: Option<u32>,
    pub staff_tuning: Option<String>,
    pub group_start: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub group_stop: bool,
    pub transpose: Option<(i32, i32)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_beats_expr: Option<String>,
}

/// Optional `bekern-full` (Layers 0–3) note-event metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FullBekernNoteExt {
    // Layer 0
    pub pickup: bool,
    pub multirest: Option<u32>,
    pub measure_repeat: Option<u32>,
    pub staff_hidden: bool,
    pub slash_style: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub slash_use_stems: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub beat_repeat: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volta_stop: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v4_barline_right: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_beats_expr: Option<String>,
    pub inst_change: Option<String>,
    /// Mid-piece / mid-bar transposition change `(total_diatonic, total_chromatic)`
    /// (written-to-sounding, e.g. Flute -> Piccolo `(7, 12)`, Piccolo -> Flute `(0, 0)`,
    /// Clarinet in Bb -> Bass Clarinet `(-8, -14)`).
    pub transpose_change: Option<(i32, i32)>,
    pub navigation: Vec<String>,
    // Layer 1
    pub microtone: Option<String>,
    pub explicit_natural: bool,
    pub acc_cautionary: bool,
    pub acc_parentheses: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub acc_bracket: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acc_compound: Option<String>,
    pub stem: Option<String>,
    pub beam: Option<String>,
    pub unpitched: bool,
    pub notehead: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub notehead_paren: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notehead_filled: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden_rest: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest_display: Option<(char, i32)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_tuplet_starts: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_tuplet_stops: Vec<u32>,
    pub tab_string: Option<u32>,
    pub tab_fret: Option<u32>,
    pub tab_bend: bool,
    pub tab_hopo: bool,
    pub grace_slash: bool,
    pub xstaff_abs: Option<u32>,
    // Layer 2
    pub full_articulations: Vec<String>,
    pub numbered_slurs: Vec<String>,
    pub numbered_hairpins: Vec<String>,
    pub ottava_15: Vec<String>,
    pub pedals: Vec<String>,
    /// `bekern_v4` opt-in note-level articulation/ornament/technical/fermata/slide/tie/slur tokens.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub v4_articulations: Vec<String>,
    /// `bekern_v4` opt-in extended dynamics (`dyn-pppp`, `dyn-ffff`, `dyn-rf`, `dyn-sfpp`, `dyn-pf`, `dyn-n`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub v4_dynamics: Vec<String>,
    /// `bekern_v4` opt-in direction tokens (`hairpin-niente`, `dashes-*`, `pedal-line-*`, `perc-damp*`, `nav-*`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub v4_directions: Vec<String>,
    /// Layer 3
    /// `(verse, syllabic_token, text)`
    pub lyrics: Vec<(u32, String, String)>,
    /// `(block_tag, text)` e.g. `("<harm>", "Cmaj7")`
    pub text_spans: Vec<(String, String)>,
    /// Relative beat offsets (`(text_spans_idx, delta_beats > 0)`) for `<harm>`
    /// entries attached to a sustaining note or `bar-rest` (`beKern v5` `harm-off-*`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub harm_offsets: Vec<(usize, f64)>,
}

/// First-seen header per document-global staff: initial clef, key and
/// time signature. Later mid-score changes are ignored — bekern headers
/// are score-initial. Missing clefs default to G/2.
#[derive(Debug, Clone, PartialEq)]
pub struct StaffHeader {
    pub staff: u32,
    pub clef_sign: char,
    pub clef_line: u32,
    pub clef_octave_change: Option<i32>,
    pub key_fifths: i32,
    pub beats: u32,
    pub beat_type: u32,
    /// Optional `bekern-full` Layer 0 header metadata (ignored by `v1`/`v2`).
    pub full: Option<Box<FullStaffHeaderExt>>,
}

/// Per-part header state while walking: global base staff, clefs keyed
/// by part-local staff number, first key/time, highest staff seen, full ext.
type PartHeader = (
    u32,
    Vec<(u32, char, u32, Option<i32>)>,
    Option<i32>,
    Option<TimeSig>,
    u32,
    FullStaffHeaderExt,
);

type PartListMetaRow = (Option<String>, Option<String>, Option<String>, bool);

/// Parse `<part-list>` to extract `(part_id, part_name, opening_group_symbol, group_stop)` per part.
fn parse_part_list_meta(xml: &str) -> Vec<PartListMetaRow> {
    let Some(pl) = block_inclusive(xml, "part-list") else {
        return Vec::new();
    };
    let mut out: Vec<PartListMetaRow> = Vec::new();
    let mut pending_group: Option<String> = None;
    let mut rest = pl;
    while let Some(p) = rest.find('<') {
        rest = &rest[p..];
        if rest.starts_with("<part-group") {
            let open_end = rest.find('>').map(|q| q + 1).unwrap_or(rest.len());
            let open_tag = &rest[..open_end];
            let e = if open_tag.ends_with("/>") {
                open_end
            } else {
                rest.find("</part-group>")
                    .map(|q| q + "</part-group>".len())
                    .unwrap_or(open_end)
            };
            let blk = &rest[..e];
            if blk.contains("type=\"start\"") {
                if let Some(sym) = tag_text(blk, "group-symbol") {
                    let s = sym.to_ascii_lowercase();
                    if matches!(
                        s.as_str(),
                        "brace" | "bracket" | "barline" | "square" | "line" | "none"
                    ) {
                        pending_group = Some(s);
                    }
                }
            } else if blk.contains("type=\"stop\"") {
                if let Some(last) = out.last_mut() {
                    last.3 = true;
                }
            }
            rest = &rest[e..];
        } else if rest.starts_with("<score-part") {
            let e = rest
                .find("</score-part>")
                .map(|q| q + "</score-part>".len())
                .unwrap_or(rest.len());
            let blk = &rest[..e];
            let open_end = blk.find('>').unwrap_or(blk.len());
            let id = attr_value(&blk[..open_end], "id");
            let name = tag_text(blk, "part-name");
            out.push((id, name, pending_group.take(), false));
            rest = &rest[e..];
        } else {
            match rest.find('>') {
                Some(q) => rest = &rest[q + 1..],
                None => break,
            }
        }
    }
    out
}

/// Collect [`StaffHeader`]s in document-global staff order. Staff
/// indexing mirrors [`score_events`] exactly (same `staff_base`
/// accumulation), so headers line up with event `staff` fields.
pub fn staff_headers(xml: &str) -> Result<Vec<StaffHeader>, String> {
    let pl_meta = parse_part_list_meta(xml);
    let mut parts: Vec<PartHeader> = Vec::new();
    let mut staff_base = 0u32;
    for (pidx, part_xml) in elements(xml, "part").into_iter().enumerate() {
        let mut clefs: Vec<(u32, char, u32, Option<i32>)> = Vec::new();
        let mut key: Option<i32> = None;
        let mut time: Option<TimeSig> = None;
        let mut time_symbol: Option<String> = None;
        let mut time_beats_expr: Option<String> = None;
        let mut part_staves = 1u32;
        let mut last_staff = 1u32;
        let mut staff_lines: Option<u32> = None;
        let mut staff_tuning: Option<String> = None;
        let mut transpose: Option<(i32, i32)> = None;
        let measures = elements(part_xml, "measure");
        for meas in &measures {
            for it in measure_items(meas) {
                match it {
                    Item::Attributes(a) => {
                        if let Some(s) = a.staves {
                            part_staves = part_staves.max(s.max(1));
                        }
                        for (n, sign, line, oct) in a.clefs {
                            if !clefs.iter().any(|c| c.0 == n) {
                                clefs.push((n, sign, line, oct));
                            }
                        }
                        if key.is_none() {
                            key = a.key_fifths;
                        }
                        if time.is_none() {
                            time = a.time;
                            if a.time.is_some() {
                                time_symbol = a.time_symbol;
                                time_beats_expr = a.time_beats_expr;
                            }
                        }
                        if staff_lines.is_none() {
                            staff_lines = a.staff_lines;
                        }
                        if staff_tuning.is_none() {
                            staff_tuning = a.staff_tuning;
                        }
                        if transpose.is_none() {
                            transpose = a.transpose;
                        }
                    }
                    Item::Note(n) => {
                        // Same staff tracking as score_events.
                        let local = n.staff.unwrap_or(last_staff).max(1);
                        last_staff = local;
                        part_staves = part_staves.max(local);
                    }
                    _ => {}
                }
            }
        }
        let time = time.or_else(|| derive_modal_time_from_measures(&measures, 1));
        let (part_id, part_name, group_start, group_stop) = pl_meta
            .get(pidx)
            .cloned()
            .unwrap_or((None, None, None, false));
        let full_ext = FullStaffHeaderExt {
            part_index: pidx as u32,
            part_id,
            part_name,
            staff_lines,
            staff_tuning,
            group_start,
            group_stop,
            transpose,
            time_symbol,
            time_beats_expr,
        };
        parts.push((staff_base, clefs, key, time, part_staves, full_ext));
        staff_base += part_staves;
    }
    Ok(emit_headers(&parts))
}

/// Collect [`StaffHeader`]s with clef, key and time signature changes in
/// `measure <= start_measure` carried forward (last wins), stopping before
/// the first note/backup/forward in `start_measure` so mid-measure
/// `<attributes>` (e.g. a mid-measure clef change) do not overwrite the
/// opening header of `start_measure`. Staff indexing
/// matches [`staff_headers`] exactly (same full-score `staff_base`
/// accumulation), so headers line up with [`bekern_events`] `staff`
/// fields for any measure-span slice. `start_measure` is 1-based; values
/// below 1 clamp to 1, values past the last measure behave like
/// [`staff_headers`] except clefs are last-wins instead of first-wins.
pub fn staff_headers_at_measure(xml: &str, start_measure: u32) -> Result<Vec<StaffHeader>, String> {
    let pl_meta = parse_part_list_meta(xml);
    let start = start_measure.max(1);
    let mut parts: Vec<PartHeader> = Vec::new();
    let mut staff_base = 0u32;
    for (pidx, part_xml) in elements(xml, "part").into_iter().enumerate() {
        let measures = elements(part_xml, "measure");
        // Full-score staff count for stable global indexing (same as
        // `staff_headers`): the header walk below only *applies*
        // attributes from measures at or before `start`.
        let mut part_staves = 1u32;
        let mut probe_staff = 1u32;
        for meas in &measures {
            for it in measure_items(meas) {
                match it {
                    Item::Attributes(a) => {
                        if let Some(s) = a.staves {
                            part_staves = part_staves.max(s.max(1));
                        }
                    }
                    Item::Note(n) => {
                        let local = n.staff.unwrap_or(probe_staff).max(1);
                        probe_staff = local;
                        part_staves = part_staves.max(local);
                    }
                    _ => {}
                }
            }
        }
        let mut clefs: Vec<(u32, char, u32, Option<i32>)> = Vec::new();
        let mut key: Option<i32> = None;
        let mut time: Option<TimeSig> = None;
        let mut time_symbol: Option<String> = None;
        let mut time_beats_expr: Option<String> = None;
        let mut staff_lines: Option<u32> = None;
        let mut staff_tuning: Option<String> = None;
        let mut transpose: Option<(i32, i32)> = None;
        for (ordinal0, meas) in measures.iter().enumerate() {
            let meas_num = ordinal0 as u32 + 1;
            if meas_num > start {
                break;
            }
            for it in measure_items(meas) {
                match it {
                    Item::Attributes(a) => {
                        for (n, sign, line, oct) in a.clefs {
                            match clefs.iter_mut().find(|c| c.0 == n) {
                                Some(slot) => *slot = (n, sign, line, oct),
                                None => clefs.push((n, sign, line, oct)),
                            }
                        }
                        if a.key_fifths.is_some() {
                            key = a.key_fifths;
                        }
                        if a.time.is_some() {
                            time = a.time;
                            time_symbol = a.time_symbol;
                            time_beats_expr = a.time_beats_expr;
                        }
                        if a.staff_lines.is_some() {
                            staff_lines = a.staff_lines;
                        }
                        if a.staff_tuning.is_some() {
                            staff_tuning = a.staff_tuning;
                        }
                        if a.transpose.is_some() {
                            transpose = a.transpose;
                        }
                    }
                    Item::Note(_) | Item::Backup(_) | Item::Forward(_) if meas_num == start => {
                        // Mid-measure `<attributes>` (e.g. a clef change after
                        // opening notes) apply inside `start`, not to its
                        // opening staff header.
                        break;
                    }
                    _ => {}
                }
            }
        }
        let time = time.or_else(|| derive_modal_time_from_measures(&measures, start));
        let (part_id, part_name, group_start, group_stop) = pl_meta
            .get(pidx)
            .cloned()
            .unwrap_or((None, None, None, false));
        let full_ext = FullStaffHeaderExt {
            part_index: pidx as u32,
            part_id,
            part_name,
            staff_lines,
            staff_tuning,
            group_start,
            group_stop,
            transpose,
            time_symbol,
            time_beats_expr,
        };
        parts.push((staff_base, clefs, key, time, part_staves, full_ext));
        staff_base += part_staves;
    }
    Ok(emit_headers(&parts))
}

/// Derive a modal [`TimeSig`] from a part's measures starting at 1-based
/// `start_measure` when `<time>` is omitted. Tracks `<divisions>` from measure 1
/// onward, excludes grace notes, chord tones, and whole-bar rests, and stops
/// before any explicit `<time>` change after `start_measure`.
fn derive_modal_time_from_measures(measures: &[&str], start_measure: u32) -> Option<TimeSig> {
    let start = start_measure.max(1);
    let mut divisions: u32 = 1;
    let mut durations: Vec<(u128, u128)> = Vec::new();
    for (ordinal0, meas) in measures.iter().enumerate() {
        let meas_num = ordinal0 as u32 + 1;
        let mut cur_dur: (u128, u128) = (0, 1);
        let mut max_dur: (u128, u128) = (0, 1);
        let mut stop_after_bar = false;
        for it in measure_items(meas) {
            match it {
                Item::Attributes(a) => {
                    if let Some(d) = a.divisions.filter(|&v| v > 0) {
                        divisions = d;
                    }
                    if meas_num > start && a.time.is_some() {
                        stop_after_bar = true;
                        break;
                    }
                }
                Item::Note(n) if meas_num >= start => {
                    if n.grace || n.chord || n.measure_rest {
                        continue;
                    }
                    if let Some(d) = n.duration.filter(|&v| v > 0) {
                        let delta = crate::rat_reduce(d as u128, 4u128 * divisions.max(1) as u128);
                        cur_dur = crate::rat_add(cur_dur, delta);
                        if crate::rat_gt(cur_dur, max_dur) {
                            max_dur = cur_dur;
                        }
                    }
                }
                Item::Backup(ticks) if meas_num >= start && ticks > 0 => {
                    let delta = crate::rat_reduce(ticks as u128, 4u128 * divisions.max(1) as u128);
                    cur_dur = crate::rat_sub_sat(cur_dur, delta);
                }
                Item::Forward(ticks) if meas_num >= start && ticks > 0 => {
                    let delta = crate::rat_reduce(ticks as u128, 4u128 * divisions.max(1) as u128);
                    cur_dur = crate::rat_add(cur_dur, delta);
                }
                _ => {}
            }
        }
        if stop_after_bar {
            break;
        }
        if meas_num >= start && max_dur.0 > 0 {
            durations.push(max_dur);
        }
    }
    crate::modal_measure_time_sig(&durations)
}

/// Expand per-part header state into document-global [`StaffHeader`]s.
/// Shared by [`staff_headers`] and [`staff_headers_at_measure`] so both
/// index staves identically.
fn emit_headers(parts: &[PartHeader]) -> Vec<StaffHeader> {
    let mut out = Vec::new();
    for (base, clefs, key, time, max_staff, full_ext) in parts {
        let t = time.unwrap_or(TimeSig {
            beats: 4,
            beat_type: 4,
        });
        for local in 1..=*max_staff {
            let (sign, line, oct) = clefs
                .iter()
                .find(|c| c.0 == local)
                .map(|c| (c.1, c.2, c.3))
                .unwrap_or(('G', 2, None));
            let mut ext = full_ext.clone();
            if local > 1 {
                ext.group_start = None;
            }
            if local < *max_staff {
                ext.group_stop = false;
            }
            out.push(StaffHeader {
                staff: base + local - 1,
                clef_sign: sign,
                clef_line: line,
                clef_octave_change: oct,
                key_fifths: key.unwrap_or(0),
                beats: t.beats,
                beat_type: t.beat_type,
                full: Some(Box::new(ext)),
            });
        }
    }
    out
}

/// Measure-scoped header state for one document-global staff: active
/// clef, key signature, and time signature at a given 1-based measure.
/// Emitted at measure 1 (initial state) and at every subsequent measure
/// where `<attributes>` changes clef, key, or time on that staff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasureStaffHeader {
    pub measure: u32,
    pub staff: u32,
    pub clef_sign: char,
    pub clef_line: u32,
    pub key_fifths: i32,
    pub beats: u32,
    pub beat_type: u32,
}

/// Collect [`MeasureStaffHeader`]s in document-global staff order:
/// measure 1 establishes each staff's opening clef/key/time, and every
/// later measure with an `<attributes>` change emits an updated record
/// for each affected staff. Staff indexing mirrors [`staff_headers`]
/// and [`notation_events`] exactly.
pub fn measure_staff_headers(xml: &str) -> Result<Vec<MeasureStaffHeader>, String> {
    let mut out: Vec<MeasureStaffHeader> = Vec::new();
    let mut staff_base = 0u32;
    for part_xml in elements(xml, "part") {
        let measures = elements(part_xml, "measure");
        let mut part_staves = 1u32;
        let mut probe_staff = 1u32;
        for meas in &measures {
            for it in measure_items(meas) {
                match it {
                    Item::Attributes(a) => {
                        if let Some(s) = a.staves {
                            part_staves = part_staves.max(s.max(1));
                        }
                    }
                    Item::Note(n) => {
                        let local = n.staff.unwrap_or(probe_staff).max(1);
                        probe_staff = local;
                        part_staves = part_staves.max(local);
                    }
                    _ => {}
                }
            }
        }
        let n_staves = part_staves as usize;
        let mut cur_clefs: Vec<(char, u32)> = vec![('G', 2); n_staves];
        let mut cur_key: i32 = 0;
        let mut cur_time: (u32, u32) = (4, 4);
        for (ordinal0, meas) in measures.iter().enumerate() {
            let measure = ordinal0 as u32 + 1;
            let mut changed = vec![measure == 1; n_staves];
            for it in measure_items(meas) {
                if let Item::Attributes(a) = it {
                    for (n, sign, line, _oct) in a.clefs {
                        let idx = n.saturating_sub(1) as usize;
                        if idx < n_staves && cur_clefs[idx] != (sign, line) {
                            cur_clefs[idx] = (sign, line);
                            changed[idx] = true;
                        }
                    }
                    if let Some(k) = a.key_fifths {
                        if cur_key != k {
                            cur_key = k;
                            changed.fill(true);
                        }
                    }
                    if let Some(t) = a.time {
                        let v = (t.beats, t.beat_type);
                        if cur_time != v {
                            cur_time = v;
                            changed.fill(true);
                        }
                    }
                }
            }
            for idx in 0..n_staves {
                if changed[idx] {
                    out.push(MeasureStaffHeader {
                        measure,
                        staff: staff_base + idx as u32,
                        clef_sign: cur_clefs[idx].0,
                        clef_line: cur_clefs[idx].1,
                        key_fifths: cur_key,
                        beats: cur_time.0,
                        beat_type: cur_time.1,
                    });
                }
            }
        }
        staff_base += part_staves;
    }
    Ok(out)
}

/// One engraved staff system: the measure span on one page between
/// `<print new-system="yes">` / `<print new-page="yes">` markers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemSpan {
    /// 1-based page number (from `page-number`, else sequential).
    pub page: u32,
    /// 0-based system index within `page`.
    pub system_idx: u32,
    /// 1-based inclusive first measure of the system.
    pub start_measure: u32,
    /// 1-based inclusive last measure of the system.
    pub end_measure: u32,
}

/// List the `(page, system, measure-span)` breaks of part 1, sourced
/// from `<print new-system="yes">` and `<print new-page="yes">` tags.
/// A new page also starts system 0 on that page. Breaks at measure 1
/// are ignored (measure 1 always opens the first span); the final span
/// closes at the last measure of part 1.
pub fn system_breaks(xml: &str) -> Vec<SystemSpan> {
    let part_xml = match elements(xml, "part").into_iter().next() {
        Some(p) => p,
        None => return Vec::new(),
    };
    let measures = elements(part_xml, "measure");
    let total = measures.len() as u32;
    if total == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur_page = 1u32;
    let mut sys_idx = 0u32;
    let mut span_start = 1u32;
    for (ordinal0, meas) in measures.iter().enumerate() {
        let measure = ordinal0 as u32 + 1;
        if measure <= 1 {
            continue;
        }
        let mut is_page = false;
        let mut is_system = false;
        for it in measure_items(meas) {
            match it {
                Item::NewPage(_) => is_page = true,
                Item::NewSystem => is_system = true,
                _ => {}
            }
        }
        if is_page {
            out.push(SystemSpan {
                page: cur_page,
                system_idx: sys_idx,
                start_measure: span_start,
                end_measure: measure - 1,
            });
            // Prefer the engraved `page-number`; fall back to sequential.
            cur_page = page_number_attr(meas).unwrap_or(cur_page + 1).max(1);
            sys_idx = 0;
            span_start = measure;
        } else if is_system {
            out.push(SystemSpan {
                page: cur_page,
                system_idx: sys_idx,
                start_measure: span_start,
                end_measure: measure - 1,
            });
            sys_idx += 1;
            span_start = measure;
        }
    }
    out.push(SystemSpan {
        page: cur_page,
        system_idx: sys_idx,
        start_measure: span_start,
        end_measure: total,
    });
    out
}

/// The `page-number` attribute of the first `<print ...>` tag in a
/// measure body, if present and numeric.
fn page_number_attr(meas: &str) -> Option<u32> {
    let p = meas.find("<print")?;
    let tag_end = meas[p..].find('>')? + p;
    let tag = &meas[p..tag_end];
    tag.split("page-number=\"")
        .nth(1)?
        .split('"')
        .next()?
        .parse::<u32>()
        .ok()
}

/// One note or rest for bekern emission: document-global staff, beats,
/// ties kept (the scorer's [`ScoreEvent`] drops ties and rests).
///
/// Mid-stream notation state rides on the first non-chord event at or
/// after its position: clef/key/time changes (`clef_change`,
/// `key_change`, `time_change`), measure dynamics/hairpins (`dynamic`
/// as a `dyn-*` token, `hairpin` as a `hairpin-*-start|stop` token) and
/// an opening repeat (`barline_left`). A closing barline
/// (`barline_right`) rides on the measure's last event instead. Grace
/// notes are kept (flagged); only grace rests are un-notatable.
#[derive(Debug, Clone, PartialEq)]
pub struct BekernNote {
    pub measure: u32,
    pub onset: f64,
    /// `None` = rest.
    pub pitch: Option<(char, i32, i32)>,
    /// Written beats (tuplet scaling already undone in tick space).
    /// For grace notes: the engraved `<type>` value (display only).
    pub dur_beats: f64,
    pub voice: u32,
    pub staff: u32,
    pub tie_start: bool,
    pub tie_stop: bool,
    pub grace: bool,
    /// Monotonic per-measure sequence ID distinguishing sequential grace notes
    /// (different `grace_seq`) from simultaneous grace-chord tones (same
    /// `grace_seq`); `0` for non-grace events.
    pub grace_seq: u32,
    pub slur_start: bool,
    pub slur_stop: bool,
    /// Closed-subset modifiers (`stacc`, `accent`, `tenuto`, `fermata`).
    pub articulations: Vec<String>,
    /// Extended `bekern+v2` articulations/ornaments/technical (`art-*`).
    pub v2_articulations: Vec<String>,
    /// Cue-sized note (`<cue/>`).
    pub cue: bool,
    /// Relative cross-staff shift (`-1` = `xstaff-up`, `+1` = `xstaff-down`).
    pub xstaff: Option<i8>,
    /// `(actual, normal)` tuplet ratio of this note, if any.
    pub tuplet_ratio: Option<(u32, u32)>,
    /// Tuplet `number` of a span starting on this note, if any.
    pub tuplet_start: Option<u32>,
    /// Tuplet `number` of a span ending on this note, if any.
    pub tuplet_stop: Option<u32>,
    /// Whole-bar rest: emitted as a lone `bar-rest` token.
    pub measure_rest: bool,
    /// Mid-stream clef change taking effect here, if any.
    pub clef_change: Option<(char, u32, Option<i32>)>,
    /// Mid-stream key change (`fifths`), if any.
    pub key_change: Option<i32>,
    /// Mid-stream time change (`beats`, `beat-type`), if any.
    pub time_change: Option<(u32, u32)>,
    /// Measure/inline dynamic (`dyn-*` legacy 7-token subset), if any.
    pub dynamic: Option<String>,
    /// Extended `bekern+v2` dynamic (`dyn-ppp`, `dyn-sf`, `dyn-fp`, ...), if any.
    pub v2_dynamic: Option<String>,
    /// Additional dynamics at the same onset when multiple `<direction>` blocks precede this note.
    pub extra_dynamics: Vec<String>,
    /// Hairpin event (`hairpin-*-start|stop` token spelling), if any.
    pub hairpin: Option<String>,
    /// Additional hairpin events at the same onset.
    pub extra_hairpins: Vec<String>,
    /// Octave-shift event (`ottava-8va` | `ottava-8vb` | `ottava-stop`), if any.
    pub ottava: Option<String>,
    /// Opening repeat (`bar-repeat-left`), if any.
    pub barline_left: Option<String>,
    /// Closing barline style token, if any.
    pub barline_right: Option<String>,
    /// Opening volta bracket (`volta-1` | `volta-2`), if any.
    pub volta: Option<String>,
    /// Optional `bekern-full` 4-layer metadata (ignored by `v1`/`v2`).
    pub full: Option<Box<FullBekernNoteExt>>,
}

/// Flatten a Partwise 3.1 document to [`BekernNote`]s: same cursors,
/// backup/forward handling and staff indexing as [`score_events`], but
/// rests are emitted, ties are kept, and grace notes are kept flagged
/// (only grace rests are un-notatable and skipped by the tokenizer).
/// Mid-stream clef/key/time changes, measure dynamics/hairpins, and
/// barlines ride on their carrier events (see [`BekernNote`]).
pub fn bekern_events(xml: &str) -> Result<Vec<BekernNote>, String> {
    let mut out: Vec<BekernNote> = Vec::new();
    let mut staff_base = 0u32;
    for part_xml in elements(xml, "part") {
        let mut divisions = 1u32;
        let mut part_staves = 1u32;
        for meas in elements(part_xml, "measure") {
            let items = measure_items(meas);
            for it in &items {
                if let Item::Attributes(a) = it {
                    if let Some(s) = a.staves {
                        part_staves = part_staves.max(s.max(1));
                    }
                }
            }
        }
        // Notation state in effect at the part start (seeded silently by
        // the first attributes block) versus pending changes (diffs that
        // ride on the next non-chord event).
        let mut cur_clefs: HashMap<u32, (char, u32, Option<i32>)> = HashMap::new();
        let mut voice_home_staff: HashMap<u32, u32> = HashMap::new();
        let mut cur_key: Option<i32> = None;
        let mut cur_time: Option<(u32, u32)> = None;
        let mut cur_time_v4: (Option<String>, Option<String>) = (None, None);
        let mut pend_clef: HashMap<u32, (char, u32, Option<i32>)> = HashMap::new();
        let mut pend_key: Option<i32> = None;
        let mut pend_time: Option<(u32, u32)> = None;
        let mut pend_time_symbol: Option<String> = None;
        let mut pend_time_beats_expr: Option<String> = None;
        let mut pend_dyn: Option<String> = None;
        let mut pend_v2_dyn: Option<String> = None;
        let mut pend_extra_dyns: Vec<String> = Vec::new();
        let mut pend_v4_dyns: Vec<String> = Vec::new();
        let mut pend_hair: Option<String> = None;
        let mut pend_extra_hairpins: Vec<String> = Vec::new();
        let mut pend_ottava: Option<String> = None;
        let mut pend_bleft: Option<String> = None;
        let mut pend_volta: Option<String> = None;
        let mut pend_volta_stop: Option<String> = None;
        // `bekern-full` pending Layer 0/2/3 state for this part.
        let mut cur_instrument: Option<String> = None;
        let mut cur_transpose: (i32, i32) = (0, 0);
        let mut active_15_dir: Option<&'static str> = None; // "15ma" or "15mb"
        let mut pend_multirest: Option<u32> = None;
        let mut pend_mrep: Option<u32> = None;
        let mut active_mrep: Option<u32> = None;
        let mut active_slash: bool = false;
        let mut active_slash_use_stems: bool = false;
        let mut pend_slash_style: Option<bool> = None;
        let mut pend_slash_use_stems: bool = false;
        let mut pend_beat_repeat: Option<u8> = None;
        let mut pend_staff_hidden: HashMap<u32, bool> = HashMap::new();
        let mut pend_inst_change: Option<String> = None;
        let mut pend_transpose: Option<(i32, i32)> = None;
        let mut pend_nav: Vec<String> = Vec::new();
        let mut pend_num_hairpins: Vec<String> = Vec::new();
        let mut pend_ottava_15: Vec<String> = Vec::new();
        let mut pend_pedals: Vec<String> = Vec::new();
        let mut pend_v4_dirs: Vec<String> = Vec::new();
        let mut pend_text_spans: Vec<(String, String)> = Vec::new();
        // A closing barline seen before any carrier event of its measure
        // (unusual order): held until the measure's next event arrives.
        let mut held_bright: Option<(u32, String)> = None;
        let mut held_v4_bright: Option<(u32, String)> = None;
        // Index of the last pushed non-chord event of this part:
        // measure-end marks retro-stamp onto it (chord tones never
        // carry marks, keeping chord runs token-adjacent).
        let mut last_plain: Option<usize> = None;
        // Last measure ordinal of this part (for the end-of-part
        // flush guard).
        let mut last_ordinal = 0u32;
        for (ordinal0, meas) in elements(part_xml, "measure").into_iter().enumerate() {
            let measure = ordinal0 as u32 + 1;
            last_ordinal = measure;
            let meas_open = meas.find('>').map(|q| &meas[..q]).unwrap_or("");
            let is_pickup = meas_open.contains("implicit=\"yes\"")
                || attr_value(meas_open, "number").as_deref() == Some("0");
            let mut pend_pickup = is_pickup;
            // A held barline whose measure produced no carrier event is
            // lost (an event-free measure carries nothing by design).
            if let Some((hm, _)) = &held_bright {
                if *hm < measure {
                    held_bright = None;
                }
            }
            if let Some((hm, _)) = &held_v4_bright {
                if *hm < measure {
                    held_v4_bright = None;
                }
            }
            // Measure-end marks (dynamics, hairpins, opening repeats)
            // pending with no later same-measure event stamp onto the
            // closing measure's last plain event; unclaimed marks die
            // with their measure (an event-free measure carries
            // nothing). Attribute changes (clef/key/time) instead keep
            // flowing forward — they take effect at their position,
            // which may be the next measure.
            if measure > 1 {
                let prev = measure - 1;
                if let Some(idx) = last_plain {
                    if out.get(idx).map(|e| e.measure) == Some(prev) {
                        if let Some(tok) = pend_dyn.take() {
                            out[idx].dynamic = Some(tok);
                        }
                        if let Some(tok) = pend_v2_dyn.take() {
                            out[idx].v2_dynamic = Some(tok);
                        }
                        if !pend_extra_dyns.is_empty() {
                            out[idx].extra_dynamics.append(&mut pend_extra_dyns);
                        }
                        if let Some(tok) = pend_hair.take() {
                            out[idx].hairpin = Some(tok);
                        }
                        if !pend_extra_hairpins.is_empty() {
                            out[idx].extra_hairpins.append(&mut pend_extra_hairpins);
                        }
                        if let Some(tok) = pend_ottava.take() {
                            out[idx].ottava = Some(tok);
                        }
                        if let Some(tok) = pend_bleft.take() {
                            out[idx].barline_left = Some(tok);
                        }
                        if let Some(tok) = pend_volta.take() {
                            out[idx].volta = Some(tok);
                        }
                        if pend_volta_stop.is_some()
                            || pend_beat_repeat.is_some()
                            || !pend_v4_dyns.is_empty()
                            || !pend_v4_dirs.is_empty()
                            || !pend_nav.is_empty()
                            || !pend_num_hairpins.is_empty()
                            || !pend_ottava_15.is_empty()
                            || !pend_pedals.is_empty()
                            || !pend_text_spans.is_empty()
                        {
                            let f = out[idx]
                                .full
                                .get_or_insert_with(|| Box::new(FullBekernNoteExt::default()));
                            if let Some(vs) = pend_volta_stop.take() {
                                f.volta_stop = Some(vs);
                            }
                            if let Some(br) = pend_beat_repeat.take() {
                                f.beat_repeat = Some(br);
                            }
                            f.v4_dynamics.append(&mut pend_v4_dyns);
                            f.v4_directions.append(&mut pend_v4_dirs);
                            f.navigation.append(&mut pend_nav);
                            f.numbered_hairpins.append(&mut pend_num_hairpins);
                            f.ottava_15.append(&mut pend_ottava_15);
                            f.pedals.append(&mut pend_pedals);
                            f.text_spans.append(&mut pend_text_spans);
                        }
                    }
                }
                pend_dyn = None;
                pend_v2_dyn = None;
                pend_extra_dyns.clear();
                pend_v4_dyns.clear();
                pend_hair = None;
                pend_extra_hairpins.clear();
                pend_ottava = None;
                pend_bleft = None;
                pend_volta = None;
                pend_volta_stop = None;
                pend_multirest = None;
                pend_mrep = None;
                pend_slash_style = None;
                pend_slash_use_stems = false;
                pend_beat_repeat = None;
                pend_staff_hidden.clear();
                pend_inst_change = None;
                pend_nav.clear();
                pend_num_hairpins.clear();
                pend_ottava_15.clear();
                pend_pedals.clear();
                pend_v4_dirs.clear();
                pend_text_spans.clear();
            }
            let mut div = divisions as f64;
            let meas_start_len = out.len();
            if let Some(mrep) = active_mrep {
                pend_mrep = Some(mrep);
            }
            let mut cursor = 0i64;
            let mut last_onset = 0i64;
            let mut last_staff = 1u32;
            let mut grace_seq = 0u32;
            let mut deferred_text_spans: Vec<(i64, Option<u32>, String, String)> = Vec::new();
            let mut deferred_dirs: Vec<(i64, DirEv)> = Vec::new();
            let find_target_note_idx = |out: &[BekernNote],
                                        start_len: usize,
                                        target_beats: f64,
                                        target_global_staff: Option<u32>|
             -> Option<usize> {
                if start_len >= out.len() {
                    return None;
                }
                let search = |filter_staff: Option<u32>| -> Option<usize> {
                    let mut best_idx: Option<usize> = None;
                    let mut best_dist = f64::INFINITY;
                    let mut best_onset = f64::INFINITY;
                    for (k, ev) in out[start_len..].iter().enumerate() {
                        if let Some(st) = filter_staff {
                            if ev.staff != st {
                                continue;
                            }
                        }
                        let idx = start_len + k;
                        let dist = (ev.onset - target_beats).abs();
                        if dist + 1e-6 < best_dist
                            || ((dist - best_dist).abs() <= 1e-6
                                && ev.onset <= target_beats + 1e-3
                                && best_onset > target_beats + 1e-3)
                        {
                            best_dist = dist;
                            best_onset = ev.onset;
                            best_idx = Some(idx);
                        }
                    }
                    best_idx
                };
                if let Some(st) = target_global_staff {
                    if let Some(idx) = search(Some(st)) {
                        return Some(idx);
                    }
                }
                search(None)
            };
            let find_harm_target_note_idx = |out: &[BekernNote],
                                             start_len: usize,
                                             target_beats: f64,
                                             target_global_staff: Option<u32>|
             -> Option<usize> {
                if start_len >= out.len() {
                    return None;
                }
                let search = |filter_staff: Option<u32>| -> Option<usize> {
                    // 1. Exact onset match (prefer smallest voice).
                    let mut exact: Option<(usize, u32)> = None;
                    // 2. Sustaining note/rest containing `target_beats` (`ev.onset < target_beats < ev.onset + dur`).
                    let mut containing: Option<(usize, f64, u32)> = None;
                    for (k, ev) in out[start_len..].iter().enumerate() {
                        if let Some(st) = filter_staff {
                            if ev.staff != st {
                                continue;
                            }
                        }
                        let idx = start_len + k;
                        if (ev.onset - target_beats).abs() <= 1e-3 {
                            if exact.is_none_or(|(_, bv)| ev.voice < bv) {
                                exact = Some((idx, ev.voice));
                            }
                        } else if ev.onset <= target_beats + 1e-3
                            && (ev.measure_rest || target_beats < ev.onset + ev.dur_beats - 1e-3)
                        {
                            let delta = (target_beats - ev.onset).max(0.0);
                            if containing.is_none_or(|(_, bd, bv)| {
                                delta + 1e-6 < bd || ((delta - bd).abs() <= 1e-6 && ev.voice < bv)
                            }) {
                                containing = Some((idx, delta, ev.voice));
                            }
                        }
                    }
                    exact
                        .map(|(i, _)| i)
                        .or_else(|| containing.map(|(i, _, _)| i))
                };
                if let Some(st) = target_global_staff {
                    if let Some(idx) = search(Some(st)) {
                        return Some(idx);
                    }
                }
                search(None)
            };
            let push_dir_to_pend =
                |d: DirEv,
                 pend_dyn: &mut Option<String>,
                 pend_v2_dyn: &mut Option<String>,
                 pend_extra_dyns: &mut Vec<String>,
                 pend_v4_dyns: &mut Vec<String>,
                 pend_hair: &mut Option<String>,
                 pend_extra_hairpins: &mut Vec<String>,
                 pend_ottava: &mut Option<String>,
                 pend_num_hairpins: &mut Vec<String>,
                 pend_ottava_15: &mut Vec<String>,
                 active_15_dir: &mut Option<&'static str>,
                 pend_pedals: &mut Vec<String>,
                 pend_v4_dirs: &mut Vec<String>,
                 pend_nav: &mut Vec<String>,
                 pend_inst_change: &mut Option<String>,
                 pend_text_spans: &mut Vec<(String, String)>| {
                    if let Some(tok) = d.dynamic {
                        *pend_dyn = Some(tok);
                    }
                    if let Some(tok) = d.v2_dynamic {
                        if let Some(prev_tok) = pend_v2_dyn.replace(tok) {
                            pend_extra_dyns.push(prev_tok);
                        }
                    }
                    if let Some(tok) = d.v4_dynamic {
                        pend_v4_dyns.push(tok);
                    }
                    if let Some(tok) = d.wedge {
                        if let Some(prev_tok) = pend_hair.replace(tok) {
                            pend_extra_hairpins.push(prev_tok);
                        }
                    }
                    if let Some(tok) = d.ottava {
                        *pend_ottava = Some(tok);
                    }
                    if let Some(tok) = d.full_hairpin {
                        pend_num_hairpins.push(tok);
                    }
                    if let Some(tok) = d.ottava_15 {
                        match tok.as_str() {
                            "15ma-open" => {
                                *active_15_dir = Some("15ma");
                                pend_ottava_15.push(tok);
                            }
                            "15mb-open" => {
                                *active_15_dir = Some("15mb");
                                pend_ottava_15.push(tok);
                            }
                            "15-stop" => {
                                let close_tok = match active_15_dir.take() {
                                    Some("15mb") => "15mb-close",
                                    _ => "15ma-close",
                                };
                                pend_ottava_15.push(close_tok.to_string());
                            }
                            _ => {}
                        }
                    }
                    if let Some(tok) = d.pedal {
                        pend_pedals.push(tok);
                    }
                    if !d.v4_directions.is_empty() {
                        pend_v4_dirs.extend(d.v4_directions);
                    }
                    if !d.navigation.is_empty() {
                        pend_nav.extend(d.navigation);
                    }
                    if let Some(ic) = d.inst_change {
                        *pend_inst_change = Some(ic);
                    }
                    if !d.text_spans.is_empty() {
                        pend_text_spans.extend(d.text_spans);
                    }
                };
            let attach_dir_to_event =
                |d: DirEv, ev: &mut BekernNote, active_15_dir: &mut Option<&'static str>| {
                    if let Some(tok) = d.dynamic {
                        if ev.dynamic.is_none() {
                            ev.dynamic = Some(tok);
                        } else {
                            ev.extra_dynamics.push(tok);
                        }
                    }
                    if let Some(tok) = d.v2_dynamic {
                        if ev.v2_dynamic.is_none() {
                            ev.v2_dynamic = Some(tok);
                        } else {
                            ev.extra_dynamics.push(tok);
                        }
                    }
                    if let Some(tok) = d.wedge {
                        if ev.hairpin.is_none() {
                            ev.hairpin = Some(tok);
                        } else {
                            ev.extra_hairpins.push(tok);
                        }
                    }
                    if let Some(tok) = d.ottava {
                        ev.ottava = Some(tok);
                    }
                    if d.v4_dynamic.is_some()
                        || d.full_hairpin.is_some()
                        || d.ottava_15.is_some()
                        || d.pedal.is_some()
                        || !d.v4_directions.is_empty()
                        || !d.navigation.is_empty()
                        || d.inst_change.is_some()
                        || !d.text_spans.is_empty()
                    {
                        let f = ev
                            .full
                            .get_or_insert_with(|| Box::new(FullBekernNoteExt::default()));
                        if let Some(tok) = d.v4_dynamic {
                            f.v4_dynamics.push(tok);
                        }
                        if let Some(tok) = d.full_hairpin {
                            f.numbered_hairpins.push(tok);
                        }
                        if let Some(tok) = d.ottava_15 {
                            match tok.as_str() {
                                "15ma-open" => {
                                    *active_15_dir = Some("15ma");
                                    f.ottava_15.push(tok);
                                }
                                "15mb-open" => {
                                    *active_15_dir = Some("15mb");
                                    f.ottava_15.push(tok);
                                }
                                "15-stop" => {
                                    let close_tok = match active_15_dir.take() {
                                        Some("15mb") => "15mb-close",
                                        _ => "15ma-close",
                                    };
                                    f.ottava_15.push(close_tok.to_string());
                                }
                                _ => {}
                            }
                        }
                        if let Some(tok) = d.pedal {
                            f.pedals.push(tok);
                        }
                        f.v4_directions.extend(d.v4_directions);
                        f.navigation.extend(d.navigation);
                        if let Some(ic) = d.inst_change {
                            f.inst_change = Some(ic);
                        }
                        f.text_spans.extend(d.text_spans);
                    }
                };
            let items = measure_items(meas);
            let mut tempo_marker_onsets: HashSet<i64> = HashSet::new();
            {
                let mut sim_cursor = 0i64;
                for it in &items {
                    match it {
                        Item::Backup(d) => sim_cursor -= *d,
                        Item::Forward(d) => sim_cursor += *d,
                        Item::Note(n) => {
                            if !n.chord && !n.grace {
                                sim_cursor += n.duration.unwrap_or(0);
                            }
                        }
                        Item::Direction(d) if d.has_tempo_marker => {
                            tempo_marker_onsets.insert((sim_cursor + d.offset).max(0));
                        }
                        Item::SoundTempo { offset } => {
                            tempo_marker_onsets.insert((sim_cursor + *offset).max(0));
                        }
                        _ => {}
                    }
                }
            }
            for it in items {
                match it {
                    Item::Attributes(a) => {
                        if let Some(d) = a.divisions {
                            if d > 0 {
                                divisions = d;
                                div = divisions as f64;
                            }
                        }
                        for (n, sign, line, oct) in a.clefs {
                            if cur_clefs.get(&n).copied() != Some((sign, line, oct)) {
                                if cur_clefs.contains_key(&n) {
                                    pend_clef.insert(n, (sign, line, oct));
                                }
                                cur_clefs.insert(n, (sign, line, oct));
                            }
                        }
                        if let Some(k) = a.key_fifths {
                            if cur_key != Some(k) {
                                if cur_key.is_some() {
                                    pend_key = Some(k);
                                }
                                cur_key = Some(k);
                            }
                        }
                        if let Some(t) = a.time {
                            let v = (t.beats, t.beat_type);
                            let v4 = (a.time_symbol.clone(), a.time_beats_expr.clone());
                            if cur_time != Some(v) || cur_time_v4 != v4 {
                                if cur_time.is_some() {
                                    pend_time = Some(v);
                                    pend_time_symbol = v4.0.clone();
                                    pend_time_beats_expr = v4.1.clone();
                                }
                                cur_time = Some(v);
                                cur_time_v4 = v4;
                            }
                        }
                        if let Some(mr) = a.multirest {
                            pend_multirest = Some(mr);
                        }
                        if let Some(mrep_ev) = a.measure_repeat {
                            active_mrep = mrep_ev;
                            pend_mrep = Some(mrep_ev.unwrap_or(0));
                        }
                        if let Some(sl) = a.slash_style {
                            active_slash = sl;
                            active_slash_use_stems = sl && a.slash_use_stems;
                            pend_slash_style = Some(sl);
                            pend_slash_use_stems = a.slash_use_stems;
                        }
                        if let Some(br) = a.beat_repeat {
                            pend_beat_repeat = Some(br);
                        }
                        for hidden_st in a.staff_hidden {
                            pend_staff_hidden.insert(hidden_st, true);
                        }
                        if !a.v4_directions.is_empty() {
                            pend_v4_dirs.extend(a.v4_directions);
                        }
                        if let Some(tr) = a.transpose {
                            let is_initial_header =
                                measure == 1 && cursor == 0 && last_plain.is_none();
                            if !is_initial_header && tr != cur_transpose {
                                pend_transpose = Some(tr);
                            }
                            cur_transpose = tr;
                        }
                    }
                    Item::NewPage(_) | Item::NewSystem | Item::SoundTempo { .. } => {}
                    it @ (Item::Harmony { .. }
                    | Item::FretGrid { .. }
                    | Item::FiguredBass { .. }) => {
                        let (tag, text, offset, staff) = match it {
                            Item::Harmony {
                                text,
                                offset,
                                staff,
                            } => ("<harm>", text, offset, staff),
                            Item::FretGrid {
                                text,
                                offset,
                                staff,
                            } => ("<fret-grid>", text, offset, staff),
                            Item::FiguredBass {
                                text,
                                offset,
                                staff,
                            } => ("<fb>", text, offset, staff),
                            _ => unreachable!(),
                        };
                        let gstaff = staff.map(|s| staff_base + s.max(1) - 1);
                        if offset < 0 {
                            let target_beats = round3((cursor + offset).max(0) as f64 / div);
                            let idx_opt = if tag == "<harm>" {
                                find_harm_target_note_idx(
                                    &out,
                                    meas_start_len,
                                    target_beats,
                                    gstaff,
                                )
                                .or_else(|| {
                                    find_target_note_idx(&out, meas_start_len, target_beats, gstaff)
                                })
                            } else {
                                find_target_note_idx(&out, meas_start_len, target_beats, gstaff)
                            };
                            if let Some(idx) = idx_opt {
                                let delta = round3((target_beats - out[idx].onset).max(0.0));
                                let f = out[idx]
                                    .full
                                    .get_or_insert_with(|| Box::new(FullBekernNoteExt::default()));
                                let sp_idx = f.text_spans.len();
                                f.text_spans.push((tag.to_string(), text));
                                if tag == "<harm>" && delta > 1e-3 {
                                    f.harm_offsets.push((sp_idx, delta));
                                }
                            } else {
                                pend_text_spans.push((tag.to_string(), text));
                            }
                        } else if offset > 0
                            || out.len() > meas_start_len
                            || staff.is_some_and(|s| s > 1)
                        {
                            deferred_text_spans.push((
                                cursor + offset,
                                staff,
                                tag.to_string(),
                                text,
                            ));
                        } else {
                            pend_text_spans.push((tag.to_string(), text));
                        }
                    }
                    Item::Direction(mut d) => {
                        let dir_onset_ticks = (cursor + d.offset).max(0);
                        let is_opening_tempo_pos = measure == 1 && dir_onset_ticks == 0;
                        let promote_colocated = tempo_marker_onsets.contains(&dir_onset_ticks)
                            && d.opening_above_tempo_eligible;
                        let promote_opening =
                            is_opening_tempo_pos && d.opening_above_tempo_eligible;
                        if d.placement_above
                            && d.staff.is_none_or(|s| s == 1)
                            && (promote_colocated || promote_opening)
                        {
                            if let Some(idx) = d.words_dir_span_idx {
                                if let Some(span) = d.text_spans.get_mut(idx) {
                                    span.0 = "<tempo>".to_string();
                                }
                            }
                        }
                        let offset = d.offset;
                        let gstaff = d.staff.map(|s| staff_base + s.max(1) - 1);
                        if offset < 0 {
                            let target_beats = round3((cursor + offset).max(0) as f64 / div);
                            if let Some(idx) =
                                find_target_note_idx(&out, meas_start_len, target_beats, gstaff)
                            {
                                attach_dir_to_event(d, &mut out[idx], &mut active_15_dir);
                            } else {
                                push_dir_to_pend(
                                    d,
                                    &mut pend_dyn,
                                    &mut pend_v2_dyn,
                                    &mut pend_extra_dyns,
                                    &mut pend_v4_dyns,
                                    &mut pend_hair,
                                    &mut pend_extra_hairpins,
                                    &mut pend_ottava,
                                    &mut pend_num_hairpins,
                                    &mut pend_ottava_15,
                                    &mut active_15_dir,
                                    &mut pend_pedals,
                                    &mut pend_v4_dirs,
                                    &mut pend_nav,
                                    &mut pend_inst_change,
                                    &mut pend_text_spans,
                                );
                            }
                        } else if offset > 0 {
                            deferred_dirs.push((cursor + offset, d));
                        } else {
                            if out.len() > meas_start_len || d.staff.is_some_and(|s| s > 1) {
                                let has_deferred_mark = d.pedal.is_some()
                                    || !d.text_spans.is_empty()
                                    || d.v4_directions.iter().any(|v| v.starts_with("pedal-line-"));
                                if has_deferred_mark {
                                    let mut ped_v4 = Vec::new();
                                    d.v4_directions.retain(|v| {
                                        if v.starts_with("pedal-line-") {
                                            ped_v4.push(v.clone());
                                            false
                                        } else {
                                            true
                                        }
                                    });
                                    let deferred = DirEv {
                                        pedal: d.pedal.take(),
                                        text_spans: std::mem::take(&mut d.text_spans),
                                        v4_directions: ped_v4,
                                        offset: 0,
                                        staff: d.staff,
                                        ..Default::default()
                                    };
                                    deferred_dirs.push((cursor, deferred));
                                }
                            }
                            push_dir_to_pend(
                                d,
                                &mut pend_dyn,
                                &mut pend_v2_dyn,
                                &mut pend_extra_dyns,
                                &mut pend_v4_dyns,
                                &mut pend_hair,
                                &mut pend_extra_hairpins,
                                &mut pend_ottava,
                                &mut pend_num_hairpins,
                                &mut pend_ottava_15,
                                &mut active_15_dir,
                                &mut pend_pedals,
                                &mut pend_v4_dirs,
                                &mut pend_nav,
                                &mut pend_inst_change,
                                &mut pend_text_spans,
                            );
                        }
                    }
                    Item::Barline(b) => {
                        if b.middle {
                            let st = match b.style.as_deref() {
                                Some("light-light") => "double",
                                Some(s) => s,
                                None => "single",
                            };
                            pend_v4_dirs.push(format!("bar-mid:{st}"));
                        }
                        if let Some(cnt) = b.repeat_times {
                            let tok = format!("rep-count:{cnt}");
                            match last_plain {
                                Some(idx) if out.get(idx).map(|e| e.measure) == Some(measure) => {
                                    let f = out[idx].full.get_or_insert_with(|| {
                                        Box::new(FullBekernNoteExt::default())
                                    });
                                    if !f.v4_directions.iter().any(|d| d == &tok) {
                                        f.v4_directions.push(tok);
                                    }
                                }
                                _ => {
                                    if !pend_v4_dirs.iter().any(|d| d == &tok) {
                                        pend_v4_dirs.push(tok);
                                    }
                                }
                            }
                        }
                        if let Some(tok) = left_barline_token(&b) {
                            pend_bleft = Some(tok);
                        }
                        if let Some(tok) = b.volta.clone() {
                            pend_volta = Some(tok);
                        }
                        if let Some(vstop) = b.volta_stop {
                            pend_volta_stop = Some(vstop.to_string());
                        }
                        for nav in b.navigation.iter() {
                            if !pend_nav.contains(nav) {
                                pend_nav.push(nav.clone());
                            }
                        }
                        if let Some(tok) = right_barline_token(&b) {
                            // Right barlines close the current measure:
                            // stamp its last plain event, else hold for
                            // its next event.
                            match last_plain {
                                Some(idx) if out.get(idx).map(|e| e.measure) == Some(measure) => {
                                    out[idx].barline_right = Some(tok);
                                }
                                _ => {
                                    held_bright = Some((measure, tok));
                                }
                            }
                        }
                        if let Some(v4tok) = v4_right_barline_token(&b) {
                            match last_plain {
                                Some(idx) if out.get(idx).map(|e| e.measure) == Some(measure) => {
                                    out[idx]
                                        .full
                                        .get_or_insert_with(|| {
                                            Box::new(FullBekernNoteExt::default())
                                        })
                                        .v4_barline_right = Some(v4tok);
                                }
                                _ => {
                                    held_v4_bright = Some((measure, v4tok));
                                }
                            }
                        }
                    }
                    Item::Backup(d) => {
                        cursor -= d;
                    }
                    Item::Forward(d) => {
                        cursor += d;
                    }
                    Item::Note(n) => {
                        let mut dur = n.duration.unwrap_or(0);
                        if n.grace {
                            dur = (grace_beats(&n.grace_type) * div).round() as i64;
                        }
                        let written_beats = match n.tuplet_ratio {
                            Some((actual, normal)) => {
                                dur as f64 * actual as f64 / (normal as f64 * div)
                            }
                            None => dur as f64 / div,
                        };
                        let onset = if n.chord { last_onset } else { cursor };
                        let local = n.staff.unwrap_or(last_staff).max(1);
                        if !n.chord {
                            if !deferred_text_spans.is_empty() {
                                let mut rem = Vec::new();
                                for (t_ticks, st_opt, tag, text) in deferred_text_spans.drain(..) {
                                    if t_ticks == onset && st_opt.is_none_or(|s| s == local) {
                                        pend_text_spans.push((tag, text));
                                    } else {
                                        rem.push((t_ticks, st_opt, tag, text));
                                    }
                                }
                                deferred_text_spans = rem;
                            }
                            if !deferred_dirs.is_empty() {
                                let mut rem = Vec::new();
                                for (t_ticks, d) in deferred_dirs.drain(..) {
                                    if t_ticks == onset && d.staff.is_none_or(|s| s == local) {
                                        push_dir_to_pend(
                                            d,
                                            &mut pend_dyn,
                                            &mut pend_v2_dyn,
                                            &mut pend_extra_dyns,
                                            &mut pend_v4_dyns,
                                            &mut pend_hair,
                                            &mut pend_extra_hairpins,
                                            &mut pend_ottava,
                                            &mut pend_num_hairpins,
                                            &mut pend_ottava_15,
                                            &mut active_15_dir,
                                            &mut pend_pedals,
                                            &mut pend_v4_dirs,
                                            &mut pend_nav,
                                            &mut pend_inst_change,
                                            &mut pend_text_spans,
                                        );
                                    } else {
                                        rem.push((t_ticks, d));
                                    }
                                }
                                deferred_dirs = rem;
                            }
                        }
                        last_staff = local;
                        part_staves = part_staves.max(local);
                        let home_staff = *voice_home_staff.entry(n.voice).or_insert(local);
                        let xstaff = if local != home_staff {
                            Some((local as i32 - home_staff as i32).clamp(-1, 1) as i8)
                        } else {
                            None
                        };
                        let xstaff_abs = if local != home_staff {
                            Some(local)
                        } else {
                            None
                        };
                        let emit_staff_local = if n.chord && local != home_staff {
                            home_staff
                        } else {
                            local
                        };
                        let is_unpitched = n.full.as_deref().is_some_and(|f| f.unpitched);
                        let is_perc_clef = cur_clefs
                            .get(&local)
                            .is_some_and(|&(sign, _, _)| matches!(sign, 'p' | 'P' | 'X'));
                        if !is_unpitched && !is_perc_clef {
                            if let Some(inst_id) = n.instrument_id.as_deref() {
                                if let Some(prev_id) = cur_instrument.as_deref() {
                                    if prev_id != inst_id {
                                        pend_inst_change = Some(inst_id.to_string());
                                        cur_instrument = Some(inst_id.to_string());
                                    }
                                } else {
                                    cur_instrument = Some(inst_id.to_string());
                                }
                            }
                        }
                        let is_tab_clef = cur_clefs
                            .get(&local)
                            .is_some_and(|&(sign, _, _)| sign == 'T');
                        let mut full_ext = n.full;
                        if !is_tab_clef {
                            if let Some(f) = full_ext.as_deref_mut() {
                                if f.tab_fret.is_none() {
                                    if let Some(s) = f.tab_string.filter(|&s| (1..=8).contains(&s))
                                    {
                                        f.tab_string = None;
                                        let ptok = format!("pstr-{s}");
                                        if !f.v4_articulations.iter().any(|a| a == &ptok) {
                                            f.v4_articulations.push(ptok);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(abs_st) = xstaff_abs {
                            full_ext
                                .get_or_insert_with(|| Box::new(FullBekernNoteExt::default()))
                                .xstaff_abs = Some(abs_st);
                        }
                        let note_grace_seq = if n.grace {
                            if !n.chord {
                                grace_seq += 1;
                            }
                            grace_seq
                        } else {
                            0
                        };
                        let mut ev = BekernNote {
                            measure,
                            onset: round3(onset as f64 / div),
                            // NoteEv stores (step, alter, octave); normalize.
                            pitch: n.pitch.map(|(s, a, o)| (s, o, a)),
                            dur_beats: written_beats,
                            voice: n.voice,
                            staff: staff_base + emit_staff_local - 1,
                            tie_start: n.tie_start,
                            tie_stop: n.tie_stop,
                            grace: n.grace,
                            grace_seq: note_grace_seq,
                            slur_start: n.slur_start,
                            slur_stop: n.slur_stop,
                            articulations: n.articulations,
                            v2_articulations: n.v2_articulations,
                            cue: n.cue,
                            xstaff,
                            tuplet_ratio: n.tuplet_ratio,
                            tuplet_start: n.tuplet_start,
                            tuplet_stop: n.tuplet_stop,
                            measure_rest: n.measure_rest,
                            clef_change: None,
                            key_change: None,
                            time_change: None,
                            dynamic: None,
                            v2_dynamic: None,
                            extra_dynamics: Vec::new(),
                            hairpin: None,
                            extra_hairpins: Vec::new(),
                            ottava: None,
                            barline_left: None,
                            barline_right: None,
                            volta: None,
                            full: full_ext,
                        };
                        // State changes attach to the next non-chord
                        // event, keeping chord runs token-adjacent.
                        if !n.chord {
                            ev.clef_change = pend_clef.remove(&local);
                            ev.key_change = pend_key.take();
                            ev.time_change = pend_time.take();
                            ev.dynamic = pend_dyn.take();
                            ev.v2_dynamic = pend_v2_dyn.take();
                            if !pend_extra_dyns.is_empty() {
                                ev.extra_dynamics = std::mem::take(&mut pend_extra_dyns);
                            }
                            ev.hairpin = pend_hair.take();
                            if !pend_extra_hairpins.is_empty() {
                                ev.extra_hairpins = std::mem::take(&mut pend_extra_hairpins);
                            }
                            ev.ottava = pend_ottava.take();
                            ev.barline_left = pend_bleft.take();
                            ev.volta = pend_volta.take();
                            if let Some((hm, tok)) = held_bright.take() {
                                if hm == measure {
                                    ev.barline_right = Some(tok);
                                }
                            }
                            let held_v4_tok = held_v4_bright
                                .take()
                                .and_then(|(hm, tok)| (hm == measure).then_some(tok));
                            let pend_hidden = pend_staff_hidden.remove(&local).unwrap_or(false);
                            let has_pend_full = pend_pickup
                                || pend_multirest.is_some()
                                || pend_mrep.is_some()
                                || pend_hidden
                                || pend_slash_style.is_some()
                                || pend_slash_use_stems
                                || pend_beat_repeat.is_some()
                                || pend_volta_stop.is_some()
                                || held_v4_tok.is_some()
                                || pend_time_symbol.is_some()
                                || pend_time_beats_expr.is_some()
                                || pend_inst_change.is_some()
                                || pend_transpose.is_some()
                                || !pend_nav.is_empty()
                                || !pend_num_hairpins.is_empty()
                                || !pend_ottava_15.is_empty()
                                || !pend_pedals.is_empty()
                                || !pend_v4_dyns.is_empty()
                                || !pend_v4_dirs.is_empty()
                                || !pend_text_spans.is_empty();
                            if has_pend_full {
                                let f = ev
                                    .full
                                    .get_or_insert_with(|| Box::new(FullBekernNoteExt::default()));
                                if pend_pickup {
                                    f.pickup = true;
                                    pend_pickup = false;
                                }
                                if let Some(mr) = pend_multirest.take() {
                                    f.multirest = Some(mr);
                                }
                                if let Some(mrep) = pend_mrep.take() {
                                    f.measure_repeat = Some(mrep);
                                }
                                if pend_hidden {
                                    f.staff_hidden = true;
                                }
                                if let Some(sl) = pend_slash_style.take() {
                                    f.slash_style = Some(sl);
                                }
                                if pend_slash_use_stems {
                                    f.slash_use_stems = true;
                                    pend_slash_use_stems = false;
                                }
                                if let Some(br) = pend_beat_repeat.take() {
                                    f.beat_repeat = Some(br);
                                }
                                if let Some(vs) = pend_volta_stop.take() {
                                    f.volta_stop = Some(vs);
                                }
                                if let Some(v4b) = held_v4_tok {
                                    f.v4_barline_right = Some(v4b);
                                }
                                if let Some(tsym) = pend_time_symbol.take() {
                                    f.time_symbol = Some(tsym);
                                }
                                if let Some(tbexpr) = pend_time_beats_expr.take() {
                                    f.time_beats_expr = Some(tbexpr);
                                }
                                if let Some(ic) = pend_inst_change.take() {
                                    f.inst_change = Some(ic);
                                }
                                if let Some(tr) = pend_transpose.take() {
                                    f.transpose_change = Some(tr);
                                }
                                if !pend_nav.is_empty() {
                                    f.navigation.append(&mut pend_nav);
                                }
                                if !pend_num_hairpins.is_empty() {
                                    f.numbered_hairpins.append(&mut pend_num_hairpins);
                                }
                                if !pend_ottava_15.is_empty() {
                                    f.ottava_15.append(&mut pend_ottava_15);
                                }
                                if !pend_pedals.is_empty() {
                                    f.pedals.append(&mut pend_pedals);
                                }
                                if !pend_v4_dyns.is_empty() {
                                    f.v4_dynamics.append(&mut pend_v4_dyns);
                                }
                                if !pend_v4_dirs.is_empty() {
                                    f.v4_directions.append(&mut pend_v4_dirs);
                                }
                                if !pend_text_spans.is_empty() {
                                    f.text_spans.append(&mut pend_text_spans);
                                }
                            }
                        }
                        out.push(ev);
                        if !n.chord {
                            last_plain = Some(out.len() - 1);
                            last_onset = cursor;
                            if !n.grace {
                                cursor += dur;
                            }
                        }
                    }
                }
            }
            deferred_text_spans.sort_by_key(|(t, _, _, _)| *t);
            for (t_ticks, st_opt, tag, text) in deferred_text_spans.drain(..) {
                let target_beats = round3(t_ticks.max(0) as f64 / div);
                let gstaff = st_opt.map(|s| staff_base + s.max(1) - 1);
                let idx_opt = if tag == "<harm>" {
                    find_harm_target_note_idx(&out, meas_start_len, target_beats, gstaff).or_else(
                        || find_target_note_idx(&out, meas_start_len, target_beats, gstaff),
                    )
                } else {
                    find_target_note_idx(&out, meas_start_len, target_beats, gstaff)
                };
                if let Some(idx) = idx_opt {
                    let delta = round3((target_beats - out[idx].onset).max(0.0));
                    let f = out[idx]
                        .full
                        .get_or_insert_with(|| Box::new(FullBekernNoteExt::default()));
                    let sp_idx = f.text_spans.len();
                    f.text_spans.push((tag.clone(), text));
                    if tag == "<harm>" && delta > 1e-3 {
                        f.harm_offsets.push((sp_idx, delta));
                    }
                } else {
                    pend_text_spans.push((tag, text));
                }
            }
            deferred_dirs.sort_by_key(|(t, _)| *t);
            for (t_ticks, d) in deferred_dirs.drain(..) {
                let target_beats = round3(t_ticks.max(0) as f64 / div);
                let gstaff = d.staff.map(|s| staff_base + s.max(1) - 1);
                if let Some(idx) = find_target_note_idx(&out, meas_start_len, target_beats, gstaff)
                {
                    attach_dir_to_event(d, &mut out[idx], &mut active_15_dir);
                } else {
                    push_dir_to_pend(
                        d,
                        &mut pend_dyn,
                        &mut pend_v2_dyn,
                        &mut pend_extra_dyns,
                        &mut pend_v4_dyns,
                        &mut pend_hair,
                        &mut pend_extra_hairpins,
                        &mut pend_ottava,
                        &mut pend_num_hairpins,
                        &mut pend_ottava_15,
                        &mut active_15_dir,
                        &mut pend_pedals,
                        &mut pend_v4_dirs,
                        &mut pend_nav,
                        &mut pend_inst_change,
                        &mut pend_text_spans,
                    );
                }
            }
            // Synthesize beat-level `quarter B 4 nh-slash` (unpitched=true) when
            // `<measure-style><slash type="start"/>` is active on a measure with
            // empty content or rest-only events (zero vocab change!).
            if active_slash {
                let n_beats = cur_time.map(|(b, _)| b.max(1) as usize).unwrap_or(4);
                let beat_dur = cur_time
                    .map(|(_, bt)| 4.0 / bt.max(1) as f64)
                    .unwrap_or(1.0);
                let meas_slice = &out[meas_start_len..];
                let only_rests_or_empty =
                    meas_slice.is_empty() || meas_slice.iter().all(|e| e.pitch.is_none());
                if only_rests_or_empty {
                    let prev_events: Vec<BekernNote> = out.drain(meas_start_len..).collect();
                    let target_staff = prev_events.first().map(|e| e.staff).unwrap_or(staff_base);
                    let mut carry_clef = prev_events
                        .iter()
                        .find_map(|e| e.clef_change)
                        .or_else(|| pend_clef.remove(&1));
                    let mut carry_key = prev_events
                        .iter()
                        .find_map(|e| e.key_change)
                        .or_else(|| pend_key.take());
                    let mut carry_time = prev_events
                        .iter()
                        .find_map(|e| e.time_change)
                        .or_else(|| pend_time.take());
                    let mut carry_dyn = prev_events
                        .iter()
                        .find_map(|e| e.dynamic.clone())
                        .or_else(|| pend_dyn.take());
                    let mut carry_bleft = prev_events
                        .iter()
                        .find_map(|e| e.barline_left.clone())
                        .or_else(|| pend_bleft.take());
                    let mut carry_bright = prev_events
                        .iter()
                        .rev()
                        .find_map(|e| e.barline_right.clone());
                    let mut carry_volta = prev_events
                        .iter()
                        .find_map(|e| e.volta.clone())
                        .or_else(|| pend_volta.take());
                    let mut carry_text_spans: Vec<(String, String, f64)> = Vec::new();
                    for pe in &prev_events {
                        if let Some(ef) = pe.full.as_deref() {
                            for (si, (tag, txt)) in ef.text_spans.iter().enumerate() {
                                let off = if tag == "<harm>" {
                                    ef.harm_offsets
                                        .iter()
                                        .find(|&&(i, _)| i == si)
                                        .map(|&(_, d)| d)
                                        .unwrap_or(0.0)
                                } else {
                                    0.0
                                };
                                carry_text_spans.push((tag.clone(), txt.clone(), pe.onset + off));
                            }
                        }
                    }
                    for (tag, txt) in pend_text_spans.drain(..) {
                        carry_text_spans.push((tag, txt, 0.0));
                    }
                    let mut carry_mrep = prev_events
                        .iter()
                        .find_map(|e| e.full.as_deref().and_then(|f| f.measure_repeat))
                        .or_else(|| pend_mrep.take());
                    let mut carry_slash_style = prev_events
                        .iter()
                        .find_map(|e| e.full.as_deref().and_then(|f| f.slash_style))
                        .or_else(|| pend_slash_style.take());
                    let carry_slash_use_stems = prev_events
                        .iter()
                        .any(|e| e.full.as_deref().is_some_and(|f| f.slash_use_stems))
                        || std::mem::take(&mut pend_slash_use_stems)
                        || active_slash_use_stems;
                    for beat_idx in 0..n_beats {
                        let is_first = beat_idx == 0;
                        let is_last = beat_idx + 1 == n_beats;
                        let mut f_ext = FullBekernNoteExt {
                            unpitched: true,
                            notehead: Some("nh-slash".to_string()),
                            ..Default::default()
                        };
                        if is_first {
                            f_ext.measure_repeat = carry_mrep.take();
                            f_ext.slash_style = carry_slash_style.take();
                            f_ext.slash_use_stems = carry_slash_use_stems;
                        }
                        for (tag, txt, abs_beats) in &carry_text_spans {
                            let target_b = (abs_beats / beat_dur)
                                .floor()
                                .clamp(0.0, (n_beats - 1) as f64)
                                as usize;
                            if target_b == beat_idx {
                                let sp_i = f_ext.text_spans.len();
                                f_ext.text_spans.push((tag.clone(), txt.clone()));
                                let resid =
                                    round3((abs_beats - beat_idx as f64 * beat_dur).max(0.0));
                                if tag == "<harm>" && resid > 1e-3 {
                                    f_ext.harm_offsets.push((sp_i, resid));
                                }
                            }
                        }
                        out.push(BekernNote {
                            measure,
                            onset: round3(beat_idx as f64 * beat_dur),
                            pitch: Some(('B', 4, 0)),
                            dur_beats: beat_dur,
                            voice: 1,
                            staff: target_staff,
                            tie_start: false,
                            tie_stop: false,
                            grace: false,
                            grace_seq: 0,
                            slur_start: false,
                            slur_stop: false,
                            articulations: Vec::new(),
                            v2_articulations: Vec::new(),
                            cue: false,
                            xstaff: None,
                            tuplet_ratio: None,
                            tuplet_start: None,
                            tuplet_stop: None,
                            measure_rest: false,
                            clef_change: if is_first { carry_clef.take() } else { None },
                            key_change: if is_first { carry_key.take() } else { None },
                            time_change: if is_first { carry_time.take() } else { None },
                            dynamic: if is_first { carry_dyn.take() } else { None },
                            v2_dynamic: None,
                            extra_dynamics: Vec::new(),
                            hairpin: None,
                            extra_hairpins: Vec::new(),
                            ottava: None,
                            barline_left: if is_first { carry_bleft.take() } else { None },
                            barline_right: if is_last { carry_bright.take() } else { None },
                            volta: if is_first { carry_volta.take() } else { None },
                            full: Some(Box::new(f_ext)),
                        });
                        last_plain = Some(out.len() - 1);
                    }
                }
            }
        }
        // Flush trailing measure-end marks of the part's last measure
        // (dynamics/hairpins/repeats after its final event ride it).
        if let Some(idx) = last_plain {
            if out.get(idx).map(|e| e.measure) == Some(last_ordinal) {
                if let Some(tok) = pend_dyn.take() {
                    out[idx].dynamic = Some(tok);
                }
                if let Some(tok) = pend_v2_dyn.take() {
                    out[idx].v2_dynamic = Some(tok);
                }
                if !pend_extra_dyns.is_empty() {
                    out[idx].extra_dynamics.append(&mut pend_extra_dyns);
                }
                if let Some(tok) = pend_hair.take() {
                    out[idx].hairpin = Some(tok);
                }
                if !pend_extra_hairpins.is_empty() {
                    out[idx].extra_hairpins.append(&mut pend_extra_hairpins);
                }
                if let Some(tok) = pend_ottava.take() {
                    out[idx].ottava = Some(tok);
                }
                if let Some(tok) = pend_bleft.take() {
                    out[idx].barline_left = Some(tok);
                }
                if let Some(tok) = pend_volta.take() {
                    out[idx].volta = Some(tok);
                }
                if pend_volta_stop.is_some()
                    || pend_beat_repeat.is_some()
                    || !pend_v4_dyns.is_empty()
                    || !pend_v4_dirs.is_empty()
                    || !pend_nav.is_empty()
                    || !pend_num_hairpins.is_empty()
                    || !pend_ottava_15.is_empty()
                    || !pend_pedals.is_empty()
                    || !pend_text_spans.is_empty()
                {
                    let f = out[idx]
                        .full
                        .get_or_insert_with(|| Box::new(FullBekernNoteExt::default()));
                    if let Some(vs) = pend_volta_stop.take() {
                        f.volta_stop = Some(vs);
                    }
                    if let Some(br) = pend_beat_repeat.take() {
                        f.beat_repeat = Some(br);
                    }
                    f.v4_dynamics.append(&mut pend_v4_dyns);
                    f.v4_directions.append(&mut pend_v4_dirs);
                    f.navigation.append(&mut pend_nav);
                    f.numbered_hairpins.append(&mut pend_num_hairpins);
                    f.ottava_15.append(&mut pend_ottava_15);
                    f.pedals.append(&mut pend_pedals);
                    f.text_spans.append(&mut pend_text_spans);
                }
            }
        }
        staff_base += part_staves;
    }
    Ok(out)
}

/// Split a Partwise score into consecutive measure-window chunks.
///
/// Returns `(first_measure_1based, chunk_xml)` per chunk; every chunk
/// re-emits the score's `<part-list>` and carries the running
/// clef/key/time/divisions headers so `bekern --page 1` reads it
/// standalone. Chunk `i` holds measures
/// `[i*size+1, min((i+1)*size, n)]`.
pub fn split_measures(xml: &str, size: u32) -> Result<Vec<(u32, String)>, String> {
    if size == 0 {
        return Err("split_measures: size must be >= 1".to_string());
    }
    let rs = xml
        .find("<score-partwise")
        .ok_or("split_measures: no score-partwise root")?;
    let root_open = {
        let q = xml[rs..]
            .find('>')
            .ok_or("split_measures: bad score-partwise tag")?;
        &xml[rs..rs + q + 1]
    };
    let part_list = block_inclusive(xml, "part-list").ok_or("split_measures: no part-list")?;
    let mut parts: Vec<(&str, Vec<&str>)> = Vec::new();
    for part_xml in elements(xml, "part") {
        let q = part_xml.find('>').ok_or("split_measures: bad part tag")?;
        let open = &part_xml[..q + 1];
        let meas = elements(part_xml, "measure");
        if meas.is_empty() {
            continue;
        }
        parts.push((open, meas));
    }
    if parts.is_empty() {
        return Err("split_measures: no measures found".to_string());
    }
    let n = parts.iter().map(|(_, m)| m.len()).max().unwrap_or(0);
    let mut carry: Vec<Option<&str>> = vec![None; parts.len()];
    let mut out = Vec::with_capacity(n.div_ceil(size as usize));
    let mut idx = 0usize;
    while idx < n {
        let mut chunk = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        chunk.push_str(root_open);
        chunk.push('\n');
        chunk.push_str(part_list);
        chunk.push('\n');
        for (pi, (open, meas)) in parts.iter().enumerate() {
            // Running header state: last <attributes> block strictly
            // before this chunk; prepended when a measure in the chunk
            // carries none of its own.
            let chunk_carry = carry[pi];
            chunk.push_str(open);
            for &m in meas.iter().skip(idx).take(size as usize) {
                chunk.push_str(&emit_measure(m, chunk_carry));
                if let Some(a) = attributes_block(m) {
                    carry[pi] = Some(a);
                }
            }
            chunk.push_str("</part>");
        }
        chunk.push_str("</score-partwise>");
        out.push((idx as u32 + 1, chunk));
        idx += size as usize;
    }
    Ok(out)
}

/// `<name ...>...</name>` (or self-closing `<name .../>`) slice, open tag through close tag inclusive.
fn block_inclusive<'a>(s: &'a str, name: &str) -> Option<&'a str> {
    let open = format!("<{name}");
    let close = format!("</{name}>");
    let mut pos = 0;
    while let Some(rel) = s[pos..].find(&open) {
        let start = pos + rel;
        let after_name = start + open.len();
        if !is_tag_boundary(s.as_bytes().get(after_name).copied()) {
            pos = after_name;
            continue;
        }
        let after_open = start + s[start..].find('>')? + 1;
        if s[start..after_open].ends_with("/>") {
            return Some(&s[start..after_open]);
        }
        let end = after_open + s[after_open..].find(&close)? + close.len();
        return Some(&s[start..end]);
    }
    None
}

/// All `<name ...>...</name>` (or self-closing `<name .../>`) slices in `s`
/// in document order, open tag through close tag inclusive.
fn blocks_inclusive<'a>(s: &'a str, name: &str) -> Vec<&'a str> {
    let mut out = Vec::new();
    let open = format!("<{name}");
    let close = format!("</{name}>");
    let mut pos = 0;
    while let Some(rel) = s[pos..].find(&open) {
        let start = pos + rel;
        let after_name = start + open.len();
        let next_ch = s.as_bytes().get(after_name).copied();
        if !matches!(next_ch, Some(b'>' | b' ' | b'\t' | b'\n' | b'\r' | b'/')) {
            pos = after_name;
            continue;
        }
        let Some(gt_rel) = s[start..].find('>') else {
            break;
        };
        let after_open = start + gt_rel + 1;
        if s[start..after_open].ends_with("/>") {
            out.push(&s[start..after_open]);
            pos = after_open;
            continue;
        }
        let Some(close_rel) = s[after_open..].find(&close) else {
            break;
        };
        let end = after_open + close_rel + close.len();
        out.push(&s[start..end]);
        pos = end;
    }
    out
}

/// True when the opening tag of `elem` carries `print-object="no"`.
pub(crate) fn is_hidden_element(elem: &str) -> bool {
    let open_end = elem.find('>').map(|q| q + 1).unwrap_or(elem.len());
    attr_value(&elem[..open_end], "print-object").as_deref() == Some("no")
}

/// Full `<attributes>...</attributes>` block of one measure body.
fn attributes_block(meas: &str) -> Option<&str> {
    let s = meas.find("<attributes")?;
    let e = meas[s..].find("</attributes>")? + "</attributes>".len();
    Some(&meas[s..s + e])
}

/// Measure body closed and de-paginated for standalone rendering:
/// `<print new-page>` becomes plain `<print>` so `page_breaks` sees a
/// single page, and the running header block is injected when the
/// measure carries no `<attributes>` of its own.
fn emit_measure(raw: &str, carry: Option<&str>) -> String {
    let mut m = raw.replace("new-page=\"yes\"", "new-page=\"no\"");
    if let Some(attrs) = carry {
        if !m.contains("<attributes") {
            if let Some(gt) = m.find('>') {
                m.insert_str(gt + 1, attrs);
            }
        }
    }
    m.push_str("</measure>");
    m
}

/// `(page number, first measure)` in page order, always starting with
/// `(1, 1)`. Sourced from `<print new-page="yes" page-number>` markers
/// (first occurrence per page across parts wins).
pub fn page_breaks(xml: &str) -> Vec<(u32, u32)> {
    let mut out = vec![(1u32, 1u32)];
    for part_xml in elements(xml, "part") {
        for (ordinal0, meas) in elements(part_xml, "measure").into_iter().enumerate() {
            let measure = ordinal0 as u32 + 1;
            for it in measure_items(meas) {
                if let Item::NewPage(n) = it {
                    if !out.iter().any(|(p, _)| *p == n) {
                        out.push((n, measure));
                    }
                }
            }
        }
    }
    out.sort();
    out
}

/// Round to 3 decimals with ties-to-even, matching the reference
/// scorer's Python `round` exactly.
pub(crate) fn round3(x: f64) -> f64 {
    (x * 1000.0).round_ties_even() / 1000.0
}

/// Flatten a Partwise 3.1 document to [`ScoreEvent`]s, mirroring the
/// reference strict-F1 scorer's event extraction (measure-relative
/// onsets, per-measure divisions, document-global staff index).
pub fn score_events(xml: &str) -> Result<Vec<ScoreEvent>, String> {
    let mut out: Vec<ScoreEvent> = Vec::new();
    let mut staff_base = 0u32;
    for part_xml in elements(xml, "part") {
        let mut divisions = 1u32;
        let mut part_staves = 1u32;
        for (ordinal0, meas) in elements(part_xml, "measure").into_iter().enumerate() {
            let measure = ordinal0 as u32 + 1;
            let items = measure_items(meas);
            for it in &items {
                if let Item::Attributes(a) = it {
                    if let Some(d) = a.divisions {
                        if d > 0 {
                            divisions = d;
                        }
                    }
                    if let Some(s) = a.staves {
                        part_staves = part_staves.max(s.max(1));
                    }
                }
            }
            let div = divisions as f64;
            let mut cursor = 0i64;
            let mut last_onset = 0i64;
            let mut last_staff = 1u32;
            for it in items {
                match it {
                    Item::Attributes(_)
                    | Item::NewPage(_)
                    | Item::NewSystem
                    | Item::Direction(_)
                    | Item::SoundTempo { .. }
                    | Item::Barline(_)
                    | Item::Harmony { .. }
                    | Item::FretGrid { .. }
                    | Item::FiguredBass { .. } => {}
                    // No lower clamp: the reference lets the cursor go
                    // negative on over-long backups.
                    Item::Backup(d) => {
                        cursor -= d;
                    }
                    Item::Forward(d) => {
                        cursor += d;
                    }
                    Item::Note(n) => {
                        // Grace notes keep flowing with duration zero, so
                        // they still emit pitched events and move last_onset.
                        let mut dur = n.duration.unwrap_or(0);
                        if n.grace {
                            dur = 0;
                        }
                        let onset = if n.chord { last_onset } else { cursor };
                        let local = n.staff.unwrap_or(last_staff).max(1);
                        last_staff = local;
                        part_staves = part_staves.max(local);
                        if let Some((step, alter, octave)) = n.pitch {
                            out.push(ScoreEvent {
                                measure,
                                onset: round3(onset as f64 / div),
                                midi: crate::pitch::pitch_to_midi(step, alter, octave),
                                dur: round3(dur as f64 / div),
                                staff: staff_base + local - 1,
                                step,
                                alter,
                            });
                        }
                        if !n.chord {
                            last_onset = cursor;
                            cursor += dur;
                        }
                    }
                }
            }
        }
        staff_base += part_staves;
    }
    out.sort_by(|a, b| {
        a.measure
            .cmp(&b.measure)
            .then(a.onset.total_cmp(&b.onset))
            .then(a.midi.cmp(&b.midi))
            .then(a.dur.total_cmp(&b.dur))
            .then(a.staff.cmp(&b.staff))
            .then(a.step.cmp(&b.step))
            .then(a.alter.cmp(&b.alter))
    });
    Ok(out)
}

/// One notation-as-written event: the full engraved identity of a note,
/// rest or grace note. Unlike [`ScoreEvent`] (the reference scorer's
/// pitch/onset/duration triple), this preserves spelling (`step` +
/// `alter` + `octave`: B# is NOT C), voice, staff, rests, tuplet
/// brackets, grace notes and attachment marks. The scored page must look
/// identical to what the model saw, so enharmonic equivalence is an
/// error and every visible mark counts.
#[derive(Debug, Clone, PartialEq)]
pub struct NotationEvent {
    pub measure: u32,
    pub onset: f64,
    pub midi: i32,
    pub dur: f64,
    pub staff: u32,
    pub step: char,
    pub alter: i32,
    pub octave: i32,
    pub voice: u32,
    pub rest: bool,
    pub tuplet: bool,
    pub grace: bool,
    pub articulations: Vec<String>,
    pub slur_start: bool,
    pub slur_stop: bool,
    pub dynamics: Vec<String>,
    pub hairpins: Vec<String>,
}

/// [`score_events`] with nothing dropped: rests are emitted, voice is
/// kept, spelling is verbatim, tuplet brackets are flagged, grace notes
/// are flagged, attachment marks (articulations, slurs, dynamics,
/// hairpins) ride along. Same cursors, same staff indexing, same sort
/// family — only the event record is complete.
pub fn notation_events(xml: &str) -> Result<Vec<NotationEvent>, String> {
    let mut out: Vec<NotationEvent> = Vec::new();
    let mut staff_base = 0u32;
    for part_xml in elements(xml, "part") {
        let mut divisions = 1u32;
        let mut part_staves = 1u32;
        for (ordinal0, meas) in elements(part_xml, "measure").into_iter().enumerate() {
            let measure = ordinal0 as u32 + 1;
            let items = measure_items(meas);
            for it in &items {
                if let Item::Attributes(a) = it {
                    if let Some(d) = a.divisions {
                        if d > 0 {
                            divisions = d;
                        }
                    }
                    if let Some(s) = a.staves {
                        part_staves = part_staves.max(s.max(1));
                    }
                }
            }
            let div = divisions as f64;
            let mut cursor = 0i64;
            let mut last_onset = 0i64;
            let mut last_staff = 1u32;
            let mut pend_dyns: Vec<String> = Vec::new();
            let mut pend_hairpins: Vec<String> = Vec::new();
            let mut last_plain: Option<usize> = None;
            for it in items {
                match it {
                    Item::Attributes(_)
                    | Item::NewPage(_)
                    | Item::NewSystem
                    | Item::SoundTempo { .. }
                    | Item::Barline(_)
                    | Item::Harmony { .. }
                    | Item::FretGrid { .. }
                    | Item::FiguredBass { .. } => {}
                    Item::Direction(d) => {
                        if let Some(tok) = d.notation_dynamic {
                            pend_dyns.push(tok);
                        }
                        if let Some(tok) = d.wedge {
                            pend_hairpins.push(tok);
                        }
                    }
                    Item::Backup(d) => {
                        cursor -= d;
                    }
                    Item::Forward(d) => {
                        cursor += d;
                    }
                    Item::Note(n) => {
                        let mut dur = n.duration.unwrap_or(0);
                        if n.grace {
                            dur = 0;
                        }
                        let onset = if n.chord { last_onset } else { cursor };
                        let local = n.staff.unwrap_or(last_staff).max(1);
                        last_staff = local;
                        part_staves = part_staves.max(local);
                        let (step, alter, octave, midi, rest) = match n.pitch {
                            Some((st, al, oc)) => {
                                (st, al, oc, crate::pitch::pitch_to_midi(st, al, oc), false)
                            }
                            None => ('R', 0, -1, -1, true),
                        };
                        let (mut dynamics, mut hairpins) = if !n.chord {
                            (
                                std::mem::take(&mut pend_dyns),
                                std::mem::take(&mut pend_hairpins),
                            )
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        dynamics.sort();
                        hairpins.sort();
                        out.push(NotationEvent {
                            measure,
                            onset: round3(onset as f64 / div),
                            midi,
                            dur: round3(dur as f64 / div),
                            staff: staff_base + local - 1,
                            step,
                            alter,
                            octave,
                            voice: n.voice,
                            rest,
                            tuplet: n.tuplet_ratio.is_some(),
                            grace: n.grace,
                            articulations: n.articulations,
                            slur_start: n.slur_start,
                            slur_stop: n.slur_stop,
                            dynamics,
                            hairpins,
                        });
                        if !n.chord {
                            last_plain = Some(out.len() - 1);
                            last_onset = cursor;
                            cursor += dur;
                        }
                    }
                }
            }
            // Trailing directions after the measure's last event (e.g.
            // `<wedge type="stop"/>` at bar end) retro-stamp onto the
            // measure's final non-chord event.
            if !pend_dyns.is_empty() || !pend_hairpins.is_empty() {
                if let Some(idx) = last_plain {
                    out[idx].dynamics.append(&mut pend_dyns);
                    out[idx].dynamics.sort();
                    out[idx].hairpins.append(&mut pend_hairpins);
                    out[idx].hairpins.sort();
                }
            }
        }
        staff_base += part_staves;
    }
    out.sort_by(|a, b| {
        a.measure
            .cmp(&b.measure)
            .then(a.onset.total_cmp(&b.onset))
            .then(a.midi.cmp(&b.midi))
            .then(a.dur.total_cmp(&b.dur))
            .then(a.staff.cmp(&b.staff))
            .then(a.step.cmp(&b.step))
            .then(a.alter.cmp(&b.alter))
            .then(a.voice.cmp(&b.voice))
            .then(a.rest.cmp(&b.rest))
            .then(a.tuplet.cmp(&b.tuplet))
            .then(a.grace.cmp(&b.grace))
    });
    Ok(out)
}

enum Item {
    Attributes(AttrEv),
    NewPage(u32),
    NewSystem,
    Backup(i64),
    Forward(i64),
    Note(NoteEv),
    Direction(DirEv),
    SoundTempo {
        offset: i64,
    },
    Barline(BarEv),
    Harmony {
        text: String,
        offset: i64,
        staff: Option<u32>,
    },
    FretGrid {
        text: String,
        offset: i64,
        staff: Option<u32>,
    },
    FiguredBass {
        text: String,
        offset: i64,
        staff: Option<u32>,
    },
}

fn measure_items(meas: &str) -> Vec<Item> {
    // Walk the measure body in document order, dispatching on each
    // top-level element.
    let mut out = Vec::new();
    let mut rest = meas;
    // Skip the opening <measure ...> tag itself.
    if let Some(q) = rest.find('>') {
        rest = &rest[q + 1..];
    }
    while let Some(p) = rest.find('<') {
        rest = &rest[p..];
        // Exact `</measure>` only: layout tags like `</measure-layout>`
        // and `</measure-distance>` share the prefix and must not end the
        // measure (they swallowed whole MuseScore measures, hiding all
        // notes and the divisions that followed).
        if rest.starts_with("</measure>") {
            break;
        } else if rest.starts_with("<attributes")
            && is_tag_boundary(rest.as_bytes().get("<attributes".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            let end = rest
                .find("</attributes>")
                .map(|q| q + "</attributes>".len());
            if let Some(e) = end {
                out.push(Item::Attributes(parse_attributes(&rest[..e])));
                rest = &rest[e..];
            } else {
                break;
            }
        } else if rest.starts_with("<print") {
            let e = rest.find('>').map(|q| q + 1).unwrap_or(rest.len());
            let tag = &rest[..e];
            if tag.contains("new-page=\"yes\"") {
                let n = tag
                    .split("page-number=\"")
                    .nth(1)
                    .and_then(|s| s.split('"').next())
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(1);
                out.push(Item::NewPage(n.max(1)));
                // A print tag never carries notes; continue after it.
            } else if tag.contains("new-system=\"yes\"") {
                out.push(Item::NewSystem);
            }
            rest = &rest[e..];
        } else if rest.starts_with("<note")
            && is_tag_boundary(rest.as_bytes().get("<note".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            let e = rest.find("</note>").map(|q| q + "</note>".len());
            if let Some(e) = end_some(e) {
                out.push(Item::Note(parse_note(&rest[..e])));
                rest = &rest[e..];
            } else {
                break;
            }
        } else if rest.starts_with("<backup")
            && is_tag_boundary(rest.as_bytes().get("<backup".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            let e = rest.find("</backup>").map(|q| q + "</backup>".len());
            if let Some(e) = end_some(e) {
                let d = tag_text(&rest[..e], "duration")
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                out.push(Item::Backup(d));
                rest = &rest[e..];
            } else {
                break;
            }
        } else if rest.starts_with("<forward")
            && is_tag_boundary(rest.as_bytes().get("<forward".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            let e = rest.find("</forward>").map(|q| q + "</forward>".len());
            if let Some(e) = end_some(e) {
                let d = tag_text(&rest[..e], "duration")
                    .and_then(|s| s.parse::<i64>().ok())
                    .unwrap_or(0);
                out.push(Item::Forward(d));
                rest = &rest[e..];
            } else {
                break;
            }
        } else if rest.starts_with("<direction")
            && is_tag_boundary(rest.as_bytes().get("<direction".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            match rest.find("</direction>") {
                Some(q) => {
                    let e = q + "</direction>".len();
                    out.push(Item::Direction(parse_direction(&rest[..e])));
                    rest = &rest[e..];
                }
                // Malformed direction block: skip the open tag rather
                // than truncating the measure's notes.
                None => match rest.find('>') {
                    Some(q) => rest = &rest[q + 1..],
                    None => break,
                },
            }
        } else if rest.starts_with("<barline")
            && is_tag_boundary(rest.as_bytes().get("<barline".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            match rest.find("</barline>") {
                Some(q) => {
                    let e = q + "</barline>".len();
                    let open = rest.find('>').map(|qq| qq + 1).unwrap_or(e);
                    out.push(Item::Barline(parse_barline(
                        &rest[..open.min(e)],
                        &rest[..e],
                    )));
                    rest = &rest[e..];
                }
                None => match rest.find('>') {
                    Some(q) => rest = &rest[q + 1..],
                    None => break,
                },
            }
        } else if rest.starts_with("<harmony")
            && is_tag_boundary(rest.as_bytes().get("<harmony".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            match rest.find("</harmony>") {
                Some(q) => {
                    let e = q + "</harmony>".len();
                    let blk = &rest[..e];
                    let offset = tag_text(blk, "offset")
                        .and_then(|v| v.trim().parse::<i64>().ok())
                        .unwrap_or(0);
                    let staff = tag_text(blk, "staff")
                        .and_then(|v| v.trim().parse::<u32>().ok())
                        .filter(|&st| st >= 1);
                    if let Some(h) = parse_harmony(blk) {
                        out.push(Item::Harmony {
                            text: h,
                            offset,
                            staff,
                        });
                    }
                    if let Some(fg) = parse_harmony_frame(blk) {
                        out.push(Item::FretGrid {
                            text: fg,
                            offset,
                            staff,
                        });
                    }
                    rest = &rest[e..];
                }
                None => match rest.find('>') {
                    Some(q) => rest = &rest[q + 1..],
                    None => break,
                },
            }
        } else if rest.starts_with("<figured-bass")
            && is_tag_boundary(rest.as_bytes().get("<figured-bass".len()).copied())
        {
            if let Some(gt) = rest.find('>') {
                if rest[..=gt].ends_with("/>") {
                    rest = &rest[gt + 1..];
                    continue;
                }
            }
            match rest.find("</figured-bass>") {
                Some(q) => {
                    let e = q + "</figured-bass>".len();
                    let blk = &rest[..e];
                    if let Some(fb) = parse_figured_bass(blk) {
                        let offset = tag_text(blk, "offset")
                            .and_then(|v| v.trim().parse::<i64>().ok())
                            .unwrap_or(0);
                        let staff = tag_text(blk, "staff")
                            .and_then(|v| v.trim().parse::<u32>().ok())
                            .filter(|&st| st >= 1);
                        out.push(Item::FiguredBass {
                            text: fb,
                            offset,
                            staff,
                        });
                    }
                    rest = &rest[e..];
                }
                None => match rest.find('>') {
                    Some(q) => rest = &rest[q + 1..],
                    None => break,
                },
            }
        } else if rest.starts_with("<sound")
            && is_tag_boundary(rest.as_bytes().get("<sound".len()).copied())
        {
            let Some(gt) = rest.find('>') else {
                break;
            };
            let end = if rest[..=gt].ends_with("/>") {
                gt + 1
            } else if let Some(cend) = rest[gt + 1..].find("</sound>") {
                gt + 1 + cend + "</sound>".len()
            } else {
                gt + 1
            };
            let blk = &rest[..end];
            if attr_value(&rest[..=gt], "tempo").is_some() {
                let offset = tag_text(blk, "offset")
                    .and_then(|v| v.trim().parse::<i64>().ok())
                    .unwrap_or(0);
                out.push(Item::SoundTempo { offset });
            }
            rest = &rest[end..];
        } else {
            // Unknown element: skip one tag.
            match rest.find('>') {
                Some(q) => rest = &rest[q + 1..],
                None => break,
            }
        }
    }
    return out;

    fn end_some(e: Option<usize>) -> Option<usize> {
        e
    }
}

fn strip_xml_block(s: &str, tag: &str) -> String {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find(&open) {
        let after_name = pos + open.len();
        if !is_tag_boundary(rest.as_bytes().get(after_name).copied()) {
            out.push_str(&rest[..after_name]);
            rest = &rest[after_name..];
            continue;
        }
        out.push_str(&rest[..pos]);
        let tail = &rest[pos..];
        let Some(gt) = tail.find('>') else {
            return out;
        };
        if tail[..=gt].ends_with("/>") {
            rest = &tail[gt + 1..];
        } else if let Some(cend) = tail[gt + 1..].find(&close) {
            rest = &tail[gt + 1 + cend + close.len()..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn parse_attributes(s: &str) -> AttrEv {
    let divisions = tag_text(s, "divisions").and_then(|v| v.parse::<u32>().ok());
    let mut time_symbol: Option<String> = None;
    let mut time_beats_expr: Option<String> = None;
    let mut v4_directions: Vec<String> = Vec::new();
    let time = if let Some(tb) = block_inclusive(s, "time") {
        let open_end = tb.find('>').unwrap_or(tb.len());
        let open_tag = &tb[..open_end];
        let sym = attr_value(open_tag, "symbol");
        if is_hidden_element(open_tag) {
            v4_directions.push("time-hidden".to_string());
        }
        if let Some(tr) = tag_text(tb, "time-relation") {
            match tr.trim() {
                "parentheses" | "paren" => v4_directions.push("time-rel-paren".to_string()),
                "bracket" => v4_directions.push("time-rel-bracket".to_string()),
                "equals" => v4_directions.push("time-rel-equals".to_string()),
                "slash" => v4_directions.push("time-rel-slash".to_string()),
                _ => {}
            }
        }
        if has_open(tb, "senza-misura") {
            time_symbol = Some("senza-misura".to_string());
            Some(TimeSig {
                beats: 4,
                beat_type: 4,
            })
        } else {
            if let Some(ref sym_val) = sym {
                if matches!(
                    sym_val.as_str(),
                    "common" | "cut" | "single-number" | "note" | "dotted-note"
                ) {
                    time_symbol = Some(sym_val.clone());
                }
            }
            let tb_clean = strip_xml_block(tb, "interchangeable");
            let beats_elems: Vec<String> = blocks_inclusive(&tb_clean, "beats")
                .into_iter()
                .filter_map(|b| tag_text(b, "beats"))
                .collect();
            let types_elems: Vec<String> = blocks_inclusive(&tb_clean, "beat-type")
                .into_iter()
                .filter_map(|b| tag_text(b, "beat-type"))
                .collect();
            if beats_elems.len() >= 2 && beats_elems.len() == types_elems.len() {
                let mut pairs: Vec<(u64, u64, String)> = Vec::new();
                let mut ok = true;
                for (b_raw, t_raw) in beats_elems.iter().zip(types_elems.iter()) {
                    let b_trim = b_raw.trim();
                    let t_trim = t_raw.trim();
                    let Ok(den) = t_trim.parse::<u64>() else {
                        ok = false;
                        break;
                    };
                    if den == 0 {
                        ok = false;
                        break;
                    }
                    let num_sum: u64 = if let Ok(v) = b_trim.parse::<u64>() {
                        v
                    } else if b_trim.contains('+') {
                        b_trim
                            .split('+')
                            .filter_map(|p| p.trim().parse::<u64>().ok())
                            .sum()
                    } else {
                        0
                    };
                    if num_sum == 0 {
                        ok = false;
                        break;
                    }
                    let b_canon = if b_trim.contains('+') {
                        b_trim
                            .split('+')
                            .map(str::trim)
                            .filter(|p| !p.is_empty())
                            .collect::<Vec<_>>()
                            .join("+")
                    } else {
                        b_trim.to_string()
                    };
                    pairs.push((num_sum, den, format!("{b_canon}/{t_trim}")));
                }
                if ok && !pairs.is_empty() {
                    let lcm_den = pairs.iter().fold(1u64, |acc, &(_, d, _)| {
                        (acc / gcd_u64(acc, d)).saturating_mul(d)
                    });
                    let total_num: u64 = pairs
                        .iter()
                        .map(|&(n, d, _)| n.saturating_mul(lcm_den / d))
                        .sum();
                    if total_num > 0 && lcm_den > 0 {
                        let expr_terms: Vec<String> =
                            pairs.into_iter().map(|(_, _, s)| s).collect();
                        time_beats_expr = Some(expr_terms.join("+"));
                        Some(TimeSig {
                            beats: total_num.min(u32::MAX as u64) as u32,
                            beat_type: lcm_den.min(u32::MAX as u64) as u32,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                match (beats_elems.first(), types_elems.first()) {
                    (Some(b), Some(t)) => {
                        let b_trim = b.trim();
                        if let (Ok(beats), Ok(beat_type)) =
                            (b_trim.parse::<u32>(), t.trim().parse::<u32>())
                        {
                            if beats > 0 && beat_type > 0 {
                                Some(TimeSig { beats, beat_type })
                            } else {
                                None
                            }
                        } else if b_trim.contains('+') {
                            let terms: Vec<&str> = b_trim
                                .split('+')
                                .map(|p| p.trim())
                                .filter(|p| !p.is_empty())
                                .collect();
                            let sum: u32 = terms.iter().filter_map(|p| p.parse::<u32>().ok()).sum();
                            if let Ok(beat_type) = t.trim().parse::<u32>() {
                                if sum > 0 && beat_type > 0 {
                                    time_beats_expr = Some(terms.join("+"));
                                    Some(TimeSig {
                                        beats: sum,
                                        beat_type,
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ if time_symbol.as_deref() == Some("common") => Some(TimeSig {
                        beats: 4,
                        beat_type: 4,
                    }),
                    _ if time_symbol.as_deref() == Some("cut") => Some(TimeSig {
                        beats: 2,
                        beat_type: 2,
                    }),
                    _ => None,
                }
            }
        }
    } else {
        None
    };
    let mut key_fifths = None;
    if let Some(kb) = block_inclusive(s, "key") {
        if is_hidden_element(kb) {
            v4_directions.push("key-hidden".to_string());
        }
        if kb.contains("<cancel") {
            v4_directions.push("key-cancel".to_string());
        }
        let kf = tag_text(kb, "fifths").and_then(|v| v.parse::<i32>().ok());
        key_fifths = kf;
        if kb.contains("<key-step") {
            let steps: Vec<String> = blocks_inclusive(kb, "key-step")
                .into_iter()
                .filter_map(|b| tag_text(b, "key-step"))
                .collect();
            let alters: Vec<String> = blocks_inclusive(kb, "key-alter")
                .into_iter()
                .filter_map(|b| tag_text(b, "key-alter"))
                .collect();
            if !steps.is_empty() {
                let mut pairs = Vec::new();
                for (idx, st) in steps.iter().enumerate() {
                    let alt = alters.get(idx).map(|s| s.trim()).unwrap_or("0");
                    pairs.push(format!("{}:{alt}", st.trim()));
                }
                v4_directions.push(format!("key-custom:{}", pairs.join(",")));
            }
        } else if kf.is_none() && tag_text(kb, "mode").as_deref() == Some("none") {
            v4_directions.push("key-atonal".to_string());
        }
    }
    let staves = tag_text(s, "staves").and_then(|v| v.parse::<u32>().ok());
    // `elements` drops opening tags, so scan clefs with attributes intact.
    let mut clefs = Vec::new();
    let mut rest = s;
    while let Some(p) = rest.find("<clef") {
        let body = &rest[p..];
        let open_end = body.find('>').unwrap_or(body.len());
        let open_tag = &body[..open_end];
        if attr_value(open_tag, "size").as_deref() == Some("cue") {
            v4_directions.push("clef-cue".to_string());
        }
        if attr_value(open_tag, "after-barline").as_deref() == Some("yes") {
            v4_directions.push("clef-after-barline".to_string());
        }
        if attr_value(open_tag, "print-object").as_deref() == Some("no") {
            v4_directions.push("clef-hidden".to_string());
        }
        let num = open_tag
            .split("number=\"")
            .nth(1)
            .and_then(|t| t.split('"').next())
            .and_then(|t| t.parse::<u32>().ok())
            .unwrap_or(1)
            .max(1);
        let end = body.find("</clef>").map(|q| q + "</clef>".len());
        if let Some(e) = end {
            let inner = &body[..e];
            let sign_raw = tag_text(inner, "sign");
            let sign = if sign_raw
                .as_deref()
                .is_some_and(|s| s.eq_ignore_ascii_case("none"))
            {
                'N'
            } else {
                sign_raw.and_then(|t| t.chars().next()).unwrap_or('G')
            };
            let default_line = match sign {
                'F' => 4,
                'T' => 5,
                'N' => 0,
                _ => 2,
            };
            let line = tag_text(inner, "line")
                .and_then(|t| t.parse::<u32>().ok())
                .unwrap_or(default_line);
            let octave_change = tag_text(inner, "clef-octave-change")
                .and_then(|t| t.parse::<i32>().ok())
                .filter(|&v| v != 0);
            clefs.push((num, sign, line, octave_change));
            rest = &body[e..];
        } else {
            break;
        }
    }
    let staff_lines = tag_text(s, "staff-lines").and_then(|v| v.parse::<u32>().ok());
    let mut staff_hidden: Vec<u32> = Vec::new();
    let mut staff_tuning: Option<String> = None;
    {
        let mut sd_rest = s;
        while let Some(pos) = sd_rest.find("<staff-details") {
            let tail = &sd_rest[pos..];
            let Some(gt) = tail.find('>') else {
                break;
            };
            let open_tag = &tail[..=gt];
            let is_self_closing = open_tag.ends_with("/>");
            let snum = attr_value(open_tag, "number")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1)
                .max(1);
            if attr_value(open_tag, "print-object").as_deref() == Some("no")
                && !staff_hidden.contains(&snum)
            {
                staff_hidden.push(snum);
            }
            let next_rest = if is_self_closing {
                &tail[gt + 1..]
            } else if let Some(close_pos) = tail.find("</staff-details>") {
                let sd_blk = &tail[..close_pos];
                if staff_tuning.is_none() && sd_blk.contains("<staff-tuning") {
                    let mut tunings: Vec<(u32, char, i32, i32)> = Vec::new();
                    let mut tr = sd_blk;
                    while let Some(tp) = tr.find("<staff-tuning") {
                        let tt = &tr[tp..];
                        let Some(tc) = tt.find("</staff-tuning>") else {
                            break;
                        };
                        let blk = &tt[..tc];
                        let line_num = blk
                            .find('>')
                            .and_then(|g| attr_value(&blk[..=g], "line"))
                            .and_then(|v| v.parse::<u32>().ok())
                            .unwrap_or((tunings.len() + 1) as u32);
                        let step = tag_text(blk, "tuning-step")
                            .and_then(|v| v.chars().next())
                            .map(|c| c.to_ascii_uppercase());
                        let alter = tag_text(blk, "tuning-alter")
                            .and_then(|v| v.parse::<i32>().ok())
                            .unwrap_or(0);
                        let oct =
                            tag_text(blk, "tuning-octave").and_then(|v| v.parse::<i32>().ok());
                        if let (Some(st), Some(oc)) = (step, oct) {
                            tunings.push((line_num, st, alter, oc));
                        }
                        tr = &tt[tc + "</staff-tuning>".len()..];
                    }
                    if !tunings.is_empty() {
                        tunings.sort_by_key(|t| t.0);
                        let seq: Vec<(char, i32, i32)> = tunings
                            .iter()
                            .map(|&(_, st, al, oc)| (st, al, oc))
                            .collect();
                        let guitar_std = [
                            ('E', 0, 2),
                            ('A', 0, 2),
                            ('D', 0, 3),
                            ('G', 0, 3),
                            ('B', 0, 3),
                            ('E', 0, 4),
                        ];
                        let lute_ren = [
                            ('G', 0, 2),
                            ('C', 0, 3),
                            ('F', 0, 3),
                            ('A', 0, 3),
                            ('D', 0, 4),
                            ('G', 0, 4),
                        ];
                        let dropd = [
                            ('D', 0, 2),
                            ('A', 0, 2),
                            ('D', 0, 3),
                            ('G', 0, 3),
                            ('B', 0, 3),
                            ('E', 0, 4),
                        ];
                        let bass_5 = [
                            ('B', 0, 0),
                            ('E', 0, 1),
                            ('A', 0, 1),
                            ('D', 0, 2),
                            ('G', 0, 2),
                        ];
                        let bass_4 = [('E', 0, 1), ('A', 0, 1), ('D', 0, 2), ('G', 0, 2)];
                        let ukulele = [('G', 0, 4), ('C', 0, 4), ('E', 0, 4), ('A', 0, 4)];
                        let banjo_5 = [
                            ('G', 0, 4),
                            ('D', 0, 3),
                            ('G', 0, 3),
                            ('B', 0, 3),
                            ('D', 0, 4),
                        ];
                        if seq.as_slice() == guitar_std {
                            staff_tuning = Some("tuning-guitar-std".to_string());
                        } else if seq.as_slice() == lute_ren {
                            staff_tuning = Some("tuning-lute-ren".to_string());
                        } else if seq.as_slice() == dropd {
                            staff_tuning = Some("tuning-dropd".to_string());
                        } else if seq.as_slice() == bass_5 {
                            staff_tuning = Some("tuning-bass-5".to_string());
                        } else if seq.as_slice() == bass_4 {
                            staff_tuning = Some("tuning-bass-4".to_string());
                        } else if seq.as_slice() == ukulele {
                            staff_tuning = Some("tuning-ukulele".to_string());
                        } else if seq.as_slice() == banjo_5 {
                            staff_tuning = Some("tuning-banjo-5".to_string());
                        }
                    }
                }
                &tail[close_pos + "</staff-details>".len()..]
            } else {
                &tail[gt + 1..]
            };
            sd_rest = next_rest;
        }
    }
    let transpose_raw = block_inclusive(s, "transpose").and_then(|tb| {
        let dia = tag_text(tb, "diatonic").and_then(|v| v.parse::<i32>().ok());
        let chr = tag_text(tb, "chromatic").and_then(|v| v.parse::<i32>().ok());
        let oct = tag_text(tb, "octave-change").and_then(|v| v.parse::<i32>().ok());
        match (dia, chr, oct) {
            (Some(d), Some(c), o) => Some((d, c, o)),
            (None, Some(c), o) => Some((0, c, o)),
            (None, None, Some(o)) if o != 0 => Some((0, 0, Some(o))),
            _ => None,
        }
    });
    let transpose = transpose_raw.map(|(d, c, o)| {
        let oct = o.unwrap_or(0);
        (d + 7 * oct, c + 12 * oct)
    });
    let multirest = tag_text(s, "multiple-rest")
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&n| n > 0);
    let measure_repeat = block_inclusive(s, "measure-repeat").and_then(|mr| {
        if mr.contains("type=\"start\"") {
            Some(
                tag_text(mr, "measure-repeat")
                    .and_then(|v| v.parse::<u32>().ok())
                    .or(Some(1)),
            )
        } else if mr.contains("type=\"stop\"") {
            Some(None)
        } else {
            None
        }
    });
    let mut slash_use_stems = false;
    let slash_style = block_inclusive(s, "measure-style").and_then(|ms| {
        block_inclusive(ms, "slash").and_then(|sl| {
            if sl.contains("type=\"start\"") {
                if sl.contains("use-stems=\"yes\"") {
                    slash_use_stems = true;
                }
                Some(true)
            } else if sl.contains("type=\"stop\"") {
                Some(false)
            } else {
                None
            }
        })
    });
    let beat_repeat = block_inclusive(s, "measure-style").and_then(|ms| {
        block_inclusive(ms, "beat-repeat").and_then(|br| {
            let open_end = br.find('>').unwrap_or(br.len());
            let open_tag = &br[..open_end];
            match attr_value(open_tag, "type").as_deref() {
                Some("start") => {
                    let slashes = attr_value(open_tag, "slashes")
                        .and_then(|v| v.parse::<u8>().ok())
                        .unwrap_or(1);
                    Some(if slashes == 2 { 2 } else { 1 })
                }
                Some("stop") => Some(0),
                _ => None,
            }
        })
    });
    for sd in blocks_inclusive(s, "staff-divide") {
        let open_end = sd.find('>').unwrap_or(sd.len());
        match attr_value(&sd[..open_end], "type").as_deref() {
            Some("up") => v4_directions.push("staff-div-up".to_string()),
            Some("down") => v4_directions.push("staff-div-down".to_string()),
            Some("up-down") => v4_directions.push("staff-div-updown".to_string()),
            _ => {}
        }
    }
    AttrEv {
        divisions,
        time,
        time_symbol,
        time_beats_expr,
        key_fifths,
        staves,
        clefs,
        staff_lines,
        staff_tuning,
        staff_hidden,
        transpose,
        transpose_raw,
        multirest,
        measure_repeat,
        slash_style,
        slash_use_stems,
        beat_repeat,
        v4_directions,
    }
}

fn harmony_alter_str(alter: Option<i32>) -> &'static str {
    match alter {
        Some(1) => "#",
        Some(-1) => "b",
        Some(2) => "##",
        Some(-2) => "bb",
        _ => "",
    }
}

fn parse_harmony_alter(v: Option<String>) -> Option<i32> {
    v.and_then(|s| s.trim().parse::<f64>().ok().map(|x| x.round() as i32))
}

fn normalize_harmony_accidentals(s: &str) -> String {
    s.replace('𝄫', "bb")
        .replace('𝄪', "##")
        .replace('♭', "b")
        .replace('♯', "#")
        .replace('♮', "n")
        .replace(['Δ', '∆', '△', '▵', '▲'], "maj")
        .replace("ø7", "m7b5")
        .replace("Ø7", "m7b5")
        .replace("⌀7", "m7b5")
        .replace("∅7", "m7b5")
        .replace(['ø', 'Ø', '⌀', '∅'], "m7b5")
        .replace(['°', 'º', '˚'], "dim")
        .replace(['−', '–', '—'], "-")
}

fn strip_harmony_alter<'a>(s: &'a str, root_alter: &str) -> Option<&'a str> {
    match root_alter {
        "" => Some(s),
        "b" => s.strip_prefix('b').or_else(|| s.strip_prefix('♭')),
        "#" => s.strip_prefix('#').or_else(|| s.strip_prefix('♯')),
        "bb" => s
            .strip_prefix("bb")
            .or_else(|| s.strip_prefix("♭♭"))
            .or_else(|| s.strip_prefix('𝄫')),
        "##" => s
            .strip_prefix("##")
            .or_else(|| s.strip_prefix("♯♯"))
            .or_else(|| s.strip_prefix('𝄪')),
        _ => None,
    }
}

fn is_minor_kind(kind_val: Option<&str>) -> bool {
    matches!(
        kind_val,
        Some(
            "minor"
                | "minor-seventh"
                | "minor-sixth"
                | "minor-ninth"
                | "minor-11th"
                | "minor-13th"
                | "half-diminished"
                | "major-minor"
        )
    )
}

fn strip_prefix_ci<'a>(s: &'a str, pfx: &str) -> Option<&'a str> {
    if pfx == "Ré" {
        return s
            .strip_prefix("Ré")
            .or_else(|| s.strip_prefix("RÉ"))
            .or_else(|| s.strip_prefix("ré"));
    }
    let head = s.get(..pfx.len())?;
    head.eq_ignore_ascii_case(pfx).then(|| &s[pfx.len()..])
}

fn strip_german_or_solfege_root<'a>(
    txt: &'a str,
    root_step: &str,
    root_alter: &str,
    kind_val: Option<&str>,
) -> Option<&'a str> {
    // 1. German note names matching `(root_step, root_alter)`.
    let german_prefixes: &[&str] = match (root_step, root_alter) {
        ("C", "##") => &["Cisis"],
        ("D", "##") => &["Disis"],
        ("E", "##") => &["Eisis"],
        ("F", "##") => &["Fisis"],
        ("G", "##") => &["Gisis"],
        ("A", "##") => &["Aisis"],
        ("B", "##") => &["Hisis"],
        ("C", "bb") => &["Ceses"],
        ("D", "bb") => &["Deses"],
        ("E", "bb") => &["Eses"],
        ("F", "bb") => &["Feses"],
        ("G", "bb") => &["Geses"],
        ("A", "bb") => &["Asas", "Ases"],
        ("B", "bb") => &["Heses", "Beses", "BB"],
        ("C", "#") => &["Cis"],
        ("D", "#") => &["Dis"],
        ("E", "#") => &["Eis"],
        ("F", "#") => &["Fis"],
        ("G", "#") => &["Gis"],
        ("A", "#") => &["Ais"],
        ("B", "#") => &["His"],
        ("C", "b") => &["Ces"],
        ("D", "b") => &["Des"],
        ("E", "b") => &["Es"],
        ("F", "b") => &["Fes"],
        ("G", "b") => &["Ges"],
        ("A", "b") => &["As"],
        ("B", "b") => &["Hes", "Bes"],
        _ => &[],
    };
    for &gp in german_prefixes {
        if let Some(rem) = strip_prefix_ci(txt, gp) {
            if matches!(gp, "Es" | "As")
                && rem.get(..2).is_some_and(|u| u.eq_ignore_ascii_case("us"))
            {
                continue;
            }
            return Some(rem.trim_start());
        }
    }
    if root_step == "B" && root_alter.is_empty() {
        if let Some(after_h) = txt.strip_prefix(['H', 'h']) {
            let is_half = txt.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("half"));
            let lower_ok = !txt.starts_with('h')
                || after_h.chars().next().is_none_or(|c| {
                    c.is_ascii_digit()
                        || matches!(
                            c,
                            'm' | 'M'
                                | '+'
                                | '-'
                                | '−'
                                | '–'
                                | '—'
                                | '°'
                                | 'º'
                                | 'ø'
                                | 'Ø'
                                | '⌀'
                                | '∅'
                                | '˚'
                                | 'Δ'
                                | '∆'
                                | '△'
                                | '▵'
                                | '▲'
                                | '('
                                | '/'
                                | ' '
                        )
                });
            if !is_half && lower_ok {
                return Some(after_h.trim_start());
            }
        }
    }
    if root_step == "B" && root_alter == "b" {
        // German `B` = Bb (must be uppercase `B`, not lowercase `b` like `b5`,
        // and not followed by `b`/`♭`/`𝄫` which is English `Bb` handled below).
        if let Some(after_b) = txt.strip_prefix('B') {
            if !after_b.starts_with(['b', '♭', '𝄫']) {
                return Some(after_b.trim_start());
            }
        }
    }

    // 2. Solfège note names (`Do`/`Ut`/`Ré`/`Re`/`Mi`/`Fa`/`Sol`/`La`/`Si`).
    let solfege_prefixes: &[&str] = match root_step {
        "C" => &["Do", "Ut"],
        "D" => &["Ré", "Re"],
        "E" => &["Mi"],
        "F" => &["Fa"],
        "G" => &["Sol"],
        "A" => &["La"],
        "B" => &["Si"],
        _ => &[],
    };
    for &sp in solfege_prefixes {
        if let Some(rem) = strip_prefix_ci(txt, sp) {
            if sp == "Do"
                && txt.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("dom"))
                && !is_minor_kind(kind_val)
            {
                continue;
            }
            if sp == "Mi" {
                if txt.starts_with("mi")
                    || txt.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("min"))
                {
                    continue;
                }
                if is_minor_kind(kind_val)
                    && (rem.is_empty()
                        || rem.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
                        || rem.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("(maj")))
                {
                    continue;
                }
            }
            if sp == "Fa"
                && txt.get(..4).is_some_and(|p| {
                    p.eq_ignore_ascii_case("fadd")
                        || p.eq_ignore_ascii_case("faug")
                        || p.eq_ignore_ascii_case("falt")
                })
            {
                continue;
            }
            if sp == "Sol" && txt.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("solo")) {
                continue;
            }
            if let Some(after_alt) = strip_harmony_alter(rem, root_alter) {
                return Some(after_alt.trim_start());
            }
        }
    }
    None
}

fn strip_harmony_root<'a>(
    txt: &'a str,
    root_step: &str,
    root_alter: &str,
    kind_val: Option<&str>,
) -> &'a str {
    if let Some(stripped) = strip_german_or_solfege_root(txt, root_step, root_alter, kind_val) {
        return stripped;
    }
    let mut chars = txt.chars();
    let Some(first) = chars.next() else {
        return txt;
    };
    let mut step_chars = root_step.chars();
    let (Some(r_ch), None) = (step_chars.next(), step_chars.next()) else {
        return txt;
    };
    if !first.eq_ignore_ascii_case(&r_ch) {
        return txt;
    }
    let after_step = chars.as_str();
    match root_alter {
        "" => {
            // Do not strip lowercase `b` when it is a flat alteration (e.g. `b5`, `b9`)
            // on a `B` root chord.
            if first == 'b'
                && after_step
                    .as_bytes()
                    .first()
                    .is_some_and(|b| b.is_ascii_digit())
            {
                return txt;
            }
            // Do not strip lowercase root letter when it begins a chord-quality
            // keyword such as `aug`/`add9`/`alt` (on A) or `dim`/`dim7`/`dom` (on D).
            if first.is_ascii_lowercase() {
                let ok_after = match after_step.chars().next() {
                    None => true,
                    Some(c) => {
                        c.is_ascii_digit()
                            || matches!(
                                c,
                                '#' | 'b'
                                    | '♭'
                                    | '♯'
                                    | 'm'
                                    | 'M'
                                    | '+'
                                    | '-'
                                    | '−'
                                    | '–'
                                    | '—'
                                    | '°'
                                    | 'º'
                                    | 'ø'
                                    | 'Ø'
                                    | '⌀'
                                    | '∅'
                                    | '˚'
                                    | 'Δ'
                                    | '∆'
                                    | '△'
                                    | '▵'
                                    | '▲'
                                    | '('
                                    | '/'
                            )
                    }
                };
                if !ok_after {
                    return txt;
                }
            }
            after_step
        }
        _ => strip_harmony_alter(after_step, root_alter).unwrap_or(txt),
    }
}

fn contains_token_with_digit_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let mut i = 0;
    while i + nb.len() <= hb.len() {
        if &hb[i..i + nb.len()] == nb {
            let next_ok = i + nb.len() == hb.len() || !hb[i + nb.len()].is_ascii_digit();
            if next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn suffix_already_encodes_degree(
    suffix_norm: &str,
    kind_val: Option<&str>,
    val: &str,
    dalt: &str,
    dtype: &str,
    frag_norm: &str,
) -> bool {
    if !frag_norm.is_empty() && contains_token_with_digit_boundary(suffix_norm, frag_norm) {
        return true;
    }
    if dtype == "add"
        && dalt.is_empty()
        && matches!(val, "6" | "9" | "11" | "13")
        && suffix_encodes_add_degree(suffix_norm, val)
    {
        return true;
    }
    if dtype == "subtract" {
        return contains_token_with_digit_boundary(suffix_norm, &format!("no{val}"))
            || contains_token_with_digit_boundary(suffix_norm, &format!("omit{val}"));
    }
    match dalt {
        "b" => {
            contains_token_with_digit_boundary(suffix_norm, &format!("b{val}"))
                || contains_token_with_digit_boundary(suffix_norm, &format!("-{val}"))
        }
        "#" => {
            if contains_token_with_digit_boundary(suffix_norm, &format!("#{val}"))
                || contains_token_with_digit_boundary(suffix_norm, &format!("+{val}"))
            {
                return true;
            }
            if val == "5" {
                if suffix_norm.contains("aug") {
                    return true;
                }
                if matches!(kind_val, Some("augmented" | "augmented-seventh"))
                    && suffix_norm.contains('+')
                {
                    return true;
                }
                // Detect standalone `+` (e.g. `7+`, `+`, `+(maj7)`), avoiding `+9`/`+11`/`m+7`.
                let sb = suffix_norm.as_bytes();
                for (idx, &b) in sb.iter().enumerate() {
                    if b == b'+' {
                        let next = sb.get(idx + 1).copied();
                        let prev = idx.checked_sub(1).and_then(|p| sb.get(p).copied());
                        let standalone_plus = next.is_none_or(|c| !c.is_ascii_digit());
                        let aug7_plus =
                            next == Some(b'7') && !matches!(prev, Some(b'm' | b'n' | b'-'));
                        if standalone_plus || aug7_plus {
                            return true;
                        }
                    }
                }
            }
            false
        }
        _ => false,
    }
}

fn musicxml_kind_use_symbols_prefix(kind: &str) -> Option<&'static str> {
    match kind {
        "minor" | "minor-seventh" | "minor-sixth" | "minor-ninth" | "minor-11th" | "minor-13th" => {
            Some("m")
        }
        "major-seventh" | "major-ninth" | "major-11th" | "major-13th" => Some("maj"),
        "diminished" | "diminished-seventh" => Some("dim"),
        "augmented" | "augmented-seventh" => Some("aug"),
        "half-diminished" => Some("m7b5"),
        "major-minor" => Some("m(maj"),
        "pedal" => Some("ped"),
        _ => None,
    }
}

fn musicxml_kind_default_suffix(kind: &str) -> &'static str {
    match kind {
        "major" => "",
        "minor" => "m",
        "augmented" => "aug",
        "diminished" => "dim",
        "dominant" => "7",
        "major-seventh" => "maj7",
        "minor-seventh" => "m7",
        "diminished-seventh" => "dim7",
        "augmented-seventh" => "aug7",
        "half-diminished" => "m7b5",
        "major-minor" => "m(maj7)",
        "major-sixth" => "6",
        "minor-sixth" => "m6",
        "dominant-ninth" => "9",
        "major-ninth" => "maj9",
        "minor-ninth" => "m9",
        "dominant-11th" => "11",
        "major-11th" => "maj11",
        "minor-11th" => "m11",
        "dominant-13th" => "13",
        "major-13th" => "maj13",
        "minor-13th" => "m13",
        "suspended-second" => "sus2",
        "suspended-fourth" => "sus4",
        "power" => "5",
        "pedal" => "ped",
        _ => "",
    }
}

fn suffix_encodes_add_degree(suffix_norm: &str, val: &str) -> bool {
    if matches!(val, "6" | "9") && (suffix_norm.contains("6/9") || suffix_norm.contains("69")) {
        return true;
    }
    let bytes = suffix_norm.as_bytes();
    let vbytes = val.as_bytes();
    let mut i = 0;
    while i + vbytes.len() <= bytes.len() {
        if &bytes[i..i + vbytes.len()] == vbytes {
            let prev_ok = i == 0
                || (!matches!(bytes[i - 1], b'b' | b'#' | b'-' | b'+')
                    && !bytes[i - 1].is_ascii_digit());
            let next_ok =
                i + vbytes.len() == bytes.len() || !bytes[i + vbytes.len()].is_ascii_digit();
            if prev_ok && next_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

pub(crate) fn parse_harmony(s: &str) -> Option<String> {
    if is_hidden_element(s) {
        return None;
    }
    let kind_blk = blocks_inclusive(s, "kind").into_iter().next();
    let kind_text_attr = kind_blk
        .and_then(|kb| {
            let open_end = kb.find('>').map(|q| q + 1).unwrap_or(kb.len());
            attr_value(&kb[..open_end], "text")
        })
        .map(|t| unescape_xml(t.trim()));
    let kind_use_symbols = kind_blk.is_some_and(|kb| {
        let open_end = kb.find('>').map(|q| q + 1).unwrap_or(kb.len());
        attr_value(&kb[..open_end], "use-symbols")
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("yes"))
    });
    let kind_val = tag_text(s, "kind");
    let kind_trimmed = kind_val.as_deref().map(str::trim);
    if kind_trimmed == Some("none") {
        if kind_text_attr.as_deref().is_some_and(|t| {
            t.eq_ignore_ascii_case("N.C.")
                || t.eq_ignore_ascii_case("NC")
                || t.eq_ignore_ascii_case("N.C")
                || t.eq_ignore_ascii_case("No Chord")
                || t.eq_ignore_ascii_case("NoChord")
        }) {
            return Some("N.C.".to_string());
        }
        if s.contains("<frame") && kind_text_attr.as_deref().is_none_or(|t| t.is_empty()) {
            return None;
        }
        if kind_text_attr.as_deref().is_none_or(|t| t.is_empty()) {
            return Some("N.C.".to_string());
        }
    }
    let root = tag_text(s, "root-step")?;
    let root = root.trim();
    if root.is_empty() {
        return None;
    }
    let alter = harmony_alter_str(parse_harmony_alter(tag_text(s, "root-alter")));
    let root_str = format!("{root}{alter}");
    let suffix = if let Some(txt) = kind_text_attr {
        let stripped = strip_harmony_root(&txt, root, alter, kind_trimmed);
        if kind_use_symbols {
            let kind = kind_trimmed.unwrap_or_default();
            let st = stripped.trim();
            let has_explicit_qual = st.starts_with("7M")
                || st.starts_with("7+")
                || st.starts_with("7sus")
                || st.starts_with("9sus")
                || st.starts_with("11sus")
                || st.starts_with("13sus");
            if st.is_empty() {
                musicxml_kind_default_suffix(kind).to_string()
            } else if !has_explicit_qual
                && (matches!(st, "6" | "6/9" | "7" | "9" | "11" | "13")
                    || st.starts_with(['(', '/', 'b', '#'])
                    || st.as_bytes().first().is_some_and(|b| b.is_ascii_digit()))
            {
                let ext_prefix_len = if st.starts_with("6/9") {
                    3
                } else if st.starts_with("11") || st.starts_with("13") {
                    2
                } else if st.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                    1
                } else {
                    0
                };
                let (ext_head, ext_tail) = st.split_at(ext_prefix_len);
                match kind {
                    "half-diminished" if ext_head == "7" => format!("m7b5{ext_tail}"),
                    "half-diminished" if !ext_head.is_empty() => format!("m7b5add{st}"),
                    "half-diminished" => format!("m7b5{st}"),
                    "major-minor" if !ext_head.is_empty() => format!("m(maj{ext_head}){ext_tail}"),
                    "major-minor" => format!("m(maj7){st}"),
                    "suspended-second" if !ext_head.is_empty() => {
                        format!("{ext_head}sus2{ext_tail}")
                    }
                    "suspended-second" => format!("sus2{st}"),
                    "suspended-fourth" if !ext_head.is_empty() => {
                        format!("{ext_head}sus4{ext_tail}")
                    }
                    "suspended-fourth" => format!("sus4{st}"),
                    _ if ext_head.is_empty() => {
                        format!("{}{st}", musicxml_kind_default_suffix(kind))
                    }
                    _ => match musicxml_kind_use_symbols_prefix(kind) {
                        Some(pfx) => format!("{pfx}{st}"),
                        None => stripped.to_string(),
                    },
                }
            } else {
                stripped.to_string()
            }
        } else {
            stripped.to_string()
        }
    } else {
        musicxml_kind_default_suffix(kind_trimmed.unwrap_or_default()).to_string()
    };
    let mut suffix_norm = normalize_harmony_accidentals(&suffix);
    if kind_trimmed == Some("major-seventh")
        && suffix_norm == "maj"
        && suffix.contains(['Δ', '∆', '△', '▵', '▲'])
    {
        suffix_norm = "maj7".to_string();
    }
    if matches!(kind_trimmed, Some("diminished" | "diminished-seventh"))
        && suffix_norm.starts_with(['O', 'o'])
        && suffix_norm.get(1..).is_some_and(|r| {
            r.is_empty() || r.as_bytes()[0].is_ascii_digit() || r.starts_with(['(', '/'])
        })
    {
        suffix_norm = format!("dim{}", &suffix_norm[1..]);
    }
    let mut out = format!("{root_str}{suffix_norm}");
    for deg in blocks_inclusive(s, "degree") {
        if is_hidden_element(deg) {
            continue;
        }
        let Some(val) = tag_text(deg, "degree-value").filter(|v| !v.is_empty()) else {
            continue;
        };
        let dalt = harmony_alter_str(parse_harmony_alter(tag_text(deg, "degree-alter")));
        let dtype = tag_text(deg, "degree-type").unwrap_or_default();
        let frag = match dtype.as_str() {
            "add" => format!("add{dalt}{val}"),
            "subtract" => format!("no{val}"),
            _ => format!("{dalt}{val}"),
        };
        let frag_norm = normalize_harmony_accidentals(&frag);
        let already_in_suffix = suffix_already_encodes_degree(
            &suffix_norm,
            kind_trimmed,
            &val,
            dalt,
            &dtype,
            &frag_norm,
        );
        if !frag.is_empty() && !already_in_suffix {
            out.push_str(&frag);
        }
    }
    if let Some(bass) = block_inclusive(s, "bass") {
        if !is_hidden_element(bass) {
            if let Some(bstep) = tag_text(bass, "bass-step").filter(|v| !v.is_empty()) {
                let balter = harmony_alter_str(parse_harmony_alter(tag_text(bass, "bass-alter")));
                let bass_suffix = format!("/{bstep}{balter}");
                if let Some(slash_pos) = out.rfind('/') {
                    let printed_bass = out[slash_pos + 1..].trim();
                    let matches_printed = printed_bass
                        .eq_ignore_ascii_case(&format!("{bstep}{balter}"))
                        || strip_german_or_solfege_root(printed_bass, &bstep, balter, None)
                            .is_some_and(|rem| rem.is_empty());
                    if matches_printed {
                        out.truncate(slash_pos);
                        out.push_str(&bass_suffix);
                    } else {
                        out.push_str(&bass_suffix);
                    }
                } else {
                    out.push_str(&bass_suffix);
                }
            }
        }
    }
    Some(out)
}

fn parse_harmony_frame(s: &str) -> Option<String> {
    if is_hidden_element(s) {
        return None;
    }
    let frame = block_inclusive(s, "frame")?;
    let mut toks: Vec<String> = Vec::new();
    if let Some(ff) = tag_text(frame, "first-fret").and_then(|v| v.trim().parse::<u32>().ok()) {
        if ff > 0 {
            toks.push("fg-first".to_string());
            toks.push(ff.to_string());
        }
    }
    let n_strings = tag_text(frame, "frame-strings")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&n| (1..=12).contains(&n))
        .unwrap_or(6);
    let mut notes: Vec<(u32, u32, Option<String>)> = Vec::new();
    for fn_blk in blocks_inclusive(frame, "frame-note") {
        let Some(st) = tag_text(fn_blk, "string").and_then(|v| v.trim().parse::<u32>().ok()) else {
            continue;
        };
        let fret = tag_text(fn_blk, "fret")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0);
        let barre = blocks_inclusive(fn_blk, "barre")
            .into_iter()
            .next()
            .and_then(|bb| {
                let oe = bb.find('>').unwrap_or(bb.len());
                attr_value(&bb[..oe], "type")
            });
        notes.push((st, fret, barre));
    }
    if notes.is_empty() {
        return None;
    }
    for st in (1..=n_strings).rev() {
        let matching: Vec<&(u32, u32, Option<String>)> =
            notes.iter().filter(|n| n.0 == st).collect();
        if matching.is_empty() {
            toks.push("fg-mute".to_string());
        } else {
            for &(_, fret, ref barre) in matching {
                if barre.as_deref() == Some("start") {
                    toks.push("fg-barre-open".to_string());
                }
                if fret == 0 {
                    toks.push("fg-open".to_string());
                } else {
                    toks.push("fg-dot".to_string());
                    toks.push(fret.to_string());
                }
                if barre.as_deref() == Some("stop") {
                    toks.push("fg-barre-close".to_string());
                }
            }
        }
    }
    if toks.is_empty() {
        None
    } else {
        Some(toks.join(" "))
    }
}

fn figured_bass_accidental(s: &str) -> Option<&'static str> {
    match s.trim() {
        "sharp" => Some("#"),
        "flat" => Some("b"),
        "natural" => Some("n"),
        "double-sharp" | "sharp-sharp" => Some("##"),
        "flat-flat" => Some("bb"),
        "slash" | "forward-slash" => Some("/"),
        "back-slash" | "backslash" => Some("\\"),
        "cross" | "plus" => Some("+"),
        _ => None,
    }
}

fn parse_figured_bass(s: &str) -> Option<String> {
    if is_hidden_element(s) {
        return None;
    }
    let mut nums = Vec::new();
    let figures = blocks_inclusive(s, "figure");
    if figures.is_empty() {
        for fnb in blocks_inclusive(s, "figure-number") {
            if is_hidden_element(fnb) {
                continue;
            }
            if let Some(num) = tag_text(fnb, "figure-number") {
                if !num.is_empty() {
                    nums.push(normalize_harmony_accidentals(&num));
                }
            }
        }
    } else {
        for fig in figures {
            if is_hidden_element(fig) {
                continue;
            }
            let prefix = blocks_inclusive(fig, "prefix")
                .into_iter()
                .find(|b| !is_hidden_element(b))
                .and_then(|b| tag_text(b, "prefix"))
                .map(|p| {
                    figured_bass_accidental(&p)
                        .map(str::to_string)
                        .unwrap_or_else(|| normalize_harmony_accidentals(&p))
                })
                .unwrap_or_default();
            let num = blocks_inclusive(fig, "figure-number")
                .into_iter()
                .find(|b| !is_hidden_element(b))
                .and_then(|b| tag_text(b, "figure-number"))
                .map(|n| normalize_harmony_accidentals(&n))
                .unwrap_or_default();
            let suffix = blocks_inclusive(fig, "suffix")
                .into_iter()
                .find(|b| !is_hidden_element(b))
                .and_then(|b| tag_text(b, "suffix"))
                .map(|sf| {
                    figured_bass_accidental(&sf)
                        .map(str::to_string)
                        .unwrap_or_else(|| normalize_harmony_accidentals(&sf))
                })
                .unwrap_or_default();
            let combined = format!("{prefix}{num}{suffix}");
            if !combined.is_empty() {
                nums.push(combined);
            }
        }
    }
    if nums.is_empty() {
        None
    } else {
        Some(nums.join("/"))
    }
}

fn parse_note(s: &str) -> NoteEv {
    let grace = has_open(s, "grace");
    let (grace_slash, grace_after) = match s.find("<grace") {
        Some(p) => {
            let t = &s[p..];
            let e = t.find('>').map(|q| q + 1).unwrap_or(t.len());
            let gt = &t[..e];
            (
                gt.contains("slash=\"yes\""),
                gt.contains("steal-time-previous"),
            )
        }
        None => (false, false),
    };
    let cue = has_open(s, "cue");
    let print_object_no = is_hidden_element(s);
    let chord = has_open(s, "chord");
    let rest = has_open(s, "rest");
    let unpitched = !rest && has_open(s, "unpitched");
    let rest_display = if rest {
        match (
            tag_text(s, "display-step")
                .and_then(|v| v.chars().next())
                .map(|c| c.to_ascii_uppercase())
                .filter(|c| matches!(c, 'A'..='G')),
            tag_text(s, "display-octave").and_then(|v| v.parse::<i32>().ok()),
        ) {
            (Some(ds), Some(do_)) => Some((ds, do_)),
            _ => None,
        }
    } else {
        None
    };
    let rest_hidden = rest
        && (print_object_no
            || s.find("<rest").is_some_and(|p| {
                let t = &s[p..];
                let e = t.find('>').map(|q| q + 1).unwrap_or(t.len());
                is_hidden_element(&t[..e])
            }));
    // token regardless of meter (4.5 beats in 9/8 has no plain token).
    let measure_rest = match s.find("<rest") {
        Some(p) => {
            let t = &s[p..];
            let e = t.find('>').map(|q| q + 1).unwrap_or(t.len());
            t[..e].contains("measure=\"yes\"")
        }
        None => false,
    };
    let (mut tie_start, mut tie_stop) = (false, false);
    for tb in blocks_inclusive(s, "tie") {
        let open_end = tb.find('>').map(|q| q + 1).unwrap_or(tb.len());
        match attr_value(&tb[..open_end], "type").as_deref() {
            Some("start") => tie_start = true,
            Some("stop") => tie_stop = true,
            _ => {}
        }
    }
    if !tie_start && !tie_stop {
        for tb in blocks_inclusive(s, "tied") {
            let open_end = tb.find('>').map(|q| q + 1).unwrap_or(tb.len());
            match attr_value(&tb[..open_end], "type").as_deref() {
                Some("start") => tie_start = true,
                Some("stop") => tie_stop = true,
                _ => {}
            }
        }
    }
    let mut microtone: Option<String> = None;
    let pitch = if rest {
        None
    } else {
        let step = tag_text(s, "step")
            .or_else(|| tag_text(s, "display-step"))
            .and_then(|v| v.chars().next())
            .unwrap_or('C');
        let alter_raw = tag_text(s, "alter");
        let alter = if let Some(ar) = alter_raw.as_deref() {
            if let Ok(iv) = ar.parse::<i32>() {
                iv
            } else if let Ok(fv) = ar.parse::<f64>() {
                if (fv - 0.5).abs() < 0.1 {
                    microtone = Some("q#".to_string());
                    0
                } else if (fv + 0.5).abs() < 0.1 {
                    microtone = Some("qb".to_string());
                    0
                } else if (fv - 1.5).abs() < 0.1 {
                    microtone = Some("3q#".to_string());
                    0
                } else if (fv + 1.5).abs() < 0.1 {
                    microtone = Some("3qb".to_string());
                    0
                } else {
                    fv.round() as i32
                }
            } else {
                0
            }
        } else {
            0
        };
        let octave = tag_text(s, "octave")
            .or_else(|| tag_text(s, "display-octave"))
            .and_then(|v| v.parse::<i32>().ok())
            .unwrap_or(4);
        Some((step.to_ascii_uppercase(), alter, octave))
    };
    let mut explicit_natural = false;
    let mut acc_cautionary = false;
    let mut acc_parentheses = false;
    let mut acc_bracket = false;
    let mut acc_compound: Option<String> = None;
    let mut note_v4_arts: Vec<String> = Vec::new();
    if grace && grace_after {
        note_v4_arts.push(if grace_slash {
            "grace-after-slash".to_string()
        } else {
            "grace-after".to_string()
        });
    }
    if let Some(ab) = block_inclusive(s, "accidental") {
        let open_end = ab.find('>').unwrap_or(ab.len());
        let open_tag = &ab[..open_end];
        if open_tag.contains("cautionary=\"yes\"") {
            acc_cautionary = true;
        }
        if open_tag.contains("parentheses=\"yes\"") {
            acc_parentheses = true;
        }
        if open_tag.contains("bracket=\"yes\"") {
            acc_bracket = true;
        }
        if open_tag.contains("editorial=\"yes\"") {
            note_v4_arts.push("acc-edit".to_string());
        }
        if let Some(acc_txt) = tag_text(ab, "accidental") {
            match acc_txt.as_str() {
                "natural" => explicit_natural = true,
                "natural-sharp" => acc_compound = Some("natural-sharp".to_string()),
                "natural-flat" => acc_compound = Some("natural-flat".to_string()),
                "quarter-sharp" if microtone.is_none() => microtone = Some("q#".to_string()),
                "quarter-flat" if microtone.is_none() => microtone = Some("qb".to_string()),
                "three-quarters-sharp" if microtone.is_none() => {
                    microtone = Some("3q#".to_string())
                }
                "three-quarters-flat" if microtone.is_none() => microtone = Some("3qb".to_string()),
                "sharp-up" if microtone.is_none() => microtone = Some("a1-up".to_string()),
                "sharp-down" if microtone.is_none() => microtone = Some("a1-dn".to_string()),
                "flat-up" if microtone.is_none() => microtone = Some("a-1-up".to_string()),
                "flat-down" if microtone.is_none() => microtone = Some("a-1-dn".to_string()),
                "natural-up" if microtone.is_none() => {
                    microtone = Some("a0-up".to_string());
                    explicit_natural = true;
                }
                "natural-down" if microtone.is_none() => {
                    microtone = Some("a0-dn".to_string());
                    explicit_natural = true;
                }
                "double-sharp-up" if microtone.is_none() => microtone = Some("a2-up".to_string()),
                "double-sharp-down" if microtone.is_none() => microtone = Some("a2-dn".to_string()),
                "flat-flat-up" if microtone.is_none() => microtone = Some("a-2-up".to_string()),
                "flat-flat-down" if microtone.is_none() => microtone = Some("a-2-dn".to_string()),
                _ => {}
            }
        }
    }
    let stem = tag_text(s, "stem").and_then(|st| match st.as_str() {
        "up" => Some("stem-up".to_string()),
        "down" => Some("stem-down".to_string()),
        "none" => Some("stem-none".to_string()),
        "double" => Some("stem-double".to_string()),
        "sprechgesang" | "sprech" => Some("stem-sprech".to_string()),
        _ => None,
    });
    let mut beam: Option<String> = None;
    for bb in blocks_inclusive(s, "beam") {
        let open_end = bb.find('>').unwrap_or(bb.len());
        let open_tag = &bb[..open_end];
        let bnum = attr_value(open_tag, "number")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(1);
        match attr_value(open_tag, "fan").as_deref() {
            Some("accel") if !note_v4_arts.iter().any(|a| a == "beam-feather-accel") => {
                note_v4_arts.push("beam-feather-accel".to_string());
            }
            Some("rit") if !note_v4_arts.iter().any(|a| a == "beam-feather-rit") => {
                note_v4_arts.push("beam-feather-rit".to_string());
            }
            _ => {}
        }
        let Some(txt) = tag_text(bb, "beam") else {
            continue;
        };
        if bnum == 1 && beam.is_none() {
            beam = match txt.as_str() {
                "begin" => Some("beam-start".to_string()),
                "continue" => Some("beam-cont".to_string()),
                "end" => Some("beam-end".to_string()),
                "backward hook" => Some("beam-hook-l".to_string()),
                "forward hook" => Some("beam-hook-r".to_string()),
                _ => None,
            };
        } else if bnum == 2
            && txt == "begin"
            && beam.as_deref() != Some("beam-start")
            && !note_v4_arts.iter().any(|a| a == "beam-break-1")
        {
            note_v4_arts.push("beam-break-1".to_string());
        } else if bnum == 3
            && txt == "begin"
            && beam.as_deref() != Some("beam-start")
            && !note_v4_arts.iter().any(|a| a == "beam-break-2")
        {
            note_v4_arts.push("beam-break-2".to_string());
        }
    }
    let mut notehead_paren = false;
    let mut notehead_filled: Option<bool> = None;
    let notehead = block_inclusive(s, "notehead").and_then(|nb| {
        let open_end = nb.find('>').unwrap_or(nb.len());
        let open_tag = &nb[..open_end];
        if attr_value(open_tag, "parentheses").as_deref() == Some("yes") {
            notehead_paren = true;
        }
        match attr_value(open_tag, "filled").as_deref() {
            Some("yes") => notehead_filled = Some(true),
            Some("no") => notehead_filled = Some(false),
            _ => {}
        }
        let nh = tag_text(nb, "notehead")?;
        match nh.as_str() {
            "x" => Some("nh-x".to_string()),
            "diamond" => Some("nh-diamond".to_string()),
            "slash" => Some("nh-slash".to_string()),
            "triangle" => Some("nh-triangle".to_string()),
            "circle-x" => Some("nh-circle-x".to_string()),
            "square" => Some("nh-square".to_string()),
            "slashed" => Some("nh-slashed".to_string()),
            "circled" => Some("nh-circled".to_string()),
            "cross" => Some("nh-cross".to_string()),
            "inverted triangle" => Some("nh-inv-triangle".to_string()),
            "cluster" => Some("nh-cluster".to_string()),
            "none" => Some("nh-none".to_string()),
            _ => None,
        }
    });
    // Canonicalize rhythm-slash `<notehead>slash</notehead>` events so pitched
    // accidentals never leak into `nh-slash` (VARIANCE.md v5 hygiene gate).
    let (pitch, unpitched) = if notehead.as_deref() == Some("nh-slash") {
        (Some(('B', 0, 4)), true)
    } else {
        (pitch, unpitched)
    };
    let instrument_id = s.find("<instrument").and_then(|p| {
        let t = &s[p..];
        let e = t.find('>').map(|q| q + 1).unwrap_or(t.len());
        attr_value(&t[..e], "id")
    });
    // Parse `<lyric>` elements for Layer 3.
    let mut lyrics: Vec<(u32, String, String)> = Vec::new();
    let mut lpos = 0;
    while let Some(p) = s[lpos..].find("<lyric") {
        let sub = &s[lpos + p..];
        let Some(end_rel) = sub.find("</lyric>") else {
            break;
        };
        let end = end_rel + "</lyric>".len();
        let blk = &sub[..end];
        if is_hidden_element(blk) {
            lpos += p + end;
            continue;
        }
        let open_end = blk.find('>').unwrap_or(blk.len());
        let verse = attr_value(&blk[..open_end], "number")
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1)
            .max(1);
        if let Some(tb) = blocks_inclusive(blk, "text").into_iter().next() {
            if !is_hidden_element(tb) {
                if let Some(txt) = tag_text(tb, "text") {
                    let has_ext = has_open(blk, "extend");
                    let syl = match tag_text(blk, "syllabic").as_deref() {
                        Some("begin") => "lyr-beg",
                        Some("middle") => "lyr-mid",
                        Some("end") => "lyr-end",
                        _ if has_ext => "lyr-ext",
                        _ => "",
                    };
                    lyrics.push((verse, syl.to_string(), txt));
                }
            }
        }
        lpos += p + end;
    }
    let tuplet_ratio = match (
        tag_text(s, "actual-notes").and_then(|v| v.parse::<u32>().ok()),
        tag_text(s, "normal-notes").and_then(|v| v.parse::<u32>().ok()),
    ) {
        (Some(a), Some(n)) if a > 0 && n > 0 => Some((a, n)),
        _ => None,
    };
    let (mut tuplet_start, mut tuplet_stop) = (None, None);
    let mut extra_tuplet_starts: Vec<u32> = Vec::new();
    let mut extra_tuplet_stops: Vec<u32> = Vec::new();
    let mut tpos = 0;
    while let Some(p) = s[tpos..].find("<tuplet") {
        let t = &s[tpos + p..];
        let e = t.find('>').map(|q| q + 1).unwrap_or(t.len());
        let tag = &t[..e];
        // Malformed marker (no number): default 1, like MuseScore.
        let num = tag
            .split("number=\"")
            .nth(1)
            .and_then(|v| v.split('"').next())
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(1)
            .max(1);
        if tag.contains("type=\"start\"") {
            if tuplet_start.is_none() {
                tuplet_start = Some(num);
            } else {
                extra_tuplet_starts.push(num);
            }
        }
        if tag.contains("type=\"stop\"") {
            if tuplet_stop.is_none() {
                tuplet_stop = Some(num);
            } else {
                extra_tuplet_stops.push(num);
            }
        }
        tpos += p + e;
    }
    let duration = tag_text(s, "duration").and_then(|v| v.parse::<i64>().ok());
    let grace_type = if grace { tag_text(s, "type") } else { None };
    let (
        slur_start,
        slur_stop,
        articulations,
        v2_articulations,
        full_arts,
        mut v4_arts,
        numbered_slurs,
        tab_string,
        tab_fret,
        tab_bend,
        tab_hopo,
    ) = parse_notations(s);
    for tok in note_v4_arts {
        if !v4_arts.iter().any(|a| a == &tok) {
            v4_arts.push(tok);
        }
    }
    let voice = tag_text(s, "voice")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1);
    // Digits-only, mirroring the reference scorer's `isdigit` check
    // (a leading `+` or whitespace never counts as a staff number).
    let staff = tag_text(s, "staff").and_then(|v| {
        if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) {
            v.parse::<u32>().ok()
        } else {
            None
        }
    });
    let has_full = grace_slash
        || microtone.is_some()
        || explicit_natural
        || acc_cautionary
        || acc_parentheses
        || acc_bracket
        || acc_compound.is_some()
        || stem.is_some()
        || beam.is_some()
        || unpitched
        || notehead.is_some()
        || notehead_paren
        || notehead_filled.is_some()
        || rest_hidden
        || rest_display.is_some()
        || !extra_tuplet_starts.is_empty()
        || !extra_tuplet_stops.is_empty()
        || tab_string.is_some()
        || tab_fret.is_some()
        || tab_bend
        || tab_hopo
        || !full_arts.is_empty()
        || !v4_arts.is_empty()
        || !numbered_slurs.is_empty()
        || !lyrics.is_empty();
    let full = if has_full {
        Some(Box::new(FullBekernNoteExt {
            microtone,
            explicit_natural,
            acc_cautionary,
            acc_parentheses,
            acc_bracket,
            acc_compound,
            stem,
            beam,
            unpitched,
            notehead,
            notehead_paren,
            notehead_filled,
            hidden_rest: rest_hidden,
            rest_display,
            extra_tuplet_starts,
            extra_tuplet_stops,
            tab_string,
            tab_fret,
            tab_bend,
            tab_hopo,
            grace_slash,
            full_articulations: full_arts,
            v4_articulations: v4_arts,
            numbered_slurs,
            lyrics,
            ..Default::default()
        }))
    } else {
        None
    };
    NoteEv {
        pitch,
        duration,
        voice,
        staff,
        chord,
        grace,
        grace_type,
        tie_start,
        tie_stop,
        slur_start,
        slur_stop,
        articulations,
        v2_articulations,
        cue,
        tuplet_ratio,
        tuplet_start,
        tuplet_stop,
        measure_rest,
        print_object_no,
        full,
        instrument_id,
    }
}

/// Slur endpoints + closed-subset modifiers (`stacc`, `accent`, `tenuto`,
/// `fermata`) + extended `bekern+v2` modifiers (`art-*`) + lossless `bekern-full`
/// Layer 1/2 modifiers from a note body.
#[allow(clippy::type_complexity)]
fn parse_notations(
    s: &str,
) -> (
    bool,
    bool,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Option<u32>,
    Option<u32>,
    bool,
    bool,
) {
    let Some(block) = block_inclusive(s, "notations") else {
        return (
            false,
            false,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            None,
            None,
            false,
            false,
        );
    };
    let mut start = false;
    let mut stop = false;
    let mut numbered_slurs = Vec::new();
    let mut arts = Vec::new();
    let mut v2_arts = Vec::new();
    let mut full_arts = Vec::new();
    let mut v4_arts: Vec<String> = Vec::new();
    let mut push_v4 = |tok: &str| {
        if !v4_arts.iter().any(|a| a == tok) {
            v4_arts.push(tok.to_string());
        }
    };
    let mut pos = 0;
    while let Some(p) = block[pos..].find("<slur") {
        let tag_start = pos + p;
        let after_name = tag_start + 5;
        if !is_tag_boundary(block.as_bytes().get(after_name).copied()) {
            pos = after_name;
            continue;
        }
        let tag = &block[tag_start..];
        let end = tag.find('>').map(|q| q + 1).unwrap_or(tag.len());
        let t = &tag[..end];
        let num = attr_value(t, "number")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(1)
            .clamp(1, 6);
        match attr_value(t, "type").as_deref() {
            Some("start") => {
                start = true;
                numbered_slurs.push(format!("slur-{num}-open"));
            }
            Some("stop") => {
                stop = true;
                numbered_slurs.push(format!("slur-{num}-close"));
            }
            _ => {}
        }
        match attr_value(t, "line-type").as_deref() {
            Some("dashed") => push_v4("slur-dashed"),
            Some("dotted") => push_v4("slur-dotted"),
            _ => {}
        }
        pos = tag_start + end;
    }
    for tb in blocks_inclusive(block, "tied") {
        let open_end = tb.find('>').map(|q| q + 1).unwrap_or(tb.len());
        let ot = &tb[..open_end];
        if attr_value(ot, "type").as_deref() == Some("let-ring") {
            push_v4("tie-lv");
        }
        match attr_value(ot, "line-type").as_deref() {
            Some("dashed") => push_v4("tie-dashed"),
            Some("dotted") => push_v4("tie-dotted"),
            _ => {}
        }
    }
    let mut tab_string = None;
    let mut tab_fret = None;
    let mut tab_bend = false;
    let mut tab_hopo = false;
    if let Some(ab) = block_inclusive(block, "articulations") {
        if ab.contains("<staccato") {
            arts.push("stacc".to_string());
        }
        let has_plain_accent = ab.contains("<accent");
        let has_strong_accent = ab.contains("<strong-accent");
        if has_plain_accent || has_strong_accent {
            arts.push("accent".to_string());
        }
        if has_strong_accent {
            if has_plain_accent {
                full_arts.push("accent".to_string());
            }
            full_arts.push("marcato".to_string());
        }
        if ab.contains("<tenuto") {
            arts.push("tenuto".to_string());
        }
        if ab.contains("<staccatissimo") {
            v2_arts.push("art-staccatissimo".to_string());
        }
        if ab.contains("<soft-accent") {
            v2_arts.push("art-soft-accent".to_string());
        }
        if ab.contains("<detached-legato") {
            push_v4("art-detached-legato");
        }
        if ab.contains("<spiccato") {
            push_v4("art-spiccato");
        }
        if ab.contains("<scoop") {
            push_v4("art-scoop");
        }
        if ab.contains("<plop") {
            push_v4("art-plop");
        }
        if ab.contains("<doit") {
            push_v4("art-doit");
        }
        if ab.contains("<falloff") {
            push_v4("art-falloff");
        }
        if ab.contains("<breath-mark") {
            full_arts.push("breath".to_string());
            for bm in blocks_inclusive(ab, "breath-mark") {
                if tag_text(bm, "breath-mark").as_deref() == Some("tick") {
                    push_v4("breath-tick");
                }
            }
        }
        if ab.contains("<caesura") {
            full_arts.push("caesura".to_string());
        }
    }
    if let Some(ob) = block_inclusive(block, "ornaments") {
        if ob.contains("<trill-mark") {
            v2_arts.push("art-trill".to_string());
        }
        if ob.contains("<shake") {
            push_v4("orn-shake");
        }
        if let Some(tr_blk) = block_inclusive(ob, "tremolo") {
            v2_arts.push("art-tremolo".to_string());
            let strokes = tag_text(tr_blk, "tremolo").unwrap_or_default();
            if tr_blk.contains("type=\"unmeasured\"") {
                full_arts.push("tremolo-3".to_string());
                push_v4("tremolo-unmeasured");
            } else if tr_blk.contains("type=\"start\"") || tr_blk.contains("type=\"stop\"") {
                full_arts.push("tremolo-2n".to_string());
                let v4_tok = match strokes.trim() {
                    "1" => "tremolo-2n-1",
                    "2" => "tremolo-2n-2",
                    "4" => "tremolo-2n-4",
                    "0" | "unmeasured" => "tremolo-2n-unmeasured",
                    _ => "tremolo-2n-3",
                };
                push_v4(v4_tok);
            } else {
                let tok = match strokes.trim() {
                    "1" => "tremolo-1",
                    "2" => "tremolo-2",
                    "4" => {
                        push_v4("tremolo-4");
                        "tremolo-3"
                    }
                    _ => "tremolo-3",
                };
                full_arts.push(tok.to_string());
            }
        } else if ob.contains("<tremolo") {
            v2_arts.push("art-tremolo".to_string());
            full_arts.push("tremolo-3".to_string());
        }
        for am in blocks_inclusive(ob, "accidental-mark") {
            let oe = am.find('>').unwrap_or(am.len());
            let side = if attr_value(&am[..oe], "placement").as_deref() == Some("below") {
                "lo"
            } else {
                "up"
            };
            if let Some(acc) = tag_text(am, "accidental-mark") {
                let sym = match acc.trim() {
                    "sharp" => Some("#"),
                    "flat" => Some("b"),
                    "natural" => Some("0"),
                    "double-sharp" => Some("##"),
                    "flat-flat" => Some("bb"),
                    _ => None,
                };
                if let Some(sym) = sym {
                    push_v4(&format!("orn-acc-{side}-{sym}"));
                }
            }
        }
        if ob.contains("<inverted-mordent") {
            v2_arts.push("art-mordent".to_string());
            full_arts.push("mordent-up".to_string());
        } else if ob.contains("<mordent") {
            v2_arts.push("art-mordent".to_string());
            full_arts.push("mordent-lo".to_string());
        }
        if ob.contains("<delayed-inverted-turn") {
            v2_arts.push("art-turn".to_string());
            full_arts.push("turn-inv".to_string());
            push_v4("orn-turn-delayed-inv");
        } else if ob.contains("<inverted-turn") {
            v2_arts.push("art-turn".to_string());
            full_arts.push("turn-inv".to_string());
        } else if ob.contains("<delayed-turn") {
            v2_arts.push("art-turn".to_string());
            full_arts.push("turn".to_string());
            push_v4("orn-turn-delayed");
        } else if ob.contains("<turn") {
            v2_arts.push("art-turn".to_string());
            full_arts.push("turn".to_string());
        }
        if ob.contains("<schleifer") {
            push_v4("orn-schleifer");
        }
        let mut wpos = 0;
        while let Some(p) = ob[wpos..].find("<wavy-line") {
            let tag = &ob[wpos + p..];
            let end = tag.find('>').map(|q| q + 1).unwrap_or(tag.len());
            let t = &tag[..end];
            if t.contains("type=\"start\"") {
                full_arts.push("trill-line-open".to_string());
            } else if t.contains("type=\"stop\"") {
                full_arts.push("trill-line-close".to_string());
            }
            wpos += p + end;
        }
    }
    if let Some(tb) = block_inclusive(block, "technical") {
        if tb.contains("<up-bow") {
            v2_arts.push("art-up-bow".to_string());
        }
        if tb.contains("<down-bow") {
            v2_arts.push("art-down-bow".to_string());
        }
        for fb in blocks_inclusive(tb, "fingering") {
            let oe = fb.find('>').unwrap_or(fb.len());
            let open_tag = &fb[..oe];
            if attr_value(open_tag, "substitution").as_deref() == Some("yes") {
                push_v4("fing-sub");
            }
            if attr_value(open_tag, "alternate").as_deref() == Some("yes") {
                push_v4("fing-alt");
            }
            if let Some(fing) = tag_text(fb, "fingering") {
                if let Ok(n) = fing.parse::<u8>() {
                    if n == 0 {
                        push_v4("fing-0");
                    } else if (1..=5).contains(&n) {
                        full_arts.push(format!("fing-{n}"));
                    }
                }
            }
        }
        if let Some(hb) = block_inclusive(tb, "harmonic") {
            full_arts.push("harmonics".to_string());
            if hb.contains("<natural") {
                push_v4("harm-natural");
            }
            if hb.contains("<artificial") {
                push_v4("harm-artificial");
            }
            if hb.contains("<touching-pitch") {
                push_v4("harm-touching");
            }
        }
        if let Some(hm) = block_inclusive(tb, "harmon-mute") {
            match tag_text(hm, "harmon-closed").as_deref().map(str::trim) {
                Some("yes") => push_v4("tech-harmon-closed"),
                Some("no") => push_v4("tech-harmon-open"),
                Some("half") => push_v4("tech-harmon-half"),
                _ => {}
            }
        }
        if has_open(tb, "flip") {
            push_v4("jazz-flip");
        }
        if has_open(tb, "smear") {
            push_v4("jazz-smear");
        }
        if has_open(tb, "brass-bend") {
            push_v4("jazz-bend");
        }
        if has_open(tb, "stopped") {
            push_v4("tech-stopped");
        }
        if has_open(tb, "open") {
            push_v4("tech-open");
        }
        if has_open(tb, "half-muted") {
            push_v4("tech-half-muted");
        }
        if has_open(tb, "snap-pizzicato") {
            push_v4("tech-snap-pizz");
        }
        if has_open(tb, "thumb-position") {
            push_v4("tech-thumb");
        }
        if has_open(tb, "open-string") {
            push_v4("tech-open-string");
        }
        if has_open(tb, "heel") {
            push_v4("tech-heel");
        }
        if has_open(tb, "toe") {
            push_v4("tech-toe");
        }
        if has_open(tb, "double-tongue") {
            push_v4("tech-double-tongue");
        }
        if has_open(tb, "triple-tongue") {
            push_v4("tech-triple-tongue");
        }
        for arr in blocks_inclusive(tb, "arrow") {
            match tag_text(arr, "arrow-direction").as_deref() {
                Some("down") => push_v4("strum-down"),
                Some("up") => push_v4("strum-up"),
                _ => {}
            }
        }
        for pb in blocks_inclusive(tb, "pluck") {
            match tag_text(pb, "pluck").as_deref() {
                Some("p") => push_v4("pluck-p"),
                Some("i") => push_v4("pluck-i"),
                Some("m") => push_v4("pluck-m"),
                Some("a") => push_v4("pluck-a"),
                _ => {}
            }
        }
        for hb in blocks_inclusive(tb, "hammer-on") {
            let open_end = hb.find('>').map(|q| q + 1).unwrap_or(hb.len());
            match attr_value(&hb[..open_end], "type").as_deref() {
                Some("start") => push_v4("ho-open"),
                Some("stop") => push_v4("ho-close"),
                _ => {}
            }
        }
        for pb in blocks_inclusive(tb, "pull-off") {
            let open_end = pb.find('>').map(|q| q + 1).unwrap_or(pb.len());
            match attr_value(&pb[..open_end], "type").as_deref() {
                Some("start") => push_v4("po-open"),
                Some("stop") => push_v4("po-close"),
                _ => {}
            }
        }
        tab_string = tag_text(tb, "string").and_then(|v| v.parse::<u32>().ok());
        tab_fret = tag_text(tb, "fret").and_then(|v| v.parse::<u32>().ok());
        if let Some(bb) = block_inclusive(tb, "bend") {
            tab_bend = true;
            if bb.contains("<pre-bend") {
                push_v4("bend-pre");
            }
            if bb.contains("<release") {
                push_v4("bend-release");
            }
            if let Some(alt_f) =
                tag_text(bb, "bend-alter").and_then(|v| v.trim().parse::<f64>().ok())
            {
                if (alt_f - 0.5).abs() < 0.1 {
                    push_v4("bend-qtr");
                } else if (alt_f - 1.0).abs() < 0.1 {
                    push_v4("bend-half");
                } else if (alt_f - 2.0).abs() < 0.1 {
                    push_v4("bend-full");
                } else if (alt_f - 3.0).abs() < 0.1 {
                    push_v4("bend-1.5");
                } else if (alt_f - 4.0).abs() < 0.1 {
                    push_v4("bend-2");
                }
            }
        }
        if tb.contains("<hammer-on") || tb.contains("<pull-off") {
            tab_hopo = true;
        }
    }
    if block.contains("<fermata") {
        arts.push("fermata".to_string());
        for fb in blocks_inclusive(block, "fermata") {
            let open_end = fb.find('>').map(|q| q + 1).unwrap_or(fb.len());
            let is_inv = attr_value(&fb[..open_end], "type").as_deref() == Some("inverted");
            match (is_inv, tag_text(fb, "fermata").as_deref()) {
                (true, Some("angled")) => push_v4("fermata-angled-inv"),
                (true, Some("square")) => push_v4("fermata-square-inv"),
                (false, Some("angled")) => push_v4("fermata-angled"),
                (false, Some("square")) => push_v4("fermata-square"),
                (true, _) => push_v4("fermata-inv"),
                (false, _) => {}
            }
        }
    }
    if let Some(p) = block.find("<arpeggiate") {
        v2_arts.push("art-arpeggiate".to_string());
        let tag = &block[p..];
        let end = tag.find('>').map(|q| q + 1).unwrap_or(tag.len());
        let t = &tag[..end];
        if t.contains("direction=\"up\"") {
            full_arts.push("arp-up".to_string());
        } else if t.contains("direction=\"down\"") {
            full_arts.push("arp-down".to_string());
        }
    }
    if block.contains("<non-arpeggiate") {
        full_arts.push("arp-non".to_string());
        for nab in blocks_inclusive(block, "non-arpeggiate") {
            let open_end = nab.find('>').map(|q| q + 1).unwrap_or(nab.len());
            match attr_value(&nab[..open_end], "type").as_deref() {
                Some("top") => push_v4("arp-non-top"),
                Some("bottom") => push_v4("arp-non-bot"),
                _ => {}
            }
        }
    }
    {
        let mut gpos = 0;
        while let Some(p) = block[gpos..].find("<glissando") {
            let tag = &block[gpos + p..];
            let end = tag.find('>').map(|q| q + 1).unwrap_or(tag.len());
            let t = &tag[..end];
            if t.contains("type=\"start\"") {
                full_arts.push("gliss-open".to_string());
            } else if t.contains("type=\"stop\"") {
                full_arts.push("gliss-close".to_string());
            }
            gpos += p + end;
        }
    }
    {
        let mut spos = 0;
        while let Some(p) = block[spos..].find("<slide") {
            let tag = &block[spos + p..];
            let end = tag.find('>').map(|q| q + 1).unwrap_or(tag.len());
            let t = &tag[..end];
            if t.contains("type=\"start\"") {
                full_arts.push("gliss-open".to_string());
                push_v4("slide-open");
            } else if t.contains("type=\"stop\"") {
                full_arts.push("gliss-close".to_string());
                push_v4("slide-close");
            }
            spos += p + end;
        }
    }
    (
        start,
        stop,
        arts,
        v2_arts,
        full_arts,
        v4_arts,
        numbered_slurs,
        tab_string,
        tab_fret,
        tab_bend,
        tab_hopo,
    )
}

/// Closed dynamic level spellings (`<f/>` -> `dyn-f`) for legacy `bekern+`.
fn dyn_token_name(tag: &str) -> Option<&'static str> {
    match tag {
        "pp" => Some("dyn-pp"),
        "p" => Some("dyn-p"),
        "mp" => Some("dyn-mp"),
        "mf" => Some("dyn-mf"),
        "f" => Some("dyn-f"),
        "ff" => Some("dyn-ff"),
        "sfz" => Some("dyn-sfz"),
        _ => None,
    }
}

/// Extended `bekern+v2` dynamic level spellings (15 tokens: legacy 7 + 8 new).
fn v2_dyn_token_name(tag: &str) -> Option<&'static str> {
    if let Some(t) = dyn_token_name(tag) {
        return Some(t);
    }
    match tag {
        "ppp" => Some("dyn-ppp"),
        "fff" => Some("dyn-fff"),
        "fp" => Some("dyn-fp"),
        "sf" => Some("dyn-sf"),
        "sfp" => Some("dyn-sfp"),
        "fz" => Some("dyn-fz"),
        "rfz" => Some("dyn-rfz"),
        "sffz" => Some("dyn-sffz"),
        _ => None,
    }
}

/// Extended dynamic spellings for notation-as-written scoring (superset of
/// [`dyn_token_name`]; bekern stays on the closed 7-token subset).
fn notation_dyn_token_name(tag: &str) -> Option<String> {
    if let Some(t) = dyn_token_name(tag) {
        return Some(t.to_string());
    }
    match tag {
        "pppppp" | "ppppp" | "pppp" | "ppp" | "fff" | "ffff" | "fffff" | "ffffff" | "fp"
        | "ffp" | "sf" | "sp" | "spp" | "sff" | "sfp" | "sfpp" | "sfzp" | "sffz" | "fz" | "rf"
        | "rfz" | "pf" | "n" => Some(format!("dyn-{tag}")),
        _ => None,
    }
}

fn parse_direction(s: &str) -> DirEv {
    let offset = tag_text(s, "offset")
        .and_then(|v| v.trim().parse::<i64>().ok())
        .unwrap_or(0);
    let staff = tag_text(s, "staff")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&st| st >= 1);
    let placement_above = s
        .find('>')
        .is_some_and(|q| attr_value(&s[..=q], "placement").as_deref() == Some("above"));
    let has_metronome = !blocks_inclusive(s, "metronome").is_empty();
    let has_sound_tempo = blocks_inclusive(s, "sound").iter().any(|sb| {
        sb.find('>')
            .is_some_and(|q| attr_value(&sb[..=q], "tempo").is_some())
    });
    let has_tempo_marker = has_metronome || has_sound_tempo;
    if is_hidden_element(s) {
        return DirEv {
            has_tempo_marker,
            offset,
            staff,
            ..Default::default()
        };
    }
    let dir_types = blocks_inclusive(s, "direction-type");
    let visible_containers: Vec<&str> = if dir_types.is_empty() {
        vec![s]
    } else {
        dir_types
            .into_iter()
            .filter(|dt| !is_hidden_element(dt))
            .collect()
    };
    let mut dynamic = None;
    let mut v2_dynamic = None;
    let mut notation_dynamic = None;
    let mut v4_dynamic = None;
    let mut wedge = None;
    let mut full_hairpin = None;
    let mut ottava = None;
    let mut ottava_15 = None;
    let mut pedal = None;
    let mut navigation = Vec::new();
    let mut text_spans = Vec::new();
    let mut words_dir_span_idx: Option<usize> = None;
    let mut opening_above_tempo_eligible = false;
    let mut v4_directions: Vec<String> = Vec::new();
    let is_v4_dyn = |tok: &str| {
        matches!(
            tok,
            "dyn-pppp"
                | "dyn-ppppp"
                | "dyn-pppppp"
                | "dyn-ffff"
                | "dyn-fffff"
                | "dyn-ffffff"
                | "dyn-ffp"
                | "dyn-sp"
                | "dyn-spp"
                | "dyn-sff"
                | "dyn-rf"
                | "dyn-sfpp"
                | "dyn-sfzp"
                | "dyn-pf"
                | "dyn-n"
        )
    };
    for dt in &visible_containers {
        if dynamic.is_none() && v2_dynamic.is_none() && notation_dynamic.is_none() {
            for dd in blocks_inclusive(dt, "dynamics") {
                if is_hidden_element(dd) {
                    continue;
                }
                let open_end = dd.find('>').map(|q| q + 1).unwrap_or(dd.len());
                let mut inner = &dd[open_end..];
                while let Some(lt) = inner.find('<') {
                    inner = &inner[lt..];
                    if inner.starts_with("</dynamics>") {
                        break;
                    }
                    if inner.starts_with("</")
                        || inner.starts_with("<!--")
                        || inner.starts_with("<?")
                    {
                        match inner.find('>') {
                            Some(q) => {
                                inner = &inner[q + 1..];
                                continue;
                            }
                            None => break,
                        }
                    }
                    let name: String = inner[1..]
                        .chars()
                        .take_while(|c| !matches!(c, ' ' | '\t' | '\n' | '\r' | '/' | '>'))
                        .collect();
                    let Some(gt) = inner.find('>') else {
                        break;
                    };
                    let open_tag = &inner[..=gt];
                    let is_self_closing = open_tag.ends_with("/>");
                    let hidden = is_hidden_element(open_tag);
                    if name == "other-dynamics" {
                        let close_tag = "</other-dynamics>";
                        let next_inner = if is_self_closing {
                            &inner[gt + 1..]
                        } else if let Some(cpos) = inner[gt + 1..].find(close_tag) {
                            let raw_txt = &inner[gt + 1..gt + 1 + cpos];
                            if !hidden {
                                let txt = unescape_xml(raw_txt).trim().to_string();
                                if !txt.is_empty() {
                                    let low = txt.to_ascii_lowercase();
                                    let d = dyn_token_name(&low).map(str::to_string);
                                    let v2 = v2_dyn_token_name(&low).map(str::to_string);
                                    let nd = notation_dyn_token_name(&low);
                                    if d.is_some() || v2.is_some() || nd.is_some() {
                                        dynamic = d;
                                        v2_dynamic = v2;
                                        if let Some(ref ntok) = nd {
                                            if is_v4_dyn(ntok) {
                                                v4_dynamic = Some(ntok.clone());
                                            }
                                        }
                                        notation_dynamic = nd;
                                    } else {
                                        text_spans.push(("<dir>".to_string(), txt));
                                    }
                                }
                            }
                            &inner[gt + 1 + cpos + close_tag.len()..]
                        } else {
                            &inner[gt + 1..]
                        };
                        inner = next_inner;
                        if dynamic.is_some() || v2_dynamic.is_some() || notation_dynamic.is_some() {
                            break;
                        }
                        continue;
                    }
                    if !hidden && !name.is_empty() {
                        let d = dyn_token_name(&name).map(str::to_string);
                        let v2 = v2_dyn_token_name(&name).map(str::to_string);
                        let nd = notation_dyn_token_name(&name);
                        if d.is_some() || v2.is_some() || nd.is_some() {
                            dynamic = d;
                            v2_dynamic = v2;
                            if let Some(ref ntok) = nd {
                                if is_v4_dyn(ntok) {
                                    v4_dynamic = Some(ntok.clone());
                                }
                            }
                            notation_dynamic = nd;
                            break;
                        }
                    }
                    inner = &inner[gt + 1..];
                }
                if dynamic.is_some() || v2_dynamic.is_some() || notation_dynamic.is_some() {
                    break;
                }
            }
        }
        for wb in blocks_inclusive(dt, "wedge") {
            if is_hidden_element(wb) {
                continue;
            }
            let end = wb.find('>').map(|q| q + 1).unwrap_or(wb.len());
            let t = &wb[..end];
            let num = attr_value(t, "number")
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(1)
                .clamp(1, 3);
            match attr_value(t, "type").as_deref() {
                Some("crescendo") => {
                    wedge = Some("hairpin-cresc-start".to_string());
                    full_hairpin = Some(format!("hairpin-{num}-cresc"));
                }
                Some("diminuendo") => {
                    wedge = Some("hairpin-dim-start".to_string());
                    full_hairpin = Some(format!("hairpin-{num}-dim"));
                }
                Some("stop") => {
                    wedge = Some("hairpin-stop".to_string());
                    full_hairpin = Some(format!("hairpin-{num}-close"));
                }
                _ => {}
            }
            if attr_value(t, "niente").as_deref() == Some("yes")
                && !v4_directions.iter().any(|x| x == "hairpin-niente")
            {
                v4_directions.push("hairpin-niente".to_string());
            }
            match attr_value(t, "line-type").as_deref() {
                Some("dashed") if !v4_directions.iter().any(|x| x == "hairpin-dashed") => {
                    v4_directions.push("hairpin-dashed".to_string());
                }
                Some("dotted") if !v4_directions.iter().any(|x| x == "hairpin-dotted") => {
                    v4_directions.push("hairpin-dotted".to_string());
                }
                _ => {}
            }
        }
        for db in blocks_inclusive(dt, "dashes") {
            if is_hidden_element(db) {
                continue;
            }
            let end = db.find('>').map(|q| q + 1).unwrap_or(db.len());
            let t = &db[..end];
            match attr_value(t, "type").as_deref() {
                Some("start") => v4_directions.push("dashes-open".to_string()),
                Some("stop") => v4_directions.push("dashes-close".to_string()),
                _ => {}
            }
        }
        if blocks_inclusive(dt, "damp")
            .into_iter()
            .any(|b| !is_hidden_element(b))
        {
            v4_directions.push("perc-damp".to_string());
        }
        if blocks_inclusive(dt, "damp-all")
            .into_iter()
            .any(|b| !is_hidden_element(b))
        {
            v4_directions.push("perc-damp-all".to_string());
        }
        for ob in blocks_inclusive(dt, "octave-shift") {
            if is_hidden_element(ob) {
                continue;
            }
            let end = ob.find('>').map(|q| q + 1).unwrap_or(ob.len());
            let t = &ob[..end];
            let is_15 = attr_value(t, "size").as_deref() == Some("15");
            match attr_value(t, "type").as_deref() {
                Some("down") => {
                    if is_15 {
                        ottava_15 = Some("15ma-open".to_string());
                    } else {
                        ottava = Some("ottava-8va".to_string());
                    }
                }
                Some("up") => {
                    if is_15 {
                        ottava_15 = Some("15mb-open".to_string());
                    } else {
                        ottava = Some("ottava-8vb".to_string());
                    }
                }
                Some("stop") => {
                    if is_15 {
                        ottava_15 = Some("15-stop".to_string());
                    } else {
                        ottava = Some("ottava-stop".to_string());
                    }
                }
                _ => {}
            }
        }
        if pedal.is_none() {
            for pb in blocks_inclusive(dt, "pedal") {
                if is_hidden_element(pb) {
                    continue;
                }
                let end = pb.find('>').map(|q| q + 1).unwrap_or(pb.len());
                let t = &pb[..end];
                let ptype = attr_value(t, "type");
                let is_sost_type = matches!(ptype.as_deref(), Some("sost" | "sostenuto"));
                let is_sost = is_sost_type || attr_value(t, "sostenuto").as_deref() == Some("yes");
                let is_uc = attr_value(t, "soft").as_deref() == Some("yes");
                let is_start = ptype.as_deref() == Some("start");
                let is_stop = ptype.as_deref() == Some("stop");
                if is_sost_type {
                    pedal = Some("pedal-sost-open".to_string());
                } else if is_sost {
                    if is_start {
                        pedal = Some("pedal-sost-open".to_string());
                    } else if is_stop {
                        pedal = Some("pedal-sost-close".to_string());
                    }
                } else if is_uc {
                    if is_start {
                        pedal = Some("pedal-uc-open".to_string());
                    } else if is_stop {
                        pedal = Some("pedal-uc-close".to_string());
                    }
                } else {
                    let is_line_pedal = attr_value(t, "line").as_deref() == Some("yes")
                        && attr_value(t, "sign").as_deref() != Some("yes");
                    match ptype.as_deref() {
                        Some("start") => {
                            pedal = Some("pedal-start".to_string());
                            if is_line_pedal {
                                v4_directions.push("pedal-line-start".to_string());
                            }
                        }
                        Some("stop") => {
                            pedal = Some("pedal-stop".to_string());
                            if is_line_pedal {
                                v4_directions.push("pedal-line-stop".to_string());
                            }
                        }
                        Some("change") => {
                            pedal = Some("pedal-change".to_string());
                            if is_line_pedal {
                                v4_directions.push("pedal-line-change".to_string());
                            }
                        }
                        _ => {}
                    }
                }
                if pedal.is_some() {
                    break;
                }
            }
        }
        for sg in blocks_inclusive(dt, "segno") {
            if is_hidden_element(sg) {
                continue;
            }
            let oe = sg.find('>').unwrap_or(sg.len());
            let smufl = attr_value(&sg[..oe], "smufl")
                .unwrap_or_default()
                .to_ascii_lowercase();
            if (smufl.contains("double") || smufl == "segnoserpent2" || smufl == "segnoserpent1")
                && !v4_directions.iter().any(|n| n == "segno-double")
            {
                v4_directions.push("segno-double".to_string());
            }
            if !navigation.iter().any(|n| n == "Segno") {
                navigation.push("Segno".to_string());
            }
        }
        for cd in blocks_inclusive(dt, "coda") {
            if is_hidden_element(cd) {
                continue;
            }
            let oe = cd.find('>').unwrap_or(cd.len());
            let smufl = attr_value(&cd[..oe], "smufl")
                .unwrap_or_default()
                .to_ascii_lowercase();
            if (smufl.contains("double") || smufl.contains("square"))
                && !v4_directions.iter().any(|n| n == "coda-double")
            {
                v4_directions.push("coda-double".to_string());
            }
            if !navigation.iter().any(|n| n == "Coda") {
                navigation.push("Coda".to_string());
            }
        }
    }
    let has_tocoda = s.contains("tocoda=\"yes\"") || s.contains("tocoda=\"coda\"");
    let has_double_tocoda =
        s.contains("tocoda=\"double-coda\"") || s.contains("tocoda=\"coda-coda\"");
    if s.contains("dacapo=\"yes\"") && s.contains("fine=\"yes\"") {
        v4_directions.push("nav-dc-al-fine".to_string());
    } else if s.contains("dacapo=\"yes\"") && (has_tocoda || has_double_tocoda) {
        v4_directions.push("nav-dc-al-coda".to_string());
    } else if s.contains("dalsegno=\"yes\"") && s.contains("fine=\"yes\"") {
        v4_directions.push("nav-ds-al-fine".to_string());
    } else if s.contains("dalsegno=\"yes\"") && has_double_tocoda {
        v4_directions.push("nav-ds-al-double-coda".to_string());
    } else if s.contains("dalsegno=\"yes\"") && has_tocoda {
        v4_directions.push("nav-ds-al-coda".to_string());
    } else if has_double_tocoda {
        v4_directions.push("nav-to-double-coda".to_string());
    } else if has_tocoda {
        v4_directions.push("nav-to-coda".to_string());
    }
    if s.contains("dacapo=\"yes\"") {
        navigation.push("D.C.".to_string());
    }
    if s.contains("dalsegno=\"yes\"") {
        navigation.push("D.S.".to_string());
    }
    if s.contains("fine=\"yes\"")
        && !s.contains("dacapo=\"yes\"")
        && !s.contains("dalsegno=\"yes\"")
    {
        navigation.push("Fine".to_string());
    }
    let mut inst_change = None;
    let mut words_parts: Vec<String> = Vec::new();
    for dt in &visible_containers {
        for rb in blocks_inclusive(dt, "rehearsal") {
            if is_hidden_element(rb) {
                continue;
            }
            let open_end = rb.find('>').unwrap_or(rb.len());
            match attr_value(&rb[..open_end], "enclosure").as_deref() {
                Some("square" | "box" | "rectangle") => v4_directions.push("reh-box".to_string()),
                Some("circle") => v4_directions.push("reh-circle".to_string()),
                Some("bracket") => v4_directions.push("reh-bracket".to_string()),
                _ => {}
            }
            if let Some(reh) = tag_text(rb, "rehearsal") {
                if !reh.is_empty() {
                    text_spans.push(("<reh>".to_string(), reh));
                }
            }
        }
        for hp in blocks_inclusive(dt, "harp-pedals") {
            if is_hidden_element(hp) {
                continue;
            }
            let mut pedals = ['n'; 7]; // D, C, B, E, F, G, A
            let mut any_pt = false;
            for pt in blocks_inclusive(hp, "pedal-tuning") {
                let Some(step) = tag_text(pt, "pedal-step").and_then(|v| v.chars().next()) else {
                    continue;
                };
                let alter = tag_text(pt, "pedal-alter")
                    .and_then(|v| v.trim().parse::<i32>().ok())
                    .unwrap_or(0);
                let ch = match alter {
                    -1 => 'b',
                    1 => '#',
                    _ => 'n',
                };
                let slot = match step.to_ascii_uppercase() {
                    'D' => Some(0),
                    'C' => Some(1),
                    'B' => Some(2),
                    'E' => Some(3),
                    'F' => Some(4),
                    'G' => Some(5),
                    'A' => Some(6),
                    _ => None,
                };
                if let Some(idx) = slot {
                    pedals[idx] = ch;
                    any_pt = true;
                }
            }
            if any_pt {
                let spec: String = pedals.iter().collect();
                text_spans.push(("<harp-pedal>".to_string(), spec));
            }
        }
        for pv in blocks_inclusive(dt, "principal-voice") {
            if is_hidden_element(pv) {
                continue;
            }
            let oe = pv.find('>').unwrap_or(pv.len());
            let ot = &pv[..oe];
            if attr_value(ot, "type").as_deref() == Some("stop") {
                v4_directions.push("pvoice-stop".to_string());
            } else {
                let tok = match attr_value(ot, "symbol").as_deref() {
                    Some("Hauptstimme") => "pvoice-H",
                    Some("Nebenstimme") => "pvoice-N",
                    _ => "pvoice-plain",
                };
                v4_directions.push(tok.to_string());
            }
        }
        for br in blocks_inclusive(dt, "bracket") {
            if is_hidden_element(br) {
                continue;
            }
            let oe = br.find('>').unwrap_or(br.len());
            let ot = &br[..oe];
            let btype = attr_value(ot, "type");
            let lend = attr_value(ot, "line-end");
            let tok = match (btype.as_deref(), lend.as_deref()) {
                (Some("start"), Some("up")) => Some("bracket-open-up"),
                (Some("start"), Some("down") | None) => Some("bracket-open-down"),
                (Some("stop"), Some("up")) => Some("bracket-close-up"),
                (Some("stop"), Some("down") | None) => Some("bracket-close-down"),
                _ => None,
            };
            if let Some(t) = tok {
                v4_directions.push(t.to_string());
            }
        }
        for mb in blocks_inclusive(dt, "metronome") {
            if is_hidden_element(mb) {
                continue;
            }
            if let (Some(bu), Some(pm)) = (tag_text(mb, "beat-unit"), tag_text(mb, "per-minute")) {
                let dots = ".".repeat(blocks_inclusive(mb, "beat-unit-dot").len());
                text_spans.push(("<tempo>".to_string(), format!("{bu}{dots}={pm}")));
            } else if mb.contains("<metronome-note") {
                let mut eq_toks: Vec<String> = Vec::new();
                let mut scan = mb;
                while let Some(pos) = scan.find('<') {
                    scan = &scan[pos..];
                    if scan.starts_with("<metronome-note") {
                        if let Some(cend) = scan.find("</metronome-note>") {
                            let nb = &scan[..cend + "</metronome-note>".len()];
                            if nb.contains("<metronome-tuplet") && nb.contains("type=\"start\"") {
                                eq_toks.push("tup-open".to_string());
                            }
                            if let Some(mt) = tag_text(nb, "metronome-type") {
                                if !mt.is_empty() {
                                    eq_toks.push(mt);
                                }
                            }
                            for _ in 0..blocks_inclusive(nb, "metronome-dot").len() {
                                eq_toks.push("dot".to_string());
                            }
                            if nb.contains("<metronome-tuplet") && nb.contains("type=\"stop\"") {
                                eq_toks.push("tup-close".to_string());
                            }
                            scan = &scan[cend + "</metronome-note>".len()..];
                            continue;
                        }
                    } else if scan.starts_with("<metronome-relation") {
                        if let Some(cend) = scan.find("</metronome-relation>") {
                            let rb = &scan[..cend + "</metronome-relation>".len()];
                            if let Some(rel) = tag_text(rb, "metronome-relation") {
                                match rel.trim() {
                                    "equals" => eq_toks.push("eq-equals".to_string()),
                                    "approx" | "approximately" => {
                                        eq_toks.push("eq-approx".to_string())
                                    }
                                    _ => {}
                                }
                            }
                            scan = &scan[cend + "</metronome-relation>".len()..];
                            continue;
                        }
                    }
                    match scan.find('>') {
                        Some(q) => scan = &scan[q + 1..],
                        None => break,
                    }
                }
                if !eq_toks.is_empty() {
                    text_spans.push(("<tempo-eq>".to_string(), eq_toks.join(" ")));
                }
            }
        }
        for odb in blocks_inclusive(dt, "other-direction") {
            if let Some(od) = tag_text(odb, "other-direction") {
                if od.trim().eq_ignore_ascii_case("inst-change") {
                    inst_change = Some("inst-change".to_string());
                }
            }
        }
        for wb in blocks_inclusive(dt, "words") {
            if is_hidden_element(wb) {
                continue;
            }
            if let Some(w) = tag_text(wb, "words") {
                let wt = w.trim();
                if !wt.is_empty() {
                    words_parts.push(wt.to_string());
                }
            }
        }
    }
    if !words_parts.is_empty() {
        let has_metronome = !blocks_inclusive(s, "metronome").is_empty();
        let combined = words_parts.join(" ");
        let wt = combined.as_str();
        let wl = wt.to_ascii_lowercase();
        if wl == "d.c. al fine" || wl == "da capo al fine" {
            if !navigation.iter().any(|n| n == "D.C.") {
                navigation.push("D.C.".to_string());
            }
            if !v4_directions.iter().any(|n| n == "nav-dc-al-fine") {
                v4_directions.push("nav-dc-al-fine".to_string());
            }
        } else if wl == "d.c. al coda" || wl == "da capo al coda" {
            if !navigation.iter().any(|n| n == "D.C.") {
                navigation.push("D.C.".to_string());
            }
            if !v4_directions.iter().any(|n| n == "nav-dc-al-coda") {
                v4_directions.push("nav-dc-al-coda".to_string());
            }
        } else if wl == "d.s.s. al fine" || wl == "dal segno segno al fine" {
            if !navigation.iter().any(|n| n == "D.S.") {
                navigation.push("D.S.".to_string());
            }
            v4_directions.retain(|n| n != "nav-ds-al-fine");
            if !v4_directions.iter().any(|n| n == "nav-dss-al-fine") {
                v4_directions.push("nav-dss-al-fine".to_string());
            }
        } else if wl == "d.s.s. al coda" || wl == "dal segno segno al coda" {
            if !navigation.iter().any(|n| n == "D.S.") {
                navigation.push("D.S.".to_string());
            }
            v4_directions.retain(|n| n != "nav-ds-al-coda");
            if !v4_directions.iter().any(|n| n == "nav-dss-al-coda") {
                v4_directions.push("nav-dss-al-coda".to_string());
            }
        } else if wl == "d.s. al double coda"
            || wl == "dal segno al double coda"
            || wl == "d.s. al coda coda"
            || wl == "dal segno al coda coda"
        {
            if !navigation.iter().any(|n| n == "D.S.") {
                navigation.push("D.S.".to_string());
            }
            v4_directions.retain(|n| n != "nav-ds-al-coda");
            if !v4_directions.iter().any(|n| n == "nav-ds-al-double-coda") {
                v4_directions.push("nav-ds-al-double-coda".to_string());
            }
        } else if wl == "d.s. al fine" || wl == "dal segno al fine" {
            if !navigation.iter().any(|n| n == "D.S.") {
                navigation.push("D.S.".to_string());
            }
            if !v4_directions.iter().any(|n| n == "nav-ds-al-fine")
                && !v4_directions.iter().any(|n| n == "nav-dss-al-fine")
            {
                v4_directions.push("nav-ds-al-fine".to_string());
            }
        } else if wl == "d.s. al coda" || wl == "dal segno al coda" {
            if !navigation.iter().any(|n| n == "D.S.") {
                navigation.push("D.S.".to_string());
            }
            if !v4_directions.iter().any(|n| n == "nav-ds-al-coda")
                && !v4_directions.iter().any(|n| n == "nav-dss-al-coda")
                && !v4_directions.iter().any(|n| n == "nav-ds-al-double-coda")
            {
                v4_directions.push("nav-ds-al-coda".to_string());
            }
        } else if wl == "to double coda" || wl == "to coda coda" {
            v4_directions.retain(|n| n != "nav-to-coda");
            if !v4_directions.iter().any(|n| n == "nav-to-double-coda") {
                v4_directions.push("nav-to-double-coda".to_string());
            }
            text_spans.push(("<dir>".to_string(), wt.to_string()));
        } else if wl == "to coda" {
            if !v4_directions.iter().any(|n| n == "nav-to-coda")
                && !v4_directions.iter().any(|n| n == "nav-to-double-coda")
            {
                v4_directions.push("nav-to-coda".to_string());
            }
            text_spans.push(("<dir>".to_string(), wt.to_string()));
        } else if wt == "D.C." || wl.starts_with("d.c.") || wl == "da capo" {
            if !navigation.iter().any(|n| n == "D.C.") {
                navigation.push("D.C.".to_string());
            }
        } else if wt == "D.S." || wl.starts_with("d.s.") || wl == "dal segno" {
            if !navigation.iter().any(|n| n == "D.S.") {
                navigation.push("D.S.".to_string());
            }
        } else if wt == "Fine" || wl == "fine" {
            if !navigation.iter().any(|n| n == "Fine") {
                navigation.push("Fine".to_string());
            }
        } else if wl == "swing" && !has_metronome {
            v4_directions.push("feel-swing".to_string());
        } else if wl == "straight" {
            v4_directions.push("feel-straight".to_string());
        } else if wl == "double time" || wl == "double-time" {
            v4_directions.push("feel-double-time".to_string());
        } else if wl == "half time" || wl == "half-time" {
            v4_directions.push("feel-half-time".to_string());
        } else if wl == "inst-change" || wl.starts_with("muta in ") {
            inst_change = Some(wt.to_string());
        } else if let Some(rest_inst) = wl
            .strip_prefix("mut. in ")
            .or_else(|| wl.strip_prefix("change to "))
            .or_else(|| wl.strip_prefix("switch to "))
            .or_else(|| wl.strip_prefix("take "))
            .or_else(|| wl.strip_prefix("to "))
        {
            if crate::instrument::match_instrument(rest_inst).is_some() {
                inst_change = Some(wt.to_string());
            }
            text_spans.push(("<dir>".to_string(), wt.to_string()));
        } else if !wt.is_empty() {
            let is_above = s
                .find('>')
                .is_some_and(|q| attr_value(&s[..=q], "placement").as_deref() == Some("above"));
            let first_w = wl.split_whitespace().next().unwrap_or("");
            let wl_nodot = wl.trim_end_matches('.');
            let is_non_tempo_dir = matches!(
                first_w,
                "cresc."
                    | "cresc"
                    | "dim."
                    | "dim"
                    | "dolce"
                    | "poco"
                    | "espr."
                    | "espressivo"
                    | "legato"
                    | "marcato"
                    | "marc."
                    | "sotto"
                    | "sempre"
                    | "molto"
                    | "8va"
                    | "8vb"
                    | "15ma"
                    | "15mb"
                    | "loco"
                    | "pizz."
                    | "pizz"
                    | "pizzicato"
                    | "arco"
                    | "solo"
                    | "tutti"
                    | "div."
                    | "div"
                    | "divisi"
                    | "unis."
                    | "unis"
                    | "unisono"
                    | "sim."
                    | "simile"
                    | "stacc."
                    | "staccato"
                    | "ten."
                    | "tenuto"
                    | "senza"
                    | "col"
                    | "sul"
                    | "a"
                    | "a2"
                    | "a3"
                    | "a4"
                    | "muted"
                    | "open"
                    | "sord."
                    | "sordino"
                    | "harm."
                    | "gliss."
                    | "trem."
                    | "tacet"
                    | "bis"
                    | "ossia"
                    | "cue"
                    | "v.s."
                    | "opt."
                    | "ped."
                    | "ped"
                    | "mute"
                    | "plunger"
                    | "bucket"
                    | "vibrato"
                    | "morendo"
                    | "perdendosi"
                    | "smorzando"
                    | "2x"
                    | "3x"
                    | "4x"
                    | "x2"
                    | "x3"
                    | "x4"
            ) || matches!(
                wl_nodot,
                "a 2"
                    | "a 3"
                    | "a 4"
                    | "con sord"
                    | "senza sord"
                    | "con sordino"
                    | "con sordini"
                    | "senza sordino"
                    | "con ped"
                    | "con pedale"
                    | "col legno"
                    | "sul pont"
                    | "sul ponticello"
                    | "sul tasto"
                    | "bell up"
                    | "straight mute"
                    | "cup mute"
                    | "harmon mute"
                    | "non vib"
                    | "senza vib"
                    | "1st time"
                    | "2nd time"
            );
            let has_tempo_word = wl.split_whitespace().any(|w| {
                let cw = w.trim_matches(|c: char| {
                    matches!(c, ',' | ';' | ':' | '(' | ')' | '[' | ']' | '.')
                });
                matches!(
                    cw,
                    "allegro"
                        | "andante"
                        | "adagio"
                        | "largo"
                        | "larghetto"
                        | "presto"
                        | "prestissimo"
                        | "moderato"
                        | "vivace"
                        | "vivo"
                        | "lento"
                        | "allegretto"
                        | "andantino"
                        | "grave"
                        | "maestoso"
                        | "rubato"
                        | "mosso"
                        | "animato"
                        | "sostenuto"
                        | "tranquillo"
                        | "pesante"
                        | "cantabile"
                        | "grazioso"
                        | "deciso"
                        | "giocoso"
                        | "risoluto"
                        | "nobilmente"
                        | "grandioso"
                        | "langsam"
                        | "massig"
                        | "mäßig"
                        | "mässig"
                        | "bewegt"
                        | "ruhig"
                        | "lebhaft"
                        | "schnell"
                        | "rasch"
                        | "munter"
                        | "getragen"
                        | "lent"
                        | "modere"
                        | "modéré"
                        | "anime"
                        | "animé"
                        | "vite"
                        | "lentement"
                        | "vif"
                        | "calme"
                        | "rit"
                        | "ritard"
                        | "ritardando"
                        | "rall"
                        | "rallentando"
                        | "accel"
                        | "accelerando"
                        | "ritenuto"
                        | "allargando"
                        | "stringendo"
                )
            });
            let has_met_glyph = wt.chars().any(|ch| {
                matches!(
                    ch,
                    '\u{2669}'
                        | '\u{266A}'
                        | '\u{1D15D}'..='\u{1D161}'
                        | '\u{ECA0}'..='\u{ECFF}'
                )
            });
            let is_tempo = has_metronome
                || (s.contains("<sound") && s.contains("tempo="))
                || has_met_glyph
                || has_tempo_word
                || matches!(
                    wl_nodot,
                    "tempo di marcia"
                        | "tempo i"
                        | "tempo ii"
                        | "tempo 1"
                        | "tempo 2"
                        | "tempo primo"
                        | "1° tempo"
                        | "a tempo"
                        | "in tempo"
                        | "alla breve"
                        | "l'istesso tempo"
                        | "con moto"
                        | "con brio"
                        | "con fuoco"
                        | "con spirito"
                        | "più mosso"
                        | "piu mosso"
                        | "meno mosso"
                        | "med. jazz"
                        | "medium jazz"
                        | "medium swing"
                        | "med. swing"
                        | "bright swing"
                        | "slow blues"
                        | "medium-up"
                        | "up-tempo"
                        | "laid-back"
                        | "molto tranquillo"
                );
            let tag = if is_tempo { "<tempo>" } else { "<dir>" };
            if tag == "<dir>" {
                words_dir_span_idx = Some(text_spans.len());
                opening_above_tempo_eligible = is_above && !is_non_tempo_dir;
            }
            text_spans.push((tag.to_string(), wt.to_string()));
        }
    }
    DirEv {
        dynamic,
        v2_dynamic,
        notation_dynamic,
        wedge,
        ottava,
        full_hairpin,
        ottava_15,
        pedal,
        navigation,
        inst_change,
        text_spans,
        v4_dynamic,
        v4_directions,
        offset,
        staff,
        placement_above,
        has_tempo_marker,
        words_dir_span_idx,
        opening_above_tempo_eligible,
    }
}

fn parse_barline(open_tag: &str, body: &str) -> BarEv {
    let left = open_tag.contains("location=\"left\"");
    let middle = open_tag.contains("location=\"middle\"");
    let style = tag_text(body, "bar-style");
    let mut repeat_fwd = false;
    let mut repeat_bwd = false;
    let mut repeat_both = false;
    let mut repeat_times: Option<u32> = None;
    let mut rpos = 0;
    while let Some(p) = body[rpos..].find("<repeat") {
        let tag = &body[rpos + p..];
        let end = tag.find('>').map(|q| q + 1).unwrap_or(tag.len());
        let t = &tag[..end];
        if t.contains("direction=\"forward\"") {
            repeat_fwd = true;
        }
        if t.contains("direction=\"backward\"") {
            repeat_bwd = true;
        }
        if t.contains("direction=\"both\"") {
            repeat_both = true;
        }
        if let Some(tm) = attr_value(t, "times").and_then(|v| v.parse::<u32>().ok()) {
            if tm > 0 {
                repeat_times = Some(tm);
            }
        }
        rpos += p + end;
    }
    let repeat = if repeat_both || (repeat_fwd && repeat_bwd) {
        Some("both".to_string())
    } else if repeat_bwd {
        Some("backward".to_string())
    } else if repeat_fwd {
        Some("forward".to_string())
    } else {
        None
    };
    let mut volta = None;
    let mut volta_stop = None;
    for eb in blocks_inclusive(body, "ending") {
        let open_end = eb.find('>').unwrap_or(eb.len());
        let t = &eb[..open_end];
        match attr_value(t, "type").as_deref() {
            Some("start") => {
                if let Some(num) = attr_value(t, "number") {
                    let clean: String = num.chars().filter(|c| !c.is_whitespace()).collect();
                    if !clean.is_empty() {
                        volta = Some(format!("volta-{clean}"));
                    }
                }
            }
            Some("stop") => volta_stop = Some("stop"),
            Some("discontinue") => volta_stop = Some("discontinue"),
            _ => {}
        }
    }
    let mut navigation = Vec::new();
    if blocks_inclusive(body, "segno")
        .into_iter()
        .any(|b| !is_hidden_element(b))
    {
        navigation.push("Segno".to_string());
    }
    if blocks_inclusive(body, "coda")
        .into_iter()
        .any(|b| !is_hidden_element(b))
    {
        navigation.push("Coda".to_string());
    }
    BarEv {
        left,
        middle,
        style,
        repeat,
        repeat_times,
        volta,
        volta_stop,
        navigation,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        bekern_events, page_breaks, parse_attributes, score_input_from_musicxml,
        score_inputs_by_page, split_measures, staff_headers, staff_headers_at_measure,
        system_breaks, SystemSpan,
    };
    use crate::SCORE_DIVISIONS;

    const TIED: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note default-x="109.89"><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><tie type="start"/></note>
</measure>
<measure number="2">
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><tie type="stop"/></note>
<note><pitch><step>D</step><alter>1</alter><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
<note><rest/><duration>4</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn import_merges_ties_and_keeps_rests() {
        let input = score_input_from_musicxml(TIED).expect("import parses");
        // House grid, not the file's divisions=4: beats are unaffected.
        assert_eq!(input.divisions, SCORE_DIVISIONS);
        assert_eq!(input.parts.len(), 1);
        let notes = &input.parts[0].notes;
        assert_eq!(notes.len(), 3);
        // Measure 1 holds one quarter of 4/4 (a pickup-length bar), so
        // measure 2 starts on the nominal grid at 4.0 beats. The tie merge
        // (dur 2.0) and the kept rest are unaffected by the snap.
        assert_eq!(notes[0].pitch.as_deref(), Some("C4"));
        assert_eq!((notes[0].onset, notes[0].dur), (0.0, 2.0));
        assert_eq!(notes[1].pitch.as_deref(), Some("D#4"));
        assert_eq!((notes[1].onset, notes[1].dur), (5.0, 1.0));
        assert!(notes[2].rest);
        assert_eq!((notes[2].onset, notes[2].dur), (6.0, 1.0));
    }

    const PAGED: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>
</measure>
<measure number="2">
<print new-page="yes" page-number="2"/>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    const PICKUP: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>
</measure>
<measure number="2">
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    const EVENTS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list>
<score-part id="P1"><part-name>Voice</part-name></score-part>
<score-part id="P2"><part-name>Bass</part-name></score-part>
</part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>32</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>16</duration><voice>1</voice></note>
</measure>
<measure number="2">
<note><pitch><step>D</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice></note>
<note><grace/><pitch><step>D</step><octave>5</octave></pitch><voice>1</voice></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice></note>
<note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice></note>
<note><pitch><step>F</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice></note>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice></note>
</measure>
<measure number="3">
<attributes><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>A</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice></note>
<note><pitch><step>B</step><octave>4</octave></pitch><duration>32</duration><voice>1</voice></note>
</measure>
<measure number="4">
<attributes><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>128</duration><voice>1</voice></note>
<backup><duration>128</duration></backup>
<note><pitch><step>A</step><octave>3</octave></pitch><duration>64</duration><voice>2</voice><staff>1</staff></note>
<note><pitch><step>G</step><octave>3</octave></pitch><duration>64</duration><voice>2</voice><staff>1</staff></note>
</measure>
</part>
<part id="P2">
<measure number="1">
<attributes><divisions>32</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>3</octave></pitch><duration>32</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    // Cross-staff unison ties (ds0462 shape): staff 1 and staff 2 tie
    // the same pitch with overlapping chains. Voice-only tie/cursor
    // maps collide them; staff-qualified maps merge each chain
    // independently.
    const CROSS_STAFF_TIES: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><staves>2</staves><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff><tie type="start"/></note>
<backup><duration>16</duration></backup>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>2</staff><tie type="start"/></note>
</measure>
<measure number="2">
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff><tie type="stop"/></note>
<backup><duration>16</duration></backup>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>2</staff><tie type="stop"/></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn cross_staff_unison_ties_merge_independently() {
        let input = score_input_from_musicxml(CROSS_STAFF_TIES).expect("import parses");
        let mut got: Vec<(String, f64, f64)> = input.parts[0]
            .notes
            .iter()
            .filter(|n| !n.rest)
            .map(|n| (n.pitch.clone().unwrap(), n.onset, n.dur))
            .collect();
        got.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(a.2.total_cmp(&b.2))
        });
        assert_eq!(
            got,
            vec![("C4".to_string(), 0.0, 2.0), ("C4".to_string(), 0.0, 2.0),]
        );
    }

    #[test]
    fn score_events_mirror_the_reference_event_model() {
        use super::{score_events, ScoreEvent};
        let ev = score_events(EVENTS).expect("events parse");
        // Sorted by (measure, onset, midi, …); grace note absent.
        // Staff indices are 0-based, matching the reference scorer
        // (document-global staff base plus staff minus one).
        let want = vec![
            ScoreEvent {
                measure: 1,
                onset: 0.0,
                midi: 48,
                dur: 1.0,
                staff: 1,
                step: 'C',
                alter: 0,
            },
            ScoreEvent {
                measure: 1,
                onset: 0.0,
                midi: 60,
                dur: 0.5,
                staff: 0,
                step: 'C',
                alter: 0,
            },
            ScoreEvent {
                measure: 2,
                onset: 0.0,
                midi: 62,
                dur: 1.0,
                staff: 0,
                step: 'D',
                alter: 0,
            },
            ScoreEvent {
                measure: 2,
                onset: 1.0,
                midi: 64,
                dur: 1.0,
                staff: 0,
                step: 'E',
                alter: 0,
            },
            ScoreEvent {
                measure: 2,
                onset: 1.0,
                midi: 67,
                dur: 1.0,
                staff: 0,
                step: 'G',
                alter: 0,
            },
            ScoreEvent {
                measure: 2,
                onset: 1.0,
                midi: 74,
                dur: 0.0,
                staff: 0,
                step: 'D',
                alter: 0,
            },
            ScoreEvent {
                measure: 2,
                onset: 2.0,
                midi: 65,
                dur: 1.0,
                staff: 0,
                step: 'F',
                alter: 0,
            },
            ScoreEvent {
                measure: 2,
                onset: 3.0,
                midi: 67,
                dur: 1.0,
                staff: 0,
                step: 'G',
                alter: 0,
            },
            ScoreEvent {
                measure: 3,
                onset: 0.0,
                midi: 69,
                dur: 1.0,
                staff: 0,
                step: 'A',
                alter: 0,
            },
            ScoreEvent {
                measure: 3,
                onset: 1.0,
                midi: 71,
                dur: 1.0,
                staff: 0,
                step: 'B',
                alter: 0,
            },
            ScoreEvent {
                measure: 4,
                onset: 0.0,
                midi: 57,
                dur: 2.0,
                staff: 0,
                step: 'A',
                alter: 0,
            },
            ScoreEvent {
                measure: 4,
                onset: 0.0,
                midi: 72,
                dur: 4.0,
                staff: 0,
                step: 'C',
                alter: 0,
            },
            ScoreEvent {
                measure: 4,
                onset: 2.0,
                midi: 55,
                dur: 2.0,
                staff: 0,
                step: 'G',
                alter: 0,
            },
        ];
        assert_eq!(ev, want);
    }

    // Notation-as-written fixture: B-sharp (NOT C), a second voice, a
    // rest, a triplet span, a staccato mark and a slur pair. The
    // notation scorer must price the page as engraved: B#4 (midi 60)
    // is a different event from C4 (midi 60).
    const NOTATION: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><staves>2</staves><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>B</step><alter>1</alter><octave>3</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff><notations><articulations><staccato/></articulations></notations></note>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
<note><rest/><duration>4</duration><voice>1</voice><staff>1</staff></note>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="start" number="1"/><slur type="start" number="1"/></notations></note>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff><time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification><notations><tuplet type="stop" number="1"/><slur type="stop" number="1"/></notations></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn notation_events_preserve_spelling_voice_and_marks() {
        use super::notation_events;
        let ev = notation_events(NOTATION).expect("notation events parse");
        // B#3 (midi 60) keeps step B / alter +1: never normalized to C.
        let bsharp = ev
            .iter()
            .find(|e| e.midi == 60 && !e.rest)
            .expect("B# event present");
        assert_eq!((bsharp.step, bsharp.alter, bsharp.octave), ('B', 1, 3));
        // Second voice on staff 2 keeps its voice number.
        assert!(ev.iter().any(|e| e.voice == 2 && e.staff == 1));
        // The rest is emitted with its duration.
        let rest = ev.iter().find(|e| e.rest).expect("rest present");
        assert_eq!((rest.dur, rest.voice), (1.0, 1));
        // Both triplet notes carry the tuplet flag.
        assert_eq!(ev.iter().filter(|e| e.tuplet).count(), 2);
        // Staccato rides on the B#, slur spans D-E.
        assert_eq!(bsharp.articulations, vec!["stacc".to_string()]);
        let d = ev.iter().find(|e| e.midi == 62).expect("D present");
        let e = ev.iter().find(|e| e.midi == 64).expect("E present");
        assert!(d.slur_start && !d.slur_stop);
        assert!(e.slur_stop && !e.slur_start);
    }

    #[test]
    fn notation_events_extract_dynamics_and_hairpins_including_trailing() {
        use super::notation_events;
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<direction><direction-type><dynamics><mf/></dynamics></direction-type></direction>
<direction><direction-type><wedge type="crescendo"/></direction-type></direction>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
<direction><direction-type><dynamics><ppp/></dynamics></direction-type></direction>
<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
<direction><direction-type><wedge type="stop"/></direction-type></direction>
</measure>
</part>
</score-partwise>"#;
        let ev = notation_events(xml).expect("notation events parse");
        assert_eq!(ev.len(), 3);
        let c4 = ev.iter().find(|e| e.step == 'C').expect("C4");
        let e4 = ev.iter().find(|e| e.step == 'E').expect("E4 chord tone");
        let g4 = ev.iter().find(|e| e.step == 'G').expect("G4");
        assert_eq!(c4.dynamics, vec!["dyn-mf".to_string()]);
        assert_eq!(c4.hairpins, vec!["hairpin-cresc-start".to_string()]);
        // Chord tone never steals directions.
        assert!(e4.dynamics.is_empty() && e4.hairpins.is_empty());
        // Extended dynamic + trailing wedge stop retro-stamped onto last plain event.
        assert_eq!(g4.dynamics, vec!["dyn-ppp".to_string()]);
        assert_eq!(g4.hairpins, vec!["hairpin-stop".to_string()]);
    }

    #[test]
    fn notation_events_flag_grace_notes_distinct_from_normal() {
        use super::notation_events;
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><grace/><pitch><step>D</step><octave>5</octave></pitch><voice>1</voice><type>eighth</type></note>
<note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;
        let ev = notation_events(xml).expect("notation events parse");
        assert_eq!(ev.len(), 2);
        let grace = ev.iter().find(|e| e.grace).expect("grace note present");
        let normal = ev.iter().find(|e| !e.grace).expect("normal note present");
        assert_eq!(
            (grace.step, grace.octave, grace.onset, grace.dur),
            ('D', 5, 0.0, 0.0)
        );
        assert_eq!(
            (normal.step, normal.octave, normal.onset, normal.dur),
            ('C', 5, 0.0, 1.0)
        );
    }

    #[test]
    fn measure_staff_headers_capture_midstream_clef_key_time_changes() {
        use super::{measure_staff_headers, MeasureStaffHeader};
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions><staves>2</staves><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
</measure>
<measure number="2">
<attributes><clef number="1"><sign>G</sign><line>2</line></clef></attributes>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
</measure>
<measure number="3">
<attributes><clef number="2"><sign>G</sign><line>2</line></clef></attributes>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
</measure>
<measure number="4">
<attributes><key><fifths>-2</fifths></key><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
</measure>
</part>
</score-partwise>"#;
        let got = measure_staff_headers(xml).expect("measure headers parse");
        assert_eq!(
            got,
            vec![
                MeasureStaffHeader {
                    measure: 1,
                    staff: 0,
                    clef_sign: 'G',
                    clef_line: 2,
                    key_fifths: 0,
                    beats: 4,
                    beat_type: 4,
                },
                MeasureStaffHeader {
                    measure: 1,
                    staff: 1,
                    clef_sign: 'F',
                    clef_line: 4,
                    key_fifths: 0,
                    beats: 4,
                    beat_type: 4,
                },
                // Measure 2 had a redundant G/2 on staff 1: no transition emitted.
                // Measure 3 changed only staff 2 (index 1) from F/4 to G/2.
                MeasureStaffHeader {
                    measure: 3,
                    staff: 1,
                    clef_sign: 'G',
                    clef_line: 2,
                    key_fifths: 0,
                    beats: 4,
                    beat_type: 4,
                },
                // Measure 4 changed key + time for both staves of the part.
                MeasureStaffHeader {
                    measure: 4,
                    staff: 0,
                    clef_sign: 'G',
                    clef_line: 2,
                    key_fifths: -2,
                    beats: 3,
                    beat_type: 4,
                },
                MeasureStaffHeader {
                    measure: 4,
                    staff: 1,
                    clef_sign: 'G',
                    clef_line: 2,
                    key_fifths: -2,
                    beats: 3,
                    beat_type: 4,
                },
            ]
        );
    }

    #[test]
    fn import_snaps_measures_to_the_nominal_grid() {
        // Measure 1 is a half-beat pickup: measure 2 must start on the
        // nominal grid (4.0 beats), not at the running cursor (0.5).
        let input = score_input_from_musicxml(PICKUP).expect("import parses");
        let notes = &input.parts[0].notes;
        assert_eq!(notes.len(), 3);
        assert_eq!((notes[0].onset, notes[0].dur), (0.0, 0.5));
        assert_eq!((notes[1].onset, notes[1].dur), (4.0, 1.0));
        assert_eq!((notes[2].onset, notes[2].dur), (5.0, 1.0));
    }

    #[test]
    fn import_multipart_pickup_beats_takes_max() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Flute</part-name></score-part>
    <score-part id="P2"><part-name>Oboe</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="1">
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let input = score_input_from_musicxml(xml).expect("multipart pickup parses");
        let m1_ext = input
            .measure_attrs
            .iter()
            .find(|m| m.measure == 1)
            .and_then(|m| m.full.as_deref())
            .expect("measure 1 full attrs");
        assert!(m1_ext.pickup);
        assert_eq!(m1_ext.pickup_beats, Some(2.0));
    }

    #[test]
    fn import_emits_house_grid_divisions() {
        // Beats are grid-independent; the emitted tick grid must be the
        // house 480 so SER tick symbols compare with mapper output
        // (boxnote-mapper also emits 480), whatever the file used.
        let input = score_input_from_musicxml(TIED).expect("import parses");
        assert_eq!(input.divisions, 480);
        assert_eq!(
            (input.parts[0].notes[0].onset, input.parts[0].notes[0].dur),
            (0.0, 2.0)
        );
        let pages = score_inputs_by_page(PAGED).expect("import parses");
        assert!(pages.iter().all(|p| p.input.divisions == 480));
    }

    #[test]
    fn import_splits_pages_at_page_breaks() {
        let pages = score_inputs_by_page(PAGED).expect("import parses");
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].page, 1);
        assert_eq!(pages[0].input.parts[0].notes.len(), 1);
        assert_eq!(
            pages[0].input.parts[0].notes[0].pitch.as_deref(),
            Some("E4")
        );
        assert_eq!(pages[1].page, 2);
        assert_eq!(
            pages[1].input.parts[0].notes[0].pitch.as_deref(),
            Some("G4")
        );
        // Whole-score import ignores page structure.
        let whole = score_input_from_musicxml(PAGED).expect("import parses");
        assert_eq!(whole.parts[0].notes.len(), 2);
    }

    const CHORD_BACKUP: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>4</divisions></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
<note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
<backup><duration>4</duration></backup>
<note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>5</voice></note>
</measure>
</part>
</score-partwise>"#;

    /// MuseScore real-world header: `<print>` carries nested layout tags
    /// (`system-layout`, `measure-layout`) before `<attributes>`, and the
    /// score uses divisions=6. The nested print content must not swallow
    /// the attributes: duration 24 ticks at divisions 6 is 4.0 beats, not
    /// 24/480 = 0.05 (sample01 refs came out 80x too small this way).
    const PRINT_HEADER_DIV6: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1" width="178.5">
<print>
<system-layout><system-margins><left-margin>115.34</left-margin><right-margin>0</right-margin></system-margins>
<top-system-distance>434.17</top-system-distance></system-layout>
<measure-layout><measure-distance>30</measure-distance></measure-layout>
</print>
<attributes><divisions>6</divisions><key><fifths>0</fifths></key><time><beats>2</beats><beat-type>2</beat-type></time></attributes>
<direction placement="above"><direction-type><words>Lento non troppo.</words></direction-type><sound tempo="108"/></direction>
<note><rest measure="yes"/><duration>24</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn import_reads_divisions_after_print_header() {
        let input = score_input_from_musicxml(PRINT_HEADER_DIV6).expect("import parses");
        assert_eq!(input.parts.len(), 1);
        let notes = &input.parts[0].notes;
        assert_eq!(notes.len(), 1);
        assert!(notes[0].rest);
        assert_eq!((notes[0].onset, notes[0].dur), (0.0, 4.0));
    }

    #[test]
    fn import_bisect_print_vs_direction() {
        // Same note with NO print header and NO direction: must parse.
        let bare = PRINT_HEADER_DIV6
            .replace("<print>\n<system-layout><system-margins><left-margin>115.34</left-margin><right-margin>0</right-margin></system-margins>\n<top-system-distance>434.17</top-system-distance></system-layout>\n<measure-layout><measure-distance>30</measure-distance></measure-layout>\n</print>\n", "")
            .replace("<direction placement=\"above\"><direction-type><words>Lento non troppo.</words></direction-type><sound tempo=\"108\"/></direction>\n", "");
        let input = score_input_from_musicxml(&bare).expect("bare parses");
        assert_eq!(input.parts[0].notes.len(), 1);
        // With direction but no print.
        let nodir = PRINT_HEADER_DIV6.replace("<direction placement=\"above\"><direction-type><words>Lento non troppo.</words></direction-type><sound tempo=\"108\"/></direction>\n", "");
        let input = score_input_from_musicxml(&nodir).expect("noprint-direction parses");
        assert_eq!(input.parts[0].notes.len(), 1);
    }

    #[test]
    fn import_handles_chords_and_backup_voices() {
        let input = score_input_from_musicxml(CHORD_BACKUP).expect("import parses");
        let notes = &input.parts[0].notes;
        assert_eq!(notes.len(), 3);
        assert_eq!(notes[0].pitch.as_deref(), Some("C4"));
        assert_eq!(notes[0].voice, 1);
        assert_eq!(notes[1].pitch.as_deref(), Some("E4"));
        assert_eq!((notes[1].onset, notes[1].dur), (0.0, 1.0));
        assert_eq!(notes[2].pitch.as_deref(), Some("G3"));
        assert_eq!(notes[2].voice, 5);
        assert_eq!((notes[2].onset, notes[2].dur), (0.0, 1.0));
    }

    const CLEFS_KEYS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part><score-part id="P2"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>2</divisions><staves>2</staves><clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef><key><fifths>-1</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff></note>
<note><pitch><step>E</step><octave>2</octave></pitch><duration>2</duration><voice>1</voice><staff>2</staff></note>
</measure>
</part>
<part id="P2">
<measure number="1">
<attributes><divisions>2</divisions><clef><sign>C</sign><line>3</line></clef><key><fifths>0</fifths></key><time><beats>3</beats><beat-type>4</beat-type></time></attributes>
<note><rest/><duration>6</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn attributes_parse_clefs_per_staff() {
        let a = parse_attributes(
            "<divisions>2</divisions><staves>2</staves>\
             <clef number=\"1\"><sign>G</sign><line>2</line></clef>\
             <clef number=\"2\"><sign>F</sign><line>4</line></clef>",
        );
        assert_eq!(a.clefs, vec![(1, 'G', 2, None), (2, 'F', 4, None)]);
        // Missing number defaults to staff 1.
        let b = parse_attributes("<clef><sign>C</sign><line>3</line></clef>");
        assert_eq!(b.clefs, vec![(1, 'C', 3, None)]);
    }

    #[test]
    fn page_breaks_start_at_one_one() {
        // No print markers: single page.
        assert_eq!(page_breaks(CLEFS_KEYS), vec![(1, 1)]);
    }

    const THREE_BARS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>2</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>
</measure>
<measure number="2">
<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>
</measure>
<measure number="3">
<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn split_measures_chunks_consecutive_bars_with_headers() {
        let chunks = split_measures(THREE_BARS, 2).expect("split parses");
        assert_eq!(chunks.len(), 2);
        assert_eq!((chunks[0].0, chunks[1].0), (1, 3));
        for (first, xml) in &chunks {
            // Each chunk is standalone: part-list present, events parse,
            // headers carried (G/2, key+0, 4/4 on staff 0).
            assert!(xml.contains("<part-list>"), "chunk {first}: part-list");
            let evs = bekern_events(xml).expect("chunk parses");
            assert!(!evs.is_empty(), "chunk {first}: notes");
            let h = staff_headers(xml).expect("headers parse");
            assert_eq!((h[0].clef_sign, h[0].clef_line), ('G', 2));
            assert_eq!((h[0].key_fifths, h[0].beats, h[0].beat_type), (0, 4, 4));
        }
        // Chunk 1 holds bars 1-2 (C4, D4), chunk 2 holds bar 3 (E4).
        let names = |xml: &str| {
            bekern_events(xml)
                .unwrap()
                .iter()
                .filter_map(|e| e.pitch)
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&chunks[0].1), vec![('C', 4, 0), ('D', 4, 0)]);
        assert_eq!(names(&chunks[1].1), vec![('E', 4, 0)]);
    }

    #[test]
    fn bekern_events_keep_rests_ties_and_flags_grace() {
        let evs = bekern_events(CLEFS_KEYS).expect("events parse");
        // Two pitched notes + one rest; no ties, no grace here.
        assert_eq!(evs.len(), 3);
        assert_eq!(evs[0].pitch, Some(('C', 4, 0)));
        assert_eq!((evs[0].onset, evs[0].dur_beats), (0.0, 1.0));
        assert_eq!((evs[0].voice, evs[0].staff), (1, 0));
        assert_eq!(evs[1].pitch, Some(('E', 2, 0)));
        assert_eq!(evs[1].staff, 1);
        assert_eq!(evs[2].pitch, None);
        assert_eq!((evs[2].onset, evs[2].dur_beats), (0.0, 3.0));
        assert!(!evs.iter().any(|e| e.tie_start || e.tie_stop || e.grace));
    }

    #[test]
    fn staff_headers_carry_first_clef_key_time_per_staff() {
        let h = staff_headers(CLEFS_KEYS).expect("headers parse");
        assert_eq!(h.len(), 3);
        assert_eq!((h[0].staff, h[0].clef_sign, h[0].clef_line), (0, 'G', 2));
        assert_eq!((h[0].key_fifths, h[0].beats, h[0].beat_type), (-1, 4, 4));
        assert_eq!((h[1].staff, h[1].clef_sign, h[1].clef_line), (1, 'F', 4));
        assert_eq!((h[2].staff, h[2].clef_sign, h[2].clef_line), (2, 'C', 3));
        assert_eq!((h[2].key_fifths, h[2].beats, h[2].beat_type), (0, 3, 4));
    }

    /// Two pages, two systems each, with a key change at the page break:
    /// system spans split at `new-system` / `new-page`, and headers at a
    /// mid-score measure carry the change (score-initial headers do not).
    const SYSTEMS: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
<part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
<part id="P1">
<measure number="1">
<attributes><divisions>2</divisions><clef><sign>G</sign><line>2</line></clef><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
<note><pitch><step>C</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
</measure>
<measure number="2">
<print new-system="yes"/>
<note><pitch><step>D</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
</measure>
<measure number="3">
<print new-page="yes" page-number="2"/>
<attributes><key><fifths>2</fifths></key></attributes>
<note><pitch><step>E</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
</measure>
<measure number="4">
<print new-system="yes"/>
<note><pitch><step>F</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice></note>
</measure>
</part>
</score-partwise>"#;

    #[test]
    fn system_breaks_split_multi_page_multi_system_snippet() {
        assert_eq!(
            system_breaks(SYSTEMS),
            vec![
                SystemSpan {
                    page: 1,
                    system_idx: 0,
                    start_measure: 1,
                    end_measure: 1,
                },
                SystemSpan {
                    page: 1,
                    system_idx: 1,
                    start_measure: 2,
                    end_measure: 2,
                },
                SystemSpan {
                    page: 2,
                    system_idx: 0,
                    start_measure: 3,
                    end_measure: 3,
                },
                SystemSpan {
                    page: 2,
                    system_idx: 1,
                    start_measure: 4,
                    end_measure: 4,
                },
            ]
        );
    }

    #[test]
    fn staff_headers_at_measure_carries_mid_score_key_change() {
        // Score-initial headers keep the opening key.
        let h0 = staff_headers(SYSTEMS).expect("headers parse");
        assert_eq!((h0[0].key_fifths, h0[0].beats, h0[0].beat_type), (0, 4, 4));
        // Span starts carry changes at or before the span start.
        let h1 = staff_headers_at_measure(SYSTEMS, 1).expect("headers parse");
        assert_eq!(h1[0].key_fifths, 0);
        let h3 = staff_headers_at_measure(SYSTEMS, 3).expect("headers parse");
        assert_eq!((h3[0].key_fifths, h3[0].beats, h3[0].beat_type), (2, 4, 4));
        // Clef from measure 1 still applies; staff indexing is unchanged.
        assert_eq!((h3[0].staff, h3[0].clef_sign, h3[0].clef_line), (0, 'G', 2));
        let h4 = staff_headers_at_measure(SYSTEMS, 4).expect("headers parse");
        assert_eq!(h4[0].key_fifths, 2);
    }

    const DS0001: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/ds0001.musicxml"
    );

    #[test]
    fn system_breaks_match_ds0001_engraving() {
        let xml = std::fs::read_to_string(DS0001).expect("read ds0001.musicxml");
        let spans = system_breaks(&xml);
        let head: Vec<SystemSpan> = spans.into_iter().take(7).collect();
        assert_eq!(
            head,
            vec![
                SystemSpan {
                    page: 1,
                    system_idx: 0,
                    start_measure: 1,
                    end_measure: 5,
                },
                SystemSpan {
                    page: 1,
                    system_idx: 1,
                    start_measure: 6,
                    end_measure: 9,
                },
                SystemSpan {
                    page: 1,
                    system_idx: 2,
                    start_measure: 10,
                    end_measure: 13,
                },
                SystemSpan {
                    page: 2,
                    system_idx: 0,
                    start_measure: 14,
                    end_measure: 17,
                },
                SystemSpan {
                    page: 2,
                    system_idx: 1,
                    start_measure: 18,
                    end_measure: 21,
                },
                SystemSpan {
                    page: 2,
                    system_idx: 2,
                    start_measure: 22,
                    end_measure: 25,
                },
                SystemSpan {
                    page: 2,
                    system_idx: 3,
                    start_measure: 26,
                    end_measure: 28,
                },
            ]
        );
    }

    #[cfg(feature = "bekern")]
    #[test]
    fn bekern_measures_six_to_nine_decodes_cleanly() {
        use crate::bekern::to_bekern;
        use crate::decode::decode_bekern;
        let xml = std::fs::read_to_string(DS0001).expect("read ds0001.musicxml");
        let events: Vec<_> = bekern_events(&xml)
            .expect("events parse")
            .into_iter()
            .filter(|e| e.measure >= 6 && e.measure <= 9)
            .collect();
        assert!(!events.is_empty(), "measures 6..9 hold notes");
        assert!(
            events.iter().all(|e| (6..=9).contains(&e.measure)),
            "span filter keeps only 6..9"
        );
        let headers = staff_headers_at_measure(&xml, 6).expect("headers parse");
        assert!(!headers.is_empty());
        let (toks, _) = to_bekern(&events, &headers).expect("bekern emits");
        assert!(!toks.is_empty());
        let decoded = decode_bekern(&toks.join(" ")).expect("measures 6..9 decode");
        let n: usize = decoded.parts.iter().map(|p| p.notes.len()).sum();
        assert!(n > 0, "decoded span holds notes");
    }

    #[test]
    fn import_ignores_bar_overflow_spacing_rests_for_grid() {
        // Finale/music21 exports trailing `print-object="no"` spacing rests
        // past the nominal bar end (e.g. weber-concertino Piano m1: 30240
        // ticks of 3/4 + 1260-tick invisible 32nd rest, followed by
        // `<backup><duration>31500</duration></backup>`). Those rests must
        // keep `<backup>` aligned inside m1 without pushing m2 off the
        // 3.0-beat nominal grid.
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>10080</divisions>
        <key><fifths>-3</fifths></key>
        <time><beats>3</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>30240</duration><voice>1</voice><type>half</type><dot/><staff>1</staff></note>
      <note print-object="no" print-spacing="yes"><rest/><duration>1260</duration><voice>1</voice><type>32nd</type><staff>1</staff></note>
      <backup><duration>31500</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>30240</duration><voice>2</voice><type>half</type><dot/><staff>2</staff></note>
      <note print-object="no" print-spacing="yes"><rest/><duration>1260</duration><voice>2</voice><type>32nd</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>10080</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>"#;
        let input = score_input_from_musicxml(xml).expect("import parses");
        let notes = &input.parts[0].notes;
        assert_eq!(notes.len(), 3, "overflow spacing rests are not emitted");
        assert_eq!(
            (notes[0].pitch.as_deref(), notes[0].onset),
            (Some("C5"), 0.0)
        );
        assert_eq!(
            (notes[1].pitch.as_deref(), notes[1].onset),
            (Some("C3"), 0.0)
        );
        assert_eq!(
            (notes[2].pitch.as_deref(), notes[2].onset),
            (Some("G4"), 3.0)
        );
    }

    #[test]
    fn unpitched_percussion_preserves_display_step_and_octave() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Drums</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign><line>2</line></clef>
      </attributes>
      <note>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>4</duration><voice>1</voice><type>quarter</type>
      </note>
      <note>
        <unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched>
        <duration>4</duration><voice>1</voice><type>quarter</type>
      </note>
      <note>
        <unpitched><display-step>E</display-step><display-octave>5</display-octave></unpitched>
        <duration>8</duration><voice>1</voice><type>half</type>
      </note>
    </measure>
  </part>
</score-partwise>"#;
        let input = score_input_from_musicxml(xml).unwrap();
        let pitches: Vec<&str> = input.parts[0]
            .notes
            .iter()
            .filter_map(|n| n.pitch.as_deref())
            .collect();
        assert_eq!(pitches, vec!["F4", "G5", "E5"]);

        let events = bekern_events(xml).unwrap();
        assert_eq!(events[0].pitch, Some(('F', 4, 0)));
        assert_eq!(events[1].pitch, Some(('G', 5, 0)));
        assert_eq!(events[2].pitch, Some(('E', 5, 0)));
    }

    #[test]
    fn drumset_unpitched_percussion_suppresses_inst_change_while_pitched_preserves_it() {
        let drum_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1">
      <part-name>Drumset</part-name>
      <score-instrument id="P1-I36"><instrument-name>Bass Drum</instrument-name></score-instrument>
      <score-instrument id="P1-I38"><instrument-name>Acoustic Snare</instrument-name></score-instrument>
      <score-instrument id="P1-I42"><instrument-name>Closed Hi-Hat</instrument-name></score-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>percussion</sign><line>2</line></clef>
      </attributes>
      <note>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>4</duration><instrument id="P1-I36"/><voice>1</voice><type>quarter</type>
      </note>
      <note>
        <unpitched><display-step>C</display-step><display-octave>5</display-octave></unpitched>
        <duration>4</duration><instrument id="P1-I38"/><voice>1</voice><type>quarter</type>
      </note>
      <note>
        <unpitched><display-step>G</display-step><display-octave>5</display-octave></unpitched>
        <duration>4</duration><instrument id="P1-I42"/><voice>1</voice><type>quarter</type>
      </note>
      <note>
        <unpitched><display-step>F</display-step><display-octave>4</display-octave></unpitched>
        <duration>4</duration><instrument id="P1-I36"/><voice>1</voice><type>quarter</type>
      </note>
    </measure>
  </part>
</score-partwise>"#;
        let drum_events = bekern_events(drum_xml).unwrap();
        assert!(
            drum_events.iter().all(|e| e
                .full
                .as_deref()
                .and_then(|f| f.inst_change.as_deref())
                .is_none()),
            "unpitched percussion drumkit instrument IDs must not emit inst_change"
        );
        #[cfg(feature = "bekern")]
        {
            let drum_headers = staff_headers(drum_xml).unwrap();
            let (drum_toks, _) =
                crate::bekern::to_bekern_full(&drum_events, &drum_headers).unwrap();
            let inst_changes = drum_toks
                .iter()
                .filter(|t| t.as_str() == "<inst-change>")
                .count();
            assert_eq!(
                inst_changes, 0,
                "drumset MusicXML must emit 0 <inst-change> tokens, got {inst_changes}: {drum_toks:?}"
            );
        }

        let pitched_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1">
      <part-name>Flute / Piccolo</part-name>
      <score-instrument id="P1-I1"><instrument-name>Flute</instrument-name></score-instrument>
      <score-instrument id="P1-I2"><instrument-name>Piccolo</instrument-name></score-instrument>
    </score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note>
        <pitch><step>C</step><octave>5</octave></pitch>
        <duration>8</duration><instrument id="P1-I1"/><voice>1</voice><type>half</type>
      </note>
      <note>
        <pitch><step>G</step><octave>5</octave></pitch>
        <duration>8</duration><instrument id="P1-I2"/><voice>1</voice><type>half</type>
      </note>
    </measure>
  </part>
</score-partwise>"#;
        let pitched_events = bekern_events(pitched_xml).unwrap();
        assert_eq!(
            pitched_events
                .iter()
                .filter(|e| e
                    .full
                    .as_deref()
                    .and_then(|f| f.inst_change.as_deref())
                    .is_some())
                .count(),
            1,
            "pitched instrument change must still set inst_change"
        );
        #[cfg(feature = "bekern")]
        {
            let pitched_headers = staff_headers(pitched_xml).unwrap();
            let (pitched_toks, _) =
                crate::bekern::to_bekern_full(&pitched_events, &pitched_headers).unwrap();
            let inst_changes = pitched_toks
                .iter()
                .filter(|t| t.as_str() == "<inst-change>")
                .count();
            assert_eq!(
                inst_changes, 1,
                "pitched instrument switch must still emit 1 <inst-change> token: {pitched_toks:?}"
            );
        }
    }

    #[test]
    fn staff_headers_at_measure_ignores_mid_measure_attributes_in_start_measure() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
      <attributes>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#;

        let h2 = staff_headers_at_measure(xml, 2).expect("headers at measure 2");
        assert_eq!(h2.len(), 1);
        assert_eq!((h2[0].clef_sign, h2[0].clef_line), ('F', 4));

        let h3 = staff_headers_at_measure(xml, 3).expect("headers at measure 3");
        assert_eq!(h3.len(), 1);
        assert_eq!((h3[0].clef_sign, h3[0].clef_line), ('G', 2));
    }

    #[test]
    fn staff_headers_missing_time_derives_modal_5_4_and_skips_pickup() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Flute</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="2">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>12</duration><voice>1</voice><type>half</type><dot/></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="3">
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>20</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;

        let h = staff_headers(xml).expect("staff_headers missing <time>");
        assert_eq!((h[0].beats, h[0].beat_type), (5, 4));

        let h2 = staff_headers_at_measure(xml, 2).expect("staff_headers_at_measure missing <time>");
        assert_eq!((h2[0].beats, h2[0].beat_type), (5, 4));
    }

    #[test]
    fn parse_harmony_preserves_root_alter_kind_degree_and_bass() {
        let dm7_a = r#"<harmony>
          <root><root-step>D</root-step></root>
          <kind text="m7">minor-seventh</kind>
          <bass><bass-step>A</bass-step></bass>
        </harmony>"#;
        assert_eq!(super::parse_harmony(dm7_a).as_deref(), Some("Dm7/A"));

        let cmaj7 = r#"<harmony>
          <root><root-step>C</root-step></root>
          <kind text="maj7">major-seventh</kind>
        </harmony>"#;
        assert_eq!(super::parse_harmony(cmaj7).as_deref(), Some("Cmaj7"));

        let fsharp_m7b5 = r#"<harmony>
          <root><root-step>F</root-step><root-alter>1</root-alter></root>
          <kind text="m7">minor-seventh</kind>
          <degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>
        </harmony>"#;
        assert_eq!(super::parse_harmony(fsharp_m7b5).as_deref(), Some("F#m7b5"));

        let double_flat_bass = r#"<harmony>
          <root><root-step>B</root-step><root-alter>-2</root-alter></root>
          <kind>minor</kind>
          <bass><bass-step>D</bass-step><bass-alter>-1</bass-alter></bass>
        </harmony>"#;
        assert_eq!(
            super::parse_harmony(double_flat_bass).as_deref(),
            Some("Bbbm/Db")
        );

        // Degree already encoded in kind/@text must not duplicate.
        let fsharp_m7b5_nodup = r#"<harmony>
          <root><root-step>F</root-step><root-alter>1</root-alter></root>
          <kind text="m7b5">half-diminished</kind>
          <degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>
        </harmony>"#;
        assert_eq!(
            super::parse_harmony(fsharp_m7b5_nodup).as_deref(),
            Some("F#m7b5")
        );
    }

    #[test]
    fn print_object_no_skips_hidden_layer3_elements() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction print-object="no"><direction-type><words>HiddenDir</words></direction-type></direction>
      <direction><direction-type print-object="no"><words>HiddenDT</words></direction-type></direction>
      <direction><direction-type><words print-object="no">HiddenWords</words></direction-type></direction>
      <direction><direction-type><metronome print-object="no"><beat-unit>quarter</beat-unit><per-minute>120</per-minute></metronome></direction-type></direction>
      <direction><direction-type><rehearsal print-object="no">A</rehearsal></direction-type></direction>
      <harmony print-object="no"><root><root-step>C</root-step></root><kind>major</kind></harmony>
      <figured-bass print-object="no"><figure><figure-number>6</figure-number></figure></figured-bass>
      <direction><direction-type><words>Visible</words></direction-type></direction>
      <note>
        <pitch><step>C</step><octave>4</octave></pitch>
        <duration>16</duration><voice>1</voice><type>whole</type>
        <lyric number="1" print-object="no"><syllabic>single</syllabic><text>HiddenLyr</text></lyric>
        <lyric number="2"><syllabic>single</syllabic><text>VisibleLyr</text></lyric>
      </note>
    </measure>
  </part>
</score-partwise>"#;
        let events = bekern_events(xml).unwrap();
        assert_eq!(events.len(), 1);
        let full = events[0].full.as_deref().expect("full ext present");
        assert_eq!(
            full.text_spans,
            vec![("<dir>".to_string(), "Visible".to_string())]
        );
        assert_eq!(
            full.lyrics,
            vec![(2, String::new(), "VisibleLyr".to_string())]
        );
    }

    #[test]
    fn parse_direction_concatenates_multiple_visible_words() {
        let dir = r#"<direction placement="below">
          <direction-type>
            <words font-style="italic">cresc. </words>
            <words print-object="no">HIDDEN</words>
            <words font-weight="bold">poco</words>
          </direction-type>
        </direction>"#;
        let ev = super::parse_direction(dir);
        assert_eq!(
            ev.text_spans,
            vec![("<dir>".to_string(), "cresc. poco".to_string())]
        );

        let multi_dt = r#"<direction>
          <direction-type><words>poco</words></direction-type>
          <direction-type><words>a poco</words></direction-type>
        </direction>"#;
        let ev2 = super::parse_direction(multi_dt);
        assert_eq!(
            ev2.text_spans,
            vec![("<dir>".to_string(), "poco a poco".to_string())]
        );
    }

    #[test]
    fn attr_value_requires_whitespace_and_handles_quotes_and_spaces() {
        assert_eq!(
            super::attr_value(r#"<kind context="wrong" text="m7">"#, "text").as_deref(),
            Some("m7")
        );
        assert_eq!(super::attr_value(r#"<kind context="wrong">"#, "text"), None);
        assert_eq!(
            super::attr_value(r#"<measure page-number="2" number="7">"#, "number").as_deref(),
            Some("7")
        );
        assert_eq!(
            super::attr_value(r#"<print page-number="2"/>"#, "number"),
            None
        );
        assert_eq!(
            super::attr_value(r#"<words print-object='no'>x</words>"#, "print-object").as_deref(),
            Some("no")
        );
        assert_eq!(
            super::attr_value(r#"<words print-object = "no">x</words>"#, "print-object").as_deref(),
            Some("no")
        );
        assert!(super::is_hidden_element(
            r#"<words print-object='no'>x</words>"#
        ));
        assert!(super::is_hidden_element(
            r#"<words print-object = "no">x</words>"#
        ));
        assert!(super::is_hidden_element(
            r#"<words print-object = 'no'>x</words>"#
        ));
        assert!(!super::is_hidden_element(
            r#"<words no-print-object="no">x</words>"#
        ));
    }

    #[test]
    fn parse_harmony_unicode_lowercase_empty_text_decimal_and_full_kind_table() {
        // Unicode flat accidental in kind/@text strips cleanly.
        let bbm7 = r#"<harmony>
          <root><root-step>B</root-step><root-alter>-1</root-alter></root>
          <kind text="B♭m7">minor-seventh</kind>
        </harmony>"#;
        assert_eq!(super::parse_harmony(bbm7).as_deref(), Some("Bbm7"));

        // Lowercase root in kind/@text strips case-insensitively.
        let cm7 = r#"<harmony>
          <root><root-step>C</root-step></root>
          <kind text="cm7">minor-seventh</kind>
        </harmony>"#;
        assert_eq!(super::parse_harmony(cm7).as_deref(), Some("Cm7"));

        // Unicode accidental in kind/@text normalizes to ASCII and deduplicates matching <degree>.
        let cm7b5_uni = r#"<harmony>
          <root><root-step>C</root-step></root>
          <kind text="m7(♭5)">half-diminished</kind>
          <degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree>
        </harmony>"#;
        assert_eq!(super::parse_harmony(cm7b5_uni).as_deref(), Some("Cm7(b5)"));

        // Figured bass also normalizes Unicode accidentals to ASCII.
        let fb_uni = r#"<figured-bass>
          <figure><figure-number>6♭</figure-number></figure>
          <figure><figure-number>4♯</figure-number></figure>
        </figured-bass>"#;
        assert_eq!(super::parse_figured_bass(fb_uni).as_deref(), Some("6b/4#"));

        // Explicit empty text="" suppresses enum fallback.
        let empty_text = r#"<harmony>
          <root><root-step>C</root-step></root>
          <kind text="">minor</kind>
        </harmony>"#;
        assert_eq!(super::parse_harmony(empty_text).as_deref(), Some("C"));

        // Decimal alters from music21 ("-1.0", "1.0").
        let decimal_alters = r#"<harmony>
          <root><root-step>B</root-step><root-alter>-1.0</root-alter></root>
          <kind>minor-seventh</kind>
          <degree><degree-value>9</degree-value><degree-alter>1.0</degree-alter><degree-type>alter</degree-type></degree>
          <bass><bass-step>F</bass-step><bass-alter>1.0</bass-alter></bass>
        </harmony>"#;
        assert_eq!(
            super::parse_harmony(decimal_alters).as_deref(),
            Some("Bbm7#9/F#")
        );

        // Full MusicXML 3.1 <kind-value> table + unknown/other fallback.
        let dom11 =
            r#"<harmony><root><root-step>G</root-step></root><kind>dominant-11th</kind></harmony>"#;
        assert_eq!(super::parse_harmony(dom11).as_deref(), Some("G11"));

        let maj_min =
            r#"<harmony><root><root-step>C</root-step></root><kind>major-minor</kind></harmony>"#;
        assert_eq!(super::parse_harmony(maj_min).as_deref(), Some("Cm(maj7)"));

        let other_kind =
            r#"<harmony><root><root-step>D</root-step></root><kind>other</kind></harmony>"#;
        assert_eq!(super::parse_harmony(other_kind).as_deref(), Some("D"));

        let ped_kind =
            r#"<harmony><root><root-step>A</root-step></root><kind>pedal</kind></harmony>"#;
        assert_eq!(super::parse_harmony(ped_kind).as_deref(), Some("Aped"));

        let unknown_kind =
            r#"<harmony><root><root-step>E</root-step></root><kind>Neapolitan</kind></harmony>"#;
        assert_eq!(super::parse_harmony(unknown_kind).as_deref(), Some("E"));
    }

    #[test]
    fn nested_print_object_no_skips_figures_lyrics_and_layer2_directions() {
        // Figured bass: hidden <figure> and hidden <figure-number>.
        let fb = r#"<figured-bass>
          <figure print-object="no"><figure-number>6</figure-number></figure>
          <figure>
            <figure-number print-object='no'>4</figure-number>
            <figure-number>3</figure-number>
          </figure>
        </figured-bass>"#;
        assert_eq!(super::parse_figured_bass(fb).as_deref(), Some("3"));

        // Lyric: hidden <text> inside visible <lyric>.
        let note_xml = r#"<note>
          <pitch><step>C</step><octave>4</octave></pitch>
          <duration>4</duration><voice>1</voice><type>quarter</type>
          <lyric number="1"><syllabic>single</syllabic><text print-object="no">Hidden</text></lyric>
          <lyric number="2"><syllabic>single</syllabic><text>Kept</text></lyric>
        </note>"#;
        let nev = super::parse_note(note_xml);
        let full = nev.full.as_deref().expect("full ext");
        assert_eq!(full.lyrics, vec![(2, String::new(), "Kept".to_string())]);

        // Direction: hidden <direction-type> and hidden Layer-2 child elements.
        let dir_xml = r#"<direction>
          <direction-type print-object="no">
            <dynamics><ff/></dynamics>
            <wedge type="crescendo"/>
            <octave-shift type="down"/>
            <pedal type="start" soft="yes"/>
            <segno/>
            <coda/>
          </direction-type>
          <direction-type>
            <dynamics print-object='no'><pp/></dynamics>
            <dynamics><mf/></dynamics>
            <wedge print-object = "no" type="diminuendo"/>
            <octave-shift print-object="no" type="up"/>
            <pedal print-object="no" type="start" sostenuto="yes"/>
            <segno print-object="no"/>
            <coda print-object='no'/>
          </direction-type>
        </direction>"#;
        let dev = super::parse_direction(dir_xml);
        assert_eq!(dev.dynamic.as_deref(), Some("dyn-mf"));
        assert_eq!(dev.wedge, None);
        assert_eq!(dev.full_hairpin, None);
        assert_eq!(dev.ottava, None);
        assert_eq!(dev.pedal, None);
        assert!(dev.navigation.is_empty());
    }

    #[test]
    fn mega_hardening_harmony_root_bass_unicode_entities_boundaries_fb_metronome_dynamics() {
        // 1. strip_harmony_root: must NOT strip lowercase quality keywords on A/D roots.
        let a_aug = r#"<harmony><root><root-step>A</root-step></root><kind text="aug">augmented</kind></harmony>"#;
        let a_add9 = r#"<harmony><root><root-step>A</root-step></root><kind text="add9">major</kind></harmony>"#;
        let a_alt = r#"<harmony><root><root-step>A</root-step></root><kind text="alt">dominant</kind></harmony>"#;
        let d_dim = r#"<harmony><root><root-step>D</root-step></root><kind text="dim">diminished</kind></harmony>"#;
        let d_dim7 = r#"<harmony><root><root-step>D</root-step></root><kind text="dim7">diminished-seventh</kind></harmony>"#;
        let a_m7_lower = r#"<harmony><root><root-step>A</root-step></root><kind text="am7">minor-seventh</kind></harmony>"#;
        let b_b5 = r#"<harmony><root><root-step>B</root-step></root><kind text="b5">major</kind></harmony>"#;
        assert_eq!(super::parse_harmony(a_aug).as_deref(), Some("Aaug"));
        assert_eq!(super::parse_harmony(a_add9).as_deref(), Some("Aadd9"));
        assert_eq!(super::parse_harmony(a_alt).as_deref(), Some("Aalt"));
        assert_eq!(super::parse_harmony(d_dim).as_deref(), Some("Ddim"));
        assert_eq!(super::parse_harmony(d_dim7).as_deref(), Some("Ddim7"));
        assert_eq!(super::parse_harmony(a_m7_lower).as_deref(), Some("Am7"));
        assert_eq!(super::parse_harmony(b_b5).as_deref(), Some("Bb5"));

        // 2. 6/9 + <bass>G</bass> must emit C6/9/G (and C/G must not duplicate /G/G).
        let c69_g = r#"<harmony><root><root-step>C</root-step></root><kind text="6/9">major-sixth</kind><bass><bass-step>G</bass-step></bass></harmony>"#;
        assert_eq!(super::parse_harmony(c69_g).as_deref(), Some("C6/9/G"));
        let c_g_dup = r#"<harmony><root><root-step>C</root-step></root><kind text="C/G">major</kind><bass><bass-step>G</bass-step></bass></harmony>"#;
        assert_eq!(super::parse_harmony(c_g_dup).as_deref(), Some("C/G"));

        // 3. Unicode chord symbol normalization (ø7 -> m7b5, not m7b57).
        assert_eq!(super::normalize_harmony_accidentals("Δ7"), "maj7");
        assert_eq!(super::normalize_harmony_accidentals("∆"), "maj");
        assert_eq!(super::normalize_harmony_accidentals("ø7"), "m7b5");
        assert_eq!(super::normalize_harmony_accidentals("Ø"), "m7b5");
        assert_eq!(super::normalize_harmony_accidentals("°7"), "dim7");
        assert_eq!(super::normalize_harmony_accidentals("º"), "dim");
        assert_eq!(super::normalize_harmony_accidentals("♮"), "n");
        assert_eq!(super::normalize_harmony_accidentals("−7–9—5"), "-7-9-5");

        // 4. Numeric XML entities + zero-width strip + NBSP normalization.
        assert_eq!(
            super::unescape_xml("B&#x266d; &amp; it&#8217;s&#160;ok\u{200b}\u{feff}\u{00ad}"),
            "B♭ & it\u{2019}s ok"
        );

        // 5. Tag boundaries on elements, tag_text, block_inclusive.
        let xml = "<score-partwise><part-list><score-part id='P1'><part-name>Pno</part-name></score-part></part-list><part id='P1'>body</part></score-partwise>";
        let parts = super::elements(xml, "part");
        assert_eq!(parts.len(), 1);
        assert!(parts[0].starts_with("<part id='P1'>"));
        assert_eq!(super::tag_text(xml, "part").as_deref(), Some("body"));
        let harm_xml =
            "<harmony><bass-step>G</bass-step><bass><bass-step>D</bass-step></bass></harmony>";
        assert_eq!(
            super::block_inclusive(harm_xml, "bass"),
            Some("<bass><bass-step>D</bass-step></bass>")
        );

        // 6. <figured-bass> <prefix>, <figure-number>, <suffix>.
        let fb = r#"<figured-bass>
          <figure><prefix>sharp</prefix><figure-number>6</figure-number></figure>
          <figure><prefix>sharp</prefix></figure>
          <figure><figure-number>5</figure-number><suffix>slash</suffix></figure>
          <figure><prefix print-object="no">flat</prefix><figure-number>4</figure-number><suffix>cross</suffix></figure>
        </figured-bass>"#;
        assert_eq!(super::parse_figured_bass(fb).as_deref(), Some("#6/#/5//4+"));

        // 7. <metronome> <beat-unit-dot/> counting + <pedal type="sost"/>.
        let met_dir = r#"<direction><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><per-minute>60</per-minute></metronome></direction-type></direction>"#;
        let mdev = super::parse_direction(met_dir);
        assert_eq!(
            mdev.text_spans,
            vec![("<tempo>".to_string(), "quarter.=60".to_string())]
        );
        let sost_dir =
            r#"<direction><direction-type><pedal type="sost"/></direction-type></direction>"#;
        assert_eq!(
            super::parse_direction(sost_dir).pedal.as_deref(),
            Some("pedal-sost-open")
        );

        // 8. <dynamics><other-dynamics> recognized vs unrecognized -> <dir>.
        let od_sfz = r#"<direction><direction-type><dynamics><other-dynamics>sfz</other-dynamics></dynamics></direction-type></direction>"#;
        let od_sfz_ev = super::parse_direction(od_sfz);
        assert_eq!(od_sfz_ev.v2_dynamic.as_deref(), Some("dyn-sfz"));
        let od_custom = r#"<direction><direction-type><dynamics><other-dynamics>poco f</other-dynamics></dynamics></direction-type></direction>"#;
        let od_custom_ev = super::parse_direction(od_custom);
        assert_eq!(
            od_custom_ev.text_spans,
            vec![("<dir>".to_string(), "poco f".to_string())]
        );

        // 9. Single-quoted <tie> and <slur>.
        let sq_note = r#"<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type='start'/><voice>1</voice><notations><slur type='start' number='2'/></notations></note>"#;
        let nev = super::parse_note(sq_note);
        assert!(nev.tie_start);
        assert!(!nev.tie_stop);
        assert!(nev.slur_start);

        // 10. parse_harmony skips redundant add<N> when kind text already encodes degree.
        let h_c69 = r#"<harmony><root><root-step>C</root-step></root><kind text="6/9">major-sixth</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#;
        let h_cm9 = r#"<harmony><root><root-step>C</root-step></root><kind text="m(maj9)">major-minor</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#;
        let h_9sus4 = r#"<harmony><root><root-step>C</root-step></root><kind text="9sus4">suspended-fourth</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#;
        let h_aug9 = r#"<harmony><root><root-step>C</root-step></root><kind text="aug9">augmented-seventh</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#;
        let h_dim9 = r#"<harmony><root><root-step>C</root-step></root><kind text="dim9">diminished-seventh</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#;
        let h_7add9 = r#"<harmony><root><root-step>C</root-step></root><kind text="7">dominant</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#;
        assert_eq!(super::parse_harmony(h_c69).as_deref(), Some("C6/9"));
        assert_eq!(super::parse_harmony(h_cm9).as_deref(), Some("Cm(maj9)"));
        assert_eq!(super::parse_harmony(h_9sus4).as_deref(), Some("C9sus4"));
        assert_eq!(super::parse_harmony(h_aug9).as_deref(), Some("Caug9"));
        assert_eq!(super::parse_harmony(h_dim9).as_deref(), Some("Cdim9"));
        assert_eq!(super::parse_harmony(h_7add9).as_deref(), Some("C7add9"));
        assert_eq!(
            nev.full.as_deref().unwrap().numbered_slurs,
            vec!["slur-2-open".to_string()]
        );
    }

    #[test]
    fn damper_pedal_roundtrip_musicxml_to_bekern_to_musicxml() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="below">
        <direction-type><pedal type="start" sign="yes"/></direction-type>
      </direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <direction placement="below">
        <direction-type><pedal type="change" sign="yes"/></direction-type>
      </direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
      <direction placement="below">
        <direction-type><pedal type="stop"/></direction-type>
      </direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
    </measure>
  </part>
</score-partwise>"#;

        let _events = bekern_events(xml).expect("import MusicXML with damper pedals");
        let _headers = staff_headers(xml).expect("extract staff headers");
        #[cfg(feature = "bekern")]
        {
            let (toks, _stats) =
                crate::bekern::to_bekern_full(&_events, &_headers).expect("emit bekern-full");
            assert!(
                toks.iter().any(|t| t == "pedal-start"),
                "expected pedal-start in bekern-full: {toks:?}"
            );
            assert!(
                toks.iter().any(|t| t == "pedal-change"),
                "expected pedal-change in bekern-full: {toks:?}"
            );
            assert!(
                toks.iter().any(|t| t == "pedal-stop"),
                "expected pedal-stop in bekern-full: {toks:?}"
            );

            let bekern_str = toks.join(" ");
            let decoded = crate::decode::decode_bekern(&bekern_str).expect("decode bekern-full");
            let (score, mut losses) = crate::parse_score(&decoded).expect("parse decoded score");
            let out_xml = crate::to_musicxml(&score, &mut losses);
            assert!(
                out_xml.contains(r#"<pedal type="start" sign="yes"/>"#),
                "expected damper pedal start in MusicXML:\n{out_xml}"
            );
            assert!(
                out_xml.contains(r#"<pedal type="change" sign="yes"/>"#),
                "expected damper pedal change in MusicXML:\n{out_xml}"
            );
            assert!(
                out_xml.contains(r#"<pedal type="stop" sign="yes"/>"#),
                "expected damper pedal stop in MusicXML:\n{out_xml}"
            );
        }
    }

    #[test]
    fn phase5_extended_clefs_staff_hidden_slash_and_tab_tunings_roundtrip() {
        // 1. clef-G-2-15ma ('G', 2, +2) and clef-F-4-8va ('F', 4, +1)
        let xml_clefs = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piccolo</part-name></score-part>
    <score-part id="P2"><part-name>Bass</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line><clef-octave-change>2</clef-octave-change></clef>
      </attributes>
      <note><pitch><step>C</step><octave>6</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line><clef-octave-change>1</clef-octave-change></clef>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;

        let _ev_c = bekern_events(xml_clefs).expect("import extended clefs");
        let _hd_c = staff_headers(xml_clefs).expect("headers extended clefs");
        #[cfg(feature = "bekern")]
        {
            let (toks, _) = crate::bekern::to_bekern_full(&_ev_c, &_hd_c).expect("bekern clefs");
            assert!(
                toks.iter().any(|t| t == "clef-G-2-15ma"),
                "missing clef-G-2-15ma: {toks:?}"
            );
            assert!(
                toks.iter().any(|t| t == "clef-F-4-8va"),
                "missing clef-F-4-8va: {toks:?}"
            );
            let dec = crate::decode::decode_bekern(&toks.join(" ")).expect("decode clefs");
            assert_eq!(dec.parts[0].clef_sign, Some('G'));
            assert_eq!(dec.parts[0].clef_line, Some(2));
            assert_eq!(dec.parts[0].clef_octave_change, Some(2));
            assert_eq!(dec.parts[1].clef_sign, Some('F'));
            assert_eq!(dec.parts[1].clef_line, Some(4));
            assert_eq!(dec.parts[1].clef_octave_change, Some(1));
            let (sc, mut losses) = crate::parse_score(&dec).expect("parse clefs");
            let out_xml = crate::to_musicxml(&sc, &mut losses);
            assert!(
                out_xml.contains("<clef-octave-change>2</clef-octave-change>"),
                "missing +2 in XML:\n{out_xml}"
            );
            assert!(
                out_xml.contains("<clef-octave-change>1</clef-octave-change>"),
                "missing +1 in XML:\n{out_xml}"
            );
        }

        // 2. <staff-hidden> (<staff-details print-object="no"/>) + <slash-start> / <slash-stop>
        let xml_cut_slash = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Guitar</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><slash type="start"/></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>4</duration><voice>1</voice></note>
    </measure>
    <measure number="2">
      <attributes>
        <staff-details print-object="no"/>
        <measure-style><slash type="stop"/></measure-style>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;

        let _ev_cs = bekern_events(xml_cut_slash).expect("import cutaway+slash");
        let _hd_cs = staff_headers(xml_cut_slash).expect("headers cutaway+slash");
        #[cfg(feature = "bekern")]
        {
            let (toks, _) =
                crate::bekern::to_bekern_full(&_ev_cs, &_hd_cs).expect("bekern cutaway+slash");
            assert!(
                toks.iter().any(|t| t == "<slash-start>"),
                "missing <slash-start>: {toks:?}"
            );
            assert!(
                toks.iter().any(|t| t == "<slash-stop>"),
                "missing <slash-stop>: {toks:?}"
            );
            assert!(
                toks.iter().any(|t| t == "<staff-hidden>"),
                "missing <staff-hidden>: {toks:?}"
            );
            let dec = crate::decode::decode_bekern(&toks.join(" ")).expect("decode cutaway+slash");
            let (sc, mut losses) = crate::parse_score(&dec).expect("parse cutaway+slash");
            let out_xml = crate::to_musicxml(&sc, &mut losses);
            assert!(
                out_xml.contains(r#"<measure-style><slash type="start"/></measure-style>"#),
                "missing slash start XML:\n{out_xml}"
            );
            assert!(
                out_xml.contains(r#"<measure-style><slash type="stop"/></measure-style>"#),
                "missing slash stop XML:\n{out_xml}"
            );
            assert!(
                out_xml.contains(r#"<staff-details print-object="no"/>"#),
                "missing staff-hidden XML:\n{out_xml}"
            );
        }

        // 3. tuning-guitar-std and tuning-lute-ren
        let xml_tunings = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Guitar TAB</part-name></score-part>
    <score-part id="P2"><part-name>Lute TAB</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>TAB</sign><line>5</line></clef>
        <staff-details>
          <staff-lines>6</staff-lines>
          <staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>A</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>D</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>G</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>B</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="6"><tuning-step>E</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>TAB</sign><line>5</line></clef>
        <staff-details>
          <staff-lines>6</staff-lines>
          <staff-tuning line="1"><tuning-step>G</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>
          <staff-tuning line="2"><tuning-step>C</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="3"><tuning-step>F</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="4"><tuning-step>A</tuning-step><tuning-octave>3</tuning-octave></staff-tuning>
          <staff-tuning line="5"><tuning-step>D</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
          <staff-tuning line="6"><tuning-step>G</tuning-step><tuning-octave>4</tuning-octave></staff-tuning>
        </staff-details>
      </attributes>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><notations><technical><string>1</string><fret>0</fret></technical></notations></note>
    </measure>
  </part>
</score-partwise>"#;

        let _ev_t = bekern_events(xml_tunings).expect("import tunings");
        let _hd_t = staff_headers(xml_tunings).expect("headers tunings");
        #[cfg(feature = "bekern")]
        {
            let (toks, _) = crate::bekern::to_bekern_full(&_ev_t, &_hd_t).expect("bekern tunings");
            assert!(
                toks.iter().any(|t| t == "tuning-guitar-std"),
                "missing tuning-guitar-std: {toks:?}"
            );
            assert!(
                toks.iter().any(|t| t == "tuning-lute-ren"),
                "missing tuning-lute-ren: {toks:?}"
            );
            let dec = crate::decode::decode_bekern(&toks.join(" ")).expect("decode tunings");
            assert_eq!(
                dec.parts[0]
                    .full
                    .as_deref()
                    .and_then(|f| f.staff_tuning.as_deref()),
                Some("tuning-guitar-std")
            );
            assert_eq!(
                dec.parts[1]
                    .full
                    .as_deref()
                    .and_then(|f| f.staff_tuning.as_deref()),
                Some("tuning-lute-ren")
            );
            // Verify Renaissance lute open string 1 reconciles to G4 (MIDI 67), not E4 (MIDI 64)!
            assert_eq!(dec.parts[1].notes[0].pitch.as_deref(), Some("G4"));
            let (sc, mut losses) = crate::parse_score(&dec).expect("parse tunings");
            let out_xml = crate::to_musicxml(&sc, &mut losses);
            assert!(
                out_xml.contains(r#"<staff-tuning line="1"><tuning-step>E</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>"#),
                "missing guitar tuning XML:\n{out_xml}"
            );
            assert!(
                out_xml.contains(r#"<staff-tuning line="1"><tuning-step>G</tuning-step><tuning-octave>2</tuning-octave></staff-tuning>"#),
                "missing lute tuning XML:\n{out_xml}"
            );
        }
    }

    #[test]
    fn self_closing_measure_elements_do_not_swallow_following_notes() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <attributes/>
      <note/>
      <backup/>
      <forward/>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <attributes/>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let evs = bekern_events(xml).expect("import self-closing tags");
        let pitched: Vec<_> = evs.iter().filter_map(|e| e.pitch).collect();
        assert_eq!(
            pitched.len(),
            2,
            "self-closing tags swallowed notes: {evs:?}"
        );
        assert_eq!(pitched[0].0, 'C');
        assert_eq!(pitched[1].0, 'D');
    }

    #[test]
    fn phase8_v4_import_and_no_phantom_fine_roundtrip() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time symbol="dotted-note"><beats>2</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><segno smufl="segnoSerpent2"/></direction-type></direction>
      <direction placement="below"><direction-type><dynamics><ppppp/></dynamics></direction-type></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><stem>double</stem><notations><technical><string>7</string></technical></notations></note>
    </measure>
    <measure number="2">
      <direction placement="above"><direction-type><coda smufl="codaSquare"/></direction-type></direction>
      <direction placement="below"><direction-type><dynamics><other-dynamics>ffp</other-dynamics></dynamics></direction-type></direction>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><notations><technical><string>8</string></technical></notations></note>
    </measure>
    <measure number="3">
      <direction placement="above"><direction-type><words>D.S.S. al Fine</words></direction-type><sound dalsegno="yes" fine="yes"/></direction>
      <direction placement="below"><direction-type><dynamics><sfzp/></dynamics></direction-type></direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <barline location="right"><bar-style>light-heavy</bar-style><repeat direction="backward" times="3"/></barline>
    </measure>
  </part>
</score-partwise>"#;
        let _evs = bekern_events(xml).expect("import phase8");
        let _hds = staff_headers(xml).expect("headers phase8");
        #[cfg(feature = "bekern")]
        {
            let (toks, _) = crate::bekern::to_bekern_v4(&_evs, &_hds).expect("v4 emit");
            let joined = toks.join(" ");
            assert!(
                toks.iter().any(|t| t == "time-denom-dotted-note"),
                "missing time-denom-dotted-note: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "segno-double"),
                "missing segno-double: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "coda-double"),
                "missing coda-double: {joined}"
            );
            assert!(
                !toks.iter().any(|t| t == "Segno"),
                "phantom Segno alongside segno-double: {joined}"
            );
            assert!(
                !toks.iter().any(|t| t == "Coda"),
                "phantom Coda alongside coda-double: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "dyn-ppppp"),
                "missing dyn-ppppp: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "dyn-ffp"),
                "missing dyn-ffp: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "dyn-sfzp"),
                "missing dyn-sfzp: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "stem-double"),
                "missing stem-double: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "pstr-7"),
                "missing pstr-7: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "pstr-8"),
                "missing pstr-8: {joined}"
            );
            assert!(
                toks.iter().any(|t| t == "nav-dss-al-fine"),
                "missing nav-dss-al-fine: {joined}"
            );
            assert!(
                !toks.iter().any(|t| t == "Fine"),
                "phantom Fine emitted with nav-dss-al-fine: {joined}"
            );
            assert!(
                !toks.iter().any(|t| t == "D.S."),
                "phantom D.S. emitted with nav-dss-al-fine: {joined}"
            );
            assert!(
                joined.contains("rep-count 3"),
                "missing rep-count 3 in m3: {joined}"
            );

            let dec = crate::decode::decode_bekern(&joined).expect("decode phase8");
            let (sc, mut losses) = crate::parse_score(&dec).expect("parse phase8");
            let out_xml = crate::to_musicxml(&sc, &mut losses);
            assert!(
                out_xml.contains("times=\"3\""),
                "missing times=3 in MusicXML:\n{out_xml}"
            );
        }
    }

    #[test]
    fn post_backup_pedal_harmony_and_fb_attach_to_cursor_onsets_not_retrostamped() {
        // Modeled on `yczenie` m.9: note at onset 0 + note at onset 2 + <backup> +
        // <pedal type="start"/> at onset 0 + <forward> + <pedal type="stop"/> at onset 2.
        // Neither pedal may retro-stamp onto last_plain back-to-back at onset 0!
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><type>half</type><staff>2</staff></note>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>2</duration><voice>2</voice><type>half</type><staff>2</staff></note>
      <backup><duration>4</duration></backup>
      <direction placement="below">
        <direction-type><pedal type="start" sign="yes"/></direction-type>
        <staff>2</staff>
      </direction>
      <harmony>
        <root><root-step>C</root-step></root>
        <kind>major</kind>
        <staff>1</staff>
      </harmony>
      <figured-bass>
        <figure><figure-number>6</figure-number><suffix>natural</suffix></figure>
        <staff>2</staff>
      </figured-bass>
      <forward><duration>2</duration></forward>
      <direction placement="below">
        <direction-type><pedal type="stop"/></direction-type>
        <staff>2</staff>
      </direction>
      <harmony>
        <root><root-step>G</root-step></root>
        <kind>dominant</kind>
        <staff>1</staff>
      </harmony>
      <figured-bass>
        <figure><figure-number>5</figure-number></figure>
        <staff>2</staff>
      </figured-bass>
    </measure>
  </part>
</score-partwise>"#;

        let events = bekern_events(xml).expect("import post-backup directions/harmony/fb");
        assert_eq!(events.len(), 4);
        // Staff 1: onset 0 has C, onset 2 has G7
        let s1_0 = events
            .iter()
            .find(|e| e.staff == 0 && (e.onset - 0.0).abs() < 1e-6)
            .unwrap();
        let s1_2 = events
            .iter()
            .find(|e| e.staff == 0 && (e.onset - 2.0).abs() < 1e-6)
            .unwrap();
        assert_eq!(
            s1_0.full
                .as_ref()
                .map(|f| f.text_spans.clone())
                .unwrap_or_default(),
            vec![("<harm>".to_string(), "C".to_string())]
        );
        assert_eq!(
            s1_2.full
                .as_ref()
                .map(|f| f.text_spans.clone())
                .unwrap_or_default(),
            vec![("<harm>".to_string(), "G7".to_string())]
        );
        // Staff 2: onset 0 has pedal-start + 6n, onset 2 has pedal-stop + 5
        let s2_0 = events
            .iter()
            .find(|e| e.staff == 1 && (e.onset - 0.0).abs() < 1e-6)
            .unwrap();
        let s2_2 = events
            .iter()
            .find(|e| e.staff == 1 && (e.onset - 2.0).abs() < 1e-6)
            .unwrap();
        assert_eq!(
            s2_0.full
                .as_ref()
                .map(|f| f.pedals.clone())
                .unwrap_or_default(),
            vec!["pedal-start".to_string()]
        );
        assert_eq!(
            s2_2.full
                .as_ref()
                .map(|f| f.pedals.clone())
                .unwrap_or_default(),
            vec!["pedal-stop".to_string()]
        );
        assert_eq!(
            s2_0.full
                .as_ref()
                .map(|f| f.text_spans.clone())
                .unwrap_or_default(),
            vec![("<fb>".to_string(), "6n".to_string())]
        );
        assert_eq!(
            s2_2.full
                .as_ref()
                .map(|f| f.text_spans.clone())
                .unwrap_or_default(),
            vec![("<fb>".to_string(), "5".to_string())]
        );

        // Also verify single-staff post-<backup> where a whole note sits at onset 0 in another voice:
        // `yczenie` m.9 shape where last_plain is at onset 0 (whole note) after <backup>, followed by
        // another <backup> + <pedal start> at 0 + <forward>2 + <pedal stop> at 2!
        let xml_single = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type></note>
      <backup><duration>4</duration></backup>
      <direction placement="below">
        <direction-type><pedal type="start" sign="yes"/></direction-type>
      </direction>
      <forward><duration>2</duration></forward>
      <direction placement="below">
        <direction-type><pedal type="stop"/></direction-type>
      </direction>
    </measure>
  </part>
</score-partwise>"#;

        let ev_single = bekern_events(xml_single).expect("import single-staff post-backup pedal");
        let starts: Vec<f64> = ev_single
            .iter()
            .filter(|e| {
                e.full
                    .as_deref()
                    .is_some_and(|f| f.pedals.iter().any(|p| p == "pedal-start"))
            })
            .map(|e| e.onset)
            .collect();
        let stops: Vec<f64> = ev_single
            .iter()
            .filter(|e| {
                e.full
                    .as_deref()
                    .is_some_and(|f| f.pedals.iter().any(|p| p == "pedal-stop"))
            })
            .map(|e| e.onset)
            .collect();
        assert_eq!(starts, vec![0.0]);
        assert_eq!(stops, vec![2.0]);
    }

    #[test]
    fn r3_tempo_vs_dir_classification_no_false_positives() {
        for dir_txt in [
            "8va",
            "pizz.",
            "arco",
            "a 2",
            "Solo",
            "con sord.",
            "Molto espressivo",
            "Tacet",
            "Bis",
            "2x",
            "Ped.",
        ] {
            let xml = format!(
                r#"<direction placement="above"><direction-type><words>{dir_txt}</words></direction-type></direction>"#
            );
            let dev = super::parse_direction(&xml);
            assert_eq!(
                dev.text_spans,
                vec![("<dir>".to_string(), dir_txt.to_string())],
                "expected <dir> for {dir_txt:?}"
            );
        }
        for tempo_txt in [
            "Molto allegro",
            "Sehr langsam",
            "Allegro ma non troppo",
            "Con brio",
            "Poco sostenuto",
        ] {
            let xml = format!(
                r#"<direction placement="above"><direction-type><words>{tempo_txt}</words></direction-type></direction>"#
            );
            let dev = super::parse_direction(&xml);
            assert_eq!(
                dev.text_spans,
                vec![("<tempo>".to_string(), tempo_txt.to_string())],
                "expected <tempo> for {tempo_txt:?}"
            );
        }
        // Non-keyword `placement="above"` `<words>` ("Bright jazz") promotes to `<tempo>`
        // strictly at opening tempo position (measure 1, onset 0), and stays `<dir>` mid-piece.
        let bright_jazz_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <direction placement="above"><direction-type><words>Bright jazz</words></direction-type></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
    <measure number="2">
      <direction placement="above"><direction-type><words>Bright jazz</words></direction-type></direction>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;
        let bj_evs = super::bekern_events(bright_jazz_xml).expect("bright jazz bekern_events");
        assert_eq!(
            bj_evs[0].full.as_deref().unwrap().text_spans,
            vec![("<tempo>".to_string(), "Bright jazz".to_string())]
        );
        assert_eq!(
            bj_evs[1].full.as_deref().unwrap().text_spans,
            vec![("<dir>".to_string(), "Bright jazz".to_string())]
        );
    }

    #[test]
    fn parse_harmony_exhaustive_nc_german_solfege_use_symbols_degree_dedup_and_o() {
        // 1. No Chord variants on kind="none"
        for nc in [
            r#"<harmony><kind text="No Chord">none</kind></harmony>"#,
            r#"<harmony><root><root-step text="">C</root-step></root><kind text="no chord">none</kind></harmony>"#,
            r#"<harmony><kind text="NC">none</kind></harmony>"#,
            r#"<harmony><kind text="n.c.">none</kind></harmony>"#,
        ] {
            assert_eq!(super::parse_harmony(nc).as_deref(), Some("N.C."), "nc={nc}");
        }

        // 2. German & Solfège printed root stripping (zero double-roots like BHm7, BbB, F#Fism7, GSolM)
        let german_solfege = [
            (
                r#"<harmony><root><root-step>B</root-step></root><kind text="Hm7">minor-seventh</kind></harmony>"#,
                "Bm7",
            ),
            (
                r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="B">major</kind></harmony>"#,
                "Bb",
            ),
            (
                r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="Bm7">minor-seventh</kind></harmony>"#,
                "Bbm7",
            ),
            (
                r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="Bbm7">minor-seventh</kind></harmony>"#,
                "Bbm7",
            ),
            (
                r#"<harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="Fism7">minor-seventh</kind></harmony>"#,
                "F#m7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step><root-alter>1</root-alter></root><kind text="Cis7">dominant</kind></harmony>"#,
                "C#7",
            ),
            (
                r#"<harmony><root><root-step>E</root-step><root-alter>-1</root-alter></root><kind text="Es7">dominant</kind></harmony>"#,
                "Eb7",
            ),
            (
                r#"<harmony><root><root-step>A</root-step><root-alter>-1</root-alter></root><kind text="Asmaj7">major-seventh</kind></harmony>"#,
                "Abmaj7",
            ),
            (
                r#"<harmony><root><root-step>D</root-step><root-alter>-1</root-alter></root><kind text="Des">major</kind></harmony>"#,
                "Db",
            ),
            (
                r#"<harmony><root><root-step>G</root-step><root-alter>-1</root-alter></root><kind text="Ges7">dominant</kind></harmony>"#,
                "Gb7",
            ),
            (
                r#"<harmony><root><root-step>G</root-step></root><kind text="SolM">major</kind></harmony>"#,
                "GM",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="Do7">dominant</kind></harmony>"#,
                "C7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="Utm7">minor-seventh</kind></harmony>"#,
                "Cm7",
            ),
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="Rém7">minor-seventh</kind></harmony>"#,
                "Dm7",
            ),
            (
                r#"<harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="Fa#m7">minor-seventh</kind></harmony>"#,
                "F#m7",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Lam7">minor-seventh</kind></harmony>"#,
                "Am7",
            ),
            (
                r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="Sib7">dominant</kind></harmony>"#,
                "Bb7",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Mi">major</kind></harmony>"#,
                "E",
            ),
            // English minor suffix `Mi7`/`Min7` on E must NOT strip `Mi`!
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Mi7">minor-seventh</kind></harmony>"#,
                "EMi7",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Min7">minor-seventh</kind></harmony>"#,
                "EMin7",
            ),
            // German/Solfège bass normalization without `/H/B` or `/Sol/G` duplication
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Am/H">minor</kind><bass><bass-step>B</bass-step></bass></harmony>"#,
                "Am/B",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="Do/Sol">major</kind><bass><bass-step>G</bass-step></bass></harmony>"#,
                "C/G",
            ),
        ];
        for (xml, expected) in german_solfege {
            assert_eq!(
                super::parse_harmony(xml).as_deref(),
                Some(expected),
                "xml={xml}"
            );
        }

        // 3. use-symbols="yes" with text="7"/"9"/"" (5.24% real-world MusicXML bug!)
        let use_sym_cases = [
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">minor-seventh</kind></harmony>"#,
                "Cm7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="9" use-symbols="yes">minor-ninth</kind></harmony>"#,
                "Cm9",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">major-seventh</kind></harmony>"#,
                "Cmaj7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">half-diminished</kind></harmony>"#,
                "Cm7b5",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">diminished-seventh</kind></harmony>"#,
                "Cdim7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">augmented-seventh</kind></harmony>"#,
                "Caug7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7" use-symbols="yes">major-minor</kind></harmony>"#,
                "Cm(maj7)",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="" use-symbols="yes">major-seventh</kind></harmony>"#,
                "Cmaj7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7(b9)" use-symbols="yes">minor-seventh</kind></harmony>"#,
                "Cm7(b9)",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="m7" use-symbols="yes">minor-seventh</kind></harmony>"#,
                "Cm7",
            ),
        ];
        for (xml, expected) in use_sym_cases {
            assert_eq!(
                super::parse_harmony(xml).as_deref(),
                Some(expected),
                "xml={xml}"
            );
        }

        // 4. Duplicate <degree> suppression for -5/+5/-9/+9/+11/-13, 7+, omit5, addb9
        let dedup_cases = [
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7-9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>"#,
                "C7-9",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="m7-5">half-diminished</kind><degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>"#,
                "Cm7-5",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7+5">augmented-seventh</kind><degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>"#,
                "C7+5",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7+9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>"#,
                "C7+9",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="maj7+11">major-seventh</kind><degree><degree-value>11</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>"#,
                "Cmaj7+11",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7-13">dominant</kind><degree><degree-value>13</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>"#,
                "C7-13",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7+">augmented-seventh</kind><degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree></harmony>"#,
                "C7+",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="omit5">major</kind><degree><degree-value>5</degree-value><degree-alter>0</degree-alter><degree-type>subtract</degree-type></degree></harmony>"#,
                "Comit5",
            ),
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="7b9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>add</degree-type></degree></harmony>"#,
                "C7b9",
            ),
        ];
        for (xml, expected) in dedup_cases {
            assert_eq!(
                super::parse_harmony(xml).as_deref(),
                Some(expected),
                "xml={xml}"
            );
        }

        // 5. Uppercase 'O' diminished + Unicode ▲, ∅, −
        assert_eq!(
            super::parse_harmony(r#"<harmony><root><root-step>C</root-step></root><kind text="O">diminished</kind></harmony>"#).as_deref(),
            Some("Cdim")
        );
        assert_eq!(
            super::parse_harmony(r#"<harmony><root><root-step>C</root-step></root><kind text="O7">diminished-seventh</kind></harmony>"#).as_deref(),
            Some("Cdim7")
        );
        assert_eq!(
            super::parse_harmony(r#"<harmony><root><root-step>C</root-step></root><kind text="▲">major-seventh</kind></harmony>"#).as_deref(),
            Some("Cmaj7")
        );
        assert_eq!(
            super::parse_harmony(r#"<harmony><root><root-step>D</root-step></root><kind text="∅7">half-diminished</kind></harmony>"#).as_deref(),
            Some("Dm7b5")
        );
    }

    #[test]
    fn parse_harmony_generalized_solfege_german_english_collisions_use_symbols_and_shorthands() {
        // 1. English chords starting with Solfège / German substrings must NEVER be mangled.
        let english_collision_cases = [
            // `Fa*` English collisions (`Fadd*`, `Faug*`, `Falt`)
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fadd2">major</kind></harmony>"#,
                "Fadd2",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fadd4">major</kind></harmony>"#,
                "Fadd4",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fadd4">major</kind><degree><degree-value>4</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#,
                "Fadd4",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fadd6">major</kind></harmony>"#,
                "Fadd6",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fadd9">major</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#,
                "Fadd9",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fadd11">major</kind><degree><degree-value>11</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#,
                "Fadd11",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fadd13">major</kind><degree><degree-value>13</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree></harmony>"#,
                "Fadd13",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Faug">augmented</kind></harmony>"#,
                "Faug",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Faug7">augmented-seventh</kind></harmony>"#,
                "Faug7",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Falt">dominant</kind></harmony>"#,
                "Falt",
            ),
            // `Do*` English collisions (`Domit3`, `Domit5`, `Domit1`)
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="Domit3">major</kind></harmony>"#,
                "Domit3",
            ),
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="Domit5">major</kind><degree><degree-value>5</degree-value><degree-alter>0</degree-alter><degree-type>subtract</degree-type></degree></harmony>"#,
                "Domit5",
            ),
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="omit3">major</kind></harmony>"#,
                "Domit3",
            ),
            // `Es*` / `As*` English collisions (`Esus2`, `Esus4`, `E7sus4`, `Asus2`, `Asus4`)
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Esus2">suspended-second</kind></harmony>"#,
                "Esus2",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Esus4">suspended-fourth</kind></harmony>"#,
                "Esus4",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="E7sus4">suspended-fourth</kind></harmony>"#,
                "E7sus4",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Asus2">suspended-second</kind></harmony>"#,
                "Asus2",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Asus4">suspended-fourth</kind></harmony>"#,
                "Asus4",
            ),
            // Lowercase `A*` / `D*` English collisions
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Aaug">augmented</kind></harmony>"#,
                "Aaug",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Aadd9">major</kind></harmony>"#,
                "Aadd9",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Aalt">dominant</kind></harmony>"#,
                "Aalt",
            ),
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="Ddim">diminished</kind></harmony>"#,
                "Ddim",
            ),
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="Ddim7">diminished-seventh</kind></harmony>"#,
                "Ddim7",
            ),
            // `Bb5` (B + b5 vs Bb + 5)
            (
                r#"<harmony><root><root-step>B</root-step></root><kind text="b5">major</kind></harmony>"#,
                "Bb5",
            ),
            (
                r#"<harmony><root><root-step>B</root-step></root><kind text="(b5)">major</kind></harmony>"#,
                "B(b5)",
            ),
            (
                r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="Bb5">power</kind></harmony>"#,
                "Bb5",
            ),
            (
                r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="5">power</kind></harmony>"#,
                "Bb5",
            ),
            // `Cmin7`, `Emin7`, and `Mi` non-stripping on E minor
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="Cmin7">minor-seventh</kind></harmony>"#,
                "Cmin7",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Emin7">minor-seventh</kind></harmony>"#,
                "Emin7",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="min7">minor-seventh</kind></harmony>"#,
                "Emin7",
            ),
            // `Solo` must NOT strip `Sol` leaving `o` (diminished)!
            (
                r#"<harmony><root><root-step>G</root-step></root><kind text="Solo">major</kind></harmony>"#,
                "GSolo",
            ),
            // `omit` must not collide with `o` (diminished) across roots
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="Comit3">major</kind></harmony>"#,
                "Comit3",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fomit5">major</kind></harmony>"#,
                "Fomit5",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Aomit1">major</kind></harmony>"#,
                "Aomit1",
            ),
        ];
        for (xml, expected) in english_collision_cases {
            assert_eq!(
                super::parse_harmony(xml).as_deref(),
                Some(expected),
                "xml={xml}"
            );
        }
        assert_eq!(
            super::parse_harmony(r#"<harmony><kind text="Solo">none</kind></harmony>"#),
            None
        );

        // 2. Genuine Solfège & German roots + basses
        let genuine_solfege_german = [
            // Solfège
            (
                r#"<harmony><root><root-step>C</root-step></root><kind text="Do">major</kind></harmony>"#,
                "C",
            ),
            (
                r#"<harmony><root><root-step>C</root-step><root-alter>1</root-alter></root><kind text="Do#m7">minor-seventh</kind></harmony>"#,
                "C#m7",
            ),
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="Ré">major</kind></harmony>"#,
                "D",
            ),
            (
                r#"<harmony><root><root-step>D</root-step></root><kind text="Re7">dominant</kind></harmony>"#,
                "D7",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Mi">major</kind></harmony>"#,
                "E",
            ),
            (
                r#"<harmony><root><root-step>E</root-step></root><kind text="Mim7">minor-seventh</kind></harmony>"#,
                "Em7",
            ),
            (
                r#"<harmony><root><root-step>F</root-step></root><kind text="Fa">major</kind></harmony>"#,
                "F",
            ),
            (
                r#"<harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="Fa#m7b5">half-diminished</kind></harmony>"#,
                "F#m7b5",
            ),
            (
                r#"<harmony><root><root-step>G</root-step></root><kind text="Sol">major</kind></harmony>"#,
                "G",
            ),
            (
                r#"<harmony><root><root-step>G</root-step></root><kind text="Sol7">dominant</kind></harmony>"#,
                "G7",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="La">major</kind></harmony>"#,
                "A",
            ),
            (
                r#"<harmony><root><root-step>A</root-step></root><kind text="Lam7">minor-seventh</kind></harmony>"#,
                "Am7",
            ),
            (
                r#"<harmony><root><root-step>B</root-step></root><kind text="Si">major</kind></harmony>"#,
                "B",
            ),
            (
                r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="Sib7">dominant</kind></harmony>"#,
                "Bb7",
            ),
            // German
            (
                r#"<harmony><root><root-step>B</root-step></root><kind text="H">major</kind></harmony>"#,
                "B",
            ),
            (
                r#"<harmony><root><root-step>B</root-step></root><kind text="Hm7">minor-seventh</kind></harmony>"#,
                "Bm7",
            ),
            (
                r#"<harmony><root><root-step>B</root-step></root><kind text="H7">dominant</kind></harmony>"#,
                "B7",
            ),
            (
                r#"<harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="Fis">major</kind></harmony>"#,
                "F#",
            ),
            (
                r#"<harmony><root><root-step>F</root-step><root-alter>1</root-alter></root><kind text="Fism7">minor-seventh</kind></harmony>"#,
                "F#m7",
            ),
            (
                r#"<harmony><root><root-step>C</root-step><root-alter>1</root-alter></root><kind text="Cis7">dominant</kind></harmony>"#,
                "C#7",
            ),
            (
                r#"<harmony><root><root-step>E</root-step><root-alter>-1</root-alter></root><kind text="Es">major</kind></harmony>"#,
                "Eb",
            ),
            (
                r#"<harmony><root><root-step>E</root-step><root-alter>-1</root-alter></root><kind text="Esmaj7">major-seventh</kind></harmony>"#,
                "Ebmaj7",
            ),
            (
                r#"<harmony><root><root-step>A</root-step><root-alter>-1</root-alter></root><kind text="As7">dominant</kind></harmony>"#,
                "Ab7",
            ),
            (
                r#"<harmony><root><root-step>D</root-step><root-alter>-1</root-alter></root><kind text="Des">major</kind></harmony>"#,
                "Db",
            ),
            (
                r#"<harmony><root><root-step>G</root-step><root-alter>-1</root-alter></root><kind text="Ges">major</kind></harmony>"#,
                "Gb",
            ),
        ];
        for (xml, expected) in genuine_solfege_german {
            assert_eq!(
                super::parse_harmony(xml).as_deref(),
                Some(expected),
                "xml={xml}"
            );
        }

        // 3. Parameterized `use-symbols="yes"` across all 7 kinds x 4 texts x multiple roots
        let roots = [("C", 0, "C"), ("F", 1, "F#"), ("B", -1, "Bb")];
        let use_sym_matrix = [
            ("major-seventh", "7", "maj7"),
            ("major-seventh", "9", "maj9"),
            ("major-seventh", "6", "maj6"),
            ("major-seventh", "", "maj7"),
            ("minor-seventh", "7", "m7"),
            ("minor-seventh", "9", "m9"),
            ("minor-seventh", "6", "m6"),
            ("minor-seventh", "", "m7"),
            ("half-diminished", "7", "m7b5"),
            ("half-diminished", "9", "m7b5add9"),
            ("half-diminished", "6", "m7b5add6"),
            ("half-diminished", "", "m7b5"),
            ("diminished-seventh", "7", "dim7"),
            ("diminished-seventh", "9", "dim9"),
            ("diminished-seventh", "6", "dim6"),
            ("diminished-seventh", "", "dim7"),
            ("major-minor", "7", "m(maj7)"),
            ("major-minor", "9", "m(maj9)"),
            ("major-minor", "6", "m(maj6)"),
            ("major-minor", "", "m(maj7)"),
            ("suspended-fourth", "7", "7sus4"),
            ("suspended-fourth", "9", "9sus4"),
            ("suspended-fourth", "6", "6sus4"),
            ("suspended-fourth", "", "sus4"),
            ("dominant", "7", "7"),
            ("dominant", "9", "9"),
            ("dominant", "6", "6"),
            ("dominant", "", "7"),
        ];
        for (step, alt, root_label) in roots {
            let alter_xml = if alt == 0 {
                String::new()
            } else {
                format!("<root-alter>{alt}</root-alter>")
            };
            for (kind, text, exp_suffix) in use_sym_matrix {
                let xml = format!(
                    r#"<harmony><root><root-step>{step}</root-step>{alter_xml}</root><kind text="{text}" use-symbols="yes">{kind}</kind></harmony>"#
                );
                let expected = format!("{root_label}{exp_suffix}");
                assert_eq!(
                    super::parse_harmony(&xml).as_deref(),
                    Some(expected.as_str()),
                    "use-symbols matrix failed for {xml}"
                );
            }
        }

        // 4. Parameterized Unicode symbols across multiple roots
        for (step, alt, root_label) in [("C", 0, "C"), ("F", 1, "F#"), ("B", -1, "Bb")] {
            let alter_xml = if alt == 0 {
                String::new()
            } else {
                format!("<root-alter>{alt}</root-alter>")
            };
            for tri in ["Δ", "△", "▲", "▵"] {
                let xml = format!(
                    r#"<harmony><root><root-step>{step}</root-step>{alter_xml}</root><kind text="{tri}">major-seventh</kind></harmony>"#
                );
                assert_eq!(
                    super::parse_harmony(&xml).as_deref(),
                    Some(format!("{root_label}maj7").as_str())
                );
            }
            for hd in ["ø", "Ø", "∅", "⌀", "ø7", "Ø7", "∅7", "⌀7"] {
                let xml = format!(
                    r#"<harmony><root><root-step>{step}</root-step>{alter_xml}</root><kind text="{hd}">half-diminished</kind></harmony>"#
                );
                assert_eq!(
                    super::parse_harmony(&xml).as_deref(),
                    Some(format!("{root_label}m7b5").as_str())
                );
            }
            for (dim_sym, kind, sfx) in [
                ("°", "diminished", "dim"),
                ("º", "diminished", "dim"),
                ("o", "diminished", "dim"),
                ("O", "diminished", "dim"),
                ("°7", "diminished-seventh", "dim7"),
                ("º7", "diminished-seventh", "dim7"),
                ("o7", "diminished-seventh", "dim7"),
                ("O7", "diminished-seventh", "dim7"),
            ] {
                let xml = format!(
                    r#"<harmony><root><root-step>{step}</root-step>{alter_xml}</root><kind text="{dim_sym}">{kind}</kind></harmony>"#
                );
                assert_eq!(
                    super::parse_harmony(&xml).as_deref(),
                    Some(format!("{root_label}{sfx}").as_str())
                );
            }
            for dash in ["−", "–", "—"] {
                let xml = format!(
                    r#"<harmony><root><root-step>{step}</root-step>{alter_xml}</root><kind text="{dash}7">minor-seventh</kind></harmony>"#
                );
                assert_eq!(
                    super::parse_harmony(&xml).as_deref(),
                    Some(format!("{root_label}-7").as_str())
                );
            }
        }
        assert_eq!(
            super::parse_harmony(r#"<harmony><root><root-step>B</root-step><root-alter>-1</root-alter></root><kind text="B♭m(♮7)/F♯">major-minor</kind><bass><bass-step>F</bass-step><bass-alter>1</bass-alter></bass></harmony>"#).as_deref(),
            Some("Bbm(n7)/F#")
        );

        // 5. Shorthands & duplicate <degree> suppression across multiple roots
        for (step, alt, root_label) in [("C", 0, "C"), ("G", 0, "G"), ("B", -1, "Bb")] {
            let alter_xml = if alt == 0 {
                String::new()
            } else {
                format!("<root-alter>{alt}</root-alter>")
            };
            let shorthands = [
                (r#"text="7M">major-seventh"#, "7M"),
                (r#"text="(maj7)">major-seventh"#, "(maj7)"),
                (
                    r#"text="m7(11)">minor-seventh</kind><degree><degree-value>11</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree"#,
                    "m7(11)",
                ),
                (
                    r#"text="+(maj7)">major-seventh</kind><degree><degree-value>5</degree-value><degree-alter>1</degree-alter><degree-type>alter</degree-type></degree"#,
                    "+(maj7)",
                ),
                (
                    r#"text="7/9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree"#,
                    "7/9",
                ),
                (
                    r#"text="7/b9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree"#,
                    "7/b9",
                ),
                (r#"text="(ped)">pedal"#, "(ped)"),
                (
                    r#"text="add9">major</kind><degree><degree-value>9</degree-value><degree-alter>0</degree-alter><degree-type>add</degree-type></degree"#,
                    "add9",
                ),
                (
                    r#"text="7b9">dominant</kind><degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree"#,
                    "7b9",
                ),
            ];
            for (body, exp_sfx) in shorthands {
                let xml = if body.contains("</kind>") {
                    format!(
                        "<harmony><root><root-step>{step}</root-step>{alter_xml}</root><kind {body}></harmony>"
                    )
                } else {
                    format!(
                        "<harmony><root><root-step>{step}</root-step>{alter_xml}</root><kind {body}></kind></harmony>"
                    )
                };
                assert_eq!(
                    super::parse_harmony(&xml).as_deref(),
                    Some(format!("{root_label}{exp_sfx}").as_str()),
                    "shorthand failed for {xml}"
                );
            }
        }
    }

    #[test]
    fn wave2_slash_beat_dur_non_quarter_and_opening_tag_id_slice() {
        // 1. <slash> in 6/8 and 3/2 emits beat_dur = 4.0 / beat_type so total duration matches measure
        let xml_6_8 = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Rhythm</part-name><midi-instrument id="P1-I1"><midi-program>1</midi-program></midi-instrument></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>6</beats><beat-type>8</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
        <measure-style><slash type="start"/></measure-style>
      </attributes>
      <note><rest measure="yes"/><duration>6</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#;
        let evs_6_8 = super::bekern_events(xml_6_8).expect("bekern_events 6/8 slash");
        assert_eq!(evs_6_8.len(), 6);
        let sum_6_8: f64 = evs_6_8.iter().map(|n| n.dur_beats).sum();
        assert!((sum_6_8 - 3.0).abs() < 1e-6, "6/8 slash sum = {sum_6_8}");
        assert!((evs_6_8[5].onset - 2.5).abs() < 1e-6);

        let doc_6_8 = super::parse_document(xml_6_8).expect("parse 6/8 slash");
        assert_eq!(doc_6_8.parts[0].name, "Rhythm");

        // 2. <part> without id attribute must not pick up inner element's id="..."
        let xml_inner_id = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Lead</part-name></score-part></part-list>
  <part>
    <measure number="1" id="P1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>
    </measure>
  </part>
</score-partwise>"#;
        let doc_inner = super::parse_document(xml_inner_id).expect("parse missing part id");
        assert_eq!(doc_inner.parts[0].name, "Part");
    }

    #[test]
    fn colocated_above_words_with_sibling_sound_tempo_or_metronome_roundtrips_to_staff1_above() {
        use crate::bekern::{to_bekern_full, to_bekern_v5};
        use crate::decode::decode_bekern_unmerged;
        use crate::{parse_score, to_musicxml};

        // 1. Separate <direction placement="above"><words>Tempo Di Marcia</words></direction>
        //    (and non-wordlist <words>Con slancio</words>, plus negative controls:
        //    placement="below", staff=2, and non-colocated beat) at (measure 1, onset 0.25)
        //    with sibling <sound tempo="120"/> and <metronome> on a 2-staff piano score.
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>2</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><rest/><duration>1</duration><voice>1</voice><type>16th</type><staff>1</staff></note>
      <direction placement="above">
        <direction-type><words>Tempo Di Marcia</words></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="above">
        <direction-type><words>Con slancio</words></direction-type>
      </direction>
      <direction placement="below">
        <direction-type><words>dolce</words></direction-type>
        <staff>1</staff>
      </direction>
      <direction placement="above">
        <direction-type><words>Con affetto</words></direction-type>
        <staff>2</staff>
      </direction>
      <direction placement="above">
        <direction-type><words/></direction-type>
        <staff>1</staff>
        <sound tempo="120"/>
      </direction>
      <direction placement="above">
        <direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>100</per-minute></metronome></direction-type>
        <staff>1</staff>
        <sound tempo="100"/>
      </direction>
      <note><pitch><step>A</step><octave>4</octave></pitch><duration>3</duration><voice>1</voice><type>eighth</type><dot/><staff>1</staff></note>
      <direction placement="above">
        <direction-type><words>Con anima</words></direction-type>
        <staff>1</staff>
      </direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <note><pitch><step>A</step><octave>2</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type><staff>2</staff></note>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>quarter</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"#;

        let evs = super::bekern_events(xml).expect("bekern_events");
        let hds = super::staff_headers(xml).expect("staff_headers");

        let a4 = evs
            .iter()
            .find(|e| e.pitch == Some(('A', 4, 0)))
            .expect("A4 event");
        let a4_spans = &a4.full.as_deref().expect("A4 full ext").text_spans;
        assert!(
            a4_spans.iter().any(|(tag, txt)| tag == "<tempo>" && txt == "Tempo Di Marcia"),
            "Tempo Di Marcia must encode as <tempo>: {a4_spans:?}"
        );
        assert!(
            a4_spans.iter().any(|(tag, txt)| tag == "<tempo>" && txt == "Con slancio"),
            "Non-wordlist co-located placement=above <words> with unspecified staff must promote to <tempo>: {a4_spans:?}"
        );
        assert!(
            a4_spans.iter().any(|(tag, txt)| tag == "<dir>" && txt == "dolce"),
            "placement=below <words> at same onset must remain <dir>: {a4_spans:?}"
        );

        let a2 = evs
            .iter()
            .find(|e| e.pitch == Some(('A', 2, 0)))
            .expect("A2 event");
        let a2_spans = &a2.full.as_deref().expect("A2 full ext").text_spans;
        assert!(
            a2_spans.iter().any(|(tag, txt)| tag == "<dir>" && txt == "Con affetto"),
            "staff=2 <words> at same onset must remain <dir>: {a2_spans:?}"
        );

        let c5 = evs
            .iter()
            .find(|e| e.pitch == Some(('C', 5, 0)))
            .expect("C5 event");
        let c5_spans = &c5.full.as_deref().expect("C5 full ext").text_spans;
        assert!(
            c5_spans.iter().any(|(tag, txt)| tag == "<dir>" && txt == "Con anima"),
            "Non-colocated <words> at a different onset in the same measure must remain <dir>: {c5_spans:?}"
        );

        // Round-trip through full and v5 beKern -> decode.rs -> to_musicxml:
        // Tempo headings must land on staff=1 with placement="above".
        for (label, toks) in [
            ("full", to_bekern_full(&evs, &hds).expect("to_bekern_full").0),
            ("v5", to_bekern_v5(&evs, &hds).expect("to_bekern_v5").0),
        ] {
            let stream = toks.join(" ");
            let dec = decode_bekern_unmerged(&stream).expect("decode");
            assert!(
                dec.parts[0].measure_attrs[0].timed_events.iter().any(|te| {
                    matches!(te.kind.as_str(), "tempo" | "tempo_v5")
                        && (te.value.contains("Tempo Di Marcia") || te.value.contains("tempo-di-marcia"))
                }),
                "{label}: Tempo Di Marcia missing from staff 0 timed_events: {:?}",
                dec.parts[0].measure_attrs[0].timed_events
            );
            assert!(
                dec.parts[0].measure_attrs[0]
                    .timed_events
                    .iter()
                    .any(|te| te.kind == "tempo" && te.value.contains("Con slancio")),
                "{label}: Con slancio must decode as kind=\"tempo\" on staff 0: {:?}",
                dec.parts[0].measure_attrs[0].timed_events
            );
            let (score, mut losses) = parse_score(&dec).expect("parse_score");
            let out_xml = to_musicxml(&score, &mut losses);
            let expected_con_slancio = if label == "full" {
                "<direction placement=\"above\"><direction-type><words>Con slancio</words></direction-type><staff>1</staff></direction>"
            } else {
                "<direction placement=\"above\"><direction-type><words>Tempo Di Marcia Con slancio</words></direction-type><staff>1</staff></direction>"
            };
            assert!(
                out_xml.contains(expected_con_slancio),
                "{label}: expected Con slancio on staff=1 placement=above, got:\n{out_xml}"
            );
            assert!(
                out_xml.contains("<direction placement=\"above\">")
                    && (out_xml.contains("<words>Tempo Di Marcia")
                        || out_xml.contains("<words>Tempo di marcia")),
                "{label}: expected Tempo Di Marcia with placement=above, got:\n{out_xml}"
            );
            assert!(
                !out_xml.contains("Tempo Di Marcia</words></direction-type><staff>2</staff>")
                    && !out_xml.contains("Tempo di marcia</words></direction-type><staff>2</staff>")
                    && !out_xml.contains("Con slancio</words></direction-type><staff>2</staff>"),
                "{label}: tempo heading leaked to staff 2:\n{out_xml}"
            );
        }

        // 2. Sibling <sound tempo="120"/> without <metronome> AND with <direction print-object="no">
        //    plus unspecified <staff> where staff=2 note immediately follows.
        let xml_sound_only = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="above">
        <direction-type><words>Con slancio</words></direction-type>
      </direction>
      <direction print-object="no">
        <sound tempo="120"/>
      </direction>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>16</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
      <backup><duration>16</duration></backup>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>16</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>"#;
        let evs2 = super::bekern_events(xml_sound_only).expect("bekern_events sound only");
        let hds2 = super::staff_headers(xml_sound_only).expect("staff_headers sound only");
        let stream2 = to_bekern_v5(&evs2, &hds2).unwrap().0.join(" ");
        let dec2 = decode_bekern_unmerged(&stream2).expect("decode2");
        let (sc2, mut l2) = parse_score(&dec2).expect("parse2");
        let xml2 = to_musicxml(&sc2, &mut l2);
        assert!(
            xml2.contains("<direction placement=\"above\"><direction-type><words>Con slancio</words></direction-type><staff>1</staff></direction>"),
            "unspecified-staff co-located above <words> with sibling <sound tempo> must round-trip to staff=1 placement=above:\n{xml2}"
        );
    }

    #[test]
    fn l46_25_multilingual_above_words_stay_dir_midpiece_and_promote_at_opening_or_colocated() {
        // 1. Mid-piece multilingual `placement="above"` `<words>` without `<sound tempo>` or
        //    `<metronome>` MUST stay `<dir>` (zero wordlist gap), while explicit tempo keywords
        //    ("Allegro") and co-located `<sound tempo>`/`<metronome>` still classify as `<tempo>`,
        //    and opening position (measure 1, onset 0) promotes non-`is_non_tempo_dir` `<words>`.
        let midpiece_words = [
            "rõõmsalt",
            "hiljaa",
            "très doux",
            "śpiewnie",
            "něžně",
            "ærbødig",
            "con cariño",
        ];
        for w in midpiece_words {
            let xml = format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>
      <direction placement="above"><direction-type><words>Rõõmsalt, kergelt</words></direction-type></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
      <direction placement="above"><direction-type><words>rõõmsalt</words></direction-type></direction>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="2">
      <direction placement="above"><direction-type><words>{w}</words></direction-type></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="3">
      <direction placement="above"><direction-type><words>{w}</words></direction-type></direction>
      <direction print-object="no"><sound tempo="112"/></direction>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="4">
      <direction placement="above"><direction-type><words>Allegro</words></direction-type></direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#
            );
            let evs = super::bekern_events(&xml).expect("l46_25 bekern_events");
            assert_eq!(
                evs[0].full.as_deref().unwrap().text_spans,
                vec![("<tempo>".to_string(), "Rõõmsalt, kergelt".to_string())],
                "m1 onset 0 opening fallback failed for {w}"
            );
            assert_eq!(
                evs[1].full.as_deref().unwrap().text_spans,
                vec![("<dir>".to_string(), "rõõmsalt".to_string())],
                "m1 beat 2 mid-measure must stay <dir> for {w}"
            );
            assert_eq!(
                evs[2].full.as_deref().unwrap().text_spans,
                vec![("<dir>".to_string(), w.to_string())],
                "m2 mid-piece {w:?} without sound/metronome must stay <dir>"
            );
            assert_eq!(
                evs[3].full.as_deref().unwrap().text_spans,
                vec![("<tempo>".to_string(), w.to_string())],
                "m3 co-located <sound tempo> must still promote {w:?} to <tempo>"
            );
            assert_eq!(
                evs[4].full.as_deref().unwrap().text_spans,
                vec![("<tempo>".to_string(), "Allegro".to_string())],
                "m4 explicit tempo keyword must remain <tempo>"
            );
        }

        // 2. Opening measure onset 0 negative controls: `is_non_tempo_dir` ("pizz.", "Solo")
        //    and `staff=2` must still stay `<dir>` without a co-located `<sound tempo>`/`<metronome>`.
        for non_tempo in ["pizz.", "Solo", "8va"] {
            let xml = format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><time><beats>2</beats><beat-type>4</beat-type></time><staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef><clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <direction placement="above"><direction-type><words>{non_tempo}</words></direction-type><staff>1</staff></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <backup><duration>2</duration></backup>
      <direction placement="above"><direction-type><words>Rõõmsalt</words></direction-type><staff>2</staff></direction>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>2</duration><voice>2</voice><type>half</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"#
            );
            let evs = super::bekern_events(&xml).expect("opening negative control");
            assert_eq!(
                evs[0].full.as_deref().unwrap().text_spans,
                vec![("<dir>".to_string(), non_tempo.to_string())],
                "m1 onset 0 {non_tempo:?} must stay <dir>"
            );
            assert_eq!(
                evs[1].full.as_deref().unwrap().text_spans,
                vec![("<dir>".to_string(), "Rõõmsalt".to_string())],
                "m1 onset 0 staff=2 must stay <dir>"
            );
        }

        // 3. Co-located <sound tempo> must NOT promote non-tempo directions (pizz., Solo, dolce) to <tempo>.
        for non_tempo in ["pizz.", "Solo", "dolce"] {
            let xml = format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction placement="above"><direction-type><words>{non_tempo}</words></direction-type></direction>
      <direction print-object="no"><sound tempo="112"/></direction>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
    </measure>
    <measure number="2">
      <direction placement="above"><direction-type><words>{non_tempo}</words></direction-type></direction>
      <direction print-object="no"><sound tempo="120"/></direction>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>half</type></note>
    </measure>
  </part>
</score-partwise>"#
            );
            let evs = super::bekern_events(&xml).expect("colocated non-tempo negative control");
            assert_eq!(
                evs[0].full.as_deref().unwrap().text_spans,
                vec![("<dir>".to_string(), non_tempo.to_string())],
                "m1 co-located <sound tempo> must not promote {non_tempo:?} to <tempo>"
            );
            assert_eq!(
                evs[1].full.as_deref().unwrap().text_spans,
                vec![("<dir>".to_string(), non_tempo.to_string())],
                "m2 co-located <sound tempo> must not promote {non_tempo:?} to <tempo>"
            );
        }
    }

    #[test]
    fn figured_bass_suffix_aliases_and_backslash_roundtrip() {
        let fb = r#"<figured-bass>
          <figure><figure-number>6</figure-number><suffix>backslash</suffix></figure>
          <figure><figure-number>4</figure-number><suffix>back-slash</suffix></figure>
          <figure><figure-number>5</figure-number><suffix>slash</suffix></figure>
          <figure><figure-number>7</figure-number><suffix>forward-slash</suffix></figure>
          <figure><figure-number>3</figure-number><suffix>cross</suffix></figure>
          <figure><figure-number>2</figure-number><suffix>plus</suffix></figure>
        </figured-bass>"#;
        assert_eq!(
            super::parse_figured_bass(fb).as_deref(),
            Some("6\\/4\\/5//7//3+/2+")
        );

        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Continuo</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions>
        <key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <figured-bass>
        <figure><figure-number>6</figure-number><suffix>backslash</suffix></figure>
      </figured-bass>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"#;

        let events = super::bekern_events(xml).expect("import MusicXML with backslash fb");
        let imported_fbs: Vec<&str> = events
            .iter()
            .filter_map(|ev| ev.full.as_deref())
            .flat_map(|f| f.text_spans.iter())
            .filter(|(k, _)| k == "<fb>")
            .map(|(_, v)| v.as_str())
            .collect();
        assert_eq!(imported_fbs, vec!["6\\"]);

        #[cfg(feature = "bekern")]
        {
            let headers = super::staff_headers(xml).expect("extract staff headers");
            let (toks, _stats) =
                crate::bekern::to_bekern_full(&events, &headers).expect("emit bekern-full");
            let bekern_str = toks.join(" ");
            let decoded =
                crate::decode::decode_bekern(&bekern_str).expect("decode bekern-full");
            let (score, mut losses) =
                crate::parse_score(&decoded).expect("parse decoded score");
            let out_xml = crate::to_musicxml(&score, &mut losses);
            assert!(
                !crate::has_errors(&crate::validate_musicxml(&out_xml)),
                "round-tripped MusicXML has validation errors:\n{out_xml}"
            );
            assert!(
                out_xml.contains("<figured-bass><figure><figure-number>6</figure-number><suffix>back-slash</suffix></figure></figured-bass>"),
                "expected canonical <figure-number>6</figure-number><suffix>back-slash</suffix> in:\n{out_xml}"
            );
            assert!(
                !out_xml.contains("6backslash"),
                "must not emit literal 6backslash:\n{out_xml}"
            );

            let re_events =
                super::bekern_events(&out_xml).expect("reimport round-tripped MusicXML");
            let re_fbs: Vec<&str> = re_events
                .iter()
                .filter_map(|ev| ev.full.as_deref())
                .flat_map(|f| f.text_spans.iter())
                .filter(|(k, _)| k == "<fb>")
                .map(|(_, v)| v.as_str())
                .collect();
            assert_eq!(re_fbs, vec!["6\\"]);
        }
    }
}
