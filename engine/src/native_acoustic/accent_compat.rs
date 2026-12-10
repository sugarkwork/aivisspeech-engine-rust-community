//! Bounded Aivis 1.3.1 slice: literal kana with at most one comma, one verified kanji noun,
//! or a verified unpunctuated sentence.
//! Audio uses the bounded, default PCM16 postprocessing contract.
//!
//! Mixed input has a separate opt-in proof for bundled-only registration.
//! The standalone process keeps the dictionary environment used at pipeline
//! startup unchanged; `Fixed(_)` alone does not exclude a personal dictionary.
mod internal_punctuation;
mod terminal_suffix;
mod preview_source;
mod normalize_width;
mod whole_text;
mod submitted_moras;

use super::{blanks, Acoustic, Pipeline};
use crate::{validate_wav, voice_bank::{VoiceBank, VoiceStyle}};
use sbv2_core::{
    mora::{MORA_KATA_TO_MORA_PHONEMES, MORA_PHONEMES_TO_MORA_KATA},
    nlp,
};
use serde::{Deserialize, Serialize};
use std::ops::Range;


const MAX_MORAS: usize = 64;
const MAX_SENTENCE_ROWS: usize = 32;
type Bad = (u16, &'static str);
type R<T> = Result<T, Bad>;
const TRACE: Bad = (422, "unsupported reading or alignment");
const EDIT: Bad = (422, "unsupported synthesis controls or mora edit");
const INTERNAL: Bad = (500, "synthesis unavailable");

fn one() -> f64 { 1.0 }

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct Mora {
    text: String,
    consonant: Option<String>,
    consonant_length: Option<f64>,
    vowel: String,
    vowel_length: f64,
    pitch: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub(crate) struct Phrase {
    moras: Vec<Mora>,
    accent: usize,
    pause_mora: Option<Mora>,
    #[serde(default)]
    is_interrogative: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Query {
    #[serde(rename = "accent_phrases")]
    accent_phrases: Vec<Phrase>,
    #[serde(deserialize_with = "speed_from_json")]
    speed_scale: f64,
    intonation_scale: f64,
    #[serde(default = "one")]
    tempo_dynamics_scale: f64,
    pitch_scale: f64,
    volume_scale: f64,
    pre_phoneme_length: f64,
    post_phoneme_length: f64,
    pause_length: Option<f64>,
    #[serde(default = "one")]
    pause_length_scale: f64,
    output_sampling_rate: u32,
    output_stereo: bool,
    #[serde(default, deserialize_with = "nullable_kana")]
    kana: String,
}

fn speed_from_json<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Speed {
        Number(f64),
        Text(String),
        Boolean(bool),
    }
    match Speed::deserialize(deserializer)? {
        Speed::Number(value) => Ok(value),
        Speed::Boolean(value) => Ok(f64::from(u8::from(value))),
        Speed::Text(value) => {
            let value = value.trim();
            let bytes = value.as_bytes();
            for (i, byte) in bytes.iter().enumerate() {
                if *byte == b'_' && !(i > 0 && bytes[i - 1].is_ascii_digit()
                    && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
                {
                    return Err(serde::de::Error::custom("invalid speedScale"));
                }
            }
            value.replace('_', "").parse().map_err(serde::de::Error::custom)
        }
    }
}

fn nullable_kana<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Option::<String>::deserialize(d).map(Option::unwrap_or_default)
}

impl Phrase {
    pub(crate) fn valid_http(&self) -> bool {
        (1..=self.moras.len()).contains(&self.accent)
            && self.moras.iter().chain(self.pause_mora.iter()).all(|m| {
                m.consonant_length.is_none_or(|v| v >= 0.0)
                    && m.vowel_length >= 0.0 && m.pitch >= 0.0
            })
    }

    pub(crate) fn fill_consonant_length(&mut self) {
        for mora in &mut self.moras {
            mora.consonant_length = mora.consonant.as_ref()
                .map(|_| mora.consonant_length.unwrap_or(0.0));
        }
    }
}

impl Query {
    pub(crate) fn sampling_rate(&self) -> u32 { self.output_sampling_rate }

    pub(crate) fn unsupported_mora(&self) -> Option<(usize, usize, &str)> {
        for (p, phrase) in self.accent_phrases.iter().enumerate() {
            for (m, mora) in phrase.moras.iter().enumerate() {
                let text = mora.text.as_str();
                if !MORA_KATA_TO_MORA_PHONEMES.contains_key(text) && !sbv2_core::norm::PUNCTUATIONS.contains(&text) {
                    return Some((p, m, text));
                }
            }
        }
        None
    }

    pub(crate) fn valid_http(&self) -> bool {
        self.speed_scale.is_finite() && self.speed_scale > 0.0
            && self.pitch_scale.is_finite() && self.output_sampling_rate > 0
            && [self.intonation_scale, self.tempo_dynamics_scale, self.volume_scale,
                self.pre_phoneme_length, self.post_phoneme_length, self.pause_length.unwrap_or(0.0),
                self.pause_length_scale].into_iter().all(|v| v.is_finite() && v >= 0.0)
            && self.accent_phrases.iter().all(Phrase::valid_http) && self.unsupported_mora().is_none()
    }

}

fn readings(text: &str) -> R<Vec<&str>> {
    if text.len() > 3 * MAX_MORAS {
        return Err(TRACE);
    }
    let parts: Vec<_> = text.split([',', '、']).collect();
    if parts.len() > 2 || parts.iter().any(|part| {
        part.is_empty() || !part.chars().all(|c| matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ'))
    }) {
        return Err(TRACE);
    }
    Ok(parts)
}

enum Scope<'a> {
    Literal(Vec<&'a str>),
    Lexical,
}

fn han(c: char) -> bool {
    matches!(c, '㐀'..='䶿' | '一'..='鿿')
}

fn scope(text: &str) -> R<Scope<'_>> {
    if let Ok(parts) = readings(text) {
        return Ok(Scope::Literal(parts));
    }
    if text.len() > 3 * MAX_MORAS || !text.chars().any(han)
        || !text.chars().all(|c| han(c) || matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー' | '々'))
    {
        return Err(TRACE);
    }
    Ok(Scope::Lexical)
}

fn field<'a>(s: &'a str, tag: &str) -> R<&'a str> {
    Ok(s.split_once(tag).ok_or(TRACE)?.1.split('/').next().ok_or(TRACE)?)
}

fn phone(s: &str) -> Option<&str> {
    Some(s.split('/').next()?.split_once('-')?.1.split_once('+')?.0)
}

fn canonical_label_phone(p: &str) -> &str {
    match p {
        "A" => "a", "I" => "i", "U" => "u", "E" => "e", "O" => "o",
        "cl" => "q", x => x,
    }
}

struct Group {
    moras: Vec<Range<usize>>,
    comma: Option<usize>,
}

fn word_components(
    context: &str, first_sep: char, second_sep: char,
) -> R<(&str, &str, &str)> {
    let (pos, rest) = context.split_once(first_sep).ok_or(TRACE)?;
    let (kind, form) = rest.split_once(second_sep).ok_or(TRACE)?;
    if pos.is_empty() || kind.is_empty() || form.is_empty() {
        return Err(TRACE);
    }
    Ok((pos, kind, form))
}

fn mora_spans(
    a: &Acoustic, slice: Range<usize>, left_comma: bool, right_comma: bool,
) -> R<Vec<Range<usize>>> {
    let first = a.labels.get(slice.start).ok_or(TRACE)?;
    let first_f = field(first, "/F:")?;
    let n: usize = first_f.split_once('_').ok_or(TRACE)?.0.parse().map_err(|_| TRACE)?;
    if !(1..=MAX_MORAS).contains(&n) {
        return Err(TRACE);
    }

    let comma_context = if left_comma || right_comma {
        let c = field(first, "/C:")?;
        let (pos, _, _) = word_components(c, '_', '+')?;
        // Admit only known lexical POS codes here, not particles or unknowns.
        if !matches!(pos, "01" | "02" | "03" | "05" | "06" | "07" | "08" | "09" | "18" | "20") {
            return Err(TRACE);
        }
        Some((field(first, "/B:")?, c, field(first, "/D:")?))
    } else {
        None
    };

    let position = format!("1_1|1_{n}");
    let mut out: Vec<Range<usize>> = Vec::new();
    for i in slice {
        let s = a.labels.get(i).ok_or(TRACE)?;
        let f_field = field(s, "/F:")?;
        let (f, pos) = f_field.split_once('@').ok_or(TRACE)?;
        let (count_accent, question) = f.split_once('#').ok_or(TRACE)?;
        let b = field(s, "/B:")?;
        let d = field(s, "/D:")?;
        if pos != position || question.split('_').next() != Some("0")
            || count_accent.split_once('_').ok_or(TRACE)?.0.parse::<usize>() != Ok(n)
            || (!left_comma && b != "xx-xx_xx")
            || (!right_comma && d != "xx+xx_xx")
        {
            return Err(TRACE);
        }
        if let Some((first_b, first_c, first_d)) = comma_context {
            if f_field != first_f || b != first_b || field(s, "/C:")? != first_c
                || d != first_d
            {
                return Err(TRACE);
            }
        }

        let ph = canonical_label_phone(phone(s).ok_or(TRACE)?);
        let (_, ab) = field(s, "/A:")?.split_once('+').ok_or(TRACE)?;
        let (j, k) = ab.split_once('+').ok_or(TRACE)?;
        let j: usize = j.parse().map_err(|_| TRACE)?;
        if ph != *a.phone_symbols.get(i).ok_or(TRACE)?
            || !(1..=n).contains(&j)
            || k.parse::<usize>() != Ok(n + 1 - j)
        {
            return Err(TRACE);
        }
        if j == out.len() + 1 {
            out.push(i..i + 1);
        } else if j == out.len() {
            out.last_mut().ok_or(TRACE)?.end = i + 1;
        } else {
            return Err(TRACE);
        }
    }
    if out.len() != n {
        return Err(TRACE);
    }
    Ok(out)
}

fn spans(a: &Acoustic, expected: usize) -> R<Vec<Group>> {
    let p = &a.phone_symbols;
    let l = &a.labels;
    if !matches!(expected, 1 | 2)
        || p.len() < 3 || p.len() > 2 * MAX_MORAS + 2 || l.len() != p.len()
        || a.phone_tones.len() != p.len()
    {
        return Err(TRACE);
    }
    let end = p.len() - 1;
    for i in [0, end] {
        let label = l.get(i).ok_or(TRACE)?;
        if p[i] != "_" || phone(label) != Some("sil") || a.phone_tones[i] != 0 {
            return Err(TRACE);
        }
    }

    // Only a native comma aligned to a zero-tone pause can split the trace.
    let mut out = Vec::new();
    let mut start = 1;
    for i in 1..end {
        let pause = phone(l.get(i).ok_or(TRACE)?) == Some("pau");
        if p[i] != "," && !pause {
            continue;
        }
        if p[i] != "," || !pause || a.phone_tones[i] != 0 || i == start
            || i + 1 == end || out.len() + 1 >= expected
        {
            return Err(TRACE);
        }

        // B and D describe words, so each must match the other side's C.
        let left = l.get(start).ok_or(TRACE)?;
        let right = l.get(i + 1).ok_or(TRACE)?;
        if word_components(field(left, "/D:")?, '+', '_')?
            != word_components(field(right, "/C:")?, '_', '+')?
            || word_components(field(right, "/B:")?, '-', '_')?
                != word_components(field(left, "/C:")?, '_', '+')?
        {
            return Err(TRACE);
        }

        out.push(Group {
            moras: mora_spans(a, start..i, start > 1, true)?,
            comma: Some(i),
        });
        start = i + 1;
    }
    if start == end || out.len() + 1 != expected {
        return Err(TRACE);
    }
    out.push(Group {
        moras: mora_spans(a, start..end, start > 1, false)?,
        comma: None,
    });
    if out.iter().map(|g| g.moras.len() + usize::from(g.comma.is_some())).sum::<usize>() > MAX_MORAS {
        return Err(TRACE);
    }
    Ok(out)
}

fn high(i: usize, accent: usize) -> i32 {
    i32::from(i <= accent && (i > 1 || accent == 1))
}

fn kata(c: char) -> char {
    if matches!(c, 'ぁ'..='ゖ') {
        char::from_u32(c as u32 + 0x60).unwrap_or(c)
    } else {
        c
    }
}

fn preferred_mora(p: &[String]) -> R<Mora> {
    if let [symbol] = p {
        if sbv2_core::norm::PUNCTUATIONS.contains(&symbol.as_str()) {
            return Ok(Mora {
                text: symbol.clone(), consonant: None, consonant_length: None,
                vowel: "pau".into(), vowel_length: 0.0, pitch: 0.0,
            });
        }
    }
    let (onset, nucleus) = match p {
        [nucleus] => (None, nucleus.as_str()),
        [onset, nucleus] => (Some(onset.as_str()), nucleus.as_str()),
        _ => return Err(TRACE),
    };
    let key = p.concat();
    let k: &str = MORA_PHONEMES_TO_MORA_KATA.get(key.as_str()).ok_or(TRACE)?;
    let (c, v) = MORA_KATA_TO_MORA_PHONEMES.get(k).ok_or(TRACE)?;
    if c.as_deref() != onset || v.as_str() != nucleus {
        return Err(TRACE);
    }
    Ok(Mora {
        text: k.into(), consonant: c.clone(), consonant_length: c.as_ref().map(|_| 0.0),
        vowel: if v == "q" { "cl".into() } else { v.clone() }, vowel_length: 0.0, pitch: 0.0,
    })
}

fn next_pron_mora<'a>(
    remaining: &'a str, previous: Option<&'static str>,
) -> R<(&'a str, Option<&'static str>, &'static str)> {
    if let Some(rest) = remaining.strip_prefix('ー') {
        let vowel = previous.ok_or(TRACE)?;
        if !matches!(vowel, "a" | "i" | "u" | "e" | "o") {
            return Err(TRACE);
        }
        return Ok((rest, None, vowel));
    }
    let (rest, (onset, vowel)) = MORA_KATA_TO_MORA_PHONEMES.iter()
        .filter_map(|(k, tuple)| {
            let k: &str = k.as_ref();
            remaining.strip_prefix(k).map(|rest| (rest, tuple))
        })
        .min_by_key(|(rest, _)| rest.len())
        .ok_or(TRACE)?;
    Ok((rest, onset.as_deref(), vowel.as_str()))
}

fn check_pron_phones(phones: &[String], onset: Option<&str>, vowel: &str) -> R<()> {
    if !phones.iter().map(String::as_str)
        .eq(onset.into_iter().chain(std::iter::once(vowel)))
    {
        return Err(TRACE);
    }
    Ok(())
}

fn verify_njd_pron(pron: &str, a: &Acoustic, group: &Group) -> R<()> {
    // Only the pinned devoicing annotation is erased. Greedily consume the
    // longest pinned kana mora and compare against each native mora boundary.
    if pron.is_empty() || pron.len() > 12 * MAX_MORAS {
        return Err(TRACE);
    }
    let clean = pron.replace('’', "");
    let mut remaining = clean.as_str();
    let mut previous = None;
    for r in &group.moras {
        let (rest, onset, vowel) = next_pron_mora(remaining, previous)?;
        check_pron_phones(a.phone_symbols.get(r.clone()).ok_or(TRACE)?, onset, vowel)?;
        previous = Some(vowel);
        remaining = rest;
    }
    if !remaining.is_empty() {
        return Err(TRACE);
    }
    Ok(())
}

fn verify_lexical(text: &str, a: &Acoustic, group: &Group) -> R<()> {
    let evidence = &a.accent_evidence;
    let [feature] = evidence.selected_features.as_slice() else { return Err(TRACE) };
    let [(surface, pron)] = evidence.rows.as_slice() else { return Err(TRACE) };
    if evidence.frontend_input != text || a.model_text != text || surface != text {
        return Err(TRACE);
    }

    // A single complete dictionary noun feature must account for every source
    // byte. Bare or incomplete unknown-token features do not qualify. The
    // dictionary reading columns are not used to infer or compare moras.
    let mut fields = feature.split(',');
    let selected = fields.next().ok_or(TRACE)?;
    let pos = fields.next().ok_or(TRACE)?;
    let subclass = fields.next().ok_or(TRACE)?;
    let covered = 0..selected.len();
    if evidence.frontend_input.get(covered) != Some(text) || selected != text
        || pos != "名詞" || !matches!(subclass, "一般" | "固有名詞" | "サ変接続")
    {
        return Err(TRACE);
    }
    let (base, dict_read, dict_pron, dict_accent) = (
        fields.nth(4).ok_or(TRACE)?,
        fields.next().ok_or(TRACE)?,
        fields.next().ok_or(TRACE)?,
        fields.next().ok_or(TRACE)?,
    );
    if [base, dict_read, dict_pron].iter().any(|s| s.is_empty() || *s == "*") {
        return Err(TRACE);
    }
    let (accent, moras) = dict_accent.split_once('/').ok_or(TRACE)?;
    let accent = accent.parse::<usize>().map_err(|_| TRACE)?;
    let moras = moras.parse::<usize>().map_err(|_| TRACE)?;
    if moras == 0 || accent > moras {
        return Err(TRACE);
    }

    // spans() already requires one phrase, no pause, and absent preceding and
    // following JPCommon words on every phone. Also require a stable lexical
    // current-word context and a stable phrase field throughout that span.
    if group.comma.is_some() {
        return Err(TRACE);
    }
    let start = group.moras.first().ok_or(TRACE)?.start;
    let end = group.moras.last().ok_or(TRACE)?.end;
    let labels = a.labels.get(start..end).ok_or(TRACE)?;
    let first = labels.first().ok_or(TRACE)?;
    let c = field(first, "/C:")?;
    let f = field(first, "/F:")?;
    let (pos, _, _) = word_components(c, '_', '+')?;
    if !matches!(pos, "01" | "02" | "03" | "05" | "06" | "07" | "08" | "09" | "18" | "20") {
        return Err(TRACE);
    }
    for label in labels {
        if field(label, "/C:")? != c || field(label, "/F:")? != f {
            return Err(TRACE);
        }
    }

    verify_njd_pron(pron, a, group)
}

fn project(text: &str, parts: &[&str], a: &Acoustic, groups: &[Group]) -> R<Query> {
    if parts.len() != groups.len() {
        return Err(TRACE);
    }
    project_verified(text, a, groups, |i, moras| {
        // The preferred inverse does not authorize alternate literal readings.
        if !parts[i].chars().map(kata).eq(moras.iter().flat_map(|m| m.text.chars())) {
            return Err(TRACE);
        }
        Ok(())
    })
}

fn project_verified(
    text: &str, a: &Acoustic, groups: &[Group],
    verify: impl Fn(usize, &[Mora]) -> R<()>,
) -> R<Query> {
    project_contours(text, a, groups, verify, true)
}

fn project_contours(
    text: &str, a: &Acoustic, groups: &[Group],
    verify: impl Fn(usize, &[Mora]) -> R<()>, require_native_contour: bool,
) -> R<Query> {
    let mut accent_phrases = Vec::with_capacity(groups.len());
    for (i, group) in groups.iter().enumerate() {
        let mut moras = Vec::new();
        let mut tones = Vec::new();
        for r in &group.moras {
            let t = a.phone_tones[r.start];
            if !matches!(t, 0 | 1) || a.phone_tones[r.clone()].iter().any(|&x| x != t) {
                return Err(TRACE);
            }
            tones.push(t);
            moras.push(preferred_mora(&a.phone_symbols[r.clone()])?);
        }
        verify(i, &moras)?;
        if let Some(i) = group.comma {
            tones.push(a.phone_tones[i]);
            moras.push(Mora {
                text: ",".into(), consonant: None, consonant_length: None,
                vowel: "pau".into(), vowel_length: 0.0, pitch: 0.0,
            });
        }
        let accent = tones.windows(2).position(|w| w == [1, 0]).map_or(moras.len(), |i| i + 1);
        if require_native_contour
            && tones.iter().enumerate().any(|(i, &t)| t != high(i + 1, accent))
        {
            return Err(TRACE);
        }
        accent_phrases.push(Phrase { moras, accent, pause_mora: None, is_interrogative: false });
    }
    Ok(Query {
        accent_phrases,
        speed_scale: 1.0, intonation_scale: 1.0, tempo_dynamics_scale: 1.0, pitch_scale: 0.0,
        volume_scale: 1.0, pre_phoneme_length: 0.1, post_phoneme_length: 0.1,
        pause_length: None, pause_length_scale: 1.0, output_sampling_rate: 44100,
        output_stereo: false, kana: text.into(),
    })
}

fn alignment(a: &Acoustic) -> R<()> {
    // Pipeline builds word2ph from the checked tokenizer counts; the prepared
    // path expands BERT with these same repeats.
    let n = a.phones.len();
    if a.ids.is_empty() || a.ids.len() != a.attn.len() || a.ids.len() != a.word2ph.len()
        || a.tones.len() != n || a.lang.len() != n || n != 2 * a.phone_symbols.len() + 1
        || a.word2ph.iter().enumerate().any(|(i, w)| w % 2 != usize::from(i == 0))
        || a.word2ph.iter().try_fold(0usize, |s, &w| s.checked_add(w)) != Some(n)
    {
        return Err(TRACE);
    }
    Ok(())
}

// Each dictionary row establishes source ownership. The matching NJD row
// supplies pronunciation and the POS used by Aivis to group words.
fn sentence_feature(feature: &str, surface: &str, njd_pos: &str) -> R<bool> {
    let f: Vec<_> = feature.split(',').collect();
    if !matches!(f.len(), 12 | 13) || f.iter().any(|s| s.is_empty())
        || f[0] != surface || f[1] != njd_pos || matches!(njd_pos, "*" | "記号")
        || f[7] == "*"
        || (f.len() == 13 && !matches!(f[12], "-1" | "0" | "1" | "*"))
        || f[8..=9].iter().any(|s| !s.chars().all(|c| matches!(c, 'ァ'..='ヺ' | 'ー' | '’')))
    {
        return Err(TRACE);
    }
    let (accent, count) = f[10].split_once('/').ok_or(TRACE)?;
    let accent = accent.parse::<usize>().map_err(|_| TRACE)?;
    let count = count.parse::<usize>().map_err(|_| TRACE)?;
    if !(1..=MAX_MORAS).contains(&count) || accent > count {
        return Err(TRACE);
    }
    Ok(matches!(njd_pos, "助詞" | "助動詞"))
}

type WordContext<'a> = (&'a str, &'a str, &'a str);

fn sentence_word_labels(a: &Acoustic, words: &[Range<usize>]) -> R<()> {
    fn code(s: &str) -> bool {
        !s.is_empty() && s.len() <= 2 && s.bytes().all(|b| b.is_ascii_digit())
    }

    let contexts: Vec<WordContext<'_>> = words.iter().map(|span| {
        let c = word_components(field(&a.labels[span.start], "/C:")?, '_', '+')?;
        if !code(c.0) || [c.1, c.2].iter().any(|s| *s != "xx" && !code(s)) {
            return Err(TRACE);
        }
        Ok(c)
    }).collect::<R<_>>()?;
    let absent = ("xx", "xx", "xx");
    for (i, span) in words.iter().enumerate() {
        let prev = i.checked_sub(1).map_or(absent, |j| contexts[j]);
        let next = contexts.get(i + 1).copied().unwrap_or(absent);
        for label in &a.labels[span.clone()] {
            if word_components(field(label, "/B:")?, '-', '_')? != prev
                || word_components(field(label, "/C:")?, '_', '+')? != contexts[i]
                || word_components(field(label, "/D:")?, '+', '_')? != next
            {
                return Err(TRACE);
            }
        }
    }
    Ok(())
}

fn sentence_native_phrases(a: &Acoustic, moras: &[Range<usize>]) -> R<()> {
    // Check native A/F against the already certified mora spans. The native
    // phrases partition the labels, not the AudioQuery. No internal pause
    // means these positions must describe one complete breath group.
    let total = moras.len();
    let mut first = 0;
    let mut positions = Vec::new();
    while first < total {
        let f = field(&a.labels[moras[first].start], "/F:")?;
        let (head, position) = f.split_once('@').ok_or(TRACE)?;
        let (count_accent, question) = head.split_once('#').ok_or(TRACE)?;
        let (count, accent) = count_accent.split_once('_').ok_or(TRACE)?;
        let count = count.parse::<usize>().map_err(|_| TRACE)?;
        let accent = accent.parse::<usize>().map_err(|_| TRACE)?;
        if !matches!(question, "0_xx" | "0_0") || !(1..=total - first).contains(&count) || accent > count {
            return Err(TRACE);
        }
        let nucleus = if accent == 0 { count } else { accent };
        for (i, span) in moras[first..first + count].iter().enumerate() {
            let expected_a = format!("{}+{}+{}", i as isize + 1 - nucleus as isize, i + 1, count - i);
            for label in &a.labels[span.clone()] {
                if field(label, "/F:")? != f || field(label, "/A:")? != expected_a {
                    return Err(TRACE);
                }
            }
        }
        positions.push((first, position));
        first += count;
    }
    for (i, &(first, position)) in positions.iter().enumerate() {
        if position != format!("{}_{}|{}_{}", i + 1, positions.len() - i, first + 1, total - first) {
            return Err(TRACE);
        }
    }
    Ok(())
}

fn sentence_ranges(tones: &[i32], starts: &[bool]) -> Vec<Range<usize>> {
    // One unpunctuated tone group. A deferred split takes precedence over
    // testing the window at this mora, even when it is inside an element.
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut pending = false;
    for i in 0..tones.len() {
        if pending {
            ranges.push(start..i);
            start = i;
            pending = false;
        } else if i > 0 && i + 1 < tones.len()
            && matches!(tones[i - 1], 0 | 1) && tones[i] == 0 && tones[i + 1] == 1
        {
            if starts[i] {
                ranges.push(start..i);
                start = i;
            } else {
                pending = true;
            }
        }
    }
    ranges.push(start..tones.len());
    ranges
}

fn sentence_baseline(text: &str, a: &Acoustic) -> R<(Vec<Group>, Query)> {
    let evidence = &a.accent_evidence;
    let rows = &evidence.rows;
    if !(2..=MAX_SENTENCE_ROWS).contains(&rows.len())
        || rows.len() != evidence.selected_features.len()
        || rows.len() != evidence.row_pos.len()
        || text.is_empty() || text.len() > 3 * MAX_MORAS
        || !text.chars().all(|c| han(c) || matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー' | '々'))
        || evidence.frontend_input != text || a.model_text != text
    {
        // Equal token/phone counts do not prove ownership if normalization
        // changed the source. This slice has no mapping for such changes.
        return Err(TRACE);
    }

    let n = a.phone_symbols.len();
    if !(3..=2 * MAX_MORAS + 2).contains(&n)
        || a.labels.len() != n || a.phone_tones.len() != n
    {
        return Err(TRACE);
    }
    let end = n - 1;
    for i in [0, end] {
        let label = &a.labels[i];
        if a.phone_symbols[i] != "_" || a.phone_tones[i] != 0 || phone(label) != Some("sil")
            || field(label, "/A:")? != "xx+xx+xx"
            || field(label, "/F:")? != "xx_xx#xx_xx@xx_xx|xx_xx"
        {
            return Err(TRACE);
        }
    }
    alignment(a)?;

    let mut source = text;
    let mut cursor = 1;
    let mut moras = Vec::new();
    let mut tones = Vec::new();
    let mut words: Vec<Range<usize>> = Vec::new();
    let mut elements: Vec<(String, Range<usize>)> = Vec::new();
    let mut last_vowel = None;
    for (((surface, pron), pos), feature) in rows.iter().zip(&evidence.row_pos)
        .zip(&evidence.selected_features)
    {
        if surface.is_empty() || pron.len() > 12 * MAX_MORAS {
            return Err(TRACE);
        }
        source = source.strip_prefix(surface.as_str()).ok_or(TRACE)?;
        let attach = sentence_feature(feature, surface, pos)? && !elements.is_empty();
        let clean = pron.replace('’', "");
        if clean.is_empty() {
            return Err(TRACE);
        }
        let first = moras.len();
        let word_start = cursor;
        let mut remaining = clean.as_str();
        // NJD can put a long vowel in its own auxiliary row. It belongs to
        // the previous mora when both rows are part of the same element.
        let mut previous = if attach { last_vowel } else { None };
        while !remaining.is_empty() {
            let (rest, onset, vowel) = next_pron_mora(remaining, previous)?;
            let stop = cursor + 1 + usize::from(onset.is_some());
            if stop > end || moras.len() == MAX_MORAS {
                return Err(TRACE);
            }
            let span = cursor..stop;
            check_pron_phones(&a.phone_symbols[span.clone()], onset, vowel)?;
            let t = a.phone_tones[cursor];
            if !matches!(t, 0 | 1) {
                return Err(TRACE);
            }
            for i in span.clone() {
                if a.phone_tones[i] != t
                    || canonical_label_phone(phone(&a.labels[i]).ok_or(TRACE)?) != a.phone_symbols[i]
                {
                    return Err(TRACE);
                }
            }
            moras.push(span);
            tones.push(t);
            cursor = stop;
            remaining = rest;
            previous = Some(vowel);
        }
        last_vowel = previous;
        // JPCommon attaches leading long-vowel phones to the preceding word.
        // Keep the NJD source boundaries for reading proof and the JPCommon
        // boundaries for full-context word-label proof.
        let leading_long = clean.chars().take_while(|&c| c == 'ー').count();
        let label_start = word_start + leading_long;
        if leading_long > 0 {
            words.last_mut().ok_or(TRACE)?.end = label_start;
        }
        if label_start < cursor {
            words.push(label_start..cursor);
        }
        if attach {
            let (reading, range) = elements.last_mut().ok_or(TRACE)?;
            reading.push_str(&clean);
            range.end = moras.len();
        } else {
            elements.push((clean, first..moras.len()));
        }
    }
    if !source.is_empty() || cursor != end {
        return Err(TRACE);
    }
    sentence_word_labels(a, &words)?;
    sentence_native_phrases(a, &moras)?;

    let mut starts = vec![false; moras.len()];
    for (reading, range) in elements {
        starts[range.start] = true;
        // A join must not introduce a different longest match across rows.
        verify_njd_pron(&reading, a, &Group {
            moras: moras[range].to_vec(), comma: None,
        })?;
    }

    let groups: Vec<_> = sentence_ranges(&tones, &starts).into_iter()
        .map(|range| Group { moras: moras[range].to_vec(), comma: None })
        .collect();
    // The complete span proof and preferred_mora's inverse check preserve
    // the phone sequence. The official query retains only the first drop (or
    // length); synthesis encodes that DTO accent even on an unchanged query.
    // Do not require the native contour to survive that lossy projection,
    // or split edited tones again: edit() encodes on these same fixed spans.
    let q = project_contours(text, a, &groups, |_, _| Ok(()), false)?;
    Ok((groups, q))
}

fn baseline(text: &str, scope: Scope<'_>, a: &Acoustic) -> R<(Vec<Group>, Query)> {
    let unpunctuated = match &scope {
        Scope::Literal(parts) => parts.len() == 1,
        Scope::Lexical => true,
    };
    if unpunctuated && (a.accent_evidence.rows.len() > 1
        || a.accent_evidence.selected_features.len() > 1)
    {
        return sentence_baseline(text, a);
    }

    let groups = spans(a, match &scope {
        Scope::Literal(parts) => parts.len(),
        Scope::Lexical => 1,
    })?;
    alignment(a)?;
    let q = match scope {
        Scope::Literal(parts) => project(text, &parts, a, &groups)?,
        Scope::Lexical => {
            let [group] = groups.as_slice() else { return Err(TRACE) };
            verify_lexical(text, a, group)?;
            project_verified(text, a, &groups, |_, _| Ok(()))?
        }
    };
    Ok((groups, q))
}

fn mixed_spans<T: Copy + Into<i32>>(
    readings: &[String], phones: &[String], tones: &[T],
) -> R<Vec<(Vec<Range<usize>>, usize)>> {
    if readings.is_empty() || readings.len() > MAX_SENTENCE_ROWS
        || !(3..=2 * MAX_MORAS + 2).contains(&phones.len())
        || tones.len() != phones.len()
    {
        return Err(TRACE);
    }
    let end = phones.len() - 1;
    if [0, end].iter().any(|&i| phones[i] != "_" || tones[i].into() != 0) {
        return Err(TRACE);
    }
    let mut spans = Vec::new();
    let mut contour = Vec::new();
    let mut starts = Vec::new();
    let mut blocks = Vec::new();
    let mut after_symbol = false;
    let mut cursor = 1;
    for reading in readings {
        let symbol = matches!(reading.as_str(), "," | ".");
        if reading.is_empty() || reading.len() > 12 * MAX_MORAS
            || (!symbol && !reading.chars().all(|c| matches!(c, 'ァ'..='ヺ' | 'ー')))
        {
            return Err(TRACE);
        }
        if spans.is_empty() || (after_symbol && !symbol) {
            blocks.push(spans.len());
        }
        after_symbol = symbol;
        let mut rest = reading.as_str();
        let mut previous = None;
        while !rest.is_empty() {
            if spans.len() == MAX_MORAS || cursor >= end {
                return Err(TRACE);
            }
            let first = rest.len() == reading.len();
            let stop = if symbol {
                if phones[cursor] != *reading || tones[cursor].into() != 0 {
                    return Err(TRACE);
                }
                rest = "";
                cursor + 1
            } else {
                let (tail, onset, vowel) = next_pron_mora(rest, previous)?;
                let stop = cursor + 1 + usize::from(onset.is_some());
                if stop > end || tail.len() >= rest.len() {
                    return Err(TRACE);
                }
                check_pron_phones(&phones[cursor..stop], onset, vowel)?;
                previous = Some(vowel);
                rest = tail;
                stop
            };
            let tone = tones[cursor].into();
            if !matches!(tone, 0 | 1) || tones[cursor..stop].iter().any(|&t| t.into() != tone) {
                return Err(TRACE);
            }
            starts.push(first);
            contour.push(tone);
            spans.push(cursor..stop);
            cursor = stop;
        }
    }
    if cursor != end {
        return Err(TRACE);
    }
    blocks.push(spans.len());
    let mut phrases = Vec::new();
    for b in blocks.windows(2) {
        let block = b[0]..b[1];
        let ts = &contour[block.clone()];
        for r in sentence_ranges(ts, &starts[block]) {
            let accent = ts[r.clone()].windows(2).position(|w| w == [1, 0])
                .map_or(r.len(), |i| i + 1);
            phrases.push((spans[b[0] + r.start..b[0] + r.end].to_vec(), accent));
        }
    }
    Ok(phrases)
}

fn mixed_labels_aligned(a: &Acoustic) -> bool {
    let n = a.phone_symbols.len();
    if n < 3 || a.phone_tones.len() != n {
        return false;
    }
    let last = n - 1;
    let skip_dot = match a.labels.len() {
        len if len == n => false,
        len if len == last && a.phone_symbols[last - 1] == "."
            && a.phone_tones[last - 1] == 0 => true,
        _ => return false,
    };

    // Only the final silence moves by one index when the dot has no label.
    a.labels.iter().enumerate().all(|(j, label)| {
        let i = if skip_dot && j == last - 1 { last } else { j };
        let symbol = a.phone_symbols[i].as_str();
        let Some(center) = phone(label) else { return false };
        if i == 0 || i == last {
            return center == "sil" && symbol == "_" && a.phone_tones[i] == 0;
        }
        if center == "sil" || symbol == "_" {
            return false;
        }
        if center == "pau" || symbol == "," {
            return center == "pau" && symbol == ",";
        }
        canonical_label_phone(center) == symbol
    })
}

fn mixed_projection(text: &str, pipeline: &Pipeline, a: &Acoustic) -> R<(Vec<Group>, Query)> {
    let evidence = &a.accent_evidence;
    if evidence.selected_features.is_empty() || evidence.selected_features.len() > MAX_SENTENCE_ROWS
        || evidence.rows.is_empty() || evidence.rows.len() > MAX_SENTENCE_ROWS
        || !mixed_labels_aligned(a)
    {
        return Err(TRACE);
    }
    alignment(a).inspect_err(|_| { #[cfg(test)] eprintln!("mixed-stage: alignment"); })?;
    let rows = super::lattice::njd_acoustic_pos(&pipeline.helper, &evidence.selected_features)
        .map_err(|e| { #[cfg(test)] eprintln!("mixed-stage: POS transport: {e}"); TRACE })?;
    // Both sides here are post-NJD. Pre-NJD features are helper input only.
    if !rows.iter().map(|r| (&r.surface, &r.pron)).eq(evidence.rows.iter().map(|(s,p)| (s,p))) {
        return Err(TRACE);
    }
    #[cfg(test)] eprintln!("mixed-stage: matched POS/NJD");
    let mut readings = Vec::<String>::new();
    for row in rows {
        if row.pron.is_empty() || row.pron.len() > 12 * MAX_MORAS {
            return Err(TRACE);
        }
        let clean = match (row.surface.as_str(), row.pron.as_str()) {
            ("、" | ",", "、" | ",") => ",".into(),
            ("。" | ".", "、" | "。" | ".") => ".".into(),
            _ => row.pron.replace('’', ""),
        };
        if clean.is_empty() { return Err(TRACE); }
        if matches!(row.pos.as_str(), "助詞" | "助動詞") {
            let last = readings.last_mut().ok_or(TRACE)?;
            if matches!(last.as_str(), "," | ".") || last.len() + clean.len() > 12 * MAX_MORAS {
                return Err(TRACE);
            }
            last.push_str(&clean);
        } else {
            readings.push(clean);
        }
    }
    let proof = mixed_spans(&readings, &a.phone_symbols, &a.phone_tones).inspect_err(|_| { #[cfg(test)] eprintln!("mixed-stage: spans"); })?;
    let mut groups = Vec::with_capacity(proof.len());
    for (mut moras, _) in proof {
        let comma = moras.last().filter(|r| matches!(a.phone_symbols[r.start].as_str(), "," | "."))
            .map(|r| r.start);
        if comma.is_some() { moras.pop(); }
        groups.push(Group { moras, comma });
    }
    // The trailing symbol uses the existing zero-tone, non-editable slot.
    let mut q = project_contours(text, a, &groups, |_, _| Ok(()), false).inspect_err(|_| { #[cfg(test)] eprintln!("mixed-stage: query projection"); })?;
    for (g, p) in groups.iter().zip(&mut q.accent_phrases) {
        if let Some(i) = g.comma {
            p.moras.last_mut().ok_or(TRACE)?.text.clone_from(&a.phone_symbols[i]);
        }
    }
    Ok((groups, q))
}

fn valid_accent(accent: usize, n: usize, comma: bool) -> bool {
    (1..=n).contains(&accent) && (!comma || high(n, accent) == 0)
}

fn accepted(got: Query, base: &Query) -> R<Vec<usize>> {
    accepted_contours(got, base, true)
}

fn accepted_contours(mut got: Query, base: &Query, constrain_comma_tone: bool) -> R<Vec<usize>> {
    if got.accent_phrases.len() != base.accent_phrases.len() {
        return Err(EDIT);
    }
    let mut accents = Vec::with_capacity(base.accent_phrases.len());
    for (p, b) in got.accent_phrases.iter_mut().zip(&base.accent_phrases) {
        let comma = constrain_comma_tone && b.moras.last().is_some_and(|m| m.text == ",");
        if !valid_accent(p.accent, b.moras.len(), comma) {
            return Err(EDIT);
        }
        accents.push(p.accent);
        p.accent = b.accent;
    }
    if &got != base {
        return Err(EDIT);
    }
    Ok(accents)
}

fn edit(a: &mut Acoustic, groups: &[Group], accents: &[usize]) -> R<()> {
    if groups.len() != accents.len() {
        return Err(EDIT);
    }
    let mut raw = a.phone_tones.clone();
    for (group, &accent) in groups.iter().zip(accents) {
        let n = group.moras.len() + usize::from(group.comma.is_some());
        if !valid_accent(accent, n, group.comma.is_some()) {
            return Err(EDIT);
        }
        if group.comma.is_some_and(|i| raw[i] != 0) {
            return Err(TRACE);
        }
        for (i, r) in group.moras.iter().enumerate() {
            raw[r.clone()].fill(high(i + 1, accent));
        }
    }
    let (p, t, l) = nlp::cleaned_text_to_sequence(a.phone_symbols.clone(), raw.clone());
    let tones = blanks(&t);
    if blanks(&p) != a.phones || blanks(&l) != a.lang || tones.len() != a.tones.len() {
        return Err(TRACE);
    }
    a.phone_tones = raw;
    a.tones = tones;
    Ok(())
}

#[derive(Clone, Copy)]
struct RenderControls<'a> {
    selection: VoiceStyle<'a>,
    volume: f64,
    stereo: bool,
    speed: f64,
    padding_seconds: (f64, f64),
    pitch: f64,
    sdp_ratio: f32,
    style_weight: f32,
    rate: u32,
}

impl<'a> RenderControls<'a> {
    fn from_query(query: &Query, selection: VoiceStyle<'a>) -> R<Self> {
        let q = query;
        if !(0.0..=4.0).contains(&q.volume_scale) || !q.speed_scale.is_finite() || q.speed_scale <= 0.0
            || !(0.0..=5.0).contains(&q.pre_phoneme_length) || !(0.0..=5.0).contains(&q.post_phoneme_length)
        {
            return Err(EDIT);
        }
        let sdp_ratio = match q.tempo_dynamics_scale {
            t if (0.0..=1.0).contains(&t) => 0.2 * t,
            t if (1.0..=2.0).contains(&t) => 0.2 + 0.8 * (t - 1.0),
            _ => 0.2,
        };
        let style_weight = match q.intonation_scale {
            t if (0.0..=1.0).contains(&t) => t,
            t if (1.0..=2.0).contains(&t) => 1.0 + 9.0 * (t - 1.0),
            _ => 1.0,
        };
        Ok(Self { selection, volume: q.volume_scale, stereo: q.output_stereo, speed: q.speed_scale,
            padding_seconds: (q.pre_phoneme_length, q.post_phoneme_length),
            pitch: (1.0 + q.pitch_scale).max(0.0), sdp_ratio: sdp_ratio as f32,
            style_weight: style_weight as f32, rate: q.output_sampling_rate })
    }

    fn padding(self, rate: u32) -> R<(usize, usize)> {
        // Aivis pads at the model's rate, before output resampling.
        let pre = (f64::from(rate) * self.padding_seconds.0 / self.speed).floor();
        let post = (f64::from(rate) * self.padding_seconds.1 / self.speed).floor();
        let channels = if self.stereo { 2 } else { 1 };
        let max_frames = (super::compat_wav::MAX_BYTES - 44) / (2 * channels);
        if !((pre + post) <= max_frames as f64) {
            return Err((422, "requested silence exceeds the WAV output limit"));
        }
        Ok((pre as usize, post as usize))
    }
}

fn render_edit(
    voice: &mut VoiceBank, mut a: Acoustic, groups: &[Group], accents: &[usize], controls: RenderControls<'_>,
) -> R<Vec<u8>> {
    edit(&mut a, groups, accents)?;
    render_audio(voice, a, controls)
}

fn render_audio(voice: &mut VoiceBank, a: Acoustic, controls: RenderControls<'_>) -> R<Vec<u8>> {
    voice.ensure(controls.selection.key).map_err(|_| INTERNAL)?;
    let source_rate = voice.sampling_rate(controls.selection.key).map_err(|_| INTERNAL)?;
    let (leading_frames, trailing_frames) = controls.padding(source_rate)?;
    controls.padding(controls.rate)?;
    let wav = voice.synthesize_acoustic_with_controls(
        controls.selection, a, controls.speed, controls.sdp_ratio, controls.style_weight,
    )
        .map_err(|_| INTERNAL)?;
    let wav = super::compat_wav::convert_with_pitch(
        &wav, controls.volume, controls.stereo, leading_frames, trailing_frames, controls.pitch, controls.rate,
    ).map_err(|_| INTERNAL)?;
    if wav.get(24..28) == Some(&44_100u32.to_le_bytes()) {
        validate_wav(&wav).map_err(|_| INTERNAL)?;
    }
    Ok(wav)
}

fn mixed_input(text: &str) -> bool {
    if text.is_empty() || text.len() > 3 * MAX_MORAS {
        return false;
    }
    let stem = text.strip_suffix('。').unwrap_or(text);
    let mut japanese = false;
    let mut ascii = false;
    for part in stem.split('、') {
        if part.is_empty() {
            return false;
        }
        let mut chars = part.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '0'..='9' => {
                    ascii = true;
                    let mut digits = 1;
                    while chars.next_if(|c| c.is_ascii_digit()).is_some() {
                        digits += 1;
                    }
                    if chars.peek() == Some(&',') && digits > 3 {
                        return false;
                    }
                    while chars.next_if_eq(&',').is_some() {
                        for _ in 0..3 {
                            if chars.next_if(|c| c.is_ascii_digit()).is_none() {
                                return false;
                            }
                        }
                    }
                    if chars.peek().is_some_and(|c| c.is_ascii_alphanumeric()) {
                        return false;
                    }
                }
                'A'..='Z' => {
                    ascii = true;
                    while chars.next_if(|c| c.is_ascii_uppercase()).is_some() {}
                    if chars.peek().is_some_and(|c| c.is_ascii_digit()) {
                        return false;
                    }
                }
                'ー' | '々' => {}
                c if han(c) || matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ') => japanese = true,
                _ => return false,
            }
        }
    }
    ascii && japanese
}

fn mixed_proof_enabled(pipeline: &Pipeline) -> bool {
    use std::{env::var_os, ffi::OsStr};

    matches!(&pipeline.dictionaries, super::DictionaryRegistration::Fixed(_))
        && var_os("AIVIS_MIXED_ACCENT_PROOF").as_deref() == Some(OsStr::new("1"))
        && var_os("AIVIS_TSQYOMI_PERSONAL_DIC").is_none()
        && var_os("AIVIS_TSQYOMI_BUNDLED_MANIFEST").is_some_and(|s| !s.is_empty())
}

fn numeric_japanese_input(text: &str) -> bool {
    let mut numeral = false;
    let mut japanese = false;
    for ch in text.chars() {
        match ch {
            '0'..='9' | '０'..='９' => numeral = true,
            ch if han(ch) || matches!(ch, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー' | '々') => japanese = true,
            '.' | '．' | '、' | '。' => {}
            _ => return false,
        }
    }
    numeral && japanese
}

fn uses_whole_analysis(text: &str) -> bool {
    let is_mark = |c| matches!(c, '、' | '。' | '！' | '？' | '…' | ',' | '.' | '!' | '?' | '\r' | '\n');
    (text.len() > 3 * MAX_MORAS || text.chars().any(is_mark))
        && text.chars().all(|c| {
            han(c) || matches!(c, 'ぁ'..='ゖ' | 'ァ'..='ヺ' | '々' | 'ー' | '０'..='９' | '0'..='9'
                | '｡'..='ﾟ' | ' ' | '　' | '\t')
                || is_mark(c)
        })
}

enum AudioResponse {
    Query(Query),
    Wav(Vec<u8>),
}

pub(crate) fn create_query(voice: &mut VoiceBank, pipeline: &mut Pipeline, text: &str) -> R<Query> {
    if text.trim().is_empty() {
        return Ok(Query {
            accent_phrases: Vec::new(), speed_scale: 1.0, intonation_scale: 1.0,
            tempo_dynamics_scale: 1.0, pitch_scale: 0.0, volume_scale: 1.0,
            pre_phoneme_length: 0.1, post_phoneme_length: 0.1, pause_length: None,
            pause_length_scale: 1.0, output_sampling_rate: 44_100, output_stereo: false,
            kana: text.to_owned(),
        });
    }
    match process_request(voice, pipeline, text, None, None)? {
        AudioResponse::Query(query) => Ok(query),
        AudioResponse::Wav(_) => Err(INTERNAL),
    }
}

fn retain_boundary_phones(a: &mut Acoustic) -> R<()> {
    let count = a.word2ph.len();
    if count < 2 {
        return Err(TRACE);
    }
    // An empty mora list supplies only the two boundary phones. Each boundary
    // retains its token, with the regular interleaving of acoustic blanks.
    a.word2ph.fill(0);
    a.word2ph[0] = 3;
    a.word2ph[count - 1] = 2;
    a.phone_symbols = vec!["_".into(), "_".into()];
    a.phone_tones = vec![0, 0];
    let (phones, tones, language) =
        nlp::cleaned_text_to_sequence(a.phone_symbols.clone(), a.phone_tones.clone());
    a.phones = blanks(&phones);
    a.tones = blanks(&tones);
    a.lang = blanks(&language);
    Ok(())
}

pub(crate) fn render_query(voice: &mut VoiceBank, pipeline: &mut Pipeline, mut query: Query, selection: VoiceStyle<'_>) -> R<Vec<u8>> {
    let rate = query.output_sampling_rate;
    if !(1..=384_000).contains(&rate) {
        return Err(EDIT);
    }
    let controls = RenderControls::from_query(&query, selection)?;
    if query.accent_phrases.is_empty() || !query.kana.is_empty() && query.kana.trim().is_empty() {
        let text = query.kana.trim();
        let wav = if text.is_empty() {
            voice.ensure(controls.selection.key).map_err(|_| INTERNAL)?;
            let (pre, post) = controls.padding(44_100)?;
        controls.padding(rate)?;
            crate::local_api::silence(44_100, controls.stereo, pre + post)
        } else {
            let mut acoustic = pipeline.process(text).map_err(|_| TRACE)?;
            retain_boundary_phones(&mut acoustic)?;
            render_audio(voice, acoustic, controls)?
        };
        return crate::local_api::resample_pcm(&wav, rate).map_err(|_| INTERNAL);
    }
    if query.kana.is_empty() {
        query.kana = query.accent_phrases.iter().flat_map(|phrase| {
            let pause = phrase.pause_mora.is_some().then_some("、");
            phrase.moras.iter().map(|m| m.text.as_str()).chain(pause)
        }).flat_map(str::chars).map(|c| {
            if ('ァ'..='ヶ').contains(&c) { char::from_u32(c as u32 - 0x60).unwrap_or(c) } else { c }
        }).collect();
    }
    let text = query.kana.trim().to_owned();
    let wav = match process_request(voice, pipeline, &text, Some(query.clone()), Some(selection)) {
        Ok(AudioResponse::Wav(wav)) => wav,
        Err((422, _)) => {
            let mut acoustic = pipeline.process(&text).map_err(|_| TRACE)?;
            // The editor's dictionary preview can supply a final ガ only in the edited reading.
            let last = query.accent_phrases.last().and_then(|p| p.moras.last());
            if last.is_some_and(|m| m.text == "ガ")
                && !acoustic.phone_symbols.ends_with(&["g".to_owned(), "a".to_owned(), "_".to_owned()])
            {
                acoustic = pipeline.process(&format!("{text}ガ")).map_err(|_| TRACE)?;
            }
            submitted_moras::apply(&mut acoustic, &query)?;
            render_audio(voice, acoustic, controls)?
        }
        Err(error) => return Err(error),
        Ok(AudioResponse::Query(_)) => return Err(INTERNAL),
    };
    crate::local_api::resample_pcm(&wav, rate).map_err(|_| INTERNAL)
}

fn process_request(voice: &mut VoiceBank, pipeline: &mut Pipeline, source: &str, mut got: Option<Query>, selection: Option<VoiceStyle<'_>>) -> R<AudioResponse> {
        let controls = got.as_ref().map(|q| RenderControls::from_query(q, selection.ok_or(INTERNAL)?)).transpose()?;
        if let Some(q) = got.as_mut() {
            q.intonation_scale = 1.0;
            q.pause_length = None;
            q.pause_length_scale = 1.0;
            q.output_sampling_rate = 44_100;
            q.volume_scale = 1.0;
            q.output_stereo = false;
            q.speed_scale = 1.0;
            q.pre_phoneme_length = 0.1;
            q.post_phoneme_length = 0.1;
            q.pitch_scale = 0.0;
            q.tempo_dynamics_scale = 1.0;
        }
        let source=preview_source::PreviewSource::new(source);
        // Width-only stage: use Unicode normalization on the bounded Japanese
        // class, not the third-party variant table. Keep the original kana for
        // the public DTO and run the same acoustic and accent validations below.
        let width=normalize_width::normalize_width_candidate(source.stripped(), &[]);
        // The pinned width oracle verifies spelling, not the selected reading.
        // Native Katakana V currently diverges from the pinned Python path.
        // Keep these newly reachable phonemes out until that reading is proven.
        if width.as_deref().is_some_and(|s|s.chars().any(|c|matches!(c,'ゔ'|'ヴ'|'ヷ'..='ヺ'))) {
            return Err(TRACE);
        }
        let preview=preview_source::PreviewSource::new(width.as_deref().unwrap_or(source.stripped()));
        // Classify and process the original bytes, never a trimmed preview.
        let raw = source.raw();
        if uses_whole_analysis(raw) || super::normalize_reading::dictionary_reading(raw).is_some()
            || super::normalize_reading::variant_candidate(raw)
        {
            if let Ok(a) = pipeline.process(source.stripped()) {
                if let Ok((groups, q)) = whole_text::project(raw, &a) {
                    let last_mora = |q: &Query| q.accent_phrases.last().and_then(|p| p.moras.last())
                        .is_some_and(|m| m.text == "ガ");
                    let needs_preview_ga = got.as_ref().is_some_and(last_mora) && !last_mora(&q);
                    if got.is_none() {
                        return Ok(AudioResponse::Query(q));
                    }
                    if !needs_preview_ga {
                        let accents = accepted_contours(got.ok_or(EDIT)?, &q, false)?;
                        return render_edit(voice, a, &groups, &accents, controls.ok_or(INTERNAL)?)
                            .map(AudioResponse::Wav);
                    }
                }
            }
        }
        if numeric_japanese_input(raw) || (mixed_input(raw) && mixed_proof_enabled(pipeline)) {
            let a = pipeline.process(raw).map_err(|_| TRACE)?;
            let (groups, q) = mixed_projection(raw, pipeline, &a)?;
            // mixed_projection uses the full source as kana on both requests.
            if let Some(got) = got {
                let accents = accepted(got, &q)?;
                return render_edit(voice, a, &groups, &accents, controls.ok_or(INTERNAL)?).map(AudioResponse::Wav);
            }
            return Ok(AudioResponse::Query(q));
        }
        let mut prepared=None;
        let submitted_last=got.as_ref()
            .and_then(|q| q.accent_phrases.last())
            .and_then(|p| p.moras.last())
            .map(|m| m.text.as_str());
        // Only a proven, unpunctuated, nonempty reading may trigger preview repair.
        if submitted_last==Some("ガ") {
            let stem=preview.stripped();
            if terminal_suffix::split(stem,|s| scope(s).ok()).is_none() {
                if let Ok(stem_scope)=scope(stem) {
                    let a=pipeline.process(stem).map_err(|_|TRACE)?;
                    let (groups,q)=baseline(stem,stem_scope,&a)?;
                    prepared=Some((a,groups,q));
                }
            }
        }
        let parsed_last=prepared.as_ref().and_then(|(_,_,q)| q.accent_phrases.last())
            .and_then(|p| p.moras.last()).map(|m| m.text.as_str());
        let selected=preview.synthesis_text(parsed_last,submitted_last);
        let text=selected.as_ref();
        let suffix=terminal_suffix::split(text,|stem| scope(stem).ok());
        if suffix.is_none() && scope(text).is_err() {
            let proven = internal_punctuation::prove(text, |s| pipeline.process(s).map_err(|_| TRACE))?;
            if let Some(mut got) = got {
                // Its original kana is the sole source and has only been edge-trimmed.
                got.kana=text.into();
                let (a, groups, accents) = proven.into_edit(got)?;
                return render_edit(voice, a, &groups, &accents, controls.ok_or(INTERNAL)?).map(AudioResponse::Wav);
            }
            let mut q = proven.into_query()?;
            q.kana=source.raw().into();
            return Ok(AudioResponse::Query(q));
        }
        let (a, groups, mut baseline, proven) = if let Some(suffix)=suffix {
            let stem=suffix.stem();
            let a0=pipeline.process(stem).map_err(|_|TRACE)?;
            let (groups,base)=baseline(stem,scope(stem)?,&a0)?;
            let marked=pipeline.process(text).map_err(|_|TRACE)?;
            let proven=suffix.prove(&a0,&marked,&groups,|g|{
                let start=g.moras.first().map_or(0,|span|span.start);
                let end=g.moras.last().map_or(0,|span|span.end);
                (start..end,g.comma.is_some())
            })?;
            (marked,groups,base,Some(proven))
        } else if text==preview.stripped() && prepared.is_some() {
            let (a,groups,base)=prepared.ok_or(TRACE)?;
            (a,groups,base,None)
        } else {
            let base_scope=scope(text)?;
            let a=pipeline.process(text).map_err(|_|TRACE)?;
            let (groups,base)=baseline(text,base_scope,&a)?;
            (a,groups,base,None)
        };
        if let Some(mut got) = got {
            let accents = if let Some(proven)=proven {
                // The terminal proof must compare its stripped marked/stem pair.
                got.kana=text.into();
                proven.accept(got,&baseline)?
            } else {
                baseline.kana=source.raw().into();
                accepted(got,&baseline)?
            };
            render_edit(voice, a, &groups, &accents, controls.ok_or(INTERNAL)?).map(AudioResponse::Wav)
        } else {
            let mut q=if let Some(proven)=proven {proven.project(baseline)?} else {baseline};
            q.kana=source.raw().into();
            Ok(AudioResponse::Query(q))
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_phrases_leave_only_boundary_phones_and_the_original_bert_tokens() {
        let mut a = trace("カナ", &["_", "k", "a", "n", "a", "_"], &[0, 0, 0, 1, 1, 0], vec![]);
        a.ids = vec![1, 2, 3, 4];
        a.attn = vec![1; 4];
        a.word2ph = vec![3, 4, 4, 2];
        retain_boundary_phones(&mut a).unwrap();
        assert_eq!(a.word2ph, [3, 0, 0, 2]);
        assert_eq!(a.ids, [1, 2, 3, 4]);
        assert_eq!(a.attn, [1; 4]);
        assert_eq!(a.phone_symbols, ["_", "_"]);
        assert_eq!(a.phones.len(), 5);
        assert_eq!(a.tones.len(), 5);
        assert_eq!(a.lang.len(), 5);
    }

    #[test]
    fn numeric_projection_requires_japanese_and_decimal_digits() {
        assert!(numeric_japanese_input("気温は3.5度です"));
        assert!(numeric_japanese_input("紅茶を２杯用意しました。"));
        for text in ["3.5", "気温です", "GPUは3台あります", "数字は3\nです"] {
            assert!(!numeric_japanese_input(text));
        }
    }

    fn trace(text: &str, symbols: &[&str], raw: &[i32], labels: Vec<String>) -> Acoustic {
        let s = symbols.iter().map(|&p| p.to_owned()).collect::<Vec<_>>();
        let (p, t, l) = nlp::cleaned_text_to_sequence(s.clone(), raw.to_vec());
        Acoustic {
            accent_evidence: Default::default(),
            model_text: text.into(), labels, phone_symbols: s, phone_tones: raw.to_vec(),
            ids: vec![1, 2], attn: vec![1, 1], word2ph: vec![3, 2 * (symbols.len() - 1)],
            phones: blanks(&p), tones: blanks(&t), lang: blanks(&l),
        }
    }

    #[test]
    fn preferred_i_does_not_admit_alias_spellings() {
        let a = trace("い", &["_", "i", "_"], &[0, 1, 0], vec![]);
        let groups = [Group { moras: vec![1..2], comma: None }];
        for spelling in ["い", "イ"] {
            let q = project(spelling, &[spelling], &a, &groups).unwrap();
            assert_eq!(q.accent_phrases[0].moras[0].text, "イ");
        }
        for alias in ["ヰ", "ィ"] {
            let (c, v) = MORA_KATA_TO_MORA_PHONEMES.get(alias).unwrap();
            assert!(c.is_none() && v == "i");
            assert!(project(alias, &[alias], &a, &groups).is_err());
        }
    }

    #[test]
    fn edit_changes_only_expected_nonblanks() {
        let mut a = trace("かな", &["_", "k", "a", "n", "a", "_"], &[0, 0, 0, 1, 1, 0], vec![]);
        let before = a.tones.clone();
        edit(&mut a, &[Group { moras: vec![1..3, 3..5], comma: None }], &[1]).unwrap();
        assert_eq!(a.phone_tones, [0, 1, 1, 0, 0, 0]);
        assert_eq!((0..before.len()).filter(|&i| before[i] != a.tones[i]).collect::<Vec<_>>(),
            [3, 5, 7, 9]);
        alignment(&a).unwrap();
        a.word2ph[0] -= 2;
        assert!(alignment(&a).is_err());
    }

    #[test]
    fn comma_keeps_its_mora_and_edits_use_whole_trace_offsets() {
        fn label(p: &str, j: usize, b: &str, d: &str) -> String {
            format!("xx^xx-{p}+xx=xx/A:0+{j}+{}/B:{b}/C:02_xx+xx/D:{d}/F:2_2#0_xx@1_1|1_2", 3 - j)
        }
        let text = "かな、あお";
        let parts = readings(text).unwrap();
        let labels = vec![
            "xx^xx-sil+xx=xx".into(),
            label("k", 1, "xx-xx_xx", "02+xx_xx"),
            label("a", 1, "xx-xx_xx", "02+xx_xx"),
            label("n", 2, "xx-xx_xx", "02+xx_xx"),
            label("a", 2, "xx-xx_xx", "02+xx_xx"),
            "xx^xx-pau+xx=xx".into(),
            label("a", 1, "02-xx_xx", "xx+xx_xx"),
            label("o", 2, "02-xx_xx", "xx+xx_xx"),
            "xx^xx-sil+xx=xx".into(),
        ];
        let original = || trace(text, &["_", "k", "a", "n", "a", ",", "a", "o", "_"],
            &[0, 0, 0, 1, 1, 0, 0, 1, 0], labels.clone());
        let a = original();
        assert!(spans(&a, 1).is_err());
        let groups = spans(&a, parts.len()).unwrap();
        let base = project(text, &parts, &a, &groups).unwrap();
        assert_eq!(base.accent_phrases.iter().map(|p| p.accent).collect::<Vec<_>>(), [2, 2]);
        assert_eq!(serde_json::to_value(&base.accent_phrases[0].moras[2]).unwrap(),
            serde_json::json!({
                "text": ",", "consonant": null, "consonant_length": null,
                "vowel": "pau", "vowel_length": 0.0, "pitch": 0.0
            }));
        assert!(base.accent_phrases.iter().all(|p| p.pause_mora.is_none()));

        let copy_query = || serde_json::from_value::<Query>(serde_json::to_value(&base).unwrap()).unwrap();
        for (accents, expected) in [
            ([1, 2], [0, 1, 1, 0, 0, 0, 0, 1, 0]),
            ([2, 1], [0, 0, 0, 1, 1, 0, 1, 0, 0]),
            ([1, 1], [0, 1, 1, 0, 0, 0, 1, 0, 0]),
        ] {
            let mut got = copy_query();
            for (p, accent) in got.accent_phrases.iter_mut().zip(accents) {
                p.accent = accent;
            }
            let mut edited = original();
            edit(&mut edited, &groups, &accepted(got, &base).unwrap()).unwrap();
            assert_eq!(edited.phone_tones, expected);
            assert_eq!(edited.phone_symbols, a.phone_symbols);
            assert_eq!(edited.labels, a.labels);
            assert_eq!(edited.phones, a.phones);
            assert_eq!(edited.lang, a.lang);
            assert_eq!(edited.ids, a.ids);
            assert_eq!(edited.attn, a.attn);
            assert_eq!(edited.word2ph, a.word2ph);
        }

        let mut got = copy_query();
        got.accent_phrases[0].accent = 3;
        assert_eq!(accepted(got, &base), Err(EDIT));
        let mut got = copy_query();
        got.accent_phrases[0].moras[2].vowel_length = 0.1;
        assert_eq!(accepted(got, &base), Err(EDIT));

        let mut bad = original();
        bad.phone_tones[5] = 1;
        assert!(spans(&bad, parts.len()).is_err());
        let mut bad = original();
        bad.labels[7] = label("o", 1, "02-xx_xx", "xx+xx_xx");
        assert!(spans(&bad, parts.len()).is_err());
    }

    fn lexical_trace(text: &str, pron: &str, moras: &[&[&str]], accent: usize) -> Acoustic {
        let n = moras.len();
        let mut symbols = vec!["_"];
        let mut raw = vec![0];
        let sil = "xx^xx-sil+xx=xx";
        let mut labels = vec![sil.to_owned()];
        for (i, mora) in moras.iter().enumerate() {
            let j = i + 1;
            for &p in *mora {
                symbols.push(p);
                raw.push(high(j, accent));
                labels.push(format!(
                    "xx^xx-{p}+xx=xx/A:0+{j}+{}/B:xx-xx_xx/C:02_xx+xx/D:xx+xx_xx/F:{n}_{accent}#0_xx@1_1|1_{n}",
                    n + 1 - j,
                ));
            }
        }
        symbols.push("_");
        raw.push(0);
        labels.push(sil.into());
        let mut a = trace(text, &symbols, &raw, labels);
        a.accent_evidence.frontend_input = text.into();
        // A deliberately different dictionary read field: NJD pron is authoritative.
        a.accent_evidence.selected_features =
            vec![format!("{text},名詞,一般,*,*,*,*,{text},ア,{pron},{accent}/{n},C1")];
        a.accent_evidence.rows = vec![(text.into(), pron.into())];
        a
    }

    #[test]
    fn lexical_njd_reading_is_editable_but_query_keeps_source() {
        let text = "猫";
        let mut a = lexical_trace(text, "ネ’コ", &[&["n", "e"], &["k", "o"]], 1);
        let (groups, base) = baseline(text, scope(text).unwrap(), &a).unwrap();
        assert_eq!(base.kana, text);
        let wire = serde_json::to_value(&base).unwrap();
        let mut got: Query = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(got.accent_phrases[0].moras.iter().map(|m| m.text.as_str())
            .collect::<Vec<_>>(), ["ネ", "コ"]);
        assert_eq!(accepted(serde_json::from_value(wire.clone()).unwrap(), &base).unwrap(), [1]);
        got.accent_phrases[0].accent = 2;
        let invariant = (&a.ids, &a.attn, &a.word2ph, &a.phones, &a.lang);
        let invariant = (invariant.0.clone(), invariant.1.clone(), invariant.2.clone(),
            invariant.3.clone(), invariant.4.clone());
        edit(&mut a, &groups, &accepted(got, &base).unwrap()).unwrap();
        assert_eq!(a.phone_tones, [0, 0, 0, 1, 1, 0]);
        assert_eq!((a.ids.clone(), a.attn.clone(), a.word2ph.clone(),
            a.phones.clone(), a.lang.clone()), invariant);
        assert!(serde_json::to_value(&a).unwrap().get("accent_evidence").is_none());

        let mut tampered: Query = serde_json::from_value(wire).unwrap();
        tampered.accent_phrases[0].moras[0].text = "ヌ".into();
        assert_eq!(accepted(tampered, &base), Err(EDIT));
    }

    #[test]
    fn lexical_sahen_accepts_bare_noun_but_rejects_suffix_rows() {
        let noun = "約束";
        let feature = "約束,名詞,サ変接続,*,*,*,*,約束,ヤクソク,ヤクソク,4/4,C1";
        let moras: &[&[&str]] = &[
            &["y", "a"], &["k", "u"], &["s", "o"], &["k", "u"], &["s", "u"], &["r", "u"],
        ];
        let mut bare = lexical_trace(noun, "ヤクソク", &moras[..4], 4);
        bare.accent_evidence.selected_features[0] = feature.into();
        assert!(baseline(noun, scope(noun).unwrap(), &bare).is_ok());

        let text = "約束する";
        let mut suffixed = lexical_trace(text, "ヤクソクスル", moras, 4);
        suffixed.accent_evidence.selected_features = vec![
            feature.into(),
            "する,動詞,自立,*,*,サ変・スル,基本形,する,スル,スル,0/2,C2".into(),
        ];
        suffixed.accent_evidence.rows = vec![
            (noun.into(), "ヤクソク".into()),
            ("する".into(), "スル".into()),
        ];
        // Even a single apparent JPCommon word and phrase cannot hide the suffix rows.
        assert!(spans(&suffixed, 1).is_ok());
        assert_eq!(baseline(text, scope(text).unwrap(), &suffixed).err(), Some(TRACE));
    }

    #[test]
    fn lexical_long_vowels_must_match_separate_native_moras() {
        let text = "東京";
        let mut a = lexical_trace(text, "トーキョー",
            &[&["t", "o"], &["o"], &["ky", "o"], &["o"]], 4);
        let (_, q) = baseline(text, scope(text).unwrap(), &a).unwrap();
        assert_eq!(q.accent_phrases[0].moras.iter().map(|m| m.text.as_str())
            .collect::<Vec<_>>(), ["ト", "オ", "キョ", "オ"]);
        for bad in ["トウキョウ", "ートキョー", "トーキョ", "トーキョーー"] {
            a.accent_evidence.rows[0].1 = bad.into();
            assert!(baseline(text, scope(text).unwrap(), &a).is_err(), "{bad}");
        }
    }

    #[test]
    fn lexical_scope_rejects_unproven_ownership() {
        let text = "猫";
        let trace = || lexical_trace(text, "ネコ", &[&["n", "e"], &["k", "o"]], 1);
        let rejected = |a: &Acoustic| assert!(baseline(text, scope(text).unwrap(), a).is_err());
        let mut a = trace();
        a.accent_evidence.rows[0].1 = "イヌ".into();
        rejected(&a);
        let mut a = trace();
        a.accent_evidence.rows[0].0.push('は');
        rejected(&a);
        let mut a = trace();
        a.accent_evidence.rows.push(("*".into(), "*".into()));
        rejected(&a);
        let mut a = trace();
        a.accent_evidence.frontend_input.push(' ');
        rejected(&a);
        let mut a = trace();
        a.model_text.push('は');
        rejected(&a);
        let mut a = trace();
        a.accent_evidence.selected_features[0] =
            a.accent_evidence.selected_features[0].replacen("猫,", "小猫,", 1);
        rejected(&a);
        let mut a = trace();
        a.labels[3] = a.labels[3].replace("/B:xx-xx_xx", "/B:02-xx_xx");
        rejected(&a);

        for source in ["猫は", "猫犬"] {
            let mut a = lexical_trace(source, "ネコ", &[&["n", "e"], &["k", "o"]], 1);
            a.accent_evidence.selected_features.push("は,助詞,係助詞".into());
            a.accent_evidence.rows.push(("は".into(), "ワ".into()));
            assert!(baseline(source, scope(source).unwrap(), &a).is_err(), "{source}");
        }
        for source in ["猫、かな", "猫,犬", "猫。", "猫・犬", "猫 犬", "猫！", "猫\n犬"] {
            assert!(scope(source).is_err(), "{source}");
        }
    }

    // Synthetic unit trace, not a dictionary/frontend fixture or route response.
    fn sentence_trace(native: &[(usize, usize)]) -> Acoustic {
        let text = "猫には走る";
        let rows = [
            ("猫", "ネコ", "猫,名詞,一般,*,*,*,*,猫,ネコ,ネコ,1/2,C1"),
            ("に", "ニ", "に,助詞,格助詞,一般,*,*,*,に,ニ,ニ,0/1,C1"),
            ("は", "ワ", "は,助詞,係助詞,*,*,*,*,は,ハ,ワ,0/1,C1"),
            ("走る", "ハシル", "走る,動詞,自立,*,*,五段・ラ行,基本形,走る,ハシル,ハシル,2/3,C1"),
        ];
        let mora_phones: &[&[&str]] = &[
            &["n", "e"], &["k", "o"], &["n", "i"], &["w", "a"],
            &["h", "a"], &["sh", "i"], &["r", "u"],
        ];
        let codes = ["xx", "02", "13", "24", "20", "xx"];
        let owner = [1, 1, 2, 3, 4, 4, 4];
        let sil = "xx^xx-sil+xx=xx/A:xx+xx+xx/F:xx_xx#xx_xx@xx_xx|xx_xx";
        let mut symbols = vec!["_"];
        let mut raw = vec![0];
        let mut labels = vec![sil.to_owned()];
        let mut first = 0;
        for (g, &(count, accent)) in native.iter().enumerate() {
            let nucleus = if accent == 0 { count } else { accent };
            for j in 1..=count {
                let i = first + j - 1;
                let row = owner[i];
                for &p in mora_phones[i] {
                    symbols.push(p);
                    raw.push(high(j, nucleus));
                    labels.push(format!(
                        "xx^xx-{p}+xx=xx/A:{}+{j}+{}/B:{}-xx_xx/C:{}_xx+xx/D:{}+xx_xx/F:{count}_{accent}#0_xx@{}_{}|{}_{}",
                        j as isize - nucleus as isize, count + 1 - j,
                        codes[row - 1], codes[row], codes[row + 1],
                        g + 1, native.len() - g, first + 1, mora_phones.len() - first,
                    ));
                }
            }
            first += count;
        }
        assert_eq!(first, mora_phones.len());
        symbols.push("_");
        raw.push(0);
        labels.push(sil.into());
        let mut a = trace(text, &symbols, &raw, labels);
        a.accent_evidence.frontend_input = text.into();
        a.accent_evidence.selected_features = rows.iter().map(|r| r.2.into()).collect();
        a.accent_evidence.rows = rows.iter().map(|r| (r.0.into(), r.1.into())).collect();
        a.accent_evidence.row_pos = ["名詞", "助詞", "助詞", "動詞"].map(String::from).to_vec();
        a
    }

    #[test]
    fn sentence_feature_attaches_adverbial_particle() {
        let feature = "に,助詞,副詞化,*,*,*,*,に,ニ,ニ,0/1,*";
        assert_eq!(sentence_feature(feature, "に", "助詞"), Ok(true));
    }

    #[test]
    fn sentence_feature_keeps_adnominal_independent() {
        let feature = "その,連体詞,*,*,*,*,*,その,ソノ,ソノ,0/2,*";
        assert_eq!(sentence_feature(feature, "その", "連体詞"), Ok(false));

        assert_eq!(sentence_feature(feature, "その", "名詞"), Err(TRACE));
    }

    #[test]
    fn sentence_feature_groups_by_primary_pos() {
        for (feature, surface, pos, attach) in [
            ("すぐ,副詞,助詞類接続,*,*,*,*,すぐ,スグ,スグ,1/2,*", "すぐ", "副詞", false),
            ("しかし,接続詞,*,*,*,*,*,しかし,シカシ,シカシ,2/3,*", "しかし", "接続詞", false),
            ("でも,助詞,未登録区分,*,*,*,*,でも,デモ,デモ,0/2,*", "でも", "助詞", true),
        ] {
            assert_eq!(sentence_feature(feature, surface, pos), Ok(attach));
        }
    }

    #[test]
    fn sentence_accepts_only_verified_unpunctuated_f_flags() {
        let query = |flag: &str| {
            let mut a = sentence_trace(&[(4, 2), (3, 0)]);
            let marker = format!("#{flag}@");
            for label in &mut a.labels {
                *label = label.replace("#0_xx@", &marker);
            }
            let text = a.model_text.as_str();
            baseline(text, scope(text).unwrap(), &a).map(|(_, q)| q)
        };

        assert_eq!(query("0_0").unwrap(), query("0_xx").unwrap());
        for flag in ["1_xx", "1_0", "0_1", "0_00", "0_xx_extra", "0"] {
            assert_eq!(query(flag), Err(TRACE), "{flag}");
        }
    }

    fn accents(q: &Query) -> Vec<usize> {
        q.accent_phrases.iter().map(|p| p.accent).collect()
    }

    #[test]
    fn sentence_keeps_attached_particles_and_edits_each_phrase_independently() {
        let original = || sentence_trace(&[(4, 2), (3, 0)]);
        let a = original();
        let text = a.model_text.as_str();
        let (groups, base) = baseline(text, scope(text).unwrap(), &a).unwrap();
        assert_eq!(base.kana, text);
        assert_eq!(accents(&base), [2, 3]);
        assert_eq!(groups[0].moras, [1..3, 3..5, 5..7, 7..9]);
        assert_eq!(groups[1].moras, [9..11, 11..13, 13..15]);
        assert_eq!(base.accent_phrases[0].moras.iter().map(|m| m.text.as_str())
            .collect::<Vec<_>>(), ["ネ", "コ", "ニ", "ワ"]);
        assert!(base.accent_phrases.iter().all(|p| p.pause_mora.is_none() && !p.is_interrogative));

        let wire = serde_json::to_value(&base).unwrap();
        for (requested, expected) in [
            ([1, 3], [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0]),
            ([2, 1], [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]),
            ([1, 1], [0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]),
        ] {
            let mut got: Query = serde_json::from_value(wire.clone()).unwrap();
            for (p, accent) in got.accent_phrases.iter_mut().zip(requested) {
                p.accent = accent;
            }
            let mut edited = original();
            edit(&mut edited, &groups, &accepted(got, &base).unwrap()).unwrap();
            assert_eq!(edited.phone_tones, expected);
            let (_, tones, _) = nlp::cleaned_text_to_sequence(a.phone_symbols.clone(), expected.to_vec());
            assert_eq!(edited.tones, blanks(&tones));
            assert_eq!(edited.phone_symbols, a.phone_symbols);
            assert_eq!(edited.labels, a.labels);
            assert_eq!(edited.phones, a.phones);
            assert_eq!(edited.lang, a.lang);
            assert_eq!(edited.ids, a.ids);
            assert_eq!(edited.attn, a.attn);
            assert_eq!(edited.word2ph, a.word2ph);
            assert_eq!(edited.model_text, a.model_text);
        }
    }

    #[test]
    fn sentence_defers_inside_an_element_and_reconstructs_projected_tones() {
        let mut a = sentence_trace(&[(2, 0), (5, 0)]);
        let text = "猫には走る";
        let (groups, base) = baseline(text, scope(text).unwrap(), &a).unwrap();
        // The native F boundary is before ニ. Official splitting defers
        // there because ニ belongs to the 猫 element, then cuts before ワ.
        assert_eq!(groups[0].moras, [1..3, 3..5, 5..7]);
        assert_eq!(groups[1].moras, [7..9, 9..11, 11..13, 13..15]);
        assert_eq!(accents(&base), [2, 4]);
        assert_eq!(&a.phone_tones[7..15], &[1; 8]);
        let got = serde_json::from_value(serde_json::to_value(&base).unwrap()).unwrap();
        edit(&mut a, &groups, &accepted(got, &base).unwrap()).unwrap();
        assert_eq!(&a.phone_tones[7..15], &[0, 0, 1, 1, 1, 1, 1, 1]);

        // A direct 001 cut, with the same boundary rule as 101.
        assert_eq!(sentence_ranges(&[0, 0, 1], &[true, true, false]), [0..1, 1..3]);
        assert_eq!(sentence_ranges(&[0, 0, 1], &[true, false, false]), [0..2, 2..3]);
    }

    #[test]
    fn sentence_rejects_partial_or_unproven_alignment() {
        let original = || sentence_trace(&[(4, 2), (3, 0)]);
        let text = "猫には走る";
        let reject = |a: &Acoustic| assert_eq!(baseline(text, scope(text).unwrap(), a).err(), Some(TRACE));

        let mut a = original();
        a.accent_evidence.rows[3].1 = "ハシ".into();
        reject(&a); // A proper phone prefix is not a complete proof.
        let mut a = original();
        a.accent_evidence.rows[3].1 = "ハシロ".into();
        reject(&a); // Equal mora and phone counts, wrong final phone.
        let mut a = original();
        a.accent_evidence.selected_features[1] =
            a.accent_evidence.selected_features[1].replacen("に,", "には,", 1);
        a.accent_evidence.selected_features[2] =
            a.accent_evidence.selected_features[2].replacen("は,", "走,", 1);
        a.accent_evidence.selected_features[3] =
            a.accent_evidence.selected_features[3].replacen("走る,", "る,", 1);
        reject(&a); // Same concatenation and row count, different intervals.
        let mut a = original();
        a.accent_evidence.selected_features[3] = "走る,動詞,自立".into();
        reject(&a);
        let mut a = original();
        a.accent_evidence.frontend_input.push('。');
        reject(&a);
        let mut a = original();
        a.model_text.push('。');
        reject(&a);
        let mut a = original();
        a.phone_tones[2] = 1;
        reject(&a); // Nonuniform tone inside a mora.
        let mut a = original();
        a.phone_tones[2] = 2;
        reject(&a);
        let mut a = original();
        a.labels[15] = a.labels[15].replace("-sil+", "-pau+");
        reject(&a);
        let mut a = original();
        a.labels[9] = a.labels[9].replace("@2_1|5_3", "@1_1|1_3");
        reject(&a);
        let mut a = original();
        a.word2ph[0] += 2;
        reject(&a);
    }


    #[test]
    fn mixed_ascii_scope_diagnostic() {
        assert!(matches!(scope("かな"), Ok(Scope::Literal(_))));
        for stem in ["猫三匹", "猫エー型"] {
            assert!(matches!(scope(stem), Ok(Scope::Lexical)), "{stem}");
        }

        // Even without terminal punctuation, the raw mixed stem is denied
        // at scope; this classification does not depend on native model_text.
        for stem in ["猫3匹", "猫A型"] {
            assert!(matches!(scope(stem), Err(TRACE)), "{stem}");
            assert!(matches!(scope(&format!("{stem}。")), Err(TRACE)), "{stem}。");
        }
    }


    // Fixture injection only. The result is (ordered absolute phone spans, DTO
    // accent) per projected phrase. A punctuation span still indexes its exact
    // symbol in phones; neither punctuation nor a final vowel is implicit.
    fn project_fixture(
        readings: &[String], phones: &[String], tones: &[u8],
    ) -> R<Vec<(Vec<Range<usize>>, usize)>> {
        super::mixed_spans(readings, phones, tones)
    }

    #[test]
    fn projects_complete_mixed_text_captures() {
        // (katakana_groups, phones, tones), not the spoken-only count summary.
        let expected: [&[(usize, usize)]; 2] = [&[(2, 1), (5, 2), (6, 3), (2, 1), (3, 3), (8, 2)], &[(7, 5), (6, 4), (4, 3), (5, 2)]];
        for (case, raw) in [
            r#"[["ダイ","ナナ","ショーノ","ジュッ","ページ",",","セン","ニ","ヒャク","ゴ","ジュー","エンデス","."],
                ["_","d","a","i","n","a","n","a","sh","o","o","n","o","j","u","q","p","e","e","j","i",",","s","e","N","n","i","hy","a","k","u","g","o","j","u","u","e","N","d","e","s","u",".","_"],
                [0,1,1,0,0,0,1,1,0,0,0,0,0,0,0,1,1,1,0,0,0,0,1,1,0,0,0,1,1,1,1,0,0,1,1,0,0,0,0,0,0,0,0,0]]"#,
            r#"[["エヌピーシーガ","エイチピーヲ","ジュッ","カイ","フクシタ","."],
                ["_","e","n","u","p","i","i","sh","i","i","g","a","e","i","ch","i","p","i","i","o","j","u","q","k","a","i","f","u","k","u","sh","i","t","a",".","_"],
                [0,0,1,1,1,1,1,1,1,0,0,0,0,1,1,1,1,1,0,0,0,0,1,1,1,0,0,0,1,1,0,0,0,0,0,0]]"#,
        ].into_iter().enumerate() {
            let (groups, phones, tones): (Vec<String>, Vec<String>, Vec<u8>) =
                serde_json::from_str(raw).unwrap();
            let phrases = project_fixture(&groups, &phones, &tones).unwrap();
            let actual: Vec<_> = phrases.iter().map(|(m, accent)| (m.len(), *accent)).collect();
            assert_eq!(actual, expected[case], "Python phrase boundaries and accent, case {case}");
            let mut next = 1;
            for (moras, accent) in &phrases {
                assert!((1..=moras.len()).contains(accent));
                for (i, span) in moras.iter().enumerate() {
                    assert_eq!(span.start, next);
                    next = span.end;
                    if matches!(phones[span.start].as_str(), "," | ".") {
                        assert_eq!(span.len(), 1);
                        assert_eq!(i + 1, moras.len());
                        assert!(i > 0);
                    }
                }
            }
            assert_eq!(next, phones.len() - 1);

            let mut wrong = phones.clone();
            wrong[1] = "xx".into();
            assert!(project_fixture(&groups, &wrong, &tones).is_err());
            let mut wrong_tones = tones.clone();
            let onset = phrases.iter().flat_map(|(ms, _)| ms)
                .find(|span| span.len() == 2).unwrap();
            wrong_tones[onset.start] ^= 1;
            assert!(project_fixture(&groups, &phones, &wrong_tones).is_err());

            // Remove the last spoken phone, retaining punctuation and silences
            // and keeping phone/tone array lengths equal.
            let mut short = phones.clone();
            let mut short_tones = tones.clone();
            short.remove(phones.len() - 3);
            short_tones.remove(phones.len() - 3);
            assert!(project_fixture(&groups, &short, &short_tones).is_err());
        }
    }

    #[test]
    #[ignore = "isolated local fixtures"]
    fn mixed_live_projection_gate() {
        use std::{fs,path::PathBuf};
        let p=|key|PathBuf::from(std::env::var_os(key).unwrap());
        let mut pipeline=Pipeline::open(&p("AIVIS_TSQYOMI_GRAPH_EXE"),&p("AIVIS_TSQYOMI_GRAPH_DICT"),
            p("AIVIS_TSQYOMI_V6_MODEL").parent().unwrap(),&p("AIVIS_PUNCTUATION_BERT_TOKENIZER")).unwrap();
        for n in [2,6] {
            let d=p("AIVIS_MIXED_GROUP_DIR");
            let source=fs::read_to_string(d.join(format!("trace-input-{n}-raw.txt"))).unwrap();
            eprintln!("mixed-case {n}: shape={} enabled={}",mixed_input(&source),mixed_proof_enabled(&pipeline));
            let a=pipeline.process(&source).unwrap();
            let rows=super::super::lattice::njd_acoustic_pos(&pipeline.helper,&a.accent_evidence.selected_features);
            eprintln!("same_rows={}",rows.as_ref().is_ok_and(|rows|rows.iter().map(|r| (&r.surface,&r.pron)).eq(a.accent_evidence.rows.iter().map(|(s,p)|(s,p)))));
            let q=mixed_projection(&source,&pipeline,&a);
            eprintln!("mixed-case {n}: actual_ok={}",q.is_ok());
        }
    }
}
// END MORA MODULE
