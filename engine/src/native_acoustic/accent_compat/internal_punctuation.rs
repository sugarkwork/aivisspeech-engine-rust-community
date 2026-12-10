//! Runtime-proven internal punctuation for two bounded Japanese utterance spans.

use std::ops::Range;

use super::{
    accepted, alignment, baseline, scope, terminal_suffix, Acoustic, Group, Mora, Query, Scope,
    EDIT, R, TRACE,
};

struct Input<'a> {
    text: &'a str,
    stem: &'a str,
    scope: Scope<'a>,
    suffix: Option<terminal_suffix::Suffix<'a>>,
}

// The suffix parser owns the mark table. Probe it with a one-byte dummy stem.
fn is_mark(ch: char) -> bool {
    let mut probe = [b'a'; 5];
    let end = 1 + ch.encode_utf8(&mut probe[1..]).len();
    std::str::from_utf8(&probe[..end])
        .ok()
        .and_then(|s| terminal_suffix::split(s, |_| Some(Scope::Lexical)))
        .is_some()
}

fn input(text: &str, marked: bool) -> R<Input<'_>> {
    let suffix = if marked {
        Some(terminal_suffix::split(text, |_| Some(Scope::Lexical)).ok_or(TRACE)?)
    } else {
        None
    };
    let stem = suffix.as_ref().map_or(text, |s| s.stem());
    let scope = scope(stem)?;
    match &scope {
        Scope::Literal(parts) if parts.len() == 1 => {}
        Scope::Lexical => {}
        _ => return Err(TRACE),
    }
    Ok(Input { text, stem, scope, suffix })
}

fn split(text: &str) -> R<(Input<'_>, Input<'_>)> {
    let mut marks = text.char_indices().filter(|&(_, ch)| is_mark(ch));
    let (at, mark) = marks.next().ok_or(TRACE)?;
    let end = at + mark.len_utf8();
    let trailing = marks.next();
    if trailing.is_some_and(|(at, mark)| at + mark.len_utf8() != text.len()) {
        return Err(TRACE);
    }
    let (left_text, right_text) = text.split_at(end);
    let left = input(left_text, true)?;
    let right = input(right_text, trailing.is_some())?;
    // A two-part literal without a trailing mark belongs to the legacy path.
    if right.suffix.is_none() && matches!(scope(text), Ok(Scope::Literal(parts)) if parts.len() == 2) {
        return Err(TRACE);
    }
    Ok((left, right))
}

fn joined<T: PartialEq>(whole: &[T], left: &[T], right: &[T]) -> bool {
    let (Some(left_len), Some(right_len)) = (
        left.len().checked_sub(1), right.len().checked_sub(1),
    ) else {
        return false;
    };
    if left_len == 0 || right_len == 0 || left_len.checked_add(right_len) != Some(whole.len()) {
        return false;
    }
    whole[..left_len] == left[..left_len] && whole[left_len..] == right[1..]
}

macro_rules! matches_join {
    ($whole:expr, $left:expr, $right:expr) => {
        joined(&($whole).phone_symbols, &($left).phone_symbols, &($right).phone_symbols)
            && joined(&($whole).phone_tones, &($left).phone_tones, &($right).phone_tones)
            && joined(&($whole).ids, &($left).ids, &($right).ids)
            && joined(&($whole).attn, &($left).attn, &($right).attn)
            && joined(&($whole).word2ph, &($left).word2ph, &($right).word2ph)
            && ($whole).model_text.strip_prefix(($left).model_text.as_str()) == Some(($right).model_text.as_str())
    };
}

fn spoken_bounds<S: AsRef<str>>(groups: &[Group], raw: &[S]) -> R<()> {
    if raw.first().map(AsRef::as_ref) != Some("_") || raw.last().map(AsRef::as_ref) != Some("_") {
        return Err(TRACE);
    }
    let end = raw.len().checked_sub(1).ok_or(TRACE)?;
    let mut next = 1;
    for group in groups {
        if group.comma.is_some() || group.moras.is_empty() {
            return Err(TRACE);
        }
        for range in &group.moras {
            if range.start != next || range.end <= next || range.end > end {
                return Err(TRACE);
            }
            next = range.end;
        }
    }
    if next == 1 || next != end {
        return Err(TRACE);
    }
    Ok(())
}

fn shift_right(groups: &mut [Group], left_len: usize) -> R<()> {
    let offset = left_len.checked_sub(2).ok_or(TRACE)?;
    for group in groups {
        for range in &mut group.moras {
            let start = range.start.checked_add(offset).ok_or(TRACE)?;
            let end = range.end.checked_add(offset).ok_or(TRACE)?;
            *range = start..end;
        }
    }
    Ok(())
}

struct Segment {
    actual: Acoustic,
    groups: Vec<Group>,
    query: Query,
    appended: Option<Mora>,
}

fn segment(
    input: Input<'_>,
    acoustic: &mut impl FnMut(&str) -> R<Acoustic>,
) -> R<Segment> {
    let stem = acoustic(input.stem)?;
    let (groups, mut query) = baseline(input.stem, input.scope, &stem)?;
    spoken_bounds(&groups, &stem.phone_symbols)?;
    if query.accent_phrases.len() != groups.len() {
        return Err(TRACE);
    }
    let Some(suffix) = input.suffix else {
        return Ok(Segment { actual: stem, groups, query, appended: None });
    };
    let actual = acoustic(input.text)?;
    let proof = suffix.prove(&stem, &actual, &groups, |group| {
        let start = group.moras.first().map_or(0, |range| range.start);
        let end = group.moras.last().map_or(0, |range| range.end);
        (start..end, group.comma.is_some())
    })?;
    query = proof.project(query)?;
    let appended = query.accent_phrases.last_mut().and_then(|p| p.moras.pop()).ok_or(TRACE)?;
    Ok(Segment { actual, groups, query, appended: Some(appended) })
}

struct Appended {
    phrase: usize,
    mora: Mora,
}

pub(super) struct ProvenInternal {
    whole: Acoustic,
    groups: Vec<Group>,
    spoken: Query,
    appended: Vec<Appended>,
}

fn combine(
    text: &str,
    mut left: Query,
    left_mora: Mora,
    mut right: Query,
    right_mora: Option<Mora>,
) -> R<(Query, Vec<Appended>)> {
    let mut appended = vec![Appended {
        phrase: left.accent_phrases.len().checked_sub(1).ok_or(TRACE)?,
        mora: left_mora,
    }];
    left.accent_phrases.append(&mut right.accent_phrases);
    if let Some(mora) = right_mora {
        appended.push(Appended {
            phrase: left.accent_phrases.len().checked_sub(1).ok_or(TRACE)?,
            mora,
        });
    }
    left.kana = text.into();
    Ok((left, appended))
}

fn accept(
    mut got: Query,
    spoken: &Query,
    appended: &[Appended],
) -> R<Vec<usize>> {
    for suffix in appended {
        let phrase = got.accent_phrases.get_mut(suffix.phrase).ok_or(EDIT)?;
        if phrase.moras.pop().as_ref() != Some(&suffix.mora) {
            return Err(EDIT);
        }
    }
    accepted(got, spoken)
}

pub(super) fn prove(
    text: &str,
    mut acoustic: impl FnMut(&str) -> R<Acoustic>,
) -> R<ProvenInternal> {
    let (left, right) = split(text)?;
    let mut left = segment(left, &mut acoustic)?;
    let mut right = segment(right, &mut acoustic)?;
    let whole = acoustic(text)?;
    alignment(&whole)?;
    if !matches_join!(whole, left.actual, right.actual) {
        return Err(TRACE);
    }
    shift_right(&mut right.groups, left.actual.phone_symbols.len())?;
    left.groups.append(&mut right.groups);
    let (spoken, appended) = combine(
        text,
        left.query,
        left.appended.ok_or(TRACE)?,
        right.query,
        right.appended,
    )?;
    Ok(ProvenInternal { whole, groups: left.groups, spoken, appended })
}

impl ProvenInternal {
    pub(super) fn into_query(mut self) -> R<Query> {
        for suffix in self.appended {
            let phrase = self.spoken.accent_phrases.get_mut(suffix.phrase).ok_or(TRACE)?;
            phrase.moras.push(suffix.mora);
        }
        Ok(self.spoken)
    }

    pub(super) fn into_edit(self, got: Query) -> R<(Acoustic, Vec<Group>, Vec<usize>)> {
        let accents = accept(got, &self.spoken, &self.appended)?;
        Ok((self.whole, self.groups, accents))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::Phrase;

    #[test]
    fn admits_two_supported_spans_only() {
        for (internal, trailing) in [('。', ""), ('!', "？"), ('？', "、"), ('、', "！")] {
            let text = format!("ア{internal}漢字{trailing}");
            let (left, right) = split(&text).unwrap();
            assert_eq!((left.stem, right.stem), ("ア", "漢字"));
            assert!(left.suffix.is_some());
            assert_eq!(right.suffix.is_some(), !trailing.is_empty());
        }
        for text in [
            "", "。", "ア", "ア？", "？イ", "ア！！イ", "ア？イ？。", "ア？イ！ウ",
            "ア？イ；", "ア；イ？", "a？イ", "ア？イ ", "ア？、",
        ] {
            assert!(split(text).is_err(), "{text}");
        }
        for text in ["ア、イ", "ア,イ"] {
            let legacy = matches!(scope(text), Ok(Scope::Literal(parts)) if parts.len() == 2);
            assert_eq!(split(text).is_err(), legacy, "{text}");
        }
    }

    #[derive(Clone)]
    struct Shape {
        phone_symbols: Vec<&'static str>,
        phone_tones: Vec<u8>,
        ids: Vec<u32>,
        attn: Vec<u8>,
        word2ph: Vec<usize>,
        model_text: String,
    }

    fn shape(symbols: &[&'static str], tones: &[u8], ids: &[u32], widths: &[usize], text: &str) -> Shape {
        Shape {
            phone_symbols: symbols.into(),
            phone_tones: tones.into(),
            ids: ids.into(),
            attn: vec![1; ids.len()],
            word2ph: widths.into(),
            model_text: text.into(),
        }
    }

    #[test]
    fn compares_each_retained_field_and_exact_model_text() {
        // Structural vectors only; these are not native fixtures.
        let left = shape(&["_", "a", "?", "_"], &[0, 1, 0, 0], &[7, 8, 9, 90], &[3, 2, 2, 2], "left?");
        let right = shape(&["_", "i", "_"], &[0, 2, 0], &[91, 10, 11], &[3, 2, 2], "right");
        let whole = shape(
            &["_", "a", "?", "i", "_"], &[0, 1, 0, 2, 0], &[7, 8, 9, 10, 11], &[3, 2, 2, 2, 2], "left?right",
        );
        assert!(matches_join!(whole, left, right));
        let changes: [fn(&mut Shape); 6] = [
            |s| s.phone_symbols[2] = "!",
            |s| s.phone_tones[3] = 1,
            |s| s.ids[4] = 12,
            |s| s.attn[2] = 0,
            |s| s.word2ph[0] = 2,
            |s| s.model_text.insert(5, ' '),
        ];
        for change in changes {
            let mut changed = whole.clone();
            change(&mut changed);
            assert!(!matches_join!(changed, left, right));
        }
        assert!(!joined(&whole.ids[..4], &left.ids, &right.ids));
        assert!(!joined(&whole.ids, &left.ids, &[]));
    }

    #[test]
    fn right_spans_start_after_the_internal_mark() {
        let mut groups = vec![
            Group { moras: vec![1..3, 3..4], comma: None },
            Group { moras: vec![4..5], comma: None },
        ];
        shift_right(&mut groups, 6).unwrap();
        assert_eq!(groups[0].moras, [5..7, 7..8]);
        assert_eq!(groups[1].moras, [8..9]);
        assert_eq!(shift_right(&mut groups, 1), Err(TRACE));
        groups[0].moras[0] = 1..usize::MAX;
        assert_eq!(shift_right(&mut groups, 3), Err(TRACE));
    }

    fn mora(text: &str, vowel: &str) -> Mora {
        Mora {
            text: text.into(),
            consonant: None,
            consonant_length: None,
            vowel: vowel.into(),
            vowel_length: 0.0,
            pitch: 0.0,
        }
    }

    fn query(kana: &str) -> Query {
        Query {
            accent_phrases: (0..2).map(|_| Phrase {
                moras: vec![mora("ア", "a")],
                accent: 1,
                pause_mora: None,
                is_interrogative: false,
            }).collect(),
            speed_scale: 1.0,
            intonation_scale: 1.0,
            tempo_dynamics_scale: 1.0,
            pitch_scale: 0.0,
            volume_scale: 1.0,
            pre_phoneme_length: 0.0,
            post_phoneme_length: 0.0,
            pause_length: None,
            pause_length_scale: 1.0,
            output_sampling_rate: 24_000,
            output_stereo: false,
            kana: kana.into(),
        }
    }

    #[test]
    fn accepts_only_exact_final_moras_at_their_recorded_phrase_indices() {
        let full = "アア？アア！";
        let (base, records) = combine(full, query("アア？"), mora("?", "pau"),
                                      query("アア！"), Some(mora("!", "pau"))).unwrap();
        assert_eq!(records.iter().map(|s| s.phrase).collect::<Vec<_>>(), [1, 3]);
        let projected = || {
            let mut got = query(full);
            got.accent_phrases.extend(query("").accent_phrases);
            got.accent_phrases[1].moras.push(mora("?", "pau"));
            got.accent_phrases[3].moras.push(mora("!", "pau"));
            got
        };
        assert_eq!(accept(projected(), &base, &records), Ok(vec![1; 4]));
        let changes: [fn(&mut Mora); 6] = [
            |m| m.text = "!".into(),
            |m| m.consonant = Some("k".into()),
            |m| m.consonant_length = Some(0.0),
            |m| m.vowel = "a".into(),
            |m| m.vowel_length = 0.25,
            |m| m.pitch = 1.0,
        ];
        for change in changes {
            let mut got = projected();
            change(&mut got.accent_phrases[1].moras[1]);
            assert_eq!(accept(got, &base, &records), Err(EDIT));
        }
        let mut got = projected();
        let misplaced = got.accent_phrases[1].moras.pop().unwrap();
        got.accent_phrases[0].moras.push(misplaced);
        assert_eq!(accept(got, &base, &records), Err(EDIT));
        let mut got = projected();
        got.accent_phrases[3].accent = 2;
        assert_eq!(accept(got, &base, &records), Err(EDIT));
        let mut got = projected();
        got.accent_phrases[1].pause_mora = Some(mora(",", "pau"));
        assert_eq!(accept(got, &base, &records), Err(EDIT));
        let mut got = projected();
        got.speed_scale = 2.0;
        assert_eq!(accept(got, &base, &records), Err(EDIT));
    }
}
