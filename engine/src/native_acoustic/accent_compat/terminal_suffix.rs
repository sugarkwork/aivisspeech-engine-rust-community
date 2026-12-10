//! Verified terminal punctuation compatibility for isolated native synthesis.

use std::ops::Range;

use super::{
    accepted, alignment, canonical_label_phone, phone, Acoustic, Group, Mora, Query, Scope, EDIT,
    R, TRACE,
};

pub(super) struct Suffix<'a> {
    original: &'a str,
    stem: &'a str,
    raw: char,
    mark: &'static str,
}

pub(super) struct ProvenSuffix<'a>(Suffix<'a>);

fn mapped(ch: char) -> Option<&'static str> {
    match ch {
        '.' | '。' => Some("."),
        '!' | '！' => Some("!"),
        '?' | '？' => Some("?"),
        ',' | '、' => Some(","),
        _ => None,
    }
}

pub(super) fn split<'a>(
    original: &'a str,
    scope: impl FnOnce(&'a str) -> Option<Scope<'a>>,
) -> Option<Suffix<'a>> {
    let (at, raw) = original.char_indices().next_back()?;
    let mark = mapped(raw)?;
    let stem = original.get(..at)?;
    if stem.is_empty() || stem.chars().any(|ch| mapped(ch).is_some()) {
        return None;
    }
    match scope(stem)? {
        Scope::Literal(parts) if parts.len() == 1 => {}
        Scope::Lexical => {}
        _ => return None,
    }
    Some(Suffix { original, stem, raw, mark })
}

// Only the penultimate element may be new; even the final boundary is retained.
fn insertion<'a, T: PartialEq>(stem: &[T], full: &'a [T]) -> R<&'a T> {
    let (stem_end, stem_prefix) = stem.split_last().ok_or(TRACE)?;
    let (full_end, full_prefix) = full.split_last().ok_or(TRACE)?;
    let (inserted, retained) = full_prefix.split_last().ok_or(TRACE)?;
    if stem_end != full_end || stem_prefix != retained {
        return Err(TRACE);
    }
    Ok(inserted)
}

fn raw_insertion<S: AsRef<str> + PartialEq, T: PartialEq + From<u8>>(
    stem: (&[S], &[T]),
    full: (&[S], &[T]),
    mark: &str,
) -> R<usize> {
    if stem.0.len() < 3 || stem.0.len() != stem.1.len() || full.0.len() != full.1.len()
        || stem.0.first().map(AsRef::as_ref) != Some("_")
        || stem.0.last().map(AsRef::as_ref) != Some("_")
    {
        return Err(TRACE);
    }
    if insertion(stem.0, full.0)?.as_ref() != mark || *insertion(stem.1, full.1)? != T::from(0) {
        return Err(TRACE);
    }
    stem.0.len().checked_sub(1).ok_or(TRACE)
}

fn label_alignment<S: AsRef<str>, L: AsRef<str>>(
    raw: &[S], labels: &[L], pause: Option<usize>,
) -> R<()> {
    let last = raw.len().checked_sub(1).ok_or(TRACE)?;
    if raw.len() != labels.len() {
        return Err(TRACE);
    }
    for (i, (symbol, label)) in raw.iter().zip(labels).enumerate() {
        let symbol = symbol.as_ref();
        let p = phone(label.as_ref()).into_iter().next().ok_or(TRACE)?;
        let aligned = if i == 0 || i == last {
            symbol == "_" && p == "sil"
        } else if pause == Some(i) {
            p == "pau"
        } else {
            !matches!(p, "sil" | "pau" | "")
                && !matches!(symbol, "_" | "sil" | "pau" | "")
                && !symbol.chars().any(|ch| mapped(ch).is_some())
                && canonical_label_phone(p) == symbol
        };
        if !aligned {
            return Err(TRACE);
        }
    }
    Ok(())
}

fn token_alignment<I, A, W>(
    stem: (&[I], &[A], &[W], usize),
    full: (&[I], &[A], &[W], usize),
) -> R<()>
where
    I: PartialEq,
    A: PartialEq + From<u8>,
    W: Copy + PartialEq + TryInto<usize>,
{
    fn width<W: TryInto<usize>>(w: W) -> R<usize> {
        w.try_into().map_err(|_| TRACE)
    }

    // word2ph is in blank-interspersed encoder slots. The initial boundary
    // owns the leading blank; each subsequent phone owns two slots.
    for (ids, attn, buckets, slots) in [stem, full] {
        if ids.len() < 3 || ids.len() != attn.len() || ids.len() != buckets.len() {
            return Err(TRACE);
        }
        let mut sum = 0usize;
        for (i, (&bucket, active)) in buckets.iter().zip(attn).enumerate() {
            let n = width(bucket)?;
            if (i == 0 && n != 3)
                || (i != 0 && n % 2 != 0)
                || (i + 1 == buckets.len() && n != 2)
                || (n != 0 && *active != A::from(1))
            {
                return Err(TRACE);
            }
            sum = sum.checked_add(n).ok_or(TRACE)?;
        }
        if sum != slots {
            return Err(TRACE);
        }
    }
    insertion(stem.0, full.0)?;
    if *insertion(stem.1, full.1)? != A::from(1)
        || width(*insertion(stem.2, full.2)?)? != 2
        || full.3.checked_sub(stem.3) != Some(2)
    {
        return Err(TRACE);
    }
    Ok(())
}

fn group_cover(spans: impl IntoIterator<Item = (Range<usize>, bool)>, pause: usize) -> R<()> {
    let mut next = 1;
    for (range, comma) in spans {
        if comma || range.start != next || range.end <= next || range.end > pause {
            return Err(TRACE);
        }
        next = range.end;
    }
    if next == 1 || next != pause {
        return Err(TRACE);
    }
    Ok(())
}

impl<'a> Suffix<'a> {
    pub(super) fn stem(&self) -> &'a str {
        self.stem
    }

    // `span` reads a baseline Group's half-open raw-phone range and comma flag.
    pub(super) fn prove(
        self,
        stem: &Acoustic,
        marked: &Acoustic,
        groups: &[Group],
        span: impl FnMut(&Group) -> (Range<usize>, bool),
    ) -> R<ProvenSuffix<'a>> {
        let tail = marked.model_text.strip_prefix(stem.model_text.as_str()).ok_or(TRACE)?;
        let mut raw = [0; 4];
        let raw: &str = self.raw.encode_utf8(&mut raw);
        if stem.model_text.is_empty() || (tail != raw && tail != self.mark) {
            return Err(TRACE);
        }
        let pause = raw_insertion(
            (&stem.phone_symbols, &stem.phone_tones),
            (&marked.phone_symbols, &marked.phone_tones),
            self.mark,
        )?;
        label_alignment(&stem.phone_symbols, &stem.labels, None)?;
        // MeCab/SBV2 can align the terminal symbol through the actual acoustic
        // vectors even when HTS emits only its trailing sil, not a separate pau.
        if marked.labels.len().checked_add(1)==Some(marked.phone_symbols.len()) {
            label_alignment(&stem.phone_symbols, &marked.labels, None)?;
        } else {
            label_alignment(&marked.phone_symbols, &marked.labels, Some(pause))?;
        }
        alignment(stem)?;
        alignment(marked)?;
        token_alignment(
            (&stem.ids, &stem.attn, &stem.word2ph, stem.phones.len()),
            (&marked.ids, &marked.attn, &marked.word2ph, marked.phones.len()),
        )?;
        group_cover(groups.iter().map(span), pause)?;
        Ok(ProvenSuffix(self))
    }
}

impl ProvenSuffix<'_> {
    fn mora(&self) -> Mora {
        Mora {
            text: self.0.mark.into(),
            consonant: None,
            consonant_length: None,
            vowel: "pau".into(),
            vowel_length: 0.0,
            pitch: 0.0,
        }
    }

    pub(super) fn project(&self, mut stem: Query) -> R<Query> {
        if stem.kana != self.0.stem {
            return Err(TRACE);
        }
        stem.accent_phrases.last_mut().ok_or(TRACE)?.moras.push(self.mora());
        stem.kana.push(self.0.raw);
        Ok(stem)
    }

    pub(super) fn accept(&self, mut got: Query, stem: &Query) -> R<Vec<usize>> {
        if got.kana != self.0.original || got.kana.pop() != Some(self.0.raw) {
            return Err(EDIT);
        }
        let last = got.accent_phrases.last_mut().ok_or(EDIT)?;
        if last.moras.pop() != Some(self.mora()) {
            return Err(EDIT);
        }
        accepted(got, stem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::Phrase;

    #[test]
    fn split_only_a_supported_final_glyph() {
        for (raw, mark) in [
            ('.', "."), ('。', "."), ('!', "!"), ('！', "!"),
            ('?', "?"), ('？', "?"), (',', ","), ('、', ","),
        ] {
            let text = format!("かな{raw}");
            let suffix = split(&text, |stem| (stem == "かな").then_some(Scope::Lexical)).unwrap();
            assert_eq!((suffix.original, suffix.stem(), suffix.raw, suffix.mark),
                       (text.as_str(), "かな", raw, mark));
        }
        for text in ["", "。", "かな", "かな！！", "か、な?", "かな? ", "かな；"] {
            assert!(split(text, |_| Some(Scope::Lexical)).is_none(), "{text}");
        }
        for text in [" かな？", "かな ？", "x？"] {
            assert!(split(text, |stem| (stem == "かな").then_some(Scope::Lexical)).is_none());
        }
    }

    // Structural DTO values only; they are not native fixtures.
    fn stem_query() -> Query {
        Query {
            accent_phrases: vec![Phrase {
                moras: vec![Mora {
                    text: "ア".into(),
                    consonant: None,
                    consonant_length: None,
                    vowel: "a".into(),
                    vowel_length: 0.25,
                    pitch: 1.0,
                }],
                accent: 1,
                pause_mora: None,
                is_interrogative: true,
            }],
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
            kana: "ア".into(),
        }
    }

    #[test]
    fn dto_round_trip_and_exact_suffix_validation() {
        // Construct the private witness only to exercise the DTO layer in isolation.
        let proven = ProvenSuffix(split("ア？", |_| Some(Scope::Lexical)).unwrap());
        let base = stem_query();
        let projected = || proven.project(stem_query()).unwrap();
        let got = projected();
        assert_eq!(got.kana, "ア？");
        assert_eq!(got.accent_phrases[0].moras.len(), 2);
        assert_eq!(got.accent_phrases[0].moras[1].text, "?");
        assert_eq!(proven.accept(got, &base).unwrap(), vec![1]);

        let mut got = projected();
        got.kana = "ア?".into();
        assert_eq!(proven.accept(got, &base), Err(EDIT));
        let mut got = projected();
        got.accent_phrases[0].moras[1].pitch = 0.5;
        assert_eq!(proven.accept(got, &base), Err(EDIT));
        let mut got = projected();
        got.accent_phrases[0].accent = 2;
        assert_eq!(proven.accept(got, &base), Err(EDIT));
        let mut got = projected();
        got.speed_scale = 2.0;
        assert_eq!(proven.accept(got, &base), Err(EDIT));
    }

    #[test]
    fn structural_insertion_rejects_changed_or_unaligned_elements() {
        let stem = (&["_", "a", "_"][..], &[0u8, 1, 0][..]);
        let full = (&["_", "a", "?", "_"][..], &[0u8, 1, 0, 0][..]);
        assert_eq!(raw_insertion(stem, full, "?"), Ok(2));
        assert_eq!(raw_insertion(stem, (full.0, &[0, 2, 0, 0]), "?"), Err(TRACE));
        assert_eq!(raw_insertion(stem, (full.0, &[0, 1, 1, 0]), "?"), Err(TRACE));
        for wrong in ["pau", "!"] {
            assert_eq!(raw_insertion(stem, (&["_", "a", wrong, "_"], full.1), "?"), Err(TRACE));
        }
        assert_eq!(raw_insertion(stem, stem, "?"), Err(TRACE));

        // Arbitrary token identities; the proof knows only equality and alignment.
        let stem_tokens = (&[10, 20, 30][..], &[1u8; 3][..], &[3usize, 2, 2][..], 7);
        let tokens = (&[10, 20, 40, 30][..], &[1u8; 4][..], &[3usize, 2, 2, 2][..], 9);
        assert!(token_alignment(stem_tokens, tokens).is_ok());
        assert_eq!(token_alignment(stem_tokens, (&[10, 21, 40, 30], tokens.1, tokens.2, 9)), Err(TRACE));
        assert_eq!(token_alignment(stem_tokens, (tokens.0, tokens.1, &[3, 4, 0, 2], 9)), Err(TRACE));

        assert!(group_cover([(1..2, false)], 2).is_ok());
        assert_eq!(group_cover([(1..3, false)], 2), Err(TRACE));
    }
}
