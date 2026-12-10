//! Project one full NJD analysis into Aivis accent phrases.
use super::{
    Acoustic, Group, Query, R, TRACE, alignment,
    canonical_label_phone, check_pron_phones, next_pron_mora, phone, project_contours,
    sentence_ranges,
};
use sbv2_core::norm::{PUNCTUATIONS, replace_punctuation};

// Whole-text projection is bounded by the engine's text budget and the
// validated OpenJTalk response, without the legacy editor projection's cap.
const MAX_PROJECTED_MORAS: usize = crate::MAX_TEXT_BYTES;

fn punctuation(value: &str) -> bool {
    PUNCTUATIONS.contains(&value)
}

/// Aivis divides punctuation blocks before splitting on the tone contour.
pub(super) fn project(text: &str, a: &Acoustic) -> R<(Vec<Group>, Query)> {
    alignment(a)?;
    let evidence = &a.accent_evidence;
    let pairs = &evidence.rows;
    let pos = &evidence.row_pos;
    if pairs.is_empty() || pairs.len() > MAX_PROJECTED_MORAS || pairs.len() != pos.len()
        || !(3..=2 * MAX_PROJECTED_MORAS + 2).contains(&a.phone_symbols.len())
        || a.phone_symbols.len() != a.phone_tones.len()
        || a.phone_symbols.first().is_none_or(|p| p != "_")
        || a.phone_symbols.last().is_none_or(|p| p != "_")
        || a.phone_tones.first() != Some(&0) || a.phone_tones.last() != Some(&0)
    {
        return Err(TRACE);
    }
    let labels = a.labels.iter().map(|label| phone(label).ok_or(TRACE))
        .collect::<R<Vec<_>>>()?;
    let end = a.phone_symbols.len() - 1;
    if labels.len() < 2 || labels.first() != Some(&"sil") || labels.last() != Some(&"sil")
        || !labels[1..labels.len() - 1].iter().copied().filter(|&p| p != "pau")
            .map(canonical_label_phone)
            .eq(a.phone_symbols[1..end].iter().map(String::as_str).filter(|p| !punctuation(p)))
    {
        return Err(TRACE);
    }

    let mut moras = Vec::new();
    let mut tones = Vec::new();
    let mut starts = Vec::new();
    let mut blocks = vec![0];
    let mut previous_symbol = false;
    let mut previous_vowel = None;
    let mut cursor = 1;
    for ((surface, pron), pos) in pairs.iter().zip(pos) {
        let clean = pron.replace('’', "");
        let spelling;
        let mut rest = if matches!(clean.as_str(), "、" | "！" | "？") {
            spelling = replace_punctuation(surface.clone());
            &spelling
        } else {
            &clean
        }.as_str();
        if rest.is_empty() || rest.len() > 12 * MAX_PROJECTED_MORAS {
            return Err(TRACE);
        }
        let attach = matches!(pos.as_str(), "助詞" | "助動詞") && !moras.is_empty();
        let mut first = !attach;
        while let Some(ch) = rest.chars().next() {
            if cursor >= end || moras.len() == MAX_PROJECTED_MORAS {
                return Err(TRACE);
            }
            let symbol = &rest[..ch.len_utf8()];
            let is_symbol = punctuation(symbol);
            if previous_symbol && !is_symbol {
                blocks.push(moras.len());
            }
            let stop = if is_symbol {
                if a.phone_symbols[cursor] != symbol || a.phone_tones[cursor] != 0 {
                    return Err(TRACE);
                }
                rest = &rest[ch.len_utf8()..];
                previous_vowel = None;
                cursor + 1
            } else {
                let (tail, onset, vowel) = next_pron_mora(rest, previous_vowel)?;
                let stop = cursor + 1 + usize::from(onset.is_some());
                if stop > end {
                    return Err(TRACE);
                }
                check_pron_phones(&a.phone_symbols[cursor..stop], onset, vowel)?;
                rest = tail;
                previous_vowel = Some(vowel);
                stop
            };
            let tone = a.phone_tones[cursor];
            if !matches!(tone, 0 | 1) || a.phone_tones[cursor..stop].iter().any(|&t| t != tone) {
                return Err(TRACE);
            }
            moras.push(cursor..stop);
            starts.push(first);
            tones.push(tone);
            previous_symbol = is_symbol;
            first = false;
            cursor = stop;
        }
    }
    if cursor != end {
        return Err(TRACE);
    }
    blocks.push(moras.len());
    let groups = blocks.windows(2).flat_map(|b| {
        sentence_ranges(&tones[b[0]..b[1]], &starts[b[0]..b[1]])
            .into_iter()
            .map(|r| Group { moras: moras[b[0] + r.start..b[0] + r.end].to_vec(), comma: None })
            .collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    let query = project_contours(text, a, &groups, |_, _| Ok(()), false)?;
    Ok((groups, query))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_acoustic::AccentEvidence;

    #[test]
    fn keeps_consecutive_symbol_moras_in_their_phrase() {
        let symbols = ["_", "a", "m", "e", "!", "?", "f", "u", "r", "u", "_"];
        let n = 2 * symbols.len() + 1;
        let a = Acoustic {
            accent_evidence: AccentEvidence {
                rows: [("雨", "アメ"), ("！", "！"), ("？", "？"), ("降る", "フル")]
                    .map(|(s, p)| (s.into(), p.into())).to_vec(),
                row_pos: ["名詞", "記号", "記号", "動詞"].map(String::from).to_vec(),
                ..Default::default()
            },
            model_text: "雨!?降る".into(),
            labels: ["sil", "a", "m", "e", "pau", "f", "u", "r", "u", "sil"]
                .map(|p| format!("xx-{p}+xx")).to_vec(),
            phone_symbols: symbols.map(String::from).to_vec(),
            phone_tones: vec![0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0],
            ids: vec![6],
            attn: vec![1],
            word2ph: vec![n],
            phones: vec![0; n],
            tones: vec![0; n],
            lang: vec![0; n],
        };
        let (_, query) = project("雨！？降る", &a).unwrap();
        let groups = query.accent_phrases.iter().map(|phrase| {
            (phrase.moras.iter().map(|m| m.text.as_str()).collect::<String>(), phrase.accent)
        }).collect::<Vec<_>>();
        assert_eq!(groups, [("アメ!?".into(), 1), ("フル".into(), 2)]);
    }
}
