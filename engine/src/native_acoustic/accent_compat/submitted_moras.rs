use super::{Acoustic, EDIT, Query, R, TRACE, blanks, high};
use sbv2_core::{
    jtalk::JTalkProcess,
    mora::MORA_KATA_TO_MORA_PHONEMES,
    nlp,
    norm::{PUNCTUATIONS, SYMBOLS},
};

pub(super) fn apply(a: &mut Acoustic, query: &Query) -> R<()> {
    let mut phones = vec!["_".to_owned()];
    let mut tones = vec![0];
    for phrase in &query.accent_phrases {
        for (i, mora) in phrase.moras.iter().enumerate() {
            let tone = high(i + 1, phrase.accent);
            let text = mora.text.as_str();
            if PUNCTUATIONS.contains(&text) {
                phones.push(mora.text.clone());
                tones.push(tone);
            } else {
                let (consonant, vowel) = MORA_KATA_TO_MORA_PHONEMES.get(text).ok_or(EDIT)?;
                if let Some(consonant) = consonant {
                    phones.push(consonant.to_owned());
                    tones.push(tone);
                }
                phones.push(vowel.to_owned());
                tones.push(tone);
            }
        }
        if phrase.pause_mora.is_some() {
            phones.push(",".to_owned());
            tones.push(0);
        }
        if phones.len() > 2046 {
            return Err(EDIT);
        }
    }
    phones.push("_".to_owned());
    tones.push(0);
    if phones.iter().any(|p| !SYMBOLS.contains(&p.as_str())) {
        return Err(EDIT);
    }
    if phones != a.phone_symbols {
        let slots = JTalkProcess::word_slots_from_rows(&a.accent_evidence.rows).map_err(|_| TRACE)?;
        let expanded = remap(&a.word2ph, &slots, &a.phone_symbols, &phones)?;
        a.word2ph = expanded;
    }
    let (p, t, lang) = nlp::cleaned_text_to_sequence(phones.clone(), tones.clone());
    a.phones = blanks(&p);
    a.tones = blanks(&t);
    a.lang = blanks(&lang);
    a.phone_symbols = phones;
    a.phone_tones = tones;
    if a.word2ph.iter().sum::<usize>() != a.phones.len() {
        return Err(TRACE);
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq)]
enum Op { Keep, Insert, Delete }

fn symbol(p: &str) -> bool {
    PUNCTUATIONS.contains(&p)
}

fn align(generated: &[String], given: &[String]) -> R<Vec<Op>> {
    let cols = given.len() + 1;
    let cells = (generated.len() + 1).checked_mul(cols)
        .filter(|&n| n <= 4_200_000).ok_or(EDIT)?;
    let mut trace = vec![Op::Insert; cells];
    let mut prev: Vec<_> = (0..cols).collect();
    let mut current = vec![0; cols];
    for (row, g) in generated.iter().enumerate() {
        let i = row + 1;
        let g_symbol = symbol(g);
        current[0] = i;
        trace[i * cols] = Op::Delete;
        for (col, phone) in given.iter().enumerate() {
            let j = col + 1;
            let same = g == phone;
            let same_kind = g_symbol == symbol(phone);
            let replace = prev[j - 1] + if same { 0 } else if same_kind { 1 } else { 3 };
            let delete = prev[j] + 1;
            let insert = current[j - 1] + 1;
            let min = replace.min(delete).min(insert);
            current[j] = min;
            trace[i * cols + j] = if same && replace == min { Op::Keep }
                else if insert == min { Op::Insert }
                else if delete == min { Op::Delete } else { Op::Keep };
        }
        std::mem::swap(&mut prev, &mut current);
    }

    let (mut i, mut j) = (generated.len(), given.len());
    let mut ops = Vec::with_capacity(i + j);
    while i != 0 || j != 0 {
        let op = trace[i * cols + j];
        ops.push(op);
        i -= usize::from(op != Op::Insert);
        j -= usize::from(op != Op::Delete);
    }
    ops.reverse();
    Ok(ops)
}

fn remap(word2ph: &[usize], slots: &[usize], generated: &[String], given: &[String]) -> R<Vec<usize>> {
    if word2ph.len() < 2 || word2ph[0] != 3 || word2ph.last() != Some(&2)
        || slots.iter().sum::<usize>() + 2 != word2ph.len()
        || generated.len() < 2 || given.len() < 2
    {
        return Err(TRACE);
    }
    let mut offset = 1;
    let mut owner = Vec::new();
    for (word, &width) in slots.iter().enumerate() {
        if width == 0 {
            return Err(TRACE);
        }
        let entries = &word2ph[offset..offset + width];
        if entries.iter().any(|n| n % 2 != 0) {
            return Err(TRACE);
        }
        owner.extend(std::iter::repeat_n(word, entries.iter().sum::<usize>() / 2));
        offset += width;
    }
    let generated = &generated[1..generated.len()-1];
    let given = &given[1..given.len()-1];
    if owner.len() != generated.len() || (slots.is_empty() && !given.is_empty()) {
        return Err(TRACE);
    }
    let prefix = generated.iter().zip(given).take_while(|(a,b)| a == b).count();
    let suffix = generated[prefix..].iter().rev().zip(given[prefix..].iter().rev())
        .take_while(|(a,b)| a == b).count();
    let mut ops = vec![Op::Keep; prefix];
    ops.extend(align(&generated[prefix..generated.len()-suffix], &given[prefix..given.len()-suffix])?);
    ops.extend(std::iter::repeat_n(Op::Keep, suffix));

    let mut counts = vec![0; slots.len()];
    let fallback = owner.first().copied().unwrap_or(0);
    let (mut source_index, mut target_index) = (0, 0);
    let mut left = None;
    let mut cursor = 0;
    while cursor < ops.len() {
        if ops[cursor] == Op::Keep {
            let word = owner[source_index];
            counts[word] += 1;
            left = Some((word, symbol(&generated[source_index])));
            source_index += 1;
            target_index += 1;
            cursor += 1;
            continue;
        }
        let start = target_index;
        while cursor < ops.len() && ops[cursor] != Op::Keep {
            match ops[cursor] {
                Op::Delete => source_index += 1,
                Op::Insert => target_index += 1,
                Op::Keep => unreachable!(),
            }
            cursor += 1;
        }
        if start == target_index {
            continue;
        }
        let right = (cursor < ops.len()).then(|| (owner[source_index], symbol(&generated[source_index])));
        match (left, right) {
            (Some((l, kind)), Some((r, right_kind))) if kind != right_kind => {
                let keep_left = given[start..target_index].iter().take_while(|p| symbol(p) == kind).count();
                counts[l] += keep_left;
                counts[r] += target_index - start - keep_left;
            }
            (Some((word, _)), _) | (None, Some((word, _))) => counts[word] += target_index - start,
            (None, None) => counts[fallback] += target_index - start,
        }
    }

    let mut adjusted = vec![3];
    for (&width, count) in slots.iter().zip(counts) {
        adjusted.extend((0..width).map(|i| 2 * (count / width + usize::from(i < count % width))));
    }
    adjusted.push(2);
    Ok(adjusted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn phones(p: &[&str]) -> Vec<String> {
        p.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn preserves_boundaries_and_reallocates_edited_word_slots() {
        let generated = phones(&["_", "k", "a", "n", "a", ",", "b", "u", "_"]);
        let given = phones(&["_", "k", "a", "n", "a", "s", "u", ",", "u", "_"]);
        assert_eq!(remap(&[3, 4, 4, 2, 4, 2], &[2,1,1], &generated, &given),
            Ok(vec![3,6,6,2,2,2]));
        assert_eq!(remap(&[3, 4, 4, 2, 4, 2], &[2,1,1], &generated, &phones(&["_","_"])),
            Ok(vec![3,0,0,0,0,2]));
    }
}
