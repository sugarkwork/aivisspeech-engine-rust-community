//! Dictionary lookup and spelling recovery for supported text.
use std::{collections::HashMap, sync::OnceLock};
use unicode_normalization::UnicodeNormalization;

mod latin_words;

pub(super) fn dictionary_reading(text: &str) -> Option<String> {
    uppercase_reading(text).or_else(|| latin_words::normalize(text))
}

static UPPERCASE: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();

fn uppercase_reading(text: &str) -> Option<String> {
    if !text.chars().any(|c| c.is_ascii_uppercase() || ('Ａ'..='Ｚ').contains(&c))
        || !text.chars().all(|c| {
            matches!(c, 'A'..='Z' | 'Ａ'..='Ｚ' | '0'..='9' | '０'..='９'
                | 'ぁ'..='ゖ' | 'ァ'..='ヺ' | '｡'..='ﾟ' | '㐀'..='䶿' | '一'..='鿿'
                | '々' | 'ー' | ' ' | '\t' | '\n' | '\r' | '、' | '。' | '！' | '？'
                | '…' | ',' | '.' | '!' | '?')
        })
    {
        return None;
    }
    let dictionary = UPPERCASE.get_or_init(|| {
        include_str!(concat!(env!("OUT_DIR"), "/uppercase_readings.tsv")).lines()
            .map(|entry| entry.split_once('\t').expect("generated reading entry"))
            .collect()
    });
    let normalized: String = text.nfkc().collect();
    let mut source = normalized.as_str();
    let mut result = String::with_capacity(source.len());
    while let Some(start) = source.find(|c: char| c.is_ascii_uppercase()) {
        result.push_str(&source[..start]);
        let word_len = source[start..].bytes().take_while(u8::is_ascii_uppercase).count();
        let (token, tail) = source[start..].split_at(word_len);
        if source[..start].chars().next_back().is_some_and(|c| c.is_ascii_digit())
            || tail.trim_start_matches([' ', '\t']).starts_with(|c: char| c.is_ascii_digit())
        {
            return None;
        }
        result.push_str(dictionary.get(token)?);
        source = tail;
    }
    result.push_str(source);
    Some(result)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires optional reading assets"]
    fn retries_unknown_aliases_and_requires_exact_surface_coverage() {
        let unknown = "髙,名詞,一般,*,*,*,*,*".to_owned();
        let tail = "い,動詞,自立,*,*,一段,連用形,いる,イ,イ,0/1,*".to_owned();
        let features = [unknown, tail];
        assert_eq!(retry_variant_spelling("髙い", &features).as_deref(), Some("高い"));
        assert!(retry_variant_spelling("髙い字", &features).is_none());
        let punctuation = "。,記号,句点,*,*,*,。,。,。,0/0,*".to_owned();
        let punctuated = [features[0].clone(), features[1].clone(), punctuation];
        assert_eq!(retry_variant_spelling("髙い。", &punctuated).as_deref(), Some("高い。"));
        assert!(variant_spelling_is_covered("髙い。", "高い。", ["高い", "。"]));


        assert!(variant_spelling_is_covered("髙い棚", "高い棚", ["高い", "棚"]));
        assert!(!variant_spelling_is_covered("髙い棚", "高い棚", ["高い"]));
        assert!(!variant_spelling_is_covered("髙い", "高い棚", ["高い", "棚"]));
    }

    #[test]
    #[ignore = "requires optional reading assets"]
    fn translates_known_uppercase_tokens_in_supported_context() {
        assert_eq!(uppercase_reading("ＬＥＤとＵＳＢを使う。").as_deref(), Some("エルイーディーとユーエスビーを使う。"));
        assert!(uppercase_reading("USB3を使う。").is_none());
        assert!(uppercase_reading("https://example.test/USB").is_none());
        assert!(uppercase_reading("SOMEUNREGISTEREDTOKENを読む。").is_none());
    }
}

// Variant aliases are used to retry a failed dictionary reading. Aivis
// tokenizes the dictionary's canonical spelling when this recovery succeeds.
static VARIANTS: OnceLock<HashMap<char, char>> = OnceLock::new();

fn variants() -> &'static HashMap<char, char> {
    VARIANTS.get_or_init(|| {
        include_str!(concat!(env!("OUT_DIR"), "/variant_readings.tsv")).lines().map(|entry| {
            let (from, to) = entry.split_once('\t').expect("generated variant entry");
            (from.chars().next().unwrap(), to.chars().next().unwrap())
        }).collect()
    })
}

pub(super) fn variant_candidate(text: &str) -> bool {
    fn japanese(ch: char) -> bool {
        matches!(ch, '㐀'..='䶿' | '一'..='鿿' | '々' | 'ぁ'..='ゖ' | 'ァ'..='ヺ' | 'ー'
            | '。' | '、' | '！' | '？' | '…' | '.' | ',' | '!' | '?')
    }
    text.chars().all(japanese) && text.chars().any(|ch| variants().contains_key(&ch))
}

pub(super) fn retry_variant_spelling(text: &str, features: &[String]) -> Option<String> {
    if !variant_candidate(text) {
        return None;
    }
    // Only replace characters in unknown dictionary rows. Avoid changing
    // names or other known words containing the same variant.
    let mut result = String::with_capacity(text.len());
    let mut source = text;
    let mut changed = false;
    for feature in features {
        let (surface, rest) = feature.split_once(',')?;
        source = source.strip_prefix(surface)?;
        let unknown = rest.split(',').count() < 11;
        for ch in surface.chars() {
            let replacement = if unknown { variants().get(&ch).copied().unwrap_or(ch) } else { ch };
            changed |= replacement != ch;
            result.push(replacement);
        }
    }
    (source.is_empty() && changed).then_some(result)
}

/// Verify every alternate surface in order and preserve the source scalar count.
pub(super) fn variant_spelling_is_covered<'a>(
    original: &str, alternate: &str, rows: impl IntoIterator<Item = &'a str>,
) -> bool {
    original.chars().count() == alternate.chars().count()
        && rows.into_iter().try_fold(alternate, |rest, surface| rest.strip_prefix(surface))
            .is_some_and(str::is_empty)
}
