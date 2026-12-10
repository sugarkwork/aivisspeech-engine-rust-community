//! Dictionary-backed normalization for ordinary Latin words in simple Japanese text.
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

type Entry = (&'static str, &'static str);
static LEXICON: OnceLock<Vec<Entry>> = OnceLock::new();

fn exact(word: &str) -> Option<&'static str> {
    let lexicon = LEXICON.get_or_init(|| {
        include_str!(concat!(env!("OUT_DIR"), "/latin_word_readings.tsv")).lines()
            .map(|line| line.split_once('\t').expect("generated Latin reading entry"))
            .collect()
    });
    let index = lexicon.binary_search_by(|entry| entry.0.cmp(word)).ok()?;
    Some(lexicon[index].1)
}

fn lookup(word: &str) -> Option<&'static str> {
    exact(word).or_else(|| {
        if word.bytes().any(|byte| byte.is_ascii_uppercase()) {
            exact(&word.to_ascii_lowercase())
        } else {
            None
        }
    })
}

fn word_end(source: &str) -> usize {
    let bytes = source.as_bytes();
    let mut end = bytes.iter().take_while(|byte| byte.is_ascii_alphabetic()).count();
    while matches!(bytes.get(end), Some(b'\'' | b'-'))
        && bytes.get(end + 1).is_some_and(u8::is_ascii_alphabetic)
    {
        end += 1 + bytes[end + 1..].iter().take_while(|byte| byte.is_ascii_alphabetic()).count();
    }
    end
}

fn append_word(word: &str, out: &mut String) -> Option<()> {
    if let Some(reading) = lookup(word) {
        out.push_str(reading);
    } else if let Some(stem) = word.strip_suffix("'s").or_else(|| word.strip_suffix("'S")) {
        out.push_str(lookup(stem)?);
        out.push('ズ');
    } else if word.contains('-') {
        for part in word.split('-') {
            out.push_str(lookup(part)?);
        }
    } else {
        return None;
    }
    Some(())
}

pub(super) fn normalize(text: &str) -> Option<String> {
    if !text.chars().any(|c| c.is_ascii_alphabetic() || matches!(c, 'Ａ'..='Ｚ' | 'ａ'..='ｚ')) {
        return None;
    }
    // Ideographic spaces are pauses in the pinned Python normalizer.
    let normalized: String = text.replace('　', "、").nfkc().collect::<String>()
        .replace('’', "'").replace('‐', "-");
    if !normalized.chars().all(|c| c.is_ascii_alphabetic() || matches!(c,
        'ぁ'..='ゖ' | 'ァ'..='ヺ' | '㐀'..='䶿' | '一'..='鿿' | '々' | 'ー'
        | ' ' | '\t' | '\n' | '\r' | '、' | '。' | ',' | '.' | '!' | '?' | '-' | '\''
    )) {
        return None;
    }

    let mut source = normalized.as_str();
    let mut result = String::with_capacity(source.len());
    while let Some(start) = source.find(|c: char| c.is_ascii_alphabetic()) {
        result.push_str(&source[..start]);
        let (word, tail) = source[start..].split_at(word_end(&source[start..]));
        let next = tail.trim_start_matches([' ', '\t']);
        if word == "a" && next.len() < tail.len()
            && next.starts_with(|c: char| c.is_ascii_alphabetic())
        {
            result.push('ア');
        } else {
            append_word(word, &mut result)?;
        }
        source = tail;
    }
    result.push_str(source);
    // Ordinary English word spaces are consumed by final punctuation cleanup.
    result.retain(|c| c != ' ' && c != '\t');
    (result.len() <= crate::MAX_TEXT_BYTES).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires optional reading assets"]
    fn reads_dictionary_words_and_preserves_token_boundaries() {
        assert_eq!(normalize("ｈｅｌｌｏ world").as_deref(), Some("ハローワールド"));
        assert_eq!(normalize("a story").as_deref(), Some("アストーリー"));
        assert_eq!(normalize("Don't stop.").as_deref(), Some("ドントストップ."));
        assert_eq!(normalize("hello-world").as_deref(), Some("ハローワールド"));
        assert_eq!(normalize("今日はhello worldを読む。").as_deref(),
            Some("今日はハローワールドを読む。"));
        assert!(normalize("A 3").is_none());
        assert!(normalize("https://example.test/hello").is_none());
        assert!(normalize("hello zqxunregisteredqzx").is_none());
    }
}
