//! Narrow width and variant normalization for Japanese-only editor input.

use unicode_normalization::UnicodeNormalization;

/// Returns a changed Japanese-only candidate. `pairs` must be sorted by key.
pub(crate) fn normalize_width_candidate(raw: &str, pairs: &[(char, char)]) -> Option<String> {
    if raw.is_empty() || raw.len() > 192 {
        return None;
    }

    fn in_body(ch: char) -> bool {
        matches!(
            ch,
            '\u{3041}'..='\u{3096}'
                | '\u{30a1}'..='\u{30fa}'
                | '\u{3400}'..='\u{4dbf}'
                | '\u{4e00}'..='\u{9fff}'
                | 'ー'
                | '々'
        )
    }

    let lookup = |ch: char| {
        pairs
            .binary_search_by_key(&ch, |&(key, _)| key)
            .ok()
            .map(|index| pairs[index].1)
    };

    if !raw.chars().all(|ch| {
        in_body(ch)
            || matches!(ch, '\u{ff66}'..='\u{ff9f}' | '\u{3099}'..='\u{309a}')
            || lookup(ch).is_some_and(in_body)
    }) {
        return None;
    }

    let mut normalized = String::with_capacity(raw.len());
    for ch in raw.nfkc() {
        let replacement = lookup(ch).unwrap_or(ch);
        if !in_body(replacement) {
            return None;
        }
        normalized.push(replacement);
    }

    (!normalized.is_empty() && normalized != raw).then_some(normalized)
}

#[cfg(test)]
mod tests {
    use super::normalize_width_candidate;

    #[test]
    fn folds_width_and_composes_marks() {
        for (raw, expected) in [
            ("ﾊﾝｶｸ", "ハンカク"),
            ("ｶ\u{3099}", "ガ"),
            ("カﾞ", "ガ"),
            ("は\u{309a}", "ぱ"),
        ] {
            assert_eq!(normalize_width_candidate(raw, &[]).as_deref(), Some(expected));
        }
    }

    #[test]
    fn looks_up_folded_scalars_not_raw_keys() {
        let pairs = [('カ', '蚊'), ('ｶ', '香')];
        assert_eq!(normalize_width_candidate("ｶ", &pairs).as_deref(), Some("蚊"));
    }

    #[test]
    fn substitutes_once_without_following_chains() {
        let pairs = [('亜', '亞'), ('亞', '悪')];
        assert_eq!(normalize_width_candidate("亜", &pairs).as_deref(), Some("亞"));
    }

    #[test]
    fn admits_compatibility_key_only_with_body_value() {
        // U+F900 folds to 豈; the raw key only grants admission.
        let raw = "\u{f900}";
        assert_eq!(
            normalize_width_candidate(raw, &[('\u{f900}', '字')]).as_deref(),
            Some("豈")
        );
        assert_eq!(normalize_width_candidate(raw, &[('\u{f900}', 'a')]), None);
    }

    #[test]
    fn rejects_empty_and_unchanged_input() {
        assert_eq!(normalize_width_candidate("", &[]), None);
        assert_eq!(normalize_width_candidate("かな漢字", &[]), None);
    }

    #[test]
    fn rejects_out_of_body_raw_scalars() {
        for raw in ["ｶ ", "ｶ・", "ｶa", "ｶ😀", "ｶ\0", "ｶ\u{f900}"] {
            assert_eq!(normalize_width_candidate(raw, &[]), None, "{raw:?}");
        }
    }

    #[test]
    fn rejects_out_of_body_output() {
        assert_eq!(normalize_width_candidate("ｶ\u{309a}", &[]), None);
        assert_eq!(normalize_width_candidate("ｶ", &[('カ', 'a')]), None);
    }

    #[test]
    fn limits_raw_utf8_bytes() {
        let raw = "ｶ".repeat(64);
        let expected = "カ".repeat(64);
        assert_eq!(raw.len(), 192);
        assert_eq!(
            normalize_width_candidate(&raw, &[]).as_deref(),
            Some(expected.as_str())
        );
        let over = raw + "ｶ";
        assert_eq!(normalize_width_candidate(&over, &[]), None);
    }
}

#[cfg(test)]
mod pinned_width_gate {
    use super::*;

    #[test]
    fn verifies_against_pinned_python_width_boundary() {
        let path = std::env::var_os("AIVIS_WIDTH_BOUNDARY_ORACLE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from("tests/fixtures/width-normalization.json")
            });
        let data=std::fs::read_to_string(path).unwrap();
        let rows:Vec<(String,Option<String>)>=serde_json::from_str(&data).unwrap();
        assert_eq!(rows.len(),1704);
        for (raw,expected) in rows {
            assert_eq!(normalize_width_candidate(&raw,&[]),expected,"{raw:?}");
        }
        for mark in ['ゝ','ゞ','ヽ','ヾ'] {
            assert_eq!(normalize_width_candidate(&format!("ｶ{mark}"),&[]),None);
            assert_eq!(normalize_width_candidate("ｶ",&[('カ',mark)]),None);
        }
        assert_eq!(normalize_width_candidate("ｺｰﾋｰ日々",&[]).as_deref(),Some("コーヒー日々"));
    }
}
