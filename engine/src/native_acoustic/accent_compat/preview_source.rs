//! Bounded source-text handling for Aivis dictionary editor preview.

use std::borrow::Cow;

/// Keeps submitted `AudioQuery.kana` separate from the text used for pronunciation.
pub(super) struct PreviewSource<'a> {
    raw: &'a str,
    stripped: &'a str,
}

impl<'a> PreviewSource<'a> {
    /// The caller handles missing or empty `kana` before selecting this source.
    pub(super) fn new(raw: &'a str) -> Self {
        let stripped = raw.trim_matches(|c: char| {
            c.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&c)
        });
        Self { raw, stripped }
    }

    /// Byte-exact source for public `query.kana` and exact DTO comparison.
    pub(super) fn raw(&self) -> &'a str {
        self.raw
    }

    /// The source after Python-style edge stripping, with no normalization.
    pub(super) fn stripped(&self) -> &'a str {
        self.stripped
    }

    /// Selects the entire baseline text to obtain for synthesis (Aivis lines 735–762).
    ///
    /// `parsed_last` is the last mora from trusted, successful g2p of `stripped()`,
    /// or `None` on failure or an empty result. `submitted_last` is the last mora
    /// of the last submitted phrase, or `None` if absent; never search backward.
    ///
    /// This is not a DTO patch, proof of staging, or permission to ignore a
    /// pipeline error.
    pub(super) fn synthesis_text(
        &self,
        parsed_last: Option<&str>,
        submitted_last: Option<&str>,
    ) -> Cow<'a, str> {
        if submitted_last == Some("ガ") && matches!(parsed_last, Some(last) if last != "ガ") {
            let mut text = String::with_capacity(self.stripped.len() + "ガ".len());
            text.push_str(self.stripped);
            text.push('ガ');
            Cow::Owned(text)
        } else {
            Cow::Borrowed(self.stripped)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_raw_bytes_and_internal_whitespace() {
        let raw = concat!(
            "\u{001c}\u{001d}\u{001e}\u{001f}\u{00a0}\t",
            "田 \u{001d}\n中",
            "\r\u{3000}\u{001f}\u{001e}\u{001d}\u{001c}",
        );
        let source = PreviewSource::new(raw);
        assert_eq!(source.raw().as_bytes(), raw.as_bytes());
        assert_eq!(source.stripped(), "田 \u{001d}\n中");
    }

    #[test]
    fn does_not_strip_feff() {
        let source = PreviewSource::new(" \u{feff}\t田中\n\u{feff}\u{3000}");
        assert_eq!(source.stripped(), "\u{feff}\t田中\n\u{feff}");
    }

    #[test]
    fn whitespace_only_source_strips_to_empty() {
        let source = PreviewSource::new("\u{001c}\t\u{3000}");
        assert_eq!(source.stripped(), "");
    }

    #[test]
    fn adds_one_ga_when_missing_from_parse() {
        let source = PreviewSource::new(" 田中 ");
        let text = source.synthesis_text(Some("カ"), Some("ガ"));
        assert!(matches!(text, Cow::Owned(ref text) if text == "田中ガ"));
    }

    #[test]
    fn uses_parse_instead_of_spelling_for_ga() {
        let source = PreviewSource::new(" 田中ガ ");
        let text = source.synthesis_text(Some("カ"), Some("ガ"));
        assert!(matches!(text, Cow::Owned(ref text) if text == "田中ガガ"));

        let source = PreviewSource::new(" 賀 ");
        let text = source.synthesis_text(Some("ガ"), Some("ガ"));
        assert!(matches!(text, Cow::Borrowed("賀")));
    }

    #[test]
    fn borrows_when_submission_does_not_end_in_ga() {
        let source = PreviewSource::new(" 田中 ");
        for submitted_last in [Some("カ"), None] {
            let text = source.synthesis_text(Some("カ"), submitted_last);
            assert!(matches!(text, Cow::Borrowed("田中")));
        }
    }

    #[test]
    fn borrows_when_parse_is_unavailable() {
        let source = PreviewSource::new(" 田中 ");
        let text = source.synthesis_text(None, Some("ガ"));
        assert!(matches!(text, Cow::Borrowed("田中")));
    }
}
