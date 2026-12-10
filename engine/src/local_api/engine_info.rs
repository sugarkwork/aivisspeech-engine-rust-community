//! Staged engine metadata contract, not routed until verified.

use std::borrow::Cow;

use serde_json::{Value, json};

pub(crate) struct SupportedDevices {
    pub(crate) cpu: bool,
    pub(crate) cuda: bool,
    pub(crate) dml: bool,
}

/// Engine metadata and a live lookup: `None` means unknown, not uninitialized.
pub(crate) struct EngineInfo<F> {
    pub(crate) version: String,
    pub(crate) core_versions: Vec<String>,
    pub(crate) supported_devices: SupportedDevices,
    pub(crate) initialized: F,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Selection {
    /// 200 with this JSON body.
    Json(Value),
    /// 404. Keep the decimal text since an unknown integer need not fit in a style ID.
    UnknownSpeaker(String),
    /// 422. The winning parameter is absent or is not a decimal integer.
    MalformedSpeaker,
    NotHandled,
}

// Query fields use form encoding. Only names and the winning value need decoding.
fn form_value(raw: &str) -> Option<Cow<'_, str>> {
    if !raw.bytes().any(|b| matches!(b, b'%' | b'+')) {
        return Some(Cow::Borrowed(raw));
    }
    let mut bytes = raw.bytes();
    let mut out = Vec::with_capacity(raw.len());
    while let Some(b) = bytes.next() {
        out.push(match b {
            b'+' => b' ',
            b'%' => {
                let hi = char::from(bytes.next()?).to_digit(16)?;
                let lo = char::from(bytes.next()?).to_digit(16)?;
                ((hi << 4) | lo) as u8
            }
            _ => b,
        });
    }
    String::from_utf8(out).ok().map(Cow::Owned)
}

impl<F: Fn(u32) -> Option<bool>> EngineInfo<F> {
    /// Select using the raw origin-form request target.
    pub(crate) fn select(&self, method: &str, target: &str) -> Selection {
        let (path, query) = target
            .split_once('?')
            .map_or((target, None), |(p, q)| (p, Some(q)));
        self.select_parts(method, path, query)
    }

    /// `path` is exact; `query`, if present, is the raw text after `?`.
    pub(crate) fn select_parts(&self, method: &str, path: &str, query: Option<&str>) -> Selection {
        if method != "GET" {
            return Selection::NotHandled;
        }
        match path {
            "/version" => Selection::Json(json!(self.version)),
            "/core_versions" => Selection::Json(json!(self.core_versions)),
            "/supported_devices" => Selection::Json(json!({
                "cpu": self.supported_devices.cpu,
                "cuda": self.supported_devices.cuda,
                "dml": self.supported_devices.dml,
            })),
            "/is_initialized_speaker" => self.speaker(query.unwrap_or("")),
            _ => Selection::NotHandled,
        }
    }

    fn speaker(&self, query: &str) -> Selection {
        let raw = query.rsplit('&').find_map(|field| {
            let (key, value) = field.split_once('=').unwrap_or((field, ""));
            (form_value(key).as_deref() == Some("speaker")).then_some(value)
        });
        let Some(value) = raw.and_then(form_value) else {
            return Selection::MalformedSpeaker;
        };
        let text = value.as_ref();
        let digits = text
            .strip_prefix('-')
            .or_else(|| text.strip_prefix('+'))
            .unwrap_or(text);
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Selection::MalformedSpeaker;
        }

        // Check syntax before narrowing: an out-of-range integer is unknown, not malformed.
        let state = digits
            .parse::<u32>()
            .ok()
            .filter(|&id| id == 0 || !text.starts_with('-'))
            .and_then(&self.initialized);
        match state {
            Some(initialized) => Selection::Json(Value::Bool(initialized)),
            None => Selection::UnknownSpeaker(value.into_owned()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn fixture<F: Fn(u32) -> Option<bool>>(initialized: F) -> EngineInfo<F> {
        EngineInfo {
            version: "fixture-dev".into(),
            core_versions: vec!["core-z".into(), "core-a".into()],
            supported_devices: SupportedDevices {
                cpu: false,
                cuda: true,
                dml: false,
            },
            initialized,
        }
    }

    #[test]
    fn metadata_uses_injected_values_with_or_without_query() {
        let info = fixture(|_| panic!("unexpected speaker lookup"));
        for (path, body) in [
            ("/version", json!("fixture-dev")),
            ("/core_versions", json!(["core-z", "core-a"])),
            (
                "/supported_devices",
                json!({"cpu": false, "cuda": true, "dml": false}),
            ),
        ] {
            for suffix in ["", "?", "?x=1"] {
                let target = format!("{path}{suffix}");
                assert_eq!(
                    info.select("GET", &target),
                    Selection::Json(body.clone()),
                    "{target}"
                );
            }
        }
    }

    #[test]
    fn last_speaker_selects_one_live_engine_lookup() {
        let calls = RefCell::new(Vec::new());
        let info = fixture(|id| {
            calls.borrow_mut().push(id);
            match id {
                391_794_336 => Some(true),
                7 => Some(false),
                _ => None,
            }
        });
        for (query, expected) in [
            ("speaker=391794336", Selection::Json(json!(true))),
            ("speaker=391794336&x=1", Selection::Json(json!(true))),
            ("speaker=-1&speaker=391794336", Selection::Json(json!(true))),
            ("speaker=unknown&speaker=007", Selection::Json(json!(false))),
            ("other=x&spe%61ker=%37", Selection::Json(json!(false))),
            ("speaker=4294967295", Selection::UnknownSpeaker("4294967295".into())),
        ] {
            let target = format!("/is_initialized_speaker?{query}");
            assert_eq!(info.select("GET", &target), expected, "{target}");
        }
        assert_eq!(
            calls.borrow().as_slice(),
            &[391_794_336, 391_794_336, 391_794_336, 7, 7, u32::MAX]
        );
    }

    #[test]
    fn missing_malformed_and_out_of_domain_are_distinct() {
        let info = fixture(|_| panic!("unexpected speaker lookup"));
        for suffix in [
            "",
            "?",
            "?x=1",
            "?speaker",
            "?speaker=",
            "?speaker=unknown",
            "?speaker=7&speaker",
            "?speaker=7&speaker=x",
            "?speaker=--1",
            "?speaker=2.5",
        ] {
            let target = format!("/is_initialized_speaker{suffix}");
            assert_eq!(
                info.select("GET", &target),
                Selection::MalformedSpeaker,
                "{target}"
            );
        }
        for integer in ["-1", "4294967296", "9999999999999999999999999999999999999999"] {
            let target = format!("/is_initialized_speaker?speaker={integer}");
            assert_eq!(
                info.select("GET", &target),
                Selection::UnknownSpeaker(integer.into())
            );
        }
    }

    #[test]
    fn exact_methods_and_paths_only() {
        let info = fixture(|_| panic!("unexpected speaker lookup"));
        for (method, target) in [
            ("POST", "/version"),
            ("HEAD", "/core_versions"),
            ("get", "/supported_devices"),
            ("POST", "/is_initialized_speaker?speaker=7"),
            ("GET", "/versioned?x=1"),
            ("GET", "/supported_devices/"),
            ("GET", "/is_initialized_speaker/?speaker=7"),
            ("GET", "/engine_manifest"),
            ("GET", "/speakers"),
        ] {
            assert_eq!(
                info.select(method, target),
                Selection::NotHandled,
                "{method} {target}"
            );
        }
    }
}
