use serde_json::{Value, json};
use std::{collections::HashMap, sync::LazyLock};

static MORAS: LazyLock<HashMap<&'static str, (&'static str, &'static str)>> = LazyLock::new(|| {
    include_str!("kana_moras.txt").lines().filter_map(|line| {
        if line.starts_with('#') {
            return None;
        }
        let (kana, phonemes) = line.split_once('\t')?;
        Some((kana, phonemes.split_once('\t')?))
    }).collect()
});

fn mora(text: &str, consonant: Option<&str>, vowel: &str) -> Value {
    json!({"text":text,"consonant":consonant,"consonant_length":consonant.map(|_| 0.0),
        "vowel":vowel,"vowel_length":0.0,"pitch":0.0})
}

fn error(name: &str, message: String, args: Value) -> Value {
    json!({"text":message, "error_name":name, "error_args":args})
}

fn at(name: &str, message: &str, part: &str) -> Value {
    error(name, format!("{message}{part}"), json!({"text":part}))
}

fn parse_phrase(mut part: &str, pause: bool, position: usize) -> Result<Value, Value> {
    if part.is_empty() {
        return Err(error("EMPTY_PHRASE", format!("{position}番目のアクセント句が空白です"),
            json!({"position":position.to_string()})));
    }
    let interrogative = part.ends_with('？');
    if interrogative {
        part = part.strip_suffix('？').unwrap_or(part);
    }
    if part.contains('？') {
        let marked = if interrogative { format!("{part}？") } else { part.to_owned() };
        return Err(at("INTERROGATION_MARK_NOT_AT_END", "アクセント句末以外に「？」は置けません: ", &marked));
    }
    let mut rest = part;
    let mut moras = Vec::new();
    let mut accent = None;
    let mut iterations = 0;
    while !rest.is_empty() {
        iterations += 1;
        if let Some(next) = rest.strip_prefix('\'') {
            if moras.is_empty() {
                return Err(at("ACCENT_TOP", "句頭にアクセントは置けません: ", part));
            }
            if accent.replace(moras.len()).is_some() {
                return Err(at("ACCENT_TWICE", "1つのアクセント句に二つ以上のアクセントは置けません: ", part));
            }
            rest = next;
            continue;
        }
        let (mut candidate, devoiced) = rest.strip_prefix('_').map_or((rest, false), |s| (s, true));
        let limit = candidate.char_indices().nth(3).map_or(candidate.len(), |(i, _)| i);
        candidate = &candidate[..limit];
        let matched = candidate.char_indices().map(|(i, c)| &candidate[..i + c.len_utf8()])
            .filter_map(|m| MORAS.get(m).map(|&(c, v)| (m, c, v)))
            .filter(|(_, _, v)| !devoiced || matches!(*v, "a" | "i" | "u" | "e" | "o")).last();
        let Some((text, c, v)) = matched else {
            let bad = rest.split('\'').next().unwrap_or(rest);
            return Err(at("UNKNOWN_TEXT", "判別できない読み仮名があります: ", bad));
        };
        let v = if devoiced { v.to_ascii_uppercase() } else { v.to_owned() };
        moras.push(mora(text, (!c.is_empty()).then_some(c), &v));
        rest = &rest[text.len() + usize::from(devoiced)..];
        if iterations > 300 {
            return Err(error("INFINITE_LOOP", "処理時に無限ループになってしまいました...バグ報告をお願いします。".into(), json!({})));
        }
    }
    let accent = accent.ok_or_else(|| at("ACCENT_NOTFOUND", "アクセントを指定していないアクセント句があります: ", part))?;
    Ok(json!({"moras":moras, "accent":accent, "is_interrogative":interrogative,
        "pause_mora":pause.then(|| mora("、", None, "pau"))}))
}

pub(super) fn parse(text: &str) -> Result<Vec<Value>, Value> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices().filter(|(_, c)| matches!(c, '/' | '、')) {
        out.push(parse_phrase(&text[start..i], c == '、', out.len() + 1)?);
        start = i + c.len_utf8();
    }
    out.push(parse_phrase(&text[start..], false, out.len() + 1)?);
    Ok(out)
}
