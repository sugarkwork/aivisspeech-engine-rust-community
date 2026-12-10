use super::{Field, fields, only};
use serde_json::{Value, json};
use std::{collections::{BTreeMap, HashSet}, str};

// Real manifests embed sample audio and portrait data.
const MAX_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
const MANIFEST_KEY: &str = "aivm_manifest";
const MAX_LOCAL_STYLE_ID: u32 = (1 << 5) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StyleSlot {
    pub(crate) speaker_id: i64,
    pub(crate) style_id: i32,
}

#[derive(Debug)]
pub(crate) struct SpeakerCatalogue {
    pub(crate) speakers: Vec<Value>,
    pub(crate) styles: BTreeMap<i64, StyleSlot>,
}

/// Project public metadata and local synthesis IDs from the same AIVMX manifest.
pub(crate) fn read_speaker_catalog(model: &[u8]) -> Result<SpeakerCatalogue, String> {
    parse_manifest(manifest_bytes(model)?)
}

fn body<'a>(src: &'a [u8], field: &Field) -> Result<&'a [u8], String> {
    src.get(field.body.clone())
        .ok_or_else(|| "invalid ONNX field range".to_owned())
}

pub(crate) fn manifest_bytes(model: &[u8]) -> Result<&[u8], String> {
    let model_fields = fields(model)?;
    let mut keys = HashSet::new();
    let mut manifest = None;

    for entry in model_fields.iter().filter(|f| f.tag == 14) {
        if entry.wire != 2 {
            return Err("invalid ONNX metadata entry wire type".into());
        }

        let pair = body(model, entry)?;
        let pair_fields = fields(pair)?;
        // Count by tag as well as checking the wire type: a malformed
        // second copy must not be hidden by a tag-and-wire lookup.
        for tag in [1, 2] {
            let mut matching = pair_fields.iter().filter(|f| f.tag == tag);
            if matching.next().is_none_or(|f| f.wire != 2) || matching.next().is_some() {
                return Err("ONNX metadata entry must contain one string key and value".into());
            }
        }

        let key = str::from_utf8(body(pair, only(&pair_fields, 1, 2)?)?)
            .map_err(|_| "ONNX metadata key is not UTF-8".to_owned())?;
        let value = body(pair, only(&pair_fields, 2, 2)?)?;
        if !keys.insert(key) {
            return Err("duplicate ONNX metadata key".into());
        }

        if key == MANIFEST_KEY {
            manifest = Some(value);
        } else {
            str::from_utf8(value)
                .map_err(|_| "ONNX metadata value is not UTF-8".to_owned())?;
        }
    }

    manifest.ok_or_else(|| "missing aivm_manifest metadata".to_owned())
}

fn parse_manifest(src: &[u8]) -> Result<SpeakerCatalogue, String> {
    if src.len() > MAX_MANIFEST_BYTES {
        return Err("aivm_manifest exceeds the size limit".into());
    }
    let text = str::from_utf8(src).map_err(|_| "aivm_manifest is not UTF-8".to_owned())?;
    let manifest: Value =
        serde_json::from_str(text).map_err(|e| format!("invalid aivm_manifest JSON: {e}"))?;
    reject_duplicate_json_members(src)?;

    // This is the model's version string, not the server API version.
    catalog_from_manifest(&manifest)
}

pub(crate) fn catalog_from_manifest(manifest: &Value) -> Result<SpeakerCatalogue, String> {
    let version = string_field(manifest, "version")?;
    let mut speaker_ids = HashSet::new();
    let mut speaker_uuids = HashSet::new();
    let mut public_ids = HashSet::new();
    let mut catalogue = SpeakerCatalogue { speakers: Vec::new(), styles: BTreeMap::new() };

    for speaker in array_field(manifest, "speakers")? {
        let uuid_text = string_field(speaker, "uuid")?;
        let canonical_uuid = uuid_text.to_ascii_lowercase();
        let uuid = canonical_uuid.as_str();
        if !is_uuid(uuid) {
            return Err("invalid manifest speaker UUID".into());
        }
        // Python stringifies UUIDs to their canonical lowercase form before hashing.
        if !speaker_uuids.insert(canonical_uuid.clone()) {
            return Err("duplicate manifest speaker UUID".into());
        }

        let name = string_field(speaker, "name")?;
        let speaker_id = local_id(speaker)?;
        if !speaker_ids.insert(speaker_id) {
            return Err("duplicate manifest local speaker ID".into());
        }

        // Older pilot fixtures omit this optional projection metadata.
        let supports_japanese = speaker.get("supported_languages").map_or(Ok(true), |value| {
            let languages = value.as_array().ok_or("invalid manifest supported_languages")?;
            Ok::<bool, &str>(languages.iter().filter_map(Value::as_str)
                .any(|lang| lang.eq_ignore_ascii_case("ja") || lang.eq_ignore_ascii_case("ja-jp")))
        })?;
        let styles = array_field(speaker, "styles")?;
        if styles.is_empty() {
            return Err("manifest speaker has no styles".into());
        }
        let mut style_ids = HashSet::new();
        let mut public_styles = Vec::with_capacity(styles.len());

        for style in styles {
            let style_name = string_field(style, "name")?;
            let style_id = local_id(style)?;
            if style_id > MAX_LOCAL_STYLE_ID {
                return Err("manifest local style ID does not fit in five bits".into());
            }
            if !style_ids.insert(style_id) {
                return Err("duplicate manifest local style ID for speaker".into());
            }
            let id = global_style_id(uuid, style_id);
            if !public_ids.insert(id) {
                return Err("duplicate manifest public style ID".into());
            }

            if supports_japanese {
                catalogue.styles.insert(i64::from(id), StyleSlot {
                    speaker_id: i64::from(speaker_id), style_id: style_id as i32,
                });
                public_styles.push(json!({"name": style_name, "id": id, "type": "talk"}));
            }
        }
        if supports_japanese {
            catalogue.speakers.push(json!({
                "name": name, "speaker_uuid": uuid, "version": version, "styles": public_styles,
                "supported_features": {"permitted_synthesis_morphing": "NOTHING"}
            }));
        }
    }

    if catalogue.styles.is_empty() {
        return Err("manifest has no Japanese talk styles".into());
    }
    Ok(catalogue)
}

fn string_field<'a>(object: &'a Value, key: &str) -> Result<&'a str, String> {
    object
        .get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| format!("manifest {key} must be a non-blank string"))
}

fn array_field<'a>(object: &'a Value, key: &str) -> Result<&'a [Value], String> {
    object
        .get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .ok_or_else(|| format!("manifest {key} must be an array"))
}

fn local_id(object: &Value) -> Result<u32, String> {
    object
        .get("local_id")
        .and_then(Value::as_u64)
        .and_then(|id| u32::try_from(id).ok())
        .ok_or_else(|| "manifest local_id must be an unsigned 32-bit integer".to_owned())
}

fn is_uuid(uuid: &str) -> bool {
    uuid.len() == 36
        && uuid.bytes().enumerate().all(|(i, byte)| match i {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => byte.is_ascii_hexdigit(),
        })
}

fn global_style_id(uuid: &str, local_style: u32) -> u32 {
    debug_assert!(local_style <= MAX_LOCAL_STYLE_ID);
    let digest = md5::compute(uuid.as_bytes()).0;
    // The digest's hex integer has its least significant bytes at the end.
    let low = u32::from_be_bytes([digest[12], digest[13], digest[14], digest[15]]);
    let hash = low & ((1u32 << 27) - 1);
    ((hash << 5) | local_style) & 0x7fff_ffff
}

// serde_json::Value keeps the last value for a repeated member. After
// syntax validation, scan the original JSON to reject repeats, including
// keys that differ only in their JSON escaping.
fn reject_duplicate_json_members(src: &[u8]) -> Result<(), String> {
    let mut objects: Vec<HashSet<String>> = Vec::new();
    let mut i = 0;
    while let Some(&byte) = src.get(i) {
        match byte {
            b'{' => objects.push(HashSet::new()),
            b'}' => {
                let _ = objects.pop();
            }
            b'"' => {
                let start = i;
                i += 1;
                loop {
                    match src.get(i).copied() {
                        Some(b'\\') => i += 2,
                        Some(b'"') => break,
                        Some(_) => i += 1,
                        None => return Err("unterminated manifest JSON string".into()),
                    }
                }
                let end = i + 1;
                let next = src[end..].iter().copied().find(|b| !b.is_ascii_whitespace());
                if next == Some(b':') {
                    let key: String = serde_json::from_slice(&src[start..end])
                        .map_err(|_| "invalid manifest JSON member name".to_owned())?;
                    let members = objects
                        .last_mut()
                        .ok_or_else(|| "manifest JSON member outside an object".to_owned())?;
                    if !members.insert(key) {
                        return Err("duplicate manifest JSON member".into());
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const UUID: &str = "01234567-89ab-4def-8123-456789abcdef";

    fn fixture() -> Value {
        json!({
            "version": "2.4.0",
            "speakers": [
                {
                    "uuid": "01234567-89ab-4def-8123-456789abcdee",
                    "name": "Not served",
                    "local_id": 6,
                    "styles": [{ "name": "Normal", "local_id": 0 }]
                },
                {
                    "uuid": UUID,
                    "name": "Default speaker",
                    "local_id": 0,
                    "styles": [
                        { "name": "Not served", "local_id": 3 },
                        { "name": "Normal", "local_id": 0 }
                    ]
                }
            ]
        })
    }

    fn put_string_field(out: &mut Vec<u8>, tag: u8, bytes: &[u8]) {
        out.push((tag << 3) | 2);
        let mut len = bytes.len();
        while len >= 128 {
            out.push((len as u8 & 0x7f) | 0x80);
            len >>= 7;
        }
        out.push(len as u8);
        out.extend_from_slice(bytes);
    }

    fn metadata(key: &[u8], value: &[u8]) -> Vec<u8> {
        let mut entry = Vec::new();
        put_string_field(&mut entry, 1, key);
        put_string_field(&mut entry, 2, value);
        let mut model = Vec::new();
        put_string_field(&mut model, 14, &entry);
        model
    }

    #[test]
    fn style_id_uses_md5_low_bits_and_clears_sign_bit() {
        // Fixed MD5 vectors; the empty string sets the sign bit before clearing.
        assert_eq!(global_style_id("abc", 3), 0x1c2f_ee43);
        assert_eq!(global_style_id("", 31), 0x1f08_4fdf);
    }

    #[test]
    fn returns_all_supported_ids_in_manifest_order_with_local_slots() {
        let text = fixture().to_string();
        let model = metadata(MANIFEST_KEY.as_bytes(), text.as_bytes());
        let actual = read_speaker_catalog(&model).unwrap();
        let other = "01234567-89ab-4def-8123-456789abcdee";
        let other_id = global_style_id(other, 0);
        assert_eq!(actual.speakers.len(), 2);
        assert_eq!(actual.speakers[0]["styles"][0]["id"], other_id);
        assert_eq!(actual.styles[&i64::from(other_id)], StyleSlot { speaker_id: 6, style_id: 0 });
        let styled = global_style_id(UUID, 3);
        let normal = global_style_id(UUID, 0);
        assert_eq!(actual.speakers[1]["styles"], json!([
            { "name": "Not served", "id": styled, "type": "talk" },
            { "name": "Normal", "id": normal, "type": "talk" }
        ]));
        assert_eq!(actual.styles[&i64::from(styled)], StyleSlot { speaker_id: 0, style_id: 3 });
        assert_eq!(actual.styles[&i64::from(normal)], StyleSlot { speaker_id: 0, style_id: 0 });

        let mut filtered = fixture();
        filtered["speakers"][0]["supported_languages"] = json!(["en"]);
        filtered["speakers"][1]["supported_languages"] = json!(["JA-JP"]);
        let filtered = parse_manifest(filtered.to_string().as_bytes()).unwrap();
        assert_eq!(filtered.speakers.len(), 1);
        assert!(!filtered.styles.contains_key(&i64::from(other_id)));
    }

    #[test]
    fn rejects_invalid_manifest_even_in_unserved_rows() {
        let mut bad = fixture();
        bad["speakers"][0]["styles"][0]["local_id"] = json!(32);
        assert!(parse_manifest(bad.to_string().as_bytes()).is_err());

        let mut bad = fixture();
        bad["speakers"][0]["uuid"] = json!(UUID.to_ascii_uppercase());
        assert!(parse_manifest(bad.to_string().as_bytes()).is_err());

        let mut bad = fixture();
        bad["speakers"][0]["local_id"] = json!(0);
        assert!(parse_manifest(bad.to_string().as_bytes()).is_err());

        let mut bad = fixture();
        bad["speakers"][1]["styles"][0]["local_id"] = json!(0);
        assert!(parse_manifest(bad.to_string().as_bytes()).is_err());

        let mut bad = fixture();
        bad["version"] = json!(1);
        assert!(parse_manifest(bad.to_string().as_bytes()).is_err());

        assert_eq!(
            parse_manifest(br#"{"version":"1","versi\u006fn":"2"}"#).unwrap_err(),
            "duplicate manifest JSON member"
        );
        assert!(parse_manifest(&vec![b' '; MAX_MANIFEST_BYTES + 1]).is_err());
    }

    #[test]
    fn rejects_duplicate_and_malformed_metadata() {
        let text = fixture().to_string();
        let good = metadata(MANIFEST_KEY.as_bytes(), text.as_bytes());
        assert!(read_speaker_catalog(&good.repeat(2)).is_err());
        assert!(read_speaker_catalog(&[]).is_err());
        assert!(read_speaker_catalog(&metadata(MANIFEST_KEY.as_bytes(), &[0xff])).is_err());

        let mut model = good;
        let mut missing_value = Vec::new();
        put_string_field(&mut missing_value, 1, b"other");
        put_string_field(&mut model, 14, &missing_value);
        assert!(read_speaker_catalog(&model).is_err());
    }
}
