use super::{compare_except, fields, only, Field};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::ops::Range;

const KEYS: [&str; 3] = ["aivm_manifest", "aivm_hyper_parameters", "aivm_style_vectors"];
const WIDTH: usize = 256;
type Replacements = Vec<(Range<usize>, Vec<u8>)>;

fn entries<'a>(src: &'a [u8], fs: &[Field]) -> Result<[&'a [u8]; 3], String> {
    let mut result = [None; 3];
    for f in fs.iter().filter(|f| f.tag == 14) {
        if f.wire != 2 { return Err("invalid ONNX metadata wire type".into()); }
        let item = &src[f.body.clone()];
        let kv = fields(item)?;
        let key = &item[only(&kv, 1, 2)?.body.clone()];
        let Some(pos) = KEYS.iter().position(|name| name.as_bytes() == key) else { continue };
        if kv.len() != 2 || result[pos].is_some() { return Err("invalid or duplicate AIVMX metadata".into()); }
        result[pos] = Some(&item[only(&kv, 2, 2)?.body.clone()]);
    }
    let [Some(m), Some(h), Some(s)] = result else { return Err("AIVMX metadata required".into()); };
    Ok([m, h, s])
}

fn unknown_meta<'a>(src: &'a [u8], fs: &[Field]) -> Result<Vec<&'a [u8]>, String> {
    let mut other = Vec::new();
    for f in fs.iter().filter(|f| f.tag == 14) {
        let item = &src[f.body.clone()];
        let kv = fields(item)?;
        let key = &item[only(&kv, 1, 2)?.body.clone()];
        if !KEYS.iter().any(|k| k.as_bytes() == key) { other.push(&src[f.full.clone()]); }
    }
    Ok(other)
}

fn parse(bytes: &[u8]) -> Result<Value, String> {
    serde_json::from_slice(bytes).map_err(|e| format!("invalid AIVMX JSON metadata: {e}"))
}

fn neutral(v: &Value) -> bool {
    v.as_object().is_some_and(|ids| ids.iter().any(|(name, id)| {
        matches!(name.as_str(), "ノーマル" | "Neutral") && id.as_u64() == Some(0)
    }))
}

fn hyperparameters(manifest: &[u8], hyper: &[u8]) -> Result<(Value, Value, usize), String> {
    let m = parse(manifest)?;
    if m["manifest_version"] != "1.0" || m["model_architecture"] != "Style-Bert-VITS2 (JP-Extra)" || m["model_format"] != "ONNX" {
        return Err("neutral mix requires ONNX Style-Bert-VITS2 JP-Extra manifest 1.0".into());
    }
    let speakers = m["speakers"].as_array().ok_or("invalid AIVMX speakers")?;
    if speakers.len() != 1 || speakers[0]["local_id"] != 0 ||
        speakers[0]["supported_languages"] != json!(["ja"]) ||
        !speakers[0]["styles"].as_array().is_some_and(|styles| styles.iter().any(|s|
            s["local_id"] == 0 && matches!(s["name"].as_str(), Some("ノーマル" | "Neutral"))))
    {
        return Err("neutral mix requires a single Japanese speaker and neutral style at local ID 0".into());
    }
    let mut h = parse(hyper)?;
    if !h["model"].is_object() || h["data"]["use_jp_extra"] != true || h["data"]["n_speakers"] != 1 ||
        h["data"]["sampling_rate"] != 44100 || !neutral(&h["data"]["style2id"])
    {
        return Err("incompatible AIVMX inference configuration".into());
    }
    let spk = h["data"]["spk2id"].as_object().ok_or("invalid AIVMX speaker map")?;
    if spk.len() != 1 || !spk.values().any(|id| id.as_u64() == Some(0)) {
        return Err("incompatible AIVMX speaker map".into());
    }
    let styles = h["data"]["num_styles"].as_u64().and_then(|x| usize::try_from(x).ok())
        .filter(|n| (1..=4096).contains(n)).ok_or("invalid AIVMX style count")?;
    // Source-only training paths and style/speaker labels do not alter inference
    // for the one permitted speaker and neutral style.
    let data = h["data"].as_object_mut().ok_or("invalid AIVMX data config")?;
    for key in ["training_files", "validation_files", "num_styles", "spk2id", "style2id"] {
        data.remove(key);
    }
    Ok((h["model"].clone(), h["data"].clone(), styles))
}

fn npy_row(encoded: &[u8], rows: usize) -> Result<Vec<f32>, String> {
    if encoded.len() > 6 * 1024 * 1024 { return Err("AIVMX style data exceeds limit".into()); }
    let bytes = STANDARD.decode(encoded).map_err(|_| "invalid AIVMX base64 style vectors")?;
    if bytes.get(..8) != Some(b"\x93NUMPY\x01\x00") { return Err("expected NumPy version 1 style matrix".into()); }
    let len = u16::from_le_bytes(bytes.get(8..10).ok_or("truncated NumPy style header")?.try_into().unwrap()) as usize;
    let header = std::str::from_utf8(bytes.get(10..10+len).ok_or("truncated NumPy style header")?).map_err(|_| "invalid NumPy style header")?;
    let canonical = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {WIDTH}), }}");
    if header.trim() != canonical { return Err("expected row-major little-endian f32 style data of declared shape".into()); }
    let raw = &bytes[10+len..];
    if raw.len() != rows * WIDTH * 4 { return Err("incorrect AIVMX style matrix length".into()); }
    let row: Vec<_> = raw[..WIDTH*4].chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
    if row.iter().any(|v| !v.is_finite()) { return Err("nonfinite neutral style vectors".into()); }
    Ok(row)
}

fn npy_pack(row: &[f32]) -> Vec<u8> {
    let header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': (1, {WIDTH}), }}");
    let pad = (64 - ((10 + header.len() + 1) % 64)) % 64;
    let len = (header.len() + pad + 1) as u16;
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend(len.to_le_bytes());
    out.extend(header.bytes());
    out.extend(std::iter::repeat_n(b' ', pad));
    out.push(b'\n');
    for x in row { out.extend(x.to_le_bytes()); }
    out
}

fn varint(out: &mut Vec<u8>, mut n: usize) {
    while n >= 128 { out.push(((n & 127) | 128) as u8); n >>= 7; }
    out.push(n as u8);
}

fn field(tag: usize, value: &[u8], out: &mut Vec<u8>) {
    varint(out, (tag << 3) | 2);
    varint(out, value.len());
    out.extend(value);
}

pub(super) fn metadata(
    a: &[u8], b: &[u8], ma: &[Field], mb: &[Field], weight_b: f32
) -> Result<Replacements, String> {
    let ua: Vec<_> = ma.iter().filter(|f| f.tag != 14).cloned().collect();
    let ub: Vec<_> = mb.iter().filter(|f| f.tag != 14).cloned().collect();
    compare_except(a, b, &ua, &ub, 7, "model header")?;
    let [am, ah, ast] = entries(a, ma)?;
    let [bm, bh, bst] = entries(b, mb)?;
    if unknown_meta(a, ma)? != unknown_meta(b, mb)? { return Err("incompatible non-AIVMX metadata".into()); }
    let (ap, ad, asz) = hyperparameters(am, ah)?;
    let (bp, bd, bsz) = hyperparameters(bm, bh)?;
    if ap != bp || ad != bd { return Err("incompatible model or data hyperparameters".into()); }
    let ar = npy_row(ast, asz)?;
    let br = npy_row(bst, bsz)?;
    let w = f64::from(weight_b);
    let style: Vec<_> = ar.iter().zip(&br).map(|(&x,&y)| {
        if w == 0.0 || x.to_bits() == y.to_bits() { x }
        else if w == 1.0 { y }
        else { (f64::from(x) * (1.0 - w) + f64::from(y) * w) as f32 }
    }).collect();
    let encoded = STANDARD.encode(npy_pack(&style));
    let mut item = Vec::new();
    field(1, KEYS[2].as_bytes(), &mut item);
    field(2, encoded.as_bytes(), &mut item);
    let mut only_runtime_data = Vec::new();
    field(14, &item, &mut only_runtime_data);
    let mut result = Vec::new();
    for f in ma.iter().filter(|f| f.tag == 14) {
        let item = &a[f.body.clone()];
        let kv = fields(item)?;
        let key = &item[only(&kv, 1, 2)?.body.clone()];
        if key == KEYS[2].as_bytes() { result.push((f.full.clone(), std::mem::take(&mut only_runtime_data))); }
        // Not a distributable model: do not pass off a synthetic voice as one
        // of the original speakers by retaining its source manifest.
        if KEYS[..2].iter().any(|k| k.as_bytes() == key) { result.push((f.full.clone(), Vec::new())); }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn normalizes_distinct_neutral_styles() {
        let m = |name: &str| json!({
            "name": name, "manifest_version": "1.0", "model_architecture": "Style-Bert-VITS2 (JP-Extra)", "model_format": "ONNX",
            "speakers": [{"name": name, "local_id": 0, "supported_languages": ["ja"], "styles": [{"name":"ノーマル","local_id":0}]}]
        }).to_string();
        let h = |name: &str| json!({"model_name": name, "model":{"hidden_channels":192}, "data":{
            "use_jp_extra":true,"n_speakers":1,"sampling_rate":44100,"num_styles":1,"style2id":{"ノーマル":0},"spk2id":{"x":0}
        }}).to_string();
        let mk = |name: &str, val: f32| {
            let mut graph = vec![];
            // scalar float initializer (dtype=1, no dims)
            let mut weights = vec![16, 1];
            field(8, b"x", &mut weights);
            field(9, &val.to_le_bytes(), &mut weights);
            field(5, &weights, &mut graph);
            let mut b = vec![8, 8];
            field(7, &graph, &mut b);
            for (k,v) in KEYS.iter().zip([m(name), h(name), STANDARD.encode(npy_pack(&[val; WIDTH]))]) {
                let mut item = vec![];
                field(1, k.as_bytes(), &mut item); field(2, v.as_bytes(), &mut item);
                field(14, &item, &mut b);
            }
            b
        };
        let a = mk("a", 4.0);
        let b = mk("b", 12.0);
        let mixed = super::super::mix_neutral(&a, &b, 0.25).unwrap();
        let top = fields(&mixed).unwrap();
        assert_eq!(top.iter().filter(|f| f.tag == 14).count(), 1);
        let graph = &mixed[only(&top, 7, 2).unwrap().body.clone()];
        let initializer = &graph[only(&fields(graph).unwrap(), 5, 2).unwrap().body.clone()];
        let data = &initializer[only(&fields(initializer).unwrap(), 9, 2).unwrap().body.clone()];
        assert_eq!(data, 6.0f32.to_le_bytes());
        let item = &mixed[only(&top, 14, 2).unwrap().body.clone()];
        let fs = fields(item).unwrap();
        assert_eq!(npy_row(&item[fs[1].body.clone()], 1).unwrap(), vec![6.0; WIDTH]);
    }
}
