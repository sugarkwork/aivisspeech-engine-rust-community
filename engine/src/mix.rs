//! Conservative, in-memory interpolation of matching ONNX/AIVMX checkpoints.
//! Never combines waveform outputs or rewrites non-weight metadata.
use std::{collections::HashSet, ops::Range};

#[derive(Clone, Debug)]
struct Field {
    tag: u32,
    wire: u8,
    full: Range<usize>,
    body: Range<usize>,
}

fn varint(src: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut out = 0u64;
    for i in 0..10 {
        let b = *src.get(*pos).ok_or("truncated protobuf varint")?;
        *pos += 1;
        if i == 9 && b > 1 {
            return Err("protobuf varint overflow".into());
        }
        out |= u64::from(b & 0x7f) << (7 * i);
        if b < 128 {
            return Ok(out);
        }
    }
    Err("protobuf varint overflow".into())
}

fn fields(src: &[u8]) -> Result<Vec<Field>, String> {
    let mut p = 0;
    let mut out = Vec::new();
    while p < src.len() {
        let start = p;
        let key = varint(src, &mut p)?;
        if key >> 3 == 0 || key >> 3 > 0x1fff_ffff {
            return Err("invalid protobuf field number".into());
        }
        let wire = (key & 7) as u8;
        let body_start;
        match wire {
            0 => {
                body_start = p;
                varint(src, &mut p)?;
            }
            1 | 5 => {
                body_start = p;
                p = p.checked_add(if wire == 1 { 8 } else { 4 }).ok_or("protobuf length overflow")?;
            }
            2 => {
                let n = usize::try_from(varint(src, &mut p)?).map_err(|_| "protobuf length overflow")?;
                body_start = p;
                p = p.checked_add(n).ok_or("protobuf length overflow")?;
            }
            _ => return Err("unsupported protobuf wire type".into()),
        }
        if p > src.len() {
            return Err("truncated protobuf field".into());
        }
        out.push(Field { tag: (key >> 3) as u32, wire, full: start..p, body: body_start..p });
    }
    Ok(out)
}

fn only(fs: &[Field], tag: u32, wire: u8) -> Result<&Field, String> {
    let mut found = fs.iter().filter(|f| f.tag == tag);
    let item = found.next().ok_or_else(|| format!("required protobuf field {tag} missing"))?;
    if item.wire != wire || found.next().is_some() {
        return Err(format!("duplicate or invalid protobuf field {tag}"));
    }
    Ok(item)
}

fn compare_except(
    a: &[u8],
    b: &[u8],
    fa: &[Field],
    fb: &[Field],
    tag: u32,
    location: &str,
) -> Result<(), String> {
    if fa.len() != fb.len() || !fa.iter().zip(fb).all(|(x, y)| {
        x.tag == y.tag && x.wire == y.wire &&
            (x.tag == tag || a[x.full.clone()] == b[y.full.clone()])
    }) {
        return Err(format!("incompatible {location}: nonblendable fields differ"));
    }
    Ok(())
}

fn validate_inline_graph(graph: &[u8], fs: &[Field]) -> Result<(), String> {
    if fs.iter().any(|f| f.tag == 15) {
        return Err("sparse graph initializers are unsupported".into());
    }
    for node in fs.iter().filter(|f| f.tag == 1) {
        if node.wire != 2 { return Err("invalid ONNX node".into()); }
        let bytes = &graph[node.body.clone()];
        for attr in fields(bytes)?.into_iter().filter(|f| f.tag == 5) {
            if attr.wire != 2 { return Err("invalid ONNX node attribute".into()); }
            let payload = &bytes[attr.body];
            for f in fields(payload)? {
                match f.tag {
                    6 | 11 | 22 | 23 => return Err("nested graphs and sparse node tensors are unsupported".into()),
                    5 | 10 => {
                        if f.wire != 2 || fields(&payload[f.body])?.iter().any(|t| matches!(t.tag, 3 | 13 | 14)) {
                            return Err("only inline, unsegmented node tensors are supported".into());
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn count(tensor: &[u8], fs: &[Field]) -> Result<usize, String> {
    let mut n = 1usize; // an empty shape represents a scalar
    for f in fs.iter().filter(|f| f.tag == 1) {
        if !matches!(f.wire, 0 | 2) {
            return Err("invalid initializer dimensions".into());
        }
        let dims = &tensor[f.body.clone()];
        let mut p = 0;
        while p < dims.len() {
            let dim = varint(dims, &mut p)?;
            if dim > i64::MAX as u64 {
                return Err("negative initializer dimension".into());
            }
            let d = usize::try_from(dim).map_err(|_| "initializer dimension too large")?;
            n = n.checked_mul(d).ok_or("initializer size overflow")?;
        }
    }
    Ok(n)
}

pub(crate) fn half_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let m = f64::from(bits & 0x3ff);
    let e = i32::from((bits >> 10) & 31);
    sign * match e {
        0 => m * 2f64.powi(-24),
        31 => if m == 0.0 { f64::INFINITY } else { f64::NAN },
        _ => (1024.0 + m) * 2f64.powi(e - 25),
    }
}

fn half_from_f64(v: f64) -> u16 {
    let sign = if v.is_sign_negative() { 0x8000 } else { 0 };
    let mag = v.abs();
    // All callers produce a finite convex combination of two finite f16 values.
    if mag < 2f64.powi(-14) {
        return sign | (mag * 2f64.powi(24)).round_ties_even() as u16;
    }
    let e = (((mag.to_bits() >> 52) & 0x7ff) as i32) - 1023;
    let significand = (mag * 2f64.powi(10 - e)).round_ties_even() as u16;
    sign | (((e + 15) as u16) << 10) + (significand - 1024)
}

struct Interpolate {
    a: Range<usize>,
    b: Range<usize>,
    width: usize,
}

/// Weight of B is within [0,1], with A weighted by (1-B).
/// Only raw f32/f16 ONNX graph initializers are interpolated. Position, shape,
/// dtype, graph topology, and all other fields must be byte-compatible.
#[cfg(test)]
pub fn mix(a: &[u8], b: &[u8], weight_b: f32) -> Result<Vec<u8>, String> {
    mix_internal(a, b, weight_b, false)
}

/// For local, in-memory Rust endpoint use only: one JP-Extra speaker (0) and
/// a single neutral style (0). Licenses/permission must be checked by caller.
pub fn mix_neutral(a: &[u8], b: &[u8], weight_b: f32) -> Result<Vec<u8>, String> {
    mix_internal(a, b, weight_b, true)
}

fn mix_internal(a: &[u8], b: &[u8], weight_b: f32, neutral_only: bool) -> Result<Vec<u8>, String> {
    if !(0.0..=1.0).contains(&weight_b) {
        return Err("weight_b must be finite and in [0,1]".into());
    }
    let ma = fields(a)?;
    let mb = fields(b)?;
    let replacement = if neutral_only {
        Some(neutral::metadata(a, b, &ma, &mb, weight_b)?)
    } else {
        compare_except(a, b, &ma, &mb, 7, "model or AIVMX metadata")?;
        None
    };
    if ma.iter().any(|f| matches!(f.tag, 20 | 25)) {
        return Err("ONNX training graphs and local functions are unsupported".into());
    }
    let gra = only(&ma, 7, 2)?;
    let grb = only(&mb, 7, 2)?;
    let ga = &a[gra.body.clone()];
    let gb = &b[grb.body.clone()];
    let gfa = fields(ga)?;
    let gfb = fields(gb)?;
    compare_except(ga, gb, &gfa, &gfb, 5, "graph")?;
    validate_inline_graph(ga, &gfa)?;
    let mut plan = Vec::new();
    let mut names = HashSet::new();
    for (fa, fb) in gfa.iter().zip(&gfb).filter(|(fa, _)| fa.tag == 5) {
        if fa.wire != 2 {
            return Err("invalid graph initializer wire type".into());
        }
        let ta = &ga[fa.body.clone()];
        let tb = &gb[fb.body.clone()];
        let tfa = fields(ta)?;
        let tfb = fields(tb)?;
        compare_except(ta, tb, &tfa, &tfb, 9, "initializer (name, order, shape, dtype or auxiliary data)")?;
        let name = &ta[only(&tfa, 8, 2)?.body.clone()];
        if name.is_empty() || !names.insert(name) {
            return Err("missing or duplicate initializer name".into());
        }
        if tfa.iter().any(|f| matches!(f.tag, 3 | 13 | 14)) {
            return Err("segmented initializers and explicit/external data locations are unsupported".into());
        }
        let dtype = only(&tfa, 2, 0)?;
        let kind = varint(&ta[dtype.body.clone()], &mut 0)?;
        let width = match kind { 1 => 4, 10 => 2, _ => 0 };
        if width == 0 {
            if ta != tb { return Err("unsupported initializer dtype differs".into()); }
            continue;
        }
        // An identical typed floating tensor can be preserved, but not mixed.
        let has_typed = tfa.iter().any(|f| matches!(f.tag, 4 | 5 | 6 | 7 | 10 | 11));
        let has_raw = tfa.iter().any(|f| f.tag == 9);
        if has_raw && has_typed { return Err("conflicting initializer data encodings".into()); }
        if !has_raw && has_typed { continue; }
        let ra = &only(&tfa, 9, 2)?.body;
        let rb = &only(&tfb, 9, 2)?.body;
        let expected = count(ta, &tfa)?.checked_mul(width).ok_or("initializer byte length overflow")?;
        if ra.len() != expected || rb.len() != expected {
            return Err("initializer raw data does not match its dtype and shape".into());
        }
        let start_a = gra.body.start + fa.body.start;
        let start_b = grb.body.start + fb.body.start;
        plan.push(Interpolate { a: start_a + ra.start..start_a + ra.end, b: start_b + rb.start..start_b + rb.end, width });
    }
    if plan.is_empty() {
        return Err("no raw FP32/FP16 initializers available to mix".into());
    }
    let mut out = a.to_vec();
    let w = f64::from(weight_b);
    for entry in plan {
        let wsize = entry.width;
        for ((dst, x), y) in out[entry.a.clone()].chunks_exact_mut(wsize)
            .zip(a[entry.a].chunks_exact(wsize)).zip(b[entry.b].chunks_exact(wsize))
        {
            let (x_num, y_num) = if wsize == 4 {
                (f64::from(f32::from_le_bytes(x.try_into().unwrap())), f64::from(f32::from_le_bytes(y.try_into().unwrap())))
            } else {
                (half_to_f64(u16::from_le_bytes(x.try_into().unwrap())), half_to_f64(u16::from_le_bytes(y.try_into().unwrap())))
            };
            if !x_num.is_finite() || !y_num.is_finite() { return Err("nonfinite floating initializer".into()); }
            if w == 0.0 || x == y { continue; }
            if w == 1.0 { dst.copy_from_slice(y); continue; }
            let val = x_num * (1.0 - w) + y_num * w;
            if wsize == 4 {
                dst.copy_from_slice(&(val as f32).to_le_bytes());
            } else {
                dst.copy_from_slice(&half_from_f64(val).to_le_bytes());
            }
        }
    }
    if let Some(fields) = replacement {
        // Work backwards: replacing lengths must not shift earlier offsets.
        for (position, value) in fields.into_iter().rev() {
            out.splice(position, value);
        }
    }
    Ok(out)
}

mod neutral;
mod speaker_catalog;
pub(crate) use speaker_catalog::manifest_bytes as read_aivmx_manifest;
pub(crate) use speaker_catalog::{SpeakerCatalogue, StyleSlot, catalog_from_manifest, read_speaker_catalog};

#[cfg(test)]
mod tests {
    use super::*;

    fn vint(mut x: u64) -> Vec<u8> {
        let mut v = vec![];
        while x >= 128 { v.push((x as u8 & 0x7f) | 0x80); x >>= 7; }
        v.push(x as u8);
        v
    }

    fn uint(tag: u64, x: u64) -> Vec<u8> {
        [vint(tag << 3), vint(x)].concat()
    }

    fn bytes(tag: u64, x: &[u8]) -> Vec<u8> {
        [vint((tag << 3) | 2), vint(x.len() as u64), x.to_vec()].concat()
    }

    fn tensor(name: &[u8], kind: u64, n: u64, data: &[u8]) -> Vec<u8> {
        [uint(1, n), uint(2, kind), bytes(8, name), bytes(9, data)].concat()
    }

    fn model(inits: &[Vec<u8>], topology: &[u8], meta: &[u8]) -> Vec<u8> {
        let mut graph = bytes(2, topology);
        for init in inits { graph.extend(bytes(5, init)); }
        [uint(1, 8), bytes(7, &graph), bytes(14, &[
            bytes(1, b"aivm_style_vectors"), bytes(2, meta)
        ].concat())].concat()
    }

    fn fp32(x: f32) -> Vec<u8> { tensor(b"x", 1, 1, &x.to_le_bytes()) }
    fn fixture(x: f32) -> Vec<u8> { model(&[fp32(x)], b"fixed", b"style") }

    #[test]
    fn mixes_weights_and_preserves_metadata() {
        let mk = |x, y: u16| model(&[fp32(x), tensor(b"half", 10, 1, &y.to_le_bytes())], b"g", b"styles");
        let a = mk(2.0, 0x4000);   // 2.0
        let b = mk(10.0, 0x4900); // 10.0
        assert_eq!(mix(&a, &b, 0.25).unwrap(), mk(4.0, 0x4400));
        assert_eq!(mix(&a, &b, 0.0).unwrap(), a);
        assert_eq!(mix(&a, &b, 1.0).unwrap(), b);
    }

    #[test]
    fn rejects_graph_metadata_dtype_and_shape_changes() {
        let a = fixture(1.0);
        assert!(mix(&a, &model(&[fp32(1.0)], b"other", b"style"), 0.5).is_err());
        assert!(mix(&a, &model(&[fp32(1.0)], b"fixed", b"other"), 0.5).is_err());
        for t in [
            tensor(b"renamed", 1, 1, &[0; 4]),
            tensor(b"x", 10, 1, &[0; 2]),
            tensor(b"x", 1, 2, &[0; 8]),
            tensor(b"x", 1, 1, &[0; 1]),
        ] {
            assert!(mix(&a, &model(&[t], b"fixed", b"style"), 0.5).is_err());
        }
    }

    #[test]
    fn rejects_duplicate_external_and_malformed_inputs() {
        let a = fixture(1.0);
        let external_t = [fp32(1.0), bytes(13, b"outside"), uint(14, 1)].concat();
        let duplicate_raw = [fp32(1.0), bytes(9, &[0; 4])].concat();
        for tensors in [vec![external_t], vec![duplicate_raw], vec![fp32(1.0), fp32(1.0)], vec![]] {
            let m = model(&tensors, b"fixed", b"style");
            assert!(mix(&m, &m, 0.5).is_err());
        }
        assert!(mix(&a[..a.len()-1], &a, 0.5).is_err());
        let node_external = bytes(1, &bytes(5, &bytes(5, &bytes(13, b"outside"))));
        let external_constant = [uint(1, 8), bytes(7, &[node_external, bytes(5, &fp32(1.0))].concat())].concat();
        assert!(mix(&external_constant, &external_constant, 0.5).is_err());
        for w in [-0.1, 1.1, f32::NAN, f32::INFINITY] { assert!(mix(&a, &a, w).is_err()); }
        assert!(mix(&a, &fixture(f32::INFINITY), 0.5).is_err());
        assert_eq!(mix(&fixture(-f32::MAX), &fixture(f32::MAX), 0.5).unwrap(), fixture(0.0));
    }

    #[test]
    fn half_roundtrips_all_finite_values_and_rounds_ties_even() {
        for bits in 0..=u16::MAX {
            if bits & 0x7c00 != 0x7c00 { assert_eq!(half_from_f64(half_to_f64(bits)), bits); }
        }
        assert_eq!(half_from_f64(2f64.powi(-25)), 0);
        assert_eq!(half_from_f64(3.0 * 2f64.powi(-25)), 2);
        assert_eq!(half_from_f64(2.0 - 2f64.powi(-11)), 0x4000);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires two local AIVMX checkpoints and a disposable output directory"]
fn materialize_real_mix_for_tensor_verification() -> crate::Result<()> {
    use std::{env, fs::{self, File}, io::Write};

    let model_a = fs::read(env::var_os("AIVIS_REAL_MIX_A").ok_or("missing input A")?)?;
    let model_b = fs::read(env::var_os("AIVIS_REAL_MIX_B").ok_or("missing input B")?)?;
    let output = env::var_os("AIVIS_REAL_MIX_TEMP").ok_or("missing temporary output path")?;
    let mixed = mix_neutral(&model_a, &model_b, 0.25)?;
    File::create_new(output)?.write_all(&mixed)?;
    Ok(())
}
