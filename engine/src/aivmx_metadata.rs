//! AIVMX manifest and speaker/style metadata used by the HTTP API.
use std::ops::Range;

#[derive(Clone, Debug)]
struct Field {
    tag: u32,
    wire: u8,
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
        out.push(Field { tag: (key >> 3) as u32, wire, body: body_start..p });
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

mod speaker_catalog;

pub(crate) use speaker_catalog::manifest_bytes as read_aivmx_manifest;
pub(crate) use speaker_catalog::{SpeakerCatalogue, StyleSlot, catalog_from_manifest, read_speaker_catalog};
