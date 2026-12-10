//! Validate an AIVMXPK v1 packet against the selected INT4 record layout.
//! The packed format carries no recipe label. Infer it from the ONNX tensor
//! ranges and storage types, and verify the supported payload encoding.
use std::{io, ops::Range};
use zeroize::Zeroizing;

use crate::{GROUP_SIZE, MAGIC, MAX_BYTES, MAX_RECORDS, Mode, Storage, invalid, onnx};

const VERSION: u32 = 1;

fn take<'a>(stream: &mut &'a [u8], len: usize) -> io::Result<&'a [u8]> {
    let (data, rest) = stream.split_at_checked(len).ok_or_else(|| invalid("truncated AIVMXPK record"))?;
    *stream = rest;
    Ok(data)
}

fn word(stream: &mut &[u8]) -> io::Result<u32> {
    Ok(u32::from_le_bytes(take(stream, 4)?.try_into().unwrap()))
}

fn validate_integer(stream: &mut &[u8], mut elements: usize, kind: Storage) -> io::Result<()> {
    while elements != 0 {
        let count = elements.min(GROUP_SIZE);
        let scale = f32::from_bits(word(stream)?);
        if !(f32::MIN_POSITIVE..=f32::MAX / 127.0).contains(&scale) {
            return Err(invalid("invalid AIVMXPK integer scale"));
        }
        if kind == Storage::Int4 {
            let data = take(stream, count.div_ceil(2))?;
            if data.iter().any(|byte| byte & 15 == 0 || byte >> 4 == 0)
                || (count % 2 != 0 && data.last().unwrap() >> 4 != 8)
            {
                return Err(invalid("invalid AIVMXPK INT4 weights"));
            }
        } else if take(stream, count)?.contains(&128) {
            return Err(invalid("invalid AIVMXPK INT8 weights"));
        }
        elements -= count;
    }
    Ok(())
}

pub fn validate_selected(packed: &[u8]) -> io::Result<()> {
    if packed.len() as u64 > MAX_BYTES {
        return Err(invalid("AIVMXPK exceeds 384 MiB"));
    }
    let mut stream = packed.strip_prefix(MAGIC).ok_or_else(|| invalid("expected AIVMXPK"))?;
    if word(&mut stream)? != VERSION {
        return Err(invalid("unsupported AIVMXPK version"));
    }
    let original_size = word(&mut stream)? as usize;
    let crc = word(&mut stream)?;
    if original_size == 0 || original_size as u64 > MAX_BYTES
        || original_size > stream.len().saturating_mul(8) || crc32fast::hash(stream) != crc
    {
        return Err(invalid("invalid AIVMXPK length or CRC"));
    }
    // The recipe needs ONNX wiring, metadata and tensor locations. Compressed
    // weights need only finite placeholders in those ranges, after payload validation.
    let mut structure = Zeroizing::new(Vec::new());
    structure.try_reserve_exact(original_size).map_err(io::Error::other)?;
    let mut actual = Vec::<(Range<usize>, Storage)>::new();
    let mut records = 0;
    while !stream.is_empty() {
        records += 1;
        if records > MAX_RECORDS {
            return Err(invalid("too many AIVMXPK records"));
        }
        let kind = take(&mut stream, 1)?[0];
        let len = word(&mut stream)? as usize;
        let start = structure.len();
        if len == 0 || len > original_size - start {
            return Err(invalid("AIVMXPK record exceeds model bounds"));
        }
        let kind = match kind {
            0 => {
                structure.extend_from_slice(take(&mut stream, len)?);
                continue;
            }
            1 if len % 4 == 0 => {
                if take(&mut stream, len / 2)?.chunks_exact(2)
                    .any(|half| half[1] & 0x7c == 0x7c)
                {
                    return Err(invalid("nonfinite AIVMXPK FP16 weights"));
                }
                Storage::Fp16
            }
            2 | 3 if len % 4 == 0 => {
                let kind = if kind == 2 { Storage::Int8 } else { Storage::Int4 };
                validate_integer(&mut stream, len / 4, kind)?;
                kind
            }
            _ => return Err(invalid("unknown or misaligned AIVMXPK record")),
        };
        structure.resize(start + len, 0);
        actual.push((start..start + len, kind));
    }
    if structure.len() != original_size {
        return Err(invalid("AIVMXPK model length mismatch"));
    }
    let selection = onnx::select(&structure, Mode::Int4Selected, true)?;
    if !selection.spans.iter().map(|span| (&span.raw, span.storage))
        .eq(actual.iter().map(|(range, kind)| (range, *kind)))
    {
        return Err(invalid("AIVMXPK tensor layout does not match the selected INT4 recipe"));
    }
    Ok(())
}
