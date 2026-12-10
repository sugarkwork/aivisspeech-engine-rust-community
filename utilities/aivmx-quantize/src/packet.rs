//! AIVMXPK v1 encoder for the reader in engine/src/aivmx_storage.rs.
use std::io::{self, Seek, SeekFrom, Write};

use crate::{GROUP_SIZE, MAGIC, Storage, onnx::{Span, floats}};

const VERSION: u32 = 1;

pub(crate) fn encode<F: Write + Seek>(model: &[u8], spans: &[Span<'_>], output: &mut F) -> io::Result<u64> {
    output.write_all(MAGIC)?;
    output.write_all(&VERSION.to_le_bytes())?;
    output.write_all(&(model.len() as u32).to_le_bytes())?;
    output.write_all(&[0; 4])?;
    let mut crc = crc32fast::Hasher::new();

    let mut record = |kind: Storage, count: usize, payload: &[u8]| -> io::Result<()> {
        let mut header = [kind as u8; 5];
        header[1..].copy_from_slice(&(count as u32).to_le_bytes());
        crc.update(&header);
        crc.update(payload);
        output.write_all(&header)?;
        output.write_all(payload)
    };
    let mut position = 0;
    let mut payload = Vec::new();
    for span in spans {
        if span.raw.start > position {
            let bytes = &model[position..span.raw.start];
            record(Storage::Raw, bytes.len(), bytes)?;
        }
        let weights = &model[span.raw.clone()];
        payload.clear();
        match span.storage {
            Storage::Fp16 => {
                payload.reserve(weights.len() / 2);
                for value in floats(weights) {
                    payload.extend(to_half(value).to_le_bytes());
                }
            }
            Storage::Int8 | Storage::Int4 => integer_weights(weights, span.storage, &mut payload),
            Storage::Raw => unreachable!("selection contains only converted spans"),
        }
        record(span.storage, weights.len(), &payload)?;
        position = span.raw.end;
    }
    if position < model.len() {
        record(Storage::Raw, model.len() - position, &model[position..])?;
    }
    let length = output.stream_position()?;
    output.seek(SeekFrom::Start(16))?;
    output.write_all(&crc.finalize().to_le_bytes())?;
    output.flush()?;
    Ok(length)
}

fn round_shift(input: u32, shift: u32) -> u32 {
    let whole = input >> shift;
    let half = 1 << (shift - 1);
    let fraction = input & ((1 << shift) - 1);
    whole + u32::from(fraction > half || (fraction == half && whole & 1 != 0))
}

// Callers have already checked finiteness and the representable FP16 range.
fn to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) as u16) & 0x8000;
    let exponent = ((bits >> 23) & 255) as i32 - 127;
    let fraction = bits & 0x7f_ffff;
    if exponent < -25 {
        return sign;
    }
    if exponent < -14 {
        let mantissa = fraction | (1 << 23);
        return sign | round_shift(mantissa, (-exponent - 1) as u32) as u16;
    }
    let exponent_bits = ((exponent + 15) as u16) << 10;
    sign | (exponent_bits + round_shift(fraction, 13) as u16)
}

fn integer_weights(weights: &[u8], storage: Storage, payload: &mut Vec<u8>) {
    let int4 = storage == Storage::Int4;
    let limit = if int4 { 7.0 } else { 127.0 };
    for block in weights.chunks(GROUP_SIZE * 4) {
        let largest = floats(block).map(f32::abs).fold(0.0, f32::max);
        let scale = (largest / limit).max(f32::MIN_POSITIVE);
        payload.extend(scale.to_le_bytes());
        let mut integers = floats(block)
            .map(|value| (value / scale).round_ties_even().clamp(-limit, limit) as i8);
        if int4 {
            while let Some(low) = integers.next() {
                let high = integers.next().unwrap_or(0);
                payload.push(((low + 8) as u8) | (((high + 8) as u8) << 4));
            }
        } else {
            payload.extend(integers.map(|value| value as u8));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary16_uses_ties_to_even_for_normal_and_subnormal_values() {
        assert_eq!(to_half(-0.0), 0x8000);
        assert_eq!(to_half(65504.0), 0x7bff);
        assert_eq!(to_half(f32::from_bits(0x3f80_1000)), 0x3c00);
        assert_eq!(to_half(f32::from_bits(0x3f80_3000)), 0x3c02);
        assert_eq!(to_half(2f32.powi(-25)), 0);
        assert_eq!(to_half(3.0 * 2f32.powi(-25)), 2);
        assert_eq!(to_half(2f32.powi(-14) - 2f32.powi(-25)), 0x0400);
    }

    #[test]
    fn integer_groups_use_fp32_scale_even_rounding_and_low_nibble_first() {
        let input: Vec<_> = [-7.0f32, 7.0, 2.5].into_iter().flat_map(f32::to_le_bytes).collect();
        let mut bytes = Vec::new();
        integer_weights(&input, Storage::Int4, &mut bytes);
        assert_eq!(bytes, [0, 0, 128, 63, 0xf1, 0x8a]);
        bytes.clear();
        let input: Vec<_> = [-127.0f32, 127.0, 2.5, 3.5].into_iter().flat_map(f32::to_le_bytes).collect();
        integer_weights(&input, Storage::Int8, &mut bytes);
        assert_eq!(bytes, [0, 0, 128, 63, 129, 127, 2, 4]);
    }
}

