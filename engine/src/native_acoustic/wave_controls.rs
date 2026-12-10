//! PCM16 encoding for the HTTP synthesis response.

#[cfg(test)]
fn encode_audio(samples: &[f32], volume: f64, stereo: bool) -> Result<Vec<u8>, &'static str> {
    if samples.is_empty() { return Err("empty input"); }
    encode_audio_at_rate(samples, volume, stereo, 44_100)
}

pub(super) fn encode_audio_at_rate(samples: &[f32], volume: f64, stereo: bool, rate: u32) -> Result<Vec<u8>, &'static str> {
    if !(0.0..=4.0).contains(&volume) {
        return Err("volume must be finite and in 0..=4");
    }

    let channels: u16 = if stereo { 2 } else { 1 };
    let align = channels * 2;
    let too_large = "output exceeds 64 MiB";
    let data_len = samples
        .len()
        .checked_mul(usize::from(align))
        .ok_or(too_large)?;
    let size = data_len
        .checked_add(44)
        .filter(|&n| n <= 64 * 1024 * 1024)
        .ok_or(too_large)?;

    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(size as u32 - 8).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
    out.extend_from_slice(&align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());

    let volume = volume as f32;
    for &sample in samples {
        if !sample.is_finite() {
            return Err("non-finite sample");
        }
        // The float-to-i16 cast saturates after flooring.
        let pcm = ((sample * volume * 32768.0).floor() as i16).to_le_bytes();
        out.extend_from_slice(&pcm);
        if stereo {
            out.extend_from_slice(&pcm);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::encode_audio;

    #[test]
    fn volume_floor_and_saturation() {
        let samples = [-1.0, -0.25 / 32768.0, 1.5 / 32768.0, 0.5, 1.0];
        for (volume, expected) in [
            (0.0, [0; 5]),
            (0.5, [-16384, -1, 0, 8192, 16384]),
            (1.0, [-32768, -1, 1, 16384, 32767]),
            (1.0 - f64::EPSILON, [-32768, -1, 1, 16384, 32767]),
            (2.0, [-32768, -1, 3, 32767, 32767]),
        ] {
            let wav = encode_audio(&samples, volume, false).unwrap();
            let pcm: Vec<_> = wav[44..]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]))
                .collect();
            assert_eq!(pcm, expected);
        }
    }

    #[test]
    fn mono_and_stereo_riff() {
        let samples = [0.5, -0.5];
        assert_eq!(
            encode_audio(&samples, 1.0, false).unwrap().as_slice(),
            b"RIFF\x28\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x44\xac\0\0\
              \x88\x58\x01\0\x02\0\x10\0data\x04\0\0\0\0\x40\0\xc0"
        );
        assert_eq!(
            encode_audio(&samples, 1.0, true).unwrap().as_slice(),
            b"RIFF\x2c\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0\x44\xac\0\0\
              \x10\xb1\x02\0\x04\0\x10\0data\x08\0\0\0\0\x40\0\x40\0\xc0\0\xc0"
        );
    }

    #[test]
    fn rejects_invalid_input() {
        assert!(encode_audio(&[], 1.0, false).is_err());
        for volume in [-0.1, 4.1, f64::NAN, f64::INFINITY] {
            assert!(encode_audio(&[0.0], volume, false).is_err());
        }
        for sample in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
            assert!(encode_audio(&[sample], 1.0, false).is_err());
        }
    }
}
