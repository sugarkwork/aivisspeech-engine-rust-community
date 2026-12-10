// src/native_acoustic/compat_wav.rs
use crate::{le16, le32, Result};

#[cfg(test)]
const RATE: u32 = 44_100;
#[cfg(test)]
const PAD: usize = 4_410;
pub(super) const MAX_BYTES: usize = 64 * 1024 * 1024;
const MAX_CHUNKS: usize = 1_024;
const FLOAT_GUID: [u8; 16] = [
    3, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
];

fn is_float_format(f: &[u8]) -> bool {
    if f.len() < 16
        || le16(&f[2..]) != 1
        || !(1..=384_000).contains(&le32(&f[4..]))
        || le32(&f[8..]) != le32(&f[4..]) * 4
        || le16(&f[12..]) != 4
        || le16(&f[14..]) != 32
    {
        return false;
    }
    match (le16(f), f.len()) {
        (3, 16) => true,
        (3, 18) => le16(&f[16..]) == 0,
        (0xfffe, 40) => {
            le16(&f[16..]) == 22
                && le16(&f[18..]) == 32
                && matches!(le32(&f[20..]), 0 | 1 | 4) // hound chooses front-left for its mono WAV
                && f[24..] == FLOAT_GUID
        }
        _ => false,
    }
}

fn float_data(wav: &[u8]) -> Result<(&[u8], u32)> {
    if !(12..=MAX_BYTES).contains(&wav.len())
        || &wav[..4] != b"RIFF"
        || &wav[8..12] != b"WAVE"
        || le32(&wav[4..]) as usize != wav.len() - 8
    {
        return Err("invalid RIFF/WAVE header or size".into());
    }

    let mut rest = &wav[12..];
    let (mut rate, mut data) = (None, None);
    for _ in 0..MAX_CHUNKS {
        if rest.is_empty() {
            break;
        }
        let head = rest.get(..8).ok_or("truncated WAV chunk header")?;
        let n = le32(&head[4..]) as usize;
        let body = &rest[8..];
        let padded = n.checked_add(n & 1).ok_or("WAV chunk size overflow")?;
        rest = body.get(padded..).ok_or("truncated WAV chunk or padding")?;

        match &head[..4] {
            b"fmt " if rate.is_none() && is_float_format(&body[..n]) => rate = Some(le32(&body[4..])),
            b"data" if rate.is_some() && data.is_none() && n % 4 == 0 => data = Some(&body[..n]),
            b"fmt " => return Err("invalid or duplicate WAV format".into()),
            b"data" => return Err("misordered, duplicate, or partial WAV data".into()),
            _ => {}
        }
    }
    if !rest.is_empty() {
        return Err("too many WAV chunks".into());
    }
    data.zip(rate).ok_or_else(|| "missing WAV data chunk".into())
}

#[cfg(test)]
fn convert(wav: &[u8]) -> Result<Vec<u8>> {
    Ok(convert_mono_padded(wav, PAD, PAD, 1.0)?.0)
}

fn convert_mono_padded(
    wav: &[u8],
    leading_frames: usize,
    trailing_frames: usize,
    pitch: f64,
) -> Result<(Vec<u8>, u32)> {
    let (data, rate) = float_data(wav)?;
    let mut source: Vec<f32> = data.chunks_exact(4).map(|frame| f32::from_bits(le32(frame))).collect();
    if source.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite WAV sample".into());
    }
    if pitch != 1.0 {
        source = super::dsp::pitch(&source, pitch, rate)?;
    }
    if source.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite WAV sample after pitch adjustment".into());
    }
    let peak = source.iter().fold(0.0_f32, |peak, x| peak.max(x.abs()));
    let quantize = |x: f32| (x / peak * 32_767.0_f32) as i16;
    let audible = |x: &f32| quantize(*x).unsigned_abs() >= 14;
    let kept = if peak == 0.0 { &source[..0] } else {
        let start = source.iter().position(audible).unwrap_or(source.len());
        let end = source.iter().rposition(audible).map_or(start, |index| index + 1);
        &source[start..end]
    };

    let pcm_bytes = kept.len()
        .checked_add(leading_frames)
        .and_then(|n| n.checked_add(trailing_frames))
        .and_then(|n| n.checked_mul(2))
        .ok_or("PCM size overflow")?;
    let len = pcm_bytes
        .checked_add(44)
        .filter(|&n| n <= MAX_BYTES)
        .ok_or("PCM WAV too large")?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)?;

    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((len - 8) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block alignment
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm_bytes as u32).to_le_bytes());
    out.resize(44 + leading_frames * 2, 0);
    for &frame in kept {
        out.extend_from_slice(&quantize(frame).to_le_bytes());
    }
    out.resize(out.len() + trailing_frames * 2, 0);
    Ok((out, rate))
}

pub(super) fn convert_with_pitch(
    wav: &[u8],
    volume: f64,
    stereo: bool,
    leading_frames: usize,
    trailing_frames: usize,
    pitch: f64,
    output_rate: u32,
) -> Result<Vec<u8>> {
    let (canonical, source_rate) = convert_mono_padded(wav, leading_frames, trailing_frames, pitch)?;
    if volume == 1.0 && !stereo && output_rate == source_rate {
        return Ok(canonical);
    }

    let pcm = canonical.get(44..).ok_or("missing canonical WAV header")?;
    if pcm.len() % 2 != 0 {
        return Err("expected complete PCM16 frames".into());
    }

    let channels = if stereo { 2 } else { 1 };
    let output_bytes = pcm
        .len()
        .checked_mul(channels)
        .and_then(|n| n.checked_add(44))
        .ok_or("WAV output size overflow")?;
    if output_bytes > MAX_BYTES {
        return Err("WAV output exceeds MAX_BYTES".into());
    }

    let mut samples = Vec::<f32>::new();
    samples
        .try_reserve_exact(pcm.len() / 2)
        .map_err(|_| "could not reserve PCM sample buffer")?;
    for frame in pcm.chunks_exact(2) {
        samples.push(f32::from(i16::from_le_bytes([frame[0], frame[1]])) / 32768.0);
    }

    if output_rate != source_rate {
        for sample in &mut samples {
            *sample *= volume as f32;
        }
        if let Some(resampled) = super::dsp::resample_f32(&samples, source_rate, output_rate)? {
            return Ok(super::wave_controls::encode_audio_at_rate(&resampled, 1.0, stereo, output_rate)?);
        }
        return Ok(super::wave_controls::encode_audio_at_rate(&samples, 1.0, stereo, source_rate)?);
    }
    super::wave_controls::encode_audio_at_rate(&samples, volume, stereo, source_rate).map_err(|err| err.to_owned().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_extent(wav: &mut [u8]) {
        let size = (wav.len() - 8) as u32;
        wav[4..8].copy_from_slice(&size.to_le_bytes());
    }

    fn input(samples: &[f32], ext: bool) -> Vec<u8> {
        let mut wav = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        let (size, tag) = if ext { (40u32, 0xfffeu16) } else { (16, 3) };
        wav.extend_from_slice(&size.to_le_bytes());
        wav.extend_from_slice(&tag.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&RATE.to_le_bytes());
        wav.extend_from_slice(&(RATE * 4).to_le_bytes());
        wav.extend_from_slice(&[4, 0, 32, 0]);
        if ext {
            wav.extend_from_slice(&[22, 0, 32, 0, 4, 0, 0, 0]);
            wav.extend_from_slice(&FLOAT_GUID);
        }
        wav.extend_from_slice(b"JUNK\x01\0\0\0X\0data");
        wav.extend_from_slice(&((samples.len() * 4) as u32).to_le_bytes());
        for x in samples {
            wav.extend_from_slice(&x.to_le_bytes());
        }
        set_extent(&mut wav);
        wav
    }

    fn check(wav: &[u8], expected: &[i16]) {
        let out = convert(wav).unwrap();
        let start = 44 + 2 * PAD;
        let end = start + 2 * expected.len();
        assert_eq!(out.len(), end + 2 * PAD);
        assert_eq!(le32(&out[4..]) as usize, out.len() - 8);
        assert_eq!(le32(&out[40..]) as usize, out.len() - 44);
        assert_eq!(le16(&out[20..]), 1);
        assert_eq!(le16(&out[22..]), 1);
        assert_eq!(le32(&out[24..]), RATE);
        assert_eq!(le32(&out[28..]), 88_200);
        assert_eq!(le16(&out[32..]), 2);
        assert_eq!(le16(&out[34..]), 16);
        assert!(out[44..start].iter().chain(&out[end..]).all(|&b| b == 0));
        assert!(out[start..end]
            .chunks_exact(2)
            .map(|b| le16(b) as i16)
            .eq(expected.iter().copied()));
    }

    #[test]
    fn trim_truncate_and_pad() {
        let q = |x: f32| x / 32_767.0;
        let raw = [q(13.75), q(-13.75), q(-14.75), 0.0, 1.0, q(14.75), q(-13.75), q(13.75)];
        for ext in [false, true] {
            check(&input(&raw, ext), &[-14, 0, 32_767, 14]);
            check(&input(&[0.0, -f32::MAX, 0.0], ext), &[-32_767]);
            check(&input(&[0.0, -0.0], ext), &[]);
            check(&input(&[], ext), &[]);
        }
    }

    #[test]
    fn rejects_bad_input() {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(convert(&input(&[1.0, x], false)).is_err());
        }

        let mut hound_mono = input(&[1.0], true);
        hound_mono[40..44].copy_from_slice(&1u32.to_le_bytes());
        check(&hound_mono, &[32_767]);

        let mut bad = input(&[1.0], true);
        bad[46] = 1; // high half of subtype Data1
        assert!(convert(&bad).is_err());

        let mut bad = input(&[1.0], false);
        bad.pop();
        assert!(convert(&bad).is_err()); // RIFF extent mismatch
        set_extent(&mut bad);
        assert!(convert(&bad).is_err()); // truncated data chunk

        let mut bad = input(&[], false);
        bad.extend_from_slice(b"JUNK\x01\0\0\0X");
        set_extent(&mut bad);
        assert!(convert(&bad).is_err()); // missing odd-chunk pad
    }

    #[test]
    #[ignore = "requires independently generated WAV fixtures"]
    fn matches_python_fixture() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let raw = std::fs::read(dir.join("wav_compat_float.wav")).unwrap();
        let expected = std::fs::read(dir.join("wav_compat_pcm16.wav")).unwrap();
        assert!(convert(&raw).unwrap() == expected, "fixture WAV bytes differ");
    }
}
// END WAV MODULE
