use base64::{Engine, engine::general_purpose::STANDARD};
use std::io::Write;

const MAX_SAMPLES: usize = 16 * 1024 * 1024;
const BAD_WAV: &str = "wavファイルを読み込めませんでした";

struct Wave {
    rate: u32,
    channels: usize,
    samples: Vec<f64>,
}

fn read_wave(bytes: &[u8]) -> Result<Wave, &'static str> {
    fn parse(bytes: &[u8]) -> Option<Wave> {
        if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WAVE" {
            return None;
        }
        let u16_at = |b: &[u8], i| Some(u16::from_le_bytes(b.get(i..i + 2)?.try_into().ok()?));
        let u32_at = |b: &[u8], i| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?));
        let (mut format, mut data) = (None, None);
        let mut pos = 12usize;
        while pos + 8 <= bytes.len() {
            let size = u32_at(bytes, pos + 4)? as usize;
            let start = pos + 8;
            let end = start.checked_add(size)?;
            let chunk = bytes.get(start..end)?;
            match &bytes[pos..pos + 4] {
                b"fmt " => format = Some(chunk),
                b"data" => data = Some(chunk),
                _ => {}
            }
            pos = end.checked_add(size % 2)?;
        }
        let (format, data) = (format?, data?);
        let (mut codec, width) = (u16_at(format, 0)?, u16_at(format, 14)? as usize);
        if codec == 0xfffe {
            codec = u16_at(format, 24)?;
        }
        let channels = u16_at(format, 2)? as usize;
        let rate = u32_at(format, 4)?;
        let width_bytes = width / 8;
        if channels == 0 || rate == 0 || rate > 384_000 || width_bytes == 0
            || data.len() / width_bytes > MAX_SAMPLES
            || !data.len().is_multiple_of(width_bytes * channels)
        {
            return None;
        }
        // Reject channel counts through the same public error even when the input is short.
        if channels > 2 {
            return Some(Wave { rate, channels, samples: Vec::new() });
        }
        let samples = data.chunks_exact(width_bytes).map(|s| Some(match (codec, width) {
            (1, 8) => (f64::from(s[0]) - 128.0) / 128.0,
            (1, 16) => f64::from(i16::from_le_bytes(s.try_into().ok()?)) / 32768.0,
            (1, 24) => f64::from(i32::from_le_bytes([0, s[0], s[1], s[2]])) / 2147483648.0,
            (1, 32) => f64::from(i32::from_le_bytes(s.try_into().ok()?)) / 2147483648.0,
            (3, 32) => f64::from(f32::from_le_bytes(s.try_into().ok()?)),
            (3, 64) => f64::from_le_bytes(s.try_into().ok()?),
            _ => return None,
        })).collect::<Option<Vec<_>>>()?;
        Some(Wave { rate, channels, samples })
    }
    parse(bytes).ok_or(BAD_WAV)
}

pub(super) fn connect(waves: &[String]) -> Result<Vec<u8>, &'static str> {
    if waves.is_empty() {
        return Err("wavファイルが含まれていません");
    }
    let mut decoded = Vec::with_capacity(waves.len());
    for wave in waves {
        // standard_b64decode ignores ASCII characters outside the base64 alphabet.
        if !wave.is_ascii() {
            return Err("base64デコードに失敗しました");
        }
        let filtered: Vec<u8> = wave.bytes().filter(|b| b.is_ascii_alphanumeric() || b"+/=".contains(b)).collect();
        let bytes = STANDARD.decode(filtered).map_err(|_| "base64デコードに失敗しました")?;
        let wave = read_wave(&bytes)?;
        if wave.channels > 2 {
            return Err("1チャンネルまたは2チャンネル以外のwavファイルは非対応です");
        }
        decoded.push(wave);
    }
    let channels = decoded.iter().map(|wave| wave.channels).max().unwrap_or(1);
    let rate = decoded.iter().map(|wave| wave.rate).max().unwrap_or(44100);
    convert(decoded, rate, channels)
}

fn convert(decoded: Vec<Wave>, rate: u32, channels: usize) -> Result<Vec<u8>, &'static str> {
    let mut data = Vec::new();
    for mut wave in decoded {
        if wave.rate != rate {
            if let Some(samples) = crate::native_acoustic::dsp::resample(&wave.samples, wave.rate, rate, wave.channels)
                .map_err(|_| BAD_WAV)?
            {
                if samples.len() / wave.channels > (MAX_SAMPLES - data.len() / 2) / channels {
                    return Err(BAD_WAV);
                }
                wave.samples = samples;
                wave.rate = rate;
            }
        }
        let frames = wave.samples.len() / wave.channels;
        let resampled = (frames as u64 * u64::from(rate)).div_ceil(u64::from(wave.rate)) as usize;
        if resampled > (MAX_SAMPLES - data.len() / 2) / channels {
            return Err(BAD_WAV);
        }
        for i in 0..resampled {
            let x = i as f64 * f64::from(wave.rate) / f64::from(rate);
            let low = (x.floor() as usize).min(frames - 1);
            let frac = x.fract();
            for c in 0..channels {
                let index = c.min(wave.channels - 1);
                let a = wave.samples[low * wave.channels + index];
                let b = wave.samples.get((low + 1) * wave.channels + index).copied().unwrap_or(a);
                let sample = a + (b - a) * frac;
                data.extend_from_slice(&((sample * 32768.0).floor() as i16).to_le_bytes());
            }
        }
    }
    Ok(pcm16(rate, channels, data))
}

fn pcm16(rate: u32, channels: usize, mut data: Vec<u8>) -> Vec<u8> {
    let data_size = data.len() as u32;
    let align = (channels * 2) as u16;
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_size).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(channels as u16).to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
    out.extend_from_slice(&align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    out.append(&mut data);
    out
}

pub(crate) fn silence(rate: u32, stereo: bool, frames: usize) -> Vec<u8> {
    let channels = if stereo { 2 } else { 1 };
    pcm16(rate, channels, vec![0; frames * channels * 2])
}

pub(crate) fn resample_pcm(bytes: &[u8], rate: u32) -> Result<Vec<u8>, &'static str> {
    let wave = read_wave(bytes)?;
    if wave.rate == rate {
        return Ok(bytes.to_vec());
    }
    let channels = wave.channels;
    convert(vec![wave], rate, channels)
}

/// Stored ZIP entries, matching zipfile's default compression choice.
pub(super) fn zip(waves: &[Vec<u8>]) -> std::io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    let count = u16::try_from(waves.len()).map_err(std::io::Error::other)?;
    for (i, wave) in waves.iter().enumerate() {
        let offset = u32::try_from(out.len()).map_err(std::io::Error::other)?;
        let size = u32::try_from(wave.len()).map_err(std::io::Error::other)?;
        let name = format!("{:03}.wav", i + 1);
        let name_size = name.len() as u16;
        let crc = crc32fast::hash(wave);
        let mut header = Vec::with_capacity(26);
        header.write_all(&[20, 0, 0, 0, 0, 0, 0, 0, 33, 0])?; // Version, flags, stored, DOS date.
        header.write_all(&crc.to_le_bytes())?;
        header.write_all(&size.to_le_bytes())?;
        header.write_all(&size.to_le_bytes())?;
        header.write_all(&name_size.to_le_bytes())?;
        header.write_all(&0u16.to_le_bytes())?;

        out.write_all(&0x04034b50u32.to_le_bytes())?;
        out.write_all(&header)?;
        out.write_all(name.as_bytes())?;
        out.write_all(wave)?;

        central.write_all(&0x02014b50u32.to_le_bytes())?;
        central.write_all(&20u16.to_le_bytes())?;
        central.write_all(&header)?;
        central.write_all(&[0; 10])?; // File comment length, disk number, internal and external attributes.
        central.write_all(&offset.to_le_bytes())?;
        central.write_all(name.as_bytes())?;
    }
    let central_start = u32::try_from(out.len()).map_err(std::io::Error::other)?;
    let central_size = u32::try_from(central.len()).map_err(std::io::Error::other)?;
    out.append(&mut central);
    out.write_all(&0x06054b50u32.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;
    out.write_all(&count.to_le_bytes())?;
    out.write_all(&count.to_le_bytes())?;
    out.write_all(&central_size.to_le_bytes())?;
    out.write_all(&central_start.to_le_bytes())?;
    out.write_all(&0u16.to_le_bytes())?;
    Ok(out)
}
