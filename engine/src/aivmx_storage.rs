use std::{borrow::Cow, fs::File, io::{self, Read}, path::Path};

pub(crate) const MAX_BYTES: u64 = 384 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"AIVMXPK\0";
const VERSION: u32 = 1;
const GROUP: usize = 128;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) fn read_stored(path: &Path) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_BYTES {
        return Err(invalid("AIVMX file is empty or above 384 MiB"));
    }
    let mut stored = Vec::new();
    stored.try_reserve_exact(metadata.len() as usize).map_err(io::Error::other)?;
    file.take(MAX_BYTES + 1).read_to_end(&mut stored)?;
    if stored.len() as u64 != metadata.len() {
        return Err(invalid("AIVMX file size changed during read"));
    }
    Ok(stored)
}

pub(crate) fn load(path: &Path) -> io::Result<Vec<u8>> {
    let stored = read_stored(path)?;
    match decode(&stored)? {
        Cow::Borrowed(_) => Ok(stored),
        Cow::Owned(restored) => Ok(restored),
    }
}

fn bytes<'a>(source: &mut &'a [u8], count: usize) -> io::Result<&'a [u8]> {
    let (head, tail) = source.split_at_checked(count).ok_or_else(|| invalid("truncated packed AIVMX"))?;
    *source = tail;
    Ok(head)
}

fn word(source: &mut &[u8]) -> io::Result<u32> {
    Ok(u32::from_le_bytes(bytes(source, 4)?.try_into().unwrap()))
}

pub(crate) fn decode(stored: &[u8]) -> io::Result<Cow<'_, [u8]>> {
    let Some(mut stream) = stored.strip_prefix(MAGIC) else {
        return Ok(Cow::Borrowed(stored));
    };
    if stored.len() as u64 > MAX_BYTES {
        return Err(invalid("packed AIVMX exceeds 384 MiB"));
    }
    if word(&mut stream)? != VERSION {
        return Err(invalid("unsupported packed AIVMX version"));
    }
    let length = word(&mut stream)? as usize;
    let checksum = word(&mut stream)?;
    if length == 0 || length as u64 > MAX_BYTES || length > stream.len().saturating_mul(8) {
        return Err(invalid("invalid packed AIVMX output size"));
    }
    if crc32fast::hash(stream) != checksum {
        return Err(invalid("packed AIVMX checksum mismatch"));
    }
    let mut output = Vec::new();
    output.try_reserve_exact(length).map_err(io::Error::other)?;
    for _ in 0..65_536 {
        if stream.is_empty() { break; }
        let tag = bytes(&mut stream, 1)?[0];
        let count = word(&mut stream)? as usize;
        if count == 0 || count > length - output.len() {
            return Err(invalid("packed AIVMX record exceeds output size"));
        }
        match tag {
            0 => output.extend_from_slice(bytes(&mut stream, count)?),
            1 if count % 4 == 0 => {
                for pair in bytes(&mut stream, count / 2)?.chunks_exact(2) {
                    let half = u16::from_le_bytes([pair[0], pair[1]]);
                    if half & 0x7c00 == 0x7c00 {
                        return Err(invalid("packed AIVMX stores a non-finite weight"));
                    }
                    output.extend_from_slice(&half_table()[half as usize]);
                }
            }
            2 | 3 if count % 4 == 0 => {
                restore_integer(&mut stream, &mut output, count / 4, tag == 3)?;
            }
            _ => return Err(invalid("unknown or misaligned packed AIVMX record")),
        }
    }
    if !stream.is_empty() {
        return Err(invalid("too many packed AIVMX records"));
    }
    if output.len() != length {
        return Err(invalid("packed AIVMX output size mismatch"));
    }
    Ok(Cow::Owned(output))
}

fn half_table() -> &'static [[u8; 4]] {
    static HALF: std::sync::OnceLock<Box<[[u8; 4]]>> = std::sync::OnceLock::new();
    HALF.get_or_init(|| (0..=u16::MAX)
        .map(|bits| (crate::mix::half_to_f64(bits) as f32).to_le_bytes()).collect())
}

fn restore_integer(stream: &mut &[u8], output: &mut Vec<u8>, mut count: usize, int4: bool) -> io::Result<()> {
    while count > 0 {
        let group = count.min(GROUP);
        let scale = f32::from_bits(word(stream)?);
        if !scale.is_finite() || scale.is_sign_negative() || scale > f32::MAX / 127.0 {
            return Err(invalid("invalid packed AIVMX scale"));
        }
        let values = bytes(stream, if int4 { group.div_ceil(2) } else { group })?;
        for index in 0..group {
            let signed = if int4 {
                let shift = (index % 2) * 4;
                (((values[index / 2] >> shift) & 15) as i8 - 8) as f32
            } else {
                values[index] as i8 as f32
            };
            if signed < (if int4 { -7.0 } else { -127.0 }) {
                return Err(invalid("invalid packed AIVMX integer weight"));
            }
            output.extend_from_slice(&(signed * scale).to_le_bytes());
        }
        count -= group;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(version: u32, count: u32, records: &[u8]) -> Vec<u8> {
        [MAGIC.as_slice(), &version.to_le_bytes(), &count.to_le_bytes(),
            &crc32fast::hash(records).to_le_bytes(), records].concat()
    }

    #[test]
    fn decodes_all_storage_modes_and_borrows_legacy() {
        assert!(matches!(decode(b"legacy").unwrap(), Cow::Borrowed(_)));
        let mut data = vec![0, 1, 0, 0, 0, 121, 1, 4, 0, 0, 0, 0x00, 0x3c];
        data.extend([2, 8, 0, 0, 0]);
        data.extend(0.25f32.to_le_bytes());
        data.extend([253, 2]);
        data.extend([3, 12, 0, 0, 0]);
        data.extend(0.5f32.to_le_bytes());
        data.extend([0xe1, 0x8b]);
        let mut expected = vec![121];
        for number in [1.0f32, -0.75, 0.5, -3.5, 3.0, 1.5] {
            expected.extend(number.to_le_bytes());
        }
        assert_eq!(decode(&packet(1, 25, &data)).unwrap(), expected);
    }

    #[test]
    fn rejects_bad_header_length_checksum_and_record() {
        let code = [0, 1, 0, 0, 0, 42];
        assert!(decode(&packet(2, 1, &code)).unwrap_err().to_string().contains("version"));
        assert!(decode(&packet(1, MAX_BYTES as u32 + 1, &code)).is_err());
        assert!(decode(&packet(1, 2, &code)).is_err());
        assert!(decode(&packet(1, 1, &[0, 2, 0, 0, 0, 42])).is_err());
        assert!(decode(&packet(1, 1, &[4, 1, 0, 0, 0, 42])).is_err());
        let mut damaged = packet(1, 1, &code);
        *damaged.last_mut().unwrap() ^= 1;
        assert!(decode(&damaged).unwrap_err().to_string().contains("checksum"));
        assert!(decode(&packet(1, 4, &[1, 4, 0, 0, 0, 0])).is_err());
    }
}

