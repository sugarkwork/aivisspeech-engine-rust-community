use std::{fs::File, io::{self, Read}, path::Path};

pub(crate) const MAX_BYTES: u64 = 384 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"AIVMXPK\0";

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) fn load(path: &Path) -> io::Result<Vec<u8>> {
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
    check_format(&stored)?;
    Ok(stored)
}

/// The standard engine accepts ONNX-backed AIVMX. Detect the custom header at
/// all entry points, including model installs, before handing bytes to ONNX.
pub(crate) fn check_format(bytes: &[u8]) -> io::Result<()> {
    if bytes.starts_with(MAGIC) {
        return Err(invalid("AIVMXPK packed models require the game branch; use a regular AIVMX on main"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_packed_header_for_any_version() {
        for data in [MAGIC.as_slice(), b"AIVMXPK\0\x01\x00\x00\x00", b"AIVMXPK\0\xff"] {
            let error = check_format(data).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("game branch"));
        }
        check_format(b"\x08\x09\x12\x07example").unwrap();
    }
}
