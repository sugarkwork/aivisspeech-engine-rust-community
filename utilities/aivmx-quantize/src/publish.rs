//! Publish each complete output beside its destination, without replacing a file.
use std::{
    fs::{self, File, OpenOptions},
    io,
    path::{Path, PathBuf},
};

pub(crate) struct Temporary(Option<PathBuf>);

impl Temporary {
    pub(crate) fn create(parent: &Path) -> io::Result<(Self, File)> {
        for attempt in 0..128 {
            let path = parent.join(format!(".aivmx-quantize-{}-{attempt}.tmp", std::process::id()));
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => return Ok((Self(Some(path)), file)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "could not allocate a temporary output file"))
    }

    pub(crate) fn publish(mut self, destination: &Path) -> io::Result<()> {
        let temporary = self.0.as_deref().unwrap();
        move_new(temporary, destination)?;
        self.0 = None;
        Ok(())
    }
}

impl Drop for Temporary {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

pub(crate) fn validate_destination(destination: &Path) -> io::Result<PathBuf> {
    let name = destination.file_name().ok_or_else(|| crate::invalid("missing output filename"))?;
    if name.to_string_lossy().contains(':') {
        return Err(crate::invalid("alternate data streams are not supported"));
    }
    let parent = destination.parent().filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new(".")).canonicalize()?;
    let path = parent.join(name);
    match fs::symlink_metadata(&path) {
        Ok(_) => Err(io::Error::new(io::ErrorKind::AlreadyExists, "output already exists")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(path),
        Err(error) => Err(error),
    }
}

#[cfg(windows)]
fn move_new(source: &Path, destination: &Path) -> io::Result<()> {
    use std::{ffi::OsStr, os::windows::ffi::OsStrExt};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }

    fn wide(value: &OsStr) -> io::Result<Vec<u16>> {
        let mut encoded: Vec<_> = value.encode_wide().collect();
        if encoded.contains(&0) {
            return Err(crate::invalid("invalid Windows path"));
        }
        encoded.push(0);
        Ok(encoded)
    }

    let source = wide(source.as_os_str())?;
    let destination = wide(destination.as_os_str())?;
    // Both strings are NUL-terminated and live throughout the call. Zero flags
    // prohibit replacement and cross-volume copying. The temporary is adjacent.
    if unsafe { MoveFileExW(source.as_ptr(), destination.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(windows))]
fn move_new(source: &Path, destination: &Path) -> io::Result<()> {
    fs::hard_link(source, destination)?;
    fs::remove_file(source)
}

