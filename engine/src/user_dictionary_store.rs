//! Isolated dictionary state and transactional persistence.
//!
//! Supply an absolute, existing app-private directory on a local filesystem with atomic rename.
//! The caller owns the store exclusively, keeps the path namespace stable (including during
//! callbacks), and serializes edits through `&mut self`. These checks are not locking or
//! protection against concurrent path substitution. Keys are never interpolated into paths.
//! The temp's data is flushed and synced before replacement. Windows requests write-through.
//! Replacement is the commit point; no parent-directory sync or power-loss guarantee is made.
//! An unremovable temp can remain after failure, but restart never reads it.

use super::user_dictionary::{decode_dictionary, import_dictionary, manager_csv, Dictionary, UserDictWord};
use serde::{de::{MapAccess, Visitor}, ser::SerializeMap, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

const MAX_JSON_BYTES: usize = 8 * 1024 * 1024;
const FILENAME: &str = "user_dictionary.json";
static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
pub enum Error<E> {
    Io(io::Error),
    Json(serde_json::Error),
    Schema(super::user_dictionary::Error),
    Prepare(E),
    Exists,
    Missing,
    InvalidUuid,
}
type Result<T, E> = std::result::Result<T, Error<E>>;
impl<E> From<io::Error> for Error<E> { fn from(e: io::Error) -> Self { Self::Io(e) } }
impl<E> From<serde_json::Error> for Error<E> { fn from(e: serde_json::Error) -> Self { Self::Json(e) } }
impl<E> From<super::user_dictionary::Error> for Error<E> { fn from(e: super::user_dictionary::Error) -> Self { Self::Schema(e) } }

pub enum Edit<'a> {
    Add { uuid: String, word: &'a Value },
    Update { uuid: &'a str, word: &'a Value },
    Delete { uuid: &'a str },
    Import { json: &'a [u8], overwrite: bool },
}
struct Snapshot<R> { entries: Dictionary, ready: R }
pub struct Store<R> { profile: PathBuf, active: Snapshot<R> }

fn prepare<R, E>(
    entries: Dictionary, build: impl FnOnce(&str) -> std::result::Result<R, E>,
) -> Result<Snapshot<R>, E> {
    let csv = manager_csv(entries.iter().map(|(_, word)| word))?;
    let ready = build(&csv).map_err(Error::Prepare)?;
    Ok(Snapshot { entries, ready })
}

impl<R> Store<R> {
    /// Rebuild solely from JSON. The native adapter must return an owned Ready without
    /// installing anything. For nonempty CSV, Ready owns the preflighted personal stage
    /// and lends its registration through `&self`. For empty CSV, Ready owns the
    /// default/shared registration with no personal `.dic`. Dropping Ready releases its stage.
    pub fn open<E>(
        profile: &Path, build: impl FnOnce(&str) -> std::result::Result<R, E>,
    ) -> Result<Self, E> {
        let profile = checked_profile(profile)?;
        check_ancestors(&profile)?;
        let mut bytes = Vec::new();
        if let Some(file) = open_seed(&profile.join(FILENAME))? {
            file.take((MAX_JSON_BYTES + 1) as u64).read_to_end(&mut bytes)?;
        }
        Ok(Self { profile, active: prepare(decode::<E>(&bytes)?, build)? })
    }
    pub fn entries(&self) -> &Dictionary { &self.active.entries }
    pub fn ready(&self) -> &R { &self.active.ready }

    /// Uses the same prepare-only adapter contract as `open`.
    pub fn edit<E>(
        &mut self, edit: Edit<'_>, build: impl FnOnce(&str) -> std::result::Result<R, E>,
    ) -> Result<(), E> {
        self.edit_with(edit, build, |file, entries| write_json(file, entries), replace)
    }

    fn edit_with<E>(
        &mut self,
        edit: Edit<'_>,
        build: impl FnOnce(&str) -> std::result::Result<R, E>,
        write: impl FnOnce(&mut File, &Dictionary) -> Result<(), E>,
        replace: impl FnOnce(&Path, &Path) -> io::Result<()>,
    ) -> Result<(), E> {
        let mut entries = self.active.entries.clone();
        match edit {
            Edit::Add { uuid, word } => {
                if !uuid_shape(&uuid) { return Err(Error::InvalidUuid); }
                if entries.iter().any(|(key, _)| key == &uuid) { return Err(Error::Exists); }
                entries.push((uuid, UserDictWord::from_compound(word)?));
            }
            Edit::Update { uuid, word } => {
                let slot = entries.iter_mut().find(|(key, _)| key.as_str() == uuid).ok_or(Error::Missing)?;
                slot.1 = UserDictWord::from_compound(word)?;
            }
            Edit::Delete { uuid } => {
                let slot = entries.iter().position(|(key, _)| key == uuid).ok_or(Error::Missing)?;
                entries.remove(slot);
            }
            Edit::Import { json, overwrite } => entries = import_dictionary(entries, decode_object::<E>(json)?, overwrite)?,
        };
        // Apply the schema's compound load semantics before preparing, just as on restart.
        let pairs = entries.into_iter().map(|(key, word)| {
            serde_json::to_value(word).map(|v| (key, v))
        }).collect::<std::result::Result<Vec<_>, _>>()?;
        let candidate = prepare(decode_dictionary(pairs)?, build)?;
        check_ancestors(&self.profile)?;
        let target = self.profile.join(FILENAME);
        drop(open_seed(&target)?);
        let (mut temp, mut file) = Temp::create(&self.profile)?;
        write(&mut file, &candidate.entries)?;
        if file.metadata()?.len() > MAX_JSON_BYTES as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "user dictionary is too large").into());
        }
        file.sync_all()?;
        drop(file);
        replace(&temp.path, &target)?;
        let old = std::mem::replace(&mut self.active, candidate);
        temp.committed = true;
        drop(old);
        Ok(())
    }
}

fn uuid_shape(s: &str) -> bool {
    let bytes = s.as_bytes();
    match bytes.len() {
        32 => bytes.iter().all(u8::is_ascii_hexdigit),
        36 => bytes.iter().enumerate().all(|(i, b)| {
            if matches!(i, 8 | 13 | 18 | 23) { *b == b'-' } else { b.is_ascii_hexdigit() }
        }),
        _ => false,
    }
}

struct Pairs(Vec<(String, Value)>);
fn decode<E>(bytes: &[u8]) -> Result<Dictionary, E> {
    if bytes.len() <= MAX_JSON_BYTES && bytes.iter().all(|&b| matches!(b,b' '|b'\n'|b'\r'|b'\t')) {
        return Ok(Vec::new());
    }
    decode_object(bytes)
}
fn decode_object<E>(bytes: &[u8]) -> Result<Dictionary, E> {
    if bytes.len() > MAX_JSON_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "user dictionary is too large").into());
    }
    let mut de = serde_json::Deserializer::from_slice(bytes);
    struct Ordered;
    impl<'de> Visitor<'de> for Ordered {
        type Value = Pairs;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a dictionary object")
        }
        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Pairs, A::Error> {
            let mut slots = HashMap::new();
            let mut pairs: Vec<(String, Value)> = Vec::new();
            while let Some((key, value)) = map.next_entry::<String, Value>()? {
                let slot = *slots.entry(key.clone()).or_insert(pairs.len());
                if slot == pairs.len() { pairs.push((key, value)); } else { pairs[slot].1 = value; }
            }
            Ok(Pairs(pairs))
        }
    }
    let Pairs(pairs) = de.deserialize_map(Ordered)?;
    de.end()?;
    Ok(decode_dictionary(pairs)?)
}

struct Compound<'a>(&'a Dictionary);
impl Serialize for Compound<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, word) in self.0 { map.serialize_entry(key, word)?; }
        map.end()
    }
}
fn write_json<E>(out: impl Write, entries: &Dictionary) -> Result<(), E> {
    let mut out = BufWriter::new(out);
    serde_json::to_writer(&mut out, &Compound(entries))?;
    out.flush()?;
    Ok(())
}

struct Temp { path: PathBuf, committed: bool }
impl Temp {
    fn create(profile: &Path) -> io::Result<(Self, File)> {
        for _ in 0..128 {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = profile.join(format!(".user_dictionary.{}.{id}.tmp", std::process::id()));
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            { use std::os::unix::fs::OpenOptionsExt; opts.mode(0o600); }
            match opts.open(&path) {
                Ok(file) => return Ok((Self { path, committed: false }, file)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "dictionary temp names exhausted"))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        if !self.committed { let _ = fs::remove_file(&self.path); }
    }
}

fn unsafe_path() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "unsafe dictionary profile or seed path")
}
#[cfg(unix)]
fn checked_profile(p: &Path) -> io::Result<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    if !p.is_absolute() || p.as_os_str().as_bytes().split(|&b| b == b'/')
        .any(|s| s == b"." || s == b".." || s.contains(&0)) {
        return Err(unsafe_path());
    }
    Ok(p.components().collect())
}
#[cfg(windows)]
fn checked_profile(p: &Path) -> io::Result<PathBuf> {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Component, Prefix};
    let mut parts = p.components();
    let Some(Component::Prefix(prefix)) = parts.next() else { return Err(unsafe_path()); };
    let (drive, verbatim) = match prefix.kind() {
        Prefix::Disk(drive) => (drive, false),
        Prefix::VerbatimDisk(drive) => (drive, true),
        _ => return Err(unsafe_path()),
    };
    if parts.next() != Some(Component::RootDir) { return Err(unsafe_path()); }
    let raw: Vec<_> = p.as_os_str().encode_wide().collect();
    if (verbatim && raw.contains(&47)) ||
        raw.split(|&x| x == 92 || x == 47).any(|s| s == [46] || s == [46, 46]) {
        return Err(unsafe_path());
    }
    let mut path = PathBuf::from(format!(r"\\?\{}:\", char::from(drive)));
    for part in parts {
        let Component::Normal(name) = part else { return Err(unsafe_path()); };
        let units: Vec<_> = name.encode_wide().collect();
        if units.last().is_some_and(|&c| c == 32 || c == 46)
            || units.iter().any(|&c| c < 32 || [34, 42, 58, 60, 62, 63, 124].contains(&c)) {
            return Err(unsafe_path());
        }
        path.push(name);
    }
    Ok(path)
}
fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 { return true; } // FILE_ATTRIBUTE_REPARSE_POINT
    }
    meta.file_type().is_symlink()
}
fn check_ancestors(profile: &Path) -> io::Result<()> {
    let paths: Vec<_> = profile.ancestors().filter(|p| p.has_root()).collect();
    for dir in paths.into_iter().rev() {
        let meta = fs::symlink_metadata(dir)?;
        if linked(&meta) || !meta.is_dir() { return Err(unsafe_path()); }
    }
    Ok(())
}
fn open_seed(path: &Path) -> io::Result<Option<File>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !meta.is_file() || linked(&meta) => return Err(unsafe_path()),
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    }
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || linked(&meta) || !single_link(&file, &meta)? {
        return Err(unsafe_path());
    }
    Ok(Some(file))
}
#[cfg(unix)]
fn single_link(_: &File, meta: &fs::Metadata) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    Ok(meta.nlink() == 1)
}
#[cfg(unix)]
fn replace(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::{ffi::c_void, mem::MaybeUninit, os::windows::{ffi::OsStrExt, io::AsRawHandle}};
    #[repr(C)]
    struct FileInfo {
        attributes: u32,
        times: [[u32; 2]; 3],
        volume: u32,
        size: [u32; 2],
        links: u32,
        index: [u32; 2],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileType(file: *mut c_void) -> u32;
        fn GetFileInformationByHandle(file: *mut c_void, info: *mut FileInfo) -> i32;
        fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32;
    }
    pub(super) fn single_link(file: &File, _: &fs::Metadata) -> io::Result<bool> {
        let handle = file.as_raw_handle();
        let mut info = MaybeUninit::<FileInfo>::uninit();
        // The handle stays live; FileInfo has the BY_HANDLE_FILE_INFORMATION layout.
        unsafe {
            if GetFileType(handle) != 1 { return Ok(false); } // FILE_TYPE_DISK
            if GetFileInformationByHandle(handle, info.as_mut_ptr()) == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(info.assume_init().links == 1)
        }
    }
    pub(super) fn replace(from: &Path, to: &Path) -> io::Result<()> {
        let wide = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<_>>();
        let (from, to) = (wide(from), wide(to));
        // MoveFileExW: MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH.
        // Both paths are siblings; do not allow a cross-volume copy or delete the target first.
        if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0x1 | 0x8) } == 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }
}
#[cfg(windows)]
use win::{replace, single_link};

// Checkpoint coverage: synthetic Ready and injected failures; real files, links, and
// create/replace/restart in a private Unicode profile. No native dictionary compiler here.
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::{cell::RefCell, rc::Rc};
    const A: &str = "00000000-0000-0000-0000-00000000000a";
    const B: &str = "00000000-0000-0000-0000-00000000000b";
    const C: &str = "00000000-0000-0000-0000-00000000000c";

    struct Profile(PathBuf);
    impl Profile {
        fn new() -> Self {
            #[cfg(windows)]
            let base = PathBuf::from(std::env::var_os("AIVIS_STORAGE_TEST_ROOT").unwrap_or_else(|| std::env::temp_dir().into_os_string()));
            #[cfg(unix)]
            let base = std::env::temp_dir();
            loop {
                let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
                let dir = base.join(format!("辞書-検証-{}-{id}", std::process::id()));
                let mut builder = fs::DirBuilder::new();
                #[cfg(unix)]
                { use std::os::unix::fs::DirBuilderExt; builder.mode(0o700); }
                match builder.create(&dir) {
                    Ok(()) => return Self(dir),
                    Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(e) => panic!("create private test profile: {e}"),
                }
            }
        }
        fn seed(&self) -> PathBuf { self.0.join(FILENAME) }
    }
    impl Drop for Profile { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

    fn word(surface: &str) -> Value {
        json!({
            "surface": surface, "priority": 10, "context_id": 1345,
            "part_of_speech": "名詞", "part_of_speech_detail_1": "一般",
            "part_of_speech_detail_2": "*", "part_of_speech_detail_3": "*",
            "inflectional_type": "*", "inflectional_form": "*",
            "stem": [surface], "yomi": ["ゴ"], "pronunciation": ["ゴ"],
            "accent_type": [1], "mora_count": [1], "accent_associative_rule": "*"
        })
    }
    fn text_ready(csv: &str) -> io::Result<String> { Ok(csv.to_owned()) }
    fn keys<R>(store: &Store<R>) -> Vec<&str> { store.entries().iter().map(|(k, _)| k.as_str()).collect() }

    #[test]
    fn ordered_duplicates_update_and_import() {
        let p = Profile::new();
        let text = format!(r#"{{"{B}":null,"{A}":{},"{B}":{}}}"#, word("甲"), word("乙"));
        fs::write(p.seed(), text).unwrap();
        let mut store = Store::open(&p.0, text_ready).unwrap();
        assert_eq!(keys(&store), [B, A]);
        assert_eq!(store.ready().lines().map(|row| row.split(',').next().unwrap()).collect::<Vec<_>>(), ["乙", "甲"]);
        let word_c = word("丙");
        store.edit(Edit::Update { uuid: B, word: &word_c }, text_ready).unwrap();
        assert_eq!(keys(&store), [B, A]);
        for overwrite in [false, true] {
            let p = Profile::new();
            fs::write(p.seed(), format!(r#"{{"{A}":{},"{B}":{}}}"#, word("甲"), word("乙"))).unwrap();
            let mut store = Store::open(&p.0, text_ready).unwrap();
            let data = format!(r#"{{"{C}":{},"{A}":{}}}"#, word("丙"), word("丁"));
            store.edit(Edit::Import { json: data.as_bytes(), overwrite }, text_ready).unwrap();
            assert_eq!(keys(&store), if overwrite { [A, B, C] } else { [C, A, B] });
            assert_eq!(store.entries().iter().find(|(k, _)| k == A).unwrap().1.surface, if overwrite { "丁" } else { "甲" });
        }
    }

    #[test]
    fn unicode_profile_real_create_replace_delete_and_restart() {
        let p = Profile::new();
        let mut store = Store::open(&p.0, text_ready).unwrap();
        assert!(store.ready().is_empty() && !p.seed().exists());
        store.edit(Edit::Add { uuid: A.into(), word: &word("甲") }, text_ready).unwrap();
        let first = fs::read(p.seed()).unwrap();
        let changed = word("乙");
        store.edit(Edit::Update { uuid: A, word: &changed }, text_ready).unwrap();
        let second = fs::read(p.seed()).unwrap();
        assert_ne!(first, second);
        assert_eq!(fs::read_dir(&p.0).unwrap().count(), 1);
        let csv = store.ready().clone();
        drop(store);
        let mut fresh = Store::open(&p.0, text_ready).unwrap();
        assert_eq!(fresh.ready(), &csv);
        fresh.edit(Edit::Delete { uuid: A }, text_ready).unwrap();
        assert!(fresh.ready().is_empty() && fresh.entries().is_empty());
        assert_eq!(fs::read(p.seed()).unwrap(), b"{}");
    }

    #[test]
    fn legacy_then_compound_restart() {
        let p = Profile::new();
        let mut legacy = word("語");
        for k in ["stem", "yomi", "pronunciation", "accent_type", "mora_count"] {
            legacy[k] = legacy[k][0].clone();
        }
        legacy["stem"] = json!("*"); legacy["priority"] = Value::Null; legacy["cost"] = json!(-4445);
        let text = format!(r#"{{"{B}":{legacy}}}"#);
        fs::write(p.seed(), &text).unwrap();
        let mut store = Store::open(&p.0, text_ready).unwrap();
        assert_eq!(fs::read(p.seed()).unwrap(), text.as_bytes());
        assert_eq!(store.entries()[0].1.stem, ["語"]);
        store.edit(Edit::Add { uuid: A.into(), word: &word("甲") }, text_ready).unwrap();
        let bytes = fs::read_to_string(p.seed()).unwrap();
        assert!(bytes.starts_with(&format!("{{\"{B}\":")) && bytes.contains(r#""accent_type":[1]"#));
        let expected = store.entries().clone();
        drop(store);
        let store = Store::open(&p.0, text_ready).unwrap();
        assert_eq!(store.entries(), &expected);
    }

    #[test]
    fn failed_restart_never_rewrites_or_prepares_invalid_seed() {
        let p = Profile::new();
        for text in ["[]", "{} {}", "{\"bad\":null}", "{\"bad\":"] {
            fs::write(p.seed(), text).unwrap();
            let result = Store::<String>::open(&p.0, |_| -> io::Result<String> { panic!("prepared invalid seed") });
            assert!(matches!(result, Err(Error::Json(_) | Error::Schema(_))));
            assert_eq!(fs::read(p.seed()).unwrap(), text.as_bytes());
        }
        let good = format!(r#"{{"{A}":{}}}"#, word("甲"));
        fs::write(p.seed(), &good).unwrap();
        assert!(matches!(
            Store::<String>::open(&p.0, |_| Err("compile")),
            Err(Error::Prepare("compile"))
        ));
        assert_eq!(fs::read(p.seed()).unwrap(), good.as_bytes());
        assert_eq!(fs::read_dir(&p.0).unwrap().count(), 1);
    }

    #[test]
    fn rejects_traversal_and_links() {
        let p = Profile::new();
        let inner = p.0.join("inner");
        fs::create_dir(&inner).unwrap();
        assert!(matches!(Store::open(&inner.join(".."), text_ready), Err(Error::Io(_))));
        let other = p.0.join("other");
        fs::write(&other, "{}").unwrap();
        fs::hard_link(&other, p.seed()).unwrap();
        assert!(matches!(Store::open(&p.0, text_ready), Err(Error::Io(_))));
        fs::remove_file(p.seed()).unwrap();
        #[cfg(unix)]
        use std::os::unix::fs::symlink as link_file;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_file as link_file;
        match link_file(&other, p.seed()) {
            Ok(()) => {}
            #[cfg(windows)]
            Err(e) if e.raw_os_error() == Some(1314) => return, // symlink privilege unavailable
            Err(e) => panic!("make seed symlink: {e}"),
        }
        assert!(matches!(Store::open(&p.0, text_ready), Err(Error::Io(_))));
        #[cfg(unix)]
        use std::os::unix::fs::symlink as link_dir;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_dir as link_dir;
        link_dir(&p.0, inner.join("alias")).unwrap();
        assert!(matches!(Store::open(&inner.join("alias").join("inner"), text_ready), Err(Error::Io(_))));
    }

    struct MockReady { id: u32, drops: Rc<RefCell<Vec<u32>>> }
    impl Drop for MockReady {
        fn drop(&mut self) { self.drops.borrow_mut().push(self.id); }
    }
    struct Short<'a> { file: &'a mut File, wrote: bool }
    impl Write for Short<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.wrote { return Err(fault_io()); }
            self.wrote = true;
            self.file.write(&bytes[..bytes.len().min(4)])
        }
        fn flush(&mut self) -> io::Result<()> { self.file.flush() }
    }

    #[test]
    fn precommit_failures_keep_bytes_and_identity_and_remove_candidate() {
        let p = Profile::new();
        let drops = Rc::new(RefCell::new(Vec::new()));
        let ready = |id| MockReady { id, drops: Rc::clone(&drops) };
        fs::write(p.seed(), b" \n{}\t").unwrap();
        let mut store = Store::open(&p.0, |_| Ok::<_, &'static str>(ready(0))).unwrap();
        let bytes = fs::read(p.seed()).unwrap();
        for fault in 0..4 {
            let change = Edit::Add { uuid: A.into(), word: &word("甲") };
            let result = store.edit_with(
                change,
                |_| { let r = ready(fault + 1); if fault == 0 { Err("prepare") } else { Ok(r) } },
                |file, words| match fault {
                    0 => panic!("write after prepare failed"),
                    1 => { file.write_all(b"{\"")?; Err(fault_io().into()) }
                    2 => write_json(Short { file, wrote: false }, words),
                    _ => write_json(file, words),
                },
                |_, _| { assert_eq!(fault, 3); Err(fault_io()) },
            );
            assert!(if fault == 0 { matches!(result, Err(Error::Prepare("prepare"))) } else { matches!(result, Err(Error::Io(_))) });
            assert_eq!(store.ready().id, 0);
            assert!(store.entries().is_empty());
            assert_eq!(*drops.borrow(), (1..=fault + 1).collect::<Vec<_>>());
            assert_eq!(fs::read(p.seed()).unwrap(), bytes);
            assert_eq!(fs::read_dir(&p.0).unwrap().count(), 1);
        }
        let invalid = Edit::Add { uuid: "../bad".into(), word: &word("甲") };
        assert!(matches!(store.edit(invalid, |_| -> io::Result<MockReady> { panic!("prepared invalid edit") }), Err(Error::InvalidUuid)));
    }
    #[test]
    fn rejects_blank_or_trailing_import_without_touching_snapshot() {
        let p=Profile::new();
        fs::write(p.seed(),"{}").unwrap();
        let mut store=Store::open(&p.0,text_ready).unwrap();
        let initial=store.ready().as_ptr();
        for body in [&b""[..],&b" \r\n "[..],&b"{} true"[..]] {
            let result=store.edit(Edit::Import { json:body,overwrite:true },|_| -> io::Result<String> {panic!("prepared invalid body")});
            assert!(matches!(result,Err(Error::Json(_))));
            assert_eq!(store.ready().as_ptr(),initial);
            assert_eq!(fs::read(p.seed()).unwrap(),b"{}");
            assert_eq!(fs::read_dir(&p.0).unwrap().count(),1);
        }
    }
    #[cfg(unix)]
    #[test]
    fn rejects_profile_link_with_trailing_slash() {
        let p=Profile::new();
        let target=p.0.join("target");
        fs::create_dir(&target).unwrap();
        let link=p.0.join("link");
        std::os::unix::fs::symlink(&target,&link).unwrap();
        let with_slash=PathBuf::from(format!("{}/",link.display()));
        for path in [link,with_slash] {
            assert!(matches!(Store::open(&path, |_| -> io::Result<String> {panic!("followed link")}),Err(Error::Io(_))));
        }
        assert_eq!(fs::read_dir(target).unwrap().count(),0);
    }
    fn fault_io() -> io::Error { io::Error::new(io::ErrorKind::Other, "injected failure") }
}

#[cfg(test)]
#[test]
fn pinned_python_storage_load_oracle() {
    let Some(path)=std::env::var_os("AIVIS_STORAGE_ORACLE") else {
        eprintln!("SKIP: AIVIS_STORAGE_ORACLE not set");
        return;
    };
    let fixtures:Vec<Value>=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(fixtures.len(),7);
    for case in fixtures {
        let name=case["case"].as_str().unwrap();
        let input=case["input"].as_str().map(str::as_bytes).unwrap_or_default();
        let got=decode::<()> (input);
        if case["error"].is_null() {
            let entries=got.unwrap_or_else(|e|panic!("{name}: {e:?}"));
            assert_eq!(serde_json::to_value(entries).unwrap(),case["expected"],"{name}");
        } else {
            assert!(got.is_err(),"{name}");
        }
    }
    assert!(decode::<()>(&vec![b' ';MAX_JSON_BYTES+1]).is_err());
}
