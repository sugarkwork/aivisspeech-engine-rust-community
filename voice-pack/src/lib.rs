//! Signed game distribution container. See GAME-PACK-SPEC.md for the wire format.
mod format;
mod crypto;

use std::{
    collections::HashSet,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};
use ring::{digest, signature::{Ed25519KeyPair, KeyPair}};
use zeroize::Zeroizing;

use crypto::{Cipher, Context, derive, random};
use format::{Entry, HEADER_LEN, Header, TAG, digest_eq, parse_index};

pub const MAX_PASSWORD: usize = 1024;
pub const MAX_ENTRIES: usize = 128;
pub const CHUNK_BYTES: usize = 1 << 20;
const MAX_INDEX: u64 = 8 << 20;
const MAX_ENTRY_BYTES: u64 = 64 << 30;
const SIGNATURE_LEN: usize = 64;

pub type Key = [u8; 32];
pub type Secret = Zeroizing<Vec<u8>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Format {
    Aivmx = 1,
    PackedAivmx = 2,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub id: String,
    pub format: Format,
    pub bytes: u64,
}

pub struct Input {
    pub id: String,
    pub path: PathBuf,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn chunk_count(bytes: u64) -> io::Result<u32> {
    if !(1..=MAX_ENTRY_BYTES).contains(&bytes) {
        return Err(invalid("invalid model size"));
    }
    u32::try_from(bytes.div_ceil(CHUNK_BYTES as u64)).map_err(io::Error::other)
}

pub fn generate_signing_seed() -> io::Result<Zeroizing<Key>> {
    Ok(Zeroizing::new(random()?))
}

fn signing_key(seed: &Key) -> io::Result<Ed25519KeyPair> {
    Ed25519KeyPair::from_seed_unchecked(seed).map_err(|_| invalid("invalid signing key"))
}

pub fn public_key(seed: &Key) -> io::Result<Key> {
    Ok(signing_key(seed)?.public_key().as_ref().try_into().unwrap())
}

/// Write a pack without overwriting a destination. The input order is the index order.
/// The callback provides one password at a time. It is dropped after wrapping the entry key.
pub fn pack(
    destination: &Path,
    inputs: &[Input],
    seed: &Key,
    password: impl FnMut(&str) -> io::Result<Secret>,
) -> io::Result<()> {
    pack_with(destination, inputs, seed, password, |input| {
        let mut file = File::open(&input.path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(invalid("model input must be a regular file"));
        }
        let bytes = metadata.len();
        let mut magic = Zeroizing::new([0; 8]);
        let format = if bytes >= 8 {
            file.read_exact(&mut *magic)?;
            file.rewind()?;
            if &*magic == b"AIVMXPK\0" { Format::PackedAivmx } else { Format::Aivmx }
        } else {
            Format::Aivmx
        };
        Ok((file, bytes, format))
    })
}

/// Prepare and encrypt one model at a time without creating intermediate files.
pub fn pack_with<R: Read>(
    destination: &Path,
    inputs: &[Input],
    seed: &Key,
    mut password: impl FnMut(&str) -> io::Result<Secret>,
    mut prepare: impl FnMut(&Input) -> io::Result<(R, u64, Format)>,
) -> io::Result<()> {
    if !(1..=MAX_ENTRIES).contains(&inputs.len()) {
        return Err(invalid("invalid number of models"));
    }
    let mut ids = HashSet::new();
    for input in inputs {
        if !valid_id(&input.id) || !ids.insert(&input.id) {
            return Err(invalid("invalid or repeated model ID"));
        }
    }
    let key = signing_key(seed)?;
    let mut header = Header { pack_id: random()?, index_offset: 0, index_len: 0 };
    let directory = destination.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut temp = tempfile::Builder::new().prefix(".aivpk-").suffix(".tmp").tempfile_in(directory)?;
    let output = temp.as_file_mut();
    output.write_all(&[0; HEADER_LEN])?;
    let mut index = Vec::new();
    index.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    let mut buffer = Zeroizing::new(vec![0; CHUNK_BYTES + TAG]);

    for input in inputs {
        let (mut source, bytes, format) = prepare(input)
            .map_err(|error| io::Error::new(error.kind(), format!("model {}: {error}", input.id)))?;
        let count = chunk_count(bytes)?;
        if index.len() as u64 + 160 + input.id.len() as u64 + u64::from(count) * 32 > MAX_INDEX {
            return Err(invalid("index exceeds limit"));
        }
        let mut entry = Entry {
            model: Model { id: input.id.clone(), format, bytes },
            offset: output.stream_position()?,
            salt: random()?,
            wrap_nonce: random()?,
            wrapped_key: [0; 48],
            prefix: random()?,
            hashes: Vec::with_capacity(count as usize),
        };
        let model_key = Zeroizing::new(random::<32>()?);
        let context = Context::new(&header.pack_id, &entry.model);
        let kek = derive(password(&input.id)?.as_slice(), &entry.salt)?;
        let mut wrapped = Zeroizing::new([0; 48]);
        wrapped[..32].copy_from_slice(&*model_key);
        Cipher::new(&kek).seal(&entry.wrap_nonce, &context.wrap(), &mut *wrapped)?;
        drop(kek);
        entry.wrapped_key.copy_from_slice(&*wrapped);

        let cipher = Cipher::new(&model_key);
        drop(model_key);
        let mut remaining = bytes;
        for n in 0..u64::from(count) {
            let len = remaining.min(CHUNK_BYTES as u64) as usize;
            let chunk = &mut buffer[..len + TAG];
            source.read_exact(&mut chunk[..len])?;
            cipher.seal(&crypto::nonce(&entry.prefix, n), &context.chunk(n, len), chunk)?;
            entry.hashes.push(format::hash(chunk));
            output.write_all(chunk)?;
            remaining -= len as u64;
        }
        if source.read(&mut buffer[..1])? != 0 {
            return Err(invalid("model size changed while packing"));
        }
        entry.encode(&mut index);
    }

    header.index_offset = output.stream_position()?;
    header.index_len = index.len() as u64;
    output.write_all(&index)?;
    let message = header.signed(&index);
    output.write_all(key.sign(&message).as_ref())?;
    output.rewind()?;
    output.write_all(&message[..HEADER_LEN])?;
    output.sync_all()?;
    temp.persist_noclobber(destination).map_err(|error| error.error)?;
    Ok(())
}

/// Keep a single file handle from index authentication through all data reads.
pub struct PackReader {
    file: File,
    id: [u8; 16],
    entries: Vec<Entry>,
}

impl PackReader {
    pub fn open(path: &Path, trusted_key: &Key) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let info = file.metadata()?;
        if !info.is_file() {
            return Err(invalid("pack must be a regular file"));
        }
        let mut bytes = [0; HEADER_LEN];
        file.read_exact(&mut bytes)?;
        let header = Header::parse(&bytes, info.len())?;
        file.seek(SeekFrom::Start(header.index_offset))?;
        let mut index = vec![0; header.index_len as usize];
        file.read_exact(&mut index)?;
        let mut signature = [0; SIGNATURE_LEN];
        file.read_exact(&mut signature)?;
        ring::signature::UnparsedPublicKey::new(&ring::signature::ED25519, trusted_key)
            .verify(&header.signed(&index), &signature)
            .map_err(|_| invalid("untrusted pack signature"))?;
        let entries = parse_index(&index, header.index_offset)?;
        Ok(Self { file, id: header.pack_id, entries })
    }

    pub fn pack_id(&self) -> [u8; 16] { self.id }

    pub fn models(&self) -> impl Iterator<Item = &Model> {
        self.entries.iter().map(|entry| &entry.model)
    }

    /// Read every ciphertext chunk, authenticating it against the signed index.
    pub fn verify(&mut self) -> io::Result<()> {
        let mut buffer = vec![0; CHUNK_BYTES + TAG];
        for entry in &self.entries {
            visit(&mut self.file, entry, &mut buffer, |_, _| Ok(()))?;
        }
        Ok(())
    }

    /// Pass authenticated plaintext chunks to a consumer. A later chunk may fail.
    /// Consumers that load a model must complete the whole call before using its contents.
    pub fn read_chunks(
        &mut self,
        id: &str,
        password: &[u8],
        max_bytes: u64,
        mut consume: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let entry = self.entries.iter().find(|entry| entry.model.id == id)
            .ok_or_else(|| invalid("unknown model ID"))?;
        if entry.model.bytes > max_bytes {
            return Err(invalid("model exceeds loader size limit"));
        }
        let context = Context::new(&self.id, &entry.model);
        let kek = derive(password, &entry.salt)?;
        let mut wrapped = Zeroizing::new(entry.wrapped_key);
        let key = Cipher::new(&kek).open(&entry.wrap_nonce, &context.wrap(), &mut *wrapped)?;
        let cipher = Cipher::new(key.try_into().unwrap());
        drop((kek, wrapped));
        let mut buffer = Zeroizing::new(vec![0; CHUNK_BYTES + TAG]);
        visit(&mut self.file, entry, &mut buffer, |n, chunk| {
            let len = chunk.len() - TAG;
            let plain = cipher.open(&crypto::nonce(&entry.prefix, n), &context.chunk(n, len), chunk)?;
            consume(plain)
        })
    }

    /// Decrypt one whole model into wipe-on-drop memory. Never returns a partial model.
    pub fn read_model(&mut self, id: &str, password: &[u8], max_bytes: u64) -> io::Result<(Format, Secret)> {
        let model = self.models().find(|model| model.id == id)
            .ok_or_else(|| invalid("unknown model ID"))?;
        let format = model.format;
        let bytes = model.bytes;
        if bytes > max_bytes {
            return Err(invalid("model exceeds loader size limit"));
        }
        let mut output = Zeroizing::new(Vec::new());
        // Allocate only after the first authenticated chunk and reserve the entire model once.
        self.read_chunks(id, password, max_bytes, |plain| {
            if output.is_empty() {
                let len = usize::try_from(bytes).map_err(io::Error::other)?;
                output.try_reserve_exact(len).map_err(io::Error::other)?;
            }
            output.extend_from_slice(plain);
            Ok(())
        })?;
        if output.starts_with(b"AIVMXPK\0") != (format == Format::PackedAivmx) {
            return Err(invalid("authenticated model format mismatch"));
        }
        Ok((format, output))
    }

    pub fn plaintext_sha256(&mut self, id: &str, password: &[u8]) -> io::Result<Key> {
        let mut hash = digest::Context::new(&digest::SHA256);
        self.read_chunks(id, password, MAX_ENTRY_BYTES, |chunk| {
            hash.update(chunk);
            Ok(())
        })?;
        Ok(hash.finish().as_ref().try_into().unwrap())
    }
}

fn visit(
    file: &mut File,
    entry: &Entry,
    buffer: &mut [u8],
    mut chunk: impl FnMut(u64, &mut [u8]) -> io::Result<()>,
) -> io::Result<()> {
    file.seek(SeekFrom::Start(entry.offset))?;
    let mut remaining = entry.model.bytes;
    for (n, expected) in entry.hashes.iter().enumerate() {
        let len = remaining.min(CHUNK_BYTES as u64) as usize;
        let bytes = &mut buffer[..len + TAG];
        file.read_exact(bytes)?;
        if !digest_eq(expected, bytes) {
            return Err(invalid("encrypted chunk integrity failure"));
        }
        chunk(n as u64, bytes)?;
        remaining -= len as u64;
    }
    Ok(())
}
