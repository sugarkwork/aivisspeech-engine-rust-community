use std::io;

use super::{Format, MAX_ENTRIES, MAX_INDEX, Model, SIGNATURE_LEN, chunk_count, invalid, valid_id};
use ring::digest::{SHA256, digest};

pub const HEADER_LEN: usize = 44;
pub const MAGIC: &[u8; 8] = b"AIVPKG1\0";
pub const VERSION: u32 = 1;
pub const TAG: usize = 16;

pub struct Header {
    pub pack_id: [u8; 16],
    pub index_offset: u64,
    pub index_len: u64,
}

impl Header {
    pub fn parse(data: &[u8; HEADER_LEN], file_len: u64) -> io::Result<Self> {
        let mut reader = Fields(data);
        if reader.array::<8>()? != *MAGIC || reader.u32()? != VERSION {
            return Err(invalid("unsupported game pack header"));
        }
        let pack_id = reader.array()?;
        let index_offset = reader.u64()?;
        let index_len = reader.u64()?;
        if index_offset < HEADER_LEN as u64
            || !(4..=MAX_INDEX).contains(&index_len)
            || index_offset.checked_add(index_len + SIGNATURE_LEN as u64) != Some(file_len)
        {
            return Err(invalid("invalid game pack index range"));
        }
        Ok(Self { pack_id, index_offset, index_len })
    }

    pub fn signed(&self, index: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + index.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.pack_id);
        out.extend_from_slice(&self.index_offset.to_le_bytes());
        out.extend_from_slice(&self.index_len.to_le_bytes());
        out.extend_from_slice(index);
        out
    }
}

pub struct Entry {
    pub model: Model,
    pub offset: u64,
    pub salt: [u8; 16],
    pub wrap_nonce: [u8; 24],
    pub wrapped_key: [u8; 48],
    pub prefix: [u8; 16],
    pub hashes: Vec<[u8; 32]>,
}

impl Entry {
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.push(self.model.id.len() as u8);
        out.extend_from_slice(self.model.id.as_bytes());
        out.push(self.model.format as u8);
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.model.bytes.to_le_bytes());
        out.extend_from_slice(&self.salt);
        out.extend_from_slice(&self.wrap_nonce);
        out.extend_from_slice(&self.wrapped_key);
        out.extend_from_slice(&self.prefix);
        out.extend_from_slice(&(self.hashes.len() as u32).to_le_bytes());
        for hash in &self.hashes {
            out.extend_from_slice(hash);
        }
    }
}

struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn bytes(&mut self, len: usize) -> io::Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len).ok_or_else(|| invalid("truncated pack index"))?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> { Ok(self.bytes(N)?.try_into().unwrap()) }
    fn u8(&mut self) -> io::Result<u8> { Ok(self.array::<1>()?[0]) }
    fn u32(&mut self) -> io::Result<u32> { Ok(u32::from_le_bytes(self.array()?)) }
    fn u64(&mut self) -> io::Result<u64> { Ok(u64::from_le_bytes(self.array()?)) }
}

pub fn parse_index(index: &[u8], index_offset: u64) -> io::Result<Vec<Entry>> {
    let mut fields = Fields(index);
    let count = fields.u32()? as usize;
    if !(1..=MAX_ENTRIES).contains(&count) {
        return Err(invalid("invalid model count"));
    }
    let mut entries: Vec<Entry> = Vec::with_capacity(count);
    let mut expected_offset = HEADER_LEN as u64;
    for _ in 0..count {
        let id_len = fields.u8()? as usize;
        let id = std::str::from_utf8(fields.bytes(id_len)?).map_err(|_| invalid("invalid model ID"))?;
        if !valid_id(id) || entries.iter().any(|entry| entry.model.id == id) {
            return Err(invalid("invalid or repeated model ID"));
        }
        let format = match fields.u8()? {
            1 => Format::Aivmx,
            2 => Format::PackedAivmx,
            _ => return Err(invalid("unsupported model format")),
        };
        let offset = fields.u64()?;
        let bytes = fields.u64()?;
        let salt = fields.array()?;
        let wrap_nonce = fields.array()?;
        let wrapped_key = fields.array()?;
        let prefix = fields.array()?;
        let chunks = fields.u32()?;
        if offset != expected_offset || chunks != chunk_count(bytes)? {
            return Err(invalid("invalid model offset or chunk count"));
        }
        expected_offset = offset.checked_add(bytes + u64::from(chunks) * TAG as u64)
            .filter(|end| *end <= index_offset)
            .ok_or_else(|| invalid("invalid model range"))?;
        let hashes = fields.bytes(chunks as usize * 32)?
            .chunks_exact(32)
            .map(|part| part.try_into().unwrap())
            .collect();
        entries.push(Entry {
            model: Model { id: id.to_owned(), format, bytes },
            offset, salt, wrap_nonce, wrapped_key, prefix, hashes,
        });
    }
    if expected_offset != index_offset || !fields.0.is_empty() {
        return Err(invalid("unindexed bytes in game pack"));
    }
    Ok(entries)
}

pub fn hash(data: &[u8]) -> [u8; 32] {
    digest(&SHA256, data).as_ref().try_into().unwrap()
}

pub fn digest_eq(expected: &[u8; 32], data: &[u8]) -> bool {
    // Expected hashes are public and covered by the publisher signature.
    *expected == hash(data)
}
