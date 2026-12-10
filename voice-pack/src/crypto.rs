use std::io;
use argon2::{Algorithm, Argon2, Block, Params, Version};
use chacha20poly1305::{KeyInit, Tag, XChaCha20Poly1305, XNonce, aead::AeadInPlace};
use ring::rand::{SecureRandom, SystemRandom};
use zeroize::Zeroizing;

use super::{Key, MAX_PASSWORD, Model, invalid};
use super::format::{MAGIC, TAG, VERSION};

pub fn random<const N: usize>() -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    SystemRandom::new().fill(&mut bytes).map_err(|_| io::Error::other("secure RNG failed"))?;
    Ok(bytes)
}

pub fn derive(password: &[u8], salt: &[u8; 16]) -> io::Result<Zeroizing<Key>> {
    if !(1..=MAX_PASSWORD).contains(&password.len()) {
        return Err(invalid("invalid password size"));
    }
    let params = Params::new(65536, 3, 4, Some(32)).expect("valid v1 Argon2id parameters");
    let mut key = Zeroizing::new([0; 32]);
    let mut blocks = Zeroizing::new(Vec::new());
    blocks.try_reserve_exact(params.block_count()).map_err(io::Error::other)?;
    blocks.resize(params.block_count(), Block::default());
    Argon2::new(Algorithm::Argon2id, Version::V0x13, params)
        .hash_password_into_with_memory(password, salt, &mut *key, blocks.as_mut_slice())
        .map_err(|_| io::Error::other("key derivation failed"))?;
    Ok(key)
}

pub fn nonce(prefix: &[u8; 16], n: u64) -> [u8; 24] {
    let mut bytes = [0; 24];
    bytes[..16].copy_from_slice(prefix);
    bytes[16..].copy_from_slice(&n.to_le_bytes());
    bytes
}

pub struct Cipher(XChaCha20Poly1305);

impl Cipher {
    pub fn new(key: &Key) -> Self {
        Self(XChaCha20Poly1305::new(key.into()))
    }

    pub fn seal(&self, nonce: &[u8; 24], aad: &[u8], buffer: &mut [u8]) -> io::Result<()> {
        let (data, tag) = buffer.split_at_mut(buffer.len() - TAG);
        let result = self.0.encrypt_in_place_detached(XNonce::from_slice(nonce), aad, data)
            .map_err(|_| io::Error::other("encryption failed"))?;
        tag.copy_from_slice(&result);
        Ok(())
    }

    pub fn open<'a>(&self, nonce: &[u8; 24], aad: &[u8], buffer: &'a mut [u8]) -> io::Result<&'a [u8]> {
        let (data, tag) = buffer.split_at_mut(buffer.len() - TAG);
        self.0.decrypt_in_place_detached(XNonce::from_slice(nonce), aad, data, Tag::from_slice(tag))
            .map_err(|_| invalid("authentication failed"))?;
        Ok(data)
    }
}

pub struct Context(Vec<u8>);

impl Context {
    pub fn new(pack_id: &[u8; 16], model: &Model) -> Self {
        let mut aad = vec![0];
        aad.extend_from_slice(MAGIC);
        aad.extend_from_slice(&VERSION.to_le_bytes());
        aad.extend_from_slice(pack_id);
        aad.push(model.id.len() as u8);
        aad.extend_from_slice(model.id.as_bytes());
        aad.push(model.format as u8);
        aad.extend_from_slice(&model.bytes.to_le_bytes());
        Self(aad)
    }

    pub fn wrap(&self) -> &[u8] { &self.0 }

    pub fn chunk(&self, n: u64, length: usize) -> Vec<u8> {
        let mut aad = self.0.clone();
        aad[0] = 1;
        aad.extend_from_slice(&n.to_le_bytes());
        aad.extend_from_slice(&(length as u64).to_le_bytes());
        aad
    }
}
