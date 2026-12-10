//! Load only publisher-signed AIVMX into a single resident VITS session.
use std::{borrow::Cow, path::Path, time::{Duration, Instant}};

use aivis_voice_pack::PackReader;
use zeroize::Zeroizing;

use crate::{Result, aivmx_storage, voice_bank::VoiceBank};

const TRUSTED_KEY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/game-pack-public.key"));
const MAX_TTL: Duration = Duration::from_secs(3600);

pub(crate) struct ProtectedBank {
    pack: PackReader,
    pub(crate) voice: VoiceBank,
    active: Option<(String, Instant)>,
}

impl ProtectedBank {
    pub(crate) fn open(path: &Path, bert: &Path, tokenizer: &Path) -> Result<Self> {
        let key = TRUSTED_KEY.try_into().map_err(|_| "no game-pack verification key embedded at build time")?;
        let pack = PackReader::open(path, key)?;
        let voice = VoiceBank::open_protected(bert, tokenizer)?;
        Ok(Self { pack, voice, active: None })
    }

    pub(crate) fn unlock(&mut self, id: &str, password: &[u8], ttl: Duration) -> Result<()> {
        if ttl.is_zero() || ttl > MAX_TTL {
            return Err("invalid unlock lifetime".into());
        }
        self.tick();
        let (_, stored) = self.pack.read_model(id, password, aivmx_storage::MAX_BYTES)?;
        // No old VITS session is resident during initialization of the new one.
        self.lock();
        match aivmx_storage::decode(&stored)? {
            Cow::Borrowed(plain) => self.voice.compile(id, plain)?,
            Cow::Owned(restored) => {
                let plain = Zeroizing::new(restored);
                drop(stored);
                self.voice.compile(id, plain.as_slice())?;
            }
        }
        self.active = Some((id.to_owned(), Instant::now() + ttl));
        Ok(())
    }

    pub(crate) fn active(&mut self) -> Option<&str> {
        self.tick();
        self.active.as_ref().map(|(id, _)| id.as_str())
    }

    pub(crate) fn models(&self) -> impl Iterator<Item = &str> {
        self.pack.models().map(|model| model.id.as_str())
    }

    pub(crate) fn lock(&mut self) {
        if let Some((id, _)) = self.active.take() {
            self.voice.unload_key(&id);
        }
    }

    pub(crate) fn tick(&mut self) {
        if self.active.as_ref().is_some_and(|(_, expires)| Instant::now() >= *expires) {
            self.lock();
        }
    }
}
