use sbv2_core::tts::{SynthesizeOptions, TTSModelHolder};
use std::{collections::{BTreeMap, VecDeque}, env, fs, path::{Path, PathBuf}};
use super::Result;

const STANDARD_CACHE_CAPACITY: usize = 2;

#[derive(Clone, Copy)]
pub(crate) struct VoiceStyle<'a> {
    pub(crate) key: &'a str,
    pub(crate) slot: crate::aivmx_metadata::StyleSlot,
}

pub struct VoiceBank {
    sources: BTreeMap<String,PathBuf>,
    holder: TTSModelHolder,
    cache: VecDeque<String>,
}

impl VoiceBank {
    pub(crate) fn open_with_preload(bert: &Path, tokenizer: &Path, default: Option<&Path>, preload: bool) -> Result<Self> {
        let mut sources = BTreeMap::new();
        if let Some(default) = default {
            sources.insert("voice".into(), default.canonicalize()?);
        }
        let holder=TTSModelHolder::new(fs::read(bert)?,fs::read(tokenizer)?,None)?;
        let mut this = Self { sources, holder, cache: VecDeque::new() };
        if preload { this.ensure("voice")?; }
        Ok(this)
    }

    fn touch(&mut self, key: &str)->bool {
        if let Some(i)=self.cache.iter().position(|x| x==key) {
            let value=self.cache.remove(i).unwrap();
            self.cache.push_back(value);
            true
        } else {false}
    }

    fn compile(&mut self, key: &str, bytes:Vec<u8>)->Result<()> {
        while self.cache.len() >= STANDARD_CACHE_CAPACITY {
            if let Some(old)=self.cache.pop_front(){self.holder.unload(old);}
        }
        self.holder.load_aivmx(key,bytes)?;
        if !self.holder.models().iter().any(|x| x==key) {
            return Err("voice not registered by ONNX backend".into());
        }
        self.cache.push_back(key.into());
        Ok(())
    }

    pub fn ensure(&mut self,key:&str)->Result<()> {
        if self.touch(key){return Ok(());}
        let src=self.sources.get(key).ok_or("unknown voice ID")?;
        let measure = env::var("AIVIS_RS_BENCH_VOICE_LOAD").as_deref() == Ok("1");
        let start = std::time::Instant::now();
        let bytes = crate::aivmx_storage::load(src)?;
        let read_ms = start.elapsed().as_secs_f64() * 1000.0;
        self.compile(key, bytes)?;
        if measure {
            let total_ms = start.elapsed().as_secs_f64() * 1000.0;
            eprintln!("aivmx_voice_load alias={key} read_restore_ms={read_ms:.3} total_ms={total_ms:.3}");
        }
        Ok(())
    }

    pub fn synthesize(&mut self,id:&str,text:&str)->Result<Vec<u8>> {
        self.ensure(id)?;
        Ok(self.holder.easy_synthesize(id,text,0,0,SynthesizeOptions::default())?)
    }

    pub(crate) fn synthesize_acoustic(&mut self,id:&str,p:super::native_acoustic::Acoustic)->Result<Vec<u8>> {
        Ok(self.holder.synthesize_prepared(id,p.ids,p.attn,p.word2ph,p.phones,p.tones,p.lang)?)
    }

    pub(crate) fn synthesize_acoustic_with_controls(
        &mut self, selection: VoiceStyle<'_>, acoustic: super::native_acoustic::Acoustic,
        speed: f64, sdp_ratio: f32, style_weight: f32,
    ) -> Result<Vec<u8>> {
        let length = length_scale(speed)?;
        let slot = selection.slot;
        Ok(self.holder.synthesize_prepared_for_voice_with_options(
            selection.key, acoustic.ids, acoustic.attn, acoustic.word2ph,
            acoustic.phones, acoustic.tones, acoustic.lang,
            slot.speaker_id, slot.style_id,
            SynthesizeOptions { length_scale: length, sdp_ratio, style_weight, split_sentences: false },
        )?)
    }

    pub(crate) fn sampling_rate(&mut self, id: &str) -> Result<u32> {
        Ok(self.holder.sampling_rate(id)?)
    }

    pub(crate) fn add_managed(&mut self, key: &str, path: &Path) {
        self.sources.insert(key.to_owned(), path.to_owned());
    }

    pub(crate) fn forget_managed(&mut self, key: &str) {
        self.unload_key(key);
        self.sources.remove(key);
    }

    pub(crate) fn unload_key(&mut self, key: &str) {
        self.cache.retain(|id| id != key);
        self.holder.unload(key.to_owned());
    }

    pub(crate) fn is_loaded(&self, key: &str) -> bool {
        self.cache.iter().any(|id| id == key)
    }

    pub(crate) fn default_path(&self) -> Option<&Path> {
        self.sources.get("voice").map(PathBuf::as_path)
    }

}

// The official model clamps the denominator, while HTTP padding uses the original speed.
fn length_scale(speed: f64) -> Result<f32> {
    if !speed.is_finite() || speed <= 0.0 {
        return Err("speed_scale must be finite and positive".into());
    }
    // Stay positive in the ONNX float tensor even for finite inputs larger than f32.
    Ok(((1.0 / speed.max(0.1)) as f32).max(f32::MIN_POSITIVE))
}

#[cfg(test)]
mod tests {
    use super::length_scale;

    #[test]
    fn speed_conversion_matches_the_official_denominator() {
        for (speed, expected) in [(0.01, 10.0), (0.1, 10.0), (0.2, 5.0), (1.0, 1.0), (2.5, 0.4)] {
            assert_eq!(length_scale(speed).unwrap(), expected);
        }
        for speed in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(length_scale(speed).is_err());
        }
        assert_eq!(length_scale(f64::MAX).unwrap(), f32::MIN_POSITIVE);
    }
}
