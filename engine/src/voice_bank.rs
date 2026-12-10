use sbv2_core::tts::{SynthesizeOptions, TTSModelHolder};
use serde::Deserialize;
use std::{collections::{BTreeMap, BTreeSet, VecDeque}, env, fs, path::{Path, PathBuf}};
use super::Result;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Registry { voices: BTreeMap<String, PathBuf>, #[serde(default)] mix_allowed: BTreeSet<String> }

#[derive(Clone, Copy)]
pub(crate) struct VoiceStyle<'a> {
    pub(crate) key: &'a str,
    pub(crate) slot: crate::mix::StyleSlot,
}

pub struct VoiceBank {
    sources: BTreeMap<String,PathBuf>,
    holder: TTSModelHolder,
    mix_allowed: BTreeSet<String>,
    cache: VecDeque<String>,
    cap: usize,
    pub hits: u64,
    pub misses: u64,
}

fn valid_alias(id: &str) -> bool {
    !id.is_empty() && id.len()<=24 && id!="voice" && !id.starts_with("mix-")
        && id.bytes().all(|c| c.is_ascii_alphanumeric() || c==b'-' || c==b'_')
}
impl VoiceBank {
    pub(crate) fn open_with_preload(bert: &Path, tokenizer: &Path, default: Option<&Path>, preload: bool) -> Result<Self> {
        let mut sources = BTreeMap::new();
        if let Some(default) = default {
            sources.insert("voice".into(), default.canonicalize()?);
        }
        let mut mix_allowed=BTreeSet::new();
        if let Some(path)=env::var_os("AIVIS_RS_MODEL_REGISTRY") {
            let mut f=fs::File::open(path)?;
            use std::io::Read;
            let mut data=Vec::new();
            f.by_ref().take(16385).read_to_end(&mut data)?;
            if data.len()>16384 {return Err("registry too large".into());}
            let registry: Registry=serde_json::from_slice(data.strip_prefix(&[0xef,0xbb,0xbf]).unwrap_or(&data))?;
            if registry.voices.len()>12 { return Err("at most 12 registered voices".into()); }
            for (alias,source) in registry.voices {
                if !valid_alias(&alias) || !source.is_absolute() ||
                    source.extension().and_then(|s|s.to_str()).is_none_or(|x|!x.eq_ignore_ascii_case("aivmx")) {
                    return Err("invalid model alias or AIVMX path".into());
                }
                sources.insert(alias,source.canonicalize()?);
            }
            if registry.mix_allowed.iter().any(|x| !sources.contains_key(x)) {
                return Err("mix allowlist contains unknown aliases".into());
            }
            mix_allowed=registry.mix_allowed;
        }
        let cap=env::var("AIVIS_RS_MODEL_CACHE_CAP").ok().and_then(|s|s.parse::<usize>().ok())
            .filter(|x|(1..=4).contains(x)).unwrap_or(2);
        let mut this = Self::new(bert, tokenizer, sources, mix_allowed, cap)?;
        if preload { this.ensure("voice")?; }
        Ok(this)
    }

    pub(crate) fn open_protected(bert: &Path, tokenizer: &Path) -> Result<Self> {
        Self::new(bert, tokenizer, BTreeMap::new(), BTreeSet::new(), 1)
    }

    fn new(
        bert: &Path,
        tokenizer: &Path,
        sources: BTreeMap<String, PathBuf>,
        mix_allowed: BTreeSet<String>,
        cap: usize,
    ) -> Result<Self> {
        let holder = TTSModelHolder::new(fs::read(bert)?, fs::read(tokenizer)?, None)?;
        Ok(Self { sources, holder, mix_allowed, cache: VecDeque::new(), cap, hits: 0, misses: 0 })
    }

    fn touch(&mut self, key: &str)->bool {
        if let Some(i)=self.cache.iter().position(|x| x==key) {
            let value=self.cache.remove(i).unwrap();
            self.cache.push_back(value);
            self.hits+=1;
            true
        } else {false}
    }

    pub(crate) fn compile(&mut self, key: &str, bytes: impl AsRef<[u8]>) -> Result<()> {
        while self.cache.len()>=self.cap {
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
        let src=self.sources.get(key).ok_or("unknown or evicted voice ID")?;
        self.misses+=1;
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

    pub fn mix(&mut self,a:&str,b:&str,ratio:f32)->Result<(String,bool)> {
        if !ratio.is_finite() || !(0.0..=1.0).contains(&ratio){return Err("ratio_b must be in [0,1]".into());}
        if !self.sources.contains_key(a) || !self.sources.contains_key(b) {return Err("unknown base voice".into());}
        let q=(ratio*10000.0).round() as u16;
        if a==b || q==0 || q==10000 {
            let id=if q==10000 {b} else {a};
            let cached=self.cache.iter().any(|x|x==id);
            self.ensure(id)?;
            return Ok((id.into(),cached));
        }
        if !self.mix_allowed.contains(a) || !self.mix_allowed.contains(b) {
            return Err("mix permission not enabled for both input models".into());
        }
        let (a,b,q)=if a<=b {(a,b,q)} else {(b,a,10000-q)};
        // Length-prefix identities so independently named aliases cannot collide.
        let id=format!("mix-{}-{a}-{}-{b}-{q}",a.len(),b.len());
        if self.touch(&id){return Ok((id,true));}
        self.misses+=1;
        let src_a=crate::aivmx_storage::load(&self.sources[a])?;
        let src_b=crate::aivmx_storage::load(&self.sources[b])?;
        let mixed=crate::mix::mix_neutral(&src_a,&src_b,f32::from(q)/10000.).map_err(|e|format!("incompatible AIVMX: {e}"))?;
        drop((src_a,src_b));
        self.compile(&id,mixed)?;
        Ok((id,false))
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

    pub fn stats(&self)->serde_json::Value {
        serde_json::json!({
          "capacity":self.cap,"resident":self.cache,"base_voices":self.sources.keys().collect::<Vec<_>>(),
          "mix_allowed":self.mix_allowed, "hits":self.hits,"misses":self.misses,"ratio_resolution":0.0001
        })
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
