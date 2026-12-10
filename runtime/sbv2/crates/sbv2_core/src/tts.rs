use crate::error::{Error, Result};
use crate::{jtalk, model, style, tokenizer, tts_util};
use model::SpeechModelConfig;
#[cfg(feature = "aivmx")]
use base64::prelude::{Engine as _, BASE64_STANDARD};
#[cfg(feature = "aivmx")]
use ndarray::ShapeBuilder;
use ndarray::{concatenate, Array1, Array2, Array3, Axis};
use ort::session::Session;
#[cfg(feature = "aivmx")]
use std::io::Cursor;
use tokenizers::Tokenizer;

#[derive(PartialEq, Eq, Clone)]
pub struct TTSIdent(String);

impl std::fmt::Display for TTSIdent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)?;
        Ok(())
    }
}

impl<S> From<S> for TTSIdent
where
    S: AsRef<str>,
{
    fn from(value: S) -> Self {
        TTSIdent(value.as_ref().to_string())
    }
}

pub struct TTSModel {
    vits2: Option<Session>,
    style_vectors: Array2<f32>,
    settings: SpeechModelConfig,
    ident: TTSIdent,
    bytes: Option<Vec<u8>>,
}

#[cfg(feature = "aivmx")]
fn aivmx_settings(hyper_parameters: Option<&str>) -> Result<SpeechModelConfig> {
    #[derive(Default, serde::Deserialize)]
    #[serde(default)]
    struct Parameters {
        version: String,
        data: Data,
    }
    #[derive(serde::Deserialize)]
    #[serde(default)]
    struct Data {
        use_jp_extra: bool,
        use_nanairo: bool,
        add_blank: bool,
        sampling_rate: u32,
    }
    impl Default for Data {
        fn default() -> Self {
            Self { use_jp_extra: false, use_nanairo: false, add_blank: true, sampling_rate: 44_100 }
        }
    }
    let Some(json) = hyper_parameters else {
        // The private in-memory neutral JP-Extra merge carries only its style vectors.
        return Ok(SpeechModelConfig::default());
    };
    let Parameters { version, data } = serde_json::from_str(json)?;
    if data.use_nanairo || version.ends_with("Nanairo") {
        return Err(Error::ValueError("Nanairo ONNX inference is not supported".into()));
    }
    if !(1..=384_000).contains(&data.sampling_rate) {
        return Err(Error::ValueError("invalid AIVMX sampling rate".into()));
    }
    Ok(SpeechModelConfig {
        standard: !(data.use_jp_extra || version.ends_with("JP-Extra")),
        add_blank: data.add_blank,
        sampling_rate: data.sampling_rate,
    })
}

struct PreparedBert {
    ids: Vec<i64>,
    attention: Vec<i64>,
    features: Array2<f32>,
}

/// High-level Style-Bert-VITS2's API
pub struct TTSModelHolder {
    tokenizer: Tokenizer,
    bert: Session,
    last_prepared_bert: Option<PreparedBert>,
    models: Vec<TTSModel>,
    pub jtalk: jtalk::JTalk,
    max_loaded_models: Option<usize>,
}

impl TTSModelHolder {
    /// Initialize a new TTSModelHolder
    ///
    /// # Examples
    ///
    /// ```rs
    /// let mut tts_holder = TTSModelHolder::new(std::fs::read("deberta.onnx")?, std::fs::read("tokenizer.json")?, None)?;
    /// ```
    pub fn new<P: AsRef<[u8]>>(
        bert_model_bytes: P,
        tokenizer_bytes: P,
        max_loaded_models: Option<usize>,
    ) -> Result<Self> {
        let bert = model::load_model(bert_model_bytes, true)?;
        let jtalk = jtalk::JTalk::new()?;
        let tokenizer = tokenizer::get_tokenizer(tokenizer_bytes)?;
        Ok(TTSModelHolder {
            bert,
            last_prepared_bert: None,
            models: vec![],
            jtalk,
            tokenizer,
            max_loaded_models,
        })
    }

    /// Return a list of model names
    pub fn models(&self) -> Vec<String> {
        self.models.iter().map(|m| m.ident.to_string()).collect()
    }

    #[cfg(feature = "aivmx")]
    pub fn load_aivmx<I: Into<TTSIdent>, P: AsRef<[u8]>>(
        &mut self,
        ident: I,
        aivmx_bytes: P,
    ) -> Result<()> {
        let ident = ident.into();
        if self.find_model(ident.clone()).is_err() {
            let mut load = true;
            if let Some(max) = self.max_loaded_models {
                if self.models.iter().filter(|x| x.vits2.is_some()).count() >= max {
                    load = false;
                }
            }
            let model = model::load_model(&aivmx_bytes, false)?;
            let metadata = model.metadata()?;
            // ONNX Runtime can return an empty string for a missing metadata key.
            // The in-memory JP-Extra merge intentionally has no hyperparameters.
            let hyper_parameters = metadata.custom("aivm_hyper_parameters");
            let settings = aivmx_settings(
                hyper_parameters.as_deref().filter(|value| !value.is_empty()),
            )?;
            let expected_inputs = if settings.standard { 13 } else { 11 };
            if model.inputs().len() != expected_inputs {
                return Err(Error::ValueError(format!(
                    "AIVMX declares {} ONNX inputs, expected {expected_inputs} for its architecture",
                    model.inputs().len(),
                )));
            }
            if let Some(aivm_style_vectors) = metadata.custom("aivm_style_vectors") {
                let aivm_style_vectors = BASE64_STANDARD.decode(aivm_style_vectors)?;
                let style_vectors = Cursor::new(&aivm_style_vectors);
                let reader = npyz::NpyFile::new(style_vectors)?;
                let style_vectors = {
                    let shape = reader.shape().to_vec();
                    let order = reader.order();
                    let data = reader.into_vec::<f32>()?;
                    let shape = match shape[..] {
                        [i1, i2] => [i1 as usize, i2 as usize],
                        _ => return Err(Error::ValueError("expected a 2D AIVMX style vector matrix".into())),
                    };
                    let true_shape = shape.set_f(order == npyz::Order::Fortran);
                    ndarray::Array2::from_shape_vec(true_shape, data)?
                };
                drop(metadata);
                self.models.push(TTSModel {
                    vits2: if load { Some(model) } else { None },
                    bytes: if self.max_loaded_models.is_some() {
                        Some(aivmx_bytes.as_ref().to_vec())
                    } else {
                        None
                    },
                    ident,
                    style_vectors,
                    settings,
                })
            }
        }
        Ok(())
    }

    /// Load a .sbv2 file binary
    ///
    /// # Examples
    ///
    /// ```rs
    /// tts_holder.load_sbv2file("tsukuyomi", std::fs::read("tsukuyomi.sbv2")?)?;
    /// ```
    pub fn load_sbv2file<I: Into<TTSIdent>, P: AsRef<[u8]>>(
        &mut self,
        ident: I,
        sbv2_bytes: P,
    ) -> Result<()> {
        let (style_vectors, vits2) = crate::sbv2file::parse_sbv2file(sbv2_bytes)?;
        self.load(ident, style_vectors, vits2)?;
        Ok(())
    }

    /// Load a style vector and onnx model binary
    ///
    /// # Examples
    ///
    /// ```rs
    /// tts_holder.load("tsukuyomi", std::fs::read("style_vectors.json")?, std::fs::read("model.onnx")?)?;
    /// ```
    pub fn load<I: Into<TTSIdent>, P: AsRef<[u8]>>(
        &mut self,
        ident: I,
        style_vectors_bytes: P,
        vits2_bytes: P,
    ) -> Result<()> {
        let ident = ident.into();
        if self.find_model(ident.clone()).is_err() {
            let mut load = true;
            if let Some(max) = self.max_loaded_models {
                if self.models.iter().filter(|x| x.vits2.is_some()).count() >= max {
                    load = false;
                }
            }
            self.models.push(TTSModel {
                vits2: if load {
                    Some(model::load_model(&vits2_bytes, false)?)
                } else {
                    None
                },
                style_vectors: style::load_style(style_vectors_bytes)?,
                settings: SpeechModelConfig::default(),
                ident,
                bytes: if self.max_loaded_models.is_some() {
                    Some(vits2_bytes.as_ref().to_vec())
                } else {
                    None
                },
            })
        }
        Ok(())
    }

    /// Return the output rate declared by the model's AIVMX metadata.
    pub fn sampling_rate<I: Into<TTSIdent>>(&mut self, ident: I) -> Result<u32> {
        Ok(self.find_model(ident)?.settings.sampling_rate)
    }

    /// Unload a model
    pub fn unload<I: Into<TTSIdent>>(&mut self, ident: I) -> bool {
        let ident = ident.into();
        if let Some((i, _)) = self
            .models
            .iter()
            .enumerate()
            .find(|(_, m)| m.ident == ident)
        {
            self.models.remove(i);
            true
        } else {
            false
        }
    }

    /// Parse text and return the input for synthesize
    ///
    /// # Note
    /// This function is for low-level usage, use `easy_synthesize` for high-level usage.
    #[allow(clippy::type_complexity)]
    pub fn parse_text(
        &mut self,
        text: &str,
    ) -> Result<(Array2<f32>, Array1<i64>, Array1<i64>, Array1<i64>)> {
        crate::tts_util::parse_text_blocking(
            text,
            None,
            &self.jtalk,
            &self.tokenizer,
            |token_ids, attention_masks| {
                crate::bert::predict(&mut self.bert, token_ids, attention_masks)
            },
        )
    }

    #[allow(clippy::type_complexity)]
    pub fn parse_text_neo(
        &mut self,
        text: String,
        given_tones: Option<Vec<i32>>,
    ) -> Result<(Array2<f32>, Array1<i64>, Array1<i64>, Array1<i64>)> {
        crate::tts_util::parse_text_blocking(
            &text,
            given_tones,
            &self.jtalk,
            &self.tokenizer,
            |token_ids, attention_masks| {
                crate::bert::predict(&mut self.bert, token_ids, attention_masks)
            },
        )
    }

    fn find_model<I: Into<TTSIdent>>(&mut self, ident: I) -> Result<&mut TTSModel> {
        let ident = ident.into();
        self.models
            .iter_mut()
            .find(|m| m.ident == ident)
            .ok_or(Error::ModelNotFoundError(ident.to_string()))
    }
    fn find_and_load_model<I: Into<TTSIdent>>(&mut self, ident: I) -> Result<bool> {
        let ident = ident.into();
        // Locate target model entry
        let target_index = self
            .models
            .iter()
            .position(|m| m.ident == ident)
            .ok_or(Error::ModelNotFoundError(ident.to_string()))?;

        // Already loaded
        if self.models[target_index].vits2.is_some() {
            return Ok(true);
        }

        // Get bytes to build a Session
        let bytes = self.models[target_index]
            .bytes
            .clone()
            .ok_or(Error::ModelNotFoundError(ident.to_string()))?;

        // Enforce max loaded models by evicting a different loaded model's session, not removing the entry
        if let Some(max) = self.max_loaded_models {
            let loaded_count = self.models.iter().filter(|m| m.vits2.is_some()).count();
            if loaded_count >= max {
                if let Some(evict_index) = self
                    .models
                    .iter()
                    .position(|m| m.vits2.is_some() && m.ident != ident)
                {
                    // Drop only the session to free memory; keep bytes/style for future reload
                    self.models[evict_index].vits2 = None;
                }
            }
        }

        // Build and set session in-place for the target model
        let s = model::load_model(&bytes, false)?;
        self.models[target_index].vits2 = Some(s);
        Ok(true)
    }

    /// Get style vector by style id and weight
    ///
    /// # Note
    /// This function is for low-level usage, use `easy_synthesize` for high-level usage.
    pub fn get_style_vector<I: Into<TTSIdent>>(
        &mut self,
        ident: I,
        style_id: i32,
        weight: f32,
    ) -> Result<Array1<f32>> {
        style::get_style_vector(&self.find_model(ident)?.style_vectors, style_id, weight)
    }

    /// Synthesize text to audio
    ///
    /// # Examples
    ///
    /// ```rs
    /// let audio = tts_holder.easy_synthesize("tsukuyomi", "こんにちは", 0, SynthesizeOptions::default())?;
    /// ```
    pub fn easy_synthesize<I: Into<TTSIdent> + Copy>(
        &mut self,
        ident: I,
        text: &str,
        style_id: i32,
        speaker_id: i64,
        options: SynthesizeOptions,
    ) -> Result<Vec<u8>> {
        self.find_and_load_model(ident)?;
        let settings = self.find_model(ident)?.settings;
        let style_vector = self.get_style_vector(ident, style_id, options.style_weight)?;
        let audio_array = if options.split_sentences {
            let texts: Vec<&str> = text.split('\n').collect();
            let mut audios = vec![];
            for (i, t) in texts.iter().enumerate() {
                if t.is_empty() {
                    continue;
                }
                let (bert_ori, phones, tones, lang_ids) = self.parse_text(t)?;

                let vits2 = self
                    .find_model(ident)?
                    .vits2
                    .as_mut()
                    .ok_or(Error::ModelNotFoundError(ident.into().to_string()))?;
                let audio = model::synthesize_aivmx(
                    vits2, settings,
                    bert_ori.to_owned(),
                    phones,
                    Array1::from_vec(vec![speaker_id]),
                    tones,
                    lang_ids,
                    style_vector.clone(),
                    options.sdp_ratio,
                    options.length_scale,
                    0.677,
                    0.8,
                )?;
                audios.push(audio.clone());
                if i != texts.len() - 1 {
                    audios.push(Array3::zeros((1, 1, settings.sampling_rate as usize / 2)));
                }
            }
            concatenate(
                Axis(2),
                &audios.iter().map(|x| x.view()).collect::<Vec<_>>(),
            )?
        } else {
            let (bert_ori, phones, tones, lang_ids) = self.parse_text(text)?;

            let vits2 = self
                .find_model(ident)?
                .vits2
                .as_mut()
                .ok_or(Error::ModelNotFoundError(ident.into().to_string()))?;
            model::synthesize_aivmx(
                vits2, settings,
                bert_ori.to_owned(),
                phones,
                Array1::from_vec(vec![speaker_id]),
                tones,
                lang_ids,
                style_vector,
                options.sdp_ratio,
                options.length_scale,
                0.677,
                0.8,
            )?
        };
        tts_util::array_to_vec_at_rate(audio_array, settings.sampling_rate)
    }

    /// Acoustic validation bridge: input phone/tone/language IDs and word2ph are already
    /// in the model's post-blank-insertion space. Does not run the Japanese frontend.
    pub fn synthesize_prepared<I: Into<TTSIdent> + Copy>(
        &mut self, ident: I, ids: Vec<i64>, attn: Vec<i64>, word2ph: Vec<usize>,
        phones: Vec<i64>, tones: Vec<i64>, lang: Vec<i64>,
    ) -> Result<Vec<u8>> {
        self.synthesize_prepared_at_length(ident, ids, attn, word2ph, phones, tones, lang, 1.0)
    }

    /// Synthesizes prepared input with an acoustic length scale, not a speed multiplier.
    pub fn synthesize_prepared_at_length<I: Into<TTSIdent> + Copy>(
        &mut self, ident: I, ids: Vec<i64>, attn: Vec<i64>, word2ph: Vec<usize>,
        phones: Vec<i64>, tones: Vec<i64>, lang: Vec<i64>, length_scale: f32,
    ) -> Result<Vec<u8>> {
        self.synthesize_prepared_at_controls(ident, ids, attn, word2ph, phones, tones, lang, length_scale, 0.2)
    }

    /// Use the same prepared acoustic input with an explicit duration predictor mix.
    pub fn synthesize_prepared_at_controls<I: Into<TTSIdent> + Copy>(
        &mut self, ident: I, ids: Vec<i64>, attn: Vec<i64>, word2ph: Vec<usize>,
        phones: Vec<i64>, tones: Vec<i64>, lang: Vec<i64>, length_scale: f32, sdp_ratio: f32,
    ) -> Result<Vec<u8>> {
        self.synthesize_prepared_for_voice(ident, ids, attn, word2ph, phones, tones, lang,
            0, 0, length_scale, sdp_ratio)
    }

    /// Infer using the selected model-local speaker and style for prepared Japanese input.
    pub fn synthesize_prepared_for_voice<I: Into<TTSIdent> + Copy>(
        &mut self, ident: I, ids: Vec<i64>, attn: Vec<i64>, word2ph: Vec<usize>,
        phones: Vec<i64>, tones: Vec<i64>, lang: Vec<i64>, speaker_id: i64, style_id: i32,
        length_scale: f32, sdp_ratio: f32,
    ) -> Result<Vec<u8>> {
        let options = SynthesizeOptions {
            length_scale, sdp_ratio, style_weight: 1.0, split_sentences: false,
        };
        self.synthesize_prepared_for_voice_with_options(
            ident, ids, attn, word2ph, phones, tones, lang, speaker_id, style_id, options,
        )
    }

    /// Apply the selected model's style weight before prepared inference.
    pub fn synthesize_prepared_for_voice_with_options<I: Into<TTSIdent> + Copy>(
        &mut self, ident: I, ids: Vec<i64>, attn: Vec<i64>, word2ph: Vec<usize>,
        phones: Vec<i64>, tones: Vec<i64>, lang: Vec<i64>, speaker_id: i64, style_id: i32,
        options: SynthesizeOptions,
    ) -> Result<Vec<u8>> {
        let SynthesizeOptions { length_scale, sdp_ratio, style_weight, .. } = options;
        if !style_weight.is_finite() {
            return Err(Error::ValueError("style_weight must be finite".into()));
        }
        if speaker_id < 0 {
            return Err(Error::ValueError("speaker_id must be nonnegative".into()));
        }
        if !sdp_ratio.is_finite() || !(0.0..=1.0).contains(&sdp_ratio) {
            return Err(Error::ValueError("sdp_ratio must be finite and in 0..=1".into()));
        }
        if !length_scale.is_finite() || length_scale <= 0.0 || length_scale > 10.0 {
            return Err(Error::ValueError("length_scale must be finite, positive, and at most 10".into()));
        }
        let n = phones.len();
        if !(1..=4096).contains(&n) || !(2..=1024).contains(&ids.len())
            || ids.len() != attn.len() || attn.iter().any(|&a| a != 1)
            || ids.iter().any(|&i| i < 0) || word2ph.len() != ids.len()
            || word2ph.iter().any(|&v| v > n) || word2ph.iter().sum::<usize>() != n
            || tones.len() != n || lang.len() != n
            || phones.iter().chain(&tones).chain(&lang).any(|&i| i < 0) {
            return Err(Error::ValueError("malformed prepared JP-Extra input".into()));
        }
        self.find_and_load_model(ident)?;
        let settings = self.find_model(ident)?.settings;
        let style = self.get_style_vector(ident, style_id, style_weight)?;
        let features = self.prepared_bert_features(ids, attn)?;
        let mut bert = Array2::zeros((1024, n));
        let mut col = 0;
        for (i, repeats) in word2ph.into_iter().enumerate() {
            let row = features.row(i);
            for _ in 0..repeats {
                bert.column_mut(col).assign(&row);
                col += 1;
            }
        }
        let vits2 = self.find_model(ident)?.vits2.as_mut()
            .ok_or(Error::ModelNotFoundError(ident.into().to_string()))?;
        let audio = model::synthesize_aivmx(vits2, settings, bert, phones.into(), Array1::from_vec(vec![speaker_id]),
            tones.into(), lang.into(), style, sdp_ratio, length_scale, 0.6, 0.8)?;
        tts_util::array_to_vec_at_rate(audio, settings.sampling_rate)
    }

    fn prepared_bert_features(&mut self, ids: Vec<i64>, attention: Vec<i64>) -> Result<&Array2<f32>> {
        let cached = &mut self.last_prepared_bert;
        if cached.as_ref().is_none_or(|entry| entry.ids != ids || entry.attention != attention) {
            let features = crate::bert::predict(&mut self.bert, ids.clone(), attention.clone())?;
            if features.shape() != [ids.len(), 1024] {
                return Err(Error::ValueError("unexpected BERT shape".into()));
            }
            *cached = Some(PreparedBert { ids, attention, features });
        }
        Ok(&cached.as_ref().expect("prepared features are present").features)
    }

    pub fn easy_synthesize_neo<I: Into<TTSIdent> + Copy>(
        &mut self,
        ident: I,
        text: &str,
        given_tones: Option<Vec<i32>>,
        style_id: i32,
        speaker_id: i64,
        options: SynthesizeOptions,
    ) -> Result<Vec<u8>> {
        self.find_and_load_model(ident)?;
        let settings = self.find_model(ident)?.settings;
        let style_vector = self.get_style_vector(ident, style_id, options.style_weight)?;
        let audio_array = if options.split_sentences {
            let texts: Vec<&str> = text.split('\n').collect();
            let mut audios = vec![];
            for (i, t) in texts.iter().enumerate() {
                if t.is_empty() {
                    continue;
                }
                let (bert_ori, phones, tones, lang_ids) =
                    self.parse_text_neo(t.to_string(), given_tones.clone())?;

                let vits2 = self
                    .find_model(ident)?
                    .vits2
                    .as_mut()
                    .ok_or(Error::ModelNotFoundError(ident.into().to_string()))?;
                let audio = model::synthesize_aivmx(
                    vits2, settings,
                    bert_ori.to_owned(),
                    phones,
                    Array1::from_vec(vec![speaker_id]),
                    tones,
                    lang_ids,
                    style_vector.clone(),
                    options.sdp_ratio,
                    options.length_scale,
                    0.677,
                    0.8,
                )?;
                audios.push(audio.clone());
                if i != texts.len() - 1 {
                    audios.push(Array3::zeros((1, 1, settings.sampling_rate as usize / 2)));
                }
            }
            concatenate(
                Axis(2),
                &audios.iter().map(|x| x.view()).collect::<Vec<_>>(),
            )?
        } else {
            let (bert_ori, phones, tones, lang_ids) = self.parse_text(text)?;

            let vits2 = self
                .find_model(ident)?
                .vits2
                .as_mut()
                .ok_or(Error::ModelNotFoundError(ident.into().to_string()))?;
            model::synthesize_aivmx(
                vits2, settings,
                bert_ori.to_owned(),
                phones,
                Array1::from_vec(vec![speaker_id]),
                tones,
                lang_ids,
                style_vector,
                options.sdp_ratio,
                options.length_scale,
                0.677,
                0.8,
            )?
        };
        tts_util::array_to_vec_at_rate(audio_array, settings.sampling_rate)
    }
}

/// Synthesize options
///
/// # Fields
/// - `sdp_ratio`: SDP ratio
/// - `length_scale`: Length scale
/// - `style_weight`: Style weight
/// - `split_sentences`: Split sentences
pub struct SynthesizeOptions {
    pub sdp_ratio: f32,
    pub length_scale: f32,
    pub style_weight: f32,
    pub split_sentences: bool,
}

impl Default for SynthesizeOptions {
    fn default() -> Self {
        SynthesizeOptions {
            sdp_ratio: 0.0,
            length_scale: 1.0,
            style_weight: 1.0,
            split_sentences: true,
        }
    }
}
