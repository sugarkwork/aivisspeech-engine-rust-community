use crate::error::Result;
use ndarray::{array, s, Array1, Array2, Array3, Axis, Ix3};
use ort::session::{builder::GraphOptimizationLevel, Session};

#[allow(clippy::vec_init_then_push, unused_variables)]
pub fn load_model<P: AsRef<[u8]>>(model_file: P, bert: bool) -> Result<Session> {
    let mut exp = Vec::new();
    #[cfg(feature = "tensorrt")]
    {
        if bert {
            exp.push(
                ort::execution_providers::TensorRTExecutionProvider::default()
                    .with_fp16(true)
                    .with_profile_min_shapes("input_ids:1x1,attention_mask:1x1")
                    .with_profile_max_shapes("input_ids:1x100,attention_mask:1x100")
                    .with_profile_opt_shapes("input_ids:1x25,attention_mask:1x25")
                    .build(),
            );
        }
    }
    let device = std::env::var("AIVIS_RS_DEVICE").unwrap_or_else(|_| "cpu".into());
    match device.as_str() {
        "cpu" => {}
        #[cfg(feature = "cuda")]
        "cuda" => {
            use ort::ep::{cuda::ConvAlgorithmSearch, ArenaExtendStrategy};
            exp.push(ort::ep::CUDA::default()
                .with_device_id(0)
                .with_tf32(cfg!(feature = "cuda_tf32"))
                .with_conv_algorithm_search(ConvAlgorithmSearch::Heuristic)
                .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
                .build()
                .error_on_failure());
        }
        #[cfg(not(feature = "cuda"))]
        "cuda" => return Err(crate::error::Error::ValueError(
            "CUDA requested but this binary was built without the cuda feature".into(),
        )),
        _ => return Err(crate::error::Error::ValueError(
            "AIVIS_RS_DEVICE must be cpu or cuda".into(),
        )),
    }
    #[cfg(feature = "directml")]
    {
        exp.push(ort::execution_providers::DirectMLExecutionProvider::default().build());
    }
    #[cfg(feature = "coreml")]
    {
        exp.push(ort::execution_providers::CoreMLExecutionProvider::default().build());
    }
    let tune = std::env::var("AIVIS_RS_TUNE").unwrap_or_else(|_| "official".to_owned());
    let tuned = matches!(tune.as_str(), "sequential" | "low_memory" | "official");
    let intra = std::env::var("AIVIS_RS_THREADS").ok()
        .and_then(|x| x.parse::<usize>().ok()).filter(|x| (1..=64).contains(x))
        .unwrap_or_else(num_cpus::get_physical);
    let provider = ort::execution_providers::CPUExecutionProvider::default()
        .with_arena_allocator(tune != "low_memory" && !(tune == "official" && bert));
    exp.push(provider.build());
    // Keep the reference CPU graph execution for FP16 BERT and VITS.
    // BERT fusions can change the conditioning tensor and audible output.
    let optimization = if tune == "official" {
        GraphOptimizationLevel::Disable
    } else { GraphOptimizationLevel::Level3 };
    let mut builder = Session::builder()?.with_execution_providers(exp)?
        .with_optimization_level(optimization)?
        .with_intra_threads(intra)?
        .with_parallel_execution(!tuned)?;
    if tuned {
        builder = builder.with_memory_pattern(tune != "low_memory")?;
    } else {
        builder = builder.with_inter_threads(intra)?;
    }
    if let Some(directory) = profile_dir() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let graph = if bert { "bert" } else { "vits" };
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        builder = builder.with_profiling(directory.join(format!("{graph}-{seq}")))?;
    }
    let session = builder.commit_from_memory(model_file.as_ref())?;
    if device == "cuda" {
        eprintln!("aivis_cuda_registered graph={} logical_device=0", if bert { "bert" } else { "vits" });
    }
    Ok(session)
}

fn profile_dir() -> Option<&'static std::path::Path> {
    static DIRECTORY: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    DIRECTORY
        .get_or_init(|| std::env::var_os("AIVIS_RS_ORT_PROFILE_DIR").map(Into::into))
        .as_deref()
}

/// Finish a one-utterance diagnostic immediately, before the server is shut down.
pub(crate) fn finish_probe(session: &mut Session) -> Result<()> {
    if profile_dir().is_some() {
        let file = session.end_profiling()?;
        eprintln!("aivis_ort_profile={file}");
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct SpeechModelConfig {
    pub standard: bool,
    pub add_blank: bool,
    pub sampling_rate: u32,
}

impl Default for SpeechModelConfig {
    fn default() -> Self {
        Self { standard: false, add_blank: true, sampling_rate: 44_100 }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize(
    session: &mut Session,
    bert_ori: Array2<f32>,
    x_tst: Array1<i64>,
    spk_ids: Array1<i64>,
    tones: Array1<i64>,
    lang_ids: Array1<i64>,
    style_vector: Array1<f32>,
    sdp_ratio: f32,
    length_scale: f32,
    noise_scale: f32,
    noise_scale_w: f32,
) -> Result<Array3<f32>> {
    synthesize_aivmx(session, SpeechModelConfig::default(), bert_ori, x_tst, spk_ids,
        tones, lang_ids, style_vector, sdp_ratio, length_scale, noise_scale, noise_scale_w)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn synthesize_aivmx(
    session: &mut Session,
    config: SpeechModelConfig,
    mut bert_ori: Array2<f32>,
    mut x_tst: Array1<i64>,
    mut spk_ids: Array1<i64>,
    mut tones: Array1<i64>,
    mut lang_ids: Array1<i64>,
    style_vector: Array1<f32>,
    sdp_ratio: f32,
    length_scale: f32,
    noise_scale: f32,
    noise_scale_w: f32,
) -> Result<Array3<f32>> {
    if !config.add_blank {
        // Prepared inputs start with a blank and alternate blanks and phones.
        // The same slice restores the unpadded BERT-to-phone alignment.
        x_tst = x_tst.slice(s![1..;2]).to_owned();
        tones = tones.slice(s![1..;2]).to_owned();
        lang_ids = lang_ids.slice(s![1..;2]).to_owned();
        bert_ori = bert_ori.slice(s![.., 1..;2]).to_owned();
    }
    if config.standard {
        let symbol_id = |symbol| crate::norm::SYMBOLS.iter()
            .position(|&value| value == symbol).expect("built-in Japanese phoneme") as i64;
        let (mora_n, onset_n) = (symbol_id("N"), symbol_id("n"));
        x_tst.mapv_inplace(|id| if id == mora_n { onset_n } else { id });
    }
    let bert_ori = bert_ori.insert_axis(Axis(0));
    let bert_ori = bert_ori.as_standard_layout();
    let bert = ort::value::TensorRef::from_array_view(&bert_ori)?;
    let mut x_tst_lengths = array![x_tst.shape()[0] as i64];
    let x_tst_lengths = ort::value::TensorRef::from_array_view(&mut x_tst_lengths)?;
    let mut x_tst = x_tst.insert_axis(Axis(0));
    let x_tst = ort::value::TensorRef::from_array_view(&mut x_tst)?;
    let mut lang_ids = lang_ids.insert_axis(Axis(0));
    let lang_ids = ort::value::TensorRef::from_array_view(&mut lang_ids)?;
    let mut tones = tones.insert_axis(Axis(0));
    let tones = ort::value::TensorRef::from_array_view(&mut tones)?;
    let mut style_vector = style_vector.insert_axis(Axis(0));
    let style_vector = ort::value::TensorRef::from_array_view(&mut style_vector)?;
    let sid = ort::value::TensorRef::from_array_view(&mut spk_ids)?;
    let scalar_shape: &[i64] = if config.standard { &[] } else { &[1] };
    let sdp_ratio = vec![sdp_ratio];
    let sdp_ratio = ort::value::TensorRef::from_array_view((scalar_shape, sdp_ratio.as_slice()))?;
    let length_scale = vec![length_scale];
    let length_scale =
        ort::value::TensorRef::from_array_view((scalar_shape, length_scale.as_slice()))?;
    let noise_scale = vec![noise_scale];
    let noise_scale =
        ort::value::TensorRef::from_array_view((scalar_shape, noise_scale.as_slice()))?;
    let noise_scale_w = vec![noise_scale_w];
    let noise_scale_w =
        ort::value::TensorRef::from_array_view((scalar_shape, noise_scale_w.as_slice()))?;
    let outputs = if config.standard {
        // The official standard exporter orders the three language BERT tensors
        // ZH, JP, EN. AivisSpeech supplies Japanese conditioning and two zeros.
        let empty = Array3::<f32>::zeros(bert_ori.raw_dim());
        let zh = ort::value::TensorRef::from_array_view(&empty)?;
        let en = ort::value::TensorRef::from_array_view(&empty)?;
        session.run(ort::inputs![x_tst, x_tst_lengths, sid, tones, lang_ids,
            zh, bert, en, style_vector, length_scale, sdp_ratio, noise_scale, noise_scale_w])?
    } else {
        session.run(ort::inputs! {
        "x_tst" =>  x_tst,
        "x_tst_lengths" => x_tst_lengths,
        "sid" => sid,
        "tones" => tones,
        "language" => lang_ids,
        "bert" => bert,
        "style_vec" => style_vector,
        "sdp_ratio" => sdp_ratio,
        "length_scale" => length_scale,
        "noise_scale" => noise_scale,
        "noise_scale_w" => noise_scale_w,
        })?
    };
    let audio_array = if config.standard { &outputs[0] } else { &outputs["output"] }
        .try_extract_array::<f32>()?
        .into_dimensionality::<Ix3>()?
        .to_owned();
    drop(outputs);
    finish_probe(session)?;
    Ok(audio_array)
}
