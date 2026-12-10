//! Local tsqyomi v6 inference only. Tokenization, target discovery, dictionary
//! overrides, Aivis/OpenJTalk alignment and accent modification are upstream.
//! Only open an externally vetted local model from a trusted installation.

use ort::session::Session;
use ort::value::TensorRef;
use std::io::{Error, ErrorKind};
use std::path::Path;

pub const MAX_SEQUENCE: usize = 256;
pub const V6_CLASSES: usize = 631;
const V6_VOCAB: i64 = 102_400;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn invalid(message: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

/// Inputs for one unpadded sentence; each flattened row in target_mask
/// has one Boolean per token in input_ids.
pub struct PreparedTargets<'a> {
    pub input_ids: &'a [i64],
    pub target_mask: &'a [bool],
    pub eligible_classes: &'a [Vec<usize>],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadingChoice {
    pub class_id: usize,
    /// Raw logit, not a calibrated probability.
    pub logit: f32,
    pub runner_up: Option<f32>,
}

fn check(prepared: &PreparedTargets<'_>) -> Result<()> {
    let seq = prepared.input_ids.len();
    let targets = prepared.eligible_classes.len();
    if !(2..=MAX_SEQUENCE).contains(&seq) || targets > MAX_SEQUENCE {
        return Err(invalid("unsupported tsqyomi sequence or target count").into());
    }
    if prepared.input_ids.first() != Some(&6)
        || prepared.input_ids.last() != Some(&4)
        || prepared.input_ids.iter().any(|&id| !(0..V6_VOCAB).contains(&id))
    {
        return Err(invalid("invalid token id or missing v6 boundary tokens").into());
    }
    if prepared.target_mask.len() != targets * seq {
        return Err(invalid("target_mask must contain T × S booleans").into());
    }
    for row in prepared.target_mask.chunks_exact(seq) {
        if row[0] || row[seq - 1] || !row[1..seq - 1].iter().any(|&set| set) {
            return Err(invalid("target_mask may only select actual content tokens").into());
        }
    }
    for classes in prepared.eligible_classes {
        if classes.is_empty() || classes.len() > V6_CLASSES
            || classes.iter().any(|&class| class >= V6_CLASSES)
        {
            return Err(invalid("invalid tsqyomi eligible class list").into());
        }
    }
    Ok(())
}

fn choose(
    shape: &[i64],
    logits: &[f32],
    eligible: &[Vec<usize>],
) -> Result<Vec<ReadingChoice>> {
    if shape != [1, eligible.len() as i64, V6_CLASSES as i64]
        || logits.len() != eligible.len() * V6_CLASSES
    {
        return Err(invalid("unexpected tsqyomi v6 logits shape").into());
    }
    logits.chunks_exact(V6_CLASSES).zip(eligible).map(|(row, ids)| {
        let mut best = None::<ReadingChoice>;
        for &class_id in ids {
            let logit = *row.get(class_id).ok_or_else(|| invalid("out-of-range reading class"))?;
            if !logit.is_finite() {
                return Err(invalid("non-finite eligible tsqyomi logit").into());
            }
            // Preserve upstream candidate order on equal scores.
            if best.is_none_or(|old| logit > old.logit) {
                best = Some(ReadingChoice { class_id, logit, runner_up: best.map(|old|old.logit) });
            } else if best.is_some_and(|old|old.runner_up.is_none_or(|next|logit>next)) {
                best.as_mut().unwrap().runner_up=Some(logit);
            }
        }
        best.ok_or_else(|| invalid("missing eligible tsqyomi class").into())
    }).collect()
}

pub struct NativeTsqyomi {
    session: Session,
}

impl NativeTsqyomi {
    pub fn open(model: &Path, intra_threads: usize) -> Result<Self> {
        if !(1..=64).contains(&intra_threads) || !model.is_file() {
            return Err(invalid("tsqyomi requires a local ONNX file and 1–64 threads").into());
        }
        let provider = ort::execution_providers::CPUExecutionProvider::default().build();
        let session = Session::builder()?
            .with_execution_providers([provider])?
            .with_parallel_execution(false)?
            .with_intra_threads(intra_threads)?
            .commit_from_file(model)?;
        Ok(Self { session })
    }

    pub fn predict(&mut self, prepared: &PreparedTargets<'_>) -> Result<Vec<ReadingChoice>> {
        check(prepared)?;
        let seq = prepared.input_ids.len();
        let targets = prepared.eligible_classes.len();
        if targets == 0 {
            return Ok(Vec::new());
        }
        let attention = vec![1i64; seq];
        let outputs = self.session.run(ort::inputs! {
            "input_ids" => TensorRef::from_array_view(
                (vec![1, seq as i64], prepared.input_ids),
            )?,
            "attention_mask" => TensorRef::from_array_view(
                (vec![1, seq as i64], &attention[..]),
            )?,
            "target_mask" => TensorRef::from_array_view(
                (vec![1, targets as i64, seq as i64], prepared.target_mask),
            )?,
        })?;
        let (shape, logits) = outputs.get("reading_class_logits")
            .ok_or_else(|| invalid("tsqyomi output reading_class_logits absent"))?
            .try_extract_tensor::<f32>()?;
        choose(shape, logits, prepared.eligible_classes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_prepared_contract_before_ort() {
        let valid_classes = [vec![0, 630]];
        let out_of_range = [vec![631]];
        let single_class = [vec![0]];
        let mut input = PreparedTargets {
            input_ids: &[6, 42, 4],
            target_mask: &[false, true, false],
            eligible_classes: &valid_classes,
        };
        check(&input).unwrap();
        input.target_mask = &[true, true, false];
        assert!(check(&input).is_err());
        input.target_mask = &[false, false, false];
        assert!(check(&input).is_err());
        input.target_mask = &[false, true];
        assert!(check(&input).is_err());
        input.target_mask = &[false, true, false];
        input.eligible_classes = &out_of_range;
        assert!(check(&input).is_err());
        input.eligible_classes = &single_class;
        input.input_ids = &[6, 42, 5];
        assert!(check(&input).is_err());
        let mut oversized = vec![42; MAX_SEQUENCE + 1];
        oversized[0] = 6;
        oversized[MAX_SEQUENCE] = 4;
        input.input_ids = &oversized;
        assert!(check(&input).is_err());
    }

    #[test]
    fn picks_only_eligible_class_per_target_and_keeps_first_tie() {
        let mut logits = vec![0.0; 2 * V6_CLASSES];
        logits[0] = 999.0; // ineligible
        logits[5] = -1.0;
        logits[6] = -1.0;
        logits[V6_CLASSES + 1] = 3.0;
        let eligible = [vec![6, 5], vec![2, 1]];
        let shape = [1, 2, V6_CLASSES as i64];
        let best = choose(&shape, &logits, &eligible).unwrap();
        assert_eq!(best, [
            ReadingChoice { class_id: 6, logit: -1.0, runner_up: Some(-1.0) },
            ReadingChoice { class_id: 1, logit: 3.0, runner_up: Some(0.0) },
        ]);
        assert!(choose(&[1, 1, V6_CLASSES as i64], &logits, &eligible).is_err());
        assert!(choose(&shape, &logits[1..], &eligible).is_err());
        logits[5] = f32::NAN;
        assert!(choose(&shape, &logits, &eligible).is_err());
    }

    #[test]
    #[ignore = "requires local trusted tsqyomi v6 model and ORT_DYLIB_PATH"]
    fn local_v6_matches_python_ort_fixture() {
        let model = std::env::var_os("AIVIS_TSQYOMI_V6_MODEL").unwrap();
        let mut native = NativeTsqyomi::open(Path::new(&model), 1).unwrap();
        // V6 tokenizer content IDs for 人気のある店, with metadata BOS/EOS.
        // Artificial masks and candidates isolate ONNX parity, not pronunciation.
        let actual = native.predict(&PreparedTargets {
            input_ids: &[6, 32136, 916, 4],
            target_mask: &[false, true, false, false, false, false, true, false],
            eligible_classes: &[vec![0, 5, 630], vec![5, 630]],
        }).unwrap();
        // Python ONNX Runtime CPU produced shape [1, 2, 631].
        assert_eq!([actual[0].class_id, actual[1].class_id], [0, 5]);
        assert!((actual[0].logit - 1.8165154).abs() < 1e-4, "{actual:?}");
        assert!((actual[1].logit - 0.5624292).abs() < 1e-4, "{actual:?}");
    }
}

pub mod frontend;

pub mod surface;

pub mod lattice;

pub mod joint;
