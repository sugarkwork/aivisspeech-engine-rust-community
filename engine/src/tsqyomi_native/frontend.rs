//! Native tokenization/window adapter for the official v6 reading model.
//! Targets are still supplied by the linguistic frontend, not guessed here.
use super::{NativeTsqyomi, PreparedTargets, ReadingChoice, Result, MAX_SEQUENCE, V6_CLASSES, invalid};
use serde::Deserialize;
use std::{collections::HashMap, fs, path::Path};
use tokenizers::Tokenizer;

#[derive(Deserialize)]
struct Metadata {
    model_max_length: usize,
    #[serde(default)]
    preserve_dictionary_default_pronunciations: Vec<(String,String)>,
    leading_token_id: i64,
    trailing_token_id: i64,
    class_index_by_surface_and_pronunciation: HashMap<String, HashMap<String, usize>>,
}

#[derive(Debug, Deserialize)]
pub struct Target {
    /// Unicode scalar offsets (half open), matching Python str indexing.
    pub char_span: [usize; 2],
    pub surface: String,
    pub pronunciations: Vec<String>,
}

pub struct Frontend {
    tokenizer: Tokenizer,
    metadata: Metadata,
    surfaces: super::surface::SurfaceIndex,
}

pub struct Window {
    pub input_ids: Vec<i64>,
    pub masks: Vec<bool>,
    pub classes: Vec<Vec<usize>>,
    order: Vec<usize>,
}

pub(super) fn canonical(pronunciation: &str) -> String {
    pronunciation.chars().map(|c| match c {
        '\u{30c5}' => '\u{30ba}', '\u{30c2}' => '\u{30b8}', '\u{30f2}' => '\u{30aa}', c => c,
    }).collect()
}

enum Preparation {
    Ready(Window),
    Split,
}

impl Frontend {
    pub fn open(folder: &Path) -> Result<Self> {
        let metadata: Metadata = serde_json::from_slice(&fs::read(folder.join("metadata.json"))?)?;
        if metadata.model_max_length != MAX_SEQUENCE || metadata.leading_token_id != 6
            || metadata.trailing_token_id != 4
            || metadata.class_index_by_surface_and_pronunciation.values()
                .flat_map(|v| v.values()).any(|&v| v >= V6_CLASSES) {
            return Err(invalid("unsupported tsqyomi v6 metadata").into());
        }
        let tokenizer = Tokenizer::from_file(folder.join("tokenizer.json"))?;
        let surfaces = super::surface::SurfaceIndex::new(
            metadata.class_index_by_surface_and_pronunciation.keys().cloned()
        ).ok_or_else(|| invalid("empty metadata surface"))?;
        Ok(Self { tokenizer, metadata, surfaces })
    }

    pub fn surface_spans(&self, normalized: &str) -> Vec<[usize;2]> {
        self.surfaces.find(normalized)
    }

    pub(super) fn reading_class(&self, surface:&str, reading:&str)->Option<usize> {
        self.metadata.class_index_by_surface_and_pronunciation.get(surface)?.get(&canonical(reading)).copied()
    }

    pub(super) fn preserve(&self, surface:&str, reading:&str)->bool {
        self.metadata.preserve_dictionary_default_pronunciations.iter().any(|(s,r)|s==surface && r==reading)
    }

    fn prepare(&self, text: &str, targets: &[Target]) -> Result<Preparation> {
        let mut order: Vec<usize> = (0..targets.len()).collect();
        order.sort_by_key(|&i| targets[i].char_span);
        let mut chars: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        chars.push(text.len());
        let mut cuts = vec![0, text.len()];
        let mut spans = Vec::new();
        let mut classes = Vec::new();
        let mut previous_end = 0;
        for &i in &order {
            let target = &targets[i];
            let [start, end] = target.char_span;
            if start >= end || start < previous_end || end >= chars.len() {
                return Err(invalid("invalid or overlapping target spans").into());
            }
            previous_end = end;
            let [start, end] = [chars[start], chars[end]];
            if text[start..end] != target.surface {
                return Err(invalid("target span does not match surface").into());
            }
            if target.pronunciations.is_empty() || target.pronunciations.len() > V6_CLASSES {
                return Err(invalid("invalid pronunciation list").into());
            }
            let lookup = self.metadata.class_index_by_surface_and_pronunciation.get(&target.surface)
                .ok_or_else(|| invalid("no metadata classes for target surface"))?;
            classes.push(target.pronunciations.iter().map(|pron|
                lookup.get(&canonical(pron)).copied().ok_or_else(|| invalid("unknown candidate pronunciation"))
            ).collect::<std::io::Result<Vec<_>>>()?);
            cuts.extend([start, end]);
            spans.push((start, end));
        }
        cuts.sort_unstable();
        cuts.dedup();
        let mut content = Vec::new();
        let mut offsets = Vec::new();
        for pair in cuts.windows(2) {
            let [start, end] = [pair[0], pair[1]];
            let enc = self.tokenizer.encode(&text[start..end], false)?;
            content.extend(enc.get_ids().iter().map(|&id| i64::from(id)));
            offsets.extend(enc.get_offsets().iter().map(|&(l,r)| (l+start, r+start)));
        }
        let positions = spans.into_iter().map(|(l,r)| {
            let ids: Vec<_> = offsets.iter().enumerate()
                .filter_map(|(i,&(a,b))| (a < r && b > l).then_some(i)).collect();
            if ids.is_empty() { return Err(invalid("tokenizer did not preserve target span")); }
            Ok(ids)
        }).collect::<std::io::Result<Vec<_>>>()?;
        let required_start = positions.iter().map(|row| row[0]).min().ok_or_else(|| invalid("no targets"))?;
        let required_end = positions.iter().map(|row| row[row.len()-1]+1).max().unwrap();
        let capacity = MAX_SEQUENCE-2;
        let extent = required_end-required_start;
        if extent > capacity { return Ok(Preparation::Split); }
        let start = required_start.saturating_sub((capacity-extent)/2)
            .min(content.len().saturating_sub(capacity));
        let end = content.len().min(start+capacity);
        let mut input_ids = vec![6];
        input_ids.extend_from_slice(&content[start..end]);
        input_ids.push(4);
        let seq = input_ids.len();
        let mut masks = vec![false; positions.len()*seq];
        for (row, ids) in positions.into_iter().enumerate() {
            for pos in ids {
                if pos < start || pos >= end { return Err(invalid("truncated target span").into()); }
                masks[row*seq+pos-start+1] = true;
            }
        }
        Ok(Preparation::Ready(Window { input_ids, masks, classes, order }))
    }

    pub fn predict(&self, native: &mut NativeTsqyomi, text: &str, targets: &[Target]) -> Result<Vec<ReadingChoice>> {
        if text.len() > 65_536 || targets.len() > 256 { return Err(invalid("tsqyomi text or target count exceeds local limit").into()); }
        if targets.is_empty() { return Ok(Vec::new()); }
        match self.prepare(text, targets)? {
            Preparation::Split if targets.len() > 1 => {
                let (left, right) = targets.split_at(targets.len()/2);
                let mut results = self.predict(native, text, left)?;
                results.extend(self.predict(native, text, right)?);
                Ok(results)
            },
            Preparation::Split => Err(invalid("one target exceeds tsqyomi input window").into()),
            Preparation::Ready(w) => {
                let picks = native.predict(&PreparedTargets { input_ids: &w.input_ids,
                    target_mask: &w.masks, eligible_classes: &w.classes })?;
                let mut ordered = picks.clone();
                for (input_idx, pick) in w.order.into_iter().zip(picks) { ordered[input_idx] = pick; }
                Ok(ordered)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Deserialize)]
    struct Fixture {
        text: String,
        targets: Vec<Target>,
        inputs: Vec<(Vec<i64>, Vec<bool>)>,
        expected: Vec<String>,
    }

    #[test]
    #[ignore = "requires the local official fixture, ORT DLL, and trusted tsqyomi v6 assets"]
    fn official_v6_tokenization_window_and_readings() {
        let model = std::env::var_os("AIVIS_TSQYOMI_V6_MODEL").unwrap();
        let path = Path::new(&model);
        let frontend = Frontend::open(path.parent().unwrap()).unwrap();
        let mut native = NativeTsqyomi::open(path, 1).unwrap();
        let fixtures: Vec<Fixture> = serde_json::from_slice(&fs::read(
            std::env::var_os("AIVIS_TSQYOMI_FIXTURE").unwrap()).unwrap()).unwrap();
        assert!(fixtures.len() >= 5);
        for fixture in fixtures {
            match frontend.prepare(&fixture.text, &fixture.targets).unwrap() {
                Preparation::Ready(w) => {
                    assert_eq!(fixture.inputs.len(), 1);
                    assert_eq!((&w.input_ids, &w.masks), (&fixture.inputs[0].0, &fixture.inputs[0].1));
                },
                Preparation::Split => assert!(fixture.inputs.len() > 1),
            }
            let predictions = frontend.predict(&mut native, &fixture.text, &fixture.targets).unwrap();
            let pronunciations: Vec<_> = predictions.iter().zip(&fixture.targets)
                .map(|(choice, target)| {
                    let classes = &frontend.metadata.class_index_by_surface_and_pronunciation[&target.surface];
                    target.pronunciations.iter().find(|v| classes[&canonical(v)] == choice.class_id).unwrap().clone()
                }).collect();
            assert_eq!(pronunciations, fixture.expected, "{}", fixture.text);
        }
    }
}