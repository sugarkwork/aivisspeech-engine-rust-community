//! AivisSpeech 1.3.1 preset storage and query projection.
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, path::Path};

fn one() -> f64 {
    1.0
}

#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct Preset {
    pub id: i64,
    name: String,
    speaker_uuid: String,
    pub style_id: i64,
    #[serde(flatten)]
    pub controls: Controls,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Controls {
    speed_scale: f64,
    intonation_scale: f64,
    #[serde(default = "one")]
    tempo_dynamics_scale: f64,
    pitch_scale: f64,
    volume_scale: f64,
    pre_phoneme_length: f64,
    post_phoneme_length: f64,
    pause_length: Option<f64>,
    #[serde(default = "one")]
    pause_length_scale: f64,
}

impl Controls {
    pub fn valid(&self) -> bool {
        self.speed_scale.is_finite()
            && self.speed_scale > 0.0
            && [self.intonation_scale, self.tempo_dynamics_scale, self.pitch_scale]
                .into_iter()
                .all(f64::is_finite)
            && [
                self.volume_scale,
                self.pre_phoneme_length,
                self.post_phoneme_length,
                self.pause_length.unwrap_or(0.0),
                self.pause_length_scale,
            ]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.0)
    }

    pub fn project(&self, query: &mut serde_json::Value) -> Option<()> {
        let fields = serde_json::to_value(self).ok()?;
        let target = query.as_object_mut()?;
        target.extend(fields.as_object()?.clone());
        target.insert("outputStereo".into(), false.into());
        Some(())
    }
}

pub(crate) fn parse(bytes: &[u8]) -> Result<Vec<Preset>, &'static str> {
    let rows: Vec<Preset> = serde_yaml_ng::from_slice(bytes).map_err(|_| "invalid preset YAML")?;
    let mut ids = HashSet::new();
    if rows.iter().any(|p| !ids.insert(p.id) || !p.controls.valid()) {
        return Err("duplicate preset id or invalid controls");
    }
    Ok(rows)
}

pub(crate) fn load(path: &Path) -> Result<Vec<Preset>, &'static str> {
    match crate::local_api::profile_read(path).map_err(|_| "cannot read presets")? {
        Some(bytes) => parse(&bytes),
        None => Ok(Vec::new()),
    }
}

pub(crate) fn save(path: &Path, presets: &[Preset]) -> Result<(), &'static str> {
    let yaml = serde_yaml_ng::to_string(presets).map_err(|_| "cannot serialize presets")?;
    crate::local_api::profile_write(path, yaml.as_bytes()).map_err(|_| "cannot save presets")
}
