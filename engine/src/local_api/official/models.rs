use super::{HashMap, Http, Reply, Request, State, Value, detail, internal, json, params, success, writable};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

mod lifecycle;
use lifecycle::{Lifecycle, Stamp};

const MODEL_MAX: u64 = crate::aivmx_storage::MAX_BYTES;
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

struct Model {
    key: String,
    path: PathBuf,
    size: u64,
    manifest: Value,
    speakers: Vec<Value>,
    styles: BTreeMap<i64, crate::aivmx_metadata::StyleSlot>,
    stamp: Option<Stamp>,
}

pub(in crate::local_api) struct Models {
    directory: Option<PathBuf>,
    primary: Option<String>,
    rows: BTreeMap<String, Model>,
    lifecycle: Option<Lifecycle>,
}

fn uuid(value: &str) -> bool {
    value.len() == 36 && value.bytes().enumerate().all(|(i, b)| match i {
        8 | 13 | 18 | 23 => b == b'-',
        _ => b.is_ascii_hexdigit(),
    })
}

fn no_link(path: &Path) -> std::io::Result<()> {
    let md = fs::symlink_metadata(path)?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if md.file_attributes() & 0x400 != 0 {
            return Err(std::io::Error::other("reparse points are not allowed in the model store"));
        }
    }
    if md.file_type().is_symlink() {
        return Err(std::io::Error::other("links are not allowed in the model store"));
    }
    Ok(())
}

fn validate_directory(path: &Path) -> std::io::Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    for path in absolute.ancestors().filter(|p| p.parent().is_some()) {
        no_link(path)?;
    }
    let canonical = absolute.canonicalize()?;
    if !canonical.is_dir() {
        return Err(std::io::Error::other("expected a directory for managed models"));
    }
    Ok(canonical)
}

fn prepare_directory(path: &Path, create: bool) -> std::io::Result<PathBuf> {
    if create {
        let absolute = std::path::absolute(path)?;
        let ancestors = absolute.ancestors().filter(|p| p.parent().is_some()).collect::<Vec<_>>();
        for directory in ancestors.into_iter().rev() {
            match no_link(directory) {
                Ok(()) => (),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    match fs::create_dir(directory) {
                        Ok(()) => (),
                        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => (),
                        Err(error) => return Err(error),
                    }
                    no_link(directory)?;
                }
                Err(error) => return Err(error),
            }
        }
    }
    validate_directory(path)
}

fn load_file(path: &Path) -> crate::Result<Vec<u8>> {
    no_link(path)?;
    Ok(crate::aivmx_storage::load(path)?)
}

fn invalid_model(error: impl std::fmt::Display) -> Reply {
    detail(422, format!("指定された AIVMX ファイルの形式が正しくありません。({error})"))
}

fn parse_row(bytes: &[u8], path: &Path) -> Http<(String, Model)> {
    crate::aivmx_storage::check_format(bytes).map_err(invalid_model)?;
    let manifest = serde_json::from_slice(
        crate::aivmx_metadata::read_aivmx_manifest(bytes).map_err(|_| invalid_model(
            "Failed to decode AIVM metadata. This file is not an AIVMX (ONNX) file."
        ))?,
    ).map_err(invalid_model)?;
    let catalogue = crate::aivmx_metadata::read_speaker_catalog(bytes).map_err(invalid_model)?;
    row_from_manifest(manifest, path, bytes.len() as u64, catalogue)
}

fn row_from_manifest(manifest: Value, path: &Path, size: u64, catalogue: crate::aivmx_metadata::SpeakerCatalogue) -> Http<(String, Model)> {
    let id = manifest["uuid"].as_str().filter(|s| uuid(s)).ok_or_else(|| invalid_model("invalid model UUID"))?.to_ascii_lowercase();
    let version = manifest["manifest_version"].as_str().ok_or_else(|| invalid_model("missing manifest_version"))?;
    if !matches!(version, "1.0" | "1.0.0") {
        return Err(detail(422, format!("AIVM マニフェストバージョン {version} には対応していません。")));
    }
    let architecture = manifest["model_architecture"].as_str().ok_or_else(|| invalid_model("missing model_architecture"))?;
    if !matches!(architecture, "Style-Bert-VITS2" | "Style-Bert-VITS2 (JP-Extra)") {
        return Err(detail(422, format!("モデルアーキテクチャ \"{architecture}\" には対応していません。")));
    }
    let key = format!("aivmx-{id}");
    Ok((id, Model { key, path: path.to_owned(), size, manifest,
        speakers: catalogue.speakers, styles: catalogue.styles, stamp: None }))
}

impl Models {
    pub(in crate::local_api) fn lifecycle_enabled() -> bool {
        std::env::var("AIVIS_RS_MODEL_LIFECYCLE").as_deref() == Ok("1")
    }

    pub(in crate::local_api) fn open(
        voice: &mut crate::voice_bank::VoiceBank, directory: Option<&Path>, lifecycle: bool,
    ) -> crate::Result<Self> {
        let directory = directory.map(|p| prepare_directory(p, lifecycle)).transpose()?;
        let mut models = Self { directory, primary: None, rows: BTreeMap::new(), lifecycle: None };
        if lifecycle {
            Lifecycle::open(&mut models, voice)?;
            return Ok(models);
        }
        let path = voice.default_path().ok_or("expected primary AIVMX")?;
        let (primary, mut row) = parse_row(&load_file(path)?, path).map_err(|reply| format!("invalid primary AIVMX: {}", String::from_utf8_lossy(&reply.body)))?;
        row.key = "voice".into();
        models.rows.insert(primary.clone(), row);
        models.primary = Some(primary);
        if let Some(path) = models.directory.as_deref() {
            for item in fs::read_dir(path)? {
                let file = item?.path();
                if voice.default_path() == Some(file.as_path()) || !is_aivmx(&file) {
                    continue;
                }
                let (id, row) = parse_row(&load_file(&file)?, &file).map_err(|reply| format!("invalid managed AIVMX: {}", String::from_utf8_lossy(&reply.body)))?;
                if models.rows.len() >= 16 || models.rows.contains_key(&id) || collision(&models.rows, &id, &row) {
                    return Err("duplicate managed AIVMX model or public style ID".into());
                }
                voice.add_managed(&row.key, &row.path);
                models.rows.insert(id, row);
            }
        }
        Ok(models)
    }

    pub(in crate::local_api) fn tick(&mut self, voice: &mut crate::voice_bank::VoiceBank) {
        if let Some(mut lifecycle) = self.lifecycle.take() {
            lifecycle.tick(self, voice);
            self.lifecycle = Some(lifecycle);
        }
    }

    fn is_default(&self, id: &str) -> bool {
        self.lifecycle.as_ref().is_some_and(|state| state.defaults.iter().any(|default| default == id))
    }

    fn ordered(&self) -> Vec<(&str, &Model)> {
        let mut rows: Vec<_> = self.rows.iter().map(|(id, row)| (id.as_str(), row)).collect();
        if let Some(lifecycle) = &self.lifecycle {
            lifecycle.sort_rows(&mut rows);
        }
        rows
    }

    pub(super) fn style(&self, id: i64) -> Option<crate::voice_bank::VoiceStyle<'_>> {
        self.rows.values().find_map(|row| {
            row.styles.get(&id).map(|&slot| crate::voice_bank::VoiceStyle { key: &row.key, slot })
        })
    }

    pub(super) fn ids(&self) -> impl Iterator<Item=i64> + '_ {
        self.rows.values().flat_map(speaker_ids)
    }

    pub(super) fn speakers(&self) -> Vec<&Value> {
        let mut speakers: Vec<_> = self.rows.values().flat_map(|m| &m.speakers).collect();
        speakers.sort_by(|a,b| a["name"].as_str().cmp(&b["name"].as_str()));
        speakers
    }

    pub(super) fn speaker(&self, uuid: &str) -> Http<Option<Value>> {
        for row in self.rows.values() {
            if let Some(speaker) = row.speakers.iter().find(|v| v["speaker_uuid"].as_str() == Some(uuid)) {
                return super::speaker_details(&row.manifest, speaker, &row.styles).map(Some).ok_or_else(internal);
            }
        }
        Ok(None)
    }

    fn locate(&self, id: &str) -> Http<&Model> {
        self.rows.get(id).ok_or_else(|| detail(404, format!("音声合成モデル {id} はインストールされていません。")))
    }

    fn install(
        &mut self, voice: &mut crate::voice_bank::VoiceBank, bytes: &[u8], expected: Option<(&str, &str)>,
    ) -> Http<()> {
        let dir = self.directory.as_ref().ok_or_else(super::mutable_disabled)?;
        validate_directory(dir).map_err(|_| internal())?;
        let (id, mut candidate) = parse_row(bytes, dir)?;
        if let Some((model_id, version)) = expected
            && (id != model_id || candidate.manifest["version"] != version)
        {
            return Err(detail(422, "更新された AIVMX ファイルの UUID またはバージョンが一致しません。"));
        }
        if collision(&self.rows, &id, &candidate) {
            return Err(detail(422, "別のインストール済みモデルとスタイル ID が重複しています。"));
        }
        if let Some(row) = self.rows.get(&id) {
            if row.path.parent() != Some(dir.as_path()) {
                return Err(detail(400, "モデルの保存先は読み取り専用です。"));
            }
            no_link(&row.path).map_err(|_| internal())?;
            if row.stamp.is_some() && Stamp::read(&row.path).ok() != row.stamp {
                return Err(detail(409, "AIVMX ファイルが変更されました。"));
            }
            candidate.path = row.path.clone();
            candidate.key = row.key.clone();
        } else {
            if self.rows.len() >= 16 {
                return Err(detail(422, "インストール済みモデルの上限に達しました。"));
            }
            candidate.path = dir.join(format!("{id}.aivmx"));
            match fs::symlink_metadata(&candidate.path) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                _ => return Err(detail(422, "インストール先のモデルファイルが既に存在します。")),
            }
        }
        write_atomic(dir, &candidate.path, bytes)
            .map_err(|e| detail(500, format!("AIVMX ファイルの書き込みに失敗しました。({e})")))?;
        candidate.stamp = Stamp::read(&candidate.path).ok();
        voice.unload_key(&candidate.key);
        if voice.default_path() == Some(candidate.path.as_path()) && candidate.key != "voice" {
            voice.unload_key("voice");
        }
        if candidate.key != "voice" {
            voice.add_managed(&candidate.key, &candidate.path);
        }
        self.rows.insert(id, candidate);
        Ok(())
    }

    fn remove(&mut self, voice: &mut crate::voice_bank::VoiceBank, id: &str, force: bool) -> Http<()> {
        let model = self.locate(id)?;
        let dir = self.directory.as_ref().ok_or_else(super::mutable_disabled)?;
        if model.path.parent() != Some(dir.as_path()) || (!force && self.is_default(id)) {
            return Err(detail(400, "デフォルトモデルはアンインストールできません。"));
        }
        if !force && self.rows.len() <= 1 {
            return Err(detail(400, "AivisSpeech Engine には必ず 1 つ以上の音声合成モデルがインストールされている必要があります。"));
        }
        validate_directory(dir).map_err(|_| internal())?;
        match Stamp::read(&model.path) {
            Ok(stamp) => {
                if model.stamp.is_some_and(|before| before != stamp) {
                    return Err(detail(409, "AIVMX ファイルが変更されました。"));
                }
                fs::remove_file(&model.path).map_err(|_| internal())?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
            Err(_) => return Err(internal()),
        }
        if voice.default_path() == Some(model.path.as_path()) {
            voice.forget_managed("voice");
        }
        voice.forget_managed(&model.key);
        self.rows.remove(id);
        Ok(())
    }

    fn changed(&mut self, voice: &mut crate::voice_bank::VoiceBank) {
        if let Some(mut lifecycle) = self.lifecycle.take() {
            lifecycle.changed(self, voice);
            self.lifecycle = Some(lifecycle);
        }
    }
}

fn is_aivmx(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("aivmx"))
}

fn write_atomic(dir: &Path, destination: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let temp = dir.join(format!(".model-{}-{}.tmp", std::process::id(), NEXT_FILE.fetch_add(1, Ordering::Relaxed)));
    let mut file = OpenOptions::new().write(true).create_new(true).open(&temp)?;
    let result = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    let result = result.and_then(|()| fs::rename(&temp, destination));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn speaker_ids(row: &Model) -> impl Iterator<Item=i64> + '_ {
    row.styles.keys().copied()
}

fn collision(rows: &BTreeMap<String,Model>, id: &str, model: &Model) -> bool {
    rows.iter().any(|(other, row)| other != id && (
        speaker_ids(row).any(|known| speaker_ids(model).any(|candidate| known == candidate))
        || row.speakers.iter().any(|known| model.speakers.iter().any(|candidate| known["speaker_uuid"] == candidate["speaker_uuid"]))
    ))
}

fn version_key(value: &str) -> Option<([&str; 3], Option<&str>)> {
    fn digits(s: &str) -> bool {
        !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
    }
    fn number(s: &str) -> bool {
        digits(s) && (s.len() == 1 || !s.starts_with('0'))
    }
    fn identifiers(s: &str, pre: bool) -> bool {
        s.split('.').all(|part| !part.is_empty()
            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && (!pre || !digits(part) || number(part)))
    }
    let (value, build) = value.split_once('+').map_or((value, None), |(v, b)| (v, Some(b)));
    let (version, pre) = value.split_once('-').map_or((value, None), |(v, p)| (v, Some(p)));
    let mut parts = version.split('.');
    let out = [parts.next()?, parts.next()?, parts.next()?];
    (parts.next().is_none() && out.iter().all(|&s| number(s))
        && pre.is_none_or(|s| identifiers(s, true)) && build.is_none_or(|s| identifiers(s, false)))
        .then_some((out, pre))
}

fn compare_versions(candidate: &str, installed: &str) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering::{Equal, Greater, Less};
    let (left, left_pre) = version_key(candidate)?;
    let (right, right_pre) = version_key(installed)?;
    let number_order = |a: &str, b: &str| a.len().cmp(&b.len()).then_with(|| a.cmp(b));
    for (a, b) in left.into_iter().zip(right) {
        let order = number_order(a, b);
        if order != Equal {
            return Some(order);
        }
    }
    match (left_pre, right_pre) {
        (None, None) => Some(Equal),
        (None, Some(_)) => Some(Greater),
        (Some(_), None) => Some(Less),
        (Some(left), Some(right)) => {
            let mut left = left.split('.');
            let mut right = right.split('.');
            loop {
                match (left.next(), right.next()) {
                    (None, None) => return Some(Equal),
                    (None, Some(_)) => return Some(Less),
                    (Some(_), None) => return Some(Greater),
                    (Some(a), Some(b)) => {
                        let order = match (a.bytes().all(|b| b.is_ascii_digit()), b.bytes().all(|b| b.is_ascii_digit())) {
                            (true, true) => number_order(a, b),
                            (true, false) => Less,
                            (false, true) => Greater,
                            (false, false) => a.cmp(b),
                        };
                        if order != Equal {
                            return Some(order);
                        }
                    }
                }
            }
        }
    }
}

fn is_newer(candidate: &str, installed: &str) -> bool {
    compare_versions(candidate, installed) == Some(std::cmp::Ordering::Greater)
}

fn latest(id: &str) -> Option<(String, String)> {
    let endpoint = std::env::var("AIVIS_RS_AIVISHUB_API").ok()?;
    let endpoint = endpoint.trim_end_matches('/');
    let detail_url = format!("{endpoint}/aivm-models/{id}");
    let uri = detail_url.parse::<ureq::http::Uri>().ok()?;
    if !matches!(uri.scheme_str(), Some("http" | "https")) || uri.host().is_none() {
        return None;
    }
    let reply = http_download(uri, 1024 * 1024, 4).ok()?;
    let value: Value = serde_json::from_slice(&reply).ok()?;
    let version = value["model_files"].as_array()?.iter()
        .find(|entry| entry["model_type"].as_str().is_some_and(|kind| kind.eq_ignore_ascii_case("AIVMX")))?
        ["version"].as_str()?.to_owned();
    version_key(&version)?;
    Some((version, format!("{detail_url}/download?model_type=AIVMX")))
}

fn metadata(models: &Models, id: &str, model: &Model, voice: &crate::voice_bank::VoiceBank) -> Http<Value> {
    let speakers = model.speakers.iter().map(|speaker| {
        let info = super::speaker_details(&model.manifest, speaker, &model.styles).ok_or_else(internal)?;
        Ok(json!({"speaker": speaker, "speaker_info": info}))
    }).collect::<Http<Vec<_>>>()?;
    let installed = model.manifest["version"].as_str().ok_or_else(internal)?;
    let manual_lookup;
    let found = if let Some(lifecycle) = &models.lifecycle {
        lifecycle.versions.get(id).map(String::as_str)
    } else {
        manual_lookup = latest(id);
        manual_lookup.as_ref().map(|(version, _)| version.as_str())
    };
    let newest = found.unwrap_or(installed);
    Ok(json!({
        "is_loaded":voice.is_loaded(&model.key), "is_update_available":is_newer(newest, installed),
        "is_private_model":found.is_none(), "is_default_model":models.is_default(id), "latest_version":newest,
        "file_path":model.path, "file_size":model.size, "manifest":model.manifest, "speakers":speakers
    }))
}

fn download(url: &str) -> Http<Vec<u8>> {
    let trimmed = url.trim();
    let parsed: ureq::http::Uri = trimmed.parse().map_err(|_| detail(422, format!("Invalid download URL: {url}")))?;
    if !matches!(parsed.scheme_str(), Some("http" | "https")) || parsed.host().is_none()
        || parsed.authority().is_some_and(|a| a.as_str().contains('@'))
        || trimmed.chars().any(char::is_control)
    {
        return Err(detail(422, format!("Invalid download URL: {url}")));
    }
    let parsed = if trimmed.starts_with("https://hub.aivis-project.com/aivm-models/") {
        let id = parsed.path().split('/').nth(2).filter(|id| uuid(id)).ok_or_else(||
            detail(422, format!("Invalid AivisHub URL: {trimmed}")))?;
        format!("https://api.aivis-project.com/v1/aivm-models/{id}/download?model_type=AIVMX")
            .parse().map_err(|_| internal())?
    } else { parsed };
    http_download(parsed, MODEL_MAX, 300)
}

fn http_download(uri: ureq::http::Uri, limit: u64, timeout_seconds: u64) -> Http<Vec<u8>> {
    let config = ureq::Agent::config_builder()
        .http_status_as_error(false).proxy(None)
        .timeout_global(Some(std::time::Duration::from_secs(timeout_seconds))).build();
    let agent: ureq::Agent = config.into();
    let target = uri.to_string();
    let mut response = agent.get(uri).call().map_err(|_| detail(500, "AIVMX ファイルのダウンロードに失敗しました。"))?;
    if !response.status().is_success() {
        let status = response.status();
        let category = if status.is_client_error() { "Client" } else { "Server" };
        return Err(detail(500, format!("AIVMX ファイルのダウンロードに失敗しました。({category} error '{}' for url '{target}'\nFor more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/{})",
            status, status.as_u16())));

    }
    let mut bytes = Vec::new();
    response.body_mut().as_reader().take(limit + 1).read_to_end(&mut bytes)
        .map_err(|_| detail(500, "AIVMX ファイルのダウンロードに失敗しました。"))?;
    if bytes.len() as u64 > limit {
        return Err(detail(413, "Request Entity Too Large"));
    }
    Ok(bytes)
}

fn marker_at(haystack: &[u8], marker: &[u8]) -> Option<usize> {
    haystack.iter().enumerate().find_map(|(i, &b)| (b == marker[0] && haystack[i..].starts_with(marker)).then_some(i))
}

fn parts<'a>(body: &'a [u8], boundary: &str) -> Http<HashMap<String, (bool, &'a [u8])>> {
    if boundary.is_empty() || boundary.len() > 70 || boundary.contains(['\r','\n']) {
        return Err(detail(400, "Missing boundary in multipart."));
    }
    let first = format!("--{boundary}");
    let delimiter = format!("\r\n{first}");
    let invalid = || detail(400, "There was an error parsing the body");
    let mut rest = body.strip_prefix(first.as_bytes()).ok_or_else(invalid)?;
    let mut fields = HashMap::new();
    while !rest.starts_with(b"--") {
        rest = rest.strip_prefix(b"\r\n").ok_or_else(invalid)?;
        let index = marker_at(rest, b"\r\n\r\n").ok_or_else(invalid)?;
        let spec = std::str::from_utf8(&rest[..index]).map_err(|_| invalid())?;
        rest = &rest[index + 4..];
        let index = marker_at(rest, delimiter.as_bytes()).ok_or_else(invalid)?;
        let value = &rest[..index];
        rest = &rest[index + delimiter.len()..];
        let header = spec.split("\r\n").filter_map(|line| line.split_once(':'))
            .find_map(|(name, value)| name.eq_ignore_ascii_case("Content-Disposition").then_some(value))
            .ok_or_else(invalid)?;
        let mut name = None;
        let mut is_file = false;
        for part in header.split(';').skip(1) {
            match part.trim().split_once('=') {
                Some(("name", value)) => name = Some(value.trim_matches('"')),
                Some(("filename", _)) => is_file = true,
                _ => (),
            }
        }
        if let Some(name @ ("file" | "url")) = name {
            fields.insert(name.to_owned(), (is_file, value));
        }
    }
    Ok(fields)
}

fn install_request(req: &mut Request) -> Http<Vec<u8>> {
    let content_type = req.headers().iter().find(|h| h.field.equiv("Content-Type"))
        .map(|h| h.value.as_str().to_owned()).unwrap_or_default();
    let mut content = content_type.split(';').map(str::trim);
    let media = content.next().unwrap_or_default();
    if media.eq_ignore_ascii_case("multipart/form-data") {
        let boundary = content.find_map(|part| part.strip_prefix("boundary="))
            .ok_or_else(|| detail(400, "Missing boundary in multipart."))?.trim_matches('"');
        let body = super::body(req, MODEL_MAX + 64 * 1024)?;
        let fields = parts(&body, boundary)?;
        if let Some((true, bytes)) = fields.get("file") {
            if bytes.len() as u64 > MODEL_MAX {
                return Err(detail(413, "Request Entity Too Large"));
            }
            return Ok(bytes.to_vec());
        }
        if let Some((false, raw_url)) = fields.get("url") {
            let url = std::str::from_utf8(raw_url).map_err(|_| detail(422, "Invalid download URL"))?;
            if !url.is_empty() { return download(url); }
        }
    } else if media.eq_ignore_ascii_case("application/x-www-form-urlencoded") {
        let raw = super::body(req, 64 * 1024)?;
        if let Some(url) = params(&String::from_utf8_lossy(&raw)).get("url").filter(|s| !s.is_empty()) {
            return download(url);
        }
    }
    Err(detail(422, "Either file or url must be provided."))
}

struct OrderedRows<'a>(Vec<(&'a str, Value)>);

impl serde::Serialize for OrderedRows<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(id, row)| (id, row)))
    }
}

pub(super) fn route(op: &str, id: Option<&str>, req: &mut Request, s: &mut State<'_>) -> Http<Reply> {
    let models = &mut s.models;
    if matches!(op, "install" | "uninstall") {
        writable(s.profile)?;
    }
    if op == "install" {
        if models.directory.is_none() { return Err(super::mutable_disabled()); }
        models.install(s.voice, &install_request(req)?, None)?;
        models.changed(s.voice);
        return Ok(success());
    }
    if op == "list" {
        let rows = models.ordered().into_iter().map(|(id, row)| Ok((id, metadata(models, id, row, s.voice)?)))
            .collect::<Http<Vec<_>>>()?;
        return Ok(Reply::json(200, OrderedRows(rows)));
    }
    let id = id.ok_or_else(internal)?;
    let model = models.locate(id)?;
    match op {
        "info" => Ok(Reply::json(200, metadata(models, id, model, s.voice)?)),
        "load" => {
            s.voice.ensure(&model.key).map_err(|_| internal())?;
            Ok(success())
        }
        "unload" => {
            s.voice.unload_key(&model.key);
            Ok(success())
        }
        "update" => {
            let (version, url) = latest(id).filter(|(version, _)| {
                model.manifest["version"].as_str().is_some_and(|installed| is_newer(version, installed))
            }).ok_or_else(|| detail(422, format!("音声合成モデル {id} の新しいアップデートはありません。")))?;
            let dir = models.directory.as_ref().ok_or_else(super::mutable_disabled)?;
            if model.path.parent() != Some(dir.as_path()) {
                return Err(detail(400, "モデルの保存先は読み取り専用です。"));
            }
            let candidate = download(&url)?;
            models.install(s.voice, &candidate, Some((id, &version)))?;
            models.changed(s.voice);
            Ok(success())
        }
        "uninstall" => {
            if models.lifecycle.is_none() {
                if models.rows.len() <= 1 {
                    return Err(detail(400, "AivisSpeech Engine には必ず 1 つ以上の音声合成モデルがインストールされている必要があります。"));
                }
                if models.primary.as_deref() == Some(id) {
                    return Err(detail(400, "デフォルトモデルはアンインストールできません。"));
                }
            }
            models.remove(s.voice, id, false)?;
            models.changed(s.voice);
            Ok(success())
        }
        _ => Err(detail(404, "Not Found")),
    }
}
