use super::{profile_read, profile_write, send};
use crate::{native_acoustic::{Pipeline, accent_compat}, presets::{self, Preset}, voice_bank::VoiceBank};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{collections::HashMap, io::Read, path::{Path, PathBuf}};
use tiny_http::{Header, Request, Response};

mod kana;
mod models;
pub(super) use models::Models;

const MAX_BODY: u64 = 24 * 1024 * 1024;
const OPENAPI: &str = include_str!("official/openapi.json");
const MANIFEST: &str = include_str!(concat!(env!("OUT_DIR"), "/engine_manifest.json"));

struct Reply {
    status: u16,
    content_type: &'static str,
    body: Vec<u8>,
}

type Http<T> = Result<T, Reply>;

impl Reply {
    fn new(status: u16, content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self { status, content_type, body: body.into() }
    }

    fn json(status: u16, value: impl Serialize) -> Self {
        match serde_json::to_vec(&value) {
            Ok(body) => Self::new(status, "application/json", body),
            Err(_) => internal(),
        }
    }

    fn send(self, request: Request) {
        if self.status == 204 {
            super::cors::respond(request, Response::empty(204));
        } else {
            send(request, self.status, self.content_type, self.body);
        }
    }
}

fn detail(status: u16, message: impl Into<Value>) -> Reply {
    Reply::json(status, json!({"detail": message.into()}))
}

fn internal() -> Reply {
    detail(500, "Internal Server Error")
}

fn invalid(place: &str, key: &str, value: Option<&str>, kind: &str, message: &str) -> Reply {
    let mut loc = vec![place];
    if !key.is_empty() {
        loc.push(key);
    }
    detail(422, json!([{"type": kind, "loc": loc, "msg": message, "input": value}]))
}

pub(super) fn decode_form(s: &str) -> String {
    let mut out = Vec::with_capacity(s.len());
    let mut bytes = s.as_bytes().iter().copied();
    while let Some(b) = bytes.next() {
        match b {
            b'+' => out.push(b' '),
            b'%' => {
                let mut peek = bytes.clone();
                let hex = peek.next().and_then(|a| (a as char).to_digit(16))
                    .zip(peek.next().and_then(|a| (a as char).to_digit(16)));
                if let Some((a, b)) = hex {
                    out.push((16 * a + b) as u8);
                    bytes = peek;
                } else {
                    out.push(b'%');
                }
            }
            b => out.push(b),
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn params(raw: &str) -> HashMap<String, String> {
    raw.split('&').filter(|p| !p.is_empty()).map(|p| {
        let (key, value) = p.split_once('=').unwrap_or((p, ""));
        (decode_form(key), decode_form(value))
    }).collect()
}

fn required<'a>(p: &'a HashMap<String, String>, key: &str) -> Http<&'a str> {
    p.get(key).map(String::as_str).ok_or_else(|| invalid("query", key, None, "missing", "Field required"))
}

fn integer(p: &HashMap<String, String>, key: &str) -> Http<i64> {
    let v = required(p, key)?;
    v.trim().parse().map_err(|_| invalid("query", key, Some(v), "int_parsing", "Input should be a valid integer, unable to parse string as an integer"))
}

fn boolean(p: &HashMap<String, String>, key: &str, default: bool) -> Http<bool> {
    let Some(v) = p.get(key) else { return Ok(default) };
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "t" | "yes" | "y" | "on" => Ok(true),
        "0" | "false" | "f" | "no" | "n" | "off" => Ok(false),
        _ => Err(invalid("query", key, Some(v), "bool_parsing", "Input should be a valid boolean, unable to interpret input")),
    }
}

fn float(p: &HashMap<String, String>, key: &str, default: Option<f64>) -> Http<f64> {
    match (p.get(key), default) {
        (None, Some(d)) => Ok(d),
        (None, None) => Err(invalid("query", key, None, "missing", "Field required")),
        (Some(v), _) => v.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(||
            invalid("query", key, Some(v), "float_parsing", "Input should be a valid number, unable to parse string as a number")),
    }
}

fn core(p: &HashMap<String, String>) -> Http<()> {
    match p.get("core_version").map(String::as_str) {
        None | Some("" | "latest" | "0.0.0") => Ok(()),
        Some(version) => Err(Reply::json(422, json!({"message": format!("バージョン {version} のコアが見つかりません。")}))),
    }
}

fn style(models: &Models, speaker: i64) -> Http<crate::voice_bank::VoiceStyle<'_>> {
    models.style(speaker).ok_or_else(|| detail(404, format!("スタイル {speaker} は存在しません。")))
}

fn content_type(req: &Request) -> Option<&str> {
    req.headers().iter().find(|h| h.field.equiv("Content-Type"))
        .and_then(|h| h.value.as_str().split(';').next()).map(str::trim)
}

fn body(req: &mut Request, limit: u64) -> Http<Vec<u8>> {
    let mut bytes = Vec::new();
    req.as_reader().take(limit + 1).read_to_end(&mut bytes).map_err(|_| detail(400, "There was an error parsing the body"))?;
    if bytes.len() as u64 > limit {
        return Err(detail(413, "Request Entity Too Large"));
    }
    Ok(bytes)
}

fn json_body<T: DeserializeOwned>(req: &mut Request) -> Http<T> {
    let json_content = content_type(req).is_none_or(|t| t.eq_ignore_ascii_case("application/json") || t.ends_with("+json"));
    let bytes = body(req, MAX_BODY)?;
    if bytes.is_empty() {
        return Err(invalid("body", "", None, "missing", "Field required"));
    }
    if !json_content {
        return Err(invalid("body", "", None, "model_type", "Input should be a valid JSON body"));
    }
    serde_json::from_slice(&bytes).map_err(|e| {
        if e.is_syntax() || e.is_eof() {
            detail(422, json!([{"type":"json_invalid","loc":["body", e.column().saturating_sub(1)],"msg":"JSON decode error","input":{},"ctx":{"error":e.to_string()}}]))
        } else {
            invalid("body", "", None, "value_error", "Invalid request body")
        }
    })
}

fn only_method(req: &Request, method: &str) -> bool {
    req.method().as_str() == method
}

fn method_error(req: Request, method: &str) {
    let response = Response::from_string(r#"{"detail":"Method Not Allowed"}"#)
        .with_status_code(405)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
        .with_header(Header::from_bytes("Allow", method).unwrap());
    super::cors::respond(req, response);
}

fn success() -> Reply {
    Reply::new(204, "", [])
}

fn presets_path(profile: Option<&Path>) -> Option<PathBuf> {
    profile.map(|dir| dir.join("presets.yaml"))
}

fn preset_list(path: Option<&Path>) -> Http<Vec<Preset>> {
    path.map(presets::load).transpose().map(Option::unwrap_or_default).map_err(|_| internal())
}

fn preset_mutation(path: &Path, name: &str, q: &HashMap<String, String>, req: &mut Request) -> Http<Reply> {
    if name == "/delete_preset" {
        let id = integer(q, "id")?;
        let mut rows = preset_list(Some(path))?;
        let index = rows.iter().position(|p| p.id == id)
            .ok_or_else(|| detail(422, "削除対象のプリセットが存在しません"))?;
        rows.remove(index);
        presets::save(path, &rows).map_err(|_| internal())?;
        return Ok(success());
    }
    let mut row: Preset = json_body(req)?;
    if !row.controls.valid() {
        return Err(invalid("body", "", None, "value_error", "Invalid preset controls"));
    }
    let mut rows = preset_list(Some(path))?;
    let index = rows.iter().position(|p| p.id == row.id);
    if name == "/add_preset" {
        if row.id < 0 || index.is_some() {
            row.id = rows.iter().map(|p| p.id).max().and_then(|id| id.checked_add(1)).ok_or_else(internal)?;
        }
        let id = row.id;
        rows.push(row);
        presets::save(path, &rows).map_err(|_| internal())?;
        return Ok(Reply::json(200, id));
    }
    let index = index.ok_or_else(|| detail(422, "更新先のプリセットが存在しません"))?;
    let id = row.id;
    rows[index] = row;
    presets::save(path, &rows).map_err(|_| internal())?;
    Ok(Reply::json(200, id))
}

#[derive(Serialize, Deserialize)]
struct Settings {
    cors_policy_mode: String,
    allow_origin: Option<Value>,
}

impl Default for Settings {
    fn default() -> Self {
        Self { cors_policy_mode: "localapps".to_owned(), allow_origin: None }
    }
}

fn escape_html(value: &str) -> String {
    value.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
}

fn setting_get(path: Option<&Path>) -> Http<Reply> {
    let settings = if let Some(path) = path {
        profile_read(path).map_err(|_| internal())?.map(|data| serde_yaml_ng::from_slice::<Settings>(&data))
            .transpose().map_err(|_| internal())?.unwrap_or_default()
    } else {
        Settings::default()
    };
    let origins = match settings.allow_origin {
        Some(Value::Array(origins)) => origins.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "),
        Some(Value::String(s)) => s,
        _ => String::new(),
    };
    let local = if settings.cors_policy_mode == "localapps" { " checked" } else { "" };
    let all = if settings.cors_policy_mode == "all" { " checked" } else { "" };
    let (applied_mode, applied_origins) = super::cors::applied();
    Ok(Reply::new(200, "text/html; charset=utf-8", format!(
        r#"<!doctype html><html lang="ja"><meta charset="utf-8"><title>AivisSpeech Engine 設定</title>
        <main><h1>AivisSpeech Engine 設定</h1><form method="post" action="/setting">
        <fieldset><legend>CORS許可モード</legend>
        <label><input type="radio" name="cors_policy_mode" value="localapps"{local}>ローカルアプリ</label>
        <label><input type="radio" name="cors_policy_mode" value="all"{all}>すべて</label></fieldset>
        <label>許可するオリジン <input name="allow_origin" value="{}"></label>
        <button>保存</button></form><p>現在の設定 {applied_mode} {} </p></main></html>"#,
        escape_html(&origins), escape_html(&applied_origins)
    )))
}

fn multipart_settings(raw: &[u8], boundary: &str) -> Http<HashMap<String, String>> {
    if boundary.is_empty() || boundary.len() > 70 || boundary.contains(['\r', '\n']) {
        return Err(detail(400, "Missing boundary in multipart."));
    }
    let marker = format!("--{boundary}");
    let part_marker = format!("\r\n{marker}");
    let raw = String::from_utf8_lossy(raw);
    let mut parts = Vec::new();
    let body = raw.strip_prefix(&marker).ok_or_else(|| detail(400, "There was an error parsing the body"))?;
    parts.extend(body.split(&part_marker));
    if !parts.last().is_some_and(|last| last.starts_with("--")) {
        return Err(detail(400, "There was an error parsing the body"));
    }
    parts.pop();
    let mut fields = HashMap::new();
    for part in parts {
        let part = part.strip_prefix("\r\n").ok_or_else(|| detail(400, "There was an error parsing the body"))?;
        let (headers, value) = part.split_once("\r\n\r\n").ok_or_else(|| detail(400, "There was an error parsing the body"))?;
        let disposition = headers.lines().filter_map(|line| line.split_once(':'))
            .find_map(|(name, value)| name.eq_ignore_ascii_case("Content-Disposition").then_some(value));
        let mut name = None;
        let mut file = false;
        if let Some(disposition) = disposition {
            for item in disposition.split(';').skip(1) {
                match item.trim().split_once('=') {
                    Some(("name", value)) => name = Some(value.trim_matches('"')),
                    Some(("filename", _)) => file = true,
                    _ => {}
                }
            }
        }
        if let Some(key @ ("cors_policy_mode" | "allow_origin")) = name.filter(|_| !file) {
            fields.insert(key.to_owned(), value.to_owned());
        }
    }
    Ok(fields)
}

fn setting_post(path: &Path, req: &mut Request) -> Http<Reply> {
    let content = req.headers().iter().find(|h| h.field.equiv("Content-Type"))
        .map(|h| h.value.as_str().to_owned()).unwrap_or_default();
    let mut media = content.split(';').map(str::trim);
    let form_type = media.next().unwrap_or_default();
    let raw = body(req, 64 * 1024)?;
    let form = if form_type.eq_ignore_ascii_case("application/x-www-form-urlencoded") {
        params(&String::from_utf8_lossy(&raw))
    } else if form_type.eq_ignore_ascii_case("multipart/form-data") {
        let boundary = media.find_map(|field| field.strip_prefix("boundary="))
            .map(|field| field.trim_matches('"')).ok_or_else(|| detail(400, "Missing boundary in multipart."))?;
        multipart_settings(&raw, boundary)?
    } else {
        HashMap::new()
    };
    let mode = form.get("cors_policy_mode").filter(|s| !s.is_empty())
        .ok_or_else(|| invalid("body", "cors_policy_mode", None, "missing", "Field required"))?;
    if !matches!(mode.as_str(), "localapps" | "all") {
        return Err(detail(422, json!([{"type":"enum","loc":["body","cors_policy_mode"],"msg":"Input should be 'all' or 'localapps'","input":mode,"ctx":{"expected":"'all' or 'localapps'"}}])));
    }
    let settings = Settings {
        cors_policy_mode: mode.to_owned(),
        allow_origin: form.get("allow_origin").filter(|v| !v.is_empty()).map(|v| json!(v)),
    };
    let yaml = serde_yaml_ng::to_string(&settings).map_err(|_| internal())?;
    profile_write(path, yaml.as_bytes()).map_err(|_| internal())?;
    Ok(success())
}

#[derive(Deserialize)]
struct Note {
    #[serde(rename = "frame_length")]
    _length: i64,
    #[serde(rename = "lyric")]
    _lyric: String,
}

#[derive(Deserialize)]
struct Score {
    #[serde(rename = "notes")]
    _notes: Vec<Note>,
}

#[derive(Deserialize)]
struct FramePhoneme {
    #[serde(rename = "phoneme")]
    _phoneme: String,
    #[serde(rename = "frame_length")]
    _length: i64,
}

#[derive(Deserialize)]
struct FrameQuery {
    #[serde(rename = "f0")]
    _f0: Vec<f64>,
    #[serde(rename = "volume")]
    _volume: Vec<f64>,
    #[serde(rename = "phonemes")]
    _phonemes: Vec<FramePhoneme>,
    #[serde(rename = "volumeScale")]
    _scale: f64,
    #[serde(rename = "outputSamplingRate")]
    _rate: i64,
    #[serde(rename = "outputStereo")]
    _stereo: bool,
}

#[derive(Deserialize)]
struct ScoreAndFrames {
    #[serde(rename = "score")]
    _score: Score,
    #[serde(rename = "frame_audio_query")]
    _frames: FrameQuery,
}

const UNSUPPORTED: &[(&str, &str)] = &[
    ("/singers", "Singers"),
    ("/singer_info", "Singer info"),
    ("/cancellable_synthesis", "Cancelable synthesis"),
    ("/streaming_synthesis", "Streaming synthesis"),
    ("/sing_frame_audio_query", "Sing frame audio query"),
    ("/sing_frame_f0", "Sing frame f0"),
    ("/sing_frame_volume", "Sing frame volume"),
    ("/frame_synthesis", "Frame synthesis"),
];

fn validate_speaker_info(q: &HashMap<String, String>) -> Http<&str> {
    let uuid = required(q, "speaker_uuid")?;
    if let Some(v) = q.get("resource_format").filter(|s| !matches!(s.as_str(), "base64" | "url")) {
        return Err(detail(422, json!([{"type":"literal_error","loc":["query","resource_format"],"msg":"Input should be 'base64' or 'url'","input":v,"ctx":{"expected":"'base64' or 'url'"}}])));
    }
    Ok(uuid)
}

fn unsupported(path: &str, label: &str, q: &HashMap<String, String>, req: &mut Request) -> Http<Reply> {
    match path {
        "/singers" => {}
        "/singer_info" => { validate_speaker_info(q)?; }
        _ => {
            integer(q, "speaker")?;
            match path {
                "/streaming_synthesis" | "/cancellable_synthesis" => {
                    boolean(q, "enable_interrogative_upspeak", true)?;
                    if path == "/streaming_synthesis" &&
                        (float(q, "start_offset", Some(0.0))? < 0.0 || float(q, "segment_length", Some(0.3))? <= 0.0)
                    {
                        return Err(invalid("query", "", None, "value_error", "Invalid streaming bounds"));
                    }
                    let query: accent_compat::Query = json_body(req)?;
                    valid_query(&query)?;
                }
                "/sing_frame_audio_query" => { let _: Score = json_body(req)?; }
                "/sing_frame_f0" | "/sing_frame_volume" => { let _: ScoreAndFrames = json_body(req)?; }
                "/frame_synthesis" => { let _: FrameQuery = json_body(req)?; }
                _ => {}
            }
        }
    }
    Ok(detail(501, format!("{label} is not supported in AivisSpeech Engine.")))
}

fn valid_query(q: &accent_compat::Query) -> Http<()> {
    if q.valid_http() {
        Ok(())
    } else {
        Err(invalid("body", "", None, "value_error", "Invalid AudioQuery"))
    }
}

fn synthesis_input(raw: Value, index: Option<usize>) -> Http<accent_compat::Query> {
    let query: accent_compat::Query = serde_json::from_value(raw.clone()).map_err(|_| {
        invalid("body", "", None, "value_error", "Invalid request body")
    })?;
    if let Some((phrase, mora, value)) = query.unsupported_mora() {
        let location = index.map_or_else(|| json!(["body"]), |i| json!(["body", i]));
        let message = format!("Value error, accent_phrases[{phrase}].moras[{mora}].text に音声合成で利用できないモーラ表記が指定されています: {value}");
        return Err(detail(422, json!([{
            "type":"value_error", "loc":location, "msg":message, "input":raw, "ctx":{"error":{}}
        }])));
    }
    valid_query(&query)?;
    Ok(query)
}
fn accent_error((status, reason): (u16, &'static str)) -> Reply {
    detail(status, reason)
}

fn property(route: &str) -> Option<&'static str> {
    Some(match route {
        "/" | "/openapi.json" | "/docs" | "/redoc" | "/engine_manifest" | "/supported_devices" | "/version" | "/core_versions" |
        "/speakers" | "/speaker_info" | "/is_initialized_speaker" | "/singers" | "/singer_info" |
        "/presets" => "GET",
        "/setting" => "GET, POST",
        "/audio_query" | "/audio_query_from_preset" | "/accent_phrases" | "/validate_kana" |
        "/synthesis" | "/multi_synthesis" | "/connect_waves" | "/mora_data" | "/mora_length" |
        "/mora_pitch" | "/initialize_speaker" | "/morphable_targets" | "/synthesis_morphing" |
        "/add_preset" | "/update_preset" | "/delete_preset" |
        "/cancellable_synthesis" | "/streaming_synthesis" | "/sing_frame_audio_query" |
        "/sing_frame_f0" | "/sing_frame_volume" | "/frame_synthesis" => "POST",
        _ => return None,
    })
}

pub(super) struct State<'a> {
    pub(super) voice: &'a mut VoiceBank,
    pub(super) pipeline: &'a mut Pipeline,
    pub(super) models: &'a mut Models,
    pub(super) profile: Option<&'a Path>,
}

pub(super) fn handle(mut req: Request, mut state: State<'_>) -> Result<(), Request> {
    let (path, query) = req.url().split_once('?').unwrap_or((req.url(), ""));
    let model = model_route(path);
    let methods = match (model, property(path)) {
        (Some((method, _, _)), _) | (_, Some(method)) => method,
        _ if path.starts_with("/_resources/") => "GET",
        _ => return Err(req),
    };
    if !methods.split(", ").any(|method| only_method(&req, method)) {
        method_error(req, methods);
        return Ok(());
    }
    let path = path.to_owned();
    let query = params(query);
    let result = if let Some((_, op, id)) = model_route(&path) {
        let id = id.map(decode_form);
        models::route(op, id.as_deref(), &mut req, &mut state)
    } else {
        route(&path, &query, &mut req, &mut state)
    };
    result.unwrap_or_else(|reply| reply).send(req);
    Ok(())
}

fn mutable_disabled() -> Reply {
    detail(403, "エンジンの静的なデータを変更する API は無効化されています")
}

fn writable(profile: Option<&Path>) -> Http<&Path> {
    profile.ok_or_else(mutable_disabled)
}

fn route(path: &str, q: &HashMap<String, String>, req: &mut Request, s: &mut State<'_>) -> Http<Reply> {
    if let Some((_, label)) = UNSUPPORTED.iter().find(|(route, _)| *route == path) {
        return unsupported(path, label, q, req);
    }
    let preset_file = presets_path(s.profile);
    let setting_file = s.profile.map(|p| p.join("setting.yml"));
    Ok(match path {
        "/" => Reply::new(200, "text/html; charset=utf-8",
            "<!doctype html><html lang=ja><meta charset=utf-8><title>AivisSpeech Engine</title><h1>AivisSpeech Engine</h1><a href=/setting>設定</a> <a href=/docs>API</a>"),
        "/version" => Reply::json(200, "1.3.1"),
        "/core_versions" => Reply::json(200, ["0.0.0"]),
        "/openapi.json" => Reply::new(200, "application/json", OPENAPI),
        "/docs" | "/redoc" => Reply::new(200, "text/html; charset=utf-8",
            "<!doctype html><html lang=ja><meta charset=utf-8><title>API</title><h1>API</h1><a href=/openapi.json>OpenAPI JSON</a>"),
        "/engine_manifest" => {
            let external = std::env::var_os("AIVIS_RS_ENGINE_MANIFEST");
            match external.as_deref() {
                Some(path) => {
                    let data = std::fs::read(Path::new(path)).map_err(|_| internal())?;
                    let _: Value = serde_json::from_slice(&data).map_err(|_| internal())?;
                    Reply::new(200, "application/json", data)
                }
                None => Reply::new(200, "application/json", MANIFEST),
            }
        }
        "/supported_devices" => {
            core(q)?;
            Reply::json(200, json!({"cpu":true,"cuda":false,"dml":false}))
        }
        "/speakers" => Reply::json(200, s.models.speakers()),
        "/speaker_info" => {
            let uuid = validate_speaker_info(q)?;
            match s.models.speaker(uuid)? {
                Some(info) => Reply::json(200, info),
                None => detail(404, format!("話者 {uuid} はインストールされていません。")),
            }
        }
        "/is_initialized_speaker" | "/initialize_speaker" => {
            let speaker = integer(q, "speaker")?;
            if path == "/initialize_speaker" {
                boolean(q, "skip_reinit", false)?;
            }
            core(q)?;
            let selected = style(s.models, speaker)?;
            if path == "/initialize_speaker" {
                s.voice.ensure(selected.key).map_err(|_| internal())?;
                success()
            } else {
                Reply::json(200, s.voice.is_loaded(selected.key))
            }
        }
        "/setting" if only_method(req, "GET") => setting_get(setting_file.as_deref())?,
        "/setting" => setting_post(&writable(s.profile)?.join("setting.yml"), req)?,
        "/presets" => Reply::json(200, preset_list(preset_file.as_deref())?),
        "/add_preset" | "/update_preset" | "/delete_preset" =>
            preset_mutation(&writable(s.profile)?.join("presets.yaml"), path, q, req)?,
        "/validate_kana" => {
            kana::parse(required(q, "text")?).map_err(|error| detail(400, error))?;
            Reply::json(200, true)
        }
        "/audio_query" | "/audio_query_from_preset" | "/accent_phrases" => {
            let text = required(q, "text")?;
            let id_key = if path == "/audio_query_from_preset" { "preset_id" } else { "speaker" };
            let id = integer(q, id_key)?;
            boolean(q, "enable_katakana_english", true)?;
            let is_kana = path == "/accent_phrases" && boolean(q, "is_kana", false)?;
            core(q)?;
            if is_kana {
                let phrases = kana::parse(text).map_err(|error| detail(400, error))?;
                return Ok(Reply::json(200, phrases));
            }
            let preset = if path == "/audio_query_from_preset" {
                Some(preset_list(preset_file.as_deref())?.into_iter().find(|p| p.id == id)
                    .ok_or_else(|| detail(422, "該当するプリセットIDが見つかりません"))?)
            } else {
                None
            };
            // Python computes the query and kana projection independently of a model lookup.
            let query = accent_compat::create_query(s.voice, s.pipeline, text).map_err(accent_error)?;
            let mut result = serde_json::to_value(query).map_err(|_| internal())?;
            if let Some(preset) = preset {
                preset.controls.project(&mut result).ok_or_else(internal)?;
            }
            if path == "/accent_phrases" {
                result = result.get_mut("accent_phrases").ok_or_else(internal)?.take();
            }
            Reply::json(200, result)
        }
        "/mora_data" | "/mora_length" | "/mora_pitch" => {
            let mut phrases: Vec<accent_compat::Phrase> = json_body(req)?;
            integer(q, "speaker")?;
            core(q)?;
            for phrase in &mut phrases {
                if !phrase.valid_http() {
                    return Err(invalid("body", "", None, "value_error", "Invalid accent phrase"));
                }
                if path != "/mora_pitch" {
                    phrase.fill_consonant_length();
                }
            }
            Reply::json(200, phrases)
        }
        "/synthesis" | "/multi_synthesis" => {
            let speaker = integer(q, "speaker")?;
            boolean(q, "enable_interrogative_upspeak", true)?;
            let multiple = path == "/multi_synthesis";
            let queries = if multiple {
                let raw: Vec<Value> = json_body(req)?;
                raw.into_iter().enumerate().map(|(i, value)| synthesis_input(value, Some(i)))
                    .collect::<Http<Vec<_>>>()?
            } else {
                vec![synthesis_input(json_body(req)?, None)?]
            };
            core(q)?;
            let rate = queries.first().ok_or_else(|| detail(422, "音声合成クエリが空です"))?.sampling_rate();
            if queries.iter().any(|query| query.sampling_rate() != rate) {
                return Err(detail(422, "サンプリングレートが異なるクエリがあります"));
            }
            let selected = style(s.models, speaker)?;
            let mut audio = Vec::with_capacity(queries.len());
            for query in queries {
                let bytes = accent_compat::render_query(s.voice, s.pipeline, query, selected).map_err(accent_error)?;
                audio.push(bytes);
            }
            if multiple {
                Reply::new(200, "application/zip", super::wave_io::zip(&audio).map_err(|_| internal())?)
            } else {
                Reply::new(200, "audio/wav", audio.pop().ok_or_else(internal)?)
            }
        }
        "/connect_waves" => {
            let waves: Vec<String> = json_body(req)?;
            let wav = super::wave_io::connect(&waves).map_err(|error| detail(422, error))?;
            Reply::new(200, "audio/wav", wav)
        }
        "/morphable_targets" => {
            let base: Vec<i64> = json_body(req)?;
            for id in &base {
                if style(s.models, *id).is_err() {
                    return Err(detail(404, format!("該当するスタイル(style_id={id})が見つかりません")));
                }
            }
            let targets: HashMap<String, Value> = s.models.ids()
                .map(|id| (id.to_string(), json!({"is_morphable":false}))).collect();
            Reply::json(200, vec![targets; base.len()])
        }
        "/synthesis_morphing" => {
            let base = integer(q, "base_speaker")?;
            let target = integer(q, "target_speaker")?;
            let rate = float(q, "morph_rate", None)?;
            if !(0.0..=1.0).contains(&rate) {
                return Err(invalid("query", "morph_rate", q.get("morph_rate").map(String::as_str), "value_error", "Input should be within 0 and 1"));
            }
            boolean(q, "enable_interrogative_upspeak", true)?;
            let query: accent_compat::Query = json_body(req)?;
            valid_query(&query)?;
            core(q)?;
            for id in [base, target] {
                if style(s.models, id).is_err() {
                    return Err(detail(404, format!("該当するスタイル(style_id={id})が見つかりません")));
                }
            }
            detail(400, "指定されたスタイルペアでのモーフィングはできません")
        }
        _ => detail(404, "Not Found"),
    })
}


fn model_route(path: &str) -> Option<(&'static str, &'static str, Option<&str>)> {
    if path == "/aivm_models" {
        return Some(("GET", "list", None));
    }
    let rest = path.strip_prefix("/aivm_models/")?;
    if rest == "install" {
        return Some(("POST", "install", None));
    }
    match rest.split_once('/') {
        None if !rest.is_empty() => Some(("GET", "info", Some(rest))),
        Some((id, "load")) => Some(("POST", "load", Some(id))),
        Some((id, "unload")) => Some(("POST", "unload", Some(id))),
        Some((id, "update")) => Some(("POST", "update", Some(id))),
        Some((id, "uninstall")) => Some(("DELETE", "uninstall", Some(id))),
        _ => None,
    }
}

fn from_data_url(data: &str) -> &str {
    data.split_once(',').map_or(data, |(_, content)| content)
}

fn speaker_details(
    manifest: &Value,
    speaker: &Value,
    styles: &std::collections::BTreeMap<i64, crate::aivmx_metadata::StyleSlot>,
) -> Option<Value> {
    let uuid = speaker.get("speaker_uuid")?.as_str()?;
    let row = manifest.get("speakers")?.as_array()?.iter().find(|r| {
        r["uuid"].as_str().is_some_and(|raw| raw.eq_ignore_ascii_case(uuid))
    })?;
    let portrait = row["icon"].as_str().map(from_data_url).unwrap_or("");
    let local_styles = row["styles"].as_array()?;
    let mut style_infos = Vec::new();
    for entry in speaker["styles"].as_array()? {
        let id = entry["id"].as_i64()?;
        let local_style_id = styles.get(&id)?.style_id;
        let style = local_styles.iter().find(|s| s["local_id"].as_i64() == Some(i64::from(local_style_id)))?;
        let icon = style["icon"].as_str().map(from_data_url).unwrap_or(portrait);
        let samples = style["voice_samples"].as_array().map(Vec::as_slice).unwrap_or_default();
        let audios: Vec<_> = samples.iter().filter_map(|s| s["audio"].as_str().map(from_data_url)).collect();
        let transcripts: Vec<_> = samples.iter().filter_map(|s| s["transcript"].as_str()).collect();
        style_infos.push(json!({
            "id": id, "icon": icon, "portrait": null,
            "voice_samples": audios, "voice_sample_transcripts": transcripts,
        }));
    }
    Some(json!({
        "policy": manifest["license"].as_str().unwrap_or(""),
        "portrait": portrait,
        "style_infos": style_infos
    }))
}
