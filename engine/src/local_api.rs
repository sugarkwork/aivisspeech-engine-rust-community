//! Loopback APIs for the native pilot and AivisSpeech compatibility.
use super::native_acoustic::Pipeline;
use super::user_dictionary::{Dictionary, UserDictWord, import_dictionary};
use super::user_dictionary_store::Edit;
use super::{MAX_TEXT_BYTES, Result, validate_wav};
use crate::voice_bank::VoiceBank;
use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{Error as _, MapAccess, Visitor},
    ser::{Error as _, SerializeMap},
};
use serde_json::Value;
use std::{env, fmt, io::Read, path::Path};
use tiny_http::{Header, Method, Request, Response, Server};

mod official;
pub(crate) mod game_pack;
mod cors;
mod profile_files;
mod wave_io;
pub(crate) use profile_files::{profile_read, profile_write};
pub(crate) use wave_io::{resample_pcm, silence};
mod word_routes;

fn send(req: Request, status: u16, kind: &str, body: Vec<u8>) {
    if let Ok(header) = Header::from_bytes(b"Content-Type", kind.as_bytes()) {
        cors::respond(req, Response::from_data(body).with_status_code(status).with_header(header));
    }
}

fn fail(req: Request, status: u16, message: &str) {
    send(req, status, "text/plain; charset=utf-8", message.as_bytes().to_vec());
}

fn dictionary_fail(req: Request, status: u16, message: &str) {
    let body = serde_json::json!({"detail": message}).to_string().into_bytes();
    send(req, status, "application/json", body);
}

fn token_eq(active: &[u8], got: &[u8]) -> bool {
    active.len() == got.len() && active.iter().zip(got).fold(0, |x, (a,b)| x | (a ^ b)) == 0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MixRequest { model_a: String, model_b: String, ratio_b: f32 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SynthRequest { voice: String, text: String }

fn is_content(req: &Request, expected: &str)->bool {
    req.headers().iter().any(|h| h.field.equiv("Content-Type") &&
        h.value.as_str().split(';').next().is_some_and(|v| v.trim().eq_ignore_ascii_case(expected)))
}

fn json_post(mut req: Request)->Option<(Request, Vec<u8>)> {
    if req.method()!=&Method::Post {fail(req,405,"POST required");return None;}
    if !is_content(&req,"application/json") {fail(req,415,"send application/json");return None;}
    let Some(len)=req.body_length() else {fail(req,411,"length required");return None;};
    if len==0 || len>8192 {fail(req,413,"body length invalid");return None;}
    let mut bytes=Vec::with_capacity(len);
    if req.as_reader().take(len as u64+1).read_to_end(&mut bytes).is_err() || bytes.len()!=len {
        fail(req,400,"incomplete body");return None;
    }
    Some((req,bytes))
}

struct DictionaryJson<'a>(&'a Dictionary, bool);

impl Serialize for DictionaryJson<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, word) in self.0.iter() {
            if self.1 {
                map.serialize_entry(key, word)?;
            } else {
                let row = word.to_legacy().map_err(|_| S::Error::custom("invalid legacy projection"))?;
                map.serialize_entry(key, &row)?;
            }
        }
        map.end()
    }
}

struct ImportRows;

impl<'de> Visitor<'de> for ImportRows {
    type Value = Dictionary;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a dictionary object")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> std::result::Result<Dictionary, M::Error> {
        let mut rows = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, Value>()? {
            let word = UserDictWord::from_compound(&value)
                .or_else(|_| UserDictWord::from_legacy(value));
            rows.push((key, word.map_err(|_| M::Error::custom("invalid dictionary row"))?));
        }
        Ok(rows)
    }
}

fn managed_entries(pipeline: &mut Pipeline) -> Option<&Dictionary> {
    pipeline.entries().ok()
}

fn dictionary_route(mut req: Request, pipeline: Option<&mut Pipeline>, importing: bool) {
    let Some(pipeline) = pipeline else { return dictionary_fail(req, 404, "not found"); };
    let Some(entries) = managed_entries(pipeline) else { return dictionary_fail(req, 404, "not found"); };
    let method = if importing { Method::Post } else { Method::Get };
    if req.method() != &method {
        return dictionary_fail(req, 405, if importing { "POST required" } else { "GET required" });
    }

    let query = req.url().split_once('?').map_or("", |(_, query)| query);
    let (mut compound, mut overwrite) = (None, None);
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        match official::decode_form(key).as_str() {
            "enable_compound_accent" if !importing => compound=Some(official::decode_form(value)),
            "override" if importing => overwrite=Some(official::decode_form(value)),
            _ => {}
        }
    }
    let bool_flag=|value:&str| match value.to_ascii_lowercase().as_str() {
        "1"|"on"|"t"|"true"|"y"|"yes" => Some(true),
        "0"|"off"|"f"|"false"|"n"|"no" => Some(false),
        _=> None,
    };
    let Some(compound)=compound.as_deref().map_or(Some(false),bool_flag) else {
        return dictionary_fail(req,422,"invalid enable_compound_accent");
    };
    if !importing {
        return match serde_json::to_vec(&DictionaryJson(entries, compound)) {
            Ok(bytes) => send(req, 200, "application/json", bytes),
            Err(_) => dictionary_fail(req, 500, "dictionary export failed"),
        };
    }

    let Some(overwrite) = overwrite.as_deref().and_then(bool_flag) else { return dictionary_fail(req, 422, "missing or invalid override"); };
    if !is_content(&req,"application/json") {return dictionary_fail(req,415,"send application/json");}
    const IMPORT_MAX: usize = 1024*1024;
    let Some(len)=req.body_length() else {return dictionary_fail(req,411,"length required");};
    if len>IMPORT_MAX {return dictionary_fail(req,413,"dictionary import too large");}
    if len==0 {return dictionary_fail(req,422,"invalid dictionary");}
    let mut bytes=Vec::with_capacity(len);
    if req.as_reader().take((len+1) as u64).read_to_end(&mut bytes).is_err() || bytes.len()!=len {
        return dictionary_fail(req,400,"incomplete body");
    }
    let mut json = serde_json::Deserializer::from_slice(&bytes);
    let Ok(rows) = json.deserialize_map(ImportRows) else { return dictionary_fail(req, 422, "invalid dictionary"); };
    if json.end().is_err() { return dictionary_fail(req, 422, "invalid dictionary"); }
    // Validate UUIDs and import metadata before calling the store.
    let Ok(rows) = import_dictionary(Vec::new(), rows, overwrite) else { return dictionary_fail(req, 422, "invalid dictionary"); };
    let Ok(bytes) = serde_json::to_vec(&DictionaryJson(&rows, true)) else { return dictionary_fail(req, 500, "dictionary import failed"); };
    match pipeline.edit(Edit::Import { json: &bytes, overwrite }) {
        Ok(()) => cors::respond(req, Response::empty(204u16)),
        Err(_) => dictionary_fail(req, 500, "ユーザー辞書のインポートに失敗しました。"),
    }
}

fn synthesis(voice:&mut VoiceBank,opt:&mut Option<Pipeline>,id:&str,text:&str)->Result<Vec<u8>>{
    if let Some(pipeline)=opt{
        voice.ensure(id)?;
        return voice.synthesize_acoustic(id,pipeline.process(text)?);
    }
    voice.synthesize(id,text)
}

fn handle(mut req: Request, voice: &mut VoiceBank, credential: &str,opt:&mut Option<Pipeline>,models: Option<&mut official::Models>, profile: Option<&Path>) {
    if cors::reject(&req) {
        return send(req, 403, "application/json", br#"{"detail":"Origin not allowed"}"#.to_vec());
    }
    match cors::try_preflight(req) {
        Ok(()) => return,
        Err(request) => req = request,
    }
    let authorized = req.headers().iter().any(|h| h.field.equiv("Authorization") &&
        token_eq(credential.as_bytes(), h.value.as_str().as_bytes()));
    if !authorized { return fail(req, 401, "unauthorized"); }
    if let (Some(pipeline), Some(models)) = (opt.as_mut(), models) {
        match official::handle(req, official::State { voice, pipeline, models, profile }) {
            Ok(()) => return,
            Err(request) => req = request,
        }
    }
    let path = req.url().split('?').next().unwrap_or("");
    if matches!(path, "/user_dict" | "/import_user_dict") {
        let importing = path == "/import_user_dict";
        return dictionary_route(req, opt.as_mut(), importing);
    }
    if word_routes::is_route(path) {
        return word_routes::handle(req, opt.as_mut());
    }
    if req.url() == "/health" && req.method() == &Method::Get {
        return send(req, 200, "text/plain; charset=utf-8", b"ready".to_vec());
    }
    if req.url()=="/v1/cache" && req.method()==&Method::Get {
        return send(req,200,"application/json",voice.stats().to_string().into_bytes());
    }
    if req.url()=="/v1/mixes" {
        let Some((req,bytes))=json_post(req) else {return;};
        let Ok(params)=serde_json::from_slice::<MixRequest>(&bytes) else {return fail(req,400,"invalid mix request");};
        return match voice.mix(&params.model_a,&params.model_b,params.ratio_b) {
            Ok((id,hit)) => send(req,200,"application/json",serde_json::json!({"voice":id,"cache_hit":hit}).to_string().into_bytes()),
            Err(e) if e.to_string().starts_with("mix permission") => fail(req,403,"mixed use not enabled for both models"),
            Err(e) if e.to_string().starts_with("incompatible AIVMX") => fail(req,422,"incompatible AIVMX wiring, tensors, or metadata"),
            Err(e) if e.to_string().contains("unknown") || e.to_string().contains("ratio") => fail(req,400,"unknown model or invalid ratio"),
            Err(_) => fail(req,500,"mix initialization failed"),
        };
    }
    if req.url()=="/v1/synthesize" {
        let Some((req,bytes))=json_post(req) else {return;};
        let Ok(params)=serde_json::from_slice::<SynthRequest>(&bytes) else {return fail(req,400,"invalid synthesis request");};
        if params.text.len()>MAX_TEXT_BYTES || params.text.trim().is_empty() {return fail(req,400,"invalid text size");}
        return match synthesis(voice,opt,&params.voice,&params.text) {
            Ok(wav) if validate_wav(&wav).is_ok() => send(req,200,"audio/wav",wav),
            Err(e) if e.to_string().contains("unknown or evicted") => fail(req,404,"unknown or evicted voice ID"),
            _ => fail(req,500,"synthesis failed"),
        };
    }
    if req.url() != "/synthesize" { return fail(req, 404, "not found"); }
    if req.method() != &Method::Post { return fail(req, 405, "POST required"); }
    if !req.headers().iter().any(|h| h.field.equiv("Content-Type") &&
        h.value.as_str().split(';').next().is_some_and(|v| v.trim().eq_ignore_ascii_case("text/plain"))) {
        return fail(req, 415, "send UTF-8 text/plain");
    }
    let Some(len) = req.body_length() else { return fail(req, 411, "length required"); };
    if len == 0 { return fail(req, 400, "empty body"); }
    if len > MAX_TEXT_BYTES { return fail(req, 413, "body too large"); }
    let mut bytes = Vec::with_capacity(len);
    if req.as_reader().take((len + 1) as u64).read_to_end(&mut bytes).is_err() || bytes.len() != len {
        return fail(req, 400, "incomplete body");
    }
    let Ok(text) = std::str::from_utf8(&bytes) else { return fail(req, 400, "invalid UTF-8"); };
    if text.trim().is_empty() { return fail(req, 400, "empty text"); }
    match synthesis(voice,opt,"voice",text) {
        Ok(wav) if validate_wav(&wav).is_ok() => send(req, 200, "audio/wav", wav),
        _ => fail(req, 500, "synthesis failed"),
    }
}

pub fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(2).collect();
    let mode=env::args().nth(1).unwrap_or_default();
    let ([bert,tokenizer,model,port], native)=match (mode.as_str(),args.as_slice()) {
        ("serve",[a,b,c,d])=>([a,b,c,d],None),
        ("serve-tsqyomi",[a,b,c,d,e,f,g])=>([a,b,c,d],Some([e,f,g])),
        _=>return Err("Usage: serve BERT TOKENIZER AIVMX PORT; serve-tsqyomi adds HELPER DICTIONARY TSQ_V6".into()),
    };
    let port: u16 = port.to_str().ok_or("invalid port")?.parse()?;
    let token = env::var("AIVIS_PILOT_TOKEN").map_err(|_| "AIVIS_PILOT_TOKEN is required")?;
    if !(32..=128).contains(&token.len()) ||
        !token.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_') {
        return Err("AIVIS_PILOT_TOKEN must have 32-128 base64url characters".into());
    }
    let credential = format!("Bearer {token}");
    let lifecycle = native.is_some() && official::Models::lifecycle_enabled();
    let model_dir = env::var_os("AIVIS_RS_MODELS_DIR");
    if lifecycle && model_dir.is_none() {
        return Err("AIVIS_RS_MODEL_LIFECYCLE requires AIVIS_RS_MODELS_DIR".into());
    }
    let default = (!(lifecycle && model == "-")).then(|| Path::new(model));
    let mut voice = VoiceBank::open_with_preload(Path::new(bert), Path::new(tokenizer), default, native.is_none())?;
    let mut opt=match native {
        Some([helper,dict,assets])=>Some(Pipeline::open(Path::new(helper),Path::new(dict),Path::new(assets),Path::new(tokenizer))?),
        None=>None,
    };
    let mut models = if opt.is_some() {
        Some(official::Models::open(&mut voice, model_dir.as_deref().map(Path::new), lifecycle)?)
    } else { None };
    let profile = env::var_os("AIVIS_RS_API_PROFILE").map(std::path::PathBuf::from);
    if let Some(profile) = &profile {
        std::fs::create_dir_all(profile)?;
    }
    if opt.is_some() {
        cors::configure(profile.as_deref())?;
    }
    let listener = Server::http(("127.0.0.1", port)).map_err(|e| format!("listen: {e}"))?;
    eprintln!("local_tts_ready={}", listener.server_addr());
    if lifecycle {
        loop {
            if let Some(models) = models.as_mut() {
                models.tick(&mut voice);
            }
            if let Some(req) = listener.recv_timeout(std::time::Duration::from_millis(200))? {
                handle(req, &mut voice, &credential, &mut opt, models.as_mut(), profile.as_deref());
            }
        }
    }
    for req in listener.incoming_requests() {
        handle(req, &mut voice, &credential, &mut opt, models.as_mut(), profile.as_deref());
    }
    Ok(())
}

