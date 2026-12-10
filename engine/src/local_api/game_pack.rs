//! Native game clients connect over authenticated loopback HTTP.
use std::{env, io::{self, BufRead, IsTerminal, Read}, path::Path, time::Duration};

use tiny_http::{Header, Method, Request, Response, Server};
use zeroize::Zeroizing;

use super::{Pipeline, Result, SynthRequest, is_content, synthesis, token_eq, validate_wav, MAX_TEXT_BYTES};
use crate::protected_bank::ProtectedBank;

const DEFAULT_TTL: u64 = 300;

fn send(req: Request, code: u16, kind: &str, body: Vec<u8>) {
    let mut response = Response::from_data(body).with_status_code(code);
    response.add_header(Header::from_bytes("Content-Type", kind).expect("static header"));
    response.add_header(Header::from_bytes("Cache-Control", "no-store").expect("static header"));
    let _ = req.respond(response);
}

fn status(req: Request, code: u16, message: &'static str) {
    send(req, code, "text/plain; charset=utf-8", message.as_bytes().to_vec());
}

fn post(mut req: Request, content_type: &str, max: usize) -> Option<(Request, Zeroizing<Vec<u8>>)> {
    if req.method() != &Method::Post {
        status(req, 405, "POST required");
        return None;
    }
    if !is_content(&req, content_type) {
        status(req, 415, "unsupported content type");
        return None;
    }
    let Some(len) = req.body_length() else {
        status(req, 411, "length required");
        return None;
    };
    if !(1..=max).contains(&len) {
        status(req, 413, "invalid body length");
        return None;
    }
    let mut body = Zeroizing::new(vec![0; len]);
    if req.as_reader().read_exact(&mut body).is_err() {
        status(req, 400, "incomplete request");
        return None;
    }
    Some((req, body))
}

fn handle(req: Request, bank: &mut ProtectedBank, pipeline: &mut Option<Pipeline>, auth: &[u8], ttl: Duration) {
    if req.headers().iter().any(|h| h.field.equiv("Origin")) {
        return status(req, 403, "origin not permitted");
    }
    if !req.headers().iter().any(|h| h.field.equiv("Authorization") && token_eq(auth, h.value.as_str().as_bytes())) {
        return status(req, 401, "unauthorized");
    }
    match (req.method(), req.url()) {
        (&Method::Get, "/health") => status(req, 200, "ready"),
        (&Method::Get, "/v1/pack/models") => {
            let active = bank.active().map(str::to_owned);
            let body = serde_json::json!({"models": bank.models().collect::<Vec<_>>(), "active": active});
            send(req, 200, "application/json", body.to_string().into_bytes());
        }
        (&Method::Post, "/v1/pack/lock") => {
            bank.lock();
            status(req, 204, "");
        }
        (_, "/v1/synthesize") => {
            let Some((req, body)) = post(req, "application/json", 8192) else { return; };
            let Ok(args) = serde_json::from_slice::<SynthRequest>(&body) else {
                return status(req, 400, "invalid synthesis request");
            };
            if args.text.len() > MAX_TEXT_BYTES || args.text.trim().is_empty() {
                return status(req, 400, "invalid text size");
            }
            if bank.active() != Some(args.voice.as_str()) {
                return status(req, 423, "voice locked");
            }
            match synthesis(&mut bank.voice, pipeline, &args.voice, &args.text) {
                Ok(wav) if validate_wav(&wav).is_ok() => send(req, 200, "audio/wav", wav),
                _ => status(req, 500, "synthesis failed"),
            }
        }
        (_, path) if path.starts_with("/v1/pack/unlock/") => {
            let id = path.trim_start_matches("/v1/pack/unlock/");
            if !bank.models().any(|entry| entry == id) {
                return status(req, 404, "unknown voice");
            }
            let id = id.to_owned();
            let Some((req, body)) = post(req, "application/octet-stream", aivis_voice_pack::MAX_PASSWORD) else { return; };
            let result = bank.unlock(&id, &body, ttl);
            drop(body);
            match result {
                Ok(()) => status(req, 204, ""),
                Err(_) => status(req, 403, "voice unlock failed"),
            }
        }
        _ => status(req, 404, "not found"),
    }
}

fn credential() -> Result<Zeroizing<Vec<u8>>> {
    // A random token comes from the game launcher over a private child stdin pipe.
    // Never put the token into command arguments or the environment of spawned helpers.
    let stdin = io::stdin();
    if stdin.is_terminal() {
        return Err("serve-game-pack requires a launcher token on piped stdin".into());
    }
    let mut auth = Zeroizing::new(Vec::with_capacity(7 + 130));
    auth.extend_from_slice(b"Bearer ");
    stdin.lock().take(130).read_until(b'\n', &mut auth)?;
    if auth.last() == Some(&b'\n') {
        auth.pop();
        if auth.last() == Some(&b'\r') { auth.pop(); }
    }
    let token = &auth[7..];
    if !(32..=128).contains(&token.len()) || !token.iter().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')) {
        return Err("launcher token must have 32–128 base64url characters".into());
    }
    Ok(auth)
}

pub(crate) fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(2).collect();
    let [bert, tokenizer, file, port, helper, dict, assets] = args.as_slice() else {
        return Err("Usage: serve-game-pack BERT TOKENIZER PACK PORT HELPER DICTIONARY TSQ_V6".into());
    };
    let port: u16 = port.to_str().ok_or("invalid port")?.parse()?;
    let ttl = match env::var("AIVIS_GAME_PACK_TTL_SECONDS") {
        Ok(value) => value.parse::<u64>()?,
        Err(env::VarError::NotPresent) => DEFAULT_TTL,
        Err(error) => return Err(error.into()),
    };
    if !(1..=3600).contains(&ttl) {
        return Err("AIVIS_GAME_PACK_TTL_SECONDS must be 1–3600".into());
    }
    let ttl = Duration::from_secs(ttl);
    let auth = credential()?;
    let mut bank = ProtectedBank::open(Path::new(file), Path::new(bert), Path::new(tokenizer))?;
    let mut pipeline = Some(Pipeline::open(Path::new(helper), Path::new(dict), Path::new(assets), Path::new(tokenizer))?);
    let listener = Server::http(("127.0.0.1", port)).map_err(|e| format!("listen: {e}"))?;
    eprintln!("local_tts_ready={}", listener.server_addr());
    loop {
        bank.tick();
        if let Some(req) = listener.recv_timeout(Duration::from_millis(200))? {
            handle(req, &mut bank, &mut pipeline, &auth, ttl);
        }
    }
}
