use serde_json::Value;
use std::{path::Path, sync::OnceLock};
use tiny_http::{Header, Request, Response};

static APPLIED: OnceLock<Policy> = OnceLock::new();
const LOCAL_WEB: &[&str] = &[
    "app://.",
    "https://aivis-project.com",
    "https://hub.aivis-project.com",
    "https://aivm-generator.aivis-project.com",
];
const EXTENSIONS: &[&str] = &[
    "chrome-extension://", "moz-extension://", "ms-browser-extension://", "safari-extension://",
];

#[derive(Default)]
struct Policy {
    all: bool,
    origins: Vec<String>,
}

pub(super) fn configure(path: Option<&Path>) -> std::io::Result<()> {
    let mut policy = Policy::default();
    if let Some(path) = path {
        if let Some(data) = super::profile_read(&path.join("setting.yml"))? {
            let settings: Value = serde_yaml_ng::from_slice(&data).map_err(std::io::Error::other)?;
            policy.all = match settings["cors_policy_mode"].as_str() {
                Some("localapps") => false,
                Some("all") => true,
                _ => return Err(std::io::Error::other("invalid cors_policy_mode")),
            };
            policy.origins = match &settings["allow_origin"] {
                Value::String(value) => value.split_whitespace().map(str::to_owned).collect(),
                Value::Array(origins) => origins.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
                _ => Vec::new(),
            };
        }
    }
    let _ = APPLIED.set(policy);
    Ok(())
}

pub(super) fn applied() -> (&'static str, String) {
    APPLIED.get().map_or(("localapps", String::new()), |policy| {
        (if policy.all { "all" } else { "localapps" }, policy.origins.join(" "))
    })
}

fn header_value<'a>(req: &'a Request, name: &'static str) -> Option<&'a str> {
    req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str())
}

fn localhost(origin: &str) -> bool {
    let Some((scheme, host)) = origin.split_once("://") else { return false };
    if scheme.is_empty() || !scheme.bytes().all(|b| b.is_ascii_alphabetic() || b"+-.".contains(&b))
        || host.contains('/')
    {
        return false;
    }
    let host = host.rsplit_once(':').filter(|(_, port)| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()))
        .map_or(host, |(host, _)| host);
    matches!(host, "localhost" | "127.0.0.1" | "[::1]") ||
        host.strip_suffix(".localhost").is_some_and(|sub| !sub.is_empty())
}

fn origin_allowed(policy: &Policy, origin: &str) -> bool {
    policy.all || LOCAL_WEB.contains(&origin) || localhost(origin)
        || policy.origins.iter().any(|candidate| candidate == origin || candidate == "*")
}

pub(super) fn reject(req: &Request) -> bool {
    APPLIED.get().zip(header_value(req, "Origin")).is_some_and(|(policy, origin)| {
        !origin_allowed(policy, origin) && !EXTENSIONS.iter().any(|ext| origin.starts_with(ext))
    })
}

fn preflight(req: &Request) -> Option<&str> {
    header_value(req, "Origin")?;
    header_value(req, "Access-Control-Request-Method").filter(|_| req.method().as_str() == "OPTIONS")
}

fn add<R: std::io::Read>(response: Response<R>, name: &str, value: &str) -> Response<R> {
    match Header::from_bytes(name, value) {
        Ok(header) => response.with_header(header),
        Err(_) => response,
    }
}

pub(super) fn try_preflight(req: Request) -> Result<(), Request> {
    let (Some(policy), Some(method), Some(origin)) = (APPLIED.get(), preflight(&req), header_value(&req, "Origin")) else {
        return Err(req);
    };
    if !origin_allowed(policy, origin) {
        let response = Response::from_string("Disallowed CORS origin").with_status_code(400);
        let _ = req.respond(response);
        return Ok(());
    }
    const METHODS: [&str; 7] = ["DELETE","GET","HEAD","OPTIONS","PATCH","POST","PUT"];
    let mut response = if METHODS.contains(&method) {
        Response::from_string("OK")
    } else {
        Response::from_string("Disallowed CORS method").with_status_code(400)
    };
    response = add(response, "Access-Control-Allow-Origin", origin);
    response = add(response, "Access-Control-Allow-Methods", "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT");
    response = add(response, "Access-Control-Max-Age", "600");
    response = add(response, "Access-Control-Allow-Credentials", "true");
    response = add(response, "Vary", "Origin");
    if let Some(headers) = header_value(&req, "Access-Control-Request-Headers") {
        response = add(response, "Access-Control-Allow-Headers", headers);
    }
    let _ = req.respond(response);
    Ok(())
}

pub(super) fn respond<R: std::io::Read>(req: Request, mut response: Response<R>) {
    if let Some((policy, origin)) = APPLIED.get().zip(header_value(&req, "Origin")) {
        if origin_allowed(policy, origin) {
            response = add(response, "Access-Control-Allow-Origin", origin);
            response = add(response, "Access-Control-Allow-Credentials", "true");
            response = add(response, "Vary", "Origin");
        }
    }
    let _ = req.respond(response);
}
