//! Managed user dictionary word routes.
//!
//! Surface normalization supports only the bounded Japanese identity subset;
//! unsupported raw surfaces are rejected, not approximated.

use super::{Pipeline, dictionary_fail as fail, managed_entries, send};
use super::super::user_dictionary::{Dictionary, Error, UserDictWord, WordProperty};
use super::super::user_dictionary_store::Edit;
use std::io;
use tiny_http::{Method, Request, Response};

const COLLECTION: &str = "/user_dict_word";
const ITEM_PREFIX: &str = "/user_dict_word/";
const MAX_QUERY_BYTES: usize = 16 * 1024;
const DENY: &str = include_str!("dictionary_identity_deny.txt");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rejection(u16, &'static str);
type RouteResult<T> = Result<T, Rejection>;
const NOT_FOUND: Rejection = Rejection(404, "not found");
const WRONG_METHOD: Rejection = Rejection(405, "method not allowed");
const MISSING_KEY: Rejection = Rejection(422, "UUID に該当する単語が見つかりませんでした。");
const INVALID_QUERY: Rejection = Rejection(422, "invalid dictionary word query");
const QUERY_TOO_LARGE: Rejection = Rejection(422, "dictionary word query too large");
const INVALID_WORD: Rejection = Rejection(422, "invalid dictionary word");
const UNSUPPORTED_SURFACE: Rejection = Rejection(422, "unsupported surface");
const INTERNAL: Rejection = Rejection(500, "dictionary edit failed");

pub(super) fn is_route(path: &str) -> bool {
    path == COLLECTION || path.starts_with(ITEM_PREFIX)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action<'a> {
    Add,
    Update(&'a str),
    Delete(&'a str),
}

fn action<'a>(path: &'a str, method: &Method) -> RouteResult<Action<'a>> {
    if path == COLLECTION {
        return if method == &Method::Post { Ok(Action::Add) } else { Err(WRONG_METHOD) };
    }
    let key = path.strip_prefix(ITEM_PREFIX).ok_or(NOT_FOUND)?;
    if key.is_empty() || key.contains('/') {
        return Err(NOT_FOUND);
    }
    let action = match method {
        Method::Put => Action::Update(key),
        Method::Delete => Action::Delete(key),
        _ => return Err(WRONG_METHOD),
    };
    Ok(action)
}

fn decode(raw: &str) -> RouteResult<String> {
    fn hex(byte: u8) -> Option<u8> {
        Some(match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            _ => return None,
        })
    }
    let mut bytes = raw.bytes();
    let mut decoded = Vec::with_capacity(raw.len());
    while let Some(byte) = bytes.next() {
        decoded.push(match byte {
            b'+' => b' ',
            b'%' => {
                let high = bytes.next().and_then(hex).ok_or(INVALID_QUERY)?;
                let low = bytes.next().and_then(hex).ok_or(INVALID_QUERY)?;
                (high << 4) | low
            }
            _ => byte,
        });
    }
    String::from_utf8(decoded).map_err(|_| INVALID_QUERY)
}

fn property(query: &str) -> RouteResult<WordProperty> {
    if query.len() > MAX_QUERY_BYTES {
        return Err(QUERY_TOO_LARGE);
    }
    let mut p = WordProperty {
        surface: Vec::new(),
        pronunciation: Vec::new(),
        accent_type: Vec::new(),
        word_type: "PROPER_NOUN".into(),
        priority: 5,
    };
    for pair in query.split('&') {
        let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
        let key = decode(key)?;
        let value = decode(value)?;
        match key.as_str() {
            "surface" => p.surface.push(value),
            "pronunciation" => p.pronunciation.push(value),
            "accent_type" => p.accent_type.push(value.parse::<i64>().map_err(|_| INVALID_QUERY)?),
            "priority" => p.priority = value.parse::<i64>().map_err(|_| INVALID_QUERY)?,
            "word_type" => p.word_type = value,
            _ => {}
        }
    }
    let n = p.surface.len();
    if n == 0 || n != p.pronunciation.len() || n != p.accent_type.len() {
        return Err(INVALID_QUERY);
    }
    Ok(p)
}

// Deliberately not a Unicode-block allowlist or a normalization routine.
const ORDINARY_KANA: &str = concat!(
    "ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞ",
    "ただちぢっつづてでとどなにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめもゃやゅゆょよらりるれろゎわをんゔ",
    "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾ",
    "タダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロヮワヲンヴー",
);

fn bounded_identity(surface: &str, deny: &str) -> Option<String> {
    if surface.is_empty() || surface.len() > MAX_QUERY_BYTES
        || !surface.chars().all(|ch| matches!(ch, '\u{4e00}'..='\u{9fff}') || ORDINARY_KANA.contains(ch))
        || deny.lines().any(|key| !key.is_empty() && surface.contains(key))
    {
        return None;
    }
    Some(surface.to_owned())
}

fn word_json(query: &str) -> RouteResult<serde_json::Value> {
    let word = UserDictWord::from_word_property_with(property(query)?, |s| bounded_identity(s, DENY))
        .map_err(|error| match error {
            Error::UnsupportedNormalization(_) => UNSUPPORTED_SURFACE,
            _ => INVALID_WORD,
        })?;
    serde_json::to_value(&word).map_err(|_| INTERNAL)
}

#[cfg(windows)]
fn os_random(bytes: &mut [u8; 16]) -> io::Result<()> {
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(algorithm: *mut std::ffi::c_void, buffer: *mut u8, len: u32, flags: u32) -> i32;
    }
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    // SAFETY: bytes is exclusively writable for all 16 bytes during the call.
    // The system-preferred flag requires a null algorithm handle.
    let status = unsafe {
        BCryptGenRandom(std::ptr::null_mut(), bytes.as_mut_ptr(), 16, BCRYPT_USE_SYSTEM_PREFERRED_RNG)
    };
    if status >= 0 { Ok(()) } else { Err(io::ErrorKind::Other.into()) }
}

#[cfg(unix)]
fn os_random(bytes: &mut [u8; 16]) -> io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(bytes)
}

#[cfg(not(any(unix, windows)))]
fn os_random(_: &mut [u8; 16]) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

fn new_uuid(fill: impl FnOnce(&mut [u8; 16]) -> io::Result<()>) -> RouteResult<String> {
    let mut bytes = [0; 16];
    fill(&mut bytes).map_err(|_| INTERNAL)?;
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = bytes;
    Ok(format!("{a:02x}{b:02x}{c:02x}{d:02x}-{e:02x}{f:02x}-{g:02x}{h:02x}-{i:02x}{j:02x}-{k:02x}{l:02x}{m:02x}{n:02x}{o:02x}{p:02x}"))
}

enum Mutation<'a> {
    Add { key: String, json: serde_json::Value, reply: Vec<u8> },
    Update { key: &'a str, json: serde_json::Value },
    Delete { key: &'a str },
}

fn prepare<'a>(
    action: Action<'a>,
    query: &str,
    entries: &Dictionary,
    fill: impl FnOnce(&mut [u8; 16]) -> io::Result<()>,
) -> RouteResult<Mutation<'a>> {
    let present = |key: &str| entries.iter().any(|(stored, _)| stored.as_str() == key);
    match action {
        Action::Add => {
            let json = word_json(query)?;
            let key = new_uuid(fill)?;
            if present(&key) {
                return Err(INTERNAL);
            }
            let reply = serde_json::to_vec(&key).map_err(|_| INTERNAL)?;
            Ok(Mutation::Add { key, json, reply })
        }
        Action::Update(key) | Action::Delete(key) if !present(key) => Err(MISSING_KEY),
        Action::Update(key) => Ok(Mutation::Update { key, json: word_json(query)? }),
        Action::Delete(key) => Ok(Mutation::Delete { key }),
    }
}

pub(super) fn handle(req: Request, pipeline: Option<&mut Pipeline>) {
    let Some(pipeline) = pipeline else { return fail(req, 404, "not found"); };
    let Some(entries) = managed_entries(pipeline) else { return fail(req, 404, "not found"); };
    let (path, query) = req.url().split_once('?').unwrap_or((req.url(), ""));
    let decoded = if let Some(key) = path.strip_prefix(ITEM_PREFIX) {
        format!("{ITEM_PREFIX}{}", super::official::decode_form(&key.replace('+', "%2B")))
    } else {
        path.to_owned()
    };
    let path = decoded.as_str();
    let mutation = match action(path, req.method()).and_then(|op| prepare(op, query, entries, os_random)) {
        Ok(mutation) => mutation,
        Err(Rejection(status, message)) => return fail(req, status, message),
    };
    let result = match mutation {
        Mutation::Add { key, json, reply } =>
            pipeline.edit(Edit::Add {uuid:key,word:&json}).map(|()| Some(reply)),
        Mutation::Update { key, json } =>
            pipeline.edit(Edit::Update {uuid:key,word:&json}).map(|()| None),
        Mutation::Delete { key } => pipeline.edit(Edit::Delete {uuid:key}).map(|()| None),
    };
    match result {
        Ok(Some(reply)) => send(req, 200, "application/json", reply),
        Ok(None) => { super::cors::respond(req, Response::empty(204u16)); }
        Err(_) => fail(req, INTERNAL.0, INTERNAL.1),
    }
}

// local gate (pending): authenticated add -> both GET projections -> update ->
// isolated-profile restart (confirm the update) -> delete -> missing-key 422.
// Retain auth, unmanaged and import regressions and the held-out surface oracle.
#[cfg(test)]
mod tests {
    use super::*;

    const QUERY: &str = "surface=猫&pronunciation=ネコ&accent_type=1";
    const KEY: &str = "00000000-0000-0000-0000-000000000001";

    #[test]
    fn ordered_compound_query_and_defaults() {
        let query = "surface=海&pronunciation=ウミ&accent_type=2&pronunciation=ネコ&surface=猫&accent_type=1";
        let word = word_json(query).unwrap();
        assert_eq!(word["surface"], "海猫");
        assert_eq!(word["stem"], serde_json::json!(["海", "猫"]));
        assert_eq!(word["pronunciation"], serde_json::json!(["ウミ", "ネコ"]));
        assert_eq!(word["accent_type"], serde_json::json!([2, 1]));
        assert_eq!(word["priority"], 5);
        assert_eq!(word["word_type"], "PROPER_NOUN");
    }

    #[test]
    fn strict_query_byte_decoding() {
        assert_eq!(decode("a+b%26c%3dd%2B%2526").unwrap(), "a b&c=d+%26");
        let parsed = property("sur%66ace=a%26b=c&pronunciation=%E3%83%8D&accent_type=0").unwrap();
        assert_eq!(parsed.surface, ["a&b=c"]);
        assert_eq!(parsed.pronunciation, ["ネ"]);
        for bad in ["%", "%A", "%G0", "%80", "%C0%AF", "%ED%A0%80", "%E3%81"] {
            assert_eq!(decode(bad), Err(INVALID_QUERY));
            assert_eq!(property(&format!("{QUERY}&ignored={bad}")), Err(INVALID_QUERY));
        }
        assert_eq!(property(&format!("{QUERY}&%FF=x")), Err(INVALID_QUERY));
    }

    #[test]
    fn raw_query_cap_precedes_decoding() {
        let at_cap = format!("{QUERY}&{}", "x".repeat(MAX_QUERY_BYTES - QUERY.len() - 1));
        assert!(property(&at_cap).is_ok());
        assert_eq!(property(&(at_cap + "%")), Err(QUERY_TOO_LARGE));
    }

    #[test]
    fn empty_or_unequal_lists_are_rejected() {
        assert_eq!(property(""), Err(INVALID_QUERY));
        for extra in ["surface=海", "pronunciation=ウミ", "accent_type=0"] {
            assert_eq!(property(&format!("{QUERY}&{extra}")), Err(INVALID_QUERY));
        }
    }

    #[test]
    fn checked_integers_and_schema_validation() {
        for extra in ["accent_type=9223372036854775808", "priority=-9223372036854775809"] {
            assert_eq!(property(&format!("{QUERY}&{extra}")), Err(INVALID_QUERY));
        }
        for extra in ["priority=11", "priority=-1", "word_type=UNKNOWN"] {
            assert_eq!(word_json(&format!("{QUERY}&{extra}")), Err(INVALID_WORD));
        }
        for query in ["surface=猫&pronunciation=ネコ&accent_type=3",
                      "surface=猫&pronunciation=ねこ&accent_type=1"] {
            assert_eq!(word_json(query), Err(INVALID_WORD));
        }
        assert!(word_json(&format!("{QUERY}&priority=10&word_type=COMMON_NOUN")).is_ok());
    }

    #[test]
    fn identity_surface_and_denied_boundaries() {
        let ordinary = "猫ねこキャットー";
        assert_eq!(bounded_identity(ordinary, DENY).as_deref(), Some(ordinary));
        for bad in ["國", "一", "ゐ", "ヱ", "か\u{3099}", "゛", "ゝ", "ヽ"] {
            let query = format!("surface={bad}&pronunciation=ネコ&accent_type=1");
            assert_eq!(word_json(&query), Err(UNSUPPORTED_SURFACE));
        }
        let p = property("surface=海&surface=猫&pronunciation=ウミ&pronunciation=ネコ&accent_type=0&accent_type=0").unwrap();
        assert!(matches!(
            UserDictWord::from_word_property_with(p, |s| bounded_identity(s, "海猫\n")),
            Err(Error::UnsupportedNormalization(_))
        ));
    }

    #[test]
    fn uuid_v4_and_rng_failure_or_collision_fail_closed() {
        let fill = |bytes: &mut [u8; 16]| { bytes.fill(0xff); Ok(()) };
        let key = new_uuid(fill).unwrap();
        assert_eq!(key, "ffffffff-ffff-4fff-bfff-ffffffffffff");
        let word = UserDictWord::from_word_property_with(property(QUERY).unwrap(), |s| bounded_identity(s, DENY)).unwrap();
        let entries = vec![(key, word)];
        let before = entries.clone();
        assert!(matches!(prepare(Action::Add, QUERY, &entries, fill), Err(INTERNAL)));
        assert!(matches!(prepare(Action::Add, QUERY, &entries, |bytes| {
            bytes[0] = 42;
            Err(io::ErrorKind::UnexpectedEof.into())
        }), Err(INTERNAL)));
        assert_eq!(entries, before);
    }

    #[test]
    fn wrong_methods_and_malformed_paths_never_produce_an_action() {
        let item = format!("{ITEM_PREFIX}{KEY}");
        assert_eq!(action(COLLECTION, &Method::Post), Ok(Action::Add));
        assert_eq!(action(&item, &Method::Put), Ok(Action::Update(KEY)));
        assert_eq!(action(&item, &Method::Delete), Ok(Action::Delete(KEY)));
        for method in [Method::Get, Method::Put, Method::Delete] {
            assert_eq!(action(COLLECTION, &method), Err(WRONG_METHOD));
        }
        for method in [Method::Get, Method::Post] {
            assert_eq!(action(&item, &method), Err(WRONG_METHOD));
        }
        for path in [ITEM_PREFIX.to_owned(), format!("{item}/"), format!("{item}/extra"), "/user_dict_words".into()] {
            assert_eq!(action(&path, &Method::Delete), Err(NOT_FOUND));
        }
        assert_eq!(action("/user_dict_word/%30", &Method::Delete), Ok(Action::Delete("%30")));
    }

    #[test]
    fn missing_exact_key_does_not_prepare_an_edit() {
        let word = UserDictWord::from_word_property_with(property(QUERY).unwrap(), |s| bounded_identity(s, DENY)).unwrap();
        let stored = "ABCDEF00-0000-0000-0000-000000000001";
        let missing = "abcdef00-0000-0000-0000-000000000001";
        let entries = vec![(stored.to_owned(), word)];
        let before = entries.clone();
        let path = format!("{ITEM_PREFIX}{missing}");
        let no_rng = |_: &mut [u8; 16]| panic!("no UUID should be generated");
        for method in [Method::Put, Method::Delete] {
            let op = action(&path, &method).unwrap();
            assert!(matches!(prepare(op, QUERY, &entries, no_rng), Err(MISSING_KEY)));
            assert!(matches!(prepare(op, QUERY, &Vec::new(), no_rng), Err(MISSING_KEY)));
        }
        assert_eq!(entries, before);
    }
}

#[cfg(test)]
#[test]
fn bounded_surface_matches_pinned_oracle_samples() {
    let Some(path)=std::env::var_os("AIVIS_IDENTITY_SURFACE_ORACLE") else {return;};
    let evidence:serde_json::Value=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(evidence["mismatches"].as_array().unwrap().is_empty());
    let cases=evidence["cases"].as_array().unwrap();
    let count=cases.iter().filter(|v| {
        let surface=v.as_str().unwrap();
        bounded_identity(surface,DENY).is_some()
    }).count();
    assert!(count>=850,"insufficient coverage: {count}");
    eprintln!("Bounded identity: {count}/{} pinned samples admitted without divergence",cases.len());
}
