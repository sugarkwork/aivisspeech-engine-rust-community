//! User dictionary data and CSV compatibility for the isolated Rust pilot.
//! Property normalization requires the delegated Style-Bert-VITS2 + jaconv pipeline.
//! Without it, construction returns the untouched properties, not an approximate word.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashMap, fmt::Write};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Field(&'static str), Csv(&'static str, &'static str), Kana(&'static str, &'static str),
    UnknownPos, InvalidWordType, ContextId, Cost, AccentLength, Accent(usize, i64, i64),
    PropertyLength, EmptyProperty, UnsupportedNormalization(WordProperty), LegacyEmptyAccent,
    ImportKey(String), ImportPos(String), ImportRule(String),
}
type Result<T> = std::result::Result<T, Error>;
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WordType {
    ProperNoun, LocationName, OrganizationName, PersonName, PersonFamilyName,
    PersonGivenName, CommonNoun, Verb, Adjective, Suffix,
}
use self::WordType::*;
type PosRow = (WordType, i64, [&'static str; 4], [i64; 11]);
static ROWS: [PosRow; 10] = [
    (ProperNoun, 1348, ["名詞","固有名詞","一般","*"], [-988,3488,4768,6048,7328,8609,8734,8859,8984,9110,14176]),
    (LocationName, 1353, ["名詞","固有名詞","地域","一般"], [147,4350,5403,6456,7509,8562,8778,8994,9210,9427,13960]),
    (OrganizationName, 1352, ["名詞","固有名詞","組織","*"], [1691,4087,4808,5530,6251,6973,7420,7867,8314,8762,13887]),
    (PersonName, 1349, ["名詞","固有名詞","人名","一般"], [515,516,2253,3990,5727,7464,8098,8732,9366,10000,10001]),
    (PersonFamilyName, 1350, ["名詞","固有名詞","人名","姓"], [1991,4126,4974,5823,6672,7521,8001,8481,8961,9442,12808]),
    (PersonGivenName, 1351, ["名詞","固有名詞","人名","名"], [2209,3772,4905,6038,7171,8304,8728,9152,9576,10000,13842]),
    (CommonNoun, 1345, ["名詞","一般","*","*"], [-4445,49,1473,2897,4321,5746,6554,7362,8170,8979,15001]),
    (Verb, 642, ["動詞","自立","*","*"], [3100,6160,6360,6561,6761,6962,7414,7866,8318,8771,13433]),
    (Adjective, 20, ["形容詞","自立","*","*"], [1527,3266,3561,3857,4153,4449,5149,5849,6549,7250,10001]),
    (Suffix, 1358, ["名詞","接尾","一般","*"], [4399,5373,6041,6710,7378,8047,9440,10834,12228,13622,15847]),
];
const POS: [&str; 4] = ["part_of_speech","part_of_speech_detail_1","part_of_speech_detail_2","part_of_speech_detail_3"];
const TEXT_VECTORS: [&str; 3] = ["stem", "yomi", "pronunciation"];
const INTS: [&str; 2] = ["accent_type", "mora_count"];
const INFLECTION: [&str; 2] = ["inflectional_type", "inflectional_form"];
const RULE: &str = "accent_associative_rule";
fn row(id: i64) -> Result<&'static PosRow> { ROWS.iter().find(|r| r.1 == id).ok_or(Error::ContextId) }
fn priority(p: i64) -> Result<i64> { (0..=10).contains(&p).then_some(p).ok_or(Error::Field("priority")) }
fn nearest(id: i64, cost: f64) -> Result<i64> {
    if !(-32768.0..=32767.0).contains(&cost) { return Err(Error::Cost); }
    let distances = row(id)?.3.iter().map(|c| (*c as f64 - cost).abs());
    Ok(10 - distances.enumerate().min_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as i64)
}
pub fn cost2priority(id: i64, cost: i64) -> Result<i64> { nearest(id, cost as f64) }
pub fn priority2cost(id: i64, p: i64) -> Result<i64> { let i = 10 - priority(p)?; Ok(row(id)?.3[i as usize]) }
fn integer(v: &Value) -> Option<i64> {
    match v {
        Value::Bool(b) => Some(*b as i64),
        Value::String(s) => s.trim().parse().ok().or_else(|| {
            let (n, f) = s.trim().split_once('.')?;
            if !f.is_empty() && f.bytes().all(|b| b == b'0') { n.parse().ok() } else { None }
        }),
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().filter(|_| n.is_f64()).and_then(|x| {
            (x.fract() == 0.0 && x >= i64::MIN as f64 && x < -(i64::MIN as f64)).then_some(x as i64)
        })),
        _ => None,
    }
}
fn int(v: &Value, k: &'static str) -> Result<i64> { integer(v).ok_or(Error::Field(k)) }
fn text<'a>(v: &'a Value, k: &'static str) -> Result<&'a str> { v.as_str().ok_or(Error::Field(k)) }
fn csv(v: &Value, k: &'static str) -> Result<String> {
    let s = text(v, k)?;
    for (bad, why) in [("\n","newline"),("\r","newline"),("\0","null"),(",","comma"),("\"","quote")] {
        if s.contains(bad) { return Err(Error::Csv(k, why)); }
    }
    Ok(s.to_owned())
}
fn wide(s: String) -> String {
    if s == "*" { return s; }
    s.chars().map(|c| if ('!'..='~').contains(&c) { char::from_u32(c as u32 + 0xfee0).unwrap() } else { c }).collect()
}
fn kana_char(c: char) -> bool { ('ァ'..='ヴ').contains(&c) || c == 'ー' }
fn kana(v: &Value, k: &'static str) -> Result<String> {
    let s = csv(v, k)?;
    if s.is_empty() || !s.chars().all(kana_char) { return Err(Error::Kana(k, "range")); }
    let chars: Vec<_> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let small = |x| "ァィゥェォャュョヮ".contains(x);
        if (small(c) || c == 'ッ') && chars.get(i + 1).is_some_and(|&n| small(n) || (c == 'ッ' && n == 'ッ')) {
            return Err(Error::Kana(k, "consecutive small kana"));
        }
        if c == 'ヮ' && i != 0 && !matches!(chars[i - 1], 'ク' | 'グ') { return Err(Error::Kana(k, "ヮ position")); }
    }
    Ok(s)
}
pub fn mora_count(s: &str) -> i64 {
    let (mut chars, mut count) = (s.chars().peekable(), 0);
    while let Some(a) = chars.next() {
        let pair = chars.peek().is_some_and(|&b| {
            [("イ","ェ"),("ヴ","ャュョ"),("クグトド","ゥ"),("テデ","ィャュョ"),("デ","ェ"),("クグ","ヮ"),
             ("キシチニヒミリギジヂビピ","ェャュョ"),("シ","ィ"),
             ("クツフヴグ","ァ"),("ウクスツフヴグズ","ィ"),("ウクツフヴグ","ェォ"),("フ","ュ")]
                .iter().any(|&(first, second)| first.contains(a) && second.contains(b))
        });
        if pair { chars.next(); }
        if pair || kana_char(a) { count += 1; }
    }
    count
}
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct UserDictWord {
    pub surface: String, pub priority: i64, pub context_id: i64,
    pub part_of_speech: String, pub part_of_speech_detail_1: String, pub part_of_speech_detail_2: String,
    pub part_of_speech_detail_3: String, pub word_type: WordType,
    pub inflectional_type: String, pub inflectional_form: String,
    pub stem: Vec<String>, pub yomi: Vec<String>, pub pronunciation: Vec<String>,
    pub accent_type: Vec<i64>, pub mora_count: Vec<i64>, pub accent_associative_rule: String,
}
impl UserDictWord {
    fn pos(&self) -> [&str; 4] {
        [&self.part_of_speech, &self.part_of_speech_detail_1, &self.part_of_speech_detail_2, &self.part_of_speech_detail_3]
    }
    pub fn from_compound(v: &Value) -> Result<Self> {
        let obj = v.as_object().ok_or(Error::Field("word"))?;
        let [p0,p1,p2,p3] = POS;
        let surface = wide(csv(&v["surface"], "surface")?);
        let priority = priority(int(&v["priority"], "priority")?)?;
        let context_id = obj.get("context_id").map_or(Ok(1348), |v| int(v, "context_id"))?;
        let [part_of_speech, part_of_speech_detail_1, part_of_speech_detail_2, part_of_speech_detail_3] =
            [csv(&v[p0], p0)?, csv(&v[p1], p1)?, csv(&v[p2], p2)?, csv(&v[p3], p3)?];
        if let Some(w) = obj.get("word_type") { serde_json::from_value::<WordType>(w.clone()).map_err(|_| Error::InvalidWordType)?; }
        let [inflectional_type, inflectional_form] = [csv(&v[INFLECTION[0]], INFLECTION[0])?, csv(&v[INFLECTION[1]], INFLECTION[1])?];
        let strings = |k: &'static str, parse: fn(&Value, &'static str) -> Result<String>| -> Result<Vec<String>> {
            v[k].as_array().ok_or(Error::Field(k))?.iter().map(|x| parse(x, k)).collect()
        };
        let integers = |k: &'static str| -> Result<Vec<i64>> {
            v[k].as_array().ok_or(Error::Field(k))?.iter().map(|x| int(x, k)).collect()
        };
        let (stem, yomi, pronunciation) = (strings("stem", |x,k| csv(x,k).map(wide))?, strings("yomi", kana)?, strings("pronunciation", kana)?);
        let accent_type = integers("accent_type")?;
        let mut mora_count = if obj.contains_key("mora_count") { integers("mora_count")? } else { vec![] };
        let accent_associative_rule = csv(&v[RULE], RULE)?;
        let pos = [part_of_speech.as_str(), &part_of_speech_detail_1, &part_of_speech_detail_2, &part_of_speech_detail_3];
        let word_type = ROWS.iter().find(|r| r.2 == pos).ok_or(Error::UnknownPos)?.0;
        let generated: Vec<_> = pronunciation.iter().map(|s| self::mora_count(s)).collect();
        let sum = |xs: &[i64]| xs.iter().map(|&x| i128::from(x)).sum::<i128>();
        if sum(&mora_count) != sum(&generated) { mora_count = generated; }
        if accent_type.len() != mora_count.len() { return Err(Error::AccentLength); }
        for (i, (&a, &m)) in accent_type.iter().zip(&mora_count).enumerate() {
            if !(0..=m).contains(&a) { return Err(Error::Accent(i, a, m)); }
        }
        Ok(Self { surface, priority, context_id, part_of_speech, part_of_speech_detail_1, part_of_speech_detail_2,
            part_of_speech_detail_3, word_type, inflectional_type, inflectional_form, stem, yomi, pronunciation, accent_type, mora_count, accent_associative_rule })
    }
    /// API compatibility model, not repository migration: discard the scalar mora count.
    pub fn from_legacy(mut v: Value) -> Result<Self> {
        if !v.is_object() { return Err(Error::Field("word")); }
        text(&v["surface"], "surface")?; priority(int(&v["priority"], "priority")?)?;
        if v.get("context_id").is_some() { int(&v["context_id"], "context_id")?; }
        for k in POS.into_iter().chain(INFLECTION).chain(TEXT_VECTORS) { text(&v[k], k)?; }
        let accent = int(&v["accent_type"], "accent_type")?;
        if !v["mora_count"].is_null() { int(&v["mora_count"], "mora_count")?; }
        text(&v[RULE], RULE)?;
        let obj = v.as_object_mut().unwrap(); obj.remove("word_type"); obj.remove("mora_count");
        for k in TEXT_VECTORS { v[k] = json!([v[k].take()]); }
        v["accent_type"] = json!([accent]);
        Self::from_compound(&v)
    }
    /// The projection loses phrase boundaries and all but the first accent.
    pub fn to_legacy(&self) -> Result<Value> {
        let mut v = json!(self);
        v.as_object_mut().unwrap().remove("word_type");
        for (k, phrases) in TEXT_VECTORS.into_iter().zip([&self.stem, &self.yomi, &self.pronunciation]) { v[k] = json!(phrases.concat()); }
        v["accent_type"] = json!(self.accent_type.first().ok_or(Error::LegacyEmptyAccent)?);
        v["mora_count"] = json!(self.mora_count.iter().sum::<i64>());
        Ok(v)
    }
    pub fn from_word_property(p: WordProperty) -> Result<Self> { Self::from_word_property_with(p, |_| None) }
    /// The callback must perform normalize_text followed by h2z(kana=false, ascii=true, digit=true).
    pub fn from_word_property_with(p: WordProperty, normalize_and_h2z: impl FnOnce(&str) -> Option<String>) -> Result<Self> {
        let n = p.surface.len();
        if n != p.pronunciation.len() || n != p.accent_type.len() { return Err(Error::PropertyLength); }
        if n == 0 { return Err(Error::EmptyProperty); }
        let typ = serde_json::from_value::<WordType>(json!(p.word_type)).map_err(|_| Error::InvalidWordType)?;
        priority(p.priority)?;
        let &(_, id, [p0,p1,p2,p3], _) = ROWS.iter().find(|r| r.0 == typ).unwrap();
        let Some(surface) = normalize_and_h2z(&p.surface.concat()) else { return Err(Error::UnsupportedNormalization(p)); };
        Self::from_compound(&json!({
            "surface":surface, "priority":p.priority, "context_id":id, "word_type":typ,
            "part_of_speech":p0, "part_of_speech_detail_1":p1, "part_of_speech_detail_2":p2, "part_of_speech_detail_3":p3,
            "inflectional_type":"*", "inflectional_form":"*", "stem":p.surface, "yomi":p.pronunciation,
            "pronunciation":p.pronunciation, "accent_type":p.accent_type, "accent_associative_rule":"*"
        }))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WordProperty {
    pub surface: Vec<String>, pub pronunciation: Vec<String>, pub accent_type: Vec<i64>, pub word_type: String, pub priority: i64,
}
pub type Dictionary = Vec<(String, UserDictWord)>;
/// Repository load semantics on already parsed entries, in the caller's JSON key order.
pub fn decode_dictionary(mut entries: Vec<(String, Value)>) -> Result<Dictionary> {
    let parse = |(k, v): &(String, Value)| Ok((k.clone(), UserDictWord::from_compound(v)?));
    if let Ok(mut words) = entries.iter().map(parse).collect::<Result<Dictionary>>() {
        for (_, w) in &mut words { if w.stem == ["*"] && !w.surface.is_empty() { w.stem[0] = w.surface.clone(); } }
        return Ok(words);
    }
    for (_, v) in &mut entries {
        if !v.is_object() { return Err(Error::Field("word")); }
        if v["context_id"].is_null() { v["context_id"] = json!(1348); }
        if v["priority"].is_null() {
            let id = v["context_id"].as_f64().filter(|n| n.fract() == 0.0).ok_or(Error::ContextId)? as i64;
            v["priority"] = json!(nearest(id, v["cost"].as_f64().or_else(|| v["cost"].as_bool().map(|b| b as u8 as f64)).ok_or(Error::Cost)?)?);
        }
        if v["stem"].as_str() == Some("*") && v["surface"].is_string() { v["stem"] = v["surface"].clone(); }
        for k in TEXT_VECTORS { if v[k].is_string() { v[k] = json!([v[k].take()]); } }
        for k in INTS { if v[k].is_i64() || v[k].is_u64() || v[k].is_boolean() { v[k] = json!([v[k].take()]); } }
    }
    entries.iter().map(parse).collect()
}
pub fn manager_csv<'a>(words: impl IntoIterator<Item = &'a UserDictWord>) -> Result<String> {
    let mut out = String::new();
    for w in words {
        let [p0,p1,p2,p3] = w.pos(); let id = w.context_id; let cost = priority2cost(id, w.priority)?;
        let accents = w.accent_type.iter().zip(&w.mora_count).map(|(a,m)| format!("{a}/{m}")).collect::<Vec<_>>().join(":");
        writeln!(out, "{},{id},{id},{cost},{p0},{p1},{p2},{p3},{},{},{},{},{},{accents},{}", w.surface,
            w.inflectional_type, w.inflectional_form, w.stem.join(":"), w.yomi.join(":"), w.pronunciation.join(":"), w.accent_associative_rule).unwrap();
    }
    Ok(out)
}
pub fn merge_dictionary(old: Dictionary, incoming: Dictionary, overwrite: bool) -> Dictionary {
    let (first, last) = if overwrite { (old, incoming) } else { (incoming, old) };
    let (mut slots, mut merged): (HashMap<_, _>, Dictionary) = (HashMap::new(), Vec::new());
    for (key, word) in first.into_iter().chain(last) {
        let i = *slots.entry(key.clone()).or_insert(merged.len());
        if i == merged.len() { merged.push((key, word)); } else { merged[i].1 = word; }
    }
    merged
}
pub fn import_dictionary(old: Dictionary, incoming: Dictionary, overwrite: bool) -> Result<Dictionary> {
    for (key, word) in &incoming {
        let hex = key.replace("urn:", "").replace("uuid:", "");
        let hex = hex.trim_matches(&['{', '}'][..]).replace('-', "");
        if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) { return Err(Error::ImportKey(key.clone())); }
        let (typ, _, pos, _) = row(word.context_id)?;
        if word.pos() != *pos { return Err(Error::ImportPos(key.clone())); }
        if word.accent_associative_rule != "*" && (matches!(*typ, Verb | Adjective) ||
            !matches!(word.accent_associative_rule.as_str(), "C1" | "C2" | "C3" | "C4" | "C5")) { return Err(Error::ImportRule(key.clone())); }
    }
    Ok(merge_dictionary(old, incoming, overwrite))
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Value { json!({"surface":" A!", "priority":10, "part_of_speech":"名詞", "part_of_speech_detail_1":"一般", "part_of_speech_detail_2":"*", "part_of_speech_detail_3":"*", "inflectional_type":"*", "inflectional_form":"*", "stem":["A:","*"], "yomi":["キ","ア"], "pronunciation":["キャ","アー"], "accent_type":[2,1], "mora_count":[2,1], "accent_associative_rule":"C1"}) }
    #[test] fn compound_and_legacy() {
        let w = UserDictWord::from_compound(&fixture()).unwrap(); assert_eq!(w.mora_count, [2,1]); assert_eq!(mora_count("キャデェクヮフュ"), 4);
        let mut v = w.to_legacy().unwrap(); assert_eq!(v["stem"], "Ａ：*"); assert_eq!(v["yomi"], "キア"); assert_eq!(v["pronunciation"], "キャアー"); assert_eq!(v["accent_type"], 2); assert_eq!(v["mora_count"], 3);
        v["mora_count"] = Value::Null; let one = UserDictWord::from_legacy(v.clone()).unwrap(); assert_eq!(one.mora_count, [3]);
        v["mora_count"] = json!(99); v["stem"] = json!("*"); v["context_id"] = Value::Null; v["cost"] = json!(14176);
        let migrated = |v| decode_dictionary(vec![("key".into(), v)]).unwrap().pop().unwrap().1;
        assert_eq!(migrated(v.clone()).priority, 10); v["priority"] = Value::Null; let m = migrated(v); assert_eq!((m.priority, m.stem, m.yomi), (0, vec![w.surface], vec!["キア".into()]));
    }
    #[test] fn pos_defaults_and_properties() {
        let mut v = fixture(); v["word_type"] = json!("VERB"); let w = UserDictWord::from_compound(&v).unwrap(); assert_eq!((w.word_type,w.context_id), (CommonNoun,1348));
        v["word_type"] = json!("invalid"); assert_eq!(UserDictWord::from_compound(&v), Err(Error::InvalidWordType)); v["word_type"] = json!("VERB"); v[POS[3]] = json!("一般"); assert_eq!(UserDictWord::from_compound(&v), Err(Error::UnknownPos));
        let p = WordProperty { surface:vec!["語".into()], pronunciation:vec!["ゴ".into()], accent_type:vec![1], word_type:"COMMON_NOUN".into(), priority:0 };
        assert_eq!(UserDictWord::from_word_property(p.clone()), Err(Error::UnsupportedNormalization(p.clone())));
        assert_eq!(UserDictWord::from_word_property_with(p, |s| Some(s.to_owned())).unwrap().context_id, 1345);
    }
    #[test] fn costs_and_csv() {
        assert_eq!(priority2cost(1348,0), Ok(14176)); assert_eq!(priority2cost(1348,10), Ok(-988)); assert_eq!(cost2priority(1348,1250), Ok(10));
        let w = UserDictWord::from_compound(&fixture()).unwrap(); assert_eq!(manager_csv([&w]).unwrap(), " Ａ！,1348,1348,-988,名詞,一般,*,*,*,*,Ａ：:*,キ:ア,キャ:アー,2/2:1/1,C1\n"); assert_eq!(manager_csv([]).unwrap(), "");
    }
    #[test] fn import_precedence() {
        let mut w = UserDictWord::from_compound(&fixture()).unwrap(); w.context_id = 1345; let mut changed = w.clone(); changed.priority = 0;
        let x = format!("{:032x}", 1); let y = format!("{:032x}", 2); let z = format!("{:032x}", 3);
        let old = vec![(x.clone(),w.clone()), (y.clone(),w.clone())]; let new = vec![(z.clone(),w.clone()), (x.clone(),changed.clone())];
        assert_eq!(import_dictionary(old.clone(),new.clone(),true).unwrap(), [(x.clone(),changed),(y.clone(),w.clone()),(z.clone(),w.clone())]); assert_eq!(import_dictionary(old,new,false).unwrap(), [(z,w.clone()),(x,w.clone()),(y,w)]);
    }
}

#[cfg(test)]
#[test]
fn pinned_python_dictionary_schema_oracle() {
    let Some(path)=std::env::var_os("AIVIS_USERDICT_SCHEMA_ORACLE") else {
        eprintln!("SKIP: AIVIS_USERDICT_SCHEMA_ORACLE not set");
        return;
    };
    let items:Vec<serde_json::Value>=serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(items.len(),114);
    let mut failures=Vec::new();
    for item in &items {
        let case=item["case"].as_str().unwrap();
        let probe=(|| -> std::result::Result<(),String> {
            let parsed=if case=="legacy" {UserDictWord::from_legacy(item["input"].clone())}
                else {UserDictWord::from_compound(&item["input"])};
            let w=parsed.map_err(|e|format!("parse {e:?}"))?;
            if serde_json::to_value(&w).unwrap()!=item["compound"] {return Err("compound output mismatch".into());}
            if w.to_legacy().map_err(|e|format!("legacy {e:?}"))?!=item["legacy"] {return Err("legacy output mismatch".into());}
            if manager_csv([&w]).map_err(|e|format!("csv {e:?}"))?!=item["csv"].as_str().unwrap() {return Err("CSV byte mismatch".into());}
            if let Some(p)=item.get("property") {
                let property=WordProperty {surface:serde_json::from_value(p["surface"].clone()).unwrap(),
                    pronunciation:serde_json::from_value(p["pronunciation"].clone()).unwrap(),
                    accent_type:serde_json::from_value(p["accent_type"].clone()).unwrap(),
                    word_type:p["word_type"].as_str().unwrap().to_string(), priority:p["priority"].as_i64().unwrap()};
                // This fixed all-CJK test corpus contains no normalization-changing characters.
                let from_w=UserDictWord::from_word_property_with(property,|s| Some(s.to_string())).map_err(|e|format!("property {e:?}"))?;
                if from_w!=w {return Err("property output mismatch".into());}
            }
            Ok(())
        })();
        if let Err(e)=probe {failures.push(format!("{case}: {e}"));}
    }
    eprintln!("pinned schema/CSV: {}/{} matched",items.len()-failures.len(),items.len());
    assert!(failures.is_empty(),"{failures:?}");
}
