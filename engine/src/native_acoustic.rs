
//! Local verification routes. Does not alter the HTTP process.
//!
//! Integration: declare `mod user_dictionary;` and `mod user_dictionary_store;`
//! alongside `native_acoustic`, under the same build gates.
//!
//! Integration checks to cover:
//! - Fixed mode preserves manifest/personal behavior and rejects management access.
//! - Conflicting settings (even empty) fail; invalid profiles aren't created or bypassed.
//! - On an empty profile, add a word and verify changed features immediately and after
//!   restart. Delete the last word and verify shared-only selection and stage cleanup.
//! - Preflight and JSON replacement failures retain the prior entries, features and
//!   JSON; diagnostics omit paths, helper output and row contents.
pub(crate) mod accent_compat;
pub(crate) mod dsp;
mod compat_wav;
mod wave_controls;
mod normalize_reading;
use super::{Result,VoiceSession,tsqyomi_native::{NativeTsqyomi,frontend::Frontend,lattice}};
use super::{user_dictionary::Dictionary, user_dictionary_store::{Edit, Store}};
use serde::Serialize;
use std::{env,fs,io::Write,path::{Path,PathBuf}};
use sbv2_core::{jtalk::JTalkProcess,nlp,tokenizer};

#[derive(Clone, Default)]
struct AccentEvidence {
    frontend_input: String,
    selected_features: Vec<String>,
    // Ordered, unfiltered NJD (surface, pronunciation) rows used by g2p.
    rows: Vec<(String, String)>,
    row_pos: Vec<String>,
}

#[derive(Clone, Serialize)]
pub(crate) struct Acoustic {
    #[serde(skip)]
    accent_evidence: AccentEvidence,
    model_text:String, labels:Vec<String>, phone_symbols:Vec<String>, phone_tones:Vec<i32>,
    pub ids:Vec<i64>,pub attn:Vec<i64>,pub word2ph:Vec<usize>,pub phones:Vec<i64>,pub tones:Vec<i64>,pub lang:Vec<i64>,
}
fn blanks(ids:&[i64])->Vec<i64>{
    let mut data=vec![0;2*ids.len()+1];
    for (i,&id) in ids.iter().enumerate(){data[2*i+1]=id;}
    data
}
enum PreparedDictionary {
    Shared(lattice::RegisteredDictionaries),
    Personal(lattice::StagedPersonalDictionary),
}

impl PreparedDictionary {
    fn registration(&self) -> &lattice::RegisteredDictionaries {
        match self {
            Self::Shared(registered) => registered,
            Self::Personal(staged) => staged.registration(),
        }
    }
}

fn prepare_dictionary(helper: &Path, dictionary: &Path, manifest: Option<&Path>,
    profile: &Path, csv: &str) -> std::result::Result<PreparedDictionary, &'static str> {
    if csv.is_empty() {
        lattice::RegisteredDictionaries::open(helper, dictionary, manifest, None)
            .map(PreparedDictionary::Shared)
            .map_err(|_| "Shared dictionary registration failed")
    } else {
        lattice::compile_personal_dictionary(helper, dictionary, manifest, csv.as_bytes(), profile)
            .map(PreparedDictionary::Personal)
            .map_err(|_| "Personal dictionary preparation failed")
    }
}

enum DictionaryRegistration {
    Fixed(lattice::RegisteredDictionaries),
    Managed { profile: PathBuf, manifest: Option<PathBuf>, store: Store<PreparedDictionary> },
}

impl DictionaryRegistration {
    fn registration(&self) -> &lattice::RegisteredDictionaries {
        match self {
            Self::Fixed(registered) => registered,
            Self::Managed { store, .. } => store.ready().registration(),
        }
    }
}

pub(crate) struct Pipeline {
    helper:PathBuf, dictionary:PathBuf, front:Frontend, native:NativeTsqyomi,
    dictionaries:DictionaryRegistration,
    tok:tokenizer::Tokenizer,
    last_acoustic: Option<(String, Acoustic)>,
}

impl Pipeline {
    pub fn open(helper:&Path,dictionary:&Path,assets:&Path,tok:&Path)->Result<Self> {
        let profile = env::var_os("AIVIS_TSQYOMI_USER_DICT_PROFILE").map(PathBuf::from);
        let manifest = env::var_os("AIVIS_TSQYOMI_BUNDLED_MANIFEST").map(PathBuf::from);
        let personal = env::var_os("AIVIS_TSQYOMI_PERSONAL_DIC");
        if profile.is_some() && personal.is_some() {
            return Err("Managed dictionary profile and fixed personal dictionary are mutually exclusive".into());
        }
        let helper = helper.canonicalize().map_err(|_| "Local dictionary helper is unavailable")?;
        let dictionary = dictionary.canonicalize().map_err(|_| "Local dictionary is unavailable")?;
        if !helper.is_file() || !dictionary.is_dir(){return Err("Expected trusted local helper and dictionary".into());}
        let dictionaries = if let Some(profile) = profile {
            let store = Store::open(&profile, |csv| {
                prepare_dictionary(&helper, &dictionary, manifest.as_deref(), &profile, csv)
            }).map_err(|_| "Managed dictionary open failed")?;
            DictionaryRegistration::Managed { profile, manifest, store }
        } else {
            DictionaryRegistration::Fixed(lattice::RegisteredDictionaries::open(&helper, &dictionary,
                manifest.as_deref(), personal.as_deref().map(Path::new))
                .map_err(|_| "Fixed dictionary registration failed")?)
        };
        Ok(Self{helper,dictionary,dictionaries,front:Frontend::open(assets).map_err(|e|e.to_string())?,
            native:NativeTsqyomi::open(&assets.join("model.onnx"),4).map_err(|e|e.to_string())?,
            tok:tokenizer::get_tokenizer(fs::read(tok)?)?, last_acoustic: None})
    }

    pub(crate) fn entries(&self) -> Result<&Dictionary> {
        match &self.dictionaries {
            DictionaryRegistration::Managed { store, .. } => Ok(store.entries()),
            DictionaryRegistration::Fixed(_) => Err("Managed dictionary is unavailable in fixed mode".into()),
        }
    }

    pub(crate) fn edit(&mut self, edit: Edit<'_>) -> Result<()> {
        let DictionaryRegistration::Managed { profile, manifest, store } = &mut self.dictionaries else {
            return Err("Managed dictionary is unavailable in fixed mode".into());
        };
        let (helper, dictionary) = (&self.helper, &self.dictionary);
        store.edit(edit, |csv| prepare_dictionary(helper, dictionary, manifest.as_deref(), profile, csv))
            .map_err(|_| "Managed dictionary edit failed")?;
        self.last_acoustic = None;
        Ok(())
    }

    pub fn process(&mut self, analysis_text: &str) -> Result<Acoustic> {
        if let Some((text, acoustic)) = &self.last_acoustic {
            if text == analysis_text {
                return Ok(acoustic.clone());
            }
        }
        let acoustic = self.analyze(analysis_text)?;
        // A synthesis request can edit its own copy of a preceding query's analysis.
        if analysis_text.len() <= super::MAX_TEXT_BYTES {
            self.last_acoustic = Some((analysis_text.to_owned(), acoustic.clone()));
        }
        Ok(acoustic)
    }

    fn analyze(&mut self,analysis_text:&str)->Result<Acoustic>{
    // Keep the analysis punctuation (not ASCII commas between numbers).
    // In the pinned SBV2 normalization each input newline becomes a sentence pause.
    let normalized = normalize_reading::dictionary_reading(analysis_text);
    let analysis_text = normalized.as_deref().unwrap_or(analysis_text);
    let analysis_text=analysis_text.replace("\r\n","\n").replace(['\r','\n'],"。");
    let registered = self.dictionaries.registration();
    let mut chosen=lattice::select_features_with_registered_dictionaries(
        &self.helper,&self.dictionary,registered,&analysis_text,&self.front,&mut self.native
    ).map_err(|_| "Native dictionary feature selection failed")?;
    // Keep the personal dictionary on the established OpenJTalk path.
    let shared = registered.uses_shared_acoustic_rules();
    let acoustic_rows = |features: &[String]| {
        registered.acoustic_rows(&self.helper, features)
    };
    let mut recovered_rows = None;
    if shared {
        if let Some(alternate) = normalize_reading::retry_variant_spelling(&analysis_text, &chosen.selected_features) {
            if let Ok(retry) = lattice::select_features_with_registered_dictionaries(
                &self.helper, &self.dictionary, registered, &alternate, &self.front, &mut self.native,
            ) {
                let known = retry.selected_features.iter().all(|f| f.split(',').count() >= 12);
                if known {
                    if let Ok(rows) = acoustic_rows(&retry.selected_features) {
                        if normalize_reading::variant_spelling_is_covered(&analysis_text, &alternate,
                            rows.iter().map(|row| row.surface.as_str()))
                        {
                            recovered_rows = Some(rows);
                            chosen = retry;
                        }
                    }
                }
            }
        }
    }
    let rows = match recovered_rows {
        Some(rows) => rows,
        None => acoustic_rows(&chosen.selected_features)
            .map_err(|_| "Native dictionary accent extraction failed")?,
    };
    let labels=registered.acoustic_labels(&self.helper,&chosen.selected_features)
        .map_err(|_| "Native dictionary acoustic label generation failed")?;
    let (pairs, row_pos): (Vec<_>, Vec<_>) = rows.into_iter()
        .map(|row| ((row.surface, row.pron), row.pos))
        .unzip();
    let (phone_symbols,phone_tones,counts,model_text)=JTalkProcess::g2p_from_labels(&pairs,&labels)
        .map_err(|_| "Native acoustic conversion failed")?;
    let (ids,attn)=tokenizer::tokenize(&model_text,&self.tok)?;
    if counts.len()!=ids.len() || counts.is_empty() || counts.iter().any(|n|*n<0)
        || counts.iter().map(|&n|n as usize).sum::<usize>()!=phone_symbols.len()
        || phone_tones.len()!=phone_symbols.len() {
        return Err("Bad native acoustic alignment between BERT and phone sequence".into());
    }
    if phone_symbols.iter().any(|p|!sbv2_core::norm::SYMBOLS.contains(&p.as_str())) {
        return Err("Unsupported native acoustic phoneme".into());
    }
    let (phones,tones,lang)=nlp::cleaned_text_to_sequence(phone_symbols.clone(),phone_tones.clone());
    let mut word2ph:Vec<_>=counts.into_iter().map(|n|n as usize*2).collect();
    word2ph[0]+=1;
    Ok(Acoustic{model_text,labels,phone_symbols,phone_tones,ids,attn,word2ph,
        accent_evidence:AccentEvidence {
            frontend_input:analysis_text,
            selected_features:chosen.selected_features,
            rows:pairs,
            row_pos,
        },
        phones:blanks(&phones),tones:blanks(&tones),lang:blanks(&lang)})
    }
}

pub fn run()->Result<()> {
    let mode=env::args().nth(1).unwrap_or_default();
    let args:Vec<_>=env::args_os().skip(2).collect();
    let (prefix,voice)=match (mode.as_str(),args.as_slice()){
        ("tsqyomi-acoustic",[a,b,c,d,e])=>([a,b,c,d,e],None),
        ("tsqyomi-wav",[a,b,c,d,e,bert,model,wav])=>([a,b,c,d,e],Some((bert,model,wav))),
        _=>return Err("Usage: tsqyomi-acoustic OPENJTALK_HELPER DICTIONARY TSQ_V6 TOKENIZER TEXT; tsqyomi-wav adds BERT AIVMX OUTPUT_WAV".into()),
    };
    let [helper,dictionary,assets,tok,text_path]=prefix.map(Path::new);
    let input=fs::read(text_path)?;
    let input=std::str::from_utf8(&input)?.trim_start_matches('\u{feff}').trim_end_matches(['\r','\n']);
    let data=Pipeline::open(helper,dictionary,assets,tok)?.process(input)?;
    if let Some((bert,model,wav))=voice {
        let mut ses=VoiceSession::open(Path::new(bert),tok,Path::new(model))?;
        let audio=ses.holder.synthesize_prepared("voice",data.ids,data.attn,data.word2ph,data.phones,data.tones,data.lang)?;
        super::validate_wav(&audio)?;
        fs::File::create_new(wav)?.write_all(&audio)?;
    } else {
        serde_json::to_writer(std::io::stdout().lock(),&data)?;
    }
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "requires local synthetic punctuation oracle and native model"]
fn terminal_punctuation_acoustic_trace_probe() {
    let Some(path)=std::env::var_os("AIVIS_PUNCTUATION_ORACLE") else {return;};
    let p=|key|PathBuf::from(std::env::var_os(key).unwrap());
    let mut engine=Pipeline::open(&p("AIVIS_TSQYOMI_GRAPH_EXE"),&p("AIVIS_TSQYOMI_GRAPH_DICT"),
        p("AIVIS_TSQYOMI_V6_MODEL").parent().unwrap(),&p("AIVIS_PUNCTUATION_BERT_TOKENIZER")).unwrap();
    let fixtures:Vec<serde_json::Value>=serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let mut reports=Vec::new();
    for each in fixtures {
        let stem=each["stem"].as_str().unwrap();
        let suffix=each["suffix"].as_str().unwrap();
        let base=engine.process(stem).unwrap();
        let s=format!("{stem}{suffix}");
        match engine.process(&s) {
            Ok(marked)=>{
                let prefix=base.phone_symbols.len().saturating_sub(1);
                let same=base.phone_symbols.get(..prefix)==marked.phone_symbols.get(..prefix);
                let tones_equal=base.phone_tones.get(..prefix)==marked.phone_tones.get(..prefix);
                reports.push(serde_json::json!({"stem":stem,"suffix":suffix,"same_spoken_prefix":same,
                    "same_tone_prefix":tones_equal,"base_end":base.phone_symbols.get(prefix..),
                    "full_end":marked.phone_symbols.get(prefix..),"base_model":base.model_text,"marked_model":marked.model_text,
                    "base_ids":base.ids,"marked_ids":marked.ids,"base_attn":base.attn,"marked_attn":marked.attn,
                    "base_word2ph":base.word2ph,"marked_word2ph":marked.word2ph,
                    "base_labels":base.labels.iter().rev().take(3).collect::<Vec<_>>(),
                    "marked_labels":marked.labels.iter().rev().take(4).collect::<Vec<_>>()}));
            }
            Err(e)=>{
                let chosen=lattice::select_features_with_registered_dictionaries(&engine.helper,&engine.dictionary,
                    engine.dictionaries.registration(),&s,&engine.front,&mut engine.native).unwrap();
                let rows=lattice::njd_accent_subset(&engine.helper,&chosen.selected_features).unwrap()
                    .into_iter().map(|x|(x.string,x.pron)).collect::<Vec<_>>();
                let labels=lattice::acoustic_labels(&engine.helper,&chosen.selected_features).unwrap();
                let underlying=JTalkProcess::g2p_from_labels(&rows,&labels).err().map(|e|e.to_string());
                reports.push(serde_json::json!({"stem":stem,"suffix":suffix,"error":e.to_string(),
                    "native_synthetic_error":underlying,"rows":rows,
                    "labels_tail":labels.iter().rev().take(3).collect::<Vec<_>>()}))
            }
        }
    }
    assert_eq!(reports.len(),144);
    fs::write(p("AIVIS_PUNCTUATION_NATIVE_REPORT"),serde_json::to_vec_pretty(&reports).unwrap()).unwrap();
}

#[cfg(test)]
#[test]
#[ignore = "requires pinned internal punctuation fixtures"]
fn internal_punctuation_native_concat_probe() {
    let Some(oracle)=std::env::var_os("AIVIS_INTERNAL_PUNCT_ORACLE") else {return;};
    let p=|key|PathBuf::from(std::env::var_os(key).unwrap());
    let mut engine=Pipeline::open(&p("AIVIS_TSQYOMI_GRAPH_EXE"),&p("AIVIS_TSQYOMI_GRAPH_DICT"),
        p("AIVIS_TSQYOMI_V6_MODEL").parent().unwrap(),&p("AIVIS_PUNCTUATION_BERT_TOKENIZER")).unwrap();
    let oracle:serde_json::Value=serde_json::from_slice(&fs::read(oracle).unwrap()).unwrap();
    let mut reports=Vec::new();
    for each in oracle["cases"].as_array().unwrap() {
        let left=each["left"].as_str().unwrap();let sep=each["separator"].as_str().unwrap();
        let right=each["right"].as_str().unwrap();let suffix=each["suffix"].as_str().unwrap();
        let all=each["text"].as_str().unwrap();
        let a=engine.process(&format!("{left}{sep}")).unwrap();
        let b=engine.process(&format!("{right}{suffix}")).unwrap();
        let pack_s=|a:&[String], b:&[String]|->Vec<String>{
            a[..a.len()-1].iter().chain(&b[1..]).cloned().collect()
        };
        let pack_i=|a:&[i32], b:&[i32]|->Vec<i32>{
            a[..a.len()-1].iter().chain(&b[1..]).copied().collect()
        };
        let p_s=pack_s(&a.phone_symbols,&b.phone_symbols);
        let p_t=pack_i(&a.phone_tones,&b.phone_tones);
        let p_w=a.word2ph[..a.word2ph.len()-1].iter().chain(&b.word2ph[1..]).copied().collect::<Vec<_>>();
        match engine.process(all) {
            Ok(c)=>{
                let ids=a.ids[..a.ids.len()-1].iter().chain(&b.ids[1..]).copied().collect::<Vec<_>>();
                let attn=a.attn[..a.attn.len()-1].iter().chain(&b.attn[1..]).copied().collect::<Vec<_>>();
                reports.push(serde_json::json!({"sep":sep,"text":all,"phones":c.phone_symbols==p_s,"tones":c.phone_tones==p_t,
                    "ids":c.ids==ids,"attn":c.attn==attn,"word2ph":c.word2ph==p_w,"model_text":c.model_text==format!("{}{}",a.model_text,b.model_text)}));
            }
            Err(e)=>reports.push(serde_json::json!({"sep":sep,"text":all,"error":e.to_string()}))
        }
    }
    assert_eq!(reports.len(),144);
    fs::write(p("AIVIS_INTERNAL_PUNCT_REPORT"),serde_json::to_vec_pretty(&reports).unwrap()).unwrap();
}

#[cfg(test)]
#[test]
#[ignore = "isolated local kana trace, synthetic inputs only"]
fn katakana_boundary_trace() {
    let p=|key|PathBuf::from(std::env::var_os(key).unwrap());
    let mut engine=Pipeline::open(&p("AIVIS_TSQYOMI_GRAPH_EXE"),&p("AIVIS_TSQYOMI_GRAPH_DICT"),
        p("AIVIS_TSQYOMI_V6_MODEL").parent().unwrap(),&p("AIVIS_PUNCTUATION_BERT_TOKENIZER")).unwrap();
    let mut all=Vec::new();
    for s in ["ヴァイオリンが鳴る","ヴォルフ","ヲォを読む","ンは末尾","コーヒーをどうぞ"] {
        match engine.process(s) {
            Ok(x)=>all.push(serde_json::json!({"text":s,"features":x.accent_evidence.selected_features,
                "njd":x.accent_evidence.rows,"phones":x.phone_symbols,"labels":x.labels})),
            Err(e)=>all.push(serde_json::json!({"text":s,"error":e.to_string()})),
        }
    }
    fs::write(p("AIVIS_KATAKANA_PROBE_OUT"),serde_json::to_vec_pretty(&all).unwrap()).unwrap();
}

#[cfg(test)]
#[test]
#[ignore = "isolated local fixtures"]
fn mixed_native_group_evidence_probe() {
    let p=|key|PathBuf::from(std::env::var_os(key).unwrap());
    let mut engine=Pipeline::open(&p("AIVIS_TSQYOMI_GRAPH_EXE"),&p("AIVIS_TSQYOMI_GRAPH_DICT"),
        p("AIVIS_TSQYOMI_V6_MODEL").parent().unwrap(),&p("AIVIS_PUNCTUATION_BERT_TOKENIZER")).unwrap();
    let d=p("AIVIS_MIXED_GROUP_DIR");
    let mut all=Vec::new();
    for n in [2,6,8] {
        let text=fs::read_to_string(d.join(format!("trace-input-{n}-raw.txt"))).unwrap();
        let x=engine.process(&text).unwrap();
        all.push(serde_json::json!({"index":n,"text":text,"frontend":x.accent_evidence.frontend_input,
              "model":x.model_text,"features":x.accent_evidence.selected_features,
              "njd":x.accent_evidence.rows,"phones":x.phone_symbols,"tones":x.phone_tones}));
    }
    fs::OpenOptions::new().write(true).create_new(true).open(d.join("rust-native-group-evidence.json"))
       .unwrap().write_all(&serde_json::to_vec_pretty(&all).unwrap()).unwrap();
}
