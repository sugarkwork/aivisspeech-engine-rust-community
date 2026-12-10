use serde::Deserialize;
use std::{fs::{self, File}, io::Write, path::Path};
use super::{Result, VoiceSession};

#[derive(Deserialize)]
struct Acoustic {
    ids: Vec<i64>,
    attn: Vec<i64>,
    word2ph: Vec<usize>,
    phones: Vec<i64>,
    tones: Vec<i64>,
    lang: Vec<i64>,
}
pub fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(2).collect();
    let [bert, tokenizer, voice, fixture, output] = args.as_slice() else {
        return Err("replay-prepared requires BERT TOKENIZER AIVMX FIXTURE_JSON NEW_OUTPUT_DIR".into());
    };
    let bytes = fs::read(fixture)?;
    if bytes.len() > 2_000_000 { return Err("oversized acoustic fixture".into()); }
    let packets: Vec<Acoustic> = serde_json::from_slice(&bytes)?;
    if packets.is_empty() || packets.len() > 64 { return Err("unexpected acoustic fixture case count".into()); }
    let out = Path::new(output);
    fs::create_dir(out)?;
    let mut session = VoiceSession::open(Path::new(bert), Path::new(tokenizer), Path::new(voice))?;
    for (i,p) in packets.into_iter().enumerate() {
        let wav = session.holder.synthesize_prepared("voice",p.ids,p.attn,p.word2ph,p.phones,p.tones,p.lang)?;
        super::validate_wav(&wav)?;
        File::create_new(out.join(format!("{i:02}.wav")))?.write_all(&wav)?;
    }
    Ok(())
}