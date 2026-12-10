mod aivmx_storage;
mod protected_bank;
mod local_api;
mod prepared_replay;
mod presets;
mod native_acoustic;
mod mix;
mod tsqyomi_native;
mod voice_bank;

use sbv2_core::tts::{SynthesizeOptions, TTSModelHolder};
use std::{env, error::Error, fs::{self, File}, io::{Read, Write}, path::Path,
          process::ExitCode, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MAX_TEXT_BYTES: usize = 4096;

fn le16(b: &[u8]) -> u16 { u16::from_le_bytes([b[0], b[1]]) }
fn le32(b: &[u8]) -> u32 { u32::from_le_bytes([b[0], b[1], b[2], b[3]]) }

fn validate_wav(b: &[u8]) -> Result<()> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE"
        || le32(&b[4..]) as usize != b.len() - 8
    {
        return Err("invalid RIFF/WAVE header or length".into());
    }
    let (mut fmt, mut data) = (None, None);
    let mut rest = &b[12..];
    while !rest.is_empty() {
        if rest.len() < 8 { return Err("truncated WAV chunk header".into()); }
        let n = le32(&rest[4..]) as usize;
        let body = rest[8..].get(..n).ok_or("truncated WAV chunk")?;
        match &rest[..4] {
            b"fmt " if fmt.is_none() => fmt = Some(body),
            b"data" if data.is_none() => data = Some(n),
            b"fmt " | b"data" => return Err("duplicate WAV format or data chunk".into()),
            _ => {}
        }
        rest = rest[8 + n..].get((n & 1)..).ok_or("missing WAV chunk padding")?;
    }
    let f = fmt.filter(|f| f.len() >= 16).ok_or("missing or short WAV format chunk")?;
    let (mut tag, channels, rate, align, bits) =
        (le16(f), le16(&f[2..]), le32(&f[4..]), le16(&f[12..]), le16(&f[14..]));
    if tag == 0xfffe {
        if f.len() < 40 || le16(&f[16..]) < 22 || usize::from(le16(&f[16..])) > f.len() - 18
            || f[26..40] != [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]
        {
            return Err("invalid or unsupported extensible WAV format".into());
        }
        tag = le16(&f[24..]);
    }
    let encoding = match (tag, bits) {
        (1, 8 | 16 | 24 | 32) => "PCM",
        (3, 32 | 64) => "IEEE float",
        _ => return Err("unsupported WAV encoding or bit depth".into()),
    };
    let n = data.ok_or("missing WAV data chunk")?;
    if channels == 0 || rate == 0 || u32::from(align) != u32::from(channels) * u32::from(bits / 8)
        || rate.checked_mul(u32::from(align)) != Some(le32(&f[8..]))
        || n == 0 || n % usize::from(align) != 0
    {
        return Err("invalid WAV format or empty/partial audio frames".into());
    }
    eprintln!("WAV: {encoding}, {bits}-bit, {channels} channel(s), {rate} Hz, {} frames",
              n / usize::from(align));
    Ok(())
}

#[cfg(windows)]
fn memory(stage: &str) {
    use std::ffi::c_void;
    #[repr(C)]
    struct Counters { size: u32, faults: u32, sizes: [usize; 8] }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, info: *mut Counters, size: u32) -> i32;
    }
    let size = std::mem::size_of::<Counters>() as u32;
    let mut info = Counters { size, faults: 0, sizes: [0; 8] };
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut info, size) } != 0 {
        eprintln!("{stage}: working_set={} B, peak_working_set={} B", info.sizes[1], info.sizes[0]);
    } else {
        eprintln!("{stage}: memory counters unavailable: {}", std::io::Error::last_os_error());
    }
}

fn read_asset(path: &Path, label: &str) -> Result<Vec<u8>> {
    fs::read(path).map_err(|e| format!("read {label} {}: {e}", path.display()).into())
}

// Keeps both ONNX sessions alive across calls without any file output.
struct VoiceSession {
    holder: TTSModelHolder,
}

impl VoiceSession {
    fn open(bert: &Path, tokenizer: &Path, model: &Path) -> Result<Self> {
        let start = Instant::now();
        let mut holder = TTSModelHolder::new(
            read_asset(bert, "BERT")?,
            read_asset(tokenizer, "tokenizer")?, None,
        ).map_err(|e| format!("initialize BERT/tokenizer: {e}"))?;
        eprintln!("initialize (including reads): {:?}", start.elapsed());
        let start = Instant::now();
        holder.load_aivmx("voice", aivmx_storage::load(model)?)
            .map_err(|e| format!("load AIVMX: {e}"))?;
        if !holder.models().into_iter().any(|id| id == "voice") {
            return Err("load AIVMX: voice was not registered; check aivm_style_vectors metadata".into());
        }
        eprintln!("load {} (including read): {:?}", model.display(), start.elapsed());
        Ok(Self { holder })
    }

    fn synthesize(&mut self, text: &str, style: i32, speaker: i64) -> Result<Vec<u8>> {
        self.holder.easy_synthesize("voice", text, style, speaker, SynthesizeOptions::default())
            .map_err(|e| e.into())
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [bert, tokenizer, model, input, output, style, speaker, runs] = args.as_slice() else {
        return Err("Usage: aivis-one BERT TOKENIZER AIVMX TEXT_FILE NEW_WAV STYLE SPEAKER RUNS\n\
                    Use an output path outside the official install; RUNS includes the cold call.".into());
    };
    let style: i32 = style.to_str().ok_or("invalid style ID")?.parse().map_err(|_| "invalid style ID")?;
    let speaker: i64 = speaker.to_str().ok_or("invalid speaker ID")?.parse().map_err(|_| "invalid speaker ID")?;
    let runs: u32 = runs.to_str().ok_or("invalid run count")?.parse().map_err(|_| "invalid run count")?;
    if style < 0 || speaker < 0 || !(1..=100).contains(&runs) {
        return Err("IDs must be nonnegative and RUNS must be in 1..=100".into());
    }
    let mut bytes = Vec::new();
    File::open(input).and_then(|f| f.take((MAX_TEXT_BYTES + 1) as u64).read_to_end(&mut bytes))
        .map_err(|e| format!("read text {}: {e}", Path::new(input).display()))?;
    if bytes.len() > MAX_TEXT_BYTES { return Err("text exceeds 4096 bytes".into()); }
    let text = std::str::from_utf8(&bytes).map_err(|e| format!("text is not UTF-8: {e}"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    if text.trim().is_empty() { return Err("text is empty".into()); }

    let mut session = VoiceSession::open(Path::new(bert), Path::new(tokenizer), Path::new(model))?;
    #[cfg(windows)] memory("after load");
    let mut final_wav = None;
    for i in 0..runs {
        let stage = if i == 0 { "first synthesis" } else { "warm" };
        let start = Instant::now();
        let wav = session.synthesize(text, style, speaker)
            .map_err(|e| format!("{stage} run {}: {e}", i + 1))?;
        eprintln!("{stage} run {}: {:?}", i + 1, start.elapsed());
        validate_wav(&wav).map_err(|e| format!("validate run {}: {e}", i + 1))?;
        if i + 1 == runs { final_wav = Some(wav); }
    }
    let wav = final_wav.ok_or("no synthesis output")?;
    #[cfg(windows)] memory("after synthesis");
    let path = Path::new(output);
    File::create_new(path).map_err(|e| format!("create {}: {e}", path.display()))?
        .write_all(&wav).map_err(|e| format!("write {} (may be incomplete): {e}", path.display()))?;
    Ok(())
}


fn inspect_tsqyomi_selection() -> Result<()> {
    let args:Vec<_>=env::args_os().skip(2).collect();
    let [helper,dictionary,assets,text_path]=args.as_slice() else {
        return Err("Usage: tsqyomi-select OPENJTALK_HELPER DICTIONARY TSQ_V6_FOLDER TEXT_FILE".into());
    };
    let bytes=fs::read(text_path)?;
    let text=std::str::from_utf8(&bytes)?.trim_start_matches('\u{feff}');
    let front=tsqyomi_native::frontend::Frontend::open(Path::new(assets)).map_err(|e|e.to_string())?;
    let mut native=tsqyomi_native::NativeTsqyomi::open(&Path::new(assets).join("model.onnx"),4)
        .map_err(|e|e.to_string())?;
    let selected=tsqyomi_native::lattice::select_features(Path::new(helper),Path::new(dictionary),text,&front,&mut native)
        .map_err(|e|e.to_string())?;
    let njd=tsqyomi_native::lattice::njd_accent_subset(Path::new(helper),&selected.selected_features)
        .map_err(|e|e.to_string())?;
    let diagnostic=serde_json::json!({"selection": selected,"njd_accent_subset":njd});
    serde_json::to_writer(std::io::stdout().lock(),&diagnostic)?;
    Ok(())
}

fn inspect_tsqyomi_baseline() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(2).collect();
    let [helper,dictionary,text_path] = args.as_slice() else {
        return Err("Usage: tsqyomi-baseline OPENJTALK_HELPER DICTIONARY TEXT_FILE".into());
    };
    let bytes=fs::read(text_path)?;
    let text=std::str::from_utf8(&bytes)?.trim_start_matches('\u{feff}');
    let (normalized,features)=tsqyomi_native::lattice::baseline(Path::new(helper),Path::new(dictionary),text)
        .map_err(|err| format!("baseline analysis: {err}"))?;
    let result=serde_json::json!({"normalized_text":normalized,"default_features":features});
    serde_json::to_writer(std::io::stdout().lock(),&result)?;
    Ok(())
}
fn inspect_tsqyomi_candidates() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(2).collect();
    let [helper, dictionary, assets, text_path] = args.as_slice() else {
        return Err("Usage: tsqyomi-candidates OPENJTALK_HELPER DICTIONARY TSQ_V6_FOLDER TEXT_FILE".into());
    };
    let text=std::fs::read(text_path)?;
    let text=std::str::from_utf8(&text)?.trim_start_matches('\u{feff}');
    let frontend=tsqyomi_native::frontend::Frontend::open(std::path::Path::new(assets))
        .map_err(|e| format!("open tsqyomi: {e}"))?;
    let projection=tsqyomi_native::lattice::candidates(std::path::Path::new(helper),
        std::path::Path::new(dictionary),text,&frontend).map_err(|e| format!("candidate analysis: {e}"))?;
    serde_json::to_writer(std::io::stdout().lock(),&projection)?;
    Ok(())
}

fn main() -> ExitCode {
    let outcome = if env::args_os().nth(1).is_some_and(|v| v == "serve-game-pack") {
        local_api::game_pack::run()
    } else if env::args_os().nth(1).is_some_and(|v| v == "serve" || v == "serve-tsqyomi") {
        local_api::run()
    } else if env::args_os().nth(1).is_some_and(|v| v == "replay-prepared") {
        prepared_replay::run()
    } else if env::args_os().nth(1).is_some_and(|v| v == "tsqyomi-acoustic" || v == "tsqyomi-wav") {
        native_acoustic::run()
    } else if env::args_os().nth(1).is_some_and(|v| v == "tsqyomi-select") {
        inspect_tsqyomi_selection()
    } else if env::args_os().nth(1).is_some_and(|v| v == "tsqyomi-baseline") {
        inspect_tsqyomi_baseline()
    } else if env::args_os().nth(1).is_some_and(|v| v == "tsqyomi-candidates") {
        inspect_tsqyomi_candidates()
    } else {
        run()
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => { eprintln!("aivis-one: {e}"); ExitCode::FAILURE }
    }
}

mod user_dictionary;

mod user_dictionary_store;
