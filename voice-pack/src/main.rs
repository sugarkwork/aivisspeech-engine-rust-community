use std::{
    env,
    ffi::OsString,
    fs::{File, OpenOptions},
    io::{self, BufRead, Cursor, IsTerminal, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use aivis_voice_pack::{Format, Input, Key, MAX_PASSWORD, PackReader, Secret, generate_signing_seed, pack, pack_with, public_key};
use aivmx_quantize::{Conversion, MAGIC as AIVMXPK, MAX_BYTES, validate_selected};
use zeroize::Zeroizing;

const USAGE: &str = "aivis-voice-pack keygen SEED PUBLIC_KEY
aivis-voice-pack pack --signing-key SEED --output OUTPUT --input ID AIVMX [--input ID AIVMX ...] [--password-source prompt|stdin]
aivis-voice-pack pack SEED OUTPUT ID AIVMX [ID AIVMX ...]  (preserve input bytes)
aivis-voice-pack inspect PUBLIC_KEY PACK
aivis-voice-pack verify PUBLIC_KEY PACK [MODEL_ID]
Passwords are prompted without echo or read one per line from piped stdin.";

fn usage() -> io::Error { io::Error::new(io::ErrorKind::InvalidInput, USAGE) }

fn read_key(path: &Path) -> io::Result<Zeroizing<Key>> {
    let mut key = Zeroizing::new([0; 32]);
    let mut file = File::open(path)?;
    file.read_exact(&mut *key)?;
    if file.read(&mut [0])? != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "key must contain exactly 32 raw bytes"));
    }
    Ok(key)
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[derive(Clone, Copy)]
enum PasswordSource { Auto, Prompt, Stdin }

fn password(id: &str, source: PasswordSource) -> io::Result<Secret> {
    let stdin = io::stdin();
    let terminal = stdin.is_terminal();
    let use_prompt = match source {
        PasswordSource::Auto => terminal,
        PasswordSource::Prompt if terminal => true,
        PasswordSource::Stdin if !terminal => false,
        _ => return Err(io::Error::new(io::ErrorKind::InvalidInput, "password source requires a console or pipe matching the selected mode")),
    };
    let mut value = Zeroizing::new(Vec::with_capacity(MAX_PASSWORD + 2));
    if use_prompt {
        eprint!("Password for {id}: ");
        io::stderr().flush()?;
        value = Zeroizing::new(rpassword::read_password()?.into_bytes());
    } else {
        stdin.lock().take(MAX_PASSWORD as u64 + 2).read_until(b'\n', &mut value)?;
        if value.last() == Some(&b'\n') {
            value.pop();
            if value.last() == Some(&b'\r') { value.pop(); }
        }
    }
    if !(1..=MAX_PASSWORD).contains(&value.len()) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid password size"));
    }
    Ok(value)
}

fn prepare_selected(input: &Input) -> io::Result<(Cursor<Secret>, u64, Format)> {
    if input.path.extension().and_then(|x| x.to_str()).is_none_or(|x| !x.eq_ignore_ascii_case("aivmx")) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected .aivmx input"));
    }
    let file = File::open(&input.path)?;
    let info = file.metadata()?;
    if !info.is_file() || !(1..=MAX_BYTES).contains(&info.len()) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected a regular AIVMX file between 1 byte and 384 MiB"));
    }
    let mut model = Zeroizing::new(Vec::new());
    model.try_reserve_exact(info.len() as usize + 1).map_err(io::Error::other)?;
    file.take(info.len() + 1).read_to_end(&mut model)?;
    if model.len() as u64 != info.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "model size changed during read"));
    }
    if model.starts_with(AIVMXPK) {
        validate_selected(&model)?;
        return Ok((Cursor::new(model), info.len(), Format::PackedAivmx));
    }
    let conversion = Conversion::game_selected(&model)?;
    let mut output = Zeroizing::new(Vec::new());
    let bytes = conversion.write(&mut Cursor::new(&mut *output))?;
    Ok((Cursor::new(output), bytes, Format::PackedAivmx))
}

fn pack_selected(mut args: &[OsString]) -> io::Result<()> {
    let mut inputs = Vec::new();
    let (mut key, mut output, mut source) = (None, None, None);
    while !args.is_empty() {
        args = match args {
            [flag, id_value, path, rest @ ..] if flag == "--input" || flag == "--model" => {
                inputs.push(Input { id: id(id_value)?.to_owned(), path: PathBuf::from(path) });
                rest
            }
            [flag, path, rest @ ..] if flag == "--signing-key" && key.is_none() => {
                key = Some(Path::new(path));
                rest
            }
            [flag, path, rest @ ..] if flag == "--output" && output.is_none() => {
                output = Some(Path::new(path));
                rest
            }
            [flag, value, rest @ ..] if flag == "--password-source" && source.is_none() => {
                source = Some(match value.to_str() {
                    Some("prompt") => PasswordSource::Prompt,
                    Some("stdin") => PasswordSource::Stdin,
                    _ => return Err(usage()),
                });
                rest
            }
            _ => return Err(usage()),
        };
    }
    let key = read_key(key.ok_or_else(usage)?)?;
    let source = source.unwrap_or(PasswordSource::Auto);
    pack_with(output.ok_or_else(usage)?, &inputs, &key, |id| password(id, source), prepare_selected)
}

fn id(value: &OsString) -> io::Result<&str> { value.to_str().ok_or_else(usage) }

fn hex(data: &[u8]) -> String { data.iter().map(|b| format!("{b:02x}")).collect() }

fn run() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let Some((action, tail)) = args.split_first() else { return Err(usage()); };
    match (action.to_str(), tail) {
        (Some("--help"), []) => println!("{USAGE}"),
        (Some("keygen"), [seed_file, key_file]) => {
            let seed = generate_signing_seed()?;
            // Refuse overwrites. If publishing the public file fails, the seed file remains.
            let key = public_key(&seed)?;
            write_new(Path::new(seed_file), &*seed)?;
            write_new(Path::new(key_file), &key)?;
        }
        (Some("pack"), args) if args.first().is_some_and(|arg| arg.to_string_lossy().starts_with("--")) => {
            pack_selected(args)?;
        }
        (Some("pack"), [seed_file, output, inputs @ ..]) if !inputs.is_empty() && inputs.len() % 2 == 0 => {
            let seed = read_key(Path::new(seed_file))?;
            let models = inputs.chunks_exact(2).map(|pair| Ok(Input {
                id: id(&pair[0])?.to_owned(),
                path: PathBuf::from(&pair[1]),
            })).collect::<io::Result<Vec<_>>>()?;
            pack(Path::new(output), &models, &seed, |id| password(id, PasswordSource::Auto))?;
        }
        (Some("inspect"), [key_file, pack_file]) => {
            let key = read_key(Path::new(key_file))?;
            let reader = PackReader::open(Path::new(pack_file), &key)?;
            println!("pack_id={}", hex(&reader.pack_id()));
            println!("id\tformat\tbytes");
            for model in reader.models() {
                let format = match model.format {
                    Format::Aivmx => "aivmx",
                    Format::PackedAivmx => "aivmxpk",
                };
                println!("{}\t{}\t{}", model.id, format, model.bytes);
            }
        }
        (Some("verify"), [key_file, pack_file, selected @ ..]) if selected.len() <= 1 => {
            let key = read_key(Path::new(key_file))?;
            let mut reader = PackReader::open(Path::new(pack_file), &key)?;
            if let [model] = selected {
                let model = id(model)?;
                let digest = reader.plaintext_sha256(model, &password(model, PasswordSource::Auto)?)?;
                println!("sha256={}", hex(&digest));
            } else {
                reader.verify()?;
                println!("verified");
            }
        }
        _ => return Err(usage()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
