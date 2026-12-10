use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use std::{env, fs, io, path::{Path, PathBuf}};

fn source_file(manifest: &Value, root: &Path, key: &str) -> io::Result<PathBuf> {
    let relative = manifest[key]
        .as_str()
        .ok_or_else(|| invalid(format!("manifest must name a resource for {key}")))?;
    let path = root.join(relative).canonicalize()?;
    if !path.starts_with(root) {
        return Err(invalid(format!("manifest resource for {key} escapes its directory")));
    }
    println!("cargo:rerun-if-changed={}", path.display());
    Ok(path)
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn reference_response(path: &Path) -> Result<Value, Box<dyn std::error::Error>> {
    let path = path.canonicalize()?;
    let root = path.parent().expect("a manifest file has a parent directory");
    let source: Value = serde_json::from_slice(&fs::read(&path)?)?;
    let mut response = json!({});
    for key in ["manifest_version", "name", "brand_name", "uuid", "url",
                "default_sampling_rate", "frame_rate"] {
        response[key] = source.get(key).ok_or_else(|| invalid(format!("missing {key}")))?.clone();
    }
    response["icon"] = Value::String(STANDARD.encode(fs::read(source_file(&source, root, "icon")?)?));
    response["terms_of_service"] = Value::String(fs::read_to_string(
        source_file(&source, root, "terms_of_service")?,
    )?.replace("\r\n", "\n").replace('\r', "\n"));
    for key in ["update_infos", "dependency_licenses"] {
        let rows: Vec<Value> = serde_json::from_slice(&fs::read(source_file(&source, root, key)?)?)?;
        response[key] = Value::Array(rows);
    }
    response["supported_vvlib_manifest_version"] = Value::Null;
    let features = source["supported_features"].as_object()
        .ok_or_else(|| invalid("manifest must define supported_features"))?;
    response["supported_features"] = Value::Object(features.iter().map(|(key, item)| {
        let enabled = item["value"].as_bool()
            .ok_or_else(|| invalid(format!("feature {key} is missing a boolean value")))?;
        Ok((key.clone(), Value::Bool(enabled)))
    }).collect::<io::Result<_>>()?);
    Ok(response)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-env-changed=AIVIS_GAME_PACK_PUBLIC_KEY");
    let key_dst = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("game-pack-public.key");
    let key = match env::var_os("AIVIS_GAME_PACK_PUBLIC_KEY") {
        Some(path) => {
            let path = PathBuf::from(path);
            println!("cargo:rerun-if-changed={}", path.display());
            let bytes = fs::read(path)?;
            if bytes.len() != 32 {
                return Err(invalid("game-pack public key must contain 32 raw bytes").into());
            }
            bytes
        }
        None => Vec::new(),
    };
    fs::write(key_dst, key)?;

    println!("cargo:rerun-if-env-changed=AIVIS_RS_ENGINE_MANIFEST_SOURCE");
    let crate_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let supplied = env::var_os("AIVIS_RS_ENGINE_MANIFEST_SOURCE").map(PathBuf::from);
    emit_reading_assets()?;
    let fallback = crate_dir.join("src/local_api/engine_manifest.json");
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("engine_manifest.json");
    println!("cargo:rerun-if-changed={}", fallback.display());
    if let Some(source) = supplied {
        println!("cargo:rerun-if-changed={}", source.display());
        fs::write(output, serde_json::to_vec(&reference_response(&source)?)?)?;
    } else {
        println!("cargo:warning=Reference manifest assets are absent; embedding the standalone manifest");
        fs::copy(fallback, output)?;
    }
    Ok(())
}

fn emit_reading_assets() -> io::Result<()> {
    const ENV: &str = "AIVIS_RS_READING_ASSETS";
    println!("cargo:rerun-if-env-changed={ENV}");
    let directory = env::var_os(ENV).map(PathBuf::from);
    let output = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for name in ["uppercase_readings.tsv", "variant_readings.tsv", "latin_word_readings.tsv"] {
        let contents = if let Some(directory) = &directory {
            let path = directory.join(name);
            println!("cargo:rerun-if-changed={}", path.display());
            fs::read_to_string(&path).map_err(|e| {
                io::Error::new(e.kind(), format!("reading asset {}: {e}", path.display()))
            })?
        } else {
            String::new()
        };
        fs::write(output.join(name), contents)?;
    }
    Ok(())
}
