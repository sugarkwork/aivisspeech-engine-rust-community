//! Offline packer for compatible, inline Style-Bert-VITS2 AIVMX models.
mod publish;

use aivmx_quantize::{Conversion, GROUP_SIZE, MAGIC, MAX_BYTES, Mode};

use std::{
    env,
    ffi::OsStr,
    fs::File,
    io::{self, BufWriter, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

const HELP: &str = "\
Usage: aivmx-quantize <int8-wide|int4-selected> <input.aivmx> <output.aivmx> [--json]\n\
\n\
int8-wide      INT8 for eligible kernels, FP16 for other eligible tensors\n\
int4-selected  INT4 for flow FFN kernels, INT8 for other eligible kernels, otherwise FP16\n\
\n\
Output is AIVMXPK v1 for the compatible Rust Aivis engine. The output must be a new file.\n\
--json prints the selected tensors, their storage types and byte counts.\n\
--version prints the utility version.\n";

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn read_model(path: &Path) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let info = file.metadata()?;
    if !info.is_file() || !(1..=MAX_BYTES).contains(&info.len()) {
        return Err(invalid("input must be a regular AIVMX file between 1 byte and 384 MiB"));
    }
    let mut model = Vec::new();
    model.try_reserve_exact(info.len() as usize).map_err(io::Error::other)?;
    file.take(info.len() + 1).read_to_end(&mut model)?;
    if model.len() as u64 != info.len() {
        return Err(invalid("input size changed while being read"));
    }
    if model.starts_with(MAGIC) {
        return Err(invalid("input is already packed (AIVMXPK); use the original AIVMX"));
    }
    Ok(model)
}

fn check_extension(path: &Path) -> io::Result<()> {
    if path.extension().and_then(OsStr::to_str).is_some_and(|ext| ext.eq_ignore_ascii_case("aivmx")) {
        return Ok(());
    }
    Err(invalid(format!("expected an .aivmx filename: {}", path.display())))
}

fn pack(mode: Mode, input: &Path, output: &Path, json: bool) -> io::Result<()> {
    check_extension(input)?;
    check_extension(output)?;
    let destination = publish::validate_destination(output)?;
    let model = read_model(input)?;
    let selected = Conversion::new(&model, mode)?;

    let (temporary, file) = publish::Temporary::create(destination.parent().unwrap())?;
    let mut writer = BufWriter::new(file);
    let size = selected.write(&mut writer)?;
    writer.get_ref().sync_all()?;
    drop(writer);
    temporary.publish(&destination)?;

    let mut counts = std::collections::BTreeMap::new();
    let mut weights = std::collections::BTreeMap::new();
    for (_, storage, bytes) in selected.tensors() {
        *counts.entry(storage).or_insert(0usize) += 1;
        *weights.entry(storage).or_insert(0usize) += bytes;
    }
    let mut stdout = io::stdout().lock();
    if json {
        let tensors = selected.tensors().map(|(name, storage, bytes)| serde_json::json!({
            "tensor":name, "storage":storage, "fp32_bytes":bytes,
        })).collect::<Vec<_>>();
        let stats = serde_json::json!({
            "recipe":mode.name(), "architecture":selected.architecture(),
            "format":"AIVMXPK", "version":1, "group_size":GROUP_SIZE,
            "input_bytes":model.len(), "output_bytes":size,
            "converted_tensor_count":counts, "converted_fp32_bytes":weights, "tensors":tensors,
        });
        serde_json::to_writer(&mut stdout, &stats).map_err(io::Error::other)?;
        writeln!(stdout)?;
    } else {
        writeln!(stdout, "{} {}: {} -> {} bytes (AIVMXPK v1)",
            selected.architecture(), mode.name(), model.len(), size)?;
        writeln!(stdout, "Converted tensors: {counts:?}")?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [flag] if flag == "--help" || flag == "-h" => {
            print!("{HELP}");
            return ExitCode::SUCCESS;
        }
        [flag] if flag == "--version" => {
            println!("aivmx-quantize {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        _ => {}
    }

    let (recipe, input, output, json) = match args.as_slice() {
        [recipe, input, output] => (recipe, input, output, false),
        [recipe, input, output, flag] if flag == "--json" => (recipe, input, output, true),
        _ => {
            eprint!("{HELP}");
            return ExitCode::from(2);
        }
    };
    let mode = match recipe.to_str() {
        Some("int8-wide") => Mode::Int8Wide,
        Some("int4-selected") => Mode::Int4Selected,
        _ => {
            eprintln!("aivmx-quantize: unknown recipe. Use --help.");
            return ExitCode::from(2);
        }
    };
    match pack(mode, &PathBuf::from(input), &PathBuf::from(output), json) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("aivmx-quantize: {error}");
            ExitCode::from(1)
        }
    }
}

