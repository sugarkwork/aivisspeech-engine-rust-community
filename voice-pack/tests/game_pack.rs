use std::{
    fs,
    io::{Cursor, Write},
    path::Path,
    process::{Command, Output, Stdio},
};

use aivmx_quantize::{Conversion, Mode};
use ring::{digest, rand::{SecureRandom, SystemRandom}};

fn cli(directory: &Path, args: &[&str], passwords: &str, success: bool) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_aivis-voice-pack"))
        .current_dir(directory)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(passwords.as_bytes()).unwrap();
    let output = child.wait_with_output().unwrap();
    assert_eq!(
        output.status.success(),
        success,
        "{}: {}",
        args[0],
        String::from_utf8_lossy(&output.stderr),
    );
    output
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn random_password() -> String {
    let mut bytes = [0; 24];
    SystemRandom::new().fill(&mut bytes).unwrap();
    hex(&bytes)
}

fn varint(mut value: usize, output: &mut Vec<u8>) {
    while value >= 128 {
        output.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    output.push(value as u8);
}

fn scalar(field: usize, value: usize, output: &mut Vec<u8>) {
    varint(field << 3, output);
    varint(value, output);
}

fn message(field: usize, value: &[u8], output: &mut Vec<u8>) {
    varint((field << 3) | 2, output);
    varint(value.len(), output);
    output.extend_from_slice(value);
}

fn model(scale: f32) -> Vec<u8> {
    let mut graph = Vec::new();
    for (tensor, scope) in [
        ("duration", "/dp/proj/MatMul"),
        ("decoder", "/dec/conv_post/MatMul"),
        ("flow", "/flow/example/ffn_layers.0/MatMul"),
        ("other", "/enc_p/MatMul"),
    ] {
        let mut node = Vec::new();
        message(1, b"input", &mut node);
        message(1, tensor.as_bytes(), &mut node);
        message(2, format!("{tensor}_out").as_bytes(), &mut node);
        message(3, scope.as_bytes(), &mut node);
        message(4, b"MatMul", &mut node);
        message(1, &node, &mut graph);

        let weights: Vec<_> = (0..1024).flat_map(|i| (i as f32 * scale).to_le_bytes()).collect();
        let mut initializer = Vec::new();
        scalar(1, 32, &mut initializer);
        scalar(1, 32, &mut initializer);
        scalar(2, 1, &mut initializer);
        message(8, tensor.as_bytes(), &mut initializer);
        message(9, &weights, &mut initializer);
        message(5, &initializer, &mut graph);
    }

    // The packer probes the graph and initializer layout without running inference.
    message(11, b"\x0a\x05input", &mut graph);
    message(12, b"\x0a\x08flow_out", &mut graph);
    let mut model = Vec::new();
    scalar(1, 10, &mut model);
    message(7, &graph, &mut model);
    for (key, value) in [
        ("aivm_manifest", r#"{"manifest_version":"1.0","model_architecture":"Style-Bert-VITS2 (JP-Extra)"}"#),
        ("aivm_hyper_parameters", r#"{"data":{"use_jp_extra":true}}"#),
        ("aivm_style_vectors", "k05VTVBZ"),
    ] {
        let mut property = Vec::new();
        message(1, key.as_bytes(), &mut property);
        message(2, value.as_bytes(), &mut property);
        message(14, &property, &mut model);
    }
    model
}

fn quantize(source: &[u8], mode: Mode) -> Vec<u8> {
    let mut output = Cursor::new(Vec::new());
    Conversion::new(source, mode).unwrap().write(&mut output).unwrap();
    output.into_inner()
}

fn verify_digest(directory: &Path, id: &str, password: &str, plaintext: &[u8]) {
    let output = cli(directory, &["verify", "release.pub", "game.aivpk", id], password, true);
    let expected = hex(digest::digest(&digest::SHA256, plaintext).as_ref());
    assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), format!("sha256={expected}"));
}

#[test]
fn mixed_inputs_verify_selectively_and_reject_replacements() {
    let scratch = tempfile::tempdir().unwrap();
    let directory = scratch.path();
    let first = model(0.001);
    let second = model(0.002);
    let expected = quantize(&first, Mode::Int4Selected);
    let selected = quantize(&second, Mode::Int4Selected);
    fs::write(directory.join("first.aivmx"), &first).unwrap();
    fs::write(directory.join("selected.aivmx"), &selected).unwrap();
    fs::write(directory.join("wide.aivmx"), quantize(&second, Mode::Int8Wide)).unwrap();
    cli(directory, &["keygen", "release.seed", "release.pub"], "", true);
    cli(directory, &["keygen", "other.seed", "other.pub"], "", true);
    let first_password = random_password();
    let second_password = random_password();
    let passwords = format!("{first_password}\n{second_password}\n");
    cli(directory, &[
        "pack", "--signing-key", "release.seed", "--output", "game.aivpk",
        "--input", "first", "first.aivmx", "--model", "second", "selected.aivmx",
        "--password-source", "stdin",
    ], &passwords, true);

    cli(directory, &["inspect", "release.pub", "game.aivpk"], "", true);
    cli(directory, &["inspect", "other.pub", "game.aivpk"], "", false);
    cli(directory, &["verify", "release.pub", "game.aivpk"], "", true);
    cli(directory, &["verify", "release.pub", "game.aivpk", "first"], &second_password, false);
    verify_digest(directory, "first", &first_password, &expected);
    verify_digest(directory, "second", &second_password, &selected);

    cli(directory, &[
        "pack", "--signing-key", "release.seed", "--output", "rejected.aivpk",
        "--input", "first", "first.aivmx", "--input", "other", "wide.aivmx",
        "--password-source", "stdin",
    ], &passwords, false);
    assert!(!directory.join("rejected.aivpk").exists());
    assert!(!fs::read_dir(directory).unwrap().any(|entry| {
        entry.unwrap().file_name().to_string_lossy().starts_with(".aivpk-")
    }));

    // The first encrypted chunk follows the 44-byte v1 header.
    let game = directory.join("game.aivpk");
    let mut modified = fs::read(&game).unwrap();
    modified[44] ^= 1;
    fs::write(game, modified).unwrap();
    cli(directory, &["verify", "release.pub", "game.aivpk"], "", false);
    cli(directory, &["verify", "release.pub", "game.aivpk", "first"], &first_password, false);
    verify_digest(directory, "second", &second_password, &selected);
}
