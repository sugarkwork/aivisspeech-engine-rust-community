# Third-party notices

This directory contains the Rust source of the utility. The executable links the Rust standard library and the following crates, as reported by `cargo tree --locked --edges normal`. The MIT license text supplied by each crate publisher is in `licenses/`. The [zeroize license text](../../licenses/zeroize-1.9.2/) is shared with the voice-pack tool. The Rust toolchain's library copyright and notices are included under `licenses/rust-stdlib`.

| Crate | Version | Published license |
| --- | --- | --- |
| base64 | 0.22.1 | MIT OR Apache-2.0 |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 |
| crc32fast | 1.5.6 | MIT OR Apache-2.0 |
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| memchr | 2.8.4 | Unlicense OR MIT |
| serde_core | 1.0.229 | MIT OR Apache-2.0 |
| serde_json | 1.0.157 | MIT OR Apache-2.0 |
| zeroize | 1.9.2 | Apache-2.0 OR MIT |
| zmij | 1.0.23 | MIT |

The Windows build uses the Rust MSVC target with the Microsoft C runtime linked statically. Python, ONNX Runtime, voice weights, and the Style-Bert-VITS2 exporter are separate from this distribution. Converted models retain their embedded license and attribution metadata.
