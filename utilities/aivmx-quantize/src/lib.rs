//! Shared first-release AIVMX quantization recipe and strict validation for game builds.
mod onnx;
mod packet;
mod selected;
mod wire;

use std::io::{self, Seek, Write};

pub const MAGIC: &[u8; 8] = b"AIVMXPK\0";
pub const MAX_BYTES: u64 = 384 * 1024 * 1024;
const MAX_RECORDS: usize = 65_536;
pub const GROUP_SIZE: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Int8Wide,
    Int4Selected,
}

impl Mode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Int8Wide => "int8-wide",
            Self::Int4Selected => "int4-selected",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Storage {
    Raw = 0,
    Fp16 = 1,
    Int8 = 2,
    Int4 = 3,
}

impl Storage {
    fn name(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

pub struct Conversion<'a> {
    model: &'a [u8],
    selection: onnx::Selection<'a>,
}

impl<'a> Conversion<'a> {
    pub fn new(model: &'a [u8], mode: Mode) -> io::Result<Self> {
        Self::plan(model, mode, false)
    }

    /// Use the selected INT4 recipe and refuse already quantized native ONNX kernels.
    pub fn game_selected(model: &'a [u8]) -> io::Result<Self> {
        Self::plan(model, Mode::Int4Selected, true)
    }

    fn plan(model: &'a [u8], mode: Mode, strict: bool) -> io::Result<Self> {
        if !(1..=MAX_BYTES).contains(&(model.len() as u64)) || model.starts_with(MAGIC) {
            return Err(invalid("expected a regular AIVMX model of up to 384 MiB"));
        }
        let selection = onnx::select(model, mode, strict)?;
        Ok(Self { model, selection })
    }

    pub fn write(&self, output: &mut (impl Write + Seek)) -> io::Result<u64> {
        let size = packet::encode(self.model, &self.selection.spans, output)?;
        if !(1..=MAX_BYTES).contains(&size) {
            return Err(invalid("packed file exceeds the reader's 384 MiB limit"));
        }
        Ok(size)
    }

    pub fn architecture(&self) -> &'static str {
        self.selection.architecture
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&'a str, &'static str, usize)> + '_ {
        self.selection.spans.iter().map(|span| (span.name, span.storage.name(), span.raw.len()))
    }
}

pub use selected::validate_selected;
