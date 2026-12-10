//! Identify exactly the initializer spans selected by the storage experiment.
use std::{collections::{HashMap, HashSet}, io, ops::Range};

use base64::Engine;
use serde_json::Value;

use crate::{MAX_RECORDS, Mode, Storage, invalid, wire::{self, Field}};

const MIN_TENSOR_BYTES: usize = 4096;
const MAX_METADATA_BYTES: usize = 16 * 1024 * 1024;

pub(crate) struct Selection<'a> {
    pub(crate) architecture: &'static str,
    pub(crate) spans: Vec<Span<'a>>,
}

pub(crate) struct Span<'a> {
    pub(crate) name: &'a str,
    pub(crate) raw: Range<usize>,
    pub(crate) storage: Storage,
}

#[derive(Default)]
struct Kernel {
    protected: bool,
    flow_ffn: bool,
}

fn json(metadata: &[u8], key: &str) -> io::Result<Value> {
    serde_json::from_slice(metadata)
        .map_err(|error| invalid(format!("invalid {key} JSON: {error}")))
}

fn architecture(source: &[u8], model: &[Field]) -> io::Result<&'static str> {
    let mut metadata = HashMap::new();
    for field in model.iter().filter(|f| f.tag == 14) {
        let entry = field.data(source, 2)?;
        let properties = wire::fields(entry)?;
        let key = wire::string(entry, wire::required(&properties, 1)?)?;
        let value = wire::required(&properties, 2)?.data(entry, 2)?;
        if metadata.insert(key, value).is_some() {
            return Err(invalid(format!("duplicate ONNX metadata key {key:?}")));
        }
    }
    let value = |key| {
        metadata.get(key).copied()
            .filter(|value| !value.is_empty() && value.len() <= MAX_METADATA_BYTES)
            .ok_or_else(|| invalid(format!("missing or oversized {key} metadata")))
    };
    let manifest = json(value("aivm_manifest")?, "aivm_manifest")?;
    if manifest["manifest_version"].as_str() != Some("1.0") {
        return Err(invalid("unsupported AIVM manifest version (expected 1.0)"));
    }
    let (label, jp_extra) = match manifest["model_architecture"].as_str() {
        Some("Style-Bert-VITS2") => ("Style-Bert-VITS2", false),
        Some("Style-Bert-VITS2 (JP-Extra)") => ("Style-Bert-VITS2 (JP-Extra)", true),
        _ => return Err(invalid("expected a Style-Bert-VITS2 or JP-Extra AIVMX")),
    };
    let hps = json(value("aivm_hyper_parameters")?, "aivm_hyper_parameters")?;
    let data = hps["data"].as_object().ok_or_else(|| invalid("missing AIVMX data parameters"))?;
    if data.get("use_jp_extra").is_some_and(|flag| flag.as_bool() != Some(jp_extra)) {
        return Err(invalid("AIVMX architecture and hyper-parameters disagree"));
    }
    let styles = base64::engine::general_purpose::STANDARD
        .decode(value("aivm_style_vectors")?)
        .map_err(|_| invalid("invalid AIVMX style vector base64"))?;
    if !styles.starts_with(b"\x93NUMPY") {
        return Err(invalid("expected an embedded NumPy style vector file"));
    }
    Ok(label)
}

fn require_inline(tensor: &[u8], fields: &[Field]) -> io::Result<()> {
    if fields.iter().any(|f| matches!(f.tag, 3 | 13))
        || wire::optional(fields, 14)?.map(|field| wire::scalar(tensor, field)).transpose()?.unwrap_or(0) != 0
    {
        return Err(invalid("external or segmented tensors are unsupported"));
    }
    Ok(())
}

fn shape(source: &[u8], fields: &[Field]) -> io::Result<(usize, usize)> {
    let mut rank = 0;
    let mut elements = 1usize;
    for field in fields.iter().filter(|f| f.tag == 1) {
        if !matches!(field.wire, 0 | 2) {
            return Err(invalid("invalid initializer dimensions"));
        }
        let encoded = field.data(source, field.wire)?;
        let mut position = 0;
        while position < encoded.len() {
            let dimension = wire::varint(encoded, &mut position)?;
            if dimension > i64::MAX as u64 {
                return Err(invalid("initializer has a negative dimension"));
            }
            let dimension = usize::try_from(dimension).map_err(|_| invalid("dimension exceeds usize"))?;
            elements = elements.checked_mul(dimension)
                .ok_or_else(|| invalid("initializer size overflow"))?;
            rank += 1;
        }
    }
    Ok((rank, elements))
}

fn check_attribute(node: &[u8], field: &Field) -> io::Result<()> {
    let attr = field.data(node, 2)?;
    for entry in wire::fields(attr)? {
        match entry.tag {
            6 | 11 | 22 | 23 => return Err(invalid("nested graphs and sparse tensors are unsupported")),
            5 | 10 => {
                let tensor = entry.data(attr, 2)?;
                require_inline(tensor, &wire::fields(tensor)?)?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn kernels<'a>(graph: &'a [u8], fields: &[Field], strict: bool) -> io::Result<HashMap<&'a str, Kernel>> {
    let mut uses = HashMap::<_, Kernel>::new();
    let mut duration_anchor = false;
    let mut decoder_anchor = false;
    for field in fields.iter().filter(|f| f.tag == 1) {
        let node = field.data(graph, 2)?;
        let values = wire::fields(node)?;
        let op = wire::string(node, wire::required(&values, 4)?)?;
        if strict && (op.starts_with("QLinear") || matches!(op,
            "QuantizeLinear" | "DequantizeLinear" | "DynamicQuantizeLinear" |
            "ConvInteger" | "MatMulInteger" | "MatMulNBits" | "MatMulFpQ4"
        )) {
            return Err(invalid("native quantized ONNX operators are unsupported"));
        }
        for attr in values.iter().filter(|f| f.tag == 5) {
            check_attribute(node, attr)?;
        }
        if !matches!(op, "Conv" | "ConvTranspose" | "MatMul" | "Gemm") {
            continue;
        }
        let Some(weight) = values.iter().filter(|f| f.tag == 1).nth(1) else {
            continue;
        };
        let name = wire::optional(&values, 3)?
            .map(|name| wire::string(node, name)).transpose()?.unwrap_or("");
        let duration = name.starts_with("/dp/") || name.starts_with("/sdp/");
        let decoder = name.starts_with("/dec/conv_post/");
        duration_anchor |= duration;
        decoder_anchor |= decoder;
        let use_info = uses.entry(wire::string(node, weight)?).or_default();
        use_info.protected |= duration || decoder;
        use_info.flow_ffn |= name.starts_with("/flow/") && name.contains("ffn_layers.");
    }
    if !duration_anchor || !decoder_anchor {
        return Err(invalid("graph is missing the duration or final decoder names required by the recipe"));
    }
    Ok(uses)
}

pub(crate) fn select(source: &[u8], mode: Mode, strict: bool) -> io::Result<Selection<'_>> {
    let model = wire::fields(source)?;
    if wire::scalar(source, wire::required(&model, 1)?)? == 0 {
        return Err(invalid("missing ONNX IR version"));
    }
    if model.iter().any(|f| matches!(f.tag, 20 | 25 | 26)) {
        return Err(invalid("ONNX training, local functions and device configurations are unsupported"));
    }
    let graph_field = wire::required(&model, 7)?;
    let graph = graph_field.data(source, 2)?;
    let arch = architecture(source, &model)?;
    let graph_fields = wire::fields(graph)?;
    if graph_fields.iter().any(|f| f.tag == 15) {
        return Err(invalid("sparse initializers are unsupported"));
    }
    if !graph_fields.iter().any(|f| f.tag == 11 && f.wire == 2)
        || !graph_fields.iter().any(|f| f.tag == 12 && f.wire == 2)
    {
        return Err(invalid("expected an ONNX graph with inputs and outputs"));
    }
    let kernels = kernels(graph, &graph_fields, strict)?;
    let mut names = HashSet::new();
    let mut spans = Vec::new();
    let mut quantized = false;
    for tensor_field in graph_fields.iter().filter(|f| f.tag == 5) {
        let tensor = tensor_field.data(graph, 2)?;
        let info = wire::fields(tensor)?;
        require_inline(tensor, &info)?;
        let name = wire::string(tensor, wire::required(&info, 8)?)?;
        if name.is_empty() || !names.insert(name) {
            return Err(invalid(format!("empty or duplicate ONNX initializer name {name:?}")));
        }
        let data_type = wire::scalar(tensor, wire::required(&info, 2)?)?;
        if data_type != 1 {
            if strict && kernels.contains_key(name) {
                return Err(invalid("non-FLOAT32 native kernel weights are unsupported"));
            }
            continue;
        }
        let Some(raw_field) = wire::optional(&info, 9)? else {
            continue;
        };
        let raw = raw_field.data(tensor, 2)?;
        let (rank, count) = shape(tensor, &info)?;
        if count.checked_mul(4) != Some(raw.len()) {
            return Err(invalid(format!("FLOAT32 initializer shape and byte length disagree: {name}")));
        }
        if raw.len() < MIN_TENSOR_BYTES || rank < 2 || floats(raw).any(|n| !n.is_finite() || n.abs() > 65504.0) {
            continue;
        }
        let storage = match kernels.get(name) {
            Some(kernel) if !kernel.protected => {
                if mode == Mode::Int4Selected && kernel.flow_ffn {
                    Storage::Int4
                } else {
                    Storage::Int8
                }
            }
            _ => Storage::Fp16,
        };
        quantized |= matches!((mode, storage), (Mode::Int4Selected, Storage::Int4) | (Mode::Int8Wide, Storage::Int8));
        if spans.len() == (MAX_RECORDS - 1) / 2 {
            return Err(invalid("too many eligible tensors for the packed AIVMX reader"));
        }
        let offset = graph_field.body.start + tensor_field.body.start;
        spans.push(Span {
            name,
            raw: offset + raw_field.body.start..offset + raw_field.body.end,
            storage,
        });
    }
    if !quantized {
        return Err(invalid("no tensors match the requested integer recipe"));
    }
    Ok(Selection { architecture: arch, spans })
}

pub(crate) fn floats(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes.chunks_exact(4).map(|part| f32::from_le_bytes(part.try_into().unwrap()))
}

