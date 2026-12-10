//! Bounded access to the original protobuf byte ranges.
use std::{io, ops::Range};

use crate::invalid;

const MAX_FIELDS: usize = 262_144;

#[derive(Clone, Debug)]
pub(crate) struct Field {
    pub(crate) tag: u32,
    pub(crate) wire: u8,
    pub(crate) body: Range<usize>,
}

impl Field {
    pub(crate) fn data<'a>(&self, source: &'a [u8], wire: u8) -> io::Result<&'a [u8]> {
        if self.wire != wire {
            return Err(invalid(format!("incorrect wire type for protobuf field {}", self.tag)));
        }
        Ok(&source[self.body.clone()])
    }
}

pub(crate) fn varint(source: &[u8], position: &mut usize) -> io::Result<u64> {
    let mut value = 0;
    for index in 0..10 {
        let byte = *source.get(*position).ok_or_else(|| invalid("truncated protobuf varint"))?;
        *position += 1;
        if index == 9 && byte > 1 {
            return Err(invalid("protobuf varint overflow"));
        }
        value |= u64::from(byte & 127) << (7 * index);
        if byte < 128 {
            return Ok(value);
        }
    }
    Err(invalid("protobuf varint overflow"))
}

pub(crate) fn fields(source: &[u8]) -> io::Result<Vec<Field>> {
    let mut position = 0;
    let mut result = Vec::new();
    while position < source.len() {
        if result.len() == MAX_FIELDS {
            return Err(invalid("too many fields in one protobuf message"));
        }
        let key = varint(source, &mut position)?;
        let tag = key >> 3;
        if !(1..=0x1fff_ffff).contains(&tag) {
            return Err(invalid("invalid protobuf field number"));
        }
        let wire = (key & 7) as u8;
        let length = match wire {
            0 => {
                let mut end = position;
                varint(source, &mut end)?;
                end - position
            }
            1 => 8,
            2 => usize::try_from(varint(source, &mut position)?)
                .map_err(|_| invalid("protobuf length overflow"))?,
            5 => 4,
            _ => return Err(invalid("unsupported protobuf wire type")),
        };
        if length > source.len() - position {
            return Err(invalid("truncated protobuf field"));
        }
        let end = position + length;
        result.push(Field { tag: tag as u32, wire, body: position..end });
        position = end;
    }
    Ok(result)
}

pub(crate) fn optional(fs: &[Field], tag: u32) -> io::Result<Option<&Field>> {
    let mut matches = fs.iter().filter(|field| field.tag == tag);
    let item = matches.next();
    if matches.next().is_some() {
        return Err(invalid(format!("duplicate protobuf field {tag}")));
    }
    Ok(item)
}

pub(crate) fn required(fs: &[Field], tag: u32) -> io::Result<&Field> {
    optional(fs, tag)?.ok_or_else(|| invalid(format!("required protobuf field {tag} missing")))
}

pub(crate) fn scalar(source: &[u8], field: &Field) -> io::Result<u64> {
    varint(field.data(source, 0)?, &mut 0)
}

pub(crate) fn string<'a>(source: &'a [u8], field: &Field) -> io::Result<&'a str> {
    std::str::from_utf8(field.data(source, 2)?)
        .map_err(|_| invalid(format!("protobuf field {} is not UTF-8", field.tag)))
}

