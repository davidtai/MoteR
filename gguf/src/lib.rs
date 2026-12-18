//! Zero-copy GGUF reader: every shard is mapped, and metadata strings, arrays and tensor data are read where the
//! maps have them. Ported from mote's src/gguf.zig, itself lifted from mlx-serve (src/sdk/quant/gguf/gguf.zig).
//!
//! Zig kept slices into the maps inside the `File`. Rust can't let a struct borrow from itself, so the `File` keeps
//! byte ranges, and its getters give views (`Value<'_>`, `Array<'_>`, `File::data`) that borrow the `File`.

use std::collections::HashMap;
use std::io::Read;

use quants::GgmlType;
use sys::Mapping;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadMagic,
    UnsupportedVersion,
    Truncated,
    BadValueType,
    BadTensor,
    DuplicateKey,
    BadSplit,
    FileNotFound,
    StatFailed,
    /// Linux refused to map the file. Zig gave the error of `std.posix.mmap`.
    MapFailed,
}

/// The GGUF metadata value types, in the order of their ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    const ALL: [ValueType; 13] = [
        ValueType::U8,
        ValueType::I8,
        ValueType::U16,
        ValueType::I16,
        ValueType::U32,
        ValueType::I32,
        ValueType::F32,
        ValueType::Bool,
        ValueType::String,
        ValueType::Array,
        ValueType::U64,
        ValueType::I64,
        ValueType::F64,
    ];

    /// The type of an on-disk id, `None` for an id that GGUF doesn't define (Zig's `_`).
    fn from_id(id: u32) -> Option<ValueType> {
        if (id as usize) < ValueType::ALL.len() { Some(ValueType::ALL[id as usize]) } else { None }
    }

    /// The name that Zig's `@tagName` gave.
    pub fn name(self) -> &'static str {
        match self {
            ValueType::U8 => "u8",
            ValueType::I8 => "i8",
            ValueType::U16 => "u16",
            ValueType::I16 => "i16",
            ValueType::U32 => "u32",
            ValueType::I32 => "i32",
            ValueType::F32 => "f32",
            ValueType::Bool => "bool",
            ValueType::String => "string",
            ValueType::Array => "array",
            ValueType::U64 => "u64",
            ValueType::I64 => "i64",
            ValueType::F64 => "f64",
        }
    }
}

fn scalar_size(t: ValueType) -> Option<usize> {
    match t {
        ValueType::U8 | ValueType::I8 | ValueType::Bool => Some(1),
        ValueType::U16 | ValueType::I16 => Some(2),
        ValueType::U32 | ValueType::I32 | ValueType::F32 => Some(4),
        ValueType::U64 | ValueType::I64 | ValueType::F64 => Some(8),
        ValueType::String | ValueType::Array => None,
    }
}

/// A metadata value, borrowed from the file.
#[derive(Clone, Copy, Debug)]
pub enum Value<'a> {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    String(&'a [u8]),
    Array(Array<'a>),
}

impl<'a> Value<'a> {
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Uint(v) => i64::try_from(*v).ok(),
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Array<'a> {
    pub elem_type: ValueType,
    pub len: usize,
    /// Raw payload. Strings are (u64 len, bytes) back to back: walk them with `strings()`.
    pub bytes: &'a [u8],
}

impl<'a> Array<'a> {
    pub fn strings(&self) -> Strings<'a> {
        assert!(self.elem_type == ValueType::String);
        Strings { reader: Reader::new(self.bytes), left: self.len }
    }

    pub fn float(&self, i: usize) -> f64 {
        let size = scalar_size(self.elem_type).unwrap();
        let mut reader = Reader::new(&self.bytes[i * size..]);
        match reader.scalar(self.elem_type).unwrap() {
            Value::Float(v) => v,
            _ => unreachable!(),
        }
    }

    /// A scalar element as i64 (token types, eos id lists, ...).
    pub fn int(&self, i: usize) -> i64 {
        let size = scalar_size(self.elem_type).unwrap();
        let mut reader = Reader::new(&self.bytes[i * size..]);
        reader.scalar(self.elem_type).unwrap().as_int().unwrap()
    }
}

pub struct Strings<'a> {
    reader: Reader<'a>,
    left: usize,
}

impl<'a> Iterator for Strings<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        // The parse validated every string.
        Some(self.reader.string().unwrap())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tensor {
    /// ggml order: dims[0] is the row length (in_features for a linear).
    pub dims: [u64; 4],
    pub n_dims: u32,
    /// The on-disk type id. `ty()` gives its type, if this port can decode it.
    pub type_id: u32,
    /// The shard that holds the data, and its byte offset there.
    pub shard: u32,
    pub offset: u64,
    /// The data's length in bytes. 0 for a type that has no decoder: such a tensor stays in the directory with no
    /// data, so that the loader can name it.
    pub size: u64,
}

impl Tensor {
    pub fn ty(&self) -> Option<GgmlType> {
        GgmlType::from_id(self.type_id)
    }

    pub fn elems(&self) -> u64 {
        let mut n: u64 = 1;
        for i in 0..self.n_dims as usize {
            n *= self.dims[i];
        }
        n
    }
}

/// A byte range of a shard.
#[derive(Clone, Copy, Debug)]
struct Span {
    start: usize,
    len: usize,
}

impl Span {
    fn of<'a>(&self, bytes: &'a [u8]) -> &'a [u8] {
        &bytes[self.start..self.start + self.len]
    }
}

/// A metadata value as the `File` keeps it: scalars by value, strings and arrays as ranges of the first shard.
#[derive(Clone, Copy, Debug)]
enum Stored {
    /// Only `Uint`, `Int`, `Float` and `Bool`.
    Scalar(Value<'static>),
    String(Span),
    Array { elem_type: ValueType, len: usize, bytes: Span },
}

impl Stored {
    fn view<'a>(&self, bytes: &'a [u8]) -> Value<'a> {
        match self {
            Stored::Scalar(v) => *v,
            Stored::String(s) => Value::String(s.of(bytes)),
            Stored::Array { elem_type, len, bytes: s } => Value::Array(Array { elem_type: *elem_type, len: *len, bytes: s.of(bytes) }),
        }
    }

    fn as_int(&self) -> Option<i64> {
        match self {
            Stored::Scalar(v) => v.as_int(),
            _ => None,
        }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Reader<'a> {
        Reader { buf, pos: 0 }
    }

    fn take(&mut self, n: u64) -> Result<&'a [u8], Error> {
        if n > (self.buf.len() - self.pos) as u64 {
            return Err(Error::Truncated);
        }
        let start = self.pos;
        self.pos += n as usize;
        Ok(&self.buf[start..self.pos])
    }

    fn read_u8(&mut self) -> Result<u8, Error> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, Error> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, Error> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, Error> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn string(&mut self) -> Result<&'a [u8], Error> {
        let n = self.read_u64()?;
        self.take(n)
    }

    fn string_span(&mut self) -> Result<Span, Error> {
        let n = self.read_u64()?;
        let start = self.pos;
        let len = self.take(n)?.len();
        Ok(Span { start, len })
    }

    fn scalar(&mut self, t: ValueType) -> Result<Value<'static>, Error> {
        Ok(match t {
            ValueType::U8 => Value::Uint(self.read_u8()? as u64),
            ValueType::U16 => Value::Uint(self.read_u16()? as u64),
            ValueType::U32 => Value::Uint(self.read_u32()? as u64),
            ValueType::U64 => Value::Uint(self.read_u64()?),
            ValueType::I8 => Value::Int((self.read_u8()? as i8) as i64),
            ValueType::I16 => Value::Int((self.read_u16()? as i16) as i64),
            ValueType::I32 => Value::Int((self.read_u32()? as i32) as i64),
            ValueType::I64 => Value::Int(self.read_u64()? as i64),
            ValueType::F32 => Value::Float(f32::from_bits(self.read_u32()?) as f64),
            ValueType::F64 => Value::Float(f64::from_bits(self.read_u64()?)),
            ValueType::Bool => Value::Bool(self.read_u8()? != 0),
            ValueType::String | ValueType::Array => return Err(Error::BadValueType),
        })
    }

    fn value(&mut self) -> Result<Stored, Error> {
        let t = ValueType::from_id(self.read_u32()?);
        if t == Some(ValueType::String) {
            return Ok(Stored::String(self.string_span()?));
        }
        if t == Some(ValueType::Array) {
            let et = ValueType::from_id(self.read_u32()?);
            // A u64 always fits a usize on x86-64, where Zig's `std.math.cast` can't fail.
            let len = self.read_u64()? as usize;
            let start = self.pos;
            let elem_type = match et {
                Some(elem_type) => elem_type,
                None => return Err(Error::BadValueType),
            };
            if elem_type == ValueType::String {
                for _ in 0..len {
                    self.string()?;
                }
            } else {
                let size = match scalar_size(elem_type) {
                    Some(size) => size,
                    None => return Err(Error::BadValueType),
                };
                let total = match (size as u64).checked_mul(len as u64) {
                    Some(total) => total,
                    None => return Err(Error::Truncated),
                };
                self.take(total)?;
            }
            return Ok(Stored::Array { elem_type, len, bytes: Span { start, len: self.pos - start } });
        }
        match t {
            Some(t) => Ok(Stored::Scalar(self.scalar(t)?)),
            None => Err(Error::BadValueType),
        }
    }
}

/// `general.architecture` of the GGUF at `path`, where the file opens with it as llama.cpp's do: all that a scan
/// of many files reads of each (one read of at most 128 bytes).
pub fn architecture(path: &str) -> Option<Vec<u8>> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut buf = [0u8; 128];
    let n = file.read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    let mut reader = Reader::new(&buf[..n]);
    if reader.take(4).ok()? != &b"GGUF"[..] {
        return None;
    }
    reader.take(20).ok()?; // the version and the two counts
    if reader.string().ok()? != &b"general.architecture"[..] {
        return None;
    }
    match reader.value().ok()? {
        Stored::String(s) => Some(s.of(&buf[..n]).to_vec()),
        _ => None,
    }
}

/// Tensors by name, in the order that the file lists them (Zig's `StringArrayHashMap`).
struct Tensors {
    list: Vec<(Vec<u8>, Tensor)>,
    index: HashMap<Vec<u8>, usize>,
}

impl Tensors {
    fn new() -> Tensors {
        Tensors { list: Vec::new(), index: HashMap::new() }
    }

    fn get(&self, name: &[u8]) -> Option<&Tensor> {
        match self.index.get(name) {
            Some(&i) => Some(&self.list[i].1),
            None => None,
        }
    }

    /// Zig's `put`: a name seen before keeps its place and takes the new tensor.
    fn put(&mut self, name: Vec<u8>, t: Tensor) {
        if let Some(&i) = self.index.get(&name) {
            self.list[i].1 = t;
            return;
        }
        self.index.insert(name.clone(), self.list.len());
        self.list.push((name, t));
    }
}

/// What one shard holds.
struct Part {
    kv: HashMap<Vec<u8>, Stored>,
    tensors: Tensors,
}

/// Reads `bytes` as shard `shard`: its metadata, as ranges of `bytes`, and its tensors.
fn parse(bytes: &[u8], shard: u32) -> Result<Part, Error> {
    let mut reader = Reader::new(bytes);
    if reader.take(4)? != &b"GGUF"[..] {
        return Err(Error::BadMagic);
    }
    let version = reader.read_u32()?;
    if version < 2 || version > 3 {
        return Err(Error::UnsupportedVersion);
    }
    let n_tensors = reader.read_u64()?;
    let n_kv = reader.read_u64()?;

    let mut kv: HashMap<Vec<u8>, Stored> = HashMap::new();
    for _ in 0..n_kv {
        let key = reader.string()?;
        if kv.contains_key(key) {
            return Err(Error::DuplicateKey);
        }
        let value = reader.value()?;
        kv.insert(key.to_vec(), value);
    }

    // Zig allocated all of them first, so a count past the memory gave OutOfMemory. Here the reads give Truncated.
    let mut pending: Vec<(Vec<u8>, Tensor)> = Vec::new();
    for _ in 0..n_tensors {
        let name = reader.string()?.to_vec();
        let n_dims = reader.read_u32()?;
        if n_dims > 4 {
            return Err(Error::BadTensor);
        }
        let mut dims = [1u64; 4];
        for d in 0..n_dims as usize {
            dims[d] = reader.read_u64()?;
        }
        let type_id = reader.read_u32()?;
        let offset = reader.read_u64()?;
        pending.push((name, Tensor { dims, n_dims, type_id, shard, offset, size: 0 }));
    }

    // Zig panicked on a negative alignment, in its cast to u64.
    let alignment: u64 = match kv.get(&b"general.alignment"[..]) {
        Some(v) => match v.as_int() {
            Some(a) if a < 0 => return Err(Error::BadTensor),
            Some(a) => a as u64,
            None => 32,
        },
        None => 32,
    };
    if alignment == 0 {
        return Err(Error::BadTensor);
    }
    let data_start = (reader.pos as u64 + alignment - 1) / alignment * alignment;

    let mut tensors = Tensors::new();
    for (name, pending_tensor) in pending {
        let mut t = pending_tensor;
        t.offset = match data_start.checked_add(t.offset) {
            Some(offset) => offset,
            None => return Err(Error::BadTensor),
        };
        if let Some(ty) = t.ty() {
            if t.dims[0] % ty.block_elems() as u64 != 0 {
                return Err(Error::BadTensor);
            }
            let size = t.elems() / ty.block_elems() as u64 * ty.block_bytes() as u64;
            let len = bytes.len() as u64;
            if t.offset > len || size > len - t.offset {
                return Err(Error::Truncated);
            }
            t.size = size;
        }
        tensors.put(name, t);
    }
    Ok(Part { kv, tensors })
}

fn map_file(path: &str) -> Result<Mapping, Error> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => return Err(Error::FileNotFound),
    };
    let size = match file.metadata() {
        Ok(metadata) => metadata.len(),
        Err(_) => return Err(Error::StatFailed),
    };
    // The mapping outlives the file, which closes here.
    match Mapping::read_only(&file, size as usize) {
        Some(map) => Ok(map),
        None => Err(Error::MapFailed),
    }
}

/// Zig's `std.fs.path.dirname` on POSIX: the path without its last component, `None` if it has one component.
fn dirname(path: &str) -> Option<&str> {
    let bytes = path.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut end = bytes.len() - 1;
    while bytes[end] == b'/' {
        if end == 0 {
            return None;
        }
        end -= 1;
    }
    while bytes[end] != b'/' {
        if end == 0 {
            return None;
        }
        end -= 1;
    }
    if end == 0 && bytes[0] == b'/' {
        return Some(&path[0..1]);
    }
    if end == 0 {
        return None;
    }
    Some(&path[0..end])
}

/// Searches for a shared PLE n-gram table beside `path` or one directory up (preferring Q8_0, then BF16).
fn find_ple(path: &str) -> Option<String> {
    let candidates = [
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        "Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "Qwen4-35B-A3B-ngram-BF16.gguf",
    ];
    let mut dir = dirname(path).unwrap_or(".").to_string();
    for _ in 0..2 {
        for rel in candidates.iter() {
            let full = format!("{}/{}", dir, rel);
            // Zig asked for the file's size, which an open that succeeds gives.
            if std::fs::File::open(&full).is_ok() {
                return Some(full);
            }
        }
        if let Ok(entries) = std::fs::read_dir(format!("{}/ngram", dir)) {
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(_) => break,
                };
                let name = entry.file_name();
                // Zig compared the bytes. A name that isn't UTF-8 can't be the table's.
                if let Some(name) = name.to_str() {
                    if name.ends_with(".gguf") && name.contains("ngram") {
                        return Some(format!("{}/ngram/{}", dir, name));
                    }
                }
            }
        }
        let parent = dirname(&dir)?.to_string();
        dir = parent;
    }
    None
}

pub struct File {
    /// The first shard's metadata.
    kv: HashMap<Vec<u8>, Stored>,
    tensors: Tensors,
    /// Every shard's mapping and path, the opened file first.
    maps: Vec<Mapping>,
    paths: Vec<String>,
}

impl File {
    /// A split set's first shard (`<stem>-00001-of-0000N.gguf`) opens the whole set.
    pub fn open(path: &str) -> Result<File, Error> {
        File::open_with_ple(path, None)
    }

    /// Opens `path` and its remaining shards. When `ple` is given it replaces the last shard (or appends to a
    /// single-file GGUF); otherwise a missing final shard falls back to a shared `ngram/Qwen4-35B-A3B-ngram-*.gguf`
    /// beside the model or one directory up (as GSQ-RCO repos ship it).
    pub fn open_with_ple(path: &str, ple: Option<&str>) -> Result<File, Error> {
        let first = map_file(path)?;
        let part = parse(first.bytes(), 0)?;
        let mut f = File { kv: part.kv, tensors: part.tensors, maps: vec![first], paths: vec![path.to_string()] };
        let count = match f.get_int("split.count") {
            Some(v) => match u32::try_from(v) {
                Ok(count) => count,
                Err(_) => return Err(Error::BadSplit),
            },
            None => 1,
        };
        if count <= 1 {
            if let Some(ple_path) = ple {
                let map = map_file(ple_path)?;
                f.merge_shard(map, ple_path.to_string(), 1)?;
            }
            return Ok(f);
        }
        let suffix = format!("-00001-of-{:05}.gguf", count);
        if !path.ends_with(&suffix) {
            return Err(Error::BadSplit);
        }
        let stem = &path[..path.len() - suffix.len()];
        for i in 1..count {
            let last = i + 1 == count;
            let (map, shard_path) = match ple {
                Some(ple_path) if last => (map_file(ple_path)?, ple_path.to_string()),
                _ => {
                    let shard_path = format!("{}-{:05}-of-{:05}.gguf", stem, i + 1, count);
                    match map_file(&shard_path) {
                        Ok(map) => (map, shard_path),
                        Err(e) => {
                            if e != Error::FileNotFound || !last {
                                return Err(e);
                            }
                            let shared = match find_ple(path) {
                                Some(shared) => shared,
                                None => return Err(e),
                            };
                            (map_file(&shared)?, shared)
                        }
                    }
                }
            };
            f.merge_shard(map, shard_path, i)?;
        }
        Ok(f)
    }

    /// Adds the tensors of another shard. Its metadata is dropped, as in Zig.
    fn merge_shard(&mut self, map: Mapping, path: String, shard: u32) -> Result<(), Error> {
        let part = parse(map.bytes(), shard)?;
        self.maps.push(map);
        self.paths.push(path);
        for (name, t) in part.tensors.list {
            if self.tensors.get(&name).is_some() {
                return Err(Error::DuplicateKey);
            }
            self.tensors.put(name, t);
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<Value<'_>> {
        match self.kv.get(key.as_bytes()) {
            Some(stored) => Some(stored.view(self.maps[0].bytes())),
            None => None,
        }
    }

    /// Every metadata key, in no promised order.
    pub fn keys(&self) -> Vec<&[u8]> {
        let mut keys: Vec<&[u8]> = Vec::new();
        for key in self.kv.keys() {
            keys.push(key.as_slice());
        }
        keys
    }

    pub fn get_string(&self, key: &str) -> Option<&[u8]> {
        match self.get(key) {
            Some(Value::String(s)) => Some(s),
            _ => None,
        }
    }

    pub fn get_int(&self, key: &str) -> Option<i64> {
        match self.get(key) {
            Some(v) => v.as_int(),
            None => None,
        }
    }

    pub fn get_float(&self, key: &str) -> Option<f64> {
        match self.get(key) {
            Some(Value::Float(v)) => Some(v),
            _ => None,
        }
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        match self.get(key) {
            Some(Value::Bool(v)) => Some(v),
            _ => None,
        }
    }

    pub fn get_array(&self, key: &str) -> Option<Array<'_>> {
        match self.get(key) {
            Some(Value::Array(a)) => Some(a),
            _ => None,
        }
    }

    /// Every tensor and its name, in the order of the shards and of each shard's directory.
    pub fn tensors(&self) -> &[(Vec<u8>, Tensor)] {
        &self.tensors.list
    }

    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name.as_bytes())
    }

    /// The tensor's bytes in its shard's mapping: empty for a type that has no decoder.
    pub fn data(&self, t: &Tensor) -> &[u8] {
        if t.size == 0 {
            return &[];
        }
        let start = t.offset as usize;
        &self.maps[t.shard as usize].bytes()[start..start + t.size as usize]
    }

    pub fn maps(&self) -> &[Mapping] {
        &self.maps
    }

    pub fn paths(&self) -> &[String] {
        &self.paths
    }

    /// The first tensor whose type has no decoder, `None` when all are servable.
    pub fn first_unsupported_tensor(&self) -> Option<&[u8]> {
        for (name, t) in self.tensors.list.iter() {
            if t.ty().is_none() {
                return Some(name.as_slice());
            }
        }
        None
    }
}
