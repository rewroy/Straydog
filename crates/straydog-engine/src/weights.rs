//! Authenticated GGUF weights.
//!
//! Opening reads and authenticates each file's first chunk and parses the header from it;
//! placement then runs on the header alone, and `crate::load` reads every chunk once,
//! verifying it before its bytes reach the GPUs or the host copies kept here (token
//! embeddings, vectors, the operands passes upload at first use). Only what the engine
//! reads through the mapping at run time, the PLE table and partial residency's expert
//! banks, is used from the page cache after its chunk was verified. With the shards' verity
//! trees ([`Weights::open_trees`]) the PLE table's rows are checked block by block as they are
//! read and the expert banks page-locked in host memory once locked; the banks left to the page
//! cache are not (docs/DESIGN.md §3).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use memmap2::Mmap;

use crate::bundle::{self, Asset};
use crate::digest::{self, CHUNK_BYTES};
use crate::formats;
use crate::rows::{ReadPool, RowTable};
use crate::shape::Shape;
use crate::verity;

const SNAPSHOT_BYTES: u64 = 16 << 20;
const RESOURCE_LIMIT: u64 = 32 << 20;
/// Rows gathered by several threads: uncached rows of the 28.8 GB PLE table are random reads.
const PARALLEL_ROWS: usize = 256;
const ROW_THREADS: usize = 16;
/// Decoded token embeddings kept: 4096 rows of 2560 floats (40 MiB), for batches up to eight.
const CACHED_BATCH: usize = 8;
const CACHED_ROWS: usize = 4096;
/// Checked level-0 tree blocks kept per file.
const TREE_CACHE_BYTES: usize = 32 << 20;
/// The drafter's tensors in Qwen3.8's MTP file (its MTP layer, pinned as a file of its own). A model whose GGUF holds its
/// MTP layer has the same tensors by [`engine_name`] ([`drafter_tensors`]).
pub const DRAFTER_TENSORS: [&str; 33] = [
    "mtp.embed_norm.weight", "mtp.fc_embedding.weight", "mtp.hidden_norm.weight", "mtp.fc_hidden.weight",
    "mtp.hc_out_norm.weight", "mtp.hc_out_down.weight", "mtp.hc_out_up.weight", "blk.48.attn_q.weight",
    "blk.48.attn_k.weight", "blk.48.attn_v.weight", "blk.48.attn_output.weight", "blk.48.attn_q_norm.weight",
    "blk.48.attn_k_norm.weight", "blk.48.indexer.q_proj.weight", "blk.48.indexer.k_proj.weight",
    "blk.48.indexer.q_norm.weight", "blk.48.indexer.k_norm.weight", "blk.48.ffn_gate_inp.weight",
    "blk.48.ffn_gate_inp_shexp.weight", "blk.48.ffn_gate_shexp.weight", "blk.48.ffn_up_shexp.weight",
    "blk.48.ffn_down_shexp.weight", "blk.48.ffn_gate_exps.weight", "blk.48.ffn_up_exps.weight",
    "blk.48.ffn_down_exps.weight", "blk.48.hc_attn_norm.weight", "blk.48.hc_attn_down.weight",
    "blk.48.hc_attn_up.weight", "blk.48.hc_attn_inject.weight", "blk.48.hc_ffn_norm.weight",
    "blk.48.hc_ffn_down.weight", "blk.48.hc_ffn_up.weight", "blk.48.hc_ffn_inject.weight",
];

/// The MTP layer's input projection in a GGUF that holds the layer: `fc_embedding` and `fc_hidden` side by side, the
/// embedding's columns first. The engine reads its two halves as [`DRAFTER_TENSORS`]' two projections ([`Weights::column_part`]).
const NEXTN_INPUT: &str = "nextn.eh_proj.weight";

/// A GGUF tensor that is two of the engine's side by side, their rows one after the other (llama.cpp writes the matrices that
/// read the same input as one): the engine's two names and their rows, by the shape's widths. None for any other tensor.
fn row_parts(shape: Shape, name: &str) -> Option<[(String, u64); 2]> {
    let (prefix, suffix) = name.rsplit_once('.').and_then(|(rest, weight)| (weight == "weight").then_some(rest))?.rsplit_once('.')?;
    let (first, second, rows) = match suffix {
        "attn_qkv_gate" => ("attn_qkv", "attn_gate", [shape.delta_channels(), shape.delta_values()]),
        "ssm_beta_alpha" => ("ssm_beta", "ssm_alpha", [shape.delta_value_heads; 2]),
        "hc_attn_down_inject" => ("hc_attn_down", "hc_attn_inject", [shape.hc_rank, crate::shape::STREAMS]),
        "hc_ffn_down_inject" => ("hc_ffn_down", "hc_ffn_inject", [shape.hc_rank, crate::shape::STREAMS]),
        _ => return None,
    };
    Some([(format!("{prefix}.{first}.weight"), rows[0] as u64), (format!("{prefix}.{second}.weight"), rows[1] as u64)])
}

/// The engine's name of a GGUF tensor: the MTP layer's prologue, which a GGUF holding the layer names `blk.{layer}.nextn.*`,
/// by [`DRAFTER_TENSORS`]' `mtp.*` names; any other tensor by its own.
pub fn engine_name(shape: Shape, name: &str) -> String {
    let Some(rest) = name.strip_prefix(&format!("blk.{}.nextn.", shape.mtp_layer())) else { return name.to_string() };
    match rest {
        "enorm.weight" => "mtp.embed_norm.weight",
        "hnorm.weight" => "mtp.hidden_norm.weight",
        "hc_head_norm.weight" => "mtp.hc_out_norm.weight",
        "hc_head_down.weight" => "mtp.hc_out_down.weight",
        "hc_head_up.weight" => "mtp.hc_out_up.weight",
        _ => return name.to_string(),
    }.to_string()
}

/// The MTP layer's tensors by the engine's names, when the model's GGUF holds it: [`DRAFTER_TENSORS`] at the shape's MTP
/// layer, the input projection one tensor rather than two.
pub fn drafter_tensors(shape: Shape) -> HashSet<String> {
    let layer = format!("blk.{}.", shape.mtp_layer());
    DRAFTER_TENSORS.iter()
        .filter(|name| !matches!(**name, "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight"))
        .map(|name| name.replacen("blk.48.", &layer, 1))
        .chain([format!("{layer}{NEXTN_INPUT}")])
        .collect()
}

/// The tensors a model's GGUFs hold by the engine's names, its MTP layer's too when they hold it: the output head, the two
/// embedding tables and HyperConnection's mix to the head, the PLE layer's six; each layer's MoE (8) and HyperConnections
/// (8); a DeltaNet layer's 9, an attention layer's 10.
fn tensor_count(shape: Shape, mtp: bool) -> usize {
    let count = 6 + 6 + shape.layers * 16 + shape.delta_layers() * 9 + shape.attention_layers() * 10;
    if mtp { count + drafter_tensors(shape).len() } else { count }
}

/// Authentication progress: (stage, bytes done, bytes in the stage).
pub type Progress<'a> = &'a (dyn Fn(&str, u64, u64) + Sync);

#[derive(Debug, Clone, PartialEq, Eq)]
/// A table's rows as the file holds them ([`Weights::table_rows`]): `bytes`, `row_bytes` a row of `width` values of `kind`.
pub struct TableRows {
    pub kind: i32,
    pub row_bytes: usize,
    pub width: usize,
    pub bytes: Vec<u8>,
}

pub struct Tensor {
    pub file: usize,
    /// GGUF order: the input dimension first.
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}

impl Tensor {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// GPU bytes when pinned: vectors and convolution weights are uploaded as F32.
    fn device_bytes(&self, name: &str, shape: Shape) -> u64 {
        if self.dims.len() == 1 || name.ends_with("ssm_conv1d.weight") {
            self.bytes.max(self.elements() * 4)
        } else if (hc_quantized(name) || drafter_quantized(shape, name) && matches!(self.kind, 0 | 1 | 30)) && self.elements().is_multiple_of(32) {
            // (a HyperConnection's down and up projections and the drafter's dense ones go up as Q8_0: see Model::q8_projection)
            self.elements() / 32 * 34
        } else {
            self.bytes
        }
    }

    /// Rows `first..first + count` of a matrix (the output dimension, GGUF's last), where they lie in its bytes.
    fn rows(&self, first: u64, count: u64) -> Result<Tensor, String> {
        let [cols, rows] = self.dims[..] else { return Err("Straydog row range of a tensor that is not a matrix".into()) };
        if first + count > rows || self.bytes % rows != 0 {
            return Err("Straydog row range beyond its tensor".into());
        }
        let row_bytes = self.bytes / rows;
        Ok(Tensor { file: self.file, dims: vec![cols, count], kind: self.kind, offset: self.offset + first * row_bytes, bytes: count * row_bytes })
    }
}

/// Columns of another tensor read as a matrix of their own ([`Weights::column_part`]): `count` columns from `first` of every row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnPart {
    pub source: String,
    pub first: u64,
    pub count: u64,
}

/// A decoded vector (norm, bias, convolution): row-major with the GGUF dimensions reversed.
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    pub values: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl Vector {
    pub fn bytes(&self) -> Vec<u8> {
        self.values.iter().flat_map(|value| value.to_le_bytes()).collect()
    }
}

/// Decoded token-embedding rows and their insertion order (the oldest is evicted first).
type EmbeddingCache = (HashMap<i64, Arc<Vec<f32>>>, VecDeque<i64>);

pub struct Weights {
    pub root: PathBuf,
    pub bundle: bundle::Id,
    /// The model's sizes, as its first GGUF declares them.
    pub shape: Shape,
    /// The engram table read in the last shard's place, when it is one of the model's engram files ([`bundle::table_in`]).
    pub table: Option<bundle::Table>,
    pub quantization: String,
    /// Measured outside isolation by the runtime (cgroup limits included).
    pub host_memory_bytes: u64,
    /// How the model is built, without its drafter, for the dashboard ([`crate::overview::structure`]).
    pub structure: serde_json::Value,
    pub integer_arrays: BTreeMap<String, Vec<i64>>,
    pub resources: HashMap<String, Vec<u8>>,
    /// Whether the MTP drafter is authenticated and in use: Qwen3.8's pinned file, or the MTP layer the model's own GGUF holds.
    pub drafter: bool,
    /// Whether the Qwen3.8 DFlash2 block-diffusion drafter is authenticated and in use.
    pub dflash2: bool,
    drafter_names: HashSet<String>,
    /// The drafter's file, when it is one of its own (the last): read only while the drafter is in use.
    drafter_file: Option<usize>,
    /// Per file: its asset name, handle, mapping, pinned chunk digests and signature.
    assets: Vec<String>,
    files: Vec<File>,
    /// Per file: where it lies (to open it again, [`Weights::cache_rows`]).
    #[cfg_attr(not(windows), allow(dead_code))]
    paths: Vec<PathBuf>,
    maps: Vec<Mapped>,
    chunk_digests: Vec<Vec<String>>,
    signatures: Vec<Signature>,
    tensors: HashMap<String, Tensor>,
    /// Matrices that are columns of a tensor ([`Weights::column_part`]).
    columns: HashMap<String, ColumnPart>,
    order: Vec<String>,
    /// Host copies of tensors made from their verified chunks (see `crate::load`).
    kept: HashMap<String, Vec<u8>>,
    /// Whether every chunk is verified: before that only the header may be used.
    authenticated: bool,
    /// Tables read through a row cache instead of the mapping (see `crate::rows`).
    row_tables: HashMap<String, RowTable>,
    /// Per file: its verity tree, when opened ([`Weights::open_trees`]).
    verifiers: Vec<Option<Arc<verity::Verifier>>>,
    /// Per file: its verity tree is younger than it. A tree is built from the whole file and checked against the pin (at download
    /// or at the first start), so a file not changed since needs no reading through at a start.
    tree_current: Vec<bool>,
    /// Each file's mark when its tree was opened ([`verity::file_stamp`]).
    stamps: Vec<Option<String>>,
    vectors: Mutex<HashMap<String, Arc<Vector>>>,
    /// Per file, once made: the handles the copy mode reads its banks' copies through ([`Weights::bank_file`]).
    bank_files: Mutex<HashMap<usize, Arc<crate::banks::BankFile>>>,
    /// The F32 routers whose every value is a BF16 value, which go up as BF16 ([`Weights::narrowed`]).
    narrow: std::sync::OnceLock<HashSet<String>>,
    /// Pre-verified compacted routers (hard `--expert-keep` resident physical pruning): layer -> (bytes, kind).
    compact_routers: HashMap<usize, (Vec<u8>, u32)>,
    embeddings: Mutex<EmbeddingCache>,
}

/// A file's size, modification time and change time ([`verity::changed_at`]), compared before each generation.
type Signature = (u64, Option<SystemTime>, Option<SystemTime>);

/// A shard's read-only mapping, or nothing where the shard was let go of ([`Weights::cache_rows`]): then it reads as an empty slice.
struct Mapped(Option<Mmap>);

impl std::ops::Deref for Mapped {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.0.as_deref().unwrap_or(&[])
    }
}

fn signature(file: &File) -> std::io::Result<Signature> {
    let metadata = file.metadata()?;
    Ok((metadata.len(), metadata.modified().ok(), verity::changed_at(file)))
}

fn error(message: impl Into<String>) -> String {
    message.into()
}

/// A model or drafter directory as an absolute path, without asking the file system anything.
///
/// The server has already resolved it, as the user (links followed, and on Windows the `\\?\` form), before it starts
/// the worker, so resolving it again changes nothing. It also asks the contained worker for more than it needs:
/// `canonicalize` opens the directory itself and, on Windows, asks for its final name (`GetFinalPathNameByHandleW`,
/// the drive-letter lookup), and in the worker's AppContainer that open can be refused (os error 5) where reading the
/// pinned files inside the directory is not. An absolute path, a `\\?\` one too, comes back as it was given. A relative
/// one (an example or a test run by hand) is made absolute against the current directory.
fn absolute_directory(path: &Path) -> Result<PathBuf, String> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    std::path::absolute(path).map_err(|exc| format!("{}: {exc}", path.display()))
}

/// An opened file, its signature then, and the chunk digests reading will verify.
type Opened = ((File, Signature), Vec<String>);

/// Open the pinned files, checking their sizes. A file without pinned chunk digests is hashed
/// whole now, which also yields them.
fn open_pinned(root: &Path, assets: &[Asset], stage: &str, progress: Progress) -> Result<Vec<Opened>, String> {
    let mut seen = HashSet::new();
    let mut opened = Vec::new();
    for asset in assets {
        if !seen.insert(&asset.name) {
            return Err(error("invalid Straydog asset name"));
        }
        let file = File::open(root.join(&asset.name)).map_err(|exc| format!("{}: {exc}", asset.name))?;
        if file.metadata().map_err(|exc| exc.to_string())?.len() != asset.bytes {
            return Err(format!("Straydog asset size mismatch: {}", asset.name));
        }
        // (a file of a bundle no release pins, bundle::LOCAL, has no SHA-256: read as it is, its chunks unchecked)
        let pieces = if asset.sha256.is_empty() { Vec::new() } else { match bundle::chunk_digests(&asset.sha256)? {
            Some(pieces) => pieces,
            None => {
                let total = asset.bytes;
                let done = AtomicU64::new(0);
                let count = |bytes: u64| progress(stage, done.fetch_add(bytes, Ordering::Relaxed) + bytes, total);
                let (whole, pieces) = digest::file_digests(&file, &count).map_err(|exc| exc.to_string())?;
                if whole != asset.sha256 {
                    return Err(format!("Straydog asset digest mismatch: {}", asset.name));
                }
                pieces
            }
        } };
        if !asset.sha256.is_empty() && pieces.len() as u64 != asset.bytes.div_ceil(CHUNK_BYTES) {
            return Err(format!("Straydog asset digest mismatch: {}", asset.name));
        }
        let before = signature(&file).map_err(|exc| exc.to_string())?;
        opened.push(((file, before), pieces));
    }
    Ok(opened)
}

/// A resource read whole and checked against its pin.
fn read_resource(root: &Path, asset: &Asset) -> Result<Vec<u8>, String> {
    if asset.bytes > RESOURCE_LIMIT {
        return Err(error("Straydog resource exceeds size limit"));
    }
    let mut file = File::open(root.join(&asset.name)).map_err(|exc| format!("{}: {exc}", asset.name))?;
    let mut data = Vec::new();
    (&mut file).take(RESOURCE_LIMIT + 1).read_to_end(&mut data).map_err(|exc| exc.to_string())?;
    // (an unpinned bundle's resource, bundle::LOCAL: as it is)
    if asset.sha256.is_empty() {
        return Ok(data);
    }
    let digest = format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&data));
    if data.len() as u64 != asset.bytes || digest != asset.sha256 {
        return Err(format!("Straydog asset digest mismatch: {}", asset.name));
    }
    Ok(data)
}

/// The header of a GGUF file, parsed from its first chunk once that matched its digest.
fn header(file: &File, name: &str, first: Option<&str>) -> Result<straydog_gguf::ModelHeader, String> {
    let size = file.metadata().map_err(|exc| exc.to_string())?.len();
    let mut chunk = vec![0u8; size.min(CHUNK_BYTES) as usize];
    digest::will_need(file, &[(0, chunk.len() as u64)]);
    crate::storage::read_at(file, 0, &mut chunk).map_err(|exc| format!("{name}: {exc}"))?;
    // (None: an unpinned bundle's file, bundle::LOCAL, whose header the GGUF preflight below checks alone)
    if first.is_some_and(|first| format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&chunk)) != first) {
        return Err(format!("Straydog asset digest mismatch: {name}"));
    }
    let snapshot = &chunk[..chunk.len().min(SNAPSHOT_BYTES as usize)];
    straydog_gguf::inspect_header(snapshot, size).map_err(|exc| format!("Straydog GGUF preflight: {exc}"))
}

/// Whether a start may read a file unhashed: it is as it was when it was last read through and checked against its pin, by the mark kept beside
/// its tree ([`verity::marked_as_checked`]). It catches accidents and careless edits (a copy that keeps a file's times, a restore from a backup),
/// not someone who can write the data directory too: they can write a mark.
fn tree_is_current(file: &File, tree: &Path) -> bool {
    verity::marked_as_checked(file, tree)
}

impl Weights {
    /// Open the pinned bundle: resources and headers authenticated, tensors not yet read
    /// (placement may run; [`crate::load::load`] or [`Weights::authenticate`] reads them).
    pub fn open(root: &Path, id: bundle::Id, drafter: Option<&Path>, host_memory_bytes: u64,
                progress: Progress) -> Result<Weights, String> {
        let mut pins = bundle::bundle(id)?;
        // (GSQ-RCO's two shards, Unsloth's three: its first holds the metadata alone)
        let shards = pins.shards.len();
        if shards == 0 {
            return Err(error("Straydog bundle without shards"));
        }
        let names: HashSet<&str> = pins.resources.iter().map(|asset| asset.name.as_str()).collect();
        if names != HashSet::from(["tokenizer.json", "chat_template.jinja", "config.json"]) {
            return Err(error("Straydog requires authenticated tokenizer, template, and config"));
        }
        let root = absolute_directory(root)?;
        // (each shard as the version the file is: an earlier one its provider has since re-published is read and checked against its own pins,
        // bundle::installed_shards)
        pins.shards = bundle::installed_shards(id, &root, pins.shards)?;
        // (Unsloth's Qwen3.8: a more exact engram table there is read in place of the last shard, which holds the bundled one)
        let table = bundle::table_in(&root, id)?.filter(|(table, _)| !table.bundled);
        let resources = pins.resources.iter().map(|asset| Ok((asset.name.clone(), read_resource(&root, asset)?)))
            .collect::<Result<HashMap<_, _>, String>>()?;
        let mut files: Vec<Asset> = pins.shards.clone();
        let mut opened = match &table {
            Some((table, path)) => {
                files.pop();
                let mut opened = open_pinned(&root, &files, "open", progress)?;
                let directory = path.parent().ok_or("Straydog engram table without a directory")?;
                opened.extend(open_pinned(directory, std::slice::from_ref(&table.asset), "open", progress)?);
                files.push(table.asset.clone());
                opened
            }
            None => open_pinned(&root, &pins.shards, "open", progress)?,
        };
        // (where each file lies: the engram table where it was found, the drafter in its directory, the shards in the model's)
        let mut paths: Vec<PathBuf> = files.iter().enumerate().map(|(index, asset)| match &table {
            Some((_, path)) if index == shards - 1 => path.clone(),
            _ => root.join(&asset.name),
        }).collect();
        // (a drafter of a file of its own: DFlash2's, or Qwen3.8's MTP layer; a model whose GGUF holds its MTP layer drafts with it)
        let mut drafter_asset: Option<(Asset, bool)> = None;
        if let Some(target) = drafter {
            let target = absolute_directory(target)?;
            // (the DFlash2 drafter of the bundle's model, a file of that name or in that directory)
            let dflash = crate::dflash2::for_model(id.model);
            let dflash_file = dflash.and_then(|dflash| if target.is_file()
                && target.file_name().and_then(|n| n.to_str()) == Some(dflash.file_name)
            {
                Some((target.clone(), dflash))
            } else {
                let candidate = target.join(dflash.file_name);
                candidate.is_file().then_some((candidate, dflash))
            });
            if let Some((dflash_path, dflash)) = dflash_file {
                let bytes = dflash.pinned_gguf_bytes
                    .ok_or_else(|| error("Straydog DFlash2 GGUF size is not pinned"))?;
                let sha256 = dflash.pinned_gguf_sha256
                    .ok_or_else(|| error("Straydog DFlash2 GGUF digest is not pinned"))?;
                let asset = Asset { name: dflash.file_name.into(), bytes, sha256: sha256.into() };
                let dir = dflash_path.parent().ok_or_else(|| error("Straydog DFlash2 path has no parent"))?;
                opened.extend(open_pinned(dir, std::slice::from_ref(&asset), "drafter", progress)?);
                paths.push(dflash_path);
                drafter_asset = Some((asset, true));
            } else if let Some(pin) = &pins.drafter {
                let dir = if target.is_file() {
                    target.parent().ok_or_else(|| error("Straydog drafter path has no parent"))?.to_path_buf()
                } else {
                    target
                };
                opened.extend(open_pinned(&dir, std::slice::from_ref(pin), "drafter", progress)?);
                paths.push(dir.join(&pin.name));
                drafter_asset = Some((pin.clone(), false));
            }
        }
        // Each header's chunk is read and hashed on a thread of its own.
        let mut assets: Vec<&Asset> = files.iter().collect();
        if let Some((asset, _)) = &drafter_asset {
            assets.push(asset);
        }
        let headers: Vec<Result<straydog_gguf::ModelHeader, String>> = std::thread::scope(|scope| {
            let threads: Vec<_> = opened.iter().zip(&assets)
                .map(|(((file, _), pieces), asset)| scope.spawn(move || header(file, &asset.name, pieces.first().map(String::as_str))))
                .collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        let shape = Shape::of(headers[0].as_ref().map_err(Clone::clone)?)?;
        let structure = crate::overview::structure(headers[0].as_ref().map_err(Clone::clone)?,
            headers.iter().take(files.len()).flatten().flat_map(|header| &header.tensors)
                .map(|tensor| (tensor.name.as_str(), tensor.quant_type, tensor.bytes)));
        if shape.model != id.model {
            return Err(format!("Straydog bundle {id} holds {}", shape.model));
        }
        let mut weights = Weights {
            root: root.clone(),
            bundle: id,
            shape,
            table: table.as_ref().map(|(table, _)| table.clone()),
            quantization: id.quant.to_string(),
            host_memory_bytes: if host_memory_bytes > 0 { host_memory_bytes } else { crate::host::host_memory_bytes() },
            structure,
            integer_arrays: BTreeMap::new(),
            resources,
            drafter: false,
            dflash2: false,
            drafter_names: HashSet::new(),
            drafter_file: None,
            assets: Vec::new(),
            files: Vec::new(),
            paths: Vec::new(),
            maps: Vec::new(),
            chunk_digests: Vec::new(),
            signatures: Vec::new(),
            tensors: HashMap::new(),
            columns: HashMap::new(),
            order: Vec::new(),
            kept: HashMap::new(),
            authenticated: false,
            row_tables: HashMap::new(),
            verifiers: Vec::new(),
            tree_current: Vec::new(),
            stamps: Vec::new(),
            vectors: Mutex::new(HashMap::new()),
            bank_files: Mutex::new(HashMap::new()),
            narrow: std::sync::OnceLock::new(),
            compact_routers: HashMap::new(),
            embeddings: Mutex::new((HashMap::new(), VecDeque::new())),
        };
        for (index, (((file, pieces), header), asset)) in opened.into_iter().zip(headers).zip(assets).enumerate() {
            let header = header?;
            if index == shards {
                let is_dflash2 = drafter_asset.as_ref().is_some_and(|&(_, flag)| flag);
                weights.add_drafter(asset, &paths[index], file, pieces, header, is_dflash2)?;
                continue;
            }
            // (an engram file is a file of one: its table alone, where the last shard's was)
            let engram = index == shards - 1 && table.is_some();
            let identity = if engram { (1, 0) } else { (shards as u64, index as u64) };
            if (header.shard_count, header.shard_index) != identity {
                return Err(error("Straydog shard identity mismatch"));
            }
            if engram && !(header.tensors.len() == 1 && header.tensors[0].name == "per_layer_token_embd.weight") {
                return Err(error("Straydog engram table holds other tensors"));
            }
            let architecture_ok = header.architecture == "qwen4exp" || (index > 0 && header.architecture.is_empty());
            if !architecture_ok {
                return Err(error("Straydog architecture mismatch"));
            }
            if index == 0 && header.declared_context != Some(shape.declared as u64) {
                return Err(error("Straydog model context declaration mismatch"));
            }
            weights.add_tensors(index, &header.tensors)?;
            weights.integer_arrays.extend(header.integer_arrays.clone());
            weights.map(&asset.name, &paths[index], file, pieces)?;
        }
        // (the MTP layer the GGUF holds: its tensors are the drafter's, drafting with it when a drafter is asked for)
        let in_file = drafter_tensors(shape);
        let mtp = in_file.iter().all(|name| weights.tensors.contains_key(name));
        if mtp {
            weights.drafter_names.extend(in_file);
            weights.columns.insert("mtp.fc_embedding.weight".into(), ColumnPart { source: format!("blk.{}.{NEXTN_INPUT}", shape.mtp_layer()), first: 0, count: shape.hidden as u64 });
            weights.columns.insert("mtp.fc_hidden.weight".into(), ColumnPart { source: format!("blk.{}.{NEXTN_INPUT}", shape.mtp_layer()), first: shape.hidden as u64, count: shape.hidden as u64 });
            weights.drafter = drafter.is_some() && drafter_asset.is_none();
        }
        let drafted = weights.drafter_file.map_or(0, |file| weights.order.iter().filter(|name| weights.tensors[*name].file == file).count());
        if weights.tensors.len() - drafted != tensor_count(shape, mtp) {
            return Err(error("Straydog model tensor count mismatch"));
        }
        Ok(weights)
    }

    /// Open the pinned shards' verity trees in `data_dir` (`bundle::tree_path`, checked against
    /// their pinned digests): from then on the PLE table's rows are checked block by block as they
    /// are read, and partial residency's page-locked expert banks once locked.
    pub fn open_trees(&mut self, data_dir: &Path) -> Result<(), String> {
        self.open_trees_marked(data_dir, None)
    }

    /// [`Weights::open_trees`] with the marks of the files as the server found them beside their trees, by asset name, in place of reading them:
    /// a contained worker on Windows reads only the files granted to it, and a mark is written after the grants.
    pub fn open_trees_with_marks(&mut self, data_dir: &Path, marks: &HashMap<String, String>) -> Result<(), String> {
        self.open_trees_marked(data_dir, Some(marks))
    }

    fn open_trees_marked(&mut self, data_dir: &Path, marks: Option<&HashMap<String, String>>) -> Result<(), String> {
        let mut verifiers = vec![None; self.files.len()];
        let mut current = vec![false; self.files.len()];
        let mut stamps = vec![None; self.files.len()];
        let table = self.table.as_ref().map(|table| -> Result<_, String> {
            let digest = bundle::verity_digest(&table.asset.sha256)?.ok_or_else(|| format!("{} has no pinned verity digest", table.asset.name))?;
            Ok((table.asset.clone(), digest))
        }).transpose()?;
        // (each shard as the version the file is: an earlier one its provider has since re-published, bundle::installed_pins)
        let shards = bundle::installed_pins(self.bundle, bundle::verity_pins(self.bundle)?, |name, offset| {
            let index = self.assets.iter().position(|asset| asset == name)?;
            bundle::probe_block(&self.files[index], offset)
        })?;
        for (asset, digest) in shards.into_iter().chain(table) {
            let Some(index) = self.assets.iter().position(|name| *name == asset.name) else { continue };
            let tree = bundle::tree_path(data_dir, &asset);
            current[index] = match marks {
                Some(marks) => verity::matches_mark(&self.files[index], marks.get(&asset.name).map(String::as_str)),
                None => tree_is_current(&self.files[index], &tree),
            };
            stamps[index] = verity::file_stamp(&self.files[index]);
            let verifier = verity::Verifier::open(&tree, asset.bytes, &verity::parse_digest(&digest)?, TREE_CACHE_BYTES)
                .map_err(|error| format!("Straydog verity tree of {}: {error}", asset.name))?;
            verifiers[index] = Some(Arc::new(verifier));
        }
        self.verifiers = verifiers;
        self.tree_current = current;
        self.stamps = stamps;
        Ok(())
    }

    /// The trees' leaf levels read into the system's cache on a thread of their own at the background's priority ([`verity::Verifier::warm_level0`]),
    /// once their trees are open.
    pub fn warm_trees(&self) {
        let verifiers: Vec<Arc<verity::Verifier>> = self.verifiers.iter().flatten().cloned().collect();
        if verifiers.is_empty() {
            return;
        }
        let _ = std::thread::Builder::new().name("tree warm".into()).spawn(move || {
            let _lowered = crate::host::Lowered::begin_reading(crate::host::Priority::Background);
            let started = std::time::Instant::now();
            let bytes: u64 = verifiers.iter().map(|verifier| verifier.warm_level0().unwrap_or(0)).sum();
            eprintln!("Straydog trees: {:.2} GiB of leaf levels read into the system's cache in {:.2} s", bytes as f64 / (1u64 << 30) as f64,
                      started.elapsed().as_secs_f64());
        });
    }

    /// The files a start reads through and checks against their pins, as their marks were when their trees were opened ([`verity::file_stamp`]): for
    /// the server to keep beside their trees once the load has checked them, so that the next start reads them unhashed. Only the files the load
    /// reads ([`Weights::files_to_read`]): a file it does not read whole, as the drafter's while the drafter is not in use, was not checked.
    pub fn read_through(&self) -> Vec<(String, String)> {
        (0..self.files_to_read().len())
            .filter(|&file| self.verifiers.get(file).is_some_and(Option::is_some) && !self.file_checked(file))
            .filter_map(|file| Some((self.assets[file].clone(), self.stamps.get(file)?.clone()?)))
            .collect()
    }

    /// Whether a file was read through and checked against its pin, and not changed since.
    pub fn file_checked(&self, file: usize) -> bool {
        self.tree_current.get(file).copied().unwrap_or(false)
    }

    pub(crate) fn verifier_of(&self, file: usize) -> Option<&Arc<verity::Verifier>> {
        self.verifiers.get(file).and_then(Option::as_ref)
    }

    /// The bytes of `files`' tree leaf levels not kept whole yet ([`Weights::tree_verifiers_to_keep`]).
    pub(crate) fn tree_leaves_to_keep(&self, files: &[usize]) -> u64 {
        files.iter().filter_map(|file| self.verifier_of(*file)).filter(|verifier| !verifier.level0_kept()).map(|verifier| verifier.level0_bytes()).sum()
    }

    /// `files`' verifiers whose tree leaf levels are not kept whole yet, for a thread of their own to keep ([`verity::Verifier::keep_level0`]).
    pub(crate) fn tree_verifiers_to_keep(&self, files: &[usize]) -> Vec<Arc<verity::Verifier>> {
        files.iter().filter_map(|file| self.verifier_of(*file)).filter(|verifier| !verifier.level0_kept()).cloned().collect()
    }

    /// Whether a tensor's reads after loading are checked against its file's verity tree.
    pub fn verified(&self, name: &str) -> bool {
        self.tensor(name).is_ok_and(|tensor| self.verifier_of(tensor.file).is_some())
    }

    /// Check a tensor's bytes in the mapping, block by block on every core, against its file's
    /// tree: for bytes that cannot change under the check (page-locked). Ok(false) without a tree.
    pub fn verify_mapped(&self, name: &str) -> Result<bool, String> {
        let tensor = self.tensor(name)?;
        let Some(verifier) = self.verifier_of(tensor.file) else { return Ok(false) };
        let threads = std::thread::available_parallelism().map_or(8, |count| count.get());
        verity::verify_mapped(&self.maps[tensor.file], verifier, tensor.offset, tensor.bytes, threads)
            .map_err(|error| format!("Straydog model bytes do not verify ({name}): {error}"))?;
        Ok(true)
    }

    /// Read and verify every chunk, keeping host copies of the token embeddings (for callers
    /// that use the weights on the host only; a model loads them with its placement).
    pub fn authenticate(&mut self, progress: Progress) -> Result<(), String> {
        crate::load::authenticate(self, &["token_embd.weight".to_string()], progress)
    }

    /// A file's tensors by the engine's names: a GGUF tensor that is two of the engine's side by side ([`row_parts`]) as its two
    /// row ranges, in place, and the MTP layer's prologue by [`engine_name`].
    fn add_tensors(&mut self, index: usize, tensors: &[straydog_gguf::TensorInfo]) -> Result<(), String> {
        for tensor in tensors {
            let whole = Tensor { file: index, dims: tensor.dimensions.clone(), kind: tensor.quant_type, offset: tensor.offset, bytes: tensor.bytes };
            let parts = match row_parts(self.shape, &tensor.name) {
                Some([(first, rows), (second, more)]) => {
                    if whole.dims.get(1) != Some(&(rows + more)) {
                        return Err(format!("Straydog model geometry mismatch: {}", tensor.name));
                    }
                    vec![(first, whole.rows(0, rows)?), (second, whole.rows(rows, more)?)]
                }
                None => vec![(engine_name(self.shape, &tensor.name), whole)],
            };
            for (name, part) in parts {
                if self.tensors.contains_key(&name) {
                    return Err(error("duplicate tensor across Straydog shards"));
                }
                self.order.push(name.clone());
                self.tensors.insert(name, part);
            }
        }
        Ok(())
    }

    /// Map an opened file, refusing one that changed since it was opened.
    fn map(&mut self, name: &str, path: &Path, (file, before): (File, Signature), pieces: Vec<String>) -> Result<(), String> {
        // SAFETY: the mapping is read-only and the file is checked unchanged before every
        // generation; the files are pinned assets nothing is expected to write.
        let map = unsafe { Mmap::map(&file) }.map_err(|exc| exc.to_string())?;
        if signature(&file).map_err(|exc| exc.to_string())? != before {
            return Err(error("Straydog asset changed during authentication"));
        }
        self.assets.push(name.to_string());
        self.signatures.push(before);
        self.files.push(file);
        self.paths.push(path.to_path_buf());
        self.maps.push(Mapped(Some(map)));
        self.chunk_digests.push(pieces);
        Ok(())
    }

    fn add_drafter(&mut self, pin: &Asset, path: &Path, file: (File, Signature), pieces: Vec<String>,
                   header: straydog_gguf::ModelHeader, is_dflash2: bool) -> Result<(), String> {
        let names: HashSet<String> = header.tensors.iter().map(|tensor| tensor.name.clone()).collect();
        if is_dflash2 {
            let drafter = crate::dflash2::validate_header(&header)?;
            if drafter.model != self.shape.model {
                return Err(format!("Straydog DFlash2 drafter {} is {}'s, not {}'s", pin.name, drafter.model, self.shape.model));
            }
        } else {
            let expected: HashSet<String> = DRAFTER_TENSORS.iter().map(|name| name.to_string()).collect();
            if header.shard_count != 1 || header.architecture != "qwen4exp" || names != expected {
                return Err(error("Straydog drafter layout mismatch"));
            }
        }
        if names.iter().any(|name| self.tensors.contains_key(name)) {
            return Err(error("duplicate tensor across Straydog drafter and model"));
        }
        self.drafter_file = Some(self.files.len());
        self.add_tensors(self.files.len(), &header.tensors)?;
        self.map(&pin.name, path, file, pieces)?;
        self.drafter_names.extend(names);
        if is_dflash2 {
            self.dflash2 = true;
        } else {
            self.drafter = true;
        }
        Ok(())
    }

    /// Whether any drafter (MTP or DFlash2) is authenticated and in use.
    pub fn has_drafter(&self) -> bool {
        self.drafter || self.dflash2
    }

    /// Stop using the drafter (it does not fit this placement); it stays mapped.
    pub fn drop_drafter(&mut self) {
        self.drafter = false;
        self.dflash2 = false;
    }

    /// Decoder layers to place: the model's layers, and the MTP layer when drafting.
    pub fn layers(&self) -> std::ops::Range<usize> {
        0..self.shape.layers + usize::from(self.drafter)
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        self.tensors.get(name).ok_or_else(|| format!("Straydog tensor missing: {name}"))
    }

    /// A matrix that is columns of another tensor (the MTP layer's two input projections, where the GGUF holds them side by
    /// side as one), or None for a tensor of its own.
    pub fn column_part(&self, name: &str) -> Option<&ColumnPart> {
        self.columns.get(name)
    }

    /// The tensor's GGUF dimensions (input dimension first).
    pub fn shape(&self, name: &str) -> Result<&[u64], String> {
        Ok(&self.tensor(name)?.dims)
    }

    /// Tensor names in file order.
    pub fn names(&self) -> &[String] {
        &self.order
    }

    /// The bytes of a tensor slice: its host copy if kept, else the mapping. Before the weights
    /// are authenticated the mapped bytes may only be placed, never read (see `crate::load`).
    pub fn raw(&self, name: &str, start: u64, size: Option<u64>) -> Result<(&[u8], u32), String> {
        let tensor = self.tensor(name)?;
        let size = size.unwrap_or(tensor.bytes);
        if start.checked_add(size).is_none_or(|end| end > tensor.bytes) {
            return Err(error("Straydog tensor slice is out of range"));
        }
        if let Some(kept) = self.kept.get(name) {
            return Ok((&kept[start as usize..(start + size) as usize], tensor.kind));
        }
        let begin = (tensor.offset + start) as usize;
        let map = &self.maps[tensor.file];
        let end = begin.checked_add(size as usize).filter(|end| *end <= map.len()).ok_or("tensor beyond its file")?;
        Ok((&map[begin..end], tensor.kind))
    }

    fn require_authenticated(&self) -> Result<(), String> {
        if self.authenticated { Ok(()) } else { Err(error("Straydog weights are not authenticated yet")) }
    }

    // ---- reading (crate::load) ----

    pub(crate) fn file_count(&self) -> usize {
        self.files.len()
    }

    /// The files to read, in order: the shards, and the drafter's file of its own while the drafter is in use.
    pub(crate) fn files_to_read(&self) -> Vec<(&str, &File, &[u8], &[String])> {
        let count = match self.drafter_file {
            Some(file) if !self.has_drafter() => file,
            _ => self.files.len(),
        };
        (0..count)
            .map(|index| (self.assets[index].as_str(), &self.files[index], &self.maps[index][..],
                          self.chunk_digests[index].as_slice()))
            .collect()
    }

    /// Every mapping with its file, but a row table's file of its own, which is let go of ([`Weights::cache_rows`]) and holds no
    /// expert: a handle the CPU engine kept on it would keep it from being let go of.
    #[cfg(windows)]
    pub(crate) fn mapped_files(&self) -> impl Iterator<Item = (&[u8], &File)> {
        self.maps.iter().map(|map| &map[..]).zip(&self.files).enumerate()
            .filter(|(index, _)| !self.file_holds_only(*index, "per_layer_token_embd.weight"))
            .map(|(_, mapped)| mapped)
    }

    /// The file and offset of mapped bytes (an operand's address), if they are mapped.
    pub(crate) fn locate(&self, address: *const u8, bytes: usize) -> Option<(usize, u64)> {
        let address = address as usize;
        self.maps.iter().enumerate().find_map(|(index, map)| {
            let start = map.as_ptr() as usize;
            (address >= start && address + bytes <= start + map.len()).then(|| (index, (address - start) as u64))
        })
    }

    /// The tensor holding byte `offset` of a file.
    pub(crate) fn tensor_at(&self, file: usize, offset: u64) -> Result<&str, String> {
        self.tensors
            .iter()
            .find(|(_, tensor)| tensor.file == file && (tensor.offset..tensor.offset + tensor.bytes).contains(&offset))
            .map(|(name, _)| name.as_str())
            .ok_or_else(|| error("Straydog upload is not a tensor"))
    }

    /// Every tensor's byte range (offset, length) in a file.
    pub(crate) fn tensor_ranges(&self, file: usize) -> Vec<(u64, u64)> {
        self.tensors.values().filter(|tensor| tensor.file == file).map(|tensor| (tensor.offset, tensor.bytes)).collect()
    }

    /// Keep a host copy of a tensor's verified bytes.
    pub(crate) fn keep(&mut self, name: String, bytes: Vec<u8>) {
        self.kept.insert(name, bytes);
    }

    /// Store a pre-verified compacted router buffer for resident hard `--expert-keep` pruning.
    pub(crate) fn set_compact_router(&mut self, layer: usize, bytes: Vec<u8>, kind: u32) {
        self.compact_routers.insert(layer, (bytes, kind));
    }

    /// Retrieve a pre-verified compacted router buffer for `layer`, if prepared.
    pub(crate) fn compact_router(&self, layer: usize) -> Option<(&[u8], u32)> {
        self.compact_routers.get(&layer).map(|(bytes, kind)| (bytes.as_slice(), *kind))
    }

    /// Release pre-verified compacted router host buffers once placement has uploaded (or skipped) them.
    pub(crate) fn clear_compact_routers(&mut self) {
        self.compact_routers.clear();
        self.compact_routers.shrink_to_fit();
    }

    /// Read and authenticate a batch of tensors BEFORE deferred model placement/state allocation.
    /// Uses each file's Verity tree when open; otherwise reads each overlapping pinned SHA-256 chunk
    /// once across the whole batch (avoiding repeated 256 MiB reads when multiple tensors share a chunk),
    /// and falls back to reading the file directly only for unpinned local assets.
    pub(crate) fn read_verified_tensors(&self, names: &[String]) -> Result<Vec<(Vec<u8>, u32)>, String> {
        let mut results: Vec<Option<(Vec<u8>, u32)>> = vec![None; names.len()];
        // Group tensors needing chunk-level SHA-256 verification by (file, chunk) so each 256 MiB chunk is read/hashed once.
        let mut by_chunk: BTreeMap<(usize, usize), Vec<(usize, u64, u64)>> = BTreeMap::new();
        for (idx, name) in names.iter().enumerate() {
            let tensor = self.tensor(name)?;
            if let Some(kept) = self.kept.get(name) {
                results[idx] = Some((kept.clone(), tensor.kind));
                continue;
            }
            let file = tensor.file;
            let offset = tensor.offset;
            let length = tensor.bytes;
            if let Some(verifier) = self.verifier_of(file) {
                let bytes = verity::read_verified(&self.maps[file], verifier, offset, length)
                    .map_err(|err| format!("Straydog model bytes do not verify ({name}): {err}"))?;
                results[idx] = Some((bytes, tensor.kind));
                continue;
            }
            let file_len = self.maps[file].len() as u64;
            if offset.checked_add(length).is_none_or(|end| end > file_len) {
                return Err(format!("Straydog tensor {name} lies beyond its file"));
            }
            let digests = &self.chunk_digests[file];
            if !digests.is_empty() && length > 0 {
                let first_chunk = (offset / CHUNK_BYTES) as usize;
                let last_chunk = ((offset + length - 1) / CHUNK_BYTES) as usize;
                results[idx] = Some((vec![0u8; length as usize], tensor.kind));
                for chunk in first_chunk..=last_chunk {
                    by_chunk.entry((file, chunk)).or_default().push((idx, offset, length));
                }
            } else {
                let mut out = vec![0u8; length as usize];
                crate::storage::read_at(&self.files[file], offset, &mut out).map_err(|e| e.to_string())?;
                results[idx] = Some((out, tensor.kind));
            }
        }
        for ((file, chunk), slices) in by_chunk {
            let file_len = self.maps[file].len() as u64;
            let chunk_start = chunk as u64 * CHUNK_BYTES;
            let chunk_len = CHUNK_BYTES.min(file_len - chunk_start) as usize;
            let mut buf = vec![0u8; chunk_len];
            crate::storage::read_at(&self.files[file], chunk_start, &mut buf).map_err(|e| e.to_string())?;
            let actual = format!("{:x}", <sha2::Sha256 as sha2::Digest>::digest(&buf));
            let expected = self.chunk_digests[file].get(chunk)
                .ok_or_else(|| format!("Straydog missing chunk digest for {}", self.assets[file]))?;
            if actual != *expected {
                return Err(format!("{}{} chunk {chunk}", crate::load::DIGEST_MISMATCH, self.assets[file]));
            }
            for (idx, offset, length) in slices {
                let take_start = offset.saturating_sub(chunk_start) as usize;
                let take_end = (offset + length - chunk_start).min(chunk_len as u64) as usize;
                let dst_start = chunk_start.saturating_sub(offset) as usize;
                let dst_len = take_end - take_start;
                if let Some((out, _)) = &mut results[idx] {
                    out[dst_start..dst_start + dst_len].copy_from_slice(&buf[take_start..take_end]);
                }
            }
        }
        Ok(results.into_iter().map(Option::unwrap).collect())
    }

    pub(crate) fn set_authenticated(&mut self) {
        self.authenticated = true;
    }

    /// A tensor's mapped bytes for a thread that does not hold the weights, to page-lock them and check them against the file's tree
    /// ([`crate::banks`]): the mapping's address, where the tensor lies in it, and the file's verifier. The thread must keep the weights alive,
    /// and so mapped, while it uses it.
    pub(crate) fn mapped_bank(&self, name: &str) -> Result<crate::banks::Bank, String> {
        let tensor = self.tensor(name)?;
        let map = &self.maps[tensor.file];
        if tensor.offset.checked_add(tensor.bytes).is_none_or(|end| end > map.len() as u64) {
            return Err(format!("Straydog tensor {name} lies beyond its file"));
        }
        Ok(crate::banks::Bank::new(map.as_ptr(), map.len(), tensor.offset, tensor.bytes, self.verifier_of(tensor.file).cloned()))
    }

    /// The handles of the file a tensor lives in, to read a copy of it through ([`crate::banks::Bank::reading`]): made once per file, whichever banks of it ask,
    /// and only by the copy mode.
    pub(crate) fn bank_file(&self, name: &str) -> Result<Arc<crate::banks::BankFile>, String> {
        let file = self.tensor(name)?.file;
        let mut made = self.bank_files.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(held) = made.get(&file) {
            return Ok(held.clone());
        }
        let handles = Arc::new(crate::banks::BankFile::of(&self.files[file])?);
        made.insert(file, handles.clone());
        Ok(handles)
    }

    /// The file a tensor lives in (for read-ahead hints).
    pub fn file_of(&self, name: &str) -> Result<&File, String> {
        Ok(&self.files[self.tensor(name)?.file])
    }

    /// A vector's shape (rows, columns): a norm, bias or convolution tensor, small enough to
    /// be uploaded decoded to F32.
    pub fn vector_shape(&self, name: &str) -> Result<(usize, usize), String> {
        let tensor = self.tensor(name)?;
        if tensor.elements() > 65536 {
            return Err(error("Straydog vector request is too large"));
        }
        match tensor.dims.as_slice() {
            [cols] => Ok((1, *cols as usize)),
            [inner, outer] => Ok((*outer as usize, *inner as usize)),
            _ => Err(format!("{name} is not a vector")),
        }
    }

    /// A small norm, bias or convolution tensor, decoded once.
    pub fn vector(&self, name: &str) -> Result<Arc<Vector>, String> {
        self.require_authenticated()?;
        if let Some(vector) = self.vectors.lock().unwrap().get(name) {
            return Ok(vector.clone());
        }
        let (rows, cols) = self.vector_shape(name)?;
        let (raw, kind) = self.raw(name, 0, None)?;
        let values = crate::gpu::decode_vector(raw, kind, rows * cols, name)?;
        let vector = Arc::new(Vector { values, rows, cols });
        self.vectors.lock().unwrap().insert(name.to_string(), vector.clone());
        Ok(vector)
    }

    /// Embedding rows, decoded as one batch; row `i` of the result is `indices[i]`.
    pub fn rows(&self, name: &str, indices: &[i64]) -> Result<Vec<f32>, String> {
        self.require_authenticated()?;
        if name == "token_embd.weight" && (1..=CACHED_BATCH).contains(&indices.len()) {
            return self.token_rows(indices);
        }
        self.decoded_rows(name, indices)
    }

    /// Read a table's rows through a cache of `budget` bytes (`crate::rows`) instead of the
    /// mapping: from the authenticated file, as aligned blocks, past the page cache, each read
    /// checked against the file's verity tree when it is open.
    pub fn cache_rows(&mut self, name: &str, budget: u64) -> Result<(), String> {
        let tensor = self.tensor(name)?;
        let [_, count] = tensor.dims[..] else { return Err(format!("{name} is not a table of rows")) };
        // (Windows: a file that is mapped, or has pages in the system cache, is read past it a block at a time)
        #[cfg(windows)]
        if budget > 0 && self.file_holds_only(tensor.file, name) {
            self.let_go_of(tensor.file)?;
        }
        let tensor = self.tensor(name)?;
        let pool = Arc::new(ReadPool::new(crate::rows::THREADS));
        let verifier = self.verifier_of(tensor.file).cloned().map(|verifier| -> crate::rows::Verifier {
            Arc::new(move |offset: u64, data: &[u8]| {
                verifier.verify(offset, data).map_err(|error| format!("Straydog model bytes do not verify: {error}"))
            })
        });
        let table = RowTable::new(&self.files[tensor.file], tensor.offset, (tensor.bytes / count) as usize, count, budget, pool,
                                  verifier)
            .map_err(|exc| format!("{name}: {exc}"))?;
        self.row_tables.insert(name.to_string(), table);
        Ok(())
    }

    /// Whether a file holds the tensor `name` and no other (a table's file of its own).
    #[cfg(windows)]
    fn file_holds_only(&self, file: usize, name: &str) -> bool {
        self.tensors.get(name).is_some_and(|tensor| tensor.file == file)
            && self.tensors.iter().all(|(other, tensor)| tensor.file != file || other == name)
    }

    /// Let go of a file the weights have mapped and read through the system cache, and open it again for reads past the cache alone:
    /// its mapping and handle are dropped, and with nothing else open on it a read of it for unbuffered access (opening it so, then
    /// closing it) makes NTFS drop the file's cached pages. While the file has a data section, from a mapping or cached pages, NTFS
    /// flushes the range of every unbuffered read before it, and one such flush runs at a time on a file: reads of 4 KiB from 128
    /// threads then run at 11K a second where the drive does 650K ([`crate::rows`]). If something else has the file open the pages stay,
    /// and the table reads at that rate, no worse than before.
    #[cfg(windows)]
    fn let_go_of(&mut self, file: usize) -> Result<(), String> {
        use std::os::windows::fs::OpenOptionsExt;
        const NO_BUFFERING: u32 = 0x2000_0000;
        // (the first file's handle stands in for this one's while it is closed; it is never the table's)
        if file == 0 {
            return Ok(());
        }
        let path = self.paths[file].clone();
        self.maps[file] = Mapped(None);
        let stand_in = self.files[0].try_clone().map_err(|exc| exc.to_string())?;
        // (a table's file holds no expert, so no handles were made for copying banks from it; were there any, they would keep the file open)
        self.bank_files.get_mut().unwrap_or_else(|poisoned| poisoned.into_inner()).remove(&file);
        drop(std::mem::replace(&mut self.files[file], stand_in));
        drop(std::fs::OpenOptions::new().read(true).custom_flags(NO_BUFFERING).open(&path));
        let reopened = File::open(&path).map_err(|exc| format!("{}: {exc}", path.display()))?;
        if signature(&reopened).map_err(|exc| exc.to_string())? != self.signatures[file] {
            return Err(error("Straydog asset changed during authentication"));
        }
        self.files[file] = reopened;
        Ok(())
    }

    /// Start reading these rows of a table in the background, so that a later `rows` waits
    /// only for those still on their way: through its row cache, or the mapping's read-ahead.
    pub fn prefetch_rows(&self, name: &str, indices: &[i64]) -> Result<(), String> {
        let tensor = self.tensor(name)?;
        let [_, count] = tensor.dims[..] else { return Err(format!("{name} is not a table of rows")) };
        if indices.iter().any(|index| *index < 0 || *index as u64 >= count) {
            return Err(error("invalid Straydog embedding row batch"));
        }
        if let Some(rows) = self.row_tables.get(name) {
            return rows.prefetch(&indices.iter().map(|&index| index as u32).collect::<Vec<_>>());
        }
        if !self.kept.contains_key(name) {
            let (table, _) = self.raw(name, 0, None)?;
            let bytes = (tensor.bytes / count) as usize;
            crate::storage::read_ahead(indices.iter().map(|&index| &table[index as usize * bytes..(index as usize + 1) * bytes]));
        }
        Ok(())
    }

    /// A table's row cache, see [`Weights::cache_rows`].
    pub fn row_table(&self, name: &str) -> Option<&RowTable> {
        self.row_tables.get(name)
    }

    /// A row-cached table's (rows asked for, rows read, blocks read), see [`Weights::cache_rows`].
    pub fn row_counts(&self, name: &str) -> Option<(u64, u64, u64)> {
        self.row_tables.get(name).map(RowTable::counts)
    }

    fn token_rows(&self, indices: &[i64]) -> Result<Vec<f32>, String> {
        {
            let cache = self.embeddings.lock().unwrap();
            if indices.iter().all(|index| cache.0.contains_key(index)) {
                return Ok(indices.iter().flat_map(|index| cache.0[index].iter().copied()).collect());
            }
        }
        let decoded = self.decoded_rows("token_embd.weight", indices)?;
        let width = decoded.len() / indices.len();
        let mut cache = self.embeddings.lock().unwrap();
        for (index, row) in indices.iter().zip(decoded.chunks_exact(width)) {
            if cache.0.contains_key(index) {
                continue;
            }
            if cache.0.len() >= CACHED_ROWS {
                if let Some(oldest) = cache.1.pop_front() {
                    cache.0.remove(&oldest);
                }
            }
            cache.0.insert(*index, Arc::new(row.to_vec()));
            cache.1.push_back(*index);
        }
        Ok(decoded)
    }

    fn decoded_rows(&self, name: &str, indices: &[i64]) -> Result<Vec<f32>, String> {
        let tensor = self.tensor(name)?;
        let [width, count] = tensor.dims[..] else {
            return Err(error("invalid Straydog embedding row batch"));
        };
        // (a batch's token rows, or its PLE rows, sixteen a token: up to the widest batch's)
        if !(1..=16 * crate::gpu::PREFILL_ROWS_MAX as usize).contains(&indices.len())
            || indices.len() as u64 * width > 64 << 20
            || indices.iter().any(|index| *index < 0 || *index as u64 >= count)
        {
            return Err(error("invalid Straydog embedding row batch"));
        }
        // (a row-cached table's file may have been let go of: its rows come from the cache)
        let table: &[u8] = if self.row_tables.contains_key(name) { &[] } else { self.raw(name, 0, None)?.0 };
        let kind = tensor.kind;
        let row_bytes = (tensor.bytes / count) as usize;
        let width = width as usize;
        // The rows' bytes: through the table's row cache when it has one (see `crate::rows`),
        // else copied from the mapping and checked when the file's tree is open, else from the
        // mapping, every row's read started at once so that decoding waits on the slowest rather
        // than on each in turn.
        let verifier = self.verifier_of(tensor.file).filter(|_| !self.kept.contains_key(name));
        let fetched = match (self.row_tables.get(name), verifier) {
            (Some(rows), _) => Some(rows.read(&indices.iter().map(|&index| index as u32).collect::<Vec<_>>())?),
            (None, Some(verifier)) => {
                let mut bytes = Vec::with_capacity(indices.len() * row_bytes);
                for &index in indices {
                    let at = tensor.offset + index as u64 * row_bytes as u64;
                    bytes.extend(verity::read_verified(&self.maps[tensor.file], verifier, at, row_bytes as u64)
                        .map_err(|error| format!("Straydog model bytes do not verify: {error}"))?);
                }
                Some(bytes)
            }
            (None, None) => {
                if !self.kept.contains_key(name) {
                    crate::storage::read_ahead(indices.iter().map(|&index| &table[index as usize * row_bytes..(index as usize + 1) * row_bytes]));
                }
                None
            }
        };
        let row = |position: usize| match &fetched {
            Some(bytes) => &bytes[position * row_bytes..(position + 1) * row_bytes],
            None => &table[indices[position] as usize * row_bytes..(indices[position] as usize + 1) * row_bytes],
        };
        let decode = |first: usize, out: &mut [f32]| -> Result<(), String> {
            let mut values = Vec::with_capacity(width);
            for (position, target) in (first..).zip(out.chunks_exact_mut(width)) {
                values.clear();
                formats::decode_into(kind, row(position), &mut values)?;
                target.copy_from_slice(&values);
            }
            Ok(())
        };
        let mut output = vec![0f32; indices.len() * width];
        if indices.len() >= PARALLEL_ROWS {
            // Several threads decode (and, through the mapping, keep the device queue full).
            let per = indices.len().div_ceil(ROW_THREADS);
            std::thread::scope(|scope| {
                let workers: Vec<_> = output
                    .chunks_mut(per * width)
                    .enumerate()
                    .map(|(part, out)| scope.spawn(move || decode(part * per, out)))
                    .collect();
                workers.into_iter().try_for_each(|worker| worker.join().unwrap())
            })?;
        } else {
            decode(0, &mut output)?;
        }
        if !output.iter().all(|value| value.is_finite()) {
            return Err(error("non-finite Straydog embedding row batch"));
        }
        Ok(output)
    }

    /// `name`'s rows `indices` as the file holds them, for a device to expand ([`TableRows`]): `None` where the table's format is not
    /// one the devices expand to the bits [`Weights::rows`] decodes (a block's scale times a code, one product: Q8_0, IQ4_NL). Fetched
    /// as [`Weights::rows`] fetches them (the row cache, a checked copy, the mapping), each block's scale checked finite, as the decoded
    /// rows are.
    pub fn table_rows(&self, name: &str, indices: &[i64]) -> Result<Option<TableRows>, String> {
        self.require_authenticated()?;
        let tensor = self.tensor(name)?;
        let [width, count] = tensor.dims[..] else {
            return Err(error("invalid Straydog embedding row batch"));
        };
        let block = match tensor.kind { 8 => 34, 20 => 18, _ => return Ok(None) };
        if !(1..=16 * crate::gpu::PREFILL_ROWS_MAX as usize).contains(&indices.len())
            || indices.len() as u64 * width > 64 << 20
            || indices.iter().any(|index| *index < 0 || *index as u64 >= count)
            || width % 32 != 0
        {
            return Err(error("invalid Straydog embedding row batch"));
        }
        let row_bytes = (tensor.bytes / count) as usize;
        if row_bytes != width as usize / 32 * block {
            return Ok(None);
        }
        let verifier = self.verifier_of(tensor.file).filter(|_| !self.kept.contains_key(name));
        let bytes = match (self.row_tables.get(name), verifier) {
            (Some(rows), _) => rows.read(&indices.iter().map(|&index| index as u32).collect::<Vec<_>>())?,
            (None, Some(verifier)) => {
                let mut bytes = Vec::with_capacity(indices.len() * row_bytes);
                for &index in indices {
                    let at = tensor.offset + index as u64 * row_bytes as u64;
                    bytes.extend(verity::read_verified(&self.maps[tensor.file], verifier, at, row_bytes as u64)
                        .map_err(|error| format!("Straydog model bytes do not verify: {error}"))?);
                }
                bytes
            }
            (None, None) => {
                let table = self.raw(name, 0, None)?.0;
                let mut bytes = vec![0u8; indices.len() * row_bytes];
                let copy = |first: usize, out: &mut [u8]| {
                    for (index, target) in indices[first..].iter().zip(out.chunks_exact_mut(row_bytes)) {
                        target.copy_from_slice(&table[*index as usize * row_bytes..(*index as usize + 1) * row_bytes]);
                    }
                };
                if indices.len() >= PARALLEL_ROWS {
                    let per = indices.len().div_ceil(ROW_THREADS);
                    std::thread::scope(|scope| {
                        for (part, out) in bytes.chunks_mut(per * row_bytes).enumerate() {
                            scope.spawn(move || copy(part * per, out));
                        }
                    });
                } else {
                    copy(0, &mut bytes);
                }
                bytes
            }
        };
        if bytes.len() != indices.len() * row_bytes
            || bytes.chunks_exact(block).any(|block| u16::from_le_bytes([block[0], block[1]]) & 0x7c00 == 0x7c00)
        {
            return Err(error("non-finite Straydog embedding row batch"));
        }
        Ok(Some(TableRows { kind: tensor.kind as i32, row_bytes, width: width as usize, bytes }))
    }

    /// Refuse a new generation if an authenticated file has changed.
    pub fn check_unchanged(&self) -> Result<(), String> {
        // (a file no release pins, bundle::LOCAL, which has no chunk hashes, is not watched: a file changed under a running server is the
        // user's doing)
        for ((file, expected), pieces) in self.files.iter().zip(&self.signatures).zip(&self.chunk_digests) {
            if !pieces.is_empty() && signature(file).map_err(|exc| exc.to_string())? != *expected {
                return Err(error("Straydog model changed after authentication"));
            }
        }
        Ok(())
    }

    fn device_tensors(&self) -> impl Iterator<Item = (&String, &Tensor)> {
        self.order
            .iter()
            .filter(|name| {
                !matches!(
                    name.as_str(),
                    "token_embd.weight"
                        | "per_layer_token_embd.weight"
                        | "dflash.selector.predecessor_codebook"
                        | "dflash.selector.successor_codebook"
                )
            })
            .map(|name| (name, &self.tensors[name]))
    }

    /// Whether a MoE router is F32 in the bundle but every value a BF16 value (Unsloth's Qwen3.8: the model's own BF16 weights written
    /// as F32), so it goes up as BF16: the same values, half the bytes. Decided from the mapping; the upload converts the verified
    /// copy and refuses any value that is not BF16 (gpu::narrow_bf16), so no unverified byte reaches a GPU.
    pub fn narrowed(&self, name: &str) -> bool {
        self.narrow.get_or_init(|| {
            self.order.iter().filter(|name| name.ends_with("ffn_gate_inp.weight"))
                .filter(|name| self.tensors[*name].kind == 0 && self.tensors[*name].dims.len() == 2)
                .filter(|name| self.raw(name, 0, None).is_ok_and(|(bytes, _)| crate::gpu::bf16_exact(bytes)))
                .cloned().collect()
        }).contains(name)
    }

    /// GPU bytes of a tensor when pinned (Tensor::device_bytes), a narrowed router's as BF16.
    fn device_bytes(&self, name: &str, tensor: &Tensor) -> u64 {
        if self.narrowed(name) { tensor.elements() * 2 } else { tensor.device_bytes(name, self.shape) }
    }

    /// GPU bytes of a tensor when pinned, accounting for hard `--expert-keep` physical pruning on layers `0..layers`
    /// (MTP layer `shape.layers` is never pruned).
    fn device_bytes_for(&self, name: &str, tensor: &Tensor, hard_keep: Option<usize>) -> u64 {
        let layer = layer_of(name);
        if hard_keep.is_some() && layer < self.shape.layers && name.ends_with("ffn_gate_inp.weight") {
            if let Some((bytes, _)) = self.compact_router(layer) {
                return bytes.len() as u64;
            }
        }
        let base = self.device_bytes(name, tensor);
        let Some(keep) = hard_keep else { return base };
        if layer < self.shape.layers && (name.ends_with("_exps.weight") || name.ends_with("ffn_gate_inp.weight")) {
            let experts = self.shape.experts as u64;
            if experts > 0 && base % experts == 0 {
                return base / experts * keep as u64;
            }
            return base.saturating_mul(keep as u64).div_ceil(experts.max(1));
        }
        base
    }

    /// GPU bytes of each decoder layer and of the rest placed with the last layer (head,
    /// MTP). Under expert parallelism the routed experts are split wherever the layer
    /// boundary falls, so only the rest is balanced.
    pub fn placement_bytes(&self, expert_parallel: bool) -> (Vec<u64>, u64) {
        self.placement_bytes_for(expert_parallel, None)
    }

    pub fn placement_bytes_for(&self, expert_parallel: bool, hard_keep: Option<usize>) -> (Vec<u64>, u64) {
        let (mut layers, mut tail) = (vec![0u64; self.shape.layers], 0u64);
        for (name, tensor) in self.device_tensors() {
            let layer = layer_of(name);
            if expert_parallel && layer < self.shape.layers && name.ends_with("_exps.weight") {
                continue;
            }
            let bytes = self.device_bytes_for(name, tensor, hard_keep);
            match layers.get_mut(layer) {
                Some(slot) => *slot += bytes,
                None => tail += bytes,
            }
        }
        (layers, tail)
    }

    /// GPU bytes of every weight full residency pins, with or without the drafter's.
    pub fn resident_requirements(&self, drafter: bool) -> Vec<(String, u64)> {
        self.resident_requirements_for(drafter, None)
    }

    pub fn resident_requirements_for(&self, drafter: bool, hard_keep: Option<usize>) -> Vec<(String, u64)> {
        self.device_tensors()
            .filter(|(name, _)| drafter || !self.drafter_names.contains(*name))
            .map(|(name, tensor)| (name.clone(), self.device_bytes_for(name, tensor, hard_keep)))
            .collect()
    }

    /// GPU bytes of every dense operand (partial residency pins these, not routed experts).
    pub fn dense_requirements(&self) -> Vec<(String, u64)> {
        self.device_tensors()
            .filter(|(name, _)| !name.ends_with("_exps.weight") && !self.drafter_names.contains(*name))
            .map(|(name, tensor)| (name.clone(), self.device_bytes(name, tensor)))
            .collect()
    }

    /// What the MTP drafter pins when kept beside a partially resident target.
    pub fn drafter_requirements(&self) -> Vec<(String, u64)> {
        self.device_tensors()
            .filter(|(name, _)| self.drafter_names.contains(*name))
            .map(|(name, tensor)| (name.clone(), self.device_bytes(name, tensor)))
            .collect()
    }

    /// GGML kinds of a layer's routed gate, up and down banks.
    pub fn expert_kinds(&self, layer: usize) -> Result<[u32; 3], String> {
        let kind = |role: &str| self.tensor(&format!("blk.{layer}.ffn_{role}_exps.weight")).map(|tensor| tensor.kind);
        Ok([kind("gate")?, kind("up")?, kind("down")?])
    }
}

/// Whether a tensor is a HyperConnection's down or up projection or the PLE layer's key or value projection (BF16 matrices a
/// pass reads whole), uploaded quantized to Q8_0.
pub fn hc_quantized(name: &str) -> bool {
    name.ends_with("hc_attn_down.weight") || name.ends_with("hc_attn_up.weight") || name.ends_with("hc_ffn_down.weight")
        || name.ends_with("hc_ffn_up.weight") || name.ends_with("output_hc_down.weight") || name.ends_with("output_hc_up.weight")
        || name.ends_with("hc_out_down.weight") || name.ends_with("hc_out_up.weight") || name.ends_with(".ple_key.weight")
        || name.ends_with(".ple_value.weight")
}

/// Whether a tensor is one of the MTP drafter's dense projections but its router, uploaded quantized to Q8_0 when it is
/// a float matrix: a draft step reads them all for one row (BF16, they were a fifth of a step), and only the drafts
/// depend on them.
pub fn drafter_quantized(shape: Shape, name: &str) -> bool {
    matches!(name, "mtp.fc_embedding.weight" | "mtp.fc_hidden.weight")
        || name.strip_prefix(&format!("blk.{}.", shape.mtp_layer())).is_some_and(|rest| {
            matches!(rest, "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_output.weight" | "indexer.q_proj.weight"
                     | "indexer.k_proj.weight" | "ffn_gate_shexp.weight" | "ffn_up_shexp.weight" | "ffn_down_shexp.weight")
        })
}

/// The layer a tensor belongs to; `usize::MAX` for the rest (head, embeddings, the MTP prologue's `mtp.*`), which are placed
/// with the last layer.
pub fn layer_of(name: &str) -> usize {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|layer| layer.parse().ok())
        .unwrap_or(usize::MAX)
}

/// The PLE n-gram rows of `tokens` after `history`: 16 heads of bigram (8) and trigram (8)
/// hashes. An end token restarts the n-grams. Exact integer arithmetic (as Python's).
pub fn ngram_rows(history: &[i64], tokens: &[i64], arrays: &BTreeMap<String, Vec<i64>>)
                  -> Result<Vec<i64>, String> {
    const EOS: i128 = 248044;
    let get = |key: &str| arrays.get(key).ok_or_else(|| "invalid Straydog PLE constants".to_string());
    let (multipliers, offsets, sizes) =
        (get("qwen4exp.ple.layer_multipliers")?, get("qwen4exp.ple.head_offsets")?, get("qwen4exp.ple.head_vocab_sizes")?);
    if multipliers.len() != 3 || offsets.len() != 16 || sizes.len() != 16 || sizes.iter().any(|size| *size <= 0) {
        return Err("invalid Straydog PLE constants".into());
    }
    if tokens.is_empty() || tokens.len() > crate::gpu::PREFILL_ROWS_MAX as usize {
        return Err("invalid Straydog PLE token batch".into());
    }
    let mut previous: Vec<i128> = history[history.len().saturating_sub(2)..].iter().map(|&value| value.into()).collect();
    let mut rows = Vec::with_capacity(tokens.len() * 16);
    let [first, second, third] = [multipliers[0], multipliers[1], multipliers[2]].map(i128::from);
    for &token in tokens {
        let token = i128::from(token);
        let last = previous.last().copied().unwrap_or(EOS);
        let earlier = if previous.len() > 1 && last != EOS { previous[previous.len() - 2] } else { EOS };
        let bigram = (token * first) ^ (last * second);
        let trigram = bigram ^ (earlier * third);
        for head in 0..16 {
            let hash = if head < 8 { bigram } else { trigram };
            rows.push((hash.rem_euclid(i128::from(sizes[head])) + i128::from(offsets[head])) as i64);
        }
        previous.push(token);
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An absolute path to a directory that is not there.
    fn missing() -> PathBuf {
        let path = std::env::temp_dir().join(format!("straydog-no-such-directory-{}", std::process::id())).join("model");
        assert!(path.is_absolute() && !path.exists());
        path
    }

    #[test]
    fn an_absolute_path_comes_back_as_given_without_the_file_system() {
        // `canonicalize` fails on a directory that is not there: this must not ask.
        let path = missing();
        assert_eq!(absolute_directory(&path).unwrap(), path);
        // Nothing resolves a `..` either.
        let dotted = path.join("..").join("other");
        assert_eq!(absolute_directory(&dotted).unwrap(), dotted);
    }

    #[cfg(windows)]
    #[test]
    fn a_verbatim_path_comes_back_as_given() {
        for text in [r"\\?\C:\straydog-no-such-directory\IQ2_XS", r"\\?\UNC\straydog-no-such-server\share\IQ2_XS"] {
            let path = Path::new(text);
            assert!(path.is_absolute());
            assert_eq!(absolute_directory(path).unwrap(), path);
        }
    }

    #[test]
    fn a_relative_path_is_made_absolute_against_the_current_directory() {
        let relative = Path::new("straydog-no-such-directory").join("model");
        let made = absolute_directory(&relative).unwrap();
        assert!(made.is_absolute());
        assert_eq!(made, std::env::current_dir().unwrap().join(&relative));
    }

    #[test]
    fn an_empty_path_is_refused() {
        assert!(absolute_directory(Path::new("")).is_err());
    }

    #[test]
    fn opening_a_directory_does_not_resolve_it_first() {
        // With the directory resolved, the error would be about the directory; it is about the first file read in it.
        let path = missing();
        let Err(message) = Weights::open(&path, bundle::Id::find(Some(bundle::MODEL), None, "IQ2_XS").unwrap(), None, 0, &|_, _, _| {}) else { panic!("a missing directory opened") };
        assert!(!message.contains(&path.display().to_string()), "{message}");
        assert!(message.contains("os error"), "{message}");
    }
}
