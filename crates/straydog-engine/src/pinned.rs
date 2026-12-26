//! The shards of a bundle read on demand ([`crate::bundle::OnDemand`]), authenticated block by
//! block against their pinned fs-verity digests ([`crate::verity`]) and Merkle trees built into
//! Straydog's data directory. Nothing is used before its 4 KiB blocks verified: each header when
//! the shards open, a tensor the engine takes whole (dense weights, the token embeddings) when it
//! is first taken, a gathered table's rows as they are read (through a row cache,
//! [`crate::rows`], or the mapping: [`Tensors::rows`]), and routed experts by the expert store
//! as it reads them ([`Tensors::verifier`]). The files are mapped read-only and
//! checked unchanged (size and modification time) before every generation.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use memmap2::Mmap;
use straydog_gguf::{ModelHeader, TensorInfo};

use crate::arch::{Tensor, TensorBatch, Tensors};
use crate::bundle::{self, OnDemand};
use crate::rows::{ReadPool, RowTable};
use crate::verity::{Verifier, BLOCK};

/// A shard's header lies in its first bytes: verified and parsed from 16 MiB first, growing up to
/// `HEADER_BYTES_MAX` when a shard carries a large BPE vocabulary and merge table (such as tekken-num3).
const HEADER_BYTES: u64 = 16 << 20;
const HEADER_BYTES_MAX: u64 = 32 << 20;
/// Checked level-0 tree blocks kept per shard.
const TREE_CACHE_BYTES: usize = 32 << 20;
/// A whole tensor is verified by this many threads when it is large.
const THREADS: usize = 8;

/// A file's size, modification time and change time ([`crate::verity::changed_at`]): a copy that keeps the times still changes the last.
type Signature = (u64, Option<SystemTime>, Option<SystemTime>);

fn signature(file: &File) -> Result<Signature, String> {
    let metadata = file.metadata().map_err(|exc| exc.to_string())?;
    Ok((metadata.len(), metadata.modified().ok(), crate::verity::changed_at(file)))
}

/// Whether the engine gathers rows of a table rather than taking it whole.
pub fn gathered(name: &str) -> bool {
    // DeepSeek-V4.1's Engram: one table for every module, or one each (blk.N.engram_embd)
    name == "per_layer_token_embd.weight" || (name.starts_with("blk.") && name.ends_with(".engram_embd.weight"))
}

/// Whether the engine takes a tensor whole (checked when taken) rather than in pieces read later:
/// routed experts (the expert store's direct reads) and gathered tables (rows).
fn taken_whole(name: &str) -> bool {
    !name.ends_with("_exps.weight") && !gathered(name)
}

/// The GGUF architecture of a file whose every tensor is taken whole, routed experts too: DSpark's
/// drafter, whose experts are cut by rows at load, not read by an expert store.
const EAGER: &str = bundle::DSPARK_ARCHITECTURE;

pub struct Pinned {
    /// The first shard's header: the model's metadata.
    pub header: ModelHeader,
    pub quantization: String,
    files: Vec<File>,
    maps: Vec<Mmap>,
    signatures: Vec<Signature>,
    verifiers: Vec<Arc<Verifier>>,
    tensors: HashMap<String, (usize, TensorInfo)>,
    /// Gathered tables read through a row cache ([`Pinned::cache_tables`]).
    rows: HashMap<String, RowTable>,
    /// Tensors verified whole.
    checked: Mutex<HashSet<String>>,
    /// Bytes of whole tensors verified so far.
    verified: AtomicU64,
    /// Whether every tensor is taken whole (the DSpark drafter's file: [`EAGER`]).
    eager: bool,
}

impl Pinned {
    #[cfg(test)]
    pub(crate) fn empty_for_tests() -> Pinned {
        Pinned {
            header: ModelHeader {
                architecture: String::new(),
                declared_context: None,
                alignment: 32,
                data_offset: 0,
                file_bytes: 0,
                shard_index: 0,
                shard_count: 1,
                tensors: Vec::new(),
                integer_arrays: std::collections::BTreeMap::new(),
                metadata: std::collections::BTreeMap::new(),
            },
            quantization: String::new(),
            files: Vec::new(),
            maps: Vec::new(),
            signatures: Vec::new(),
            verifiers: Vec::new(),
            tensors: HashMap::new(),
            rows: HashMap::new(),
            checked: Mutex::new(HashSet::new()),
            verified: AtomicU64::new(0),
            eager: false,
        }
    }

    /// Open the pinned shards in `root` with their trees from `data_dir`: sizes checked, each tree's
    /// upper levels checked against the pinned digest, and every header verified, then parsed. The
    /// bundle's sidecars (GGUFs beside the shards, such as a separate Engram's tables) open the same
    /// way, each a file of its own of the architecture pinned for it.
    pub fn open(root: &Path, data_dir: &Path, pins: &OnDemand) -> Result<Pinned, String> {
        let (mut files, mut maps, mut signatures, mut verifiers) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut tensors, mut first) = (HashMap::new(), None);
        let count = pins.shards.len();
        let sidecars = pins.sidecars.iter().map(|sidecar| (&sidecar.asset, &sidecar.verity));
        for (index, (asset, digest)) in pins.shards.iter().zip(&pins.verity).chain(sidecars).enumerate() {
            let file = File::open(root.join(&asset.name)).map_err(|exc| format!("{}: {exc}", asset.name))?;
            let before = signature(&file)?;
            if before.0 != asset.bytes {
                return Err(format!("Straydog asset size mismatch: {}", asset.name));
            }
            // (a file no release pins, bundle::LOCAL, has no verity digest and no tree: read as it is)
            let verifier = if digest.is_empty() {
                Verifier::unchecked(asset.bytes)
            } else {
                let tree = bundle::tree_path(data_dir, asset);
                if !tree.is_file() {
                    return Err(format!(
                        "no verity tree for {} in {}: build the trees with `straydog verify -m {} --quant {} --data-dir {}`",
                        asset.name, data_dir.display(), root.display(), pins.quantization, data_dir.display()));
                }
                Verifier::open(&tree, asset.bytes, &crate::verity::parse_digest(digest)?, TREE_CACHE_BYTES)
                    .map_err(|exc| format!("Straydog verity tree of {}: {exc}", asset.name))?
            };
            // SAFETY: a read-only mapping; every byte used is verified first and the file is
            // checked unchanged before each generation.
            let map = unsafe { Mmap::map(&file) }.map_err(|exc| exc.to_string())?;
            let mut length = asset.bytes.min(HEADER_BYTES) as usize;
            let mut head = vec![0u8; length.next_multiple_of(BLOCK)];
            head[..length].copy_from_slice(&map[..length]);
            verifier.verify(0, &head).map_err(|exc| format!("Straydog asset {}: {exc}", asset.name))?;
            let header = match straydog_gguf::inspect_header(&head[..length], asset.bytes) {
                Ok(header) => header,
                Err(_) if (length as u64) < asset.bytes.min(HEADER_BYTES_MAX) => {
                    length = asset.bytes.min(HEADER_BYTES_MAX) as usize;
                    head.resize(length.next_multiple_of(BLOCK), 0);
                    head[..length].copy_from_slice(&map[..length]);
                    verifier.verify(0, &head).map_err(|exc| format!("Straydog asset {}: {exc}", asset.name))?;
                    straydog_gguf::inspect_header(&head[..length], asset.bytes)
                        .map_err(|exc| format!("Straydog GGUF preflight of {}: {exc}", asset.name))?
                }
                Err(exc) => return Err(format!("Straydog GGUF preflight of {}: {exc}", asset.name)),
            };
            if let Some(sidecar) = index.checked_sub(count).map(|at| &pins.sidecars[at]) {
                // a file of its own, of its architecture, made from the model it is beside
                if header.shard_index != 0 || header.shard_count != 1 || header.architecture != sidecar.architecture {
                    return Err(format!("Straydog sidecar identity mismatch: {}", asset.name));
                }
                let model: &ModelHeader = first.as_ref().ok_or("an on-demand bundle without shards")?;
                let source = |header: &ModelHeader| header.metadata.get(&format!("{}.engram.source", pins.architecture)).cloned();
                // (the vision encoder's file is the official checkpoint's tensors as they are; a model
                // that names no source for its Engram is matched by the pins alone)
                if sidecar.architecture != bundle::VISION_ARCHITECTURE && source(model).is_some() && source(&header) != source(model) {
                    return Err(format!("Straydog sidecar {} was made from another model", asset.name));
                }
            } else if index > 0 && index + 1 == count && header.architecture == bundle::ENGRAM_ARCHITECTURE
                && header.shard_index == 0 && header.shard_count == 1 {
                // The last shard of a split model may be the Engram file made before the split layout
                // (a GGUF of its own, numbered 0 of 1): pinned like every shard, it is the split's
                // sixth because the pins say so.
            } else {
                if header.shard_index != index as u64 || header.shard_count != count as u64 {
                    return Err(format!("Straydog shard identity mismatch: {}", asset.name));
                }
                if index == 0 && header.architecture != pins.architecture {
                    return Err(format!("Straydog architecture mismatch: {} is not {}", header.architecture, pins.architecture));
                }
            }
            for tensor in &header.tensors {
                if tensor.offset.checked_add(tensor.bytes).is_none_or(|end| end > asset.bytes) {
                    return Err(format!("Straydog tensor {} lies beyond its file", tensor.name));
                }
                if tensors.insert(tensor.name.clone(), (index, tensor.clone())).is_some() {
                    return Err(format!("duplicate tensor across Straydog shards: {}", tensor.name));
                }
            }
            if signature(&file)? != before {
                return Err("Straydog asset changed during authentication".into());
            }
            if index == 0 {
                first = Some(header);
            }
            files.push(file);
            maps.push(map);
            signatures.push(before);
            verifiers.push(Arc::new(verifier));
        }
        Ok(Pinned {
            header: first.ok_or("an on-demand bundle without shards")?,
            quantization: pins.quantization.clone(),
            files, maps, signatures, verifiers, tensors, rows: HashMap::new(),
            checked: Mutex::new(HashSet::new()),
            verified: AtomicU64::new(0),
            eager: pins.architecture == EAGER || pins.quantization == bundle::MTP_QUANTIZATION,
        })
    }

    /// Preload the gathered files' checked proof leaves within one shared budget. Call before
    /// `cache_tables` shares the verifiers with its readers. Each file is counted only once.
    pub fn preload_row_proofs(&mut self, budget: u64) -> Result<u64, String> {
        let mut files: Vec<usize> = self.tensors.iter().filter(|(name, _)| gathered(name)).map(|(_, (file, _))| *file).collect();
        files.sort_unstable();
        files.dedup();
        let mut kept = 0;
        for file in files {
            if let Some(verifier) = Arc::get_mut(&mut self.verifiers[file]) {
                kept += verifier.preload_level0(budget.saturating_sub(kept))?;
            }
        }
        Ok(kept)
    }

    /// Read the gathered tables' rows through row caches sharing `budget` bytes instead of the
    /// mapping (0 keeps the mapping), each read's blocks verified between the read and the use.
    pub fn cache_tables(&mut self, budget: u64) -> Result<(), String> {
        let names: Vec<String> = self.tensors.keys().filter(|name| gathered(name)).cloned().collect();
        if budget == 0 || names.is_empty() {
            return Ok(());
        }
        let pool = Arc::new(ReadPool::new(crate::rows::THREADS));
        for name in &names {
            let (file, info) = &self.tensors[name];
            let rows = table_rows(name, info)?;
            let verifier = self.verifiers[*file].clone();
            let check: crate::rows::Verifier = Arc::new(move |offset: u64, data: &[u8]| {
                verifier.verify(offset, data).map_err(|error| format!("Straydog model bytes do not verify: {error}"))
            });
            let table = RowTable::new(&self.files[*file], info.offset, (info.bytes / rows) as usize, rows,
                                      budget / names.len() as u64, pool.clone(), Some(check))
                .map_err(|exc| format!("{name}: {exc}"))?;
            self.rows.insert(name.clone(), table);
        }
        Ok(())
    }

    /// Whether a tensor is taken whole (verified when taken) rather than read in pieces.
    fn whole(&self, name: &str) -> bool {
        self.eager || taken_whole(name)
    }

    /// Bytes of the tensors taken whole and verified so far (loading progress).
    pub fn verified_bytes(&self) -> u64 {
        self.verified.load(Ordering::Relaxed)
    }

    /// Bytes of the tensors the engine takes whole (as `filter` selects), for progress.
    pub fn whole_bytes(&self, filter: impl Fn(&str) -> bool) -> u64 {
        self.tensors.iter().filter(|(name, _)| self.whole(name) && filter(name)).map(|(_, (_, info))| info.bytes).sum()
    }

    /// Tensor names and sizes, for planning.
    pub fn tensor_bytes(&self) -> impl Iterator<Item = (&str, u64)> {
        self.tensors.iter().map(|(name, (_, info))| (name.as_str(), info.bytes))
    }

    /// How the model is built, for the dashboard ([`crate::overview::structure`]).
    pub fn structure(&self) -> serde_json::Value {
        crate::overview::structure(&self.header, self.tensors.iter().map(|(name, (_, info))| (name.as_str(), info.quant_type, info.bytes)))
    }

    /// Every tensor's bytes in the mappings, as (address, length): for giving their pages back once nothing reads them
    /// ([`crate::host::leave_working_set`]).
    pub fn tensor_ranges(&self) -> Vec<(usize, usize)> {
        self.tensors.values().map(|(file, info)| (self.maps[*file].as_ptr() as usize + info.offset as usize, info.bytes as usize)).collect()
    }

    /// A tensor's type and dimensions from the header, its bytes neither read nor checked.
    pub fn tensor_shape(&self, name: &str) -> Result<(u32, Vec<usize>), String> {
        let (_, info) = self.tensors.get(name).ok_or_else(|| format!("tensor {name} is missing"))?;
        Ok((info.quant_type, info.dimensions.iter().map(|&d| d as usize).collect()))
    }

    /// A tensor's bytes copied out of its mapping, the copy itself checked against its file's tree (a file no release pins: copied as
    /// it is): for bytes the host keeps reading after the load, which the page cache may drop and read again unchecked. The copy and
    /// the check run on `THREADS` threads, as the load's checks do.
    pub fn tensor_copy(&self, name: &str) -> Result<Vec<u8>, String> {
        let (file, info) = self.tensors.get(name).ok_or_else(|| format!("tensor {name} is missing"))?;
        self.copy_verified_range(*file, info.offset, info.bytes, name)
    }

    /// Length in bytes of the first shard's memory mapping.
    pub fn shard0_len(&self) -> usize {
        self.maps.first().map_or(0, |m| m.len())
    }

    /// Copy and authenticate `offset .. offset + bytes` from shard 0 against its fs-verity Merkle tree.
    pub fn read_verified_range(&self, offset: usize, bytes: usize) -> Result<Vec<u8>, String> {
        if self.maps.is_empty() {
            return Err("Pinned has no shard".into());
        }
        self.copy_verified_range(0, offset as u64, bytes as u64, "range")
    }

    fn copy_verified_range(&self, file: usize, offset: u64, bytes: u64, label: &str) -> Result<Vec<u8>, String> {
        let map = &self.maps[file];
        let verifier = &self.verifiers[file];
        let end_u64 = offset.checked_add(bytes).ok_or_else(|| format!("{label} range overflow"))?;
        if end_u64 > map.len() as u64 {
            return Err(format!("{label} reaches past its file"));
        }
        if !verifier.checks() {
            return Ok(map[offset as usize..end_u64 as usize].to_vec());
        }
        // (the whole blocks around the range, copied in pieces, then the copy's own bytes checked)
        let (start, end) = crate::verity::covering_blocks(map.len() as u64, offset, bytes)
            .ok_or_else(|| format!("{label} reaches past its file"))?;
        let mut blocks = vec![0u8; (end - start) as usize];
        let piece = blocks.len().div_ceil(THREADS).next_multiple_of(BLOCK).max(BLOCK);
        let source = &map[start as usize..end as usize];
        std::thread::scope(|scope| {
            for (to, from) in blocks.chunks_mut(piece).zip(source.chunks(piece)) {
                scope.spawn(move || to.copy_from_slice(from));
            }
        });
        crate::verity::verify_copy_at(&blocks, start, verifier, offset, bytes, THREADS, crate::host::Priority::Normal)
            .map_err(|error| format!("{label}: Straydog model bytes do not verify: {error}"))?;
        let from = (offset - start) as usize;
        blocks.drain(..from);
        blocks.truncate(bytes as usize);
        Ok(blocks)
    }

    /// Refuse a new generation if a file has changed since it was opened.
    pub fn check_unchanged(&self) -> Result<(), String> {
        // (a file no release pins is not watched: a file changed under a running server is the user's doing)
        for ((file, expected), verifier) in self.files.iter().zip(&self.signatures).zip(&self.verifiers) {
            if verifier.checks() && signature(file)? != *expected {
                return Err("Straydog model changed after authentication".into());
            }
        }
        Ok(())
    }

    /// Verify bytes `offset .. offset + length` of shard `file`, as the whole blocks around them.
    fn check(&self, file: usize, offset: u64, length: u64) -> Result<(), String> {
        crate::verity::verify_mapped(&self.maps[file], &self.verifiers[file], offset, length, THREADS)
            .map_err(|error| format!("Straydog model bytes do not verify: {error}"))
    }

}

/// The largest resource (tokenizer, chat template, generation config) read whole.
const RESOURCE_LIMIT: u64 = 32 << 20;

/// A bundle's resource in `root`, read whole and checked against its pinned size and SHA-256.
pub fn resource(root: &Path, asset: &bundle::Asset) -> Result<Vec<u8>, String> {
    use sha2::Digest;
    if asset.bytes > RESOURCE_LIMIT {
        return Err(format!("Straydog resource {} exceeds the size limit", asset.name));
    }
    let mut file = File::open(root.join(&asset.name)).map_err(|exc| format!("{}: {exc}", asset.name))?;
    let mut data = Vec::new();
    std::io::Read::read_to_end(&mut std::io::Read::take(&mut file, RESOURCE_LIMIT + 1), &mut data).map_err(|exc| exc.to_string())?;
    let digest: String = sha2::Sha256::digest(&data).iter().map(|byte| format!("{byte:02x}")).collect();
    if data.len() as u64 != asset.bytes || digest != asset.sha256 {
        return Err(format!("Straydog asset digest mismatch: {}", asset.name));
    }
    Ok(data)
}

/// Rows of a table tensor (its second dimension).
fn table_rows(name: &str, info: &TensorInfo) -> Result<u64, String> {
    info.dimensions.get(1).copied().filter(|&rows| rows > 0 && info.bytes.is_multiple_of(rows))
        .ok_or_else(|| format!("{name} is not a table of rows"))
}

impl Tensors for Pinned {
    fn tensor(&self, name: &str) -> Result<Tensor<'_>, String> {
        let (file, info) = self.tensors.get(name).ok_or_else(|| format!("tensor {name} is missing"))?;
        if self.whole(name) && !self.checked.lock().unwrap().contains(name) {
            self.check(*file, info.offset, info.bytes)?;
            if self.checked.lock().unwrap().insert(name.to_string()) {
                self.verified.fetch_add(info.bytes, Ordering::Relaxed);
            }
        }
        let start = info.offset as usize;
        Ok(Tensor {
            kind: info.quant_type,
            dims: info.dimensions.iter().map(|&d| d as usize).collect(),
            data: &self.maps[*file][start..start + info.bytes as usize],
        })
    }

    fn with_authentication<'a, R>(&'a self, names: &[String], run: impl FnOnce(&dyn TensorBatch<'a>) -> Result<R, String>)
        -> Result<R, String>
    {
        let mut indices = HashMap::new();
        let mut ranges = Vec::new();
        let mut ordered = Vec::new();
        for name in names {
            let Some((file, info)) = self.tensors.get(name) else { continue };
            if !self.whole(name) || self.checked.lock().unwrap().contains(name) || indices.contains_key(name.as_str()) {
                continue;
            }
            indices.insert(name.as_str(), ranges.len());
            ordered.push(name.as_str());
            ranges.push(crate::verity::MappedRange { map: &self.maps[*file], verifier: &self.verifiers[*file],
                                                     offset: info.offset, length: info.bytes });
        }
        struct Batch<'a, 'b> {
            pinned: &'a Pinned,
            indices: &'b HashMap<&'b str, usize>,
            checks: &'b crate::verity::MappedChecks,
            observed_failure: Mutex<Option<String>>,
        }
        impl<'a> TensorBatch<'a> for Batch<'a, '_> {
            fn tensor(&self, name: &str) -> Result<Tensor<'a>, String> {
                if let Some(&index) = self.indices.get(name) {
                    self.checks.wait(index).map_err(|error| {
                        let error = format!("{name}: Straydog model bytes do not verify: {error}");
                        self.observed_failure.lock().unwrap().get_or_insert(error.clone());
                        error
                    })?;
                    if self.pinned.checked.lock().unwrap().insert(name.to_string()) {
                        self.pinned.verified.fetch_add(self.pinned.tensors[name].1.bytes, Ordering::Relaxed);
                    }
                }
                self.pinned.tensor(name)
            }
        }
        crate::verity::with_mapped_checks(&ranges, |checks| {
            let batch = Batch { pinned: self, indices: &indices, checks, observed_failure: Mutex::new(None) };
            let result = run(&batch);
            if result.is_err() {
                // The existing uploader can skip an optional tensor's lookup error and then
                // fail because that weight is absent. Keep the actual authentication failure
                // (and its name), rather than replacing it with that downstream upload error.
                if let Some(error) = batch.observed_failure.into_inner().unwrap() {
                    return Err(error);
                }
                return result;
            }
            // Optional absent names remain optional. A present but corrupt tensor must not be
            // silently skipped by a consumer's optional lookup. Report in planned order.
            for (index, name) in ordered.iter().enumerate() {
                checks.wait(index).map_err(|error| format!("{name}: Straydog model bytes do not verify: {error}"))?;
            }
            result
        })?
    }

    fn prefetch(&self, ranges: &[&[u8]]) {
        crate::storage::read_ahead(ranges.iter().copied());
    }

    fn files(&self) -> Result<Vec<File>, String> {
        self.files.iter().map(|file| file.try_clone().map_err(|exc| exc.to_string())).collect()
    }

    fn location(&self, name: &str) -> Option<(usize, u64)> {
        self.tensors.get(name).map(|(file, info)| (*file, info.offset))
    }

    fn verifier(&self) -> Option<crate::experts::Verifier> {
        let verifiers = self.verifiers.clone();
        Some(Arc::new(move |file: usize, offset: u64, data: &[u8]| {
            verifiers.get(file).ok_or_else(|| "a read outside the pinned files".to_string())?.verify(offset, data)
        }))
    }

    /// From the table's row cache, or else from the mapping, each row's blocks checked.
    fn rows(&self, name: &str, rows: &[u32]) -> Result<Vec<u8>, String> {
        if let Some(table) = self.rows.get(name) {
            return table.read(rows);
        }
        let (file, info) = self.tensors.get(name).ok_or_else(|| format!("tensor {name} is missing"))?;
        let (count, width) = (table_rows(name, info)?, info.bytes / table_rows(name, info)?);
        let mut out = Vec::with_capacity(rows.len() * width as usize);
        for &row in rows {
            if row as u64 >= count {
                return Err(format!("{name} has no row {row}"));
            }
            let at = info.offset + row as u64 * width;
            let data = crate::verity::read_verified(&self.maps[*file], &self.verifiers[*file], at, width)
                .map_err(|error| format!("Straydog model bytes do not verify: {error}"))?;
            out.extend_from_slice(&data);
        }
        Ok(out)
    }

    fn prefetch_rows(&self, name: &str, rows: &[u32]) -> Result<(), String> {
        if let Some(table) = self.rows.get(name) {
            return table.prefetch(rows);
        }
        let (_, info) = self.tensors.get(name).ok_or_else(|| format!("tensor {name} is missing"))?;
        let width = (info.bytes / table_rows(name, info)?) as usize;
        let tensor = self.tensor(name)?;
        self.prefetch(&rows.iter().filter_map(|&row| tensor.data.get(row as usize * width..(row as usize + 1) * width)).collect::<Vec<_>>());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::Asset;

    fn string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    /// A GGUF file: architecture (if any) and split numbering (if any) as metadata, F32 tensors of
    /// these dimensions laid out in order, their values `seed + index`.
    fn gguf(architecture: Option<&str>, split: Option<(u64, u64)>, tensors: &[(&str, &[u64])], seed: f32) -> Vec<u8> {
        let mut out = Vec::from(*b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(architecture.is_some() as u64 + 2 * split.is_some() as u64).to_le_bytes());
        if let Some(architecture) = architecture {
            string(&mut out, "general.architecture");
            out.extend_from_slice(&8u32.to_le_bytes());
            string(&mut out, architecture);
        }
        for (key, value) in split.into_iter().flat_map(|(index, count)| [("split.no", index), ("split.count", count)]) {
            string(&mut out, key);
            out.extend_from_slice(&10u32.to_le_bytes());
            out.extend_from_slice(&value.to_le_bytes());
        }
        let mut offset = 0u64;
        for (name, dims) in tensors {
            let floats: u64 = dims.iter().product();
            string(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|dim| out.extend_from_slice(&dim.to_le_bytes()));
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset += (floats * 4).next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        let mut value = seed;
        for (_, dims) in tensors {
            for _ in 0..dims.iter().product::<u64>() {
                out.extend_from_slice(&value.to_le_bytes());
                value += 1.0;
            }
            out.resize(out.len().next_multiple_of(32), 0);
        }
        out
    }

    /// A GGUF shard: as the model's, only the first shard names the architecture.
    fn shard(index: u64, count: u64, tensors: &[(&str, &[u64])], seed: f32) -> Vec<u8> {
        gguf((index == 0).then_some("deepseek41"), Some((index, count)), tensors, seed)
    }

    struct Bundle {
        root: std::path::PathBuf,
        pins: OnDemand,
    }

    impl Drop for Bundle {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    /// Two shards with their trees in `root/data/verity` and their pins.
    fn bundle(name: &str) -> Bundle {
        // The second shard's table (rows of 176 bytes) runs past the header's 16 MiB, so later
        // bytes are read only when used.
        bundle_of(name, [
            shard(0, 2, &[("token_embd.weight", &[3000])], 0.0),
            shard(1, 2, &[("per_layer_token_embd.weight", &[44, TABLE_ROWS]), ("blk.0.attn_norm.weight", &[5000]),
                          ("blk.0.ffn_gate_exps.weight", &[4096])], 0.5),
        ].to_vec())
    }

    /// Files in `root` with their trees in `root/data/verity`, pinned as the shards of a bundle.
    fn bundle_of(name: &str, files: Vec<Vec<u8>>) -> Bundle {
        let root = std::env::temp_dir().join(format!("straydog-pinned-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("data/verity")).unwrap();
        let (mut assets, mut verity) = (Vec::new(), Vec::new());
        for (index, bytes) in files.iter().enumerate() {
            let asset = Asset { name: format!("shard-{index}.gguf"), bytes: bytes.len() as u64, sha256: String::new() };
            std::fs::write(root.join(&asset.name), bytes).unwrap();
            let file = File::open(root.join(&asset.name)).unwrap();
            let digest = crate::verity::build(&file, &bundle::tree_path(&root.join("data"), &asset), &|_| {}).unwrap();
            verity.push(digest.iter().map(|byte| format!("{byte:02x}")).collect());
            assets.push(asset);
        }
        let pins = OnDemand { model: "test".into(), architecture: "deepseek41".into(), quantization: "TEST".into(), shards: assets, verity, resources: Vec::new(),
                              sidecars: Vec::new() };
        Bundle { root, pins }
    }

    const TABLE_ROWS: u64 = 120_000;
    const ROW: u64 = 176;

    fn open(bundle: &Bundle) -> Result<Pinned, String> {
        Pinned::open(&bundle.root, &bundle.root.join("data"), &bundle.pins)
    }

    /// Flip one byte of a shard (after its tree was built).
    ///
    /// The length stays the same. Replacing the file truncates it, and Windows refuses that
    /// while a mapping of the file is still open (`ERROR_USER_MAPPED_FILE`).
    fn tamper(bundle: &Bundle, shard: usize, offset: u64) {
        let path = bundle.root.join(&bundle.pins.shards[shard].name);
        let file = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
        let mut byte = [0u8; 1];
        crate::storage::read_at(&file, offset, &mut byte).unwrap();
        byte[0] ^= 1;
        assert_eq!(write_at(&file, &byte, offset).unwrap(), 1);
    }

    fn write_at(file: &File, buffer: &[u8], offset: u64) -> std::io::Result<usize> {
        #[cfg(unix)]
        let count = std::os::unix::fs::FileExt::write_at(file, buffer, offset)?;
        #[cfg(windows)]
        let count = std::os::windows::fs::FileExt::seek_write(file, buffer, offset)?;
        Ok(count)
    }

    #[test]
    fn intact_bytes_verify_where_they_are_used() {
        let bundle = bundle("intact");
        let files = open(&bundle).unwrap();
        assert_eq!(files.header.architecture, "deepseek41");
        let norm = files.tensor("blk.0.attn_norm.weight").unwrap();
        assert_eq!((norm.dims.as_slice(), &norm.data[..4]), (&[5000usize][..], &(0.5 + (44 * TABLE_ROWS) as f32).to_le_bytes()[..]));
        assert_eq!(files.verified_bytes(), 20000);
        // A table's rows verify as they are read; experts through the store's check of whole blocks.
        let table = files.tensor("per_layer_token_embd.weight").unwrap();
        let wanted = [3u32, 100_000, 0, 3];
        let expected: Vec<u8> = wanted.iter().flat_map(|&row| &table.data[(row as u64 * ROW) as usize..((row as u64 + 1) * ROW) as usize]).copied().collect();
        assert_eq!(files.rows("per_layer_token_embd.weight", &wanted).unwrap(), expected);
        assert!(files.rows("per_layer_token_embd.weight", &[TABLE_ROWS as u32]).is_err());
        let (file, offset) = files.location("blk.0.ffn_gate_exps.weight").unwrap();
        let start = offset / BLOCK as u64 * BLOCK as u64;
        let mut blocks = vec![0u8; 2 * BLOCK];
        crate::storage::read_at(&files.files[file], start, &mut blocks).unwrap();
        (files.verifier().unwrap())(file, start, &blocks).unwrap();
        files.check_unchanged().unwrap();
        let mut cached = open(&bundle).unwrap();
        cached.cache_tables(1 << 20).unwrap();
        cached.prefetch_rows("per_layer_token_embd.weight", &wanted).unwrap();
        assert_eq!(cached.rows("per_layer_token_embd.weight", &wanted).unwrap(), expected);
    }

    #[test]
    fn row_proof_preload_is_budgeted_and_rows_still_verify_before_use() {
        let bundle = bundle("resident-proofs");
        let mut files = open(&bundle).unwrap();
        assert_eq!(files.preload_row_proofs(0).unwrap(), 0);
        let proof_bytes = files.preload_row_proofs(1 << 20).unwrap();
        assert!(proof_bytes > 0 && proof_bytes <= 1 << 20);
        files.cache_tables(1 << 20).unwrap();
        let wanted = [110_000, 0, 110_001];
        assert!(!files.rows("per_layer_token_embd.weight", &wanted).unwrap().is_empty());
        let changed_row = TABLE_ROWS as u32 - 1;
        let row = files.tensors["per_layer_token_embd.weight"].1.offset + u64::from(changed_row) * ROW;
        tamper(&bundle, 1, row);
        assert!(files.rows("per_layer_token_embd.weight", &[changed_row]).unwrap_err().contains("do not verify"));
        assert!(files.rows("per_layer_token_embd.weight", &[changed_row]).is_err());
    }

    #[test]
    fn changed_bytes_are_refused_before_use() {
        let bundle = bundle("tampered");
        let ((file, offset), row) = {
            let files = open(&bundle).unwrap();
            let norm = &files.tensors["blk.0.attn_norm.weight"];
            ((norm.0, norm.1.offset), files.tensors["per_layer_token_embd.weight"].1.offset + 110_000 * ROW)
        };
        tamper(&bundle, file, offset + 7777);
        tamper(&bundle, 1, row);
        let files = open(&bundle).unwrap();
        assert!(files.tensor("blk.0.attn_norm.weight").err().unwrap().contains("do not verify"));
        // The tensor taken whole before the change is still fine; a changed row is not.
        assert!(files.tensor("token_embd.weight").is_ok());
        let mut cached = open(&bundle).unwrap();
        cached.cache_tables(1 << 20).unwrap();
        for files in [&files, &cached] {
            assert!(files.rows("per_layer_token_embd.weight", &[0, 7]).is_ok());
            assert!(files.rows("per_layer_token_embd.weight", &[0, 110_000]).unwrap_err().contains("do not verify"));
            // Refused again, not cached.
            assert!(files.rows("per_layer_token_embd.weight", &[110_000]).unwrap_err().contains("do not verify"));
        }
        // A changed header (the first block) fails the opening itself.
        tamper(&bundle, 0, 10);
        assert!(open(&bundle).err().unwrap().contains("does not verify"));
    }

    #[test]
    fn pooled_tensors_match_direct_access_and_count_only_once() {
        let bundle = bundle("pool-intact");
        let direct = open(&bundle).unwrap();
        let pooled = open(&bundle).unwrap();
        let names: Vec<String> = ["token_embd.weight", "blk.0.attn_norm.weight", "token_embd.weight", "optional.absent",
                                  "per_layer_token_embd.weight", "blk.0.ffn_gate_exps.weight"].map(str::to_string).into();
        for _ in 0..2 {
            pooled.with_authentication(&names, |batch| {
                for name in &names {
                    match (direct.tensor(name), batch.tensor(name)) {
                        (Ok(a), Ok(b)) => {
                            assert_eq!((a.kind, a.dims, a.data), (b.kind, b.dims, b.data));
                        }
                        (Err(a), Err(b)) => assert_eq!(a, b),
                        _ => panic!("different acceptance for {name}"),
                    }
                }
                Ok(())
            }).unwrap();
            assert_eq!(pooled.verified_bytes(), 32_000);
            assert_eq!(pooled.verified_bytes(), direct.verified_bytes());
        }
        pooled.with_authentication(&[], |_| Ok(())).unwrap();
    }

    #[test]
    fn pooled_corruption_is_rejected_by_tensor_without_publishing_success() {
        let bundle = bundle("pool-tamper");
        let direct = open(&bundle).unwrap();
        let pooled = open(&bundle).unwrap();
        let norm = "blk.0.attn_norm.weight";
        let (file, offset) = direct.location(norm).unwrap();
        // One changed byte is outside the 16MiB preflight header, and neither reader has
        // authenticated this tensor. In-place writing also works with Windows mappings open.
        tamper(&bundle, file, offset + 7777);
        let direct_error = direct.tensor(norm).err().unwrap();
        let names = vec!["token_embd.weight".to_string(), norm.to_string()];
        for _ in 0..2 {
            let error = pooled.with_authentication(&names, |batch| {
                assert!(batch.tensor("token_embd.weight").is_ok());
                let error = batch.tensor(norm).err().unwrap();
                assert_eq!(error, format!("{norm}: {direct_error}"));
                Err::<(), _>(error)
            }).unwrap_err();
            assert!(error.starts_with(norm));
            assert!(!pooled.checked.lock().unwrap().contains(norm));
            assert_eq!(pooled.verified_bytes(), 12_000);
        }
        // Even a consumer that ignores the error cannot turn a corrupt batch into success.
        assert!(pooled.with_authentication(&names, |_| Ok(())).unwrap_err().starts_with(norm));
        let error = pooled.with_authentication(&names, |batch| {
            assert!(batch.tensor(norm).is_err());
            Err::<(), _>("later uploader is missing that weight".into())
        }).unwrap_err();
        assert_eq!(error, format!("{norm}: {direct_error}"));
        // Two corrupt tensors report the first planned name, not whichever worker finishes
        // first. No failed tensor increments progress or becomes trusted on the next attempt.
        tamper(&bundle, 0, direct.location("token_embd.weight").unwrap().1 + 17);
        let fresh = open(&bundle);
        // A header-region change is refused by preflight itself; use the existing unchecked
        // direct reader to exercise ordered pool failures without reopening that header.
        assert!(fresh.is_err());
        let reversed = vec![norm.to_string(), "token_embd.weight".to_string()];
        assert!(direct.with_authentication(&reversed, |_| Ok(())).unwrap_err().starts_with(norm));
        assert!(direct.with_authentication(&names, |_| Ok(())).unwrap_err().starts_with("token_embd.weight"));
        assert_eq!(direct.verified_bytes(), 0);
    }

    #[test]
    fn pooled_consumer_failure_does_not_leave_background_work_or_failed_state() {
        let bundle = bundle("pool-cancel");
        let pooled = open(&bundle).unwrap();
        let names = vec!["token_embd.weight".to_string(), "blk.0.attn_norm.weight".to_string()];
        let result = pooled.with_authentication(&names, |_| Err::<(), _>("upload failed".into()));
        assert_eq!(result.unwrap_err(), "upload failed");
        assert_eq!(pooled.verified_bytes(), 0);
        pooled.with_authentication(&names, |batch| {
            for name in &names { batch.tensor(name)?; }
            Ok(())
        }).unwrap();
        assert_eq!(pooled.verified_bytes(), 32_000);
    }

    /// ISTA's GSQ-RCO IQ2_XXS is split in six, the last being the Engram file made before the split
    /// layout: a GGUF of its own (0 of 1, its own architecture). It opens as the last shard and
    /// nowhere else, and a shard of another numbering is still refused.
    #[test]
    fn the_engram_file_of_the_older_layout_is_the_last_shard_only() {
        let first = shard(0, 3, &[("token_embd.weight", &[3000])], 0.0);
        let middle = shard(1, 3, &[("blk.0.attn_norm.weight", &[5000])], 0.5);
        let tables = gguf(Some(bundle::ENGRAM_ARCHITECTURE), None, &[("blk.1.engram_embd.weight", &[44, 900])], 0.25);
        let last = shard(2, 3, &[("blk.1.engram_embd.weight", &[44, 900])], 0.25);
        let opened = bundle_of("engram-last", vec![first.clone(), middle.clone(), tables.clone()]);
        let files = open(&opened).unwrap();
        assert_eq!((files.header.architecture.as_str(), files.header.shard_count), ("deepseek41", 3));
        assert_eq!(files.location("blk.1.engram_embd.weight").unwrap().0, 2);
        assert_eq!(files.rows("blk.1.engram_embd.weight", &[0, 899]).unwrap().len(), 2 * 44 * 4);
        // a shard of its own numbering is the last as before
        assert!(open(&bundle_of("engram-numbered", vec![first.clone(), middle.clone(), last])).is_ok());
        // not in the middle, and not where the numbers say it is not
        let misplaced = bundle_of("engram-middle", vec![first.clone(), tables.clone(), middle]);
        assert!(open(&misplaced).err().unwrap().contains("shard identity mismatch"));
        let wrong = shard(1, 3, &[("blk.1.engram_embd.weight", &[44, 900])], 0.25);
        assert!(open(&bundle_of("engram-wrong", vec![first.clone(), wrong.clone(), wrong])).err().unwrap().contains("shard identity mismatch"));
    }

    #[test]
    fn missing_trees_and_wrong_digests_stop_the_opening() {
        let mut bundle = bundle("pins");
        bundle.pins.verity[1] = "00".repeat(32);
        assert!(open(&bundle).err().unwrap().contains("does not verify"));
        std::fs::remove_file(bundle::tree_path(&bundle.root.join("data"), &bundle.pins.shards[0])).unwrap();
        assert!(open(&bundle).err().unwrap().contains("straydog verify"));
    }
}
