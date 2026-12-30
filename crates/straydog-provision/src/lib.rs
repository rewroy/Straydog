//! Fetching and authenticating the pinned model bundles, and building the MTP drafter from
//! the official tensors. Never used by the inference worker.
//!
//! Every long step reports through [`Progress`] under the label it is shown with
//! ("downloading <file>", "authenticating 2 present file(s)", ...), first with nothing or
//! the resumed part done and last with all of it done. Then the step's outcome, if it has
//! one, is printed to standard output as a line of its own: "verified <file>", "present
//! <file>" or "reused <path> as <file>".

mod assets;
pub mod dflash2;
mod http;
mod mtp;
mod vision;

/// A local HTTP server for the download tests (also for a crate's tests of what it builds on fetching: feature `mock`).
#[cfg(any(test, feature = "mock"))]
pub mod mock;

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use straydog_engine::{bundle, pins};

/// Progress of a stage: (stage, done, in the stage). Counts are bytes, except while the
/// drafter is built ("building the drafter (Q2_0 experts)"), when they are the routed-expert
/// values quantized. Calls may come from several threads at once (the drafter's download
/// connections, files hashed two at a time).
pub type Progress<'a> = &'a (dyn Fn(&str, u64, u64) + Sync);

/// The URL of the pinned file `path` of `repository` at `revision`, where it is now: where a signed move sends it, if one does
/// ([`pins::locate`]). What is downloaded is checked against the pins as ever.
pub fn hf_url(repository: &str, revision: &str, path: &str) -> String {
    let at = pins::locate(repository, revision, Some(path));
    format!("https://huggingface.co/{}/resolve/{}/{}", at.repository, at.revision, at.path.as_deref().unwrap_or(path))
}

/// The URL a pinned revision's files are under (each named after it), where they are now: [`hf_url`]'s move of the whole revision.
pub fn hf_base(repository: &str, revision: &str) -> String {
    let at = pins::locate(repository, revision, None);
    format!("https://huggingface.co/{}/resolve/{}/", at.repository, at.revision)
}

/// How long the published set of moves may take to come.
const PINS_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Fetch the published set of download moves ([`pins::URL`]) and keep it at `path` when the release key signed it and its serial
/// is higher than the kept one's: the serial kept, or None when nothing newer was there (none published included). Before
/// [`pins::install`], which takes the set kept for the run.
pub fn refresh_pins(path: &Path) -> Result<Option<u64>, String> {
    refresh_pins_from(&http::agent(PINS_TIMEOUT), pins::URL, path, &pins::PUBLIC_KEY)
}

fn refresh_pins_from(agent: &ureq::Agent, url: &str, path: &Path, key: &[u8; 32]) -> Result<Option<u64>, String> {
    use std::io::Read;
    let response = match agent.get(url).call() {
        Ok(response) => response,
        Err(ureq::Error::StatusCode(404)) => return Ok(None),
        Err(error) => return Err(format!("Straydog pins: {error}")),
    };
    let mut bytes = Vec::new();
    response.into_body().into_reader().take(pins::MOST_BYTES as u64 + 1).read_to_end(&mut bytes)
        .map_err(|exc| format!("Straydog pins: {exc}"))?;
    keep_pins_if_newer(&bytes, path, key)
}

/// Keep `bytes` at `path` when they are a set signed with `key` and newer than the one kept there (written whole, then renamed
/// over it: a reader finds the one or the other).
fn keep_pins_if_newer(bytes: &[u8], path: &Path, key: &[u8; 32]) -> Result<Option<u64>, String> {
    let published = pins::check_signed(bytes, key)?;
    let kept = fs::read(path).ok().and_then(|kept| pins::check_signed(&kept, key).ok()).map_or(0, |kept| kept.serial);
    if published.serial <= kept {
        return Ok(None);
    }
    let failed = |exc: io::Error| format!("{}: {exc}", path.display());
    fs::create_dir_all(path.parent().ok_or("Straydog pins: no folder")?).map_err(failed)?;
    let partial = path.with_extension("signed.part");
    fs::write(&partial, bytes).map_err(failed)?;
    fs::rename(&partial, path).map_err(failed)?;
    Ok(Some(published.serial))
}

/// The optional files of a bundle read on demand that a fetch adds to its shards: DeepSeek-V4.1's
/// DSpark drafter, Muse-Glimmer's DFlash2 GGUF drafter, NemoChonk's MTP GGUF drafter, and vision
/// encoders (a model without one pinned has nothing to add).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Extras {
    pub dspark: bool,
    pub dflash: bool,
    pub mtp: bool,
    pub vision: bool,
    /// An engram table to fetch instead of the bundle's own (its precision: Unsloth's Qwen3.8), into the model's `engram`
    /// directory beside the bundle's, where the model's bundles share it; the bundle's own table shard is then not fetched.
    pub table: Option<String>,
}

impl Extras {
    pub const ALL: Extras = Extras { dspark: true, dflash: true, mtp: true, vision: true, table: None };

    fn includes(&self, kind: bundle::SidecarKind) -> bool {
        match kind {
            bundle::SidecarKind::Dspark => self.dspark,
            bundle::SidecarKind::Dflash => self.dflash,
            bundle::SidecarKind::Mtp => self.mtp,
            bundle::SidecarKind::Mmproj => self.vision,
        }
    }
}

/// The engram table of `precision` a bundle may read instead of its own; none for its own table's precision.
pub fn chosen_table(id: bundle::Id, precision: &str) -> Result<Option<bundle::Table>, String> {
    let tables = bundle::tables(id)?;
    let table = tables.iter().find(|table| table.precision.eq_ignore_ascii_case(precision)).cloned().ok_or_else(|| {
        let offered: Vec<&str> = tables.iter().map(|table| table.precision.as_str()).collect();
        if offered.is_empty() { format!("{id} has no engram table to choose") } else { format!("no {precision} engram table: {}", offered.join(", ")) }
    })?;
    Ok(Some(table).filter(|table| !table.bundled))
}

/// Download (resuming) and authenticate `files` (their pins and plain-HTTP URLs) into `root`, as the
/// pinned bundles are fetched, from a test server: the pinned downloads are HTTPS only.
#[cfg(any(test, feature = "mock"))]
pub fn fetch_files_plain(root: &Path, files: &[(bundle::Asset, String)], progress: Progress) -> Result<(), String> {
    assets::fetch_with(&http::plain(assets::TIMEOUT), root, files, false, true, progress).map_err(|error| error.to_string())
}

/// Download (resuming) and authenticate every pinned file of the bundle into `root`;
/// with `offline`, only authenticate what is there. The shards' verity trees are then built into
/// `data_dir` (by default `.straydog` in `root`): all of a bundle read on demand's, which they
/// authenticate, and the others' that are missing.
pub fn fetch(root: &Path, id: bundle::Id, offline: bool, data_dir: Option<&Path>, progress: Progress) -> Result<(), String> {
    fetch_extras(root, id, offline, data_dir, Extras::ALL, progress)
}

/// [`fetch`], adding of a bundle read on demand's optional files only those `extras` names (those
/// already there are authenticated all the same).
pub fn fetch_extras(root: &Path, id: bundle::Id, offline: bool, data_dir: Option<&Path>, extras: Extras,
                    progress: Progress) -> Result<(), String> {
    let data_dir = data_dir.map_or_else(|| bundle::default_data_dir(root), Path::to_path_buf);
    if id.is_on_demand() {
        let entries = assets::entries(id)?;
        let agent = http::agent(assets::TIMEOUT);
        // When online, if any shard lacks a valid matching verity tree (e.g. after a same-size
        // model update), authenticate existing files so outdated shards are replaced cleanly;
        // when all existing verity trees already match their pins, skip redundant hashing.
        let authenticate_existing = !offline && bundle::verity_files_in(root, id)
            .map(|pins| pins.iter().any(|(path, asset, digest)| {
                path.is_file() && !matches!(
                    straydog_engine::verity::parse_digest(digest),
                    Ok(expected) if straydog_engine::verity::Verifier::open(
                        &bundle::tree_path(&data_dir, asset), asset.bytes, &expected, straydog_engine::verity::BLOCK
                    ).is_ok()
                )
            }))
            .unwrap_or(false);
        assets::fetch_with(&agent, root, &entries, offline, authenticate_existing, progress).map_err(|error| error.to_string())?;
        build_vision(root, id, offline || !extras.vision, progress).map_err(|error| error.to_string())?;
        for kind in bundle::SidecarKind::ALL {
            fetch_sidecar(root, id, kind, offline || !extras.includes(kind), progress).map_err(|error| error.to_string())?;
        }
        return print_trees(root, id, &data_dir, false, progress);
    }
    match extras.table.as_deref().map(|precision| chosen_table(id, precision)).transpose()?.flatten() {
        Some(table) => {
            let shard = bundle::bundle(id)?.shards.last().cloned().ok_or("Straydog bundle without shards")?;
            let entries: Vec<_> = assets::entries(id)?.into_iter().filter(|(asset, _)| *asset != shard).collect();
            let agent = http::agent(assets::TIMEOUT);
            assets::fetch_with(&agent, root, &entries, offline, true, progress).map_err(|error| error.to_string())?;
            let source = bundle::table_source(&table)?;
            let url = hf_url(&source.repository, &source.revision, &source.path);
            let directory = root.parent().unwrap_or(root).join(bundle::ENGRAM_DIRECTORY);
            assets::fetch_with(&agent, &directory, &[(table.asset, url)], offline, true, progress).map_err(|error| error.to_string())?;
        }
        None => fetch_assets(root, id, offline, true, progress)?,
    }
    print_trees(root, id, &data_dir, true, progress)?;
    if extras.vision {
        if let Ok(source) = bundle::qwen_vision_source(id.model) {
            ensure_qwen_vision_with(root, &source, offline, progress, fetch_qwen_vision_source)?;
        }
    }
    Ok(())
}

/// Fetch or build only the vision encoder / projector for an on-demand bundle (DeepSeek-V4.1 or Inkling-2-Mini) and refresh its verity trees.
pub fn fetch_on_demand_vision(root: &Path, id: bundle::Id, offline: bool, data_dir: Option<&Path>, progress: Progress) -> Result<(), String> {
    let data_dir = data_dir.map_or_else(|| bundle::default_data_dir(root), Path::to_path_buf);
    build_vision(root, id, offline, progress).map_err(|error| error.to_string())?;
    fetch_sidecar(root, id, bundle::SidecarKind::Mmproj, offline, progress).map_err(|error| error.to_string())?;
    print_trees(root, id, &data_dir, false, progress)
}

/// Authenticate every pinned file of the bundle in `root` (a bundle read on demand: by
/// building its verity trees into `data_dir`, by default `.straydog` in `root`; another: by
/// hashing, then building the trees missing there).
pub fn verify(root: &Path, id: bundle::Id, data_dir: Option<&Path>, progress: Progress) -> Result<(), String> {
    let data_dir = data_dir.map_or_else(|| bundle::default_data_dir(root), Path::to_path_buf);
    if id.is_on_demand() {
        return print_trees(root, id, &data_dir, false, progress);
    }
    // (a bundle reading one of the model's engram tables instead of its own: that file, in its own directory, for the shard)
    match bundle::table_in(root, id)?.filter(|(table, _)| !table.bundled) {
        Some((table, path)) => {
            let shard = bundle::bundle(id)?.shards.last().cloned().ok_or("Straydog bundle without shards")?;
            let entries: Vec<_> = assets::entries(id)?.into_iter().filter(|(asset, _)| *asset != shard).collect();
            let agent = http::agent(assets::TIMEOUT);
            assets::fetch_with(&agent, root, &entries, true, true, progress).map_err(|error| error.to_string())?;
            let directory = path.parent().ok_or("Straydog engram table without a directory")?;
            assets::fetch_with(&agent, directory, &[(table.asset, String::new())], true, true, progress).map_err(|error| error.to_string())?;
        }
        None => fetch_assets(root, id, true, true, progress)?,
    }
    print_trees(root, id, &data_dir, true, progress)
}

/// Build the verity trees of the bundle's shards that `data_dir` lacks (a server's first
/// start): each kept only when its digest is the pinned one. A tree there already is checked
/// against its pin whenever it is opened, and each block it covers whenever it is used.
pub fn ensure_trees(root: &Path, id: bundle::Id, data_dir: &Path, progress: Progress) -> Result<Vec<String>, String> {
    build_trees(root, id, data_dir, true, progress).map_err(|error| error.to_string())
}

/// The marks of the files a worker read through and checked against their pins, as it found them ([`straydog_engine::verity::file_stamp`]), kept
/// beside their trees where each file is still as it found it: the next start reads it unhashed. A mark is written only so, and when a tree is
/// built; never at an ordinary start. The names of those marked.
pub fn keep_stamps(root: &Path, id: bundle::Id, data_dir: &Path, verified: &[(String, String)]) -> Vec<String> {
    let Ok(files) = bundle::verity_files_in(root, id) else { return Vec::new() };
    verified.iter().filter_map(|(name, stamp)| {
        let (path, asset, _) = files.iter().find(|(_, asset, _)| asset.name == *name)?;
        let now = fs::File::open(path).ok().and_then(|file| straydog_engine::verity::file_stamp(&file))?;
        // (changed since the worker read it, it is not marked: the next start reads it through again)
        (now == *stamp).then_some(())?;
        straydog_engine::verity::keep_stamp(&bundle::tree_path(data_dir, asset), stamp).ok()?;
        Some(name.clone())
    }).collect()
}

/// No mark for this file (one a worker found unlike its pin): the next start reads it through and checks it.
pub fn forget_stamp(root: &Path, id: bundle::Id, data_dir: &Path, name: &str) {
    if let Ok(files) = bundle::verity_files_in(root, id) {
        if let Some((_, asset, _)) = files.iter().find(|(_, asset, _)| asset.name == name) {
            straydog_engine::verity::forget_stamp(&bundle::tree_path(data_dir, asset));
        }
    }
}

/// A directory trees are about to be written into: made if missing, and found writable, or an
/// error naming the fix.
fn writable(directory: &Path) -> io::Result<()> {
    let probe = directory.join(".straydog-write-test");
    let tried = fs::create_dir_all(directory).and_then(|()| fs::write(&probe, b"")).and_then(|()| fs::remove_file(&probe));
    tried.map_err(|error| {
        io::Error::new(error.kind(), format!("cannot write verity trees into {} ({error}): give --data-dir DIR, a directory \
                                              Straydog may write, to keep them there", directory.display()))
    })
}

/// The verity trees of a bundle's shards (straydog_engine::verity), built from the files into
/// `data_dir/verity` (all of them, or with `missing_only` those not there yet) and kept only
/// when their digests are the pinned ones. That authenticates the files: every block hashes
/// into the pinned root. Nothing but `data_dir` is written (by default in the model directory).
fn build_trees(root: &Path, id: bundle::Id, data_dir: &Path, missing_only: bool, progress: Progress) -> io::Result<Vec<String>> {
    let mut pins = bundle::verity_files_in(root, id).map_err(invalid)?;
    if missing_only {
        pins.retain(|(_, asset, digest)| {
            let tree = bundle::tree_path(data_dir, asset);
            !matches!(
                straydog_engine::verity::parse_digest(digest),
                Ok(expected) if straydog_engine::verity::Verifier::open(&tree, asset.bytes, &expected, straydog_engine::verity::BLOCK).is_ok()
            )
        });
    }
    let mut names = Vec::new();
    if pins.is_empty() {
        return Ok(names);
    }
    writable(&data_dir.join("verity"))?;
    for (path, asset, digest) in &pins {
        if fs::metadata(path).map_err(at(path))?.len() != asset.bytes {
            return Err(invalid(format!("size mismatch: {} (run `straydog fetch` or `straydog setup` to update the model)", asset.name)));
        }
        let file = fs::File::open(path).map_err(at(path))?;
        let tree = bundle::tree_path(data_dir, asset);
        let partial = partial_path(&tree);
        // (the file as it was when it was read: its mark is kept with the tree only if nothing changed it while the tree was built)
        let before = straydog_engine::verity::file_stamp(&file);
        let label = format!("building the verity tree of {}", asset.name);
        let done = AtomicU64::new(0);
        progress(&label, 0, asset.bytes);
        let count = |bytes: u64| progress(&label, done.fetch_add(bytes, Ordering::Relaxed) + bytes, asset.bytes);
        let built = straydog_engine::verity::build(&file, &partial, &count).map_err(at(path))?;
        let built: String = built.iter().map(|byte| format!("{byte:02x}")).collect();
        if built != *digest {
            fs::remove_file(&partial).map_err(at(&partial))?;
            straydog_engine::verity::forget_stamp(&tree);
            return Err(invalid(format!("verity digest mismatch: {}", asset.name)));
        }
        fs::rename(&partial, &tree).map_err(at(&tree))?;
        match (before, straydog_engine::verity::file_stamp(&file)) {
            (Some(before), Some(after)) if before == after => straydog_engine::verity::keep_stamp(&tree, &after).map_err(at(&tree))?,
            _ => straydog_engine::verity::forget_stamp(&tree),
        }
        names.push(asset.name.clone());
    }
    Ok(names)
}

/// [`build_trees`] for a provisioning command: each file authenticated by its new tree is
/// printed as verified.
fn print_trees(root: &Path, id: bundle::Id, data_dir: &Path, missing_only: bool, progress: Progress) -> Result<(), String> {
    for name in build_trees(root, id, data_dir, missing_only, progress).map_err(|error| error.to_string())? {
        println!("verified {name}");
    }
    Ok(())
}

/// [`fetch`], where files already present are authenticated only when `authenticate_existing`:
/// sizes are always checked, but a caller that starts the server right after may leave the
/// hashing to the worker, which authenticates every file before using it. Downloads are
/// always authenticated.
pub fn fetch_assets(root: &Path, id: bundle::Id, offline: bool, authenticate_existing: bool,
                    progress: Progress) -> Result<(), String> {
    let entries = assets::entries(id)?;
    let agent = http::agent(assets::TIMEOUT);
    assets::fetch_with(&agent, root, &entries, offline, authenticate_existing, progress).map_err(|error| error.to_string())
}

/// Build the pinned MTP drafter GGUF in `root` from the authenticated official tensors; its path.
///
/// A drafter already there is authenticated and kept (or removed when it does not match its
/// pin). The official BF16 tensors are fetched into `root` unless an earlier build kept them;
/// `keep_source` keeps them for the next build.
pub fn fetch_drafter(root: &Path, keep_source: bool, progress: Progress) -> Result<PathBuf, String> {
    build_drafter(root, keep_source, progress).map_err(|error| error.to_string())
}

/// Download (or reuse) the DFlash2 drafter of the bundle's `model` (Qwen3.8-Flash-Next's or Qwen4-35B-A3B's)
/// into `root` and build its deterministic Q8_0 GGUF (`straydog_engine::dflash2::Drafter::file_name`).
pub fn fetch_dflash(root: &Path, model: &str, keep_source: bool, progress: Progress) -> Result<PathBuf, String> {
    let drafter = straydog_engine::dflash2::for_model(model).ok_or_else(|| format!("{model} has no DFlash2 drafter"))?;
    dflash2::fetch(drafter, root, keep_source, progress).map_err(|error| error.to_string())
}

fn build_drafter(root: &Path, keep_source: bool, progress: Progress) -> io::Result<PathBuf> {
    let drafter = bundle::drafter_source().map_err(invalid)?;
    fs::create_dir_all(root).map_err(at(root))?;
    let target = root.join(&drafter.asset.name);
    let label = format!("authenticating {}", drafter.asset.name);
    if target.is_file() {
        match assets::verify_file(&target, &drafter.asset, &label, progress) {
            Ok(()) => return Ok(target),
            Err(error) if error.kind() == io::ErrorKind::InvalidData => fs::remove_file(&target).map_err(at(&target))?,
            Err(error) => return Err(error),
        }
    }
    let source = root.join(mtp::SOURCE_FILE);
    if !source.is_file() {
        let stage = "downloading the official MTP tensors";
        let total = drafter.tensors.iter().map(|tensor| tensor.bytes).sum();
        let done = AtomicU64::new(0);
        progress(stage, 0, total);
        let count = |bytes: u64| progress(stage, done.fetch_add(bytes, Ordering::Relaxed) + bytes, total);
        let base = hf_base(&drafter.repository, &drafter.revision);
        let agent = http::agent(mtp::TIMEOUT);
        mtp::fetch_source(&agent, &base, &drafter.tensors, &source, mtp::PIECE, &count)?;
    }
    let stage = "building the drafter (Q2_0 experts)";
    mtp::convert(&source, &target, &drafter.revision, mtp::EXPERT_GROUP, &|done, total| progress(stage, done, total))?;
    assets::verify_file(&target, &drafter.asset, &label, progress)?;
    if !keep_source {
        fs::remove_file(&source).map_err(at(&source))?;
    }
    Ok(target)
}

/// Download a `qwen4exp` model's vision encoder and projector into `root` (a model's directory or the one above it: it serves every
/// quantization), authenticated before it is published; one there already is authenticated. With `offline`, only that;
/// none there is left missing (the model then reads no images). Its path when there.
pub fn fetch_qwen_vision(root: &Path, model: &str, offline: bool, progress: Progress) -> Result<Option<PathBuf>, String> {
    let source = bundle::qwen_vision_source(model)?;
    let target = root.join(&source.asset.name);
    if offline && !target.is_file() {
        return Ok(None);
    }
    fetch_qwen_vision_source(root, &source, offline, progress)?;
    Ok(Some(target))
}

/// Outcome of checking a directory for a pinned Qwen vision projector file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QwenVisionState {
    /// File exists and matches the pinned size and SHA-256.
    Valid(PathBuf),
    /// File exists at the expected path, but does not match the pinned size or SHA-256.
    Invalid(PathBuf),
    /// File is not present in the directory.
    Missing,
}

/// Check whether `directory` already holds an authenticated copy of `model`'s pinned Qwen vision projector
/// (non-destructive: distinguishes missing vs present-but-mismatched so callers can repair a corrupt file in `root`).
pub fn existing_qwen_vision(directory: &Path, model: &str, progress: Progress) -> Result<QwenVisionState, String> {
    let source = bundle::qwen_vision_source(model)?;
    let path = directory.join(&source.asset.name);
    if !path.is_file() {
        return Ok(QwenVisionState::Missing);
    }
    let label = format!("authenticating {}", source.asset.name);
    if assets::verify_file(&path, &source.asset, &label, progress).is_ok() {
        Ok(QwenVisionState::Valid(path))
    } else {
        Ok(QwenVisionState::Invalid(path))
    }
}

/// Repair a mismatched Qwen vision projector inside `root` by fetching and authenticating the pinned
/// file into a temporary directory, backing up the existing mismatched file (never overwriting an
/// existing `.bak`), and atomically replacing `root/<name>`.
pub fn repair_qwen_vision(root: &Path, model: &str, offline: bool, progress: Progress) -> Result<PathBuf, String> {
    let source = bundle::qwen_vision_source(model)?;
    repair_qwen_vision_with(root, &source, offline, progress, fetch_qwen_vision_source)
}

fn backup_path_for(target: &Path) -> PathBuf {
    let base = format!("{}.bak", target.display());
    let first = PathBuf::from(&base);
    if !first.exists() {
        return first;
    }
    for n in 1u32.. {
        let candidate = PathBuf::from(format!("{base}.{n}"));
        if !candidate.exists() {
            return candidate;
        }
    }
    unreachable!()
}

fn repair_qwen_vision_with<F>(
    root: &Path,
    source: &bundle::Source,
    offline: bool,
    progress: Progress,
    mut fetch_into: F,
) -> Result<PathBuf, String>
where
    F: FnMut(&Path, &bundle::Source, bool, Progress) -> Result<(), String>,
{
    let target = root.join(&source.asset.name);
    if offline {
        return Err(format!(
            "{} does not match the pinned vision encoder and cannot be repaired while offline (remove or replace it)",
            target.display()
        ));
    }
    let stage = root.join(format!(".straydog-vision-repair-{}", std::process::id()));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(&stage).map_err(|e| format!("{}: {e}", stage.display()))?;
    let res = (|| -> Result<PathBuf, String> {
        fetch_into(&stage, source, false, progress)?;
        let staged = stage.join(&source.asset.name);
        let label = format!("authenticating {}", source.asset.name);
        assets::verify_file(&staged, &source.asset, &label, progress)
            .map_err(|e| format!("{}: {e}", staged.display()))?;
        if target.exists() {
            let backup = backup_path_for(&target);
            fs::rename(&target, &backup)
                .map_err(|e| format!("failed to back up {} to {}: {e}", target.display(), backup.display()))?;
            eprintln!("Straydog notice: backed up mismatched {} to {}", target.display(), backup.display());
        }
        if let Err(err) = fs::rename(&staged, &target) {
            return Err(format!("failed to install repaired {}: {err}", target.display()));
        }
        Ok(target)
    })();
    let _ = fs::remove_dir_all(&stage);
    res
}

fn fetch_qwen_vision_source(directory: &Path, source: &bundle::Source, offline: bool, progress: Progress) -> Result<(), String> {
    let url = hf_url(&source.repository, &source.revision, &source.path);
    assets::fetch_with(&http::agent(assets::TIMEOUT), directory, &[(source.asset.clone(), url)], offline, true, progress)
        .map_err(|error| error.to_string())
}

fn resolve_dir(root: &Path) -> PathBuf {
    fs::canonicalize(root).unwrap_or_else(|_| {
        if root.is_absolute() {
            root.to_path_buf()
        } else {
            std::env::current_dir().map_or_else(|_| root.to_path_buf(), |cwd| cwd.join(root))
        }
    })
}

/// Ensure a `qwen4exp` model's pinned vision projector is available for a bundle in `root`,
/// matching the server's `qwen_vision_in` search order (`root` first, then `root.parent()`).
///
/// - If `root/<name>` exists, authenticate it via `fetch_into` (mismatch is a hard error).
/// - Else if `parent/<name>` exists and matches size + SHA-256, reuse it without re-downloading.
///   An unrelated/mismatched file in `parent` is ignored (never fails the bundle fetch) and, when
///   online, the pinned projector is fetched into `root`; when offline, a warning is printed because
///   the server's auto-discovery would otherwise pick up that parent file.
/// - Else fetch into `root` when online, or return `Ok(None)` when offline.
fn ensure_qwen_vision_with<F>(
    root: &Path,
    source: &bundle::Source,
    offline: bool,
    progress: Progress,
    mut fetch_into: F,
) -> Result<Option<PathBuf>, String>
where
    F: FnMut(&Path, &bundle::Source, bool, Progress) -> Result<(), String>,
{
    let dir = resolve_dir(root);
    let in_root = dir.join(&source.asset.name);
    if in_root.is_file() {
        fetch_into(&dir, source, offline, progress)?;
        return Ok(Some(in_root));
    }
    if let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty()) {
        let in_parent = parent.join(&source.asset.name);
        if in_parent.is_file() {
            let label = format!("authenticating {}", source.asset.name);
            if assets::verify_file(&in_parent, &source.asset, &label, progress).is_ok() {
                println!("verified {}", in_parent.display());
                return Ok(Some(in_parent));
            }
            if offline {
                eprintln!(
                    "Straydog warning: {} does not match the pinned vision encoder while offline (remove or replace it before starting the server, as auto-discovery checks that path)",
                    in_parent.display()
                );
                return Ok(None);
            }
        }
    }
    if offline {
        return Ok(None);
    }
    fetch_into(&dir, source, false, progress)?;
    Ok(Some(in_root))
}

/// Build DeepSeek-V4.1's vision encoder file in `root` from the authenticated official tensors,
/// when the quantization's model has one pinned and it is not there yet; with `offline`, leave it
/// missing (the model then reads no images). Its verity tree then authenticates it.
fn build_vision(root: &Path, id: bundle::Id, offline: bool, progress: Progress) -> io::Result<()> {
    let Some(source_pins) = bundle::vision_source(id).map_err(invalid)? else { return Ok(()) };
    let target = root.join(&source_pins.asset.name);
    if offline || target.is_file() {
        return Ok(());
    }
    let source = root.join(vision::SOURCE_FILE);
    if !source.is_file() {
        let stage = "downloading the official vision tensors";
        let total = source_pins.tensors.iter().map(|tensor| tensor.bytes).sum();
        let done = AtomicU64::new(0);
        progress(stage, 0, total);
        let count = |bytes: u64| progress(stage, done.fetch_add(bytes, Ordering::Relaxed) + bytes, total);
        let base = hf_base(&source_pins.repository, &source_pins.revision);
        let agent = http::agent(mtp::TIMEOUT);
        mtp::fetch_source(&agent, &base, &source_pins.tensors, &source, mtp::PIECE, &count)?;
    }
    vision::convert(&source, &target, &source_pins.revision)?;
    let label = format!("authenticating {}", source_pins.asset.name);
    if let Err(error) = assets::verify_file(&target, &source_pins.asset, &label, progress) {
        fs::remove_file(&target).map_err(at(&target))?;
        return Err(error);
    }
    fs::remove_file(&source).map_err(at(&source))
}

/// Where a prebuilt GGUF sidecar is downloaded from, with its pin.
fn sidecar_entry(source: &bundle::SidecarSource) -> (bundle::Asset, String) {
    (source.asset.clone(), hf_url(&source.repository, &source.revision, &source.path))
}

/// Download a prebuilt GGUF sidecar (DSpark, DFlash2 GGUF, MTP GGUF, or vision mmproj) into
/// `root/<kind.directory()>` when pinned for `id` and not yet present in any of its search
/// directories; with `offline`, leave it missing. Authenticated by SHA-256 before publishing;
/// its verity tree then authenticates it on every subsequent start.
fn fetch_sidecar(root: &Path, id: bundle::Id, kind: bundle::SidecarKind, offline: bool, progress: Progress) -> io::Result<()> {
    let Some(source) = bundle::sidecar_source(id, kind).map_err(invalid)? else { return Ok(()) };
    if offline || bundle::sidecar_in(root, id, kind).map_err(invalid)?.is_some() {
        return Ok(());
    }
    let agent = http::agent(assets::TIMEOUT);
    assets::fetch_with(&agent, &root.join(source.directory()), &[sidecar_entry(&source)], false, false, progress)
}

/// A file or an answer that is not what it must be (the reference's ValueError), as opposed
/// to an I/O error: callers that try the next candidate tell them apart by this kind.
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// An I/O error naming the path it concerns.
fn at(path: &Path) -> impl FnOnce(io::Error) -> io::Error + '_ {
    move |error| io::Error::new(error.kind(), format!("{}: {error}", path.display()))
}

/// Where a file is written until it is complete, then renamed to `target`.
fn partial_path(target: &Path) -> PathBuf {
    let mut name = target.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    target.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::Scratch;

    fn quiet(_stage: &str, _done: u64, _total: u64) {}

    /// DSpark's drafter is fetched from Unsloth's repository at its pinned revision into the model's
    /// `dspark` directory, and only when the model has one pinned, it is not there already (in either
    /// directory) and the fetch is not offline.
    #[test]
    fn the_dspark_drafter_is_fetched_from_its_pinned_revision_and_only_when_missing() {
        let source = bundle::dspark_source(bundle::Id::find(Some(bundle::DEEPSEEK), None, "IQ2_XS").unwrap()).unwrap().expect("a pinned DSpark");
        let (asset, url) = sidecar_entry(&source);
        assert_eq!(asset, source.asset);
        assert_eq!(url, "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/resolve/60ad3651641b5c97679c807e064ab1d7a3ca1455/\
                         dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf");
        let scratch = Scratch::new("dspark");
        let root = scratch.path().join("GSQ-RCO-IQ2_XS");
        fs::create_dir_all(&root).unwrap();
        // (no request is made in any of these)
        fetch_sidecar(&root, bundle::Id::find(Some(bundle::DEEPSEEK), None, "IQ2_XS").unwrap(), bundle::SidecarKind::Dspark, true, &quiet).unwrap();
        // (Qwen3.8 has no DSpark drafter pinned; every DeepSeek-V4.1 bundle has, Unsloth's UD-IQ2_XXS too)
        fetch_sidecar(&root, bundle::Id::find(Some(bundle::MODEL), None, "UD-IQ1_S").unwrap(), bundle::SidecarKind::Dspark, false, &quiet).unwrap();
        assert!(!root.join("dspark").exists() && !scratch.path().join("dspark").exists());
        fs::create_dir_all(scratch.path().join("dspark")).unwrap();
        fs::write(scratch.path().join("dspark").join(&asset.name), b"").unwrap();
        fetch_sidecar(&root, bundle::Id::find(Some(bundle::DEEPSEEK), None, "IQ2_XS").unwrap(), bundle::SidecarKind::Dspark, false, &quiet).unwrap();
        assert!(!root.join("dspark").exists());
    }

    #[test]
    fn the_nemochonk_mtp_drafter_is_fetched_from_its_pinned_revision_and_only_when_missing() {
        let id = bundle::Id { model: bundle::NEMOCHONK, provider: bundle::UNSLOTH, quant: "UD-Q4_K_XL" };
        let source = bundle::mtp_gguf_source(id).unwrap().expect("pinned NemoChonk MTP");
        assert_eq!(source.asset.name, "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf");
        assert_eq!(
            hf_url(&source.repository, &source.revision, &source.path),
            "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/\
             mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
        );
        let scratch = Scratch::new("nemo-mtp");
        let root = scratch.path().join("UD-Q4_K_XL");
        fs::create_dir_all(&root).unwrap();
        // Offline leaves it missing without making any HTTP request.
        fetch_sidecar(&root, id, bundle::SidecarKind::Mtp, true, &quiet).unwrap();
        assert!(!root.join("mtp").exists());
        // Already present beside the bundle in `../mtp` makes fetch_sidecar a no-op.
        fs::create_dir_all(scratch.path().join("mtp")).unwrap();
        fs::write(scratch.path().join("mtp").join(&source.asset.name), b"").unwrap();
        fetch_sidecar(&root, id, bundle::SidecarKind::Mtp, false, &quiet).unwrap();
        assert!(!root.join("mtp").exists());
    }
}

#[cfg(test)]
mod pins_tests {
    use super::*;
    use crate::mock::{reply, Scratch, Server};
    use ring::signature::{Ed25519KeyPair, KeyPair};

    fn signed(pair: &Ed25519KeyPair, serial: u64) -> Vec<u8> {
        let body = serde_json::to_vec(&serde_json::json!({"schema": 1, "serial": serial, "moves": [
            {"repository": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "742bc191ff171a5678cc369d5d82436612426e23",
             "to_revision": "85a51187d937d87d799be9a10fa30732ee31432c"}]})).unwrap();
        let mut bytes = pair.sign(&body).as_ref().to_vec();
        bytes.extend(body);
        bytes
    }

    /// Decides: a published set is kept only when the release key signed it and it is newer than the kept one; none published yet
    /// is no failure, and a set another key signed is refused and leaves the kept one as it was.
    #[test]
    fn a_published_set_is_kept_only_when_signed_and_newer() {
        let document = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let pair = Ed25519KeyPair::from_pkcs8(document.as_ref()).unwrap();
        let key: [u8; 32] = pair.public_key().as_ref().try_into().unwrap();
        let other = Ed25519KeyPair::from_pkcs8(Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap().as_ref()).unwrap();
        let scratch = Scratch::new("pins");
        let path = scratch.path().join("data").join(pins::FILE_NAME);
        let agent = http::plain(PINS_TIMEOUT);
        let serve = |bytes: Vec<u8>| Server::start(move |_| reply(200, &[], &bytes));
        let missing = Server::start(|_| reply(404, &[], b"Entry not found"));
        assert_eq!(refresh_pins_from(&agent, &missing.url, &path, &key), Ok(None));
        assert!(!path.exists());
        let first = serve(signed(&pair, 2));
        assert_eq!(refresh_pins_from(&agent, &first.url, &path, &key), Ok(Some(2)));
        assert_eq!(pins::check_signed(&fs::read(&path).unwrap(), &key).unwrap().serial, 2);
        let older = serve(signed(&pair, 1));
        assert_eq!(refresh_pins_from(&agent, &older.url, &path, &key), Ok(None));
        let forged = serve(signed(&other, 7));
        assert!(refresh_pins_from(&agent, &forged.url, &path, &key).unwrap_err().contains("signature"));
        assert_eq!(pins::check_signed(&fs::read(&path).unwrap(), &key).unwrap().serial, 2);
        let newer = serve(signed(&pair, 3));
        assert_eq!(refresh_pins_from(&agent, &newer.url, &path, &key), Ok(Some(3)));
        assert!(!path.with_extension("signed.part").exists());
    }

    /// With no set kept, every URL is the release's own: the moves change nothing until one is installed.
    #[test]
    fn without_a_kept_set_every_url_is_the_release_s() {
        assert_eq!(hf_url("unsloth/Qwen4-35B-A3B-GGUF", "85a51187d937d87d799be9a10fa30732ee31432c", "mmproj-BF16.gguf"),
                   "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf");
        assert_eq!(hf_base("Qwen/Qwen3.8-Flash-Next", "de4b8e4d43b917e7706784d8bb445c9af86a3540"),
                   "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d43b917e7706784d8bb445c9af86a3540/");
    }

    /// Decides: `ensure_qwen_vision_with` follows the server's `root` -> `parent` -> fetch-into-`root`
    /// priority, reuses a matching shared projector in `parent`, ignores an unrelated/mismatched
    /// `parent` file without failing the bundle fetch, respects `offline`, and handles relative paths.
    #[test]
    fn qwen_vision_auto_fetch_respects_priority_parent_mismatch_and_offline() {
        use sha2::{Digest, Sha256};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let payload = b"authentic-qwen4-mmproj-bytes";
        let sha256 = format!("{:x}", Sha256::digest(payload));
        let source = bundle::Source {
            asset: bundle::Asset {
                name: "mmproj-BF16.gguf".into(),
                bytes: payload.len() as u64,
                sha256,
            },
            repository: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            revision: "0000000000000000000000000000000000000000".into(),
            path: "mmproj-BF16.gguf".into(),
        };
        let nop = |_: &str, _: u64, _: u64| {};

        // 1. Offline with no files -> Ok(None), 0 fetches.
        let s1 = Scratch::new("qwen-vis-1");
        let root1 = s1.path().join("bundle");
        fs::create_dir_all(&root1).unwrap();
        let calls = AtomicUsize::new(0);
        let got = ensure_qwen_vision_with(&root1, &source, true, &nop, |_, _, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(got, None);
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // 2. Parent holds matching projector -> reused without fetching into root.
        let parent_file = s1.path().join("mmproj-BF16.gguf");
        fs::write(&parent_file, payload).unwrap();
        let got = ensure_qwen_vision_with(&root1, &source, false, &nop, |_, _, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.unwrap(), fs::canonicalize(&parent_file).unwrap());
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // 3. Parent holds mismatched file -> ignored (no hard error), online fetches into root.
        fs::write(&parent_file, b"unrelated-model-mmproj").unwrap();
        let got = ensure_qwen_vision_with(&root1, &source, false, &nop, |dir, src, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            fs::write(dir.join(&src.asset.name), payload).unwrap();
            Ok(())
        })
        .unwrap();
        assert_eq!(got.unwrap(), fs::canonicalize(&root1).unwrap().join("mmproj-BF16.gguf"));
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        // 4. Both root and parent exist -> root wins (same order as qwen_vision_in), verified via fetch_into.
        fs::write(&parent_file, payload).unwrap();
        let got = ensure_qwen_vision_with(&root1, &source, false, &nop, |dir, src, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            assert_eq!(dir, fs::canonicalize(&root1).unwrap());
            assert_eq!(fs::read(dir.join(&src.asset.name)).unwrap(), payload);
            Ok(())
        })
        .unwrap();
        assert_eq!(got.unwrap(), fs::canonicalize(&root1).unwrap().join("mmproj-BF16.gguf"));
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        // 5. Offline with mismatched parent and no root -> Ok(None) (does not fail offline fetch).
        fs::remove_file(root1.join("mmproj-BF16.gguf")).unwrap();
        fs::write(&parent_file, b"wrong-bytes").unwrap();
        let got = ensure_qwen_vision_with(&root1, &source, true, &nop, |_, _, _, _| {
            calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
        assert_eq!(got, None);
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        // 6. Relative path root -> resolve_dir yields non-empty parent.
        let rel = Path::new("nonexistent-relative-qwen-bundle-dir");
        let resolved = resolve_dir(rel);
        assert!(resolved.is_absolute());
        assert!(resolved.parent().is_some_and(|p| !p.as_os_str().is_empty()));

        // 7. existing_qwen_vision distinguishes Missing vs Invalid (corrupt file in root).
        let probe_dir = s1.path().join("probe-existing");
        fs::create_dir_all(&probe_dir).unwrap();
        assert_eq!(existing_qwen_vision(&probe_dir, bundle::QWEN4, &nop).unwrap(), QwenVisionState::Missing);
        let corrupt = probe_dir.join("mmproj-BF16.gguf");
        fs::write(&corrupt, b"corrupt-mmproj").unwrap();
        assert_eq!(existing_qwen_vision(&probe_dir, bundle::QWEN4, &nop).unwrap(), QwenVisionState::Invalid(corrupt.clone()));

        // 8. repair_qwen_vision_with refuses offline without touching the existing file, and when online
        //    stages + verifies the new file, backs up the mismatched original, and replaces atomically.
        assert!(repair_qwen_vision_with(&probe_dir, &source, true, &nop, |_, _, _, _| Ok(())).is_err());
        assert_eq!(fs::read(&corrupt).unwrap(), b"corrupt-mmproj");

        // A failed online fetch leaves the existing file untouched and cleans up the staging directory.
        assert!(repair_qwen_vision_with(&probe_dir, &source, false, &nop, |_, _, _, _| Err("network down".into())).is_err());
        assert_eq!(fs::read(&corrupt).unwrap(), b"corrupt-mmproj");
        assert!(!probe_dir.join("mmproj-BF16.gguf.bak").exists());

        // Successful online fetch verifies, backs up mismatched original to .bak, and installs pinned payload.
        let installed = repair_qwen_vision_with(&probe_dir, &source, false, &nop, |dir, src, _, _| {
            fs::write(dir.join(&src.asset.name), payload).map_err(|e| e.to_string())
        })
        .unwrap();
        assert_eq!(installed, corrupt);
        assert_eq!(fs::read(&corrupt).unwrap(), payload);
        assert_eq!(fs::read(probe_dir.join("mmproj-BF16.gguf.bak")).unwrap(), b"corrupt-mmproj");
    }
}

#[cfg(test)]
mod mark_tests {
    use std::fs::File;
    use straydog_engine::verity::{build, file_stamp, forget_stamp, keep_stamp, marked_as_checked};

    /// Decides: a start reads a file unhashed only as it was when it was last read through and checked (its mark kept beside its tree). An ordinary
    /// restart finds its mark. Its bytes replaced by others of the same size, by a copy that keeps the file's times (as `robocopy /COPY:DAT` and a
    /// restore from a backup do), it does not, and the check refuses the bytes. Its permissions changed (as the grant to the worker's profile changes
    /// them after the tree was built), it does not once, and does again once it is checked and marked again.
    #[test]
    fn a_file_is_read_unhashed_only_as_it_was_marked() {
        let dir = std::env::temp_dir().join(format!("straydog-marks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (path, other, tree) = (dir.join("shard.gguf"), dir.join("other.gguf"), dir.join("shard.gguf.verity"));
        let size = (2 << 20) + 77;
        std::fs::write(&path, (0..size).map(|at| (at * 31 % 251) as u8).collect::<Vec<u8>>()).unwrap();
        let digest = build(&File::open(&path).unwrap(), &tree, &|_| {}).unwrap();
        keep_stamp(&tree, &file_stamp(&File::open(&path).unwrap()).unwrap()).unwrap();
        assert!(marked_as_checked(&File::open(&path).unwrap(), &tree), "an ordinary restart reads it unhashed");
        assert!(marked_as_checked(&File::open(&path).unwrap(), &tree), "and the next");
        // (other bytes of the same size, copied over it with its own write time kept)
        let written = std::fs::metadata(&path).unwrap().modified().unwrap();
        std::fs::write(&other, (0..size).map(|at| (at * 37 % 241) as u8).collect::<Vec<u8>>()).unwrap();
        std::fs::File::options().write(true).open(&other).unwrap().set_modified(written).unwrap();
        std::fs::copy(&other, &path).unwrap();
        // (a copy that keeps the write time: Windows' copy does, Linux's does not, so it is put back here on both)
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(written).unwrap();
        let now = std::fs::metadata(&path).unwrap();
        assert_eq!((now.len(), now.modified().unwrap()), (size as u64, written), "the same size and write time as before");
        assert!(!marked_as_checked(&File::open(&path).unwrap(), &tree), "read through and checked, not unhashed");
        let again = dir.join("again.verity");
        assert_ne!(build(&File::open(&path).unwrap(), &again, &|_| {}).unwrap(), digest, "and the check refuses its bytes");
        // (the file as it was, checked and marked: read unhashed again)
        std::fs::write(&path, (0..size).map(|at| (at * 31 % 251) as u8).collect::<Vec<u8>>()).unwrap();
        keep_stamp(&tree, &file_stamp(&File::open(&path).unwrap()).unwrap()).unwrap();
        assert!(marked_as_checked(&File::open(&path).unwrap(), &tree));
        // (its permissions changed, as a grant does)
        #[cfg(windows)]
        {
            let granted = std::process::Command::new("icacls").arg(&path).args(["/grant", "*S-1-15-2-1:(R)"]).output().unwrap();
            assert!(granted.status.success(), "{}", String::from_utf8_lossy(&granted.stdout));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640)).unwrap();
        }
        assert!(!marked_as_checked(&File::open(&path).unwrap(), &tree), "once read through after its permissions changed");
        keep_stamp(&tree, &file_stamp(&File::open(&path).unwrap()).unwrap()).unwrap();
        assert!(marked_as_checked(&File::open(&path).unwrap(), &tree), "then unhashed, as before");
        forget_stamp(&tree);
        assert!(!marked_as_checked(&File::open(&path).unwrap(), &tree), "no mark, no unhashed read");
        // A stale verity tree (built from different bytes or size) is rejected by Verifier::open,
        // which causes build_trees(..., missing_only: true) to rebuild it.
        let stale_path = dir.join("stale.gguf");
        std::fs::write(&stale_path, vec![0xABu8; 8192]).unwrap();
        let stale_digest = build(&File::open(&stale_path).unwrap(), &tree, &|_| {}).unwrap();
        assert_ne!(stale_digest, digest);
        assert!(straydog_engine::verity::Verifier::open(&tree, size as u64, &digest, straydog_engine::verity::BLOCK).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
