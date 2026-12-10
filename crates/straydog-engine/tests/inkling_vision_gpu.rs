//! Inkling-2-Mini's vision tower on the GPU against transformers' own (5.27.0, `Inkling2VisionModel`, F32 on the checkpoint's BF16
//! weights) for the same images: STRAYDOG_INKLING_MMPROJ (the directory holding the pinned mmproj-F16.gguf) and
//! STRAYDOG_INKLING_VISION_REF (a directory of NAME.png and the reference's rows for it, NAME.features.f32, [tokens][2304] F32).
//! The tree the file is read through is built into a directory of the test's own.

mod common;

use straydog_engine::bundle;
use straydog_engine::gpu::Backend;
use straydog_engine::inkling_vision::{self, ROW};
use straydog_engine::pinned::Pinned;
use straydog_engine::vision;

fn projector() -> Option<(std::path::PathBuf, bundle::MmprojSource)> {
    let directory = std::path::PathBuf::from(common::model_env("STRAYDOG_INKLING_MMPROJ", "the directory of Inkling-2-Mini's mmproj-F16.gguf")?);
    let id = bundle::Id::find(Some(bundle::INKLING), None, "UD-Q4_K_XL").unwrap();
    let source = bundle::mmproj_source(id).unwrap().expect("a pinned projector");
    Some((directory, source))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The projector's pins (bytes, SHA-256, fs-verity digest) for its manifest, printed:
/// STRAYDOG_INKLING_MMPROJ=<dir> cargo test --release -p straydog-engine --features hip --test inkling_vision_gpu pins -- --ignored --nocapture
#[test]
#[ignore]
fn pins_of_the_projector() {
    let Some((directory, source)) = projector() else { return };
    let path = directory.join(&source.asset.name);
    let bytes = std::fs::metadata(&path).unwrap().len();
    let sha = straydog_engine::digest::file_sha256(&std::fs::File::open(&path).unwrap(), &|_| {}).unwrap();
    let data = std::env::temp_dir().join(format!("straydog-mmproj-pins-{}", std::process::id()));
    let tree = bundle::tree_path(&data, &source.asset);
    std::fs::create_dir_all(tree.parent().unwrap()).unwrap();
    let digest = straydog_engine::verity::build(&std::fs::File::open(&path).unwrap(), &tree, &|_| {}).unwrap();
    std::fs::remove_dir_all(&data).unwrap();
    println!("\"bytes\": {bytes}, \"sha256\": \"{sha}\", \"verity\": \"{}\"", hex(&digest));
    println!("device bytes for the largest image: {}", inkling_vision::Encoder::device_bytes().unwrap());
}

/// Decides: the device's tower gives transformers' rows for a 1280x800 screenshot (640 tokens) and a 333x217 image with transparency
/// (54 tokens, padded): every row's cosine with the reference's at least 0.9995 and no value off by more than 0.03 (FP16 products where
/// the reference is F32 throughout).
#[test]
fn the_tower_gives_the_references_rows() {
    let Some((directory, source)) = projector() else { return };
    let Some(reference) = common::model_env("STRAYDOG_INKLING_VISION_REF", "a directory of reference images and their rows") else { return };
    let reference = std::path::PathBuf::from(reference);
    let data = std::env::temp_dir().join(format!("straydog-mmproj-{}", std::process::id()));
    let tree = bundle::tree_path(&data, &source.asset);
    std::fs::create_dir_all(tree.parent().unwrap()).unwrap();
    let digest = straydog_engine::verity::build(&std::fs::File::open(directory.join(&source.asset.name)).unwrap(), &tree, &|_| {}).unwrap();
    assert_eq!(hex(&digest), source.verity, "the projector's tree is not its pin's");
    let file = Pinned::open(&directory, &data, &source.pins()).unwrap();
    let encoder = inkling_vision::Encoder::open(&file).unwrap();
    drop(file);
    std::fs::remove_dir_all(&data).unwrap();
    let mut gpu = Backend::new(0, 4 << 30).unwrap();
    for (name, tokens) in [("shot", 640), ("rgba", 54)] {
        let bytes = std::fs::read(reference.join(format!("{name}.png"))).unwrap();
        let prepared = inkling_vision::prepare(vision::decode_composited(&bytes).unwrap()).unwrap();
        assert_eq!(prepared.tokens(), tokens, "{name}");
        let started = std::time::Instant::now();
        let rows = encoder.encode_all_on(&mut gpu, &[&prepared]).unwrap().remove(0);
        let seconds = started.elapsed().as_secs_f64();
        let expected: Vec<f32> = std::fs::read(reference.join(format!("{name}.features.f32"))).unwrap()
            .chunks_exact(4).map(|four| f32::from_le_bytes([four[0], four[1], four[2], four[3]])).collect();
        assert_eq!(rows.len(), expected.len(), "{name}");
        let (mut worst, mut lowest) = (0.0f32, 1.0f64);
        for (got, want) in rows.chunks(ROW).zip(expected.chunks(ROW)) {
            let (mut dot, mut a, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in got.iter().zip(want) {
                worst = worst.max((x - y).abs());
                dot += f64::from(x) * f64::from(y);
                a += f64::from(x) * f64::from(x);
                b += f64::from(y) * f64::from(y);
            }
            lowest = lowest.min(dot / (a.sqrt() * b.sqrt()));
        }
        println!("{name}: {tokens} tokens in {seconds:.3} s, max |diff| {worst:.4}, lowest row cosine {lowest:.6}");
        assert!(lowest >= 0.9995 && worst <= 0.03, "{name}: max |diff| {worst}, lowest cosine {lowest}");
    }
}
