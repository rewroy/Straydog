//! What the dashboard shows of a served model beside its speed: how it is built (from its files' headers), what the memory holds and where
//! its routed experts are. The worker sends it with its ready frame and at each request's end; nothing here waits for a GPU.

use std::collections::BTreeMap;

use serde_json::{json, Value};
use straydog_gguf::{Metadata, ModelHeader};

use crate::gpu::{Held, Parts};

/// The layer a tensor is of ("blk.12.attn_q.weight").
fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// The layers with routed experts among these tensors, in order.
pub fn routed_layers<'a>(names: impl Iterator<Item = &'a str>) -> Vec<usize> {
    let layers: std::collections::BTreeSet<usize> = names.filter(|name| name.contains("_exps")).filter_map(layer_of).collect();
    layers.into_iter().collect()
}

/// An architecture's metadata number; of an array (a value a layer) the largest.
fn number(header: &ModelHeader, key: &str) -> Option<i64> {
    match header.metadata.get(&format!("{}.{key}", header.architecture))? {
        Metadata::Array(items) => items.iter().filter_map(Metadata::integer).max(),
        value => value.integer(),
    }
}

/// How a model is built, from its first header and every tensor's (name, type, bytes): its sizes, the bytes of each tensor type, and each
/// layer's bytes of attention, feed-forward weights and routed experts.
pub fn structure<'a>(header: &ModelHeader, tensors: impl Iterator<Item = (&'a str, u32, u64)>) -> Value {
    let (mut types, mut count, mut bytes) = (BTreeMap::<&str, u64>::new(), 0u64, 0u64);
    // (attention, feed-forward, routed experts)
    let mut layers = BTreeMap::<usize, [u64; 3]>::new();
    for (name, kind, size) in tensors {
        count += 1;
        bytes += size;
        *types.entry(crate::formats::kind_name(kind)).or_default() += size;
        let Some(layer) = layer_of(name) else { continue };
        let part = if name.contains("_exps") { 2 } else if name.contains(".ffn_") { 1 } else { 0 };
        layers.entry(layer).or_default()[part] += size;
    }
    let mut types: Vec<(&str, u64)> = types.into_iter().collect();
    types.sort_by_key(|&(name, size)| (std::cmp::Reverse(size), name));
    let column = |part: usize| layers.values().map(|sizes| sizes[part]).collect::<Vec<_>>();
    json!({
        "architecture": header.architecture,
        "layers": number(header, "block_count"), "width": number(header, "embedding_length"),
        "heads": number(header, "attention.head_count"), "kv_heads": number(header, "attention.head_count_kv"),
        "ffn": number(header, "feed_forward_length"), "window": number(header, "attention.sliding_window"),
        "experts": number(header, "expert_count").filter(|&experts| experts > 0),
        "experts_used": number(header, "expert_used_count").filter(|&experts| experts > 0),
        "vocabulary": header.metadata.get("tokenizer.ggml.tokens").and_then(Metadata::array).map(<[Metadata]>::len),
        "context": header.declared_context,
        "tensors": count, "bytes": bytes,
        "types": types.iter().map(|(name, size)| json!([name, size])).collect::<Vec<_>>(),
        "layer": layers.keys().collect::<Vec<_>>(),
        "attention_bytes": column(0), "ffn_bytes": column(1), "expert_bytes": column(2),
    })
}

/// The devices' memory by part, and the host's: what the devices keep beside them and `host`.
pub fn memory(devices: &[Held], host: &[(&'static str, u64)]) -> Value {
    let mut beside = Parts::new();
    for (part, bytes) in devices.iter().flat_map(|held| held.host.iter().map(|(&part, &bytes)| (part, bytes))).chain(host.iter().copied()) {
        *beside.entry(part).or_default() += bytes;
    }
    beside.retain(|_, bytes| *bytes > 0);
    json!({
        "devices": devices.iter().map(|held| json!({"used": held.used, "budget": held.budget, "parts": held.device})).collect::<Vec<_>>(),
        "host": beside,
    })
}

/// One layer's routed experts.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Layer {
    /// Where each expert is: `v` in VRAM, `l` on its way there, `h` in host memory, `d` on the drive alone.
    pub places: String,
    /// How often each was used, decoding, since the start.
    pub uses: Vec<u32>,
    /// Of those uses, the ones an expert in VRAM served, where the engine counts them.
    pub served: Option<u64>,
}

/// Every layer's routed experts, column by column (a value a layer).
pub fn experts(layers: &BTreeMap<usize, Layer>) -> Value {
    if layers.is_empty() {
        return Value::Null;
    }
    json!({
        "layer": layers.keys().collect::<Vec<_>>(),
        "places": layers.values().map(|layer| layer.places.as_str()).collect::<Vec<_>>(),
        "uses": layers.values().map(|layer| layer.uses.as_slice()).collect::<Vec<_>>(),
        "served": layers.values().map(|layer| layer.served).collect::<Vec<_>>(),
    })
}

/// The layers of an expert store: `layers` of `count` experts each, those `vram` and `host` list where they say and the others on the
/// drive, with their uses.
pub fn stored(layers: &[usize], count: usize, (vram, host): &crate::experts::Contents, uses: &[(usize, usize, u32)]) -> BTreeMap<usize, Layer> {
    let mut places: BTreeMap<usize, (Vec<u8>, Vec<u32>)> = layers.iter().map(|&layer| (layer, (vec![b'd'; count], vec![0; count]))).collect();
    for (listed, place) in [(host, b'h'), (vram, b'v')] {
        for &(layer, expert) in listed {
            if let Some(at) = places.get_mut(&layer).and_then(|(places, _)| places.get_mut(expert)) {
                *at = place;
            }
        }
    }
    for &(layer, expert, passes) in uses {
        if let Some(at) = places.get_mut(&layer).and_then(|(_, uses)| uses.get_mut(expert)) {
            *at = passes;
        }
    }
    places.into_iter()
        .map(|(layer, (places, uses))| (layer, Layer { places: places.into_iter().map(char::from).collect(), uses, served: None }))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(metadata: &[(&str, Metadata)]) -> ModelHeader {
        ModelHeader {
            architecture: "toy".into(), declared_context: Some(4096), alignment: 32, data_offset: 0, file_bytes: 0, shard_index: 0, shard_count: 1,
            tensors: Vec::new(), integer_arrays: BTreeMap::new(),
            metadata: metadata.iter().map(|(key, value)| (key.to_string(), value.clone())).collect(),
        }
    }

    #[test]
    fn a_structure_sums_each_layers_tensors() {
        let header = header(&[("toy.block_count", Metadata::Unsigned(2)), ("toy.expert_count", Metadata::Unsigned(0)),
                              ("toy.attention.head_count_kv", Metadata::Array(vec![Metadata::Unsigned(1), Metadata::Unsigned(4)]))]);
        let tensors = [("token_embd.weight", 12, 100), ("blk.0.attn_q.weight", 12, 10), ("blk.0.ffn_up.weight", 8, 20), ("blk.1.attn_norm.weight", 0, 1),
                       ("blk.1.ffn_gate_exps.weight", 8, 40), ("blk.1.ffn_gate_inp.weight", 0, 2)];
        let seen = structure(&header, tensors.into_iter());
        assert_eq!((&seen["layers"], &seen["kv_heads"], &seen["experts"], &seen["heads"]), (&json!(2), &json!(4), &Value::Null, &Value::Null));
        assert_eq!((&seen["tensors"], &seen["bytes"], &seen["context"]), (&json!(6), &json!(173), &json!(4096)));
        assert_eq!(seen["types"], json!([["Q4_K", 110], ["Q8_0", 60], ["F32", 3]]));
        assert_eq!((&seen["layer"], &seen["attention_bytes"]), (&json!([0, 1]), &json!([10, 1])));
        assert_eq!((&seen["ffn_bytes"], &seen["expert_bytes"]), (&json!([20, 2]), &json!([0, 40])));
    }

    #[test]
    fn an_expert_in_both_is_shown_in_vram() {
        let layers = stored(&[1, 3], 4, &(vec![(1, 0), (3, 2)], vec![(1, 0), (1, 1), (9, 0)]), &[(1, 1, 7), (3, 9, 1)]);
        assert_eq!((layers[&1].places.as_str(), layers[&3].places.as_str()), ("vhdd", "ddvd"));
        assert_eq!((&layers[&1].uses, &layers[&3].uses), (&vec![0, 7, 0, 0], &vec![0, 0, 0, 0]));
        assert_eq!(experts(&BTreeMap::new()), Value::Null);
        assert_eq!(experts(&layers)["places"], json!(["vhdd", "ddvd"]));
    }

    #[test]
    fn the_hosts_memory_is_the_devices_and_the_engines() {
        let held = Held { used: 10, budget: 20, device: Parts::from([("weights", 10)]), host: Parts::from([("kv", 3)]) };
        let seen = memory(&[held.clone(), held], &[("experts", 5), ("kv", 1), ("weights", 0)]);
        assert_eq!(seen["host"], json!({"experts": 5, "kv": 7}));
        assert_eq!(seen["devices"][1], json!({"used": 10, "budget": 20, "parts": {"weights": 10}}));
    }
}
