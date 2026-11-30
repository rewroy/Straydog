//! Development: DeepSeek-V4.1's decode kernels at a GPU's two-GPU shapes, on one GPU, their weights
//! streamed from VRAM banks larger than the caches, for a kernel trace (rocprofv3 --kernel-trace):
//! each layer range's routed experts (gate and up, then down, six routes), the shared expert,
//! hc_step, and the router's route. Prints the wall time a launch as a bound.
//!
//! cargo run --release --features hip -p straydog-engine --example ds41_kernels [ITERATIONS], under the GPU lock
//! (DS41_KERNELS_ONLY=TEXT: only the rows whose label holds TEXT, "hc_step", "hc_rows" and "route" among them; DS41_KERNELS_ROWS=N: a pass of N
//! rows, each its own routes, DS41_KERNELS_SHARE=P percent (27) of them after the first row's an earlier row's expert, as a pass's are;
//! DS41_KERNELS_DUMP=PATH: each expert row's last product and output to PATH.LABEL as F32, to compare two
//! builds bit for bit).

use straydog_engine::gpu::Backend;
use straydog_engine::ops::{Buffer, ExpertSplit};

const WIDTH: usize = 5120;
const FFN: usize = 2304;
const ROUTES: usize = 6;
const PARTS: usize = 2;

/// A format's bytes a block and values a block.
fn block(kind: u32) -> (usize, usize) {
    match kind {
        8 => (34, 32),
        10 => (84, 256),
        13 => (176, 256),
        16 => (66, 256),
        17 => (74, 256),
        18 => (98, 256),
        19 => (50, 256),
        22 => (82, 256),
        29 => (56, 256),
        _ => panic!("no format {kind}"),
    }
}

fn row_bytes(kind: u32, cols: usize) -> usize {
    let (bytes, values) = block(kind);
    cols / values * bytes
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Random blocks of `kind` whose leading FP16 scale is 2^-4 (as every one of these formats
    /// leads with but Q2_K, whose random scales do not matter to the time).
    fn blocks(&mut self, kind: u32, count: usize) -> Vec<u8> {
        let (bytes, _) = block(kind);
        let mut out: Vec<u8> = (0..count * bytes).map(|_| self.next() as u8).collect();
        if kind != 10 {
            for chunk in out.chunks_exact_mut(bytes) {
                chunk[..2].copy_from_slice(&0x2c00u16.to_le_bytes());
                // (Q5_K: dmin too)
                if kind == 13 {
                    chunk[2..4].copy_from_slice(&0x2c00u16.to_le_bytes());
                }
            }
        }
        out
    }
    fn floats(&mut self, count: usize, scale: f32) -> Vec<f32> {
        (0..count).map(|_| ((self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale).collect()
    }
}

fn upload(gpu: &mut Backend, values: &[f32]) -> Buffer {
    let buffer = gpu.buffer((values.len() * 4) as u64).unwrap();
    gpu.write_buffer(&buffer, 0, values).unwrap();
    buffer
}

fn main() -> Result<(), String> {
    let iterations: usize = std::env::args().nth(1).map_or(200, |value| value.parse().unwrap());
    let mut gpu = Backend::new(0, 30 << 30)?;
    // (as the engine takes them: the Q8 kernels where it has them, DS41_Q8=0 the F32 ones)
    gpu.configure_decode(std::env::var("DS41_Q8").map_or(true, |value| value != "0"))?;
    let mut random = Random(0x9e37_79b9_7f4a_7c15);
    let only = std::env::var("DS41_KERNELS_ONLY").ok();
    let wanted = |label: &str| only.as_ref().is_none_or(|text| label.contains(text.as_str()));
    let dump = std::env::var_os("DS41_KERNELS_DUMP");
    let rows: usize = std::env::var("DS41_KERNELS_ROWS").map_or(1, |value| value.parse().unwrap());
    let share: u64 = std::env::var("DS41_KERNELS_SHARE").map_or(27, |value| value.parse().unwrap());
    let mut lcg = 0x2545_f491_4f6c_dd1du64;
    let x = upload(&mut gpu, &random.floats(WIDTH * rows, 1.0));
    let weights = upload(&mut gpu, &random.floats(ROUTES * rows, 0.3));
    let product = gpu.buffer((ROUTES * rows * FFN * 4) as u64)?;
    let out = gpu.buffer((WIDTH * rows * 4) as u64)?;
    let (ffn_rows, hidden_rows) = (FFN / PARTS, WIDTH / PARTS);
    let split = |stages: i32| ExpertSplit { ffn_first: 0, ffn_rows: ffn_rows as u64, hidden_first: 0, hidden_rows: hidden_rows as u64, stages, send: 0, more: 0, send_at: 0 };
    // (gate and up, down, routes) of the GSQ-RCO IQ2_XS bundle: its routed experts' commonest pairs
    // (16, 7, 6 and 4 of 40 layers) and the shared expert (Q5_K, one route, every layer)
    for (label, gate, down, routes) in [("IQ2_XXS / IQ2_XXS", 16u32, 16u32, ROUTES), ("IQ2_XXS / IQ2_S", 16, 22, ROUTES),
                                        ("IQ2_XXS / IQ2_XS", 16, 17, ROUTES), ("IQ2_XS / IQ2_XS", 17, 17, ROUTES),
                                        ("IQ1_M / IQ1_M", 29, 29, ROUTES), ("IQ2_XXS / IQ1_M", 16, 29, ROUTES),
                                        ("IQ2_XS / IQ1_M", 17, 29, ROUTES), ("IQ1_M / IQ2_XXS", 29, 16, ROUTES),
                                        ("Q5_K shared", 13, 13, 1)] {
        if !wanted(label) {
            continue;
        }
        let gate_bytes = ffn_rows * row_bytes(gate, WIDTH);
        let down_bytes = hidden_rows * row_bytes(down, FFN);
        let slot = (2 * gate_bytes + down_bytes).next_multiple_of(256);
        let experts = ((384usize << 20) / slot).max(routes);
        let mut bytes = Vec::with_capacity(experts * slot);
        for _ in 0..experts {
            let start = bytes.len();
            bytes.extend(random.blocks(gate, 2 * gate_bytes / block(gate).0));
            bytes.extend(random.blocks(down, down_bytes / block(down).0));
            bytes.resize(start + slot, 0);
        }
        let bank = gpu.upload_bytes(&bytes)?;
        drop(bytes);
        let offsets = [0, gate_bytes as u64, 2 * gate_bytes as u64];
        let started = std::time::Instant::now();
        for iteration in 0..iterations {
            // (a row's routes after the first: each, one in `share` percent, an expert an earlier row routes to, as a verify pass's rows do)
            let mut chosen: Vec<usize> = Vec::with_capacity(rows * routes);
            for index in 0..rows * routes {
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let reuse = index >= routes && (lcg >> 33) % 100 < share;
                lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                chosen.push(if reuse { chosen[(lcg >> 33) as usize % (index / routes * routes)] } else { (iteration * rows * routes + index) * 7 % experts });
            }
            let bases: Vec<u64> = chosen.iter().map(|&expert| bank.base() as u64 + (expert * slot) as u64).collect();
            gpu.experts(Some(&bases), slot as u64, offsets, [gate, gate, down], WIDTH as u64, FFN as u64, rows as u64, routes as u64, x.base(),
                        WIDTH as u64, Some(weights.base()), 10.0, false, product.base(), out.base(), WIDTH as u64, Some(split(1)))?;
            // (one route: a uniform base, passed again; more: the first stage's routes reused)
            gpu.experts(if routes == 1 { Some(&bases) } else { None }, slot as u64, offsets, [gate, gate, down], WIDTH as u64, FFN as u64,
                        rows as u64, routes as u64, x.base(), WIDTH as u64, None, 10.0, false, product.base(), out.base(), WIDTH as u64,
                        Some(split(2)))?;
        }
        let mut sink = [0f32; 1];
        gpu.read_buffer(&out, 0, &mut sink)?;
        let each = started.elapsed().as_secs_f64() / iterations as f64 * 1e6;
        let megabytes = (rows * routes * (2 * gate_bytes + down_bytes)) as f64 / 1e6;
        println!("{label:20} {rows} rows: gate+up {:.2} MB, down {:.2} MB a step ({routes} routes): {each:.1} us a step (wall, both stages), {:.0} GB/s",
                 (rows * routes * 2 * gate_bytes) as f64 / 1e6, (rows * routes * down_bytes) as f64 / 1e6, megabytes / each * 1e3);
        if let Some(path) = &dump {
            let (mut products, mut outputs) = (vec![0f32; rows * routes * FFN], vec![0f32; rows * WIDTH]);
            gpu.read_buffer(&product, 0, &mut products)?;
            gpu.read_buffer(&out, 0, &mut outputs)?;
            let bytes: Vec<u8> = products.iter().chain(&outputs).flat_map(|value| value.to_le_bytes()).collect();
            let mut path = std::path::PathBuf::from(path);
            path.as_mut_os_string().push(format!(".{}", label.replace([' ', '/'], "_")));
            std::fs::write(&path, bytes).map_err(|error| error.to_string())?;
        }
        gpu.release_buffer(bank)?;
    }
    // hc_step over a prompt pass's rows (op_hc_step_rows_kernel, then its finish), the weights BF16 as a load makes them (tagged):
    // DS41_KERNELS_ONLY=hc_rows; DS41_KERNELS_DUMP=PATH the streams, outputs and coefficients (to compare two builds bit for bit)
    if wanted("hc_rows") {
        let (hc, mix) = (4usize, 24usize);
        let halves: Vec<u8> = random.floats(mix * hc * WIDTH, 0.01).iter().flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let fn_rows = gpu.upload_bytes(&halves)?;
        let tagged = (fn_rows.base() as usize | 1) as *const std::ffi::c_void;
        let base = upload(&mut gpu, &random.floats(mix, 0.1));
        let scale = upload(&mut gpu, &[0.5f32, 0.5, 0.5]);
        let norm = upload(&mut gpu, &random.floats(WIDTH, 1.0));
        for pass in [256usize, 4096] {
            let x = upload(&mut gpu, &random.floats(pass * WIDTH, 1.0));
            let residual = upload(&mut gpu, &random.floats(pass * hc * WIDTH, 1.0));
            let (post_in, comb_in) = (upload(&mut gpu, &random.floats(pass * hc, 1.0)), upload(&mut gpu, &random.floats(pass * hc * hc, 0.3)));
            let collapse = upload(&mut gpu, &random.floats(pass * hc, 1.0));
            let stream = gpu.buffer((pass * hc * WIDTH * 4) as u64)?;
            let (pre, post, comb) = (gpu.buffer((pass * hc * 4) as u64)?, gpu.buffer((pass * hc * 4) as u64)?, gpu.buffer((pass * hc * hc * 4) as u64)?);
            let normed = gpu.buffer((pass * WIDTH * 4) as u64)?;
            let row_values = 1 + WIDTH.div_ceil(64) * (mix + 2);
            let workspace = gpu.buffer((pass * row_values * 4) as u64)?;
            gpu.write_buffer(&workspace, 0, &vec![0u32; pass * row_values])?;
            let launch = |gpu: &mut Backend| gpu.hc_step(Some((x.base(), residual.base(), post_in.base(), comb_in.base())), stream.base(),
                Some((tagged, base.base(), scale.base(), pre.base(), post.base(), comb.base())), 20, 1e-6, 1e-20, collapse.base(), norm.base(),
                pass as u64, hc as u64, WIDTH as u64, &workspace, normed.base(), None);
            launch(&mut gpu)?;
            let count = (iterations / 10).max(10);
            let mut sink = [0f32; 1];
            gpu.read_buffer(&normed, 0, &mut sink)?;
            let started = std::time::Instant::now();
            for _ in 0..count {
                launch(&mut gpu)?;
            }
            gpu.read_buffer(&normed, 0, &mut sink)?;
            let each = started.elapsed().as_secs_f64() / count as f64 * 1e6;
            println!("hc_rows {pass} rows (4 x 5120, BF16 coefficients): {each:.1} us a launch (wall), {:.1} us a row", each / pass as f64);
            if let Some(path) = &dump {
                let mut values = vec![0f32; pass * hc * WIDTH + pass * WIDTH + pass * (2 * hc + hc * hc)];
                let (streams, rest) = values.split_at_mut(pass * hc * WIDTH);
                let (outputs, rest) = rest.split_at_mut(pass * WIDTH);
                let (pres, rest) = rest.split_at_mut(pass * hc);
                let (posts, combs) = rest.split_at_mut(pass * hc);
                gpu.read_buffer(&stream, 0, streams)?;
                gpu.read_buffer(&normed, 0, outputs)?;
                gpu.read_buffer(&pre, 0, pres)?;
                gpu.read_buffer(&post, 0, posts)?;
                gpu.read_buffer(&comb, 0, combs)?;
                let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
                let mut path = std::path::PathBuf::from(path);
                path.as_mut_os_string().push(format!(".hc_rows_{pass}"));
                std::fs::write(&path, bytes).map_err(|error| error.to_string())?;
            }
            for buffer in [x, residual, post_in, comb_in, collapse, stream, pre, post, comb, normed, workspace] {
                gpu.release_buffer(buffer)?;
            }
        }
    }
    if !wanted("hc_step") && !wanted("route") {
        return Ok(());
    }
    // hc_step at decode: one row, four streams, the coefficients' weights from a bank
    let (hc, mix) = (4usize, 24usize);
    let fn_bytes = mix * hc * WIDTH * 4;
    let count = (384usize << 20) / fn_bytes;
    let fns: Vec<Buffer> = (0..count).map(|_| upload(&mut gpu, &random.floats(mix * hc * WIDTH, 0.01))).collect();
    let stream = upload(&mut gpu, &random.floats(hc * WIDTH, 1.0));
    let stream2 = gpu.buffer((hc * WIDTH * 4) as u64)?;
    let base = upload(&mut gpu, &random.floats(mix, 0.1));
    let scale = upload(&mut gpu, &[0.5f32, 0.5, 0.5]);
    let (post, comb, pre) = (upload(&mut gpu, &random.floats(hc, 1.0)), upload(&mut gpu, &random.floats(hc * hc, 0.3)),
                             upload(&mut gpu, &random.floats(hc, 1.0)));
    let (pre_out, post_out, comb_out) = (gpu.buffer((hc * 4) as u64)?, gpu.buffer((hc * 4) as u64)?, gpu.buffer((hc * hc * 4) as u64)?);
    let norm = upload(&mut gpu, &random.floats(WIDTH, 1.0));
    let workspace = gpu.buffer(1 << 20)?;
    gpu.write_buffer(&workspace, 0, &vec![0u32; 1 << 18])?;
    let normed = gpu.buffer((WIDTH * 4) as u64)?;
    let started = std::time::Instant::now();
    for iteration in 0..iterations {
        let fn_ = &fns[iteration % count];
        gpu.hc_step(Some((out.base(), stream.base(), post.base(), comb.base())), stream2.base(),
                    Some((fn_.base(), base.base(), scale.base(), pre_out.base(), post_out.base(), comb_out.base())), 20, 1e-6, 1e-20,
                    pre.base(), norm.base(), 1, hc as u64, WIDTH as u64, &workspace, normed.base(), None)?;
    }
    let mut sink = [0f32; 1];
    gpu.read_buffer(&normed, 0, &mut sink)?;
    println!("hc_step (4 x 5120, coefficients): {:.1} us a launch (wall)", started.elapsed().as_secs_f64() / iterations as f64 * 1e6);
    // the router's route: 384 experts, square-root softplus, bias, top 6
    let logits = upload(&mut gpu, &random.floats(384, 3.0));
    let bias = upload(&mut gpu, &random.floats(384, 0.1));
    let (ids, route_weights) = (gpu.buffer(64)?, gpu.buffer(64)?);
    let started = std::time::Instant::now();
    for _ in 0..iterations {
        gpu.route(logits.base(), Some(bias.base()), 1, 384, 6, 2, true, 1.5, ids.base(), route_weights.base())?;
    }
    gpu.read_buffer(&route_weights, 0, &mut sink)?;
    println!("route (384, sqrt softplus, bias, top 6): {:.1} us a launch (wall)", started.elapsed().as_secs_f64() / iterations as f64 * 1e6);
    Ok(())
}
