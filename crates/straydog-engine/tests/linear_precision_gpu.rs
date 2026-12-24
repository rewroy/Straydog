//! Per-op GEMM precision, strided/sliced matrices and the GEMV boundary.
#![cfg(any(feature = "hip", feature = "cuda"))]

use straydog_engine::{formats, gpu::Backend, ops::Buffer};

fn round_f16(x: f32) -> f32 {
    let magnitude = x.abs();
    if magnitude >= 65520.0 { return f32::INFINITY.copysign(x); }
    let exponent = if magnitude < 2f32.powi(-14) { -24 } else { ((magnitude.to_bits() >> 23) as i32 - 127) - 10 };
    let quantum = 2f64.powi(exponent);
    ((f64::from(magnitude) / quantum).round_ties_even() * quantum).copysign(f64::from(x)) as f32
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap()).collect()
}

fn read(gpu: &mut Backend, buffer: &Buffer, count: usize) -> Vec<f32> {
    let mut values = vec![0f32; count];
    gpu.read_buffer(buffer, 0, &mut values).unwrap();
    values
}

/// Decides: a GEMM's weights expanded to FP16 the fast way (Q8_0 and Q6_K a block, a scale group, a thread; Q4_K, Q5_K, F32, FP16 and
/// BF16 eight values a thread with the row from the grid) are the generic expansion's values bit for bit, for every shape a prompt pass gives
/// (one block wide to 16,384 columns, one row to thousands), with scales and codes over their whole ranges (subnormal and large FP16
/// scales, int8 -128, every code, finite floats of every exponent); so are, on CUDA, Q8_0's and the K-quants' values as a prompt batch's
/// expert GEMMs decode them, sixteen a thread; and what each takes on DeepSeek-V4.1's 5,120 x 4,096.
#[test]
fn weights_expanded_a_block_a_thread_are_the_generic_expansion() {
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next = move || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
    // (a finite FP16 of every exponent, a few subnormal, zero now and then)
    let half = |block: usize, next: &mut dyn FnMut() -> u64| -> u16 {
        match block % 97 {
            0 => 0,
            1 => 0x0001,
            2 => 0x83ff,
            _ => ((next() % 31) as u16) << 10 | (next() as u16) & 0x3ff | if next() & 1 == 1 { 0x8000 } else { 0 },
        }
    };
    let mut shapes = vec![(8u32, 1usize, 32usize), (8, 3, 256), (8, 17, 5120), (8, 300, 4096), (8, 2, 16384), (8, 5120, 4096)];
    for kind in [14u32, 12, 13, 0, 1, 30] {
        shapes.extend([(kind, 1, 256), (kind, 3, 512), (kind, 17, 5120), (kind, 300, 4096), (kind, 2, 16384), (kind, 5120, 4096)]);
    }
    for (kind, rows, cols) in shapes {
        let mut bytes = Vec::new();
        if kind == 0 || kind == 1 || kind == 30 {
            // (finite values of every exponent: F32, FP16, BF16)
            for value in 0..rows * cols {
                match kind {
                    0 => bytes.extend_from_slice(&(((next() % 255) as u32) << 23 | (next() as u32) & 0x807f_ffff).to_le_bytes()),
                    1 => bytes.extend_from_slice(&half(value, &mut next).to_le_bytes()),
                    _ => bytes.extend_from_slice(&(((next() % 255) as u16) << 7 | (next() as u16) & 0x807f).to_le_bytes()),
                }
            }
        } else if kind == 12 || kind == 13 {
            // Q4_K / Q5_K: FP16 d and dmin, then 12 scale bytes and the codes (144 / 176 bytes a block of 256)
            for block in 0..rows * cols / 256 {
                bytes.extend_from_slice(&half(block, &mut next).to_le_bytes());
                bytes.extend_from_slice(&half(block + 1, &mut next).to_le_bytes());
                for _ in 0..if kind == 12 { 140 } else { 172 } { bytes.push(next() as u8); }
            }
        } else if kind == 8 {
            for block in 0..rows * cols / 32 {
                bytes.extend_from_slice(&half(block, &mut next).to_le_bytes());
                for i in 0..32 { bytes.push(if (block + i) % 211 == 0 { 0x80 } else { next() as u8 }); }
            }
        } else {
            // Q6_K: 128 low-nibble bytes, 64 high-pair bytes, 16 int8 scales (-128 among them), the FP16 d
            for block in 0..rows * cols / 256 {
                for _ in 0..192 { bytes.push(next() as u8); }
                for i in 0..16 { bytes.push(if (block + i) % 37 == 0 { 0x80 } else { next() as u8 }); }
                bytes.extend_from_slice(&half(block, &mut next).to_le_bytes());
            }
        }
        let weights = gpu.upload_bytes(&bytes).unwrap();
        let fast = gpu.buffer((rows * cols * 2) as u64).unwrap();
        let generic = gpu.buffer((rows * cols * 2) as u64).unwrap();
        gpu.test_expand(&weights, kind, rows as u64, cols as u64, &fast, false).unwrap();
        gpu.test_expand(&weights, kind, rows as u64, cols as u64, &generic, true).unwrap();
        let (mut a, mut b) = (vec![0u16; rows * cols], vec![0u16; rows * cols]);
        gpu.read_buffer(&fast, 0, &mut a).unwrap();
        gpu.read_buffer(&generic, 0, &mut b).unwrap();
        let differ = a.iter().zip(&b).position(|(x, y)| x != y);
        assert!(differ.is_none(), "kind{kind} {rows} x {cols}: value {differ:?} differs: {:#06x} against {:#06x}", a[differ.unwrap()], b[differ.unwrap()]);
        if cfg!(feature = "cuda") && matches!(kind, 8 | 12 | 13 | 14) {
            // (the decode a prompt batch's expert GEMMs compile for the format, sixteen values a thread: the same values)
            gpu.test_expert_expand(&weights, kind, rows as u64, cols as u64, &fast).unwrap();
            gpu.read_buffer(&fast, 0, &mut a).unwrap();
            let differ = a.iter().zip(&b).position(|(x, y)| x != y);
            assert!(differ.is_none(), "kind{kind} {rows} x {cols}, the experts' decode: value {differ:?} differs: {:#06x} against {:#06x}",
                    a[differ.unwrap()], b[differ.unwrap()]);
        }
        if rows * cols >= 1 << 24 {
            for generic_way in [true, false, true, false] {
                let started = std::time::Instant::now();
                for _ in 0..50 { gpu.test_expand(&weights, kind, rows as u64, cols as u64, &fast, generic_way).unwrap(); }
                eprintln!("{rows} x {cols} kind{kind} expanded {}: {:.1} us a matrix (with a wait each)",
                          if generic_way { "generic" } else { "a block a thread" }, started.elapsed().as_secs_f64() * 1e6 / 50.0);
            }
        }
        for buffer in [weights, fast, generic] { gpu.release_buffer(buffer).unwrap(); }
    }
}

/// The most rows a linear op takes through GEMV, each row's bits those of it alone (gpu/gemv_common.hpp's gemv_verify_vectors: six
/// since a verify pass holds five drafts and the anchor); past it, the op is a GEMM, in FP16 where asked.
const GEMV_ROWS: usize = 6;

#[test]
fn explicit_precision_preserves_gemv_strides_and_device_defaults() {
    straydog_engine::gpu::load_iq_tables().unwrap();
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    gpu.enable_gemm_checks().unwrap();
    gpu.configure_gemm(2, true).unwrap();
    let golden: serde_json::Value = serde_json::from_str(include_str!("golden/format_blocks.json")).unwrap();
    let (rows, cols, first) = (3usize, 256usize, 1usize);
    let sentinel = -9999.25f32;
    for kind in [0u32, 8, 17, 22] {
        let bytes: Vec<u8> = if kind == 0 {
            (0..(rows + first) * cols).flat_map(|i| (0.2345678f32 + i as f32 * 0.000123).to_le_bytes()).collect()
        } else {
            let blocks: Vec<_> = golden["blocks"].as_array().unwrap().iter()
                .filter(|v| v["kind"].as_u64() == Some(u64::from(kind)))
                .map(|v| hex(v["data"].as_str().unwrap())).collect();
            assert!(!blocks.is_empty(), "missing kind{kind}");
            let (elements, _) = formats::block(kind).unwrap();
            (0..(rows + first) * cols / elements).flat_map(|i| blocks[i % blocks.len()].clone()).collect()
        };
        let mut decoded = Vec::new();
        formats::decode_into(kind, &bytes, &mut decoded).unwrap();
        let weights = gpu.upload_bytes(&bytes).unwrap();
        for steps in [1usize, GEMV_ROWS, GEMV_ROWS + 1] {
            let (input_stride, output_stride) = (cols + 8, rows + 5);
            let mut x = vec![f32::NAN; steps * input_stride];
            for t in 0..steps {
                x[t * input_stride..t * input_stride + cols].fill(0.0);
                x[t * input_stride + t] = 1.0;
            }
            let input = gpu.buffer((x.len() * 4) as u64).unwrap();
            gpu.write_buffer(&input, 0, &x).unwrap();
            let f32_out = gpu.buffer((steps * output_stride * 4) as u64).unwrap();
            let half_out = gpu.buffer((steps * output_stride * 4) as u64).unwrap();
            let legacy_out = gpu.buffer((steps * output_stride * 4) as u64).unwrap();
            for out in [&f32_out, &half_out, &legacy_out] {
                gpu.write_buffer(out, 0, &vec![sentinel; steps * output_stride]).unwrap();
            }
            let half_input_bytes = (steps * cols * 2).div_ceil(256) * 256;
            // Exactly one expanded row fits: exercise multiple pieces and input/scratch separation.
            let scratch = gpu.buffer((half_input_bytes + cols * 2) as u64).unwrap();
            gpu.linear_gemm(&weights, kind, rows as u64, cols as u64, first as u64, input.base(), input_stride as u64,
                            steps as u64, f32_out.base(), output_stride as u64, &scratch, false).unwrap();
            gpu.linear_gemm(&weights, kind, rows as u64, cols as u64, first as u64, input.base(), input_stride as u64,
                            steps as u64, half_out.base(), output_stride as u64, &scratch, true).unwrap();
            // The explicit F32 call must not change the device's existing FP16 default.
            gpu.linear(&weights, kind, rows as u64, cols as u64, first as u64, input.base(), input_stride as u64,
                       steps as u64, legacy_out.base(), output_stride as u64, &scratch).unwrap();
            let a = read(&mut gpu, &f32_out, steps * output_stride);
            let b = read(&mut gpu, &half_out, steps * output_stride);
            let c = read(&mut gpu, &legacy_out, steps * output_stride);
            assert_eq!(b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), c.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       "device policy changed: kind{kind} steps{steps}");
            for t in 0..steps {
                for row in 0..output_stride {
                    let expected = if row < rows { decoded[(first + row) * cols + t] } else { sentinel };
                    assert_eq!(a[t * output_stride + row].to_bits(), expected.to_bits(), "F32 kind{kind} steps{steps} row{row}");
                    let expected = if row < rows && steps > GEMV_ROWS { round_f16(expected) } else { expected };
                    assert_eq!(b[t * output_stride + row].to_bits(), expected.to_bits(), "FP16 kind{kind} steps{steps} row{row}");
                }
            }
            if steps <= GEMV_ROWS {
                assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            } else {
                if kind == 0 { assert!(a.iter().zip(&b).any(|(x, y)| x.to_bits() != y.to_bits())); }
                let too_small = gpu.buffer(half_input_bytes as u64).unwrap();
                assert!(gpu.linear_gemm(&weights, kind, rows as u64, cols as u64, first as u64, input.base(), input_stride as u64,
                                       steps as u64, half_out.base(), output_stride as u64, &too_small, true)
                    .unwrap_err().contains("scratch holds no row"));
                gpu.release_buffer(too_small).unwrap();
            }
            for buffer in [input, f32_out, half_out, legacy_out, scratch] { gpu.release_buffer(buffer).unwrap(); }
        }
        gpu.release_buffer(weights).unwrap();
    }
    let counts = gpu.gemm_checks().unwrap();
    assert_eq!([counts[0], counts[1], counts[2], counts[3], counts[4]], [0; 5], "operand checks: {counts:?}");
    assert!(counts[5] > 0 && counts[6] > 0);
    assert_eq!(f32::from_bits(counts[7] as u32), 1.0, "padding NaNs must not be observed");
}

#[test]
fn cast_checks_detect_finite_input_overflow() {
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    gpu.enable_gemm_checks().unwrap();
    let weights = gpu.buffer(2 * 256 * 4).unwrap();
    gpu.write_buffer(&weights, 0, &vec![0.25f32; 2 * 256]).unwrap();
    // (one row past the GEMV boundary: the GEMM's FP16 cast)
    let steps = GEMV_ROWS + 1;
    let input = gpu.buffer((steps * 256 * 4) as u64).unwrap();
    let mut values = vec![1f32; steps * 256];
    values[0] = 1e10;
    gpu.write_buffer(&input, 0, &values).unwrap();
    let output = gpu.buffer((steps * 2 * 4) as u64).unwrap();
    let scratch = gpu.buffer(1 << 20).unwrap();
    gpu.linear_gemm(&weights, 0, 2, 256, 0, input.base(), 0, steps as u64, output.base(), 0, &scratch, true).unwrap();
    let counts = gpu.gemm_checks().unwrap();
    assert_eq!(counts[0], 0, "the source value was finite");
    assert_eq!(counts[1], 0, "the cast saturates: its FP16 value is finite");
    assert_eq!(counts[2], 1, "one finite activation overflows FP16");
    assert_eq!(counts[4], 0, "finite weights");
    // (the row of the overflow: FP16's largest value and 255 ones, each by 0.25)
    let sums = read(&mut gpu, &output, steps * 2);
    assert_eq!(sums[..2], [0.25 * (65_504.0 + 255.0); 2], "the GEMM reads the saturated value");
    assert!(sums[2..].iter().all(|&sum| sum == 64.0), "the other rows are as they were");
}
