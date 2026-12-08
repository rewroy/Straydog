//! A decode pass's selection in two launches (a histogram of each slice of a row, then the threshold and the indices) is the
//! one-workgroup kernel's, block for block.
#![cfg(any(feature = "hip", feature = "cuda"))]

use straydog_engine::gpu::Backend;

/// Decides: for 1 to 8 rows, at positions from short rows (one launch's work in the second) through the two launches' start (2,048
/// blocks) to the longest context (262,144 tokens), with scores spread over many values, in four values (ties at the threshold), and all
/// zero, the two launches give qsa_select_rows' indices and counts bit for bit (every float of each row's selection, the untouched ones
/// too).
#[test]
fn the_two_launch_selection_is_the_one_workgroup_selection() {
    let mut gpu = Backend::new(0, 1 << 30).unwrap();
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut checked = 0;
    for base in [1_000u64, 8_188, 8_191, 8_195, 30_000, 90_000, 262_136] {
        for steps in 1..=8u64 {
            let pool = (base + steps + 3) / 4 + 1;
            for kind in 0..3 {
                let scores: Vec<f32> = (0..steps * pool)
                    .map(|_| match kind {
                        0 => (next() >> 40) as f32 / 16_777_216.0 * 8.0,
                        1 => (next() % 4) as f32,
                        _ => 0.0,
                    })
                    .collect();
                let (reference, two_pass) = gpu.test_qsa_select(&scores, pool, steps, base).unwrap();
                let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<u32>>();
                for row in 0..steps as usize {
                    let range = row * 2052..(row + 1) * 2052;
                    assert_eq!(bits(&reference[range.clone()]), bits(&two_pass[range]), "base {base}, row {row} of {steps}, scores {kind}");
                }
                let counts = steps as usize * 2052..;
                assert_eq!(bits(&reference[counts.clone()]), bits(&two_pass[counts]), "base {base}, {steps} rows, scores {kind}: counts");
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 7 * 8 * 3);
}
