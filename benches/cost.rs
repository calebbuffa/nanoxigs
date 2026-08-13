//! Benchmarks for the hot paths of the reigs pipeline.
//!
//! Run with `cargo bench`.

use criterion::{Criterion, criterion_group, criterion_main};
use nanoxigs::core::{GaussianSplat, SimplificationConfig};
use nanoxigs::pipeline::{DefaultPipelineScratch, Simplifier};

/// Deterministic pseudo-random splat set.
fn synthetic_splats(seed: u64, n: usize) -> GaussianSplat {
    let mut state = seed;
    let mut rnd = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 40) as f32) / (1u64 << 24) as f32
    };
    let mut positions = Vec::with_capacity(n * 3);
    let mut scales = Vec::with_capacity(n * 3);
    let mut rotations = Vec::with_capacity(n * 4);
    let mut opacities = Vec::with_capacity(n);
    for _ in 0..n {
        positions.extend_from_slice(&[rnd(), rnd(), rnd()]);
        scales.extend_from_slice(&[0.02 + 0.1 * rnd(); 3]);
        rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        opacities.push(0.2 + 0.7 * rnd());
    }
    GaussianSplat::new(positions, scales, rotations, opacities, vec![], 0).expect("valid splats")
}

fn bench_simplify(c: &mut Criterion) {
    // 50k splats, moderate network: representative of real-time workloads.
    let splats = synthetic_splats(0xC0FFEE, 50_000);
    let config = SimplificationConfig::default();
    let mut scratch = DefaultPipelineScratch::with_capacity(splats.len());
    let mut out = GaussianSplat::default();
    let mut simplifier = Simplifier::default();

    c.bench_function("simplify_50k_ratio_0.5", |b| {
        b.iter(|| {
            simplifier
                .simplify(&splats.view(), &config, &mut scratch, &mut out)
                .expect("simplify")
        })
    });
}

criterion_group!(benches, bench_simplify);
criterion_main!(benches);
