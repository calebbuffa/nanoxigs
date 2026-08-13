//! Integration tests: the public API must terminate (halt) on degenerate
//! inputs and return valid output sets, never spin or panic.

use nanoxigs::core::{GaussianSplat, GaussianSplatView, SimplificationConfig};
use nanoxigs::pipeline::{DefaultPipelineScratch, Simplifier};

fn simplify(
    splats: &GaussianSplatView<'_>,
    config: &SimplificationConfig,
    scratch: &mut DefaultPipelineScratch,
    output: &mut GaussianSplat,
) -> Result<(), nanoxigs::core::Error> {
    let mut simplifier = Simplifier::default();
    simplifier.simplify(splats, config, scratch, output)
}

/// Deterministic tiny splat sets.
fn small(seed: u64, n: usize) -> GaussianSplat {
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
        scales.extend_from_slice(&[0.05 + 0.1 * rnd(); 3]);
        rotations.extend_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        opacities.push(0.1 + 0.8 * rnd());
    }
    GaussianSplat::new(positions, scales, rotations, opacities, vec![], 0).unwrap()
}

fn run(s: &GaussianSplat, p: &SimplificationConfig) -> GaussianSplat {
    let mut scratch = DefaultPipelineScratch::new();
    let mut out = GaussianSplat::default();
    simplify(&s.view(), p, &mut scratch, &mut out).unwrap();
    out
}

#[test]
fn single_splat_halts() {
    let s = small(1, 1);
    let out = run(&s, &SimplificationConfig::default());
    assert_eq!(out.len(), 1);
}

#[test]
fn all_identical_means_halts() {
    let means = vec![0.5; 64 * 3];
    let scales = vec![0.1; 64 * 3];
    let rotations = (0..64).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();
    let opacities = vec![0.5; 64];
    let s = GaussianSplat::new(means, scales, rotations, opacities, vec![], 0).unwrap();
    let out = run(&s, &SimplificationConfig::default());
    // Must strictly reduce past the target or halt; never grow.
    assert!(out.len() <= s.len());
}

#[test]
fn empty_appearance_halts() {
    let s = small(3, 32);
    let out = run(&s, &SimplificationConfig::default());
    assert_eq!(out.appearance_channels, 0);
    assert!(out.appearance.is_empty());
}

#[test]
fn all_zero_opacity_halts() {
    let means = vec![0.0; 16 * 3];
    let scales = vec![0.1; 16 * 3];
    let rotations = (0..16).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();
    let opacities = vec![0.0; 16];
    let s = GaussianSplat::new(means, scales, rotations, opacities, vec![], 0).unwrap();
    let out = run(&s, &SimplificationConfig::default());
    assert!(out.len() <= s.len());
}

#[test]
fn high_ratio_needing_no_merges_halts() {
    let s = small(5, 8);
    // ratio close to 1: target = ceil(0.99 * 8) = 8 => no merging needed.
    let p = SimplificationConfig {
        ratio: 0.99,
        ..SimplificationConfig::default()
    };
    let out = run(&s, &p);
    assert!(out.len() <= 8);
}

#[test]
fn tiny_n_with_large_k_halts() {
    // k is clamped to N-1 internally; must not panic.
    let s = small(7, 3);
    let p = SimplificationConfig::default();
    let out = run(&s, &p);
    assert!(out.len() <= 3);
}
