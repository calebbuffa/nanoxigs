//! Integration tests for the public API: output invariants, determinism,
//! zero-copy view input, and known-answer behaviors derived from the paper's
//! equations.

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

/// Deterministic pseudo-random splat set (no appearance features).
fn random_splats(seed: u64, n: usize) -> GaussianSplat {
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
        opacities.push(0.1 + 0.8 * rnd());
    }
    GaussianSplat::new(positions, scales, rotations, opacities, vec![], 0).unwrap()
}

fn run(s: &GaussianSplat, p: &SimplificationConfig) -> GaussianSplat {
    let mut scratch = DefaultPipelineScratch::with_capacity(s.len());
    let mut out = GaussianSplat::default();
    simplify(&s.view(), p, &mut scratch, &mut out).unwrap();
    out
}

#[test]
fn output_count_within_bounds_for_various_ratios() {
    let s = random_splats(0xAB, 300);
    let n0 = s.len();
    for ratio in [0.95, 0.5, 0.25, 0.1, 0.05, 0.01] {
        let p = SimplificationConfig {
            ratio,
            ..SimplificationConfig::default()
        };
        let out = run(&s, &p);
        let target = ((n0 as f32) * ratio).ceil().max(1.0) as usize;
        assert!(
            target <= out.len() && out.len() <= n0,
            "ratio {ratio}: target {target}, got {}",
            out.len()
        );
    }
}

#[test]
fn output_invariants_hold() {
    let s = random_splats(0xCD, 150);
    let out = run(&s, &SimplificationConfig::default());

    // Opacities in [0, 1].
    for &a in &out.opacities {
        assert!((0.0..=1.0).contains(&a), "opacity {a} out of range");
    }
    // Scales strictly positive.
    for &sc in &out.scales {
        assert!(sc > 0.0);
    }
    // Quaternions unit norm.
    for q in out.rotations.chunks_exact(4) {
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
        assert!((n - 1.0).abs() < 1e-4, "quat norm {n}");
    }
    // Attribute buffers consistent.
    assert!(out.check_sizes());
}

#[test]
fn determinism_across_runs() {
    let s = random_splats(0xEF015, 220);
    let p = SimplificationConfig::default();
    let a = run(&s, &p);
    let b = run(&s, &p);
    assert_eq!(a, b, "identical inputs must produce identical outputs");
}

#[test]
fn monotonicity_never_increases_count() {
    let s = random_splats(0x77, 400);
    let p = SimplificationConfig {
        ratio: 0.5,
        ..SimplificationConfig::default()
    };
    let once = run(&s, &p);
    let twice = run(&once, &p);
    assert!(
        twice.len() <= once.len(),
        "second pass must not increase count: {} -> {}",
        once.len(),
        twice.len()
    );
}

#[test]
fn zero_copy_view_input() {
    // Build a view directly over caller-owned buffers (no GaussianSplat).
    let n = 128;
    let mut state: u64 = 0xF00D;
    let mut rnd = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 40) as f32) / (1u64 << 24) as f32
    };
    let positions: Vec<f32> = (0..n * 3).map(|_| rnd()).collect();
    let scales: Vec<f32> = (0..n * 3).map(|_| 0.02 + 0.1 * rnd()).collect();
    let rotations: Vec<f32> = (0..n).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();
    let opacities: Vec<f32> = (0..n).map(|_| 0.1 + 0.8 * rnd()).collect();

    let view = GaussianSplatView::new(&positions, &scales, &rotations, &opacities, &[], 0).unwrap();
    let mut scratch = DefaultPipelineScratch::with_capacity(n);
    let mut out = GaussianSplat::default();
    simplify(
        &view,
        &SimplificationConfig::default(),
        &mut scratch,
        &mut out,
    )
    .unwrap();
    assert!(out.len() <= n);
    assert!(out.check_sizes());
}

#[test]
fn two_identical_splats_merge_to_one() {
    // Two perfectly overlapping, identical splats: the algorithm should fuse
    // them into a single splat (cost ~0), preserving geometry and combining
    // opacity by the Porter-Duff rule (Eq. 11).
    let s = GaussianSplat::new(
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        vec![0.5, 0.5],
        vec![],
        0,
    )
    .unwrap();

    // With target 1, output must be exactly 1 splat with
    // opacity = 1 - (1-0.5)^2 = 0.75.
    let p = SimplificationConfig {
        ratio: 0.5,
        ..SimplificationConfig::default()
    }; // target = 1
    let out = run(&s, &p);
    assert_eq!(out.len(), 1);
    assert!((out.opacities[0] - 0.75).abs() < 1e-4);
    // Fused mean stays at the origin.
    assert!(out.positions.iter().all(|&c| c.abs() < 1e-4));
    // Fused scale is the original scale (identical splats, no dispersion).
    assert!((out.scales[0] - 0.2).abs() < 1e-3);
}

#[test]
fn empty_input_rejected() {
    let err = GaussianSplat::new(vec![], vec![], vec![], vec![], vec![], 0);
    assert!(err.is_err());
}

#[test]
fn scratch_and_out_reuse_matches_fresh() {
    let s = random_splats(0x99, 200);
    let p = SimplificationConfig::default();
    let mut scratch = DefaultPipelineScratch::with_capacity(s.len());
    let mut out = GaussianSplat::default();
    simplify(&s.view(), &p, &mut scratch, &mut out).unwrap();
    let a = out.clone();
    simplify(&s.view(), &p, &mut scratch, &mut out).unwrap();
    assert_eq!(out, a);
}
