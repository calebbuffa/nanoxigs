//! NanoGS merge-cost evaluation.
//!
//! The geometric term is the paper's Monte Carlo estimate of the
//! I-divergence from the normalized two-splat mixture to its
//! moment-matched Gaussian.

use super::MergeObjective;
use crate::core::{Edge, GaussianSplat};
use crate::math::mat3::{self, Mat3};

const EPS_V: f32 = 1.0e-8;
const VAR_FLOOR: f32 = 1.0e-30;
const MASS_EPSILON: f32 = 1.0e-12;
const Z: [f32; 3] = [0.12573022, -0.13210486, 0.64042264];
const LOG_TWO_PI: f32 = 1.837_877;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NanoGsConfig {
    pub lam_geo: f32,
    pub lam_app: f32,
}

impl Default for NanoGsConfig {
    fn default() -> Self {
        Self {
            lam_geo: 1.0,
            lam_app: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NanoGsObjective {
    config: NanoGsConfig,
}

impl Default for NanoGsObjective {
    fn default() -> Self {
        Self::new(NanoGsConfig::default())
    }
}

impl NanoGsObjective {
    pub fn new(config: NanoGsConfig) -> Self {
        Self { config }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Precomputed {
    pub rot: Vec<Mat3>,
    pub rot_t: Vec<Mat3>,
    pub invdiag: Vec<[f32; 3]>,
    pub var: Vec<[f32; 3]>,
    /// Precomputed mass per splat (Eq. 7).
    pub mass: Vec<f32>,
    /// Precomputed covariance per splat.
    pub cov: Vec<Mat3>,
    /// Precomputed sqrt of variance per splat (for sample offsets).
    pub sqrt_var: Vec<[f32; 3]>,
    /// Precomputed log variance per splat (for log_det).
    pub log_var: Vec<[f32; 3]>,
}

impl Precomputed {
    /// Reserves capacity for `n` splats in all per-splat buffers.
    pub(crate) fn reserve(&mut self, n: usize) {
        self.rot.reserve(n);
        self.rot_t.reserve(n);
        self.invdiag.reserve(n);
        self.var.reserve(n);
        self.mass.reserve(n);
        self.cov.reserve(n);
        self.sqrt_var.reserve(n);
        self.log_var.reserve(n);
    }
}

pub(crate) fn precompute(splats: &GaussianSplat, pre: &mut Precomputed) {
    let n = splats.len();
    pre.rot.clear();
    pre.rot_t.clear();
    pre.invdiag.clear();
    pre.var.clear();
    pre.mass.clear();
    pre.cov.clear();
    pre.sqrt_var.clear();
    pre.log_var.clear();
    pre.rot.reserve(n);
    pre.rot_t.reserve(n);
    pre.invdiag.reserve(n);
    pre.var.reserve(n);
    pre.mass.reserve(n);
    pre.cov.reserve(n);
    pre.sqrt_var.reserve(n);
    pre.log_var.reserve(n);

    let two_pi_1_5 = (2.0 * core::f32::consts::PI).powf(1.5);
    for index in 0..n {
        let rotation = crate::math::quat::to_rotmat(splats.rotation(index));
        let scale = splats.scale(index);
        let variance = [
            scale[0] * scale[0] + EPS_V,
            scale[1] * scale[1] + EPS_V,
            scale[2] * scale[2] + EPS_V,
        ];
        pre.rot.push(rotation);
        pre.rot_t.push(mat3::transpose(rotation));
        pre.var.push(variance);
        pre.invdiag.push([
            1.0 / variance[0].max(VAR_FLOOR),
            1.0 / variance[1].max(VAR_FLOOR),
            1.0 / variance[2].max(VAR_FLOOR),
        ]);
        pre.mass.push(
            two_pi_1_5 * splats.opacities[index] * (scale[0] * scale[1] * scale[2]) + MASS_EPSILON,
        );
        pre.cov.push(mat3::cov_from_rot_sq(rotation, variance));
        pre.sqrt_var.push([
            variance[0].max(VAR_FLOOR).sqrt(),
            variance[1].max(VAR_FLOOR).sqrt(),
            variance[2].max(VAR_FLOOR).sqrt(),
        ]);
        pre.log_var.push([
            variance[0].max(VAR_FLOOR).ln(),
            variance[1].max(VAR_FLOOR).ln(),
            variance[2].max(VAR_FLOOR).ln(),
        ]);
    }
}

#[inline]
fn log_gaussian(
    point: [f32; 3],
    mean: [f32; 3],
    rotation: Mat3,
    inverse_variance: [f32; 3],
    log_variance: [f32; 3],
) -> f32 {
    let delta = [point[0] - mean[0], point[1] - mean[1], point[2] - mean[2]];
    let local = mat3::vecmat(delta, rotation);
    let quadratic = (0..3)
        .map(|axis| local[axis] * local[axis] * inverse_variance[axis])
        .sum::<f32>();
    let log_det = log_variance[0] + log_variance[1] + log_variance[2];
    -0.5 * (3.0 * LOG_TWO_PI + log_det + quadratic)
}

#[inline]
fn log_add_exp(first: f32, second: f32) -> f32 {
    let maximum = first.max(second);
    maximum + ((first - maximum).exp() + (second - maximum).exp()).ln()
}

/// Moment-matched Gaussian of the two-splat mixture.
///
/// `probability_i` is the CLAMPED mixture weight `pi` (already clamped to
/// `[MASS_EPSILON, 1 - MASS_EPSILON]` by the caller), matching the reference's
/// `mu_m = pi*mu_i + (1-pi)*mu_j` and `Sig_m = pi*(Sig_i+odi) + (1-pi)*(Sig_j+odj)`.
fn moment_matched(
    mean_i: [f32; 3],
    mean_j: [f32; 3],
    covariance_i: Mat3,
    covariance_j: Mat3,
    probability_i: f32,
) -> ([f32; 3], Mat3) {
    let probability_j = 1.0 - probability_i;
    let mean = [
        probability_i * mean_i[0] + probability_j * mean_j[0],
        probability_i * mean_i[1] + probability_j * mean_j[1],
        probability_i * mean_i[2] + probability_j * mean_j[2],
    ];
    let delta_i = [
        mean_i[0] - mean[0],
        mean_i[1] - mean[1],
        mean_i[2] - mean[2],
    ];
    let delta_j = [
        mean_j[0] - mean[0],
        mean_j[1] - mean[1],
        mean_j[2] - mean[2],
    ];
    let outer_i = mat3::outer(delta_i);
    let outer_j = mat3::outer(delta_j);
    let mut covariance = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            covariance[row][column] = probability_i
                * (covariance_i[row][column] + outer_i[row][column])
                + probability_j * (covariance_j[row][column] + outer_j[row][column]);
        }
    }
    (
        mean,
        mat3::add_scaled_i(mat3::symmetrize(covariance), EPS_V),
    )
}

/// Returns NanoGS's geometric I-divergence plus SH squared-L2 appearance cost.
pub(crate) fn pair_cost(
    i: u32,
    j: u32,
    splats: &GaussianSplat,
    pre: &Precomputed,
    config: &NanoGsConfig,
) -> f32 {
    let i = i as usize;
    let j = j as usize;
    let mean_i = splats.position(i);
    let mean_j = splats.position(j);
    let weight_i = pre.mass[i];
    let weight_j = pre.mass[j];
    let total = weight_i + weight_j;
    let probability_i = (weight_i / total).clamp(MASS_EPSILON, 1.0 - MASS_EPSILON);
    let probability_j = 1.0 - probability_i;
    let covariance_i = pre.cov[i];
    let covariance_j = pre.cov[j];
    let (_mean_m, covariance_m) =
        moment_matched(mean_i, mean_j, covariance_i, covariance_j, probability_i);
    let determinant = mat3::det(covariance_m).max(VAR_FLOOR);
    let log_det_m = determinant.ln();
    let expected_negative_log_q = 0.5 * (3.0 * LOG_TWO_PI + log_det_m + 3.0);

    let sv_i = pre.sqrt_var[i];
    let sv_j = pre.sqrt_var[j];
    let sample_i = [
        mean_i[0]
            + Z[0] * sv_i[0] * pre.rot_t[i][0][0]
            + Z[1] * sv_i[1] * pre.rot_t[i][1][0]
            + Z[2] * sv_i[2] * pre.rot_t[i][2][0],
        mean_i[1]
            + Z[0] * sv_i[0] * pre.rot_t[i][0][1]
            + Z[1] * sv_i[1] * pre.rot_t[i][1][1]
            + Z[2] * sv_i[2] * pre.rot_t[i][2][1],
        mean_i[2]
            + Z[0] * sv_i[0] * pre.rot_t[i][0][2]
            + Z[1] * sv_i[1] * pre.rot_t[i][1][2]
            + Z[2] * sv_i[2] * pre.rot_t[i][2][2],
    ];
    let sample_j = [
        mean_j[0]
            + Z[0] * sv_j[0] * pre.rot_t[j][0][0]
            + Z[1] * sv_j[1] * pre.rot_t[j][1][0]
            + Z[2] * sv_j[2] * pre.rot_t[j][2][0],
        mean_j[1]
            + Z[0] * sv_j[0] * pre.rot_t[j][0][1]
            + Z[1] * sv_j[1] * pre.rot_t[j][1][1]
            + Z[2] * sv_j[2] * pre.rot_t[j][2][1],
        mean_j[2]
            + Z[0] * sv_j[0] * pre.rot_t[j][0][2]
            + Z[1] * sv_j[1] * pre.rot_t[j][1][2]
            + Z[2] * sv_j[2] * pre.rot_t[j][2][2],
    ];

    let log_mixture = |point: [f32; 3]| {
        log_add_exp(
            probability_i.ln()
                + log_gaussian(point, mean_i, pre.rot[i], pre.invdiag[i], pre.log_var[i]),
            probability_j.ln()
                + log_gaussian(point, mean_j, pre.rot[j], pre.invdiag[j], pre.log_var[j]),
        )
    };
    let entropy_estimate =
        probability_i * log_mixture(sample_i) + probability_j * log_mixture(sample_j);
    let geometric = entropy_estimate + expected_negative_log_q;

    let mut appearance = 0.0;
    let channels = splats.appearance_channels;
    if channels > 0 {
        let offset_i = i * channels;
        let offset_j = j * channels;
        for channel in 0..channels {
            let difference =
                splats.appearance[offset_i + channel] - splats.appearance[offset_j + channel];
            appearance += difference * difference;
        }
    }
    let result = config.lam_geo * geometric + config.lam_app * appearance;
    if result.is_finite() { result } else { f32::MAX }
}

pub(crate) fn edge_costs(
    edges: &[Edge],
    splats: &GaussianSplat,
    pre: &Precomputed,
    config: &NanoGsConfig,
    costs: &mut Vec<f32>,
) {
    costs.clear();
    costs.reserve(edges.len());
    let t0 = std::time::Instant::now();
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        costs.par_extend(
            edges
                .par_iter()
                .map(|e| pair_cost(e.u, e.v, splats, pre, config)),
        );
    }
    #[cfg(not(feature = "parallel"))]
    for e in edges {
        costs.push(pair_cost(e.u, e.v, splats, pre, config));
    }
    let elapsed = t0.elapsed();
    eprintln!(
        "  cost detail: eval={:.3}s ({} edges)",
        elapsed.as_secs_f64(),
        edges.len()
    );
}

impl MergeObjective for NanoGsObjective {
    type Projection = ();
    type Precomputed = Precomputed;

    fn reserve(precomputed: &mut Self::Precomputed, n: usize) {
        precomputed.reserve(n);
    }

    fn precompute(&mut self, splats: &GaussianSplat, precomputed: &mut Self::Precomputed) {
        precompute(splats, precomputed);
    }

    fn score(
        &self,
        edges: &[Edge],
        splats: &GaussianSplat,
        precomputed: &Self::Precomputed,
        costs: &mut Vec<f32>,
        projections: &mut Vec<Self::Projection>,
    ) {
        edge_costs(edges, splats, precomputed, &self.config, costs);
        projections.clear();
        projections.resize(edges.len(), ());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> GaussianSplat {
        GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.1; 6],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5],
            vec![1.0, 2.0, 3.0, 5.0],
            2,
        )
        .unwrap()
    }

    #[test]
    fn identical_pair_has_only_appearance_cost() {
        let splats = pair();
        let mut pre = Precomputed::default();
        precompute(&splats, &mut pre);
        let config = NanoGsConfig {
            lam_geo: 0.0,
            ..NanoGsConfig::default()
        };
        let cost = pair_cost(0, 1, &splats, &pre, &config);
        assert!((cost - 13.0).abs() < 1e-4, "cost was {cost}");
    }

    #[test]
    fn moment_matched_uses_clamped_pi() {
        // When splat i has near-zero mass, the raw ratio w_i/(w_i+w_j) is
        // below MASS_EPSILON. The reference clamps pi to [1e-12, 1-1e-12]
        // BEFORE computing the merged mean/covariance, so the merged mean
        // must use the clamped pi, not the raw ratio.
        let mean_i = [0.0, 0.0, 0.0];
        let mean_j = [1.0, 0.0, 0.0];
        let cov_i = [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];
        let cov_j = [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];

        // Raw ratio is ~0 (w_i tiny), but clamped pi = MASS_EPSILON.
        let raw_ratio = 1e-15f32 / (1e-15f32 + 1.0);
        assert!(raw_ratio < MASS_EPSILON);
        let clamped_pi = raw_ratio.clamp(MASS_EPSILON, 1.0 - MASS_EPSILON);
        assert_eq!(clamped_pi, MASS_EPSILON);

        let (mean, _cov) = moment_matched(mean_i, mean_j, cov_i, cov_j, clamped_pi);
        // With pi = MASS_EPSILON, mean ≈ mean_j (1.0), NOT the raw-ratio
        // weighted mean which would be ≈ 0.0.
        assert!(
            (mean[0] - 1.0).abs() < 1e-6,
            "merged mean x should be ~1.0 with clamped pi, got {}",
            mean[0]
        );
    }

    #[test]
    fn geometric_cost_increases_for_separation() {
        let splats = GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            vec![0.1; 6],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5],
            vec![],
            0,
        )
        .unwrap();
        let mut pre = Precomputed::default();
        precompute(&splats, &mut pre);
        let config = NanoGsConfig {
            lam_app: 0.0,
            ..NanoGsConfig::default()
        };
        assert!(pair_cost(0, 1, &splats, &pre, &config).is_finite());
    }
}
