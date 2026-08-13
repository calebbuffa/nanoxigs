//! Splat merge operators.
//!
//! A `SplatOperator` fuses a batch of disjoint pairs into a reduced splat set.
//! The default `MpmmOperator` implements Mass-Preserving Moment Matching
//! (MPMM, Eqs. 7–11).

use super::SplatOperator;
use crate::core::{Edge, Error, GaussianSplat};
use crate::math::{mat3, quat};

/// Mass weight floor used to keep ratios finite.
const EPS_W: f32 = 1e-12;
/// Minimal eigenvalue before `sqrt` (positive-definite floor).
const EVAL_FLOOR: f32 = 1e-18;
/// Covariance SPD stabilizer: `+ eps I` after symmetrization.
const EPS_C: f32 = 1e-8;

/// Mass-Preserving Moment Matching (MPMM) operator (the NanoGS default).
///
/// Fuses a pair (i, j) into m:
///
///   w_i = (2*pi)^(3/2) * alpha_i * prod_k s_{i,k},   W = w_i + w_j     (Eq. 7)
///   mu_m = (w_i mu_i + w_j mu_j) / W                                    (Eq. 8)
///   Sig_m = [w_i(Sig_i + d_i d_i^T) + w_j(Sig_j + d_j d_j^T)] / W     (Eq. 9/10)
///   alpha_m = 1 - (1 - alpha_i)(1 - alpha_j)   (Porter-Duff source-over) (Eq. 11)
///
/// where d_k = mu_k - mu_m. The fused covariance is re-parameterized into
/// (quaternion, linear scales) by symmetric eigendecomposition.
#[derive(Debug, Default)]
pub struct MpmmOperator;

/// Fuses splats `i` and `j` into a single splat (MPMM, Eqs. 7–11), appending
/// the result to `out`.
fn merge_pair(
    i: u32,
    j: u32,
    splats: &GaussianSplat,
    out: &mut GaussianSplat,
) -> Result<(), Error> {
    let i = i as usize;
    let j = j as usize;

    let mu_i = splats.position(i);
    let mu_j = splats.position(j);
    let s_i = splats.scale(i);
    let s_j = splats.scale(j);
    let q_i = splats.rotation(i);
    let q_j = splats.rotation(j);
    let a_i = splats.opacities[i];
    let a_j = splats.opacities[j];

    // Mass weights (Eq. 7).
    let two_pi_1_5 = (2.0 * core::f32::consts::PI).powf(1.5);
    let w_i = two_pi_1_5 * a_i * (s_i[0] * s_i[1] * s_i[2]) + EPS_W;
    let w_j = two_pi_1_5 * a_j * (s_j[0] * s_j[1] * s_j[2]) + EPS_W;
    let w = w_i + w_j;

    // Mass-weighted mean (Eq. 8).
    let mu_m = [
        (w_i * mu_i[0] + w_j * mu_j[0]) / w,
        (w_i * mu_i[1] + w_j * mu_j[1]) / w,
        (w_i * mu_i[2] + w_j * mu_j[2]) / w,
    ];

    // Covariances and dispersion (Eqs. 9–10).
    let d_i = [mu_i[0] - mu_m[0], mu_i[1] - mu_m[1], mu_i[2] - mu_m[2]];
    let d_j = [mu_j[0] - mu_m[0], mu_j[1] - mu_m[1], mu_j[2] - mu_m[2]];
    let oi = mat3::outer(d_i);
    let oj = mat3::outer(d_j);

    // Preserve the weighted second moment of the two-Gaussian mixture.
    let r_i = quat::to_rotmat(q_i);
    let r_j = quat::to_rotmat(q_j);
    let cov_i = mat3::cov_from_rot_sq(r_i, [s_i[0] * s_i[0], s_i[1] * s_i[1], s_i[2] * s_i[2]]);
    let cov_j = mat3::cov_from_rot_sq(r_j, [s_j[0] * s_j[0], s_j[1] * s_j[1], s_j[2] * s_j[2]]);
    let mut sig_m = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            sig_m[r][c] = (w_i * (cov_i[r][c] + oi[r][c]) + w_j * (cov_j[r][c] + oj[r][c])) / w;
        }
    }
    let sig_m = mat3::add_scaled_i(mat3::symmetrize(sig_m), EPS_C);

    // Re-parameterize: Sig_m = R diag(s_m^2) R^T with descending eigenvalues.
    let eig = mat3::sym_eigendecomp(sig_m)?;
    let scales = [
        eig.values[0].max(EVAL_FLOOR).sqrt(),
        eig.values[1].max(EVAL_FLOOR).sqrt(),
        eig.values[2].max(EVAL_FLOOR).sqrt(),
    ];
    let quat_m = quat::from_rotmat(eig.vectors);

    // Opacity composition: source-over / probability union (Eq. 11).
    let opacity = 1.0 - (1.0 - a_i) * (1.0 - a_j);

    // Append the fused splat to the output buffers.
    out.positions.extend_from_slice(&mu_m);
    out.scales.extend_from_slice(&scales);
    out.rotations.extend_from_slice(&quat_m);
    out.opacities.push(opacity);

    // Mass-weighted appearance (Eq. 8).
    let c = splats.appearance_channels;
    if c > 0 {
        let off_i = i * c;
        let off_j = j * c;

        for k in 0..c {
            let f = (w_i * splats.appearance[off_i + k] + w_j * splats.appearance[off_j + k]) / w;
            out.appearance.push(f);
        }
    }

    Ok(())
}

/// Reusable scratch for [`MpmmOperator`].
#[derive(Debug, Default)]
pub struct MpmmScratch;

impl SplatOperator for MpmmOperator {
    type Projection = ();
    type Scratch = MpmmScratch;

    fn merge_pairs(
        &mut self,
        splats: &GaussianSplat,
        pairs: &[Edge],
        _projections: &[Self::Projection],
        _scratch: &mut Self::Scratch,
        out: &mut GaussianSplat,
    ) -> Result<(), Error> {
        let c = splats.appearance_channels;
        let n = splats.len();

        out.positions.clear();
        out.scales.clear();
        out.rotations.clear();
        out.opacities.clear();
        out.appearance.clear();
        out.appearance_channels = c;
        out.positions.reserve(n * 3);
        out.scales.reserve(n * 3);
        out.rotations.reserve(n * 4);
        out.opacities.reserve(n);
        out.appearance.reserve(n * c);

        // Mark used endpoints.
        let mut used = vec![false; n];
        for &e in pairs {
            used[e.u as usize] = true;
            used[e.v as usize] = true;
        }

        // Copy kept splats.
        for (idx, &kept) in used.iter().enumerate() {
            if !kept {
                let p = idx * 3;
                out.positions.extend_from_slice(&splats.positions[p..p + 3]);
                out.scales.extend_from_slice(&splats.scales[p..p + 3]);
                let r = idx * 4;
                out.rotations.extend_from_slice(&splats.rotations[r..r + 4]);
                out.opacities.push(splats.opacities[idx]);
                if c > 0 {
                    let a = idx * c;
                    out.appearance
                        .extend_from_slice(&splats.appearance[a..a + c]);
                }
            }
        }

        // Append merged splats.
        for &e in pairs {
            merge_pair(e.u, e.v, splats, out)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_splats() -> GaussianSplat {
        GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5],
            vec![],
            0,
        )
        .unwrap()
    }

    #[test]
    fn identical_splats_merge_to_themselves() {
        let s = GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5],
            vec![],
            0,
        )
        .unwrap();
        let mut out = GaussianSplat::default();
        merge_pair(0, 1, &s, &mut out).unwrap();
        assert_eq!(out.len(), 1);
        assert!(out.position(0)[0].abs() < 1e-6);
        assert!((out.scale(0)[0] - 0.2).abs() < 1e-5);
        assert!((out.rotation(0)[0] - 1.0).abs() < 1e-5);
        // Eq. 11 with equal opacities: 1 - (1-0.5)^2 = 0.75.
        assert!((out.opacity(0) - 0.75).abs() < 1e-6);
    }

    #[test]
    fn opacity_is_probability_union() {
        let s = GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.2, 0.4],
            vec![],
            0,
        )
        .unwrap();
        let mut out = GaussianSplat::default();
        merge_pair(0, 1, &s, &mut out).unwrap();
        assert!((out.opacity(0) - (1.0 - 0.8 * 0.6)).abs() < 1e-6);
    }

    #[test]
    fn separated_splats_dispersion_expands_covariance() {
        let s = two_splats();
        // Same shape as each original, but means separated by 1 unit: the
        // merged variance along x must exceed the original variance.
        let mut out = GaussianSplat::default();
        merge_pair(0, 1, &s, &mut out).unwrap();
        let merged_var_x = out.scale(0)[0] * out.scale(0)[0];
        let orig_var = 0.1f32 * 0.1;
        assert!(
            merged_var_x > orig_var * 1.5,
            "dispersion term must expand variance, merged {merged_var_x} vs {orig_var}"
        );
    }

    #[test]
    fn merge_pairs_reduces_count_and_preserves_kept() {
        let s = GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5, 0.5],
            vec![],
            0,
        )
        .unwrap();
        let mut out = GaussianSplat::default();
        let mut op = MpmmOperator;
        let mut scratch = MpmmScratch;
        op.merge_pairs(&s, &[Edge { u: 0, v: 1 }], &[], &mut scratch, &mut out)
            .unwrap();
        assert_eq!(out.len(), 2);
        // Kept splats are emitted first, then merged splats appended.
        assert_eq!(out.position(0), [2.0, 0.0, 0.0]);
        assert_eq!(out.position(1)[0], 0.5); // merged mean of 0 and 1
    }

    #[test]
    fn appearance_is_mass_weighted() {
        let s = GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.5],
            vec![1.0, 2.0, 11.0, 12.0],
            2,
        )
        .unwrap();
        // Equal masses -> plain average.
        let mut out = GaussianSplat::default();
        merge_pair(0, 1, &s, &mut out).unwrap();
        assert!((out.appearance(0, 0) - 6.0).abs() < 1e-4);
        assert!((out.appearance(0, 1) - 7.0).abs() < 1e-4);
    }
}
