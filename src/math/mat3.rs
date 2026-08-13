//! Dense 3×3 matrix helpers and a closed-form symmetric eigendecomposition.
//!
//! All hot-path matrices in this crate are 3×3 (`[[f32; 3]; 3]`, row-major),
//! so a fixed-size type with inline functions keeps the compiler in full
//! control of register allocation and auto-vectorization. No allocation, no
//! generic linear-algebra dependency.

use crate::core::error::Error;

/// Row-major 3×3 matrix.
pub(crate) type Mat3 = [[f32; 3]; 3];

/// Symmetric eigendecomposition result.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SymEig {
    /// Orthonormal, right-handed rotation whose columns are the eigenvectors:
    /// `a = vectors * diag(values) * vectors^T`.
    pub vectors: Mat3,
    /// Eigenvalues in descending order: `values[0] >= values[1] >= values[2]`.
    pub values: [f32; 3],
}

/// Smallest magnitude used to detect a (numerically) diagonal matrix in the
/// eigensolver.
const DIAG_EPS: f32 = 1e-14;

#[inline]
pub(crate) fn mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut out = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
pub(crate) fn transpose(a: Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

/// `A v` (matrix times column vector), used by the quaternion tests.
#[cfg(test)]
#[inline]
pub(crate) fn matvec(a: Mat3, v: [f32; 3]) -> [f32; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// `v^T A`: row-vector times matrix, returning a row.
#[inline]
pub(crate) fn vecmat(v: [f32; 3], a: Mat3) -> [f32; 3] {
    [
        v[0] * a[0][0] + v[1] * a[1][0] + v[2] * a[2][0],
        v[0] * a[0][1] + v[1] * a[1][1] + v[2] * a[2][1],
        v[0] * a[0][2] + v[1] * a[1][2] + v[2] * a[2][2],
    ]
}

/// `v v^T` (outer product).
#[inline]
pub(crate) fn outer(v: [f32; 3]) -> Mat3 {
    [
        [v[0] * v[0], v[0] * v[1], v[0] * v[2]],
        [v[1] * v[0], v[1] * v[1], v[1] * v[2]],
        [v[2] * v[0], v[2] * v[1], v[2] * v[2]],
    ]
}

/// `a + s * I`.
#[inline]
pub(crate) fn add_scaled_i(a: Mat3, s: f32) -> Mat3 {
    [
        [a[0][0] + s, a[0][1], a[0][2]],
        [a[1][0], a[1][1] + s, a[1][2]],
        [a[2][0], a[2][1], a[2][2] + s],
    ]
}

/// `(a + a^T) / 2`.
#[inline]
pub(crate) fn symmetrize(a: Mat3) -> Mat3 {
    [
        [
            a[0][0],
            0.5 * (a[0][1] + a[1][0]),
            0.5 * (a[0][2] + a[2][0]),
        ],
        [
            0.5 * (a[1][0] + a[0][1]),
            a[1][1],
            0.5 * (a[1][2] + a[2][1]),
        ],
        [
            0.5 * (a[2][0] + a[0][2]),
            0.5 * (a[2][1] + a[1][2]),
            a[2][2],
        ],
    ]
}

/// `R diag(v) R^T`: covariance formed from a rotation and axis variances
/// (paper Eq. (3) and Eq. (9) covariance construction).
#[inline]
pub(crate) fn cov_from_rot_sq(r: Mat3, v: [f32; 3]) -> Mat3 {
    // Scale columns of R by v, then multiply by R^T.
    let rd = [
        [r[0][0] * v[0], r[0][1] * v[1], r[0][2] * v[2]],
        [r[1][0] * v[0], r[1][1] * v[1], r[1][2] * v[2]],
        [r[2][0] * v[0], r[2][1] * v[1], r[2][2] * v[2]],
    ];
    mul(rd, transpose(r))
}

/// Determinant of a 3×3 matrix (closed form).
#[inline]
pub(crate) fn det(a: Mat3) -> f32 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

#[inline]
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm2(v: [f32; 3]) -> f32 {
    dot(v, v)
}

/// Unit vector in the null space of `a - lambda I` (a 3×3 symmetric matrix).
///
/// The rows of `a - lambda I` are nearly parallel when `lambda` is an
/// eigenvalue, so we take cross products of each pair of rows and keep the
/// one with the largest magnitude — the most numerically stable null-space
/// direction.
fn null_vec(a: Mat3, lambda: f32) -> [f32; 3] {
    let r0 = [a[0][0] - lambda, a[0][1], a[0][2]];
    let r1 = [a[1][0], a[1][1] - lambda, a[1][2]];
    let r2 = [a[2][0], a[2][1], a[2][2] - lambda];

    let c01 = cross(r0, r1);
    let c12 = cross(r1, r2);
    let c20 = cross(r2, r0);

    let n01 = norm2(c01);
    let n12 = norm2(c12);
    let n20 = norm2(c20);

    let (best, n) = if n01 >= n12 && n01 >= n20 {
        (c01, n01)
    } else if n12 >= n20 {
        (c12, n12)
    } else {
        (c20, n20)
    };

    if n > 0.0 {
        let inv = 1.0 / n.sqrt();
        [best[0] * inv, best[1] * inv, best[2] * inv]
    } else {
        [1.0, 0.0, 0.0]
    }
}

/// Closed-form symmetric 3×3 eigendecomposition.
///
/// Eigenvalues are computed via the trigonometric form of the characteristic
/// polynomial (Kopp, "Efficient numerical diagonalization of hermitian 3x3
/// matrices", arXiv:physics/0610206). Eigenvectors follow from null-space cross
/// products, with the third vector built as `v3 = v1 × v2` so the result is
/// always an orthonormal, right-handed rotation.
///
/// Returns `Error::Numerical` only if the off-diagonal portion is nonzero but
/// the scaling factor `p` underflows, which cannot happen for finite input.
pub(crate) fn sym_eigendecomp(a: Mat3) -> Result<SymEig, Error> {
    // Invariants of the symmetric matrix (Kopp eqs. 22-24).
    let a01 = a[0][1];
    let a02 = a[0][2];
    let a12 = a[1][2];
    let p1 = a02 * a02 + a12 * a12 + a01 * a01;
    let tr = a[0][0] + a[1][1] + a[2][2];
    let q = tr / 3.0;

    let d0 = a[0][0] - q;
    let d1 = a[1][1] - q;
    let d2 = a[2][2] - q;
    let p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
    let p = (p2 / 6.0).sqrt();

    if p < DIAG_EPS {
        // Numerically diagonal: eigenvalues are the diagonal entries.
        let mut values = [a[0][0], a[1][1], a[2][2]];
        sort_descending(&mut values);
        return Ok(SymEig {
            vectors: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            values,
        });
    }

    // B = (A - qI) / p
    let b = [
        [d0 / p, a01 / p, a02 / p],
        [a01 / p, d1 / p, a12 / p],
        [a02 / p, a12 / p, d2 / p],
    ];
    let r = (0.5 * det(b)).clamp(-1.0, 1.0);
    let phi = r.acos() / 3.0;

    // Eigenvalues from the trigonometric solution.
    let two_p = 2.0 * p;
    // cos(phi + 2pi/3), where 2pi/3 = 2.094395102...
    let third_pi = core::f32::consts::PI * 2.0 / 3.0;
    let e1 = q + two_p * phi.cos();
    let e3 = q + two_p * (phi + third_pi).cos();
    let e2 = tr - e1 - e3; // trace is the sum of eigenvalues

    let mut values = [e1, e2, e3];
    sort_descending(&mut values);

    // Eigenvectors: v3 = v1 x v2 guarantees orthonormality + right-handedness.
    let v1 = null_vec(a, values[0]);
    let mut v2 = null_vec(a, values[1]);
    // Orthogonalize v2 against v1 to counter floating-point drift.
    let d = dot(v1, v2);
    v2 = [v2[0] - d * v1[0], v2[1] - d * v1[1], v2[2] - d * v1[2]];
    let n2 = norm2(v2);
    if n2 > 0.0 {
        let inv = 1.0 / n2.sqrt();
        v2 = [v2[0] * inv, v2[1] * inv, v2[2] * inv];
    } else {
        // Degenerate (repeated eigenvalue): pick any vector orthogonal to v1.
        v2 = if v1[0].abs() < v1[1].abs() && v1[0].abs() < v1[2].abs() {
            cross([1.0, 0.0, 0.0], v1)
        } else if v1[1].abs() < v1[2].abs() {
            cross([0.0, 1.0, 0.0], v1)
        } else {
            cross([0.0, 0.0, 1.0], v1)
        };
    }
    let v3 = cross(v1, v2);

    // Columns of `vectors` are the eigenvectors: v1, v2, v3.
    let vectors = [
        [v1[0], v2[0], v3[0]],
        [v1[1], v2[1], v3[1]],
        [v1[2], v2[2], v3[2]],
    ];

    Ok(SymEig { vectors, values })
}

fn sort_descending(v: &mut [f32; 3]) {
    // Small insertion sort for three elements.
    if v[0] < v[1] {
        v.swap(0, 1);
    }
    if v[1] < v[2] {
        v.swap(1, 2);
        if v[0] < v[1] {
            v.swap(0, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symmetric(a: [[f32; 3]; 3]) -> Mat3 {
        symmetrize(a)
    }

    #[test]
    fn eigensolver_diagonal() {
        let a = symmetric([[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]);
        let e = sym_eigendecomp(a).unwrap();
        assert!((e.values[0] - 4.0).abs() < 1e-3);
        assert!((e.values[1] - 2.0).abs() < 1e-3);
        assert!((e.values[2] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn eigensolver_random_reconstruct() {
        // A random seed for reproducibility.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..500 {
            // Deterministic pseudo-random symmetric matrix with positive diagonal bias.
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let rnd = |s: &mut u64| -> f32 {
                *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((*s >> 40) as f32) / (1u64 << 24) as f32
            };
            let m = symmetric([
                [
                    2.0 * rnd(&mut state) + 1.0,
                    rnd(&mut state),
                    rnd(&mut state),
                ],
                [
                    rnd(&mut state),
                    2.0 * rnd(&mut state) + 1.0,
                    rnd(&mut state),
                ],
                [
                    rnd(&mut state),
                    rnd(&mut state),
                    2.0 * rnd(&mut state) + 1.0,
                ],
            ]);
            let e = sym_eigendecomp(m).unwrap();
            // A*v = lambda*v for each eigenvector (columns of `vectors`).
            for k in 0..3 {
                let v = [e.vectors[0][k], e.vectors[1][k], e.vectors[2][k]];
                let av = matvec(m, v);
                let lv = [e.values[k] * v[0], e.values[k] * v[1], e.values[k] * v[2]];
                let err = (av[0] - lv[0])
                    .abs()
                    .max((av[1] - lv[1]).abs())
                    .max((av[2] - lv[2]).abs());
                assert!(err < 1e-2, "A*v != lambda*v, err={err}");
            }
            // Descending order.
            assert!(e.values[0] >= e.values[1] && e.values[1] >= e.values[2]);
            // Right-handed + orthonormal.
            assert!((det(e.vectors) - 1.0).abs() < 1e-3);
            let vt = transpose(e.vectors);
            let id = mul(e.vectors, vt);
            for (i, row) in id.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((*v - want).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn ln_det_matches_eigenvalues() {
        let m = symmetric([[3.0, 1.0, 0.5], [1.0, 2.0, 0.25], [0.5, 0.25, 1.0]]);
        let e = sym_eigendecomp(m).unwrap();
        let product = e.values[0] * e.values[1] * e.values[2];
        // ln|det(M)| = sum_k ln(lambda_k); verify via det = product of eigenvalues.
        assert!((det(m) - product).abs() < 1e-4);
    }

    #[test]
    fn outer_matches_definition() {
        let v = [1.0, 2.0, 3.0];
        let o = outer(v);
        assert_eq!(o[1][2], 6.0);
        assert_eq!(o[2][0], 3.0);
    }
}
