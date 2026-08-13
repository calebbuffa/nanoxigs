//! Unit-quaternion utilities: normalization and conversion to/from rotation
//! matrices. Quaternions are stored in `[w, x, y, z]` order.

use super::mat3::Mat3;

/// Minimum norm accepted before treating a quaternion as zero.
const NORM_EPS: f32 = 1e-12;

/// Normalizes a quaternion in place to unit length, guarding against the
/// zero quaternion.
#[inline]
pub(crate) fn normalize(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > NORM_EPS {
        let inv = 1.0 / n;
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Converts a unit quaternion `[w,x,y,z]` to its rotation matrix (row-major).
#[inline]
pub(crate) fn to_rotmat(q: [f32; 4]) -> Mat3 {
    let [w, x, y, z] = q;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;

    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

/// Converts a rotation matrix (row-major) to a normalized quaternion
/// `[w,x,y,z]` using Shepperd's method, which is numerically robust across
/// all rotation angles.
#[inline]
pub(crate) fn from_rotmat(r: Mat3) -> [f32; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q;

    if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0; // s = 4 w
        q = [
            0.25 * s,
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
        ];
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0; // s = 4 x
        q = [
            (r[2][1] - r[1][2]) / s,
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
        ];
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0; // s = 4 y
        q = [
            (r[0][2] - r[2][0]) / s,
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
        ];
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0; // s = 4 z
        q = [
            (r[1][0] - r[0][1]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[1][2] + r[2][1]) / s,
            0.25 * s,
        ];
    }

    normalize(q)
}

#[cfg(test)]
mod tests {
    use super::super::mat3::{det, matvec, mul, transpose};
    use super::*;

    fn rotmat_orthonormal(r: Mat3) -> bool {
        let id = mul(r, transpose(r));
        id.iter().enumerate().all(|(i, row)| {
            row.iter().enumerate().all(|(j, v)| {
                let want = if i == j { 1.0 } else { 0.0 };
                (*v - want).abs() < 1e-5
            })
        })
    }

    #[test]
    fn roundtrip_identity() {
        let q = [1.0, 0.0, 0.0, 0.0];
        let r = to_rotmat(q);
        let q2 = from_rotmat(r);
        for k in 0..4 {
            assert!((q[k] - q2[k]).abs() < 1e-5);
        }
    }

    #[test]
    fn roundtrip_random_quats() {
        // Deterministic LCG sequence for reproducibility.
        let mut state: u64 = 0xdead_beef_cafe_f00d;
        for _ in 0..100 {
            let mut v = [0.0f32; 4];
            for c in v.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                *c = (((state >> 40) as f32) / (1u64 << 24) as f32) * 2.0 - 1.0;
            }
            let mut q = normalize(v);
            let r = to_rotmat(q);
            assert!(rotmat_orthonormal(r), "rotation must be orthonormal");
            assert!((det(r) - 1.0).abs() < 1e-5, "rotation must be proper");
            let mut q2 = from_rotmat(r);
            // Quaternions q and -q represent the same rotation: canonicalize
            // both to w >= 0 before comparing.
            if q[0] < 0.0 {
                q = [-q[0], -q[1], -q[2], -q[3]];
            }
            if q2[0] < 0.0 {
                q2 = [-q2[0], -q2[1], -q2[2], -q2[3]];
            }
            for k in 0..4 {
                assert!((q[k] - q2[k]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn known_rotation_90deg_about_z() {
        // 90° about Z: q = cos(45°), sin(45°)k
        let q = [
            core::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            core::f32::consts::FRAC_1_SQRT_2,
        ];
        let r = to_rotmat(q);
        let e_x = [1.0, 0.0, 0.0];
        let e_y = matvec(r, e_x);
        assert!((e_y[0]).abs() < 1e-5);
        assert!((e_y[1] - 1.0).abs() < 1e-5);
        assert!((e_y[2]).abs() < 1e-5);
    }

    #[test]
    fn normalize_zero_quat() {
        let q = normalize([0.0, 0.0, 0.0, 0.0]);
        assert_eq!(q, [1.0, 0.0, 0.0, 0.0]);
    }
}
