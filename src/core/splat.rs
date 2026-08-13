//! In-memory activated Gaussian splat set and a zero-copy borrowed view.
//!
//! "Activated" means the attributes are in the form used by the math in the
//! paper (arXiv:2603.16103, Section 3): linear scales `s > 0`, opacity
//! `alpha in [0, 1]`, and unit quaternions `[w, x, y, z]`. The standard 3DGS
//! storage encoding (log-scale, logit-opacity, unnormalized quaternion) is
//! converted to this form by [`crate::math::exp_scale`],
//! [`crate::math::sigmoid`], and [`crate::math::normalize_quat`].
//!
//! Buffers use a flat, structure-of-arrays layout (`N * K` contiguous `f32`
//! values per attribute) — the layout used by high-performance splat tooling —
//! which keeps the hot path SIMD-friendly, lets the k-d-tree consume `&[f32]`
//! views directly, and keeps allocation count low.

use crate::core::error::Error;

/// A set of activated Gaussian splats with optional appearance features
/// (e.g. spherical-harmonic coefficients).
///
/// `len` is the number of splats `N`; every non-appearance buffer has
/// `N * K` elements (`K = 3` for positions/scales, `K = 4` for rotations,
/// `K = 1` for opacities). The appearance buffer has `N * C` elements where
/// `C` is `appearance_channels`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GaussianSplat {
    /// Splat centers, `N * 3` values laid out `[x0, y0, z0, x1, y1, z1, ...]`.
    pub positions: Vec<f32>,
    /// Linear scale components, `N * 3` values `[sx0, sy0, sz0, ...]`, all `> 0`.
    pub scales: Vec<f32>,
    /// Unit quaternions in `[w, x, y, z]` order, `N * 4` values.
    pub rotations: Vec<f32>,
    /// Opacities in `[0, 1]`, `N` values.
    pub opacities: Vec<f32>,
    /// Appearance feature buffer, `N * C` values; empty when `C == 0`.
    pub appearance: Vec<f32>,
    /// Number of appearance channels `C` per splat.
    pub appearance_channels: usize,
}

/// A zero-copy borrowed view over a caller's flat splat buffers.
///
/// Construct one from your own `&[f32]` buffers (no copy) or via
/// [`GaussianSplat::view`] for an owned set. The algorithm reads directly
/// from these slices.
#[derive(Debug, Clone, Copy)]
pub struct GaussianSplatView<'a> {
    /// Splat centers, `N * 3` values.
    pub positions: &'a [f32],
    /// Linear scale components, `N * 3` values.
    pub scales: &'a [f32],
    /// Unit quaternions in `[w, x, y, z]` order, `N * 4` values.
    pub rotations: &'a [f32],
    /// Opacities in `[0, 1]`, `N` values.
    pub opacities: &'a [f32],
    /// Appearance feature buffer, `N * C` values; empty when `C == 0`.
    pub appearance: &'a [f32],
    /// Number of appearance channels `C` per splat.
    pub appearance_channels: usize,
}

impl<'a> GaussianSplatView<'a> {
    /// Builds a view, validating only the shape invariants (cheap; does not
    /// inspect values).
    pub fn new(
        positions: &'a [f32],
        scales: &'a [f32],
        rotations: &'a [f32],
        opacities: &'a [f32],
        appearance: &'a [f32],
        appearance_channels: usize,
    ) -> Result<Self, Error> {
        let n = positions.len() / 3;
        if !positions.len().is_multiple_of(3) || n == 0 {
            return Err(Error::Empty);
        }
        if scales.len() != n * 3 {
            return Err(Error::LengthMismatch {
                expected: n * 3,
                actual: scales.len(),
            });
        }
        if rotations.len() != n * 4 {
            return Err(Error::LengthMismatch {
                expected: n * 4,
                actual: rotations.len(),
            });
        }
        if opacities.len() != n {
            return Err(Error::LengthMismatch {
                expected: n,
                actual: opacities.len(),
            });
        }
        if appearance.len() != n * appearance_channels {
            return Err(Error::AppearanceLayout);
        }
        Ok(Self {
            positions,
            scales,
            rotations,
            opacities,
            appearance,
            appearance_channels,
        })
    }

    /// Number of splats.
    #[inline]
    pub fn len(&self) -> usize {
        self.positions.len() / 3
    }

    /// True when the set contains no splats.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// Position of splat `i` as a 3-vector.
    #[inline]
    pub fn position(&self, i: usize) -> [f32; 3] {
        let base = i * 3;
        [
            self.positions[base],
            self.positions[base + 1],
            self.positions[base + 2],
        ]
    }

    /// Scale of splat `i` as a 3-vector.
    #[inline]
    pub fn scale(&self, i: usize) -> [f32; 3] {
        let base = i * 3;
        [
            self.scales[base],
            self.scales[base + 1],
            self.scales[base + 2],
        ]
    }

    /// Rotation quaternion of splat `i` as `[w, x, y, z]`.
    #[inline]
    pub fn rotation(&self, i: usize) -> [f32; 4] {
        let base = i * 4;
        [
            self.rotations[base],
            self.rotations[base + 1],
            self.rotations[base + 2],
            self.rotations[base + 3],
        ]
    }

    /// Opacity of splat `i`.
    #[inline]
    pub fn opacity(&self, i: usize) -> f32 {
        self.opacities[i]
    }

    /// Appearance channel `c` of splat `i`.
    #[inline]
    pub fn appearance(&self, i: usize, c: usize) -> f32 {
        self.appearance[i * self.appearance_channels + c]
    }
}

impl GaussianSplat {
    /// Builds a splat set, validating all shape invariants (see [`Self::validate`]).
    pub fn new(
        positions: Vec<f32>,
        scales: Vec<f32>,
        rotations: Vec<f32>,
        opacities: Vec<f32>,
        appearance: Vec<f32>,
        appearance_channels: usize,
    ) -> Result<Self, Error> {
        let s = Self {
            positions,
            scales,
            rotations,
            opacities,
            appearance,
            appearance_channels,
        };
        s.validate()?;
        Ok(s)
    }

    /// Creates a splat set from per-splat accessor closures without validating
    /// (use [`Self::validate`] if the inputs are untrusted).
    pub fn from_fn(
        n: usize,
        appearance_channels: usize,
        mut position: impl FnMut(usize) -> [f32; 3],
        mut scale: impl FnMut(usize) -> [f32; 3],
        mut rotation: impl FnMut(usize) -> [f32; 4],
        mut opacity: impl FnMut(usize) -> f32,
        mut appearance: impl FnMut(usize, usize) -> f32,
    ) -> Self {
        let mut positions = Vec::with_capacity(n * 3);
        let mut scales = Vec::with_capacity(n * 3);
        let mut rotations = Vec::with_capacity(n * 4);
        let mut opacities = Vec::with_capacity(n);
        let mut app = Vec::with_capacity(n * appearance_channels);
        for i in 0..n {
            positions.extend_from_slice(&position(i));
            scales.extend_from_slice(&scale(i));
            rotations.extend_from_slice(&rotation(i));
            opacities.push(opacity(i));
            for c in 0..appearance_channels {
                app.push(appearance(i, c));
            }
        }
        Self {
            positions,
            scales,
            rotations,
            opacities,
            appearance: app,
            appearance_channels,
        }
    }

    /// Starts a [`GaussianSplatBuilder`].
    pub fn builder() -> GaussianSplatBuilder {
        GaussianSplatBuilder::default()
    }

    /// Zero-cost borrowed view over this set (no copy).
    pub fn view(&self) -> GaussianSplatView<'_> {
        GaussianSplatView {
            positions: &self.positions,
            scales: &self.scales,
            rotations: &self.rotations,
            opacities: &self.opacities,
            appearance: &self.appearance,
            appearance_channels: self.appearance_channels,
        }
    }

    /// Number of splats.
    #[inline]
    pub fn len(&self) -> usize {
        self.positions.len() / 3
    }

    /// True when the set contains no splats.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// True when the splat set carries appearance features.
    #[inline]
    pub fn has_appearance(&self) -> bool {
        self.appearance_channels > 0
    }

    /// Cheap shape check: buffer lengths are consistent with `len` and
    /// `appearance_channels`. Does not inspect values.
    pub fn check_sizes(&self) -> bool {
        let n = self.positions.len() / 3;
        self.positions.len().is_multiple_of(3)
            && self.scales.len() == n * 3
            && self.rotations.len() == n * 4
            && self.opacities.len() == n
            && self.appearance.len() == n * self.appearance_channels
    }

    /// Full validation: shape (see [`Self::check_sizes`]) plus finiteness,
    /// positive scales, opacities in `[0, 1]`.
    pub fn validate(&self) -> Result<(), Error> {
        if self.is_empty() {
            return Err(Error::Empty);
        }
        if !self.check_sizes() {
            return Err(Error::LengthMismatch {
                expected: self.len() * 3,
                actual: self.scales.len(),
            });
        }
        for v in &self.positions {
            if !v.is_finite() {
                return Err(Error::NonFinite("positions"));
            }
        }
        for &s in &self.scales {
            if !s.is_finite() {
                return Err(Error::NonFinite("scales"));
            }
            if s <= 0.0 {
                return Err(Error::NegativeScale);
            }
        }
        for &r in &self.rotations {
            if !r.is_finite() {
                return Err(Error::NonFinite("rotations"));
            }
        }
        for &a in &self.opacities {
            if !a.is_finite() {
                return Err(Error::NonFinite("opacities"));
            }
            if !(0.0..=1.0).contains(&a) {
                return Err(Error::OpacityOutOfRange);
            }
        }
        for &f in &self.appearance {
            if !f.is_finite() {
                return Err(Error::NonFinite("appearance"));
            }
        }
        Ok(())
    }

    // ---- Per-splat accessors ----

    /// Position of splat `i` as a 3-vector.
    #[inline]
    pub fn position(&self, i: usize) -> [f32; 3] {
        let base = i * 3;
        [
            self.positions[base],
            self.positions[base + 1],
            self.positions[base + 2],
        ]
    }

    /// Scale of splat `i` as a 3-vector.
    #[inline]
    pub fn scale(&self, i: usize) -> [f32; 3] {
        let base = i * 3;
        [
            self.scales[base],
            self.scales[base + 1],
            self.scales[base + 2],
        ]
    }

    /// Rotation quaternion of splat `i` as `[w, x, y, z]`.
    #[inline]
    pub fn rotation(&self, i: usize) -> [f32; 4] {
        let base = i * 4;
        [
            self.rotations[base],
            self.rotations[base + 1],
            self.rotations[base + 2],
            self.rotations[base + 3],
        ]
    }

    /// Opacity of splat `i`.
    #[inline]
    pub fn opacity(&self, i: usize) -> f32 {
        self.opacities[i]
    }

    /// Appearance channel `c` of splat `i`.
    #[inline]
    pub fn appearance(&self, i: usize, c: usize) -> f32 {
        self.appearance[i * self.appearance_channels + c]
    }

    // ---- Iterators ----

    /// Iterator over positions as 3-vectors.
    pub fn iter_positions(&self) -> impl ExactSizeIterator<Item = [f32; 3]> + '_ {
        self.positions.chunks_exact(3).map(|c| [c[0], c[1], c[2]])
    }

    /// Iterator over scales as 3-vectors.
    pub fn iter_scales(&self) -> impl ExactSizeIterator<Item = [f32; 3]> + '_ {
        self.scales.chunks_exact(3).map(|c| [c[0], c[1], c[2]])
    }

    /// Iterator over rotation quaternions as `[w, x, y, z]`.
    pub fn iter_rotations(&self) -> impl ExactSizeIterator<Item = [f32; 4]> + '_ {
        self.rotations
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
    }
}

/// Ergonomically constructs [`GaussianSplat`] splat-by-splat.
#[derive(Debug, Clone, Default)]
pub struct GaussianSplatBuilder {
    positions: Vec<f32>,
    scales: Vec<f32>,
    rotations: Vec<f32>,
    opacities: Vec<f32>,
    appearance: Vec<f32>,
    appearance_channels: usize,
}

impl GaussianSplatBuilder {
    /// Number of splats accumulated so far.
    pub fn len(&self) -> usize {
        self.opacities.len()
    }

    /// True when no splats have been accumulated.
    pub fn is_empty(&self) -> bool {
        self.opacities.is_empty()
    }

    /// Sets the number of appearance channels for subsequently pushed splats.
    /// Changing this after pushes is disallowed (returns the builder unchanged).
    pub fn appearance_channels(mut self, channels: usize) -> Self {
        if self.appearance.is_empty() {
            self.appearance_channels = channels;
        }
        self
    }

    /// Appends one splat. `appearance` must have exactly `appearance_channels`
    /// values.
    pub fn push(
        &mut self,
        position: [f32; 3],
        scale: [f32; 3],
        rotation: [f32; 4],
        opacity: f32,
        appearance: &[f32],
    ) -> &mut Self {
        self.positions.extend_from_slice(&position);
        self.scales.extend_from_slice(&scale);
        self.rotations.extend_from_slice(&rotation);
        self.opacities.push(opacity);
        self.appearance.extend_from_slice(appearance);
        self
    }

    /// Consumes the builder, producing a validated [`GaussianSplat`].
    pub fn build(self) -> Result<GaussianSplat, Error> {
        GaussianSplat::new(
            self.positions,
            self.scales,
            self.rotations,
            self.opacities,
            self.appearance,
            self.appearance_channels,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(splats: &mut GaussianSplat) {
        *splats = GaussianSplat::new(
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5, 0.7],
            vec![],
            0,
        )
        .unwrap();
    }

    #[test]
    fn accepts_valid_input() {
        let mut s = GaussianSplat::default();
        valid(&mut s);
        assert_eq!(s.len(), 2);
        assert_eq!(s.position(1), [1.0, 1.0, 1.0]);
        assert_eq!(s.rotation(0), [1.0, 0.0, 0.0, 0.0]);
        assert!(s.check_sizes());
    }

    #[test]
    fn view_is_zero_cost_borrow() {
        let mut s = GaussianSplat::default();
        valid(&mut s);
        let v = s.view();
        assert_eq!(v.len(), 2);
        assert_eq!(v.position(1), [1.0, 1.0, 1.0]);
        assert_eq!(v.opacity(0), 0.5);
    }

    #[test]
    fn view_from_own_buffers() {
        let positions = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let scales = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let rotations = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let opacities = vec![0.5, 0.7];
        let v =
            GaussianSplatView::new(&positions, &scales, &rotations, &opacities, &[], 0).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(v.position(1), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn from_fn_matches_new() {
        let from_fn = GaussianSplat::from_fn(
            2,
            0,
            |i| [i as f32, i as f32, i as f32],
            |_| [0.1, 0.2, 0.3],
            |_| [1.0, 0.0, 0.0, 0.0],
            |_| 0.5,
            |_, _| 0.0,
        );
        assert_eq!(from_fn.len(), 2);
        assert_eq!(from_fn.position(1), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn builder_builds() {
        let mut b = GaussianSplat::builder().appearance_channels(2);
        b.push(
            [0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1],
            [1.0, 0.0, 0.0, 0.0],
            0.5,
            &[1.0, 2.0],
        );
        b.push(
            [1.0, 0.0, 0.0],
            [0.1, 0.1, 0.1],
            [1.0, 0.0, 0.0, 0.0],
            0.5,
            &[3.0, 4.0],
        );
        let s = b.build().unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s.appearance(1, 1), 4.0);
    }

    #[test]
    fn rejects_empty() {
        let err = GaussianSplat::new(vec![], vec![], vec![], vec![], vec![], 0).unwrap_err();
        assert_eq!(err, Error::Empty);
    }

    #[test]
    fn rejects_bad_sizes() {
        // Scales length (5) inconsistent with N=3 -> 9.
        let err = GaussianSplat::new(
            vec![0.0; 9],
            vec![0.1; 5],
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.5; 3],
            vec![],
            0,
        )
        .unwrap_err();
        assert!(matches!(err, Error::LengthMismatch { .. }));
    }

    #[test]
    fn rejects_non_finite() {
        let err = GaussianSplat::new(
            vec![0.0, 0.0, f32::NAN],
            vec![0.1, 0.1, 0.1],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.5],
            vec![],
            0,
        )
        .unwrap_err();
        assert!(matches!(err, Error::NonFinite(_)));
    }

    #[test]
    fn rejects_negative_scale() {
        let err = GaussianSplat::new(
            vec![0.0; 3],
            vec![0.1, -0.2, 0.3],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.5],
            vec![],
            0,
        )
        .unwrap_err();
        assert_eq!(err, Error::NegativeScale);
    }

    #[test]
    fn rejects_opacity_out_of_range() {
        let err = GaussianSplat::new(
            vec![0.0; 3],
            vec![0.1; 3],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![1.5],
            vec![],
            0,
        )
        .unwrap_err();
        assert_eq!(err, Error::OpacityOutOfRange);
    }

    #[test]
    fn iterators_yield_vectors() {
        let mut s = GaussianSplat::default();
        valid(&mut s);
        let ps: Vec<_> = s.iter_positions().collect();
        assert_eq!(ps, vec![[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]);
        let rs: Vec<_> = s.iter_rotations().collect();
        assert_eq!(rs, vec![[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]);
    }
}
