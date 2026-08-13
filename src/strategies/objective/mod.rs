//! Merge objective strategies: score candidate edges.

mod nanogs;

pub use nanogs::{NanoGsConfig, NanoGsObjective};

pub use crate::core::Edge;
pub use crate::core::Error;
pub use crate::core::GaussianSplat;

/// Scores candidate merge edges.
pub trait MergeObjective {
    /// Per-edge projection artifact shared with the matching operator.
    type Projection: Default + Clone;
    /// Reusable precomputed state owned by this strategy.
    type Precomputed: Default;

    /// Reserves capacity for `n` splats in the strategy-owned precomputed.
    fn reserve(_precomputed: &mut Self::Precomputed, _n: usize) {}

    /// Precomputes per-splat quantities needed for scoring.
    fn precompute(&mut self, splats: &GaussianSplat, precomputed: &mut Self::Precomputed);

    /// Scores all `edges`, writing one cost per edge into `costs`.
    fn score(
        &self,
        edges: &[Edge],
        splats: &GaussianSplat,
        precomputed: &Self::Precomputed,
        costs: &mut Vec<f32>,
        projections: &mut Vec<Self::Projection>,
    );
}
