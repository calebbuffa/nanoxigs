//! Splat merge operators: fuse pairs into a reduced set.

pub mod mpmm;

pub use mpmm::MpmmOperator;

pub use crate::core::Edge;
pub use crate::core::Error;
pub use crate::core::GaussianSplat;

/// Fuses a batch of disjoint pairs into a reduced splat set.
pub trait SplatOperator {
    /// Projection artifact produced by the paired merge objective.
    type Projection: Default + Clone;
    /// Reusable scratch buffers owned by this strategy.
    type Scratch: Default;

    /// Reserves capacity for `n` splats in the strategy-owned scratch.
    fn reserve(_scratch: &mut Self::Scratch, _n: usize) {}

    /// Merges all `pairs` from `splats`, writing the reduced set into `output`
    /// (cleared first, capacity retained).
    fn merge_pairs(
        &mut self,
        splats: &GaussianSplat,
        pairs: &[Edge],
        projections: &[Self::Projection],
        scratch: &mut Self::Scratch,
        output: &mut GaussianSplat,
    ) -> Result<(), Error>;
}
