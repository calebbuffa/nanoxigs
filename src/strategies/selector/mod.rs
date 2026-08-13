//! Pair selection strategies: select disjoint low-cost pairs.

pub mod greedy;

pub use greedy::StableGreedySelector;

pub use crate::core::Edge;

/// Selects a disjoint set of low-cost pairs from scored candidate edges.
pub trait PairSelector {
    /// Reusable scratch buffers owned by this strategy.
    type Scratch: Default;

    /// Reserves capacity for `n` splats in the strategy-owned scratch.
    fn reserve(_scratch: &mut Self::Scratch, _n: usize) {}

    /// Selects up to `cap` disjoint pairs from `edges` (scored by `costs`),
    /// writing them into `pairs`.
    fn select(
        &mut self,
        edges: &[Edge],
        costs: &[f32],
        cap: usize,
        scratch: &mut Self::Scratch,
        selected_edge_indices: &mut Vec<u32>,
    );
}
