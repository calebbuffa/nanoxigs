//! Pair selection strategies.
//!
//! A `PairSelector` picks a disjoint set of low-cost pairs from the scored
//! candidate edges.

use super::PairSelector;
use crate::core::Edge;

/// Reusable scratch for [`StableGreedySelector`].
#[derive(Debug, Default)]
pub struct StableGreedyScratch {
    /// Used-endpoint buffer.
    pub used: Vec<bool>,
    /// Edge-index order (radix-sorted by cost).
    pub order: Vec<u32>,
    /// Radix-sort scratch for `order`.
    pub order_scratch: Vec<u32>,
    /// Sortable cost keys.
    pub cost_keys: Vec<u32>,
    /// Radix-sort scratch for `cost_keys`.
    pub cost_keys_scratch: Vec<u32>,
}

/// Stable greedy pair selection (the NanoGS default).
///
/// Filters to finite-cost edges, converts costs to sortable `u32` keys, and
/// stable radix-sorts the edge indices by cost.
#[derive(Debug, Default)]
pub struct StableGreedySelector;

/// Converts an `f32` to a sortable `u32` key (monotonic IEEE-754 transform).
///
/// Positive floats map to `0x8000_0000 | bits`; negative floats map to
/// `!bits`. This preserves the total order of `f32` (including `-0.0 < 0.0`
/// and `-inf < ... < +inf`) in the `u32` domain, so radix sorting the keys
/// yields the same order as `total_cmp`.
#[inline]
fn f32_sort_key(value: f32) -> u32 {
    let bits = value.to_bits();
    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits | 0x8000_0000
    }
}

/// Stable radix sort of `indices` by `keys` (u32), in 4×8-bit passes.
///
/// `keys` and `indices` are the input; `scratch_keys`/`scratch_indices` are
/// reusable ping-pong buffers (must be at least as long as `keys`).
fn radix_sort_by_key(
    keys: &mut Vec<u32>,
    indices: &mut Vec<u32>,
    scratch_keys: &mut Vec<u32>,
    scratch_indices: &mut Vec<u32>,
) {
    let n = keys.len();
    if n == 0 {
        return;
    }
    for pass in 0..4 {
        let shift = pass * 8;
        let mut count = [0usize; 256];
        for &k in keys.iter() {
            count[((k >> shift) & 0xff) as usize] += 1;
        }
        let mut sum = 0usize;
        for c in count.iter_mut() {
            let tmp = *c;
            *c = sum;
            sum += tmp;
        }
        for i in 0..n {
            let k = keys[i];
            let bucket = ((k >> shift) & 0xff) as usize;
            let pos = count[bucket];
            scratch_keys[pos] = k;
            scratch_indices[pos] = indices[i];
            count[bucket] += 1;
        }
        std::mem::swap(keys, scratch_keys);
        std::mem::swap(indices, scratch_indices);
    }
}

impl PairSelector for StableGreedySelector {
    type Scratch = StableGreedyScratch;

    fn reserve(scratch: &mut Self::Scratch, n: usize) {
        scratch.used.reserve(n);
        scratch.order.reserve(n * 16);
        scratch.order_scratch.reserve(n * 16);
        scratch.cost_keys.reserve(n * 16);
        scratch.cost_keys_scratch.reserve(n * 16);
    }

    fn select(
        &mut self,
        edges: &[Edge],
        costs: &[f32],
        cap: usize,
        scratch: &mut Self::Scratch,
        selected_edge_indices: &mut Vec<u32>,
    ) {
        let max_vertex = edges
            .iter()
            .map(|e| e.u.max(e.v))
            .max()
            .map_or(0, |v| v as usize + 1);
        scratch.used.clear();
        scratch.used.resize(max_vertex, false);
        selected_edge_indices.clear();

        // Filter to finite-cost edges, building sortable keys + indices.
        scratch.order.clear();
        scratch.cost_keys.clear();
        for (i, &c) in costs.iter().enumerate() {
            if c.is_finite() {
                scratch.order.push(i as u32);
                scratch.cost_keys.push(f32_sort_key(c));
            }
        }
        // Ensure scratch buffers are large enough.
        scratch.order_scratch.resize(scratch.order.len(), 0);
        scratch.cost_keys_scratch.resize(scratch.cost_keys.len(), 0);

        // Stable radix sort of edge indices by cost key.
        radix_sort_by_key(
            &mut scratch.cost_keys,
            &mut scratch.order,
            &mut scratch.cost_keys_scratch,
            &mut scratch.order_scratch,
        );

        for &index in scratch.order.iter() {
            if selected_edge_indices.len() >= cap {
                break;
            }
            let e = edges[index as usize];
            if scratch.used[e.u as usize] || scratch.used[e.v as usize] {
                continue;
            }
            scratch.used[e.u as usize] = true;
            scratch.used[e.v as usize] = true;
            selected_edge_indices.push(index);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: runs `StableGreedySelector` with fresh scratch.
    fn run_greedy(edges: &[Edge], costs: &[f32], cap: usize) -> Vec<Edge> {
        let mut selector = StableGreedySelector;
        let mut scratch = StableGreedyScratch::default();
        let mut selected_edge_indices = Vec::new();
        selector.select(edges, costs, cap, &mut scratch, &mut selected_edge_indices);
        selected_edge_indices
            .into_iter()
            .map(|index| edges[index as usize])
            .collect()
    }

    #[test]
    fn greedy_match_selects_pairs_in_stable_cost_order() {
        // Two edges with EQUAL cost: the one appearing first in the edge list
        // must be selected first (stable sort).
        let edges = vec![
            Edge { u: 0, v: 1 },
            Edge { u: 2, v: 3 },
            Edge { u: 4, v: 5 },
        ];
        let costs = vec![1.0, 1.0, 1.0];
        assert_eq!(
            run_greedy(&edges, &costs, 3),
            vec![
                Edge { u: 0, v: 1 },
                Edge { u: 2, v: 3 },
                Edge { u: 4, v: 5 }
            ]
        );
    }

    #[test]
    fn greedy_match_skips_non_finite_edges() {
        // Non-finite costs are filtered out BEFORE sorting, so they never
        // appear in the selected pairs.
        let edges = vec![
            Edge { u: 0, v: 1 },
            Edge { u: 2, v: 3 },
            Edge { u: 4, v: 5 },
        ];
        let costs = vec![f32::NAN, 0.5, f32::INFINITY];
        assert_eq!(run_greedy(&edges, &costs, 3), vec![Edge { u: 2, v: 3 }]);
    }

    #[test]
    fn greedy_match_respects_cap() {
        let edges = vec![
            Edge { u: 0, v: 1 },
            Edge { u: 2, v: 3 },
            Edge { u: 4, v: 5 },
        ];
        let costs = vec![1.0, 2.0, 3.0];
        assert_eq!(
            run_greedy(&edges, &costs, 2),
            vec![Edge { u: 0, v: 1 }, Edge { u: 2, v: 3 }]
        );
    }
}
