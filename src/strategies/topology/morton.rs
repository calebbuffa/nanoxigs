//! Morton-sorted linear octree for exact Euclidean KNN.
//!
//! Architecture (flat, CPU/GPU-friendly, allocation-free per query):
//!   1. Quantize points to 30-bit Morton codes (10 bits/axis).
//!   2. Stable radix-sort the Morton codes (4×8-bit passes).
//!   3. Reorder x/y/z into Morton order (SoA).
//!   4. Build a sparse occupied-prefix octree (nodes with stored bounds).
//!   5. k-NN: fixed-stack near-first branch-and-bound traversal; prune nodes
//!      whose stored AABB lower bound exceeds the k-th best.
//!
//! Per-query state (BestK buffer, traversal stack) is fixed-size — no heap
//! allocation. Edge keys are `u64` written into a fixed per-query region.
//!
//! IMPORTANT: `query` is a Morton-sorted POSITION index; `orig[p]` is the
//! ORIGINAL splat index. These must never be mixed. Edges are emitted in
//! original-index space.

const CELL_COUNT: f32 = 1024.0; // number of cells per axis (2^10)
const MAX_COORD: f32 = 1023.0; // max quantized coordinate (CELL_COUNT - 1)
const MAX_STACK: usize = 128; // fixed traversal stack depth
const MAX_K: usize = 16; // fixed k-neighbor buffer size
const LEAF_SIZE: u32 = 32; // max points per leaf before subdividing

/// Quantizes a coordinate to a 10-bit integer in [0, 1023].
///
/// Uses FLOOR with `CELL_COUNT` (1024) so the point lies within its assigned
/// cell: `q / 1024 <= normalized_point < (q + 1) / 1024`. This makes the
/// derived cell bounds conservative and pruning exact.
#[inline]
fn quantize(value: f32, minimum: f32, span: f32) -> u32 {
    (((value - minimum) / span) * CELL_COUNT)
        .floor()
        .clamp(0.0, MAX_COORD) as u32
}

/// Spreads the low 10 bits of `x` into every 3rd bit (Morton interleave).
#[inline]
fn spread3(x: u32) -> u64 {
    let mut x = x as u64 & 0x3ff;
    x = (x | (x << 32)) & 0x001f_0000_0000_ffff;
    x = (x | (x << 16)) & 0x001f_0000_ff00_00ff;
    x = (x | (x << 8)) & 0x100f_00f0_0f00_f00f;
    x = (x | (x << 4)) & 0x10c3_0c30_c30c_30c3;
    x = (x | (x << 2)) & 0x1249_2492_4924_9249;
    x
}

/// 30-bit Morton code from 10-bit x, y, z.
#[inline]
fn morton3(x: u32, y: u32, z: u32) -> u32 {
    (spread3(x) | (spread3(y) << 1) | (spread3(z) << 2)) as u32
}

/// A canonical undirected edge `(u, v)` with `u < v`.
use super::CandidateTopology;
use crate::core::{Edge, Error, GaussianSplat};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MortonConfig {
    pub k: usize,
}

impl Default for MortonConfig {
    fn default() -> Self {
        Self { k: 16 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MortonTopology {
    config: MortonConfig,
}

impl Default for MortonTopology {
    fn default() -> Self {
        Self::new(MortonConfig::default())
    }
}

impl MortonTopology {
    pub fn new(config: MortonConfig) -> Self {
        Self { config }
    }
}

/// A node in the sparse occupied-prefix octree.
///
/// Bounds are stored (computed once at build) so queries never rescan points.
#[derive(Clone, Copy, Debug)]
struct Node {
    /// First point index in the Morton-ordered array.
    begin: u32,
    /// One past the last point index.
    end: u32,
    /// Index of the first child node (or u32::MAX for a leaf).
    first_child: u32,
    /// Number of children (0 for a leaf).
    child_count: u8,
    /// Depth of this node (0 = root).
    depth: u8,
    /// Morton prefix of this node's cell.
    prefix: u32,
    /// Axis-aligned bounding box of the node's points.
    min: [f32; 3],
    max: [f32; 3],
}

/// Fixed-size k-neighbor buffer (no heap).
struct BestK {
    distances: [f32; MAX_K],
    indices: [u32; MAX_K],
    count: usize,
}

impl BestK {
    fn new() -> Self {
        Self {
            distances: [f32::MAX; MAX_K],
            indices: [u32::MAX; MAX_K],
            count: 0,
        }
    }

    /// The current k-th best (worst) distance, or f32::MAX if not full.
    #[inline]
    fn worst(&self) -> f32 {
        if self.count == 0 {
            f32::MAX
        } else {
            self.distances[self.count - 1]
        }
    }

    /// Inserts `(distance, index)` keeping the buffer sorted ascending by
    /// (distance, index), limited to `limit` entries. O(k) linear scan; drops
    /// the worst if full.
    ///
    /// Tie handling: an equal-distance candidate with a SMALLER index replaces
    /// the current worst; an equal-distance candidate with a LARGER index is
    /// rejected.
    #[inline]
    fn insert(&mut self, distance: f32, index: u32, limit: usize) {
        if self.count == limit {
            let worst_distance = self.distances[limit - 1];
            let worst_index = self.indices[limit - 1];
            if distance > worst_distance || (distance == worst_distance && index >= worst_index) {
                return;
            }
        }
        // Find insertion point (ascending by distance, then index).
        let mut pos = self.count;
        for i in 0..self.count {
            if distance < self.distances[i]
                || (distance == self.distances[i] && index < self.indices[i])
            {
                pos = i;
                break;
            }
        }
        // Shift right.
        let end = (self.count + 1).min(limit);
        for i in (pos + 1..end).rev() {
            self.distances[i] = self.distances[i - 1];
            self.indices[i] = self.indices[i - 1];
        }
        self.distances[pos] = distance;
        self.indices[pos] = index;
        if self.count < limit {
            self.count += 1;
        }
    }
}

/// The Morton-sorted linear octree index (SoA, reusable).
#[derive(Default, Debug)]
pub struct MortonIndex {
    /// Morton-ordered x coordinates.
    x: Vec<f32>,
    /// Morton-ordered y coordinates.
    y: Vec<f32>,
    /// Morton-ordered z coordinates.
    z: Vec<f32>,
    /// Original splat index for each Morton-ordered point.
    original_indices: Vec<u32>,
    /// Morton codes (unsorted, for radix sort).
    morton_codes: Vec<u32>,
    /// Radix-sort scratch for codes.
    radix_codes: Vec<u32>,
    /// Radix-sort scratch for indices.
    radix_indices: Vec<u32>,
    /// Octree nodes.
    nodes: Vec<Node>,
    /// Edge keys for all queries.
    edge_keys: Vec<Edge>,
    /// Radix-sort scratch for edge keys.
    edge_scratch: Vec<Edge>,
    /// World-space minimum of the quantized bounds.
    world_min: [f32; 3],
    /// World-space span of the quantized bounds.
    world_span: [f32; 3],
}

impl MortonIndex {
    /// Creates an empty index (used by tests; the library uses `Default`).
    #[cfg(test)]
    fn new() -> Self {
        Self::default()
    }

    /// Clears all buffers, retaining capacity.
    fn clear(&mut self) {
        self.x.clear();
        self.y.clear();
        self.z.clear();
        self.original_indices.clear();
        self.morton_codes.clear();
        self.radix_codes.clear();
        self.radix_indices.clear();
        self.nodes.clear();
        self.edge_keys.clear();
        self.edge_scratch.clear();
    }

    /// Reserves capacity for `n` points.
    pub(crate) fn reserve(&mut self, n: usize) {
        self.x.reserve(n);
        self.y.reserve(n);
        self.z.reserve(n);
        self.original_indices.reserve(n);
        self.morton_codes.reserve(n);
        self.radix_codes.reserve(n);
        self.radix_indices.reserve(n);
        self.nodes.reserve(n * 2);
        self.edge_keys.reserve(n * MAX_K);
        self.edge_scratch.reserve(n * MAX_K);
    }

    /// Builds the index from interleaved `positions` (N*3).
    fn build(&mut self, positions: &[f32]) {
        self.clear();
        let n = positions.len() / 3;
        if n == 0 {
            return;
        }
        self.reserve(n);

        // Compute bounds for quantization.
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for point in positions.chunks_exact(3) {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(point[axis]);
                hi[axis] = hi[axis].max(point[axis]);
            }
        }
        let span = [
            (hi[0] - lo[0]).max(f32::EPSILON),
            (hi[1] - lo[1]).max(f32::EPSILON),
            (hi[2] - lo[2]).max(f32::EPSILON),
        ];
        // Store world-space quantization bounds for node-bound conversion.
        self.world_min = lo;
        self.world_span = span;

        // Quantize + Morton code.
        self.morton_codes.resize(n, 0);
        self.original_indices.resize(n, 0);
        for i in 0..n {
            let base = i * 3;
            let code = morton3(
                quantize(positions[base], lo[0], span[0]),
                quantize(positions[base + 1], lo[1], span[1]),
                quantize(positions[base + 2], lo[2], span[2]),
            );
            self.morton_codes[i] = code;
            self.original_indices[i] = i as u32;
        }

        // Stable radix sort (4×8-bit passes) of codes + indices.
        self.radix_codes.resize(n, 0);
        self.radix_indices.resize(n, 0);
        radix_sort_u32(
            &mut self.morton_codes,
            &mut self.original_indices,
            &mut self.radix_codes,
            &mut self.radix_indices,
        );

        // Reorder x/y/z into Morton order (SoA).
        self.x.resize(n, 0.0);
        self.y.resize(n, 0.0);
        self.z.resize(n, 0.0);
        for (morton_pos, &orig) in self.original_indices.iter().enumerate() {
            let base = orig as usize * 3;
            self.x[morton_pos] = positions[base];
            self.y[morton_pos] = positions[base + 1];
            self.z[morton_pos] = positions[base + 2];
        }

        // Build the sparse occupied-prefix octree.
        self.build_octree();
    }

    /// Builds the octree over the Morton-ordered points.
    fn build_octree(&mut self) {
        let n = self.original_indices.len();
        self.nodes.clear();
        // Root covers the full 30-bit space.
        let (root_min, root_max) = self.node_bounds(0, 0);
        self.nodes.push(Node {
            begin: 0,
            end: n as u32,
            first_child: u32::MAX,
            child_count: 0,
            depth: 0,
            prefix: 0,
            min: root_min,
            max: root_max,
        });
        // Recursively subdivide occupied cells.
        let mut stack = vec![0usize]; // node indices to subdivide
        while let Some(node_idx) = stack.pop() {
            let node = self.nodes[node_idx];
            // Stop at leaf-size limit or max depth (10 bits).
            if node.end - node.begin <= LEAF_SIZE || node.depth >= 10 {
                continue; // leaf
            }
            // Determine which octants are occupied.
            let mut child_begin = [u32::MAX; 8];
            let mut child_end = [u32::MAX; 8];
            let mut child_count = 0u8;
            let mut current_octant = u32::MAX;
            for i in node.begin..node.end {
                let code = self.morton_codes[i as usize];
                let octant = (code >> (3 * (10 - node.depth as u32 - 1))) & 0b111;
                if octant != current_octant {
                    if current_octant != u32::MAX {
                        child_end[current_octant as usize] = i;
                    }
                    current_octant = octant;
                    child_begin[octant as usize] = i;
                    child_count += 1;
                }
            }
            if current_octant != u32::MAX {
                child_end[current_octant as usize] = node.end;
            }
            // Even a single occupied child is subdivided (unary nodes descend),
            // so large clusters don't become giant leaves.
            if child_count == 0 {
                continue;
            }
            // Create child nodes.
            let first_child = self.nodes.len() as u32;
            self.nodes[node_idx].first_child = first_child;
            self.nodes[node_idx].child_count = child_count;
            for octant in 0..8 {
                if child_begin[octant] != u32::MAX {
                    let child_prefix = (node.prefix << 3) | octant as u32;
                    let (cmin, cmax) = self.node_bounds(child_prefix, node.depth + 1);
                    self.nodes.push(Node {
                        begin: child_begin[octant],
                        end: child_end[octant],
                        first_child: u32::MAX,
                        child_count: 0,
                        depth: node.depth + 1,
                        prefix: child_prefix,
                        min: cmin,
                        max: cmax,
                    });
                    stack.push(self.nodes.len() - 1);
                }
            }
        }
    }

    /// Derives a node's cell bounds from its Morton prefix and depth, in
    /// WORLD space (using the stored quantization bounds).
    fn node_bounds(&self, prefix: u32, depth: u8) -> ([f32; 3], [f32; 3]) {
        let level = depth as u32;
        let scale = 1u32 << level;
        let mut coordinates = [0u32; 3];
        for bit in 0..level {
            let shift = 3 * (level - bit - 1);
            let octant = (prefix >> shift) & 7;
            coordinates[0] = (coordinates[0] << 1) | (octant & 1);
            coordinates[1] = (coordinates[1] << 1) | ((octant >> 1) & 1);
            coordinates[2] = (coordinates[2] << 1) | ((octant >> 2) & 1);
        }
        // Normalized [0,1]^3 cell, then mapped to world space.
        let normalized_min = [
            coordinates[0] as f32 / scale as f32,
            coordinates[1] as f32 / scale as f32,
            coordinates[2] as f32 / scale as f32,
        ];
        let normalized_max = [
            (coordinates[0] + 1) as f32 / scale as f32,
            (coordinates[1] + 1) as f32 / scale as f32,
            (coordinates[2] + 1) as f32 / scale as f32,
        ];
        let min = [
            self.world_min[0] + normalized_min[0] * self.world_span[0],
            self.world_min[1] + normalized_min[1] * self.world_span[1],
            self.world_min[2] + normalized_min[2] * self.world_span[2],
        ];
        let max = [
            self.world_min[0] + normalized_max[0] * self.world_span[0],
            self.world_min[1] + normalized_max[1] * self.world_span[1],
            self.world_min[2] + normalized_max[2] * self.world_span[2],
        ];
        (min, max)
    }
}

/// Stable radix sort of `codes` (u32) with parallel `indices`, in 4×8-bit passes.
fn radix_sort_u32(
    codes: &mut Vec<u32>,
    indices: &mut Vec<u32>,
    scratch_codes: &mut Vec<u32>,
    scratch_indices: &mut Vec<u32>,
) {
    let n = codes.len();
    if n == 0 {
        return;
    }
    for pass in 0..4 {
        let shift = pass * 8;
        let mut count = [0usize; 256];
        for &c in codes.iter() {
            count[((c >> shift) & 0xff) as usize] += 1;
        }
        let mut sum = 0usize;
        for c in count.iter_mut() {
            let tmp = *c;
            *c = sum;
            sum += tmp;
        }
        for i in 0..n {
            let c = codes[i];
            let bucket = ((c >> shift) & 0xff) as usize;
            let pos = count[bucket];
            scratch_codes[pos] = c;
            scratch_indices[pos] = indices[i];
            count[bucket] += 1;
        }
        std::mem::swap(codes, scratch_codes);
        std::mem::swap(indices, scratch_indices);
    }
}

/// Builds (or rebuilds) the Morton index from `positions`.
///
/// This is the per-pass `update` stage: the splat set changes after each
/// merge pass, so the index must be rebuilt from the current positions.
pub(crate) fn build_index(positions: &[f32], index: &mut MortonIndex) {
    let t0 = std::time::Instant::now();
    index.build(positions);
    let build_time = t0.elapsed();

    let n = positions.len() / 3;
    if n < 2 {
        return;
    }
    // Reserve edge keys: N * MAX_K slots (the query clamps k to the actual
    // degree, but the buffer is sized for the maximum to avoid reallocation).
    index.edge_keys.resize(n * MAX_K, Edge { u: 0, v: 0 });
    index.edge_scratch.resize(n * MAX_K, Edge { u: 0, v: 0 });

    eprintln!("  knn detail: build={:.3}s", build_time.as_secs_f64(),);
}

/// Queries the already-built Morton index, producing the undirected union of
/// exact directed Euclidean KNN edges for `k` neighbors per point.
pub(crate) fn query_edges(index: &mut MortonIndex, k: usize, edges: &mut Vec<Edge>) {
    edges.clear();
    let n = index.original_indices.len();
    if n < 2 {
        return;
    }
    assert!(k > 0 && k <= MAX_K, "k must be in [1, {MAX_K}]");
    let k = k.min(n - 1);

    // The edge-key buffer was sized to N * MAX_K in `build_index`; the query
    // uses only the first N * k slots.
    debug_assert!(index.edge_keys.len() >= n * k);

    let t1 = std::time::Instant::now();
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let edge_keys = &mut index.edge_keys[..n * k];
        let x = &index.x;
        let y = &index.y;
        let z = &index.z;
        let orig = &index.original_indices;
        let nodes = &index.nodes;
        edge_keys
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(query, out)| {
                query_one(query, k, x, y, z, orig, nodes, out);
            });
    }
    #[cfg(not(feature = "parallel"))]
    {
        for query in 0..n as u32 {
            let out = &mut index.edge_keys[query as usize * k..][..k];
            query_one(
                query as usize,
                k,
                &index.x,
                &index.y,
                &index.z,
                &index.original_indices,
                &index.nodes,
                out,
            );
        }
    }
    let query_time = t1.elapsed();

    let t2 = std::time::Instant::now();
    // Radix-sort the first N * k edge keys by (u, v) and deduplicate in place.
    let active = &mut index.edge_keys[..n * k];
    radix_sort_edges(active, &mut index.edge_scratch[..n * k], n as u32);
    let mut unique = 0usize;
    for i in 0..active.len() {
        if unique == 0 || active[i].u != active[unique - 1].u || active[i].v != active[unique - 1].v
        {
            active.swap(unique, i);
            unique += 1;
        }
    }
    index.edge_keys.truncate(unique);
    let sort_time = t2.elapsed();

    let t3 = std::time::Instant::now();
    // Copy unique edges into ORIGINAL-index space.
    edges.clear();
    edges.reserve(index.edge_keys.len());
    for &key in &index.edge_keys {
        if key.u != key.v {
            edges.push(key);
        }
    }
    let decode_time = t3.elapsed();

    eprintln!(
        "  knn detail: query={:.3}s sort={:.3}s decode={:.3}s",
        query_time.as_secs_f64(),
        sort_time.as_secs_f64(),
        decode_time.as_secs_f64(),
    );
}

impl CandidateTopology for MortonTopology {
    type Scratch = MortonIndex;

    fn reserve(scratch: &mut Self::Scratch, n: usize) {
        scratch.reserve(n);
    }

    fn initialize(
        &mut self,
        _splats: &GaussianSplat,
        _scratch: &mut Self::Scratch,
    ) -> Result<(), Error> {
        Ok(())
    }

    fn update(&mut self, splats: &GaussianSplat, scratch: &mut Self::Scratch) -> Result<(), Error> {
        build_index(&splats.positions, scratch);
        Ok(())
    }

    fn candidates(
        &mut self,
        _splats: &GaussianSplat,
        scratch: &mut Self::Scratch,
        edges: &mut Vec<Edge>,
    ) -> Result<(), Error> {
        query_edges(scratch, self.config.k.max(1), edges);
        Ok(())
    }
}

/// Writes the k nearest neighbors of `query` into `out` (fixed region).
///
/// `query` is a Morton-sorted POSITION index. `orig[p]` is the ORIGINAL splat
/// index. Edges are emitted in original-index space.
#[inline]
#[allow(clippy::too_many_arguments)]
fn query_one(
    query: usize,
    k: usize,
    x: &[f32],
    y: &[f32],
    z: &[f32],
    orig: &[u32],
    nodes: &[Node],
    out: &mut [Edge],
) {
    let query_original = orig[query];
    let qx = x[query];
    let qy = y[query];
    let qz = z[query];

    let mut best = BestK::new();
    let mut stack = [0u32; MAX_STACK];
    let mut stack_len = 1usize;
    stack[0] = 0; // root

    while stack_len > 0 {
        stack_len -= 1;
        let node_index = stack[stack_len] as usize;
        let node = &nodes[node_index];

        // Prune: if the node's stored AABB lower bound exceeds the k-th best,
        // skip the whole node (constant-time, no point scan).
        if best.count == k {
            let d = aabb_distance_squared(qx, qy, qz, node.min, node.max);
            if d > best.worst() {
                continue;
            }
        }

        if node.child_count > 0 {
            // Push children (farther first, nearer last for near-first DFS).
            let first_child = node.first_child as usize;
            let child_count = node.child_count as usize;
            let mut child_bounds = [(f32::MAX, 0u32); 8];
            for c in 0..child_count {
                let child = &nodes[first_child + c];
                let d = aabb_distance_squared(qx, qy, qz, child.min, child.max);
                child_bounds[c] = (d, (first_child + c) as u32);
            }
            child_bounds[..child_count].sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            for c in (0..child_count).rev() {
                assert!(stack_len < MAX_STACK, "traversal stack overflow");
                stack[stack_len] = child_bounds[c].1;
                stack_len += 1;
            }
        } else {
            // Leaf: test its points (SoA arrays).
            for point in node.begin as usize..node.end as usize {
                if point == query {
                    continue;
                }
                let dx = qx - x[point];
                let dy = qy - y[point];
                let dz = qz - z[point];
                let distance = dx * dx + dy * dy + dz * dz;
                best.insert(distance, orig[point], k);
            }
        }
    }

    // Write k canonical edge keys in ORIGINAL-index space.
    for (slot, &neighbor_original) in best.indices[..best.count].iter().enumerate() {
        if slot >= k {
            break;
        }
        let u = query_original.min(neighbor_original);
        let v = query_original.max(neighbor_original);
        out[slot] = Edge { u, v };
    }
    // Zero-fill remaining slots.
    for slot in out.iter_mut().take(k).skip(best.count) {
        *slot = Edge { u: 0, v: 0 };
    }
}

/// Stable radix sort of `edges` by `(u, v)` lexicographic order.
///
/// Uses 9-bit digits with a 512-bucket count array. Sorts `v` first (least
/// significant component), then `u`, producing lexicographic `(u, v)` order.
/// The number of passes is derived from the actual index width (`max_index`),
/// so for typical datasets (18-bit indices) this is 4 passes instead of 8.
fn radix_sort_edges(edges: &mut [Edge], scratch: &mut [Edge], max_index: u32) {
    let n = edges.len();
    if n == 0 {
        return;
    }
    let bits = (u32::BITS - max_index.max(1).leading_zeros()).max(1);
    let digit_bits = 9;
    let digit_count = 1usize << digit_bits;
    let mask = digit_count as u32 - 1;
    let passes = bits.div_ceil(digit_bits);

    // Alternate between `edges` and `scratch` as source/destination, copying
    // back only once at the end. This avoids an O(n) copy per pass.
    let mut src: &mut [Edge] = &mut *edges;
    let mut dst: &mut [Edge] = &mut *scratch;
    let mut in_scratch = false;

    for component in [false, true] {
        for pass in 0..passes {
            let shift = pass * digit_bits;
            let mut counts = [0usize; 512];

            for edge in src.iter() {
                let value = if component { edge.u } else { edge.v };
                counts[((value >> shift) & mask) as usize] += 1;
            }

            let mut offset = 0usize;
            for count in counts.iter_mut() {
                let length = *count;
                *count = offset;
                offset += length;
            }

            for &edge in src.iter() {
                let value = if component { edge.u } else { edge.v };
                let bucket = ((value >> shift) & mask) as usize;
                dst[counts[bucket]] = edge;
                counts[bucket] += 1;
            }

            std::mem::swap(&mut src, &mut dst);
            in_scratch = !in_scratch;
        }
    }

    // If the final result is in `scratch`, copy it back to `edges`.
    if in_scratch {
        edges.copy_from_slice(&*scratch);
    }
}

/// Squared distance from a point to an AABB (0 if inside).
#[inline]
fn aabb_distance_squared(qx: f32, qy: f32, qz: f32, min: [f32; 3], max: [f32; 3]) -> f32 {
    let dx = if qx < min[0] {
        min[0] - qx
    } else if qx > max[0] {
        qx - max[0]
    } else {
        0.0
    };
    let dy = if qy < min[1] {
        min[1] - qy
    } else if qy > max[1] {
        qy - max[1]
    } else {
        0.0
    };
    let dz = if qz < min[2] {
        min[2] - qz
    } else if qz > max[2] {
        qz - max[2]
    } else {
        0.0
    };
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morton_bits_are_interleaved() {
        assert_eq!(spread3(1), 1);
        assert_eq!(morton3(1, 0, 0), 0b001);
        assert_eq!(morton3(0, 1, 0), 0b010);
        assert_eq!(morton3(0, 0, 1), 0b100);
    }

    #[test]
    fn radix_sort_is_stable() {
        let mut codes = vec![3u32, 1, 2, 1, 0];
        let mut indices = vec![0u32, 1, 2, 3, 4];
        let mut sc = vec![0u32; 5];
        let mut si = vec![0u32; 5];
        radix_sort_u32(&mut codes, &mut indices, &mut sc, &mut si);
        assert_eq!(codes, vec![0, 1, 1, 2, 3]);
        // Stable: equal codes keep original index order.
        assert_eq!(indices, vec![4, 1, 3, 2, 0]);
    }

    #[test]
    fn exact_edges_are_canonical_and_deduplicated() {
        let positions: Vec<f32> = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ]
        .into_iter()
        .flatten()
        .collect();
        let mut index = MortonIndex::new();
        let mut edges = Vec::new();
        build_index(&positions, &mut index);
        query_edges(&mut index, 1, &mut edges);
        assert!(edges.iter().all(|e| e.u < e.v));
        let mut sorted = edges.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(edges, sorted);
    }

    #[test]
    fn k_is_clamped() {
        // k is clamped to [1, MAX_K] and to N-1. With 3 points and k=16,
        // the effective k is 2 (N-1), producing all 3 edges.
        let positions: Vec<f32> = (0..3).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
        let mut index = MortonIndex::new();
        let mut edges = Vec::new();
        build_index(&positions, &mut index);
        query_edges(&mut index, MAX_K, &mut edges);
        assert_eq!(edges.len(), 3);
    }

    #[test]
    fn knn_returns_true_nearest() {
        // Points on a line: 0, 1, 2, 10. For query 0 with k=1, the nearest is 1.
        let positions: Vec<f32> = [0.0, 1.0, 2.0, 10.0]
            .into_iter()
            .flat_map(|x| [x, 0.0, 0.0])
            .collect();
        let mut index = MortonIndex::new();
        let mut edges = Vec::new();
        build_index(&positions, &mut index);
        query_edges(&mut index, 1, &mut edges);
        assert!(edges.contains(&Edge { u: 0, v: 1 }), "edges: {edges:?}");
    }

    #[test]
    fn knn_handles_many_points() {
        // 200 points on a line; every point's nearest neighbor is its neighbor.
        let n = 200;
        let positions: Vec<f32> = (0..n).flat_map(|i| [i as f32, 0.0, 0.0]).collect();
        let mut index = MortonIndex::new();
        let mut edges = Vec::new();
        build_index(&positions, &mut index);
        query_edges(&mut index, 1, &mut edges);
        // Every consecutive pair must be an edge.
        for i in 0..n - 1 {
            assert!(
                edges.contains(&Edge {
                    u: i as u32,
                    v: (i + 1) as u32
                }),
                "missing edge ({i}, {})",
                i + 1
            );
        }
    }

    #[test]
    fn quantized_cell_contains_points() {
        // With floor quantization, every point must lie within the bounds of
        // every node that contains it. This verifies the derived cell bounds
        // are conservative (no point outside its assigned cell).
        let positions = [-3.7, 8.2, 101.4, -1.1, 8.7, 102.8, 4.9, 12.3, 107.6];
        let mut index = MortonIndex::new();
        index.build(&positions);

        for point in 0..positions.len() / 3 {
            let x = index.x[point];
            let y = index.y[point];
            let z = index.z[point];
            for node in &index.nodes {
                if node.begin as usize <= point && point < node.end as usize {
                    assert!(
                        x >= node.min[0] && x <= node.max[0],
                        "point {point} x={x} outside node [{}, {}]",
                        node.min[0],
                        node.max[0]
                    );
                    assert!(
                        y >= node.min[1] && y <= node.max[1],
                        "point {point} y={y} outside node [{}, {}]",
                        node.min[1],
                        node.max[1]
                    );
                    assert!(
                        z >= node.min[2] && z <= node.max[2],
                        "point {point} z={z} outside node [{}, {}]",
                        node.min[2],
                        node.max[2]
                    );
                }
            }
        }
    }

    #[test]
    fn upper_quantization_cell_contains_near_max_point() {
        // A point just below the max (0.9999) must be contained in its cell.
        // With the old 1023.0 scale, floor(0.9999*1023)=1022, but cell 1022's
        // upper bound is 1023/1024=0.999023, so the point would be outside.
        // With CELL_COUNT=1024, floor(0.9999*1024)=1023, cell [1023/1024, 1].
        let positions = [0.0, 0.0, 0.0, 0.9999, 0.9999, 0.9999, 1.0, 1.0, 1.0];
        let mut index = MortonIndex::new();
        index.build(&positions);

        for point in 0..positions.len() / 3 {
            let x = index.x[point];
            let y = index.y[point];
            let z = index.z[point];
            for node in &index.nodes {
                if node.begin as usize <= point && point < node.end as usize {
                    assert!(
                        x >= node.min[0] && x <= node.max[0],
                        "point {point} x={x} outside node [{}, {}]",
                        node.min[0],
                        node.max[0]
                    );
                    assert!(
                        y >= node.min[1] && y <= node.max[1],
                        "point {point} y={y} outside node [{}, {}]",
                        node.min[1],
                        node.max[1]
                    );
                    assert!(
                        z >= node.min[2] && z <= node.max[2],
                        "point {point} z={z} outside node [{}, {}]",
                        node.min[2],
                        node.max[2]
                    );
                }
            }
        }
    }

    #[test]
    fn world_space_bounds_do_not_prune_valid_neighbors() {
        // Points far from the origin (world coords ~100). If node bounds were
        // in normalized [0,1] space, the query at (100,100,100) would be
        // outside every node's [0,1]^3 bounds, pruning valid neighbors.
        let positions = vec![
            100.0, 100.0, 100.0, // original 0
            101.0, 100.0, 100.0, // original 1
            110.0, 100.0, 100.0, // original 2
        ];
        let mut index = MortonIndex::new();
        let mut edges = Vec::new();
        build_index(&positions, &mut index);
        query_edges(&mut index, 1, &mut edges);
        assert!(edges.contains(&Edge { u: 0, v: 1 }), "edges: {edges:?}");
    }

    #[test]
    fn query_edges_use_original_indices_after_morton_reordering() {
        // Deliberately permuted input: original 0 is at x=10, original 1 at
        // x=0, original 2 at x=1. After Morton reordering, the query position
        // for original 1 is NOT 1. The nearest neighbor of original 1 (x=0)
        // is original 2 (x=1), and the edge must be (1, 2) in ORIGINAL space.
        let positions = vec![
            10.0, 0.0, 0.0, // original 0
            0.0, 0.0, 0.0, // original 1
            1.0, 0.0, 0.0, // original 2
        ];
        let mut index = MortonIndex::new();
        let mut edges = Vec::new();
        build_index(&positions, &mut index);
        query_edges(&mut index, 1, &mut edges);
        assert!(edges.contains(&Edge { u: 1, v: 2 }), "edges: {edges:?}");
    }
}
