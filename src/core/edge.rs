//! Shared edge type for the simplification pipeline.
//!
//! A canonical undirected edge `(u, v)` with `u < v`. Used everywhere:
//! topology output, cost input, selector input/output, operator input, tests.

/// A canonical undirected edge `(u, v)` with `u < v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Edge {
    pub u: u32,
    pub v: u32,
}

impl Edge {
    /// Creates a canonical edge with `u <= v`.
    #[inline]
    pub fn new(a: u32, b: u32) -> Self {
        if a < b {
            Self { u: a, v: b }
        } else {
            Self { u: b, v: a }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_is_copy_and_eq() {
        let e = Edge::new(1, 2);
        let e2 = e; // Copy
        assert_eq!(e, e2);
        assert_eq!(e.u, 1);
        assert_eq!(e.v, 2);
    }

    #[test]
    fn edge_canonicalizes_order() {
        assert_eq!(Edge::new(2, 1), Edge::new(1, 2));
        assert_eq!(Edge::new(5, 5), Edge { u: 5, v: 5 });
    }
}
