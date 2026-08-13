//! Core types: splats, edges, errors, parameters.

pub(crate) mod config;
pub(crate) mod edge;
pub(crate) mod error;
pub(crate) mod splat;

pub use config::{SimplificationConfig, SimplificationConfigBuilder};
pub use edge::Edge;
pub use error::Error;
pub use splat::{GaussianSplat, GaussianSplatBuilder, GaussianSplatView};
