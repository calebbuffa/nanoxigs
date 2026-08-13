//! Tuning parameters for the simplification pipeline.

use super::error::Error;

/// Execution-wide configuration for [`crate::pipeline::Simplifier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimplificationConfig {
    /// Fraction of the *original* splat count to keep, in the open interval
    /// (0, 1). The target count is `max(1, ceil(ratio * N0))`.
    pub ratio: f32,
    /// Maximum pairs merged per pass, as a fraction of the *original* splat
    /// count. The effective per-pass cap is `max(1, round(merge_cap * N0))`.
    /// Must be in (0, 0.5].
    pub merge_cap: f32,
    /// Opacity pruning threshold. The effective threshold is
    /// `min(opacity_threshold, median opacity)`, and splats with opacity
    /// below it are removed before any merging. Must be in (0, 1).
    pub opacity_threshold: f32,
}

impl Default for SimplificationConfig {
    fn default() -> Self {
        Self {
            ratio: 0.5,
            merge_cap: 0.5,
            opacity_threshold: 0.1,
        }
    }
}

/// Ergonomically constructs [`SimplificationConfig`] with a fluent interface.
#[derive(Debug, Clone, Copy, Default)]
pub struct SimplificationConfigBuilder {
    config: SimplificationConfig,
}

impl SimplificationConfigBuilder {
    /// Fraction of the *original* splat count to keep.
    pub fn ratio(mut self, ratio: f32) -> Self {
        self.config.ratio = ratio;
        self
    }

    /// Maximum pairs merged per pass, as a fraction of the original count.
    pub fn merge_cap(mut self, merge_cap: f32) -> Self {
        self.config.merge_cap = merge_cap;
        self
    }

    /// Opacity pruning threshold.
    pub fn opacity_threshold(mut self, t: f32) -> Self {
        self.config.opacity_threshold = t;
        self
    }

    /// Builds the [`SimplificationConfig`].
    pub fn build(self) -> SimplificationConfig {
        self.config
    }
}

impl SimplificationConfig {
    /// Starts a [`SimplificationConfigBuilder`] for ergonomic construction.
    pub fn builder() -> SimplificationConfigBuilder {
        SimplificationConfigBuilder::default()
    }

    /// Validates all fields, returning the first error encountered.
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if !(self.ratio > 0.0 && self.ratio < 1.0) {
            return Err(Error::InvalidRatio(self.ratio));
        }
        if !(self.merge_cap > 0.0 && self.merge_cap <= 0.5) {
            return Err(Error::InvalidMergeCap(self.merge_cap));
        }
        if !(self.opacity_threshold > 0.0 && self.opacity_threshold < 1.0) {
            return Err(Error::InvalidOpacityThreshold(self.opacity_threshold));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_valid() {
        let p = SimplificationConfig::default();
        assert!(p.validate().is_ok());
    }

    #[test]
    fn builder_is_equivalent_to_default() {
        assert_eq!(
            SimplificationConfig::default(),
            SimplificationConfig::builder().build()
        );
    }
}
