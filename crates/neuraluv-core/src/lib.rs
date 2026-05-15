//! Core geometry types for NeuralUVAtlas.

pub mod chart;
pub mod mesh;
pub mod pack;
pub mod pipeline;
pub mod report;
pub mod topology;
pub mod uv;

pub use chart::{Chart, ChartKind, ChartQuality};
pub use mesh::{Face, Mesh, Vec2, Vec3};
pub use pack::{AtlasPack, Island, PackedIsland, PackingOptions, ShelfPacker};
pub use pipeline::{CoverageSummary, ProductionConfig, ProductionPipeline};
pub use report::{PipelineReport, StageReport, StageStatus};
pub use topology::{TopologyReport, TopologyValidator};
pub use uv::{UvMetrics, UvSet};
