//! Core geometry types for NeuralUVAtlas.

pub mod atlas;
pub mod chart;
pub mod io;
pub mod mesh;
pub mod pack;
pub mod pipeline;
pub mod repair;
pub mod report;
pub mod topology;
pub mod uv;

pub use atlas::{
    build_packed_atlas, build_packed_atlas_with_options_and_report, build_packed_atlas_with_report,
    build_packed_fallback_atlas, AtlasBuildOptions, AtlasBuildReport, AtlasSolverBackend,
};
pub use chart::{Chart, ChartKind, ChartQuality};
pub use io::{
    gltf::load_gltf,
    gltf_write::{write_glb_asset, write_gltf_asset},
    load_mesh_asset,
    obj::{
        load_obj, parse_obj, write_mtl_asset, write_obj, write_obj_asset, write_obj_asset_with_mtl,
        ObjMesh,
    },
    MeshAsset,
};
pub use mesh::{Face, Mesh, Vec2, Vec3};
pub use pack::{
    AtlasPack, Island, MaxRectsPacker, PackValidationReport, PackedIsland, PackingOptions,
    PolygonBounds, ShelfPacker, UdimAtlasPack, UdimOptions, UdimTilePack,
};
pub use pipeline::{CoverageSummary, ProductionConfig, ProductionPipeline, ProductionPlan};
pub use repair::{
    repair_asset, repair_ratio, repair_ratio_json, repair_summary_note, RepairOptions, RepairReport,
};
pub use report::{escape_json, finite_json_number, PipelineReport, StageReport, StageStatus};
pub use topology::{connected_face_components, TopologyReport, TopologyValidator};
pub use uv::{UvMetrics, UvQualityMetrics, UvSet};
