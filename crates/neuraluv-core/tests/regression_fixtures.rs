use neuraluv_core::{
    build_packed_atlas_with_options_and_report, load_obj, repair_asset, AtlasBuildOptions,
    AtlasSolverBackend, ProductionConfig, ProductionPipeline, RepairOptions, TopologyValidator,
    UvMetrics,
};
use std::path::PathBuf;
use std::process::Command;

#[test]
fn non_manifold_fragment_routes_to_full_fallback() {
    let asset = load_obj("../../fixtures/non_manifold_fragment.obj").unwrap();
    let topology = TopologyValidator::default().validate(&asset.mesh);
    assert!(topology.non_manifold_edges > 0);

    let pipeline = ProductionPipeline::new(ProductionConfig {
        min_chart_faces: 2,
        allow_fallback: true,
        ..ProductionConfig::default()
    });
    let (charts, coverage, report) = pipeline.plan_mesh(&asset.mesh);

    assert_eq!(charts.len(), asset.mesh.faces.len());
    assert_eq!(coverage.input_faces, asset.mesh.faces.len());
    assert_eq!(coverage.fallback_faces, asset.mesh.faces.len());
    assert_eq!(coverage.coverage_ratio(), 1.0);
    assert_eq!(report.coverage_ratio, 1.0);
}

#[test]
fn missing_loop_uvs_are_reported_explicitly() {
    let asset = load_obj("../../fixtures/missing_loop_uv.obj").unwrap();
    let metrics = UvMetrics::evaluate_loop_uvs(&asset.face_texcoords, &asset.texcoords, 1.0e-12);

    assert_eq!(metrics.face_count, 1);
    assert_eq!(metrics.missing_uv_faces, 1);
    assert_eq!(metrics.zero_area_triangles, 0);
    assert!(!metrics.is_locally_valid());
}

#[test]
fn flipped_loop_uvs_are_reported_explicitly() {
    let asset = load_obj("../../fixtures/flipped_loop_uv.obj").unwrap();
    let metrics = UvMetrics::evaluate_loop_uvs(&asset.face_texcoords, &asset.texcoords, 1.0e-12);

    assert_eq!(metrics.face_count, 1);
    assert_eq!(metrics.flipped_triangles, 1);
    assert_eq!(metrics.missing_uv_faces, 0);
    assert!(!metrics.is_locally_valid());
}

#[test]
fn closed_manifold_fixture_gets_native_seam_cut() {
    let asset = load_obj("../../fixtures/closed_tetrahedron.obj").unwrap();
    let topology = TopologyValidator::default().validate(&asset.mesh);
    assert_eq!(topology.boundary_edges, 0);
    assert_eq!(topology.non_manifold_edges, 0);

    let pipeline = ProductionPipeline::new(ProductionConfig {
        min_chart_faces: 2,
        allow_fallback: true,
        ..ProductionConfig::default()
    });
    let (charts, coverage, report) = pipeline.plan_mesh(&asset.mesh);

    assert_eq!(charts.len(), 2);
    assert_eq!(coverage.neural_faces, 3);
    assert_eq!(coverage.fallback_faces, 1);
    assert_eq!(coverage.coverage_ratio(), 1.0);
    assert!(report.stages.iter().any(|stage| {
        stage.name == "chart_cutting"
            && stage.notes.iter().any(|note| {
                note.contains("closed_components=1") && note.contains("seam_cut_faces=1")
            })
    }));
}

#[test]
fn synthetic_repair_fixture_is_cleaned_deterministically() {
    let asset = load_obj("../../fixtures/duplicate_degenerate_repair.obj").unwrap();
    let (repaired, report) = repair_asset(&asset, RepairOptions::default());

    assert!(report.changed());
    assert_eq!(report.merged_vertices, 2);
    assert_eq!(report.removed_invalid_faces, 0);
    assert_eq!(report.removed_duplicate_index_faces, 2);
    assert_eq!(report.removed_duplicate_faces, 1);
    assert_eq!(report.removed_unreferenced_vertices, 1);
    assert_eq!(repaired.mesh.faces.len(), 1);
    assert_eq!(repaired.mesh.vertices.len(), 3);
}

#[test]
fn multi_material_fixture_preserves_face_materials() {
    let asset = load_obj("../../fixtures/multi_material_quad.obj").unwrap();

    assert_eq!(asset.material_names, vec!["red", "blue"]);
    assert_eq!(asset.face_materials, vec![Some(0), Some(1)]);
    assert_eq!(asset.face_texcoords.len(), 2);
    assert!(asset.face_texcoords.iter().all(Option::is_some));
}

#[test]
fn udim_planning_flattens_tiles_into_output_atlas_space() {
    let asset = load_obj("../../fixtures/closed_tetrahedron.obj").unwrap();
    let pipeline = ProductionPipeline::new(ProductionConfig {
        min_chart_faces: 2,
        atlas_width: 0.018,
        atlas_height: 0.018,
        padding: 0.0,
        udim_tiles_u: 2,
        udim_tiles_v: 2,
        allow_fallback: true,
        ..ProductionConfig::default()
    });
    let plan = pipeline.plan_mesh_with_pack(&asset.mesh);

    assert_eq!(plan.pack.atlas_width, 0.036);
    assert_eq!(plan.pack.atlas_height, 0.036);
    assert_eq!(plan.coverage.neural_faces, 3);
    assert_eq!(plan.coverage.fallback_faces, 1);
    assert!(plan.pack.validate().is_valid());
    assert!(plan
        .report
        .stages
        .iter()
        .any(|stage| stage.name == "udim_pack"));
    assert!(plan
        .pack
        .islands
        .iter()
        .any(|island| island.offset.x >= 0.018 || island.offset.y >= 0.018));
}

#[test]
fn native_paper_solver_matches_python_adapter_validity_when_available() {
    let Ok(adapter) = std::env::var("NEURALUV_PAPER_ADAPTER") else {
        eprintln!("set NEURALUV_PAPER_ADAPTER to run Python paper parity check");
        return;
    };
    let adapter_path = resolve_workspace_relative_path(&adapter);
    let input_path = "../../fixtures/simple_quad.obj";
    let python_output = std::env::temp_dir().join("neuraluv_python_paper_parity.obj");
    let status = Command::new("python3")
        .arg(adapter_path)
        .args([
            "--input",
            input_path,
            "--output",
            python_output.to_str().expect("utf8 temp path"),
            "--iterations",
            "80",
            "--spectral-k",
            "16",
            "--omega0",
            "15",
            "--device",
            "cpu",
        ])
        .status()
        .expect("run Python paper adapter");
    assert!(status.success(), "Python paper adapter failed");

    let python_asset = load_obj(python_output.to_str().expect("utf8 temp path")).unwrap();
    let python_metrics = UvMetrics::evaluate_loop_uvs(
        &python_asset.face_texcoords,
        &python_asset.texcoords,
        1.0e-12,
    );
    assert!(python_metrics.is_locally_valid());

    let previous_native_iters = std::env::var_os("NEURALUV_PAPER_NATIVE_ITERS");
    std::env::set_var("NEURALUV_PAPER_NATIVE_ITERS", "80");
    let asset = load_obj(input_path).unwrap();
    let pipeline = ProductionPipeline::new(ProductionConfig {
        min_chart_faces: 1,
        allow_fallback: true,
        ..ProductionConfig::default()
    });
    let plan = pipeline.plan_mesh_with_pack(&asset.mesh);
    let (native_asset, report) = build_packed_atlas_with_options_and_report(
        &asset,
        &plan.charts,
        &plan.pack,
        AtlasBuildOptions {
            solver: AtlasSolverBackend::NeuralNative,
        },
    );
    let native_metrics = UvMetrics::evaluate_loop_uvs(
        &native_asset.face_texcoords,
        &native_asset.texcoords,
        1.0e-12,
    );
    if let Some(value) = previous_native_iters {
        std::env::set_var("NEURALUV_PAPER_NATIVE_ITERS", value);
    } else {
        std::env::remove_var("NEURALUV_PAPER_NATIVE_ITERS");
    }

    assert_eq!(report.solver, AtlasSolverBackend::NeuralNative);
    assert_eq!(native_metrics.face_count, python_metrics.face_count);
    assert!(native_metrics.is_locally_valid());
}

fn resolve_workspace_relative_path(path: &str) -> PathBuf {
    let path = PathBuf::from(path);
    if path.is_absolute() || path.exists() {
        return path;
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let Some(workspace_root) = manifest_dir.parent().and_then(|path| path.parent()) else {
        return path;
    };
    let candidate = workspace_root.join(&path);
    if candidate.exists() {
        candidate
    } else {
        path
    }
}
