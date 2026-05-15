use neuraluv_core::{
    load_obj, repair_asset, ProductionConfig, ProductionPipeline, RepairOptions, TopologyValidator,
    UvMetrics,
};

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
