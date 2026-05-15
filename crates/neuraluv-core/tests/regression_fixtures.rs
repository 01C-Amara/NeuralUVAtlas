use neuraluv_core::{load_obj, ProductionConfig, ProductionPipeline, TopologyValidator, UvMetrics};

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
