use neuraluv_core::{
    load_obj, Face, Mesh, ProductionConfig, ProductionPipeline, TopologyValidator, UvMetrics, Vec3,
};

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    match args.get(1).map(String::as_str) {
        Some("help") | None => print_help(),
        Some("validate-demo") => validate_demo(),
        Some("plan-demo") => plan_demo(),
        Some("validate") => validate_path(args.get(2)),
        Some("plan") => plan_path(&args[2..]),
        Some(other) => {
            eprintln!("unknown command: {other}");
            print_help();
            std::process::exit(2);
        }
    }
}

fn print_help() {
    println!("neuraluv production CLI");
    println!();
    println!("Commands:");
    println!("  help           Show this message");
    println!("  validate-demo  Run topology validation on a built-in square mesh");
    println!("  plan-demo      Run the production planning skeleton on a built-in mesh");
    println!("  validate OBJ   Validate an OBJ mesh");
    println!("  plan OBJ [--min-chart-faces N] [--padding F] [--no-fallback]");
    println!("                 Plan chart/fallback coverage for an OBJ mesh");
}

fn validate_demo() {
    let mesh = demo_mesh();
    let report = TopologyValidator::default().validate(&mesh);
    println!("vertices: {}", report.vertex_count);
    println!("faces: {}", report.face_count);
    println!("boundary_edges: {}", report.boundary_edges);
    println!("non_manifold_edges: {}", report.non_manifold_edges);
    println!("degenerate_faces: {}", report.degenerate_faces);
    println!("connected_components: {}", report.connected_components);
}

fn plan_demo() {
    let mesh = demo_mesh();
    let pipeline = ProductionPipeline::new(ProductionConfig::default());
    let (charts, coverage, report) = pipeline.plan_mesh(&mesh);
    println!("charts: {}", charts.len());
    println!("coverage_ratio: {:.3}", coverage.coverage_ratio());
    println!("atlas_occupancy: {:.3}", report.atlas_occupancy);
    println!("status: {:?}", report.status);
}

fn validate_path(path: Option<&String>) {
    let Some(path) = path else {
        eprintln!("validate requires an OBJ path");
        std::process::exit(2);
    };
    let obj = load_obj(path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let report = TopologyValidator::default().validate(&obj.mesh);
    println!("path: {path}");
    println!("vertices: {}", report.vertex_count);
    println!("faces: {}", report.face_count);
    println!("materials: {}", obj.material_names.len());
    println!("texcoords: {}", obj.texcoords.len());
    println!("boundary_edges: {}", report.boundary_edges);
    println!("non_manifold_edges: {}", report.non_manifold_edges);
    println!("degenerate_faces: {}", report.degenerate_faces);
    println!("connected_components: {}", report.connected_components);
    println!("usable_for_charting: {}", report.is_usable_for_charting());
    if !obj.face_texcoords.is_empty() {
        let uv_metrics = UvMetrics::evaluate_loop_uvs(&obj.face_texcoords, &obj.texcoords, 1.0e-12);
        println!("uv_faces: {}", uv_metrics.face_count);
        println!("uv_flipped_triangles: {}", uv_metrics.flipped_triangles);
        println!("uv_zero_area_triangles: {}", uv_metrics.zero_area_triangles);
    }
}

fn plan_path(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("plan requires an OBJ path");
        std::process::exit(2);
    };
    let config = parse_plan_config(&args[1..]).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });
    let obj = load_obj(path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let pipeline = ProductionPipeline::new(config);
    let (charts, coverage, report) = pipeline.plan_mesh(&obj.mesh);
    let neural_charts = charts
        .iter()
        .filter(|chart| matches!(chart.kind, neuraluv_core::ChartKind::NeuralCandidate))
        .count();
    let fallback_charts = charts
        .iter()
        .filter(|chart| {
            matches!(
                chart.kind,
                neuraluv_core::ChartKind::PcaFallback | neuraluv_core::ChartKind::PerFaceFallback
            )
        })
        .count();

    println!("path: {path}");
    println!("charts: {}", charts.len());
    println!("neural_charts: {neural_charts}");
    println!("fallback_charts: {fallback_charts}");
    println!("input_faces: {}", coverage.input_faces);
    println!("neural_faces: {}", coverage.neural_faces);
    println!("fallback_faces: {}", coverage.fallback_faces);
    println!("coverage_ratio: {:.6}", coverage.coverage_ratio());
    println!("atlas_occupancy: {:.6}", report.atlas_occupancy);
    println!("status: {:?}", report.status);
}

fn parse_plan_config(args: &[String]) -> Result<ProductionConfig, String> {
    let mut config = ProductionConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--min-chart-faces" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--min-chart-faces requires a value".to_string())?;
                config.min_chart_faces = value
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --min-chart-faces value: {err}"))?;
                i += 2;
            }
            "--padding" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--padding requires a value".to_string())?;
                config.padding = value
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --padding value: {err}"))?;
                i += 2;
            }
            "--no-fallback" => {
                config.allow_fallback = false;
                i += 1;
            }
            other => return Err(format!("unknown plan option: {other}")),
        }
    }
    Ok(config)
}

fn demo_mesh() -> Mesh {
    Mesh::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        vec![Face([0, 1, 2]), Face([0, 2, 3])],
    )
}
