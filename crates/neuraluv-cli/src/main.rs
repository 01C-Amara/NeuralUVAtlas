use neuraluv_core::{
    Face, Mesh, ProductionConfig, ProductionPipeline, TopologyValidator, Vec3,
};

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    match args.get(1).map(String::as_str) {
        Some("help") | None => print_help(),
        Some("validate-demo") => validate_demo(),
        Some("plan-demo") => plan_demo(),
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
