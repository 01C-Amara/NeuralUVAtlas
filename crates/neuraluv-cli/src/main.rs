use neuraluv_core::{
    build_packed_atlas_with_report, escape_json, load_mesh_asset, write_mtl_asset,
    write_obj_asset_with_mtl, Face, Mesh, ProductionConfig, ProductionPipeline, TopologyValidator,
    UvMetrics, Vec3,
};
use std::{fs, path::Path};

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    match args.get(1).map(String::as_str) {
        Some("help") | None => print_help(),
        Some("validate-demo") => validate_demo(),
        Some("plan-demo") => plan_demo(),
        Some("validate") => validate_path(&args[2..]),
        Some("plan") => plan_path(&args[2..]),
        Some("export-obj") => export_obj_path(&args[2..]),
        Some("unwrap") => unwrap_path(&args[2..]),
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
    println!("  validate MESH [--json] [--report PATH] [--strict]");
    println!("                 Validate an OBJ, GLTF, or GLB mesh");
    println!("  plan MESH [--min-chart-faces N] [--atlas-width F] [--atlas-height F]");
    println!("           [--padding F] [--no-rotate] [--no-fallback] [--json] [--report PATH]");
    println!("                 Plan chart/fallback coverage for an OBJ, GLTF, or GLB mesh");
    println!("  export-obj MESH OUT.obj");
    println!("                 Export canonical OBJ with loop UVs, normals, and materials");
    println!("  unwrap MESH --out OUT.obj [--json] [--report PATH] [--strict]");
    println!("                 Run native planning/packing validation and write OBJ/MTL output");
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

fn validate_path(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("validate requires an OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let output = parse_output_options(&args[1..]).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });
    let asset = load_mesh_asset(path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let report = TopologyValidator::default().validate(&asset.mesh);
    let uv_metrics = (!asset.face_texcoords.is_empty())
        .then(|| UvMetrics::evaluate_loop_uvs(&asset.face_texcoords, &asset.texcoords, 1.0e-12));
    let strict_ok = report.is_usable_for_charting()
        && uv_metrics
            .as_ref()
            .map(UvMetrics::is_locally_valid)
            .unwrap_or(true);

    if output.json || output.report_path.is_some() {
        let json = validation_json(
            path,
            asset.material_names.len(),
            asset.texcoords.len(),
            asset.normals.len(),
            &report,
            uv_metrics,
        );
        emit_output(&json, &output);
    } else {
        println!("path: {path}");
        println!("vertices: {}", report.vertex_count);
        println!("faces: {}", report.face_count);
        println!("materials: {}", asset.material_names.len());
        println!("texcoords: {}", asset.texcoords.len());
        println!("normals: {}", asset.normals.len());
        println!("boundary_edges: {}", report.boundary_edges);
        println!("non_manifold_edges: {}", report.non_manifold_edges);
        println!("degenerate_faces: {}", report.degenerate_faces);
        println!("connected_components: {}", report.connected_components);
        println!("usable_for_charting: {}", report.is_usable_for_charting());
        if let Some(uv_metrics) = uv_metrics {
            println!("uv_faces: {}", uv_metrics.face_count);
            println!("uv_flipped_triangles: {}", uv_metrics.flipped_triangles);
            println!("uv_zero_area_triangles: {}", uv_metrics.zero_area_triangles);
            println!("uv_missing_faces: {}", uv_metrics.missing_uv_faces);
            println!("uv_invalid_indices: {}", uv_metrics.invalid_uv_indices);
            println!("uv_non_finite: {}", uv_metrics.non_finite_uvs);
        }
    }
    if output.strict && !strict_ok {
        std::process::exit(1);
    }
}

fn plan_path(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("plan requires an OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let (config, output) = parse_plan_args(&args[1..]).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });
    let asset = load_mesh_asset(path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let pipeline = ProductionPipeline::new(config);
    let (charts, coverage, report) = pipeline.plan_mesh(&asset.mesh);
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

    if output.json || output.report_path.is_some() {
        let json = plan_json(
            path,
            charts.len(),
            neural_charts,
            fallback_charts,
            coverage.to_json(),
            report.to_json(),
        );
        emit_output(&json, &output);
    } else {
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
}

fn export_obj_path(args: &[String]) {
    let Some(input_path) = args.first() else {
        eprintln!("export-obj requires an input OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let Some(output_path) = args.get(1) else {
        eprintln!("export-obj requires an output OBJ path");
        std::process::exit(2);
    };
    if args.len() > 2 {
        eprintln!("export-obj accepts exactly two paths");
        std::process::exit(2);
    }

    let asset = load_mesh_asset(input_path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    write_obj_bundle(&asset, output_path);
    println!("wrote: {output_path}");
    println!(
        "wrote: {}",
        Path::new(output_path).with_extension("mtl").display()
    );
}

fn unwrap_path(args: &[String]) {
    let Some(input_path) = args.first() else {
        eprintln!("unwrap requires an input OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let (config, output_obj, output) = parse_unwrap_args(&args[1..]).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });

    let asset = load_mesh_asset(input_path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let pipeline = ProductionPipeline::new(config);
    let plan = pipeline.plan_mesh_with_pack(&asset.mesh);
    let (output_asset, atlas_report) =
        build_packed_atlas_with_report(&asset, &plan.charts, &plan.pack);
    let output_uv_metrics = UvMetrics::evaluate_loop_uvs(
        &output_asset.face_texcoords,
        &output_asset.texcoords,
        1.0e-12,
    );

    write_obj_bundle(&output_asset, &output_obj);

    let neural_charts = plan
        .charts
        .iter()
        .filter(|chart| matches!(chart.kind, neuraluv_core::ChartKind::NeuralCandidate))
        .count();
    let fallback_charts = plan
        .charts
        .iter()
        .filter(|chart| {
            matches!(
                chart.kind,
                neuraluv_core::ChartKind::PcaFallback | neuraluv_core::ChartKind::PerFaceFallback
            )
        })
        .count();
    let json = unwrap_json(
        input_path,
        &output_obj,
        plan.charts.len(),
        neural_charts,
        fallback_charts,
        plan.coverage.to_json(),
        plan.report.to_json(),
        atlas_report.to_json(),
        output_uv_metrics.to_json(),
    );
    emit_output(&json, &output);
    if !output.json {
        println!("wrote: {output_obj}");
        println!("status: {:?}", plan.report.status);
        println!("coverage_ratio: {:.6}", plan.coverage.coverage_ratio());
        println!("output_uv_valid: {}", output_uv_metrics.is_locally_valid());
    }
    if output.strict
        && (!output_uv_metrics.is_locally_valid()
            || matches!(plan.report.status, neuraluv_core::StageStatus::Failed))
    {
        std::process::exit(1);
    }
}

fn write_obj_bundle(asset: &neuraluv_core::MeshAsset, output_path: &str) {
    let mtl_path = Path::new(output_path).with_extension("mtl");
    let mtl_name = mtl_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("materials.mtl");

    fs::write(output_path, write_obj_asset_with_mtl(asset, Some(mtl_name))).unwrap_or_else(|err| {
        eprintln!("failed to write {output_path}: {err}");
        std::process::exit(1);
    });
    fs::write(&mtl_path, write_mtl_asset(asset)).unwrap_or_else(|err| {
        eprintln!("failed to write {}: {err}", mtl_path.display());
        std::process::exit(1);
    });
}

fn parse_plan_args(args: &[String]) -> Result<(ProductionConfig, OutputOptions), String> {
    let mut config = ProductionConfig::default();
    let mut output = OutputOptions::default();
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
            "--atlas-width" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--atlas-width requires a value".to_string())?;
                config.atlas_width = value
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --atlas-width value: {err}"))?;
                i += 2;
            }
            "--atlas-height" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--atlas-height requires a value".to_string())?;
                config.atlas_height = value
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --atlas-height value: {err}"))?;
                i += 2;
            }
            "--no-rotate" => {
                config.allow_rotate_90 = false;
                i += 1;
            }
            "--no-fallback" => {
                config.allow_fallback = false;
                i += 1;
            }
            "--json" => {
                output.json = true;
                i += 1;
            }
            "--report" => {
                output.report_path = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--report requires a path".to_string())?
                        .clone(),
                );
                i += 2;
            }
            other => return Err(format!("unknown plan option: {other}")),
        }
    }
    Ok((config, output))
}

fn parse_unwrap_args(args: &[String]) -> Result<(ProductionConfig, String, OutputOptions), String> {
    let mut config = ProductionConfig::default();
    let mut output_obj = None;
    let mut output = OutputOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                output_obj = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--out requires a path".to_string())?
                        .clone(),
                );
                i += 2;
            }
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
            "--atlas-width" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--atlas-width requires a value".to_string())?;
                config.atlas_width = value
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --atlas-width value: {err}"))?;
                i += 2;
            }
            "--atlas-height" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--atlas-height requires a value".to_string())?;
                config.atlas_height = value
                    .parse::<f64>()
                    .map_err(|err| format!("invalid --atlas-height value: {err}"))?;
                i += 2;
            }
            "--no-rotate" => {
                config.allow_rotate_90 = false;
                i += 1;
            }
            "--no-fallback" => {
                config.allow_fallback = false;
                i += 1;
            }
            "--json" => {
                output.json = true;
                i += 1;
            }
            "--strict" => {
                output.strict = true;
                i += 1;
            }
            "--report" => {
                output.report_path = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--report requires a path".to_string())?
                        .clone(),
                );
                i += 2;
            }
            other => return Err(format!("unknown unwrap option: {other}")),
        }
    }

    let output_obj = output_obj.ok_or_else(|| "unwrap requires --out OUT.obj".to_string())?;
    Ok((config, output_obj, output))
}

#[derive(Debug, Clone, Default)]
struct OutputOptions {
    json: bool,
    strict: bool,
    report_path: Option<String>,
}

fn parse_output_options(args: &[String]) -> Result<OutputOptions, String> {
    let mut output = OutputOptions::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                output.json = true;
                i += 1;
            }
            "--strict" => {
                output.strict = true;
                i += 1;
            }
            "--report" => {
                output.report_path = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--report requires a path".to_string())?
                        .clone(),
                );
                i += 2;
            }
            other => return Err(format!("unknown output option: {other}")),
        }
    }
    Ok(output)
}

fn emit_output(json: &str, output: &OutputOptions) {
    if let Some(path) = &output.report_path {
        fs::write(path, json).unwrap_or_else(|err| {
            eprintln!("failed to write report {path}: {err}");
            std::process::exit(1);
        });
    }
    if output.json {
        println!("{json}");
    }
}

fn validation_json(
    path: &str,
    material_count: usize,
    texcoord_count: usize,
    normal_count: usize,
    topology: &neuraluv_core::TopologyReport,
    uv_metrics: Option<UvMetrics>,
) -> String {
    format!(
        concat!(
            "{{",
            "\"path\":\"{}\",",
            "\"materials\":{},",
            "\"texcoords\":{},",
            "\"normals\":{},",
            "\"topology\":{},",
            "\"uv_metrics\":{}",
            "}}"
        ),
        escape_json(path),
        material_count,
        texcoord_count,
        normal_count,
        topology.to_json(),
        uv_metrics
            .map(|metrics| metrics.to_json())
            .unwrap_or_else(|| "null".to_string())
    )
}

fn plan_json(
    path: &str,
    charts: usize,
    neural_charts: usize,
    fallback_charts: usize,
    coverage_json: String,
    pipeline_json: String,
) -> String {
    format!(
        concat!(
            "{{",
            "\"path\":\"{}\",",
            "\"charts\":{},",
            "\"neural_charts\":{},",
            "\"fallback_charts\":{},",
            "\"coverage\":{},",
            "\"pipeline\":{}",
            "}}"
        ),
        escape_json(path),
        charts,
        neural_charts,
        fallback_charts,
        coverage_json,
        pipeline_json
    )
}

fn unwrap_json(
    input_path: &str,
    output_path: &str,
    charts: usize,
    neural_charts: usize,
    fallback_charts: usize,
    coverage_json: String,
    pipeline_json: String,
    atlas_report_json: String,
    output_uv_metrics_json: String,
) -> String {
    format!(
        concat!(
            "{{",
            "\"input_path\":\"{}\",",
            "\"output_path\":\"{}\",",
            "\"charts\":{},",
            "\"neural_charts\":{},",
            "\"fallback_charts\":{},",
            "\"coverage\":{},",
            "\"pipeline\":{}",
            ",\"atlas_writeback\":{}",
            ",\"output_uv_metrics\":{}",
            "}}"
        ),
        escape_json(input_path),
        escape_json(output_path),
        charts,
        neural_charts,
        fallback_charts,
        coverage_json,
        pipeline_json,
        atlas_report_json,
        output_uv_metrics_json
    )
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
