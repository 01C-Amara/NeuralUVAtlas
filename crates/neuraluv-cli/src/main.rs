use neuraluv_core::{
    build_packed_atlas_with_options_and_report, escape_json, load_mesh_asset, repair_asset,
    write_glb_asset, write_gltf_asset, write_mtl_asset, write_obj_asset_with_mtl,
    AtlasBuildOptions, AtlasSolverBackend, Face, Mesh, ProductionConfig, ProductionPipeline,
    RepairOptions, RepairReport, TopologyValidator, UvMetrics, UvQualityMetrics, Vec3,
};
use std::{fs, path::Path, process::Command};

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    match args.get(1).map(String::as_str) {
        Some("help") | None => print_help(),
        Some("validate-demo") => validate_demo(),
        Some("plan-demo") => plan_demo(),
        Some("validate") => validate_path(&args[2..]),
        Some("plan") => plan_path(&args[2..]),
        Some("repair") => repair_path(&args[2..]),
        Some("export-obj") => export_obj_path(&args[2..]),
        Some("export-gltf") => export_gltf_path(&args[2..]),
        Some("export-glb") => export_glb_path(&args[2..]),
        Some("unwrap") => unwrap_path(&args[2..]),
        Some(other) => {
            eprintln!("unknown command: {other}");
            print_help();
            std::process::exit(2);
        }
    }
}

fn print_help() {
    println!("neuraluv atlas CLI");
    println!();
    println!("Commands:");
    println!("  help           Show this message");
    println!("  validate-demo  Run topology validation on a built-in square mesh");
    println!("  plan-demo      Run atlas planning on a built-in mesh");
    println!("  validate MESH [--json] [--report PATH] [--strict]");
    println!("                 Validate an OBJ, GLTF, or GLB mesh");
    println!("  plan MESH [--min-chart-faces N] [--atlas-width F] [--atlas-height F]");
    println!("           [--padding F] [--udim-tiles-u N] [--udim-tiles-v N]");
    println!("           [--no-rotate] [--no-fallback] [--json] [--report PATH]");
    println!("                 Plan chart/fallback coverage for an OBJ, GLTF, or GLB mesh");
    println!("  export-obj MESH OUT.obj");
    println!("                 Export canonical OBJ with loop UVs, normals, and materials");
    println!("  export-gltf MESH OUT.gltf");
    println!("                 Export embedded-buffer glTF with loop-expanded UVs");
    println!("  export-glb MESH OUT.glb");
    println!("                 Export binary GLB with loop-expanded UVs");
    println!("  repair MESH OUT.obj [--json] [--report PATH]");
    println!(
        "                 Repair duplicate/near-duplicate vertices, invalid faces, degenerates, and unreferenced vertices"
    );
    println!(
        "  unwrap MESH --out OUT.obj [--solver paper-native|auto|classic|neural-native|per-face|paper-neural]"
    );
    println!("           [--udim-tiles-u N] [--udim-tiles-v N] [--repair]");
    println!("           [--paper-runner PATH] [--external-arg VALUE] [--json] [--report PATH] [--strict]");
    println!(
        "                 Run planning/packing, write OBJ/MTL output, and validate generated UVs; default solver is paper-native"
    );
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

fn export_gltf_path(args: &[String]) {
    let Some(input_path) = args.first() else {
        eprintln!("export-gltf requires an input OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let Some(output_path) = args.get(1) else {
        eprintln!("export-gltf requires an output GLTF path");
        std::process::exit(2);
    };
    if args.len() > 2 {
        eprintln!("export-gltf accepts exactly two paths");
        std::process::exit(2);
    }

    let asset = load_mesh_asset(input_path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    fs::write(output_path, write_gltf_asset(&asset)).unwrap_or_else(|err| {
        eprintln!("failed to write {output_path}: {err}");
        std::process::exit(1);
    });
    println!("wrote: {output_path}");
}

fn export_glb_path(args: &[String]) {
    let Some(input_path) = args.first() else {
        eprintln!("export-glb requires an input OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let Some(output_path) = args.get(1) else {
        eprintln!("export-glb requires an output GLB path");
        std::process::exit(2);
    };
    if args.len() > 2 {
        eprintln!("export-glb accepts exactly two paths");
        std::process::exit(2);
    }

    let asset = load_mesh_asset(input_path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    fs::write(output_path, write_glb_asset(&asset)).unwrap_or_else(|err| {
        eprintln!("failed to write {output_path}: {err}");
        std::process::exit(1);
    });
    println!("wrote: {output_path}");
}

fn repair_path(args: &[String]) {
    let Some(input_path) = args.first() else {
        eprintln!("repair requires an input OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let Some(output_path) = args.get(1) else {
        eprintln!("repair requires an output OBJ path");
        std::process::exit(2);
    };
    let output = parse_output_options(&args[2..]).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });

    let asset = load_mesh_asset(input_path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let (repaired, report) = repair_asset(&asset, RepairOptions::default());
    write_obj_bundle(&repaired, output_path);

    let json = repair_json(input_path, output_path, report);
    emit_output(&json, &output);
    if !output.json {
        println!("wrote: {output_path}");
        println!(
            "wrote: {}",
            Path::new(output_path).with_extension("mtl").display()
        );
        println!(
            "vertices: {} -> {}",
            report.input_vertices, report.output_vertices
        );
        println!("faces: {} -> {}", report.input_faces, report.output_faces);
        println!("changed: {}", report.changed());
    }
}

fn unwrap_path(args: &[String]) {
    let Some(input_path) = args.first() else {
        eprintln!("unwrap requires an input OBJ, GLTF, or GLB path");
        std::process::exit(2);
    };
    let (config, output_obj, options) = parse_unwrap_args(&args[1..]).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(2);
    });

    let loaded_asset = load_mesh_asset(input_path).unwrap_or_else(|err| {
        eprintln!("{err}");
        std::process::exit(1);
    });
    let (asset, repair_report, external_input_path) = if options.repair {
        let (repaired, report) = repair_asset(&loaded_asset, RepairOptions::default());
        let external_path = if options.external_solver.is_some() {
            let path = format!("/tmp/neuraluv_repaired_{}.obj", std::process::id());
            write_obj_bundle(&repaired, &path);
            path
        } else {
            input_path.clone()
        };
        (repaired, Some(report), external_path)
    } else {
        (loaded_asset, None, input_path.clone())
    };
    let pipeline = ProductionPipeline::new(config);
    let plan = pipeline.plan_mesh_with_pack(&asset.mesh);
    if let Some(external) = &options.external_solver {
        run_external_solver(&external_input_path, &output_obj, external);
        let output_asset = load_mesh_asset(&output_obj).unwrap_or_else(|err| {
            eprintln!("external solver wrote an unreadable OBJ: {err}");
            std::process::exit(1);
        });
        let output_uv_metrics = UvMetrics::evaluate_loop_uvs(
            &output_asset.face_texcoords,
            &output_asset.texcoords,
            1.0e-12,
        );
        let output_quality_metrics = UvQualityMetrics::evaluate_loop_uvs(
            &output_asset.mesh,
            &output_asset.face_texcoords,
            &output_asset.texcoords,
        );
        let neural_charts = count_neural_charts(&plan.charts);
        let fallback_charts = count_fallback_charts(&plan.charts);
        let json = unwrap_external_json(
            input_path,
            &output_obj,
            external.solver_name.as_str(),
            &external.command,
            &external.extra_args,
            plan.charts.len(),
            neural_charts,
            fallback_charts,
            plan.coverage.to_json(),
            plan.report.to_json(),
            repair_report_json(repair_report),
            output_uv_metrics.to_json(),
            output_quality_metrics.to_json(),
        );
        emit_output(&json, &options.output);
        if !options.output.json {
            println!("wrote: {output_obj}");
            println!("solver: {}", external.solver_name);
            println!("status: {:?}", plan.report.status);
            println!("coverage_ratio: {:.6}", plan.coverage.coverage_ratio());
            println!("output_uv_valid: {}", output_uv_metrics.is_locally_valid());
        }
        if options.output.strict
            && (!output_uv_metrics.is_locally_valid()
                || !output_quality_metrics.is_finite()
                || matches!(plan.report.status, neuraluv_core::StageStatus::Failed))
        {
            std::process::exit(1);
        }
        return;
    }

    let (output_asset, atlas_report) =
        build_packed_atlas_with_options_and_report(&asset, &plan.charts, &plan.pack, options.atlas);
    let output_uv_metrics = UvMetrics::evaluate_loop_uvs(
        &output_asset.face_texcoords,
        &output_asset.texcoords,
        1.0e-12,
    );
    let output_quality_metrics = UvQualityMetrics::evaluate_loop_uvs(
        &output_asset.mesh,
        &output_asset.face_texcoords,
        &output_asset.texcoords,
    );

    write_obj_bundle(&output_asset, &output_obj);

    let neural_charts = count_neural_charts(&plan.charts);
    let fallback_charts = count_fallback_charts(&plan.charts);
    let json = unwrap_json(
        input_path,
        &output_obj,
        plan.charts.len(),
        neural_charts,
        fallback_charts,
        plan.coverage.to_json(),
        plan.report.to_json(),
        repair_report_json(repair_report),
        atlas_report.to_json(),
        output_uv_metrics.to_json(),
        output_quality_metrics.to_json(),
    );
    emit_output(&json, &options.output);
    if !options.output.json {
        println!("wrote: {output_obj}");
        println!("status: {:?}", plan.report.status);
        println!("coverage_ratio: {:.6}", plan.coverage.coverage_ratio());
        println!("output_uv_valid: {}", output_uv_metrics.is_locally_valid());
    }
    if options.output.strict
        && (!output_uv_metrics.is_locally_valid()
            || !output_quality_metrics.is_finite()
            || matches!(plan.report.status, neuraluv_core::StageStatus::Failed))
    {
        std::process::exit(1);
    }
}

fn count_neural_charts(charts: &[neuraluv_core::Chart]) -> usize {
    charts
        .iter()
        .filter(|chart| matches!(chart.kind, neuraluv_core::ChartKind::NeuralCandidate))
        .count()
}

fn count_fallback_charts(charts: &[neuraluv_core::Chart]) -> usize {
    charts
        .iter()
        .filter(|chart| {
            matches!(
                chart.kind,
                neuraluv_core::ChartKind::PcaFallback | neuraluv_core::ChartKind::PerFaceFallback
            )
        })
        .count()
}

fn run_external_solver(input_path: &str, output_path: &str, external: &ExternalSolverOptions) {
    let output = Command::new(&external.command)
        .args(&external.extra_args)
        .arg("--input")
        .arg(input_path)
        .arg("--output")
        .arg(output_path)
        .output()
        .unwrap_or_else(|err| {
            eprintln!(
                "failed to run {} solver '{}': {err}",
                external.solver_name, external.command
            );
            std::process::exit(1);
        });
    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        eprintln!(
            "{} solver '{}' exited with status {}",
            external.solver_name, external.command, output.status
        );
        if !stdout.trim().is_empty() {
            eprintln!("--- solver stdout ---\n{stdout}");
        }
        if !stderr.trim().is_empty() {
            eprintln!("--- solver stderr ---\n{stderr}");
        }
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
            "--udim-tiles-u" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--udim-tiles-u requires a value".to_string())?;
                config.udim_tiles_u = value
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --udim-tiles-u value: {err}"))?
                    .max(1);
                i += 2;
            }
            "--udim-tiles-v" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--udim-tiles-v requires a value".to_string())?;
                config.udim_tiles_v = value
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --udim-tiles-v value: {err}"))?
                    .max(1);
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

fn parse_unwrap_args(args: &[String]) -> Result<(ProductionConfig, String, UnwrapOptions), String> {
    let mut config = ProductionConfig::default();
    let mut output_obj = None;
    let mut options = UnwrapOptions::default();
    let mut solver_name = "paper-native".to_string();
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
            "--udim-tiles-u" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--udim-tiles-u requires a value".to_string())?;
                config.udim_tiles_u = value
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --udim-tiles-u value: {err}"))?
                    .max(1);
                i += 2;
            }
            "--udim-tiles-v" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--udim-tiles-v requires a value".to_string())?;
                config.udim_tiles_v = value
                    .parse::<usize>()
                    .map_err(|err| format!("invalid --udim-tiles-v value: {err}"))?
                    .max(1);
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
                options.output.json = true;
                i += 1;
            }
            "--strict" => {
                options.output.strict = true;
                i += 1;
            }
            "--repair" => {
                options.repair = true;
                i += 1;
            }
            "--report" => {
                options.output.report_path = Some(
                    args.get(i + 1)
                        .ok_or_else(|| "--report requires a path".to_string())?
                        .clone(),
                );
                i += 2;
            }
            "--solver" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--solver requires a value".to_string())?;
                options.atlas.solver = parse_native_solver(value)?;
                solver_name = value.clone();
                if let Some(external) = &mut options.external_solver {
                    external.solver_name = solver_name.clone();
                }
                i += 2;
            }
            "--paper-runner" | "--external-solver" => {
                let extra_args = options
                    .external_solver
                    .take()
                    .map(|external| external.extra_args)
                    .unwrap_or_default();
                options.external_solver = Some(ExternalSolverOptions {
                    solver_name: solver_name.clone(),
                    command: args
                        .get(i + 1)
                        .ok_or_else(|| format!("{} requires a path", args[i]))?
                        .clone(),
                    extra_args,
                });
                i += 2;
            }
            "--external-arg" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "--external-arg requires a value".to_string())?
                    .clone();
                options
                    .external_solver
                    .get_or_insert_with(|| ExternalSolverOptions {
                        solver_name: solver_name.clone(),
                        command: String::new(),
                        extra_args: Vec::new(),
                    })
                    .extra_args
                    .push(value);
                i += 2;
            }
            other => return Err(format!("unknown unwrap option: {other}")),
        }
    }

    let output_obj = output_obj.ok_or_else(|| "unwrap requires --out OUT.obj".to_string())?;
    if matches!(solver_name.as_str(), "paper-neural" | "neural" | "external")
        && options.external_solver.is_none()
    {
        return Err(format!(
            "--solver {solver_name} requires --paper-runner PATH or --external-solver PATH"
        ));
    }
    if options
        .external_solver
        .as_ref()
        .map(|external| external.command.is_empty())
        .unwrap_or(false)
    {
        return Err(
            "--external-arg must be used with --paper-runner PATH or --external-solver PATH"
                .to_string(),
        );
    }
    Ok((config, output_obj, options))
}

fn parse_native_solver(value: &str) -> Result<AtlasSolverBackend, String> {
    match value {
        "auto" => Ok(AtlasSolverBackend::Auto),
        "classic" | "classic-planar" | "planar" => Ok(AtlasSolverBackend::ClassicPlanar),
        "neural-native" | "native-neural" | "paper-native" | "native-paper" => {
            Ok(AtlasSolverBackend::NeuralNative)
        }
        "per-face" | "fallback" => Ok(AtlasSolverBackend::PerFace),
        "paper-neural" | "neural" | "external" => Ok(AtlasSolverBackend::Auto),
        other => Err(format!(
            "unknown solver '{other}' (expected auto, classic, neural-native, paper-native, per-face, or paper-neural)"
        )),
    }
}

#[derive(Debug, Clone)]
struct UnwrapOptions {
    output: OutputOptions,
    atlas: AtlasBuildOptions,
    external_solver: Option<ExternalSolverOptions>,
    repair: bool,
}

impl Default for UnwrapOptions {
    fn default() -> Self {
        Self {
            output: OutputOptions::default(),
            atlas: AtlasBuildOptions {
                solver: AtlasSolverBackend::NeuralNative,
            },
            external_solver: None,
            repair: false,
        }
    }
}

#[derive(Debug, Clone)]
struct ExternalSolverOptions {
    solver_name: String,
    command: String,
    extra_args: Vec<String>,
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

fn repair_json(input_path: &str, output_path: &str, report: RepairReport) -> String {
    format!(
        concat!(
            "{{",
            "\"input_path\":\"{}\",",
            "\"output_path\":\"{}\",",
            "\"repair\":{}",
            "}}"
        ),
        escape_json(input_path),
        escape_json(output_path),
        report.to_json()
    )
}

fn repair_report_json(report: Option<RepairReport>) -> String {
    report
        .map(RepairReport::to_json)
        .unwrap_or_else(|| "null".to_string())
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
    repair_json: String,
    atlas_report_json: String,
    output_uv_metrics_json: String,
    output_quality_metrics_json: String,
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
            ",\"repair\":{}",
            ",\"atlas_writeback\":{}",
            ",\"output_uv_metrics\":{}",
            ",\"output_quality_metrics\":{}",
            "}}"
        ),
        escape_json(input_path),
        escape_json(output_path),
        charts,
        neural_charts,
        fallback_charts,
        coverage_json,
        pipeline_json,
        repair_json,
        atlas_report_json,
        output_uv_metrics_json,
        output_quality_metrics_json
    )
}

fn unwrap_external_json(
    input_path: &str,
    output_path: &str,
    solver_name: &str,
    external_command: &str,
    external_args: &[String],
    charts: usize,
    neural_charts: usize,
    fallback_charts: usize,
    coverage_json: String,
    pipeline_json: String,
    repair_json: String,
    output_uv_metrics_json: String,
    output_quality_metrics_json: String,
) -> String {
    format!(
        concat!(
            "{{",
            "\"input_path\":\"{}\",",
            "\"output_path\":\"{}\",",
            "\"solver\":\"{}\",",
            "\"external_solver\":\"{}\",",
            "\"external_args\":[{}],",
            "\"charts\":{},",
            "\"neural_charts\":{},",
            "\"fallback_charts\":{},",
            "\"coverage\":{},",
            "\"pipeline\":{}",
            ",\"repair\":{}",
            ",\"output_uv_metrics\":{}",
            ",\"output_quality_metrics\":{}",
            "}}"
        ),
        escape_json(input_path),
        escape_json(output_path),
        escape_json(solver_name),
        escape_json(external_command),
        external_args
            .iter()
            .map(|arg| format!("\"{}\"", escape_json(arg)))
            .collect::<Vec<_>>()
            .join(","),
        charts,
        neural_charts,
        fallback_charts,
        coverage_json,
        pipeline_json,
        repair_json,
        output_uv_metrics_json,
        output_quality_metrics_json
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
