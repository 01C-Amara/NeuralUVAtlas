use std::{
    ffi::{CStr, CString},
    fs,
    os::raw::c_char,
    path::Path,
};

use neuraluv_core::{
    build_packed_atlas_with_options_and_report, escape_json, load_mesh_asset, repair_asset,
    write_mtl_asset, write_obj_asset_with_mtl, AtlasBuildOptions, AtlasSolverBackend,
    ProductionConfig, ProductionPipeline, RepairOptions, TopologyValidator, UvMetrics,
    UvQualityMetrics,
};

#[no_mangle]
pub extern "C" fn neuraluv_version() -> *mut c_char {
    into_c_string(env!("CARGO_PKG_VERSION").to_string())
}

#[no_mangle]
pub unsafe extern "C" fn neuraluv_string_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        let _ = CString::from_raw(ptr);
    }
}

#[no_mangle]
pub unsafe extern "C" fn neuraluv_validate_file_json(path: *const c_char) -> *mut c_char {
    into_c_string(match c_string(path).and_then(validate_file_json) {
        Ok(json) => json,
        Err(err) => error_json(&err),
    })
}

#[no_mangle]
pub unsafe extern "C" fn neuraluv_repair_file_json(
    input_path: *const c_char,
    output_path: *const c_char,
) -> *mut c_char {
    into_c_string(
        match c_string(input_path).and_then(|input| {
            c_string(output_path).and_then(|output| repair_file_json(&input, &output))
        }) {
            Ok(json) => json,
            Err(err) => error_json(&err),
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn neuraluv_unwrap_file_json(
    input_path: *const c_char,
    output_path: *const c_char,
    solver: *const c_char,
    repair: bool,
) -> *mut c_char {
    into_c_string(
        match c_string(input_path).and_then(|input| {
            c_string(output_path).and_then(|output| {
                let solver = if solver.is_null() {
                    "auto".to_string()
                } else {
                    c_string(solver)?
                };
                unwrap_file_json(&input, &output, &solver, repair)
            })
        }) {
            Ok(json) => json,
            Err(err) => error_json(&err),
        },
    )
}

fn validate_file_json(path: String) -> Result<String, String> {
    let asset = load_mesh_asset(&path)?;
    let topology = TopologyValidator::default().validate(&asset.mesh);
    let uv_metrics = (!asset.face_texcoords.is_empty())
        .then(|| UvMetrics::evaluate_loop_uvs(&asset.face_texcoords, &asset.texcoords, 1.0e-12));
    Ok(format!(
        concat!(
            "{{",
            "\"ok\":true,",
            "\"path\":\"{}\",",
            "\"topology\":{},",
            "\"uv_metrics\":{}",
            "}}"
        ),
        escape_json(&path),
        topology.to_json(),
        uv_metrics
            .map(|metrics| metrics.to_json())
            .unwrap_or_else(|| "null".to_string())
    ))
}

fn repair_file_json(input_path: &str, output_path: &str) -> Result<String, String> {
    let asset = load_mesh_asset(input_path)?;
    let (repaired, report) = repair_asset(&asset, RepairOptions::default());
    write_obj_bundle(&repaired, output_path)?;
    Ok(format!(
        concat!(
            "{{",
            "\"ok\":true,",
            "\"input_path\":\"{}\",",
            "\"output_path\":\"{}\",",
            "\"repair\":{}",
            "}}"
        ),
        escape_json(input_path),
        escape_json(output_path),
        report.to_json()
    ))
}

fn unwrap_file_json(
    input_path: &str,
    output_path: &str,
    solver: &str,
    repair: bool,
) -> Result<String, String> {
    let loaded = load_mesh_asset(input_path)?;
    let (asset, repair_json) = if repair {
        let (asset, report) = repair_asset(&loaded, RepairOptions::default());
        (asset, report.to_json())
    } else {
        (loaded, "null".to_string())
    };
    let solver = parse_solver(solver)?;
    let pipeline = ProductionPipeline::new(ProductionConfig::default());
    let plan = pipeline.plan_mesh_with_pack(&asset.mesh);
    let (output_asset, atlas_report) = build_packed_atlas_with_options_and_report(
        &asset,
        &plan.charts,
        &plan.pack,
        AtlasBuildOptions { solver },
    );
    write_obj_bundle(&output_asset, output_path)?;

    let uv_metrics = UvMetrics::evaluate_loop_uvs(
        &output_asset.face_texcoords,
        &output_asset.texcoords,
        1.0e-12,
    );
    let quality = UvQualityMetrics::evaluate_loop_uvs(
        &output_asset.mesh,
        &output_asset.face_texcoords,
        &output_asset.texcoords,
    );
    Ok(format!(
        concat!(
            "{{",
            "\"ok\":true,",
            "\"input_path\":\"{}\",",
            "\"output_path\":\"{}\",",
            "\"solver\":\"{}\",",
            "\"coverage\":{},",
            "\"pipeline\":{},",
            "\"repair\":{},",
            "\"atlas_writeback\":{},",
            "\"output_uv_metrics\":{},",
            "\"output_quality_metrics\":{}",
            "}}"
        ),
        escape_json(input_path),
        escape_json(output_path),
        solver.as_str(),
        plan.coverage.to_json(),
        plan.report.to_json(),
        repair_json,
        atlas_report.to_json(),
        uv_metrics.to_json(),
        quality.to_json()
    ))
}

fn parse_solver(value: &str) -> Result<AtlasSolverBackend, String> {
    match value {
        "auto" => Ok(AtlasSolverBackend::Auto),
        "classic" | "classic-planar" | "planar" => Ok(AtlasSolverBackend::ClassicPlanar),
        "neural-native" | "native-neural" | "paper-native" | "native-paper" => {
            Ok(AtlasSolverBackend::NeuralNative)
        }
        "per-face" | "fallback" => Ok(AtlasSolverBackend::PerFace),
        other => Err(format!(
            "unsupported FFI solver '{other}' (expected auto, classic, neural-native, paper-native, or per-face)"
        )),
    }
}

fn write_obj_bundle(asset: &neuraluv_core::MeshAsset, output_path: &str) -> Result<(), String> {
    let mtl_path = Path::new(output_path).with_extension("mtl");
    let mtl_name = mtl_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("materials.mtl");
    fs::write(output_path, write_obj_asset_with_mtl(asset, Some(mtl_name)))
        .map_err(|err| format!("failed to write {output_path}: {err}"))?;
    fs::write(&mtl_path, write_mtl_asset(asset))
        .map_err(|err| format!("failed to write {}: {err}", mtl_path.display()))?;
    Ok(())
}

unsafe fn c_string(ptr: *const c_char) -> Result<String, String> {
    if ptr.is_null() {
        return Err("received null C string".to_string());
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(str::to_owned)
        .map_err(|err| format!("invalid UTF-8 C string: {err}"))
}

fn into_c_string(value: String) -> *mut c_char {
    let sanitized = value.replace('\0', "\\u0000");
    CString::new(sanitized)
        .expect("NULs are escaped above")
        .into_raw()
}

fn error_json(error: &str) -> String {
    format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_reports_json_over_ffi_boundary() {
        let path = CString::new("../../fixtures/simple_quad.obj").unwrap();
        let ptr = unsafe { neuraluv_validate_file_json(path.as_ptr()) };
        assert!(!ptr.is_null());
        let text = unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() };
        unsafe { neuraluv_string_free(ptr) };
        assert!(text.contains("\"ok\":true"));
        assert!(text.contains("\"usable_for_charting\":true"));
    }
}
