use std::collections::HashMap;

use crate::{
    chart::{Chart, ChartKind},
    io::MeshAsset,
    mesh::{Face, Vec2, Vec3},
    pack::{AtlasPack, PackedIsland},
    uv::signed_area2,
};

pub fn build_packed_fallback_atlas(
    input: &MeshAsset,
    charts: &[Chart],
    pack: &AtlasPack,
) -> MeshAsset {
    build_packed_atlas_with_options_and_report(
        input,
        charts,
        pack,
        AtlasBuildOptions {
            solver: AtlasSolverBackend::PerFace,
        },
    )
    .0
}

pub fn build_packed_atlas(input: &MeshAsset, charts: &[Chart], pack: &AtlasPack) -> MeshAsset {
    build_packed_atlas_with_report(input, charts, pack).0
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AtlasSolverBackend {
    #[default]
    Auto,
    ClassicPlanar,
    NeuralNative,
    PerFace,
}

impl AtlasSolverBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ClassicPlanar => "classic-harmonic",
            Self::NeuralNative => "neural-native",
            Self::PerFace => "per-face",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AtlasBuildOptions {
    pub solver: AtlasSolverBackend,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AtlasBuildReport {
    pub solver: AtlasSolverBackend,
    pub projected_charts: usize,
    pub per_face_fallback_charts: usize,
    pub projection_failed_charts: usize,
    pub skipped_charts: usize,
    pub written_faces: usize,
}

impl AtlasBuildReport {
    pub fn to_json(self) -> String {
        format!(
            concat!(
                "{{",
                "\"solver\":\"{}\",",
                "\"projected_charts\":{},",
                "\"per_face_fallback_charts\":{},",
                "\"projection_failed_charts\":{},",
                "\"skipped_charts\":{},",
                "\"written_faces\":{}",
                "}}"
            ),
            self.solver.as_str(),
            self.projected_charts,
            self.per_face_fallback_charts,
            self.projection_failed_charts,
            self.skipped_charts,
            self.written_faces
        )
    }
}

pub fn build_packed_atlas_with_report(
    input: &MeshAsset,
    charts: &[Chart],
    pack: &AtlasPack,
) -> (MeshAsset, AtlasBuildReport) {
    build_packed_atlas_with_options_and_report(input, charts, pack, AtlasBuildOptions::default())
}

pub fn build_packed_atlas_with_options_and_report(
    input: &MeshAsset,
    charts: &[Chart],
    pack: &AtlasPack,
    options: AtlasBuildOptions,
) -> (MeshAsset, AtlasBuildReport) {
    let mut output = input.clone();
    output.texcoords.clear();
    output.face_texcoords = vec![None; output.mesh.faces.len()];
    let mut report = AtlasBuildReport {
        solver: options.solver,
        ..AtlasBuildReport::default()
    };

    let packed_by_id = pack
        .islands
        .iter()
        .map(|island| (island.id, island))
        .collect::<HashMap<_, _>>();

    for chart in charts {
        let Some(island) = packed_by_id.get(&chart.id).copied() else {
            report.skipped_charts += 1;
            continue;
        };
        let should_project = match options.solver {
            AtlasSolverBackend::Auto
            | AtlasSolverBackend::ClassicPlanar
            | AtlasSolverBackend::NeuralNative => !matches!(chart.kind, ChartKind::PerFaceFallback),
            AtlasSolverBackend::PerFace => false,
        };
        let projected = should_project
            && match options.solver {
                AtlasSolverBackend::NeuralNative => {
                    assign_neural_native_chart(&mut output, chart, island)
                }
                _ => assign_harmonic_chart(&mut output, chart, island),
            };
        if projected {
            report.projected_charts += 1;
            report.written_faces += chart.face_indices.len();
        } else {
            if should_project {
                report.projection_failed_charts += 1;
            }
            let written_faces = assign_per_face_cells(&mut output, chart, island);
            report.per_face_fallback_charts += 1;
            report.written_faces += written_faces;
        }
    }

    (output, report)
}

fn assign_harmonic_chart(output: &mut MeshAsset, chart: &Chart, island: &PackedIsland) -> bool {
    if let Some(chart_uvs) = harmonic_chart_uvs(output, chart, island) {
        return write_shared_chart_uvs(output, chart, &chart_uvs);
    }
    assign_projected_chart(output, chart, island)
}

fn assign_neural_native_chart(
    output: &mut MeshAsset,
    chart: &Chart,
    island: &PackedIsland,
) -> bool {
    let Some(target_uvs) = harmonic_chart_uvs(output, chart, island) else {
        return assign_harmonic_chart(output, chart, island);
    };
    let target_energy = chart_stable_dirichlet_energy(output, chart, &target_uvs);
    if let Some(neural_uvs) = fit_siren_chart_uvs(output, chart, &target_uvs) {
        let refined_uvs = refine_stable_dirichlet_chart(output, chart, &neural_uvs, &target_uvs)
            .unwrap_or(neural_uvs);
        let neural_energy = chart_stable_dirichlet_energy(output, chart, &refined_uvs);
        let quality_ok = match (target_energy, neural_energy) {
            (Some(target), Some(neural)) => neural <= target * 1.05,
            _ => true,
        };
        if quality_ok && chart_uvs_are_valid(output, chart, &refined_uvs) {
            return write_shared_chart_uvs(output, chart, &refined_uvs);
        }
    }
    write_shared_chart_uvs(output, chart, &target_uvs)
}

fn harmonic_chart_uvs(
    output: &MeshAsset,
    chart: &Chart,
    island: &PackedIsland,
) -> Option<HashMap<usize, Vec2>> {
    let graph = ChartGraph::build(output, chart)?;
    if graph.boundary_loop.len() < 3
        || graph.interior_vertices.is_empty() && graph.vertices.len() < 3
    {
        return None;
    }

    let mut uv = HashMap::<usize, Vec2>::new();
    let boundary_uvs = boundary_circle_uvs(output, &graph.boundary_loop)?;
    for (&vertex, &coord) in graph.boundary_loop.iter().zip(boundary_uvs.iter()) {
        uv.insert(vertex, coord);
    }

    for &vertex in &graph.interior_vertices {
        uv.insert(vertex, Vec2::new(0.5, 0.5));
    }

    for _ in 0..512 {
        let mut max_delta = 0.0_f64;
        for &vertex in &graph.interior_vertices {
            let neighbors = graph.weighted_neighbors.get(&vertex)?;
            if neighbors.is_empty() {
                return None;
            }
            let mut next = Vec2::ZERO;
            let mut weight_sum = 0.0_f64;
            for &(neighbor, weight) in neighbors {
                let value = *uv.get(&neighbor)?;
                next.x += weight * value.x;
                next.y += weight * value.y;
                weight_sum += weight;
            }
            if weight_sum <= 1.0e-12 {
                return None;
            }
            let scale = 1.0 / weight_sum;
            next.x *= scale;
            next.y *= scale;
            let previous = *uv.get(&vertex)?;
            max_delta = max_delta.max((next.x - previous.x).abs().max((next.y - previous.y).abs()));
            uv.insert(vertex, next);
        }
        if max_delta < 1.0e-10 {
            break;
        }
    }

    let mut packed = normalize_chart_uvs(&uv, island)?;
    if chart_uvs_are_valid(output, chart, &packed) {
        return Some(packed);
    }
    for value in packed.values_mut() {
        value.y = island.offset.y + island.size.y - (value.y - island.offset.y);
    }
    chart_uvs_are_valid(output, chart, &packed).then_some(packed)
}

fn assign_projected_chart(output: &mut MeshAsset, chart: &Chart, island: &PackedIsland) -> bool {
    let Some(frame) = chart_frame(output, chart) else {
        return false;
    };

    let mut projected = HashMap::<usize, Vec2>::new();
    let mut min = Vec2::new(f64::INFINITY, f64::INFINITY);
    let mut max = Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);

    for &face_index in &chart.face_indices {
        let Some(face) = output.mesh.faces.get(face_index).copied() else {
            return false;
        };
        for vertex_index in face.0 {
            if projected.contains_key(&vertex_index) {
                continue;
            }
            let Some(&position) = output.mesh.vertices.get(vertex_index) else {
                return false;
            };
            let local = frame.project(position);
            min = min.min(local);
            max = max.max(local);
            projected.insert(vertex_index, local);
        }
    }

    let width = max.x - min.x;
    let height = max.y - min.y;
    if width <= 1.0e-12 || height <= 1.0e-12 {
        return false;
    }

    let inset = Vec2::new(island.size.x * 0.04, island.size.y * 0.04);
    let usable_width = (island.size.x - 2.0 * inset.x).max(island.size.x * 0.5);
    let usable_height = (island.size.y - 2.0 * inset.y).max(island.size.y * 0.5);

    let mut chart_uvs = HashMap::<usize, Vec2>::new();
    for (&vertex_index, &local) in &projected {
        let s = (local.x - min.x) / width;
        let t = (local.y - min.y) / height;
        chart_uvs.insert(
            vertex_index,
            Vec2::new(
                island.offset.x + inset.x + s * usable_width,
                island.offset.y + inset.y + t * usable_height,
            ),
        );
    }

    if !chart_uvs_are_valid(output, chart, &chart_uvs) {
        return false;
    }

    write_shared_chart_uvs(output, chart, &chart_uvs)
}

fn write_shared_chart_uvs(
    output: &mut MeshAsset,
    chart: &Chart,
    chart_uvs: &HashMap<usize, Vec2>,
) -> bool {
    let mut uv_indices = HashMap::<usize, usize>::new();
    for (&vertex_index, &uv) in chart_uvs {
        let uv_index = output.texcoords.len();
        output.texcoords.push(uv);
        uv_indices.insert(vertex_index, uv_index);
    }

    for &face_index in &chart.face_indices {
        let Some(face) = output.mesh.faces.get(face_index).copied() else {
            continue;
        };
        let [a, b, c] = face.0;
        let Some(&uv_a) = uv_indices.get(&a) else {
            continue;
        };
        let Some(&uv_b) = uv_indices.get(&b) else {
            continue;
        };
        let Some(&uv_c) = uv_indices.get(&c) else {
            continue;
        };
        output.face_texcoords[face_index] = Some([uv_a, uv_b, uv_c]);
    }

    true
}

fn chart_uvs_are_valid(
    output: &MeshAsset,
    chart: &Chart,
    chart_uvs: &HashMap<usize, Vec2>,
) -> bool {
    for &face_index in &chart.face_indices {
        let Some(face) = output.mesh.faces.get(face_index).copied() else {
            return false;
        };
        let Some([a, b, c]) = face_uvs(face, chart_uvs) else {
            return false;
        };
        if signed_area2(a, b, c) <= 1.0e-12 {
            return false;
        }
    }
    true
}

fn chart_stable_dirichlet_energy(
    output: &MeshAsset,
    chart: &Chart,
    chart_uvs: &HashMap<usize, Vec2>,
) -> Option<f64> {
    let mut weighted_energy = 0.0_f64;
    let mut total_area = 0.0_f64;
    for &face_index in &chart.face_indices {
        let face = *output.mesh.faces.get(face_index)?;
        let uv = face_uvs(face, chart_uvs)?;
        let (j, area) = local_face_jacobian(output, face, uv)?;
        let frob_sq = j[0][0] * j[0][0] + j[0][1] * j[0][1] + j[1][0] * j[1][0] + j[1][1] * j[1][1];
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if !frob_sq.is_finite() || !det.is_finite() || !area.is_finite() {
            return None;
        }
        weighted_energy += area * (frob_sq + frob_sq * stable_inverse_det_sq(det, 1.0e-4));
        total_area += area;
    }
    (total_area > 0.0 && weighted_energy.is_finite()).then_some(weighted_energy / total_area)
}

fn stable_inverse_det_sq(det: f64, epsilon: f64) -> f64 {
    if det > epsilon {
        return 1.0 / (det * det);
    }
    let delta = det - epsilon;
    1.0 / (epsilon * epsilon) - 2.0 * delta / epsilon.powi(3)
        + 3.0 * delta * delta / epsilon.powi(4)
}

fn stable_inverse_det_sq_derivative(det: f64, epsilon: f64) -> f64 {
    if det > epsilon {
        return -2.0 / det.powi(3);
    }
    -2.0 / epsilon.powi(3) + 6.0 * (det - epsilon) / epsilon.powi(4)
}

fn refine_stable_dirichlet_chart(
    output: &MeshAsset,
    chart: &Chart,
    initial_uvs: &HashMap<usize, Vec2>,
    reference_uvs: &HashMap<usize, Vec2>,
) -> Option<HashMap<usize, Vec2>> {
    if initial_uvs.len() < 3 || initial_uvs.len() > 64 {
        return None;
    }
    let mut vertices = initial_uvs.keys().copied().collect::<Vec<_>>();
    vertices.sort_unstable();
    let mut current = initial_uvs.clone();
    if !chart_uvs_are_valid(output, chart, &current) {
        return None;
    }
    let mut current_energy =
        stable_dirichlet_refinement_objective(output, chart, &current, reference_uvs)?;

    for _ in 0..24 {
        let gradient =
            analytic_uv_refinement_gradient(output, chart, &vertices, &current, reference_uvs)?;
        let max_grad = gradient
            .iter()
            .flat_map(|(_, grad)| [grad.x.abs(), grad.y.abs()])
            .fold(0.0_f64, f64::max);
        if max_grad <= 1.0e-10 || !max_grad.is_finite() {
            break;
        }

        let mut accepted = false;
        let mut step = 0.015_f64;
        for _ in 0..10 {
            let mut candidate = current.clone();
            for &(vertex, grad) in &gradient {
                let value = candidate.get_mut(&vertex)?;
                value.x -= step * grad.x / max_grad;
                value.y -= step * grad.y / max_grad;
            }
            if chart_uvs_are_valid(output, chart, &candidate) {
                if let Some(candidate_energy) =
                    stable_dirichlet_refinement_objective(output, chart, &candidate, reference_uvs)
                {
                    if candidate_energy < current_energy {
                        current = candidate;
                        current_energy = candidate_energy;
                        accepted = true;
                        break;
                    }
                }
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    Some(current)
}

fn analytic_uv_refinement_gradient(
    output: &MeshAsset,
    chart: &Chart,
    vertices: &[usize],
    current: &HashMap<usize, Vec2>,
    reference: &HashMap<usize, Vec2>,
) -> Option<Vec<(usize, Vec2)>> {
    let mut gradient = vertices
        .iter()
        .copied()
        .map(|vertex| (vertex, Vec2::ZERO))
        .collect::<HashMap<_, _>>();
    let mut total_area = 0.0_f64;

    for &face_index in &chart.face_indices {
        let face = *output.mesh.faces.get(face_index)?;
        let uv = face_uvs(face, current)?;
        let data = local_face_jacobian_data(output, face, uv)?;
        let j = data.j;
        let frob_sq = j[0][0] * j[0][0] + j[0][1] * j[0][1] + j[1][0] * j[1][0] + j[1][1] * j[1][1];
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if !frob_sq.is_finite() || !det.is_finite() {
            return None;
        }
        let g = stable_inverse_det_sq(det, 1.0e-4);
        let gp = stable_inverse_det_sq_derivative(det, 1.0e-4);
        let det_grad = [[j[1][1], -j[1][0]], [-j[0][1], j[0][0]]];
        let mut grad_j = [[0.0_f64; 2]; 2];
        for row in 0..2 {
            for col in 0..2 {
                grad_j[row][col] =
                    data.area * (2.0 * j[row][col] * (1.0 + g) + frob_sq * gp * det_grad[row][col]);
            }
        }

        let [v0, v1, v2] = face.0;
        accumulate_uv_gradient(
            gradient.get_mut(&v0)?,
            Vec2::new(
                grad_j[0][0] * -data.inv00 + grad_j[0][1] * (-data.inv01 - data.inv11),
                grad_j[1][0] * -data.inv00 + grad_j[1][1] * (-data.inv01 - data.inv11),
            ),
        );
        accumulate_uv_gradient(
            gradient.get_mut(&v1)?,
            Vec2::new(
                grad_j[0][0] * data.inv00 + grad_j[0][1] * data.inv01,
                grad_j[1][0] * data.inv00 + grad_j[1][1] * data.inv01,
            ),
        );
        accumulate_uv_gradient(
            gradient.get_mut(&v2)?,
            Vec2::new(grad_j[0][1] * data.inv11, grad_j[1][1] * data.inv11),
        );
        total_area += data.area;
    }

    if total_area <= 0.0 {
        return None;
    }
    let anchor_scale = 2.0e-2 / vertices.len().max(1) as f64;
    let mut ordered = Vec::with_capacity(vertices.len());
    for &vertex in vertices {
        let mut grad = *gradient.get(&vertex)?;
        grad.x /= total_area;
        grad.y /= total_area;
        let uv = *current.get(&vertex)?;
        let reference_uv = *reference.get(&vertex)?;
        grad.x += anchor_scale * (uv.x - reference_uv.x);
        grad.y += anchor_scale * (uv.y - reference_uv.y);
        if !grad.x.is_finite() || !grad.y.is_finite() {
            return None;
        }
        ordered.push((vertex, grad));
    }
    Some(ordered)
}

fn accumulate_uv_gradient(target: &mut Vec2, delta: Vec2) {
    target.x += delta.x;
    target.y += delta.y;
}

fn stable_dirichlet_refinement_objective(
    output: &MeshAsset,
    chart: &Chart,
    chart_uvs: &HashMap<usize, Vec2>,
    reference_uvs: &HashMap<usize, Vec2>,
) -> Option<f64> {
    let energy = chart_stable_dirichlet_energy(output, chart, chart_uvs)?;
    let mut anchor = 0.0_f64;
    let mut count = 0_usize;
    for (&vertex, &uv) in chart_uvs {
        let reference = *reference_uvs.get(&vertex)?;
        anchor += (uv.x - reference.x).powi(2) + (uv.y - reference.y).powi(2);
        count += 1;
    }
    Some(energy + 1.0e-2 * anchor / count.max(1) as f64)
}

fn normalize_chart_uvs(
    chart_uvs: &HashMap<usize, Vec2>,
    island: &PackedIsland,
) -> Option<HashMap<usize, Vec2>> {
    let mut min = Vec2::new(f64::INFINITY, f64::INFINITY);
    let mut max = Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &uv in chart_uvs.values() {
        if !uv.x.is_finite() || !uv.y.is_finite() {
            return None;
        }
        min = min.min(uv);
        max = max.max(uv);
    }
    let width = max.x - min.x;
    let height = max.y - min.y;
    if width <= 1.0e-12 || height <= 1.0e-12 {
        return None;
    }

    let inset = Vec2::new(island.size.x * 0.04, island.size.y * 0.04);
    let usable_width = (island.size.x - 2.0 * inset.x).max(island.size.x * 0.5);
    let usable_height = (island.size.y - 2.0 * inset.y).max(island.size.y * 0.5);
    let mut packed = HashMap::new();
    for (&vertex, &uv) in chart_uvs {
        packed.insert(
            vertex,
            Vec2::new(
                island.offset.x + inset.x + ((uv.x - min.x) / width) * usable_width,
                island.offset.y + inset.y + ((uv.y - min.y) / height) * usable_height,
            ),
        );
    }
    Some(packed)
}

fn fit_siren_chart_uvs(
    output: &MeshAsset,
    chart: &Chart,
    target_uvs: &HashMap<usize, Vec2>,
) -> Option<HashMap<usize, Vec2>> {
    let samples = normalized_chart_samples(output, target_uvs)?;
    if samples.len() < 3 {
        return None;
    }
    let input_dim = samples.first()?.input.len();
    let mut model = TinySiren::new(input_dim, 32, 2, 15.0, samples.len() as u64);
    let lr = 1.0e-3;
    for _ in 0..700 {
        model.zero_grads();
        for sample in &samples {
            model.accumulate_mse_grad(&sample.input, [sample.target.x, sample.target.y]);
        }
        model.step(lr, samples.len() as f64);
    }

    let mut best = model_chart_uvs(&model, &samples)?;
    let mut best_objective =
        stable_dirichlet_refinement_objective(output, chart, &best, target_uvs)
            .unwrap_or(f64::INFINITY);
    let sample_vertices = samples
        .iter()
        .map(|sample| sample.vertex)
        .collect::<Vec<_>>();
    let mut dirichlet_lr = 2.0e-4;

    for _ in 0..80 {
        let current = model_chart_uvs(&model, &samples)?;
        if !chart_uvs_are_valid(output, chart, &current) {
            dirichlet_lr *= 0.5;
            if dirichlet_lr < 1.0e-8 {
                break;
            }
            continue;
        }
        let Some(uv_gradient) =
            analytic_uv_refinement_gradient(output, chart, &sample_vertices, &current, target_uvs)
        else {
            break;
        };
        let uv_gradient = uv_gradient.into_iter().collect::<HashMap<_, _>>();
        let mut candidate = model.clone();
        candidate.zero_grads();
        for sample in &samples {
            let grad = *uv_gradient.get(&sample.vertex)?;
            candidate.accumulate_output_grad(&sample.input, [grad.x, grad.y]);
        }
        candidate.step(dirichlet_lr, samples.len() as f64);

        let candidate_uvs = model_chart_uvs(&candidate, &samples)?;
        if !chart_uvs_are_valid(output, chart, &candidate_uvs) {
            dirichlet_lr *= 0.5;
            if dirichlet_lr < 1.0e-8 {
                break;
            }
            continue;
        }
        let Some(candidate_objective) =
            stable_dirichlet_refinement_objective(output, chart, &candidate_uvs, target_uvs)
        else {
            break;
        };
        if candidate_objective <= best_objective {
            model = candidate;
            best = candidate_uvs;
            best_objective = candidate_objective;
        } else {
            dirichlet_lr *= 0.5;
            if dirichlet_lr < 1.0e-8 {
                break;
            }
        }
    }

    Some(best)
}

fn model_chart_uvs(model: &TinySiren, samples: &[SirenSample]) -> Option<HashMap<usize, Vec2>> {
    let mut fitted = HashMap::new();
    for sample in samples {
        let [x, y] = model.forward(&sample.input);
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        fitted.insert(sample.vertex, Vec2::new(x, y));
    }
    Some(fitted)
}

#[derive(Debug, Clone)]
struct SirenSample {
    vertex: usize,
    input: Vec<f64>,
    target: Vec2,
}

fn normalized_chart_samples(
    output: &MeshAsset,
    target_uvs: &HashMap<usize, Vec2>,
) -> Option<Vec<SirenSample>> {
    let mut min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut vertices = target_uvs.keys().copied().collect::<Vec<_>>();
    vertices.sort_unstable();

    for &vertex in &vertices {
        let p = *output.mesh.vertices.get(vertex)?;
        min = Vec3::new(min.x.min(p.x), min.y.min(p.y), min.z.min(p.z));
        max = Vec3::new(max.x.max(p.x), max.y.max(p.y), max.z.max(p.z));
    }
    let extent = Vec3::new(
        (max.x - min.x).max(1.0e-12),
        (max.y - min.y).max(1.0e-12),
        (max.z - min.z).max(1.0e-12),
    );

    let spectral_features =
        low_frequency_laplacian_features(output, &vertices).unwrap_or_else(|| {
            vertices
                .iter()
                .map(|_| Vec::<f64>::new())
                .collect::<Vec<_>>()
        });

    let mut samples = Vec::with_capacity(vertices.len());
    for (local_index, &vertex) in vertices.iter().enumerate() {
        let target = *target_uvs.get(&vertex)?;
        let p = *output.mesh.vertices.get(vertex)?;
        let mut input = vec![
            2.0 * (p.x - min.x) / extent.x - 1.0,
            2.0 * (p.y - min.y) / extent.y - 1.0,
            2.0 * (p.z - min.z) / extent.z - 1.0,
        ];
        input.extend(spectral_features.get(local_index)?.iter().copied());
        samples.push(SirenSample {
            vertex,
            input,
            target,
        });
    }
    Some(samples)
}

fn low_frequency_laplacian_features(
    output: &MeshAsset,
    vertices: &[usize],
) -> Option<Vec<Vec<f64>>> {
    let n = vertices.len();
    if !(3..=256).contains(&n) {
        return None;
    }
    let local_index = vertices
        .iter()
        .enumerate()
        .map(|(local, &vertex)| (vertex, local))
        .collect::<HashMap<_, _>>();
    let mut weights = vec![vec![0.0_f64; n]; n];

    for &face in &output.mesh.faces {
        let [a, b, c] = face.0;
        let (Some(&ia), Some(&ib), Some(&ic)) = (
            local_index.get(&a),
            local_index.get(&b),
            local_index.get(&c),
        ) else {
            continue;
        };
        for (u, v, opposite, iu, iv) in [(a, b, c, ia, ib), (b, c, a, ib, ic), (c, a, b, ic, ia)] {
            let cot = cotangent_at(output, opposite, u, v).unwrap_or(0.0);
            let weight = (0.5 * cot).max(0.0);
            if weight.is_finite() && weight > 1.0e-12 {
                weights[iu][iv] += weight;
                weights[iv][iu] += weight;
            } else {
                weights[iu][iv] += 1.0;
                weights[iv][iu] += 1.0;
            }
        }
    }

    if weights
        .iter()
        .all(|row| row.iter().all(|&weight| weight == 0.0))
    {
        return None;
    }

    let mut laplacian = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        let degree = weights[i].iter().sum::<f64>();
        laplacian[i][i] = degree;
        for j in 0..n {
            if i != j {
                laplacian[i][j] = -weights[i][j];
            }
        }
    }

    let (eigenvalues, eigenvectors) = jacobi_eigen_symmetric(laplacian)?;
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&a, &b| {
        eigenvalues[a]
            .partial_cmp(&eigenvalues[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let feature_count = 2.min(n.saturating_sub(1));
    let mut features = vec![Vec::with_capacity(feature_count); n];
    for &eigen_index in order.iter().skip(1).take(feature_count) {
        let mut column = (0..n)
            .map(|row| eigenvectors[row][eigen_index])
            .collect::<Vec<_>>();
        normalize_feature_column(&mut column)?;
        for (row, value) in column.into_iter().enumerate() {
            features[row].push(value);
        }
    }
    Some(features)
}

fn normalize_feature_column(values: &mut [f64]) -> Option<()> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let variance = values
        .iter()
        .map(|value| {
            let delta = value - mean;
            delta * delta
        })
        .sum::<f64>()
        / values.len() as f64;
    let std = variance.sqrt();
    if std <= 1.0e-12 {
        return None;
    }
    for value in values {
        *value = (*value - mean) / std;
    }
    Some(())
}

fn jacobi_eigen_symmetric(mut a: Vec<Vec<f64>>) -> Option<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = a.len();
    if n == 0 || a.iter().any(|row| row.len() != n) {
        return None;
    }
    let mut v = vec![vec![0.0_f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _ in 0..(100 * n * n) {
        let mut p = 0;
        let mut q = 1.min(n - 1);
        let mut max_off_diag = 0.0_f64;
        for (i, row) in a.iter().enumerate() {
            for (j, &value) in row.iter().enumerate().skip(i + 1) {
                let abs = value.abs();
                if abs > max_off_diag {
                    max_off_diag = abs;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off_diag < 1.0e-10 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        if apq.abs() <= 1.0e-20 {
            continue;
        }
        let tau = (aqq - app) / (2.0 * apq);
        let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        for row in &mut a {
            let aip = row[p];
            let aiq = row[q];
            row[p] = c * aip - s * aiq;
            row[q] = s * aip + c * aiq;
        }
        for j in 0..n {
            let apj = a[p][j];
            let aqj = a[q][j];
            a[p][j] = c * apj - s * aqj;
            a[q][j] = s * apj + c * aqj;
        }
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for row in &mut v {
            let vip = row[p];
            let viq = row[q];
            row[p] = c * vip - s * viq;
            row[q] = s * vip + c * viq;
        }
    }

    let eigenvalues = (0..n).map(|i| a[i][i]).collect::<Vec<_>>();
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some((eigenvalues, v))
}

#[derive(Debug, Clone)]
struct TinySiren {
    input_dim: usize,
    hidden_dim: usize,
    output_dim: usize,
    omega: f64,
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: Vec<f64>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    gw2: Vec<f64>,
    gb2: Vec<f64>,
}

impl TinySiren {
    fn new(input_dim: usize, hidden_dim: usize, output_dim: usize, omega: f64, salt: u64) -> Self {
        let mut rng = Lcg::new(0x9E37_79B9_7F4A_7C15 ^ salt);
        let mut w1 = vec![0.0; hidden_dim * input_dim];
        for value in &mut w1 {
            *value = rng.uniform(-1.0 / input_dim as f64, 1.0 / input_dim as f64);
        }
        let hidden_scale = (6.0 / hidden_dim as f64).sqrt() / omega;
        let mut w2 = vec![0.0; output_dim * hidden_dim];
        for value in &mut w2 {
            *value = rng.uniform(-hidden_scale, hidden_scale);
        }
        Self {
            input_dim,
            hidden_dim,
            output_dim,
            omega,
            w1,
            b1: vec![0.0; hidden_dim],
            w2,
            b2: vec![0.0; output_dim],
            gw1: vec![0.0; hidden_dim * input_dim],
            gb1: vec![0.0; hidden_dim],
            gw2: vec![0.0; output_dim * hidden_dim],
            gb2: vec![0.0; output_dim],
        }
    }

    fn zero_grads(&mut self) {
        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gw2.fill(0.0);
        self.gb2.fill(0.0);
    }

    fn forward(&self, input: &[f64]) -> [f64; 2] {
        let hidden = self.hidden(input);
        let mut output = [0.0; 2];
        for (o, out) in output.iter_mut().enumerate().take(self.output_dim) {
            let mut value = self.b2[o];
            for (h, &activation) in hidden.iter().enumerate().take(self.hidden_dim) {
                value += self.w2[o * self.hidden_dim + h] * activation;
            }
            *out = value;
        }
        output
    }

    fn accumulate_mse_grad(&mut self, input: &[f64], target: [f64; 2]) {
        let output = self.forward(input);
        self.accumulate_output_grad(input, [output[0] - target[0], output[1] - target[1]]);
    }

    fn accumulate_output_grad(&mut self, input: &[f64], grad_output: [f64; 2]) {
        let mut z = vec![0.0; self.hidden_dim];
        let mut hidden = vec![0.0; self.hidden_dim];
        for h in 0..self.hidden_dim {
            let mut value = self.b1[h];
            for (i, &x) in input.iter().enumerate().take(self.input_dim) {
                value += self.w1[h * self.input_dim + i] * x;
            }
            z[h] = value;
            hidden[h] = (self.omega * value).sin();
        }

        let mut grad_hidden = vec![0.0; self.hidden_dim];
        for o in 0..self.output_dim {
            let grad_out = grad_output[o];
            self.gb2[o] += grad_out;
            for (h, &activation) in hidden.iter().enumerate().take(self.hidden_dim) {
                self.gw2[o * self.hidden_dim + h] += grad_out * activation;
                grad_hidden[h] += grad_out * self.w2[o * self.hidden_dim + h];
            }
        }

        for h in 0..self.hidden_dim {
            let grad_z = grad_hidden[h] * self.omega * (self.omega * z[h]).cos();
            self.gb1[h] += grad_z;
            for (i, &x) in input.iter().enumerate().take(self.input_dim) {
                self.gw1[h * self.input_dim + i] += grad_z * x;
            }
        }
    }

    fn hidden(&self, input: &[f64]) -> Vec<f64> {
        let mut hidden = vec![0.0; self.hidden_dim];
        for h in 0..self.hidden_dim {
            let mut value = self.b1[h];
            for (i, &x) in input.iter().enumerate().take(self.input_dim) {
                value += self.w1[h * self.input_dim + i] * x;
            }
            hidden[h] = (self.omega * value).sin();
        }
        hidden
    }

    fn step(&mut self, lr: f64, batch_size: f64) {
        let scale = lr / batch_size.max(1.0);
        for (param, grad) in self.w1.iter_mut().zip(self.gw1.iter()) {
            *param -= scale * grad.clamp(-10.0, 10.0);
        }
        for (param, grad) in self.b1.iter_mut().zip(self.gb1.iter()) {
            *param -= scale * grad.clamp(-10.0, 10.0);
        }
        for (param, grad) in self.w2.iter_mut().zip(self.gw2.iter()) {
            *param -= scale * grad.clamp(-10.0, 10.0);
        }
        for (param, grad) in self.b2.iter_mut().zip(self.gb2.iter()) {
            *param -= scale * grad.clamp(-10.0, 10.0);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn uniform(&mut self, min: f64, max: f64) -> f64 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let unit = ((self.state >> 11) as f64) / ((1_u64 << 53) as f64);
        min + (max - min) * unit
    }
}

#[derive(Debug, Clone)]
struct ChartGraph {
    vertices: Vec<usize>,
    boundary_loop: Vec<usize>,
    interior_vertices: Vec<usize>,
    weighted_neighbors: HashMap<usize, Vec<(usize, f64)>>,
}

impl ChartGraph {
    fn build(output: &MeshAsset, chart: &Chart) -> Option<Self> {
        let mut vertices = Vec::<usize>::new();
        let mut seen_vertices = std::collections::HashSet::<usize>::new();
        let mut edge_counts = HashMap::<(usize, usize), usize>::new();
        let mut edge_weights = HashMap::<(usize, usize), f64>::new();

        for &face_index in &chart.face_indices {
            let face = *output.mesh.faces.get(face_index)?;
            let [a, b, c] = face.0;
            for vertex in [a, b, c] {
                output.mesh.vertices.get(vertex)?;
                if seen_vertices.insert(vertex) {
                    vertices.push(vertex);
                }
            }
            for (u, v, opposite) in [(a, b, c), (b, c, a), (c, a, b)] {
                let edge = canonical_edge(u, v);
                *edge_counts.entry(edge).or_insert(0) += 1;
                let cot = cotangent_at(output, opposite, u, v).unwrap_or(0.0);
                *edge_weights.entry(edge).or_insert(0.0) += 0.5 * cot;
            }
        }

        let mut weighted_neighbors = vertices
            .iter()
            .map(|&vertex| (vertex, Vec::<(usize, f64)>::new()))
            .collect::<HashMap<_, _>>();
        for (&(a, b), &raw_weight) in &edge_weights {
            let weight = if raw_weight.is_finite() && raw_weight > 1.0e-8 {
                raw_weight
            } else {
                1.0
            };
            weighted_neighbors.entry(a).or_default().push((b, weight));
            weighted_neighbors.entry(b).or_default().push((a, weight));
        }

        let boundary_edges = edge_counts
            .iter()
            .filter_map(|(&(a, b), &count)| (count == 1).then_some((a, b)))
            .collect::<Vec<_>>();
        let boundary_loop = ordered_boundary_loop(&boundary_edges)?;
        let boundary_set = boundary_loop
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        let interior_vertices = vertices
            .iter()
            .copied()
            .filter(|vertex| !boundary_set.contains(vertex))
            .collect::<Vec<_>>();

        Some(Self {
            vertices,
            boundary_loop,
            interior_vertices,
            weighted_neighbors,
        })
    }
}

fn cotangent_at(output: &MeshAsset, center: usize, edge_a: usize, edge_b: usize) -> Option<f64> {
    let p = *output.mesh.vertices.get(center)?;
    let a = output.mesh.vertices.get(edge_a)?.sub(p);
    let b = output.mesh.vertices.get(edge_b)?.sub(p);
    let denom = a.cross(b).norm_squared().sqrt();
    if denom <= 1.0e-12 {
        return None;
    }
    Some(dot(a, b) / denom)
}

fn ordered_boundary_loop(edges: &[(usize, usize)]) -> Option<Vec<usize>> {
    if edges.len() < 3 {
        return None;
    }
    let mut adjacency = HashMap::<usize, Vec<usize>>::new();
    for &(a, b) in edges {
        adjacency.entry(a).or_default().push(b);
        adjacency.entry(b).or_default().push(a);
    }
    if adjacency.values().any(|neighbors| neighbors.len() != 2) {
        return None;
    }

    let start = *adjacency.keys().min()?;
    let mut loop_vertices = vec![start];
    let mut previous = usize::MAX;
    let mut current = start;
    for _ in 0..edges.len() {
        let neighbors = adjacency.get(&current)?;
        let next = if neighbors[0] != previous {
            neighbors[0]
        } else {
            neighbors[1]
        };
        if next == start {
            return (loop_vertices.len() == edges.len()).then_some(loop_vertices);
        }
        if loop_vertices.contains(&next) {
            return None;
        }
        loop_vertices.push(next);
        previous = current;
        current = next;
    }
    None
}

fn boundary_circle_uvs(output: &MeshAsset, loop_vertices: &[usize]) -> Option<Vec<Vec2>> {
    let mut lengths = Vec::with_capacity(loop_vertices.len());
    let mut perimeter = 0.0_f64;
    for i in 0..loop_vertices.len() {
        let a = *output.mesh.vertices.get(loop_vertices[i])?;
        let b = *output
            .mesh
            .vertices
            .get(loop_vertices[(i + 1) % loop_vertices.len()])?;
        let length = b.sub(a).norm_squared().sqrt();
        if !length.is_finite() || length <= 1.0e-12 {
            return None;
        }
        lengths.push(length);
        perimeter += length;
    }
    if perimeter <= 1.0e-12 {
        return None;
    }

    let mut coords = Vec::with_capacity(loop_vertices.len());
    let mut distance = 0.0_f64;
    for (i, length) in lengths.iter().enumerate() {
        let angle = std::f64::consts::TAU * distance / perimeter;
        coords.push(Vec2::new(0.5 + 0.5 * angle.cos(), 0.5 + 0.5 * angle.sin()));
        distance += length;
        if i + 1 == lengths.len() {
            break;
        }
    }
    Some(coords)
}

fn canonical_edge(a: usize, b: usize) -> (usize, usize) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn assign_per_face_cells(output: &mut MeshAsset, chart: &Chart, island: &PackedIsland) -> usize {
    let face_count = chart.face_indices.len().max(1);
    let grid = (face_count as f64).sqrt().ceil().max(1.0) as usize;
    let cell_width = island.size.x / grid as f64;
    let cell_height = island.size.y / grid as f64;
    let inset_x = cell_width * 0.08;
    let inset_y = cell_height * 0.08;
    let mut written_faces = 0;

    for (local_index, &face_index) in chart.face_indices.iter().enumerate() {
        if face_index >= output.mesh.faces.len() {
            continue;
        }
        let column = local_index % grid;
        let row = local_index / grid;
        let min_x = island.offset.x + column as f64 * cell_width + inset_x;
        let min_y = island.offset.y + row as f64 * cell_height + inset_y;
        let max_x = island.offset.x + (column + 1) as f64 * cell_width - inset_x;
        let max_y = island.offset.y + (row + 1) as f64 * cell_height - inset_y;

        let uv_base = output.texcoords.len();
        let uv_triangle = if island.rotated {
            [
                Vec2::new(min_x, min_y),
                Vec2::new(min_x, max_y),
                Vec2::new(max_x, min_y),
            ]
        } else {
            [
                Vec2::new(min_x, min_y),
                Vec2::new(max_x, min_y),
                Vec2::new(min_x, max_y),
            ]
        };
        output.texcoords.extend(uv_triangle);
        output.face_texcoords[face_index] = Some([uv_base, uv_base + 1, uv_base + 2]);
        written_faces += 1;
    }
    written_faces
}

#[derive(Debug, Clone, Copy)]
struct ChartFrame {
    origin: Vec3,
    u: Vec3,
    v: Vec3,
}

impl ChartFrame {
    fn project(self, point: Vec3) -> Vec2 {
        let delta = point.sub(self.origin);
        Vec2::new(dot(delta, self.u), dot(delta, self.v))
    }
}

fn chart_frame(output: &MeshAsset, chart: &Chart) -> Option<ChartFrame> {
    for &face_index in &chart.face_indices {
        let face = *output.mesh.faces.get(face_index)?;
        let [a, b, c] = face.0;
        let pa = *output.mesh.vertices.get(a)?;
        let pb = *output.mesh.vertices.get(b)?;
        let pc = *output.mesh.vertices.get(c)?;
        let edge_u = pb.sub(pa);
        let edge_v = pc.sub(pa);
        let normal = edge_u.cross(edge_v);
        let u = normalize(edge_u)?;
        let v = normalize(normal.cross(u))?;
        return Some(ChartFrame { origin: pa, u, v });
    }
    None
}

fn face_uvs(face: Face, chart_uvs: &HashMap<usize, Vec2>) -> Option<[Vec2; 3]> {
    let [a, b, c] = face.0;
    Some([
        *chart_uvs.get(&a)?,
        *chart_uvs.get(&b)?,
        *chart_uvs.get(&c)?,
    ])
}

fn local_face_jacobian(
    output: &MeshAsset,
    face: Face,
    uv: [Vec2; 3],
) -> Option<([[f64; 2]; 2], f64)> {
    let data = local_face_jacobian_data(output, face, uv)?;
    Some((data.j, data.area))
}

#[derive(Debug, Clone, Copy)]
struct LocalFaceJacobian {
    j: [[f64; 2]; 2],
    area: f64,
    inv00: f64,
    inv01: f64,
    inv11: f64,
}

fn local_face_jacobian_data(
    output: &MeshAsset,
    face: Face,
    uv: [Vec2; 3],
) -> Option<LocalFaceJacobian> {
    let [a, b, c] = face.0;
    let pa = *output.mesh.vertices.get(a)?;
    let pb = *output.mesh.vertices.get(b)?;
    let pc = *output.mesh.vertices.get(c)?;
    let edge_u = pb.sub(pa);
    let edge_v = pc.sub(pa);
    let x2 = edge_u.norm_squared().sqrt();
    if x2 <= 1.0e-12 {
        return None;
    }
    let normal = edge_u.cross(edge_v);
    let area2 = normal.norm_squared().sqrt();
    if area2 <= 1.0e-12 {
        return None;
    }
    let u_axis = Vec3::new(edge_u.x / x2, edge_u.y / x2, edge_u.z / x2);
    let x3 = dot(edge_v, u_axis);
    let y3 = area2 / x2;
    if y3 <= 1.0e-12 {
        return None;
    }

    let du2 = Vec2::new(uv[1].x - uv[0].x, uv[1].y - uv[0].y);
    let du3 = Vec2::new(uv[2].x - uv[0].x, uv[2].y - uv[0].y);
    let inv00 = 1.0 / x2;
    let inv01 = -x3 / (x2 * y3);
    let inv11 = 1.0 / y3;
    let j = [
        [du2.x * inv00, du2.x * inv01 + du3.x * inv11],
        [du2.y * inv00, du2.y * inv01 + du3.y * inv11],
    ];
    Some(LocalFaceJacobian {
        j,
        area: 0.5 * area2,
        inv00,
        inv01,
        inv11,
    })
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn normalize(value: Vec3) -> Option<Vec3> {
    let norm = value.norm_squared().sqrt();
    if norm <= 1.0e-12 {
        return None;
    }
    Some(Vec3::new(value.x / norm, value.y / norm, value.z / norm))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chart::{Chart, ChartKind},
        mesh::{Face, Mesh, Vec3},
        pack::{AtlasPack, PackedIsland},
        uv::UvMetrics,
    };

    #[test]
    fn creates_valid_loop_uvs_for_packed_faces() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let charts = vec![Chart::new(0, ChartKind::PerFaceFallback, vec![0, 1])];
        let pack = AtlasPack {
            islands: vec![PackedIsland {
                id: 0,
                offset: Vec2::new(0.1, 0.1),
                size: Vec2::new(0.8, 0.8),
                rotated: false,
            }],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 0.5,
        };

        let output = build_packed_fallback_atlas(&input, &charts, &pack);
        let metrics =
            UvMetrics::evaluate_loop_uvs(&output.face_texcoords, &output.texcoords, 1.0e-12);

        assert_eq!(output.texcoords.len(), 6);
        assert!(metrics.is_locally_valid());
        assert!(output.texcoords.iter().all(|uv| uv.x >= 0.0 && uv.x <= 1.0));
        assert!(output.texcoords.iter().all(|uv| uv.y >= 0.0 && uv.y <= 1.0));
    }

    #[test]
    fn projects_valid_chart_with_shared_vertex_uvs() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let charts = vec![Chart::new(0, ChartKind::NeuralCandidate, vec![0, 1])];
        let pack = AtlasPack {
            islands: vec![PackedIsland {
                id: 0,
                offset: Vec2::new(0.1, 0.1),
                size: Vec2::new(0.8, 0.8),
                rotated: false,
            }],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 0.5,
        };

        let output = build_packed_atlas(&input, &charts, &pack);
        let metrics =
            UvMetrics::evaluate_loop_uvs(&output.face_texcoords, &output.texcoords, 1.0e-12);

        assert_eq!(output.texcoords.len(), 4);
        assert!(metrics.is_locally_valid());
    }

    #[test]
    fn reports_projection_and_fallback_counts() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2])],
        ));
        let charts = vec![Chart::new(0, ChartKind::PerFaceFallback, vec![0])];
        let pack = AtlasPack {
            islands: vec![PackedIsland {
                id: 0,
                offset: Vec2::new(0.0, 0.0),
                size: Vec2::new(1.0, 1.0),
                rotated: false,
            }],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 1.0,
        };

        let (_, report) = build_packed_atlas_with_report(&input, &charts, &pack);

        assert_eq!(report.projected_charts, 0);
        assert_eq!(report.per_face_fallback_charts, 1);
        assert_eq!(report.projection_failed_charts, 0);
        assert_eq!(report.written_faces, 1);
    }

    #[test]
    fn per_face_solver_bypasses_classic_projection() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let charts = vec![Chart::new(0, ChartKind::NeuralCandidate, vec![0, 1])];
        let pack = AtlasPack {
            islands: vec![PackedIsland {
                id: 0,
                offset: Vec2::new(0.0, 0.0),
                size: Vec2::new(1.0, 1.0),
                rotated: false,
            }],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 1.0,
        };

        let (output, report) = build_packed_atlas_with_options_and_report(
            &input,
            &charts,
            &pack,
            AtlasBuildOptions {
                solver: AtlasSolverBackend::PerFace,
            },
        );
        let metrics =
            UvMetrics::evaluate_loop_uvs(&output.face_texcoords, &output.texcoords, 1.0e-12);

        assert_eq!(report.solver, AtlasSolverBackend::PerFace);
        assert_eq!(report.projected_charts, 0);
        assert_eq!(report.per_face_fallback_charts, 1);
        assert_eq!(output.texcoords.len(), 6);
        assert!(metrics.is_locally_valid());
    }

    #[test]
    fn neural_native_solver_produces_valid_chart_uvs() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let charts = vec![Chart::new(0, ChartKind::NeuralCandidate, vec![0, 1])];
        let pack = AtlasPack {
            islands: vec![PackedIsland {
                id: 0,
                offset: Vec2::new(0.0, 0.0),
                size: Vec2::new(1.0, 1.0),
                rotated: false,
            }],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 1.0,
        };

        let (output, report) = build_packed_atlas_with_options_and_report(
            &input,
            &charts,
            &pack,
            AtlasBuildOptions {
                solver: AtlasSolverBackend::NeuralNative,
            },
        );
        let metrics =
            UvMetrics::evaluate_loop_uvs(&output.face_texcoords, &output.texcoords, 1.0e-12);

        assert_eq!(report.solver, AtlasSolverBackend::NeuralNative);
        assert_eq!(report.projected_charts, 1);
        assert!(metrics.is_locally_valid());
    }

    #[test]
    fn neural_samples_include_laplacian_features_when_available() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let target_uvs = HashMap::from([
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(1.0, 0.0)),
            (2, Vec2::new(0.0, 1.0)),
            (3, Vec2::new(1.0, 1.0)),
        ]);

        let samples = normalized_chart_samples(&input, &target_uvs).expect("samples");
        assert_eq!(samples.len(), 4);
        assert!(samples.iter().all(|sample| sample.input.len() > 3));
        assert!(samples
            .iter()
            .flat_map(|sample| sample.input.iter())
            .all(|value| value.is_finite()));
    }

    #[test]
    fn stable_dirichlet_extension_is_finite_for_inverted_faces() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2])],
        ));
        let chart = Chart::new(0, ChartKind::NeuralCandidate, vec![0]);
        let chart_uvs = HashMap::from([
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(0.0, 1.0)),
            (2, Vec2::new(1.0, 0.0)),
        ]);

        let energy = chart_stable_dirichlet_energy(&input, &chart, &chart_uvs)
            .expect("stable energy remains defined");
        assert!(energy.is_finite());
        assert!(energy > 1.0e8);
    }

    #[test]
    fn stable_dirichlet_refinement_reduces_chart_energy() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let chart = Chart::new(0, ChartKind::NeuralCandidate, vec![0, 1]);
        let reference = HashMap::from([
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(1.0, 0.0)),
            (2, Vec2::new(0.0, 1.0)),
            (3, Vec2::new(1.0, 1.0)),
        ]);
        let initial = HashMap::from([
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(1.0, 0.0)),
            (2, Vec2::new(0.0, 1.0)),
            (3, Vec2::new(1.0, 0.65)),
        ]);

        let before = chart_stable_dirichlet_energy(&input, &chart, &initial).unwrap();
        let refined = refine_stable_dirichlet_chart(&input, &chart, &initial, &reference).unwrap();
        let after = chart_stable_dirichlet_energy(&input, &chart, &refined).unwrap();

        assert!(chart_uvs_are_valid(&input, &chart, &refined));
        assert!(after < before);
    }

    #[test]
    fn analytic_dirichlet_gradient_matches_numeric_check() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let chart = Chart::new(0, ChartKind::NeuralCandidate, vec![0, 1]);
        let vertices = vec![0, 1, 2, 3];
        let reference = HashMap::from([
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(1.0, 0.0)),
            (2, Vec2::new(0.0, 1.0)),
            (3, Vec2::new(1.0, 1.0)),
        ]);
        let current = HashMap::from([
            (0, Vec2::new(0.03, 0.02)),
            (1, Vec2::new(0.97, 0.04)),
            (2, Vec2::new(0.02, 0.94)),
            (3, Vec2::new(0.91, 0.82)),
        ]);

        let analytic =
            analytic_uv_refinement_gradient(&input, &chart, &vertices, &current, &reference)
                .unwrap()
                .into_iter()
                .collect::<HashMap<_, _>>();
        let epsilon = 1.0e-6;
        let mut plus = current.clone();
        plus.get_mut(&3).unwrap().x += epsilon;
        let mut minus = current.clone();
        minus.get_mut(&3).unwrap().x -= epsilon;
        let numeric_x = (stable_dirichlet_refinement_objective(&input, &chart, &plus, &reference)
            .unwrap()
            - stable_dirichlet_refinement_objective(&input, &chart, &minus, &reference).unwrap())
            / (2.0 * epsilon);

        let grad = analytic.get(&3).unwrap();
        let tolerance = 1.0e-3 * numeric_x.abs().max(1.0);
        assert!((grad.x - numeric_x).abs() <= tolerance);
    }

    #[test]
    fn siren_output_gradient_matches_mse_reverse_mode() {
        let input = vec![0.25, -0.5, 0.75, 1.0];
        let target = [0.1, -0.2];
        let mut mse_model = TinySiren::new(input.len(), 8, 2, 15.0, 42);
        let mut output_grad_model = mse_model.clone();
        let output = output_grad_model.forward(&input);

        mse_model.zero_grads();
        mse_model.accumulate_mse_grad(&input, target);
        output_grad_model.zero_grads();
        output_grad_model
            .accumulate_output_grad(&input, [output[0] - target[0], output[1] - target[1]]);

        for (a, b) in mse_model.gw1.iter().zip(output_grad_model.gw1.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        for (a, b) in mse_model.gb1.iter().zip(output_grad_model.gb1.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        for (a, b) in mse_model.gw2.iter().zip(output_grad_model.gw2.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
        for (a, b) in mse_model.gb2.iter().zip(output_grad_model.gb2.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }
    }
}
