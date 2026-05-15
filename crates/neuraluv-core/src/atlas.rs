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
    PerFace,
}

impl AtlasSolverBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ClassicPlanar => "classic-planar",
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
            AtlasSolverBackend::Auto | AtlasSolverBackend::ClassicPlanar => {
                !matches!(chart.kind, ChartKind::PerFaceFallback)
            }
            AtlasSolverBackend::PerFace => false,
        };
        let projected = should_project && assign_projected_chart(&mut output, chart, island);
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

    for &face_index in &chart.face_indices {
        let Some(face) = output.mesh.faces.get(face_index).copied() else {
            return false;
        };
        let Some([a, b, c]) = face_uvs(face, &chart_uvs) else {
            return false;
        };
        if signed_area2(a, b, c) <= 1.0e-12 {
            return false;
        }
    }

    let mut uv_indices = HashMap::<usize, usize>::new();
    for (&vertex_index, &uv) in &chart_uvs {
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
}
