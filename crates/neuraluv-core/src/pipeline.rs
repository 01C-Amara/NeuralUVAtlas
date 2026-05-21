use crate::{
    chart::{Chart, ChartKind},
    mesh::{Face, Mesh, Vec3},
    pack::{Island, MaxRectsPacker, PackingOptions, ShelfPacker, UdimOptions},
    report::{PipelineReport, StageReport, StageStatus},
    topology::{connected_face_components, TopologyValidator},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProductionConfig {
    pub min_chart_faces: usize,
    pub min_det_threshold: f64,
    pub atlas_width: f64,
    pub atlas_height: f64,
    pub padding: f64,
    pub allow_rotate_90: bool,
    pub allow_fallback: bool,
    pub udim_tiles_u: usize,
    pub udim_tiles_v: usize,
    pub enable_closed_seam_cutting: bool,
}

impl Default for ProductionConfig {
    fn default() -> Self {
        Self {
            min_chart_faces: 16,
            min_det_threshold: 1.0e-2,
            atlas_width: 1.0,
            atlas_height: 1.0,
            padding: 0.002,
            allow_rotate_90: true,
            allow_fallback: true,
            udim_tiles_u: 1,
            udim_tiles_v: 1,
            enable_closed_seam_cutting: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverageSummary {
    pub input_faces: usize,
    pub neural_faces: usize,
    pub fallback_faces: usize,
}

impl CoverageSummary {
    pub fn total_output_faces(self) -> usize {
        self.neural_faces + self.fallback_faces
    }

    pub fn coverage_ratio(self) -> f64 {
        if self.input_faces == 0 {
            0.0
        } else {
            self.total_output_faces() as f64 / self.input_faces as f64
        }
    }

    pub fn to_json(self) -> String {
        format!(
            concat!(
                "{{",
                "\"input_faces\":{},",
                "\"neural_faces\":{},",
                "\"fallback_faces\":{},",
                "\"total_output_faces\":{},",
                "\"coverage_ratio\":{}",
                "}}"
            ),
            self.input_faces,
            self.neural_faces,
            self.fallback_faces,
            self.total_output_faces(),
            self.coverage_ratio()
        )
    }
}

pub struct ProductionPipeline {
    pub config: ProductionConfig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProductionPlan {
    pub charts: Vec<Chart>,
    pub coverage: CoverageSummary,
    pub report: PipelineReport,
    pub pack: crate::pack::AtlasPack,
}

impl ProductionPipeline {
    pub fn new(config: ProductionConfig) -> Self {
        Self { config }
    }

    pub fn plan_mesh(&self, mesh: &Mesh) -> (Vec<Chart>, CoverageSummary, PipelineReport) {
        let plan = self.plan_mesh_with_pack(mesh);
        (plan.charts, plan.coverage, plan.report)
    }

    pub fn plan_mesh_with_pack(&self, mesh: &Mesh) -> ProductionPlan {
        let topology = TopologyValidator::default().validate(mesh);
        let mut report = PipelineReport::ok(mesh.faces.len(), mesh.faces.len());

        let topology_status = if topology.is_usable_for_charting() {
            StageStatus::Ok
        } else if self.config.allow_fallback {
            StageStatus::Warning
        } else {
            StageStatus::Failed
        };
        report = report.with_stage(StageReport::new("topology", topology_status).with_note(
            format!(
                "components={}, boundary_edges={}, non_manifold_edges={}, degenerate_faces={}",
                topology.connected_components,
                topology.boundary_edges,
                topology.non_manifold_edges,
                topology.degenerate_faces
            ),
        ));

        let components = connected_face_components(mesh);
        report = report.with_stage(
            StageReport::new("components", StageStatus::Ok)
                .with_note(format!("components={}", components.len())),
        );

        let charts = if topology.is_usable_for_charting() {
            let mut charts = Vec::new();
            let mut closed_components = 0;
            let mut seam_cut_faces = 0;
            for faces in components {
                if component_boundary_edges(mesh, &faces) == 0 && self.config.allow_fallback {
                    closed_components += 1;
                    if self.config.enable_closed_seam_cutting && faces.len() > 1 {
                        let seam_face = choose_closed_component_seam_face(mesh, &faces);
                        let chart_faces = faces
                            .iter()
                            .copied()
                            .filter(|&face_index| Some(face_index) != seam_face)
                            .collect::<Vec<_>>();
                        if !chart_faces.is_empty()
                            && component_boundary_edges(mesh, &chart_faces) > 0
                        {
                            let kind = if chart_faces.len() >= self.config.min_chart_faces {
                                ChartKind::NeuralCandidate
                            } else {
                                ChartKind::ClassicalCandidate
                            };
                            charts.push(Chart::new(charts.len(), kind, chart_faces));
                            if let Some(face_index) = seam_face {
                                seam_cut_faces += 1;
                                charts.push(Chart::new(
                                    charts.len(),
                                    ChartKind::PerFaceFallback,
                                    vec![face_index],
                                ));
                            }
                            continue;
                        }
                    }

                    for face_index in faces {
                        charts.push(Chart::new(
                            charts.len(),
                            ChartKind::PerFaceFallback,
                            vec![face_index],
                        ));
                    }
                    continue;
                }

                let kind = if faces.len() >= self.config.min_chart_faces {
                    ChartKind::NeuralCandidate
                } else if self.config.allow_fallback {
                    ChartKind::PcaFallback
                } else {
                    ChartKind::ClassicalCandidate
                };
                charts.push(Chart::new(charts.len(), kind, faces));
            }
            if closed_components > 0 {
                let status = if seam_cut_faces > 0 {
                    StageStatus::Ok
                } else {
                    StageStatus::Warning
                };
                report = report.with_stage(StageReport::new("chart_cutting", status).with_note(
                    format!(
                        "closed_components={}, seam_cut_faces={}, full_component_fallback={}",
                        closed_components,
                        seam_cut_faces,
                        seam_cut_faces == 0
                    ),
                ));
            } else {
                report = report.with_stage(
                    StageReport::new("chart_cutting", StageStatus::Ok)
                        .with_note("all_components_have_boundary=true"),
                );
            }
            charts
        } else if self.config.allow_fallback {
            mesh.faces
                .iter()
                .enumerate()
                .map(|(i, _)| Chart::new(i, ChartKind::PerFaceFallback, vec![i]))
                .collect::<Vec<_>>()
        } else {
            vec![Chart::new(
                0,
                ChartKind::ClassicalCandidate,
                (0..mesh.faces.len()).collect(),
            )]
        };

        let neural_faces = charts
            .iter()
            .filter(|chart| {
                matches!(
                    chart.kind,
                    ChartKind::NeuralCandidate | ChartKind::ClassicalCandidate
                )
            })
            .map(Chart::face_count)
            .sum();
        let fallback_faces = charts
            .iter()
            .filter(|chart| {
                matches!(
                    chart.kind,
                    ChartKind::PcaFallback | ChartKind::PerFaceFallback
                )
            })
            .map(Chart::face_count)
            .sum();
        let coverage = CoverageSummary {
            input_faces: mesh.faces.len(),
            neural_faces,
            fallback_faces,
        };

        let raw_islands = charts
            .iter()
            .map(|chart| {
                let side = (chart.face_count().max(1) as f64).sqrt() / 100.0;
                Island::new(chart.id, side, side)
            })
            .collect::<Vec<_>>();
        let atlas_area = self.config.atlas_width
            * self.config.atlas_height
            * self.config.udim_tiles_u.max(1) as f64
            * self.config.udim_tiles_v.max(1) as f64;
        let (islands, effective_padding, pack_scale) =
            scale_islands_to_capacity(&raw_islands, self.config.padding, atlas_area, 0.72);
        if pack_scale < 0.999 || (effective_padding - self.config.padding).abs() > f64::EPSILON {
            report = report.with_stage(
                StageReport::new("pack_scaling", StageStatus::Ok).with_note(format!(
                    "islands={}, scale={:.6}, padding={:.8}->{:.8}",
                    islands.len(),
                    pack_scale,
                    self.config.padding,
                    effective_padding
                )),
            );
        }
        let use_linear_pack = islands.len() > 50_000;
        let pack = if self.config.udim_tiles_u > 1 || self.config.udim_tiles_v > 1 {
            let udim_pack = MaxRectsPacker::pack_udim(
                &islands,
                UdimOptions {
                    tiles_u: self.config.udim_tiles_u,
                    tiles_v: self.config.udim_tiles_v,
                    tile_width: self.config.atlas_width,
                    tile_height: self.config.atlas_height,
                    padding: effective_padding,
                    allow_rotate_90: self.config.allow_rotate_90,
                },
            );
            report = report.with_stage(StageReport::new("udim_pack", StageStatus::Ok).with_note(
                format!(
                    "tiles={}x{}, used_tiles={}, failed_islands={}",
                    self.config.udim_tiles_u,
                    self.config.udim_tiles_v,
                    udim_pack.tiles.len(),
                    udim_pack.failed_islands.len()
                ),
            ));
            udim_pack.to_atlas_pack(
                self.config.atlas_width,
                self.config.atlas_height,
                self.config.udim_tiles_u,
                self.config.udim_tiles_v,
            )
        } else if use_linear_pack {
            report = report.with_stage(
                StageReport::new("pack_strategy", StageStatus::Ok)
                    .with_note("strategy=shelf-linear-high-count"),
            );
            ShelfPacker::pack(
                &islands,
                PackingOptions {
                    atlas_width: self.config.atlas_width,
                    atlas_height: self.config.atlas_height,
                    padding: effective_padding,
                    allow_rotate_90: self.config.allow_rotate_90,
                },
            )
        } else {
            MaxRectsPacker::pack(
                &islands,
                PackingOptions {
                    atlas_width: self.config.atlas_width,
                    atlas_height: self.config.atlas_height,
                    padding: effective_padding,
                    allow_rotate_90: self.config.allow_rotate_90,
                },
            )
        };

        report.coverage_ratio = coverage.coverage_ratio();
        report.atlas_occupancy = pack.occupancy;
        let pack_validation = pack.validate_with_source_islands(&islands);
        report = report.with_stage(
            StageReport::new(
                "pack",
                if pack_validation.is_valid() {
                    StageStatus::Ok
                } else {
                    StageStatus::Warning
                },
            )
            .with_note(format!(
                "packed_islands={}, failed_islands={}, overlapping_pairs={}, out_of_bounds_islands={}",
                pack_validation.packed_islands,
                pack_validation.failed_islands,
                pack_validation.overlapping_pairs,
                pack_validation.out_of_bounds_islands
            )),
        );
        report = report.with_stage(StageReport::new(
            "pack_validation",
            if pack_validation.is_valid() {
                StageStatus::Ok
            } else {
                StageStatus::Warning
            },
        ));

        ProductionPlan {
            charts,
            coverage,
            report,
            pack,
        }
    }
}

fn scale_islands_to_capacity(
    islands: &[Island],
    padding: f64,
    atlas_area: f64,
    target_occupancy: f64,
) -> (Vec<Island>, f64, f64) {
    if islands.is_empty() || atlas_area <= 0.0 || !atlas_area.is_finite() {
        return (islands.to_vec(), padding, 1.0);
    }

    let padded_area = islands
        .iter()
        .map(|island| {
            let width = island.width + 2.0 * padding.max(0.0);
            let height = island.height + 2.0 * padding.max(0.0);
            width.max(0.0) * height.max(0.0)
        })
        .sum::<f64>();
    let target_area = atlas_area * target_occupancy.clamp(0.01, 0.95);
    if padded_area <= target_area || padded_area <= 0.0 || !padded_area.is_finite() {
        return (islands.to_vec(), padding, 1.0);
    }

    let scale = (target_area / padded_area).sqrt().clamp(1.0e-6, 1.0);
    let scaled = islands
        .iter()
        .cloned()
        .map(|mut island| {
            island.width *= scale;
            island.height *= scale;
            island.area *= scale * scale;
            if let Some(outline) = island.outline.as_mut() {
                for point in outline {
                    point.x *= scale;
                    point.y *= scale;
                }
            }
            island
        })
        .collect::<Vec<_>>();
    (scaled, padding.max(0.0) * scale, scale)
}

fn component_boundary_edges(mesh: &Mesh, faces: &[usize]) -> usize {
    let mut edge_counts = std::collections::HashMap::<(usize, usize), usize>::new();
    for &face_index in faces {
        let Some(face) = mesh.faces.get(face_index).copied() else {
            continue;
        };
        let [a, b, c] = face.0;
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let edge = if u <= v { (u, v) } else { (v, u) };
            *edge_counts.entry(edge).or_insert(0) += 1;
        }
    }
    edge_counts.values().filter(|&&count| count == 1).count()
}

fn choose_closed_component_seam_face(mesh: &Mesh, faces: &[usize]) -> Option<usize> {
    let face_set = faces
        .iter()
        .copied()
        .collect::<std::collections::HashSet<_>>();
    let mut edge_faces = std::collections::HashMap::<(usize, usize), Vec<usize>>::new();
    for &face_index in faces {
        let Some(face) = mesh.faces.get(face_index).copied() else {
            continue;
        };
        let [a, b, c] = face.0;
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let edge = if u <= v { (u, v) } else { (v, u) };
            edge_faces.entry(edge).or_default().push(face_index);
        }
    }
    let min_area2 = faces
        .iter()
        .copied()
        .filter_map(|face_index| face_area2(mesh, *mesh.faces.get(face_index)?))
        .filter(|area2| area2.is_finite() && *area2 > 1.0e-12)
        .fold(f64::INFINITY, f64::min);

    faces
        .iter()
        .copied()
        .filter_map(|face_index| {
            let face = *mesh.faces.get(face_index)?;
            let score = seam_face_score(mesh, &face_set, &edge_faces, face_index, face, min_area2)?;
            score.is_finite().then_some((face_index, score))
        })
        .max_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.0.cmp(&a.0))
        })
        .map(|(face_index, _)| face_index)
}

fn seam_face_score(
    mesh: &Mesh,
    face_set: &std::collections::HashSet<usize>,
    edge_faces: &std::collections::HashMap<(usize, usize), Vec<usize>>,
    face_index: usize,
    face: Face,
    min_area2: f64,
) -> Option<f64> {
    let normal = face_unit_normal(mesh, face)?;
    let area2 = face_area2(mesh, face)?;
    if area2 <= 1.0e-12 || !area2.is_finite() {
        return None;
    }

    let [a, b, c] = face.0;
    let mut dihedral_sum = 0.0;
    let mut dihedral_count = 0;
    for (u, v) in [(a, b), (b, c), (c, a)] {
        let edge = if u <= v { (u, v) } else { (v, u) };
        let Some(adjacent) = edge_faces.get(&edge) else {
            continue;
        };
        for &other_index in adjacent {
            if other_index == face_index || !face_set.contains(&other_index) {
                continue;
            }
            let Some(other_face) = mesh.faces.get(other_index).copied() else {
                continue;
            };
            if let Some(other_normal) = face_unit_normal(mesh, other_face) {
                let cos = dot(normal, other_normal).clamp(-1.0, 1.0);
                dihedral_sum += cos.acos();
                dihedral_count += 1;
            }
        }
    }

    let curvature = if dihedral_count > 0 {
        dihedral_sum / dihedral_count as f64
    } else {
        0.0
    };
    let area_preference = if min_area2.is_finite() && min_area2 > 0.0 {
        (min_area2 / area2).sqrt().clamp(0.0, 4.0)
    } else {
        1.0
    };

    Some(curvature + 0.15 * area_preference)
}

fn face_area2(mesh: &Mesh, face: Face) -> Option<f64> {
    let [a, b, c] = face.0;
    let pa = *mesh.vertices.get(a)?;
    let pb = *mesh.vertices.get(b)?;
    let pc = *mesh.vertices.get(c)?;
    Some(pb.sub(pa).cross(pc.sub(pa)).norm_squared().sqrt())
}

fn face_unit_normal(mesh: &Mesh, face: Face) -> Option<Vec3> {
    let [a, b, c] = face.0;
    let pa = *mesh.vertices.get(a)?;
    let pb = *mesh.vertices.get(b)?;
    let pc = *mesh.vertices.get(c)?;
    normalize(pb.sub(pa).cross(pc.sub(pa)))
}

fn normalize(v: Vec3) -> Option<Vec3> {
    let norm = v.norm_squared().sqrt();
    (norm > 1.0e-12).then_some(Vec3 {
        x: v.x / norm,
        y: v.y / norm,
        z: v.z / norm,
    })
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_pack_scaling_reduces_islands_and_padding_to_fit_capacity() {
        let islands = (0..10_000)
            .map(|id| Island::new(id, 0.01, 0.01))
            .collect::<Vec<_>>();

        let (scaled, padding, scale) = scale_islands_to_capacity(&islands, 0.002, 1.0, 0.72);
        let padded_area = scaled
            .iter()
            .map(|island| {
                let width = island.width + 2.0 * padding;
                let height = island.height + 2.0 * padding;
                width * height
            })
            .sum::<f64>();

        assert!(scale < 1.0);
        assert!(padding < 0.002);
        assert!(padded_area <= 0.720001);
    }

    #[test]
    fn adaptive_pack_scaling_preserves_islands_when_capacity_is_sufficient() {
        let islands = vec![Island::new(0, 0.1, 0.1), Island::new(1, 0.1, 0.1)];

        let (scaled, padding, scale) = scale_islands_to_capacity(&islands, 0.002, 1.0, 0.72);

        assert_eq!(scale, 1.0);
        assert_eq!(padding, 0.002);
        assert_eq!(scaled, islands);
    }

    #[test]
    fn seam_score_prefers_sharp_dihedral_over_smaller_flat_face() {
        let mesh = Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
                Vec3::new(2.0, 0.0, 2.0),
            ],
            vec![
                Face([0, 1, 2]),
                Face([1, 3, 2]),
                Face([4, 5, 6]),
                Face([5, 7, 6]),
            ],
        );
        let faces = vec![0, 1, 2, 3];
        let face_set = faces
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        let mut edge_faces = std::collections::HashMap::<(usize, usize), Vec<usize>>::new();
        for &face_index in &faces {
            let [a, b, c] = mesh.faces[face_index].0;
            for (u, v) in [(a, b), (b, c), (c, a)] {
                let edge = if u <= v { (u, v) } else { (v, u) };
                edge_faces.entry(edge).or_default().push(face_index);
            }
        }

        let flat_score =
            seam_face_score(&mesh, &face_set, &edge_faces, 0, mesh.faces[0], 1.0).unwrap();
        let sharp_score =
            seam_face_score(&mesh, &face_set, &edge_faces, 2, mesh.faces[2], 1.0).unwrap();

        assert!(sharp_score > flat_score);
    }
}
