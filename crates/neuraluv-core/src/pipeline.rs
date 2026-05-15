use crate::{
    chart::{Chart, ChartKind},
    mesh::{Face, Mesh},
    pack::{Island, MaxRectsPacker, PackingOptions, UdimOptions},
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

        let islands = charts
            .iter()
            .map(|chart| {
                let side = (chart.face_count().max(1) as f64).sqrt() / 100.0;
                Island::new(chart.id, side, side)
            })
            .collect::<Vec<_>>();
        let pack = if self.config.udim_tiles_u > 1 || self.config.udim_tiles_v > 1 {
            let udim_pack = MaxRectsPacker::pack_udim(
                &islands,
                UdimOptions {
                    tiles_u: self.config.udim_tiles_u,
                    tiles_v: self.config.udim_tiles_v,
                    tile_width: self.config.atlas_width,
                    tile_height: self.config.atlas_height,
                    padding: self.config.padding,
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
        } else {
            MaxRectsPacker::pack(
                &islands,
                PackingOptions {
                    atlas_width: self.config.atlas_width,
                    atlas_height: self.config.atlas_height,
                    padding: self.config.padding,
                    allow_rotate_90: self.config.allow_rotate_90,
                },
            )
        };

        report.coverage_ratio = coverage.coverage_ratio();
        report.atlas_occupancy = pack.occupancy;
        let pack_validation = pack.validate();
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
    faces
        .iter()
        .copied()
        .filter_map(|face_index| {
            let face = *mesh.faces.get(face_index)?;
            let area2 = face_area2(mesh, face)?;
            area2.is_finite().then_some((face_index, area2))
        })
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(face_index, _)| face_index)
}

fn face_area2(mesh: &Mesh, face: Face) -> Option<f64> {
    let [a, b, c] = face.0;
    let pa = *mesh.vertices.get(a)?;
    let pb = *mesh.vertices.get(b)?;
    let pc = *mesh.vertices.get(c)?;
    Some(pb.sub(pa).cross(pc.sub(pa)).norm_squared().sqrt())
}
