use crate::{
    mesh::{Face, Mesh, Vec2, Vec3},
    report::finite_json_number,
};

#[derive(Debug, Clone, PartialEq)]
pub struct UvSet {
    pub coords: Vec<Vec2>,
}

impl UvSet {
    pub fn new(coords: Vec<Vec2>) -> Self {
        Self { coords }
    }

    pub fn triangle_area2(&self, face: Face) -> Option<f64> {
        let [a, b, c] = face.0;
        let pa = *self.coords.get(a)?;
        let pb = *self.coords.get(b)?;
        let pc = *self.coords.get(c)?;
        Some(signed_area2(pa, pb, pc))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvMetrics {
    pub face_count: usize,
    pub flipped_triangles: usize,
    pub zero_area_triangles: usize,
    pub missing_uv_faces: usize,
    pub invalid_uv_indices: usize,
    pub non_finite_uvs: usize,
    pub min_signed_area2: f64,
}

impl UvMetrics {
    pub fn evaluate(mesh: &Mesh, uv: &UvSet, epsilon: f64) -> Self {
        let mut flipped_triangles = 0;
        let mut zero_area_triangles = 0;
        let missing_uv_faces = 0;
        let mut invalid_uv_indices = 0;
        let mut non_finite_uvs = 0;
        let mut min_signed_area2 = f64::INFINITY;

        for &face in &mesh.faces {
            let Some(area2) = uv.triangle_area2(face) else {
                invalid_uv_indices += 1;
                continue;
            };
            if !area2.is_finite() {
                non_finite_uvs += 1;
                continue;
            }
            min_signed_area2 = min_signed_area2.min(area2);
            if area2 < -epsilon {
                flipped_triangles += 1;
            } else if area2.abs() <= epsilon {
                zero_area_triangles += 1;
            }
        }

        if min_signed_area2 == f64::INFINITY {
            min_signed_area2 = 0.0;
        }

        Self {
            face_count: mesh.faces.len(),
            flipped_triangles,
            zero_area_triangles,
            missing_uv_faces,
            invalid_uv_indices,
            non_finite_uvs,
            min_signed_area2,
        }
    }

    pub fn evaluate_loop_uvs(
        face_texcoords: &[Option<[usize; 3]>],
        texcoords: &[Vec2],
        epsilon: f64,
    ) -> Self {
        let mut flipped_triangles = 0;
        let mut zero_area_triangles = 0;
        let mut missing_uv_faces = 0;
        let mut invalid_uv_indices = 0;
        let mut non_finite_uvs = 0;
        let mut min_signed_area2 = f64::INFINITY;

        for face_uv in face_texcoords {
            let Some([a, b, c]) = *face_uv else {
                missing_uv_faces += 1;
                continue;
            };
            let Some(&pa) = texcoords.get(a) else {
                invalid_uv_indices += 1;
                continue;
            };
            let Some(&pb) = texcoords.get(b) else {
                invalid_uv_indices += 1;
                continue;
            };
            let Some(&pc) = texcoords.get(c) else {
                invalid_uv_indices += 1;
                continue;
            };
            if !is_finite_uv(pa) || !is_finite_uv(pb) || !is_finite_uv(pc) {
                non_finite_uvs += 1;
                continue;
            }

            let area2 = signed_area2(pa, pb, pc);
            if !area2.is_finite() {
                non_finite_uvs += 1;
                continue;
            }
            min_signed_area2 = min_signed_area2.min(area2);
            if area2 < -epsilon {
                flipped_triangles += 1;
            } else if area2.abs() <= epsilon {
                zero_area_triangles += 1;
            }
        }

        if min_signed_area2 == f64::INFINITY {
            min_signed_area2 = 0.0;
        }

        Self {
            face_count: face_texcoords.len(),
            flipped_triangles,
            zero_area_triangles,
            missing_uv_faces,
            invalid_uv_indices,
            non_finite_uvs,
            min_signed_area2,
        }
    }

    pub fn is_locally_valid(&self) -> bool {
        self.flipped_triangles == 0
            && self.zero_area_triangles == 0
            && self.missing_uv_faces == 0
            && self.invalid_uv_indices == 0
            && self.non_finite_uvs == 0
    }

    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{",
                "\"face_count\":{},",
                "\"flipped_triangles\":{},",
                "\"zero_area_triangles\":{},",
                "\"missing_uv_faces\":{},",
                "\"invalid_uv_indices\":{},",
                "\"non_finite_uvs\":{},",
                "\"min_signed_area2\":{},",
                "\"locally_valid\":{}",
                "}}"
            ),
            self.face_count,
            self.flipped_triangles,
            self.zero_area_triangles,
            self.missing_uv_faces,
            self.invalid_uv_indices,
            self.non_finite_uvs,
            finite_json_number(self.min_signed_area2),
            self.is_locally_valid()
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvQualityMetrics {
    pub face_count: usize,
    pub evaluated_faces: usize,
    pub flipped_triangles: usize,
    pub invalid_faces: usize,
    pub symmetric_dirichlet: f64,
    pub conformal_distortion: f64,
    pub area_distortion_var: f64,
    pub min_det: f64,
    pub max_det: f64,
    pub mean_det: f64,
}

impl UvQualityMetrics {
    pub fn evaluate_loop_uvs(
        mesh: &Mesh,
        face_texcoords: &[Option<[usize; 3]>],
        texcoords: &[Vec2],
    ) -> Self {
        let mut evaluated_faces = 0;
        let mut flipped_triangles = 0;
        let mut invalid_faces = 0;
        let mut weighted_esd = 0.0_f64;
        let mut weighted_conformal = 0.0_f64;
        let mut area_sum = 0.0_f64;
        let mut log_areas = Vec::new();
        let mut min_det = f64::INFINITY;
        let mut max_det = f64::NEG_INFINITY;
        let mut det_sum = 0.0_f64;

        for (face_index, &face) in mesh.faces.iter().enumerate() {
            let Some([ta, tb, tc]) = face_texcoords.get(face_index).copied().flatten() else {
                invalid_faces += 1;
                continue;
            };
            let Some(&ua) = texcoords.get(ta) else {
                invalid_faces += 1;
                continue;
            };
            let Some(&ub) = texcoords.get(tb) else {
                invalid_faces += 1;
                continue;
            };
            let Some(&uc) = texcoords.get(tc) else {
                invalid_faces += 1;
                continue;
            };
            let Some((j, area)) = face_jacobian(mesh, face, [ua, ub, uc]) else {
                invalid_faces += 1;
                continue;
            };
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if !det.is_finite() {
                invalid_faces += 1;
                continue;
            }

            let (s1, s2) = singular_values_2x2(j);
            let inv_s1_sq = 1.0 / (s1 * s1).max(1.0e-12);
            let inv_s2_sq = 1.0 / (s2 * s2).max(1.0e-12);
            let esd = s1 * s1 + inv_s1_sq + s2 * s2 + inv_s2_sq;
            let conformal = s1 / s2.max(1.0e-12);
            let log_area = (s1 * s2).abs().max(1.0e-12).ln();

            evaluated_faces += 1;
            if det <= 0.0 {
                flipped_triangles += 1;
            }
            weighted_esd += area * esd;
            weighted_conformal += area * conformal;
            area_sum += area;
            log_areas.push(log_area);
            min_det = min_det.min(det);
            max_det = max_det.max(det);
            det_sum += det;
        }

        if evaluated_faces == 0 {
            min_det = 0.0;
            max_det = 0.0;
        }

        Self {
            face_count: mesh.faces.len(),
            evaluated_faces,
            flipped_triangles,
            invalid_faces,
            symmetric_dirichlet: weighted_esd / area_sum.max(1.0e-12),
            conformal_distortion: weighted_conformal / area_sum.max(1.0e-12),
            area_distortion_var: variance(&log_areas),
            min_det,
            max_det,
            mean_det: det_sum / (evaluated_faces as f64).max(1.0),
        }
    }

    pub fn is_finite(self) -> bool {
        self.symmetric_dirichlet.is_finite()
            && self.conformal_distortion.is_finite()
            && self.area_distortion_var.is_finite()
            && self.min_det.is_finite()
            && self.max_det.is_finite()
            && self.mean_det.is_finite()
    }

    pub fn to_json(self) -> String {
        format!(
            concat!(
                "{{",
                "\"face_count\":{},",
                "\"evaluated_faces\":{},",
                "\"flipped_triangles\":{},",
                "\"invalid_faces\":{},",
                "\"symmetric_dirichlet\":{},",
                "\"conformal_distortion\":{},",
                "\"area_distortion_var\":{},",
                "\"min_det\":{},",
                "\"max_det\":{},",
                "\"mean_det\":{},",
                "\"finite\":{}",
                "}}"
            ),
            self.face_count,
            self.evaluated_faces,
            self.flipped_triangles,
            self.invalid_faces,
            finite_json_number(self.symmetric_dirichlet),
            finite_json_number(self.conformal_distortion),
            finite_json_number(self.area_distortion_var),
            finite_json_number(self.min_det),
            finite_json_number(self.max_det),
            finite_json_number(self.mean_det),
            self.is_finite()
        )
    }
}

pub fn signed_area2(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn is_finite_uv(value: Vec2) -> bool {
    value.x.is_finite() && value.y.is_finite()
}

fn face_jacobian(mesh: &Mesh, face: Face, uv: [Vec2; 3]) -> Option<([[f64; 2]; 2], f64)> {
    let [a, b, c] = face.0;
    let pa = *mesh.vertices.get(a)?;
    let pb = *mesh.vertices.get(b)?;
    let pc = *mesh.vertices.get(c)?;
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
    let x3 = dot3(edge_v, u_axis);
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
    Some((j, 0.5 * area2))
}

fn singular_values_2x2(j: [[f64; 2]; 2]) -> (f64, f64) {
    let a = j[0][0];
    let b = j[0][1];
    let c = j[1][0];
    let d = j[1][1];
    let trace = a * a + b * b + c * c + d * d;
    let diff = a * a + b * b - c * c - d * d;
    let cross = a * c + b * d;
    let disc = (diff * diff + 4.0 * cross * cross).max(0.0).sqrt();
    let s1 = (0.5 * (trace + disc)).max(1.0e-12).sqrt();
    let s2 = (0.5 * (trace - disc)).max(1.0e-12).sqrt();
    (s1, s2)
}

fn variance(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values
        .iter()
        .map(|value| {
            let delta = value - mean;
            delta * delta
        })
        .sum::<f64>()
        / values.len() as f64
}

fn dot3(a: Vec3, b: Vec3) -> f64 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Face, Mesh, Vec3};

    #[test]
    fn counts_flipped_triangle() {
        let mesh = Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2])],
        );
        let uv = UvSet::new(vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 0.0),
        ]);
        let metrics = UvMetrics::evaluate(&mesh, &uv, 1.0e-12);
        assert_eq!(metrics.flipped_triangles, 1);
    }

    #[test]
    fn evaluates_loop_uvs() {
        let texcoords = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
        ];
        let metrics = UvMetrics::evaluate_loop_uvs(&[Some([0, 2, 1])], &texcoords, 1.0e-12);
        assert_eq!(metrics.flipped_triangles, 1);
    }

    #[test]
    fn distinguishes_missing_and_invalid_loop_uvs() {
        let texcoords = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
        ];
        let metrics = UvMetrics::evaluate_loop_uvs(
            &[None, Some([0, 1, 999]), Some([0, 1, 2])],
            &texcoords,
            1.0e-12,
        );
        assert_eq!(metrics.face_count, 3);
        assert_eq!(metrics.missing_uv_faces, 1);
        assert_eq!(metrics.invalid_uv_indices, 1);
        assert_eq!(metrics.zero_area_triangles, 0);
        assert!(!metrics.is_locally_valid());
    }

    #[test]
    fn computes_geometry_aware_quality_metrics() {
        let mesh = Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2])],
        );
        let texcoords = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
        ];
        let metrics = UvQualityMetrics::evaluate_loop_uvs(&mesh, &[Some([0, 1, 2])], &texcoords);

        assert_eq!(metrics.evaluated_faces, 1);
        assert_eq!(metrics.flipped_triangles, 0);
        assert!((metrics.symmetric_dirichlet - 4.0).abs() < 1.0e-9);
        assert!((metrics.conformal_distortion - 1.0).abs() < 1.0e-9);
        assert!((metrics.min_det - 1.0).abs() < 1.0e-9);
        assert!(metrics.is_finite());
    }
}
