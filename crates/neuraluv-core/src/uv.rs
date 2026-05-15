use crate::{
    mesh::{Face, Mesh, Vec2},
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
    pub min_signed_area2: f64,
}

impl UvMetrics {
    pub fn evaluate(mesh: &Mesh, uv: &UvSet, epsilon: f64) -> Self {
        let mut flipped_triangles = 0;
        let mut zero_area_triangles = 0;
        let mut min_signed_area2 = f64::INFINITY;

        for &face in &mesh.faces {
            let Some(area2) = uv.triangle_area2(face) else {
                zero_area_triangles += 1;
                continue;
            };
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
        let mut min_signed_area2 = f64::INFINITY;

        for face_uv in face_texcoords {
            let Some([a, b, c]) = *face_uv else {
                zero_area_triangles += 1;
                continue;
            };
            let Some(&pa) = texcoords.get(a) else {
                zero_area_triangles += 1;
                continue;
            };
            let Some(&pb) = texcoords.get(b) else {
                zero_area_triangles += 1;
                continue;
            };
            let Some(&pc) = texcoords.get(c) else {
                zero_area_triangles += 1;
                continue;
            };

            let area2 = signed_area2(pa, pb, pc);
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
            min_signed_area2,
        }
    }

    pub fn is_locally_valid(&self) -> bool {
        self.flipped_triangles == 0 && self.zero_area_triangles == 0
    }

    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{",
                "\"face_count\":{},",
                "\"flipped_triangles\":{},",
                "\"zero_area_triangles\":{},",
                "\"min_signed_area2\":{},",
                "\"locally_valid\":{}",
                "}}"
            ),
            self.face_count,
            self.flipped_triangles,
            self.zero_area_triangles,
            finite_json_number(self.min_signed_area2),
            self.is_locally_valid()
        )
    }
}

pub fn signed_area2(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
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
}
