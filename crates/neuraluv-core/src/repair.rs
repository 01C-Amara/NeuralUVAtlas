use std::collections::HashMap;

use crate::{
    io::MeshAsset,
    mesh::{Face, Mesh, Vec3},
    report::finite_json_number,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepairOptions {
    pub merge_exact_vertices: bool,
    pub remove_degenerate_faces: bool,
    pub remove_duplicate_faces: bool,
    pub area2_epsilon: f64,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            merge_exact_vertices: true,
            remove_degenerate_faces: true,
            remove_duplicate_faces: true,
            area2_epsilon: 1.0e-14,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RepairReport {
    pub input_vertices: usize,
    pub input_faces: usize,
    pub output_vertices: usize,
    pub output_faces: usize,
    pub merged_vertices: usize,
    pub removed_invalid_faces: usize,
    pub removed_duplicate_index_faces: usize,
    pub removed_degenerate_faces: usize,
    pub removed_duplicate_faces: usize,
    pub removed_unreferenced_vertices: usize,
}

impl RepairReport {
    pub fn changed(self) -> bool {
        self.input_vertices != self.output_vertices
            || self.input_faces != self.output_faces
            || self.merged_vertices > 0
            || self.removed_invalid_faces > 0
            || self.removed_duplicate_index_faces > 0
            || self.removed_degenerate_faces > 0
            || self.removed_duplicate_faces > 0
            || self.removed_unreferenced_vertices > 0
    }

    pub fn to_json(self) -> String {
        format!(
            concat!(
                "{{",
                "\"input_vertices\":{},",
                "\"input_faces\":{},",
                "\"output_vertices\":{},",
                "\"output_faces\":{},",
                "\"merged_vertices\":{},",
                "\"removed_invalid_faces\":{},",
                "\"removed_duplicate_index_faces\":{},",
                "\"removed_degenerate_faces\":{},",
                "\"removed_duplicate_faces\":{},",
                "\"removed_unreferenced_vertices\":{},",
                "\"changed\":{}",
                "}}"
            ),
            self.input_vertices,
            self.input_faces,
            self.output_vertices,
            self.output_faces,
            self.merged_vertices,
            self.removed_invalid_faces,
            self.removed_duplicate_index_faces,
            self.removed_degenerate_faces,
            self.removed_duplicate_faces,
            self.removed_unreferenced_vertices,
            self.changed()
        )
    }
}

pub fn repair_asset(input: &MeshAsset, options: RepairOptions) -> (MeshAsset, RepairReport) {
    let mut report = RepairReport {
        input_vertices: input.mesh.vertices.len(),
        input_faces: input.mesh.faces.len(),
        ..RepairReport::default()
    };

    let (merged_vertices, old_to_merged) = if options.merge_exact_vertices {
        merge_exact_vertices(&input.mesh.vertices)
    } else {
        (
            input.mesh.vertices.clone(),
            (0..input.mesh.vertices.len()).collect::<Vec<_>>(),
        )
    };
    report.merged_vertices = input
        .mesh
        .vertices
        .len()
        .saturating_sub(merged_vertices.len());

    let mut kept_faces = Vec::<Face>::new();
    let mut kept_face_texcoords = Vec::<Option<[usize; 3]>>::new();
    let mut kept_face_normals = Vec::<Option<[usize; 3]>>::new();
    let mut kept_face_materials = Vec::<Option<usize>>::new();
    let mut seen_faces = std::collections::HashSet::<[usize; 3]>::new();

    for (face_index, &face) in input.mesh.faces.iter().enumerate() {
        let [a, b, c] = face.0;
        if a >= old_to_merged.len() || b >= old_to_merged.len() || c >= old_to_merged.len() {
            report.removed_invalid_faces += 1;
            continue;
        }
        let remapped = Face([old_to_merged[a], old_to_merged[b], old_to_merged[c]]);
        if remapped.has_duplicate_indices() {
            report.removed_duplicate_index_faces += 1;
            continue;
        }
        if options.remove_degenerate_faces
            && face_area2_from_vertices(&merged_vertices, remapped)
                .map_or(true, |area2| area2 <= options.area2_epsilon)
        {
            report.removed_degenerate_faces += 1;
            continue;
        }
        if options.remove_duplicate_faces {
            let mut key = remapped.0;
            key.sort_unstable();
            if !seen_faces.insert(key) {
                report.removed_duplicate_faces += 1;
                continue;
            }
        }
        kept_faces.push(remapped);
        kept_face_texcoords.push(input.face_texcoords.get(face_index).copied().flatten());
        kept_face_normals.push(input.face_normals.get(face_index).copied().flatten());
        kept_face_materials.push(input.face_materials.get(face_index).copied().flatten());
    }

    let (vertices, old_to_compact) = compact_vertices(&merged_vertices, &kept_faces);
    report.removed_unreferenced_vertices = merged_vertices.len().saturating_sub(vertices.len());
    for face in &mut kept_faces {
        for vertex in &mut face.0 {
            *vertex = old_to_compact[*vertex];
        }
    }

    report.output_vertices = vertices.len();
    report.output_faces = kept_faces.len();

    (
        MeshAsset {
            mesh: Mesh::new(vertices, kept_faces),
            texcoords: input.texcoords.clone(),
            normals: input.normals.clone(),
            face_texcoords: kept_face_texcoords,
            face_normals: kept_face_normals,
            material_names: input.material_names.clone(),
            face_materials: kept_face_materials,
        },
        report,
    )
}

fn merge_exact_vertices(vertices: &[Vec3]) -> (Vec<Vec3>, Vec<usize>) {
    let mut remap = Vec::with_capacity(vertices.len());
    let mut merged = Vec::<Vec3>::new();
    let mut lookup = HashMap::<(u64, u64, u64), usize>::new();
    for &vertex in vertices {
        let key = (vertex.x.to_bits(), vertex.y.to_bits(), vertex.z.to_bits());
        let index = *lookup.entry(key).or_insert_with(|| {
            let index = merged.len();
            merged.push(vertex);
            index
        });
        remap.push(index);
    }
    (merged, remap)
}

fn compact_vertices(vertices: &[Vec3], faces: &[Face]) -> (Vec<Vec3>, Vec<usize>) {
    let mut used = vec![false; vertices.len()];
    for face in faces {
        for vertex in face.0 {
            if let Some(flag) = used.get_mut(vertex) {
                *flag = true;
            }
        }
    }

    let mut remap = vec![usize::MAX; vertices.len()];
    let mut compact = Vec::new();
    for (old, &vertex) in vertices.iter().enumerate() {
        if used[old] {
            remap[old] = compact.len();
            compact.push(vertex);
        }
    }
    (compact, remap)
}

fn face_area2_from_vertices(vertices: &[Vec3], face: Face) -> Option<f64> {
    let [a, b, c] = face.0;
    let pa = *vertices.get(a)?;
    let pb = *vertices.get(b)?;
    let pc = *vertices.get(c)?;
    Some(pb.sub(pa).cross(pc.sub(pa)).norm_squared().sqrt())
}

pub fn repair_summary_note(report: RepairReport) -> String {
    format!(
        "vertices {}->{}, faces {}->{}, merged_vertices={}, removed_faces={}, removed_unreferenced_vertices={}, changed={}",
        report.input_vertices,
        report.output_vertices,
        report.input_faces,
        report.output_faces,
        report.merged_vertices,
        report.removed_invalid_faces
            + report.removed_duplicate_index_faces
            + report.removed_degenerate_faces
            + report.removed_duplicate_faces,
        report.removed_unreferenced_vertices,
        report.changed()
    )
}

pub fn repair_ratio(report: RepairReport) -> f64 {
    if report.input_faces == 0 {
        0.0
    } else {
        report.output_faces as f64 / report.input_faces as f64
    }
}

pub fn repair_ratio_json(report: RepairReport) -> String {
    finite_json_number(repair_ratio(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Face, Mesh, Vec3};

    #[test]
    fn removes_degenerate_duplicate_and_unreferenced_geometry() {
        let asset = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(9.0, 9.0, 9.0),
            ],
            vec![
                Face([0, 1, 2]),
                Face([0, 1, 3]),
                Face([0, 0, 1]),
                Face([0, 1, 99]),
            ],
        ));

        let (repaired, report) = repair_asset(&asset, RepairOptions::default());

        assert_eq!(repaired.mesh.vertices.len(), 3);
        assert_eq!(repaired.mesh.faces.len(), 1);
        assert_eq!(report.merged_vertices, 1);
        assert_eq!(report.removed_duplicate_faces, 1);
        assert_eq!(report.removed_duplicate_index_faces, 1);
        assert_eq!(report.removed_invalid_faces, 1);
        assert_eq!(report.removed_unreferenced_vertices, 1);
        assert!(report.changed());
    }
}
