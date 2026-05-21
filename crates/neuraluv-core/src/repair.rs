use std::collections::HashMap;

use crate::{
    io::MeshAsset,
    mesh::{Face, Mesh, Vec3},
    report::finite_json_number,
    topology::TopologyValidator,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RepairOptions {
    pub merge_exact_vertices: bool,
    pub weld_epsilon: f64,
    pub fix_inconsistent_winding: bool,
    pub remove_degenerate_faces: bool,
    pub remove_duplicate_faces: bool,
    pub area2_epsilon: f64,
}

impl Default for RepairOptions {
    fn default() -> Self {
        Self {
            merge_exact_vertices: true,
            weld_epsilon: 1.0e-9,
            fix_inconsistent_winding: true,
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
    pub flipped_winding_faces: usize,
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
            || self.flipped_winding_faces > 0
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
                "\"flipped_winding_faces\":{},",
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
            self.flipped_winding_faces,
            self.changed()
        )
    }
}

pub fn repair_asset(input: &MeshAsset, options: RepairOptions) -> (MeshAsset, RepairReport) {
    let mut candidates = vec![repair_asset_impl(input, options)];
    if options.merge_exact_vertices {
        if options.weld_epsilon.is_finite() && options.weld_epsilon > 0.0 {
            candidates.push(repair_asset_impl(
                input,
                RepairOptions {
                    weld_epsilon: 0.0,
                    ..options
                },
            ));
        }
        candidates.push(repair_asset_impl(
            input,
            RepairOptions {
                merge_exact_vertices: false,
                weld_epsilon: 0.0,
                ..options
            },
        ));
    }
    select_best_repair(candidates)
}

fn repair_asset_impl(input: &MeshAsset, options: RepairOptions) -> (MeshAsset, RepairReport) {
    let mut report = RepairReport {
        input_vertices: input.mesh.vertices.len(),
        input_faces: input.mesh.faces.len(),
        ..RepairReport::default()
    };

    let (merged_vertices, old_to_merged) = if options.merge_exact_vertices {
        merge_vertices(&input.mesh.vertices, options.weld_epsilon)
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
    if options.fix_inconsistent_winding {
        report.flipped_winding_faces = orient_faces_consistently(
            &mut kept_faces,
            &mut kept_face_texcoords,
            &mut kept_face_normals,
        );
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

fn select_best_repair(candidates: Vec<(MeshAsset, RepairReport)>) -> (MeshAsset, RepairReport) {
    candidates
        .into_iter()
        .enumerate()
        .min_by_key(|(index, (asset, report))| {
            let topology = TopologyValidator::default().validate(&asset.mesh);
            let removed_faces = report.removed_invalid_faces
                + report.removed_duplicate_index_faces
                + report.removed_degenerate_faces
                + report.removed_duplicate_faces;
            (
                topology.invalid_face_indices,
                topology.duplicate_index_faces,
                topology.degenerate_faces,
                topology.non_manifold_edges,
                topology.unreferenced_vertices,
                std::cmp::Reverse(removed_faces),
                std::cmp::Reverse(report.merged_vertices),
                std::cmp::Reverse(report.removed_duplicate_index_faces),
                std::cmp::Reverse(report.removed_duplicate_faces),
                std::cmp::Reverse(report.removed_unreferenced_vertices),
                *index,
            )
        })
        .map(|(_, candidate)| candidate)
        .unwrap_or_else(|| {
            (
                MeshAsset::new(Mesh::new(Vec::new(), Vec::new())),
                RepairReport::default(),
            )
        })
}

fn merge_vertices(vertices: &[Vec3], weld_epsilon: f64) -> (Vec<Vec3>, Vec<usize>) {
    if weld_epsilon.is_finite() && weld_epsilon > 0.0 {
        return merge_near_vertices(vertices, weld_epsilon);
    }
    merge_exact_vertices(vertices)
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

fn merge_near_vertices(vertices: &[Vec3], epsilon: f64) -> (Vec<Vec3>, Vec<usize>) {
    let mut remap = vec![usize::MAX; vertices.len()];
    let mut merged = Vec::<Vec3>::new();
    let mut grid = HashMap::<(i64, i64, i64), Vec<usize>>::new();
    let epsilon2 = epsilon * epsilon;

    for (old_index, &vertex) in vertices.iter().enumerate() {
        if !vertex.x.is_finite() || !vertex.y.is_finite() || !vertex.z.is_finite() {
            remap[old_index] = merged.len();
            merged.push(vertex);
            continue;
        }

        let cell = weld_cell(vertex, epsilon);
        let mut matched = None;
        'neighbors: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let neighbor = (cell.0 + dx, cell.1 + dy, cell.2 + dz);
                    let Some(candidates) = grid.get(&neighbor) else {
                        continue;
                    };
                    for &candidate in candidates {
                        if vertex.sub(merged[candidate]).norm_squared() <= epsilon2 {
                            matched = Some(candidate);
                            break 'neighbors;
                        }
                    }
                }
            }
        }

        let index = matched.unwrap_or_else(|| {
            let index = merged.len();
            merged.push(vertex);
            grid.entry(cell).or_default().push(index);
            index
        });
        remap[old_index] = index;
    }

    (merged, remap)
}

fn weld_cell(vertex: Vec3, epsilon: f64) -> (i64, i64, i64) {
    (
        (vertex.x / epsilon).floor() as i64,
        (vertex.y / epsilon).floor() as i64,
        (vertex.z / epsilon).floor() as i64,
    )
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

fn orient_faces_consistently(
    faces: &mut [Face],
    face_texcoords: &mut [Option<[usize; 3]>],
    face_normals: &mut [Option<[usize; 3]>],
) -> usize {
    let mut edge_faces = HashMap::<(usize, usize), Vec<(usize, bool)>>::new();
    for (face_index, face) in faces.iter().enumerate() {
        let [a, b, c] = face.0;
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let key = if u <= v { (u, v) } else { (v, u) };
            edge_faces
                .entry(key)
                .or_default()
                .push((face_index, u <= v));
        }
    }

    let mut adjacency = vec![Vec::<(usize, bool)>::new(); faces.len()];
    for incident in edge_faces.values() {
        if incident.len() != 2 {
            continue;
        }
        let (a, dir_a) = incident[0];
        let (b, dir_b) = incident[1];
        let required_b_if_a_unflipped = true ^ dir_a ^ dir_b;
        let required_a_if_b_unflipped = true ^ dir_b ^ dir_a;
        adjacency[a].push((b, required_b_if_a_unflipped));
        adjacency[b].push((a, required_a_if_b_unflipped));
    }

    let mut flip = vec![None::<bool>; faces.len()];
    for root in 0..faces.len() {
        if flip[root].is_some() {
            continue;
        }
        flip[root] = Some(false);
        let mut queue = std::collections::VecDeque::from([root]);
        while let Some(face_index) = queue.pop_front() {
            let face_flip = flip[face_index].unwrap_or(false);
            for &(neighbor, required_if_unflipped) in &adjacency[face_index] {
                let neighbor_flip = face_flip ^ required_if_unflipped;
                match flip[neighbor] {
                    Some(existing) if existing != neighbor_flip => {}
                    Some(_) => {}
                    None => {
                        flip[neighbor] = Some(neighbor_flip);
                        queue.push_back(neighbor);
                    }
                }
            }
        }
    }

    let mut flipped = 0;
    for (face_index, should_flip) in flip.into_iter().enumerate() {
        if should_flip.unwrap_or(false) {
            faces[face_index].0.swap(1, 2);
            if let Some(face_uvs) = face_texcoords.get_mut(face_index).and_then(Option::as_mut) {
                face_uvs.swap(1, 2);
            }
            if let Some(face_normals) = face_normals.get_mut(face_index).and_then(Option::as_mut) {
                face_normals.swap(1, 2);
            }
            flipped += 1;
        }
    }
    flipped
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
        "vertices {}->{}, faces {}->{}, merged_vertices={}, removed_faces={}, removed_unreferenced_vertices={}, flipped_winding_faces={}, changed={}",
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
        report.flipped_winding_faces,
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

    #[test]
    fn welds_near_duplicate_vertices_by_tolerance() {
        let asset = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0 + 2.0e-10, 0.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([0, 3, 2])],
        ));

        let (repaired, report) = repair_asset(
            &asset,
            RepairOptions {
                weld_epsilon: 1.0e-9,
                ..RepairOptions::default()
            },
        );

        assert_eq!(repaired.mesh.vertices.len(), 3);
        assert_eq!(repaired.mesh.faces.len(), 1);
        assert_eq!(report.merged_vertices, 1);
        assert_eq!(report.removed_duplicate_faces, 1);
    }

    #[test]
    fn keeps_near_vertices_when_weld_tolerance_is_disabled() {
        let asset = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0 + 2.0e-10, 0.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([0, 3, 2])],
        ));

        let (repaired, report) = repair_asset(
            &asset,
            RepairOptions {
                weld_epsilon: 0.0,
                ..RepairOptions::default()
            },
        );

        assert_eq!(repaired.mesh.vertices.len(), 4);
        assert_eq!(repaired.mesh.faces.len(), 2);
        assert_eq!(report.merged_vertices, 0);
        assert_eq!(report.removed_duplicate_faces, 0);
    }

    #[test]
    fn rejects_near_weld_when_it_creates_non_manifold_edges() {
        let asset = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(1.0e-10, 0.0, 0.0),
                Vec3::new(1.0 + 1.0e-10, 0.0, 0.0),
                Vec3::new(0.5, 0.5, 1.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 0, 3]), Face([4, 5, 6])],
        ));

        let (repaired, report) = repair_asset(
            &asset,
            RepairOptions {
                weld_epsilon: 1.0e-9,
                ..RepairOptions::default()
            },
        );

        assert_eq!(repaired.mesh.vertices.len(), 7);
        assert_eq!(repaired.mesh.faces.len(), 3);
        assert_eq!(report.merged_vertices, 0);
        assert_eq!(
            TopologyValidator::default()
                .validate(&repaired.mesh)
                .non_manifold_edges,
            0
        );
    }

    #[test]
    fn fixes_inconsistent_adjacent_face_winding() {
        let mut asset = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 2, 3])],
        ));
        asset.texcoords = vec![
            crate::mesh::Vec2::new(0.0, 0.0),
            crate::mesh::Vec2::new(1.0, 0.0),
            crate::mesh::Vec2::new(0.0, 1.0),
            crate::mesh::Vec2::new(1.0, 1.0),
        ];
        asset.face_texcoords = vec![Some([0, 1, 2]), Some([1, 2, 3])];

        let (repaired, report) = repair_asset(&asset, RepairOptions::default());

        assert_eq!(report.flipped_winding_faces, 1);
        assert_eq!(repaired.mesh.faces[1], Face([1, 3, 2]));
        assert_eq!(repaired.face_texcoords[1], Some([1, 3, 2]));
    }

    #[test]
    fn can_disable_winding_repair() {
        let asset = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 2, 3])],
        ));

        let (repaired, report) = repair_asset(
            &asset,
            RepairOptions {
                fix_inconsistent_winding: false,
                ..RepairOptions::default()
            },
        );

        assert_eq!(report.flipped_winding_faces, 0);
        assert_eq!(repaired.mesh.faces[1], Face([1, 2, 3]));
    }
}
