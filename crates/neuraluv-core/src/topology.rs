use std::collections::{HashMap, HashSet};

use crate::mesh::{Face, Mesh};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopologyReport {
    pub vertex_count: usize,
    pub face_count: usize,
    pub invalid_face_indices: usize,
    pub duplicate_index_faces: usize,
    pub degenerate_faces: usize,
    pub unreferenced_vertices: usize,
    pub boundary_edges: usize,
    pub non_manifold_edges: usize,
    pub connected_components: usize,
}

impl TopologyReport {
    pub fn is_usable_for_charting(&self) -> bool {
        self.face_count > 0
            && self.invalid_face_indices == 0
            && self.duplicate_index_faces == 0
            && self.degenerate_faces == 0
            && self.non_manifold_edges == 0
    }

    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{",
                "\"vertex_count\":{},",
                "\"face_count\":{},",
                "\"invalid_face_indices\":{},",
                "\"duplicate_index_faces\":{},",
                "\"degenerate_faces\":{},",
                "\"unreferenced_vertices\":{},",
                "\"boundary_edges\":{},",
                "\"non_manifold_edges\":{},",
                "\"connected_components\":{},",
                "\"usable_for_charting\":{}",
                "}}"
            ),
            self.vertex_count,
            self.face_count,
            self.invalid_face_indices,
            self.duplicate_index_faces,
            self.degenerate_faces,
            self.unreferenced_vertices,
            self.boundary_edges,
            self.non_manifold_edges,
            self.connected_components,
            self.is_usable_for_charting()
        )
    }
}

pub struct TopologyValidator {
    pub degenerate_area2_epsilon: f64,
}

impl Default for TopologyValidator {
    fn default() -> Self {
        Self {
            degenerate_area2_epsilon: 1.0e-14,
        }
    }
}

impl TopologyValidator {
    pub fn validate(&self, mesh: &Mesh) -> TopologyReport {
        let mut invalid_face_indices = 0;
        let mut duplicate_index_faces = 0;
        let mut degenerate_faces = 0;
        let mut referenced = vec![false; mesh.vertices.len()];
        let mut edge_counts: HashMap<(usize, usize), usize> = HashMap::new();
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); mesh.faces.len()];
        let mut edge_to_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();

        for (face_index, &face) in mesh.faces.iter().enumerate() {
            let [a, b, c] = face.0;
            if a >= mesh.vertices.len() || b >= mesh.vertices.len() || c >= mesh.vertices.len() {
                invalid_face_indices += 1;
                continue;
            }

            referenced[a] = true;
            referenced[b] = true;
            referenced[c] = true;

            if face.has_duplicate_indices() {
                duplicate_index_faces += 1;
                continue;
            }

            if mesh
                .face_area2(face)
                .map_or(true, |area2| area2 <= self.degenerate_area2_epsilon)
            {
                degenerate_faces += 1;
            }

            for edge in face_edges(face) {
                *edge_counts.entry(edge).or_insert(0) += 1;
                edge_to_faces.entry(edge).or_default().push(face_index);
            }
        }

        for faces in edge_to_faces.values() {
            for i in 0..faces.len() {
                for j in (i + 1)..faces.len() {
                    adjacency[faces[i]].push(faces[j]);
                    adjacency[faces[j]].push(faces[i]);
                }
            }
        }

        let boundary_edges = edge_counts.values().filter(|&&count| count == 1).count();
        let non_manifold_edges = edge_counts.values().filter(|&&count| count > 2).count();
        let unreferenced_vertices = referenced.iter().filter(|&&used| !used).count();
        let connected_components = count_components(&adjacency, mesh.faces.len());

        TopologyReport {
            vertex_count: mesh.vertices.len(),
            face_count: mesh.faces.len(),
            invalid_face_indices,
            duplicate_index_faces,
            degenerate_faces,
            unreferenced_vertices,
            boundary_edges,
            non_manifold_edges,
            connected_components,
        }
    }
}

pub fn connected_face_components(mesh: &Mesh) -> Vec<Vec<usize>> {
    let adjacency = face_adjacency(mesh);
    let mut seen = HashSet::new();
    let mut components = Vec::new();

    for start in 0..mesh.faces.len() {
        if seen.contains(&start) {
            continue;
        }

        let mut component = Vec::new();
        let mut stack = vec![start];
        seen.insert(start);
        while let Some(face) = stack.pop() {
            component.push(face);
            for &next in &adjacency[face] {
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
        component.sort_unstable();
        components.push(component);
    }

    components
}

fn face_adjacency(mesh: &Mesh) -> Vec<Vec<usize>> {
    let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); mesh.faces.len()];
    let mut edge_to_faces: HashMap<(usize, usize), Vec<usize>> = HashMap::new();

    for (face_index, &face) in mesh.faces.iter().enumerate() {
        let [a, b, c] = face.0;
        if a >= mesh.vertices.len()
            || b >= mesh.vertices.len()
            || c >= mesh.vertices.len()
            || face.has_duplicate_indices()
        {
            continue;
        }

        for edge in face_edges(face) {
            edge_to_faces.entry(edge).or_default().push(face_index);
        }
    }

    for faces in edge_to_faces.values() {
        for i in 0..faces.len() {
            for j in (i + 1)..faces.len() {
                adjacency[faces[i]].push(faces[j]);
                adjacency[faces[j]].push(faces[i]);
            }
        }
    }

    adjacency
}

fn face_edges(face: Face) -> [(usize, usize); 3] {
    let [a, b, c] = face.0;
    [
        canonical_edge(a, b),
        canonical_edge(b, c),
        canonical_edge(c, a),
    ]
}

fn canonical_edge(a: usize, b: usize) -> (usize, usize) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn count_components(adjacency: &[Vec<usize>], face_count: usize) -> usize {
    let mut seen = HashSet::new();
    let mut components = 0;

    for start in 0..face_count {
        if seen.contains(&start) {
            continue;
        }
        components += 1;
        let mut stack = vec![start];
        seen.insert(start);
        while let Some(face) = stack.pop() {
            for &next in &adjacency[face] {
                if seen.insert(next) {
                    stack.push(next);
                }
            }
        }
    }

    components
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{Face, Mesh, Vec3};

    #[test]
    fn detects_boundary_square() {
        let mesh = Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([0, 2, 3])],
        );

        let report = TopologyValidator::default().validate(&mesh);
        assert_eq!(report.boundary_edges, 4);
        assert_eq!(report.connected_components, 1);
        assert!(report.is_usable_for_charting());
    }

    #[test]
    fn extracts_disconnected_components() {
        let mesh = Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(11.0, 0.0, 0.0),
                Vec3::new(10.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([3, 4, 5])],
        );

        let components = connected_face_components(&mesh);
        assert_eq!(components, vec![vec![0], vec![1]]);
    }
}
