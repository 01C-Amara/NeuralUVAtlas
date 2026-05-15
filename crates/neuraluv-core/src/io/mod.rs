use std::path::Path;

use crate::mesh::{Mesh, Vec2, Vec3};

pub mod gltf;
pub mod gltf_write;
pub mod obj;

#[derive(Debug, Clone, PartialEq)]
pub struct MeshAsset {
    pub mesh: Mesh,
    pub texcoords: Vec<Vec2>,
    pub normals: Vec<Vec3>,
    pub face_texcoords: Vec<Option<[usize; 3]>>,
    pub face_normals: Vec<Option<[usize; 3]>>,
    pub material_names: Vec<String>,
    pub face_materials: Vec<Option<usize>>,
}

impl MeshAsset {
    pub fn new(mesh: Mesh) -> Self {
        Self {
            mesh,
            texcoords: Vec::new(),
            normals: Vec::new(),
            face_texcoords: Vec::new(),
            face_normals: Vec::new(),
            material_names: Vec::new(),
            face_materials: Vec::new(),
        }
    }
}

pub fn load_mesh_asset(path: impl AsRef<Path>) -> Result<MeshAsset, String> {
    let path = path.as_ref();
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())
        .as_deref()
    {
        Some("obj") => obj::load_obj(path),
        Some("gltf") | Some("glb") => gltf::load_gltf(path),
        Some(other) => Err(format!("unsupported mesh extension: {other}")),
        None => Err(format!("mesh path has no extension: {}", path.display())),
    }
}
