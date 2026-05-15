use std::path::Path;

use crate::{
    io::MeshAsset,
    mesh::{Face, Mesh, Vec2, Vec3},
};

type Mat4 = [[f32; 4]; 4];

pub fn load_gltf(path: impl AsRef<Path>) -> Result<MeshAsset, String> {
    let path = path.as_ref();
    let (document, buffers, _) =
        gltf::import(path).map_err(|err| format!("failed to import {}: {err}", path.display()))?;

    let mut asset = MeshAsset::new(Mesh::new(Vec::new(), Vec::new()));
    asset.material_names = document
        .materials()
        .enumerate()
        .map(|(index, material)| {
            material
                .name()
                .map(str::to_string)
                .unwrap_or_else(|| format!("material_{index}"))
        })
        .collect();

    let identity = identity_mat4();
    if let Some(scene) = document
        .default_scene()
        .or_else(|| document.scenes().next())
    {
        for node in scene.nodes() {
            append_node(&mut asset, &buffers, node, identity)?;
        }
    } else {
        for mesh in document.meshes() {
            append_mesh(&mut asset, &buffers, mesh, identity)?;
        }
    }

    Ok(asset)
}

fn append_node(
    asset: &mut MeshAsset,
    buffers: &[gltf::buffer::Data],
    node: gltf::Node<'_>,
    parent_transform: Mat4,
) -> Result<(), String> {
    let transform = mul_mat4(parent_transform, node.transform().matrix());
    if let Some(mesh) = node.mesh() {
        append_mesh(asset, buffers, mesh, transform)?;
    }
    for child in node.children() {
        append_node(asset, buffers, child, transform)?;
    }
    Ok(())
}

fn append_mesh(
    asset: &mut MeshAsset,
    buffers: &[gltf::buffer::Data],
    mesh: gltf::Mesh<'_>,
    transform: Mat4,
) -> Result<(), String> {
    for primitive in mesh.primitives() {
        if primitive.mode() != gltf::mesh::Mode::Triangles {
            return Err(format!(
                "unsupported GLTF primitive mode {:?}; triangulate before ingest",
                primitive.mode()
            ));
        }

        let reader =
            primitive.reader(|buffer| buffers.get(buffer.index()).map(|data| data.0.as_slice()));
        let positions = reader
            .read_positions()
            .ok_or_else(|| "GLTF primitive missing POSITION attribute".to_string())?
            .collect::<Vec<_>>();
        let indices = reader
            .read_indices()
            .map(|indices| indices.into_u32().collect::<Vec<_>>())
            .unwrap_or_else(|| (0..positions.len() as u32).collect());
        let texcoords = reader
            .read_tex_coords(0)
            .map(|coords| coords.into_f32().collect::<Vec<_>>());
        let normals = reader
            .read_normals()
            .map(|normals| normals.collect::<Vec<_>>());

        let vertex_base = asset.mesh.vertices.len();
        asset.mesh.vertices.extend(
            positions
                .iter()
                .map(|position| transform_position(transform, *position)),
        );

        let texcoord_base = asset.texcoords.len();
        if let Some(texcoords) = &texcoords {
            asset.texcoords.extend(
                texcoords
                    .iter()
                    .map(|coord| Vec2::new(coord[0] as f64, coord[1] as f64)),
            );
        }

        let normal_transform = normal_transform_mat3(transform);
        let normal_base = asset.normals.len();
        if let Some(normals) = &normals {
            asset.normals.extend(
                normals
                    .iter()
                    .map(|normal| transform_normal(normal_transform, *normal)),
            );
        }

        let material_index = primitive.material().index();
        for triangle in indices.chunks(3) {
            if triangle.len() != 3 {
                continue;
            }
            let [a, b, c] = [
                triangle[0] as usize,
                triangle[1] as usize,
                triangle[2] as usize,
            ];
            if a >= positions.len() || b >= positions.len() || c >= positions.len() {
                return Err("GLTF primitive contains an out-of-range index".to_string());
            }

            let face_texcoords = if let Some(texcoords) = &texcoords {
                if a >= texcoords.len() || b >= texcoords.len() || c >= texcoords.len() {
                    return Err("GLTF primitive contains UV indices outside TEXCOORD_0".to_string());
                }
                Some([texcoord_base + a, texcoord_base + b, texcoord_base + c])
            } else {
                None
            };

            let face_normals = if let Some(normals) = &normals {
                if a >= normals.len() || b >= normals.len() || c >= normals.len() {
                    return Err("GLTF primitive contains normal indices outside NORMAL".to_string());
                }
                Some([normal_base + a, normal_base + b, normal_base + c])
            } else {
                None
            };

            asset
                .mesh
                .faces
                .push(Face([vertex_base + a, vertex_base + b, vertex_base + c]));
            asset.face_texcoords.push(face_texcoords);
            asset.face_normals.push(face_normals);
            asset.face_materials.push(material_index);
        }
    }
    Ok(())
}

fn identity_mat4() -> Mat4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mul_mat4(lhs: Mat4, rhs: Mat4) -> Mat4 {
    let mut out = [[0.0; 4]; 4];
    for column in 0..4 {
        for row in 0..4 {
            out[column][row] = (0..4).map(|k| lhs[k][row] * rhs[column][k]).sum();
        }
    }
    out
}

fn transform_position(transform: Mat4, position: [f32; 3]) -> Vec3 {
    let x = position[0];
    let y = position[1];
    let z = position[2];
    Vec3::new(
        (transform[0][0] * x + transform[1][0] * y + transform[2][0] * z + transform[3][0]) as f64,
        (transform[0][1] * x + transform[1][1] * y + transform[2][1] * z + transform[3][1]) as f64,
        (transform[0][2] * x + transform[1][2] * y + transform[2][2] * z + transform[3][2]) as f64,
    )
}

fn normal_transform_mat3(transform: Mat4) -> [[f32; 3]; 3] {
    let linear = [
        [transform[0][0], transform[0][1], transform[0][2]],
        [transform[1][0], transform[1][1], transform[1][2]],
        [transform[2][0], transform[2][1], transform[2][2]],
    ];
    invert_mat3(linear).unwrap_or(linear)
}

fn transform_normal(transform: [[f32; 3]; 3], normal: [f32; 3]) -> Vec3 {
    let x = normal[0];
    let y = normal[1];
    let z = normal[2];
    let nx = transform[0][0] * x + transform[0][1] * y + transform[0][2] * z;
    let ny = transform[1][0] * x + transform[1][1] * y + transform[1][2] * z;
    let nz = transform[2][0] * x + transform[2][1] * y + transform[2][2] * z;
    let length = (nx * nx + ny * ny + nz * nz).sqrt();
    if length <= f32::EPSILON {
        return Vec3::new(nx as f64, ny as f64, nz as f64);
    }
    Vec3::new(
        (nx / length) as f64,
        (ny / length) as f64,
        (nz / length) as f64,
    )
}

fn invert_mat3(matrix: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let [a, b, c] = matrix[0];
    let [d, e, f] = matrix[1];
    let [g, h, i] = matrix[2];

    let cofactor00 = e * i - f * h;
    let cofactor01 = -(d * i - f * g);
    let cofactor02 = d * h - e * g;
    let cofactor10 = -(b * i - c * h);
    let cofactor11 = a * i - c * g;
    let cofactor12 = -(a * h - b * g);
    let cofactor20 = b * f - c * e;
    let cofactor21 = -(a * f - c * d);
    let cofactor22 = a * e - b * d;

    let determinant = a * cofactor00 + b * cofactor01 + c * cofactor02;
    if determinant.abs() <= f32::EPSILON {
        return None;
    }
    let inv_det = 1.0 / determinant;
    Some([
        [
            cofactor00 * inv_det,
            cofactor01 * inv_det,
            cofactor02 * inv_det,
        ],
        [
            cofactor10 * inv_det,
            cofactor11 * inv_det,
            cofactor12 * inv_det,
        ],
        [
            cofactor20 * inv_det,
            cofactor21 * inv_det,
            cofactor22 * inv_det,
        ],
    ])
}

#[cfg(test)]
mod tests {
    use std::{
        f64::consts::FRAC_1_SQRT_2,
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < 1.0e-6,
            "expected {actual} to be close to {expected}"
        );
    }

    #[test]
    fn loads_triangle_gltf_with_uvs_and_material() {
        let dir = std::env::temp_dir().join(format!(
            "neuraluv-gltf-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("system clock before unix epoch")
                .as_nanos()
        ));
        fs::create_dir_all(&dir).expect("create temp fixture dir");

        let bin_path = dir.join("simple_triangle.bin");
        let gltf_path = dir.join("simple_triangle.gltf");

        let mut bytes = Vec::new();
        for index in [0_u16, 1, 2] {
            bytes.extend_from_slice(&index.to_le_bytes());
        }
        bytes.extend_from_slice(&[0_u8; 2]);
        for value in [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in [0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in [0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        fs::write(&bin_path, bytes).expect("write binary fixture");

        fs::write(
            &gltf_path,
            r#"{
  "asset": {"version": "2.0"},
  "buffers": [{"uri": "simple_triangle.bin", "byteLength": 104}],
  "bufferViews": [
    {"buffer": 0, "byteOffset": 0, "byteLength": 6, "target": 34963},
    {"buffer": 0, "byteOffset": 8, "byteLength": 36, "target": 34962},
    {"buffer": 0, "byteOffset": 44, "byteLength": 24, "target": 34962},
    {"buffer": 0, "byteOffset": 68, "byteLength": 36, "target": 34962}
  ],
  "accessors": [
    {"bufferView": 0, "componentType": 5123, "count": 3, "type": "SCALAR"},
    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
    {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"},
    {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC3"}
  ],
  "materials": [{"name": "test_material"}],
  "meshes": [{
    "primitives": [{
      "attributes": {"POSITION": 1, "TEXCOORD_0": 2, "NORMAL": 3},
      "indices": 0,
      "material": 0
    }]
  }],
  "nodes": [{"mesh": 0, "translation": [2, 3, 4], "scale": [2, 1, 0.5]}],
  "scenes": [{"nodes": [0]}],
  "scene": 0
}"#,
        )
        .expect("write gltf fixture");

        let asset = load_gltf(&gltf_path).expect("load gltf");
        assert_eq!(asset.mesh.vertices.len(), 3);
        assert_eq!(asset.mesh.faces.len(), 1);
        assert_eq!(asset.mesh.vertices[0], Vec3::new(2.0, 3.0, 4.0));
        assert_eq!(asset.mesh.vertices[1], Vec3::new(4.0, 3.0, 4.0));
        assert_eq!(asset.mesh.vertices[2], Vec3::new(2.0, 4.0, 4.0));
        assert_eq!(asset.texcoords.len(), 3);
        assert_eq!(asset.normals.len(), 3);
        assert_eq!(asset.normals[0], Vec3::new(0.0, 0.0, 1.0));
        assert_eq!(asset.face_texcoords, vec![Some([0, 1, 2])]);
        assert_eq!(asset.face_normals, vec![Some([0, 1, 2])]);
        assert_eq!(asset.material_names, vec!["test_material".to_string()]);
        assert_eq!(asset.face_materials, vec![Some(0)]);

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn transforms_normals_with_inverse_transpose() {
        let mut transform = identity_mat4();
        transform[0][0] = 2.0;
        transform[1][1] = 1.0;
        transform[2][2] = 0.5;

        let normal = transform_normal(
            normal_transform_mat3(transform),
            [FRAC_1_SQRT_2 as f32, 0.0, FRAC_1_SQRT_2 as f32],
        );

        assert_close(normal.x, 0.24253563106060028);
        assert_close(normal.y, 0.0);
        assert_close(normal.z, 0.9701425242424011);
    }
}
