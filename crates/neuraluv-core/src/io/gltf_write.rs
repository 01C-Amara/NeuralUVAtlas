use crate::{
    io::MeshAsset,
    mesh::{Vec2, Vec3},
    report::escape_json,
};

pub fn write_gltf_asset(asset: &MeshAsset) -> String {
    build_gltf_document(asset, true).0
}

pub fn write_glb_asset(asset: &MeshAsset) -> Vec<u8> {
    let (json, mut bin) = build_gltf_document(asset, false);
    let mut json_bytes = json.into_bytes();
    pad_to_4(&mut json_bytes, b' ');
    pad_to_4(&mut bin, 0);

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
    glb.extend_from_slice(&2_u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

fn build_gltf_document(asset: &MeshAsset, embed_buffer: bool) -> (String, Vec<u8>) {
    let stream = LoopVertexStream::from_asset(asset);
    let mut bytes = Vec::<u8>::new();
    let positions_offset = bytes.len();
    push_vec3_f32(&mut bytes, &stream.positions);
    let positions_len = bytes.len() - positions_offset;

    let texcoords_offset = bytes.len();
    push_vec2_f32(&mut bytes, &stream.texcoords);
    let texcoords_len = bytes.len() - texcoords_offset;

    let normals_offset = bytes.len();
    push_vec3_f32(&mut bytes, &stream.normals);
    let normals_len = bytes.len() - normals_offset;

    let indices_offset = bytes.len();
    push_u32(&mut bytes, &stream.indices);
    let indices_len = bytes.len() - indices_offset;

    let (min, max) = bounds3(&stream.positions);
    let has_texcoords = !stream.texcoords.is_empty();
    let has_normals = !stream.normals.is_empty();

    let mut buffer_views = Vec::new();
    buffer_views.push(format!(
        "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}}",
        positions_offset, positions_len
    ));
    let texcoords_view = if has_texcoords {
        let index = buffer_views.len();
        buffer_views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}}",
            texcoords_offset, texcoords_len
        ));
        Some(index)
    } else {
        None
    };
    let normals_view = if has_normals {
        let index = buffer_views.len();
        buffer_views.push(format!(
            "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34962}}",
            normals_offset, normals_len
        ));
        Some(index)
    } else {
        None
    };
    let indices_view = buffer_views.len();
    buffer_views.push(format!(
        "{{\"buffer\":0,\"byteOffset\":{},\"byteLength\":{},\"target\":34963}}",
        indices_offset, indices_len
    ));

    let mut accessors = Vec::new();
    accessors.push(format!(
        concat!(
            "{{",
            "\"bufferView\":0,\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",",
            "\"min\":[{},{},{}],\"max\":[{},{},{}]",
            "}}"
        ),
        stream.positions.len(),
        min.x,
        min.y,
        min.z,
        max.x,
        max.y,
        max.z
    ));
    let texcoord_accessor = if let Some(view) = texcoords_view {
        let index = accessors.len();
        accessors.push(format!(
            "{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC2\"}}",
            view,
            stream.texcoords.len()
        ));
        Some(index)
    } else {
        None
    };
    let normal_accessor = if let Some(view) = normals_view {
        let index = accessors.len();
        accessors.push(format!(
            "{{\"bufferView\":{},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\"}}",
            view,
            stream.normals.len()
        ));
        Some(index)
    } else {
        None
    };
    let indices_accessor = accessors.len();
    accessors.push(format!(
        "{{\"bufferView\":{},\"componentType\":5125,\"count\":{},\"type\":\"SCALAR\"}}",
        indices_view,
        stream.indices.len()
    ));

    let mut attributes = "\"POSITION\":0".to_string();
    if let Some(index) = texcoord_accessor {
        attributes.push_str(&format!(",\"TEXCOORD_0\":{index}"));
    }
    if let Some(index) = normal_accessor {
        attributes.push_str(&format!(",\"NORMAL\":{index}"));
    }

    let materials = if asset.material_names.is_empty() {
        "[{\"name\":\"default\"}]".to_string()
    } else {
        format!(
            "[{}]",
            asset
                .material_names
                .iter()
                .map(|name| format!("{{\"name\":\"{}\"}}", escape_json(name)))
                .collect::<Vec<_>>()
                .join(",")
        )
    };

    let buffer = if embed_buffer {
        format!(
            "{{\"byteLength\":{},\"uri\":\"data:application/octet-stream;base64,{}\"}}",
            bytes.len(),
            base64_encode(&bytes)
        )
    } else {
        format!("{{\"byteLength\":{}}}", bytes.len())
    };

    let json = format!(
        concat!(
            "{{",
            "\"asset\":{{\"version\":\"2.0\",\"generator\":\"NeuralUVAtlas\"}},",
            "\"scene\":0,",
            "\"scenes\":[{{\"nodes\":[0]}}],",
            "\"nodes\":[{{\"mesh\":0,\"name\":\"NeuralUVAtlasMesh\"}}],",
            "\"materials\":{},",
            "\"meshes\":[{{\"primitives\":[{{",
            "\"attributes\":{{{}}},\"indices\":{},\"material\":0,\"mode\":4",
            "}}]}}],",
            "\"buffers\":[{}],",
            "\"bufferViews\":[{}],",
            "\"accessors\":[{}]",
            "}}"
        ),
        materials,
        attributes,
        indices_accessor,
        buffer,
        buffer_views.join(","),
        accessors.join(",")
    );
    (json, bytes)
}

fn pad_to_4(bytes: &mut Vec<u8>, value: u8) {
    while bytes.len() % 4 != 0 {
        bytes.push(value);
    }
}

struct LoopVertexStream {
    positions: Vec<Vec3>,
    texcoords: Vec<Vec2>,
    normals: Vec<Vec3>,
    indices: Vec<u32>,
}

impl LoopVertexStream {
    fn from_asset(asset: &MeshAsset) -> Self {
        let has_texcoords = asset.face_texcoords.iter().all(Option::is_some)
            && asset.face_texcoords.len() == asset.mesh.faces.len();
        let has_normals = asset.face_normals.iter().all(Option::is_some)
            && asset.face_normals.len() == asset.mesh.faces.len();
        let mut positions = Vec::with_capacity(asset.mesh.faces.len() * 3);
        let mut texcoords = Vec::new();
        let mut normals = Vec::new();
        let mut indices = Vec::with_capacity(asset.mesh.faces.len() * 3);

        for (face_index, face) in asset.mesh.faces.iter().enumerate() {
            let uv = has_texcoords
                .then(|| asset.face_texcoords[face_index])
                .flatten();
            let normal = has_normals
                .then(|| asset.face_normals[face_index])
                .flatten();
            for corner in 0..3 {
                let vertex_index = face.0[corner];
                positions.push(asset.mesh.vertices[vertex_index]);
                if let Some(uv_indices) = uv {
                    texcoords.push(asset.texcoords[uv_indices[corner]]);
                }
                if let Some(normal_indices) = normal {
                    normals.push(asset.normals[normal_indices[corner]]);
                }
                indices.push(indices.len() as u32);
            }
        }

        Self {
            positions,
            texcoords,
            normals,
            indices,
        }
    }
}

fn push_vec3_f32(bytes: &mut Vec<u8>, values: &[Vec3]) {
    for value in values {
        push_f32(bytes, value.x);
        push_f32(bytes, value.y);
        push_f32(bytes, value.z);
    }
}

fn push_vec2_f32(bytes: &mut Vec<u8>, values: &[Vec2]) {
    for value in values {
        push_f32(bytes, value.x);
        push_f32(bytes, value.y);
    }
}

fn push_f32(bytes: &mut Vec<u8>, value: f64) {
    bytes.extend_from_slice(&(value as f32).to_le_bytes());
}

fn push_u32(bytes: &mut Vec<u8>, values: &[u32]) {
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

fn bounds3(values: &[Vec3]) -> (Vec3, Vec3) {
    let mut min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &value in values {
        min = Vec3::new(min.x.min(value.x), min.y.min(value.y), min.z.min(value.z));
        max = Vec3::new(max.x.max(value.x), max.y.max(value.y), max.z.max(value.z));
    }
    if values.is_empty() {
        (Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0))
    } else {
        (min, max)
    }
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut output = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = *chunk.get(1).unwrap_or(&0);
        let b2 = *chunk.get(2).unwrap_or(&0);
        output.push(TABLE[(b0 >> 2) as usize] as char);
        output.push(TABLE[(((b0 & 0b0000_0011) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            output.push(TABLE[(((b1 & 0b0000_1111) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            output.push('=');
        }
        if chunk.len() > 2 {
            output.push(TABLE[(b2 & 0b0011_1111) as usize] as char);
        } else {
            output.push('=');
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::obj::load_obj;

    #[test]
    fn writes_parseable_embedded_gltf() {
        let asset = load_obj("../../fixtures/simple_quad.obj").unwrap();
        let text = write_gltf_asset(&asset);
        gltf::Gltf::from_slice(text.as_bytes()).unwrap();
        assert!(text.contains("data:application/octet-stream;base64,"));
        assert!(text.contains("\"POSITION\""));
    }

    #[test]
    fn writes_parseable_binary_glb() {
        let asset = load_obj("../../fixtures/simple_quad.obj").unwrap();
        let bytes = write_glb_asset(&asset);
        gltf::Gltf::from_slice(&bytes).unwrap();
        assert_eq!(&bytes[0..4], &0x4654_6C67_u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &2_u32.to_le_bytes());
    }
}
