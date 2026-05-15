use std::collections::HashMap;

use crate::{
    chart::Chart,
    io::MeshAsset,
    mesh::Vec2,
    pack::{AtlasPack, PackedIsland},
};

pub fn build_packed_fallback_atlas(
    input: &MeshAsset,
    charts: &[Chart],
    pack: &AtlasPack,
) -> MeshAsset {
    let mut output = input.clone();
    output.texcoords.clear();
    output.face_texcoords = vec![None; output.mesh.faces.len()];

    let packed_by_id = pack
        .islands
        .iter()
        .map(|island| (island.id, island))
        .collect::<HashMap<_, _>>();

    for chart in charts {
        let Some(island) = packed_by_id.get(&chart.id).copied() else {
            continue;
        };
        assign_chart_faces(&mut output, chart, island);
    }

    output
}

fn assign_chart_faces(output: &mut MeshAsset, chart: &Chart, island: &PackedIsland) {
    let face_count = chart.face_indices.len().max(1);
    let grid = (face_count as f64).sqrt().ceil().max(1.0) as usize;
    let cell_width = island.size.x / grid as f64;
    let cell_height = island.size.y / grid as f64;
    let inset_x = cell_width * 0.08;
    let inset_y = cell_height * 0.08;

    for (local_index, &face_index) in chart.face_indices.iter().enumerate() {
        if face_index >= output.mesh.faces.len() {
            continue;
        }
        let column = local_index % grid;
        let row = local_index / grid;
        let min_x = island.offset.x + column as f64 * cell_width + inset_x;
        let min_y = island.offset.y + row as f64 * cell_height + inset_y;
        let max_x = island.offset.x + (column + 1) as f64 * cell_width - inset_x;
        let max_y = island.offset.y + (row + 1) as f64 * cell_height - inset_y;

        let uv_base = output.texcoords.len();
        let uv_triangle = if island.rotated {
            [
                Vec2::new(min_x, min_y),
                Vec2::new(min_x, max_y),
                Vec2::new(max_x, min_y),
            ]
        } else {
            [
                Vec2::new(min_x, min_y),
                Vec2::new(max_x, min_y),
                Vec2::new(min_x, max_y),
            ]
        };
        output.texcoords.extend(uv_triangle);
        output.face_texcoords[face_index] = Some([uv_base, uv_base + 1, uv_base + 2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chart::{Chart, ChartKind},
        mesh::{Face, Mesh, Vec3},
        pack::{AtlasPack, PackedIsland},
        uv::UvMetrics,
    };

    #[test]
    fn creates_valid_loop_uvs_for_packed_faces() {
        let input = MeshAsset::new(Mesh::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
            ],
            vec![Face([0, 1, 2]), Face([1, 3, 2])],
        ));
        let charts = vec![Chart::new(0, ChartKind::PerFaceFallback, vec![0, 1])];
        let pack = AtlasPack {
            islands: vec![PackedIsland {
                id: 0,
                offset: Vec2::new(0.1, 0.1),
                size: Vec2::new(0.8, 0.8),
                rotated: false,
            }],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 0.5,
        };

        let output = build_packed_fallback_atlas(&input, &charts, &pack);
        let metrics =
            UvMetrics::evaluate_loop_uvs(&output.face_texcoords, &output.texcoords, 1.0e-12);

        assert_eq!(output.texcoords.len(), 6);
        assert!(metrics.is_locally_valid());
        assert!(output.texcoords.iter().all(|uv| uv.x >= 0.0 && uv.x <= 1.0));
        assert!(output.texcoords.iter().all(|uv| uv.y >= 0.0 && uv.y <= 1.0));
    }
}
