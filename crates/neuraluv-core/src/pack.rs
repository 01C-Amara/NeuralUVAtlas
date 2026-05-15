use crate::mesh::Vec2;

#[derive(Debug, Clone, PartialEq)]
pub struct Island {
    pub id: usize,
    pub width: f64,
    pub height: f64,
    pub area: f64,
    pub material_id: Option<u32>,
}

impl Island {
    pub fn new(id: usize, width: f64, height: f64) -> Self {
        let width = width.max(0.0);
        let height = height.max(0.0);
        Self {
            id,
            width,
            height,
            area: width * height,
            material_id: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackingOptions {
    pub atlas_width: f64,
    pub atlas_height: f64,
    pub padding: f64,
    pub allow_rotate_90: bool,
}

impl Default for PackingOptions {
    fn default() -> Self {
        Self {
            atlas_width: 1.0,
            atlas_height: 1.0,
            padding: 0.002,
            allow_rotate_90: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PackedIsland {
    pub id: usize,
    pub offset: Vec2,
    pub size: Vec2,
    pub rotated: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AtlasPack {
    pub islands: Vec<PackedIsland>,
    pub failed_islands: Vec<usize>,
    pub atlas_width: f64,
    pub atlas_height: f64,
    pub occupancy: f64,
}

pub struct ShelfPacker;

impl ShelfPacker {
    pub fn pack(islands: &[Island], options: PackingOptions) -> AtlasPack {
        let mut sorted = islands.to_vec();
        sorted.sort_by(|a, b| {
            b.height
                .partial_cmp(&a.height)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.area
                        .partial_cmp(&a.area)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut packed = Vec::new();
        let mut failed = Vec::new();
        let mut cursor_x = options.padding;
        let mut cursor_y = options.padding;
        let mut shelf_height = 0.0;
        let mut packed_area = 0.0;

        for island in sorted {
            let mut width = island.width + 2.0 * options.padding;
            let mut height = island.height + 2.0 * options.padding;
            let mut rotated = false;

            if options.allow_rotate_90
                && width > options.atlas_width
                && island.height + 2.0 * options.padding <= options.atlas_width
            {
                width = island.height + 2.0 * options.padding;
                height = island.width + 2.0 * options.padding;
                rotated = true;
            }

            if width > options.atlas_width || height > options.atlas_height {
                failed.push(island.id);
                continue;
            }

            if cursor_x + width > options.atlas_width {
                cursor_x = options.padding;
                cursor_y += shelf_height;
                shelf_height = 0.0;
            }

            if cursor_y + height > options.atlas_height {
                failed.push(island.id);
                continue;
            }

            packed.push(PackedIsland {
                id: island.id,
                offset: Vec2::new(cursor_x + options.padding, cursor_y + options.padding),
                size: Vec2::new(
                    width - 2.0 * options.padding,
                    height - 2.0 * options.padding,
                ),
                rotated,
            });
            cursor_x += width;
            shelf_height = shelf_height.max(height);
            packed_area += island.area;
        }

        let atlas_area = options.atlas_width * options.atlas_height;
        let occupancy = if atlas_area > 0.0 {
            packed_area / atlas_area
        } else {
            0.0
        };

        AtlasPack {
            islands: packed,
            failed_islands: failed,
            atlas_width: options.atlas_width,
            atlas_height: options.atlas_height,
            occupancy,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_small_islands() {
        let islands = vec![Island::new(0, 0.2, 0.2), Island::new(1, 0.1, 0.1)];
        let pack = ShelfPacker::pack(&islands, PackingOptions::default());
        assert_eq!(pack.islands.len(), 2);
        assert!(pack.failed_islands.is_empty());
    }
}
