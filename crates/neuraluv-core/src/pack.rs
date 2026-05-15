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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackValidationReport {
    pub packed_islands: usize,
    pub failed_islands: usize,
    pub overlapping_pairs: usize,
    pub out_of_bounds_islands: usize,
}

impl PackValidationReport {
    pub fn is_valid(self) -> bool {
        self.failed_islands == 0 && self.overlapping_pairs == 0 && self.out_of_bounds_islands == 0
    }

    pub fn to_json(self) -> String {
        format!(
            concat!(
                "{{",
                "\"packed_islands\":{},",
                "\"failed_islands\":{},",
                "\"overlapping_pairs\":{},",
                "\"out_of_bounds_islands\":{},",
                "\"valid\":{}",
                "}}"
            ),
            self.packed_islands,
            self.failed_islands,
            self.overlapping_pairs,
            self.out_of_bounds_islands,
            self.is_valid()
        )
    }
}

impl AtlasPack {
    pub fn validate(&self) -> PackValidationReport {
        let mut overlapping_pairs = 0;
        let mut out_of_bounds_islands = 0;

        for (index, island) in self.islands.iter().enumerate() {
            if island.offset.x < 0.0
                || island.offset.y < 0.0
                || island.offset.x + island.size.x > self.atlas_width
                || island.offset.y + island.size.y > self.atlas_height
            {
                out_of_bounds_islands += 1;
            }

            for other in self.islands.iter().skip(index + 1) {
                if islands_overlap(island, other) {
                    overlapping_pairs += 1;
                }
            }
        }

        PackValidationReport {
            packed_islands: self.islands.len(),
            failed_islands: self.failed_islands.len(),
            overlapping_pairs,
            out_of_bounds_islands,
        }
    }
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

#[derive(Debug, Clone, Copy, PartialEq)]
struct FreeRect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

impl FreeRect {
    fn contains(self, other: Self) -> bool {
        other.x >= self.x
            && other.y >= self.y
            && other.x + other.width <= self.x + self.width
            && other.y + other.height <= self.y + self.height
    }
}

pub struct MaxRectsPacker;

impl MaxRectsPacker {
    pub fn pack(islands: &[Island], options: PackingOptions) -> AtlasPack {
        let mut sorted = islands.to_vec();
        sorted.sort_by(|a, b| {
            b.area
                .partial_cmp(&a.area)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b.height
                        .partial_cmp(&a.height)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut free = vec![FreeRect {
            x: 0.0,
            y: 0.0,
            width: options.atlas_width,
            height: options.atlas_height,
        }];
        let mut packed = Vec::new();
        let mut failed = Vec::new();
        let mut packed_area = 0.0;

        for island in sorted {
            let Some(placement) = choose_placement(&free, &island, options) else {
                failed.push(island.id);
                continue;
            };

            let padded_width = placement.width;
            let padded_height = placement.height;
            packed.push(PackedIsland {
                id: island.id,
                offset: Vec2::new(
                    placement.rect.x + options.padding,
                    placement.rect.y + options.padding,
                ),
                size: Vec2::new(
                    padded_width - 2.0 * options.padding,
                    padded_height - 2.0 * options.padding,
                ),
                rotated: placement.rotated,
            });
            packed_area += island.area;

            split_free_rects(
                &mut free,
                FreeRect {
                    x: placement.rect.x,
                    y: placement.rect.y,
                    width: padded_width,
                    height: padded_height,
                },
            );
            prune_free_rects(&mut free);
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

#[derive(Debug, Clone, Copy)]
struct Placement {
    rect: FreeRect,
    width: f64,
    height: f64,
    rotated: bool,
    waste: f64,
    short_side_leftover: f64,
}

fn choose_placement(
    free_rects: &[FreeRect],
    island: &Island,
    options: PackingOptions,
) -> Option<Placement> {
    let padded_width = island.width + 2.0 * options.padding;
    let padded_height = island.height + 2.0 * options.padding;
    let mut best = None;

    for &rect in free_rects {
        best = better_placement(
            best,
            candidate_placement(rect, padded_width, padded_height, false),
        );
        if options.allow_rotate_90 && (island.width - island.height).abs() > f64::EPSILON {
            best = better_placement(
                best,
                candidate_placement(rect, padded_height, padded_width, true),
            );
        }
    }

    best
}

fn candidate_placement(
    rect: FreeRect,
    width: f64,
    height: f64,
    rotated: bool,
) -> Option<Placement> {
    if width > rect.width || height > rect.height {
        return None;
    }
    Some(Placement {
        rect,
        width,
        height,
        rotated,
        waste: rect.width * rect.height - width * height,
        short_side_leftover: (rect.width - width).min(rect.height - height),
    })
}

fn better_placement(current: Option<Placement>, candidate: Option<Placement>) -> Option<Placement> {
    match (current, candidate) {
        (None, candidate) => candidate,
        (Some(current), None) => Some(current),
        (Some(current), Some(candidate)) => {
            let candidate_key = (
                ordered_float(candidate.waste),
                ordered_float(candidate.short_side_leftover),
                ordered_float(candidate.rect.y),
                ordered_float(candidate.rect.x),
            );
            let current_key = (
                ordered_float(current.waste),
                ordered_float(current.short_side_leftover),
                ordered_float(current.rect.y),
                ordered_float(current.rect.x),
            );
            if candidate_key < current_key {
                Some(candidate)
            } else {
                Some(current)
            }
        }
    }
}

fn split_free_rects(free: &mut Vec<FreeRect>, used: FreeRect) {
    let mut next = Vec::new();
    for rect in free.drain(..) {
        if !rects_overlap(rect, used) {
            next.push(rect);
            continue;
        }

        let rect_right = rect.x + rect.width;
        let rect_top = rect.y + rect.height;
        let used_right = used.x + used.width;
        let used_top = used.y + used.height;

        if used.x > rect.x {
            push_free_rect(
                &mut next,
                FreeRect {
                    x: rect.x,
                    y: rect.y,
                    width: used.x - rect.x,
                    height: rect.height,
                },
            );
        }
        if used_right < rect_right {
            push_free_rect(
                &mut next,
                FreeRect {
                    x: used_right,
                    y: rect.y,
                    width: rect_right - used_right,
                    height: rect.height,
                },
            );
        }
        if used.y > rect.y {
            push_free_rect(
                &mut next,
                FreeRect {
                    x: rect.x,
                    y: rect.y,
                    width: rect.width,
                    height: used.y - rect.y,
                },
            );
        }
        if used_top < rect_top {
            push_free_rect(
                &mut next,
                FreeRect {
                    x: rect.x,
                    y: used_top,
                    width: rect.width,
                    height: rect_top - used_top,
                },
            );
        }
    }
    *free = next;
}

fn push_free_rect(free: &mut Vec<FreeRect>, rect: FreeRect) {
    if rect.width > f64::EPSILON && rect.height > f64::EPSILON {
        free.push(rect);
    }
}

fn prune_free_rects(free: &mut Vec<FreeRect>) {
    let mut keep = vec![true; free.len()];
    for i in 0..free.len() {
        if !keep[i] {
            continue;
        }
        for j in 0..free.len() {
            if i != j && keep[j] && free[j].contains(free[i]) {
                keep[i] = false;
                break;
            }
        }
    }

    let mut pruned = Vec::new();
    for (index, rect) in free.iter().copied().enumerate() {
        if keep[index] {
            pruned.push(rect);
        }
    }
    *free = pruned;
}

fn rects_overlap(a: FreeRect, b: FreeRect) -> bool {
    a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y
}

fn ordered_float(value: f64) -> u64 {
    value.max(0.0).to_bits()
}

fn islands_overlap(a: &PackedIsland, b: &PackedIsland) -> bool {
    let a_min_x = a.offset.x;
    let a_min_y = a.offset.y;
    let a_max_x = a.offset.x + a.size.x;
    let a_max_y = a.offset.y + a.size.y;
    let b_min_x = b.offset.x;
    let b_min_y = b.offset.y;
    let b_max_x = b.offset.x + b.size.x;
    let b_max_y = b.offset.y + b.size.y;

    a_min_x < b_max_x && a_max_x > b_min_x && a_min_y < b_max_y && a_max_y > b_min_y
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
        assert!(pack.validate().is_valid());
    }

    #[test]
    fn detects_packed_overlap() {
        let pack = AtlasPack {
            islands: vec![
                PackedIsland {
                    id: 0,
                    offset: Vec2::new(0.0, 0.0),
                    size: Vec2::new(0.5, 0.5),
                    rotated: false,
                },
                PackedIsland {
                    id: 1,
                    offset: Vec2::new(0.25, 0.25),
                    size: Vec2::new(0.5, 0.5),
                    rotated: false,
                },
            ],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 0.5,
        };

        let validation = pack.validate();
        assert_eq!(validation.overlapping_pairs, 1);
        assert!(!validation.is_valid());
    }

    #[test]
    fn max_rects_packs_and_validates_islands() {
        let islands = vec![
            Island::new(0, 0.45, 0.45),
            Island::new(1, 0.30, 0.20),
            Island::new(2, 0.20, 0.30),
            Island::new(3, 0.15, 0.15),
        ];
        let pack = MaxRectsPacker::pack(
            &islands,
            PackingOptions {
                padding: 0.01,
                ..PackingOptions::default()
            },
        );
        assert_eq!(pack.islands.len(), islands.len());
        assert!(pack.failed_islands.is_empty());
        assert!(pack.validate().is_valid());
    }

    #[test]
    fn max_rects_uses_rotation_when_needed() {
        let islands = vec![Island::new(0, 0.7, 0.3)];
        let pack = MaxRectsPacker::pack(
            &islands,
            PackingOptions {
                atlas_width: 0.35,
                atlas_height: 0.75,
                padding: 0.0,
                allow_rotate_90: true,
            },
        );
        assert_eq!(pack.islands.len(), 1);
        assert!(pack.islands[0].rotated);
        assert!(pack.validate().is_valid());
    }
}
