use crate::mesh::Vec2;

#[derive(Debug, Clone, PartialEq)]
pub struct Island {
    pub id: usize,
    pub width: f64,
    pub height: f64,
    pub area: f64,
    pub outline: Option<Vec<Vec2>>,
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
            outline: None,
            material_id: None,
        }
    }

    pub fn from_polygon(id: usize, outline: &[Vec2]) -> Option<Self> {
        let bounds = PolygonBounds::from_outline(outline)?;
        let mut island = Self::new(id, bounds.width(), bounds.height());
        island.area = polygon_area(outline).unwrap_or(island.area);
        island.outline = Some(outline.to_vec());
        Some(island)
    }

    pub fn with_texel_density(
        mut self,
        source_area: f64,
        texel_density: f64,
        atlas_resolution: f64,
    ) -> Self {
        if source_area > 0.0 && texel_density > 0.0 && atlas_resolution > 0.0 {
            let uv_area =
                source_area * texel_density * texel_density / (atlas_resolution * atlas_resolution);
            let scale = (uv_area / self.area.max(1.0e-12)).sqrt();
            self.width *= scale;
            self.height *= scale;
            self.area = self.width * self.height;
        }
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolygonBounds {
    pub min: Vec2,
    pub max: Vec2,
}

impl PolygonBounds {
    pub fn from_outline(outline: &[Vec2]) -> Option<Self> {
        if outline.len() < 3 {
            return None;
        }
        let mut min = Vec2::new(f64::INFINITY, f64::INFINITY);
        let mut max = Vec2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &point in outline {
            if !point.x.is_finite() || !point.y.is_finite() {
                return None;
            }
            min = min.min(point);
            max = max.max(point);
        }
        (max.x > min.x && max.y > min.y).then_some(Self { min, max })
    }

    pub fn width(self) -> f64 {
        self.max.x - self.min.x
    }

    pub fn height(self) -> f64 {
        self.max.y - self.min.y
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UdimOptions {
    pub tiles_u: usize,
    pub tiles_v: usize,
    pub tile_width: f64,
    pub tile_height: f64,
    pub padding: f64,
    pub allow_rotate_90: bool,
}

impl Default for UdimOptions {
    fn default() -> Self {
        Self {
            tiles_u: 1,
            tiles_v: 1,
            tile_width: 1.0,
            tile_height: 1.0,
            padding: 0.002,
            allow_rotate_90: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UdimTilePack {
    pub udim: u32,
    pub tile_u: usize,
    pub tile_v: usize,
    pub pack: AtlasPack,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UdimAtlasPack {
    pub tiles: Vec<UdimTilePack>,
    pub failed_islands: Vec<usize>,
    pub occupancy: f64,
}

impl UdimAtlasPack {
    pub fn to_atlas_pack(
        &self,
        tile_width: f64,
        tile_height: f64,
        tiles_u: usize,
        tiles_v: usize,
    ) -> AtlasPack {
        let mut islands = Vec::new();
        for tile in &self.tiles {
            let tile_offset = Vec2::new(
                tile.tile_u as f64 * tile_width,
                tile.tile_v as f64 * tile_height,
            );
            islands.extend(tile.pack.islands.iter().map(|island| PackedIsland {
                id: island.id,
                offset: Vec2::new(
                    island.offset.x + tile_offset.x,
                    island.offset.y + tile_offset.y,
                ),
                size: island.size,
                rotated: island.rotated,
            }));
        }

        AtlasPack {
            islands,
            failed_islands: self.failed_islands.clone(),
            atlas_width: tile_width * tiles_u.max(1) as f64,
            atlas_height: tile_height * tiles_v.max(1) as f64,
            occupancy: self.occupancy,
        }
    }

    pub fn to_json(&self) -> String {
        let tiles = self
            .tiles
            .iter()
            .map(|tile| {
                format!(
                    concat!(
                        "{{",
                        "\"udim\":{},",
                        "\"tile_u\":{},",
                        "\"tile_v\":{},",
                        "\"packed_islands\":{},",
                        "\"failed_islands\":{},",
                        "\"occupancy\":{}",
                        "}}"
                    ),
                    tile.udim,
                    tile.tile_u,
                    tile.tile_v,
                    tile.pack.islands.len(),
                    tile.pack.failed_islands.len(),
                    tile.pack.occupancy
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        format!(
            concat!(
                "{{",
                "\"tiles\":[{}],",
                "\"failed_islands\":[{}],",
                "\"occupancy\":{}",
                "}}"
            ),
            tiles,
            self.failed_islands
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
            self.occupancy
        )
    }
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
        self.validate_with_source_islands(&[])
    }

    pub fn validate_with_source_islands(&self, source_islands: &[Island]) -> PackValidationReport {
        let mut overlapping_pairs = 0;
        let mut out_of_bounds_islands = 0;
        let source_by_id = source_islands
            .iter()
            .map(|island| (island.id, island))
            .collect::<std::collections::HashMap<_, _>>();

        for (index, island) in self.islands.iter().enumerate() {
            if island.offset.x < 0.0
                || island.offset.y < 0.0
                || island.offset.x + island.size.x > self.atlas_width
                || island.offset.y + island.size.y > self.atlas_height
            {
                out_of_bounds_islands += 1;
            }

            for other in self.islands.iter().skip(index + 1) {
                let source = source_by_id.get(&island.id).copied();
                let other_source = source_by_id.get(&other.id).copied();
                if islands_overlap_with_sources(island, source, other, other_source) {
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

    pub fn pack_udim(islands: &[Island], options: UdimOptions) -> UdimAtlasPack {
        let mut remaining = islands.to_vec();
        let mut tiles = Vec::new();
        let mut total_packed_area = 0.0;
        let tile_count = options.tiles_u.saturating_mul(options.tiles_v).max(1);

        for tile_index in 0..tile_count {
            if remaining.is_empty() {
                break;
            }
            let tile_u = tile_index % options.tiles_u.max(1);
            let tile_v = tile_index / options.tiles_u.max(1);
            let mut pack = Self::pack(
                &remaining,
                PackingOptions {
                    atlas_width: options.tile_width,
                    atlas_height: options.tile_height,
                    padding: options.padding,
                    allow_rotate_90: options.allow_rotate_90,
                },
            );
            if pack.islands.is_empty() {
                continue;
            }
            let packed_ids = pack
                .islands
                .iter()
                .map(|island| island.id)
                .collect::<std::collections::HashSet<_>>();
            total_packed_area += remaining
                .iter()
                .filter(|island| packed_ids.contains(&island.id))
                .map(|island| island.area)
                .sum::<f64>();
            remaining.retain(|island| !packed_ids.contains(&island.id));
            pack.failed_islands.clear();
            tiles.push(UdimTilePack {
                udim: 1001 + tile_u as u32 + 10 * tile_v as u32,
                tile_u,
                tile_v,
                pack,
            });
        }

        let atlas_area = options.tile_width * options.tile_height * tile_count as f64;
        UdimAtlasPack {
            tiles,
            failed_islands: remaining.into_iter().map(|island| island.id).collect(),
            occupancy: if atlas_area > 0.0 {
                total_packed_area / atlas_area
            } else {
                0.0
            },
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

fn polygon_area(outline: &[Vec2]) -> Option<f64> {
    if outline.len() < 3 {
        return None;
    }
    let mut twice_area = 0.0;
    for index in 0..outline.len() {
        let a = outline[index];
        let b = outline[(index + 1) % outline.len()];
        if !a.x.is_finite() || !a.y.is_finite() || !b.x.is_finite() || !b.y.is_finite() {
            return None;
        }
        twice_area += a.x * b.y - b.x * a.y;
    }
    let area = 0.5 * twice_area.abs();
    (area > f64::EPSILON).then_some(area)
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

fn islands_overlap_with_sources(
    a: &PackedIsland,
    source_a: Option<&Island>,
    b: &PackedIsland,
    source_b: Option<&Island>,
) -> bool {
    if !islands_overlap(a, b) {
        return false;
    }

    let Some(poly_a) = source_a.and_then(|source| packed_outline(source, a)) else {
        return true;
    };
    let Some(poly_b) = source_b.and_then(|source| packed_outline(source, b)) else {
        return true;
    };
    polygons_overlap_area(&poly_a, &poly_b)
}

fn packed_outline(source: &Island, packed: &PackedIsland) -> Option<Vec<Vec2>> {
    let outline = source.outline.as_ref()?;
    let bounds = PolygonBounds::from_outline(outline)?;
    let width = bounds.width();
    let height = bounds.height();
    if width <= f64::EPSILON || height <= f64::EPSILON {
        return None;
    }

    Some(
        outline
            .iter()
            .map(|point| {
                let local = Vec2::new(point.x - bounds.min.x, point.y - bounds.min.y);
                let normalized = Vec2::new(local.x / width, local.y / height);
                if packed.rotated {
                    Vec2::new(
                        packed.offset.x + normalized.y * packed.size.x,
                        packed.offset.y + (1.0 - normalized.x) * packed.size.y,
                    )
                } else {
                    Vec2::new(
                        packed.offset.x + normalized.x * packed.size.x,
                        packed.offset.y + normalized.y * packed.size.y,
                    )
                }
            })
            .collect(),
    )
}

fn polygons_overlap_area(a: &[Vec2], b: &[Vec2]) -> bool {
    if a.len() < 3 || b.len() < 3 {
        return false;
    }

    for index_a in 0..a.len() {
        let a0 = a[index_a];
        let a1 = a[(index_a + 1) % a.len()];
        for index_b in 0..b.len() {
            let b0 = b[index_b];
            let b1 = b[(index_b + 1) % b.len()];
            if segments_cross_properly(a0, a1, b0, b1) {
                return true;
            }
        }
    }

    polygon_centroid(a).is_some_and(|point| point_in_polygon_strict(point, b))
        || polygon_centroid(b).is_some_and(|point| point_in_polygon_strict(point, a))
        || a.iter().any(|&point| point_in_polygon_strict(point, b))
        || b.iter().any(|&point| point_in_polygon_strict(point, a))
}

fn polygon_centroid(poly: &[Vec2]) -> Option<Vec2> {
    let mut twice_area = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for index in 0..poly.len() {
        let a = poly[index];
        let b = poly[(index + 1) % poly.len()];
        let cross = a.x * b.y - b.x * a.y;
        twice_area += cross;
        cx += (a.x + b.x) * cross;
        cy += (a.y + b.y) * cross;
    }
    if twice_area.abs() <= f64::EPSILON {
        return None;
    }
    Some(Vec2::new(cx / (3.0 * twice_area), cy / (3.0 * twice_area)))
}

fn point_in_polygon_strict(point: Vec2, poly: &[Vec2]) -> bool {
    if point_on_polygon_boundary(point, poly) {
        return false;
    }

    let mut inside = false;
    for index in 0..poly.len() {
        let a = poly[index];
        let b = poly[(index + 1) % poly.len()];
        let crosses = (a.y > point.y) != (b.y > point.y);
        if crosses {
            let x_at_y = (b.x - a.x) * (point.y - a.y) / (b.y - a.y) + a.x;
            if point.x < x_at_y {
                inside = !inside;
            }
        }
    }
    inside
}

fn point_on_polygon_boundary(point: Vec2, poly: &[Vec2]) -> bool {
    poly.iter()
        .zip(poly.iter().cycle().skip(1))
        .take(poly.len())
        .any(|(&a, &b)| point_on_segment(point, a, b))
}

fn point_on_segment(point: Vec2, a: Vec2, b: Vec2) -> bool {
    const EPS: f64 = 1.0e-10;
    let ab = Vec2::new(b.x - a.x, b.y - a.y);
    let ap = Vec2::new(point.x - a.x, point.y - a.y);
    let cross = ab.x * ap.y - ab.y * ap.x;
    if cross.abs() > EPS {
        return false;
    }
    let dot = ap.x * ab.x + ap.y * ab.y;
    dot >= -EPS && dot <= ab.x * ab.x + ab.y * ab.y + EPS
}

fn segments_cross_properly(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> bool {
    const EPS: f64 = 1.0e-10;
    let o1 = orient(a0, a1, b0);
    let o2 = orient(a0, a1, b1);
    let o3 = orient(b0, b1, a0);
    let o4 = orient(b0, b1, a1);

    ((o1 > EPS && o2 < -EPS) || (o1 < -EPS && o2 > EPS))
        && ((o3 > EPS && o4 < -EPS) || (o3 < -EPS && o4 > EPS))
}

fn orient(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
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
    fn builds_island_from_polygon_outline() {
        let outline = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(0.5, 0.0),
            Vec2::new(0.5, 0.25),
            Vec2::new(0.0, 0.25),
        ];
        let island = Island::from_polygon(7, &outline).expect("valid outline");
        assert_eq!(island.id, 7);
        assert_eq!(island.width, 0.5);
        assert_eq!(island.height, 0.25);
        assert_eq!(island.area, 0.125);
        assert_eq!(island.outline.as_ref().map(Vec::len), Some(4));
    }

    #[test]
    fn texel_density_scales_island_area() {
        let island = Island::new(0, 1.0, 1.0).with_texel_density(1.0, 512.0, 1024.0);
        assert!((island.width - 0.5).abs() < 1.0e-12);
        assert!((island.height - 0.5).abs() < 1.0e-12);
        assert!((island.area - 0.25).abs() < 1.0e-12);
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
    fn polygon_validation_allows_overlapping_bounds_without_polygon_overlap() {
        let lower_left = Island::from_polygon(
            0,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
            ],
        )
        .expect("valid polygon");
        let upper_right = Island::from_polygon(
            1,
            &[
                Vec2::new(1.0, 1.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
            ],
        )
        .expect("valid polygon");
        let pack = AtlasPack {
            islands: vec![
                PackedIsland {
                    id: 0,
                    offset: Vec2::new(0.0, 0.0),
                    size: Vec2::new(1.0, 1.0),
                    rotated: false,
                },
                PackedIsland {
                    id: 1,
                    offset: Vec2::new(0.0, 0.0),
                    size: Vec2::new(1.0, 1.0),
                    rotated: false,
                },
            ],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 1.0,
        };

        assert_eq!(pack.validate().overlapping_pairs, 1);
        assert_eq!(
            pack.validate_with_source_islands(&[lower_left, upper_right])
                .overlapping_pairs,
            0
        );
    }

    #[test]
    fn polygon_validation_detects_area_overlap() {
        let a = Island::from_polygon(
            0,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
            ],
        )
        .expect("valid polygon");
        let b = Island::from_polygon(
            1,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, 1.0),
            ],
        )
        .expect("valid polygon");
        let pack = AtlasPack {
            islands: vec![
                PackedIsland {
                    id: 0,
                    offset: Vec2::new(0.0, 0.0),
                    size: Vec2::new(1.0, 1.0),
                    rotated: false,
                },
                PackedIsland {
                    id: 1,
                    offset: Vec2::new(0.25, 0.25),
                    size: Vec2::new(1.0, 1.0),
                    rotated: false,
                },
            ],
            failed_islands: Vec::new(),
            atlas_width: 2.0,
            atlas_height: 2.0,
            occupancy: 1.0,
        };

        assert_eq!(
            pack.validate_with_source_islands(&[a, b]).overlapping_pairs,
            1
        );
    }

    #[test]
    fn polygon_validation_allows_edge_touching() {
        let square_a = Island::from_polygon(
            0,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
        )
        .expect("valid polygon");
        let square_b = Island::from_polygon(
            1,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
        )
        .expect("valid polygon");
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
                    offset: Vec2::new(0.5, 0.0),
                    size: Vec2::new(0.5, 0.5),
                    rotated: false,
                },
            ],
            failed_islands: Vec::new(),
            atlas_width: 1.0,
            atlas_height: 1.0,
            occupancy: 0.5,
        };

        assert_eq!(
            pack.validate_with_source_islands(&[square_a, square_b])
                .overlapping_pairs,
            0
        );
    }

    #[test]
    fn polygon_validation_handles_rotated_outlines() {
        let a = Island::from_polygon(
            0,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 0.2),
                Vec2::new(0.0, 0.2),
            ],
        )
        .expect("valid polygon");
        let b = Island::from_polygon(
            1,
            &[
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 0.2),
                Vec2::new(0.0, 0.2),
            ],
        )
        .expect("valid polygon");
        let pack = AtlasPack {
            islands: vec![
                PackedIsland {
                    id: 0,
                    offset: Vec2::new(0.0, 0.0),
                    size: Vec2::new(0.2, 1.0),
                    rotated: true,
                },
                PackedIsland {
                    id: 1,
                    offset: Vec2::new(0.1, 0.4),
                    size: Vec2::new(1.0, 0.2),
                    rotated: false,
                },
            ],
            failed_islands: Vec::new(),
            atlas_width: 2.0,
            atlas_height: 2.0,
            occupancy: 1.0,
        };

        assert_eq!(
            pack.validate_with_source_islands(&[a, b]).overlapping_pairs,
            1
        );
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

    #[test]
    fn max_rects_spreads_islands_across_udims() {
        let islands = vec![
            Island::new(0, 0.9, 0.9),
            Island::new(1, 0.9, 0.9),
            Island::new(2, 0.9, 0.9),
        ];
        let pack = MaxRectsPacker::pack_udim(
            &islands,
            UdimOptions {
                tiles_u: 2,
                tiles_v: 1,
                tile_width: 1.0,
                tile_height: 1.0,
                padding: 0.0,
                allow_rotate_90: false,
            },
        );
        assert_eq!(pack.tiles.len(), 2);
        assert_eq!(pack.tiles[0].udim, 1001);
        assert_eq!(pack.tiles[1].udim, 1002);
        assert_eq!(pack.tiles[0].pack.failed_islands.len(), 0);
        assert_eq!(pack.failed_islands, vec![2]);
        assert!(pack
            .tiles
            .iter()
            .all(|tile| tile.pack.validate().is_valid()));

        let flattened = pack.to_atlas_pack(1.0, 1.0, 2, 1);
        assert_eq!(flattened.atlas_width, 2.0);
        assert_eq!(flattened.atlas_height, 1.0);
        assert!(flattened
            .islands
            .iter()
            .any(|island| island.offset.x >= 1.0));
        let validation = flattened.validate();
        assert_eq!(validation.overlapping_pairs, 0);
        assert_eq!(validation.out_of_bounds_islands, 0);
        assert_eq!(validation.failed_islands, 1);
    }
}
