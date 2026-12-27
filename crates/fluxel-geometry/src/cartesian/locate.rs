//! Cartesian point location: world coordinates to a forest cell index.
//!
//! The cylindrical counterpart is [`crate::cylindrical::locate`].

use super::domain::Geometry;
use fluxel_core::Forest;

/// Resolves physical coordinates `[x, y, z]` to the finest cell `global_id` for the current
/// [`Forest`] and [`Geometry`].
/// Uses the half-open physical domain; returns None for nonfinite/outside points
/// or absent cells. The forest and geometry must have matching root resolutions.
/// The returned index is local to the current forest ordering and can change after AMR.
pub fn get_global_id_from_phys(forest: &Forest, geom: &Geometry, p: [f64; 3]) -> Option<usize> {
    let bounds = geom.bounding_box();
    if !bounds.contains(p) {
        return None;
    }
    let [nx, ny, nz] = geom.base_resolution();
    let split = |axis: usize, count: u32| {
        // Derive the tree and its fractional offset from the same coordinate.
        // A separate floating-point remainder can wrap to the opposite child.
        let extent = bounds.max()[axis] - bounds.min()[axis];
        let scaled = (p[axis] - bounds.min()[axis]) / extent * f64::from(count);
        // contains() already excluded the upper face. An interior point can
        // still round up to count, in which case it belongs to the last voxel.
        let tree = (scaled as u32).min(count - 1);
        let local = (scaled - f64::from(tree)) * (1_u64 << fluxel_sfc::MAX_LEVEL) as f64;
        (tree, local.min(f64::from(u32::MAX)) as u32)
    };
    let (tx, lx) = split(0, nx);
    let (ty, ly) = split(1, ny);
    let (tz, lz) = split(2, nz);
    let tree_id = tx + ty * nx + tz * nx * ny;
    let key = forest.find_cell_containing(tree_id, lx, ly, lz)?;
    forest.keys().binary_search(&key).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BoundingBox;

    #[test]
    fn root_boundary_belongs_to_the_first_child_of_the_next_tree() {
        let base = [10, 1, 1];
        let mut forest = Forest::new(base).unwrap();
        forest.populate_root_cells();
        forest.uniform_refinement(1).unwrap();
        let bbox = BoundingBox::new([0.0; 3], [1.0; 3]).unwrap();
        let geom = Geometry::new(bbox, base).unwrap();
        let locate = |x| get_global_id_from_phys(&forest, &geom, [x, 0.25, 0.25]);

        assert_eq!(locate(0.5_f64.next_down()), Some(4 * 8 + 1));
        assert_eq!(locate(0.5), Some(5 * 8));
        assert_eq!(locate(0.5_f64.next_up()), Some(5 * 8));
    }

    #[test]
    fn rounded_upper_edge_stays_in_the_last_child_only_for_interior_points() {
        let base = [1, 3, 1];
        let mut forest = Forest::new(base).unwrap();
        forest.populate_root_cells();
        forest.uniform_refinement(1).unwrap();
        let bbox = BoundingBox::new([0.0; 3], [1.0; 3]).unwrap();
        let geom = Geometry::new(bbox, base).unwrap();
        let locate = |y| get_global_id_from_phys(&forest, &geom, [0.25, y, 0.25]);

        assert_eq!(locate(0.0), Some(0));
        assert_eq!(locate(1.0_f64.next_down()), Some(2 * 8 + 2));
        assert_eq!(locate(1.0), None);
        assert_eq!(locate(1.0_f64.next_up()), None);
    }

    #[test]
    fn maps_interior_point_to_single_root_cell() {
        let mut forest = Forest::new([1, 1, 1]).unwrap();
        forest.populate_root_cells();

        let bbox = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let geom = Geometry::new(bbox, [1, 1, 1]).unwrap();

        assert_eq!(
            get_global_id_from_phys(&forest, &geom, [0.5, 0.5, 0.5]),
            Some(0)
        );
    }

    #[test]
    fn returns_none_outside_bbox() {
        let mut forest = Forest::new([1, 1, 1]).unwrap();
        forest.populate_root_cells();

        let bbox = BoundingBox::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]).unwrap();
        let geom = Geometry::new(bbox, [1, 1, 1]).unwrap();

        assert_eq!(
            get_global_id_from_phys(&forest, &geom, [-0.1, 0.5, 0.5]),
            None
        );
        assert_eq!(
            get_global_id_from_phys(&forest, &geom, [1.1, 0.5, 0.5]),
            None
        );
    }
}
