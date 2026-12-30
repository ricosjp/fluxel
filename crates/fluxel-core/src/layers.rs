//! Expand refinement flags and space level changes on the logical octree grid.
use crate::{Forest, ForestError};
use fluxel_sfc::{Key, LogicalCell};
use std::collections::HashSet;

impl Forest {
    /// Grow a split mask by `layers` steps through same-level leaves, including
    /// edges, corners and periodic neighbours. Each step starts only from the
    /// preceding layer. Returns InvalidFlags for a mask of the wrong length.
    pub fn expand_refinement_flags(
        &self,
        flags: &mut [bool],
        layers: usize,
    ) -> Result<(), ForestError> {
        if flags.len() != self.num_cells() {
            return Err(ForestError::InvalidFlags);
        }
        if layers == 0 {
            return Ok(());
        }
        let mut frontier: Vec<_> = flags
            .iter()
            .enumerate()
            .filter_map(|(id, &flag)| flag.then_some(id))
            .collect();
        let mut next = Vec::new();
        for _ in 0..layers {
            for id in frontier.drain(..) {
                self.visit_offsets(self.keys[id], &[-1, 0, 1], |key| {
                    if let Ok(index) = self.keys.binary_search(&key) {
                        if !flags[index] {
                            flags[index] = true;
                            next.push(index);
                        }
                    }
                });
            }
            if next.is_empty() {
                break;
            }
            std::mem::swap(&mut frontier, &mut next);
        }
        Ok(())
    }

    /// Called on a complete forest. A split at level L represents a whole L-cell
    /// covered by finer leaves. Its buffer must be covered by leaves of level
    /// at least L, so mark the corresponding L-1 parents for splitting.
    pub(crate) fn add_transition_layers(&mut self, width: usize) -> Result<(), ForestError> {
        let depth = self.keys.iter().map(Key::level).max().unwrap_or(0);
        if self.keys.iter().all(|key| key.level() + 1 >= depth) {
            return Ok(());
        }

        // Immediate parents suffice. The descending pass propagates both the
        // original splits and any new ones through all their ancestors.
        let mut splits = vec![HashSet::new(); depth as usize];
        for parent in self.keys.iter().filter_map(Key::parent) {
            splits[parent.level() as usize].insert(parent);
        }

        // Each distinct split adds seven leaves. Bound the search even when a
        // very large width is requested with a small cell limit.
        let roots = self.base_res.into_iter().product::<u32>();
        let budget = (self.max_cells - roots as usize) / 7;
        let mut remaining = budget;
        for level in (0..splits.len()).rev() {
            if splits[level].len() > remaining {
                return Err(ForestError::CellLimit {
                    limit: self.max_cells,
                });
            }
            remaining -= splits[level].len();
            if level > 0 {
                let mut parents = self.buffer_parents(&splits[level], width, remaining)?;
                parents.extend(splits[level - 1].drain());
                splits[level - 1] = parents;
            }
        }

        let count = roots as usize + 7 * (budget - remaining);
        if count > self.num_cells() {
            // Emit in Morton order once, even if a coarse leaf needs several splits.
            let mut leaves = Vec::with_capacity(count);
            for tree in 0..roots {
                append_leaves(Key::root(tree), &splits, &mut leaves);
            }
            debug_assert_eq!(leaves.len(), count);
            self.keys = leaves;
        }
        Ok(())
    }

    fn buffer_parents(
        &self,
        cells: &HashSet<Key>,
        width: usize,
        budget: usize,
    ) -> Result<HashSet<Key>, ForestError> {
        // Two steps on the child grid equal one step on the parent grid.
        // For an odd width first include the parents reached by one child
        // step. The eight corners include every such parent, including our own.
        let mut parents = HashSet::new();
        let limit = ForestError::CellLimit {
            limit: self.max_cells,
        };
        for &cell in cells {
            if width.is_multiple_of(2) {
                parents.insert(cell.parent().unwrap());
            } else {
                self.visit_offsets(cell, &[-1, 1], |key| {
                    parents.insert(key.parent().unwrap());
                });
            }
            if parents.len() > budget {
                return Err(limit);
            }
        }

        // Expand only the newly reached parent cells. Stop when the domain
        // is exhausted, including when periodic paths return to earlier cells.
        let mut frontier: Vec<_> = parents.iter().copied().collect();
        for _ in 0..width / 2 {
            let mut next = Vec::new();
            for cell in frontier {
                self.visit_offsets(cell, &[-1, 0, 1], |neighbour| {
                    if parents.insert(neighbour) {
                        next.push(neighbour);
                    }
                });
                if parents.len() > budget {
                    return Err(limit);
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
        }
        Ok(parents)
    }

    /// Visit logical cells at the same level even where the forest is coarser.
    fn visit_offsets(&self, key: Key, offsets: &[i64], mut visit: impl FnMut(Key)) {
        let cell = key.to_logical();
        let size = cell.size() as i64;
        for &dx in offsets {
            for &dy in offsets {
                for &dz in offsets {
                    if let Some((tree, x, y, z)) = self.resolve_coord(
                        cell.tree_id,
                        i64::from(cell.x) + dx * size,
                        i64::from(cell.y) + dy * size,
                        i64::from(cell.z) + dz * size,
                    ) {
                        let neighbour = LogicalCell::new(tree, x, y, z, cell.level);
                        visit(Key::from_logical(&neighbour));
                    }
                }
            }
        }
    }
}

fn append_leaves(key: Key, splits: &[HashSet<Key>], leaves: &mut Vec<Key>) {
    if splits
        .get(key.level() as usize)
        .is_some_and(|level| level.contains(&key))
    {
        for child in key.children() {
            append_leaves(child, splits, leaves);
        }
    } else {
        leaves.push(key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_flags_crosses_periodic_edges_and_corners_one_step_at_a_time() {
        let mut forest = Forest::with_periodic_axes([6; 3], [true, false, true]).unwrap();
        forest.populate_root_cells();
        let mut flags = vec![false; forest.num_cells()];
        flags[0] = true;
        forest.expand_refinement_flags(&mut flags, 2).unwrap();
        for (id, flag) in flags.iter().enumerate() {
            let [x, y, z] = [id % 6, (id / 6) % 6, id / 36];
            assert_eq!(*flag, x != 3 && y <= 2 && z != 3);
        }
        forest
            .expand_refinement_flags(&mut flags, usize::MAX)
            .unwrap();
        assert!(flags.into_iter().all(|flag| flag));
        assert_eq!(
            forest.expand_refinement_flags(&mut [true], 1),
            Err(ForestError::InvalidFlags)
        );
    }

    fn refined_corner(limit: usize) -> Forest {
        let mut forest =
            Forest::with_periodic_cell_limit([6; 3], limit, [true, false, true]).unwrap();
        forest.populate_root_cells();
        for _ in 0..2 {
            let mut flags = vec![false; forest.num_cells()];
            flags[0] = true;
            forest.refine_by_flags(&flags).unwrap();
        }
        forest
    }

    #[test]
    fn layers_cover_edges_and_corners_and_wrap_only_periodic_axes() {
        // The finer region occupies the first level-one cell. Its buffer
        // reaches one root farther on the negative side for odd widths.
        for width in 2..=5 {
            let forest = refined_corner(usize::MAX)
                .into_balanced_with_spacing(width)
                .unwrap()
                .into_forest();
            forest.validate_coverage().unwrap();
            let wraps = |i: usize| i <= width / 2 || i >= 6 - width.div_ceil(2);
            for id in 0..216 {
                let split = wraps(id % 6) && (id / 6) % 6 <= width / 2 && wraps(id / 36);
                let root = Key::root(id as u32);
                assert_eq!(forest.keys().binary_search(&root).is_err(), split);
            }
            assert_eq!(forest.keys().iter().filter(|k| k.level() == 2).count(), 8);
            let again = forest.clone().into_balanced_with_spacing(width).unwrap();
            assert_eq!(again.into_forest().keys(), forest.keys());
        }
    }

    #[test]
    fn large_width_stops_at_domain_or_cell_limit() {
        // All roots split once, plus the one original level-one split.
        let count = 216 * 8 + 7;
        let full = refined_corner(count)
            .into_balanced_with_spacing(usize::MAX)
            .unwrap()
            .into_forest();
        assert_eq!(full.num_cells(), count);
        assert_eq!(
            refined_corner(count - 1)
                .into_balanced_with_spacing(usize::MAX)
                .unwrap_err(),
            ForestError::CellLimit { limit: count - 1 }
        );
    }
}
