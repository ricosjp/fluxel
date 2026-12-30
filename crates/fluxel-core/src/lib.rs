//! Core AMR infrastructure: [`Forest`] and algorithms over a sorted [`fluxel_sfc::Key`] array.
//!
//! The forest stores no explicit parent/child pointers; space-filling-curve order is the single
//! source of truth for fast neighbour queries, point location, and bulk refine/coarsen.

pub mod balance;
mod balanced;
pub use balanced::BalancedForest;
pub mod enums;
pub mod error;
pub use error::{validate_resolution, ForestError};
pub mod forest;
mod layers;
pub mod neighbour;
pub mod query;
pub mod refine;

pub use enums::{Axis, Direction};
pub use forest::Forest;
