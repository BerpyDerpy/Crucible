pub mod cell;
pub mod entity;
pub mod grid;
pub mod levels;
pub mod render;
pub mod rules;
pub mod spells;

pub use cell::{Cell, Material, Vec2};
pub use entity::{Entity, PlayerConfig, PlayerInput, apply_input, is_grounded, step as step_entity};
pub use grid::Grid;
pub use rules::{PhysicsConfig, RuleOutput};
pub use spells::{Spell, cast};
