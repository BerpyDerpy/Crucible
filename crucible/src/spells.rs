//! Starter skills. Each one is an *elementary* effect on the grid — add a
//! material, add heat, remove heat — and nothing more. Everything
//! interesting (steam jumps, ice bridges, melted walls) is emergent from
//! the physics acting on those effects.

use crate::cell::{Cell, Material};
use crate::grid::Grid;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Spell {
    /// Conjure water into open air.
    Water,
    /// Pour heat into everything in range.
    Heat,
    /// Draw heat out of everything in range.
    Frost,
    /// Raise earth in open air.
    Stone,
    /// Kindle a persistent fire source in open air.
    Fire,
}

impl Spell {
    pub const ALL: [Spell; 5] = [Spell::Water, Spell::Heat, Spell::Frost, Spell::Stone, Spell::Fire];

    /// A sensible default cast radius. Heat is deliberately wide: boiling
    /// a whole puddle at once gives one consistent blast, while heating a
    /// small spot pops cells one at a time and the jump's height and
    /// direction come down to which cell went first.
    pub fn default_radius(self) -> f32 {
        match self {
            Spell::Water => 2.5,
            Spell::Heat => 4.0,
            Spell::Frost => 3.5,
            Spell::Stone => 2.0,
            Spell::Fire => 1.5,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Spell::Water => "Water",
            Spell::Heat => "Heat",
            Spell::Frost => "Frost",
            Spell::Stone => "Stone",
            Spell::Fire => "Fire",
        }
    }
}

/// Kelvin added (or removed) per tick at the centre of a Heat/Frost cast.
/// Falls off linearly to zero at the edge of the radius.
pub const HEAT_PER_TICK: f32 = 30.0;
pub const FROST_PER_TICK: f32 = 30.0;
/// Frost can't push anything below this.
pub const FROST_FLOOR: f32 = 120.0;
/// Heat and Frost act on gases at this fraction of full strength: none.
/// Radiant energy passes through thin gas and is absorbed by the water,
/// stone or ice behind it; the air only warms by conduction from those.
/// Gameplay-wise this keeps "Heat" from being a jump button on its own:
/// the lift has to come from boiling something.
pub const GAS_ABSORPTION: f32 = 0.0;

/// Applies one tick of `spell` centred on (cx, cy) in grid coordinates.
pub fn cast(grid: &mut Grid, spell: Spell, cx: f32, cy: f32, radius: f32) {
    let r = radius.max(0.5);
    let x0 = (cx - r).floor().max(0.0) as i32;
    let y0 = (cy - r).floor().max(0.0) as i32;
    let x1 = ((cx + r).ceil() as i32).min(grid.width() as i32 - 1);
    let y1 = ((cy + r).ceil() as i32).min(grid.height() as i32 - 1);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            let d = (dx * dx + dy * dy).sqrt();
            if d > r {
                continue;
            }
            let falloff = 1.0 - d / (r + 0.5);
            let (ux, uy) = (x as usize, y as usize);
            match spell {
                Spell::Water => conjure(grid, ux, uy, Material::Water, None),
                Spell::Stone => conjure(grid, ux, uy, Material::Earth, None),
                Spell::Fire => conjure(grid, ux, uy, Material::Fire, Some(1400.0)),
                Spell::Heat | Spell::Frost => {}
            }
            let cell = grid.get_mut(ux, uy);
            let absorb = if cell.material.is_gas() { GAS_ABSORPTION } else { 1.0 };
            match spell {
                Spell::Heat => cell.temperature += HEAT_PER_TICK * falloff * absorb,
                Spell::Frost => {
                    cell.temperature =
                        (cell.temperature - FROST_PER_TICK * falloff * absorb).max(FROST_FLOOR.min(cell.temperature));
                }
                _ => {}
            }
        }
    }
}

/// Only open air can be filled; conjuring never overwrites existing matter.
fn conjure(grid: &mut Grid, x: usize, y: usize, material: Material, temperature: Option<f32>) {
    if grid.get(x, y).material != Material::Air {
        return;
    }
    let mut new = Cell::new(material);
    if let Some(t) = temperature {
        new.temperature = t;
    }
    grid.set(x, y, new);
}
