//! Built-in levels, shared by the sandbox and the tests (so a test can prove
//! each level is beatable the way it's meant to be).

use crate::cell::{Cell, Material, Vec2};
use crate::grid::Grid;

pub const WORLD_W: usize = 240;
pub const WORLD_H: usize = 135;

pub struct Level {
    pub name: &'static str,
    pub grid: Grid,
    /// Where the player appears. `None` for scenes meant to be watched.
    pub spawn: Option<Vec2>,
    /// Reaching this point finishes the level.
    pub flag: Option<Vec2>,
    /// The steam-jump ledge: its x span and the row of its top surface.
    /// Used by tests to prove the intended route works.
    pub ledge_x: std::ops::Range<usize>,
    pub ledge_top: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scene {
    SteamTrial,
    Geyser,
    IceDam,
    Empty,
}

impl Scene {
    pub const ALL: [Scene; 4] = [Scene::SteamTrial, Scene::Geyser, Scene::IceDam, Scene::Empty];

    pub fn label(self) -> &'static str {
        match self {
            Scene::SteamTrial => "Steam Trial",
            Scene::Geyser => "Geyser",
            Scene::IceDam => "Ice Dam",
            Scene::Empty => "Empty",
        }
    }

    pub fn build(self) -> Level {
        match self {
            Scene::SteamTrial => steam_trial(),
            Scene::Geyser => geyser(),
            Scene::IceDam => ice_dam(),
            Scene::Empty => empty(),
        }
    }
}

fn fill(g: &mut Grid, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>, make: impl Fn() -> Cell) {
    for y in ys {
        for x in xs.clone() {
            g.set(x, y, make());
        }
    }
}

fn earth() -> Cell {
    Cell::new(Material::Earth)
}
fn water() -> Cell {
    Cell::new(Material::Water)
}
fn air() -> Cell {
    Cell::new(Material::Air)
}
fn fire() -> Cell {
    Cell::new(Material::Fire).with_temperature(1400.0)
}
fn ice() -> Cell {
    Cell::new(Material::Ice).with_temperature(240.0)
}

fn blank(w: usize, h: usize) -> Grid {
    let mut g = Grid::new(w, h);
    // Re-place every cell so each gets its own render seed.
    fill(&mut g, 0..w, 0..h, air);
    g
}

/// A short course, one obstacle per skill combo:
///
/// 1. a shallow pool (hop or swim),
/// 2. a ledge 16 cells up — a normal jump clears ~6, so boil water at your
///    feet and ride the blast,
/// 3. an ice wall — melt it with Heat, or jump it,
/// 4. a chasm over a deep pool — bridge it with Water + Frost or Stone, or
///    fall in and boil your way out,
/// 5. the flag.
pub fn steam_trial() -> Level {
    let (w, h) = (WORLD_W, WORLD_H);
    let mut g = blank(w, h);
    let floor_top = h - 12;
    fill(&mut g, 0..w, floor_top..h, earth);

    // 1. Pool: a shallow basin cut into the floor.
    fill(&mut g, 34..50, floor_top..floor_top + 3, water);

    // 2. Ledge / upper plateau.
    let ledge_x = 96..w;
    let ledge_top = floor_top - 16;
    fill(&mut g, ledge_x.clone(), ledge_top..floor_top, earth);

    // 3. Ice wall on the plateau, 12 tall.
    fill(&mut g, 128..133, ledge_top - 12..ledge_top, ice);

    // 4. Chasm down to a deep pool.
    let chasm = 158..186;
    fill(&mut g, chasm.clone(), ledge_top..h - 2, air);
    fill(&mut g, chasm.clone(), h - 14..h - 2, water);

    // 5. Braziers by the flag: a stone bowl with fire in it.
    for bx in [204, 228] {
        fill(&mut g, bx - 1..bx + 4, ledge_top - 1..ledge_top, earth);
        fill(&mut g, bx - 1..bx, ledge_top - 3..ledge_top - 1, earth);
        fill(&mut g, bx + 3..bx + 4, ledge_top - 3..ledge_top - 1, earth);
        fill(&mut g, bx..bx + 3, ledge_top - 3..ledge_top - 1, fire);
    }

    Level {
        name: "Steam Trial",
        grid: g,
        spawn: Some(Vec2::new(10.0, (floor_top - 4) as f32)),
        flag: Some(Vec2::new(216.0, ledge_top as f32)),
        ledge_x,
        ledge_top,
    }
}

/// A sealed chamber of water over fire, vented to the surface through a
/// shaft plugged with ice. Pressure builds, steam melts the plug, and the
/// chamber erupts.
pub fn geyser() -> Level {
    let (w, h) = (WORLD_W, WORLD_H);
    let mut g = blank(w, h);
    let surface = 80;
    fill(&mut g, 0..w, surface..h, earth);
    // Chamber.
    let (cx, cy) = (90..150, 96..121);
    fill(&mut g, cx.clone(), cy.clone(), air);
    fill(&mut g, cx.clone(), 101..120, water);
    fill(&mut g, 94..146, 120..121, fire);
    // Vent shaft with an ice plug.
    let shaft = 118..122;
    fill(&mut g, shaft.clone(), surface..cy.start, air);
    fill(&mut g, shaft.clone(), 84..89, ice);
    // Surface pools either side, for the eruption to splash into.
    fill(&mut g, 60..84, surface..surface + 3, water);
    fill(&mut g, 156..180, surface..surface + 3, water);
    Level {
        name: "Geyser",
        grid: g,
        spawn: Some(Vec2::new(40.0, (surface - 4) as f32)),
        flag: None,
        ledge_x: 0..0,
        ledge_top: 0,
    }
}

/// A chain reaction: braziers at the foot of an ice dam slowly melt it,
/// the reservoir behind it bursts through and floods down the valley, and
/// the flood hits a fire pit and erupts into steam.
pub fn ice_dam() -> Level {
    let (w, h) = (WORLD_W, WORLD_H);
    let mut g = blank(w, h);
    // Terrain: a high shelf for the reservoir, a valley sloping down to a
    // pit, and rising ground beyond.
    let shelf = 72;
    let valley_floor = 118;
    let ground = |x: usize| -> usize {
        match x {
            0..=83 => shelf,
            84..=150 => shelf + (x - 84) * (valley_floor - shelf) / (150 - 84),
            151..=196 => valley_floor,
            _ => valley_floor - (x - 196) * 2 / 3,
        }
    };
    for x in 0..w {
        fill(&mut g, x..x + 1, ground(x)..h, earth);
    }
    // Reservoir held back by the dam. Meltwater-cold, so the dam doesn't
    // thaw from the inside: the brazier has to do it.
    fill(&mut g, 4..72, 46..shelf, || water().with_temperature(275.0));
    fill(&mut g, 0..4, 40..shelf, earth);
    fill(&mut g, 72..81, 40..shelf, || ice().with_temperature(180.0));
    // A brazier against the foot of the dam.
    fill(&mut g, 81..83, shelf - 8..shelf, fire);
    // Fire pit in the valley.
    fill(&mut g, 156..192, valley_floor..valley_floor + 1, fire);
    Level {
        name: "Ice Dam",
        grid: g,
        spawn: Some(Vec2::new(214.0, (ground(215) - 4) as f32)),
        flag: None,
        ledge_x: 0..0,
        ledge_top: 0,
    }
}

pub fn empty() -> Level {
    let (w, h) = (WORLD_W, WORLD_H);
    let mut g = blank(w, h);
    fill(&mut g, 0..w, h - 8..h, earth);
    Level {
        name: "Empty",
        grid: g,
        spawn: Some(Vec2::new(20.0, (h - 12) as f32)),
        flag: None,
        ledge_x: 0..0,
        ledge_top: 0,
    }
}
