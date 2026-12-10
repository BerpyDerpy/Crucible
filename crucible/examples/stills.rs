//! Renders high-resolution stills of moments from each scene, with no UI,
//! for video reference frames. Usage:
//!   cargo run --release --example stills -- <out_dir>
//! Writes PPM files (convert to PNG with any image tool).

use crucible::levels::Scene;
use crucible::render::{RenderOptions, Renderer};
use crucible::*;
use std::io::Write;

/// Output pixels per cell. A 96×54-cell view is 1152×648 at 12.
const SCALE: usize = 12;

fn save(r: &Renderer, path: &str) {
    let (w, h) = r.size();
    let mut f = std::fs::File::create(path).unwrap();
    write!(f, "P6\n{w} {h}\n255\n").unwrap();
    let rgb: Vec<u8> = r.pixels.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
    f.write_all(&rgb).unwrap();
}

/// Runs `scene` for `ticks`, calling `act` before each tick, and saves the
/// view `region` at each tick listed in `shots`. The renderer runs every
/// tick so shock flashes and bloom match what the sandbox shows.
fn film(scene: Scene, ticks: usize, region: (usize, usize, usize, usize), shots: &[(usize, &str)], dir: &str, mut act: impl FnMut(usize, &mut Grid)) {
    let mut level = scene.build();
    let mut r = Renderer::new();
    for tick in 1..=ticks {
        act(tick, &mut level.grid);
        level.grid.tick();
        let opts = RenderOptions { time: tick as f32 / 60.0, scale: SCALE, region: Some(region), ..Default::default() };
        r.render(&level.grid, &opts);
        if let Some((_, name)) = shots.iter().find(|(t, _)| *t == tick) {
            save(&r, &format!("{dir}/{name}.ppm"));
        }
    }
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".into());

    // Steam Trial at rest: the pool, the ledge and the ice wall.
    film(Scene::SteamTrial, 60, (70, 80, 166, 134), &[(60, "trial")], &dir, |_, _| {});

    // A boil on open ground in front of the ledge: water, then heat.
    let (bx, by) = (84.0, 121.5);
    film(Scene::SteamTrial, 140, (52, 74, 148, 128), &[(90, "boil_a"), (104, "boil_b"), (118, "boil_c")], &dir, |t, g| {
        if t < 3 {
            cast(g, Spell::Water, bx, by, Spell::Water.default_radius());
        } else if (16..100).contains(&t) {
            cast(g, Spell::Heat, bx, by, Spell::Heat.default_radius());
        }
    });

    // Geyser: the eruption through the shaft.
    film(Scene::Geyser, 1300, (72, 44, 168, 98), &[(1200, "geyser")], &dir, |_, _| {});

    // Ice dam: the brazier, the thaw and the flood.
    film(Scene::IceDam, 2100, (40, 30, 136, 84), &[(1500, "dam_a"), (2100, "dam_b")], &dir, |_, _| {});
}
