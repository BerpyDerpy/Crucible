//! Renders scenes headlessly to PPM images, for checking the look without a
//! window. Usage: cargo run --release --example snapshot -- <out_dir> [render_scale]
//!
//! Output is always 4 px per cell; `render_scale` (default 4) is the
//! renderer's own resolution, so 1 shows the raw grid for comparison.

use crucible::levels::Scene;
use crucible::render::{RenderOptions, Renderer};
use crucible::*;
use std::io::Write;

const SCALE: usize = 4;

fn render_scale() -> usize {
    std::env::args().nth(2).and_then(|a| a.parse().ok()).unwrap_or(4)
}

/// Renders every tick (the renderer tracks pressure between frames to draw
/// shock flashes) and writes the frame to `path` if one is given.
fn frame(r: &mut Renderer, grid: &Grid, time: f32) -> Vec<[u8; 4]> {
    r.render(grid, &RenderOptions { time, scale: render_scale(), ..Default::default() }).to_vec()
}

fn save(px: &[[u8; 4]], grid: &Grid, player: Option<&Entity>, crop: Option<(usize, usize, usize, usize)>, path: &str) {
    let (gw, gh) = (grid.width(), grid.height());
    let rs = render_scale();
    let (cx, cy, cw, ch) = crop.unwrap_or((0, 0, gw, gh));
    let (w, h) = (cw * SCALE, ch * SCALE);
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (ix, iy) = ((cx * SCALE + x) * rs / SCALE, (cy * SCALE + y) * rs / SCALE);
            let mut c = if ix < gw * rs && iy < gh * rs { px[iy * gw * rs + ix] } else { [0, 0, 0, 255] };
            if let Some(p) = player {
                let (fx, fy) = ((cx as f32) + x as f32 / SCALE as f32, (cy as f32) + y as f32 / SCALE as f32);
                if fx >= p.position.x && fx < p.max().x && fy >= p.position.y && fy < p.max().y {
                    c = [140, 90, 210, 255];
                }
            }
            out[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&c[..3]);
        }
    }
    let mut f = std::fs::File::create(path).unwrap();
    write!(f, "P6\n{w} {h}\n255\n").unwrap();
    f.write_all(&out).unwrap();
}

fn crop_around(p: &Entity, g: &Grid, w: usize, h: usize) -> (usize, usize, usize, usize) {
    let cx = (p.position.x as i32 - w as i32 / 2).clamp(0, (g.width() - w) as i32) as usize;
    let cy = (p.position.y as i32 - (h as i32 * 6 / 10)).clamp(0, (g.height() - h) as i32) as usize;
    (cx, cy, w, h)
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| ".".into());
    let t = |tick: usize| tick as f32 / 60.0;

    // Steam trial: whole world at rest, then a scripted steam jump.
    let mut level = Scene::SteamTrial.build();
    let mut p = Entity::new(level.spawn.unwrap(), Vec2::new(3.0, 4.0), 4.0);
    let pc = PlayerConfig::default();
    let launch = level.ledge_x.start as f32 - 11.0;
    let mut phase: Option<usize> = None;
    let mut r = Renderer::new();
    let mut launched_at: Option<usize> = None;
    for tick in 0..900 {
        let cfg = level.grid.config;
        let grounded = is_grounded(&p, &level.grid, &cfg);
        let mut input = PlayerInput::default();
        if phase.is_none() && (p.position.x < launch || !grounded) {
            let go = p.position.x < launch;
            input = PlayerInput { move_x: if go { 1.0 } else { 0.0 }, jump: go };
        } else {
            let since = tick - *phase.get_or_insert(tick);
            if launched_at.is_none() && p.velocity.y < -0.5 { launched_at = Some(tick); }
            if launched_at.is_some() { input.move_x = 1.0; }
            else if since < 2 { cast(&mut level.grid, Spell::Water, p.position.x + 1.5, p.max().y - 0.5, Spell::Water.default_radius()); }
            else if since >= 14 { cast(&mut level.grid, Spell::Heat, p.position.x + 1.5, p.max().y - 0.5, Spell::Heat.default_radius()); }
        }
        apply_input(&mut p, input, &level.grid, &cfg, &pc);
        level.grid.tick();
        step_entity(&mut p, &level.grid, &cfg);
        let px = frame(&mut r, &level.grid, t(tick));
        if tick == 30 { save(&px, &level.grid, Some(&p), None, &format!("{dir}/trial_world.ppm")); }
        if let Some(l) = launched_at {
            for (k, name) in [(1usize, "a"), (5, "b"), (14, "c")] {
                if tick == l + k {
                    let crop = crop_around(&p, &level.grid, 80, 45);
                    save(&px, &level.grid, Some(&p), Some(crop), &format!("{dir}/trial_jump_{name}.ppm"));
                }
            }
        }
        if phase.is_some() && launched_at.is_none() && tick == phase.unwrap() + 12 {
            let crop = crop_around(&p, &level.grid, 80, 45);
            save(&px, &level.grid, Some(&p), Some(crop), &format!("{dir}/trial_puddle.ppm"));
        }
    }

    // Watch-only scenes at a few moments.
    for (scene, ticks, tag) in [
        (Scene::Geyser, vec![600, 1200, 1800, 2400], "geyser"),
        (Scene::IceDam, vec![300, 900, 1500, 2100, 2700, 3300], "dam"),
    ] {
        let mut level = scene.build();
        let mut r = Renderer::new();
        let last = *ticks.last().unwrap();
        for tick in 1..=last {
            level.grid.tick();
            let px = frame(&mut r, &level.grid, t(tick));
            if ticks.contains(&tick) {
                save(&px, &level.grid, None, None, &format!("{dir}/{tag}_{tick}.ppm"));
            }
        }
    }
}
