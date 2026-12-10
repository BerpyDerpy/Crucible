//! Behavioural tests for the simulation. Each one pins down a property the
//! demo relies on, so tuning can't silently break it.

use crucible::rules::{compute_pressure, natural_amount};
use crucible::*;

/// Box of air with earth walls on every side.
fn sealed_box(w: usize, h: usize) -> Grid {
    let mut g = Grid::new(w, h);
    for x in 0..w {
        g.set(x, 0, Cell::new(Material::Earth));
        g.set(x, h - 1, Cell::new(Material::Earth));
    }
    for y in 0..h {
        g.set(0, y, Cell::new(Material::Earth));
        g.set(w - 1, y, Cell::new(Material::Earth));
    }
    g
}

fn count(g: &Grid, m: Material) -> usize {
    g.cells().iter().filter(|c| c.material == m).count()
}

fn rows_of(g: &Grid, m: Material) -> Vec<usize> {
    let mut out = Vec::new();
    for y in 0..g.height() {
        for x in 0..g.width() {
            if g.get(x, y).material == m {
                out.push(y);
            }
        }
    }
    out
}

#[test]
fn heating_a_gas_raises_its_pressure() {
    let cfg = PhysicsConfig::default();
    let ambient = Cell::new(Material::Air);
    let hot = Cell::new(Material::Air).with_temperature(600.0);
    let cold = Cell::new(Material::Air).with_temperature(200.0);
    assert!(natural_amount(&hot) < 1.0, "hot gas should hold less at equilibrium pressure");
    assert!(compute_pressure(&hot, &cfg) > compute_pressure(&ambient, &cfg));
    assert!(compute_pressure(&cold, &cfg) < compute_pressure(&ambient, &cfg));
}

#[test]
fn water_falls_and_settles_on_the_floor() {
    let mut g = sealed_box(20, 30);
    for y in 3..7 {
        for x in 8..12 {
            g.set(x, y, Cell::new(Material::Water));
        }
    }
    let before = count(&g, Material::Water);
    g.run(200);
    assert_eq!(count(&g, Material::Water), before, "movement must not create or destroy water");
    let floor = g.height() - 2;
    for y in rows_of(&g, Material::Water) {
        assert!(y >= floor - 1, "water should have settled at the bottom, found some at row {y}");
    }
}

#[test]
fn a_resting_puddle_stays_still() {
    let mut g = sealed_box(30, 10);
    let floor = g.height() - 2;
    for x in 10..18 {
        g.set(x, floor, Cell::new(Material::Water));
    }
    g.run(50);
    let snapshot: Vec<Material> = g.cells().iter().map(|c| c.material).collect();
    g.run(50);
    let now: Vec<Material> = g.cells().iter().map(|c| c.material).collect();
    assert_eq!(snapshot, now, "a flat puddle on a flat floor should not shimmer");
}

#[test]
fn hot_air_rises() {
    let mut g = sealed_box(21, 40);
    let start_y = 35;
    for x in 8..13 {
        let mut c = Cell::new(Material::Air);
        c.temperature = 900.0;
        g.set(x, start_y, c);
    }
    g.run(15);
    // Track the rising parcel itself: the hottest interior cell. (A
    // temperature-weighted centroid lags badly because the parcel leaves a
    // warm trail as it conducts heat into the air it passes through.)
    let mut hottest = (0.0f32, 0usize);
    for y in 1..g.height() - 1 {
        for x in 1..g.width() - 1 {
            let t = g.get(x, y).temperature;
            if t > hottest.0 {
                hottest = (t, y);
            }
        }
    }
    assert!(hottest.1 + 10 < start_y, "hot parcel should have risen 10+ rows from {start_y}, it is at row {}", hottest.1);
}

#[test]
fn movement_conserves_every_material() {
    let mut g = sealed_box(32, 32);
    for y in 1..31 {
        for x in 1..31 {
            let m = match (x * 7 + y * 13) % 5 {
                0 => Material::Water,
                1 => Material::Steam,
                _ => Material::Air,
            };
            // Steam held above boiling so no phase changes muddy the count.
            let t = if m == Material::Steam { 450.0 } else { 300.0 };
            g.set(x, y, Cell::new(m).with_temperature(t));
        }
    }
    g.config.temp_diffusion_rate = 0.0;
    let before: Vec<usize> = [Material::Water, Material::Steam, Material::Air, Material::Earth]
        .iter()
        .map(|&m| count(&g, m))
        .collect();
    g.run(300);
    let after: Vec<usize> = [Material::Water, Material::Steam, Material::Air, Material::Earth]
        .iter()
        .map(|&m| count(&g, m))
        .collect();
    assert_eq!(before, after);
}

#[test]
fn steam_bubbles_up_through_water() {
    let mut g = sealed_box(10, 20);
    for y in 5..19 {
        for x in 1..9 {
            g.set(x, y, Cell::new(Material::Water));
        }
    }
    g.set(4, 18, Cell::new(Material::Steam).with_temperature(500.0));
    // Buoyancy only: with conduction on, the bubble would (correctly)
    // condense in the cold water before it surfaced.
    g.config.temp_diffusion_rate = 0.0;
    g.run(30);
    let steam_rows = rows_of(&g, Material::Steam);
    assert_eq!(steam_rows.len(), 1);
    assert!(steam_rows[0] < 5, "steam should have surfaced, it is at row {}", steam_rows[0]);
}

#[test]
fn boiling_releases_a_pressure_spike() {
    let mut g = sealed_box(12, 12);
    g.config.movement = false;
    g.set(6, 6, Cell::new(Material::Water).with_temperature(372.0));
    let mut peak = 0.0f32;
    for _ in 0..100 {
        g.get_mut(6, 6).temperature += 20.0;
        g.tick();
        peak = peak.max(g.get(6, 6).pressure);
        if g.get(6, 6).material == Material::Steam {
            break;
        }
    }
    g.tick();
    peak = peak.max(g.get(6, 6).pressure);
    assert_eq!(g.get(6, 6).material, Material::Steam);
    assert!(peak > 1_000_000.0, "flash boiling should spike well above ambient, peak was {peak:.0} Pa");
}

#[test]
fn boiling_and_condensing_round_trips_mass() {
    let cfg = PhysicsConfig::default();
    let mut c = Cell::new(Material::Water);
    c.amount = 0.8;
    c.temperature = cfg.water_boil_temp + cfg.water_latent_heat + 1.0;
    assert_eq!(rules::resolve_phase(&mut c, &cfg), Some(Material::Steam));
    c.material = Material::Steam;
    c.temperature = cfg.water_boil_temp - cfg.water_latent_heat - 1.0;
    assert_eq!(rules::resolve_phase(&mut c, &cfg), Some(Material::Water));
    assert!((c.amount - 0.8).abs() < 1e-5, "amount should survive a boil/condense cycle, got {}", c.amount);
}

#[test]
fn frost_freezes_water_into_ice() {
    let mut g = sealed_box(12, 8);
    let floor = g.height() - 2;
    for x in 3..9 {
        g.set(x, floor, Cell::new(Material::Water));
    }
    for _ in 0..60 {
        cast(&mut g, Spell::Frost, 6.0, floor as f32 + 0.5, 3.0);
        g.tick();
    }
    assert!(count(&g, Material::Ice) >= 4, "frost should freeze the puddle, got {} ice", count(&g, Material::Ice));
}

#[test]
fn conjuring_never_overwrites_matter() {
    let mut g = sealed_box(10, 10);
    g.set(5, 5, Cell::new(Material::Water));
    cast(&mut g, Spell::Stone, 5.5, 5.5, 3.0);
    assert_eq!(g.get(5, 5).material, Material::Water);
    assert_eq!(g.get(0, 5).material, Material::Earth);
    assert_eq!(g.get(4, 4).material, Material::Earth, "open air in range should become stone");
}

// --- player ---------------------------------------------------------------

const LEVEL_W: usize = 40;
const LEVEL_H: usize = 80;
const FEET_ROW: usize = LEVEL_H - 3;

fn flat_level() -> (Grid, Entity) {
    let mut g = Grid::new(LEVEL_W, LEVEL_H);
    for x in 0..LEVEL_W {
        for y in LEVEL_H - 2..LEVEL_H {
            g.set(x, y, Cell::new(Material::Earth));
        }
    }
    let player = Entity::new(Vec2::new(18.0, (LEVEL_H - 2) as f32 - 4.0), Vec2::new(3.0, 4.0), 4.0);
    (g, player)
}

/// Runs the level for `ticks`, calling `act` each tick before physics, and
/// returns the highest the player got above where they started.
fn max_height(
    g: &mut Grid,
    player: &mut Entity,
    ticks: usize,
    mut act: impl FnMut(usize, &mut Grid, &mut Entity),
) -> f32 {
    let y0 = player.position.y;
    let mut best = 0.0f32;
    for t in 0..ticks {
        act(t, g, player);
        let cfg = g.config;
        g.tick();
        step_entity(player, g, &cfg);
        best = best.max(y0 - player.position.y);
    }
    best
}

#[test]
fn player_stands_on_the_ground() {
    let (mut g, mut p) = flat_level();
    max_height(&mut g, &mut p, 60, |_, _, _| {});
    assert!(is_grounded(&p, &g, &g.config));
    assert!((p.max().y - (LEVEL_H - 2) as f32).abs() < 1e-3);
}

#[test]
fn player_walks() {
    let (mut g, mut p) = flat_level();
    let x0 = p.position.x;
    let pc = PlayerConfig::default();
    max_height(&mut g, &mut p, 30, |_, g, p| {
        let cfg = g.config;
        apply_input(p, PlayerInput { move_x: 1.0, jump: false }, g, &cfg, &pc);
    });
    assert!(p.position.x > x0 + 5.0, "player should have walked right, moved {:.2}", p.position.x - x0);
}

fn normal_jump_height() -> f32 {
    let (mut g, mut p) = flat_level();
    let pc = PlayerConfig::default();
    max_height(&mut g, &mut p, 120, |t, g, p| {
        let cfg = g.config;
        apply_input(p, PlayerInput { move_x: 0.0, jump: t == 5 }, g, &cfg, &pc);
    })
}

fn heat_at_feet(with_puddle: bool) -> f32 {
    let (mut g, mut p) = flat_level();
    if with_puddle {
        for x in 16..24 {
            g.set(x, FEET_ROW, Cell::new(Material::Water));
        }
    }
    max_height(&mut g, &mut p, 200, |t, g, _| {
        if t < 40 {
            cast(g, Spell::Heat, 19.5, FEET_ROW as f32 + 0.5, Spell::Heat.default_radius());
        }
    })
}

#[test]
fn player_can_jump_about_one_and_a_half_body_heights() {
    let h = normal_jump_height();
    assert!((4.0..9.0).contains(&h), "normal jump height {h:.2}");
}

/// Heat doesn't act on air directly, but cooking the stone underfoot makes
/// a real thermal updraft. That's fine as long as it's weaker than simply
/// jumping: the big lift should have to come from boiling water.
#[test]
fn heat_alone_is_weaker_than_a_jump() {
    let h = heat_at_feet(false);
    let normal = normal_jump_height();
    assert!(h < normal, "heating bare ground lifted the player {h:.2} cells, more than a normal jump ({normal:.2})");
}

#[test]
fn steam_jump_launches_far_higher_than_a_normal_jump() {
    let normal = normal_jump_height();
    let steam = heat_at_feet(true);
    assert!(
        steam > normal * 2.5,
        "boiling a puddle at the player's feet should beat a normal jump by a wide margin: steam {steam:.2} vs normal {normal:.2}"
    );
}
