//! Proves the built-in levels are beatable the intended way, and not by
//! simply jumping.

use crucible::levels::{Level, steam_trial};
use crucible::*;

const PLAYER_SIZE: Vec2 = Vec2::new(3.0, 4.0);

fn on_ledge(level: &Level, p: &Entity) -> bool {
    let feet = p.max().y;
    let x_mid = (p.position.x + p.size.x * 0.5) as usize;
    (feet - level.ledge_top as f32).abs() < 0.05 && level.ledge_x.contains(&x_mid)
}

/// Simple scripted player. `plan` gets the tick and the player, and returns
/// (input, optional spell cast at the player's feet).
fn play(
    level: &mut Level,
    ticks: usize,
    mut plan: impl FnMut(usize, &Entity, &Grid) -> (PlayerInput, Option<Spell>),
) -> (bool, Entity) {
    let mut p = Entity::new(level.spawn.expect("level has a spawn"), PLAYER_SIZE, 4.0);
    let pc = PlayerConfig::default();
    for t in 0..ticks {
        let (input, spell) = plan(t, &p, &level.grid);
        if let Some(s) = spell {
            let feet = (p.position.x + 1.5, p.max().y - 0.5);
            cast(&mut level.grid, s, feet.0, feet.1, s.default_radius());
        }
        let cfg = level.grid.config;
        apply_input(&mut p, input, &level.grid, &cfg, &pc);
        level.grid.tick();
        step_entity(&mut p, &level.grid, &cfg);
        if on_ledge(level, &p) && is_grounded(&p, &level.grid, &cfg) {
            return (true, p);
        }
    }
    (false, p)
}

/// Walk up to the ledge wall.
fn approach_x(level: &Level) -> f32 {
    level.ledge_x.start as f32 - 6.0
}
/// Where to stop for the steam jump: open floor a few cells short of the
/// ledge. Hugging the wall works against you — the wall reflects the blast
/// and it throws you sideways instead of up.
fn launch_x(level: &Level) -> f32 {
    level.ledge_x.start as f32 - 11.0
}

#[test]
fn player_can_get_out_of_the_pool() {
    let mut level = steam_trial();
    let (_, p) = play(&mut level, 600, |_, _, _| (PlayerInput { move_x: 1.0, jump: true }, None));
    assert!(p.position.x > 60.0, "player should cross the pool, stuck at {:?}", p.position);
}

#[test]
fn ledge_cannot_be_reached_by_jumping() {
    let mut level = steam_trial();
    let stop = approach_x(&level);
    let (won, p) = play(&mut level, 900, |_, p, _| {
        let right = p.position.x < stop || p.velocity.y < 0.0;
        (PlayerInput { move_x: if right { 1.0 } else { 0.0 }, jump: true }, None)
    });
    assert!(!won, "a plain jump should not reach the ledge (ended at {:?})", p.position);
}

#[test]
fn ledge_can_be_reached_with_a_steam_jump() {
    let mut level = steam_trial();
    let launch = launch_x(&level);
    let mut phase_start = None;
    let mut launched = false;
    let (won, p) = play(&mut level, 900, |t, p, g| {
        let grounded = is_grounded(p, g, &g.config);
        // 1. Hop along to the launch spot (hopping, plus swimming if we
        //    land in it, gets us across the pool).
        if phase_start.is_none() && (p.position.x < launch || !grounded) {
            let go = p.position.x < launch;
            return (PlayerInput { move_x: if go { 1.0 } else { 0.0 }, jump: go }, None);
        }
        let since = t - *phase_start.get_or_insert(t);
        // 4. Once the blast has us airborne, hold right: we either clear
        //    the lip or slide up the wall and pop over it.
        launched |= p.velocity.y < -0.5;
        if launched {
            return (PlayerInput { move_x: 1.0, jump: false }, None);
        }
        let idle = PlayerInput::default();
        match since {
            // 2. Conjure a small puddle at our feet and let it settle.
            0..2 => (idle, Some(Spell::Water)),
            2..14 => (idle, None),
            // 3. Boil it.
            _ => (idle, Some(Spell::Heat)),
        }
    });
    assert!(won, "steam jump should put the player on the ledge (ended at {:?})", p.position);
}
