//! The film, shot by shot (see video/script.md). Times are in frames at
//! 60 fps; for shots at normal speed one frame is one simulation tick, so a
//! director's `t` is also the frame number. Cells: Steam Trial's floor top
//! is row 123, the plateau top row 107 (from x 96), the ice wall x 128..133,
//! the chasm x 158..186.

use super::*;

fn idle() -> Control {
    Control::default()
}

fn cast_at(s: Spell, at: Vec2) -> Control {
    Control {
        cast: Some((s, at)),
        ..Default::default()
    }
}

fn lit(s: Spell) -> Control {
    Control {
        lit: Some(s),
        ..Default::default()
    }
}

const fn v(x: f32, y: f32) -> Vec2 {
    Vec2::new(x, y)
}

fn trial(prerun: u32) -> Source {
    Source::Scene {
        scene: Scene::SteamTrial,
        prerun,
        edit: None,
    }
}

pub fn all() -> Vec<Shot> {
    vec![
        // 1. Setup.
        Shot::new("open", Source::Black, (0, 0, 96), 90).fades(90, 0),
        Shot::new("wide", trial(30), (0, 45, 160), 750)
            .player(v(10.0, 119.0), 1.0)
            .direct(|_| idle())
            .card(
                "we're building a magic system with no hard-coded spells.",
                40,
                210,
                Place::Sky,
            )
            .card(
                "your mana affinity decides what concentrated mana turns into.",
                280,
                210,
                Place::Sky,
            )
            .card(
                "this is the first working version of the simulation.",
                520,
                200,
                Place::Sky,
            )
            .fades(24, 12),
        // 2. Fire and ice. Status window, card 4, then fire into open air
        //    and onto the ice wall, all on the plateau.
        Shot::new("plateau", trial(30), (72, 66, 96), 800)
            .player(v(114.0, 103.0), 1.0)
            .sfx(0.6)
            .strip(Strip::Status {
                start: 20,
                at: v(93.0, 86.0),
            })
            .card(
                "you steer the mana, and the world reacts to it physically.",
                215,
                200,
                Place::Sky,
            )
            .direct(|c| match c.t {
                440..560 => cast_at(Spell::Heat, v(124.5, 80.5)),
                600..770 => cast_at(Spell::Heat, v(130.0, 104.5 - (c.t - 600) as f32 * 0.06)),
                _ => idle(),
            })
            .readout(v(124.5, 80.5), RKind::Temp(0.5), 450, 570, (44.0, -44.0))
            .readout(v(130.0, 103.5), RKind::Temp(2.5), 605, 700, (48.0, -70.0))
            .fades(12, 0),
        Shot::new("stone", trial(30), (52, 78, 96), 320)
            .player(v(84.0, 119.0), 1.0)
            .strip(Strip::Shown)
            .direct(|c| match c.t {
                0..40 => lit(Spell::Heat),
                40..120 => cast_at(Spell::Heat, v(96.5, 115.5)),
                120..170 => lit(Spell::Heat),
                170..290 => cast_at(Spell::Cool, v(96.5, 115.5)),
                _ => idle(),
            })
            .readout(v(97.0, 115.5), RKind::TempMax(1.5), 45, 305, (60.0, -90.0)),
        Shot::new("pool", trial(30), (2, 78, 96), 125)
            .player(v(26.0, 119.0), 1.0)
            .strip(Strip::Shown)
            .direct(|c| match c.t {
                0..30 => lit(Spell::Heat),
                30..75 => cast_at(Spell::Heat, v(42.0, 124.5)),
                _ => idle(),
            })
            .readout(v(42.0, 124.5), RKind::Temp(2.0), 32, 95, (-40.0, -120.0))
            .readout(
                v(46.0, 123.5),
                RKind::Pressure(4.0),
                32,
                125,
                (60.0, -160.0),
            )
            .sfx(0.6),
        // 3. Water and ice: build a shelf out over the chasm.
        Shot::new("bridge", trial(30), (120, 70, 96), 540)
            .player(v(152.0, 103.0), 1.0)
            .strip(Strip::Shown)
            .direct(|c| {
                if c.t < 30 {
                    return lit(Spell::Water);
                }
                let k = (c.t - 30) / 8;
                let at = v(158.5 + (k as f32 * 0.5).min(27.0), 107.5);
                match c.t {
                    30..380 if (c.t - 30) % 8 == 0 => cast_at(Spell::Water, at),
                    30..380 => cast_at(Spell::Cool, at),
                    _ => Control {
                        move_x: 1.0,
                        jump: c.grounded() && c.p.velocity.x.abs() < 0.05 && c.t > 395,
                        ..idle()
                    },
                }
            })
            .fades(0, 12),
        // 4. Why: card 5, then the steam jump.
        Shot::new("ledge", trial(30), (48, 72, 96), 650)
            .player(v(78.0, 119.0), 1.0)
            .strip(Strip::Shown)
            .card(
                "you pick affinities from a point pool and find your own uses.",
                20,
                210,
                Place::Sky,
            )
            .direct({
                let mut launched = false;
                move |c| {
                    let feet = c.feet();
                    launched |= c.t > 450 && c.p.velocity.y < -0.5;
                    if launched {
                        let on_top = c.grounded() && c.p.position.x > 97.0;
                        return Control {
                            move_x: if on_top { 0.0 } else { 1.0 },
                            lit: Some(Spell::Heat),
                            ..idle()
                        };
                    }
                    match c.t {
                        260..310 => Control {
                            move_x: 1.0,
                            jump: c.t < 264,
                            ..idle()
                        },
                        310..360 => {
                            let d = 84.0 - c.p.position.x;
                            Control {
                                move_x: if d.abs() > 0.3 { d.signum() } else { 0.0 },
                                face: Some(1.0),
                                ..idle()
                            }
                        }
                        370..374 => cast_at(Spell::Stone, v(feet.x - 3.5, feet.y - 0.5)),
                        400..404 => cast_at(Spell::Stone, v(feet.x + 3.5, feet.y - 0.5)),
                        430..432 => cast_at(Spell::Water, feet),
                        450..600 => cast_at(Spell::Heat, feet),
                        _ => idle(),
                    }
                }
            })
            .readout(v(85.5, 122.5), RKind::Temp(2.0), 452, 520, (-50.0, -110.0))
            .sfx(1.6)
            .fades(12, 12),
        // 5. No mana.
        Shot::new(
            "geyser",
            Source::Scene {
                scene: Scene::Geyser,
                prerun: 0,
                edit: None,
            },
            (72, 50, 96),
            330,
        )
        .speed(|f| if f < 50 { 6 } else { 1 })
        .ticks()
        .sfx(0.75)
        .fades(12, 0),
        Shot::new(
            "dam",
            Source::Scene {
                scene: Scene::IceDam,
                prerun: 0,
                edit: None,
            },
            (40, 30, 96),
            420,
        )
        .speed(|f| if f < 100 { 8 } else { 1 })
        .ticks()
        .sfx(0.7)
        .fades(0, 12),
        // 6. End.
        Shot::new("end", Source::Black, (0, 0, 96), 300)
            .title(
                "crucible",
                "playable in the browser at berpyderpy.github.io/Crucible",
                20,
                270,
            )
            .fades(0, 90),
    ]
}
