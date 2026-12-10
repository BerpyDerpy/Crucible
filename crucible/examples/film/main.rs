//! Renders the promo video straight from the engine: every frame is the
//! real simulation, run deterministically, with a scripted player, the
//! affinity overlays and a sound mix driven by the simulation's events.
//!
//!   cargo run --release --example film -- [--out DIR] [--only a,b] [--stills N] [--half] [--no-encode]
//!
//! Writes DIR/film.mp4 (1920×1080, 60 fps, with sound), DIR/film.wav and
//! DIR/cues.csv. `--half` renders 960×540 for quick checks, `--stills N`
//! saves every Nth frame of each shot as PNG, `--only` renders some shots.
//! The shots themselves are in `shots.rs`; the script is video/script.md.

mod audio;
mod canvas;
mod shots;

use audio::{AFrame, Ev, EvKind};
use canvas::{Canvas, Fonts, Rgb, Weight, hex};
use crucible::levels::{Level, Scene};
use crucible::render::{RenderOptions, Renderer, Vapour, VapourBudget};
use crucible::*;
use std::f32::consts::PI;
use std::io::Write;
use std::path::PathBuf;

pub const FPS: usize = 60;
const PLAYER_SIZE: Vec2 = Vec2::new(3.0, 4.0);

pub const TEXT: Rgb = hex(0xf0e8ff);
pub const DIM: Rgb = hex(0x9a91b0);

// ---------------------------------------------------------------------------
// The script's vocabulary.

/// What the director asks the player to do on one tick.
#[derive(Clone, Copy, Default)]
pub struct Control {
    pub move_x: f32,
    pub jump: bool,
    /// Affinity and target cell.
    pub cast: Option<(Spell, Vec2)>,
    pub radius: Option<f32>,
    /// Affinity lit on the strip; defaults to the one being cast.
    pub lit: Option<Spell>,
    /// Force the facing direction.
    pub face: Option<f32>,
}

pub struct Ctx<'a> {
    /// Ticks since the shot started.
    pub t: u32,
    pub p: &'a Entity,
    pub grid: &'a Grid,
}

impl Ctx<'_> {
    /// The cell just under the player's middle.
    pub fn feet(&self) -> Vec2 {
        Vec2::new(self.p.position.x + 1.5, self.p.max().y - 0.5)
    }
    pub fn grounded(&self) -> bool {
        is_grounded(self.p, self.grid, &self.grid.config)
    }
}

pub type Director = Box<dyn FnMut(&Ctx) -> Control>;

pub enum Source {
    /// A fresh scene, run for `prerun` ticks before the first frame, after
    /// `edit` has changed it.
    Scene {
        scene: Scene,
        prerun: u32,
        edit: Option<fn(&mut Level)>,
    },
    /// Carry on with the previous shot's world (a hard cut, same moment).
    Continue,
    Black,
}

#[derive(Clone, Copy)]
pub enum Place {
    /// In the sky band, 14% from the top.
    Sky,
    /// 10% from the bottom, for busy skies.
    Low,
    /// The end title, centred.
    Title,
}

pub struct Card {
    pub text: &'static str,
    pub sub: Option<&'static str>,
    pub start: u32,
    pub dur: u32,
    pub place: Place,
}

#[derive(Clone, Copy)]
pub enum RKind {
    /// Mean temperature of non-gas cells within a radius (or of the cell
    /// itself if there are none).
    Temp(f32),
    /// Hottest non-gas cell within a radius.
    TempMax(f32),
    /// Highest pressure within a radius, in MPa.
    Pressure(f32),
}

pub struct Readout {
    pub at: Vec2,
    pub kind: RKind,
    pub from: u32,
    pub to: u32,
    /// Label offset from the point, in 1080p pixels.
    pub off: (f32, f32),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Strip {
    Hidden,
    Shown,
    /// The isekai status window opens at `start` beside the cell `at`, then
    /// folds into the strip.
    Status {
        start: u32,
        at: Vec2,
    },
}

pub struct Shot {
    pub name: &'static str,
    pub source: Source,
    /// Player top-left and facing; `None` for no player.
    pub player: Option<(Vec2, f32)>,
    /// Camera: left, top and width in cells (16:9).
    pub cam: (usize, usize, usize),
    pub frames: u32,
    /// Simulation ticks to run before frame `f`.
    pub speed: Box<dyn Fn(u32) -> u32>,
    pub director: Option<Director>,
    pub cards: Vec<Card>,
    pub readouts: Vec<Readout>,
    pub strip: Strip,
    pub tick_counter: bool,
    pub fade_in: u32,
    pub fade_out: u32,
    /// Loudness of this shot's boils.
    pub sfx: f32,
    pub wind: f32,
}

impl Shot {
    pub fn new(
        name: &'static str,
        source: Source,
        cam: (usize, usize, usize),
        frames: u32,
    ) -> Self {
        Self {
            name,
            source,
            player: None,
            cam,
            frames,
            speed: Box::new(|_| 1),
            director: None,
            cards: Vec::new(),
            readouts: Vec::new(),
            strip: Strip::Hidden,
            tick_counter: false,
            fade_in: 0,
            fade_out: 0,
            sfx: 1.0,
            wind: 1.0,
        }
    }
    pub fn player(mut self, at: Vec2, facing: f32) -> Self {
        self.player = Some((at, facing));
        self
    }
    pub fn direct(mut self, d: impl FnMut(&Ctx) -> Control + 'static) -> Self {
        self.director = Some(Box::new(d));
        self
    }
    pub fn speed(mut self, s: impl Fn(u32) -> u32 + 'static) -> Self {
        self.speed = Box::new(s);
        self
    }
    pub fn card(mut self, text: &'static str, start: u32, dur: u32, place: Place) -> Self {
        self.cards.push(Card {
            text,
            sub: None,
            start,
            dur,
            place,
        });
        self
    }
    pub fn title(mut self, text: &'static str, sub: &'static str, start: u32, dur: u32) -> Self {
        self.cards.push(Card {
            text,
            sub: Some(sub),
            start,
            dur,
            place: Place::Title,
        });
        self
    }
    pub fn readout(mut self, at: Vec2, kind: RKind, from: u32, to: u32, off: (f32, f32)) -> Self {
        self.readouts.push(Readout {
            at,
            kind,
            from,
            to,
            off,
        });
        self
    }
    pub fn strip(mut self, s: Strip) -> Self {
        self.strip = s;
        self
    }
    pub fn fades(mut self, fade_in: u32, fade_out: u32) -> Self {
        self.fade_in = fade_in;
        self.fade_out = fade_out;
        self
    }
    pub fn ticks(mut self) -> Self {
        self.tick_counter = true;
        self
    }
    pub fn sfx(mut self, g: f32) -> Self {
        self.sfx = g;
        self
    }
    pub fn wind(mut self, w: f32) -> Self {
        self.wind = w;
        self
    }
}

// ---------------------------------------------------------------------------
// Affinities.

pub fn affinity(s: Spell) -> &'static str {
    match s {
        Spell::Water => "water",
        Spell::Stone => "earth",
        Spell::Heat => "fire",
        Spell::Cool => "ice",
        Spell::Fire => "flame",
    }
}

fn spell_rgb(s: Spell) -> Rgb {
    match s {
        Spell::Water => hex(0x5096ff),
        Spell::Heat => hex(0xff8c28),
        Spell::Cool => hex(0xaae6ff),
        Spell::Stone => hex(0xbe9164),
        Spell::Fire => hex(0xff5028),
    }
}

/// The strip's order.
const STRIP: [Spell; 4] = [Spell::Water, Spell::Stone, Spell::Heat, Spell::Cool];

/// Water and earth add matter: a filled disc. Fire and ice move heat: a
/// ring with an arrow out (fire) or in (ice). `turn` rotates the arrow about
/// its middle, for the moment one becomes the other.
fn glyph(cv: &mut Canvas, s: Spell, cx: f32, cy: f32, r: f32, a: f32, turn: f32) {
    let c = spell_rgb(s);
    match s {
        Spell::Water | Spell::Stone | Spell::Fire => cv.circle(cx, cy, r, c, a),
        Spell::Heat | Spell::Cool => {
            cv.ring(cx, cy, r * 0.82, r * 0.26, c, a);
            let (inner, outer) = (cy - r * 1.35, cy - r * 2.55);
            let mid = (inner + outer) * 0.5;
            // Arrowhead at the far end for fire, at the ring for ice.
            let (tip, tail) = if s == Spell::Heat {
                (outer, inner)
            } else {
                (inner, outer)
            };
            let dir = if tip < tail { -1.0 } else { 1.0 };
            let h = r * 0.55;
            let pts = [
                (cx, tail),
                (cx, tip),
                (cx - h, tip - dir * h),
                (cx + h, tip - dir * h),
            ];
            let (sn, cs) = turn.sin_cos();
            let rot = |(x, y): (f32, f32)| {
                (
                    cx + (x - cx) * cs - (y - mid) * sn,
                    mid + (x - cx) * sn + (y - mid) * cs,
                )
            };
            let p: Vec<_> = pts.iter().map(|&q| rot(q)).collect();
            cv.line(&[p[0], p[1]], r * 0.24, c, a);
            cv.line(&[p[2], p[1], p[3]], r * 0.24, c, a);
        }
    }
}

// ---------------------------------------------------------------------------
// The running world.

struct Particle {
    pos: Vec2,
    vel: Vec2,
    life: f32,
    max_life: f32,
    color: Rgb,
    size: f32,
    gravity: f32,
}

struct Player {
    ent: Entity,
    facing: f32,
    walk: f32,
    cast: Option<(Spell, Vec2, f32)>,
    lit: Option<Spell>,
    grounded: bool,
    fall_speed: f32,
}

struct World {
    level: Level,
    player: Option<Player>,
    renderer: Renderer,
    particles: Vec<Particle>,
    /// Boil vapour, drawn by the renderer as steam.
    vapour: Vec<Vapour>,
    vapour_budget: VapourBudget,
    rng: u64,
    shake: f32,
}

impl World {
    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn(
        &mut self,
        pos: Vec2,
        vel: Vec2,
        life: f32,
        color: Rgb,
        size: f32,
        gravity: f32,
    ) {
        if self.particles.len() > 3000 {
            return;
        }
        let life = life * (0.7 + 0.6 * self.rand());
        self.particles.push(Particle {
            pos,
            vel,
            life,
            max_life: life,
            color,
            size,
            gravity,
        });
    }
}

/// What happened in view during one frame, for the sound mix.
#[derive(Default)]
struct FrameStats {
    boils: u32,
    melts: u32,
    freezes: u32,
    event_x: f32,
    thuds: Vec<(f32, f32)>,
}

fn sim_tick(
    w: &mut World,
    director: &mut Option<Director>,
    t: u32,
    cam: (usize, usize, usize, usize),
    stats: &mut FrameStats,
) {
    let cfg = w.level.grid.config;
    let pc = PlayerConfig::default();
    if let (Some(p), Some(d)) = (w.player.as_mut(), director.as_mut()) {
        let ctrl = d(&Ctx {
            t,
            p: &p.ent,
            grid: &w.level.grid,
        });
        let prev = p.cast.map(|c| c.0);
        p.cast = ctrl
            .cast
            .map(|(s, at)| (s, at, ctrl.radius.unwrap_or(s.default_radius())));
        // The lit affinity sticks until another is cast or lit.
        if let Some(s) = ctrl.lit.or(ctrl.cast.map(|c| c.0)) {
            p.lit = Some(s);
        }
        if ctrl.move_x != 0.0 {
            p.facing = ctrl.move_x.signum();
        }
        if let Some(f) = ctrl.face {
            p.facing = f;
        }
        if let Some((s, at, r)) = p.cast {
            cast(&mut w.level.grid, s, at.x, at.y, r);
            if s == Spell::Stone && prev != Some(Spell::Stone) {
                stats.thuds.push((at.x, 0.8));
            }
        }
        apply_input(
            &mut p.ent,
            PlayerInput {
                move_x: ctrl.move_x,
                jump: ctrl.jump,
            },
            &w.level.grid,
            &cfg,
            &pc,
        );
    }
    w.level.grid.tick();
    if let Some(p) = w.player.as_mut() {
        step_entity(&mut p.ent, &w.level.grid, &cfg);
        let g = is_grounded(&p.ent, &w.level.grid, &cfg);
        if g && !p.grounded && p.fall_speed > 0.35 {
            stats
                .thuds
                .push((p.ent.position.x + 1.5, (p.fall_speed * 0.5).min(1.0)));
        }
        p.grounded = g;
        p.fall_speed = p.ent.velocity.y;
        if g {
            p.walk += p.ent.velocity.x.abs() * 1.4;
        }
    }

    // Mana particles drifting off the cast, as in the game.
    if let Some((s, at, r)) = w.player.as_ref().and_then(|p| p.cast) {
        let col = spell_rgb(s);
        for _ in 0..3 {
            let a = w.rand() * std::f32::consts::TAU;
            let d = w.rand().sqrt() * r;
            let pos = Vec2::new(at.x + a.cos() * d, at.y + a.sin() * d);
            let (v, g) = match s {
                Spell::Heat | Spell::Fire => (
                    Vec2::new((w.rand() - 0.5) * 0.1, -0.15 - w.rand() * 0.2),
                    -0.1,
                ),
                Spell::Cool => (Vec2::new((w.rand() - 0.5) * 0.1, 0.05), 0.05),
                Spell::Water => (Vec2::new((w.rand() - 0.5) * 0.2, 0.1), 0.5),
                Spell::Stone => (Vec2::new((w.rand() - 0.5) * 0.3, -0.1), 0.8),
            };
            w.spawn(pos, v, 0.5, col, 0.35, g);
        }
    }

    // Puffs and sparkles from phase changes; counts for the mix.
    let events: Vec<_> = w.level.grid.phase_events().to_vec();
    let pc = w
        .player
        .as_ref()
        .map(|p| p.ent.position.add(Vec2::new(1.5, 2.0)));
    let mut near = 0;
    let mut sum_x = 0.0;
    let mut n = 0;
    let boils = events
        .iter()
        .filter(|e| (e.from, e.to) == (Material::Water, Material::Steam))
        .count();
    let per_boil = w.vapour_budget.per_boil(boils);
    for e in events.iter().take(300) {
        let p = Vec2::new(e.x as f32 + 0.5, e.y as f32 + 0.5);
        // Audible: on screen or just off it (a chamber below the frame).
        const EAR: usize = 24;
        let in_view =
            e.x + EAR >= cam.0 && e.x < cam.2 + EAR && e.y + EAR >= cam.1 && e.y < cam.3 + EAR;
        match (e.from, e.to) {
            (Material::Water, Material::Steam) => {
                if in_view {
                    stats.boils += 1;
                }
                if pc.is_some_and(|c| p.sub(c).length() < 10.0) {
                    near += 1;
                }
                let count = (per_boil + w.rand()) as usize;
                for _ in 0..count {
                    if w.vapour.len() < 3000 {
                        let r = [w.rand(), w.rand(), w.rand()];
                        w.vapour.push(Vapour::burst(p.x, p.y, r));
                    }
                }
            }
            (Material::Water, Material::Ice) => {
                if in_view {
                    stats.freezes += 1;
                }
                let v = Vec2::new(w.rand() - 0.5, w.rand() - 0.5).scale(0.3);
                w.spawn(p, v, 0.7, hex(0xc8f0ff), 0.45, 0.0);
            }
            (Material::Ice, Material::Water) => {
                if in_view {
                    stats.melts += 1;
                }
                let v = Vec2::new(w.rand() - 0.5, 0.1).scale(0.3);
                w.spawn(p, v, 0.6, hex(0x78b4ff), 0.4, 0.3);
            }
            _ => continue,
        }
        if in_view {
            sum_x += p.x;
            n += 1;
        }
    }
    if n > 0 {
        stats.event_x = sum_x / n as f32;
    }
    w.shake = (w.shake + near as f32 * 0.35).min(3.0);
}

fn update_particles(w: &mut World) {
    for p in w.particles.iter_mut() {
        p.vel.y += p.gravity * 0.05;
        p.vel = p.vel.scale(0.97);
        p.pos = p.pos.add(p.vel);
        p.life -= 1.0 / FPS as f32;
    }
    w.particles.retain(|p| p.life > 0.0);
    let dt = 1.0 / FPS as f32;
    for v in w.vapour.iter_mut() {
        v.step(dt);
    }
    w.vapour.retain(Vapour::alive);
    w.vapour_budget.refill(dt);
    w.shake *= 0.85;
}

fn sample(grid: &Grid, at: Vec2, kind: RKind) -> f32 {
    let r = match kind {
        RKind::Temp(r) | RKind::TempMax(r) | RKind::Pressure(r) => r,
    };
    let (mut sum, mut n, mut max) = (0.0, 0, f32::MIN);
    let (cx, cy) = (at.x.floor() as i32, at.y.floor() as i32);
    let ri = r.ceil() as i32;
    for y in cy - ri..=cy + ri {
        for x in cx - ri..=cx + ri {
            if !grid.in_bounds(x, y) || (((x - cx) * (x - cx) + (y - cy) * (y - cy)) as f32) > r * r
            {
                continue;
            }
            let c = grid.get(x as usize, y as usize);
            match kind {
                RKind::Pressure(_) => max = max.max(c.pressure / 1e6),
                _ if c.material.is_gas() => {}
                _ => {
                    sum += c.temperature;
                    n += 1;
                    max = max.max(c.temperature);
                }
            }
        }
    }
    match kind {
        RKind::Pressure(_) => max,
        _ if n == 0 => grid.get(cx.max(0) as usize, cy.max(0) as usize).temperature,
        RKind::Temp(_) => sum / n as f32,
        RKind::TempMax(_) => max,
    }
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0..1 opacity for something shown over [from, to) with `f`-frame fades.
fn window(frame: u32, from: u32, to: u32, f: u32) -> f32 {
    if frame < from || frame >= to {
        return 0.0;
    }
    let a = (frame - from + 1) as f32 / f as f32;
    let b = (to - frame) as f32 / f as f32;
    a.min(b).min(1.0)
}

// ---------------------------------------------------------------------------
// Drawing.

struct View {
    x0: f32,
    y0: f32,
    s: f32,
    dx: f32,
    dy: f32,
}
impl View {
    fn px(&self, v: Vec2) -> (f32, f32) {
        (
            (v.x - self.x0) * self.s + self.dx,
            (v.y - self.y0) * self.s + self.dy,
        )
    }
}

/// The hooded mage from the sandbox, lit by the world's light at them.
fn draw_player(cv: &mut Canvas, view: &View, p: &Player, light: [f32; 3]) {
    let s = view.s;
    let e = &p.ent;
    let (tlx, tly) = view.px(e.position);
    let (sx, sy) = (e.size.x * s, e.size.y * s);
    let lit = |c: Rgb| [c[0] * light[0], c[1] * light[1], c[2] * light[2]];
    let cloak = lit(hex(0x7048b2));
    let cloak_dark = lit(hex(0x40266e));
    let skin = lit(hex(0xf0d6b4));
    let swing = p.walk.sin() * 0.45;
    for (k, off) in [(-1.0, -swing), (1.0, swing)] {
        let hip = (tlx + sx * (0.5 + 0.18 * k), tly + sy * 0.78);
        let foot = (hip.0 + off * sx * 0.35, hip.1 + sy * 0.22);
        cv.line(&[hip, foot], s * 0.45, cloak_dark, 1.0);
    }
    let top = tly + sy * 0.38;
    let bot = tly + sy * 0.84;
    let body = [
        (tlx + sx * 0.25, top),
        (tlx + sx * 0.75, top),
        (tlx + sx * 0.95, bot),
        (tlx + sx * 0.05, bot),
    ];
    cv.poly(&body, cloak, 1.0);
    let shoulder = (tlx + sx * (0.5 + 0.15 * p.facing), tly + sy * 0.47);
    let hand = match p.cast {
        Some((_, at, _)) => {
            let (ax, ay) = view.px(at);
            let (dx, dy) = (ax - shoulder.0, ay - shoulder.1);
            let l = (dx * dx + dy * dy).sqrt().max(1e-3);
            (
                shoulder.0 + dx / l * sx * 0.6,
                shoulder.1 + dy / l * sx * 0.6,
            )
        }
        None => (shoulder.0 + p.facing * sx * 0.18, shoulder.1 + sy * 0.22),
    };
    cv.line(&[shoulder, hand], s * 0.4, cloak, 1.0);
    cv.circle(hand.0, hand.1, s * 0.28, skin, 1.0);
    let head = (tlx + sx * 0.5, tly + sy * 0.25);
    let hr = sx * 0.3;
    cv.circle(head.0, head.1, hr * 1.25, cloak_dark, 1.0);
    cv.circle(
        head.0 + p.facing * hr * 0.15,
        head.1 + hr * 0.1,
        hr,
        skin,
        1.0,
    );
    cv.circle(
        head.0 + p.facing * hr * 0.55,
        head.1,
        (hr * 0.17).max(1.0),
        hex(0x1e1428),
        1.0,
    );
}

/// The mana stream from the player's hand to the target.
fn draw_beam(cv: &mut Canvas, view: &View, p: &Player, time: f32) {
    let Some((s, at, _)) = p.cast else { return };
    let e = &p.ent;
    let hand = Vec2::new(
        e.position.x + e.size.x * 0.5 + p.facing * e.size.x * 0.55,
        e.position.y + e.size.y * 0.5,
    );
    let col = spell_rgb(s);
    let (a, b) = (view.px(hand), view.px(at));
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let l = (dx * dx + dy * dy).sqrt().max(1e-3);
    let perp = (-dy / l, dx / l);
    let pts: Vec<(f32, f32)> = (0..=24)
        .map(|i| {
            let t = i as f32 / 24.0;
            let wob = (t * 9.0 - time * 14.0).sin() * (t * (1.0 - t)) * view.s * 0.8;
            (a.0 + dx * t + perp.0 * wob, a.1 + dy * t + perp.1 * wob)
        })
        .collect();
    cv.line(&pts, view.s * 0.9, col, 0.25);
    cv.line(&pts, view.s * 0.3, col, 0.9);
    cv.circle(a.0, a.1, view.s * 0.45, col, 1.0);
}

fn draw_particles(cv: &mut Canvas, view: &View, w: &World) {
    for p in &w.particles {
        let a = (p.life / p.max_life).clamp(0.0, 1.0);
        let size = p.size * (0.6 + 0.4 * a.max(0.5));
        let (x, y) = view.px(p.pos);
        cv.circle(x, y, size * view.s, p.color, a);
    }
}

/// Strip and status-window state that persists across frames.
#[derive(Default)]
struct HudState {
    last_lit: Option<Spell>,
    turn_at: Option<(Spell, u32)>,
}

fn strip_slot(cv: &Canvas, i: usize) -> (f32, f32) {
    let u = cv.u;
    (
        96.0 * u + 14.0 * u + i as f32 * 58.0 * u,
        cv.height() - 96.0 * u,
    )
}

fn draw_strip(
    cv: &mut Canvas,
    fonts: &Fonts,
    hud: &mut HudState,
    lit: Option<Spell>,
    frame: u32,
    alpha: f32,
    names: f32,
) {
    let u = cv.u;
    if lit != hud.last_lit {
        if let (Some(a), Some(b)) = (hud.last_lit, lit)
            && matches!(
                (a, b),
                (Spell::Heat, Spell::Cool) | (Spell::Cool, Spell::Heat)
            )
        {
            hud.turn_at = Some((b, frame));
        }
        if lit.is_some() {
            hud.last_lit = lit;
        }
    }
    for (i, s) in STRIP.iter().enumerate() {
        let (x, y) = strip_slot(cv, i);
        let on = lit == Some(*s);
        let turn = match hud.turn_at {
            Some((t, f0)) if t == *s => {
                PI * (1.0 - smoothstep((frame.saturating_sub(f0)) as f32 / 12.0))
            }
            _ => 0.0,
        };
        glyph(
            cv,
            *s,
            x,
            y,
            9.0 * u,
            alpha * if on { 1.0 } else { 0.3 },
            turn,
        );
        if on {
            let name = affinity(*s);
            let tw = fonts.width(Weight::Light, 19.0 * u, name, false);
            fonts.draw(
                cv,
                Weight::Light,
                19.0 * u,
                x - tw * 0.5,
                y + 36.0 * u,
                name,
                TEXT,
                alpha * 0.85 * names,
                false,
            );
        }
    }
}

/// The isekai status window: opens beside the player, then its glyphs fold
/// down into the strip. Returns true once it has finished.
fn draw_status(cv: &mut Canvas, fonts: &Fonts, frame: u32, start: u32, anchor: (f32, f32)) -> bool {
    const OPEN: u32 = 18;
    const SLIDE: u32 = 150;
    const SLIDE_LEN: u32 = 36;
    if frame < start {
        return false;
    }
    let t = frame - start;
    if t >= SLIDE + SLIDE_LEN {
        return true;
    }
    let u = cv.u;
    let appear = smoothstep(t as f32 / OPEN as f32);
    let slide = smoothstep((t.saturating_sub(SLIDE)) as f32 / SLIDE_LEN as f32);
    let words = appear * (1.0 - ((t.saturating_sub(SLIDE)) as f32 / 14.0).min(1.0));
    let (ax, ay) = anchor;
    let row = 40.0 * u;
    cv.hairline(
        (ax, ay - 30.0 * u),
        (ax, ay + row * 4.0 + 8.0 * u),
        TEXT,
        0.5 * words,
    );
    fonts.draw(
        cv,
        Weight::Light,
        22.0 * u,
        ax + 18.0 * u,
        ay,
        "affinity",
        DIM,
        words,
        false,
    );
    for (i, s) in STRIP.iter().enumerate() {
        let y = ay + row * (i as f32 + 1.0);
        let from = (
            ax + 34.0 * u,
            y - 8.0 * u
                + if matches!(s, Spell::Heat | Spell::Cool) {
                    7.0 * u
                } else {
                    0.0
                },
        );
        let to = strip_slot(cv, i);
        let p = (
            from.0 + (to.0 - from.0) * slide,
            from.1 + (to.1 - from.1) * slide,
        );
        let a = appear * (1.0 - 0.7 * slide);
        glyph(cv, *s, p.0, p.1, 9.0 * u, a, 0.0);
        fonts.draw(
            cv,
            Weight::Regular,
            24.0 * u,
            ax + 58.0 * u,
            y,
            affinity(*s),
            TEXT,
            words,
            false,
        );
    }
    false
}

fn draw_card(cv: &mut Canvas, fonts: &Fonts, c: &Card, frame: u32) {
    let a = smoothstep(window(frame, c.start, c.start + c.dur, 15));
    if a <= 0.0 {
        return;
    }
    let u = cv.u;
    let (w, h) = (cv.width(), cv.height());
    match c.place {
        Place::Sky => fonts.draw(
            cv,
            Weight::Regular,
            44.0 * u,
            w * 0.05,
            h * 0.14 + 44.0 * u,
            c.text,
            TEXT,
            a,
            false,
        ),
        Place::Low => fonts.draw(
            cv,
            Weight::Regular,
            44.0 * u,
            w * 0.05,
            h * 0.90,
            c.text,
            TEXT,
            a,
            false,
        ),
        Place::Title => {
            let tw = fonts.width(Weight::Medium, 96.0 * u, c.text, false);
            fonts.draw(
                cv,
                Weight::Medium,
                96.0 * u,
                (w - tw) * 0.5,
                h * 0.5,
                c.text,
                TEXT,
                a,
                false,
            );
            if let Some(sub) = c.sub {
                let sw = fonts.width(Weight::Light, 28.0 * u, sub, false);
                fonts.draw(
                    cv,
                    Weight::Light,
                    28.0 * u,
                    (w - sw) * 0.5,
                    h * 0.5 + 64.0 * u,
                    sub,
                    DIM,
                    a,
                    false,
                );
            }
        }
    }
}

fn draw_readout(cv: &mut Canvas, fonts: &Fonts, view: &View, r: &Readout, value: f32, a: f32) {
    if a <= 0.0 {
        return;
    }
    let u = cv.u;
    let (x, y) = view.px(r.at);
    let elbow = (x + r.off.0 * u, y + r.off.1 * u);
    let right = r.off.0 >= 0.0;
    let end = (elbow.0 + if right { 14.0 } else { -14.0 } * u, elbow.1);
    cv.circle(x, y, 3.0 * u, TEXT, a * 0.9);
    cv.hairline((x, y), elbow, TEXT, a * 0.6);
    cv.hairline(elbow, end, TEXT, a * 0.6);
    let text = match r.kind {
        RKind::Pressure(_) => format!("{value:.2} MPa"),
        _ => format!("{value:.1} K"),
    };
    let tw = fonts.width(Weight::Light, 24.0 * u, &text, true);
    let tx = if right {
        end.0 + 8.0 * u
    } else {
        end.0 - 8.0 * u - tw
    };
    fonts.draw(
        cv,
        Weight::Light,
        24.0 * u,
        tx,
        end.1 + 8.0 * u,
        &text,
        TEXT,
        a * 0.9,
        true,
    );
}

// ---------------------------------------------------------------------------

struct Args {
    out: PathBuf,
    only: Option<Vec<String>>,
    stills: usize,
    half: bool,
    encode: bool,
    /// Re-run only the simulation and remux new sound onto film.mp4.
    audio_only: bool,
}

fn args() -> Args {
    let mut a = Args {
        out: PathBuf::from("../video/out"),
        only: None,
        stills: 0,
        half: false,
        encode: true,
        audio_only: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        match k.as_str() {
            "--out" => a.out = it.next().expect("--out DIR").into(),
            "--only" => {
                a.only = Some(
                    it.next()
                        .expect("--only a,b")
                        .split(',')
                        .map(String::from)
                        .collect(),
                )
            }
            "--stills" => a.stills = it.next().expect("--stills N").parse().unwrap(),
            "--half" => a.half = true,
            "--no-encode" => a.encode = false,
            "--audio-only" => {
                a.audio_only = true;
                a.encode = false;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

fn main() {
    let args = args();
    std::fs::create_dir_all(&args.out).unwrap();
    if args.stills > 0 {
        std::fs::create_dir_all(args.out.join("stills")).unwrap();
    }
    let (w, h, u) = if args.half {
        (960u32, 540u32, 0.5f32)
    } else {
        (1920, 1080, 1.0)
    };
    let fonts = Fonts::load();
    let mut cv = Canvas::new(w, h, u);
    let suffix = if args.half { "_half" } else { "" };
    let video_path = args.out.join(format!("film_video{suffix}.mp4"));

    let mut ffmpeg = args.encode.then(|| {
        std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &format!("{w}x{h}"),
                "-r",
                "60",
                "-i",
                "-",
            ])
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ])
            .arg(&video_path)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .expect("ffmpeg")
    });

    let mut shots = shots::all();
    if let Some(only) = &args.only {
        // Keep a shot's predecessors when it continues their world.
        let keep: Vec<bool> = (0..shots.len())
            .map(|i| {
                (i..shots.len())
                    .take_while(|&j| j == i || matches!(shots[j].source, Source::Continue))
                    .any(|j| only.iter().any(|o| o == shots[j].name))
            })
            .collect();
        let mut k = keep.into_iter();
        shots.retain(|_| k.next().unwrap());
    }

    let mut world: Option<World> = None;
    let mut aframes: Vec<AFrame> = Vec::new();
    // Boils per frame, and bursts whose loudness is settled after the run
    // from the boils that follow them: (frame, gain, pan, shot, x).
    let mut boil_series: Vec<f32> = Vec::new();
    let mut bursts: Vec<(usize, f32, f32, &'static str, f32)> = Vec::new();
    let mut cues = String::from("frame,seconds,shot,event,x,magnitude\n");
    let mut global = 0u32;
    let mut rgb = Vec::new();
    let started = std::time::Instant::now();

    for shot in shots.iter_mut() {
        match &shot.source {
            Source::Scene {
                scene,
                prerun,
                edit,
            } => {
                let mut level = scene.build();
                if let Some(e) = edit {
                    e(&mut level);
                }
                level.grid.run(*prerun as usize);
                world = Some(World {
                    level,
                    player: None,
                    renderer: Renderer::new(),
                    particles: Vec::new(),
                    vapour: Vec::new(),
                    vapour_budget: VapourBudget::default(),
                    rng: 0x2545_F491_4F6C_DD1D,
                    shake: 0.0,
                });
            }
            Source::Continue => {}
            Source::Black => world = None,
        }
        if let (Some(wd), Some((at, facing))) = (world.as_mut(), shot.player) {
            let mut ent = Entity::new(at, PLAYER_SIZE, 4.0);
            ent.velocity = Vec2::ZERO;
            wd.player = Some(Player {
                ent,
                facing,
                walk: 0.0,
                cast: None,
                lit: None,
                grounded: true,
                fall_speed: 0.0,
            });
        } else if let Some(wd) = world.as_mut()
            && !matches!(shot.source, Source::Continue)
        {
            wd.player = None;
        }

        let (x0, y0, cw) = shot.cam;
        let ch = cw * 9 / 16;
        assert_eq!(
            cw * 9 % 16,
            0,
            "camera width {cw} isn't 16:9 in whole cells"
        );
        assert_eq!(w as usize % cw, 0, "camera width {cw} doesn't divide {w}");
        let scale = w as usize / cw;
        let region = (x0, y0, x0 + cw, y0 + ch);
        let mut hud = HudState::default();
        let mut tick = 0u32;
        let mut burst_cool = 0u32;
        let mut boil_hist = std::collections::VecDeque::from(vec![0.0f32; 12]);
        let mut prev_cast: Option<Spell> = None;
        let shot_started = std::time::Instant::now();

        for f in 0..shot.frames {
            let time = global as f32 / FPS as f32;
            let fade = {
                let a = if shot.fade_in > 0 {
                    ((f + 1) as f32 / shot.fade_in as f32).min(1.0)
                } else {
                    1.0
                };
                let b = if shot.fade_out > 0 {
                    ((shot.frames - f) as f32 / shot.fade_out as f32).min(1.0)
                } else {
                    1.0
                };
                a.min(b)
            };
            let mut stats = FrameStats::default();
            let mut af = AFrame {
                wind: 0.05 * shot.wind,
                master: fade,
                ..Default::default()
            };

            if let Some(wd) = world.as_mut() {
                let n = (shot.speed)(f);
                for _ in 0..n {
                    sim_tick(wd, &mut shot.director, tick, region, &mut stats);
                    tick += 1;
                }
                update_particles(wd);
                if !args.audio_only {
                    let opts = RenderOptions {
                        time,
                        scale,
                        region: Some(region),
                        ..Default::default()
                    };
                    wd.renderer.set_puffs(wd.vapour.iter().map(Vapour::puff));
                    wd.renderer.render(&wd.level.grid, &opts);
                    let (rw, rh) = wd.renderer.size();
                    let shake = if wd.shake > 0.05 {
                        let m = wd.shake * 2.0 * u;
                        (
                            ((wd.rand() - 0.5) * m) as i32,
                            ((wd.rand() - 0.5) * m) as i32,
                        )
                    } else {
                        (0, 0)
                    };
                    cv.load_world(&wd.renderer.pixels, rw, rh, shake);
                    let view = View {
                        x0: x0 as f32,
                        y0: y0 as f32,
                        s: scale as f32,
                        dx: shake.0 as f32,
                        dy: shake.1 as f32,
                    };
                    draw_particles(&mut cv, &view, wd);
                    if let Some(p) = wd.player.as_ref() {
                        draw_beam(&mut cv, &view, p, time);
                        let c = p.ent.position.add(Vec2::new(1.5, 2.0));
                        let light = wd.renderer.light_at(c.x, c.y);
                        draw_player(&mut cv, &view, p, light);
                    }

                    // Readouts.
                    for r in &shot.readouts {
                        let a = window(f, r.from, r.to, 10);
                        if a > 0.0 {
                            let v = sample(&wd.level.grid, r.at, r.kind);
                            draw_readout(&mut cv, &fonts, &view, r, v, a);
                        }
                    }

                    // Strip / status window.
                    let lit = wd.player.as_ref().and_then(|p| p.lit);
                    match shot.strip {
                        Strip::Hidden => {}
                        Strip::Shown => draw_strip(&mut cv, &fonts, &mut hud, lit, f, 1.0, 1.0),
                        Strip::Status { start, at } => {
                            let anchor = view.px(at);
                            if draw_status(&mut cv, &fonts, f, start, anchor) {
                                let since = f - start - 186;
                                draw_strip(
                                    &mut cv,
                                    &fonts,
                                    &mut hud,
                                    lit,
                                    f,
                                    1.0,
                                    smoothstep(since as f32 / 12.0),
                                );
                            }
                        }
                    }
                    if shot.tick_counter {
                        let text = format!("tick {}", wd.level.grid.tick_count());
                        let tw = fonts.width(Weight::Light, 22.0 * u, &text, true);
                        let a = smoothstep(window(f, 0, shot.frames, 20));
                        fonts.draw(
                            &mut cv,
                            Weight::Light,
                            22.0 * u,
                            w as f32 - 96.0 * u - tw,
                            96.0 * u,
                            &text,
                            DIM,
                            a,
                            true,
                        );
                    }
                }
                if let Strip::Status { start, .. } = shot.strip
                    && f == start
                {
                    af.events.push(Ev {
                        kind: EvKind::Tick,
                        pan: -0.3,
                        mag: 1.0,
                    });
                }

                // Sound from what the world did this frame.
                let grid = &wd.level.grid;
                let to_pan =
                    |x: f32| ((x - x0 as f32) / cw as f32 * 2.0 - 1.0).clamp(-1.0, 1.0) * 0.8;
                let (mut fire, mut fire_x, mut simmer, mut flow) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for y in region.1..region.3 {
                    for x in region.0..region.2 {
                        let c = grid.get(x, y);
                        match c.material {
                            Material::Fire => {
                                fire += 1.0;
                                fire_x += x as f32;
                            }
                            Material::Water => {
                                if c.temperature > 362.0 {
                                    simmer += 1.0;
                                }
                                flow += c.velocity.length();
                            }
                            _ => {}
                        }
                    }
                }
                let speed = (shot.speed)(f).max(1) as f32;
                af.fire = (fire / 120.0).min(1.0) * 0.8;
                af.fire_pan = if fire > 0.0 {
                    to_pan(fire_x / fire)
                } else {
                    0.0
                };
                af.simmer = (simmer / 25.0).min(1.0);
                af.flow = (flow / 300.0).min(1.0);
                af.drips = (stats.melts as f32 / 3.0 / speed).min(1.0);
                af.freezes = (stats.freezes as f32 / 2.0 / speed).min(1.0);
                boil_hist.pop_front();
                boil_hist.push_back(stats.boils as f32 / speed);
                let recent: f32 = boil_hist.iter().sum();
                af.steam = (recent / 25.0).min(0.9);
                af.event_pan = to_pan(stats.event_x.max(x0 as f32));
                if let Some(p) = wd.player.as_ref() {
                    if let Some((s, at, _)) = p.cast {
                        af.cast_pan = to_pan(at.x);
                        let temp = sample(grid, at, RKind::Temp(2.0));
                        let pitch = ((temp / 200.0).max(1.0).ln() / 12.5f32.ln()).clamp(0.0, 1.0);
                        match s {
                            Spell::Heat => {
                                af.hiss = 1.0;
                                af.hiss_pitch = pitch;
                            }
                            Spell::Cool => {
                                af.crackle = 1.0;
                                af.crackle_pitch = pitch;
                            }
                            Spell::Water => {
                                af.pour = if prev_cast != Some(Spell::Water) {
                                    1.0
                                } else {
                                    0.8
                                }
                            }
                            _ => {}
                        }
                    }
                    prev_cast = p.cast.map(|c| c.0);
                }
                for (x, m) in &stats.thuds {
                    af.events.push(Ev {
                        kind: EvKind::Thud,
                        pan: to_pan(*x),
                        mag: *m,
                    });
                    cues.push_str(&format!(
                        "{global},{:.3},{},thud,{x:.1},{m:.2}\n",
                        time, shot.name
                    ));
                }
                burst_cool = burst_cool.saturating_sub(1);
                if stats.boils > 0 {
                    cues.push_str(&format!(
                        "{global},{:.3},{},boil,{:.1},{}\n",
                        time, shot.name, stats.event_x, stats.boils
                    ));
                }
                // Boils arrive cell by cell over a few frames; a burst is
                // many of them close together.
                if recent >= 4.0 && burst_cool == 0 {
                    bursts.push((
                        global as usize,
                        shot.sfx,
                        af.event_pan,
                        shot.name,
                        stats.event_x,
                    ));
                    burst_cool = 45;
                }
                if stats.melts > 0 || stats.freezes > 0 {
                    cues.push_str(&format!(
                        "{global},{:.3},{},phase,{:.1},{}\n",
                        time,
                        shot.name,
                        stats.event_x,
                        stats.melts + stats.freezes
                    ));
                }
            } else {
                cv.clear();
            }

            if !args.audio_only {
                for c in &shot.cards {
                    draw_card(&mut cv, &fonts, c, f);
                }
                cv.fade(fade);
            }
            aframes.push(af);
            boil_series.push(stats.boils as f32 / (shot.speed)(f).max(1) as f32);

            if let Some(ff) = ffmpeg.as_mut() {
                cv.rgb(&mut rgb);
                ff.stdin
                    .as_mut()
                    .unwrap()
                    .write_all(&rgb)
                    .expect("ffmpeg closed");
            }
            if args.stills > 0 && !args.audio_only && f % args.stills as u32 == 0 {
                cv.save_png(&args.out.join(format!("stills/{}_{:04}.png", shot.name, f)));
            }
            global += 1;
        }
        eprintln!(
            "{:>10}: {:>4} frames in {:.1}s",
            shot.name,
            shot.frames,
            shot_started.elapsed().as_secs_f32()
        );
    }

    let secs = global as f32 / FPS as f32;
    eprintln!(
        "{global} frames ({secs:.1}s of film) in {:.0}s",
        started.elapsed().as_secs_f32()
    );
    // The first burst in a shot is the event; later ones (a vent that keeps
    // going) are quieter and spaced out.
    let mut last: Option<(&str, usize)> = None;
    for (i, gain, pan, name, x) in bursts {
        let again = last.is_some_and(|(n, _)| n == name);
        if last.is_some_and(|(n, j)| n == name && i < j + 150) {
            continue;
        }
        last = Some((name, i));
        let ahead: f32 = boil_series[i.saturating_sub(4)..(i + 8).min(boil_series.len())]
            .iter()
            .sum();
        let mag = (ahead / 12.0).sqrt().min(1.3) * gain * if again { 0.45 } else { 1.0 };
        aframes[i].events.push(Ev {
            kind: EvKind::Burst,
            pan,
            mag,
        });
        cues.push_str(&format!(
            "{i},{:.3},{name},burst,{x:.1},{mag:.2}\n",
            i as f32 / FPS as f32
        ));
    }
    let samples = audio::synth(&aframes, FPS);
    let wav = args.out.join(format!("film{suffix}.wav"));
    audio::write_wav(&wav, &samples).unwrap();
    std::fs::write(args.out.join("cues.csv"), cues).unwrap();

    if args.audio_only {
        let film = args.out.join(format!("film{suffix}.mp4"));
        let tmp = args.out.join(format!("film{suffix}.tmp.mp4"));
        let ok = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&film)
            .arg("-i")
            .arg(&wav)
            .args([
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "256k",
                "-shortest",
            ])
            .arg(&tmp)
            .status()
            .unwrap()
            .success();
        assert!(ok, "remuxing failed");
        std::fs::rename(&tmp, &film).unwrap();
        eprintln!("new sound on {}", film.display());
    }
    if let Some(mut ff) = ffmpeg {
        drop(ff.stdin.take());
        assert!(ff.wait().unwrap().success(), "ffmpeg failed");
        let out = args.out.join(format!("film{suffix}.mp4"));
        let ok = std::process::Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&video_path)
            .arg("-i")
            .arg(&wav)
            .args(["-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest"])
            .arg(&out)
            .status()
            .unwrap()
            .success();
        assert!(ok, "muxing failed");
        std::fs::remove_file(&video_path).ok();
        eprintln!("wrote {}", out.display());
    }
}
