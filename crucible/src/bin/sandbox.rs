use crucible::cell::{Cell, Material, Vec2};
use crucible::entity::{
    Entity, PlayerConfig, PlayerInput, apply_input, is_grounded, step as step_entity,
};
use crucible::grid::Grid;
use crucible::levels::Scene;
use crucible::render::{Overlay, RenderOptions, Renderer};
use crucible::spells::{Spell, cast};
use eframe::egui;
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, TextureHandle, Vec2 as EVec2};

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1600.0, 900.0])
            .with_title("crucible"),
        ..Default::default()
    };
    eframe::run_native(
        "crucible",
        native_options,
        Box::new(|cc| {
            apply_theme(&cc.egui_ctx);
            Ok(Box::new(SandboxApp::new()))
        }),
    )
}

/// Web entry point: attach to the page's canvas (see `index.html`).
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;
    wasm_bindgen_futures::spawn_local(async {
        let document = web_sys::window().expect("no window").document().expect("no document");
        let canvas = document
            .get_element_by_id("crucible_canvas")
            .expect("page is missing #crucible_canvas")
            .dyn_into::<web_sys::HtmlCanvasElement>()
            .expect("#crucible_canvas is not a canvas");
        let result = eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| {
                    apply_theme(&cc.egui_ctx);
                    Ok(Box::new(SandboxApp::new()))
                }),
            )
            .await;
        if let Some(loading) = document.get_element_by_id("loading") {
            match result {
                Ok(()) => loading.remove(),
                Err(e) => loading.set_inner_html(&format!("crucible failed to start: {e:?}")),
            }
        }
    });
}

/// Picks the world texture's resolution (pixels per cell side). The
/// renderer adds detail per pixel, so the ideal is one texture pixel per
/// screen pixel; the governor aims for that, stepping down when rendering
/// takes too long (slow machines and the single-threaded web build).
struct ScaleGovernor {
    scale: usize,
    /// Highest scale allowed: lowered when a scale overshot the budget, so
    /// it doesn't flip back and forth. Reset on scene change.
    ceiling: usize,
    /// Screen pixels per cell, rounded up: more than this is wasted.
    limit: usize,
    avg_ms: f32,
    frames: u32,
    view_cells: usize,
}

impl ScaleGovernor {
    const MIN: usize = 2;
    const MAX: usize = 16;
    /// Render time per frame to stay under.
    const BUDGET_MS: f32 = 8.0;
    /// Rough share of render time that doesn't grow with resolution
    /// (per-cell shading, bloom).
    const FIXED_SHARE: f32 = 0.3;

    fn new() -> Self {
        Self { scale: 4, ceiling: Self::MAX, limit: Self::MAX, avg_ms: 0.0, frames: 0, view_cells: 0 }
    }

    /// Lets it try higher scales again: on a new scene, or when the view's
    /// size changes a lot (Edit mode shows the whole world, Play a part).
    fn reset_ceiling(&mut self) {
        self.ceiling = Self::MAX;
    }

    fn view_changed(&mut self, cells: usize) {
        let last = self.view_cells.max(1) as f32;
        if (cells as f32 / last - 1.0).abs() > 0.25 {
            self.reset_ceiling();
        }
        self.view_cells = cells;
    }

    /// Caps the scale at the on-screen size of a cell, in physical pixels.
    fn set_screen_pixels_per_cell(&mut self, px: f32) {
        let limit = (px.ceil() as usize).clamp(Self::MIN, Self::MAX);
        if limit != self.limit {
            self.limit = limit;
            if self.scale > limit {
                self.change(limit);
            }
        }
    }

    fn record(&mut self, ms: f32) {
        self.avg_ms = if self.frames == 0 { ms } else { 0.9 * self.avg_ms + 0.1 * ms };
        self.frames += 1;
        if self.frames < 20 {
            return; // let the average settle after a change
        }
        // Render time is roughly fixed + per pixel, so predict each scale
        // from this one and take the largest that fits.
        let now = (self.scale * self.scale) as f32;
        let predict = |to: usize| self.avg_ms * (Self::FIXED_SHARE + (1.0 - Self::FIXED_SHARE) * (to * to) as f32 / now);
        let fits = (Self::MIN..=Self::MAX).rev().find(|&s| predict(s) < Self::BUDGET_MS).unwrap_or(Self::MIN);
        if self.avg_ms > Self::BUDGET_MS && self.scale > Self::MIN {
            let to = fits.min(self.scale - 1);
            self.ceiling = to;
            self.change(to);
        } else {
            let to = fits.min(self.ceiling).min(self.limit);
            if to > self.scale {
                self.change(to);
            }
        }
    }

    fn change(&mut self, to: usize) {
        self.scale = to;
        self.frames = 0;
    }
}

/// Milliseconds on a monotonic clock (`std::time::Instant` isn't available
/// in the browser).
fn now_ms() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1e3
    }
    #[cfg(target_arch = "wasm32")]
    {
        web_sys::window().and_then(|w| w.performance()).map_or(0.0, |p| p.now())
    }
}

/// Always dark, regardless of the OS / browser light-mode preference:
/// `set_visuals` alone only styles whichever theme egui currently follows.
fn apply_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_visuals(theme());
}

fn theme() -> egui::Visuals {
    let mut v = egui::Visuals::dark();
    let accent = Color32::from_rgb(150, 110, 230);
    v.selection.bg_fill = accent.linear_multiply(0.6);
    // Text on selected widgets: must stay readable on the accent fill.
    v.selection.stroke = Stroke::new(1.0_f32, Color32::from_rgb(240, 232, 255));
    v.panel_fill = Color32::from_rgb(16, 15, 24);
    v.window_fill = Color32::from_rgb(20, 19, 30);
    v.extreme_bg_color = Color32::from_rgb(10, 10, 16);
    v.widgets.noninteractive.bg_fill = Color32::from_rgb(22, 21, 32);
    v
}

// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Control a character and cast skills at the cursor.
    Play,
    /// Paint materials directly and poke at the physics.
    Edit,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BrushMaterial {
    Air,
    Water,
    Fire,
    Earth,
    Ice,
    Steam,
}

impl BrushMaterial {
    const ALL: [BrushMaterial; 6] = [
        BrushMaterial::Air,
        BrushMaterial::Water,
        BrushMaterial::Fire,
        BrushMaterial::Earth,
        BrushMaterial::Ice,
        BrushMaterial::Steam,
    ];

    fn to_material(self) -> Material {
        match self {
            BrushMaterial::Air => Material::Air,
            BrushMaterial::Water => Material::Water,
            BrushMaterial::Fire => Material::Fire,
            BrushMaterial::Earth => Material::Earth,
            BrushMaterial::Ice => Material::Ice,
            BrushMaterial::Steam => Material::Steam,
        }
    }

    fn label(self) -> &'static str {
        match self {
            BrushMaterial::Air => "Air",
            BrushMaterial::Water => "Water",
            BrushMaterial::Fire => "Fire",
            BrushMaterial::Earth => "Earth",
            BrushMaterial::Ice => "Ice",
            BrushMaterial::Steam => "Steam",
        }
    }

    fn default_temp(self) -> f32 {
        match self {
            BrushMaterial::Fire => 1400.0,
            BrushMaterial::Ice => 260.0,
            BrushMaterial::Steam => 400.0,
            _ => self.to_material().props().equilibrium_temp,
        }
    }
}

const PLAYER_SIZE: Vec2 = Vec2::new(3.0, 4.0);
const PLAYER_MASS: f32 = 4.0;
/// Cells visible across the screen in Play mode.
const PLAY_VIEW_CELLS: f32 = 110.0;

fn spell_color(s: Spell) -> Color32 {
    match s {
        Spell::Water => Color32::from_rgb(80, 150, 255),
        Spell::Heat => Color32::from_rgb(255, 140, 40),
        Spell::Frost => Color32::from_rgb(170, 230, 255),
        Spell::Stone => Color32::from_rgb(190, 145, 100),
        Spell::Fire => Color32::from_rgb(255, 80, 40),
    }
}

struct Particle {
    pos: Vec2,
    vel: Vec2,
    life: f32,
    max_life: f32,
    color: Color32,
    size: f32,
    /// Fraction of world gravity this particle feels (negative floats up).
    gravity: f32,
    /// Size multiplier reached by the end of its life (puffs swell).
    grow: f32,
}

/// An expanding, fading circle marking where something flashed to steam.
struct Ring {
    pos: Vec2,
    age: f32,
}

const RING_LIFE: f32 = 0.45;

/// Maps between grid cells and screen pixels for the current frame.
#[derive(Clone, Copy)]
struct View {
    /// Screen position of the canvas's top-left corner.
    origin: Pos2,
    /// Top-left visible cell (fractional).
    cam: Vec2,
    /// Pixels per cell.
    px: f32,
}

impl View {
    fn to_screen(&self, c: Vec2) -> Pos2 {
        Pos2::new(self.origin.x + (c.x - self.cam.x) * self.px, self.origin.y + (c.y - self.cam.y) * self.px)
    }
    fn to_cell(&self, p: Pos2) -> Vec2 {
        Vec2::new((p.x - self.origin.x) / self.px + self.cam.x, (p.y - self.origin.y) / self.px + self.cam.y)
    }
}

struct SandboxApp {
    mode: Mode,
    scene: Scene,
    grid: Grid,
    player: Entity,
    spawn: Vec2,
    flag: Option<Vec2>,
    finished_at: Option<f64>,
    level_started_at: f64,
    player_cfg: PlayerConfig,
    facing: f32,
    walk_phase: f32,
    input: PlayerInput,
    spell: Spell,
    /// Cast radius per skill (indexed like `Spell::ALL`), so tuning Heat
    /// wide doesn't make Water flood.
    cast_radii: [f32; 5],
    /// Grid-space cursor position while the cast button is held.
    casting: Option<(f32, f32)>,

    renderer: Renderer,
    scale: ScaleGovernor,
    texture: Option<TextureHandle>,
    overlay: Overlay,
    bloom: f32,
    camera: Vec2,
    shake: f32,
    particles: Vec<Particle>,
    rings: Vec<Ring>,
    rng: u64,
    show_ui: bool,

    entities: Vec<Entity>,
    brush: BrushMaterial,
    brush_radius: i32,
    playing: bool,
    ticks_per_frame: u32,
    /// Real time not yet simulated: the sim steps at a fixed 60 Hz
    /// whatever the display's refresh rate.
    sim_accum: f32,
    step_once: bool,
    show_velocity: bool,
    selected: Option<(usize, usize)>,
    spawn_mode: bool,
    tick_count: u64,
    painted_this_stroke: std::collections::HashSet<(usize, usize)>,
}

impl SandboxApp {
    fn new() -> Self {
        let mut app = Self {
            mode: Mode::Play,
            scene: Scene::SteamTrial,
            grid: Grid::new(1, 1),
            player: Entity::new(Vec2::ZERO, PLAYER_SIZE, PLAYER_MASS),
            spawn: Vec2::ZERO,
            flag: None,
            finished_at: None,
            level_started_at: 0.0,
            player_cfg: PlayerConfig::default(),
            facing: 1.0,
            walk_phase: 0.0,
            input: PlayerInput::default(),
            spell: Spell::Water,
            cast_radii: Spell::ALL.map(|s| s.default_radius()),
            casting: None,
            renderer: Renderer::new(),
            scale: ScaleGovernor::new(),
            texture: None,
            overlay: Overlay::None,
            bloom: 1.0,
            camera: Vec2::ZERO,
            shake: 0.0,
            particles: Vec::new(),
            rings: Vec::new(),
            rng: 0x2545_F491_4F6C_DD1D,
            show_ui: true,
            entities: Vec::new(),
            brush: BrushMaterial::Water,
            brush_radius: 2,
            playing: true,
            ticks_per_frame: 1,
            sim_accum: 0.0,
            step_once: false,
            show_velocity: false,
            selected: None,
            spawn_mode: false,
            tick_count: 0,
            painted_this_stroke: std::collections::HashSet::new(),
        };
        app.load_scene(Scene::SteamTrial, 0.0);
        app
    }

    fn load_scene(&mut self, scene: Scene, now: f64) {
        self.scale.reset_ceiling();
        let level = scene.build();
        let cfg = self.grid.config;
        let keep_cfg = self.grid.width() > 1;
        self.scene = scene;
        self.grid = level.grid;
        self.renderer.reset_history();
        if keep_cfg {
            self.grid.config = cfg;
        }
        self.spawn = level.spawn.unwrap_or(Vec2::new(10.0, 10.0));
        self.flag = level.flag;
        self.finished_at = None;
        self.level_started_at = now;
        self.entities.clear();
        self.particles.clear();
        self.rings.clear();
        self.tick_count = 0;
        self.selected = None;
        self.respawn();
        self.camera = self.camera_target(PLAY_VIEW_CELLS, PLAY_VIEW_CELLS * 9.0 / 16.0);
    }

    fn spell_index(&self) -> usize {
        Spell::ALL.iter().position(|s| *s == self.spell).unwrap_or(0)
    }

    fn cast_radius(&self) -> f32 {
        self.cast_radii[self.spell_index()]
    }

    fn respawn(&mut self) {
        self.player = Entity::new(self.spawn, PLAYER_SIZE, PLAYER_MASS);
    }

    fn rand(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }

    fn player_center(&self) -> Vec2 {
        self.player.position.add(self.player.size.scale(0.5))
    }

    /// The camera position that centres the player, clamped to the world.
    fn camera_target(&self, view_w: f32, view_h: f32) -> Vec2 {
        let c = self.player_center();
        let (gw, gh) = (self.grid.width() as f32, self.grid.height() as f32);
        let clamp = |v: f32, view: f32, world: f32| {
            if view >= world { (world - view) * 0.5 } else { v.clamp(0.0, world - view) }
        };
        // Look a little ahead of the player and slightly above them.
        Vec2::new(
            clamp(c.x - view_w * 0.5 + self.facing * 6.0, view_w, gw),
            clamp(c.y - view_h * 0.58, view_h, gh),
        )
    }

    fn fill_with_air(&mut self) {
        for y in 0..self.grid.height() {
            for x in 0..self.grid.width() {
                self.grid.set(x, y, Cell::new(Material::Air));
            }
        }
        self.entities.clear();
        self.tick_count = 0;
    }

    fn paint_at(&mut self, cx: i32, cy: i32) {
        let r = self.brush_radius;
        let mat = self.brush.to_material();
        let temp = self.brush.default_temp();
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy > r * r {
                    continue;
                }
                let x = cx + dx;
                let y = cy + dy;
                if !self.grid.in_bounds(x, y) {
                    continue;
                }
                let xy = (x as usize, y as usize);
                if !self.painted_this_stroke.insert(xy) {
                    continue;
                }
                self.grid.set(xy.0, xy.1, Cell::new(mat).with_temperature(temp));
            }
        }
    }

    fn spawn_entity_at(&mut self, x: f32, y: f32) {
        let size = Vec2::new(3.0, 4.0);
        let pos = Vec2::new(x - size.x * 0.5, y - size.y * 0.5);
        self.entities.push(Entity::new(pos, size, 4.0));
    }

    fn step_sim(&mut self, ticks: u32) {
        let cfg = self.grid.config;
        for _ in 0..ticks {
            if self.mode == Mode::Play {
                if let Some((cx, cy)) = self.casting {
                    let r = self.cast_radius();
                    cast(&mut self.grid, self.spell, cx, cy, r);
                }
                apply_input(&mut self.player, self.input, &self.grid, &cfg, &self.player_cfg);
            }
            self.grid.tick();
            for ent in self.entities.iter_mut() {
                step_entity(ent, &self.grid, &cfg);
            }
            if self.mode == Mode::Play {
                step_entity(&mut self.player, &self.grid, &cfg);
            }
            self.react_to_phase_events();
            self.tick_count = self.tick_count.wrapping_add(1);
        }
    }

    /// Puffs, sparkles and screen shake from what just changed phase.
    fn react_to_phase_events(&mut self) {
        let events: Vec<_> = self.grid.phase_events().to_vec();
        let pc = self.player_center();
        let mut near_boils = 0;
        for e in events.iter().take(200) {
            let p = Vec2::new(e.x as f32 + 0.5, e.y as f32 + 0.5);
            match (e.from, e.to) {
                (Material::Water, Material::Steam) => {
                    if p.sub(pc).length() < 10.0 {
                        near_boils += 1;
                    }
                    // One ring per cluster of boiling cells.
                    if !self.rings.iter().any(|r| r.age < 0.15 && r.pos.sub(p).length() < 5.0) {
                        self.rings.push(Ring { pos: p, age: 0.0 });
                    }
                    for _ in 0..4 {
                        let a = self.rand() * std::f32::consts::TAU;
                        let v = Vec2::new(a.cos(), a.sin() - 0.6).scale(0.25 + self.rand() * 0.35);
                        self.spawn_particle(p, v, 1.1, Color32::from_rgb(235, 240, 250), 0.6, -0.04);
                        if let Some(last) = self.particles.last_mut() {
                            last.grow = 3.5;
                        }
                    }
                }
                (Material::Water, Material::Ice) => {
                    let v = Vec2::new(self.rand() - 0.5, self.rand() - 0.5).scale(0.3);
                    self.spawn_particle(p, v, 0.7, Color32::from_rgb(200, 240, 255), 0.45, 0.0);
                }
                (Material::Ice, Material::Water) => {
                    let v = Vec2::new(self.rand() - 0.5, 0.1).scale(0.3);
                    self.spawn_particle(p, v, 0.6, Color32::from_rgb(120, 180, 255), 0.4, 0.3);
                }
                _ => {}
            }
        }
        self.shake = (self.shake + near_boils as f32 * 0.35).min(3.0);
    }

    fn spawn_particle(&mut self, pos: Vec2, vel: Vec2, life: f32, color: Color32, size: f32, gravity: f32) {
        if self.particles.len() > 3000 {
            return;
        }
        let life = life * (0.7 + 0.6 * self.rand());
        self.particles.push(Particle { pos, vel, life, max_life: life, color, size, gravity, grow: 1.0 });
    }

    fn update_particles(&mut self, dt: f32) {
        let ticks = dt * 60.0;
        for p in self.particles.iter_mut() {
            p.vel.y += p.gravity * 0.05 * ticks;
            p.vel = p.vel.scale(0.97f32.powf(ticks));
            p.pos = p.pos.add(p.vel.scale(ticks));
            p.life -= dt;
        }
        self.particles.retain(|p| p.life > 0.0);
        for r in self.rings.iter_mut() {
            r.age += dt;
        }
        self.rings.retain(|r| r.age < RING_LIFE);
    }

    fn read_keyboard(&mut self, ctx: &egui::Context) {
        use egui::Key;
        if ctx.wants_keyboard_input() {
            self.input = PlayerInput::default();
            return;
        }
        let now = ctx.input(|i| i.time);
        let mut reload = None;
        ctx.input(|i| {
            let left = i.key_down(Key::A) || i.key_down(Key::ArrowLeft);
            let right = i.key_down(Key::D) || i.key_down(Key::ArrowRight);
            let move_x = right as i32 as f32 - left as i32 as f32;
            if move_x != 0.0 {
                self.facing = move_x;
            }
            self.input = PlayerInput {
                move_x,
                jump: i.key_down(Key::W) || i.key_down(Key::Space) || i.key_down(Key::ArrowUp),
            };
            let keys = [Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5];
            for (k, s) in keys.iter().zip(Spell::ALL) {
                if i.key_pressed(*k) {
                    self.spell = s;
                }
            }
            if i.key_pressed(Key::R) {
                self.player = Entity::new(self.spawn, PLAYER_SIZE, PLAYER_MASS);
            }
            if i.key_pressed(Key::Tab) {
                self.mode = match self.mode {
                    Mode::Play => Mode::Edit,
                    Mode::Edit => Mode::Play,
                };
            }
            if i.key_pressed(Key::H) {
                self.show_ui = !self.show_ui;
            }
            if i.key_pressed(Key::P) {
                self.playing = !self.playing;
            }
            if i.key_pressed(Key::Backspace) {
                reload = Some(self.scene);
            }
        });
        if let Some(s) = reload {
            self.load_scene(s, now);
        }
    }

    fn left_panel(&mut self, ctx: &egui::Context) {
        let now = ctx.input(|i| i.time);
        egui::SidePanel::left("palette").exact_width(200.0).show(ctx, |ui| {
            ui.add_space(6.0);
            ui.label(egui::RichText::new("crucible").size(22.0).strong().color(Color32::from_rgb(200, 180, 255)));
            ui.label(egui::RichText::new("magic from physics").weak());
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.mode, Mode::Play, "Play");
                ui.selectable_value(&mut self.mode, Mode::Edit, "Edit");
                ui.label(egui::RichText::new("Tab").weak());
            });
            ui.separator();

            ui.label(egui::RichText::new("Scene").strong());
            let mut load = None;
            for s in Scene::ALL {
                if ui.selectable_label(self.scene == s, s.label()).clicked() {
                    load = Some(s);
                }
            }
            if ui.button("Restart scene  (Backspace)").clicked() {
                load = Some(self.scene);
            }
            if let Some(s) = load {
                self.load_scene(s, now);
            }
            ui.separator();

            if self.mode == Mode::Play {
                ui.label(egui::RichText::new("Skills").strong());
                for (i, s) in Spell::ALL.iter().enumerate() {
                    // Skill colour when idle; the selection text colour when picked,
                    // since e.g. blue on the purple highlight is unreadable.
                    let color = if self.spell == *s { ui.visuals().selection.stroke.color } else { spell_color(*s) };
                    let text = egui::RichText::new(format!("{}  {}", i + 1, s.label())).color(color);
                    ui.selectable_value(&mut self.spell, *s, text);
                }
                let i = self.spell_index();
                ui.add(egui::Slider::new(&mut self.cast_radii[i], 0.5..=6.0).text("radius"));
                ui.separator();
                for line in [
                    "A / D   walk",
                    "W / Space   jump, swim",
                    "Hold left mouse   cast",
                    "R   respawn",
                    "H   hide interface",
                ] {
                    ui.label(egui::RichText::new(line).monospace().size(11.5));
                }
            } else {
                ui.label(egui::RichText::new("Brush").strong());
                for m in BrushMaterial::ALL {
                    ui.selectable_value(&mut self.brush, m, m.label());
                }
                ui.add(egui::Slider::new(&mut self.brush_radius, 0..=10).text("radius"));
                if ui.button("Fill with air").clicked() {
                    self.fill_with_air();
                }
                ui.separator();
                ui.label(egui::RichText::new("Entities").strong());
                let spawn_label = if self.spawn_mode { "Cancel spawn" } else { "Spawn on click" };
                if ui.button(spawn_label).clicked() {
                    self.spawn_mode = !self.spawn_mode;
                }
                if ui.button(format!("Clear entities ({})", self.entities.len())).clicked() {
                    self.entities.clear();
                }
            }
            ui.separator();

            ui.label(egui::RichText::new("Simulation").strong());
            ui.horizontal(|ui| {
                if ui.button(if self.playing { "Pause (P)" } else { "Play (P)" }).clicked() {
                    self.playing = !self.playing;
                }
                if ui.button("Step").clicked() {
                    self.step_once = true;
                }
            });
            ui.add(egui::Slider::new(&mut self.ticks_per_frame, 1..=8).text("ticks per step"));
            ui.label(
                egui::RichText::new(format!(
                    "tick {}   ·   render {}× {:.1} ms",
                    self.tick_count, self.scale.scale, self.scale.avg_ms
                ))
                .weak(),
            );
            ui.separator();

            ui.label(egui::RichText::new("View").strong());
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.overlay, Overlay::None, "None");
                ui.selectable_value(&mut self.overlay, Overlay::Temperature, "Heat");
                ui.selectable_value(&mut self.overlay, Overlay::Pressure, "Pressure");
            });
            ui.add(egui::Slider::new(&mut self.bloom, 0.0..=2.0).text("glow"));
            ui.checkbox(&mut self.show_velocity, "Velocity field");

            ui.collapsing("Physics", |ui| {
                let cfg = self.grid.config_mut();
                ui.add(egui::Slider::new(&mut cfg.gravity.y, -20.0..=30.0).text("gravity"));
                ui.add(egui::Slider::new(&mut cfg.mass_flux_rate, 0.0..=1.0e-4).logarithmic(true).text("mass flux"));
                ui.add(egui::Slider::new(&mut cfg.compression_stiffness, 0.0..=5.0).text("stiffness"));
                ui.add(egui::Slider::new(&mut cfg.advection_damping, 0.5..=1.0).text("damping"));
                ui.add(egui::Slider::new(&mut cfg.steam_expansion, 1.0..=40.0).text("steam expansion"));
                ui.add(egui::Slider::new(&mut cfg.temp_diffusion_rate, 0.0..=1.0).text("heat diffusion"));
                ui.add(egui::Slider::new(&mut cfg.entity_drag, 0.0..=3.0).text("entity drag"));
                ui.add(
                    egui::Slider::new(&mut cfg.entity_pressure_force, 0.0..=1.0e-5)
                        .logarithmic(true)
                        .text("entity pressure"),
                );
                ui.checkbox(&mut cfg.movement, "Movement pass");
            });
        });
    }

    fn inspector(&mut self, ctx: &egui::Context) {
        egui::SidePanel::right("inspector").exact_width(220.0).show(ctx, |ui| {
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Inspector").strong());
            if let Some((x, y)) = self.selected {
                let c = self.grid.get(x, y);
                egui::Grid::new("cell").num_columns(2).striped(true).show(ui, |ui| {
                    let mut row = |k: &str, v: String| {
                        ui.label(k);
                        ui.label(egui::RichText::new(v).monospace());
                        ui.end_row();
                    };
                    row("cell", format!("({x}, {y})"));
                    row("material", format!("{:?}", c.material));
                    row("T", format!("{:.1} K", c.temperature));
                    row("P", format!("{:.1} kPa", c.pressure / 1000.0));
                    row("amount", format!("{:.3}", c.amount));
                    row("v", format!("({:.2}, {:.2})", c.velocity.x, c.velocity.y));
                    row("latent", format!("{:.1}", c.phase_energy));
                });
            } else {
                ui.label(egui::RichText::new("Right-click a cell").weak());
            }
            ui.separator();
            let p = &self.player;
            ui.label(format!("player v ({:.2}, {:.2})", p.velocity.x, p.velocity.y));
            ui.label(format!("grounded {}", is_grounded(p, &self.grid, &self.grid.config)));
        });
    }

    fn canvas(&mut self, ctx: &egui::Context) {
        let time = ctx.input(|i| i.time);
        let dt = ctx.input(|i| i.stable_dt).min(0.1);
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(Color32::from_rgb(8, 8, 12)))
            .show(ctx, |ui| {
                let avail = ui.available_rect_before_wrap();
                let (gw, gh) = (self.grid.width() as f32, self.grid.height() as f32);

                // Pick zoom: follow-cam in Play, whole world in Edit.
                let px = match self.mode {
                    Mode::Play => avail.width() / PLAY_VIEW_CELLS,
                    Mode::Edit => (avail.width() / gw).min(avail.height() / gh),
                };
                let (view_w, view_h) = (avail.width() / px, avail.height() / px);
                let target = match self.mode {
                    Mode::Play => self.camera_target(view_w, view_h),
                    Mode::Edit => Vec2::new((gw - view_w) * 0.5, (gh - view_h) * 0.5),
                };
                let follow = 1.0 - (-dt * 6.0).exp();
                self.camera = self.camera.add(target.sub(self.camera).scale(follow));
                if self.mode == Mode::Edit {
                    self.camera = target;
                }
                let shake = if self.shake > 0.01 {
                    Vec2::new(self.rand() - 0.5, self.rand() - 0.5).scale(self.shake * 0.6)
                } else {
                    Vec2::ZERO
                };
                self.shake *= (-dt * 7.0).exp();
                let view = View { origin: avail.min, cam: self.camera.add(shake), px };

                let response = ui.allocate_rect(avail, Sense::click_and_drag());
                let painter = ui.painter_at(avail);

                // World texture: only the cells on screen (plus one for the
                // texture filter at the edges).
                let (c0, c1) = (view.to_cell(avail.min), view.to_cell(avail.max));
                let region = (
                    (c0.x.floor() as i64 - 1).max(0) as usize,
                    (c0.y.floor() as i64 - 1).max(0) as usize,
                    (c1.x.ceil() as i64 + 1).max(1) as usize,
                    (c1.y.ceil() as i64 + 1).max(1) as usize,
                );
                self.scale.view_changed((region.2 - region.0) * (region.3 - region.1));
                self.scale.set_screen_pixels_per_cell(px * ctx.pixels_per_point());
                let opts = RenderOptions {
                    overlay: self.overlay,
                    bloom: self.bloom,
                    time: time as f32,
                    scale: self.scale.scale,
                    region: Some(region),
                    view: Some((c0.x, c0.y, c1.x, c1.y)),
                };
                let t0 = now_ms();
                self.renderer.render(&self.grid, &opts);
                self.scale.record((now_ms() - t0) as f32);
                let (iw, ih) = self.renderer.size();
                let image = egui::ColorImage::from_rgba_unmultiplied([iw, ih], self.renderer.pixels.as_flattened());
                let tex = match &mut self.texture {
                    Some(t) => {
                        t.set(image, egui::TextureOptions::LINEAR);
                        t.id()
                    }
                    None => {
                        let t = ctx.load_texture("world", image, egui::TextureOptions::LINEAR);
                        let id = t.id();
                        self.texture = Some(t);
                        id
                    }
                };
                let (x0, y0, x1, y1) = self.renderer.region();
                let world_rect = Rect::from_min_max(
                    view.to_screen(Vec2::new(x0 as f32, y0 as f32)),
                    view.to_screen(Vec2::new(x1 as f32, y1 as f32)),
                );
                painter.image(tex, world_rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);

                if self.show_velocity {
                    self.draw_velocity(&painter, &view);
                }
                for ent in &self.entities {
                    let r = Rect::from_min_max(view.to_screen(ent.min()), view.to_screen(ent.max()));
                    painter.rect_filled(r, 2.0, Color32::from_rgba_unmultiplied(255, 220, 80, 180));
                }
                if let Some(f) = self.flag {
                    draw_flag(&painter, &view, f, time as f32, self.finished_at.is_some());
                }

                // Cursor → cell.
                let hover_cell = response.hover_pos().map(|p| view.to_cell(p));
                let pointer_cell = response.interact_pointer_pos().map(|p| view.to_cell(p));

                if self.mode == Mode::Play {
                    self.casting = None;
                    if response.is_pointer_button_down_on() && ctx.input(|i| i.pointer.primary_down()) {
                        if let Some(c) = pointer_cell {
                            self.casting = Some((c.x, c.y));
                            self.facing = if c.x >= self.player_center().x { 1.0 } else { -1.0 };
                        }
                    }
                    self.emit_cast_particles();
                    let speed = self.player.velocity.x.abs();
                    self.walk_phase += speed * dt * 60.0 * 0.9;
                    let c = self.player_center();
                    let light = self.renderer.light_at(c.x, c.y);
                    draw_player(&painter, &view, &self.player, self.facing, self.walk_phase, self.casting, light);
                    if let Some((cx, cy)) = self.casting {
                        self.draw_beam(&painter, &view, Vec2::new(cx, cy), time as f32);
                    }
                    self.check_finish(time);
                }

                self.update_particles(dt);
                for p in &self.particles {
                    let a = (p.life / p.max_life).clamp(0.0, 1.0);
                    let col = p.color.gamma_multiply(a * if p.grow > 1.0 { 0.55 } else { 1.0 });
                    let size = p.size * (1.0 + (p.grow - 1.0) * (1.0 - a)) * (0.6 + 0.4 * a.max(0.5));
                    painter.circle_filled(view.to_screen(p.pos), size * view.px, col);
                }
                for r in &self.rings {
                    let t = r.age / RING_LIFE;
                    let radius = (2.0 + t * 12.0) * view.px;
                    let col = Color32::from_rgb(200, 225, 255).gamma_multiply((1.0 - t).powi(2) * 0.8);
                    painter.circle_stroke(view.to_screen(r.pos), radius, Stroke::new(view.px * 0.5 * (1.0 - t) + 1.0, col));
                }

                // Input: inspect, paint, spawn.
                if let Some(c) = pointer_cell {
                    let (gx, gy) = (c.x.floor() as i32, c.y.floor() as i32);
                    if self.grid.in_bounds(gx, gy) {
                        if response.clicked_by(egui::PointerButton::Secondary) {
                            self.selected = Some((gx as usize, gy as usize));
                        }
                        if self.mode == Mode::Edit && (response.clicked() || response.dragged()) {
                            if self.spawn_mode && response.clicked() {
                                self.spawn_entity_at(c.x, c.y);
                                self.spawn_mode = false;
                            } else if !self.spawn_mode {
                                self.paint_at(gx, gy);
                            }
                        }
                    }
                }
                if response.drag_stopped() || ctx.input(|i| i.pointer.any_released()) {
                    self.painted_this_stroke.clear();
                }

                if let Some(c) = hover_cell {
                    let pos = view.to_screen(c);
                    if self.mode == Mode::Play {
                        let col = spell_color(self.spell);
                        let a = if self.casting.is_some() { 1.0 } else { 0.55 };
                        painter.circle_stroke(pos, self.cast_radius() * view.px, Stroke::new(1.5_f32, col.gamma_multiply(a)));
                    } else {
                        let r = (self.brush_radius as f32 + 0.5) * view.px;
                        let snapped = view.to_screen(Vec2::new(c.x.floor() + 0.5, c.y.floor() + 0.5));
                        painter.circle_stroke(snapped, r, Stroke::new(1.0_f32, Color32::from_white_alpha(180)));
                    }
                }
                if let Some((x, y)) = self.selected {
                    let r = Rect::from_min_max(
                        view.to_screen(Vec2::new(x as f32, y as f32)),
                        view.to_screen(Vec2::new(x as f32 + 1.0, y as f32 + 1.0)),
                    );
                    painter.rect_stroke(r, 0.0, Stroke::new(1.5_f32, Color32::WHITE));
                }

                if self.mode == Mode::Play {
                    self.draw_hud(&painter, avail, time);
                }
            });
    }

    fn emit_cast_particles(&mut self) {
        let Some((cx, cy)) = self.casting else { return };
        let col = spell_color(self.spell);
        let r = self.cast_radius();
        for _ in 0..3 {
            let a = self.rand() * std::f32::consts::TAU;
            let d = self.rand().sqrt() * r;
            let p = Vec2::new(cx + a.cos() * d, cy + a.sin() * d);
            let (v, g) = match self.spell {
                Spell::Heat | Spell::Fire => (Vec2::new((self.rand() - 0.5) * 0.1, -0.15 - self.rand() * 0.2), -0.1),
                Spell::Frost => (Vec2::new((self.rand() - 0.5) * 0.1, 0.05), 0.05),
                Spell::Water => (Vec2::new((self.rand() - 0.5) * 0.2, 0.1), 0.5),
                Spell::Stone => (Vec2::new((self.rand() - 0.5) * 0.3, -0.1), 0.8),
            };
            self.spawn_particle(p, v, 0.5, col, 0.35, g);
        }
    }

    fn draw_beam(&self, painter: &egui::Painter, view: &View, target: Vec2, time: f32) {
        let p = &self.player;
        let hand = Vec2::new(p.position.x + p.size.x * 0.5 + self.facing * p.size.x * 0.55, p.position.y + p.size.y * 0.5);
        let col = spell_color(self.spell);
        let (a, b) = (view.to_screen(hand), view.to_screen(target));
        let segs = 14;
        let dir = (b - a).normalized();
        let perp = EVec2::new(-dir.y, dir.x);
        let pts: Vec<Pos2> = (0..=segs)
            .map(|i| {
                let t = i as f32 / segs as f32;
                let wobble = (t * 9.0 - time * 14.0).sin() * (t * (1.0 - t)) * view.px * 0.8;
                a + (b - a) * t + perp * wobble
            })
            .collect();
        painter.add(Shape::line(pts.clone(), Stroke::new(view.px * 0.9, col.gamma_multiply(0.25))));
        painter.add(Shape::line(pts, Stroke::new(view.px * 0.3, col.gamma_multiply(0.9))));
        painter.circle_filled(a, view.px * 0.45, col);
    }

    fn draw_velocity(&self, painter: &egui::Painter, view: &View) {
        let stride = 3usize;
        for y in (0..self.grid.height()).step_by(stride) {
            for x in (0..self.grid.width()).step_by(stride) {
                let v = self.grid.get(x, y).velocity;
                let mag = v.length();
                if mag < 0.05 {
                    continue;
                }
                let c = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let tip = c.add(v.scale(stride as f32 * 0.4 / mag.max(1.0)));
                let col = Color32::from_rgb(255, 255, 180);
                painter.line_segment([view.to_screen(c), view.to_screen(tip)], Stroke::new(1.0_f32, col));
            }
        }
    }

    fn check_finish(&mut self, time: f64) {
        if self.finished_at.is_some() {
            return;
        }
        if let Some(f) = self.flag {
            if self.player_center().sub(Vec2::new(f.x, f.y - 3.0)).length() < 4.0 {
                self.finished_at = Some(time);
                let base = Vec2::new(f.x, f.y - 6.0);
                for i in 0..60 {
                    let a = i as f32 / 60.0 * std::f32::consts::TAU;
                    let v = Vec2::new(a.cos(), a.sin()).scale(0.3 + self.rand() * 0.3);
                    let col = spell_color(Spell::ALL[i % 5]);
                    self.spawn_particle(base, v, 1.4, col, 0.5, 0.15);
                }
            }
        }
    }

    fn draw_hud(&self, painter: &egui::Painter, area: Rect, time: f64) {
        // Skill bar, bottom centre.
        let slot = 64.0;
        let gap = 10.0;
        let n = Spell::ALL.len() as f32;
        let total = n * slot + (n - 1.0) * gap;
        let y = area.max.y - slot - 22.0;
        let x0 = area.center().x - total * 0.5;
        for (i, s) in Spell::ALL.iter().enumerate() {
            let r = Rect::from_min_size(Pos2::new(x0 + i as f32 * (slot + gap), y), EVec2::splat(slot));
            let selected = *s == self.spell;
            let col = spell_color(*s);
            painter.rect_filled(r, 10.0, Color32::from_rgba_unmultiplied(12, 10, 20, if selected { 230 } else { 170 }));
            painter.rect_stroke(r, 10.0, Stroke::new(if selected { 2.5_f32 } else { 1.0 }, if selected { col } else { col.gamma_multiply(0.35) }));
            painter.circle_filled(r.center() - EVec2::new(0.0, 6.0), if selected { 13.0 } else { 10.0 }, col.gamma_multiply(if selected { 1.0 } else { 0.55 }));
            painter.text(r.left_top() + EVec2::new(7.0, 5.0), Align2::LEFT_TOP, format!("{}", i + 1), FontId::monospace(11.0), Color32::from_white_alpha(150));
            painter.text(r.center_bottom() - EVec2::new(0.0, 8.0), Align2::CENTER_BOTTOM, s.label(), FontId::proportional(12.0), Color32::from_white_alpha(if selected { 240 } else { 140 }));
        }

        // Scene title, top left, fading after a few seconds.
        let since = (time - self.level_started_at) as f32;
        let alpha = (1.0 - (since - 3.0).max(0.0) / 1.5).clamp(0.0, 1.0);
        if alpha > 0.0 {
            painter.text(area.left_top() + EVec2::new(24.0, 20.0), Align2::LEFT_TOP, self.scene.label(), FontId::proportional(30.0), Color32::from_white_alpha((230.0 * alpha) as u8));
        }

        if let Some(t) = self.finished_at {
            let secs = t - self.level_started_at;
            let c = area.center() - EVec2::new(0.0, area.height() * 0.25);
            let r = Rect::from_center_size(c, EVec2::new(360.0, 86.0));
            painter.rect_filled(r, 14.0, Color32::from_rgba_unmultiplied(12, 10, 20, 220));
            painter.rect_stroke(r, 14.0, Stroke::new(1.5_f32, Color32::from_rgb(200, 180, 255)));
            painter.text(c - EVec2::new(0.0, 12.0), Align2::CENTER_CENTER, "Trial complete", FontId::proportional(28.0), Color32::WHITE);
            painter.text(c + EVec2::new(0.0, 22.0), Align2::CENTER_CENTER, format!("{:.0}:{:04.1}", (secs / 60.0).floor(), secs % 60.0), FontId::monospace(16.0), Color32::from_rgb(200, 180, 255));
        }
    }
}

impl eframe::App for SandboxApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.read_keyboard(ctx);
        if self.playing {
            // Fixed 60 Hz steps; after a long stall, drop the backlog rather
            // than fast-forwarding through it.
            const STEP: f32 = 1.0 / 60.0;
            const MAX_STEPS: u32 = 4;
            self.sim_accum += ctx.input(|i| i.stable_dt).min(0.1);
            let mut steps = 0;
            while self.sim_accum >= STEP {
                if steps == MAX_STEPS {
                    self.sim_accum = 0.0;
                    break;
                }
                self.step_sim(self.ticks_per_frame);
                self.sim_accum -= STEP;
                steps += 1;
            }
        } else if self.step_once {
            self.step_sim(1);
            self.step_once = false;
        }
        ctx.request_repaint();

        if self.show_ui {
            self.left_panel(ctx);
            if self.mode == Mode::Edit {
                self.inspector(ctx);
            }
        }
        self.canvas(ctx);
    }
}

/// A small hooded mage: cloak, head, eye, swinging legs, and an arm that
/// reaches toward whatever they're casting at. `light` is the world's light
/// at the player (see `Renderer::light_at`), so they darken in caves and
/// warm up beside fire like the terrain around them.
#[allow(clippy::too_many_arguments)]
fn draw_player(painter: &egui::Painter, view: &View, p: &Entity, facing: f32, walk: f32, casting: Option<(f32, f32)>, light: [f32; 3]) {
    let s = view.px;
    let tl = view.to_screen(p.position);
    let size = EVec2::new(p.size.x * s, p.size.y * s);
    let lit = |r: u8, g: u8, b: u8| {
        let ch = |v: u8, m: f32| (v as f32 * m).round().clamp(0.0, 255.0) as u8;
        Color32::from_rgb(ch(r, light[0]), ch(g, light[1]), ch(b, light[2]))
    };
    let cloak = lit(112, 72, 178);
    let cloak_dark = lit(64, 38, 110);
    let skin = lit(240, 214, 180);

    // Legs.
    let swing = walk.sin() * 0.45;
    for (k, off) in [(-1.0, -swing), (1.0, swing)] {
        let hip = tl + EVec2::new(size.x * (0.5 + 0.18 * k), size.y * 0.78);
        let foot = hip + EVec2::new(off * size.x * 0.35, size.y * 0.22);
        painter.line_segment([hip, foot], Stroke::new(s * 0.45, cloak_dark));
    }
    // Cloak body: a trapezoid.
    let top = tl.y + size.y * 0.38;
    let bot = tl.y + size.y * 0.84;
    let body = vec![
        Pos2::new(tl.x + size.x * 0.25, top),
        Pos2::new(tl.x + size.x * 0.75, top),
        Pos2::new(tl.x + size.x * 0.95, bot),
        Pos2::new(tl.x + size.x * 0.05, bot),
    ];
    painter.add(Shape::convex_polygon(body, cloak, Stroke::new(1.0_f32, cloak_dark)));
    // Arm toward the cast target (or resting).
    let shoulder = tl + EVec2::new(size.x * (0.5 + 0.15 * facing), size.y * 0.47);
    let hand = match casting {
        Some((cx, cy)) => {
            let d = view.to_screen(Vec2::new(cx, cy)) - shoulder;
            shoulder + d.normalized() * size.x * 0.6
        }
        None => shoulder + EVec2::new(facing * size.x * 0.18, size.y * 0.22),
    };
    painter.line_segment([shoulder, hand], Stroke::new(s * 0.4, cloak));
    painter.circle_filled(hand, s * 0.28, skin);
    // Head with hood.
    let head_c = tl + EVec2::new(size.x * 0.5, size.y * 0.25);
    let head_r = size.x * 0.3;
    painter.circle_filled(head_c, head_r * 1.25, cloak_dark);
    painter.circle_filled(head_c + EVec2::new(facing * head_r * 0.15, head_r * 0.1), head_r, skin);
    painter.circle_filled(head_c + EVec2::new(facing * head_r * 0.55, 0.0), (head_r * 0.17).max(1.0), Color32::from_rgb(30, 20, 40));
}

fn draw_flag(painter: &egui::Painter, view: &View, base: Vec2, time: f32, done: bool) {
    let bottom = view.to_screen(base);
    let top = view.to_screen(Vec2::new(base.x, base.y - 10.0));
    painter.line_segment([bottom, top], Stroke::new(view.px * 0.35, Color32::from_rgb(220, 210, 200)));
    let col = if done { Color32::from_rgb(120, 230, 140) } else { Color32::from_rgb(200, 180, 255) };
    let w = view.px * 5.0;
    let h = view.px * 3.0;
    let pts: Vec<Pos2> = (0..=8)
        .map(|i| {
            let t = i as f32 / 8.0;
            Pos2::new(top.x + w * t, top.y + (time * 5.0 - t * 4.0).sin() * view.px * 0.5 * t)
        })
        .chain((0..=8).rev().map(|i| {
            let t = i as f32 / 8.0;
            Pos2::new(top.x + w * t, top.y + h * (1.0 - t * 0.5) + (time * 5.0 - t * 4.0).sin() * view.px * 0.5 * t)
        }))
        .collect();
    painter.add(Shape::Path(egui::epaint::PathShape {
        points: pts,
        closed: true,
        fill: col.gamma_multiply(0.85),
        stroke: Stroke::new(1.0_f32, col).into(),
    }));
}
