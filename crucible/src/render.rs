//! Turns a grid into pixels. No GUI dependency, so the same code drives the
//! sandbox, headless snapshots and GIF export.
//!
//! All blending happens in **linear light**: authored colours are sRGB and
//! converted on the way in, and the final image is tone-mapped (a soft
//! per-channel shoulder) and encoded back to sRGB with a little dither.
//! The look is built in layers:
//!
//! 1. **Cells**: each cell becomes a [`Layer`], the light it adds plus how
//!    much of the backdrop shows through it, per channel. Earth darkens
//!    with distance from open air and gets moss on exposed tops (which
//!    heat burns off for good, charring the ground). Water is
//!    lit from above (redder light dies off first, so deep water is dark
//!    blue), lets a little of the backdrop through (as does ice), and foams where it
//!    runs fast. Each cell also sets inputs for the per-pixel effects
//!    ([`Fx`]): steam density, flame strength, heat haze, and glow.
//! 2. **Emission** from hot solids and water glows in place along a
//!    blackbody ramp. Fire and hot gas glow through bloom only, and are
//!    drawn as flames.
//! 3. **Bloom**: the emission plus glow is blurred and added back.
//! 4. **Light map**: sky light pours in from open air and fades into caves.
//!    Fire and hot cells cast coloured light that crosses air, dims in
//!    steam and water and stops at solids. Surfaces, steam, grass and drops
//!    are multiplied by it, and [`Renderer::light_at`] gives it to sprites.
//! 5. **Composition** at `scale` pixels per cell: material boundaries
//!    become anti-aliased contours about one pixel wide, colours blend
//!    smoothly within a material, and detail the grid can't hold is added
//!    per pixel: world-space soil with strata, pebbles and boulders, edges
//!    that catch the sky and a cool rim where they face the moon, and grass
//!    blades swaying on exposed tops (drying, then dying off, on scorched
//!    ground); ice with cloudy depth, wandering cracks, frosted edges and
//!    glints; caustics, froth, a bright surface line glittering in the
//!    moonlight and refraction on water; airborne drops as streaks; steam
//!    as billows broken up by rising noise, thickened by any vapour puffs
//!    the caller hands in ([`Renderer::set_puffs`], e.g. boil bursts, which
//!    [`Vapour`] simulates); flames as tongues of
//!    upward-scrolling turbulence, with embers; and shimmer behind hot air
//!    and shock fronts.
//! 6. **Backdrop**: a night sky with stars and a haloed moon, and three
//!    mountain ranges that scroll with parallax (slower the farther),
//!    with moonlit rims and valley fog; a cave wall underground.

use crate::cell::Material;
use crate::grid::Grid;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Overlay {
    #[default]
    None,
    Temperature,
    Pressure,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderOptions {
    pub overlay: Overlay,
    /// Strength of the bloom pass; 0 disables it.
    pub bloom: f32,
    /// Seconds since start, for flicker and shimmer.
    pub time: f32,
    /// Output pixels per cell side. 1 gives one pixel per cell (the raw
    /// grid); match the on-screen cell size for the crispest result.
    pub scale: usize,
    /// Cells to draw, as `(x0, y0, x1, y1)` (end exclusive); `None` for the
    /// whole grid. A camera showing part of the world only pays for that part.
    pub region: Option<(usize, usize, usize, usize)>,
    /// What the camera actually shows, as `(x0, y0, x1, y1)` in cells with
    /// sub-cell precision. Places the parallax backdrop and the moon, so
    /// they glide with a smoothly moving camera instead of stepping a cell
    /// at a time with `region`. `None`: the region itself.
    pub view: Option<(f32, f32, f32, f32)>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { overlay: Overlay::None, bloom: 1.0, time: 0.0, scale: 1, region: None, view: None }
    }
}

/// A parcel of vapour from outside the grid (a boil burst, say), handed to
/// [`Renderer::set_puffs`]. It is added to the steam density field, so it
/// billows, is lit and merges with other steam exactly like simulated steam.
#[derive(Debug, Clone, Copy)]
pub struct Puff {
    /// Centre, in cells.
    pub x: f32,
    pub y: f32,
    /// Radius, in cells.
    pub radius: f32,
    /// Steam density at the centre, 0..1 (a steam cell is about 0.6).
    pub density: f32,
}

/// Smallest radius a puff is spread over: anything tighter would fall
/// between cell centres. Smaller puffs keep their amount of vapour.
const PUFF_MIN_RADIUS: f32 = 1.1;

/// A parcel of vapour thrown off by boiling water, for callers that keep
/// their own effects: it bursts out, is quickly slowed by the air, swells,
/// thins and drifts upward. Hand each live one's [`Vapour::puff`] to
/// [`Renderer::set_puffs`] every frame.
#[derive(Debug, Clone, Copy)]
pub struct Vapour {
    pub x: f32,
    pub y: f32,
    vx: f32,
    vy: f32,
    age: f32,
    life: f32,
}

/// Rations boil vapour. Water that suddenly flashes to steam throws a burst
/// of puffs; water that keeps boiling is already drawn as the grid's own
/// steam, so it only adds a trickle rather than piling puffs into a solid
/// mass at the source. A bucket of puffs that refills slowly.
#[derive(Debug, Clone, Copy)]
pub struct VapourBudget {
    puffs: f32,
}

impl VapourBudget {
    /// Most puffs one burst can throw.
    const BURST: f32 = 24.0;
    /// Refill per second: a sustained boil keeps about 30 puffs alive.
    const REFILL: f32 = 18.0;

    /// Call once per grid tick with how many cells boiled in it: how many
    /// puffs each of them should throw, on average.
    pub fn per_boil(&mut self, boils: usize) -> f32 {
        let each = if boils == 0 { 0.0 } else { (self.puffs / boils as f32).min(2.0) };
        self.puffs -= each * boils as f32;
        each
    }

    /// Refills over `dt` seconds of the puffs' own time (the `dt` given to
    /// [`Vapour::step`]), so a fast-forwarded grid, ticking many times a
    /// frame, doesn't throw more vapour than the puffs can carry away.
    pub fn refill(&mut self, dt: f32) {
        self.puffs = (self.puffs + Self::REFILL * dt).min(Self::BURST);
    }
}

impl Default for VapourBudget {
    fn default() -> Self {
        Self { puffs: Self::BURST }
    }
}

impl Vapour {
    /// A burst from (x, y) in cells, mostly upward. `rand` is three
    /// independent numbers in 0..1.
    pub fn burst(x: f32, y: f32, rand: [f32; 3]) -> Self {
        // Angle from straight up, within about ±70°.
        let a = (rand[0] - 0.5) * 2.4;
        let speed = 0.05 + 0.12 * rand[1];
        Self { x, y, vx: a.sin() * speed, vy: -a.cos() * speed, age: 0.0, life: 1.3 + 0.9 * rand[2] }
    }

    /// Advances `dt` seconds (at 60 ticks a second, like the grid).
    pub fn step(&mut self, dt: f32) {
        let k = dt * 60.0;
        // Buoyancy against heavy drag: a steady rise of about 4 cells a second.
        self.vy -= 0.005 * k;
        let drag = 0.92f32.powf(k);
        self.vx *= drag;
        self.vy *= drag;
        self.x += self.vx * k;
        self.y += self.vy * k;
        self.age += dt;
    }

    pub fn alive(&self) -> bool {
        self.age < self.life
    }

    /// What to draw now: swells fast at first, thinning as it spreads.
    pub fn puff(&self) -> Puff {
        let t = (self.age / self.life).clamp(0.0, 1.0);
        let swell = 1.0 - (1.0 - t) * (1.0 - t);
        Puff { x: self.x, y: self.y, radius: 0.6 + 2.6 * swell, density: 0.3 * (1.0 - t).powf(1.5) }
    }
}

type Rgb = [f32; 3];
/// Premultiplied colour + coverage, for overlay tints.
type Rgba = [f32; 4];
/// What a cell paints over the backdrop, in linear light: the light it
/// adds (`[0..3]`) and the share of the backdrop that shows through it
/// (`[3..6]`), per channel. An ordinary coverage `a` has `1 - a` in all
/// three; water lets more blue through than red. `[6]` is how much foam
/// water carries, drawn as froth per pixel rather than per cell.
type Layer = [f32; 7];

const CLEAR: Layer = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];

/// Pressure rise between two rendered frames (as a fraction of an
/// atmosphere) that starts to flash. Slow build-ups stay dark.
const SHOCK_THRESHOLD: f32 = 0.25;
/// Per-frame fade of a shock flash.
const SHOCK_DECAY: f32 = 0.8;

/// Cells shaded around the drawn region, for bloom and smoothing to draw on.
const REGION_MARGIN: usize = 8;

/// Share of the boundary vote given to the four nearest cells; the rest
/// goes to the wider B-spline. Above ~0.1 a lone cell still shows.
const LOCAL_VOTE: f32 = 0.25;

/// Width of the anti-aliased band along material boundaries, in output
/// pixels.
const EDGE_PIXELS: f32 = 1.0;

/// Procedural textures repeat every this many cells.
const TILE_CELLS: usize = 64;
/// Texels per cell side of the procedural textures. Built once at this
/// resolution and sampled at whatever scale is drawn, so changing scale
/// doesn't rebuild them. Lower on the web, where building is
/// single-threaded and scales stay low.
#[cfg(not(target_arch = "wasm32"))]
const TEX_RES: usize = 16;
#[cfg(target_arch = "wasm32")]
const TEX_RES: usize = 8;

/// Share of the backdrop seen through a body of water.
const WATER_SEE_THROUGH: Rgb = [0.16, 0.42, 0.6];
/// Per-cell loss of light with depth below the surface: red goes first.
const WATER_FALLOFF: Rgb = [0.22, 0.075, 0.035];
/// Airborne water thinner than this (fraction of a cell) draws as mist.
const MIST_AMOUNT: f32 = 0.5;
/// Water speed (cells/tick) where foam starts, and where it's full.
const FOAM_SPEED: (f32, f32) = (1.5, 5.0);

/// Material groups whose boundaries are drawn as smooth contours. Within a
/// group colours blend freely (steam into air, fire into smoke); between
/// groups the edge stays sharp.
const GAS: u8 = 0;
const LIQUID: u8 = 1;
const EARTH: u8 = 2;
const ICE: u8 = 3;

fn class_of(m: Material) -> u8 {
    match m {
        Material::Air | Material::Steam | Material::Fire => GAS,
        Material::Water => LIQUID,
        Material::Earth => EARTH,
        Material::Ice => ICE,
    }
}

/// Per-cell inputs to the effects drawn per pixel rather than per cell.
#[derive(Clone, Copy, Default)]
struct Fx {
    /// Light that feeds bloom but isn't drawn in place (fire and hot gas
    /// show as flames instead of glowing squares).
    glow: Rgb,
    /// Steam coverage, 0..1.
    steam: f32,
    /// Flame strength: 1 in fire, less in very hot gas, and reaching a few
    /// cells up above both.
    flame: f32,
    /// How strongly hot air bends light passing through it, 0..1.
    haze: f32,
}

/// Bits in `Renderer::fx_near`: which per-pixel effects might reach a cell.
const FX_STEAM: u8 = 1;
const FX_FLAME: u8 = 2;
const FX_HAZE: u8 = 4;
/// How far (in cells) an effect can reach from the cells that hold it,
/// counting noise displacement and the smoothing kernel.
const FX_REACH: usize = 2;

/// Cells around the drawn region the light map covers: lights this far
/// off screen still reach into view.
const LIGHT_MARGIN: usize = 24;
/// How strongly point light (fire, hot matter) brightens what it falls on,
/// relative to open-sky ambient.
const LIGHT_GAIN: f32 = 2.6;
/// Ambient never drops below these: open cells under cover (caves), and
/// solid ground (whose cut face must stay readable).
const CAVE_AMBIENT: f32 = 0.18;
const SOLID_AMBIENT: f32 = 0.45;

/// Bits in `Renderer::block_flags`, describing the 4×4 cells a run of
/// output pixels blends (see `Renderer::classify_blocks`).
const B_CLEAR: u8 = 1;
const B_OPAQUE: u8 = 2;
const B_UNIFORM: u8 = 4;
const B_CAVE: u8 = 8;
const B_LIT: u8 = 16;

/// The mountain ranges behind the world, far to near. Each scrolls at
/// `parallax` times the camera's speed (1 would be glued to the world)
/// and sits `base` of the way down the world, up to `height` cells taller
/// at its peaks.
struct Range {
    parallax: f32,
    base: f32,
    height: f32,
    /// Silhouette colour (sRGB), before fog.
    colour: Rgb,
    /// How much valley fog fills its lower slopes.
    fog: f32,
    /// Strength of the moonlit rim along slopes facing the moon.
    rim: f32,
}

const RANGES: [Range; 3] = [
    Range { parallax: 0.1, base: 0.74, height: 20.0, colour: [0.12, 0.11, 0.22], fog: 0.35, rim: 0.07 },
    Range { parallax: 0.25, base: 0.8, height: 12.0, colour: [0.075, 0.065, 0.13], fog: 0.35, rim: 0.08 },
    Range { parallax: 0.45, base: 0.87, height: 8.0, colour: [0.04, 0.035, 0.07], fog: 0.2, rim: 0.04 },
];
/// How far (cells) below a ridge line its moonlit rim reaches.
const RIM_REACH: f32 = 0.7;
/// Vertical parallax relative to horizontal: distant ranges drift down
/// less than the world when the camera drops, but not by the full amount
/// (which would sink them behind the ground in a low, close-up view).
const VERTICAL_PARALLAX: f32 = 0.35;
/// Stars and the sky gradient scroll at this share of camera speed.
const SKY_PARALLAX: f32 = 0.1;
/// Screen-space direction the moonlight comes from (x right, y down).
const MOON_DIR: [f32; 2] = [0.45, -0.893];
/// How far the moon's glow reaches, in moon radii.
const HALO_RADII: f32 = 5.5;
/// Moonlight's colour relative to the neutral sky ambient: cool.
const MOON_TINT: Rgb = [0.8, 0.92, 1.15];

/// Ground temperature (K) at which grass starts to dry, and where it has
/// burnt off completely.
const SCORCH_TEMP: (f32, f32) = (340.0, 600.0);

/// A star this frame, at cell-centre coordinates in the world image.
#[derive(Clone, Copy)]
struct Star {
    pos: [f32; 2],
    bright: f32,
}

/// A rising ember, `(x, y)` in cell-centre coordinates.
#[derive(Clone, Copy)]
struct Spark {
    pos: [f32; 2],
    heat: f32,
}

/// An airborne drop, drawn as a tapered streak from `tail` to `head`
/// (cell-centre coordinates) instead of as a blob in the water field.
#[derive(Clone, Copy)]
struct Drop {
    head: [f32; 2],
    tail: [f32; 2],
    radius: f32,
    /// Bounding box, `(x0, y0, x1, y1)` in cell-centre coordinates.
    bounds: [f32; 4],
}

/// Reusable buffers, so rendering a frame doesn't allocate. Also remembers
/// last frame's pressure field, which is how shocks are detected.
#[derive(Default)]
pub struct Renderer {
    // Per cell.
    fg: Vec<Layer>,
    emit: Vec<Rgb>,
    bloom: Vec<Rgb>,
    scratch: Vec<Rgb>,
    tint: Vec<Rgba>,
    class: Vec<u8>,
    prev_pressure: Vec<f32>,
    pressure_now: Vec<f32>,
    pressure_tmp: Vec<f32>,
    flash: Vec<f32>,
    /// Per column: how many solid cells are stacked directly above each
    /// cell (0 for exposed tops), and whether there's solid ground anywhere
    /// above (air under it is a cave).
    solid_run: Vec<u16>,
    covered: Vec<f32>,
    /// Distance from each solid cell to the nearest open (non-solid) cell,
    /// in thirds of a cell (3-4 chamfer); 0 for open cells.
    open_dist: Vec<u16>,
    drops: Vec<Drop>,
    /// Light map, per cell: what a surface's colour is multiplied by.
    /// 1 is open-sky ambient; caves are darker, fire-lit ground brighter
    /// and warmer. Valid over `light_rect`.
    light: Vec<Rgb>,
    light_rect: (usize, usize, usize, usize),
    light_width: usize,
    /// Scratch for the light pass: point light (rgb) and sky light.
    light_tmp: Vec<[f32; 4]>,
    light_blur: Vec<Rgb>,
    /// Per 4×4 block, indexed by its top-left-but-one cell `(x0, y0)` as
    /// `(y0 + 1) * (w + 1) + x0 + 1` (x0, y0 may be -1): `B_*` flags, and
    /// the `FX_*` effects that may reach its four central cells.
    block_flags: Vec<u8>,
    block_fx: Vec<u8>,
    fx: Vec<Fx>,
    /// Per cell, `FX_*` bits for effects within `FX_REACH` cells.
    fx_near: Vec<u8>,
    fx_tmp: Vec<u8>,
    /// The `Fx` fields the composer samples, as flat arrays (denser in
    /// cache than reading them out of `fx`).
    steam_f: Vec<f32>,
    flame_f: Vec<f32>,
    haze_f: Vec<f32>,
    steam_tmp: Vec<f32>,
    /// Vapour from [`Renderer::set_puffs`], drawn every frame until replaced.
    puffs: Vec<Puff>,
    sparks: Vec<Spark>,
    /// How burnt each earth cell's surface is, 0..1: the most heat it has
    /// seen, remembered across frames so grass doesn't grow back on
    /// scorched ground. Cleared where a cell stops being earth, and by
    /// [`Renderer::reset_history`].
    scorch: Vec<f32>,
    /// `scorch` as the grass samples it: earth cells' own value, and air
    /// cells take the earth below them (where the blades grow).
    scorch_f: Vec<f32>,
    // Backdrop, per output column / row.
    /// Per output column from `ridge_px0`: each range's ridge line (cells
    /// from the top, in the world image) then its moonlit-rim strength.
    ridges: Vec<[f32; 6]>,
    ridge_px0: usize,
    /// The ridge lines at every few columns, which `ridges` joins up.
    ridge_coarse: Vec<[f32; 3]>,
    /// Per output row from `sky_row0`, in linear light: sky, then each
    /// range's colour.
    sky_rows: Vec<[Rgb; 4]>,
    sky_row0: usize,
    stars: Vec<Star>,
    /// Moon centre (cell-centre coordinates) and radius, in cells.
    moon: [f32; 3],
    /// Interpolation weights for each pixel position within a cell.
    phases: Vec<Phase>,
    /// World-space textures, one tile of `TILE_CELLS` cells square at the
    /// current scale. Rebuilt only when the scale changes.
    /// Soil detail: a colour multiplier (grain, strata, contact shadows)
    /// in `[0..3]`, then stone coverage and stone brightness.
    soil_tex: Vec<[f32; 5]>,
    cave_tex: Vec<f32>,
    foam_tex: Vec<f32>,
    /// Brightness multiplier for ice: cloudy depth and crack lines.
    ice_tex: Vec<f32>,
    /// For each pixel column within a texture tile at the current scale,
    /// the texel column it samples; `tex_cols_scale` is that scale.
    tex_cols: Vec<u32>,
    tex_cols_scale: usize,
    out_w: usize,
    out_h: usize,
    region: (usize, usize, usize, usize),
    pub pixels: Vec<[u8; 4]>,
}

impl Renderer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Size of the last rendered image, in pixels.
    pub fn size(&self) -> (usize, usize) {
        (self.out_w, self.out_h)
    }

    /// Forgets what earlier frames left behind (scorched ground, shock
    /// flashes). Call when a new level replaces the grid.
    pub fn reset_history(&mut self) {
        self.scorch.clear();
        self.prev_pressure.clear();
        self.flash.clear();
    }

    /// Sets the vapour puffs drawn with the steam from the next frame on
    /// (replacing the previous set). Call every frame with the live puffs.
    pub fn set_puffs(&mut self, puffs: impl IntoIterator<Item = Puff>) {
        self.puffs.clear();
        self.puffs.extend(puffs);
    }

    /// Cells covered by the last rendered image, as `(x0, y0, x1, y1)`.
    pub fn region(&self) -> (usize, usize, usize, usize) {
        self.region
    }

    /// Light falling at grid position (x, y) in the last rendered frame, as
    /// a per-channel multiplier for sRGB colours (1 = open-sky ambient), so
    /// sprites drawn over the world can be lit like it. 1 outside the area
    /// the light map covered.
    pub fn light_at(&self, x: f32, y: f32) -> [f32; 3] {
        let (x0, y0, x1, y1) = self.light_rect;
        let w = self.light_width;
        if self.light.is_empty() || x1 <= x0 + 1 || y1 <= y0 + 1 {
            return [1.0; 3];
        }
        // Cell centres sit at +0.5.
        let (u, v) = ((x - 0.5).clamp(x0 as f32, (x1 - 1) as f32 - 1e-3), (y - 0.5).clamp(y0 as f32, (y1 - 1) as f32 - 1e-3));
        let (cx, cy) = (u as usize, v as usize);
        let (fx, fy) = (u - cx as f32, v - cy as f32);
        let at = |x: usize, y: usize| self.light[y * w + x];
        let top = mix(at(cx, cy), at((cx + 1).min(x1 - 1), cy), fx);
        let bottom = mix(at(cx, (cy + 1).min(y1 - 1)), at((cx + 1).min(x1 - 1), (cy + 1).min(y1 - 1)), fx);
        // Linear-light multiplier → sRGB multiplier.
        mix(top, bottom, fy).map(|m| m.max(0.0).powf(1.0 / 2.2).min(3.0))
    }

    /// Renders `grid` into `self.pixels`: row-major, `size()` pixels, which
    /// is the drawn region's size in cells times `opts.scale`.
    pub fn render(&mut self, grid: &Grid, opts: &RenderOptions) -> &[[u8; 4]] {
        let (w, h) = (grid.width(), grid.height());
        let n = w * h;
        let s = opts.scale.max(1);
        let (rx0, ry0, rx1, ry1) = match opts.region {
            Some((x0, y0, x1, y1)) => {
                let (x1, y1) = (x1.min(w), y1.min(h));
                (x0.min(x1.saturating_sub(1)), y0.min(y1.saturating_sub(1)), x1.max(1), y1.max(1))
            }
            None => (0, 0, w, h),
        };
        self.region = (rx0, ry0, rx1, ry1);
        self.out_w = (rx1 - rx0) * s;
        self.out_h = (ry1 - ry0) * s;
        // Cells that need shading: the region plus a margin.
        let (sx0, sx1) = (rx0.saturating_sub(REGION_MARGIN), (rx1 + REGION_MARGIN).min(w));
        let (sy0, sy1) = (ry0.saturating_sub(REGION_MARGIN), (ry1 + REGION_MARGIN).min(h));

        // Shocks are detected on a 3×3-averaged pressure field: a single
        // compressed parcel moving cell to cell barely registers, while a
        // real blast front (many cells at once) flashes.
        self.pressure_now.clear();
        self.pressure_now.extend(grid.cells().iter().map(tracked_pressure));
        self.pressure_tmp.resize(n, 0.0);
        box_blur_scalar(&mut self.pressure_now, &mut self.pressure_tmp, w, h);
        if self.prev_pressure.len() != n {
            self.prev_pressure = self.pressure_now.clone();
            self.flash = vec![0.0; n];
        }
        self.fg.resize(n, CLEAR);
        self.emit.resize(n, [0.0; 3]);
        self.bloom.resize(n, [0.0; 3]);
        self.scratch.resize(n, [0.0; 3]);
        self.class.resize(n, GAS);
        self.solid_run.resize(n, 0);
        self.covered.resize(n, 0.0);
        self.open_dist.resize(n, 0);
        self.fx.resize(n, Fx::default());
        self.fx_near.resize(n, 0);
        self.fx_tmp.resize(n, 0);
        self.steam_f.resize(n, 0.0);
        self.flame_f.resize(n, 0.0);
        self.haze_f.resize(n, 0.0);
        self.steam_tmp.resize(n, 0.0);

        // Whole grid, not just the view: these are cheap, and depth shading
        // must not change as the camera reveals more of the world.
        self.scan_columns(grid);
        self.distance_to_open(grid);
        let cells = grid.cells();
        for i in 0..n {
            let p = self.pressure_now[i];
            let jump = (p - self.prev_pressure[i]) / 101_325.0;
            let hit = ((jump - SHOCK_THRESHOLD) * 0.5).clamp(0.0, 1.0);
            self.flash[i] = (self.flash[i] * SHOCK_DECAY).max(hit);
            self.prev_pressure[i] = p;
            self.class[i] = class_of(cells[i].material);
        }
        // Scorch: the hottest each earth cell (or the air on it) has been.
        if self.scorch.len() != n {
            self.scorch.clear();
            self.scorch.resize(n, 0.0);
        }
        for i in 0..n {
            let c = &cells[i];
            if c.material != Material::Earth {
                self.scorch[i] = 0.0;
                continue;
            }
            let mut heat = c.temperature;
            if i >= w {
                let a = &cells[i - w];
                if a.material == Material::Fire {
                    heat = heat.max(SCORCH_TEMP.1);
                } else if !a.props().is_solid {
                    heat = heat.max(a.temperature);
                }
            }
            let burn = ((heat - SCORCH_TEMP.0) / (SCORCH_TEMP.1 - SCORCH_TEMP.0)).clamp(0.0, 1.0);
            self.scorch[i] = self.scorch[i].max(burn);
        }
        self.scorch_f.resize(n, 0.0);
        for y in sy0..sy1 {
            for x in sx0..sx1 {
                let i = y * w + x;
                self.scorch_f[i] = if self.class[i] == EARTH {
                    self.scorch[i]
                } else if y + 1 < h && self.class[i + w] == EARTH {
                    self.scorch[i + w]
                } else {
                    0.0
                };
            }
        }

        // 1. Shade the cells in and around the region. Rows are independent:
        //    parallel on native, serial on the web.
        let mut fg = std::mem::take(&mut self.fg);
        let mut emit = std::mem::take(&mut self.emit);
        let mut fx = std::mem::take(&mut self.fx);
        {
            let this = &*self;
            let flash_col = lin([0.75, 0.88, 1.0]);
            type Rows<'a> = ((&'a mut [Layer], &'a mut [Rgb]), &'a mut [Fx]);
            let shade_row = |(y, ((frow, erow), xrow)): (usize, Rows)| {
                if y < sy0 || y >= sy1 {
                    return;
                }
                for x in sx0..sx1 {
                    let i = y * w + x;
                    let (f, e, mut x_fx) = this.shade(grid, x, y, opts.time);
                    // A shock front bends light like a lens and gives off a
                    // soft glow, rather than lighting up cell by cell.
                    let flash = this.flash[i];
                    if flash > 0.01 {
                        x_fx.glow = add(x_fx.glow, scale(flash_col, flash * 0.25));
                        x_fx.haze = x_fx.haze.max(flash);
                    }
                    frow[x] = f;
                    erow[x] = e;
                    xrow[x] = x_fx;
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                fg.par_chunks_mut(w).zip(emit.par_chunks_mut(w)).zip(fx.par_chunks_mut(w)).enumerate().for_each(shade_row);
            }
            #[cfg(target_arch = "wasm32")]
            fg.chunks_mut(w).zip(emit.chunks_mut(w)).zip(fx.chunks_mut(w)).enumerate().for_each(shade_row);
        }
        self.fg = fg;
        self.emit = emit;
        self.fx = fx;

        // Lone drops in the air leave the water field and become streaks;
        // thin airborne water becomes mist.
        self.drops.clear();
        if s > 1 {
            self.extract_drops(grid, (sx0, sy0, sx1, sy1), s);
        }
        self.add_puffs((sx0, sy0, sx1, sy1), w);
        self.soften_steam((sx0, sy0, sx1, sy1), w);
        self.spread_flames((sx0, sy0, sx1, sy1), w);
        self.mark_fx((sx0, sy0, sx1, sy1), w);
        self.sparks.clear();
        if s > 1 {
            self.light_sparks(grid, (sx0, sy0, sx1, sy1), opts.time);
        }

        // 2. Bloom: three box-blur passes ≈ a round Gaussian halo (two
        //    leave it visibly square), over the shaded cells (the margin
        //    covers its reach).
        if opts.bloom > 0.0 {
            for y in sy0..sy1 {
                let row = y * w;
                for i in row + sx0..row + sx1 {
                    self.bloom[i] = add(self.emit[i], self.fx[i].glow);
                }
            }
            for r in [3, 3, 2] {
                box_blur(&mut self.bloom, &mut self.scratch, w, (sx0, sy0, sx1, sy1), r);
            }
        }

        // 3. Overlay tint per cell (premultiplied), if any.
        self.tint.clear();
        if opts.overlay != Overlay::None {
            self.tint.extend(cells.iter().map(|c| {
                let (col, a) = match opts.overlay {
                    Overlay::None => ([0.0; 3], 0.0),
                    Overlay::Temperature => (heatmap_temperature(c.temperature), 0.6),
                    Overlay::Pressure if c.props().is_solid => ([0.0; 3], 0.0),
                    Overlay::Pressure => heatmap_pressure(c.pressure),
                };
                let col = lin(col);
                [col[0] * a, col[1] * a, col[2] * a, a]
            }));
        }

        self.classify_blocks(grid, (rx0, ry0, rx1, ry1), opts.bloom > 0.0);
        self.light_pass(grid, (rx0, ry0, rx1, ry1), opts.time);

        // 4. Backdrop geometry, once per output column and row.
        self.place_backdrop(w, h, s, (rx0, ry0, rx1, ry1), opts);

        // 5. Compose the output image.
        self.phases.clear();
        self.phases.extend((0..s).map(|r| Phase::new(r, s)));
        if self.soil_tex.is_empty() {
            self.build_textures(TEX_RES);
        }
        if self.tex_cols_scale != s {
            self.tex_cols_scale = s;
            self.tex_cols = (0..TILE_CELLS * s).map(|t| texel_of(t, s) as u32).collect();
        }
        let (rw, rh) = (self.out_w, self.out_h);
        self.pixels.resize(rw * rh, [0, 0, 0, 255]);
        let mut pixels = std::mem::take(&mut self.pixels);
        {
            let this = &*self;
            let (gx0, gy0) = (rx0 * s, ry0 * s);
            let row = |(r, prow): (usize, &mut [[u8; 4]])| this.compose_row(w, h, s, gx0, gy0 + r, prow, opts);
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                pixels.par_chunks_mut(rw).enumerate().for_each(row);
            }
            #[cfg(target_arch = "wasm32")]
            pixels.chunks_mut(rw).enumerate().for_each(row);
        }
        self.pixels = pixels;
        &self.pixels
    }

    /// Composes one row of output pixels: full-world pixel row `py`,
    /// starting at full-world pixel column `gx0`.
    ///
    /// Each pixel sits between four cell centres. Each material group gets
    /// a vote from the cells around it, and the strongest group owns the
    /// pixel, anti-aliased against the runner-up. That turns staircases
    /// into slopes and lone droplets into beads while keeping edges crisp.
    /// Within the winning group, colours blend smoothly.
    ///
    /// A quarter of the vote comes from the four nearest cells (smoothstep
    /// weights, so a lone cell still wins at its own centre), the rest from
    /// a 4×4 cubic B-spline, which sees the wider shape and straightens
    /// staircases. Only groups present in the nearest four can win, so every
    /// pixel has a cell to take its colour from.
    #[allow(clippy::too_many_arguments)]
    fn compose_row(&self, w: usize, h: usize, s: usize, gx0: usize, py: usize, prow: &mut [[u8; 4]], opts: &RenderOptions) {
        let sf = s as f32;
        let ow = w * s;
        let time = opts.time;
        let v = (py as f32 + 0.5) / sf - 0.5;
        let y0 = v.floor() as isize;
        let yp = self.phases[py % s];
        let rows: [usize; 4] = std::array::from_fn(|d| (y0 + d as isize - 1).clamp(0, h as isize - 1) as usize * w);
        let block_row = (y0 + 1) as usize * (w + 1);
        // Nearest four within the 4×4 block, in bilinear order.
        const NEAR: [usize; 4] = [5, 6, 9, 10];
        // `tile` is a texture tile in output pixels; `tex_row` starts this
        // row's texels, and `tex_cols` maps a pixel column within the tile
        // to its texel column.
        let tile = TILE_CELLS * s;
        let tex_row = texel_of(py % tile, s) * TILE_CELLS * TEX_RES;
        let tex_cols = &self.tex_cols;
        let lut = srgb_lut();
        // Stars that reach this row, and the span of it the moon's halo
        // covers (in cell-centre coordinates; empty if none).
        let stars: Vec<&Star> = self.stars.iter().filter(|st| ((v - st.pos[1]) * sf).abs() < 2.0).collect();
        let halo_span = {
            let [mu, mv, mr] = self.moon;
            let (hr, dv) = (mr * HALO_RADII, v - mv);
            if dv.abs() < hr {
                let half = (hr * hr - dv * dv).sqrt();
                (mu - half, mu + half)
            } else {
                (1.0, 0.0)
            }
        };
        // Heat shimmer: the part of the wave that's the same along a row,
        // and the weakest haze that moves a pixel by at least half.
        let row_wave = fsin(v * 5.3 - time * 13.0) * 0.4;
        let min_haze = (0.5 / (0.3 * sf)).max(0.01);
        // This row's sky and mountain-range colours, as sRGB × 255
        // ready for dither (`as u8` after adding [0, 1) rounds).
        let flat_sky = self.sky_rows[py - self.sky_row0].map(|c| tonemap(c).map(|x| lut[(x.clamp(0.0, 1.0) * (LUT_N - 1) as f32) as usize]));
        let cave_col = lin([0.085, 0.06, 0.05]);
        let rim_col = lin([0.75, 0.9, 1.0]);
        let stone_col = lin(STONE);
        let soil_luma = luma(lin([0.34, 0.24, 0.17]));
        let drop_col = scale(lin([0.5, 0.72, 0.95]), 0.45);
        let froth_col = scale(lin([0.82, 0.88, 0.94]), 0.6);
        let drops: Vec<&Drop> = self.drops.iter().filter(|d| v >= d.bounds[1] && v <= d.bounds[3]).collect();
        let sparks: Vec<&Spark> = self.sparks.iter().filter(|p| (v - p.pos[1]).abs() < 0.6).collect();
        let steam_col = lin([0.86, 0.89, 0.94]);
        let steam_at = |u: f32, v: f32| Self::sample_field_dv(&self.steam_f, w, h, u, v);
        let flame_at = |u: f32, v: f32| Self::sample_field(&self.flame_f, w, h, u, v);

        // Per 4×4 block (shared by the run of pixels between the same cell
        // centres): the B-spline sums down each column, split by group.
        // The weights are separable, so a pixel then only needs 4-term sums
        // across. `col_fg` is the layer, `col_w` the vote, `col_dw` its slope.
        let mut last_x0 = isize::MIN;
        let mut nb = [0usize; 16];
        let mut cls = [0u8; 16];
        let mut uniform = true;
        let mut clear = false;
        let mut opaque = false;
        let mut lit = false;
        let mut fx_bits = 0u8;
        let mut sky = false;
        // No drops, embers or overlay on this row: sky pixels can skip
        // straight to the backdrop.
        let plain_row = drops.is_empty() && sparks.is_empty() && self.tint.is_empty();
        let mut col_fg = [[[0.0f32; 7]; 4]; 4];
        let mut col_w = [[0.0f32; 4]; 4];
        let mut col_dw = [[0.0f32; 4]; 4];
        // Walked per pixel instead of divided: px = cell * s + sub, and
        // px mod tile = tx.
        let (mut cell, mut sub, mut tx) = (gx0 / s, gx0 % s, gx0 % tile);
        for (k, out) in prow.iter_mut().enumerate() {
            let px = gx0 + k;
            if k > 0 {
                sub += 1;
                if sub == s {
                    sub = 0;
                    cell += 1;
                }
                tx += 1;
                if tx == tile {
                    tx = 0;
                }
            }
            let xp = self.phases[sub];
            let u = cell as f32 + xp.offset;
            let x0 = cell as isize + xp.base;
            if x0 != last_x0 {
                last_x0 = x0;
                let bi = block_row + (x0 + 1) as usize;
                let flags = self.block_flags[bi];
                fx_bits = self.block_fx[bi];
                clear = flags & B_CLEAR != 0;
                opaque = flags & B_OPAQUE != 0;
                uniform = flags & B_UNIFORM != 0;
                lit = flags & B_LIT != 0;
                sky = clear && fx_bits == 0 && flags & (B_LIT | B_CAVE) == 0;
                if !sky {
                    for dx in 0..4 {
                        let x = (x0 + dx as isize - 1).clamp(0, w as isize - 1) as usize;
                        for dy in 0..4 {
                            let i = rows[dy] + x;
                            nb[dy * 4 + dx] = i;
                            cls[dy * 4 + dx] = self.class[i];
                        }
                    }
                }
                // Only gas is ever clear, so a clear block is uniform and
                // never reads the sums.
                if !clear {
                    col_fg = [[[0.0; 7]; 4]; 4];
                    col_w = [[0.0; 4]; 4];
                    col_dw = [[0.0; 4]; 4];
                    for dx in 0..4 {
                        for dy in 0..4 {
                            let j = dy * 4 + dx;
                            let f = &self.fg[nb[j]];
                            let k = cls[j] as usize;
                            for c in 0..7 {
                                col_fg[k][dx][c] += yp.b[dy] * f[c];
                            }
                            col_w[k][dx] += yp.b[dy];
                            col_dw[k][dx] += yp.db[dy];
                        }
                    }
                }
            }
            // Open sky with nothing in front: just the backdrop. Away from
            // ridge lines and their rims, stars and the moon, it's one of
            // four flat colours, encoded once per row.
            if sky && plain_row {
                let r = &self.ridges[px - self.ridge_px0];
                // The nearest range in front decides; none means sky.
                let mut flat = None;
                let mut behind_range = false;
                for k in (0..3).rev() {
                    let below = v - r[k];
                    let cover = below * sf + 0.5;
                    if cover > 0.0 {
                        behind_range = true;
                        if cover >= 1.0 && (r[3 + k] == 0.0 || below >= RIM_REACH) {
                            flat = Some(k + 1);
                        }
                        break;
                    }
                }
                if !behind_range && !(u >= halo_span.0 && u <= halo_span.1) && !stars.iter().any(|st| ((u - st.pos[0]) * sf).abs() < 2.0) {
                    flat = Some(0);
                }
                let d = hash01(px, py, 23);
                *out = match flat {
                    Some(k) => {
                        let e = flat_sky[k];
                        [(e[0] + d) as u8, (e[1] + d) as u8, (e[2] + d) as u8, 255]
                    }
                    None => encode(lut, tonemap(self.backdrop(px, py, s, v, &stars)), d - 0.5),
                };
                continue;
            }
            let lin_w = [xp.lin[0] * yp.lin[0], xp.lin[1] * yp.lin[0], xp.lin[0] * yp.lin[1], xp.lin[1] * yp.lin[1]];
            let near = NEAR.map(|j| nb[j]);
            // Light falling here, from the light map.
            let illum: Rgb = {
                let l = NEAR.map(|j| self.light[nb[j]]);
                std::array::from_fn(|c| lin_w[0] * l[0][c] + lin_w[1] * l[1][c] + lin_w[2] * l[2][c] + lin_w[3] * l[3][c])
            };
            let across = |col: &[f32; 4], wx: &[f32; 4]| col[0] * wx[0] + col[1] * wx[1] + col[2] * wx[2] + col[3] * wx[3];

            // Who owns this pixel, and where is the nearest boundary?
            let (first, edge) = if s == 1 || uniform {
                (cls[NEAR[0]] as usize, None)
            } else {
                let mut votes = [0.0f32; 4];
                let mut grad = [[0.0f32; 2]; 4];
                let mut present = [false; 4];
                for j in 0..4 {
                    let (bx, by) = (j & 1, j >> 1);
                    let k = cls[NEAR[j]] as usize;
                    votes[k] += LOCAL_VOTE * xp.sm[bx] * yp.sm[by];
                    grad[k][0] += LOCAL_VOTE * xp.dsm[bx] * yp.sm[by];
                    grad[k][1] += LOCAL_VOTE * xp.sm[bx] * yp.dsm[by];
                    present[k] |= lin_w[j] > 0.0;
                }
                for k in 0..4 {
                    if present[k] {
                        votes[k] += (1.0 - LOCAL_VOTE) * across(&col_w[k], &xp.b);
                        grad[k][0] += (1.0 - LOCAL_VOTE) * across(&col_w[k], &xp.db);
                        grad[k][1] += (1.0 - LOCAL_VOTE) * across(&col_dw[k], &xp.b);
                    }
                }
                let mut first = usize::MAX;
                let mut second = usize::MAX;
                for k in 0..4 {
                    if !present[k] {
                        continue;
                    }
                    if first == usize::MAX || votes[k] > votes[first] {
                        second = first;
                        first = k;
                    } else if second == usize::MAX || votes[k] > votes[second] {
                        second = k;
                    }
                }
                let edge = (second != usize::MAX).then(|| {
                    // Distance to the boundary (in cells, positive on
                    // `first`'s side) from the vote margin and its slope,
                    // and which way is "into `first`".
                    let margin = votes[first] - votes[second];
                    let (gx, gy) = (grad[first][0] - grad[second][0], grad[first][1] - grad[second][1]);
                    let slope = (gx * gx + gy * gy).sqrt().max(1e-4);
                    Edge { second, dist: margin / slope, inward_x: gx / slope, inward_y: gy / slope }
                });
                (first, edge)
            };
            let blend = edge.map(|e| (e.second, (0.5 + e.dist * sf / EDGE_PIXELS).min(1.0)));
            let liquid = first == LIQUID as usize || blend.is_some_and(|(k, _)| k == LIQUID as usize);
            let dry = first != LIQUID as usize || blend.is_some_and(|(k, _)| k != LIQUID as usize);

            // Backdrop: open sky, or cave wall under solid ground. Water
            // sees it refracted. (Skipped when everything around is opaque.)
            let cave: f32 = if opaque && !clear { 0.0 } else { (0..4).map(|j| lin_w[j] * self.covered[near[j]]).sum() };
            // `bx` is usually this pixel; refraction and shimmer move it.
            let backdrop_at = |bx: usize| -> Rgb {
                let btx = if bx == px {
                    tx
                } else {
                    // Offsets are under a cell, so one wrap suffices.
                    let r = (tx + bx) as isize - px as isize;
                    (if r < 0 { r + tile as isize } else if r >= tile as isize { r - tile as isize } else { r }) as usize
                };
                let mut bg = self.backdrop(bx, py, s, v, &stars);
                if cave > 0.0 {
                    let wall = mul(scale(cave_col, self.cave_tex[tex_row + tex_cols[btx] as usize]), illum);
                    bg = mix(bg, wall, cave);
                }
                bg
            };
            let mut bg = [0.0f32; 3];
            let mut bg_wet = [0.0f32; 3];
            if !opaque || clear {
                if dry || clear {
                    // Hot air bends what's behind it.
                    let mut bx = px;
                    if fx_bits & FX_HAZE != 0 {
                        let haze: f32 = (0..4).map(|j| lin_w[j] * self.haze_f[near[j]]).sum();
                        // (Skipped where the shift would be under half a pixel.)
                        if haze > min_haze {
                            let wave = fsin(v * 3.1 + time * 9.0 + u * 1.3) * 0.6 + row_wave;
                            bx = (px as f32 + 0.5 + wave * haze * 0.3 * sf).clamp(0.0, ow as f32 - 1.0) as usize;
                        }
                    }
                    bg = backdrop_at(bx);
                }
                if liquid {
                    let wobble = fsin(v * 1.9 + time * 1.6 + u * 0.35) * 0.22 + fsin(u * 0.8 - time * 1.1) * 0.12;
                    let bx = (px as f32 + 0.5 + wobble * sf).clamp(0.0, ow as f32 - 1.0) as usize;
                    bg_wet = backdrop_at(bx);
                }
            }

            // Colour of group `k` here: its cells' layers, smoothly blended
            // (B-spline weights; at scale 1, just the cell itself), over the
            // backdrop, plus per-pixel detail.
            let layer = |k: usize| -> Rgb {
                let is_water = k == LIQUID as usize;
                let back = if is_water { bg_wet } else { bg };
                if clear {
                    return back; // nothing but clear air around: just the backdrop
                }
                let f: Layer = if s == 1 {
                    self.fg[near[0]]
                } else {
                    // Blend only the channels that matter here: an opaque
                    // block hides the backdrop, and only water has foam.
                    // With one group the B-spline weights already sum to 1.
                    let inv = if uniform { 1.0 } else { 1.0 / across(&col_w[k], &xp.b) };
                    let blend = |c: usize| {
                        let col = [col_fg[k][0][c], col_fg[k][1][c], col_fg[k][2][c], col_fg[k][3][c]];
                        across(&col, &xp.b) * inv
                    };
                    let mut f = [blend(0), blend(1), blend(2), 0.0, 0.0, 0.0, 0.0];
                    if !opaque {
                        f[3] = blend(3);
                        f[4] = blend(4);
                        f[5] = blend(5);
                    }
                    if is_water {
                        f[6] = blend(6);
                    }
                    f
                };
                let mut light = mul([f[0], f[1], f[2]], illum);
                // Where this group meets open air: distance to the edge (in
                // cells, positive inside), how much the surface faces up, and
                // how much it faces the moon (none under cover).
                let air_edge = edge.and_then(|e| {
                    let mine = k == first;
                    let other = if mine { e.second } else { first };
                    (other == GAS as usize).then(|| {
                        let sign = if mine { 1.0 } else { -1.0 };
                        let (ix, iy) = (e.inward_x * sign, e.inward_y * sign);
                        let moon = (-(ix * MOON_DIR[0] + iy * MOON_DIR[1])).max(0.0) * (1.0 - cave);
                        (e.dist * sign, iy, moon)
                    })
                });
                if s > 1 && k == EARTH as usize {
                    let t = &self.soil_tex[tex_row + tex_cols[tx] as usize];
                    let soil = mul(light, [t[0], t[1], t[2]]);
                    // Stones are their own grey, but share the soil's depth
                    // shading (relative to plain topsoil).
                    light = if t[3] > 0.0 {
                        let depth = luma(light) / soil_luma;
                        mix(soil, scale(stone_col, t[4] * depth), t[3])
                    } else {
                        soil
                    };
                    // Tops catch the sky, faces toward the moon catch a cool
                    // rim, and undersides of overhangs darken.
                    if let Some((d, up, moon)) = air_edge {
                        let sky_rim = 0.2 * up.max(0.0) * (-(d / 0.12) * (d / 0.12)).exp();
                        let moon_rim = 0.5 * moon * moon * (-(d / 0.2) * (d / 0.2)).exp();
                        light = mul(light, add([1.0 + sky_rim; 3], scale(MOON_TINT, moon_rim)));
                        light = scale(light, 1.0 - 0.4 * (-up).max(0.0) * (-(d / 0.4) * (d / 0.4)).exp());
                    }
                }
                if s > 1 && k == ICE as usize {
                    light = scale(light, self.ice_tex[tex_row + tex_cols[tx] as usize]);
                    // Frosted edges, whitest on top and toward the moon.
                    if let Some((d, up, moon)) = air_edge {
                        let width = (1.5 / sf).max(0.1);
                        let frost = (-(d / width) * (d / width)).exp() * (0.35 + 0.65 * up.max(0.0) + 0.4 * moon);
                        light = add(light, scale(rim_col, frost * 0.45));
                    }
                    light = add(light, scale(rim_col, ice_glint(u, v, time, sf)));
                }
                let mut through = [f[3], f[4], f[5]];
                if s > 1 && is_water {
                    light = scale(light, 0.9 + 0.35 * caustic(u, v, time));
                    // Foam: froth texture, thresholded by how churned the
                    // water is, drifting with time.
                    if f[6] > 0.01 {
                        let drift = (time * 3.0 * sf) as usize % tile;
                        let ft = if tx + drift >= tile { tx + drift - tile } else { tx + drift };
                        let froth = self.foam_tex[tex_row + tex_cols[ft] as usize];
                        let m = smoothstep(((froth - (1.0 - f[6])) / 0.2).clamp(0.0, 1.0));
                        light = mix(light, mul(froth_col, illum), m);
                        through = scale(through, 1.0 - m);
                    }
                    // A bright line where the surface meets the air, strongest
                    // on surfaces facing up, glittering where the moon
                    // catches ripples.
                    if let Some((d, up, moon)) = air_edge {
                        let width = (1.2 / sf).max(0.08);
                        let rim = (-(d / width) * (d / width)).exp() * (0.3 + 0.7 * up.max(0.0));
                        let ripple = noise(u * 5.0 - time * 1.3, time * 0.6, 97);
                        let glitter = smoothstep(((ripple - 0.68) / 0.2).clamp(0.0, 1.0)) * moon;
                        light = add(light, scale(rim_col, rim * (0.55 + 0.9 * glitter)));
                    }
                }
                [back[0] * through[0] + light[0], back[1] * through[1] + light[1], back[2] * through[2] + light[2]]
            };
            let mut c = layer(first);
            if let Some((second, t)) = blend {
                c = mix(layer(second), c, t);
            }

            // Grass on earth that faces open sky.
            if s > 1 && let Some(e) = edge {
                let (gas, earth) = (GAS as usize, EARTH as usize);
                if (first == gas && e.second == earth) || (first == earth && e.second == gas) {
                    // Height above the surface, and how much it faces up.
                    let (d, up) = if first == gas { (e.dist, -e.inward_y) } else { (-e.dist, e.inward_y) };
                    if up > 0.5 && d > -0.1 && d < 0.6 {
                        let burnt: f32 = (0..4).map(|j| lin_w[j] * self.scorch_f[near[j]]).sum();
                        if burnt < 0.97 {
                            c = grass(c, u, d.max(0.0), time, sf, illum, burnt);
                        }
                    }
                }
            }

            // Steam: a smooth density field broken into billows by slowly
            // rising noise, lit from above (a thinner patch above means a
            // lit top, a denser one a shaded underside).
            if s > 1 && fx_bits & FX_STEAM != 0 {
                let gas = GAS as usize;
                let gas_share = match blend {
                    None => (first == gas) as u8 as f32,
                    Some((k, t)) if first == gas => if k == gas { 1.0 } else { t },
                    Some((k, t)) => if k == gas { 1.0 - t } else { 0.0 },
                };
                if gas_share > 0.0 {
                    let n = noise(u * 0.7, v * 0.7 + time * 0.5, 61);
                    let m = fbm(u * 1.9 + time * 0.2, v * 1.9 + time * 0.8, 62);
                    let (su, sv) = (u + (n - 0.5) * 1.0, v + (m - 0.5) * 0.8);
                    let (d, d_dv) = steam_at(su, sv);
                    if d > 0.02 {
                        // How much denser here than 0.7 of a cell above.
                        let lift = 0.7 * d_dv;
                        let puff = d * (0.7 + 0.6 * m);
                        let cover = smoothstep(((puff - 0.05) / 0.45).clamp(0.0, 1.0)) * 0.93 * gas_share;
                        let shade = 0.72 + 0.22 * n + 0.4 * lift.max(0.0) - 0.25 * (-lift).max(0.0);
                        c = mix(c, mul(scale(steam_col, shade), illum), cover);
                    }
                }
            }

            // Light: emission and bloom are smooth everywhere.
            if lit {
                for j in 0..4 {
                    c = add(c, scale(self.emit[near[j]], lin_w[j]));
                    if opts.bloom > 0.0 {
                        c = add(c, scale(self.bloom[near[j]], lin_w[j] * opts.bloom * 0.5));
                    }
                }
            }

            // Flames: the flame field sampled through turbulence that
            // scrolls upward, so tongues lick, split and flicker above the
            // cells that feed them. Colour follows the blackbody ramp:
            // dark red at the fringes, yellow-white in the core.
            if s > 1 && fx_bits & FX_FLAME != 0 {
                // Turbulence stretched vertically, so it breaks the flame
                // into upright tongues.
                let n1 = fbm(u * 1.5, v * 0.55 + time * 2.4, 71);
                let n2 = noise(u * 3.0 + 3.1, v * 1.2 + time * 4.2, 72);
                let f = flame_at(u + (n1 - 0.5) * 0.9, v + (n2 - 0.5) * 0.6 + 0.35);
                let heat = f * (0.5 + 1.0 * n1) - 0.12 * n2;
                let i = smoothstep(((heat - 0.28) / 0.55).clamp(0.0, 1.0));
                if i > 0.0 {
                    c = add(c, scale(lin(blackbody(820.0 + 1500.0 * i)), 0.25 + 1.3 * i));
                }
            }

            // Embers: tiny hot points with a faint halo.
            for p in &sparks {
                let (dx, dy) = (u - p.pos[0], v - p.pos[1]);
                let d2 = dx * dx + dy * dy;
                if d2 > 0.36 {
                    continue;
                }
                let r = (0.09f32).max(0.7 / sf);
                let core = ((r - d2.sqrt()) * sf + 0.5).clamp(0.0, 1.0);
                let halo = (-d2 / 0.05).exp() * 0.4;
                c = add(c, scale(lin(blackbody(1300.0 + 700.0 * p.heat)), (core * 2.2 + halo) * p.heat));
            }

            // Airborne drops: tapered streaks, brightest at the head.
            for d in &drops {
                if u < d.bounds[0] || u > d.bounds[2] {
                    continue;
                }
                let (ax, ay) = (d.tail[0], d.tail[1]);
                let (dx, dy) = (d.head[0] - ax, d.head[1] - ay);
                let l2 = dx * dx + dy * dy;
                let t = if l2 > 0.0 { (((u - ax) * dx + (v - ay) * dy) / l2).clamp(0.0, 1.0) } else { 1.0 };
                let (qx, qy) = (u - ax - dx * t, v - ay - dy * t);
                let r = d.radius * (0.35 + 0.65 * t);
                let cov = ((r - (qx * qx + qy * qy).sqrt()) * sf + 0.5).clamp(0.0, 1.0) * (0.15 + 0.85 * t * t);
                if cov > 0.0 {
                    c = mix(c, add(scale(c, 0.5), mul(drop_col, illum)), cov);
                }
            }

            if !self.tint.is_empty() {
                let mut t = [0.0f32; 4];
                for j in 0..4 {
                    let tj = self.tint[near[j]];
                    for k in 0..4 {
                        t[k] += tj[k] * lin_w[j];
                    }
                }
                c = add(scale(c, 1.0 - t[3]), [t[0], t[1], t[2]]);
            }
            *out = encode(lut, tonemap(c), hash01(px, py, 23) - 0.5);
        }
    }

    /// Lays out this frame's backdrop: where each mountain range's ridge
    /// runs across the drawn columns (shifted for parallax) and how
    /// strongly the moon catches it, the sky and range colours down each
    /// row, the stars, and the moon.
    fn place_backdrop(&mut self, w: usize, h: usize, s: usize, region: (usize, usize, usize, usize), opts: &RenderOptions) {
        let sf = s as f32;
        let (wf, hf) = (w as f32, h as f32);
        let (rx0, ry0, rx1, ry1) = region;
        let (vx0, vy0, vx1, vy1) = opts.view.unwrap_or((rx0 as f32, ry0 as f32, rx1 as f32, ry1 as f32));
        let (vw, vh) = ((vx1 - vx0).max(1.0), (vy1 - vy0).max(1.0));
        let centre = [(vx0 + vx1) * 0.5, (vy0 + vy1) * 0.5];
        // The ranges are laid out for a camera centred across the world and
        // low down, where play views sit; elsewhere they shift by parallax.
        let cam = [centre[0] - wf * 0.5, centre[1] - 0.75 * hf];
        let shift = |k: f32| [(1.0 - k) * cam[0], (1.0 - k) * VERTICAL_PARALLAX * cam[1]];

        // Ridge lines over the drawn columns (plus a cell each side, which
        // refraction can reach): sampled four times a cell and joined by
        // straight lines, which the peaks' straight flanks don't mind.
        let px0 = rx0.saturating_sub(1) * s;
        let px1 = (rx1 + 1).min(w) * s;
        let step = (s / 4).max(1);
        self.ridge_coarse.clear();
        for i in 0..=(px1 - px0).div_ceil(step) {
            let u = ((px0 + i * step) as f32 + 0.5) / sf - 0.5;
            self.ridge_coarse.push(std::array::from_fn(|k| {
                let sh = shift(RANGES[k].parallax);
                RANGES[k].base * hf + sh[1] - RANGES[k].height * range_profile(k, u - sh[0])
            }));
        }
        self.ridge_px0 = px0;
        self.ridges.clear();
        for o in 0..px1 - px0 {
            let (a, b) = (self.ridge_coarse[o / step], self.ridge_coarse[o / step + 1]);
            let t = (o % step) as f32 / step as f32;
            self.ridges.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, 0.0, 0.0, 0.0]);
        }
        // Moonlit rims, from each ridge's slope: brightest on slopes that
        // face the moon, faint on flat crests.
        let n = self.ridges.len();
        for i in 0..n {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
            let span = ((b - a) as f32 / sf).max(1e-3);
            for k in 0..3 {
                let slope = (self.ridges[b][k] - self.ridges[a][k]) / span;
                // Outward normal (slope, -1) / len, against the moonlight.
                let facing = (slope * MOON_DIR[0] - MOON_DIR[1]) / (1.0 + slope * slope).sqrt();
                let t = ((facing - 0.87) / 0.13).clamp(0.0, 1.0);
                self.ridges[i][3 + k] = RANGES[k].rim * t * t;
            }
        }

        // Down each row: the sky gradient (nearly fixed to the screen) and
        // each range's colour, fogged toward its foot.
        let sky_dy = (1.0 - SKY_PARALLAX) * (centre[1] - hf * 0.5);
        let haze = [0.21, 0.16, 0.29];
        self.sky_rows.clear();
        self.sky_row0 = ry0 * s;
        for py in ry0 * s..ry1 * s {
            let v = (py as f32 + 0.5) / sf - 0.5;
            let t = ((v - sky_dy) / hf).clamp(0.0, 1.0);
            let mut row = [lin(mix([0.03, 0.04, 0.095], [0.17, 0.10, 0.21], t.powf(1.4))); 4];
            for (k, range) in RANGES.iter().enumerate() {
                let top = range.base * hf + shift(range.parallax)[1] - range.height;
                let fog = smoothstep(((v - top) / range.height).clamp(0.0, 1.0)) * range.fog;
                row[k + 1] = lin(mix(range.colour, haze, fog));
            }
            self.sky_rows.push(row);
        }

        // Stars, fixed to the sky: one in every ~70 sky cells, at a random
        // spot in it, fading out toward the horizon.
        self.stars.clear();
        let star_shift = [(1.0 - SKY_PARALLAX) * (centre[0] - wf * 0.5), sky_dy];
        let (sx0, sx1) = ((vx0 - star_shift[0]).floor() as i64 - 1, (vx1 - star_shift[0]).ceil() as i64 + 1);
        let (sy0, sy1) = ((vy0 - star_shift[1]).floor() as i64 - 1, ((vy1 - star_shift[1]).ceil() as i64 + 1).min((0.62 * hf) as i64));
        for sy in sy0..sy1 {
            let fade = ((0.62 * hf - sy as f32) / (0.2 * hf)).clamp(0.0, 1.0);
            for sx in sx0..sx1 {
                // (Negative coordinates wrap; they only seed the hash.)
                let (hx, hy) = (sx as usize, sy as usize);
                let r = hash01(hx, hy, 7);
                if r < 0.985 {
                    continue;
                }
                let g = (r - 0.985) / 0.015;
                let twinkle = 0.65 + 0.35 * fsin(opts.time * (1.5 + 3.0 * g) + 400.0 * r);
                let pos = [sx as f32 + hash01(hx, hy, 8) + star_shift[0], sy as f32 + hash01(hx, hy, 9) + star_shift[1]];
                self.stars.push(Star { pos, bright: (0.04 + 0.4 * g * g) * twinkle * fade });
            }
        }

        // The moon hangs high in the upper right of the view.
        self.moon = [vx0 + 0.76 * vw, vy0 + 0.12 * vh, 0.022 * vw];
    }

    /// Open-sky backdrop at output pixel (px, py), in linear light: night
    /// gradient, stars (`stars` are those near this row), the moon and its
    /// halo, and three mountain ranges with anti-aliased silhouettes,
    /// moonlit rims and valley fog.
    fn backdrop(&self, px: usize, py: usize, s: usize, v: f32, stars: &[&Star]) -> Rgb {
        // In linear light.
        const MOON_COL: Rgb = [1.05, 1.0, 0.84];
        const HALO_COL: Rgb = [0.5, 0.56, 0.8];
        const RIM_COL: Rgb = [0.55, 0.65, 0.95];
        let sf = s as f32;
        let u = (px as f32 + 0.5) / sf - 0.5;
        let rows = &self.sky_rows[py - self.sky_row0];
        let mut c = rows[0];
        for st in stars {
            let (dx, dy) = ((u - st.pos[0]) * sf, (v - st.pos[1]) * sf);
            let q = 1.0 - (dx * dx + dy * dy) * 0.25;
            if q > 0.0 {
                let b = st.bright * q * q * q;
                c = add(c, [b, b, b * 1.1]);
            }
        }
        let [mu, mv, mr] = self.moon;
        let (du, dv) = (u - mu, v - mv);
        let d2 = du * du + dv * dv;
        let halo_r = mr * HALO_RADII;
        if d2 < halo_r * halo_r {
            // A wide faint glow and a tighter bright one.
            let wide = 1.0 - d2 / (halo_r * halo_r);
            let tight = (1.0 - d2 / (6.25 * mr * mr)).max(0.0);
            c = add(c, scale(HALO_COL, 0.012 * wide * wide * wide + 0.05 * tight * tight * tight * tight));
            let edge = mr + 1.0 / sf;
            if d2 < edge * edge {
                // Disc: darker toward the limb, with grey maria.
                let dist = d2.sqrt();
                let cover = ((mr - dist) * sf + 0.5).clamp(0.0, 1.0);
                let rr = (dist / mr).min(1.0);
                let limb = (1.0 - rr * rr).sqrt();
                let maria = noise(du / mr * 2.2 + 11.3, dv / mr * 2.2 + 5.1, 98);
                let b = (0.72 + 0.28 * limb) * (1.0 - 0.3 * smoothstep(((maria - 0.42) / 0.3).clamp(0.0, 1.0)));
                c = mix(c, scale(MOON_COL, b), cover);
            }
        }
        let r = &self.ridges[(px.max(self.ridge_px0) - self.ridge_px0).min(self.ridges.len() - 1)];
        for k in 0..3 {
            let below = v - r[k];
            let cover = (below * sf + 0.5).clamp(0.0, 1.0);
            if cover > 0.0 {
                let mut col = rows[k + 1];
                if r[3 + k] > 0.0 && below < RIM_REACH {
                    let f = 1.0 - below.max(0.0) / RIM_REACH;
                    col = add(col, scale(RIM_COL, r[3 + k] * f * f * f));
                }
                c = mix(c, col, cover);
            }
        }
        c
    }

    fn scan_columns(&mut self, grid: &Grid) {
        let (w, h) = (grid.width(), grid.height());
        for x in 0..w {
            let mut run = 0u16;
            let mut covered = false;
            for y in 0..h {
                let i = y * w + x;
                let solid = grid.get(x, y).props().is_solid;
                self.solid_run[i] = if solid { run } else { 0 };
                self.covered[i] = if covered { 1.0 } else { 0.0 };
                if solid {
                    run = run.saturating_add(1);
                    covered = true;
                } else {
                    run = 0;
                }
            }
        }
    }

    /// Two-pass 3-4 chamfer distance from every solid cell to the nearest
    /// open one, so depth shading is the same in every direction (a column
    /// scan darkens whatever sits under a pillar).
    fn distance_to_open(&mut self, grid: &Grid) {
        let (w, h) = (grid.width(), grid.height());
        let cells = grid.cells();
        let d = &mut self.open_dist;
        const FAR: u16 = u16::MAX / 2;
        for i in 0..w * h {
            d[i] = if cells[i].props().is_solid { FAR } else { 0 };
        }
        let relax = |d: &mut [u16], i: usize, j: usize, cost: u16| {
            let via = d[j].saturating_add(cost);
            if via < d[i] {
                d[i] = via;
            }
        };
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if d[i] == 0 {
                    continue;
                }
                if x > 0 {
                    relax(d, i, i - 1, 3);
                }
                if y > 0 {
                    relax(d, i, i - w, 3);
                    if x > 0 {
                        relax(d, i, i - w - 1, 4);
                    }
                    if x + 1 < w {
                        relax(d, i, i - w + 1, 4);
                    }
                }
            }
        }
        for y in (0..h).rev() {
            for x in (0..w).rev() {
                let i = y * w + x;
                if d[i] == 0 {
                    continue;
                }
                if x + 1 < w {
                    relax(d, i, i + 1, 3);
                }
                if y + 1 < h {
                    relax(d, i, i + w, 3);
                    if x + 1 < w {
                        relax(d, i, i + w + 1, 4);
                    }
                    if x > 0 {
                        relax(d, i, i + w - 1, 4);
                    }
                }
            }
        }
    }

    /// Like [`Self::sample_field`], plus the field's rate of change
    /// downward (per cell), from the same 16 taps.
    fn sample_field_dv(field: &[f32], w: usize, h: usize, u: f32, v: f32) -> (f32, f32) {
        let (fu, fv) = (ffloor(u), ffloor(v));
        let (bx, by, dby) = (bspline(u - fu), bspline(v - fv), bspline_slope(v - fv));
        let (x0, y0) = (fu as isize - 1, fv as isize - 1);
        let (mut sum, mut slope) = (0.0, 0.0);
        for dy in 0..4 {
            let row = (y0 + dy as isize).clamp(0, h as isize - 1) as usize * w;
            let mut acc = 0.0;
            for (dx, wx) in bx.iter().enumerate() {
                let x = (x0 + dx as isize).clamp(0, w as isize - 1) as usize;
                acc += wx * field[row + x];
            }
            sum += by[dy] * acc;
            slope += dby[dy] * acc;
        }
        (sum, slope)
    }

    /// Builds the light map over the region plus `LIGHT_MARGIN`.
    ///
    /// Two kinds of light, both spread by max-propagation (two raster
    /// sweeps, like a distance transform), so each cell gets the brightest
    /// light that can reach it, dimmed per cell it passed through:
    ///
    /// - **Sky**: open cells under open sky are fully lit; light leaks
    ///   from there into cave mouths and fades inside. It soaks slowly
    ///   into solid ground so a cross-section stays readable.
    /// - **Point light** from fire and anything hot, by blackbody colour.
    ///   It crosses air, dims in steam and water, and stops at solids,
    ///   lighting their surfaces.
    ///
    /// Two blur passes then round off the propagation's octagonal shapes.
    fn light_pass(&mut self, grid: &Grid, rect: (usize, usize, usize, usize), time: f32) {
        let (w, h) = (grid.width(), grid.height());
        let (rx0, ry0, rx1, ry1) = rect;
        let (x0, y0) = (rx0.saturating_sub(LIGHT_MARGIN), ry0.saturating_sub(LIGHT_MARGIN));
        let (x1, y1) = ((rx1 + LIGHT_MARGIN).min(w), (ry1 + LIGHT_MARGIN).min(h));
        self.light_rect = (x0, y0, x1, y1);
        self.light_width = w;
        self.light.resize(w * h, [1.0; 3]);
        self.light_tmp.resize(w * h, [0.0; 4]);
        self.light_blur.resize(w * h, [0.0; 3]);
        let cells = grid.cells();
        // How much light passing through each cell carries on: point
        // light, sky light.
        let carry = |i: usize| -> (f32, f32) {
            match cells[i].material {
                Material::Air | Material::Fire => (0.9, 0.93),
                Material::Steam => (0.72, 0.85),
                Material::Water => (0.8, 0.95),
                Material::Earth | Material::Ice => (0.0, 0.96),
            }
        };
        let flicker = 0.92 + 0.08 * fsin(time * 13.0) * fsin(time * 7.3 + 1.0);
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                let c = &cells[i];
                let mut src = match c.material {
                    // Firelight on surfaces reads warmer than the flame's
                    // own deep-red blackbody colour.
                    Material::Fire => scale(lin([1.0, 0.62, 0.3]), 1.3 * flicker),
                    _ if c.temperature > 750.0 => scale(lin(blackbody(c.temperature)), 0.6),
                    _ => [0.0; 3],
                };
                if c.material == Material::Air {
                    src = scale(src, 0.4); // hot gas glows faintly
                }
                let sky = if !c.props().is_solid && self.covered[i] == 0.0 { 1.0 } else { 0.0 };
                self.light_tmp[i] = [src[0], src[1], src[2], sky];
            }
        }
        let l = &mut self.light_tmp;
        const DIAG: f32 = std::f32::consts::SQRT_2;
        let relax = |l: &mut [[f32; 4]], i: usize, j: usize, diag: bool| {
            let (mut cp, mut cs) = carry(j);
            if diag {
                cp = cp.powf(DIAG);
                cs = cs.powf(DIAG);
            }
            let (a, b) = (l[j], &mut l[i]);
            for k in 0..3 {
                b[k] = b[k].max(a[k] * cp);
            }
            b[3] = b[3].max(a[3] * cs);
        };
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                if x > x0 {
                    relax(l, i, i - 1, false);
                }
                if y > y0 {
                    relax(l, i, i - w, false);
                    if x > x0 {
                        relax(l, i, i - w - 1, true);
                    }
                    if x + 1 < x1 {
                        relax(l, i, i - w + 1, true);
                    }
                }
            }
        }
        for y in (y0..y1).rev() {
            for x in (x0..x1).rev() {
                let i = y * w + x;
                if x + 1 < x1 {
                    relax(l, i, i + 1, false);
                }
                if y + 1 < y1 {
                    relax(l, i, i + w, false);
                    if x + 1 < x1 {
                        relax(l, i, i + w + 1, true);
                    }
                    if x > x0 {
                        relax(l, i, i + w - 1, true);
                    }
                }
            }
        }
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                let t = self.light_tmp[i];
                let floor = if cells[i].props().is_solid { SOLID_AMBIENT } else { CAVE_AMBIENT };
                let sky = t[3].max(floor);
                self.light[i] = [sky + LIGHT_GAIN * t[0], sky + LIGHT_GAIN * t[1], sky + LIGHT_GAIN * t[2]];
            }
        }
        // Soften: two 3×3 box passes (edges clamp to the rect).
        for _ in 0..2 {
            for y in y0..y1 {
                for x in x0..x1 {
                    let (xa, xb) = (x.saturating_sub(1).max(x0), (x + 1).min(x1 - 1));
                    let i = y * w;
                    self.light_blur[i + x] = scale(add(add(self.light[i + xa], self.light[i + x]), self.light[i + xb]), 1.0 / 3.0);
                }
            }
            for y in y0..y1 {
                let (ya, yb) = (y.saturating_sub(1).max(y0), (y + 1).min(y1 - 1));
                for x in x0..x1 {
                    self.light[y * w + x] = scale(add(add(self.light_blur[ya * w + x], self.light_blur[y * w + x]), self.light_blur[yb * w + x]), 1.0 / 3.0);
                }
            }
        }
    }

    /// Flags for each 4×4 block of cells the composer will blend, once per
    /// frame, so it doesn't redo them for every pixel row.
    fn classify_blocks(&mut self, grid: &Grid, rect: (usize, usize, usize, usize), bloom: bool) {
        let (w, h) = (grid.width(), grid.height());
        let (rx0, ry0, rx1, ry1) = rect;
        let bw = w + 1;
        self.block_flags.resize(bw * (h + 1), 0);
        self.block_fx.resize(bw * (h + 1), 0);
        let at = |x: isize, y: isize| y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize;
        let mut flags = std::mem::take(&mut self.block_flags);
        let mut fxs = std::mem::take(&mut self.block_fx);
        let this = &*self;
        // Rows of blocks are independent: parallel on native, serial on the web.
        let row = |(r, (frow, xrow)): (usize, (&mut [u8], &mut [u8]))| {
            let y0 = r as isize - 1;
            if y0 < ry0 as isize - 1 || y0 >= ry1 as isize {
                return;
            }
            for x0 in rx0 as isize - 1..rx1 as isize {
                let (mut clear, mut opaque, mut uniform) = (true, true, true);
                let first = this.class[at(x0 - 1, y0 - 1)];
                for dy in -1..3 {
                    for dx in -1..3 {
                        let i = at(x0 + dx, y0 + dy);
                        let f = &this.fg[i];
                        clear &= *f == CLEAR;
                        opaque &= f[3].max(f[4]).max(f[5]) <= 0.0;
                        uniform &= this.class[i] == first;
                    }
                }
                let (mut cave, mut lit, mut fx) = (false, false, 0u8);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let i = at(x0 + dx, y0 + dy);
                    let (e, b) = (this.emit[i], this.bloom[i]);
                    cave |= this.covered[i] > 0.0;
                    lit |= e[0] + e[1] + e[2] > 0.0 || (bloom && b[0] + b[1] + b[2] > 1e-4);
                    fx |= this.fx_near[i];
                }
                let bit = |on: bool, b: u8| if on { b } else { 0 };
                let bx = (x0 + 1) as usize;
                frow[bx] = bit(clear, B_CLEAR) | bit(opaque, B_OPAQUE) | bit(uniform, B_UNIFORM) | bit(cave, B_CAVE) | bit(lit, B_LIT);
                xrow[bx] = fx;
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            flags.par_chunks_mut(bw).zip(fxs.par_chunks_mut(bw)).enumerate().for_each(row);
        }
        #[cfg(target_arch = "wasm32")]
        flags.chunks_mut(bw).zip(fxs.chunks_mut(bw)).enumerate().for_each(row);
        self.block_flags = flags;
        self.block_fx = fxs;
    }

    /// Smooth (cubic B-spline) sample of a per-cell field at cell
    /// coordinates (u, v); cell centres sit on integers.
    fn sample_field(field: &[f32], w: usize, h: usize, u: f32, v: f32) -> f32 {
        let (fu, fv) = (ffloor(u), ffloor(v));
        let (bx, by) = (bspline(u - fu), bspline(v - fv));
        let (x0, y0) = (fu as isize - 1, fv as isize - 1);
        let mut sum = 0.0;
        for (dy, wy) in by.iter().enumerate() {
            let row = (y0 + dy as isize).clamp(0, h as isize - 1) as usize * w;
            let mut acc = 0.0;
            for (dx, wx) in bx.iter().enumerate() {
                let x = (x0 + dx as isize).clamp(0, w as isize - 1) as usize;
                acc += wx * field[row + x];
            }
            sum += wy * acc;
        }
        sum
    }

    /// Adds the puffs to the steam field in open cells. Overlapping puffs
    /// add up as optical depth, so a crowd of them thickens into one cloud
    /// that never quite goes solid, rather than stacking up as discs.
    fn add_puffs(&mut self, rect: (usize, usize, usize, usize), w: usize) {
        if self.puffs.is_empty() {
            return;
        }
        let (x0, y0, x1, y1) = rect;
        for y in y0..y1 {
            self.steam_tmp[y * w + x0..y * w + x1].fill(0.0);
        }
        let mut any = false;
        for p in &self.puffs {
            let r = p.radius.max(PUFF_MIN_RADIUS);
            // Same amount of vapour however far it is spread.
            let peak = p.density * (p.radius / r).powi(2);
            if peak <= 1e-3 || !(p.x.is_finite() && p.y.is_finite()) {
                continue;
            }
            let cx0 = ((p.x - r).floor().max(x0 as f32) as usize).min(x1);
            let cx1 = ((p.x + r).ceil().max(0.0) as usize).clamp(x0, x1);
            let cy0 = ((p.y - r).floor().max(y0 as f32) as usize).min(y1);
            let cy1 = ((p.y + r).ceil().max(0.0) as usize).clamp(y0, y1);
            for y in cy0..cy1 {
                let dy = (y as f32 + 0.5 - p.y) / r;
                for x in cx0..cx1 {
                    let dx = (x as f32 + 0.5 - p.x) / r;
                    let q = 1.0 - (dx * dx + dy * dy);
                    if q > 0.0 {
                        self.steam_tmp[y * w + x] += peak * q * q;
                        any = true;
                    }
                }
            }
        }
        if !any {
            return;
        }
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                let depth = self.steam_tmp[i];
                if depth > 0.0 && self.class[i] == GAS {
                    let s = &mut self.fx[i].steam;
                    *s = 1.0 - (1.0 - *s) * (-1.5 * depth).exp();
                }
            }
        }
    }

    /// Widens the steam field a little: a lone steam cell becomes a
    /// larger, fainter puff, and a broken trail of them a continuous wisp,
    /// while the inside of a cloud stays dense.
    fn soften_steam(&mut self, rect: (usize, usize, usize, usize), w: usize) {
        let (x0, y0, x1, y1) = rect;
        for y in y0..y1 {
            for x in x0..x1 {
                let mut sum = 0.0;
                for yy in y.saturating_sub(1).max(y0)..(y + 2).min(y1) {
                    for xx in x.saturating_sub(1).max(x0)..(x + 2).min(x1) {
                        sum += self.fx[yy * w + xx].steam;
                    }
                }
                self.steam_tmp[y * w + x] = sum / 9.0;
            }
        }
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                self.fx[i].steam = (0.6 * self.fx[i].steam).max((self.steam_tmp[i] * 2.0).min(1.0));
            }
        }
    }

    /// Flames rise: each open cell takes a fading share of the flame below
    /// it (and a little from below to the sides), so fire and very hot gas
    /// reach a few cells up. Stops at solids and water.
    fn spread_flames(&mut self, rect: (usize, usize, usize, usize), w: usize) {
        let (x0, y0, x1, y1) = rect;
        for y in (y0..y1.saturating_sub(1)).rev() {
            for x in x0..x1 {
                let i = y * w + x;
                if self.class[i] != GAS {
                    self.fx[i].flame = 0.0;
                    continue;
                }
                let below = self.fx[i + w].flame;
                let left = if x > x0 { self.fx[i + w - 1].flame } else { 0.0 };
                let right = if x + 1 < x1 { self.fx[i + w + 1].flame } else { 0.0 };
                let f = &mut self.fx[i].flame;
                *f = f.max(0.78 * below).max(0.3 * left.max(right));
            }
        }
    }

    /// Fills `fx_near`: which per-pixel effects might reach each cell, so
    /// pixels far from steam, fire and hot air skip them.
    fn mark_fx(&mut self, rect: (usize, usize, usize, usize), w: usize) {
        let (x0, y0, x1, y1) = rect;
        for y in y0..y1 {
            for x in x0..x1 {
                let f = self.fx[y * w + x];
                self.steam_f[y * w + x] = f.steam;
                self.flame_f[y * w + x] = f.flame;
                self.haze_f[y * w + x] = f.haze;
                let bit = |on: bool, b: u8| if on { b } else { 0 };
                self.fx_near[y * w + x] = bit(f.steam > 0.01, FX_STEAM) | bit(f.flame > 0.01, FX_FLAME) | bit(f.haze > 0.01, FX_HAZE);
            }
        }
        // Dilate by FX_REACH: rows into fx_tmp, then columns back.
        for y in y0..y1 {
            for x in x0..x1 {
                let (a, b) = (x.saturating_sub(FX_REACH).max(x0), (x + FX_REACH + 1).min(x1));
                self.fx_tmp[y * w + x] = (a..b).fold(0, |m, xx| m | self.fx_near[y * w + xx]);
            }
        }
        for y in y0..y1 {
            for x in x0..x1 {
                let (a, b) = (y.saturating_sub(FX_REACH).max(y0), (y + FX_REACH + 1).min(y1));
                self.fx_near[y * w + x] = (a..b).fold(0, |m, yy| m | self.fx_tmp[yy * w + x]);
            }
        }
    }

    /// Embers drifting up from fire that has open air above it. Each fire
    /// cell owns a couple, on looping paths set by a hash of its position,
    /// so they need no state between frames.
    fn light_sparks(&mut self, grid: &Grid, rect: (usize, usize, usize, usize), time: f32) {
        let w = grid.width();
        let (x0, y0, x1, y1) = rect;
        for y in y0.max(1)..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                if grid.get(x, y).material != Material::Fire || self.class[i - w] != GAS || grid.get(x, y - 1).material == Material::Fire {
                    continue;
                }
                for k in 0..2 {
                    let key = x * 2 + k;
                    let h = hash01(key, y, 81);
                    let period = 1.2 + 1.3 * h;
                    let phase = (time / period + h * 7.0).fract();
                    let rise = 3.0 + 5.0 * hash01(key, y, 82);
                    let sway = (phase * 6.0 + h * 10.0).sin() * 0.6 * phase;
                    let pos = [x as f32 + (hash01(key, y, 83) - 0.5) * 0.8 + sway, y as f32 - 0.3 - phase * rise];
                    let heat = (1.0 - phase).powf(1.5) * (0.6 + 0.4 * hash01(key, y, 84));
                    if heat > 0.05 {
                        self.sparks.push(Spark { pos, heat });
                    }
                }
            }
        }
    }

    /// Takes water cells with nothing but gas around them out of the water
    /// field and lists them as drops: as blobs they read as confetti, as
    /// streaks along their motion they read as spray and rain.
    fn extract_drops(&mut self, grid: &Grid, rect: (usize, usize, usize, usize), s: usize) {
        let (w, h) = (grid.width(), grid.height());
        let (x0, y0, x1, y1) = rect;
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                if self.class[i] != LIQUID {
                    continue;
                }
                let alone = (-1i32..=1).all(|dy| {
                    (-1i32..=1).all(|dx| {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        (dx == 0 && dy == 0)
                            || nx < 0
                            || ny < 0
                            || nx >= w as i32
                            || ny >= h as i32
                            || self.class[ny as usize * w + nx as usize] == GAS
                    })
                });
                let c = grid.get(x, y);
                if !alone {
                    // Thin water in the air (condensation, spray) is a haze
                    // of droplets, not a surface: draw it with the steam.
                    let airborne = y + 1 < h && self.class[i + w] == GAS;
                    if c.amount < MIST_AMOUNT && airborne {
                        self.fx[i].steam = self.fx[i].steam.max(0.3 + 0.5 * c.amount);
                        self.class[i] = GAS;
                        self.fg[i] = CLEAR;
                    }
                    continue;
                }
                let speed = c.velocity.length();
                let falling = y + 1 < h && self.class[i + w] == GAS;
                let (dir, len) = if speed > 0.3 {
                    ([c.velocity.x / speed, c.velocity.y / speed], (speed * 0.45).clamp(0.6, 2.8))
                } else if falling {
                    ([0.0, 1.0], 1.0)
                } else {
                    ([0.0, 1.0], 0.2)
                };
                // Off the grid lattice, so spray doesn't line up in rows.
                let jx = hash01(c.seed as usize, 1, 31) - 0.5;
                let jy = hash01(c.seed as usize, 2, 31) - 0.5;
                let head = [x as f32 + jx * 0.6, y as f32 + jy * 0.6];
                let tail = [head[0] - dir[0] * len, head[1] - dir[1] * len];
                let radius = (0.3 * c.amount.clamp(0.2, 1.0).sqrt()).max(0.8 / s as f32);
                let pad = radius + 1.0 / s as f32;
                let bounds = [
                    head[0].min(tail[0]) - pad,
                    head[1].min(tail[1]) - pad,
                    head[0].max(tail[0]) + pad,
                    head[1].max(tail[1]) + pad,
                ];
                self.drops.push(Drop { head, tail, radius, bounds });
                self.class[i] = GAS;
                self.fg[i] = CLEAR;
            }
        }
    }

    /// World-space textures for one `TILE_CELLS`-square tile at `s` texels
    /// per cell. Their features are sized in cells, so they look the same
    /// at every scale and stay put as the camera moves.
    fn build_textures(&mut self, s: usize) {
        let tile = TILE_CELLS * s;
        let p = TILE_CELLS as i64;
        let sf = s as f32;
        let texel = |idx: usize| -> ([f32; 5], f32, f32, f32) {
            let (tx, ty) = (idx % tile, idx / tile);
            let (u, v) = ((tx as f32 + 0.5) / sf - 0.5, (ty as f32 + 0.5) / sf - 0.5);
            // Soil: fine grain and broad blotches, tinted by gently warped
            // strata, with pebbles and the odd boulder.
            let grain = value_noise_wrap(u * 3.0, v * 3.0, p * 3, 11);
            let blotch = value_noise_wrap(u * 0.5, v * 0.5, p / 2, 12);
            let base = scale(strata(u, v), 0.86 + 0.2 * grain + 0.2 * (blotch - 0.5));
            let pebble = stones(u, v, s, &PEBBLES);
            let boulder = stones(u, v, s, &BOULDERS);
            let shadow = pebble.shadow * boulder.shadow;
            // Boulders sit over pebbles.
            let cover = pebble.cover + boulder.cover * (1.0 - pebble.cover);
            let shade = if cover > 0.0 { (pebble.shade * pebble.cover * (1.0 - boulder.cover) + boulder.shade * boulder.cover) / cover.max(1e-4) } else { 1.0 };
            let grit = 0.92 + 0.16 * grain; // stones aren't perfectly smooth either
            let soil = [base[0] * shadow, base[1] * shadow, base[2] * shadow, cover, shade * grit];
            let cave = 0.8 + 0.3 * value_noise_wrap(u * 0.6, v * 0.6, p * 3 / 5, 3) + 0.12 * value_noise_wrap(u * 2.0, v * 2.0, p * 2, 4);
            // Froth: bubbly, two octaves.
            let foam = 0.65 * value_noise_wrap(u * 2.0, v * 2.0, p * 2, 5) + 0.35 * value_noise_wrap(u * 5.0, v * 5.0, p * 5, 6);
            (soil, cave, foam, ice_texel(u, v, s))
        };
        let n = tile * tile;
        #[cfg(not(target_arch = "wasm32"))]
        let all: Vec<([f32; 5], f32, f32, f32)> = {
            use rayon::prelude::*;
            (0..n).into_par_iter().map(texel).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let all: Vec<([f32; 5], f32, f32, f32)> = (0..n).map(texel).collect();
        self.soil_tex = all.iter().map(|t| t.0).collect();
        self.cave_tex = all.iter().map(|t| t.1).collect();
        self.foam_tex = all.iter().map(|t| t.2).collect();
        self.ice_tex = all.iter().map(|t| t.3).collect();
    }

    /// What one cell paints over the backdrop, the light it emits in
    /// place, and its inputs to the per-pixel effects.
    fn shade(&self, grid: &Grid, x: usize, y: usize, time: f32) -> (Layer, Rgb, Fx) {
        let i = y * grid.width() + x;
        let c = grid.get(x, y);
        let grain = c.seed as f32 / 255.0;
        let open_above = y == 0 || {
            let a = grid.get(x, y - 1);
            !a.props().is_solid && !a.material.is_liquid()
        };

        let mut emit = lin(blackbody(c.temperature));
        let mut fx = Fx::default();
        let fg = match c.material {
            Material::Air => {
                // Hot air is invisible: it shimmers, and past ~850 K burns as
                // flame tongues. Its glow lights the surroundings through
                // bloom rather than in place.
                fx.haze = ((c.temperature - 340.0) / 500.0).clamp(0.0, 1.0);
                fx.flame = ((c.temperature - 850.0) / 500.0).clamp(0.0, 1.0) * 0.75;
                fx.glow = scale(emit, 0.35);
                emit = [0.0; 3];
                CLEAR
            }
            Material::Earth => {
                let run = self.solid_run[i];
                let depth = (self.open_dist[i] as f32 / 3.0 - 1.0).max(0.0);
                let g = 0.9 + 0.15 * grain;
                let mut col = scale([0.34, 0.24, 0.17], g * (1.0 - depth.min(30.0) * 0.008));
                // Moss dies off where the ground has been scorched, and
                // burnt ground near the surface is charred.
                let burnt = self.scorch[i];
                let alive = 1.0 - smoothstep(burnt);
                if run == 0 && open_above {
                    col = mix(col, [0.32, 0.46, 0.18], 0.8 * alive);
                } else if run == 1 {
                    col = mix(col, [0.26, 0.34, 0.15], 0.35 * alive);
                }
                if burnt > 0.0 && depth < 1.5 {
                    col = mix(col, [0.09, 0.075, 0.065], 0.85 * smoothstep(burnt) * (1.0 - depth / 1.5));
                }
                over(col, 1.0)
            }
            Material::Water => {
                // Lit from above: light fades with depth below the surface,
                // red first. Seen side-on through a fixed thickness, so a
                // little of the backdrop shows through.
                let depth = liquid_depth(grid, x, y, 24) as f32 + 0.5;
                let amount = c.amount.clamp(0.25, 1.0);
                let base = scale(lin([0.16, 0.46, 0.86]), 0.97 + 0.06 * grain);
                let mut light: Rgb = std::array::from_fn(|k| base[k] * (-WATER_FALLOFF[k] * depth).exp() * (1.0 - WATER_SEE_THROUGH[k]));
                let mut through: Rgb = std::array::from_fn(|k| WATER_SEE_THROUGH[k].powf(amount));
                light = scale(light, amount);
                if open_above {
                    light = add(light, scale(lin([0.45, 0.65, 0.85]), 0.08 * amount));
                }
                // Fast water churns white (drawn as froth when composed).
                let speed = c.velocity.length();
                let foam = 0.8 * smoothstep(((speed - FOAM_SPEED.0) / (FOAM_SPEED.1 - FOAM_SPEED.0)).clamp(0.0, 1.0));
                // Near boiling, water fizzes with bright specks.
                let fizz = ((c.temperature - 345.0) / 28.0).clamp(0.0, 1.0);
                let flick = ((time * 23.0 + c.seed as f32).sin() * 0.5 + 0.5) > 0.85;
                if fizz > 0.0 && flick && grain > 1.0 - fizz * 0.5 {
                    light = mix(light, scale(lin([0.9, 0.95, 1.0]), amount), 0.7);
                    through = scale(through, 0.3);
                }
                [light[0], light[1], light[2], through[0], through[1], through[2], foam]
            }
            Material::Steam => {
                // Drawn per pixel as billows; the cell only sets density.
                let density = (c.amount * 0.6).clamp(0.0, 1.0);
                fx.steam = (0.55 + 0.3 * density + 0.1 * grain).min(0.95);
                fx.haze = ((c.temperature - 400.0) / 600.0).clamp(0.0, 1.0);
                emit = [0.0; 3];
                CLEAR
            }
            Material::Fire => {
                // Drawn per pixel as flames; the cell is a faint ember bed
                // whose glow lights the surroundings through bloom.
                let flicker = 0.75 + 0.25 * ((time * 11.0 + c.seed as f32 * 0.37).sin() * 0.5 + 0.5);
                fx.glow = add(scale(lin(blackbody(c.temperature.max(1300.0))), flicker * 1.3), lin([0.3, 0.05, 0.0]));
                fx.flame = 1.0;
                fx.haze = 1.0;
                emit = [0.0; 3];
                over([0.3, 0.07, 0.02], 0.3)
            }
            Material::Ice => {
                // Slightly see-through; texture, frost and glints are added
                // per pixel.
                let mut col = scale([0.68, 0.85, 0.95], 0.95 + 0.08 * grain);
                if open_above {
                    col = mix(col, [0.9, 0.96, 1.0], 0.35);
                }
                over(col, 0.85)
            }
        };
        (fg, emit, fx)
    }
}

/// The boundary nearest a pixel, between the winning group and `second`.
#[derive(Clone, Copy)]
struct Edge {
    second: usize,
    /// Distance to the boundary in cells, positive on the winner's side.
    dist: f32,
    /// Unit direction into the winner (x right, y down).
    inward_x: f32,
    inward_y: f32,
}

/// Interpolation weights for output pixels at one sub-cell offset. With
/// `scale` pixels per cell, pixel `r` (mod scale) sits at fraction `f`
/// between two cell centres, the same for every cell.
#[derive(Clone, Copy, Default)]
struct Phase {
    /// Bilinear weights of the two nearest cells.
    lin: [f32; 2],
    /// Smoothstep weights and their slopes.
    sm: [f32; 2],
    dsm: [f32; 2],
    /// Cubic B-spline weights of the four nearest cells, and their slopes.
    b: [f32; 4],
    db: [f32; 4],
    /// Pixel centre relative to its cell's index, in cells: u = cell + offset.
    offset: f32,
    /// The cell whose centre is at or left of the pixel, relative to its
    /// own cell: -1 or 0.
    base: isize,
}

impl Phase {
    fn new(r: usize, scale: usize) -> Self {
        let u = (r as f32 + 0.5) / scale as f32 - 0.5;
        let f = u - u.floor();
        let (sm, d) = (smoothstep(f), 6.0 * f * (1.0 - f));
        Self {
            lin: [1.0 - f, f],
            sm: [1.0 - sm, sm],
            dsm: [-d, d],
            b: bspline(f),
            db: bspline_slope(f),
            offset: u,
            base: u.floor() as isize,
        }
    }
}

/// An sRGB colour with coverage `a`, as a linear-light [`Layer`].
fn over(col: Rgb, a: f32) -> Layer {
    let c = lin(col);
    [c[0] * a, c[1] * a, c[2] * a, 1.0 - a, 1.0 - a, 1.0 - a, 0.0]
}

/// `x.floor()` for |x| < 2^31. Without SSE4.1 (the x86-64 baseline) the
/// standard one is a library call, and the per-pixel effects make several.
#[inline]
fn ffloor(x: f32) -> f32 {
    let t = x as i32 as f32;
    if t > x { t - 1.0 } else { t }
}

/// sin(x) to within ~0.001: plenty for animation, and several times
/// cheaper than libm's.
#[inline]
fn fsin(x: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    let t = x * (1.0 / TAU);
    let y = (t - ffloor(t + 0.5)) * TAU; // in [-π, π)
    let p = (4.0 / PI) * y - (4.0 / (PI * PI)) * y * y.abs();
    0.225 * (p * p.abs() - p) + p
}

/// Light pattern focused by a moving water surface, in [0, 1]: soft,
/// slowly drifting bands a few cells across.
#[inline]
fn caustic(u: f32, v: f32, t: f32) -> f32 {
    let a = fsin(u * 0.9 + t * 0.9 + fsin(v * 0.6 - t * 0.5) * 1.6);
    let b = fsin(v * 0.8 - u * 0.5 + t * 1.1 + fsin(u * 0.7 + t * 0.4) * 1.2);
    let c = (a + b) * 0.5;
    c * c
}

/// A kind of stone scattered through soil by [`stones`].
struct StoneKind {
    /// Lattice points per cell; `TILE_CELLS * freq` must be a multiple of 4.
    freq: f32,
    /// Share of lattice cells holding a stone.
    chance: f32,
    /// Radius range, in lattice units.
    radius: (f32, f32),
    /// Brightness of these stones relative to [`STONE`].
    tone: f32,
    salt: u32,
}

const PEBBLES: StoneKind = StoneKind { freq: 0.75, chance: 0.2, radius: (0.14, 0.3), tone: 0.9, salt: 41 };
const BOULDERS: StoneKind = StoneKind { freq: 0.25, chance: 0.18, radius: (0.22, 0.36), tone: 0.85, salt: 51 };

/// Stone colour in soil (sRGB), before shading.
const STONE: Rgb = [0.4, 0.37, 0.34];

/// Stones of one kind at a point: how much a stone covers it, the stone's
/// brightness there, and the soil darkening from contact shadows.
struct StoneSample {
    cover: f32,
    shade: f32,
    shadow: f32,
}

/// Stones of `kind` in soil at cell coordinates (u, v), rendered at `s`
/// pixels per cell: round, slightly flattened stones on a jittered lattice
/// (tiling every `TILE_CELLS`), lit from above, with a contact shadow
/// beneath.
fn stones(u: f32, v: f32, s: usize, kind: &StoneKind) -> StoneSample {
    let period = (TILE_CELLS as f32 * kind.freq) as i64;
    let (x, y) = (u * kind.freq, v * kind.freq);
    let (ix, iy) = (x.floor() as i64, y.floor() as i64);
    let px_per_unit = s as f32 / kind.freq;
    let salt = kind.salt;
    let mut out = StoneSample { cover: 0.0, shade: 1.0, shadow: 1.0 };
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = (ix + dx, iy + dy);
            let (hx, hy) = (cx.rem_euclid(period) as usize, cy.rem_euclid(period) as usize);
            // Stones cluster: the chance varies in broad patches.
            // (Patches are 4 lattice cells; every kind's period divides by 4.)
            let patch = value_noise_wrap(cx as f32 / 4.0, cy as f32 / 4.0, period / 4, salt + 5);
            if hash01(hx, hy, salt) > kind.chance * (0.3 + 1.4 * patch) {
                continue; // no stone in this lattice cell
            }
            let r = kind.radius.0 + (kind.radius.1 - kind.radius.0) * hash01(hx, hy, salt + 1);
            let (ox, oy) = (cx as f32 + 0.2 + 0.6 * hash01(hx, hy, salt + 2), cy as f32 + 0.2 + 0.6 * hash01(hx, hy, salt + 3));
            // Slightly flattened, like stones settled in the ground.
            let (ddx, ddy) = ((x - ox) / 1.15, (y - oy) / 0.85);
            let d = (ddx * ddx + ddy * ddy).sqrt();
            let cover = ((r - d) * px_per_unit + 0.5).clamp(0.0, 1.0);
            // Contact shadow: a soft dark crescent just below the stone.
            let below = ((y - oy) / r).clamp(0.0, 1.0);
            let shadow = (1.0 - ((d - r) / (0.35 * r)).clamp(0.0, 1.0)) * below * (1.0 - cover);
            out.shadow *= 1.0 - 0.35 * shadow;
            if cover > out.cover {
                let up = -(ddy / r).clamp(-1.0, 1.0); // 1 at the top of the stone
                let tone = kind.tone * (0.8 + 0.4 * hash01(hx, hy, salt + 4));
                out.shade = tone * (0.75 + 0.55 * up.max(0.0) - 0.35 * (-up).max(0.0));
                out.cover = cover;
            }
        }
    }
    out
}

/// Soil strata: gently warped horizontal bands of clay, loam and sand, as
/// a colour multiplier. Tiles every `TILE_CELLS`.
fn strata(u: f32, v: f32) -> Rgb {
    use std::f32::consts::TAU;
    let p = TILE_CELLS as i64;
    let warp = 2.5 * value_noise_wrap(u / 8.0, v / 8.0, p / 8, 14) + 0.6 * value_noise_wrap(u / 2.0, v / 2.0, p / 2, 15);
    let main = (TAU * 9.0 * v / TILE_CELLS as f32 + warp).sin();
    let fine = (TAU * 23.0 * v / TILE_CELLS as f32 + warp * 1.3).sin();
    let clay = [1.1, 0.96, 0.88];
    let loam = [0.88, 0.88, 0.9];
    let sand = [1.12, 1.07, 0.9];
    let mut c = if main > 0.0 { mix([1.0; 3], clay, main * 0.9) } else { mix([1.0; 3], loam, -main * 0.9) };
    if fine > 0.8 {
        c = mix(c, sand, (fine - 0.8) * 3.0);
    }
    c
}

/// Ice brightness at cell coordinates (u, v), rendered at `s` pixels per
/// cell: cloudy depth, and thin bright fracture lines along some edges of
/// a Voronoi pattern. Tiles every `TILE_CELLS`.
fn ice_texel(u: f32, v: f32, s: usize) -> f32 {
    const FREQ: f32 = 0.5;
    let p = TILE_CELLS as i64;
    let cloud = 0.88 + 0.2 * value_noise_wrap(u * 0.8, v * 0.8, p * 4 / 5, 21) + 0.06 * value_noise_wrap(u * 4.0, v * 4.0, p * 4, 22);
    let period = (TILE_CELLS as f32 * FREQ) as i64;
    // Warped, so fractures wander instead of running straight.
    let wu = value_noise_wrap(u * 1.5, v * 1.5, p * 3 / 2, 26) - 0.5;
    let wv = value_noise_wrap(u * 1.5, v * 1.5, p * 3 / 2, 27) - 0.5;
    let (x, y) = ((u + wu * 0.7) * FREQ, (v + wv * 0.7) * FREQ);
    let (ix, iy) = (x.floor() as i64, y.floor() as i64);
    let (mut f1, mut f2) = (f32::MAX, f32::MAX);
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = (ix + dx, iy + dy);
            let (hx, hy) = (cx.rem_euclid(period) as usize, cy.rem_euclid(period) as usize);
            let (ox, oy) = (cx as f32 + hash01(hx, hy, 23), cy as f32 + hash01(hx, hy, 24));
            let d = ((x - ox) * (x - ox) + (y - oy) * (y - oy)).sqrt();
            if d < f1 {
                f2 = f1;
                f1 = d;
            } else if d < f2 {
                f2 = d;
            }
        }
    }
    // Distance to the nearest cell edge ≈ (f2 - f1) / 2, in lattice units.
    let width = 0.6 * FREQ / s as f32 + 0.01;
    let crack = (1.0 - ((f2 - f1) * 0.5 / width)).clamp(0.0, 1.0);
    // Only some edges are fractured, fading in and out along their length.
    let fractured = smoothstep(((value_noise_wrap(u * 0.5, v * 0.5, p / 2, 25) - 0.6) / 0.15).clamp(0.0, 1.0));
    cloud * (1.0 + 0.4 * crack * fractured)
}

/// Grass blades growing from a surface `d` cells below the pixel at
/// column `u`, lit by `illum`, drawn over `c`. Blades vary in height and lean, sway in
/// the wind, and grow in patches. On ground scorched by `burnt` (0..1)
/// they dry to straw and then char, shrivel, and die off blade by blade.
#[allow(clippy::too_many_arguments)]
fn grass(mut c: Rgb, u: f32, d: f32, time: f32, sf: f32, illum: Rgb, burnt: f32) -> Rgb {
    const PER_CELL: f32 = 7.0;
    let dry = smoothstep((burnt / 0.45).min(1.0));
    let char = smoothstep(((burnt - 0.4) / 0.5).clamp(0.0, 1.0));
    let dark = mix(mix(lin([0.15, 0.25, 0.08]), lin([0.3, 0.24, 0.1]), dry), lin([0.05, 0.04, 0.035]), char);
    let tip = mix(mix(lin([0.46, 0.6, 0.22]), lin([0.62, 0.52, 0.28]), dry), lin([0.12, 0.1, 0.08]), char);
    let patch = noise(u * 0.35, 3.7, 91);
    let j0 = ffloor(u * PER_CELL) as i64;
    for j in j0 - 1..=j0 + 1 {
        let ju = j as usize;
        let h = |salt| hash01(ju, 0, salt);
        // Each blade survives up to its own burn level, so a scorch edge
        // thins out rather than ending in a line.
        if burnt > 0.25 + 0.7 * h(97) {
            continue;
        }
        let height = (0.14 + 0.4 * h(92) * h(92)) * (0.4 + 0.9 * patch) * (1.0 - 0.6 * dry);
        if d > height + 1.0 / sf {
            continue;
        }
        let x = (j as f32 + 0.5 + (h(93) - 0.5) * 0.9) / PER_CELL;
        let t = (d / height).clamp(0.0, 1.0);
        let sway = fsin(time * 1.6 + x * 0.7 + h(94) * 2.0) * 0.05 + (h(95) - 0.5) * 0.12;
        let centre = x + sway * t * t;
        let half = 0.045 * (1.0 - t) + 0.3 / sf;
        let cover = ((half - (u - centre).abs()) * sf + 0.5).clamp(0.0, 1.0) * ((height - d) * sf + 0.5).clamp(0.0, 1.0);
        if cover > 0.0 {
            c = mix(c, mul(scale(mix(dark, tip, t), 0.8 + 0.4 * h(96)), illum), cover);
        }
    }
    c
}

/// Twinkling glints on ice at cell coordinates (u, v): sparse points that
/// flare and fade.
fn ice_glint(u: f32, v: f32, time: f32, sf: f32) -> f32 {
    const PER_CELL: f32 = 1.5;
    let (gx, gy) = (ffloor(u * PER_CELL), ffloor(v * PER_CELL));
    let (hx, hy) = (gx as i64 as usize, gy as i64 as usize);
    let h = hash01(hx, hy, 101);
    if h < 0.9 {
        return 0.0;
    }
    let (ox, oy) = ((gx + 0.2 + 0.6 * hash01(hx, hy, 102)) / PER_CELL, (gy + 0.2 + 0.6 * hash01(hx, hy, 103)) / PER_CELL);
    let tw = fsin(time * 2.5 + h * 60.0).max(0.0);
    let tw = tw * tw * tw * tw * tw * tw;
    let (dx, dy) = ((u - ox) * sf, (v - oy) * sf); // in pixels
    let d2 = dx * dx + dy * dy;
    // A bright point with a short cross of rays.
    let rays = (-(dx.abs() * 0.25 + dy * dy)).exp() + (-(dy.abs() * 0.25 + dx * dx)).exp();
    tw * ((-d2 * 0.5).exp() + 0.25 * rays)
}

/// How high mountain range `k` (index into [`RANGES`]) rises at column
/// `x` of its own layer, as a share of its height (about 0..1).
fn range_profile(k: usize, x: f32) -> f32 {
    let salt = 110 + 10 * k as u32;
    // Ridged noise: creases where the noise crosses its midpoint become
    // sharp little crests.
    let ridged = |f: f32, salt: u32| 1.0 - (2.0 * noise(x * f, 2.5, salt) - 1.0).abs();
    if k < 2 {
        // Peaks on a jittered lattice, each a steep-sided triangle, so
        // summits are sharp and valleys are Vs where flanks meet; crags
        // roughen the flanks.
        let spacing = if k == 0 { 38.0 } else { 21.0 };
        let j0 = ffloor(x / spacing) as i64;
        let mut top = 0.0f32;
        for j in j0 - 2..=j0 + 2 {
            let ju = j as usize;
            let centre = (j as f32 + 0.2 + 0.6 * hash01(ju, k, salt)) * spacing;
            let height = 0.45 + 0.55 * hash01(ju, k, salt + 1);
            let steep = (0.8 + 0.7 * hash01(ju, k, salt + 2)) / (0.7 * spacing);
            top = top.max(height - (x - centre).abs() * steep);
        }
        // Foothills fill the gaps between peaks.
        let foothills = 0.1 + 0.15 * fbm(x * 3.0 / spacing, 6.5, salt + 5);
        let crag = 8.0 / spacing;
        top.max(foothills) + 0.14 * ridged(crag, salt + 3) + 0.06 * ridged(crag * 2.7, salt + 4)
    } else {
        // Rolling hills, with patches of pointed treetops.
        let hills = fbm(x * 0.09, 0.5, salt);
        let forest = smoothstep(((noise(x * 0.07, 7.5, salt + 5) - 0.4) / 0.25).clamp(0.0, 1.0));
        let spike = |f: f32, salt: u32| ridged(f, salt).powf(1.5);
        hills + forest * (0.06 + 0.1 * spike(1.3, salt + 6) + 0.05 * spike(3.1, salt + 7))
    }
}

/// Uniform cubic B-spline weights for the four samples around `t` ∈ [0, 1).
#[inline]
fn bspline(t: f32) -> [f32; 4] {
    let (t2, t3) = (t * t, t * t * t);
    let it = 1.0 - t;
    [it * it * it / 6.0, (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0, (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0, t3 / 6.0]
}

/// Derivatives of [`bspline`] with respect to `t`.
#[inline]
fn bspline_slope(t: f32) -> [f32; 4] {
    let it = 1.0 - t;
    [-0.5 * it * it, 1.5 * t * t - 2.0 * t, -1.5 * t * t + t + 0.5, 0.5 * t * t]
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Smooth value noise in [0, 1) on an integer lattice that repeats every
/// `period` lattice steps.
fn value_noise_wrap(x: f32, y: f32, period: i64, salt: u32) -> f32 {
    let (xf, yf) = (x.floor(), y.floor());
    let (tx, ty) = (smoothstep(x - xf), smoothstep(y - yf));
    let wrap = |i: i64| i.rem_euclid(period) as usize;
    let (xi, yi) = (xf as i64, yf as i64);
    let a = hash01(wrap(xi), wrap(yi), salt);
    let b = hash01(wrap(xi + 1), wrap(yi), salt);
    let c = hash01(wrap(xi), wrap(yi + 1), salt);
    let d = hash01(wrap(xi + 1), wrap(yi + 1), salt);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}

/// The texel (at `TEX_RES` per cell) whose centre is nearest output pixel
/// `p` (at `s` per cell), along one axis.
fn texel_of(p: usize, s: usize) -> usize {
    ((2 * p + 1) * TEX_RES) / (2 * s)
}

/// Smooth value noise in [0, 1) on an unbounded integer lattice.
#[inline]
fn noise(x: f32, y: f32, salt: u32) -> f32 {
    let (xf, yf) = (ffloor(x), ffloor(y));
    let (tx, ty) = (smoothstep(x - xf), smoothstep(y - yf));
    let (xi, yi) = (xf as i64 as usize, yf as i64 as usize);
    let a = hash01(xi, yi, salt);
    let b = hash01(xi.wrapping_add(1), yi, salt);
    let c = hash01(xi, yi.wrapping_add(1), salt);
    let d = hash01(xi.wrapping_add(1), yi.wrapping_add(1), salt);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}

/// Two octaves of [`noise`].
#[inline]
fn fbm(x: f32, y: f32, salt: u32) -> f32 {
    0.65 * noise(x, y, salt) + 0.35 * noise(x * 2.1 + 5.3, y * 2.1 + 1.7, salt + 1)
}

/// Pressure as the shock detector sees it. Solids count as ambient, and
/// liquids as at least ambient: a sparse droplet's low computed pressure
/// would otherwise make the air that refills its spot read as a shock,
/// leaving a bright streak behind every falling drop.
fn tracked_pressure(c: &crate::cell::Cell) -> f32 {
    const AMBIENT: f32 = 101_325.0;
    if c.props().is_solid {
        AMBIENT
    } else if c.material.is_liquid() {
        c.pressure.max(AMBIENT)
    } else {
        c.pressure
    }
}

/// How many liquid cells are stacked directly above (x, y), up to `cap`.
fn liquid_depth(grid: &Grid, x: usize, y: usize, cap: usize) -> usize {
    let mut d = 0;
    let mut yy = y;
    while yy > 0 && d < cap {
        yy -= 1;
        if !grid.get(x, yy).material.is_liquid() {
            break;
        }
        d += 1;
    }
    d
}

/// Cheap integer hash → [0, 1).
fn hash01(x: usize, y: usize, salt: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8DA6_B343) ^ (y as u32).wrapping_mul(0xD816_3841) ^ salt.wrapping_mul(0xCB1A_B31F);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5BD1_E995);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Light emitted by matter at temperature `t` (K), as an sRGB colour. Zero
/// below ~750 K, then dark red → orange → yellow → near-white.
pub fn blackbody(t: f32) -> Rgb {
    const STOPS: [(f32, Rgb); 6] = [
        (750.0, [0.0, 0.0, 0.0]),
        (950.0, [0.45, 0.04, 0.0]),
        (1150.0, [0.95, 0.25, 0.02]),
        (1400.0, [1.0, 0.55, 0.12]),
        (1800.0, [1.0, 0.85, 0.45]),
        (2600.0, [1.0, 1.0, 0.9]),
    ];
    if t <= STOPS[0].0 {
        return [0.0; 3];
    }
    for pair in STOPS.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if t <= t1 {
            return mix(c0, c1, (t - t0) / (t1 - t0));
        }
    }
    STOPS[STOPS.len() - 1].1
}

fn heatmap_temperature(t: f32) -> Rgb {
    let n = ((t - 200.0) / 1400.0).clamp(0.0, 1.0);
    [n, (1.0 - (n - 0.5).abs() * 2.0).max(0.0) * 0.8, (1.0 - n) * 0.8]
}

fn heatmap_pressure(p: f32) -> (Rgb, f32) {
    let n = ((p - 101_325.0) / 80_000.0).clamp(-1.0, 1.0);
    if n >= 0.0 {
        ([1.0, 0.25, 0.25], n * 0.75)
    } else {
        ([0.25, 0.45, 1.0], -n * 0.75)
    }
}

/// 3×3 box average of a scalar field, in place (edges clamp).
fn box_blur_scalar(buf: &mut [f32], tmp: &mut [f32], w: usize, h: usize) {
    for y in 0..h {
        for x in 0..w {
            let l = buf[y * w + x.saturating_sub(1)];
            let r = buf[y * w + (x + 1).min(w - 1)];
            tmp[y * w + x] = (l + buf[y * w + x] + r) / 3.0;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let u = tmp[y.saturating_sub(1) * w + x];
            let d = tmp[(y + 1).min(h - 1) * w + x];
            buf[y * w + x] = (u + tmp[y * w + x] + d) / 3.0;
        }
    }
}

/// Separable box blur of radius `r`, in place on the cells of `buf`
/// (row stride `w`) inside `rect` = `(x0, y0, x1, y1)`. Cells outside the
/// rectangle count as black.
fn box_blur(buf: &mut [Rgb], scratch: &mut [Rgb], w: usize, rect: (usize, usize, usize, usize), r: usize) {
    let (x0, y0, x1, y1) = rect;
    let inv = 1.0 / (2 * r + 1) as f32;
    // Horizontal: buf -> scratch.
    for y in y0..y1 {
        let row = y * w;
        let mut acc = [0.0f32; 3];
        for x in x0..(x0 + r + 1).min(x1) {
            acc = add(acc, buf[row + x]);
        }
        for x in x0..x1 {
            scratch[row + x] = scale(acc, inv);
            if x + r + 1 < x1 {
                acc = add(acc, buf[row + x + r + 1]);
            }
            if x >= x0 + r {
                acc = sub(acc, buf[row + x - r]);
            }
        }
    }
    // Vertical: scratch -> buf.
    for x in x0..x1 {
        let mut acc = [0.0f32; 3];
        for y in y0..(y0 + r + 1).min(y1) {
            acc = add(acc, scratch[y * w + x]);
        }
        for y in y0..y1 {
            buf[y * w + x] = scale(acc, inv);
            if y + r + 1 < y1 {
                acc = add(acc, scratch[(y + r + 1) * w + x]);
            }
            if y >= y0 + r {
                acc = sub(acc, scratch[(y - r) * w + x]);
            }
        }
    }
}

#[inline]
fn add(a: Rgb, b: Rgb) -> Rgb {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn sub(a: Rgb, b: Rgb) -> Rgb {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn scale(a: Rgb, s: f32) -> Rgb {
    [a[0] * s, a[1] * s, a[2] * s]
}
/// Relative luminance of a linear colour.
#[inline]
fn luma(c: Rgb) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}
#[inline]
fn mul(a: Rgb, b: Rgb) -> Rgb {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}
#[inline]
fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// sRGB → linear light (a close polynomial fit, cheap enough per pixel).
#[inline]
fn lin(c: Rgb) -> Rgb {
    c.map(|x| {
        let x = x.max(0.0);
        x * (x * (x * 0.305_306_01 + 0.682_171_1) + 0.012_522_878)
    })
}

/// Soft shoulder for highlights, per channel, in linear light: values
/// below the knee pass unchanged, brighter ones roll off toward 1 instead
/// of clipping. Like film, a very bright saturated colour drifts toward
/// white through its own hue (orange → yellow → white) as its strongest
/// channel saturates first.
fn tonemap(c: Rgb) -> Rgb {
    const KNEE: f32 = 0.55;
    c.map(|v| {
        let v = v.max(0.0);
        if v <= KNEE { v } else { KNEE + (1.0 - KNEE) * (1.0 - (-(v - KNEE) / (1.0 - KNEE)).exp()) }
    })
}

const LUT_N: usize = 4096;

/// Linear [0, 1] → sRGB × 255, sampled at `LUT_N` points.
fn srgb_lut() -> &'static [f32; LUT_N] {
    static LUT: OnceLock<Box<[f32; LUT_N]>> = OnceLock::new();
    LUT.get_or_init(|| {
        Box::new(std::array::from_fn(|i| {
            let x = i as f32 / (LUT_N - 1) as f32;
            let s = if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
            s * 255.0
        }))
    })
}

/// Linear [0, 1] → 8-bit sRGB, with `dither` (in ±0.5 of a step, fixed
/// per pixel) so dark gradients don't band.
#[inline]
fn encode(lut: &[f32; LUT_N], c: Rgb, dither: f32) -> [u8; 4] {
    // `as u8` truncates and saturates, so + 0.5 rounds.
    let q = |v: f32| (lut[(v.clamp(0.0, 1.0) * (LUT_N - 1) as f32) as usize] + dither + 0.5) as u8;
    [q(c[0]), q(c[1]), q(c[2]), 255]
}
