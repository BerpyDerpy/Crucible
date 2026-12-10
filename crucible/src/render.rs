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
//!    with distance from open air and gets moss on exposed tops. Water is
//!    lit from above (redder light dies off first, so deep water is dark
//!    blue), lets a little of the backdrop through, and foams where it
//!    runs fast. Each cell also sets inputs for the per-pixel effects
//!    ([`Fx`]): steam density, flame strength, heat haze, and glow.
//! 2. **Emission** from hot solids and water glows in place along a
//!    blackbody ramp. Fire and hot gas glow through bloom only, and are
//!    drawn as flames.
//! 3. **Bloom**: the emission plus glow is blurred and added back.
//! 4. **Composition** at `scale` pixels per cell: material boundaries
//!    become anti-aliased contours about one pixel wide, colours blend
//!    smoothly within a material, and detail the grid can't hold is added
//!    per pixel: world-space soil with pebbles; caustics, froth, a bright
//!    surface line and refraction on water; airborne drops as streaks;
//!    steam as billows broken up by rising noise; flames as tongues of
//!    upward-scrolling turbulence, with embers; and shimmer behind hot air
//!    and shock fronts. Behind it all is a dusk sky with stars and two
//!    mountain ranges, or a cave wall underground.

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
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { overlay: Overlay::None, bloom: 1.0, time: 0.0, scale: 1, region: None }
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

/// Bits in `Renderer::block_flags`, describing the 4×4 cells a run of
/// output pixels blends (see `Renderer::classify_blocks`).
const B_CLEAR: u8 = 1;
const B_OPAQUE: u8 = 2;
const B_UNIFORM: u8 = 4;
const B_CAVE: u8 = 8;
const B_LIT: u8 = 16;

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
    sparks: Vec<Spark>,
    // Per output column / row, for the backdrop.
    ridge_far: Vec<f32>,
    ridge_near: Vec<f32>,
    /// Per output row, in linear light: sky, far-ridge and near-ridge colour.
    sky_rows: Vec<[Rgb; 3]>,
    /// Interpolation weights for each pixel position within a cell.
    phases: Vec<Phase>,
    /// World-space textures, one tile of `TILE_CELLS` cells square at the
    /// current scale. Rebuilt only when the scale changes.
    soil_tex: Vec<f32>,
    cave_tex: Vec<f32>,
    foam_tex: Vec<f32>,
    tex_scale: usize,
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

    /// Cells covered by the last rendered image, as `(x0, y0, x1, y1)`.
    pub fn region(&self) -> (usize, usize, usize, usize) {
        self.region
    }

    /// Renders `grid` into `self.pixels`: row-major, `size()` pixels, which
    /// is the drawn region's size in cells times `opts.scale`.
    pub fn render(&mut self, grid: &Grid, opts: &RenderOptions) -> &[[u8; 4]] {
        let (w, h) = (grid.width(), grid.height());
        let n = w * h;
        let s = opts.scale.max(1);
        // Full-world image size; the region is a window into it.
        let (ow, oh) = (w * s, h * s);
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

        // 4. Backdrop geometry, once per output column and row.
        let sf = s as f32;
        self.ridge_far.clear();
        self.ridge_near.clear();
        for px in 0..ow {
            let xf = (px as f32 + 0.5) / sf - 0.5;
            self.ridge_far.push(ridge(xf, h, 0.62, 0.10, 0.021, 1.0));
            self.ridge_near.push(ridge(xf, h, 0.74, 0.08, 0.034, 4.2));
        }
        self.sky_rows.clear();
        for py in 0..oh {
            let t = ((py as f32 + 0.5) / sf / h as f32).clamp(0.0, 1.0);
            let sky = mix([0.03, 0.04, 0.095], [0.17, 0.10, 0.21], t.powf(1.4));
            let far = mix(sky, [0.11, 0.08, 0.16], 0.6);
            let near = mix(sky, [0.06, 0.045, 0.09], 0.85);
            self.sky_rows.push([lin(sky), lin(far), lin(near)]);
        }

        // 5. Compose the output image.
        self.phases.clear();
        self.phases.extend((0..s).map(|r| Phase::new(r, s)));
        if self.tex_scale != s {
            self.tex_scale = s;
            self.build_textures(s);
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
        let tile = TILE_CELLS * s;
        let tile_row = (py % tile) * tile;
        let star_row = py % s == s / 2;
        let lut = srgb_lut();
        // Heat shimmer: the part of the wave that's the same along a row,
        // and the weakest haze that moves a pixel by at least half.
        let row_wave = fsin(v * 5.3 - time * 13.0) * 0.4;
        let min_haze = (0.5 / (0.3 * sf)).max(0.01);
        // This row's sky, far-ridge and near-ridge colours, as sRGB × 255
        // ready for dither (`as u8` after adding [0, 1) rounds).
        let flat_sky = self.sky_rows[py].map(|c| tonemap(c).map(|x| lut[(x.clamp(0.0, 1.0) * (LUT_N - 1) as f32) as usize]));
        let cave_col = lin([0.085, 0.06, 0.05]);
        let rim_col = lin([0.75, 0.9, 1.0]);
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
            // ridge edges and stars it's one of three flat colours,
            // encoded once per row.
            if sky && plain_row {
                let far = (v - self.ridge_far[px]) * sf + 0.5;
                let near = (v - self.ridge_near[px]) * sf + 0.5;
                let flat = if star_row && sub == s / 2 {
                    None
                } else if near >= 1.0 {
                    Some(2)
                } else if near > 0.0 {
                    None
                } else if far <= 0.0 {
                    Some(0)
                } else if far >= 1.0 {
                    Some(1)
                } else {
                    None
                };
                let d = hash01(px, py, 23);
                *out = match flat {
                    Some(k) => {
                        let e = flat_sky[k];
                        [(e[0] + d) as u8, (e[1] + d) as u8, (e[2] + d) as u8, 255]
                    }
                    None => encode(lut, tonemap(self.backdrop(px, py, s, v, time, star_row && sub == s / 2)), d - 0.5),
                };
                continue;
            }
            let lin_w = [xp.lin[0] * yp.lin[0], xp.lin[1] * yp.lin[0], xp.lin[0] * yp.lin[1], xp.lin[1] * yp.lin[1]];
            let near = NEAR.map(|j| nb[j]);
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
                    Edge { second, dist: margin / slope, inward_y: gy / slope }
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
                let (bsub, btx) = if bx == px {
                    (sub, tx)
                } else {
                    // Offsets are under a cell, so one wrap suffices.
                    let d = bx as isize - px as isize;
                    let wrap = |a: usize, m: usize| {
                        let r = a as isize + d;
                        (if r < 0 { r + m as isize } else if r >= m as isize { r - m as isize } else { r }) as usize
                    };
                    (wrap(sub, s), wrap(tx, tile))
                };
                let mut bg = self.backdrop(bx, py, s, v, time, star_row && bsub == s / 2);
                if cave > 0.0 {
                    let wall = scale(cave_col, self.cave_tex[tile_row + btx]);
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
                let mut light = [f[0], f[1], f[2]];
                if s > 1 && k == EARTH as usize {
                    light = scale(light, self.soil_tex[tile_row + tx]);
                }
                let mut through = [f[3], f[4], f[5]];
                if s > 1 && is_water {
                    light = scale(light, 0.9 + 0.35 * caustic(u, v, time));
                    // Foam: froth texture, thresholded by how churned the
                    // water is, drifting with time.
                    if f[6] > 0.01 {
                        let drift = (time * 3.0 * sf) as usize % tile;
                        let ft = if tx + drift >= tile { tx + drift - tile } else { tx + drift };
                        let froth = self.foam_tex[tile_row + ft];
                        let m = smoothstep(((froth - (1.0 - f[6])) / 0.2).clamp(0.0, 1.0));
                        light = mix(light, froth_col, m);
                        through = scale(through, 1.0 - m);
                    }
                    // A bright line where the surface meets the air, strongest
                    // on surfaces facing up.
                    if let Some(e) = edge {
                        let mine = k == first;
                        let other = if mine { e.second } else { first };
                        if other == GAS as usize {
                            let d = if mine { e.dist } else { -e.dist };
                            let up = if mine { e.inward_y } else { -e.inward_y }.max(0.0);
                            let width = (1.2 / sf).max(0.08);
                            let rim = (-(d / width) * (d / width)).exp() * (0.3 + 0.7 * up);
                            light = add(light, scale(rim_col, rim * 0.55));
                        }
                    }
                }
                [back[0] * through[0] + light[0], back[1] * through[1] + light[1], back[2] * through[2] + light[2]]
            };
            let mut c = layer(first);
            if let Some((second, t)) = blend {
                c = mix(layer(second), c, t);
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
                        c = mix(c, scale(steam_col, shade), cover);
                    }
                }
            }

            // Light: emission and bloom are smooth everywhere.
            if lit {
                for j in 0..4 {
                    c = add(c, scale(self.emit[near[j]], lin_w[j]));
                    if opts.bloom > 0.0 {
                        c = add(c, scale(self.bloom[near[j]], lin_w[j] * opts.bloom * 0.9));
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
                    c = mix(c, add(scale(c, 0.5), drop_col), cov);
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

    /// Open-sky backdrop at output pixel (px, py), in linear light: dusk
    /// gradient, two mountain ranges with anti-aliased silhouettes,
    /// twinkling stars. `star_slot` says the pixel is a cell's centre,
    /// where a star may sit.
    fn backdrop(&self, px: usize, py: usize, s: usize, v: f32, time: f32, star_slot: bool) -> Rgb {
        let sf = s as f32;
        let [sky, far_col, near_col] = self.sky_rows[py];
        let far = ((v - self.ridge_far[px]) * sf + 0.5).clamp(0.0, 1.0);
        let near = ((v - self.ridge_near[px]) * sf + 0.5).clamp(0.0, 1.0);
        let mut c = mix(sky, far_col, far);
        c = mix(c, near_col, near);
        // Stars: one per lucky cell, a single point at the cell's centre.
        if star_slot && far == 0.0 {
            let (cx, cy) = (px / s, py / s);
            let star = hash01(cx, cy, 7);
            if star > 0.988 && (cy as f32) < 0.6 * (self.sky_rows.len() / s) as f32 {
                let tw = 0.6 + 0.4 * (time * (1.5 + star * 3.0) + star * 40.0).sin();
                let b = (star - 0.988) / 0.012 * 0.6 * tw;
                c = add(c, [b, b, b * 1.1]);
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

    /// World-space textures for one `TILE_CELLS`-square tile at `s` pixels
    /// per cell. Their features are sized in cells, so they look the same
    /// at every scale and stay put as the camera moves.
    fn build_textures(&mut self, s: usize) {
        let tile = TILE_CELLS * s;
        let p = TILE_CELLS as i64;
        let sf = s as f32;
        let texel = |idx: usize| -> (f32, f32, f32) {
            let (tx, ty) = (idx % tile, idx / tile);
            let (u, v) = ((tx as f32 + 0.5) / sf - 0.5, (ty as f32 + 0.5) / sf - 0.5);
            // Soil: fine grain, broad blotches, and scattered pebbles.
            let grain = value_noise_wrap(u * 3.0, v * 3.0, p * 3, 11);
            let blotch = value_noise_wrap(u * 0.5, v * 0.5, p / 2, 12);
            let soil = (0.86 + 0.2 * grain + 0.2 * (blotch - 0.5)) * pebbles(u, v, s);
            let cave = 0.8 + 0.3 * value_noise_wrap(u * 0.6, v * 0.6, p * 3 / 5, 3) + 0.12 * value_noise_wrap(u * 2.0, v * 2.0, p * 2, 4);
            // Froth: bubbly, two octaves.
            let foam = 0.65 * value_noise_wrap(u * 2.0, v * 2.0, p * 2, 5) + 0.35 * value_noise_wrap(u * 5.0, v * 5.0, p * 5, 6);
            (soil, cave, foam)
        };
        let n = tile * tile;
        #[cfg(not(target_arch = "wasm32"))]
        let all: Vec<(f32, f32, f32)> = {
            use rayon::prelude::*;
            (0..n).into_par_iter().map(texel).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let all: Vec<(f32, f32, f32)> = (0..n).map(texel).collect();
        self.soil_tex = all.iter().map(|t| t.0).collect();
        self.cave_tex = all.iter().map(|t| t.1).collect();
        self.foam_tex = all.iter().map(|t| t.2).collect();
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
                let mut col = scale([0.34, 0.24, 0.17], g * (1.0 - depth.min(30.0) * 0.016));
                if run == 0 && open_above {
                    col = mix(col, [0.32, 0.46, 0.18], 0.8);
                } else if run == 1 {
                    col = mix(col, [0.26, 0.34, 0.15], 0.35);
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
                let g = 0.9 + 0.15 * grain;
                let mut col = scale([0.68, 0.85, 0.95], g);
                if open_above {
                    col = mix(col, [0.92, 0.97, 1.0], 0.5);
                }
                if grain > 0.93 {
                    col = [0.95, 0.99, 1.0]; // glints
                }
                over(col, 1.0)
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
    /// Vertical component of the unit direction into the winner (+ is down).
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

/// Brightness multiplier for pebbles in soil at cell coordinates (u, v),
/// rendered at `s` pixels per cell: round stones on a jittered lattice
/// (tiling every `TILE_CELLS`), lit from above, with a contact shadow
/// beneath. 1 where there's no stone.
fn pebbles(u: f32, v: f32, s: usize) -> f32 {
    const FREQ: f32 = 0.75; // lattice points per cell
    let period = (TILE_CELLS as f32 * FREQ) as i64;
    let (x, y) = (u * FREQ, v * FREQ);
    let (ix, iy) = (x.floor() as i64, y.floor() as i64);
    let px_per_unit = s as f32 / FREQ;
    let mut out = 1.0f32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            let (cx, cy) = (ix + dx, iy + dy);
            let (hx, hy) = (cx.rem_euclid(period) as usize, cy.rem_euclid(period) as usize);
            if hash01(hx, hy, 41) > 0.45 {
                continue; // no stone in this lattice cell
            }
            let r = 0.18 + 0.2 * hash01(hx, hy, 42);
            let (ox, oy) = (cx as f32 + 0.2 + 0.6 * hash01(hx, hy, 43), cy as f32 + 0.2 + 0.6 * hash01(hx, hy, 44));
            // Slightly flattened, like stones settled in the ground.
            let (ddx, ddy) = ((x - ox) / 1.15, (y - oy) / 0.85);
            let d = (ddx * ddx + ddy * ddy).sqrt();
            let cover = ((r - d) * px_per_unit + 0.5).clamp(0.0, 1.0);
            // Contact shadow: a soft dark crescent just below the stone.
            let below = ((y - oy) / r).clamp(0.0, 1.0);
            let shadow = (1.0 - ((d - r) / (0.35 * r)).clamp(0.0, 1.0)) * below * (1.0 - cover);
            out *= 1.0 - 0.3 * shadow;
            if cover > 0.0 {
                let up = -(ddy / r).clamp(-1.0, 1.0); // 1 at the top of the stone
                let tone = 0.8 + 0.25 * hash01(hx, hy, 45);
                let stone = tone * (0.85 + 0.4 * up.max(0.0) - 0.2 * (-up).max(0.0));
                out = out * (1.0 - cover) + stone * cover;
            }
        }
    }
    out
}

/// Height (in cells from the top) of a mountain ridge at column `xf`.
fn ridge(xf: f32, h: usize, base: f32, a: f32, f: f32, phase: f32) -> f32 {
    let n = (xf * f + phase).sin() * 0.55 + (xf * f * 2.3 + phase * 1.7).sin() * 0.3 + (xf * f * 5.1 + phase * 0.4).sin() * 0.15;
    (base - a * n) * h as f32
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
