//! Turns a grid into pixels. No GUI dependency, so the same code drives the
//! sandbox, headless snapshots and GIF export.
//!
//! The look is built in layers:
//!
//! 1. **Colour** per material, with per-cell grain (from `Cell::seed`,
//!    which moves with the material), mossy tops, earth that darkens with
//!    depth, water depth shading, and translucent steam. Each cell is what
//!    it paints over the backdrop: colour plus coverage.
//! 2. **Emission**: anything hot enough glows along a blackbody ramp (dark
//!    red → orange → yellow → white), fire flickers, and sudden pressure
//!    jumps flash briefly, so a blast shows up as an expanding shock ring.
//! 3. **Bloom**: the emission layer is blurred and added back, so hot things
//!    light up their surroundings.
//! 4. **Smooth upscaling**: the image is composed at `scale` pixels per
//!    cell. Material boundaries become smooth anti-aliased contours (lone
//!    droplets become beads, staircases become slopes), colours blend
//!    softly within a material, and the backdrop (a dusk sky with stars
//!    and two mountain ranges, or a cave wall underground) is drawn at full
//!    resolution behind it all.

use crate::cell::Material;
use crate::grid::Grid;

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
    /// grid); 3–4 gives smooth, rounded material boundaries.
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
/// Premultiplied colour + coverage: what a cell paints over the backdrop.
type Rgba = [f32; 4];

/// Pressure rise between two rendered frames (as a fraction of an
/// atmosphere) that starts to flash. Slow build-ups stay dark.
const SHOCK_THRESHOLD: f32 = 0.25;
/// Per-frame fade of a shock flash.
const SHOCK_DECAY: f32 = 0.8;

/// Material groups whose boundaries are drawn as smooth contours. Within a
/// group colours blend freely (steam into air, fire into smoke); between
/// groups the edge stays sharp.
/// Cells shaded around the drawn region, for bloom and smoothing to draw on.
const REGION_MARGIN: usize = 8;

/// Share of the boundary vote given to the four nearest cells; the rest
/// goes to the wider B-spline. Above ~0.1 a lone cell still shows.
const LOCAL_VOTE: f32 = 0.25;

/// Width of the soft band along material boundaries, in cells.
const EDGE_SOFTNESS: f32 = 0.5;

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

/// Reusable buffers, so rendering a frame doesn't allocate. Also remembers
/// last frame's pressure field, which is how shocks are detected.
#[derive(Default)]
pub struct Renderer {
    // Per cell.
    fg: Vec<Rgba>,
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
    // Per output column / row, for the backdrop.
    ridge_far: Vec<f32>,
    ridge_near: Vec<f32>,
    sky_rows: Vec<Rgb>,
    /// Interpolation weights for each pixel position within a cell.
    phases: Vec<Phase>,
    // Per output pixel, static: rebuilt only when the image size changes.
    soil_noise: Vec<f32>,
    cave_noise: Vec<f32>,
    noise_size: (usize, usize),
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
        self.fg.resize(n, [0.0; 4]);
        self.emit.resize(n, [0.0; 3]);
        self.bloom.resize(n, [0.0; 3]);
        self.scratch.resize(n, [0.0; 3]);
        self.class.resize(n, GAS);
        self.solid_run.resize(n, 0);
        self.covered.resize(n, 0.0);

        self.scan_columns(grid, sx0..sx1);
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
        {
            let this = &*self;
            let shade_row = |(y, (frow, erow)): (usize, (&mut [Rgba], &mut [Rgb]))| {
                if y < sy0 || y >= sy1 {
                    return;
                }
                for x in sx0..sx1 {
                    let i = y * w + x;
                    let (f, mut e) = this.shade(grid, x, y, opts.time);
                    if this.flash[i] > 0.01 {
                        e = add(e, scale([0.75, 0.88, 1.0], this.flash[i] * 0.9));
                    }
                    frow[x] = f;
                    erow[x] = e;
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                fg.par_chunks_mut(w).zip(emit.par_chunks_mut(w)).enumerate().for_each(shade_row);
            }
            #[cfg(target_arch = "wasm32")]
            fg.chunks_mut(w).zip(emit.chunks_mut(w)).enumerate().for_each(shade_row);
        }
        self.fg = fg;
        self.emit = emit;

        // 2. Bloom: two box-blur passes ≈ a soft Gaussian halo, ~7 cells
        //    wide, over the shaded cells (the margin covers its reach).
        if opts.bloom > 0.0 {
            for y in sy0..sy1 {
                let row = y * w;
                self.bloom[row + sx0..row + sx1].copy_from_slice(&self.emit[row + sx0..row + sx1]);
            }
            for _ in 0..2 {
                box_blur(&mut self.bloom, &mut self.scratch, w, (sx0, sy0, sx1, sy1), 3);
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
                [col[0] * a, col[1] * a, col[2] * a, a]
            }));
        }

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
            self.sky_rows.push(mix([0.03, 0.04, 0.095], [0.17, 0.10, 0.21], t.powf(1.4)));
        }

        // 5. Compose the output image.
        self.phases.clear();
        self.phases.extend((0..s).map(|r| Phase::new(r, s)));
        if self.noise_size != (ow, oh) {
            // Static textures, cached until the image size changes.
            self.noise_size = (ow, oh);
            self.soil_noise.clear();
            self.cave_noise.clear();
            for py in 0..oh {
                for px in 0..ow {
                    let (u, v) = ((px as f32 + 0.5) / sf - 0.5, (py as f32 + 0.5) / sf - 0.5);
                    self.soil_noise.push(0.9 + 0.2 * value_noise(px as f32 * 0.5, py as f32 * 0.5, 11));
                    self.cave_noise.push(0.85 + 0.3 * value_noise(u * 0.6, v * 0.6, 3));
                }
            }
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
        let v = (py as f32 + 0.5) / sf - 0.5;
        let y0 = v.floor() as isize;
        let yp = self.phases[py % s];
        let rows: [usize; 4] = std::array::from_fn(|d| (y0 + d as isize - 1).clamp(0, h as isize - 1) as usize * w);
        // Nearest four within the 4×4 block, in bilinear order.
        const NEAR: [usize; 4] = [5, 6, 9, 10];

        // Per 4×4 block (shared by the run of pixels between the same cell
        // centres): the B-spline sums down each column, split by group.
        // The weights are separable, so a pixel then only needs 4-term sums
        // across. `col_fg` is colour, `col_w` the vote, `col_dw` its slope.
        let mut last_x0 = isize::MIN;
        let mut nb = [0usize; 16];
        let mut cls = [0u8; 16];
        let mut uniform = true;
        let mut clear = false;
        let mut opaque = false;
        let mut lit = false;
        let mut col_fg = [[[0.0f32; 4]; 4]; 4];
        let mut col_w = [[0.0f32; 4]; 4];
        let mut col_dw = [[0.0f32; 4]; 4];
        for (k, out) in prow.iter_mut().enumerate() {
            let px = gx0 + k;
            let u = (px as f32 + 0.5) / sf - 0.5;
            let x0 = u.floor() as isize;
            if x0 != last_x0 {
                last_x0 = x0;
                col_fg = [[[0.0; 4]; 4]; 4];
                col_w = [[0.0; 4]; 4];
                col_dw = [[0.0; 4]; 4];
                clear = true;
                opaque = true;
                for dx in 0..4 {
                    let x = (x0 + dx as isize - 1).clamp(0, w as isize - 1) as usize;
                    for dy in 0..4 {
                        let i = rows[dy] + x;
                        let k = self.class[i];
                        nb[dy * 4 + dx] = i;
                        cls[dy * 4 + dx] = k;
                        let f = self.fg[i];
                        clear &= f[3] == 0.0;
                        opaque &= f[3] >= 1.0;
                        let k = k as usize;
                        for c in 0..4 {
                            col_fg[k][dx][c] += yp.b[dy] * f[c];
                        }
                        col_w[k][dx] += yp.b[dy];
                        col_dw[k][dx] += yp.db[dy];
                    }
                }
                uniform = cls.iter().all(|&c| c == cls[0]);
                lit = NEAR.iter().any(|&j| {
                    let (e, b) = (self.emit[nb[j]], self.bloom[nb[j]]);
                    e[0] + e[1] + e[2] > 0.0 || (opts.bloom > 0.0 && b[0] + b[1] + b[2] > 1e-4)
                });
            }
            let xp = self.phases[px % s];
            let lin = [xp.lin[0] * yp.lin[0], xp.lin[1] * yp.lin[0], xp.lin[0] * yp.lin[1], xp.lin[1] * yp.lin[1]];
            let near = NEAR.map(|j| nb[j]);
            let across = |col: &[f32; 4], wx: &[f32; 4]| col[0] * wx[0] + col[1] * wx[1] + col[2] * wx[2] + col[3] * wx[3];

            // Who owns this pixel, and how far is the nearest boundary?
            let (first, blend) = if s == 1 || uniform {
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
                    present[k] |= lin[j] > 0.0;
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
                let blend = (second != usize::MAX).then(|| {
                    // Distance to the boundary (in cells), from the vote
                    // margin and its slope. Blend across EDGE_SOFTNESS of a
                    // cell, but at least one output pixel.
                    let margin = votes[first] - votes[second];
                    let (gx, gy) = (grad[first][0] - grad[second][0], grad[first][1] - grad[second][1]);
                    let slope = (gx * gx + gy * gy).sqrt().max(1e-4);
                    let width = EDGE_SOFTNESS.max(1.0 / sf);
                    (second, (0.5 + margin / slope / width).min(1.0))
                });
                (first, blend)
            };

            // Backdrop: open sky, or cave wall under solid ground.
            let pi = py * ow + px;
            // (Skipped when everything around is opaque: nothing shows through.)
            let mut bg = [0.0f32; 3];
            if !opaque {
                bg = self.backdrop(px, py, s, v, opts.time);
                let covered: f32 = (0..4).map(|j| lin[j] * self.covered[near[j]]).sum();
                if covered > 0.0 {
                    bg = mix(bg, scale([0.085, 0.06, 0.05], self.cave_noise[pi]), covered);
                }
            }

            // Colour of group `k` here: its cells' colours, smoothly blended
            // (B-spline weights; at scale 1, just the cell itself).
            let layer = |k: usize| -> Rgb {
                if clear {
                    return bg; // nothing but clear air around: just the backdrop
                }
                let f = if s == 1 {
                    self.fg[near[0]]
                } else {
                    let inv = 1.0 / across(&col_w[k], &xp.b);
                    std::array::from_fn(|c| {
                        let col = [col_fg[k][0][c], col_fg[k][1][c], col_fg[k][2][c], col_fg[k][3][c]];
                        across(&col, &xp.b) * inv
                    })
                };
                let mut rgb = [f[0], f[1], f[2]];
                if k == EARTH as usize && s > 1 {
                    rgb = scale(rgb, self.soil_noise[pi]); // fine soil texture
                }
                add(scale(bg, 1.0 - f[3]), rgb)
            };
            let mut c = layer(first);
            if let Some((second, t)) = blend {
                c = mix(layer(second), c, t);
            }

            // Light: emission and bloom are smooth everywhere.
            for j in 0..4 {
                if !lit {
                    break;
                }
                c = add(c, scale(self.emit[near[j]], lin[j]));
                if opts.bloom > 0.0 {
                    c = add(c, scale(self.bloom[near[j]], lin[j] * opts.bloom * 1.6));
                }
            }
            if !self.tint.is_empty() {
                let mut t = [0.0f32; 4];
                for j in 0..4 {
                    let tj = self.tint[near[j]];
                    for k in 0..4 {
                        t[k] += tj[k] * lin[j];
                    }
                }
                c = add(scale(c, 1.0 - t[3]), [t[0], t[1], t[2]]);
            }
            *out = to_srgb8(c);
        }
    }

    /// Open-sky backdrop at output pixel (px, py): dusk gradient, two
    /// mountain ranges with anti-aliased silhouettes, twinkling stars.
    fn backdrop(&self, px: usize, py: usize, s: usize, v: f32, time: f32) -> Rgb {
        let sf = s as f32;
        let sky = self.sky_rows[py];
        let far = ((v - self.ridge_far[px]) * sf + 0.5).clamp(0.0, 1.0);
        let near = ((v - self.ridge_near[px]) * sf + 0.5).clamp(0.0, 1.0);
        let mut c = mix(sky, mix(sky, [0.11, 0.08, 0.16], 0.6), far);
        c = mix(c, mix(sky, [0.06, 0.045, 0.09], 0.85), near);
        // Stars: one per lucky cell, a single point at the cell's centre.
        if far == 0.0 && px % s == s / 2 && py % s == s / 2 {
            let (cx, cy) = (px / s, py / s);
            let star = hash01(cx, cy, 7);
            if star > 0.988 && (cy as f32) < 0.6 * (self.sky_rows.len() / s) as f32 {
                let tw = 0.6 + 0.4 * (time * (1.5 + star * 3.0) + star * 40.0).sin();
                let b = (star - 0.988) / 0.012 * 0.7 * tw * if s > 1 { 1.4 } else { 1.0 };
                c = add(c, [b, b, b * 1.1]);
            }
        }
        c
    }

    fn scan_columns(&mut self, grid: &Grid, columns: std::ops::Range<usize>) {
        let (w, h) = (grid.width(), grid.height());
        for x in columns {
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

    /// What one cell paints over the backdrop (premultiplied colour and
    /// coverage), and the light it emits.
    fn shade(&self, grid: &Grid, x: usize, y: usize, time: f32) -> (Rgba, Rgb) {
        let i = y * grid.width() + x;
        let c = grid.get(x, y);
        let grain = c.seed as f32 / 255.0;
        let open_above = y == 0 || {
            let a = grid.get(x, y - 1);
            !a.props().is_solid && !a.material.is_liquid()
        };
        let over = |col: Rgb, a: f32| -> Rgba { [col[0] * a, col[1] * a, col[2] * a, a] };

        let mut emit = blackbody(c.temperature);
        let fg = match c.material {
            Material::Air => {
                // Heat haze: warm, faint, and only where it's genuinely hot.
                let warm = ((c.temperature - 330.0) / 900.0).clamp(0.0, 1.0);
                emit = scale(emit, 0.35);
                over([0.35, 0.12, 0.05], warm * 0.35)
            }
            Material::Earth => {
                let run = self.solid_run[i] as f32;
                let g = 0.82 + 0.3 * grain;
                let depth = 1.0 - (run.min(40.0) * 0.012);
                let mut col = scale([0.34, 0.24, 0.17], g * depth);
                if run < 1.0 && open_above {
                    col = mix(col, [0.32, 0.46, 0.18], 0.8);
                } else if run < 2.0 {
                    col = mix(col, [0.26, 0.34, 0.15], 0.35);
                } else if grain > 0.92 {
                    col = scale(col, 0.72); // pebbles
                }
                over(col, 1.0)
            }
            Material::Water => {
                let depth = liquid_depth(grid, x, y, 10) as f32;
                let shade = 1.0 - depth * 0.06;
                let shimmer = 0.04 * ((time * 2.2 + x as f32 * 0.45 + grain * 6.0).sin());
                let mut col = scale([0.12, 0.38, 0.78], shade + shimmer + 0.08 * grain);
                if open_above {
                    col = mix(col, [0.55, 0.80, 1.0], 0.5);
                }
                // Near boiling, water fizzes with bright specks.
                let fizz = ((c.temperature - 345.0) / 28.0).clamp(0.0, 1.0);
                let flick = ((time * 23.0 + c.seed as f32).sin() * 0.5 + 0.5) > 0.85;
                if fizz > 0.0 && flick && grain > 1.0 - fizz * 0.5 {
                    col = mix(col, [0.9, 0.95, 1.0], 0.7);
                }
                // Sparse condensed droplets read lighter and thinner.
                over(col, c.amount.clamp(0.4, 1.0))
            }
            Material::Steam => {
                let density = (c.amount * 0.6).clamp(0.0, 1.0);
                let a = (0.5 + 0.25 * density + 0.15 * grain).min(0.92);
                let puff = 0.9 + 0.1 * ((time * 1.7 + c.seed as f32 * 0.1).sin());
                over(scale([0.88, 0.91, 0.96], puff), a)
            }
            Material::Fire => {
                let flicker = 0.65 + 0.35 * ((time * 19.0 + c.seed as f32 * 0.37).sin() * 0.5 + 0.5);
                emit = add(scale(blackbody(c.temperature.max(1300.0)), flicker * 1.3), [0.3, 0.05, 0.0]);
                over([0.35, 0.08, 0.02], 1.0)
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
        (fg, emit)
    }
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
}

impl Phase {
    fn new(r: usize, scale: usize) -> Self {
        let u = (r as f32 + 0.5) / scale as f32 - 0.5;
        let f = u - u.floor();
        let (sm, d) = (smoothstep(f), 6.0 * f * (1.0 - f));
        Self { lin: [1.0 - f, f], sm: [1.0 - sm, sm], dsm: [-d, d], b: bspline(f), db: bspline_slope(f) }
    }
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

/// Smooth value noise in [0, 1) on an integer lattice.
fn value_noise(x: f32, y: f32, salt: u32) -> f32 {
    let (xf, yf) = (x.floor(), y.floor());
    let (tx, ty) = (smoothstep(x - xf), smoothstep(y - yf));
    let (xi, yi) = (xf as i64 as usize, yf as i64 as usize);
    let a = hash01(xi, yi, salt);
    let b = hash01(xi + 1, yi, salt);
    let c = hash01(xi, yi + 1, salt);
    let d = hash01(xi + 1, yi + 1, salt);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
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

/// Light emitted by matter at temperature `t` (K). Zero below ~750 K,
/// then dark red → orange → yellow → near-white.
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

/// Soft-clips highlights (so bloom saturates gracefully instead of
/// clipping to flat white) and packs to 8-bit.
fn to_srgb8(c: Rgb) -> [u8; 4] {
    let knee = |v: f32| {
        let v = v.max(0.0);
        if v < 0.8 { v } else { 0.8 + 0.2 * (1.0 - (-(v - 0.8) * 2.5).exp()) }
    };
    [
        (knee(c[0]) * 255.0) as u8,
        (knee(c[1]) * 255.0) as u8,
        (knee(c[2]) * 255.0) as u8,
        255,
    ]
}
