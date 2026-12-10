//! Turns a grid into pixels: one RGBA pixel per cell. No GUI dependency, so
//! the same code drives the sandbox, headless snapshots and GIF export.
//!
//! The look is built in three layers:
//!
//! 1. **Base colour** per material, with per-cell grain (from `Cell::seed`,
//!    which moves with the material), mossy tops, earth that darkens with
//!    depth, water depth shading, and translucent steam. Open air shows a
//!    dusk sky with stars and two ranges of distant mountains; air pockets
//!    underground show a dark cave wall instead.
//! 2. **Emission**: anything hot enough glows along a blackbody ramp (dark
//!    red → orange → yellow → white), fire flickers, and sudden pressure
//!    jumps flash briefly, so a blast shows up as an expanding shock ring.
//! 3. **Bloom**: the emission layer is blurred and added back, so hot things
//!    light up their surroundings.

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
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self { overlay: Overlay::None, bloom: 1.0, time: 0.0 }
    }
}

type Rgb = [f32; 3];

/// Pressure rise between two rendered frames (as a fraction of an
/// atmosphere) that starts to flash. Slow build-ups stay dark.
const SHOCK_THRESHOLD: f32 = 0.25;
/// Per-frame fade of a shock flash.
const SHOCK_DECAY: f32 = 0.8;

/// Reusable buffers, so rendering a frame doesn't allocate. Also remembers
/// last frame's pressure field, which is how shocks are detected.
#[derive(Default)]
pub struct Renderer {
    base: Vec<Rgb>,
    emit: Vec<Rgb>,
    tmp: Vec<Rgb>,
    scratch: Vec<Rgb>,
    prev_pressure: Vec<f32>,
    pressure_now: Vec<f32>,
    pressure_tmp: Vec<f32>,
    flash: Vec<f32>,
    /// Per column: how many solid cells are stacked directly above each
    /// cell (0 for exposed tops), and whether there's solid ground anywhere
    /// above (air under it is a cave).
    solid_run: Vec<u16>,
    covered: Vec<bool>,
    pub pixels: Vec<[u8; 4]>,
}

impl Renderer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Renders `grid` into `self.pixels` (row-major, width × height).
    pub fn render(&mut self, grid: &Grid, opts: &RenderOptions) -> &[[u8; 4]] {
        let (w, h) = (grid.width(), grid.height());
        let n = w * h;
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
        self.base.resize(n, [0.0; 3]);
        self.emit.resize(n, [0.0; 3]);
        self.tmp.resize(n, [0.0; 3]);
        self.scratch.resize(n, [0.0; 3]);
        self.solid_run.resize(n, 0);
        self.covered.resize(n, false);
        self.pixels.resize(n, [0, 0, 0, 255]);

        self.scan_columns(grid);
        let cells = grid.cells();
        for i in 0..n {
            let p = self.pressure_now[i];
            let jump = (p - self.prev_pressure[i]) / 101_325.0;
            let hit = ((jump - SHOCK_THRESHOLD) * 0.5).clamp(0.0, 1.0);
            self.flash[i] = (self.flash[i] * SHOCK_DECAY).max(hit);
            self.prev_pressure[i] = p;
        }

        // Shade every cell. Rows are independent: parallel on native,
        // serial on the web.
        let mut base = std::mem::take(&mut self.base);
        let mut emit = std::mem::take(&mut self.emit);
        {
            let this = &*self;
            let shade_row = |(y, (brow, erow)): (usize, (&mut [Rgb], &mut [Rgb]))| {
                for x in 0..w {
                    let i = y * w + x;
                    let (b, mut e) = this.shade(grid, x, y, opts.time);
                    if this.flash[i] > 0.01 {
                        e = add(e, scale([0.75, 0.88, 1.0], this.flash[i] * 0.9));
                    }
                    brow[x] = b;
                    erow[x] = e;
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                base.par_chunks_mut(w).zip(emit.par_chunks_mut(w)).enumerate().for_each(shade_row);
            }
            #[cfg(target_arch = "wasm32")]
            base.chunks_mut(w).zip(emit.chunks_mut(w)).enumerate().for_each(shade_row);
        }
        self.base = base;
        self.emit = emit;

        if opts.bloom > 0.0 {
            // Two box-blur passes ≈ a soft Gaussian halo, ~7 cells wide.
            self.tmp.copy_from_slice(&self.emit);
            for _ in 0..2 {
                box_blur(&mut self.tmp, &mut self.scratch, w, h, 3);
            }
        }

        for i in 0..n {
            let mut c = add(self.base[i], self.emit[i]);
            if opts.bloom > 0.0 {
                c = add(c, scale(self.tmp[i], opts.bloom * 1.6));
            }
            let cell = &cells[i];
            c = match opts.overlay {
                Overlay::None => c,
                Overlay::Temperature => mix(c, heatmap_temperature(cell.temperature), 0.6),
                Overlay::Pressure => {
                    if cell.props().is_solid {
                        c
                    } else {
                        let (col, a) = heatmap_pressure(cell.pressure);
                        mix(c, col, a)
                    }
                }
            };
            self.pixels[i] = to_srgb8(c);
        }
        &self.pixels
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
                self.covered[i] = covered;
                if solid {
                    run = run.saturating_add(1);
                    covered = true;
                } else {
                    run = 0;
                }
            }
        }
    }

    /// Base colour and emitted light for one cell.
    fn shade(&self, grid: &Grid, x: usize, y: usize, time: f32) -> (Rgb, Rgb) {
        let i = y * grid.width() + x;
        let c = grid.get(x, y);
        let grain = c.seed as f32 / 255.0;
        let open_above = y == 0 || {
            let a = grid.get(x, y - 1);
            !a.props().is_solid && !a.material.is_liquid()
        };
        let bg = if self.covered[i] {
            cave_wall(x, y)
        } else {
            backdrop(x, y, grid.height(), time)
        };

        let mut emit = blackbody(c.temperature);
        let base = match c.material {
            Material::Air => {
                // Heat haze: warm, faint, and only where it's genuinely hot.
                let warm = ((c.temperature - 330.0) / 900.0).clamp(0.0, 1.0);
                emit = scale(emit, 0.35);
                mix(bg, [0.35, 0.12, 0.05], warm * 0.35)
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
                col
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
                mix(bg, col, c.amount.clamp(0.4, 1.0))
            }
            Material::Steam => {
                let density = (c.amount * 0.6).clamp(0.0, 1.0);
                let a = (0.5 + 0.25 * density + 0.15 * grain).min(0.92);
                let puff = 0.9 + 0.1 * ((time * 1.7 + c.seed as f32 * 0.1).sin());
                mix(bg, scale([0.88, 0.91, 0.96], puff), a)
            }
            Material::Fire => {
                let flicker = 0.65 + 0.35 * ((time * 19.0 + c.seed as f32 * 0.37).sin() * 0.5 + 0.5);
                emit = add(scale(blackbody(c.temperature.max(1300.0)), flicker * 1.3), [0.3, 0.05, 0.0]);
                [0.35, 0.08, 0.02]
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
                col
            }
        };
        (base, emit)
    }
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

/// Open-sky backdrop: dusk gradient, twinkling stars, two mountain ranges.
fn backdrop(x: usize, y: usize, h: usize, time: f32) -> Rgb {
    let t = y as f32 / h as f32;
    let sky = mix([0.03, 0.04, 0.095], [0.17, 0.10, 0.21], t.powf(1.4));
    let xf = x as f32;
    let ridge = |base: f32, a: f32, f: f32, phase: f32| {
        let n = (xf * f + phase).sin() * 0.55 + (xf * f * 2.3 + phase * 1.7).sin() * 0.3 + (xf * f * 5.1 + phase * 0.4).sin() * 0.15;
        (base - a * n) * h as f32
    };
    let far = ridge(0.62, 0.10, 0.021, 1.0);
    let near = ridge(0.74, 0.08, 0.034, 4.2);
    let yf = y as f32;
    if yf > near {
        return mix(sky, [0.06, 0.045, 0.09], 0.85);
    }
    if yf > far {
        return mix(sky, [0.11, 0.08, 0.16], 0.6);
    }
    let star = hash01(x, y, 7);
    if star > 0.988 && t < 0.6 {
        let tw = 0.6 + 0.4 * (time * (1.5 + star * 3.0) + star * 40.0).sin();
        let b = (star - 0.988) / 0.012 * 0.7 * tw;
        return add(sky, [b, b, b * 1.1]);
    }
    sky
}

/// Dark, slightly mottled earth behind underground air pockets.
fn cave_wall(x: usize, y: usize) -> Rgb {
    let n = hash01(x / 2, y / 2, 3);
    scale([0.085, 0.06, 0.05], 0.85 + 0.3 * n)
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

/// Separable box blur of radius `r`, in place on `buf`.
fn box_blur(buf: &mut [Rgb], scratch: &mut [Rgb], w: usize, h: usize, r: usize) {
    let inv = 1.0 / (2 * r + 1) as f32;
    // Horizontal: buf -> scratch.
    for y in 0..h {
        let row = y * w;
        let mut acc = [0.0f32; 3];
        for k in 0..=r.min(w - 1) {
            acc = add(acc, buf[row + k]);
        }
        for x in 0..w {
            scratch[row + x] = scale(acc, inv);
            if x + r + 1 < w {
                acc = add(acc, buf[row + x + r + 1]);
            }
            if x >= r {
                acc = sub(acc, buf[row + x - r]);
            }
        }
    }
    // Vertical: scratch -> buf.
    for x in 0..w {
        let mut acc = [0.0f32; 3];
        for k in 0..=r.min(h - 1) {
            acc = add(acc, scratch[k * w + x]);
        }
        for y in 0..h {
            buf[y * w + x] = scale(acc, inv);
            if y + r + 1 < h {
                acc = add(acc, scratch[(y + r + 1) * w + x]);
            }
            if y >= r {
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
