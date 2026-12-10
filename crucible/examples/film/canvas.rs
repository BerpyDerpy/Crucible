//! The frame being composed: the engine's render, with the player, mana and
//! overlays drawn on top in anti-aliased vector shapes and text.

use ab_glyph::{Font, FontVec, PxScale, ScaleFont, point};
use tiny_skia::{FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, Transform};

pub type Rgb = [f32; 3];

pub const fn hex(v: u32) -> Rgb {
    [
        ((v >> 16) & 255) as f32 / 255.0,
        ((v >> 8) & 255) as f32 / 255.0,
        (v & 255) as f32 / 255.0,
    ]
}

pub struct Canvas {
    pub pm: Pixmap,
    /// Overlay units: 1.0 at 1920×1080, 0.5 at 960×540.
    pub u: f32,
}

fn paint(c: Rgb, a: f32) -> Paint<'static> {
    let mut p = Paint::default();
    p.set_color_rgba8(
        (c[0] * 255.0) as u8,
        (c[1] * 255.0) as u8,
        (c[2] * 255.0) as u8,
        (a.clamp(0.0, 1.0) * 255.0) as u8,
    );
    p.anti_alias = true;
    p
}

impl Canvas {
    pub fn new(w: u32, h: u32, u: f32) -> Self {
        Self {
            pm: Pixmap::new(w, h).unwrap(),
            u,
        }
    }

    pub fn width(&self) -> f32 {
        self.pm.width() as f32
    }
    pub fn height(&self) -> f32 {
        self.pm.height() as f32
    }

    pub fn clear(&mut self) {
        self.pm.fill(tiny_skia::Color::BLACK);
    }

    /// Copies the renderer's opaque RGBA output in, shifted by `shake`
    /// pixels (edges clamp).
    pub fn load_world(&mut self, px: &[[u8; 4]], w: usize, h: usize, shake: (i32, i32)) {
        let (cw, ch) = (self.pm.width() as usize, self.pm.height() as usize);
        let data = self.pm.data_mut();
        for y in 0..ch {
            let sy = (y as i32 - shake.1).clamp(0, h as i32 - 1) as usize;
            for x in 0..cw {
                let sx = (x as i32 - shake.0).clamp(0, w as i32 - 1) as usize;
                let s = px[sy * w + sx];
                let i = (y * cw + x) * 4;
                data[i..i + 4].copy_from_slice(&[s[0], s[1], s[2], 255]);
            }
        }
    }

    pub fn circle(&mut self, x: f32, y: f32, r: f32, c: Rgb, a: f32) {
        if a <= 0.0 || r <= 0.0 {
            return;
        }
        if let Some(path) = PathBuilder::from_circle(x, y, r) {
            self.pm.fill_path(
                &path,
                &paint(c, a),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    pub fn ring(&mut self, x: f32, y: f32, r: f32, width: f32, c: Rgb, a: f32) {
        if let Some(path) = PathBuilder::from_circle(x, y, r) {
            let s = Stroke {
                width,
                ..Default::default()
            };
            self.pm
                .stroke_path(&path, &paint(c, a), &s, Transform::identity(), None);
        }
    }

    pub fn line(&mut self, pts: &[(f32, f32)], width: f32, c: Rgb, a: f32) {
        if pts.len() < 2 || a <= 0.0 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0].0, pts[0].1);
        for p in &pts[1..] {
            pb.line_to(p.0, p.1);
        }
        if let Some(path) = pb.finish() {
            let s = Stroke {
                width,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..Default::default()
            };
            self.pm
                .stroke_path(&path, &paint(c, a), &s, Transform::identity(), None);
        }
    }

    /// A hairline with square ends, for readouts and the status window.
    pub fn hairline(&mut self, a0: (f32, f32), a1: (f32, f32), c: Rgb, a: f32) {
        let mut pb = PathBuilder::new();
        pb.move_to(a0.0, a0.1);
        pb.line_to(a1.0, a1.1);
        if let Some(path) = pb.finish() {
            let s = Stroke {
                width: (1.2 * self.u).max(1.0),
                ..Default::default()
            };
            self.pm
                .stroke_path(&path, &paint(c, a), &s, Transform::identity(), None);
        }
    }

    pub fn poly(&mut self, pts: &[(f32, f32)], c: Rgb, a: f32) {
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0].0, pts[0].1);
        for p in &pts[1..] {
            pb.line_to(p.0, p.1);
        }
        pb.close();
        if let Some(path) = pb.finish() {
            self.pm.fill_path(
                &path,
                &paint(c, a),
                FillRule::Winding,
                Transform::identity(),
                None,
            );
        }
    }

    /// Multiplies the frame toward black: 1 leaves it, 0 is black.
    pub fn fade(&mut self, k: f32) {
        if k >= 1.0 {
            return;
        }
        let k = k.clamp(0.0, 1.0);
        for v in self.pm.data_mut().as_chunks_mut::<4>().0 {
            for c in &mut v[..3] {
                *c = (*c as f32 * k) as u8;
            }
        }
    }

    pub fn rgb(&self, out: &mut Vec<u8>) {
        out.clear();
        for v in self.pm.data().as_chunks::<4>().0 {
            out.extend_from_slice(&v[..3]);
        }
    }

    pub fn save_png(&self, path: &std::path::Path) {
        let f = std::fs::File::create(path).unwrap();
        let mut enc = png::Encoder::new(
            std::io::BufWriter::new(f),
            self.pm.width(),
            self.pm.height(),
        );
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut rgb = Vec::new();
        self.rgb(&mut rgb);
        enc.write_header().unwrap().write_image_data(&rgb).unwrap();
    }

    /// Blends one coverage sample of colour `c` into an opaque pixel.
    fn blend(&mut self, x: i32, y: i32, c: Rgb, a: f32) {
        let (w, h) = (self.pm.width() as i32, self.pm.height() as i32);
        if x < 0 || y < 0 || x >= w || y >= h || a <= 0.0 {
            return;
        }
        let i = ((y * w + x) * 4) as usize;
        let d = &mut self.pm.data_mut()[i..i + 3];
        for k in 0..3 {
            d[k] = (d[k] as f32 * (1.0 - a) + c[k] * 255.0 * a).round() as u8;
        }
    }
}

#[derive(Clone, Copy)]
pub enum Weight {
    Light,
    Regular,
    Medium,
}

/// One sans family in three weights. No monospace anywhere: numbers get
/// fixed-width digits by laying each digit in the widest digit's advance.
pub struct Fonts {
    light: FontVec,
    regular: FontVec,
    medium: FontVec,
}

impl Fonts {
    /// Fira Sans from the system, or from `$CRUCIBLE_FONTS` (a directory with
    /// `<Family>-Light`, `-Regular` and `-Medium` .otf/.ttf files, family
    /// name in `$CRUCIBLE_FONT_FAMILY`).
    pub fn load() -> Self {
        let dir = std::env::var("CRUCIBLE_FONTS")
            .unwrap_or_else(|_| "/usr/share/fonts/opentype/fira".into());
        let family = std::env::var("CRUCIBLE_FONT_FAMILY").unwrap_or_else(|_| "FiraSans".into());
        let load = |w: &str| {
            for ext in ["otf", "ttf"] {
                let p = format!("{dir}/{family}-{w}.{ext}");
                if let Ok(bytes) = std::fs::read(&p) {
                    return FontVec::try_from_vec(bytes).unwrap_or_else(|_| panic!("bad font {p}"));
                }
            }
            panic!("font {family}-{w} not found in {dir}");
        };
        Self {
            light: load("Light"),
            regular: load("Regular"),
            medium: load("Medium"),
        }
    }

    fn font(&self, w: Weight) -> &FontVec {
        match w {
            Weight::Light => &self.light,
            Weight::Regular => &self.regular,
            Weight::Medium => &self.medium,
        }
    }

    /// Glyph positions (id, x) and total width for `text`.
    fn layout(
        &self,
        w: Weight,
        size: f32,
        text: &str,
        tabular: bool,
    ) -> (Vec<(ab_glyph::GlyphId, f32)>, f32) {
        let font = self.font(w).as_scaled(PxScale::from(size));
        let digit = ('0'..='9')
            .map(|d| font.h_advance(font.glyph_id(d)))
            .fold(0.0, f32::max);
        let mut x = 0.0;
        let mut prev = None;
        let mut out = Vec::new();
        for ch in text.chars() {
            let id = font.glyph_id(ch);
            if let Some(p) = prev {
                x += font.kern(p, id);
            }
            let adv = font.h_advance(id);
            if tabular && ch.is_ascii_digit() {
                out.push((id, x + (digit - adv) * 0.5));
                x += digit;
            } else {
                out.push((id, x));
                x += adv;
            }
            prev = Some(id);
        }
        (out, x)
    }

    pub fn width(&self, w: Weight, size: f32, text: &str, tabular: bool) -> f32 {
        self.layout(w, size, text, tabular).1
    }

    /// Draws `text` with its left end at `x` and baseline at `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        cv: &mut Canvas,
        w: Weight,
        size: f32,
        x: f32,
        y: f32,
        text: &str,
        c: Rgb,
        a: f32,
        tabular: bool,
    ) {
        if a <= 0.0 {
            return;
        }
        let (glyphs, _) = self.layout(w, size, text, tabular);
        let font = self.font(w);
        for (id, gx) in glyphs {
            let g = id.with_scale_and_position(PxScale::from(size), point(x + gx, y));
            if let Some(og) = font.outline_glyph(g) {
                let b = og.px_bounds();
                og.draw(|px, py, cov| {
                    cv.blend(
                        b.min.x as i32 + px as i32,
                        b.min.y as i32 + py as i32,
                        c,
                        cov * a,
                    )
                });
            }
        }
    }
}
