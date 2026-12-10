//! A procedural sound mix driven by what the simulation did each frame.
//! Every layer has a source on screen: casts, boils, melts, fire, moving
//! water. Nothing plays under the physics except wind.

use std::f32::consts::{PI, TAU};

pub const SR: usize = 48_000;

#[derive(Clone, Copy)]
pub enum EvKind {
    /// Stone landing or a footfall: low and dry.
    Thud,
    /// A boil burst: sub thump plus a steam hiss tail.
    Burst,
    /// The status window appearing.
    Tick,
}

#[derive(Clone, Copy)]
pub struct Ev {
    pub kind: EvKind,
    /// -1 left, +1 right.
    pub pan: f32,
    /// Roughly 0..1.
    pub mag: f32,
}

/// Levels for one video frame. Continuous layers are 0..1.
#[derive(Clone, Default)]
pub struct AFrame {
    pub wind: f32,
    pub master: f32,
    /// Heat cast: level, and 0..1 pitch that follows the temperature.
    pub hiss: f32,
    pub hiss_pitch: f32,
    /// Cool cast.
    pub crackle: f32,
    pub crackle_pitch: f32,
    /// Water cast.
    pub pour: f32,
    /// Where the cast is, for panning.
    pub cast_pan: f32,
    pub fire: f32,
    pub fire_pan: f32,
    pub simmer: f32,
    pub steam: f32,
    pub drips: f32,
    pub freezes: f32,
    pub flow: f32,
    pub event_pan: f32,
    pub events: Vec<Ev>,
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn u(&mut self) -> f32 {
        self.f() * 0.5 + 0.5
    }
}

/// Chamberlin state-variable filter.
#[derive(Default)]
struct Svf {
    lp: f32,
    bp: f32,
}
impl Svf {
    fn run(&mut self, x: f32, f: f32, q: f32) -> (f32, f32, f32) {
        let fc = 2.0 * (PI * f.min(SR as f32 * 0.2) / SR as f32).sin();
        self.lp += fc * self.bp;
        let hp = x - self.lp - self.bp / q;
        self.bp += fc * hp;
        (self.lp, self.bp, hp)
    }
}

fn pan2(pan: f32) -> (f32, f32) {
    let a = (pan.clamp(-1.0, 1.0) + 1.0) * PI * 0.25;
    (a.cos(), a.sin())
}

/// A short tone or noise burst.
struct Voice {
    t: f32,
    dur: f32,
    f0: f32,
    f1: f32,
    tau: f32,
    amp: f32,
    pan: f32,
    phase: f32,
    /// 0 = sine, else lowpassed (1) or highpassed (2) noise.
    noise: u8,
    filt: Svf,
}

impl Voice {
    fn sine(f0: f32, f1: f32, tau: f32, dur: f32, amp: f32, pan: f32) -> Self {
        Self {
            t: 0.0,
            dur,
            f0,
            f1,
            tau,
            amp,
            pan,
            phase: 0.0,
            noise: 0,
            filt: Svf::default(),
        }
    }
    fn noise(kind: u8, f: f32, tau: f32, dur: f32, amp: f32, pan: f32) -> Self {
        Self {
            t: 0.0,
            dur,
            f0: f,
            f1: f,
            tau,
            amp,
            pan,
            phase: 0.0,
            noise: kind,
            filt: Svf::default(),
        }
    }
    fn next(&mut self, rng: &mut Rng) -> f32 {
        let k = (self.t / self.dur).min(1.0);
        let f = self.f0 * (self.f1 / self.f0).powf(k);
        let env = (-self.t / self.tau).exp() * (self.t * 2000.0).min(1.0);
        let s = match self.noise {
            0 => {
                self.phase = (self.phase + TAU * f / SR as f32) % TAU;
                self.phase.sin()
            }
            1 => self.filt.run(rng.f(), f, 0.7).0,
            _ => self.filt.run(rng.f(), f, 0.7).2,
        };
        self.t += 1.0 / SR as f32;
        s * env * self.amp
    }
}

/// Renders the mix as interleaved stereo f32, normalised.
pub fn synth(frames: &[AFrame], fps: usize) -> Vec<f32> {
    let spf = SR / fps;
    let mut out = Vec::with_capacity(frames.len() * spf * 2);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut voices: Vec<Voice> = Vec::new();
    let (mut brown_l, mut brown_r) = (0.0f32, 0.0f32);
    let (mut wind_l, mut wind_r) = (Svf::default(), Svf::default());
    let mut hiss_f = Svf::default();
    let mut crackle_f = Svf::default();
    let mut pour_f = Svf::default();
    let mut steam_f = Svf::default();
    let mut flow_f = Svf::default();
    let mut flow_lo = Svf::default();
    let mut fire_lo = Svf::default();
    let mut prev = AFrame::default();
    let mut lfo = 0.0f32;

    for fr in frames {
        // Transient events start at the top of the frame.
        for e in &fr.events {
            let m = e.mag.clamp(0.0, 1.5);
            match e.kind {
                EvKind::Thud => {
                    voices.push(Voice::sine(95.0, 48.0, 0.09, 0.4, 0.55 * m, e.pan));
                    voices.push(Voice::noise(1, 900.0, 0.025, 0.12, 0.35 * m, e.pan));
                }
                EvKind::Burst => {
                    voices.push(Voice::sine(72.0, 30.0, 0.32, 1.4, 0.95 * m, e.pan));
                    voices.push(Voice::noise(1, 260.0, 0.12, 0.6, 0.6 * m, e.pan));
                    voices.push(Voice::noise(2, 2400.0, 0.55, 2.2, 0.32 * m, e.pan));
                }
                EvKind::Tick => voices.push(Voice::sine(2100.0, 2000.0, 0.01, 0.06, 0.08, -0.4)),
            }
        }
        for i in 0..spf {
            let k = i as f32 / spf as f32;
            let lerp = |a: f32, b: f32| a + (b - a) * k;
            let master = lerp(prev.master, fr.master);
            let mut l = 0.0f32;
            let mut r = 0.0f32;

            // Wind: two brown noises, lowpassed, slowly swelling.
            lfo += 1.0 / SR as f32;
            brown_l = (brown_l + rng.f() * 0.02) * 0.998;
            brown_r = (brown_r + rng.f() * 0.02) * 0.998;
            let swell = 0.75 + 0.25 * (lfo * 0.23).sin() * (lfo * 0.071 + 1.0).sin();
            let w = lerp(prev.wind, fr.wind) * swell * 1.6;
            l += wind_l.run(brown_l, 380.0, 0.8).0 * w;
            r += wind_r.run(brown_r, 420.0, 0.8).0 * w;

            let (cl, cr) = pan2(lerp(prev.cast_pan, fr.cast_pan));
            // Heat: a burner hiss whose pitch follows the temperature.
            let hiss = lerp(prev.hiss, fr.hiss);
            if hiss > 1e-4 {
                let f = 900.0 + 3800.0 * lerp(prev.hiss_pitch, fr.hiss_pitch);
                let s = hiss_f.run(rng.f(), f, 1.4).1 * hiss * 0.22;
                l += s * cl;
                r += s * cr;
            }
            // Cool: sparse clicks ringing a falling resonance.
            let crackle = lerp(prev.crackle, fr.crackle);
            let imp = if rng.u() < crackle * 140.0 / SR as f32 {
                rng.f() * 3.0
            } else {
                0.0
            };
            let f = 1200.0 + 3200.0 * lerp(prev.crackle_pitch, fr.crackle_pitch);
            let s = crackle_f.run(imp, f, 9.0).1 * 0.35;
            l += s * cl;
            r += s * cr;
            // Water: a band of noise with bubbles.
            let pour = lerp(prev.pour, fr.pour);
            if pour > 1e-4 {
                let s = pour_f.run(rng.f(), 650.0 + 250.0 * rng.u(), 0.9).1 * pour * 0.3;
                l += s * cl;
                r += s * cr;
                if rng.u() < pour * 30.0 / SR as f32 {
                    voices.push(Voice::sine(
                        500.0 + 600.0 * rng.u(),
                        1300.0,
                        0.015,
                        0.05,
                        0.08,
                        lerp(prev.cast_pan, fr.cast_pan),
                    ));
                }
            }

            let ep = lerp(prev.event_pan, fr.event_pan);
            let (el, er) = pan2(ep);
            // Simmer: small rising blips.
            let simmer = lerp(prev.simmer, fr.simmer);
            if rng.u() < simmer * 90.0 / SR as f32 {
                voices.push(Voice::sine(
                    280.0 + 600.0 * rng.u(),
                    900.0,
                    0.012,
                    0.05,
                    0.12,
                    ep + rng.f() * 0.2,
                ));
            }
            // Ongoing steam.
            let steam = lerp(prev.steam, fr.steam);
            if steam > 1e-4 {
                let s = steam_f.run(rng.f(), 3200.0, 0.7).2 * steam * 0.2;
                l += s * el;
                r += s * er;
            }
            // Melting: drips.
            let drips = lerp(prev.drips, fr.drips);
            if rng.u() < drips * 40.0 / SR as f32 {
                voices.push(Voice::sine(
                    1500.0 + 900.0 * rng.u(),
                    800.0,
                    0.02,
                    0.08,
                    0.09,
                    ep + rng.f() * 0.3,
                ));
            }
            // Freezing: brittle ticks.
            let freezes = lerp(prev.freezes, fr.freezes);
            if rng.u() < freezes * 60.0 / SR as f32 {
                voices.push(Voice::noise(
                    2,
                    5000.0,
                    0.004,
                    0.02,
                    0.25,
                    ep + rng.f() * 0.3,
                ));
            }
            // Moving water: a rush with some low body.
            let flow = lerp(prev.flow, fr.flow);
            if flow > 1e-4 {
                let n = rng.f();
                let s = (flow_f.run(n, 520.0, 0.6).1 * 0.5 + flow_lo.run(n, 140.0, 0.7).0 * 0.6)
                    * flow
                    * 0.4;
                l += s * el;
                r += s * er;
            }
            // Fire: low roar and crackle.
            let fire = lerp(prev.fire, fr.fire);
            if fire > 1e-4 {
                let (fl, frr) = pan2(lerp(prev.fire_pan, fr.fire_pan));
                let s = fire_lo.run(rng.f(), 160.0, 0.7).0 * fire * 0.25;
                l += s * fl;
                r += s * frr;
                if rng.u() < fire * 25.0 / SR as f32 {
                    voices.push(Voice::noise(
                        2,
                        3000.0,
                        0.003,
                        0.015,
                        0.18 * fire,
                        lerp(prev.fire_pan, fr.fire_pan) + rng.f() * 0.3,
                    ));
                }
            }

            for v in voices.iter_mut() {
                let s = v.next(&mut rng);
                let (vl, vr) = pan2(v.pan);
                l += s * vl;
                r += s * vr;
            }
            voices.retain(|v| v.t < v.dur);

            out.push(l * master);
            out.push(r * master);
        }
        prev = fr.clone();
    }

    // Gentle soft clip, then normalise to -1 dBFS.
    for s in out.iter_mut() {
        *s = (*s * 1.4).tanh() / 1.4f32.tanh();
    }
    let peak = out.iter().fold(1e-6f32, |m, s| m.max(s.abs()));
    let g = 0.89 / peak;
    for s in out.iter_mut() {
        *s *= g;
    }
    out
}

pub fn write_wav(path: &std::path::Path, samples: &[f32]) -> std::io::Result<()> {
    use std::io::Write;
    let data_len = (samples.len() * 2) as u32;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&(SR as u32).to_le_bytes())?;
    f.write_all(&(SR as u32 * 4).to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for s in samples {
        f.write_all(&((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())?;
    }
    Ok(())
}
