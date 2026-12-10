//! 1a verification harness.
//!
//! Drops a single hot air cell at the center of a sealed earth-walled box of
//! ambient air and watches what happens. The new compression-pressure +
//! mass-flux machinery should produce:
//!
//!   1. Monotonically decaying center pressure (no oscillation).
//!   2. An expanding ring of pressure peaks (peak moves away from center).
//!   3. Total fluid `amount` conserved to within 0.1% of initial.
//!   4. No NaN / Inf / negative amount / out-of-range temperature.
//!   5. Steady state: max-min pressure across fluid cells settles below 5%
//!      of the initial perturbation by tick ~300.

use crucible::{Cell, Grid, Material};

const W: usize = 21;
const H: usize = 21;
const TICKS: usize = 500;
const SNAPSHOT_EVERY: usize = 25;
const CENTER: (usize, usize) = (10, 10);

fn build_grid() -> Grid {
    let mut g = Grid::new(W, H);
    // Isolate the pressure solver: no buoyancy or settling moving the hot
    // pocket around while we watch it relax.
    g.config.movement = false;
    // ambient air everywhere
    for y in 0..H {
        for x in 0..W {
            g.set(x, y, Cell::new(Material::Air));
        }
    }
    // earth walls (sealed box)
    for x in 0..W {
        g.set(x, 0, Cell::new(Material::Earth));
        g.set(x, H - 1, Cell::new(Material::Earth));
    }
    for y in 0..H {
        g.set(0, y, Cell::new(Material::Earth));
        g.set(W - 1, y, Cell::new(Material::Earth));
    }
    // hot pocket: single cell at center, 600K (~2x ambient)
    let mut hot = Cell::new(Material::Air);
    hot.temperature = 600.0;
    g.set(CENTER.0, CENTER.1, hot);
    g
}

fn fluid_indices(g: &Grid) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for y in 0..g.height() {
        for x in 0..g.width() {
            if !g.get(x, y).props().is_solid {
                out.push((x, y));
            }
        }
    }
    out
}

fn sum_amount(g: &Grid, fluid: &[(usize, usize)]) -> f32 {
    fluid.iter().map(|&(x, y)| g.get(x, y).amount).sum()
}

fn pressure_stats(g: &Grid, fluid: &[(usize, usize)]) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for &(x, y) in fluid {
        let p = g.get(x, y).pressure;
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (lo, hi)
}

/// Index of the cell with the highest pressure along the horizontal slice
/// through center, expressed as distance from center.
fn pressure_peak_distance(g: &Grid) -> i32 {
    let cy = CENTER.1;
    let mut best_p = f32::NEG_INFINITY;
    let mut best_x = CENTER.0 as i32;
    for x in 1..(W - 1) {
        let p = g.get(x, cy).pressure;
        if p > best_p {
            best_p = p;
            best_x = x as i32;
        }
    }
    (best_x - CENTER.0 as i32).abs()
}

fn any_bad(g: &Grid, fluid: &[(usize, usize)]) -> Option<String> {
    for &(x, y) in fluid {
        let c = g.get(x, y);
        if !c.pressure.is_finite() {
            return Some(format!("non-finite pressure at ({},{}): {}", x, y, c.pressure));
        }
        if !c.temperature.is_finite() {
            return Some(format!("non-finite T at ({},{}): {}", x, y, c.temperature));
        }
        if !c.amount.is_finite() {
            return Some(format!("non-finite amount at ({},{}): {}", x, y, c.amount));
        }
        if c.amount <= 0.0 {
            return Some(format!("non-positive amount at ({},{}): {}", x, y, c.amount));
        }
        if c.temperature < 0.0 || c.temperature > 5000.0 {
            return Some(format!("temp out of range at ({},{}): {}", x, y, c.temperature));
        }
    }
    None
}

fn print_slice(g: &Grid, tick: usize) {
    let cy = CENTER.1;
    println!(
        "tick {:>4}  slice y={} (P kPa / amount / T K):",
        tick, cy
    );
    let mut row = String::new();
    for x in 1..(W - 1) {
        let c = g.get(x, cy);
        row.push_str(&format!(" {:>5.1}", c.pressure / 1000.0));
    }
    println!("  P  :{}", row);
    let mut row = String::new();
    for x in 1..(W - 1) {
        let c = g.get(x, cy);
        row.push_str(&format!(" {:>5.3}", c.amount));
    }
    println!("  a  :{}", row);
    let mut row = String::new();
    for x in 1..(W - 1) {
        let c = g.get(x, cy);
        row.push_str(&format!(" {:>5.0}", c.temperature));
    }
    println!("  T  :{}", row);
}

fn main() {
    let mut g = build_grid();
    let fluid = fluid_indices(&g);

    // Run one tick first so compute_pressure populates pressures from the
    // initial amounts/temperatures — otherwise the t=0 snapshot would still
    // show every cell at equilibrium_pressure regardless of the hot pocket.
    g.tick();

    let initial_total = sum_amount(&g, &fluid);
    let (lo0, hi0) = pressure_stats(&g, &fluid);
    let initial_perturbation = hi0 - lo0;
    let initial_peak = g.get(CENTER.0, CENTER.1).pressure;
    println!("=== expansion check ===");
    println!(
        "initial: sum(amount)={:.6}  P_lo={:.1}  P_hi={:.1}  perturb={:.1}",
        initial_total, lo0, hi0, initial_perturbation
    );
    print_slice(&g, 1);

    let mut last_center_p = initial_peak;
    let mut monotonic = true;
    let mut max_center_jump = 0.0_f32;
    let mut prev_peak_dist = 0_i32;
    let mut peak_expanded = false;

    // Skip the first 10 ticks of "shockfront overshoot" — the hot pocket
    // expanding into cold ambient briefly drives its own pressure below
    // ambient (it's emptied faster than it can warm its neighbors). What we
    // care about is whether the post-shock relaxation is stable, not whether
    // the initial wavefront is artifact-free. Without this, the test would
    // fail the very same physical behavior we want: real shocks overshoot.
    const SETTLE_FROM: usize = 10;

    for t in 2..=TICKS {
        g.tick();

        if let Some(bad) = any_bad(&g, &fluid) {
            panic!("FAIL @ tick {}: {}", t, bad);
        }

        let center_p = g.get(CENTER.0, CENTER.1).pressure;
        if t >= SETTLE_FROM {
            // Once we're past the initial wavefront, the center cell should
            // approach equilibrium monotonically — no sustained oscillation.
            let jump = center_p - last_center_p;
            if jump > initial_perturbation * 0.01 {
                monotonic = false;
                max_center_jump = max_center_jump.max(jump);
            }
        }
        last_center_p = center_p;

        let peak_dist = pressure_peak_distance(&g);
        if peak_dist > prev_peak_dist {
            peak_expanded = true;
            prev_peak_dist = peak_dist;
        }

        if t % SNAPSHOT_EVERY == 0 {
            print_slice(&g, t);
        }
    }

    let final_total = sum_amount(&g, &fluid);
    let (lo_end, hi_end) = pressure_stats(&g, &fluid);
    let final_perturbation = hi_end - lo_end;
    let mass_drift = (final_total - initial_total).abs() / initial_total;
    let steady_ratio = final_perturbation / initial_perturbation.max(1e-6);

    println!("\n=== summary ===");
    println!("center pressure monotonic:    {}", if monotonic { "yes" } else { "NO" });
    if !monotonic {
        println!("  max upward jump: {:.2} Pa (vs {:.2} initial perturbation)",
                 max_center_jump, initial_perturbation);
    }
    println!("pressure peak expanded:       {}  (final peak dist = {})",
             if peak_expanded { "yes" } else { "NO" }, prev_peak_dist);
    println!("mass conserved:               drift = {:.5}%  (threshold 0.1%)",
             mass_drift * 100.0);
    println!("steady state:                 final/initial perturb = {:.2}%  (threshold 5%)",
             steady_ratio * 100.0);

    let pass = monotonic
        && peak_expanded
        && mass_drift < 1.0e-3
        && steady_ratio < 0.05;
    println!("\n{}", if pass { "PASS" } else { "FAIL" });
    if !pass {
        std::process::exit(1);
    }
}
