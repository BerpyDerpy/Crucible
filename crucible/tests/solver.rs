//! Conservation and stability properties of the continuum solver. These
//! replace the old print-and-eyeball harnesses (`expansion_check`,
//! `dome_check`) with assertions, so CI catches regressions.

use crucible::*;

fn sealed_box(w: usize, h: usize) -> Grid {
    let mut g = Grid::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let wall = x == 0 || y == 0 || x == w - 1 || y == h - 1;
            g.set(x, y, Cell::new(if wall { Material::Earth } else { Material::Air }));
        }
    }
    g
}

fn interior(g: &Grid) -> impl Iterator<Item = (usize, usize)> + '_ {
    (1..g.height() - 1).flat_map(move |y| (1..g.width() - 1).map(move |x| (x, y)))
}

/// Total thermal energy (temperature × heat capacity), in K-equivalents.
fn heat_content(g: &Grid) -> f64 {
    g.cells().iter().map(|c| c.temperature as f64 * c.props().heat_capacity as f64).sum()
}

// --- pressure ---------------------------------------------------------------

/// A hot pocket in a sealed box: pressure should spike, spread outward as
/// a ring, relax monotonically without ringing, and conserve mass.
#[test]
fn hot_pocket_expands_and_relaxes_without_ringing() {
    const N: usize = 21;
    const C: usize = 10;
    let mut g = sealed_box(N, N);
    g.config.movement = false;
    g.get_mut(C, C).temperature = 600.0;
    g.tick();

    let fluid: Vec<_> = interior(&g).collect();
    let mass = |g: &Grid| fluid.iter().map(|&(x, y)| g.get(x, y).amount as f64).sum::<f64>();
    let spread = |g: &Grid| {
        let ps = fluid.iter().map(|&(x, y)| g.get(x, y).pressure);
        let (lo, hi) = ps.fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)));
        hi - lo
    };
    let m0 = mass(&g);
    let s0 = spread(&g);
    let p0 = g.get(C, C).pressure;
    assert!(p0 > 150_000.0, "heated gas should be over-pressured, got {p0:.0} Pa");

    let mut last_center = p0;
    let mut furthest_peak = 0;
    for t in 2..=500 {
        g.tick();
        for &(x, y) in &fluid {
            let c = g.get(x, y);
            assert!(c.pressure.is_finite() && c.amount.is_finite() && c.amount > 0.0, "bad state at ({x},{y}) tick {t}");
        }
        let center = g.get(C, C).pressure;
        if t >= 10 {
            assert!(center - last_center < s0 * 0.01, "centre pressure rose again at tick {t}: ringing");
        }
        last_center = center;
        let peak_x = (1..N - 1).max_by(|&a, &b| g.get(a, C).pressure.total_cmp(&g.get(b, C).pressure)).unwrap();
        furthest_peak = furthest_peak.max(peak_x.abs_diff(C));
    }
    assert!(furthest_peak >= 5, "pressure peak should travel outward, only reached {furthest_peak}");
    let drift = ((mass(&g) - m0) / m0).abs();
    assert!(drift < 1e-3, "mass drifted {:.4}%", drift * 100.0);
    assert!(spread(&g) < s0 * 0.05, "pressure should settle to within 5% of the initial disturbance");
}

// --- heat -------------------------------------------------------------------

/// Without sources or phase changes, conduction only moves heat around.
#[test]
fn conduction_conserves_heat() {
    let mut g = sealed_box(24, 24);
    g.config.movement = false;
    for (x, y) in interior(&g).collect::<Vec<_>>() {
        let (m, t) = match (x / 6 + y / 6) % 3 {
            0 => (Material::Water, 300.0 + x as f32),
            1 => (Material::Earth, 340.0),
            _ => (Material::Air, 280.0 + y as f32 * 2.0),
        };
        g.set(x, y, Cell::new(m).with_temperature(t));
    }
    let e0 = heat_content(&g);
    g.run(400);
    let e1 = heat_content(&g);
    assert!(((e1 - e0) / e0).abs() < 1e-4, "heat content changed: {e0:.1} -> {e1:.1}");
}

/// Thin air carries little heat: an ice block in warm air should last,
/// while the same block in warm water melts quickly.
#[test]
fn air_melts_ice_far_slower_than_water() {
    let melt_ticks = |surround: Material| {
        let mut g = sealed_box(16, 16);
        g.config.movement = false;
        for (x, y) in interior(&g).collect::<Vec<_>>() {
            g.set(x, y, Cell::new(surround).with_temperature(300.0));
        }
        for y in 6..10 {
            for x in 6..10 {
                g.set(x, y, Cell::new(Material::Ice).with_temperature(260.0));
            }
        }
        (1..=20_000).find(|_| {
            g.tick();
            !g.cells().iter().any(|c| c.material == Material::Ice)
        })
    };
    let in_water = melt_ticks(Material::Water).expect("ice in warm water should melt");
    let in_air = melt_ticks(Material::Air).unwrap_or(20_000);
    assert!(in_air > in_water * 10, "ice melted in {in_air} ticks in air vs {in_water} in water");
}

/// Latent heat: water heated past boiling holds at 373.15 K while the
/// buffer fills, and only then turns to steam.
#[test]
fn boiling_water_holds_at_the_boiling_point() {
    let mut g = sealed_box(5, 5);
    g.config.movement = false;
    g.config.temp_diffusion_rate = 0.0;
    g.set(2, 2, Cell::new(Material::Water).with_temperature(360.0));
    let boil = g.config.water_boil_temp;
    let mut pinned = 0;
    for _ in 0..200 {
        g.get_mut(2, 2).temperature += 5.0;
        g.tick();
        let c = g.get(2, 2);
        if c.material == Material::Steam {
            break;
        }
        assert!(c.temperature <= boil + 1e-3, "liquid water above boiling: {}", c.temperature);
        if (c.temperature - boil).abs() < 1e-3 {
            pinned += 1;
        }
    }
    assert_eq!(g.get(2, 2).material, Material::Steam);
    let expected = (g.config.water_latent_heat / 5.0) as usize;
    assert!(pinned + 1 >= expected, "held at boiling for {pinned} ticks, expected about {expected}");
}

/// Freezing is the mirror image: held at 273.15 K until the fusion buffer
/// drains, then ice.
#[test]
fn freezing_water_holds_at_the_melting_point() {
    let mut g = sealed_box(5, 5);
    g.config.movement = false;
    g.config.temp_diffusion_rate = 0.0;
    g.set(2, 2, Cell::new(Material::Water).with_temperature(280.0));
    let melt = g.config.ice_melt_temp;
    let mut pinned = 0;
    for _ in 0..400 {
        g.get_mut(2, 2).temperature -= 5.0;
        g.tick();
        let c = g.get(2, 2);
        if c.material == Material::Ice {
            break;
        }
        if (c.temperature - melt).abs() < 1e-3 {
            pinned += 1;
        }
    }
    assert_eq!(g.get(2, 2).material, Material::Ice);
    let expected = (g.config.ice_latent_heat / 5.0) as usize;
    assert!(pinned + 1 >= expected, "held at melting for {pinned} ticks, expected about {expected}");
}

/// An earth dome around a fire, set close to one wall. The inside warms,
/// the near wall conducts heat (and warms the air just outside it, which
/// rises), but the far side of the dome stays at ambient. (Formerly
/// `examples/dome_check.rs`.)
#[test]
fn earth_dome_insulates_a_fire() {
    let (w, h) = (80, 80);
    let mut g = Grid::new(w, h);
    let (cx, cy, r) = (40.0f32, 40.0f32, 30.0f32);
    for y in 0..h {
        for x in 0..w {
            let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
            if (d - r).abs() < 1.0 {
                g.set(x, y, Cell::new(Material::Earth));
            }
        }
    }
    for y in 25..55 {
        g.set(15, y, Cell::new(Material::Fire));
    }
    g.run(1200);
    let inside = g.get(40, 40).temperature;
    let near_wall = g.get(10, 40);
    let far_outside = g.get(77, 40).temperature;
    assert!(inside > 330.0, "air inside the dome should have warmed, got {inside:.1} K");
    assert_eq!(near_wall.material, Material::Earth);
    assert!(near_wall.temperature > 400.0, "the wall beside the fire should conduct heat, got {:.1} K", near_wall.temperature);
    assert!(far_outside < 300.0, "air beyond the far wall should stay near ambient, got {far_outside:.1} K");
}

// --- movement ---------------------------------------------------------------

/// Flowing, spreading and droplet merging move water around but never
/// create or destroy it.
#[test]
fn liquid_movement_conserves_water() {
    let mut g = sealed_box(40, 30);
    g.config.temp_diffusion_rate = 0.0;
    for y in 2..10 {
        for x in 5..20 {
            g.set(x, y, Cell::new(Material::Water));
        }
    }
    // Sparse droplets scattered above, as left by condensing steam.
    for x in (22..38).step_by(2) {
        let mut d = Cell::new(Material::Water);
        d.amount = 0.05;
        d.density = 1000.0 * d.amount;
        g.set(x, 3, d);
    }
    let water = |g: &Grid| -> f64 {
        g.cells().iter().filter(|c| c.material == Material::Water).map(|c| c.amount as f64).sum()
    };
    let w0 = water(&g);
    g.run(600);
    let w1 = water(&g);
    assert!(((w1 - w0) / w0).abs() < 1e-4, "water amount changed: {w0:.4} -> {w1:.4}");
}

/// A reservoir released into an empty box levels out instead of slumping
/// into a permanent dune.
#[test]
fn water_levels_out() {
    let mut g = sealed_box(60, 20);
    for y in 4..18 {
        for x in 1..12 {
            g.set(x, y, Cell::new(Material::Water));
        }
    }
    g.run(1500);
    let heights: Vec<usize> = (1..59)
        .map(|x| (1..19).filter(|&y| g.get(x, y).material == Material::Water).count())
        .collect();
    let (lo, hi) = (*heights.iter().min().unwrap(), *heights.iter().max().unwrap());
    assert!(hi - lo <= 2, "surface should be nearly flat, column heights range {lo}..{hi}");
}
