use crate::cell::{Cell, Material, Vec2};

#[derive(Debug, Clone, Copy)]
pub struct PhysicsConfig {
    pub dt: f32,
    pub gravity: Vec2,
    pub temp_diffusion_rate: f32,
    /// Multiplier on the (amount / natural_amount) compression ratio when
    /// deriving pressure. Higher = stiffer fluid, faster pressure waves, less
    /// stable. The pressure baseline is the material's equilibrium_pressure;
    /// stiffness scales how aggressively over- or under-compression deviates
    /// from that baseline.
    pub compression_stiffness: f32,
    /// Per-tick fraction of the pressure gradient between two fluid neighbors
    /// that gets converted into mass flux. Stability requires keeping this
    /// low enough that no single flux moves more than ~25% of either cell's
    /// amount per tick — we additionally clamp inside `mass_flux`.
    pub mass_flux_rate: f32,
    pub advection_damping: f32,
    pub water_boil_temp: f32,
    pub water_latent_heat: f32,
    pub ice_melt_temp: f32,
    /// Latent heat of fusion in K-equivalents (energy to melt ice, divided
    /// by its heat capacity). Real ice: 334 J/g ÷ 2.1 J/g·K ≈ 160. This is
    /// what lets an ice wall stand in warm air for minutes.
    pub ice_latent_heat: f32,
    /// How many times more `amount` a cell holds right after water flashes
    /// to steam. Real water expands ~1600x; we use a game-scale ratio that
    /// gives a sharp, short-lived pressure spike without destabilising the
    /// flux solver. Condensation divides it back out, so mass round-trips.
    pub steam_expansion: f32,
    /// Enables the movement pass (liquids fall and spread, light gases rise,
    /// fast-moving cells are carried along their velocity). Off isolates the
    /// pressure/heat solver, which is what the verification harnesses want.
    pub movement: bool,
    /// Velocity gained per tick by a liquid cell with nothing under it,
    /// as a fraction of `gravity`.
    pub liquid_fall_accel: f32,
    /// Converts a pressure difference pushing on a liquid cell into velocity
    /// (divided by the cell's density). This is how a steam blast throws
    /// water around.
    pub liquid_pressure_accel: f32,
    /// Minimum speed before a cell is considered for a velocity-driven move.
    /// Below this, cells only move by buoyancy/settling.
    pub kick_speed: f32,
    /// Per-tick chance a gas cell random-walks sideways into a different
    /// gas. Makes steam billow instead of rising in a perfect column.
    pub gas_drift_chance: f32,
    /// Relative density difference required before a gas rises through
    /// another fluid. Prevents air-on-air churn from tiny thermal noise.
    pub buoyancy_threshold: f32,
    /// Linear drag factor between an entity and the fluid it overlaps,
    /// multiplied by the fluid's viscosity.
    pub entity_drag: f32,
    pub entity_pressure_force: f32,
    /// Horizontal share of the pressure force on entities. Physically this
    /// would be 1.0, but then a steam jump's direction depends on exactly
    /// which puddle cell boiled first; damping the sideways part keeps the
    /// core move readable while still letting a blast shove you.
    pub entity_lateral_pressure: f32,
    /// Entities live at a different scale from fluid cells; this converts
    /// `gravity` into cells/tick² for them.
    pub entity_gravity_scale: f32,
    pub entity_max_speed: f32,
    pub max_pressure: f32,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            dt: 1.0,
            gravity: Vec2::new(0.0, 9.81),
            temp_diffusion_rate: 0.18,
            compression_stiffness: 1.0,
            mass_flux_rate: 1.0e-6,
            advection_damping: 0.92,
            water_boil_temp: 373.15,
            water_latent_heat: 60.0,
            ice_melt_temp: 273.15,
            ice_latent_heat: 160.0,
            steam_expansion: 20.0,
            movement: true,
            liquid_fall_accel: 0.015,
            liquid_pressure_accel: 7.5e-3,
            kick_speed: 0.35,
            gas_drift_chance: 0.2,
            buoyancy_threshold: 0.05,
            entity_drag: 1.0,
            entity_pressure_force: 1.5e-6,
            entity_lateral_pressure: 0.5,
            entity_gravity_scale: 0.006,
            entity_max_speed: 3.0,
            max_pressure: 2_000_000.0,
        }
    }
}

impl PhysicsConfig {
    /// +1 when gravity points toward increasing y (down the screen), -1 when
    /// it is inverted, 0 when it is (near) zero.
    pub fn gravity_sign(&self) -> i32 {
        if self.gravity.y > 1e-3 {
            1
        } else if self.gravity.y < -1e-3 {
            -1
        } else {
            0
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RuleOutput {
    pub delta_temperature: f32,
    pub delta_amount: f32,
    pub delta_velocity: Vec2,
}

impl RuleOutput {
    pub fn merge(&mut self, other: RuleOutput) {
        self.delta_temperature += other.delta_temperature;
        self.delta_amount += other.delta_amount;
        self.delta_velocity = self.delta_velocity.add(other.delta_velocity);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct NeighborView {
    pub cell: Cell,
    pub present: bool,
}

impl NeighborView {
    pub const ABSENT: NeighborView = NeighborView {
        cell: Cell {
            material: Material::Earth,
            temperature: 293.15,
            pressure: 101_325.0,
            velocity: Vec2::ZERO,
            density: 2500.0,
            phase_energy: 0.0,
            amount: 1.0,
            seed: 0,
        },
        present: false,
    };
}

#[derive(Debug, Clone, Copy)]
pub struct Neighborhood {
    pub north: NeighborView,
    pub south: NeighborView,
    pub east: NeighborView,
    pub west: NeighborView,
}

impl Neighborhood {
    pub fn iter(&self) -> [(NeighborView, Vec2); 4] {
        [
            (self.north, Vec2::new(0.0, -1.0)),
            (self.south, Vec2::new(0.0, 1.0)),
            (self.east, Vec2::new(1.0, 0.0)),
            (self.west, Vec2::new(-1.0, 0.0)),
        ]
    }
}

pub fn temperature_diffusion(cell: &Cell, n: &Neighborhood, cfg: &PhysicsConfig) -> RuleOutput {
    // Each neighbour pair exchanges a heat flow q = conductance * ΔT, and
    // each side's temperature moves by q / heat_capacity. The same q leaves
    // one cell and enters the other, so energy is conserved.
    //
    // Stability (explicit Euler, 4-neighbour stencil): no single exchange
    // may move a cell more than 25% of the way to its neighbour, i.e.
    // conductance <= 0.25 * heat_capacity on *both* sides. Clamping against
    // the smaller capacity keeps the flow symmetric and stops low-capacity
    // gases from overshooting.
    let p = cell.props();
    let mut acc = 0.0_f32;
    for (nb, _) in n.iter() {
        if !nb.present {
            continue;
        }
        let q = nb.cell.props();
        let k = harmonic_mean(p.conductivity, q.conductivity);
        let max = 0.25 * p.heat_capacity.min(q.heat_capacity);
        let conductance = (cfg.temp_diffusion_rate * k * cfg.dt).min(max);
        acc += conductance * (nb.cell.temperature - cell.temperature) / p.heat_capacity;
    }
    RuleOutput {
        delta_temperature: acc,
        ..Default::default()
    }
}

fn harmonic_mean(a: f32, b: f32) -> f32 {
    if a + b <= 0.0 { 0.0 } else { 2.0 * a * b / (a + b) }
}

/// How much "stuff" this cell would hold at its current temperature if it
/// were sitting at its equilibrium pressure. Ideal-gas behaviour: at fixed
/// pressure, density falls as temperature rises, so a hot cell's natural
/// capacity *shrinks* and the material it already holds reads as
/// over-compressed — that is what makes heated gas push outward. Below
/// equilibrium_temp the capacity grows and the cell draws material in.
/// Solids return 1.0 and are not handled by the compression/flux machinery.
pub fn natural_amount(cell: &Cell) -> f32 {
    let p = cell.props();
    if p.is_solid {
        return 1.0;
    }
    let dt = cell.temperature - p.equilibrium_temp;
    1.0 / (1.0 + p.expansion_coefficient * dt).max(0.01)
}

/// Derives pressure from how compressed the cell is relative to its natural
/// (thermally-adjusted) amount. A cell at amount = natural sits at the
/// material's equilibrium pressure; over-stuffed or over-heated cells exceed
/// it, sparse or cold cells fall below. Solids are skipped — they keep
/// equilibrium pressure, which is harmless because no rule reads it.
pub fn compute_pressure(cell: &Cell, cfg: &PhysicsConfig) -> f32 {
    let p = cell.props();
    if p.is_solid {
        return p.equilibrium_pressure;
    }
    let ratio = cell.amount / natural_amount(cell);
    let scaled = 1.0 + cfg.compression_stiffness * (ratio - 1.0);
    (p.equilibrium_pressure * scaled).clamp(0.0, cfg.max_pressure)
}

/// Moves `amount` between fluid neighbors along the pressure gradient. The
/// flux per neighbor pair is symmetric — what leaves cell A enters cell B —
/// so total fluid mass is conserved up to the boundary. Solids are walls:
/// no flux crosses them, which makes the sealed-box test possible. Flux
/// also never crosses a liquid/gas boundary: gas pressure pushes on water
/// (see `liquid_forces`) rather than being absorbed into it.
///
/// Stability: the per-neighbor flux is clamped to 25% of the donor cell's
/// amount per tick, the same cap used by `temperature_diffusion`. This is a
/// CFL-style guard against checkerboarding when the pressure gradient is
/// large relative to the available mass.
///
/// The cell's `velocity` is nudged along the net flux direction, so a blast
/// gives the surrounding gas outward velocity that the movement pass and
/// entity drag act on.
pub fn mass_flux(cell: &Cell, n: &Neighborhood, cfg: &PhysicsConfig) -> RuleOutput {
    if cell.props().is_solid {
        return RuleOutput::default();
    }
    let self_liquid = cell.material.is_liquid();
    let mut delta_amount = 0.0_f32;
    let mut net_flux_dir = Vec2::ZERO;
    let p_self = cell.pressure;
    let max_outflow_per_neighbor = cell.amount * 0.25;
    for (nb, dir) in n.iter() {
        if !nb.present || nb.cell.props().is_solid {
            continue;
        }
        if nb.cell.material.is_liquid() != self_liquid {
            continue;
        }
        let gradient = p_self - nb.cell.pressure;
        let raw_flux = gradient * cfg.mass_flux_rate * cfg.dt;
        // Positive raw_flux = self > neighbor, so mass leaves self.
        let flux = raw_flux.clamp(-nb.cell.amount * 0.25, max_outflow_per_neighbor);
        delta_amount -= flux;
        net_flux_dir = net_flux_dir.add(dir.scale(flux));
    }
    RuleOutput {
        delta_amount,
        delta_velocity: net_flux_dir,
        ..Default::default()
    }
}

pub fn advection_damping(cell: &Cell, _n: &Neighborhood, cfg: &PhysicsConfig) -> RuleOutput {
    if cell.props().is_solid {
        return RuleOutput {
            delta_velocity: cell.velocity.scale(-1.0),
            ..Default::default()
        };
    }
    let damp = cfg.advection_damping.powf(cfg.dt);
    let target = cell.velocity.scale(damp);
    RuleOutput {
        delta_velocity: target.sub(cell.velocity),
        ..Default::default()
    }
}

/// Forces that give liquid cells velocity. Buoyancy and settling are handled
/// discretely by the movement pass; this rule covers the continuous part:
///
/// * free fall — a liquid with something lighter beneath it accelerates
///   along gravity, so water thrown upward arcs back down;
/// * pressure push — a higher-pressure fluid neighbour shoves the liquid
///   away from it. This is how a steam blast flings nearby water.
///
/// Resting water inside a pool gets neither, so its velocity stays ~0 and
/// entity drag treats it as still water.
pub fn liquid_forces(cell: &Cell, n: &Neighborhood, cfg: &PhysicsConfig) -> RuleOutput {
    if !cell.material.is_liquid() {
        return RuleOutput::default();
    }
    let mut dv = Vec2::ZERO;
    // Liquids are near-incompressible: judge the push against at least the
    // equilibrium pressure and the material's baseline density. Otherwise a
    // sparse condensed droplet (low amount → low pressure, low density)
    // would read as a vacuum and get flung by ordinary air.
    let props = cell.props();
    let inv_density = 1.0 / props.density;
    let p_self = cell.pressure.max(props.equilibrium_pressure);
    for (nb, dir) in n.iter() {
        if !nb.present || nb.cell.props().is_solid {
            continue;
        }
        let dp = nb.cell.pressure - p_self;
        if dp > 0.0 {
            dv = dv.add(dir.scale(-dp * cfg.liquid_pressure_accel * inv_density));
        }
    }
    let below = match cfg.gravity_sign() {
        1 => Some(n.south),
        -1 => Some(n.north),
        _ => None,
    };
    if let Some(b) = below {
        if b.present && b.cell.material.is_mobile() && b.cell.density < cell.density {
            dv = dv.add(cfg.gravity.scale(cfg.liquid_fall_accel));
        }
    }
    RuleOutput {
        delta_velocity: dv.scale(cfg.dt),
        ..Default::default()
    }
}

pub fn heat_generation(cell: &Cell, _n: &Neighborhood, cfg: &PhysicsConfig) -> RuleOutput {
    let rate = cell.props().heat_generation;
    if rate <= 0.0 {
        return RuleOutput::default();
    }
    let target = cell.props().equilibrium_temp;
    let headroom = (target - cell.temperature).max(0.0);
    RuleOutput {
        delta_temperature: rate.min(headroom) * cfg.dt,
        ..Default::default()
    }
}

pub fn apply_all(cell: &Cell, n: &Neighborhood, cfg: &PhysicsConfig) -> RuleOutput {
    let mut out = RuleOutput::default();
    out.merge(temperature_diffusion(cell, n, cfg));
    out.merge(mass_flux(cell, n, cfg));
    out.merge(advection_damping(cell, n, cfg));
    out.merge(liquid_forces(cell, n, cfg));
    out.merge(heat_generation(cell, n, cfg));
    out
}

/// Resolves phase boundaries with a latent-heat accumulator. Runs after all
/// deltas from `apply_all` have been written to the cell, so it sees the
/// post-diffusion temperature.
///
/// While a cell sits at the phase-change temperature, incoming heat fills
/// `phase_energy` instead of pushing temperature past the boundary. When the
/// buffer reaches the latent-heat threshold for a transition, the material
/// flips and any leftover energy carries through as a temperature delta in
/// the new phase. This stops the "flicker" of one-shot delta-on-transition.
pub fn resolve_phase(cell: &mut Cell, cfg: &PhysicsConfig) -> Option<Material> {
    let fusion_heat = cfg.ice_latent_heat;
    match cell.material {
        Material::Water => {
            if cell.temperature > cfg.water_boil_temp {
                let excess = cell.temperature - cfg.water_boil_temp;
                cell.temperature = cfg.water_boil_temp;
                cell.phase_energy = cell.phase_energy.max(0.0) + excess;
                if cell.phase_energy >= cfg.water_latent_heat {
                    let carry = cell.phase_energy - cfg.water_latent_heat;
                    cell.phase_energy = 0.0;
                    cell.temperature = cfg.water_boil_temp + carry;
                    // The same mass now occupies steam's far larger natural
                    // volume. Packing it into one cell over-compresses it,
                    // and the pressure spike drives the blast outward.
                    cell.amount *= cfg.steam_expansion;
                    return Some(Material::Steam);
                }
            } else if cell.temperature < cfg.ice_melt_temp {
                let deficit = cfg.ice_melt_temp - cell.temperature;
                cell.temperature = cfg.ice_melt_temp;
                cell.phase_energy = cell.phase_energy.min(0.0) - deficit;
                if cell.phase_energy <= -fusion_heat {
                    let carry = -(cell.phase_energy + fusion_heat);
                    cell.phase_energy = 0.0;
                    cell.temperature = cfg.ice_melt_temp - carry;
                    return Some(Material::Ice);
                }
            } else if cell.phase_energy != 0.0 {
                // Drifted back into the liquid range without finishing the
                // transition; return the buffered energy as temperature.
                cell.temperature += cell.phase_energy;
                cell.phase_energy = 0.0;
            }
        }
        Material::Steam => {
            if cell.temperature < cfg.water_boil_temp {
                let deficit = cfg.water_boil_temp - cell.temperature;
                cell.temperature = cfg.water_boil_temp;
                cell.phase_energy -= deficit;
                if cell.phase_energy <= -cfg.water_latent_heat {
                    let carry = -(cell.phase_energy + cfg.water_latent_heat);
                    cell.phase_energy = 0.0;
                    cell.temperature = cfg.water_boil_temp - carry;
                    cell.amount /= cfg.steam_expansion;
                    return Some(Material::Water);
                }
            } else if cell.phase_energy < 0.0 {
                cell.temperature -= -cell.phase_energy;
                cell.phase_energy = 0.0;
            }
        }
        Material::Ice => {
            if cell.temperature > cfg.ice_melt_temp {
                let excess = cell.temperature - cfg.ice_melt_temp;
                cell.temperature = cfg.ice_melt_temp;
                cell.phase_energy += excess;
                if cell.phase_energy >= fusion_heat {
                    let carry = cell.phase_energy - fusion_heat;
                    cell.phase_energy = 0.0;
                    cell.temperature = cfg.ice_melt_temp + carry;
                    return Some(Material::Water);
                }
            } else if cell.phase_energy > 0.0 {
                cell.temperature += cell.phase_energy;
                cell.phase_energy = 0.0;
            }
        }
        _ => {}
    }
    None
}
