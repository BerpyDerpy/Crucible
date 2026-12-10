use crate::cell::{Cell, Material, Vec2};
use crate::rules::{
    NeighborView, Neighborhood, PhysicsConfig, RuleOutput, apply_all, compute_pressure,
    natural_amount, resolve_phase,
};

/// Upper bound on per-cell speed. Movement is at most one cell per tick no
/// matter what, so this mostly keeps entity drag sane during big blasts.
const MAX_CELL_SPEED: f32 = 6.0;

/// A cell changed phase during the last tick (at its pre-movement position).
/// Purely informational: renderers use it for puffs, sparkles and shake.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhaseEvent {
    pub x: usize,
    pub y: usize,
    pub from: Material,
    pub to: Material,
}

pub struct Grid {
    width: usize,
    height: usize,
    cells: Vec<Cell>,
    writes: Vec<RuleOutput>,
    moved: Vec<bool>,
    tick_count: u64,
    phase_events: Vec<PhaseEvent>,
    pub config: PhysicsConfig,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Sweep {
    Liquids,
    Gases,
}

impl Grid {
    pub fn new(width: usize, height: usize) -> Self {
        let count = width * height;
        Self {
            width,
            height,
            cells: vec![Cell::default(); count],
            writes: vec![RuleOutput::default(); count],
            moved: vec![false; count],
            tick_count: 0,
            phase_events: Vec::new(),
            config: PhysicsConfig::default(),
        }
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    #[inline]
    pub fn index(&self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    pub fn in_bounds(&self, x: i32, y: i32) -> bool {
        x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height
    }

    pub fn get(&self, x: usize, y: usize) -> &Cell {
        &self.cells[self.index(x, y)]
    }

    pub fn get_mut(&mut self, x: usize, y: usize) -> &mut Cell {
        let idx = self.index(x, y);
        &mut self.cells[idx]
    }

    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    pub fn config_mut(&mut self) -> &mut PhysicsConfig {
        &mut self.config
    }

    /// Places a cell, giving it a fresh render seed.
    pub fn set(&mut self, x: usize, y: usize, mut cell: Cell) {
        let idx = self.index(x, y);
        cell.seed = (self.rand01(x, y, 0xC0FFEE) * 256.0) as u8;
        self.cells[idx] = cell;
    }

    /// Phase changes that happened during the most recent tick.
    pub fn phase_events(&self) -> &[PhaseEvent] {
        &self.phase_events
    }

    /// Rules for one row of cells, written into that row's slice of the
    /// write buffer. Reads only the immutable pre-tick snapshot, so rows are
    /// independent and can run in parallel.
    fn rules_for_row(cells: &[Cell], w: usize, h: usize, cfg: &PhysicsConfig, y: usize, out: &mut [RuleOutput]) {
        for (x, slot) in out.iter_mut().enumerate() {
            *slot = apply_all(&cells[y * w + x], &neighborhood(cells, w, h, x, y), cfg);
        }
    }

    pub fn tick(&mut self) {
        let (w, h, cfg) = (self.width, self.height, self.config);

        // 1. Derive pressure from current amount + temperature *before* any
        //    rule reads neighbors. This makes pressure a pure function of
        //    state; the rules see a consistent snapshot.
        // 2. Read-only pass: each rule sees the same pre-tick state.
        //
        // Both are embarrassingly parallel (rayon on native, serial on web).
        #[cfg(not(target_arch = "wasm32"))]
        {
            use rayon::prelude::*;
            self.cells.par_iter_mut().for_each(|c| c.pressure = compute_pressure(c, &cfg));
            let cells = &self.cells;
            self.writes
                .par_chunks_mut(w)
                .enumerate()
                .for_each(|(y, row)| Self::rules_for_row(cells, w, h, &cfg, y, row));
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.cells.iter_mut().for_each(|c| c.pressure = compute_pressure(c, &cfg));
            let cells = &self.cells;
            for (y, row) in self.writes.chunks_mut(w).enumerate() {
                Self::rules_for_row(cells, w, h, &cfg, y, row);
            }
        }

        // 3. Write pass: apply deltas, run phase resolution, clamp.
        self.phase_events.clear();
        for idx in 0..self.cells.len() {
            let out = self.writes[idx];
            let cell = &mut self.cells[idx];
            cell.temperature += out.delta_temperature;
            cell.amount += out.delta_amount;
            cell.velocity = cell.velocity.add(out.delta_velocity);

            if let Some(new_mat) = resolve_phase(cell, &self.config) {
                self.phase_events.push(PhaseEvent {
                    x: idx % self.width,
                    y: idx / self.width,
                    from: cell.material,
                    to: new_mat,
                });
                cell.material = new_mat;
            }

            cell.temperature = cell.temperature.clamp(0.0, 5000.0);
            cell.amount = cell.amount.max(0.001);
            cell.density = cell.material.props().density * cell.amount;
            let speed = cell.velocity.length();
            if speed > MAX_CELL_SPEED {
                cell.velocity = cell.velocity.scale(MAX_CELL_SPEED / speed);
            }
        }

        // 4. Movement pass: relocate whole cells. Every move is a swap, so
        //    materials, amount and heat are all conserved exactly.
        if self.config.movement {
            self.movement_pass();
        }

        self.tick_count = self.tick_count.wrapping_add(1);
    }

    pub fn run(&mut self, ticks: usize) {
        for _ in 0..ticks {
            self.tick();
        }
    }

    /// Falling-sand style movement on top of the continuum solver.
    ///
    /// Each mobile cell moves at most once per tick, in this order:
    ///
    /// 1. **Momentum** — if the cell is moving faster than `kick_speed`, it
    ///    steps along its dominant velocity axis with probability |v|
    ///    (so expected speed matches velocity in cells/tick).
    /// 2. **Settling** — liquids fall, slide diagonally, then spread
    ///    sideways into gas; gases rise through anything denser, then
    ///    random-walk sideways so plumes billow.
    ///
    /// Liquids are swept from the bottom up and gases from the top down, so
    /// a falling column or rising plume moves as a unit instead of
    /// stretching. The x direction alternates every tick to avoid drift.
    fn movement_pass(&mut self) {
        self.moved.fill(false);
        let down = self.config.gravity_sign();
        let flip_x = self.tick_count & 1 == 1;
        let (w, h) = (self.width, self.height);

        for sweep in [Sweep::Liquids, Sweep::Gases] {
            for row in 0..h {
                let from_bottom = match sweep {
                    Sweep::Liquids => down >= 0,
                    Sweep::Gases => down < 0,
                };
                let y = if from_bottom { h - 1 - row } else { row };
                for col in 0..w {
                    let x = if flip_x { w - 1 - col } else { col };
                    let idx = self.index(x, y);
                    if self.moved[idx] {
                        continue;
                    }
                    let mat = self.cells[idx].material;
                    if !mat.is_mobile() {
                        continue;
                    }
                    let is_liquid = mat.is_liquid();
                    if is_liquid != (sweep == Sweep::Liquids) {
                        continue;
                    }
                    if is_liquid && self.coalesce(x, y, down) {
                        continue;
                    }
                    if self.try_momentum(x, y) {
                        continue;
                    }
                    if down == 0 {
                        continue;
                    }
                    if is_liquid {
                        self.settle_liquid(x, y, down);
                    } else {
                        self.settle_gas(x, y, -down);
                    }
                }
            }
        }
    }

    /// Deterministic per-cell randomness: a hash of position, tick and a
    /// salt. Order-independent and reproducible, so tests are stable.
    fn rand01(&self, x: usize, y: usize, salt: u64) -> f32 {
        let mut h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ self.tick_count.wrapping_mul(0x1656_67B1_9E37_79F9)
            ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        (h >> 40) as f32 / (1u64 << 24) as f32
    }

    fn cell_at(&self, x: i32, y: i32) -> Option<&Cell> {
        if self.in_bounds(x, y) {
            Some(&self.cells[self.index(x as usize, y as usize)])
        } else {
            None
        }
    }

    /// A target is open to the mover if it is a mobile fluid that has not
    /// moved this tick and that the mover may displace.
    fn can_enter(&self, mover: &Cell, tx: i32, ty: i32, rule: Displace) -> bool {
        let Some(target) = self.cell_at(tx, ty) else {
            return false;
        };
        if !target.material.is_mobile() {
            return false;
        }
        if self.moved[self.index(tx as usize, ty as usize)] {
            return false;
        }
        match rule {
            Displace::Lighter => target.density < mover.density,
            Displace::Denser => {
                target.density > mover.density * (1.0 + self.config.buoyancy_threshold)
            }
            Displace::OtherGas => {
                target.material.is_gas() && target.material != mover.material
            }
            Displace::Momentum => {
                target.material.is_gas() || target.density < mover.density
            }
        }
    }

    fn swap(&mut self, x: usize, y: usize, tx: i32, ty: i32) {
        let a = self.index(x, y);
        let b = self.index(tx as usize, ty as usize);
        self.cells.swap(a, b);
        self.moved[a] = true;
        self.moved[b] = true;
    }

    fn try_move(&mut self, x: usize, y: usize, dx: i32, dy: i32, rule: Displace) -> bool {
        let mover = self.cells[self.index(x, y)];
        let (tx, ty) = (x as i32 + dx, y as i32 + dy);
        if self.can_enter(&mover, tx, ty, rule) {
            self.swap(x, y, tx, ty);
            true
        } else {
            false
        }
    }

    /// Diagonal moves additionally require the orthogonal side cell to be
    /// passable, so liquid can't leak through a diagonal seam in a wall.
    fn try_diagonal(&mut self, x: usize, y: usize, dx: i32, dy: i32, rule: Displace) -> bool {
        let side_open = self
            .cell_at(x as i32 + dx, y as i32)
            .is_some_and(|c| c.material.is_mobile());
        side_open && self.try_move(x, y, dx, dy, rule)
    }

    fn try_momentum(&mut self, x: usize, y: usize) -> bool {
        let v = self.cells[self.index(x, y)].velocity;
        let speed = v.length();
        if speed < self.config.kick_speed {
            return false;
        }
        if self.rand01(x, y, 1) >= speed.min(1.0) {
            return false;
        }
        let (dx, dy) = dominant_axis(v);
        self.try_move(x, y, dx, dy, Displace::Momentum)
    }

    /// Sparse liquid (condensed droplets hold only 1/steam_expansion of a
    /// cell) pours its amount into a fuller liquid neighbour: the one below
    /// first, else a side neighbour at least as full. Without this, droplets
    /// never merge and settle into fluffy dunes instead of puddles. Returns
    /// true if the cell emptied completely and turned into air.
    fn coalesce(&mut self, x: usize, y: usize, down: i32) -> bool {
        const SPARSE: f32 = 0.9;
        const EMPTY: f32 = 0.01;
        let i = self.index(x, y);
        if self.cells[i].amount >= SPARSE {
            return false;
        }
        let (xi, yi) = (x as i32, y as i32);
        let mut targets = [(0, down), (1, 0), (-1, 0)];
        if self.rand01(x, y, 5) < 0.5 {
            targets.swap(1, 2);
        }
        for (k, (dx, dy)) in targets.into_iter().enumerate() {
            if dy == 0 && down == 0 {
                continue;
            }
            let (tx, ty) = (xi + dx, yi + dy);
            if !self.in_bounds(tx, ty) {
                continue;
            }
            let j = self.index(tx as usize, ty as usize);
            let (src, dst) = (self.cells[i], self.cells[j]);
            let sideways = k > 0;
            if !dst.material.is_liquid() || dst.amount >= 1.0 || (sideways && dst.amount < src.amount) {
                continue;
            }
            let moved = src.amount.min(1.0 - dst.amount);
            let total = dst.amount + moved;
            self.cells[j].temperature = (dst.temperature * dst.amount + src.temperature * moved) / total;
            self.cells[j].amount = total;
            self.cells[j].density = dst.props().density * total;
            self.cells[i].amount -= moved;
            self.cells[i].density = src.props().density * self.cells[i].amount;
            if self.cells[i].amount < EMPTY {
                // Leave behind air at equilibrium for its temperature, so the
                // vacated cell doesn't read as a vacuum or a pressure spike.
                let mut air = Cell::new(Material::Air);
                air.temperature = src.temperature;
                air.amount = natural_amount(&air);
                air.density = air.props().density * air.amount;
                air.seed = src.seed;
                self.cells[i] = air;
                self.moved[i] = true;
                return true;
            }
        }
        false
    }

    fn settle_liquid(&mut self, x: usize, y: usize, down: i32) {
        if self.try_move(x, y, 0, down, Displace::Lighter) {
            return;
        }
        let side = if self.rand01(x, y, 2) < 0.5 { 1 } else { -1 };
        if self.try_diagonal(x, y, side, down, Displace::Lighter)
            || self.try_diagonal(x, y, -side, down, Displace::Lighter)
        {
            return;
        }
        // Spread sideways only into gas, and only when something drives it:
        // weight from liquid stacked above us, hydrostatic head from a
        // taller column behind us, or a drop within a few cells to run
        // toward (so thin films drain off terraces and down slopes).
        // Without this a resting puddle shimmers left/right forever and
        // thins out into a scattered one-cell sheet.
        let is_liquid_at = |g: &Self, cx: i32, cy: i32| {
            g.cell_at(cx, cy).is_some_and(|c| c.material.is_liquid())
        };
        let (xi, yi) = (x as i32, y as i32);
        let pressed = is_liquid_at(self, xi, yi - down);
        for dx in [side, -side] {
            // A gas pocket with liquid on top of it is a bubble: leave it
            // for the liquid above to fall into, so the bubble rises
            // instead of being shoved sideways forever.
            let bubble = is_liquid_at(self, xi + dx, yi - down);
            let head_behind = self.head_behind(xi, yi, dx, down);
            if bubble || !(pressed || head_behind || self.downhill(xi, yi, dx, down)) {
                continue;
            }
            if let Some(k) = self.spread_reach(x, y, dx, down) {
                self.swap(x, y, xi + k * dx, yi);
                return;
            }
        }
    }

    /// How far (in cells) a liquid at (x, y) can flow sideways this tick:
    /// up to `SPREAD` cells across open gas, stopping early at the first
    /// cell with a drop beneath it so the liquid pours over edges instead
    /// of skating past them. `None` if it can't move at all. Flowing
    /// several cells per tick is what lets a reservoir level out flat and
    /// a spill read as a waterfall rather than a slow slump.
    fn spread_reach(&self, x: usize, y: usize, dx: i32, down: i32) -> Option<i32> {
        const SPREAD: i32 = 3;
        let mover = self.cells[self.index(x, y)];
        let (xi, yi) = (x as i32, y as i32);
        let mut reach = None;
        for k in 1..=SPREAD {
            let tx = xi + k * dx;
            if !self.can_enter(&mover, tx, yi, Displace::OtherGas) {
                break;
            }
            // Don't flow into a cell capped by liquid: that's a bubble.
            if self.cell_at(tx, yi - down).is_some_and(|c| c.material.is_liquid()) {
                break;
            }
            reach = Some(k);
            if self
                .cell_at(tx, yi + down)
                .is_some_and(|c| c.material.is_gas() && c.material.is_mobile())
            {
                break;
            }
        }
        reach
    }

    /// Communicating vessels: is any column in the contiguous run of liquid
    /// behind us (opposite `dx`, along this row) taller than ours? If so,
    /// its weight pushes us toward the gas ahead. Only looking at the
    /// immediate neighbour leaves water frozen in a staircase; following
    /// the whole connected run lets a reservoir level out flat.
    fn head_behind(&self, x: i32, y: i32, dx: i32, down: i32) -> bool {
        const REACH: i32 = 64;
        let liquid = |cx: i32, cy: i32| self.cell_at(cx, cy).is_some_and(|c| c.material.is_liquid());
        for k in 1..=REACH {
            let bx = x - k * dx;
            if !liquid(bx, y) {
                return false;
            }
            if liquid(bx, y - down) {
                return true;
            }
        }
        false
    }

    /// Is there a drop within a few cells in direction `dx`, across open
    /// gas? That's "downhill" for a thin film of liquid.
    fn downhill(&self, x: i32, y: i32, dx: i32, down: i32) -> bool {
        const REACH: i32 = 6;
        let open = |c: Option<&Cell>| c.is_some_and(|c| c.material.is_gas() && c.material.is_mobile());
        for k in 1..=REACH {
            let cx = x + k * dx;
            if !open(self.cell_at(cx, y)) {
                return false;
            }
            if open(self.cell_at(cx, y + down)) {
                return true;
            }
        }
        false
    }

    fn settle_gas(&mut self, x: usize, y: usize, up: i32) {
        if self.try_move(x, y, 0, up, Displace::Denser) {
            return;
        }
        let side = if self.rand01(x, y, 3) < 0.5 { 1 } else { -1 };
        if self.try_diagonal(x, y, side, up, Displace::Denser)
            || self.try_diagonal(x, y, -side, up, Displace::Denser)
        {
            return;
        }
        if self.rand01(x, y, 4) < self.config.gas_drift_chance {
            let _ = self.try_move(x, y, side, 0, Displace::OtherGas);
        }
    }
}

/// The four orthogonal neighbours of (x, y); off-grid reads as solid.
fn neighborhood(cells: &[Cell], w: usize, h: usize, x: usize, y: usize) -> Neighborhood {
    let view = |dx: i32, dy: i32| -> NeighborView {
        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
        if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
            return NeighborView::ABSENT;
        }
        NeighborView { cell: cells[ny as usize * w + nx as usize], present: true }
    };
    Neighborhood { north: view(0, -1), south: view(0, 1), east: view(1, 0), west: view(-1, 0) }
}

#[derive(Clone, Copy)]
enum Displace {
    /// Sink into anything lighter (liquids falling).
    Lighter,
    /// Rise through anything sufficiently denser (buoyant gas).
    Denser,
    /// Trade places with a different gas (spreading, drifting).
    OtherGas,
    /// Carried by velocity: push into gas or anything lighter.
    Momentum,
}

fn dominant_axis(v: Vec2) -> (i32, i32) {
    if v.x.abs() > v.y.abs() {
        (v.x.signum() as i32, 0)
    } else {
        (0, v.y.signum() as i32)
    }
}
