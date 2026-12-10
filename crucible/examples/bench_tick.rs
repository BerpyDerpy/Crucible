use crucible::*;
fn main() {
    for (w, h) in [(120, 90), (200, 120), (240, 135), (320, 180)] {
        let mut g = Grid::new(w, h);
        for x in 0..w { for y in h-6..h { g.set(x, y, Cell::new(Material::Earth)); } }
        for x in w/4..w/2 { for y in h/3..h/2 { g.set(x, y, Cell::new(Material::Water)); } }
        for x in w/2..w/2+10 { g.set(x, h-7, Cell::new(Material::Fire).with_temperature(1400.0)); }
        g.run(50);
        let t = std::time::Instant::now();
        let n = 300;
        g.run(n);
        let per = t.elapsed().as_secs_f64() / n as f64;
        let mut r = crucible::render::Renderer::new();
        let opts = crucible::render::RenderOptions::default();
        let t = std::time::Instant::now();
        for _ in 0..100 {
            r.render(&g, &opts);
        }
        let rper = t.elapsed().as_secs_f64() / 100.0;
        println!("{w}x{h}: {:.2} ms/tick ({:.0} ticks/s), render {:.2} ms/frame", per * 1e3, 1.0 / per, rper * 1e3);
    }
}
