//! Render cost of a camera-sized view at each scale (what the sandbox pays
//! per frame). Run with RAYON_NUM_THREADS=1 to approximate the web build.
use crucible::levels::Scene;
use crucible::render::{RenderOptions, Renderer};

fn main() {
    let mut level = Scene::Geyser.build();
    level.grid.run(600);
    for scale in [1, 2, 3, 4] {
        let mut r = Renderer::new();
        let opts = RenderOptions { scale, region: Some((60, 30, 172, 105)), ..Default::default() };
        r.render(&level.grid, &opts); // warm caches
        let t = std::time::Instant::now();
        for _ in 0..50 {
            r.render(&level.grid, &opts);
        }
        println!("view 112x75 @ {scale}x: {:.2} ms", t.elapsed().as_secs_f64() / 50.0 * 1e3);
    }
}
