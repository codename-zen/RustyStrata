//! The vision encoders on the GPU (`--gpu`) against the CPU code. Its own binary: `vision::use_gpu` holds for the
//! whole process. Each mmproj is skipped when absent, the test when no GPU opens.

use rustystrata::vision::{VisionProjector, use_gpu};
use std::path::Path;

const MMPROJS: [(&str, &str); 5] = [
    ("STRATA_QWEN36_MMPROJ", "/home/vasylt/models/qwen36-mmproj/mmproj-BF16.gguf"),
    ("STRATA_INKLING2_MMPROJ", "/home/vasylt/models/inkling2/mmproj-F16.gguf"),
    ("STRATA_GEMMA4_MMPROJ", "/home/vasylt/models/gemma4-26b/mmproj-F16.gguf"),
    ("STRATA_GEMMA4UV_MMPROJ", "/home/vasylt/models/gemma4-uv-0.8b/gemma-4-unified-0.8B-tiny.mmproj-f16.gguf"),
    ("STRATA_MUSE_MMPROJ", "/home/vasylt/models/muse-glimmer/mmproj-Q8_0.gguf"),
];

#[test]
fn gpu_encode_matches_cpu() {
    // STRATA_TEST_BACKENDS=vulkan tests the Vulkan encoder; else CUDA.
    let kind = std::env::var("STRATA_TEST_BACKENDS").ok().filter(|k| k.as_str() == "vulkan");
    if let Err(e) = rustystrata::backend::open(kind.as_deref(), 0) { eprintln!("skip: no GPU ({e:#})"); return; }
    let pattern = |w, h| image::RgbImage::from_fn(w, h, |x, y| image::Rgb([(x % 256) as u8, (y * 3 % 256) as u8, ((x ^ y) % 256) as u8]));
    // The second is wider than Muse Glimmer's 64-patch window: most of its layers then attend window by window.
    let imgs = [pattern(448, 336), pattern(1200, 160)];
    let projs: Vec<(VisionProjector, image::RgbImage)> = MMPROJS.iter().filter_map(|(var, def)| {
        let p = std::env::var(var).unwrap_or_else(|_| def.to_string());
        if !Path::new(&p).exists() { eprintln!("skip: {p} missing"); return None; }
        let open = || VisionProjector::open(Path::new(&p)).expect("open mmproj");
        Some(imgs.iter().take(if *var == "STRATA_MUSE_MMPROJ" { 2 } else { 1 }).map(|i| (open(), i.clone())).collect::<Vec<_>>())
    }).flatten().collect();
    let pre: Vec<_> = projs.iter().map(|(p, img)| p.preprocess(img).unwrap()).collect();
    let projs: Vec<_> = projs.into_iter().map(|p| p.0).collect();
    let cpu: Vec<_> = projs.iter().zip(&pre).map(|(p, i)| p.encode(i).unwrap()).collect();
    use_gpu(kind, 0, 0);
    for ((p, i), want) in projs.iter().zip(&pre).zip(&cpu) {
        let got = p.encode(i).unwrap();
        assert_eq!(got.len(), want.len());
        let mut mean = 0f64;
        let worst = got.iter().zip(want).enumerate().map(|(row, (a, b))| {
            assert_eq!(a.len(), b.len());
            let dot: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
            let n = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
            let cosine = dot / (n(a) * n(b));
            assert!(cosine.is_finite(), "{}: non-finite cosine at token {row}", p.cfg().projector_type);
            mean += cosine / got.len() as f64;
            cosine
        }).fold(1f64, f64::min);
        eprintln!("{}: {} tokens, lowest cosine {worst:.6}, mean {mean:.6}", p.cfg().projector_type, got.len());
        // Muse Glimmer's 50 layers amplify the f16 rounding of x in a few tokens of a picture like these.
        let (low, avg) = if p.cfg().projector_type.starts_with("muse") { (0.99, 0.999) } else { (0.999, 0.999) };
        assert!(worst > low && mean > avg, "{}: GPU token cosine {worst} vs the CPU", p.cfg().projector_type);
    }
}

/// Encode time of a 2048x1536 image (the RustingStrata#149 report: 63x47 merged tokens) with the Qwen3.6 mmproj on the GPU.
/// `cargo test --release --test vision_gpu encode_time -- --ignored --nocapture`; STRATA_TEST_BACKENDS=vulkan for Vulkan.
/// Run it on its own: it turns the GPU on for the process, so gpu_encode_matches_cpu after it compares GPU to GPU.
#[test]
#[ignore = "timing only"]
fn encode_time() {
    let kind = std::env::var("STRATA_TEST_BACKENDS").ok().filter(|k| k.as_str() == "vulkan");
    let p = std::env::var(MMPROJS[0].0).unwrap_or_else(|_| MMPROJS[0].1.to_string());
    if !Path::new(&p).exists() { eprintln!("skip: {p} missing"); return; }
    let proj = VisionProjector::open(Path::new(&p)).expect("open mmproj");
    let img = image::RgbImage::from_fn(2048, 1536, |x, y| image::Rgb([(x % 256) as u8, (y * 3 % 256) as u8, ((x ^ y) % 256) as u8]));
    use_gpu(kind, 0, 0);
    for _ in 0..2 {
        let t = std::time::Instant::now();
        let (f, nx, ny) = rustystrata::vision::encode_image(&proj, &img).unwrap();
        eprintln!("{nx}x{ny} tokens ({} rows) encoded in {:.2} s", f.len(), t.elapsed().as_secs_f64());
    }
}
