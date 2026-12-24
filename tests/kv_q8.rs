//! `--kv q8`: the KV cache stores q8_0 blocks. Its own process, since the kernel module is compiled per KV format.
mod common;
use common::{down, up};
use rustystrata::backend::Backend;
use rustystrata::cuda::{ATT_GQA_MIN, ATT_SPLITS, Gpu};

fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn set_kv_mode(kv: Option<&str>) {
    match kv {
        Some("q8") => {
            unsafe { std::env::set_var("STRATA_KV", "q8") };
            unsafe { std::env::set_var("STRATA_KV_Q8", "1") };
        }
        Some(m) => {
            unsafe { std::env::set_var("STRATA_KV", m) };
            unsafe { std::env::remove_var("STRATA_KV_Q8") };
        }
        None => {
            unsafe { std::env::remove_var("STRATA_KV") };
            unsafe { std::env::remove_var("STRATA_KV_Q8") };
        }
    }
}

/// Prefill and decode attention over a cache filled by kv_store: q8 vs f16 within q8 rounding, q8 prefill vs q8
/// decode as close as with f16, q8 batched decode bit-identical to single-token decode, and Vulkan q8 bit-identical
/// to CUDA q8 (cache bytes, decode, and prefill with cooperative matrices).
#[test]
fn q8_kv_attention_matches_f16() {
    let _gpu = common::gpu_lock();
    let mk = |q8: bool| {
        set_kv_mode(q8.then_some("q8"));
        match Gpu::new(0) {
            Ok(g) => Some(g),
            Err(e) if format!("{e}") == "CUDA init" => { eprintln!("SKIP: no GPU: {e:#}"); None }
            Err(e) => panic!("{e:#}"),
        }
    };
    let Some(g8) = mk(true) else { set_kv_mode(None); return };
    let vk8 = match rustystrata::vulkan::Vk::new(0) {
        Ok(v) => Some(v),
        Err(e) if format!("{e}") == "Vulkan init" => { eprintln!("SKIP: vulkan: {e:#}"); None }
        Err(e) => panic!("{e:#}"),
    };
    let gf = mk(false).unwrap();
    assert_eq!((g8.kv_words(64, 64), gf.kv_words(64, 64)), (34, 64));
    let (pos0, t) = (5, 100);
    for (nh, nkv, hd) in [(4, 2, 64), (4, 2, 128), (16, 2, 256), (8, 8, 128)] {
        let n = (pos0 + t) * nkv * hd;
        let (k, v) = (xs(n), xs(n + 5)[5..].iter().map(|x| 3.0 * x).collect::<Vec<_>>());
        let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
        let qg = xs(t * nh * 2 * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        // (prefill, decode) outputs of all t query tokens, and the K cache.
        let run = |g: &dyn Backend| {
            let cache = g.kv_words(n, hd);
            let (dk, dv) = (up(g, &k), up(g, &v));
            let (kc, vc) = (g.zeros::<u16>(cache).unwrap(), g.zeros::<u16>(cache).unwrap());
            let zero = up(g, &[0i32]);
            g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
            let (dq, dg) = (up(g, &q), up(g, &qg));
            let step = up(g, &[pos0 as i32]);
            let dout = g.zeros::<f32>(t * nh * hd).unwrap();
            g.attn_prefill(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dout.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
            let mut dec = vec![];
            for gq_min in [ATT_GQA_MIN, 0] {
                let steps: Vec<i32> = (0..t).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
                let ds = up(g, &steps);
                let (dd, part) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * ATT_SPLITS * (hd + 2)).unwrap());
                g.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dd.addr(), part.addr(), ds.addr(),
                                 nh, nkv, hd, scale, gq_min, t, 0, 0).unwrap();
                let batched = down::<f32>(g, &dd);
                // Last token alone gives the same bits as in the batch.
                let i = t - 1;
                let s = up(g, &[(pos0 + i) as i32, 0]);
                let off = |p: u64, per: usize| p + (i * per * 4) as u64;
                g.attn_decode_gq(off(dq.addr(), nh * hd), kc.addr(), vc.addr(), off(dg.addr(), nh * 2 * hd),
                                 off(dd.addr(), nh * hd), part.addr(), s.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
                assert_eq!(down::<f32>(g, &dd), batched, "batched decode nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}");
                dec.push(batched);
            }
            (down::<f32>(g, &dout), dec, down::<u16>(g, &kc))
        };
        let (pf, df, _) = run(&gf);
        let (p8, d8, c8) = run(&g8);
        for (j, (a, b)) in d8.iter().zip(&df).enumerate() {
            let e = rel_l2(a, b);
            eprintln!("nh {nh} nkv {nkv} hd {hd} kernel {j}: q8 vs f16 decode {e:.2e}, q8 prefill vs decode {:.2e}", rel_l2(&p8, a));
            assert!(e < 1e-2, "q8 vs f16 decode nh {nh} nkv {nkv} hd {hd}: {e}");
            assert!(rel_l2(&p8, a) <= 5e-4, "q8 prefill vs decode nh {nh} nkv {nkv} hd {hd}");
        }
        assert!(rel_l2(&p8, &pf) < 1e-2);
        if let Some(vk) = &vk8 {
            let (pv, dv, cv) = run(vk);
            assert!(cv == c8, "vulkan q8 cache nh {nh} nkv {nkv} hd {hd}");
            // attn_prefill_dp (no cooperative matrices) is not bit-identical to CUDA's prefill, f16 cache or not.
            assert!(pv == p8 || rel_l2(&pv, &dv[0]) <= 5e-4, "vulkan q8 prefill nh {nh} nkv {nkv} hd {hd}");
            assert!(dv == d8, "vulkan q8 decode nh {nh} nkv {nkv} hd {hd}");
        }
    }
    set_kv_mode(None);
}

fn assert_quant_kv(kv: &str, max_rel_l2: f32, want_words_64: (usize, usize)) {
    let _gpu = common::gpu_lock();
    let open_vk = |mode: Option<&str>| {
        set_kv_mode(mode);
        match rustystrata::vulkan::Vk::new(0) {
            Ok(v) => Some(v),
            // A mode Vulkan refuses on purpose (the turbo modes) skips the Vulkan pair like no device does.
            Err(e) if format!("{e}") == "Vulkan init" || format!("{e}").contains("not ready on Vulkan") => { eprintln!("SKIP: vulkan: {e:#}"); None }
            Err(e) => panic!("{e:#}"),
        }
    };
    let open_cu = |mode: Option<&str>| {
        set_kv_mode(mode);
        match Gpu::new(0) {
            Ok(g) => Some(g),
            Err(e) if format!("{e}") == "CUDA init" => None,
            Err(e) => panic!("{e:#}"),
        }
    };
    let mut pairs: Vec<(Box<dyn Backend>, Box<dyn Backend>, &str)> = Vec::new();
    if let (Some(gq), Some(f16)) = (open_vk(Some(kv)), open_vk(None)) {
        pairs.push((Box::new(gq), Box::new(f16), "vulkan"));
    }
    if let (Some(gq), Some(f16)) = (open_cu(Some(kv)), open_cu(None)) {
        pairs.push((Box::new(gq), Box::new(f16), "cuda"));
    }
    set_kv_mode(None);
    if pairs.is_empty() { eprintln!("SKIP: no Vulkan or CUDA backend"); return; }
    let (pos0, t) = (5, 100);
    for (gq, gf, label) in &pairs {
        assert_eq!((gq.kv_words(64, 64), gq.kv_words_v(64, 64)), want_words_64, "{label}: {kv} kv_words");
        for (nh, nkv, hd) in [(4, 2, 64), (4, 2, 128), (16, 2, 256), (8, 8, 128)] {
            let n = (pos0 + t) * nkv * hd;
            let (k, v) = (xs(n), xs(n + 5)[5..].iter().map(|x| 3.0 * x).collect::<Vec<_>>());
            let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
            let qg = xs(t * nh * 2 * hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let run = |g: &dyn Backend| {
                let (k_words, v_words) = (g.kv_words(n, hd), g.kv_words_v(n, hd));
                let (dk, dv) = (up(g, &k), up(g, &v));
                let (kc, vc) = (g.zeros::<u16>(k_words).unwrap(), g.zeros::<u16>(v_words).unwrap());
                let zero = up(g, &[0i32]);
                g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
                let (dq, dg) = (up(g, &q), up(g, &qg));
                let step = up(g, &[pos0 as i32]);
                let dout = g.zeros::<f32>(t * nh * hd).unwrap();
                g.attn_prefill(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dout.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
                let mut dec = vec![];
                for gq_min in [ATT_GQA_MIN, 0] {
                    let steps: Vec<i32> = (0..t).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
                    let ds = up(g, &steps);
                    let (dd, part) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * ATT_SPLITS * (hd + 2)).unwrap());
                    g.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dd.addr(), part.addr(), ds.addr(),
                                     nh, nkv, hd, scale, gq_min, t, 0, 0).unwrap();
                    let batched = down::<f32>(g, &dd);
                    let i = t - 1;
                    let s = up(g, &[(pos0 + i) as i32, 0]);
                    let off = |p: u64, per: usize| p + (i * per * 4) as u64;
                    g.attn_decode_gq(off(dq.addr(), nh * hd), kc.addr(), vc.addr(), off(dg.addr(), nh * 2 * hd),
                                     off(dd.addr(), nh * hd), part.addr(), s.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
                    assert_eq!(down::<f32>(g, &dd), batched, "{label} {kv} batched decode nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}");
                    dec.push(batched);
                }
                (down::<f32>(g, &dout), dec)
            };
            let (pf, df) = run(gf.as_ref());
            let (pq, dq) = run(gq.as_ref());
            for (j, (a, b)) in dq.iter().zip(&df).enumerate() {
                let e = rel_l2(a, b);
                let pd = rel_l2(&pq, a);
                eprintln!("{label} nh {nh} nkv {nkv} hd {hd} kernel {j}: {kv} vs f16 decode {e:.2e}, {kv} prefill vs decode {pd:.2e}");
                assert!(e < max_rel_l2, "{label} {kv} vs f16 decode nh {nh} nkv {nkv} hd {hd}: {e}");
                assert!(pd <= 5e-4, "{label} {kv} prefill vs decode nh {nh} nkv {nkv} hd {hd}: {pd}");
            }
            let pe = rel_l2(&pq, &pf);
            assert!(pe < max_rel_l2, "{label} {kv} prefill vs f16 prefill nh {nh} nkv {nkv} hd {hd}: {pe}");
        }
    }
}

/// `--kv q4`: q4_0 KV cache on Vulkan (and CUDA when present): quarter memory vs f16 (`kv_words(64) == 18`),
/// decode/prefill stay within q4_0 quantization error against f16, prefill matches decode, and batched decode is
/// bit-identical to single-token decode.
#[test]
fn q4_kv_attention_matches_f16() { assert_quant_kv("q4", 0.08, (18, 18)); }

/// `--kv q2`: 2-bit affine KV cache (`kv_words(64) == 12`, 5.33x smaller than f16 for 512K-1M ctx).
#[test]
fn q2_kv_attention_matches_f16() { assert_quant_kv("q2", 0.35, (12, 12)); }

/// `--kv q5`: Q5_0 KV cache on Vulkan and CUDA: a 32-value block of one f16 scale and 5-bit codes
/// (`kv_words(64) == 22`), decode/prefill stay within the q5 quantization error against f16, prefill matches decode,
/// and batched decode is bit-identical to single-token decode. The bound is q4's margin: q5's 5-bit codes are
/// twice as fine (Vulkan measures 1.6-2.2e-2 vs f16, q4 3.7-4.8e-2), so the true error sits well under it
/// (tighten once measured on CUDA hardware).
#[test]
fn q5_kv_attention_matches_f16() { assert_quant_kv("q5", 0.08, (22, 22)); }

#[test]
fn mixed_q5_kv_attention_matches_f16() {
    assert_quant_kv("q5-q8", 0.08, (22, 34));
    assert_quant_kv("q8-q5", 0.08, (34, 22));
}

/// `serve --parallel` with `--kv q8`: the three slots each get a q8_0-sized KV cache, and one batched decode forward
/// over all of them gives the same logits, bit for bit, as decoding each slot alone. The per-slot `kc`/`vc` are
/// allocated with `Backend::kv_words`, so a slot wrongly sized for f16 would fail or corrupt the rows here.
#[test]
fn q8_multi_slot_matches_single() {
    use rustystrata::{gguf::Gguf, gpu_model::GpuModel, model::Model, ops, tokenizer::Tokenizer};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    set_kv_mode(Some("q8"));
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) if format!("{e}") == "CUDA init" => { set_kv_mode(None); eprintln!("SKIP: no GPU: {e:#}"); return }
        Err(e) => { set_kv_mode(None); panic!("{e:#}"); }
    };
    set_kv_mode(None);
    assert_eq!(gpu.kv_words(64, 64), 34);
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village"]
        .iter().map(|s| tok.encode(s).unwrap()).collect();
    let mut gm = GpuModel::load_slots(&m, Box::new(gpu), 256, 4, 512 << 20, 3).unwrap();
    assert_eq!(gm.slots(), 3);
    gm.adapt_every = 0;
    // Reference: each prompt alone in slot 0, greedy, three steps.
    let (mut want, mut toks) = (vec![], vec![]);
    for ids in &prompts {
        gm.use_slot(0);
        gm.reset().unwrap();
        let mut l = vec![gm.prefill(ids).unwrap()];
        let mut ts = vec![];
        for _ in 0..3 {
            let t = ops::argmax(l.last().unwrap()) as u32;
            ts.push(t);
            l.push(gm.step(t).unwrap());
        }
        want.push(l);
        toks.push(ts);
    }
    // Batched: prefill each slot, then one `step_rows` forward over all three per step.
    for (s, ids) in prompts.iter().enumerate() {
        gm.use_slot(s);
        gm.reset().unwrap();
        gm.prefill(ids).unwrap();
    }
    let mut got: Vec<Vec<Vec<f32>>> = vec![vec![]; 3];
    for k in 0..3 {
        let rows: Vec<(usize, u32, bool)> = (0..3).map(|s| (s, toks[s][k], true)).collect();
        for (s, (t, l)) in gm.step_rows(&rows).unwrap().into_iter().enumerate() {
            // `t` is the argmax after the fed token: the next reference token, when there is one.
            if let Some(&next) = toks[s].get(k + 1) { assert_eq!(t, next, "slot {s} step {k}: greedy token"); }
            got[s].push(l);
        }
    }
    for s in 0..3 {
        for (k, (g, w)) in got[s].iter().zip(want[s].iter().skip(1)).enumerate() {
            assert_eq!(g, w, "q8 slot {s} step {k}");
        }
    }
}

/// The values an f16 or q8 cache holds.
fn cached(g: &dyn Backend, b: &rustystrata::backend::Buf, hd: usize, q8: bool) -> Vec<f32> {
    let c = down::<u16>(g, b);
    if !q8 { return c.iter().map(|&x| half::f16::from_bits(x).to_f32()).collect(); }
    c.chunks(hd / 2 + hd / 32).flat_map(|r| (0..hd).map(|d| (r[d / 2] >> (8 * (d % 2))) as i8 as f32 * half::f16::from_bits(r[hd / 2 + d / 32]).to_f32()).collect::<Vec<_>>()).collect()
}

/// Softmax attention of one query over the given cache rows.
fn attend(q: &[f32], k: &[f32], v: &[f32], rows: impl Iterator<Item = usize> + Clone, scale: f32) -> Vec<f32> {
    let hd = q.len();
    let s: Vec<f32> = rows.clone().map(|r| k[r * hd..][..hd].iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
    let top = s.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = s.iter().map(|x| (x - top).exp()).collect();
    let l: f32 = e.iter().sum();
    let mut o = vec![0f32; hd];
    for (r, w) in rows.zip(&e) { for (o, v) in o.iter_mut().zip(&v[r * hd..]) { *o += w * v / l; } }
    o
}

/// Vulkan's prompt attention over selected cells (`attn_gather_cm`) against a CPU softmax over the same cells, f16 and q8:
/// lists shorter and longer than its tiles, lists of a real QSA prompt's length, and rows without a list.
#[test]
fn gathered_cells_match_cpu() {
    let _gpu = common::gpu_lock();
    let (n, nt, hd) = (5000usize, 24usize, 256usize);
    let sst = 1 + 2048 + 4;
    for q8 in [false, true] {
        set_kv_mode(q8.then_some("q8"));
        let g = match rustystrata::vulkan::Vk::new(0) {
            Ok(v) => Box::new(v) as Box<dyn Backend>,
            Err(e) if format!("{e}") == "Vulkan init" => { eprintln!("SKIP: vulkan: {e:#}"); return }
            Err(e) => panic!("{e:#}"),
        };
        if !g.has_qsa_gather() { eprintln!("SKIP: no gather kernel on this device"); break; }
        for (nh, nkv) in [(16usize, 2usize), (16, 1), (4, 2)] {
            let len = n * nkv * hd;
            let (k, v) = (xs(len), xs(len + 5)[5..].to_vec());
            let q: Vec<f32> = xs(nt * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
            let gate: Vec<f32> = xs(nt * nh * 2 * hd + 7)[7..].to_vec();
            let words = n * nkv * g.kv_words(hd, hd);
            let (kc, vc) = (g.zeros::<u16>(words).unwrap(), g.zeros::<u16>(words).unwrap());
            g.kv_store(up(&*g, &k).addr(), up(&*g, &v).addr(), kc.addr(), vc.addr(), nkv * hd, n, up(&*g, &[0i32]).addr(), hd).unwrap();
            let (kf, vf) = (cached(&*g, &kc, hd, q8), cached(&*g, &vc, hd, q8));
            let first = n - nt;
            let mut sel = vec![0i32; nt * sst];
            for t in 0..nt {
                let count = [1usize, 7, 16, 63, 64, 65, 700, 2051][t % 8];
                if t % 12 == 11 { sel[t * sst] = -1; continue; }
                sel[t * sst] = count as i32;
                for i in 0..count { sel[t * sst + 1 + i] = ((i + 1) * (first + t) / count) as i32; }
            }
            let out = g.zeros::<f32>(nt * nh * hd).unwrap();
            let scale = 1.0 / (hd as f32).sqrt();
            g.attn_prefill_gather(up(&*g, &q).addr(), kc.addr(), vc.addr(), up(&*g, &gate).addr(), out.addr(), up(&*g, &[first as i32]).addr(), nt, nh, nkv, hd, scale,
                                  up(&*g, &sel).addr(), sst).unwrap();
            let got = down::<f32>(&*g, &out);
            for r in 0..nt * nh {
                let (t, kv) = (r / nh, r % nh / (nh / nkv));
                let list = &sel[t * sst..][..sst];
                let cells: Vec<usize> = if list[0] < 0 { (0..=first + t).collect() } else { list[1..=list[0] as usize].iter().map(|&c| c as usize).collect() };
                let mut want = attend(&q[r * hd..][..hd], &kf, &vf, cells.iter().map(|c| c * nkv + kv), scale);
                for (d, w) in want.iter_mut().enumerate() { *w /= 1.0 + (-gate[(2 * r + 1) * hd + d]).exp(); }
                let e = rel_l2(&got[r * hd..][..hd], &want);
                assert!(e <= 2e-3, "q8 {q8}, {nh} heads on {nkv}, token {t} head {}, {} cells: rel err {e}", r % nh, cells.len());
            }
        }
    }
    set_kv_mode(None);
}

/// Vulkan's attention for 16 query heads of 128 dims a K/V head (`attn_decode_cm`, `attn_prefill_cm`), against a CPU softmax over the values in
/// the cache, f16 and q8: contexts shorter than its splits and longer, a window, and several tokens at once.
#[test]
fn many_heads_on_one_kv_head_match_cpu() {
    let _gpu = common::gpu_lock();
    let (nh, nkv, hd) = (32usize, 2usize, 128usize);
    for q8 in [false, true] {
        set_kv_mode(q8.then_some("q8"));
        let g = match rustystrata::vulkan::Vk::new(0) {
            Ok(v) => Box::new(v) as Box<dyn Backend>,
            Err(e) if format!("{e}") == "Vulkan init" => { eprintln!("SKIP: vulkan: {e:#}"); return }
            Err(e) => panic!("{e:#}"),
        };
        for (n, nt, win) in [(1usize, 1usize, 0usize), (19, 1, 0), (700, 3, 0), (700, 3, 300), (5000, 1, 0), (5000, 2, 2048), (700, 300, 0), (5000, 300, 2048)] {
            let len = n * nkv * hd;
            let (k, v) = (xs(len), xs(len + 5)[5..].to_vec());
            let q: Vec<f32> = xs(nt * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
            let words = n * nkv * g.kv_words(hd, hd);
            let (kc, vc) = (g.zeros::<u16>(words).unwrap(), g.zeros::<u16>(words).unwrap());
            g.kv_store(up(&*g, &k).addr(), up(&*g, &v).addr(), kc.addr(), vc.addr(), nkv * hd, n, up(&*g, &[0i32]).addr(), hd).unwrap();
            let (kf, vf) = (cached(&*g, &kc, hd, q8), cached(&*g, &vc, hd, q8));
            let steps: Vec<i32> = (0..nt).flat_map(|i| [(n - nt + i) as i32, 0]).collect();
            let (out, part) = (g.zeros::<f32>(nt * nh * hd).unwrap(), g.zeros::<f32>(nt * nh * ATT_SPLITS * (hd + 2)).unwrap());
            let scale = 1.0 / (hd as f32).sqrt();
            let pre = g.zeros::<f32>(nt * nh * hd).unwrap();
            g.attn_prefill_m(up(&*g, &q).addr(), kc.addr(), vc.addr(), 0, pre.addr(), up(&*g, &steps[..1]).addr(), nt, nh, nkv, hd, scale, 0, 0, 0, win).unwrap();
            g.attn_decode_gq(up(&*g, &q).addr(), kc.addr(), vc.addr(), 0, out.addr(), part.addr(), up(&*g, &steps).addr(), nh, nkv, hd, scale, 0, nt, 0, win).unwrap();
            let want: Vec<f32> = (0..nt * nh).flat_map(|r| {
                let (end, kv) = (n - nt + r / nh + 1, r % nh / (nh / nkv));
                let from = if win > 0 { end.saturating_sub(win) } else { 0 };
                attend(&q[r * hd..][..hd], &kf, &vf, (from..end).map(|p| p * nkv + kv), scale)
            }).collect();
            for (name, b) in [("decode", &out), ("prefill", &pre)] {
                let e = rel_l2(&down::<f32>(&*g, b), &want);
                eprintln!("{name} q8 {q8}, {n} positions, {nt} tokens, window {win}: rel err {e:.2e}");
                assert!(e <= 5e-4, "{name} q8 {q8}, {n} positions, {nt} tokens, window {win}: rel err {e}");
            }
        }
    }
    set_kv_mode(None);
}
