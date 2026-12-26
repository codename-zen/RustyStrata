//! Vulkan kernels against the kernels they replace or stand in for, bit for bit, on the CPU (`common/spirv.rs`): no GPU.
#[path = "common/spirv.rs"]
mod spirv;

use spirv::Kernel;

macro_rules! spv { ($n:literal) => { include_bytes!(concat!("../src/vulkan/spv/", $n, ".spv")) }; }

/// One kernel run: push constants in order.
struct Run<'a> { k: &'a Kernel, sg: u32, backwards: bool }
#[derive(Clone, Copy)]
enum A { P(u64), B(u64, u64), U(usize), F(f32) }
use A::*;

impl Run<'_> {
    fn go(&self, groups: [usize; 3], args: &[A]) {
        let mut pc = vec![];
        for a in args {
            match a { P(p) | B(p, _) => pc.extend(p.to_le_bytes()), U(u) => pc.extend((*u as u32).to_le_bytes()), F(f) => pc.extend(f.to_le_bytes()) }
        }
        let mem: Vec<(u64, u64)> = args.iter().filter_map(|a| match a { B(p, end) => Some((*p, *end)), _ => None }).collect();
        // SAFETY: the callers pass vectors that outlive the run (`at`).
        unsafe { self.k.dispatch(self.sg, groups, &pc, &mem, self.backwards) }
    }
}

fn at<T>(v: &mut [T]) -> A { addr(v, 0) }
fn addr<T>(v: &mut [T], o: usize) -> A { let r = v[o..].as_mut_ptr_range(); B(r.start as u64, r.end as u64) }
fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }

/// Values of about -1 to 1 with some blocks of zeros and a few large ones.
fn vals(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761) | 1;
    (0..n).map(|i| {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        let v = s as f32 / u32::MAX as f32 * 2.0 - 1.0;
        if i / 32 % 11 == 3 { 0.0 } else if s % 97 == 0 { v * 40.0 } else { v }
    }).collect()
}

/// AMD's division for the quantizer (constant 13) and logical halves of a 64-lane subgroup (14).
fn spec(sg: u32, own: &[(u32, u32)]) -> Vec<(u32, u32)> { [&[(13, 1), (14, (sg == 64) as u32)], own].concat() }
/// The three ways each comparison runs: subgroups of 32, the same from the last invocation to the first, and 64.
const WAYS: [(u32, bool); 3] = [(32, false), (32, true), (64, false)];

#[test]
fn write_norm_and_quantize_match_the_three_kernels() {
    let (n, hc, nt, eps) = (2048, 4, 2, 1e-6f32);
    for (sg, backwards) in WAYS {
        let kernel = |spv: &[u8], own: &[(u32, u32)]| Kernel::new(spv, &spec(sg, own));
        let (write, norm, quant, fused) = (kernel(spv!("hc_write"), &[]), kernel(spv!("rms_norm"), &[(1, 0), (2, 0), (3, 0)]),
            kernel(spv!("quant_xq"), &[]), kernel(spv!("hc_write_norm"), &[(1, hc as u32)]));
        let run = |k, groups, args: &[A]| Run { k, sg, backwards: backwards && std::ptr::eq(k, &fused) }.go(groups, args);
        let (r0, out0, mut inj, mut w) = (vals(nt * hc * n, 1), vals(nt * n, 2), vals(nt * hc, 3), vals(hc * n, 4));
        for (add, clear, xq) in [(true, true, true), (true, false, false), (false, false, true)] {
            let (mut r, mut out, mut xn, mut q) = (r0.clone(), out0.clone(), vec![0f32; nt * hc * n], vec![0u32; nt * hc * (n + n / 8) / 4]);
            if add { run(&write, [n / 256, nt, 1], &[at(&mut r), at(&mut out), at(&mut inj), U(n), U(hc), U(clear as usize)]); }
            for c in 0..hc {
                run(&norm, [nt, 1, 1], &[addr(&mut r, c * n), addr(&mut w, c * n), addr(&mut xn, c * n), P(0), U(hc * n), U(hc * n), U(n), F(eps),
                    P(0), P(0), U(0), U(0), P(0), P(0), P(0), P(0), P(0)]);
            }
            if xq { run(&quant, [hc * n / 256, nt, 1], &[at(&mut xn), at(&mut q), P(0), U(hc * n), U(hc * n)]); }
            let (mut r2, mut out2, mut xn2, mut q2) = (r0.clone(), out0.clone(), vec![0f32; xn.len()], vec![0u32; q.len()]);
            run(&fused, [nt, 1, 1], &[at(&mut r2), if add { at(&mut out2) } else { P(0) }, at(&mut inj), at(&mut w), at(&mut xn2),
                if xq { at(&mut q2) } else { P(0) }, U(n), U(clear as usize), F(eps)]);
            let what = format!("subgroups of {sg}, backwards {backwards}, add {add}, clear {clear}");
            assert!(xn.iter().any(|&v| v != 0.0) && (!xq || q.iter().any(|&v| v != 0)), "the reference did nothing");
            assert_eq!(bits(&r), bits(&r2), "streams: {what}");
            assert_eq!(bits(&out), bits(&out2), "out: {what}");
            assert_eq!(bits(&xn), bits(&xn2), "norm: {what}");
            assert_eq!(q, q2, "quantized norm: {what}");
        }
    }
}

/// A Q8_0 matrix: blocks of an f16 scale and 32 codes.
fn q8_0(rows: usize, cols: usize) -> Vec<u8> {
    let v = vals(rows * cols, 9);
    v.chunks(32).flat_map(|b| {
        let d = b.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
        let codes = b.iter().map(move |x| if d == 0.0 { 0 } else { (x / d).round() as i8 as u8 });
        half::f16::from_f32(d).to_le_bytes().into_iter().chain(codes.collect::<Vec<_>>())
    }).collect()
}
/// `n` super-blocks of a K type: random codes, and an f16 scale at each of the byte offsets `scales`.
fn k_quant(n: usize, bytes: usize, scales: &[usize]) -> Vec<u8> {
    let v = vals(n * bytes, 21);
    let mut b: Vec<u8> = v.iter().map(|x| (x.to_bits() >> 7) as u8).collect();
    for (i, sb) in b.chunks_mut(bytes).enumerate() {
        for &o in scales { sb[o..o + 2].copy_from_slice(&half::f16::from_f32(v[i * 7 + o] * 0.01).to_le_bytes()); }
    }
    b
}
/// Constants 1 and 2 of the weight kernels: the type and its bytes for 256 values.
const Q8: [(u32, u32); 2] = [(1, 8), (2, 272)];
const Q2_K: [(u32, u32); 2] = [(1, 10), (2, 84)];
const Q4_K: [(u32, u32); 2] = [(1, 12), (2, 144)];
const Q6_K: [(u32, u32); 2] = [(1, 14), (2, 210)];

#[test]
fn up_mix_and_quantize_match_the_four_kernels() {
    let (n, hc, rank, nt, sc) = (256, 4, 256, 2, 0.375f32);
    let (mut lo, mut xn) = (vals(nt * rank, 5), vals(nt * hc * n, 6));
    for (ty, mut up) in [(Q8, q8_0(hc * n, rank)), (Q4_K, k_quant(hc * n, 144, &[0, 2]))] { for (sg, backwards) in WAYS {
        let kernel = |spv: &[u8], own: &[(u32, u32)]| Kernel::new(spv, &spec(sg, own));
        let (quant, gemv, mix, fused) = (kernel(spv!("quant_xq"), &[]), kernel(spv!("gemv_q"), &[&ty[..], &[(5, nt as u32)]].concat()),
            kernel(spv!("hc_mix"), &[]), kernel(spv!("hc_up_mix_q"), &[&ty[..], &[(5, hc as u32)]].concat()));
        let run = |k, groups, args: &[A]| Run { k, sg, backwards: backwards && std::ptr::eq(k, &fused) }.go(groups, args);
        let (mut lq, mut g, mut h, mut q) = (vec![0u32; nt * rank * 9 / 32], vec![0f32; nt * hc * n], vec![0f32; nt * n], vec![0u32; nt * n * 9 / 32]);
        run(&quant, [rank / 256, nt, 1], &[at(&mut lo), at(&mut lq), P(0), U(rank), U(rank)]);
        run(&gemv, [hc * n / 8, 1, 1], &[at(&mut up), at(&mut lq), at(&mut g), P(0), P(0), P(0), U(hc * n), U(hc * n), U(0), U(rank), F(sc), F(1.0)]);
        run(&mix, [n / 256, nt, 1], &[at(&mut xn), at(&mut g), at(&mut h), U(n), U(hc)]);
        run(&quant, [n / 256, nt, 1], &[at(&mut h), at(&mut q), P(0), U(n), U(n)]);
        let (mut h2, mut q2) = (vec![0f32; h.len()], vec![0u32; q.len()]);
        run(&fused, [n / 32, nt, 1], &[at(&mut up), at(&mut lo), at(&mut xn), at(&mut h2), at(&mut q2), U(n), F(sc)]);
        assert!(h.iter().any(|&v| v != 0.0) && q.iter().any(|&v| v != 0), "the reference did nothing");
        assert_eq!(bits(&h), bits(&h2), "mixed: type {ty:?}, subgroups of {sg}, backwards {backwards}");
        assert_eq!(q, q2, "quantized: type {ty:?}, subgroups of {sg}, backwards {backwards}");
    } }
}

#[test]
fn a_product_stored_through_the_silu_matches_the_two_kernels() {
    let (rows, rows2, cols, nt, sc) = (64, 4, 1024, 2, 0.75f32);
    let (mut a, mut b, mut x) = (q8_0(rows, cols), q8_0(rows2, cols), vals(nt * cols, 7));
    let mut q = vec![0u32; nt * cols * 9 / 32];
    for split in [1u32, 2] {
        let base = [&Q8[..], &[(5, nt as u32), (6, split)]].concat();
        let kernel = |spv: &[u8], own: &[(u32, u32)]| Kernel::new(spv, &spec(32, own));
        let run = |k: &Kernel, groups, args: &[A]| Run { k, sg: 32, backwards: false }.go(groups, args);
        run(&kernel(spv!("quant_xq"), &[]), [cols / 256, nt, 1], &[at(&mut x), at(&mut q), P(0), U(cols), U(cols)]);
        let mut both = |silu: f32| {
            let (mut ya, mut yb) = (vec![0f32; nt * rows], vec![0f32; nt * rows2]);
            let k = kernel(spv!("gemv_q"), &[&base[..], &[(7, silu.to_bits())]].concat());
            run(&k, [(rows + rows2).div_ceil(8 / split as usize), 1, 1], &[at(&mut a), at(&mut q), at(&mut ya), at(&mut b), at(&mut yb), P(0),
                U(rows), U(rows), U(rows2), U(cols), F(sc), F(1.0)]);
            (ya, yb)
        };
        let ((mut ya, yb), (ya2, yb2)) = (both(0.0), both(0.25));
        run(&kernel(spv!("hc_silu"), &[]), [1, 1, 1], &[at(&mut ya), F(0.25), U(nt * rows)]);
        assert!(ya.iter().any(|&v| v != 0.0) && yb.iter().any(|&v| v != 0.0), "the reference did nothing");
        assert_eq!(bits(&ya), bits(&ya2), "first matrix, {split} subgroups a row");
        assert_eq!(bits(&yb), bits(&yb2), "second matrix, {split} subgroups a row");
    }
}

/// The int8 GEMM of RDNA's 16 x 16 x 16 matrices and the one of devices with dot products only: the same bits, for every
/// way its scales, sums and mins lie in shared memory, and for both ways a device can spread a matrix over the lanes.
#[test]
fn the_int8_gemm_matches_with_and_without_cooperative_matrices() {
    let (rows, cols, nd) = (64, 512, 37);
    // Rows as quant_q8 writes them: int8 values, a scale for each 32 and a sum for each 16.
    let mut x: Vec<u32> = (0..nd).flat_map(|t| {
        let v = vals(cols + cols / 32 + cols / 16, 40 + t as u32);
        let codes: Vec<u32> = v[..cols].chunks(4).map(|c| c.iter().rev().fold(0, |w, x| w << 8 | (x * 127.0) as i8 as u8 as u32)).collect();
        [codes, v[cols..].iter().map(|x| (x * 0.1).to_bits()).collect()].concat()
    }).collect();
    let rowb = |b: usize| rows * cols / 256 * b;
    for (ty, mut w) in [(Q8, q8_0(rows, cols)), (Q4_K, k_quant(rowb(1), 144, &[0, 2])), (Q6_K, k_quant(rowb(1), 210, &[208])), (Q2_K, k_quant(rowb(1), 84, &[80, 82]))] {
        let mut run = |k: &Kernel, positions: usize| {
            let mut y = vec![0f32; nd * rows];
            Run { k, sg: 32, backwards: false }.go([rows / 64, nd.div_ceil(positions), 1],
                &[P(0), at(&mut w), at(&mut x), P(0), at(&mut y), U(nd), U(rows), U(rows), U(cols / 64), U(0), F(0.5)]);
            y
        };
        let own = spec(32, &ty);
        let want = run(&Kernel::new(spv!("gemmi_dp"), &own), 128);
        assert!(want.iter().filter(|&&v| v != 0.0).count() > nd * rows / 2, "the reference did nothing");
        for (name, spv, positions) in [("gemmi_16", &spv!("gemmi_16")[..], 128), ("gemmi_s_16", spv!("gemmi_s_16"), 32), ("gemmi_s2_16", spv!("gemmi_s2_16"), 64)] {
            let mut k = Kernel::new(spv, &own);
            assert_eq!(bits(&want), bits(&run(&k, positions)), "{name}, type {ty:?}");
            k.place = |l, e| (l % 2 * 8 + e, l / 2);
            assert_eq!(bits(&want), bits(&run(&k, positions)), "{name}, type {ty:?}, another layout");
        }
    }
}
