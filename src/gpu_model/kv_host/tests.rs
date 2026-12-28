//! The growing host K/V on a CPU backend whose kernels are hashes: an output row depends on every bit of every cache
//! row its position attends, so a lost, moved or stale row changes all that follows.
use super::STEP;
use crate::backend::{Backend, Buf, GpuTensor};
use crate::gguf::Gguf;
use crate::gpu_model::GpuModel;
use crate::host_attn::TEST_FIRST;
use crate::model::Model;
use crate::quant::GgmlType;
use anyhow::ensure;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

const CTX: usize = 3 * STEP + 1000;
/// Bytes of one position in both caches of the tiny model: 64 floats of K, and V in a format twice as wide.
const ROW: usize = 3 * 256;

#[derive(Default)]
pub(in crate::gpu_model) struct Mem {
    /// Live buffers: address, bytes.
    live: BTreeMap<u64, usize>,
    pub(in crate::gpu_model) host: usize,
    host_peak: usize,
    /// Host bytes there is room for (`None`: no limit).
    pub(in crate::gpu_model) room: Option<usize>,
    card: usize,
    /// Card bytes above which the driver refuses every allocation, in RAM too, as Windows does (`None`: no limit).
    budget: Option<usize>,
    /// The caches each recorded graph used.
    graphs: HashMap<u64, Vec<u64>>,
    rec: Option<Vec<u64>>,
}
pub(in crate::gpu_model) type Shared = Arc<Mutex<Mem>>;
pub(in crate::gpu_model) fn lock(m: &Shared) -> std::sync::MutexGuard<'_, Mem> { m.lock().unwrap_or_else(|e| e.into_inner()) }

struct Owner { _data: Vec<u64>, addr: u64, host: usize, card: usize, mem: Shared }
impl Drop for Owner {
    fn drop(&mut self) {
        let mut m = lock(&self.mem);
        m.live.remove(&self.addr);
        m.host -= self.host;
        m.card -= self.card;
    }
}

struct Toy { mem: Shared, grows: bool }

fn mix(h: u64, v: u64) -> u64 { (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) }
fn hash(h: u64, x: &[f32]) -> u64 { x.iter().fold(h, |h, v| mix(h, v.to_bits() as u64)) }
fn val(h: u64, i: usize) -> f32 { (mix(h, i as u64) >> 41) as f32 / (1u64 << 22) as f32 - 1.0 }

impl Toy {
    /// `n` floats at `a`, which must lie inside one live buffer.
    #[allow(clippy::mut_from_ref)]
    fn at(&self, a: u64, n: usize) -> &mut [f32] {
        let m = lock(&self.mem);
        let (&s, &len) = m.live.range(..=a).next_back().expect("an address before every buffer");
        assert!(a + 4 * n as u64 <= s + len as u64, "{n} floats at {a:#x} are not in a live buffer");
        // SAFETY: the range is inside a live allocation, and the kernels run one after another.
        unsafe { std::slice::from_raw_parts_mut(a as *mut f32, n) }
    }
    fn make(&self, bytes: usize, host: bool) -> anyhow::Result<Buf> {
        let mut data = vec![0u64; bytes.div_ceil(8).max(1)];
        let addr = data.as_mut_ptr() as u64;
        let mut m = lock(&self.mem);
        let (host, card) = if host { (bytes, 0) } else { (0, bytes) };
        ensure!(m.room.is_none_or(|r| m.host + host <= r) || host == 0, "out of host memory");
        ensure!(m.budget.is_none_or(|b| m.card + card <= b), "over the budget of the card");
        m.card += card;
        m.live.insert(addr, bytes);
        m.host += host;
        m.host_peak = m.host_peak.max(m.host);
        Ok(Buf::new(addr, bytes, Owner { _data: data, addr, host, card, mem: self.mem.clone() }))
    }
    fn matmul(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize, act: i32) {
        let seed = hash(w.rows as u64, self.at(w.ptr, 8));
        for t in 0..nt as u64 {
            let h = hash(seed, self.at(x + 4 * t * xs as u64, w.cols));
            for (i, o) in self.at(y + 4 * t * ys as u64, w.rows).iter_mut().enumerate() {
                *o = match act & 3 { 1 => *o * val(h, i), 2 => *o + val(h, i), _ => val(h, i) };
            }
        }
    }
    /// Query t reads all rows 0 ..= pos + t.
    fn attend(&self, q: u64, kc: u64, vc: u64, out: u64, step: u64, nt: usize, w: usize, kv: usize) {
        if let Some(r) = &mut lock(&self.mem).rec { r.extend([kc, vc]); }
        let pos = self.at(step, 1)[0].to_bits() as usize;
        let (k, v) = (self.at(kc, (pos + nt) * kv), self.at(vc, 2 * (pos + nt) * kv));
        let mut h = 7;
        for p in 0..pos + nt {
            h = hash(hash(h, &k[p * kv..][..kv]), &v[2 * p * kv..][..2 * kv]);
            if p >= pos {
                let t = 4 * ((p - pos) * w) as u64;
                let hq = hash(h, self.at(q + t, w));
                for (i, o) in self.at(out + t, w).iter_mut().enumerate() { *o = val(hq, i); }
            }
        }
    }
}

type R = anyhow::Result<()>;
#[allow(unused_variables)]
impl Backend for Toy {
    fn name(&self) -> &'static str { "toy" }
    fn device(&self) -> String { "toy".into() }
    fn grows_host_kv(&self) -> bool { self.grows }
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { self.make(bytes, false) }
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { self.make(bytes, true) }
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> R {
        ensure!(off + src.len() <= dst.len());
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), (dst.addr() as *mut u8).add(off), src.len()) };
        Ok(())
    }
    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> R {
        ensure!(off + dst.len() <= src.len());
        unsafe { std::ptr::copy_nonoverlapping((src.addr() as *const u8).add(off), dst.as_mut_ptr(), dst.len()) };
        Ok(())
    }
    fn dtod(&self, src: &Buf, so: usize, dst: &Buf, d: usize, n: usize) -> R {
        ensure!(so + n <= src.len() && d + n <= dst.len(), "dtod out of range");
        unsafe { std::ptr::copy((src.addr() as *const u8).add(so), (dst.addr() as *mut u8).add(d), n) };
        Ok(())
    }
    fn memset(&self, dst: &Buf) -> R { unsafe { (dst.addr() as *mut u8).write_bytes(0, dst.len()) }; Ok(()) }
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((4 << 30, 8 << 30)) }
    fn sync(&self) -> R { Ok(()) }
    /// Runs `f` every time, and fails where a recorded graph would have used other caches than the live ones.
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> R) -> R {
        lock(&self.mem).rec = Some(vec![]);
        let r = f();
        let mut m = lock(&self.mem);
        let used = m.rec.take().unwrap();
        r?;
        let was = m.graphs.entry(key).or_insert_with(|| used.clone());
        ensure!(*was == used, "graph {key:#x} replays with a cache that was replaced");
        Ok(())
    }
    fn graph_clear(&self) -> R { lock(&self.mem).graphs.clear(); Ok(()) }
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let b = self.make(4 * words, false)?;
        let p = b.addr() as *mut u32;
        Ok((b, p))
    }
    fn kv_words(&self, n: usize, _hd: usize) -> usize { 2 * n }
    fn kv_words_v(&self, n: usize, _hd: usize) -> usize { 4 * n }
    fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
    fn gemm(&self, ty: GgmlType, r: usize, c: usize, t: u64, nt: usize, x: u64, xs: usize, nx: usize, xr: u64, y: u64, ys: usize, a: i32) -> R { unimplemented!() }
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize, act: i32) -> R { self.matmul(w, x, xs, y, ys, n, act); Ok(()) }
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> R { self.matmul(w, x, 0, y, 0, 1, 0); Ok(()) }
    fn gemvn(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> R { self.matmul(w, x, xs, y, ys, nt, 0); Ok(()) }
    fn gemvq(&self, w: &GpuTensor, x: u64, xs: usize, xq: u64, y: u64, ys: usize, nt: usize) -> R { self.matmul(w, x, xs, y, ys, nt, 0); Ok(()) }
    fn moe_gemv(&self, ty: GgmlType, r: usize, c: usize, w: u64, s: usize, ids: u64, k: usize, x: u64, xs: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> R { unimplemented!() }
    fn dequant(&self, w: &GpuTensor, r: usize, out: u64) -> R { unimplemented!() }
    fn quant_xq(&self, x: u64, xs: usize, n: usize, nt: usize, out: u64) -> R { Ok(()) }
    fn rms_norm(&self, x: u64, xs: usize, w: u64, out: u64, os: usize, n: usize, rows: usize, eps: f32) -> R {
        for r in 0..rows as u64 {
            let v = self.at(x + 4 * r * xs as u64, n).to_vec();
            self.at(out + 4 * r * os as u64, n).copy_from_slice(&v);
        }
        Ok(())
    }
    fn rms_norm_q(&self, x: u64, xs: usize, w: u64, out: u64, os: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> R {
        if res != 0 { for r in 0..rows { let o = 4 * (r * xs) as u64; self.add(x + o, res + o, n)?; } }
        self.rms_norm(x, xs, w, out, os, n, rows, eps)
    }
    fn rms_norm_rope_kv(&self, x: u64, xs: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, nr: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> R {
        self.rms_norm(x, xs, w, out, n, n, rows, eps)?;
        self.kv_store(out, v, kc, vc, per * n, rows / per, step, n)
    }
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> R {
        if let Some(r) = &mut lock(&self.mem).rec { r.extend([kc, vc]); }
        let at = 4 * (self.at(step, 1)[0].to_bits() as usize * n) as u64;
        self.at(kc + at, t * n).copy_from_slice(self.at(k, t * n));
        for (o, x) in self.at(vc + 2 * at, 2 * t * n).chunks_mut(2).zip(self.at(v, t * n).iter()) { o.copy_from_slice(&[*x, -*x]); }
        Ok(())
    }
    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, sc: f32, qm: u64, mw: usize, sink: u64, win: usize) -> R {
        self.attend(q, kc, vc, out, step, t, nh * hd, nkv * hd);
        Ok(())
    }
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, sc: f32, gq: i32, nt: usize, sink: u64, win: usize) -> R {
        self.attend(q, kc, vc, out, step, nt, nh * hd, nkv * hd);
        Ok(())
    }
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> R {
        for r in 0..rows { self.at(out + 4 * r as u64, 1)[0] = f32::from_bits(crate::ops::argmax(self.at(x + 4 * (r * n) as u64, n)) as u32); }
        Ok(())
    }
    fn add(&self, x: u64, y: u64, n: usize) -> R { for (a, b) in self.at(x, n).iter_mut().zip(self.at(y, n).iter()) { *a += *b; } Ok(()) }
    fn swiglu(&self, g: u64, u: u64, n: usize) -> R { for (a, b) in self.at(g, n).iter_mut().zip(self.at(u, n).iter()) { *a *= *b; } Ok(()) }
    fn l2_norm(&self, x: u64, n: usize, p: usize, s: usize, r: usize, eps: f32) -> R { unimplemented!() }
    fn rope_pairs(&self, x: u64, s: usize, h: usize, p: usize, nr: usize, step: u64, base: f32, lo: usize, hi: usize) -> R { Ok(()) }
    fn ssm_gates(&self, b: u64, g: u64, d: u64, a: u64, n: usize, nv: usize) -> R { unimplemented!() }
    fn conv_silu(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> R { unimplemented!() }
    fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, ns: usize) -> R { unimplemented!() }
    fn conv_seq(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, ns: usize) -> R { unimplemented!() }
    fn dflash2_conv(&self, x: u64, dw: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> R { unimplemented!() }
    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> R { unimplemented!() }
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, h: usize, eps: f32) -> R { unimplemented!() }
    fn router_topk(&self, p: u64, n: usize, k: usize, es: f32, ids: u64, wts: u64, t: usize, sig: bool) -> R { unimplemented!() }
    fn moe_route(&self, p: u64, n: usize, k: usize, es: f32, tbl: u64, ids: u64, wts: u64, sl: u64, wh: u64, h: u64, mb: u64, nh: usize, ho: usize, step: u64, t: usize, pid: u64, sig: bool, hid: u64, hmin: i32) -> R { unimplemented!() }
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, yo: usize, step: u64, sl: u64, n: usize, t: usize) -> R { unimplemented!() }
}

/// Run `f` on the tiny model with its caches in host RAM, or in VRAM.
pub(in crate::gpu_model) fn with_model(tag: &str, gpu: Box<dyn Backend>, slots: usize, host: bool, f: impl FnOnce(&mut GpuModel)) {
    with_file(tag, |p| crate::testutil::make_qwen3(p, 0), gpu, slots, host, f)
}

fn with_file(tag: &str, make: impl FnOnce(&std::path::Path), gpu: Box<dyn Backend>, slots: usize, host: bool, f: impl FnOnce(&mut GpuModel)) {
    let path = std::env::temp_dir().join(format!("strata_kv_host_{tag}_{}.gguf", std::process::id()));
    make(&path);
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    TEST_FIRST.set(Some(if host { 0 } else { usize::MAX }));
    let gm = if slots > 1 { GpuModel::load_slots(&m, gpu, CTX, 512, 0, slots) } else { GpuModel::load(&m, gpu, CTX, 512, 0, 0) };
    let mut gm = gm.unwrap();
    gm.cache_ram = 1 << 30;
    f(&mut gm);
    drop(gm);
    TEST_FIRST.set(None);
    let _ = std::fs::remove_file(&path);
}

pub(in crate::gpu_model) fn toy(grows: bool) -> (Box<dyn Backend>, Shared) {
    let mem = Shared::default();
    (Box::new(Toy { mem: mem.clone(), grows }), mem)
}

pub(in crate::gpu_model) fn prompt(n: usize, seed: usize) -> Vec<u32> { (0..n).map(|i| ((i * i + seed * i + i / 7 + seed) % 8) as u32).collect() }

fn cap(gm: &GpuModel) -> usize { gm.kv_host.get(gm.cur).copied().unwrap_or(0) }

/// A session through every way a chat grows and returns: the bits of each result, and the cap after each part.
fn session(gm: &mut GpuModel) -> (Vec<Vec<u32>>, Vec<usize>) {
    let (mut out, mut caps) = (vec![], vec![]);
    let bits = |l: &[f32]| l.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let a = prompt(2 * STEP - 8, 1);
    // The last 40 tokens of a prompt are a chunk of their own, so the logits come from the prompt's attention: the
    // model has one layer, whose cache rows say nothing about it.
    let keep = a.len() - 40;
    // A prompt that crosses a boundary after the part an earlier turn read.
    out.push(bits(&gm.prefill_cached(&a[..9000], 0, 8960).unwrap().0));
    caps.push(cap(gm));
    let (l, reused) = gm.prefill_cached(&a, 0, keep).unwrap();
    assert_eq!(reused, 8960);
    out.push(bits(&l));
    caps.push(cap(gm));
    // A reply that crosses the next one, with a verify over the boundary whose drafts are partly taken back.
    let mut t = crate::ops::argmax(&l) as u32;
    let mut reply = vec![t];
    while gm.pos < 2 * STEP - 2 { t = gm.step_greedy(t).unwrap(); reply.push(t); }
    let start = gm.pos;
    let rows = gm.verify(&[t, 1, 2, 3]).unwrap();
    out.extend(rows.iter().map(|r| bits(r)));
    caps.push(cap(gm));
    gm.rollback(start, 1).unwrap();
    t = crate::ops::argmax(&rows[0]) as u32;
    for _ in 0..12 { t = gm.step_greedy(t).unwrap(); reply.push(t); }
    out.push(reply);
    // Another chat parks this one; it comes back; then a third shares only its first tokens.
    out.push(bits(&gm.prefill_cached(&prompt(40, 5), 0, 39).unwrap().0));
    caps.push(cap(gm));
    let (l, reused) = gm.prefill_cached(&a, 0, keep).unwrap();
    assert_eq!(reused, keep, "the parked chat was not taken back");
    out.push(bits(&l));
    caps.push(cap(gm));
    let mut b = a[..3000].to_vec();
    b.extend(prompt(50, 3));
    out.push(bits(&gm.prefill_cached(&b, 3000, b.len() - 1).unwrap().0));
    let mut c = a[..3000].to_vec();
    c.extend(prompt(2 * STEP, 4));
    out.push(bits(&gm.prefill_cached(&c, 3000, c.len() - 40).unwrap().0));
    caps.push(cap(gm));
    // Back to the shared start: the rows it keeps survive the shrink.
    let (l, reused) = gm.prefill_cached(&b, 3000, b.len() - 1).unwrap();
    assert!(reused >= 3000, "reused {reused}");
    out.push(bits(&l));
    caps.push(cap(gm));
    (out, caps)
}

const CAPS: [usize; 7] = [STEP, 2 * STEP, 3 * STEP, STEP, 2 * STEP, 3 * STEP, STEP];

#[test]
fn a_growing_cache_computes_what_a_full_one_does() {
    let (mut vram, mut full, mut grown) = Default::default();
    with_model("vram", toy(false).0, 1, false, |gm| vram = session(gm));
    let (g, mem) = toy(false);
    with_model("full", g, 1, true, |gm| {
        assert_eq!(lock(&mem).host, CTX * ROW);
        full = session(gm);
    });
    let (g, mem) = toy(true);
    with_model("grown", g, 1, true, |gm| {
        assert_eq!(lock(&mem).host, STEP * ROW, "a new model holds one step");
        grown = session(gm);
        let m = lock(&mem);
        assert_eq!(m.host, STEP * ROW, "the last short chat holds one step");
        // Three steps, and the two steps V held before while they are copied.
        assert!(m.host_peak <= 3 * STEP * ROW + 2 * STEP * ROW * 2 / 3, "peak {} steps", m.host_peak as f64 / (STEP * ROW) as f64);
    });
    assert_eq!(grown.1, CAPS);
    for (i, a) in vram.0.iter().enumerate() {
        assert!(*a == full.0[i], "result {i} of the full host cache differs");
        assert!(*a == grown.0[i], "result {i} of the growing host cache differs");
    }
}

#[test]
fn a_growth_without_ram_fails_alone() {
    let mut want = vec![];
    let (g, _) = toy(false);
    let (a, b) = (prompt(STEP - 3, 1), prompt(2 * STEP, 2));
    let reply = |gm: &mut GpuModel, first: &[f32], n: usize| {
        let mut out = vec![crate::ops::argmax(first) as u32];
        for _ in 0..n { out.push(gm.step_greedy(*out.last().unwrap()).unwrap()); }
        out
    };
    with_model("fail_full", g, 1, true, |gm| {
        let l = gm.prefill_cached(&a, 0, a.len() - 1).unwrap().0;
        want = reply(gm, &l, 20);
    });
    let (g, mem) = toy(true);
    with_model("fail", g, 1, true, |gm| {
        // Room for a larger K cache, not for the V cache after it.
        lock(&mem).room = Some(STEP * ROW + 2 * STEP * ROW / 3);
        let l = gm.prefill_cached(&a, 0, a.len() - 1).unwrap().0;
        let mut got = reply(gm, &l, 3);
        assert_eq!(gm.pos, STEP);
        let e = gm.step_greedy(*got.last().unwrap()).unwrap_err();
        assert!(format!("{e:#}").contains("no memory"), "{e:#}");
        assert_eq!(lock(&mem).host, STEP * ROW, "the K cache that grew did not give its RAM back");
        // A reply that could not go on keeps its state: with room again it continues, as if nothing had happened.
        lock(&mem).room = None;
        for _ in 3..20 { got.push(gm.step_greedy(*got.last().unwrap()).unwrap()); }
        assert!(got == want, "the reply after the failed growth differs");
        // A prompt too large for the RAM is refused, and the next short one runs.
        gm.prefill_cached(&prompt(40, 9), 0, 39).unwrap();
        lock(&mem).room = Some(STEP * ROW + 2 * STEP * ROW / 3);
        let e = gm.prefill_cached(&b, 0, b.len() - 1).unwrap_err();
        assert!(format!("{e:#}").contains("no memory"), "{e:#}");
        let l = gm.prefill_cached(&a, 0, a.len() - 1).unwrap().0;
        assert_eq!(reply(gm, &l, 3), want[..4]);
        assert_eq!(lock(&mem).host, STEP * ROW);
    });
}

/// The driver refuses RAM because the card is short: a reply goes on, with the prompt's staging copies given back, and
/// computes what it does with room. The next prompt has them again.
#[test]
fn a_reply_grows_while_the_card_is_short() {
    let run = |short: bool| {
        let (g, mem) = toy(true);
        let mut out = vec![];
        with_model(if short { "short" } else { "roomy" }, g, 1, true, |gm| {
            let a = prompt(STEP - 3, 1);
            let l = gm.prefill_cached(&a, 0, a.len() - 40).unwrap().0;
            let mut t = crate::ops::argmax(&l) as u32;
            for i in 0..20 {
                if i == 2 && short { let mut m = lock(&mem); m.budget = Some(m.card - 1); }
                t = gm.step_greedy(t).unwrap();
                out.push(t);
            }
            assert_eq!((gm.kv_host[0], gm.kv_stage.is_none()), (2 * STEP, short));
            lock(&mem).budget = None;
            let l = gm.prefill_cached(&prompt(3000, 7), 0, 2960).unwrap().0;
            assert!(gm.kv_stage.is_some(), "the next prompt has no staging copies");
            out.extend(l.iter().map(|x| x.to_bits()));
        });
        out
    };
    assert!(run(true) == run(false), "the reply on a short card differs");
}

/// With the staging copies gone or needed, the expert cache gives way, to three quarters of its size at most.
#[test]
fn the_expert_cache_makes_room_for_a_growth() {
    let (g, mem) = toy(true);
    with_file("experts", |p| crate::testutil::make_qwen3moe_sized(p, 1, 12), g, 1, true, |gm| {
        let experts = |gm: &GpuModel| gm.cache.as_ref().unwrap().slots();
        assert_eq!(experts(gm), 12);
        let slot = gm.cache.as_ref().unwrap().slot_bytes_total() / 12;
        // A prompt keeps the staging copies: two experts have to go.
        { let mut m = lock(&mem); m.budget = Some(m.card - slot - 1); }
        gm.kv_host_fit(2 * STEP).unwrap();
        assert_eq!((gm.kv_host[0], experts(gm), gm.kv_stage.is_some()), (2 * STEP, 10, true));
        // Refused for another reason, the experts would be gone for nothing: they return with the error.
        let host = { let mut m = lock(&mem); (m.budget, m.room) = (None, Some(m.host)); m.host };
        let e = gm.kv_host_fit(3 * STEP).unwrap_err();
        assert!(format!("{e:#}").contains("no memory"), "{e:#}");
        assert_eq!((gm.kv_host[0], lock(&mem).host, experts(gm)), (2 * STEP, host, 10));
    });
}

#[test]
fn each_slot_grows_for_itself() {
    let run = |grows: bool| {
        let (g, mem) = toy(grows);
        let mut out = vec![];
        with_model(if grows { "slots" } else { "slots_full" }, g, 2, true, |gm| {
            let ids = [prompt(STEP - 2, 1), prompt(30, 2)];
            for (s, p) in ids.iter().enumerate() {
                gm.use_slot(s);
                out.push(crate::ops::argmax(&gm.prefill_cached(p, 0, p.len() - 1).unwrap().0) as u32);
            }
            for _ in 0..6 {
                let n = out.len();
                let r = gm.step_rows(&[(0, out[n - 2], false), (1, out[n - 1], false)]).unwrap();
                out.extend(r.iter().map(|r| r.0));
            }
            if grows { assert_eq!((gm.kv_host.clone(), lock(&mem).host), (vec![2 * STEP, STEP], 3 * STEP * ROW)); }
        });
        out
    };
    assert_eq!(run(true), run(false));
}

/// The same session with the real kernels: caches that grow in host RAM against full ones in VRAM.
#[test]
fn vulkan_growing_host_cache_matches_vram() {
    let open = || crate::backend::open(Some("vulkan"), 0);
    if let Err(e) = open() { return eprintln!("SKIP: vulkan: {e:#}") }
    let (mut vram, mut host) = Default::default();
    with_model("vk_host", open().unwrap(), 1, true, |gm| host = session(gm));
    with_model("vk_vram", open().unwrap(), 1, false, |gm| vram = session(gm));
    assert_eq!(host.1, CAPS);
    assert!(vram.0 == host.0, "the cache in host RAM computes other results");
}
