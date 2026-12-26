//! `STRATA_VK_PROF`: where the time of a run goes, printed when the backend is dropped (`bench`, `generate`).
//!
//! - `STRATA_VK_PROF=1`: every kernel, also inside recorded graphs, and every wait.
//! - `STRATA_VK_PROF=waits`: only the waits, with two timestamps a submission. Compare the GPU time of both modes: the
//!   difference is what the per-kernel timestamps cost.
//!
//! One timestamp follows each kernel, so a kernel's time runs from the end of the one before it to its own end: with its
//! launch, its barrier and any wait inside it, and the rows of a table add up to the GPU time. Kernels of one `batch`
//! overlap, so the first of them takes most of the batch's time.
//! Unset, it costs one test of an `Option` per recorded kernel, submission and wait, and nothing in a replayed graph.

use ash::vk;
use std::collections::HashMap;
use std::time::Instant;

/// Timestamps a command buffer can hold (a verify of Qwen4-35B-A3B has about 1900 kernels).
pub(super) const QUERIES: u32 = 8192;

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Mode { Kernels, Waits }

pub(super) fn mode(v: Option<&str>) -> Option<Mode> {
    match v { None | Some("" | "0") => None, Some("waits") => Some(Mode::Waits), Some(_) => Some(Mode::Kernels) }
}

/// The kernels of one command buffer, in order: query 0 is its start, query i + 1 the end of kernel i.
#[derive(Clone, Default, Debug)]
pub(super) struct Marks { pub labels: Vec<String> }

/// GPU ticks to seconds since `Totals::t0`, from one pair of readings.
#[derive(Clone, Copy, Debug)]
pub(super) struct Clock { pub tick: u64, pub at: f64, pub ns_per_tick: f64 }

impl Clock {
    pub fn secs(&self, tick: u64) -> f64 { self.at + (tick as f64 - self.tick as f64) * self.ns_per_tick * 1e-9 }
}

/// Everything between two waits: when the host submitted first, when it began to wait and when it went on, and the
/// timestamps of each command buffer in execution order.
pub(super) struct Window { pub submit: f64, pub wait: f64, pub seen: f64, pub stamps: Vec<(Marks, Vec<u64>)> }

#[derive(Default)]
struct Scope { waits: usize, host: f64, start: f64, gpu: f64, idle: f64, back: f64, blocked: f64, kernels: HashMap<String, Vec<f32>> }

pub(super) struct Totals { t0: Instant, scopes: Vec<(String, Scope)>, last_seen: Option<f64> }

impl Totals {
    pub fn new() -> Totals { Totals { t0: Instant::now(), scopes: Vec::new(), last_seen: None } }
    pub fn now(&self) -> f64 { self.t0.elapsed().as_secs_f64() }

    /// Book one wait under `scope`. Without a `clock` (no calibrated timestamps) only the GPU's own span is known.
    pub fn add(&mut self, scope: &str, w: &Window, clock: Option<Clock>, ns_per_tick: f64) {
        let i = self.scopes.iter().position(|s| s.0 == scope).unwrap_or_else(|| {
            self.scopes.push((scope.to_string(), Scope::default()));
            self.scopes.len() - 1
        });
        let s = &mut self.scopes[i].1;
        s.waits += 1;
        s.blocked += w.seen - w.wait;
        if let Some(l) = self.last_seen { s.host += (w.submit - l).max(0.0); }
        self.last_seen = Some(w.seen);
        let (mut first, mut last) = (None, None);
        for (m, t) in &w.stamps {
            let (Some(&a), Some(&b)) = (t.first(), t.last()) else { continue };
            // The GPU had nothing to do between the end of one command buffer and the start of the next.
            if let Some(l) = last { s.idle += a.saturating_sub(l) as f64 * ns_per_tick * 1e-9; }
            first.get_or_insert(a);
            last = Some(b);
            for (label, p) in m.labels.iter().zip(t.windows(2)) {
                s.kernels.entry(label.clone()).or_default().push((p[1].saturating_sub(p[0]) as f64 * ns_per_tick * 1e-3) as f32);
            }
        }
        if let (Some(a), Some(b)) = (first, last) {
            s.gpu += b.saturating_sub(a) as f64 * ns_per_tick * 1e-9;
            if let Some(c) = clock {
                s.start += (c.secs(a) - w.submit).max(0.0);
                s.back += (w.seen - c.secs(b)).max(0.0);
            }
        }
    }

    /// The tables. `ms` per wait: a written step is one wait of a "verify" and one of each "draft".
    pub fn report(&self) -> String {
        let mut o = String::from("vulkan prof, mean ms per wait\n");
        o += &format!("{:<24}{:>7}{:>12}{:>10}{:>10}{:>10}{:>10}{:>10}\n", "scope", "waits", "cpu before", "to start", "gpu", "gpu idle", "to cpu", "cpu waits");
        let ms = |v: f64, n: usize| 1e3 * v / n.max(1) as f64;
        for (name, s) in &self.scopes {
            o += &format!("{name:<24}{:>7}{:>12.3}{:>10.3}{:>10.3}{:>10.3}{:>10.3}{:>10.3}\n", s.waits, ms(s.host, s.waits), ms(s.start, s.waits),
                ms(s.gpu, s.waits), ms(s.idle, s.waits), ms(s.back, s.waits), ms(s.blocked, s.waits));
        }
        for (name, s) in self.scopes.iter().filter(|s| !s.1.kernels.is_empty()) {
            let all: f64 = s.kernels.values().flatten().map(|&v| f64::from(v)).sum();
            let mut rows: Vec<_> = s.kernels.iter().map(|(k, v)| (k, v.iter().map(|&x| f64::from(x)).sum::<f64>(), v)).collect();
            rows.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
            let n: usize = rows.iter().map(|r| r.2.len()).sum();
            o += &format!("\n{name}: {:.1} kernels and {:.3} ms a wait\n", n as f64 / s.waits as f64, all / 1e3 / s.waits as f64);
            o += &format!("{:<58}{:>8}{:>9}{:>7}{:>9}{:>9}{:>9}\n", "kernel", "a wait", "ms", "share", "p10 us", "p50 us", "p90 us");
            for (k, sum, v) in rows {
                let mut v = v.clone();
                v.sort_by(f32::total_cmp);
                let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
                o += &format!("{k:<58}{:>8.1}{:>9.3}{:>6.1}%{:>9.2}{:>9.2}{:>9.2}\n", v.len() as f64 / s.waits as f64, sum / 1e3 / s.waits as f64,
                    100.0 * sum / all.max(1e-9), at(0.1), at(0.5), at(0.9));
            }
        }
        o
    }
}

/// The timestamps of one command buffer, kept with it: a graph's are used again at each replay.
struct Stamped { pool: vk::QueryPool, marks: Marks, n: u32 }

pub(super) struct Prof {
    mode: Mode,
    totals: Totals,
    ns_per_tick: f64,
    calibrated: Option<ash::khr::calibrated_timestamps::Device>,
    /// What the next wait and the kernels recorded next belong to (`Backend::prof_scope`, `prof_section`).
    pub scope: String,
    pub section: &'static str,
    bufs: HashMap<vk::CommandBuffer, Stamped>,
    /// Submitted since the last wait, and when the first of them was.
    sent: Vec<vk::CommandBuffer>,
    submit: Option<f64>,
}

impl Prof {
    pub fn new(mode: Mode, ns_per_tick: f64, calibrated: Option<ash::khr::calibrated_timestamps::Device>) -> Prof {
        Prof { mode, totals: Totals::new(), ns_per_tick, calibrated, scope: "start".into(), section: "", bufs: HashMap::new(), sent: Vec::new(), submit: None }
    }

    fn stamp(dev: &ash::Device, cb: vk::CommandBuffer, b: &mut Stamped) {
        unsafe { dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, b.pool, b.n) };
        b.n += 1;
    }

    /// `cb` was just begun.
    pub fn begin(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) -> Result<(), vk::Result> {
        if !self.bufs.contains_key(&cb) {
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(QUERIES);
            let pool = unsafe { dev.create_query_pool(&info, None) }?;
            self.bufs.insert(cb, Stamped { pool, marks: Marks::default(), n: 0 });
        }
        let b = self.bufs.get_mut(&cb).unwrap();
        (b.marks, b.n) = (Marks::default(), 0);
        unsafe { dev.reset_query_pool(b.pool, 0, QUERIES) };
        Self::stamp(dev, cb, b);
        Ok(())
    }

    /// A kernel or a copy was just recorded into `cb`.
    pub fn kernel(&mut self, dev: &ash::Device, cb: vk::CommandBuffer, label: impl FnOnce(&str) -> String) {
        if self.mode == Mode::Waits { return; }
        let Some(b) = self.bufs.get_mut(&cb).filter(|b| b.n < QUERIES) else { return };
        b.marks.labels.push(label(self.section));
        Self::stamp(dev, cb, b);
    }

    /// `cb` is about to be ended.
    pub fn end(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        if self.mode == Mode::Waits && let Some(b) = self.bufs.get_mut(&cb) { Self::stamp(dev, cb, b); }
    }

    /// Whether `cb` was submitted since the last wait: its timestamps are not read yet, so it must not run again.
    pub fn pending(&self, cb: vk::CommandBuffer) -> bool { self.sent.contains(&cb) }

    pub fn now(&self) -> f64 { self.totals.now() }

    pub fn submitted(&mut self, at: f64, cbs: &[vk::CommandBuffer]) {
        self.submit.get_or_insert(at);
        self.sent.extend(cbs);
    }

    /// The host waited from `wait` until now for everything submitted.
    pub fn waited(&mut self, dev: &ash::Device, wait: f64) -> Result<(), vk::Result> {
        let seen = self.now();
        let clock = self.calibrated.as_ref().and_then(|c| {
            let info = [vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE)];
            let (a, r, b) = (self.now(), unsafe { c.get_calibrated_timestamps(&info) }, self.now());
            r.ok().map(|(t, _)| Clock { tick: t[0], at: (a + b) / 2.0, ns_per_tick: self.ns_per_tick })
        });
        let mut stamps = Vec::new();
        for cb in self.sent.drain(..) {
            let Some(b) = self.bufs.get(&cb) else { continue };
            let mut t = vec![0u64; b.n as usize];
            unsafe {
                dev.get_query_pool_results(b.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
                dev.reset_query_pool(b.pool, 0, QUERIES);
            }
            stamps.push((b.marks.clone(), t));
        }
        let submit = self.submit.take().unwrap_or(wait);
        self.totals.add(&self.scope, &Window { submit, wait, seen, stamps }, clock, self.ns_per_tick);
        Ok(())
    }

    /// The graph `cb` is about to be freed.
    pub fn forget(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        if let Some(b) = self.bufs.remove(&cb) { unsafe { dev.destroy_query_pool(b.pool, None) } }
    }

    pub fn finish(&mut self, dev: &ash::Device) -> String {
        for (_, b) in self.bufs.drain() { unsafe { dev.destroy_query_pool(b.pool, None) } }
        self.totals.report()
    }
}

/// A kernel's row in the table: its section of the layer, name, weight type and shape, and workgroups.
/// `pc` holds the push constants: the matrix kernels' shapes are read back from them.
pub(super) fn label(section: &str, name: &str, ty: &str, pc: &[u8], groups: [usize; 3]) -> String {
    let rd = |o: usize| pc.get(o..o + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
    let shape = match name {
        "gemv_q" => match rd(56) { 0 => format!(" {}x{}", rd(52), rd(60)), r2 => format!(" {}+{r2}x{}", rd(52), rd(60)) },
        "gemv_f" => format!(" {}x{}", rd(36), rd(32)),
        _ => String::new(),
    };
    let dot = |s: &str| if s.is_empty() { String::new() } else { format!("{s}: ") };
    let ty = if ty.is_empty() { String::new() } else { format!(" {ty}") };
    format!("{}{name}{ty}{shape} g{}", dot(section), groups.iter().product::<usize>())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marks(l: &[&str]) -> Marks { Marks { labels: l.iter().map(|s| s.to_string()).collect() } }

    #[test]
    fn the_variable_picks_the_mode() {
        assert_eq!(mode(None), None);
        assert_eq!(mode(Some("0")), None);
        assert_eq!(mode(Some("")), None);
        assert_eq!(mode(Some("waits")), Some(Mode::Waits));
        assert_eq!(mode(Some("1")), Some(Mode::Kernels));
    }

    #[test]
    fn a_window_splits_into_host_and_gpu_parts_that_add_up() {
        let mut t = Totals::new();
        // 10 ns a tick, tick 1000 at 1.0 s. Two command buffers: 100 to 300 us, then 350 to 400 us after that second.
        let clock = Clock { tick: 1000, at: 1.0, ns_per_tick: 10.0 };
        let us = |v: u64| 1000 + v * 100;
        let w = Window { submit: 1.00006, wait: 1.00008, seen: 1.00045, stamps: vec![
            (marks(&["a", "b"]), vec![us(100), us(150), us(300)]),
            (marks(&["a"]), vec![us(350), us(400)]),
        ] };
        t.add("verify 2", &w, Some(clock), 10.0);
        let s = &t.scopes[0].1;
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} is not {b}");
        near(s.start, 40e-6);
        near(s.gpu, 300e-6);
        near(s.idle, 50e-6);
        near(s.back, 50e-6);
        near(s.blocked, 370e-6);
        near(s.start + s.gpu + s.back, w.seen - w.submit);
        assert_eq!(s.kernels["a"], vec![50.0, 50.0]);
        assert_eq!(s.kernels["b"], vec![150.0]);
        assert_eq!(s.host, 0.0, "nothing came before the first window");
        t.add("verify 2", &Window { submit: 1.00065, wait: 1.0007, seen: 1.0008, stamps: vec![] }, None, 10.0);
        near(t.scopes[0].1.host, 200e-6);
    }

    #[test]
    fn the_report_sorts_kernels_by_time_and_gives_values_per_wait() {
        let mut t = Totals::new();
        for i in 0..4u64 {
            let w = Window { submit: i as f64, wait: i as f64, seen: i as f64 + 0.5, stamps: vec![(marks(&["small", "big", "small"]), vec![0, 100, 900, 1000])] };
            t.add("draft 1", &w, None, 10.0);
        }
        let r = t.report();
        let lines: Vec<&str> = r.lines().collect();
        let (big, small) = (lines.iter().position(|l| l.starts_with("big")).unwrap(), lines.iter().position(|l| l.starts_with("small")).unwrap());
        assert!(big < small, "{r}");
        assert!(r.contains("draft 1: 3.0 kernels and 0.010 ms a wait"), "{r}");
        assert!(lines[small].contains(" 2.0 "), "two calls a wait: {r}");
        assert!(lines[big].contains("80.0%"), "{r}");
    }

    #[test]
    fn labels_name_the_section_type_and_shape() {
        // gemv_q: rows at byte 52, rows2 at 56, cols at 60 (see gemv_q.comp).
        let mut pc = vec![0u8; 72];
        pc[52..56].copy_from_slice(&256u32.to_le_bytes());
        pc[56..60].copy_from_slice(&4u32.to_le_bytes());
        pc[60..64].copy_from_slice(&8192u32.to_le_bytes());
        assert_eq!(label("hc", "gemv_q", "Q8_0", &pc, [33, 1, 1]), "hc: gemv_q Q8_0 256+4x8192 g33");
        pc[56..60].fill(0);
        assert_eq!(label("", "gemv_q", "Q8_0", &pc, [32, 1, 1]), "gemv_q Q8_0 256x8192 g32");
        assert_eq!(label("moe", "moe_route", "", &[], [1, 1, 1]), "moe: moe_route g1");
    }

    /// `Prof` on real command buffers, one of them replayed: every wait reads as many stamps as were written, in order.
    /// Any Vulkan 1.2 device does, also a CPU one (`VK_DRIVER_FILES`), with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`.
    #[test]
    #[ignore = "requires a Vulkan device"]
    fn command_buffers_and_their_replays_are_stamped() {
        let entry = unsafe { ash::Entry::load() }.unwrap();
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.unwrap();
        let pd = unsafe { instance.enumerate_physical_devices() }.unwrap()[0];
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap();
        let cal = exts.iter().any(|e| e.extension_name_as_c_str() == Ok(ash::khr::calibrated_timestamps::NAME));
        let names = if cal { vec![ash::khr::calibrated_timestamps::NAME.as_ptr()] } else { vec![] };
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().host_query_reset(true);
        let prio = [1.0];
        let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&prio)];
        let dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_extension_names(&names).push_next(&mut f12), None) }.unwrap();
        let queue = unsafe { dev.get_device_queue(0, 0) };
        let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.unwrap();
        let cbs = unsafe { dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2)) }.unwrap();
        for mode in [Mode::Kernels, Mode::Waits] {
            let mut p = Prof::new(mode, props.limits.timestamp_period.into(), cal.then(|| ash::khr::calibrated_timestamps::Device::new(&instance, &dev)));
            let record = |p: &mut Prof, cb, kernels: usize| {
                unsafe { dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()) }.unwrap();
                p.begin(&dev, cb).unwrap();
                for i in 0..kernels { p.kernel(&dev, cb, |s| format!("{s}{i}")); }
                p.end(&dev, cb);
                unsafe { dev.end_command_buffer(cb) }.unwrap();
            };
            p.section = "k";
            record(&mut p, cbs[1], 3);
            for step in 0..3 {
                p.scope = "step".into();
                record(&mut p, cbs[0], 2);
                let at = p.now();
                unsafe { dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()) }.unwrap();
                p.submitted(at, &cbs);
                assert!(p.pending(cbs[1]), "step {step}");
                let wait = p.now();
                unsafe { dev.queue_wait_idle(queue) }.unwrap();
                p.waited(&dev, wait).unwrap();
                assert!(!p.pending(cbs[1]));
            }
            let s = &p.totals.scopes[0].1;
            assert_eq!((p.totals.scopes.len(), s.waits), (1, 3));
            let calls = |k: &str| s.kernels.get(k).map_or(0, Vec::len);
            let want = if mode == Mode::Kernels { [6, 6, 3] } else { [0, 0, 0] };
            assert_eq!([calls("k0"), calls("k1"), calls("k2")], want);
            assert!(s.gpu >= 0.0 && s.gpu < 1.0, "{} s of GPU time", s.gpu);
            eprint!("{}", p.finish(&dev));
        }
        unsafe { dev.destroy_command_pool(pool, None); dev.destroy_device(None); instance.destroy_instance(None); }
    }
}
