use crate::gpu::{BAR, BAR_COHERENT, Gpu, HOST, HOST_COHERENT, Mem, STORAGE};
use anyhow::{Context, ensure};
use ash::vk;
use std::time::{Duration, Instant};

const LINK: &[u8] = include_bytes!("link.spv");
const SPIN: &[u8] = include_bytes!("spin.spv");
const READ: &[u8] = include_bytes!("read.spv");
const PONG: &[u8] = include_bytes!("pong.spv");

/// How the engine creates every buffer (`Inner::buffer`).
fn engine_usage(g: &Gpu) -> vk::BufferUsageFlags {
    let cond = if g.cond.is_some() { vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT } else { vk::BufferUsageFlags::empty() };
    STORAGE | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | cond
}

fn at(v: &mut [f64], q: f64) -> f64 { v.sort_by(f64::total_cmp); v[((v.len() - 1) as f64 * q).round() as usize] }
fn median(v: &mut [f64]) -> f64 { at(v, 0.5) }
fn idle(ms: u64) { let t = Instant::now(); while t.elapsed() < Duration::from_millis(ms) { std::thread::sleep(Duration::from_micros(100)); } }

#[derive(Clone, Copy, PartialEq)]
enum Kind { None, Exec, Engine, Compute, Storage2, Buffer, StorageBuffer, Cond, CondLayers }
const KINDS: [(Kind, &str); 9] = [
    (Kind::None, "no barrier (wrong results are right here)"),
    (Kind::Exec, "wait only (may read old data)"),
    (Kind::Engine, "global, shader and transfer: the engine's"),
    (Kind::Compute, "global, shader only"),
    (Kind::Storage2, "global, storage only (synchronization2)"),
    (Kind::Buffer, "buffers, with the engine's usage flags"),
    (Kind::StorageBuffer, "buffers, storage usage only"),
    (Kind::Cond, "the engine's, conditional rendering on"),
    (Kind::CondLayers, "the same, begun again every 45 kernels"),
];

/// What one dependent kernel costs with each kind of barrier, and whether its results are right.
pub fn barrier(g: &Gpu) -> anyhow::Result<()> {
    const LINKS: u32 = 200;
    const RING: usize = 1 << 18;
    let (p, eng) = (g.pipeline(LINK, &[], 32)?, engine_usage(g));
    let words = 1usize << 16;
    let (zero, out) = (g.vram(4 * words, eng)?, g.host(4 * words, eng)?);
    let (full, plain) = ([g.vram(4 * words, eng)?, g.vram(4 * words, eng)?], [g.vram(4 * words, STORAGE)?, g.vram(4 * words, STORAGE)?]);
    // One random cycle through 1 MB, which fits the L2 cache.
    let (ring, up) = (g.vram(4 * RING, eng)?, g.host(4 * RING, eng)?);
    let mut order: Vec<u32> = (0..RING as u32).collect();
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    for i in (1..RING).rev() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; order.swap(i, (s % (i as u64 + 1)) as usize); }
    for i in 0..RING { unsafe { up.ptr.cast::<u32>().add(order[i] as usize).write(order[(i + 1) % RING]) }; }
    let pred = match g.mem(16, eng, BAR_COHERENT)? { Some(m) => { unsafe { m.ptr.write_bytes(0, 16) }; m } None => g.vram(16, eng)? };
    g.run(false, false, |cb| unsafe {
        g.stamp(cb, 0);
        g.dev.cmd_copy_buffer(cb, up.buf, ring.buf, &[vk::BufferCopy::default().size(4 * RING as u64)]);
        g.dev.cmd_fill_buffer(cb, zero.buf, 0, vk::WHOLE_SIZE, 0);
        g.dev.cmd_fill_buffer(cb, pred.buf, 0, vk::WHOLE_SIZE, 0);
        g.full(cb);
        g.stamp(cb, 1);
    })?;
    let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
    let (sw, sr) = (vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ);
    let put = |cb, k: Kind, d: &[Mem; 2]| unsafe {
        let global = |stages, src, dst| g.dev.cmd_pipeline_barrier(cb, stages, stages, vk::DependencyFlags::empty(), &[vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst)], &[], &[]);
        match k {
            Kind::None => {}
            Kind::Exec => g.dev.cmd_pipeline_barrier(cb, cs, cs, vk::DependencyFlags::empty(), &[], &[], &[]),
            Kind::Engine | Kind::Cond | Kind::CondLayers => {
                let (tr, tw) = (vk::AccessFlags::TRANSFER_READ, vk::AccessFlags::TRANSFER_WRITE);
                global(cs | vk::PipelineStageFlags::TRANSFER, sw | tw, sr | sw | tr | tw)
            }
            Kind::Compute => global(cs, sw, sr | sw),
            Kind::Storage2 => {
                let (c, w, r) = (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, vk::AccessFlags2::SHADER_STORAGE_READ);
                let m = [vk::MemoryBarrier2::default().src_stage_mask(c).src_access_mask(w).dst_stage_mask(c).dst_access_mask(r | w)];
                g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&m))
            }
            Kind::Buffer | Kind::StorageBuffer => {
                let b = d.each_ref().map(|m| vk::BufferMemoryBarrier::default().buffer(m.buf).size(vk::WHOLE_SIZE).src_access_mask(sw).dst_access_mask(sr | sw)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED));
                g.dev.cmd_pipeline_barrier(cb, cs, cs, vk::DependencyFlags::empty(), &[], &b, &[])
            }
        }
    };
    let begin = |cb| if let Some(c) = &g.cond { unsafe {
        let m = [vk::MemoryBarrier::default().src_access_mask(sw).dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT)];
        g.dev.cmd_pipeline_barrier(cb, cs, vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT, vk::DependencyFlags::empty(), &m, &[], &[]);
        (c.fp().cmd_begin_conditional_rendering_ext)(cb, &vk::ConditionalRenderingBeginInfoEXT::default().buffer(pred.buf).flags(vk::ConditionalRenderingFlagsEXT::INVERTED));
    } };
    let end = |cb| if let Some(c) = &g.cond { unsafe { (c.fp().cmd_end_conditional_rendering_ext)(cb) } };
    println!("{LINKS} kernels of 8 workgroups in a row, us each: median (10% to 90%), and wrong words of the last");
    for (title, n, steps) in [("2 KB written", 512u32, 0u32), ("256 KB written", words as u32, 0), ("2 KB written, 32 dependent loads in 1 MB", 512, 32)] {
        println!("{title}");
        for (k, name) in KINDS {
            let conds = matches!(k, Kind::Cond | Kind::CondLayers);
            if conds && g.cond.is_none() { continue; }
            let d = if k == Kind::StorageBuffer { &plain } else { &full };
            let mut us = vec![];
            let mut wrong = 0;
            for rep in 0..14 {
                let r = g.run(false, false, |cb| {
                    let link = |src: u64, dst: u64, steps| g.dispatch(cb, p, &[src, dst, ring.addr], &[n, steps, RING as u32 - 1], 8);
                    link(zero.addr, d[0].addr, 0);
                    g.full(cb);
                    if conds { begin(cb); }
                    g.stamp(cb, 0);
                    for i in 0..LINKS {
                        link(d[i as usize & 1].addr, d[(i as usize & 1) ^ 1].addr, steps);
                        put(cb, k, d);
                        if k == Kind::CondLayers && i % 45 == 44 { end(cb); begin(cb); }
                    }
                    g.stamp(cb, 1);
                    if conds { end(cb); }
                    g.full(cb);
                    link(d[LINKS as usize & 1].addr, out.addr, 0);
                    g.full(cb);
                })?;
                if rep >= 2 { us.push(r.gpu() * 1e6 / f64::from(LINKS)); }
                if !out.ptr.is_null() { wrong = (0..n as usize).filter(|&i| unsafe { out.ptr.cast::<u32>().add(i).read_volatile() } != LINKS + 2).count(); }
            }
            println!("  {name:<44}{:>7.2} ({:.2} to {:.2}){:>8} wrong", median(&mut us), at(&mut us, 0.1), at(&mut us, 0.9), wrong);
        }
    }
    Ok(())
}

/// The way of one submission: from the call to the first work, the work, and from its end to the CPU.
pub fn submit(g: &Gpu) -> anyhow::Result<()> {
    let (p, io) = (g.pipeline(SPIN, &[1, 32], 32)?, g.vram(4096, engine_usage(g))?);
    println!("us, medians of 40; the engine polls 300 us and then sleeps in the driver");
    if g.calibrated.is_none() { println!("no calibrated timestamps: \"to start\" and \"to CPU\" mean nothing here"); }
    println!("{:<34}{:>10}{:>10}{:>10}{:>10}", "", "to start", "GPU", "to CPU", "in all");
    for (work, n) in [("tiny kernel", 1u32), ("8 ms kernel", 150_000)] {
        for (sleep, how) in [(false, "polling"), (true, "sleeping")] {
            for gap in [0u64, 1, 5] {
                let mut v = [vec![], vec![], vec![], vec![]];
                for rep in 0..if n == 1 { 44 } else { 14 } {
                    if gap > 0 { idle(gap); }
                    let r = g.run(false, sleep, |cb| { g.stamp(cb, 0); g.dispatch(cb, p, &[io.addr], &[n], 1); g.stamp(cb, 1); })?;
                    if rep >= 4 { for (v, x) in v.iter_mut().zip([r.stamps[0] - r.submit, r.gpu(), r.seen - r.stamps[1], r.seen - r.submit]) { v.push(x * 1e6); } }
                }
                let [a, b, c, d] = v.each_mut().map(|v| median(v));
                println!("{:<34}{a:>10.1}{b:>10.1}{c:>10.1}{d:>10.1}", format!("{work}, {how}, {gap} ms idle"));
            }
        }
    }
    Ok(())
}

/// Copies `out.len()` bytes (a multiple of 64) from `p`, 16 bytes at a time with streaming loads, as `cpu_worker::read_wc`.
unsafe fn stream_read(p: *const u8, out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    for (i, c) in out.chunks_exact_mut(16).enumerate() {
        use std::arch::x86_64::*;
        #[target_feature(enable = "sse4.1")]
        unsafe fn one(p: *const u8, c: *mut u8) { unsafe { _mm_storeu_si128(c.cast(), _mm_stream_load_si128(p.cast())) } }
        unsafe { one(p.add(16 * i), c.as_mut_ptr()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
}

/// The handover to the CPU experts, with the request in the card's memory as today or in RAM that the CPU caches.
pub fn mailbox(g: &Gpu) -> anyhow::Result<()> {
    let p = g.pipeline(PONG, &[], 32)?;
    let result = g.host(16, engine_usage(g))?;
    println!("us a handover, medians of 300");
    println!("{:<52}{:>8}{:>10}{:>10}{:>10}", "request / answer in", "all", "CPU waits", "CPU reads", "writes");
    let modes = [(BAR_COHERENT, BAR_COHERENT, "card / card (the engine today)"), (HOST_COHERENT, BAR_COHERENT, "cached RAM, coherent / card"),
        (HOST, BAR_COHERENT, "cached RAM / card"), (HOST_COHERENT, HOST_COHERENT, "cached RAM, coherent / the same")];
    for words in [2048u32, 16] {
        for (a, b, name) in modes {
            let bytes = 4 * (32 + 2048);
            let (Some(req), Some(ans)) = (g.mem(bytes, engine_usage(g), a)?, g.mem(bytes, engine_usage(g), b)?) else { println!("{name:<52} no such memory"); continue };
            unsafe { req.ptr.write_bytes(0, bytes); ans.ptr.write_bytes(0, bytes); result.ptr.write_bytes(0, 16); }
            const ROUNDS: u32 = 300;
            let mut v = [vec![], vec![], vec![], vec![]];
            let mut wrong = 0;
            let mut buf = vec![0u8; (4 * words as usize).next_multiple_of(64)];
            let r = g.run_with(false, false, |cb| { g.full(cb); g.stamp(cb, 0); g.dispatch(cb, p, &[req.addr, ans.addr, result.addr], &[ROUNDS, words], 1); g.stamp(cb, 1); g.full(cb); }, || {
                let (q, a) = (req.ptr.cast::<u32>(), ans.ptr.cast::<u32>());
                let mut last = Instant::now();
                for r in 1..=ROUNDS {
                    let t0 = Instant::now();
                    while unsafe { q.read_volatile() } != r {
                        std::hint::spin_loop();
                        ensure!(t0.elapsed() < Duration::from_millis(500), "the CPU did not see request {r}");
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    let t1 = Instant::now();
                    unsafe { stream_read(q.add(32).cast(), &mut buf) };
                    let t2 = Instant::now();
                    wrong += (0..words as usize).step_by(97).filter(|&i| u32::from_le_bytes(buf[4 * i..4 * i + 4].try_into().unwrap()) != r + i as u32).count();
                    let t3 = Instant::now();
                    for i in 0..words { unsafe { a.add(32 + i as usize).write_volatile(3 * r + i) }; }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    unsafe { a.write_volatile(r) };
                    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                    let t4 = Instant::now();
                    for (v, x) in v.iter_mut().zip([t4 - last, t1 - t0, t2 - t1, t4 - t3]) { v.push(x.as_secs_f64() * 1e6); }
                    last = t4;
                }
                Ok(())
            });
            let (done, bad) = unsafe { (result.ptr.cast::<u32>().read_volatile(), result.ptr.cast::<u32>().add(1).read_volatile()) };
            let name = format!("{name}, {} bytes", 4 * words);
            match r {
                Ok(_) if done == ROUNDS => { let [a, b, c, d] = v.each_mut().map(|v| median(v)); println!("{name:<52}{a:>8.1}{b:>10.1}{c:>10.1}{d:>10.1}{}", if wrong + bad as usize > 0 { format!("  {wrong} and {bad} WRONG words") } else { String::new() }) }
                Ok(_) => println!("{name:<52} the card did not see answer {}", done + 1),
                Err(e) => println!("{name:<52} {e:#}"),
            }
        }
    }
    Ok(())
}

/// The core clock a short piece of work gets, from a chain of multiply-adds that take 5 cycles each.
pub fn clock(g: &Gpu) -> anyhow::Result<()> {
    let (p, io) = (g.pipeline(SPIN, &[1, 32], 32)?, g.vram(4096, engine_usage(g))?);
    let ghz = |n: u32, groups: u32, gap: u64, reps: usize| -> anyhow::Result<Vec<f64>> {
        (0..reps).map(|_| {
            if gap > 0 { idle(gap); }
            let r = g.run(false, false, |cb| { g.stamp(cb, 0); g.dispatch(cb, p, &[io.addr], &[n], groups); g.stamp(cb, 1); })?;
            Ok(f64::from(n) * 160.0 / r.gpu() / 1e9)
        }).collect()
    };
    println!("GHz, about: loop overhead makes it read a little low");
    for (what, groups) in [("one wave", 1u32), ("16 waves on every SIMD", 2048)] {
        for gap in [0, 1, 3, 10] {
            let mut v = ghz(6000, groups, gap, 40)?;
            println!("{:<56}{:>6.2} ({:.2} to {:.2})", format!("0.3 ms of {what}, {gap} ms idle before each"), median(&mut v[8..]), at(&mut v[8..], 0.1), at(&mut v[8..], 0.9));
        }
    }
    let v = ghz(170_000, 1, 0, 60)?;
    println!("one wave, 9 ms again and again, as writing does: first {:.2} {:.2} {:.2}, last 20 {:.2}", v[0], v[1], v[2], median(&mut v[40..].to_vec()));
    Ok(())
}

/// How many workgroups of 256 run at once with so much shared memory: 64 KB a compute unit, or 128 KB a pair of them.
pub fn lds(g: &Gpu) -> anyhow::Result<()> {
    let io = g.vram(4096, engine_usage(g))?;
    println!("{:>12}{:>24}", "bytes", "workgroups at once");
    for kb in [0u32, 8, 16, 20, 24, 32, 40] {
        if kb > 32 && !g.amd { continue; }
        let p = g.pipeline(SPIN, &[(kb * 256).max(1), 256], 32)?;
        let time = |groups| -> anyhow::Result<f64> {
            let mut v = (0..9).map(|_| Ok(g.run(false, false, |cb| { g.stamp(cb, 0); g.dispatch(cb, p, &[io.addr], &[2000], groups); g.stamp(cb, 1); })?.gpu())).collect::<anyhow::Result<Vec<_>>>()?;
            Ok(median(&mut v[2..]))
        };
        time(2048)?;  // the clock goes up
        let (all, one) = (time(2048)?, time(1)?);
        println!("{:>12}{:>24.0}", kb * 1024, 2048.0 * one / all);
    }
    Ok(())
}

/// Read rates from the L2 cache, the Infinity Cache and the card's memory, by load width and wave size.
pub fn read(g: &Gpu) -> anyhow::Result<()> {
    let bytes = if g.amd { 512usize << 20 } else { 64 << 20 };
    let (src, sink) = (g.vram(bytes, engine_usage(g))?, g.vram(64, engine_usage(g))?);
    println!("GB/s, medians of 7");
    for (wide, load) in [(1u32, "16 bytes a load"), (0, "4 bytes a load")] {
        for lanes in [32, 64] {
            let p = g.pipeline(READ, &[wide], lanes)?;
            let mut line = format!("{load}, wave{lanes}:");
            for (mb, passes, name) in [(4usize, 256u32, "L2"), (32, 32, "Infinity Cache"), (bytes >> 20, 2, "memory")] {
                let count = (mb << 20) / 16;
                let mut v = (0..9).map(|_| Ok(g.run(false, false, |cb| { g.stamp(cb, 0); g.dispatch(cb, p, &[src.addr, src.addr, sink.addr], &[count as u32, passes], 1024.min(count as u32 / 1024)); g.stamp(cb, 1); })?.gpu())).collect::<anyhow::Result<Vec<_>>>()?;
                line += &format!("  {name} {:.0}", (mb << 20) as f64 * f64::from(passes) / median(&mut v[2..]) / 1e9);
            }
            println!("{line}");
        }
    }
    Ok(())
}

/// Copies without filling the CPU's caches.
unsafe fn copy_nt(src: *const u8, dst: *mut u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        #[target_feature(enable = "avx")]
        unsafe fn go(src: *const u8, dst: *mut u8, bytes: usize) {
            for i in (0..bytes).step_by(32) { unsafe { _mm256_stream_si256(dst.add(i).cast(), _mm256_loadu_si256(src.add(i).cast())) }; }
            _mm_sfence();
        }
        if std::arch::is_x86_feature_detected!("avx") { return unsafe { go(src, dst, bytes) }; }
    }
    unsafe { std::ptr::copy_nonoverlapping(src, dst, bytes) }
}

const PART: usize = 64 << 20;
fn bytes(n: usize) -> Vec<u8> { (0..n).map(|i| (i ^ i >> 13) as u8).collect() }

/// GB/s of the copy engine (without one, of the queue).
fn copy(g: &Gpu, from: vk::Buffer, to: vk::Buffer, bytes: usize) -> anyhow::Result<f64> {
    let mut v = (0..7).map(|_| Ok(g.run(g.transfer.is_some(), false, |cb| unsafe {
        g.stamp(cb, 0);
        g.dev.cmd_copy_buffer(cb, from, to, &[vk::BufferCopy::default().size(bytes as u64)]);
        g.stamp(cb, 1);
    })?.gpu())).collect::<anyhow::Result<Vec<_>>>()?;
    Ok(bytes as f64 / median(&mut v[2..]) / 1e9)
}

/// How fast the CPU fills staging memory or the card's own, and how fast the copy engine reads.
pub fn upload(g: &Gpu) -> anyhow::Result<()> {
    let eng = engine_usage(g);
    let src = bytes(4 * PART);
    let staging = g.host(PART, eng)?;
    let bar = g.mem(PART, eng, BAR)?;
    for (dst, name) in [(Some(&staging), "RAM for the copy engine"), (bar.as_ref(), "the card's memory")] {
        let Some(dst) = dst.filter(|d| !d.ptr.is_null()) else { println!("{name}: not mapped"); continue };
        for nt in [false, true] {
            let mut line = format!("CPU writes to {name}, {}:", if nt { "streaming stores" } else { "memcpy" });
            for threads in [1usize, 2, 4, 8] {
                let to = dst.ptr as usize;
                let t = Instant::now();
                for _ in 0..2 { for part in src.chunks_exact(PART) { std::thread::scope(|s| for (i, c) in part.chunks_exact(PART / threads).enumerate() {
                    s.spawn(move || unsafe {
                        let d = (to + i * (PART / threads)) as *mut u8;
                        if nt { copy_nt(c.as_ptr(), d, c.len()) } else { std::ptr::copy_nonoverlapping(c.as_ptr(), d, c.len()) }
                    });
                }); } }
                line += &format!("  {threads} threads {:.1}", 8.0 * PART as f64 / t.elapsed().as_secs_f64() / 1e9);
            }
            println!("{line} GB/s");
        }
    }
    let vram = g.vram(PART, eng)?;
    println!("the copy engine reads staging memory at {:.1} GB/s", copy(g, staging.buf, vram.buf, PART)?);
    Ok(())
}

/// Whether the copy engine can read the pages of a mapped file, with no copy by the CPU. The import is a call into the
/// kernel that nothing can stop from outside, so this one runs only when it is named, and starts with 64 KB.
pub fn filepages(g: &Gpu) -> anyhow::Result<()> {
    let eng = engine_usage(g);
    let src = bytes(PART);
    let (vram, back) = (g.vram(PART, eng)?, g.host(PART, eng)?);
    let Some(ext) = &g.import else { println!("this driver cannot import host memory"); return Ok(()) };
    let path = std::env::temp_dir().join(format!("rdna4-probe-{}.bin", std::process::id()));
    std::fs::write(&path, &src[..PART])?;
    let r = (|| -> anyhow::Result<()> {
        let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&path)?) }?;
        ensure!(map.iter().step_by(4096).map(|&b| u64::from(b)).sum::<u64>() > 0, "an empty file");
        for bytes in [64usize << 10, 1 << 20, 8 << 20, PART] {
            println!("importing {} KB of a mapped file", bytes >> 10);
            let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
            let t = Instant::now();
            let mut props = vk::MemoryHostPointerPropertiesEXT::default();
            unsafe { (ext.fp().get_memory_host_pointer_properties_ext)(g.dev.handle(), kind, map.as_ptr().cast(), &mut props) }.result().context("the driver refuses a mapped file")?;
            let mut xi = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let buf = unsafe { g.dev.create_buffer(&vk::BufferCreateInfo::default().size(bytes as u64).usage(vk::BufferUsageFlags::TRANSFER_SRC).push_next(&mut xi), None) }?;
            let req = unsafe { g.dev.get_buffer_memory_requirements(buf) };
            let types = req.memory_type_bits & props.memory_type_bits;
            ensure!(types != 0, "no memory type for a mapped file");
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(kind).host_pointer(map.as_ptr() as *mut _);
            let m = unsafe { g.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(bytes as u64).memory_type_index(types.trailing_zeros()).push_next(&mut imp), None) }.context("the driver refuses to import a mapped file")?;
            unsafe { g.dev.bind_buffer_memory(buf, m, 0) }?;
            let took = t.elapsed();
            let rate = copy(g, buf, vram.buf, bytes)?;
            copy(g, vram.buf, back.buf, bytes)?;
            let same = !back.ptr.is_null() && unsafe { std::slice::from_raw_parts(back.ptr, bytes) } == &src[..bytes];
            let t = Instant::now();
            unsafe { g.dev.destroy_buffer(buf, None); g.dev.free_memory(m, None); }
            println!("  {} KB: import {:.0} us, the copy engine reads it at {rate:.1} GB/s, free {:.0} us, {}", bytes >> 10, took.as_secs_f64() * 1e6, t.elapsed().as_secs_f64() * 1e6,
                if same { "the same bytes" } else { "WRONG bytes" });
        }
        Ok(())
    })();
    let _ = std::fs::remove_file(&path);
    if let Err(e) = r { println!("a mapped file: {e:#}"); }
    Ok(())
}
