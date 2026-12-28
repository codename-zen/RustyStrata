//! Small measurements of an AMD RDNA 4 card through Vulkan, for the open questions in `docs/RDNA4.md`.
//!
//! `cargo run --release --example rdna4_probe -- [barrier|submit|mailbox|clock|lds|read|upload|filepages|alloc ...] [--graphics] [--normal]`
//!
//! Without a name all but `filepages` and `alloc` run, in about a minute. They need 0.9 GB of the card and 0.4 GB of RAM, and no other
//! program should use the card. `--graphics` takes the graphics queue instead of the compute one, `--normal` the
//! normal priority instead of low. `alloc` fills the card as the server does and takes up to 1 GB of RAM (see its file).
//! Every dispatch is short and every wait ends, so a wrong result cannot hang the PC.
//! The shaders: `glslc --target-env=vulkan1.3 -O -o x.spv x.comp`.
mod alloc;
mod gpu;
mod probes;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |f: &str| args.iter().any(|a| a == f);
    let g = gpu::Gpu::new(flag("--graphics"), !flag("--normal"))?;
    let all: [(&str, fn(&gpu::Gpu) -> anyhow::Result<()>); 9] = [("barrier", probes::barrier), ("submit", probes::submit), ("mailbox", probes::mailbox),
        ("clock", probes::clock), ("lds", probes::lds), ("read", probes::read), ("upload", probes::upload), ("filepages", probes::filepages), ("alloc", alloc::alloc)];
    let named = all.iter().any(|(n, _)| flag(n));
    for (n, f) in all.iter().filter(|(n, _)| if named { flag(n) } else { !matches!(*n, "filepages" | "alloc") }) {
        println!("\n== {n}");
        let t = std::time::Instant::now();
        if let Err(e) = f(&g) { println!("{n}: {e:#}"); }
        println!("({:.1} s)", t.elapsed().as_secs_f64());
    }
    Ok(())
}
