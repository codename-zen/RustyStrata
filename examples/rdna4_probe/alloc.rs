//! Why the driver refuses memory while RAM is free (`rdna4_probe alloc`): is it the card or the commit?
//!
//! A stand-in for the server, without a model: as much memory of the card as it holds, then chats whose caches in RAM
//! grow (20 buffers of 9, 34 and 43 MB) with one 22 MB buffer on the card each. Three rounds:
//!   server      the card as full as with the server
//!   less card   2.5 GB less of the card, and as much commit taken by untouched memory: the same commit
//!   more commit the card as full as in the first, with 4 GB more commit: the page file is made larger before each
//!               chat, as Windows takes that back within seconds
//! At a refusal it prints this program's budgets, and tries again after one thing at a time: nothing, a wait, a larger
//! page file, 256 MB less on the card. What makes the driver give is the cause.
use crate::gpu::{Gpu, HOST, VRAM};
use anyhow::ensure;
use ash::vk;
use rustystrata::memory::{available_ram, commit, extend_commit};
use std::time::{Duration, Instant};

const MB: usize = 1 << 20;
/// What the server holds on the card at 6900 MB of experts and 256K, after its first long chat.
const SERVER: usize = 10_900;
const LESS: usize = 2_500;
/// The probe stops before this much RAM or commit would be left.
const KEEP_RAM: u64 = 3 << 30;
const KEEP_COMMIT: u64 = 500 << 20;
const ROUND: Duration = Duration::from_secs(15);
const ALL: Duration = Duration::from_secs(75);

/// What ended a refusal, in the order it is tried.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cure { Again, Wait, PageFile, Card, None }

#[derive(Default, Debug)]
pub struct Round { pub allocations: usize, pub cures: Vec<Cure> }

/// What the three rounds say: `server`, `less card`, `more commit`.
pub fn verdict(r: &[Round; 3]) -> &'static str {
    let fails = r.each_ref().map(|r| !r.cures.is_empty());
    let by = |c: Cure| r.iter().flat_map(|r| &r.cures).filter(|&&x| x == c).count();
    match fails {
        [false, false, false] => "nothing was refused: run it again while the card is busier, or with --vram 11400",
        [_, false, true] if by(Cure::PageFile) == 0 => "THE CARD: refusals need a full card, and more commit does not help",
        [true, false, false] if by(Cure::Card) > by(Cure::PageFile) => "THE CARD, likely: only a full card is refused, and freeing some of it helped",
        [_, true, false] => "THE COMMIT: refusals follow the commit and not the card, and a larger page file ends them",
        [true, false, false] if by(Cure::PageFile) > by(Cure::Card) => "THE COMMIT, likely: a larger page file helped",
        _ => "open: see which cure worked at each refusal",
    }
}

struct Block { buf: vk::Buffer, mem: vk::DeviceMemory }

struct Probe<'a> { g: &'a Gpu, room: usize, start: Instant, card: Vec<Block>, round: Round }

impl Probe<'_> {
    fn try_alloc(&self, bytes: usize, kind: u32) -> Result<Block, vk::Result> {
        let (d, usage) = (&self.g.dev, crate::gpu::STORAGE | vk::BufferUsageFlags::TRANSFER_DST);
        let buf = unsafe { d.create_buffer(&vk::BufferCreateInfo::default().size(bytes as u64).usage(usage), None) }?;
        let free = |e| { unsafe { d.destroy_buffer(buf, None) }; e };
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let ty = self.g.memory_type(kind, req.memory_type_bits).ok_or_else(|| free(vk::Result::ERROR_FEATURE_NOT_PRESENT))?;
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags), None) }.map_err(free)?;
        let b = Block { buf, mem };
        let touch = || -> Result<(), vk::Result> {
            unsafe { d.bind_buffer_memory(buf, mem, 0) }?;
            if kind == HOST {
                let p = unsafe { d.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?.cast::<u8>();
                unsafe { p.write_bytes(1, bytes) };
            }
            Ok(())
        };
        match touch() { Ok(()) => Ok(b), Err(e) => { self.free(b); Err(e) } }
    }

    fn free(&self, b: Block) { unsafe { self.g.dev.destroy_buffer(b.buf, None); self.g.dev.free_memory(b.mem, None) } }

    /// The next allocation keeps the limits: RAM, commit and time.
    fn safe(&self, bytes: usize) -> anyhow::Result<()> {
        ensure!(self.start.elapsed() < ALL, "out of time");
        ensure!(available_ram().is_none_or(|a| a > KEEP_RAM + bytes as u64), "stopped: under 3 GB of RAM would be left");
        // An extended page file is no danger, a full one is.
        ensure!(commit().is_none_or(|(u, l)| u + bytes as u64 + KEEP_COMMIT < l) || extend_commit(bytes + KEEP_COMMIT as usize), "stopped: the commit is full");
        Ok(())
    }

    fn alloc(&mut self, bytes: usize, kind: u32) -> anyhow::Result<Block> {
        self.safe(bytes)?;
        self.round.allocations += 1;
        let e = match self.try_alloc(bytes, kind) { Ok(b) => return Ok(b), Err(e) => e };
        ensure!(matches!(e, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY), "{e}");
        println!("  refused: {} MB {} ({e}); {}", bytes / MB, if kind == HOST { "in RAM" } else { "on the card" }, state(self.g));
        let mut cure = Cure::None;
        let mut got = None;
        for (c, tries) in [(Cure::Again, 3), (Cure::Wait, 5), (Cure::PageFile, 1), (Cure::Card, 4)] {
            for _ in 0..tries {
                match c {
                    Cure::Wait => std::thread::sleep(Duration::from_millis(100)),
                    Cure::PageFile => { let (u, l) = commit().unwrap_or((0, 0)); println!("    page file larger: {}", extend_commit((l - u) as usize + 1024 * MB)); }
                    // The last blocks are the 256 MB ones.
                    Cure::Card => if let Some(b) = self.card.pop() { self.free(b) },
                    _ => {}
                }
                got = self.try_alloc(bytes, kind).ok();
                if got.is_some() { cure = c; break }
            }
            if got.is_some() { break }
        }
        println!("    given after: {cure:?}; {}", state(self.g));
        self.round.cures.push(cure);
        got.ok_or_else(|| anyhow::anyhow!("still refused with 1 GB less on the card"))
    }

    /// One pass over the memory of the card, so that Windows sees it in use.
    fn touch(&self) -> anyhow::Result<()> {
        self.g.run(false, true, |cb| {
            self.g.stamp(cb, 0);
            for b in &self.card { unsafe { self.g.dev.cmd_fill_buffer(cb, b.buf, 0, vk::WHOLE_SIZE, 1) } }
            self.g.full(cb);
            self.g.stamp(cb, 1);
        }).map(|_| ())
    }

    /// Make the commit limit `room` higher than now, for a few seconds.
    fn more_commit(&self) {
        if self.room > 0 && let Some((u, l)) = commit() { extend_commit((l - u) as usize + self.room); }
    }

    fn chats(&mut self, card_mb: usize) -> anyhow::Result<()> {
        self.more_commit();
        // 1 GB blocks, and the last 2 GB in blocks of 256 MB to give back.
        let mut left = card_mb;
        while left > 0 {
            let n = if left >= 3072 { 1024 } else { left.min(256) };
            let b = self.alloc(n * MB, VRAM)?;
            self.card.push(b);
            left -= n;
        }
        self.touch()?;
        println!("  {} MB on the card; {}", card_mb, state(self.g));
        let (t, mut n) = (Instant::now(), 0);
        while t.elapsed() < ROUND && self.start.elapsed() < ALL && self.round.cures.len() < 3 {
            self.more_commit();
            let mut caches: Vec<Block> = vec![];
            for rows in [16_384usize, 65_536, 81_920] {
                for i in 0..20 {
                    let b = self.alloc(rows * 544, HOST)?;
                    if caches.len() < 20 { caches.push(b); } else { let old = std::mem::replace(&mut caches[i], b); self.free(old); }
                }
                let b = self.alloc(22 * MB, VRAM)?;
                self.touch()?;
                self.free(b);
            }
            for b in caches { self.free(b); }
            n += 1;
        }
        println!("  {n} chats, {} allocations, {} refused", self.round.allocations, self.round.cures.len());
        Ok(())
    }
}

/// The figures the driver may decide by.
fn state(g: &Gpu) -> String {
    let (u, l) = commit().unwrap_or((0, 0));
    format!("{}commit {} of {} MB, {} MB of RAM available", g.budgets(), u >> 20, l >> 20, available_ram().unwrap_or(0) >> 20)
}

pub fn alloc(g: &Gpu) -> anyhow::Result<()> {
    ensure!(std::net::TcpStream::connect_timeout(&([127, 0, 0, 1], 8080).into(), Duration::from_millis(300)).is_err(), "a server listens on port 8080: stop it first");
    let arg = std::env::args().skip_while(|a| a != "--vram").nth(1).map(|v| v.parse::<usize>()).transpose()?;
    let vram = arg.unwrap_or(SERVER);
    ensure!((256..=11_500).contains(&vram), "--vram takes 256 to 11500 MB");
    // Whatever hangs, the program and with it all its memory are gone after this.
    std::thread::spawn(|| { std::thread::sleep(ALL + Duration::from_secs(15)); println!("stopped by the watchdog"); std::process::exit(4) });
    let start = Instant::now();
    println!("before: {}", state(g));
    let less = LESS.min(vram / 2);
    let mut rounds: [Round; 3] = Default::default();
    for (i, (name, card, hog, room)) in [("server", vram, 0, 0), ("less card, same commit", vram - less, less, 0), ("same card, more commit", vram, 0, 4096)].into_iter().enumerate() {
        println!("\n-- {name}");
        let mut p = Probe { g, room: room * MB, start, card: vec![], round: Round::default() };
        // Untouched memory: it takes commit, no RAM.
        let hogged = if hog > 0 { p.safe(hog * MB)?; Some(Commit::new(hog * MB)) } else { None };
        if let Err(e) = p.chats(card) { println!("  {e:#}"); }
        let _ = unsafe { g.dev.device_wait_idle() };
        for b in std::mem::take(&mut p.card) { p.free(b); }
        rounds[i] = p.round;
        drop(hogged);
        std::thread::sleep(Duration::from_secs(1));
    }
    println!("\nverdict: {}", verdict(&rounds));
    println!("after: {}", state(g));
    Ok(())
}

/// Committed memory that nothing touches: a zeroed allocation of this size comes straight from the system.
struct Commit(#[allow(dead_code)] Vec<u8>);
impl Commit { fn new(bytes: usize) -> Commit { Commit(vec![0u8; bytes]) } }

#[cfg(test)]
mod tests {
    use super::{Cure::*, Round, verdict, Cure};

    #[test]
    fn verdicts() {
        let r = |c: &[Cure]| Round { allocations: 9, cures: c.to_vec() };
        let of = |a: &[Cure], b: &[Cure], c: &[Cure]| verdict(&[r(a), r(b), r(c)]).split(':').next().unwrap().to_string();
        assert_eq!(of(&[], &[], &[]), "nothing was refused");
        assert_eq!(of(&[Card], &[], &[Card, Wait]), "THE CARD");
        assert_eq!(of(&[Card], &[], &[]), "THE CARD, likely");
        assert_eq!(of(&[PageFile], &[PageFile], &[]), "THE COMMIT");
        assert_eq!(of(&[PageFile], &[], &[]), "THE COMMIT, likely");
        assert_eq!(of(&[Wait], &[], &[]), "open");
        assert_eq!(of(&[Card], &[Card], &[Card]), "open");
    }
}
