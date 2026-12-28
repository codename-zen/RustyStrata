//! Parked states on the disk (`--cache-disk-path`): what `cache_ram` cannot hold goes into one file a state, and back
//! from there into the model's buffers, `PIECE` bytes at a time.
//!
//! A file belongs to the model that wrote it: which buffers it holds, where, and their checksums are only known in RAM.
//! So a file of another run, model or setting is never read, and only `sweep` opens a file it finds.
use super::{Blob, GpuModel, Parked, PartCopy};
use crate::backend::{Backend, Buf};
use anyhow::{ensure, Context};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

const PIECE: usize = 16 << 20;
const PAGE: usize = 4096;
const MAGIC: &[u8; 16] = b"STRATA PARKED 1\n";
const NAME: (&str, &str) = ("strata-parked-", ".kv");

/// The folder and the most bytes its files may take.
pub(super) struct Disk { dir: PathBuf, cap: u64 }

/// A buffer to copy: its first bytes on the device, or in RAM.
pub(super) enum Src<'a> { Gpu(&'a dyn Backend, &'a Buf, usize), Ram(&'a [u8]) }

impl Src<'_> {
    fn len(&self) -> usize { match self { Src::Gpu(_, _, n) => *n, Src::Ram(v) => v.len() } }
    fn read(&self, at: usize, to: &mut [u8]) -> anyhow::Result<()> {
        match self {
            Src::Gpu(g, b, _) => g.dtoh(b, at, to)?,
            Src::Ram(v) => to.copy_from_slice(&v[at..at + to.len()]),
        }
        Ok(())
    }
    pub(super) fn to_ram(&self) -> anyhow::Result<Vec<u8>> {
        let mut v = vec![0; self.len()];
        self.read(0, &mut v)?;
        Ok(v)
    }
}

/// `PartCopy` before the copy.
pub(super) struct Part<'a> { pub ple_prev: [i64; 2], pub slot: Vec<Src<'a>>, pub kv: Vec<Src<'a>> }

impl Part<'_> {
    pub(super) fn bytes(&self) -> usize { self.slot.iter().chain(&self.kv).map(Src::len).sum() }
}

/// Reads and writes past the page cache need whole pages at page addresses.
#[derive(Clone, Copy)]
#[repr(C, align(4096))]
struct Page([u64; PAGE / 8]);

/// A buffer for the pieces of copies of `longest` bytes. No memory is an error here, not the end of the server.
fn pages(longest: usize) -> anyhow::Result<Vec<Page>> {
    let (n, mut v) = (longest.min(PIECE).div_ceil(PAGE), vec![]);
    v.try_reserve_exact(n).context("no memory for the copy")?;
    v.resize(n, Page([0; PAGE / 8]));
    Ok(v)
}

fn bytes(p: &mut [Page]) -> &mut [u8] {
    // SAFETY: a `Page` is 4096 initialized bytes without padding, and every bit pattern is one.
    unsafe { std::slice::from_raw_parts_mut(p.as_mut_ptr().cast(), size_of_val(p)) }
}

const SUM: [u64; 4] = [1, 2, 3, 4];

/// Continue a checksum. Each step maps the sum one to one, so a changed word always changes it.
fn sum(mut h: [u64; 4], p: &[Page]) -> [u64; 4] {
    for w in p.iter().flat_map(|p| p.0.chunks_exact(4)) {
        for i in 0..4 { h[i] = (h[i] ^ w[i]).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29); }
    }
    h
}

/// The bytes of a file whose buffers have these lengths: each starts on a page, after the page of the header.
fn file_bytes(lens: impl Iterator<Item = usize>) -> u64 { (PAGE + lens.map(|n| n.next_multiple_of(PAGE)).sum::<usize>()) as u64 }

fn parts_bytes(parts: &[Part]) -> u64 { file_bytes(parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Src::len)) }

/// A new file with its header and room for `size` bytes. It is gone when it is closed, however the process ends, and
/// no other program can open it: on Windows by its flags, elsewhere because it has no name anymore.
fn create(dir: &Path, size: u64) -> io::Result<File> {
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let t = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
    let path = dir.join(format!("{}{:x}-{t:x}-{:x}{}", NAME.0, std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed), NAME.1));
    let mut o = OpenOptions::new();
    o.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // GENERIC_READ | GENERIC_WRITE | DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_DELETE_ON_CLOSE. Past the page cache,
        // or the pages of a long chat would push the model's out of RAM.
        o.access_mode(0xC001_0000).share_mode(0).custom_flags(0x2400_0000);
    }
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    let mut f = o.open(&path)?;
    if cfg!(unix) { std::fs::remove_file(&path)?; }
    let mut head = [Page([0; PAGE / 8])];
    bytes(&mut head)[..MAGIC.len()].copy_from_slice(MAGIC);
    f.write_all(bytes(&mut head))?;
    // On the drive before the rest, for `sweep` after a power cut.
    f.sync_all()?;
    f.set_len(size)?;
    Ok(f)
}

/// Delete the files that servers left behind in `dir` when the PC went down, and return how many: those with our name
/// and header that no running server holds.
fn sweep(dir: &Path) -> io::Result<usize> {
    let mut n = 0;
    for e in std::fs::read_dir(dir)?.flatten() {
        let name = e.file_name();
        let id = name.to_str().and_then(|s| s.strip_prefix(NAME.0)?.strip_suffix(NAME.1));
        let ours = id.is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b == b'-' || b.is_ascii_hexdigit()));
        if !ours || !e.file_type().is_ok_and(|t| t.is_file()) { continue }
        let mut o = OpenOptions::new();
        o.read(true);
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut o, 0);
        let mut head = [0; MAGIC.len()];
        let read = o.open(e.path()).and_then(|mut f| f.read_exact(&mut head));
        if read.is_ok() && head == *MAGIC && std::fs::remove_file(e.path()).is_ok() { n += 1; }
    }
    Ok(n)
}

/// Write `parts` to a new file in `dir`. Also returns the time the drive took of it.
fn write(dir: &Path, parts: &[Part]) -> anyhow::Result<(File, Vec<PartCopy>, Duration)> {
    let longest = parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Src::len).max().unwrap_or(0);
    let (mut buf, mut f, mut at, mut drive) = (pages(longest)?, create(dir, parts_bytes(parts))?, PAGE as u64, Duration::ZERO);
    let mut copy = |s: &Src| -> anyhow::Result<Blob> {
        let (start, len, mut h) = (at, s.len(), SUM);
        for o in (0..len).step_by(PIECE) {
            let n = (len - o).min(PIECE);
            let p = &mut buf[..n.div_ceil(PAGE)];
            s.read(o, &mut bytes(p)[..n])?;
            h = sum(h, p);
            let t = Instant::now();
            f.write_all(bytes(p))?;
            drive += t.elapsed();
            at += size_of_val(p) as u64;
        }
        Ok(Blob::Disk { at: start, len, sum: h })
    };
    let mut out = vec![];
    for p in parts {
        let mut all = |v: &[Src]| v.iter().map(&mut copy).collect::<anyhow::Result<Vec<_>>>();
        out.push(PartCopy { ple_prev: p.ple_prev, slot: all(&p.slot)?, kv: all(&p.kv)? });
    }
    Ok((f, out, drive))
}

/// Copies the buffers of a parked state back, wherever they are.
pub(super) struct Reader<'a> { file: Option<&'a File>, buf: Vec<Page> }

impl<'a> Reader<'a> {
    pub(super) fn new(p: &'a Parked) -> anyhow::Result<Self> {
        let longest = p.parts.iter().flat_map(|c| c.slot.iter().chain(&c.kv)).map(Blob::len).max().unwrap_or(0);
        Ok(Reader { file: p.file.as_ref(), buf: if p.file.is_some() { pages(longest)? } else { vec![] } })
    }

    /// Copy `d` into `to`. Damage in the file is an error, but only after `to` was written.
    pub(super) fn put(&mut self, d: &Blob, g: &dyn Backend, to: &Buf) -> anyhow::Result<()> {
        let &Blob::Disk { at, len, sum: want } = d else { return g.put(d.ram()?, to, 0) };
        let mut f = self.file.context("a state without its file")?;
        f.seek(SeekFrom::Start(at))?;
        let mut h = SUM;
        for o in (0..len).step_by(PIECE) {
            let n = (len - o).min(PIECE);
            let p = &mut self.buf[..n.div_ceil(PAGE)];
            f.read_exact(bytes(p))?;
            h = sum(h, p);
            g.htod(&bytes(p)[..n], to, o)?;
        }
        ensure!(h == want, "the file is damaged");
        Ok(())
    }
}

impl Parked {
    fn file_bytes(&self) -> u64 { file_bytes(self.parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Blob::len)) }
}

impl GpuModel<'_> {
    /// Let the parked states that `cache_ram` cannot hold go to files in `dir`, which take up to `cap` bytes.
    pub fn park_on_disk(&mut self, dir: &Path, cap: u64) -> anyhow::Result<()> {
        ensure!(self.rpc.is_empty(), "--cache-disk-path does not work with --rpc");
        std::fs::create_dir_all(dir)?;
        let left = sweep(dir)?;
        if left > 0 { crate::say!("parked chats: removed {left} files an earlier server left in {}", dir.display()); }
        self.disk = Some(Disk { dir: dir.to_path_buf(), cap });
        Ok(())
    }

    /// Drop the oldest states on the disk, from the back of `parked` to place `i`, until `bytes` more fit. False: they
    /// do not fit beside the newer ones.
    pub(super) fn disk_room(&mut self, i: usize, bytes: u64) -> bool {
        let Some(cap) = self.disk.as_ref().map(|d| d.cap) else { return false };
        let used = |v: &[Parked]| v.iter().filter(|p| p.file.is_some()).map(Parked::file_bytes).sum::<u64>();
        if used(&self.parked[..i]) + bytes > cap { return false }
        while used(&self.parked) + bytes > cap {
            let Some(j) = self.parked.iter().rposition(|p| p.file.is_some()) else { break };
            let p = self.parked.remove(j);
            crate::detail!("park: a {}-token state leaves the disk for newer ones", p.ids.len());
        }
        true
    }

    /// Write `parts`, the state of `n` tokens. A full or broken disk costs the chat its copy, not the server.
    fn write_parked(&self, n: usize, parts: &[Part]) -> Option<(File, Vec<PartCopy>)> {
        let (d, t) = (self.disk.as_ref()?, Instant::now());
        match write(&d.dir, parts) {
            Ok((file, copies, drive)) => {
                crate::detail!("park: a {n}-token state to the disk, {} MB in {} ms (the drive {} ms)", parts_bytes(parts) >> 20, t.elapsed().as_millis(), drive.as_millis());
                Some((file, copies))
            }
            Err(e) => {
                crate::say!("a chat of {n} tokens could not be parked on the disk, so it is read again when it returns: {e:#}");
                None
            }
        }
    }

    /// The saved state, copied to the disk to be parked as the newest.
    pub(super) fn saved_to_disk(&mut self) -> Option<Parked> {
        let (n, size) = (self.saved_ids.len(), parts_bytes(&self.saved_parts()));
        if self.saved_parts().is_empty() || !self.disk_room(0, size) { return None }
        let (file, parts) = self.write_parked(n, &self.saved_parts())?;
        Some(Parked { ids: self.saved_ids.clone(), owner: self.saved_owner, parts, sys: false, file: Some(file) })
    }

    /// `p`, taken from place `i` of `parked`, moved from RAM to the disk.
    pub(super) fn ram_to_disk(&mut self, i: usize, p: Parked) -> Option<Parked> {
        if !self.disk_room(i, p.file_bytes()) { return None }
        fn ram(v: &[Blob]) -> Vec<Src<'_>> { v.iter().filter_map(|b| b.ram().ok()).map(Src::Ram).collect() }
        let from: Vec<_> = p.parts.iter().map(|c| Part { ple_prev: c.ple_prev, slot: ram(&c.slot), kv: ram(&c.kv) }).collect();
        let (file, parts) = self.write_parked(p.ids.len(), &from)?;
        Some(Parked { parts, file: Some(file), ..p })
    }
}

#[cfg(test)]
mod tests;
