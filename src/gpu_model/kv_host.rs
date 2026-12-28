//! K/V caches in host RAM (`STRATA_KV_HOST`) that grow with the chat, so that a short one does not pin all of `--ctx`.
//!
//! The kernels index a cache by position from one address, so a cache stays one buffer: a larger one takes its place
//! and its rows are copied over. One cache at a time, so that the old and the new rows of all layers are never held
//! together. A cache shrinks when the next chat needs less, not when a reply ends: the chat may go on.
//!
//! The driver can refuse memory while RAM is free, also for a cache in RAM: Windows limits what a program holds when
//! the card is short. A growth then gives back memory of the card that the model can do without (`give_vram`).
use super::{GpuModel, Mixer};
use crate::backend::{Backend, Buf};
use anyhow::Context;

/// Positions a cache grows by: 170 MiB over the 10 attention layers of Qwen4-35B-A3B at `q8`.
pub(super) const STEP: usize = 16384;

/// Whether this load's host caches start at `STEP` positions and grow. `STRATA_KV_FULL` keeps them whole.
pub(super) fn grows(gpu: &dyn Backend, ctx: usize) -> bool {
    gpu.grows_host_kv() && ctx > STEP && std::env::var_os("STRATA_KV_FULL").is_none()
}

/// Part of the expert cache's size at the load that one `give_vram` frees, and how many of them it frees in all.
const GIVE_PARTS: usize = 12;
const GIVE_MAX: usize = 3;

impl GpuModel<'_> {
    /// The VRAM copies of one host layer's K and V cache that prompts run on (`STRATA_KV_HOST`), if they fit.
    pub(super) fn make_kv_stage(gpu: &dyn Backend, c: &crate::config::ModelConfig, ctx: usize) -> Option<(Buf, Buf)> {
        let kv = c.n_head_kv * c.head_dim * ctx;
        let (kb, vb) = (2 * gpu.kv_words(kv, c.head_dim), 2 * gpu.kv_words_v(kv, c.head_dim));
        match (gpu.alloc(kb), gpu.alloc(vb)) {
            (Ok(k), Ok(v)) => Some((k, v)),
            _ => { crate::say!("host KV: no VRAM for the {} MB prefill staging, prefill reads the cache over PCIe", (kb + vb) >> 20); None }
        }
    }

    /// Give back VRAM after the driver refused an allocation. In a reply first the prompt's staging copies, which the
    /// next prompt makes again (`kv_host_fit`); then a twelfth of the expert cache, whose experts run on the CPU from
    /// then on, down to three quarters of its size at the load. False when nothing is left to give.
    fn give_vram(&mut self, in_reply: bool) -> anyhow::Result<bool> {
        if in_reply && self.kv_stage.take().is_some() {
            self.kv_stage_given = true;
            self.gpu.sync_freed()?;
            crate::say!("host KV: the prompt's staging copies make room on the card until the next prompt");
            return Ok(true);
        }
        let Some(cache) = self.cache.as_ref().filter(|_| self.pf_arena.is_none()) else { return Ok(false) };
        let (full, before) = (cache.full().0, cache.slot_bytes_total());
        let part = full / GIVE_PARTS;
        let to = before.saturating_sub(part).max(full - GIVE_MAX * part);
        if before < to + part / 2 { return Ok(false) }
        self.resize_experts(to)
    }

    fn expert_bytes(&self) -> usize { self.cache.as_ref().map_or(0, |c| c.slot_bytes_total()) }

    /// Whether the expert cache changed its size to about `bytes`.
    fn resize_experts(&mut self, bytes: usize) -> anyhow::Result<bool> {
        let before = self.expert_bytes();
        let Some(cache) = self.cache.as_mut() else { return Ok(false) };
        if !cache.resize(self.m, &*self.gpu, bytes)? { return Ok(false) }
        self.gpu.graph_clear()?;
        self.gpu.sync_freed()?;
        crate::say!("expert cache {} -> {} MB, for the room of the KV cache", before >> 20, self.expert_bytes() >> 20);
        Ok(true)
    }

    /// Allocate now what a chat would otherwise allocate at its first turn (the saved state) and its first full prompt
    /// chunk (the quantized GEMM input), so that a request does not depend on the driver giving it then.
    pub fn reserve_buffers(&mut self) -> anyhow::Result<()> {
        if let Some(next) = self.next.as_mut() { next.reserve_buffers()?; }
        loop {
            let made = self.make_buffers();
            if made.is_ok() || !self.give_vram(false)? { return made }
        }
    }

    fn make_buffers(&mut self) -> anyhow::Result<()> {
        if self.saved.is_empty() { self.saved = super::alloc_saved(&*self.gpu, &self.layers, self.seqs.len() > 1)?; }
        match &self.pf {
            Some(p) if self.cache.is_some() => self.gpu.reserve_gemm_x(p.chunk, super::widest_x(&self.m.cfg)),
            _ => Ok(()),
        }
    }

    /// Bytes of one position in a layer's K and V cache.
    fn kv_row_bytes(&self) -> [usize; 2] {
        let c = &self.m.cfg;
        let kv = c.n_head_kv * c.head_dim;
        [2 * self.gpu.kv_words(kv, c.head_dim), 2 * self.gpu.kv_words_v(kv, c.head_dim)]
    }

    /// The positions layer `i`'s caches `kc` and `vc` hold, if they grow.
    pub(super) fn kv_host_rows(&self, i: usize, kc: &Buf, vc: &Buf) -> Option<[usize; 2]> {
        if self.kv_host.is_empty() || !crate::host_attn::on_host(self.first + i) { return None }
        let [k, v] = self.kv_row_bytes();
        Some([kc.len() / k, vc.len() / v])
    }

    /// Make slot `s`'s host caches hold `upto` positions. Past `ctx` the caller reports the full context.
    pub(super) fn kv_host_need(&mut self, s: usize, upto: usize) -> anyhow::Result<()> { self.kv_host_grow(s, upto, true) }

    /// Refused memory, a growth goes on where it stopped once `give_vram` made room. With nothing left to give, the
    /// caches that did grow give their RAM back, the experts return, and the slot goes on as it was.
    fn kv_host_grow(&mut self, s: usize, upto: usize, in_reply: bool) -> anyhow::Result<()> {
        let Some(&cap) = self.kv_host.get(s) else { return Ok(()) };
        if upto <= cap || upto > self.ctx { return Ok(()) }
        let experts = self.expert_bytes();
        loop {
            let Err(e) = self.kv_host_resize(s, upto, true) else { return Ok(()) };
            // An error of `give_vram` itself goes first: the expert cache may be gone.
            if self.give_vram(in_reply)? { continue }
            let _ = self.kv_host_resize(s, cap, true);
            if self.expert_bytes() < experts { self.resize_experts(experts)?; }
            return Err(e);
        }
    }

    /// Fit the current slot's host caches to a prompt of `n` tokens, whose reused prefix they hold: grow them once for
    /// all of it, or give back what a longer chat left. One step too many stays, so that a chat whose length moves
    /// around a boundary does not copy its rows every turn.
    pub(super) fn kv_host_fit(&mut self, n: usize) -> anyhow::Result<()> {
        if let Some(next) = self.next.as_mut() { next.kv_host_fit(n)?; }
        let Some(&cap) = self.kv_host.get(self.cur) else { return Ok(()) };
        if n + 2 * STEP <= cap { self.kv_host_resize(self.cur, n, true)?; } else { self.kv_host_grow(self.cur, n, false)?; }
        if std::mem::take(&mut self.kv_stage_given) {
            self.kv_stage = Self::make_kv_stage(&*self.gpu, &self.m.cfg, self.ctx);
            self.kv_stage_given = self.kv_stage.is_none();
        }
        Ok(())
    }

    /// Give slot `s`'s host caches room for `rows` positions, rounded up to `STEP`; `keep`: with the rows they hold.
    /// Out of memory, a cache that should grow is an error and one that should shrink stays. Either way every cache still
    /// holds the slot's `kv_host` positions.
    pub(super) fn kv_host_resize(&mut self, s: usize, rows: usize, keep: bool) -> anyhow::Result<()> {
        let new = rows.max(1).next_multiple_of(STEP).min(self.ctx);
        let (g, first, row, t0) = (&*self.gpu, self.first, self.kv_row_bytes(), std::time::Instant::now());
        let (mut moved, mut changed) = (0, false);
        for (i, l) in self.layers.iter_mut().enumerate() {
            let Mixer::Attn { kc, vc, .. } = &mut l.mixer else { continue };
            if !crate::host_attn::on_host(first + i) { continue }
            for (b, row) in [(&mut kc[s], row[0]), (&mut vc[s], row[1])] {
                let bytes = new * row;
                if b.len() == bytes { continue }
                // The recorded forwards hold the old address.
                if !changed { g.graph_clear()?; }
                let nb = match g.alloc_host_gpu_reads(bytes) {
                    Ok(nb) => nb,
                    Err(_) if b.len() > bytes => continue,
                    Err(e) => return Err(e).with_context(|| format!("no memory to grow the KV cache to {new} tokens \
                        (close other programs that use the card, or use a smaller STRATA_EXPERT_MB, --ctx or --kv)")),
                };
                if keep {
                    let n = b.len().min(bytes);
                    g.dtod(b, 0, &nb, 0, n)?;
                    g.sync()?;
                    moved += n;
                }
                *b = nb;
                changed = true;
            }
        }
        if changed {
            crate::detail!("host KV: slot {s} holds {new} tokens, was {} ({} MB copied, {:.0} ms)", self.kv_host[s], moved >> 20,
                t0.elapsed().as_secs_f64() * 1e3);
        }
        self.kv_host[s] = new;
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests;
