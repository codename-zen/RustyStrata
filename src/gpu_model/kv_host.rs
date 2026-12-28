//! K/V caches in host RAM (`STRATA_KV_HOST`) that grow with the chat, so that a short one does not pin all of `--ctx`.
//!
//! The kernels index a cache by position from one address, so a cache stays one buffer: a larger one takes its place
//! and its rows are copied over. One cache at a time, so that the old and the new rows of all layers are never held
//! together. A cache shrinks when the next chat needs less, not when a reply ends: the chat may go on.
use super::{GpuModel, Mixer};
use crate::backend::{Backend, Buf};
use anyhow::Context;

/// Positions a cache grows by: 170 MiB over the 10 attention layers of Qwen4-35B-A3B at `q8`.
pub(super) const STEP: usize = 16384;

/// Whether this load's host caches start at `STEP` positions and grow. `STRATA_KV_FULL` keeps them whole.
pub(super) fn grows(gpu: &dyn Backend, ctx: usize) -> bool {
    gpu.grows_host_kv() && ctx > STEP && std::env::var_os("STRATA_KV_FULL").is_none()
}

impl GpuModel<'_> {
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

    /// Make slot `s`'s host caches hold `upto` positions. Past `ctx` the caller reports the full context. Out of RAM,
    /// the caches that did grow give it back and the slot goes on as it was.
    pub(super) fn kv_host_need(&mut self, s: usize, upto: usize) -> anyhow::Result<()> {
        let Some(&cap) = self.kv_host.get(s) else { return Ok(()) };
        if upto <= cap || upto > self.ctx { return Ok(()) }
        let grown = self.kv_host_resize(s, upto, true);
        if grown.is_err() { let _ = self.kv_host_resize(s, cap, true); }
        grown
    }

    /// Fit the current slot's host caches to a prompt of `n` tokens, whose reused prefix they hold: grow them once for
    /// all of it, or give back what a longer chat left. One step too many stays, so that a chat whose length moves
    /// around a boundary does not copy its rows every turn.
    pub(super) fn kv_host_fit(&mut self, n: usize) -> anyhow::Result<()> {
        if let Some(next) = self.next.as_mut() { next.kv_host_fit(n)?; }
        let Some(&cap) = self.kv_host.get(self.cur) else { return Ok(()) };
        if n + 2 * STEP <= cap { return self.kv_host_resize(self.cur, n, true) }
        self.kv_host_need(self.cur, n)
    }

    /// Give slot `s`'s host caches room for `rows` positions, rounded up to `STEP`; `keep`: with the rows they hold.
    /// Out of RAM, a cache that should grow is an error and one that should shrink stays. Either way every cache still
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
                    Err(e) => return Err(e).with_context(|| format!("no RAM to grow the KV cache to {new} tokens \
                        (close other programs, or use a smaller --ctx or --kv)")),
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
mod tests;
