//! The n-gram (PLE) rows of a step's tokens, asked for as soon as a token is known.
//!
//! A token reads 16 scattered rows of a table of many GB, so on new text most of them come from the drive. A step that
//! asks for them when it is about to run leaves the GPU idle until they are there.

use crate::{model::Model, weights::Prefetch};

/// A thread that brings rows into the page cache while the draft head runs. Off for a model without a mapped table.
pub struct PleAhead(Option<Prefetch>);

impl PleAhead {
    /// `on`: the model has an n-gram table. `STRATA_PLE_AHEAD=0` turns it off, as it does for prompts.
    pub fn new(on: bool) -> PleAhead {
        PleAhead((on && std::env::var("STRATA_PLE_AHEAD").map_or(true, |v| v != "0")).then(Prefetch::start))
    }

    /// Ask for the rows of `toks[from..]`, where `toks` follow the two tokens `prev`. Does not wait.
    pub fn ask(&self, m: &Model, prev: [i64; 2], toks: &[u32], from: usize) {
        let Some(pre) = &self.0 else { return };
        let pages = pages_from(m, prev, toks, from);
        if !pages.is_empty() { pre.send(pages); }
    }
}

fn pages_from(m: &Model, mut prev: [i64; 2], toks: &[u32], from: usize) -> Vec<(usize, usize)> {
    for &t in &toks[..from] { m.ple_rows(&mut prev, t); }
    m.ple_pages(prev, &toks[from..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::{ple_model, with_ple};

    /// Asked for one by one as the drafts come, or all at once: the pages are those the step then reads.
    #[test]
    fn the_pages_asked_for_are_those_the_step_reads() {
        let (path, g) = ple_model("ahead");
        let m = with_ple(&g);
        let (prev, toks) = ([7, 9], [5u32, 11, 42, 6]);
        let step = m.ple_pages(prev, &toks);
        let mut asked: Vec<_> = (0..toks.len()).flat_map(|i| pages_from(&m, prev, &toks[..=i], i)).collect();
        asked.sort_unstable();
        asked.dedup();
        assert_eq!(asked, step);
        assert_ne!(pages_from(&m, prev, &toks, 2), m.ple_pages(prev, &toks[2..]), "the rows of a token depend on the two before it");
        std::fs::remove_file(path).ok();
    }
}
