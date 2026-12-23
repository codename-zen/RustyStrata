//! Drafts that run only when they pay: before each decode step this picks between the step without a copy (the MTP
//! rule's, a DFlash draft of some length, or one token without drafts) and a continuation copied from the context
//! (`--copy-drafts`), by expected tokens per measured millisecond.
//!
//! The idea of weighing draft options by their measured cost comes from `adaptive_k.zig` of NeuralSplice
//! (<https://github.com/joshuaswarren/neuralsplice>, Apache-2.0). This is our own code, not a port.

const MIN_MATCH: usize = 4;
const MAX_MATCH: usize = 64;
/// Earlier places with the same last four tokens that one search compares.
const WALK: usize = 16;
const HEADS: usize = 1 << 16;
const NONE: u32 = u32::MAX;

/// A copy must promise this much more than the MTP step.
const MARGIN: f32 = 1.1;
/// Memory of the acceptance averages, per observation.
const COPY_DECAY: f32 = 0.9;
const HEAD_DECAY: f32 = 0.95;
/// Weight of a new time in a cost average. One round counts at most three times the average.
const COST_RATE: f32 = 0.1;
/// Rounds at the start of a reply whose times are not learned: the experts of the last reply are still on the card.
const COLD: u32 = 4;
const MAX_K: usize = crate::gpu_model::SNAP_MAX;
const N_SIZES: usize = 3;

/// The steps a kind of model has, with their costs before any was measured, as multiples of a step without drafts.
pub struct Steps {
    /// Tokens one step may copy. Few sizes, because a GPU driver compiles for each new one, which took about a second.
    sizes: [usize; N_SIZES],
    copy: fn(usize) -> f32,
    /// The step without a copy, of `k` drafts.
    head: fn(usize) -> f32,
    /// Draft lengths `head_depth` chooses from (without any the caller sets the length).
    depths: &'static [usize],
}

/// A mixture of experts with an MTP head: each token more to check costs its own experts.
pub static MTP: Steps = Steps { sizes: [4, 8, MAX_K], copy: |k| 1.18 + 0.32 * k as f32, head: |k| 1.0 + 0.27 * k as f32, depths: &[] };
/// A dense model on `Backend::gemm_r`, which checks 5 to 16 tokens in nearly the same time. Up to 4 take a GEMV each.
/// The DFlash2 drafter makes its whole block in one pass.
pub static DENSE: Steps = Steps {
    sizes: [3, 8, 15],
    copy: |k| if k <= 3 { 1.0 + 0.27 * k as f32 } else { 2.5 + 0.03 * k as f32 },
    head: |k| match k { 0 => 1.0, 1..=3 => 1.4 + 0.27 * k as f32, _ => 2.9 + 0.03 * k as f32 },
    depths: &[3, 7, 15],
};
/// Rounds without drafts, when none paid, before one drafts again to see whether the text has changed: at first, and at
/// most (it doubles each time drafts still do not pay).
const PROBE: (usize, usize) = (32, 512);
/// How far a copy's learned cost moves back to the guess each time it is the only reason to refuse the copy. A cost
/// learned in a slow moment, such as a first reply whose experts are still moving to the card, then gets measured again.
/// The step halves each time that measurement confirms the cost, down to the second number,
/// and doubles with each new reply.
const FORGET: (f32, f32) = (0.1, 0.002);

/// The context and where each run of four tokens occurs in it.
struct Index { tokens: Vec<u32>, heads: Vec<u32>, prev: Vec<u32> }

fn slot(run: &[u32]) -> usize {
    let h = run.iter().fold(0u32, |h, &t| (h ^ t).wrapping_mul(0x9E37_79B1).rotate_left(15));
    h as usize & (HEADS - 1)
}

impl Index {
    fn new() -> Self { Self { tokens: vec![], heads: vec![NONE; HEADS], prev: vec![] } }

    fn push(&mut self, t: u32) {
        self.tokens.push(t);
        let Some(at) = self.tokens.len().checked_sub(MIN_MATCH) else { return };
        let s = slot(&self.tokens[at..]);
        self.prev.push(std::mem::replace(&mut self.heads[s], at as u32));
    }

    fn truncate(&mut self, n: usize) {
        while self.tokens.len() > n {
            if let Some(before) = self.prev.pop() {
                let s = slot(&self.tokens[self.prev.len()..][..MIN_MATCH]);
                self.heads[s] = before;
            }
            self.tokens.pop();
        }
    }

    fn set(&mut self, tokens: &[u32]) {
        let same = self.tokens.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        self.truncate(same);
        for &t in &tokens[same..] { self.push(t); }
    }

    /// The longest earlier match of the context's end plus `next`: where its continuation starts, and its length.
    fn find(&self, next: u32) -> Option<(usize, usize)> {
        let h = &self.tokens;
        let end = h.len();
        if end < MIN_MATCH { return None; }
        let key = [h[end - 3], h[end - 2], h[end - 1], next];
        let (mut at, mut best) = (self.heads[slot(&key)], None);
        for _ in 0..WALK {
            if at == NONE { break; }
            let last = at as usize + MIN_MATCH - 1;
            if h[last] == next {
                let n = 1 + (1..MAX_MATCH.min(last + 1)).take_while(|&i| h[last - i] == h[end - i]).count();
                if n >= MIN_MATCH && best.is_none_or(|(_, b)| n > b) { best = Some((last + 1, n)); }
                if n == MAX_MATCH { break; }
            }
            at = self.prev[at as usize];
        }
        best
    }
}

/// A decaying share of hits.
#[derive(Clone, Copy)]
struct Share { hits: f32, tries: f32 }

impl Share {
    const fn new(share: f32, weight: f32) -> Self { Self { hits: share * weight, tries: weight } }
    fn get(self) -> f32 { (self.hits / self.tries).min(0.99) }
    fn add(&mut self, decay: f32, hits: usize, tries: usize) {
        self.hits = self.hits * decay + hits as f32;
        self.tries = self.tries * decay + tries as f32;
    }
}

/// How often the first copied token is right, and each one after it, by the length of the match (4, 8, 16, 32 up).
const COPY_START: [[Share; 2]; 4] = [
    [Share::new(0.25, 3.0), Share::new(0.6, 3.0)],
    [Share::new(0.3, 3.0), Share::new(0.75, 3.0)],
    [Share::new(0.5, 3.0), Share::new(0.85, 3.0)],
    [Share::new(0.9, 3.0), Share::new(0.97, 3.0)],
];

fn by_match(matched: usize) -> usize {
    match matched { 0..8 => 0, 8..16 => 1, 16..32 => 2, _ => 3 }
}

/// Milliseconds per option, learned. Until an option has run, the shape measured on one card scales a known one.
struct Costs { steps: &'static Steps, head: [Option<f32>; MAX_K + 1], copy: [Option<f32>; N_SIZES], stale: bool, forget: f32, ran: [[bool; MAX_K + 1]; 2] }

fn learn(avg: &mut Option<f32>, ms: f32) {
    // Other programs only ever make a round slower, so a much faster one means the average is out of date.
    *avg = Some(avg.map_or(ms, |a| if ms < 0.7 * a { ms } else { a + COST_RATE * (ms.min(3.0 * a) - a) }));
}

impl Costs {
    fn head(&self, k: usize) -> f32 {
        if let Some(ms) = self.head[k] { return ms; }
        let near = (0..=MAX_K).filter(|&i| self.head[i].is_some()).min_by_key(|&i| i.abs_diff(k));
        near.map_or(1.0, |i| self.head[i].unwrap() / (self.steps.head)(i)) * (self.steps.head)(k)
    }

    /// `sizes[i]` tokens copied, before any was measured.
    fn copy_guess(&self, i: usize, depth: usize) -> f32 { self.head(depth) / (self.steps.head)(depth) * (self.steps.copy)(self.steps.sizes[i]) }

    fn copy(&self, i: usize, depth: usize) -> f32 {
        let near = (0..N_SIZES).filter(|&j| self.copy[j].is_some()).min_by_key(|&j| j.abs_diff(i));
        near.map_or_else(|| self.copy_guess(i, depth), |j| self.copy[j].unwrap() / (self.steps.copy)(self.steps.sizes[j]) * (self.steps.copy)(self.steps.sizes[i]))
    }

    fn learn(&mut self, r: &Round) {
        // The first round of a size includes compiling for it.
        if !std::mem::replace(&mut self.ran[usize::from(r.copied)][r.drafted.min(MAX_K)], true) { return; }
        if !r.copied { learn(&mut self.head[r.drafted.min(MAX_K)], r.ms); }
        else if let Some(i) = self.steps.sizes.iter().position(|&k| k == r.drafted) {
            if std::mem::take(&mut self.stale) { (self.copy, self.forget) = ([None; N_SIZES], (self.forget / 2.0).max(FORGET.1)); }
            else { self.forget = FORGET.0; }
            learn(&mut self.copy[i], r.ms);
        }
    }

    fn forget(&mut self, depth: usize) {
        for i in 0..N_SIZES {
            let guess = self.copy_guess(i, depth);
            if let Some(ms) = self.copy[i].as_mut().filter(|ms| **ms > guess) { *ms += self.forget * (guess - *ms); }
        }
        self.stale = true;
    }
}

/// What a decode step did, for [`Policy::observe`].
struct Round { copied: bool, drafted: usize, accepted: usize, ms: f32 }

/// The choice, without tokens or a GPU, so recorded rounds can be replayed through it.
struct Policy {
    costs: Costs,
    copy: [[Share; 2]; 4],
    /// Acceptance of MTP draft `i`, given that the ones before it were accepted.
    head: [Share; MAX_K],
    cold: u32,
    /// Rounds since the last draft, and how many there may be before `head_depth` tries one.
    idle: usize,
    wait: usize,
}

impl Policy {
    fn new(steps: &'static Steps) -> Self {
        Self { idle: 0, wait: PROBE.0, costs: Costs { steps, head: [None; MAX_K + 1], copy: [None; N_SIZES], stale: false, forget: FORGET.0, ran: [[false; MAX_K + 1]; 2] }, copy: COPY_START, head: [Share::new(0.8, 2.0); MAX_K], cold: COLD }
    }

    /// Acceptance depends on the text, so each reply starts over. The costs belong to the machine and stay.
    fn begin(&mut self) {
        (self.copy, self.head, self.cold) = (COPY_START, [Share::new(0.8, 2.0); MAX_K], COLD);
        (self.idle, self.wait) = (0, PROBE.0);
        self.costs.forget = (self.costs.forget * 2.0).min(FORGET.0);
    }

    /// Tokens a step of `depth` drafts is expected to give.
    fn expected(&self, depth: usize) -> f32 {
        let (mut tokens, mut all) = (1.0, 1.0);
        for s in &self.head[..depth] { all *= s.get(); tokens += all; }
        tokens
    }

    /// How many tokens the drafter should make for this step, at most `max`: 0 when a step without drafts gives more.
    fn head_depth(&mut self, max: usize) -> usize {
        let least = MARGIN / self.costs.head(0);
        let best = self.costs.steps.depths.iter().filter(|&&d| d <= max).map(|&d| (d, self.expected(d) / self.costs.head(d)))
            .filter(|&(_, rate)| rate > least).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |(d, _)| d);
        if best > 0 { (self.idle, self.wait) = (0, PROBE.0); return best; }
        self.idle += 1;
        if self.idle <= self.wait { return 0; }
        (self.idle, self.wait) = (0, (self.wait * 2).min(PROBE.1));
        self.costs.steps.depths.first().map_or(0, |&d| d.min(max))
    }

    /// Tokens to copy of `offered` whose context matched `matched` tokens, or 0 for the MTP step of `depth` drafts.
    fn choose(&mut self, offered: usize, matched: usize, depth: usize) -> usize {
        let depth = depth.min(MAX_K);
        let least = MARGIN * self.expected(depth) / self.costs.head(depth);
        let sizes = self.costs.steps.sizes;
        let [first, rest] = self.copy[by_match(matched)].map(Share::get);
        let best = |cost: &dyn Fn(usize) -> f32| {
            sizes.iter().enumerate().filter(|&(_, &k)| k <= offered)
                .map(|(i, &k)| (k, (1.0 + first * (1.0 - rest.powi(k as i32)) / (1.0 - rest)) / cost(i)))
                .filter(|&(_, rate)| rate > least).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |(k, _)| k)
        };
        let k = best(&|i| self.costs.copy(i, depth));
        if k == 0 && best(&|i| self.costs.copy_guess(i, depth)) > 0 { self.costs.forget(depth); }
        k
    }

    /// `seen`: of the copy on offer, whether or not it was used, the tokens that can be checked against the reply now
    /// and how many of them are right. `catch_up`: the step also did work a round before it left behind.
    fn observe(&mut self, r: &Round, matched: usize, seen: (usize, usize), catch_up: bool) {
        let k = r.drafted.min(MAX_K);
        if self.cold > 0 { self.cold -= 1; }
        else if r.copied || !catch_up { self.costs.learn(r); }
        if !r.copied {
            for i in 0..k.min(r.accepted + 1) { self.head[i].add(HEAD_DECAY, usize::from(i < r.accepted), 1); }
        }
        let (checked, right) = seen;
        if checked > 0 {
            let [first, rest] = &mut self.copy[by_match(matched)];
            first.add(COPY_DECAY, usize::from(right > 0), 1);
            if right > 0 { rest.add(COPY_DECAY, right - 1, right - 1 + usize::from(right < checked)); }
        }
    }
}

/// The copy on offer for one step.
pub(crate) struct Offer { tokens: Vec<u32>, matched: usize, take: usize }

impl Offer {
    /// The tokens to verify, empty for the MTP step.
    pub(crate) fn draft(&self) -> &[u32] { &self.tokens[..self.take] }
}

/// The drafts of one model: its context to copy from, and the choice.
pub struct CopyDrafts { index: Index, policy: Policy, eos: Vec<u32>, copies: bool }

impl CopyDrafts {
    /// `copies`: `--copy-drafts`; without it only the length of the drafter's drafts is chosen.
    pub fn new(eos: Vec<u32>, steps: &'static Steps, copies: bool) -> Self { Self { index: Index::new(), policy: Policy::new(steps), eos, copies } }

    /// `Policy::head_depth`.
    pub(crate) fn head_depth(&mut self, max: usize) -> usize { self.policy.head_depth(max) }

    /// A reply to `prompt` starts.
    pub(crate) fn begin(&mut self, prompt: &[u32]) { self.index.set(prompt); self.policy.begin(); }

    /// `tokens` entered the context without a choice.
    pub(crate) fn push(&mut self, tokens: &[u32]) { for &t in tokens { self.index.push(t); } }

    /// Choose the step that feeds `next`, against an MTP step of `depth` drafts.
    pub(crate) fn offer(&mut self, next: u32, room: usize, depth: usize) -> Offer {
        let Some((at, matched)) = self.index.find(next).filter(|_| self.copies) else { return Offer { tokens: vec![], matched: 0, take: 0 } };
        let from = &self.index.tokens[at..];
        let n = from.len().min(room).min(MAX_K);
        let n = from[..n].iter().position(|t| self.eos.contains(t)).map_or(n, |i| i + 1);
        let tokens = from[..n].to_vec();
        Offer { tokens, matched, take: self.policy.choose(n, matched, depth) }
    }

    /// The step after `offer` fed `fed` (the token and its accepted drafts, of `drafted`) and picked `next`.
    pub(crate) fn observe(&mut self, offer: &Offer, fed: &[u32], next: u32, drafted: usize, ms: f32, catch_up: bool) {
        let reply = fed[1..].iter().chain([&next]);
        let right = offer.tokens.iter().zip(reply).take_while(|(a, b)| a == b).count();
        let seen = (offer.tokens.len().min(fed.len()), right);
        self.policy.observe(&Round { copied: offer.take > 0, drafted, accepted: fed.len() - 1, ms }, offer.matched, seen, catch_up);
        self.push(fed);
    }
}

#[cfg(test)]
mod tests;
