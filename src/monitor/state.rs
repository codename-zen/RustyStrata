//! What the screen shows, built up from the server's answers and this computer's readings.
use super::{pc::Reading, source::{Failure, Stats}};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Values per half second, the newest last. Polling is slower than that when little happens.
#[derive(Clone, Default)]
pub struct History {
    values: VecDeque<f64>,
    last: Option<Instant>,
}

const STEP: Duration = Duration::from_millis(500);
/// Two values per character, for the widest graph.
const KEEP: usize = 600;

impl History {
    fn push(&mut self, at: Instant, value: Option<f64>) {
        let steps = self.last.map_or(1, |l| (at.duration_since(l).as_secs_f64() / STEP.as_secs_f64()).round() as usize);
        // An early answer replaces the value of its half second.
        if steps == 0 { self.values.pop_back(); } else { self.last = Some(at); }
        for _ in 0..steps.clamp(1, KEEP) { self.values.push_back(value.unwrap_or(f64::NAN)); }
        while self.values.len() > KEEP { self.values.pop_front(); }
    }

    /// The newest `n` values, padded at the old end.
    pub fn newest(&self, n: usize) -> Vec<f64> {
        let have = self.values.len().min(n);
        std::iter::repeat_n(f64::NAN, n - have).chain(self.values.range(self.values.len() - have..).copied()).collect()
    }
}

/// Tokens per second over the last two seconds, from a counter that starts again with each reply.
#[derive(Clone, Default)]
struct Speed {
    seen: VecDeque<(Instant, usize)>,
}

impl Speed {
    const WINDOW: Duration = Duration::from_secs(2);

    fn add(&mut self, at: Instant, tokens: usize) {
        if self.seen.back().is_some_and(|&(_, before)| tokens < before) { self.seen.clear(); }
        self.seen.push_back((at, tokens));
        while self.seen.len() > 2 && at.duration_since(self.seen[1].0) >= Self::WINDOW { self.seen.pop_front(); }
    }

    fn rate(&self) -> Option<f64> {
        let (&(t0, n0), &(t1, n1)) = (self.seen.front()?, self.seen.back()?);
        let secs = t1.duration_since(t0).as_secs_f64();
        (secs >= 0.2).then(|| (n1 - n0) as f64 / secs)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    Connecting,
    Failed(Failure),
    Loading,
    Unloaded,
    NoModel,
    Idle,
    Reading,
    Writing,
    /// A model that does not report its progress answers.
    Working,
}

/// What the keys `u` and `l` ask the server for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Unload,
    Load,
}

#[derive(Clone, Default)]
pub struct App {
    pub address: String,
    pub stats: Option<Stats>,
    pub failure: Option<Failure>,
    /// Requests that wait for the model.
    pub waiting: usize,
    pub pc: Reading,
    /// Asked for and not answered yet.
    pub pending: Option<Action>,
    /// The last one that failed, and why.
    pub refused: Option<(Action, String)>,
    pub writing: History,
    pub reading: History,
    pub gpu_load: History,
    pub gpu_temperature: History,
    pub gpu_power: History,
    pub cpu: History,
    speed: Speed,
    reading_shown: bool,
}

impl App {
    pub fn new(address: &str) -> App { App { address: address.into(), ..Default::default() } }

    /// What a key can ask for now.
    pub fn offered(&self) -> Option<Action> {
        if self.pending.is_some() { return None; }
        match self.phase() {
            Phase::Unloaded => Some(Action::Load),
            Phase::Idle | Phase::Reading | Phase::Writing | Phase::Working => Some(Action::Unload),
            Phase::Connecting | Phase::Failed(_) | Phase::Loading | Phase::NoModel => None,
        }
    }

    pub fn press(&mut self, key: char) -> Option<Action> {
        let action = match key { 'u' | 'U' => Action::Unload, 'l' | 'L' => Action::Load, _ => return None };
        if self.offered() != Some(action) { return None; }
        (self.pending, self.refused) = (Some(action), None);
        self.pending
    }

    pub fn done(&mut self, action: Action, result: Result<(), String>) {
        self.pending = None;
        match result {
            // Until the next answer, the last one would show the state from before.
            Ok(()) => if let Some(s) = &mut self.stats {
                (s.state, s.busy, s.loading, s.unloaded) = (None, None, None, Some(action == Action::Unload));
            },
            Err(e) => self.refused = Some((action, e)),
        }
    }

    pub fn server(&mut self, at: Instant, answer: Result<Stats, Failure>, waiting: usize) {
        // The unload that waits for a reply is an open request too.
        self.waiting = waiting.saturating_sub(self.pending.is_some() as usize);
        let s = match answer {
            Ok(s) => s,
            Err(f) => {
                self.failure = Some(f);
                self.speed = Speed::default();
                // The table of answered requests stays, the live values would be stale.
                if let Some(s) = &mut self.stats { *s = Stats { recent: std::mem::take(&mut s.recent), ..Default::default() }; }
                for h in [&mut self.writing, &mut self.reading, &mut self.cpu] { h.push(at, None); }
                return;
            }
        };
        self.failure = None;
        if self.stats.as_ref().is_none_or(|before| before.requests != s.requests) { (self.speed, self.reading_shown) = (Speed::default(), false); }
        self.cpu.push(at, s.system.cpu_pct);
        self.stats = Some(s);

        let phase = self.phase();
        // Another program's request did what was refused here.
        if self.refused.as_ref().is_some_and(|(a, _)| self.offered().is_some_and(|now| now != *a)) { self.refused = None; }
        if phase == Phase::Writing { self.speed.add(at, self.live(|s| s.live_tokens)); } else { self.speed = Speed::default(); }
        self.writing.push(at, self.speed.rate());
        // A short prompt is read between two answers: its speed shows once, with the first tokens.
        let read = matches!(phase, Phase::Reading) || phase == Phase::Writing && !self.reading_shown;
        let rate = self.stats.as_ref().and_then(|s| s.live_prefill_tok_s).filter(|r| read && *r > 0.0);
        self.reading_shown |= rate.is_some();
        self.reading.push(at, rate);
    }

    pub fn pc(&mut self, at: Instant, r: Reading) {
        self.gpu_load.push(at, r.gpu_load);
        self.gpu_temperature.push(at, r.gpu_temperature);
        self.gpu_power.push(at, r.gpu_power);
        self.pc = r;
    }

    pub fn phase(&self) -> Phase {
        if let Some(f) = self.failure { return Phase::Failed(f); }
        let Some(s) = &self.stats else { return Phase::Connecting };
        let yes = |b: Option<bool>| b == Some(true);
        match s.state.as_deref() {
            _ if yes(s.loading) => Phase::Loading,
            Some("reading") => Phase::Reading,
            Some("generating") => Phase::Writing,
            _ if s.busy > Some(0) => if s.live_tokens > Some(0) { Phase::Writing } else { Phase::Working },
            _ if yes(s.unloaded) => Phase::Unloaded,
            _ if s.model.is_none() => Phase::NoModel,
            _ => Phase::Idle,
        }
    }

    pub fn live(&self, field: impl Fn(&Stats) -> Option<usize>) -> usize { self.stats.as_ref().and_then(field).unwrap_or(0) }

    /// The speed now, or that of the last answered request, and whether it is the speed now.
    pub fn writing_speed(&self) -> (Option<f64>, bool) {
        if self.phase() == Phase::Writing { return (self.speed.rate(), true); }
        (self.stats.as_ref().and_then(|s| s.recent.last()?.writing()), false)
    }

    pub fn reading_speed(&self) -> (Option<f64>, bool) {
        if matches!(self.phase(), Phase::Reading | Phase::Writing) {
            return (self.stats.as_ref().and_then(|s| s.live_prefill_tok_s).filter(|&r| r > 0.0), true);
        }
        (self.stats.as_ref().and_then(|s| s.recent.last()?.reading()), false)
    }

    /// Tokens of the running request, else of the last one, and the model's limit.
    pub fn context(&self) -> Option<(usize, usize)> {
        let s = self.stats.as_ref()?;
        let limit = s.ctx.filter(|&c| c > 0)?;
        let live = s.live_prompt.unwrap_or(0) + s.live_tokens.unwrap_or(0);
        let used = if live > 0 { live } else {
            match s.recent.last() { Some(r) => r.prompt_tokens? + r.completion_tokens?, None => 0 }
        };
        Some((used, limit))
    }

    /// Measured now on this computer, else as the server saw it after its last request.
    pub fn vram(&self) -> Option<(u64, u64)> { self.pc.vram.or(self.stats.as_ref()?.vram) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn writing(tokens: usize) -> Stats {
        Stats { model: Some("m".into()), state: Some("generating".into()), busy: Some(1), live_tokens: Some(tokens),
            live_prompt: Some(100), live_prefill_tok_s: Some(50.0), ctx: Some(1000), requests: Some(1), ..Default::default() }
    }
    fn at(t0: Instant, ms: u64) -> Instant { t0 + Duration::from_millis(ms) }

    #[test]
    fn writing_speed_over_two_seconds() {
        let (mut a, t) = (App::new("x"), Instant::now());
        a.server(t, Ok(writing(10)), 0);
        assert_eq!(a.writing_speed(), (None, true));
        a.server(at(t, 500), Ok(writing(30)), 0);
        assert_eq!(a.writing_speed(), (Some(40.0), true));
        for i in 2..=10 { a.server(at(t, i * 500), Ok(writing(30 + i as usize * 50)), 0); }
        assert_eq!(a.writing_speed(), (Some(100.0), true));
        assert_eq!(a.context(), Some((100 + 530, 1000)));
    }

    #[test]
    fn a_new_reply_starts_a_new_speed() {
        let (mut a, t) = (App::new("x"), Instant::now());
        a.server(t, Ok(writing(500)), 0);
        a.server(at(t, 500), Ok(writing(3)), 0);
        assert_eq!(a.writing_speed(), (None, true));
        // The next reply is already longer than the last answer said.
        a.server(at(t, 1000), Ok(Stats { requests: Some(2), ..writing(90) }), 0);
        assert_eq!(a.writing_speed(), (None, true));
    }

    #[test]
    fn phases() {
        let (mut a, t) = (App::new("x"), Instant::now());
        assert_eq!(a.phase(), Phase::Connecting);
        let mut see = |s: Stats| { a.server(t, Ok(s), 0); a.phase() };
        let m = || Stats { model: Some("m".into()), ..Default::default() };
        assert_eq!(see(Stats::default()), Phase::NoModel);
        assert_eq!(see(m()), Phase::Idle);
        assert_eq!(see(Stats { loading: Some(true), ..m() }), Phase::Loading);
        assert_eq!(see(Stats { unloaded: Some(true), ..m() }), Phase::Unloaded);
        assert_eq!(see(Stats { state: Some("reading".into()), busy: Some(1), ..m() }), Phase::Reading);
        assert_eq!(see(writing(1)), Phase::Writing);
        // A build without `state`.
        assert_eq!(see(Stats { state: None, ..writing(1) }), Phase::Writing);
        assert_eq!(see(Stats { state: Some("idle".into()), busy: Some(1), ..m() }), Phase::Working);
    }

    #[test]
    fn keys_offer_what_applies() {
        let (mut a, t) = (App::new("x"), Instant::now());
        let m = || Stats { model: Some("m".into()), ..Default::default() };
        assert_eq!((a.offered(), a.press('u'), a.press('l')), (None, None, None));
        for (s, action) in [(m(), Some(Action::Unload)), (writing(1), Some(Action::Unload)), (Stats { unloaded: Some(true), ..m() }, Some(Action::Load)),
            (Stats { loading: Some(true), ..m() }, None), (Stats::default(), None)] {
            a.server(t, Ok(s), 0);
            assert_eq!(a.offered(), action);
            for (key, does) in [('u', Action::Unload), ('l', Action::Load)] {
                let mut a = a.clone();
                assert_eq!(a.press(key), action.filter(|x| *x == does), "{key}");
            }
            assert_eq!(a.press('x'), None);
        }
        a.server(t, Err(Failure::KeyRefused), 0);
        assert_eq!(a.press('u'), None);
    }

    #[test]
    fn an_action_is_asked_once_and_shown_at_once() {
        let (mut a, t) = (App::new("x"), Instant::now());
        a.server(t, Ok(writing(1)), 0);
        assert_eq!((a.press('u'), a.press('u')), (Some(Action::Unload), None));
        a.server(t, Ok(writing(2)), 1);
        assert_eq!(a.waiting, 0);
        a.done(Action::Unload, Ok(()));
        assert_eq!((a.phase(), a.press('l')), (Phase::Unloaded, Some(Action::Load)));
        a.done(Action::Load, Err("no memory".into()));
        assert_eq!((a.phase(), a.refused.clone()), (Phase::Unloaded, Some((Action::Load, "no memory".into()))));
        a.server(t, Ok(writing(1)), 0);
        assert_eq!(a.refused, None);
    }

    #[test]
    fn a_server_that_stops_and_comes_back() {
        let (mut a, t) = (App::new("x"), Instant::now());
        let r = super::super::source::Request { prompt_tokens: Some(1), completion_tokens: Some(5), decode_ms: Some(100.0), ..Default::default() };
        a.server(t, Ok(Stats { recent: vec![r], ..writing(10) }), 0);
        a.server(at(t, 500), Err(Failure::Unreachable), 0);
        assert_eq!(a.phase(), Phase::Failed(Failure::Unreachable));
        assert_eq!((a.context(), a.stats.as_ref().unwrap().recent.len()), (None, 1));
        a.server(at(t, 1000), Ok(writing(7)), 0);
        assert_eq!((a.phase(), a.writing_speed()), (Phase::Writing, (None, true)));
        assert!(a.stats.unwrap().recent.is_empty());
    }

    #[test]
    fn history_keeps_time_when_polling_slows_down() {
        let (mut h, t) = (History::default(), Instant::now());
        for (ms, v) in [(0, 1.0), (500, 2.0), (2500, 3.0)] { h.push(at(t, ms), Some(v)); }
        assert_eq!(h.newest(6), [1.0, 2.0, 3.0, 3.0, 3.0, 3.0]);
        h.push(at(t, 2600), None);
        assert!(h.newest(1)[0].is_nan() && h.newest(6).len() == 6 && h.newest(9)[0].is_nan());
        for i in 0..2000 { h.push(at(t, 3000 + i * 500), Some(0.0)); }
        assert_eq!(h.values.len(), KEEP);
    }
}
