use super::*;
use crate::monitor::{pc::Reading as Pc, source::{Stats, System}};
use std::time::Instant;

const GB: u64 = 1 << 30;

fn request() -> Request {
    Request { at: Some(1798008522), prompt_tokens: Some(68875), cached_tokens: Some(68841), completion_tokens: Some(153),
        prefill_ms: Some(214.056), decode_ms: Some(1391.3), finish: Some("tool_calls".into()) }
}

fn stats(state: &str) -> Stats {
    Stats { model: Some("tiny-model".into()), state: Some(state.into()), busy: Some((state != "idle") as usize), ctx: Some(262144),
        live_prompt: Some(4000), live_prompt_read: Some(1000), live_tokens: Some(if state == "generating" { 1204 } else { 0 }), live_prefill_tok_s: Some(2150.0),
        experts: Some((840, 160)), drafts: Some((200, 150)), requests: Some(3), recent: vec![request(); 30], uptime_s: Some(3700),
        system: System { cpu_pct: Some(21.8), ram_total: Some(32 * GB), ram_used: Some(28 * GB), rss: Some(16 * GB) }, ..Default::default() }
}

fn app(state: &str) -> App {
    let mut a = App::new("127.0.0.1:8080");
    let t = Instant::now();
    let mut before = stats(state);
    before.live_tokens = before.live_tokens.map(|n| n.saturating_sub(48));
    a.server(t, Ok(before), 0);
    a.server(t + Duration::from_millis(500), Ok(stats(state)), 2);
    a.pc(t, Pc { gpu_load: Some(87.0), vram: Some((14 * GB, 16 * GB)), gpu_temperature: Some(61.0), gpu_power: Some(212.0) });
    a
}

fn plain(a: &App, w: usize, h: usize) -> String {
    let lines = draw(a, false, w, h, false);
    assert_eq!(lines.len(), h, "{w}x{h}");
    for l in &lines { assert_eq!(l.chars().count(), w, "{w}x{h}: {l:?}"); }
    lines.join("\n")
}

#[test]
fn everything_fits_at_80x24() {
    let s = plain(&app("generating"), 80, 24);
    for part in ["● Writing  1,204 tokens so far  2 queued", "tiny-model", "127.0.0.1:8080  up 1 h 1 min", "96.0 tok/s", "2,150 tok/s", "peak 96",
        "87 %", "14.0 / 16.0 GB", "61 °C", "212 W", "22 %", "28.0 / 32.0 GB", "5,204 / 262.1k", "84.0 %", "75.0 %", "68,875", "68,841", "110.0", "1.6 s", "tool call", "q quit"] {
        assert!(s.contains(part), "{part}\n{s}");
    }
    assert!(s.matches("tool call").count() >= 8, "{s}");
    assert!(!s.contains('\x1b') && !s.contains("n/a"), "{s}");
}

#[test]
fn more_room_shows_more_at_120x30() {
    let s = plain(&app("generating"), 120, 30);
    assert!(s.matches("tool call").count() >= 13, "{s}");
}

#[test]
fn any_size_is_filled_exactly() {
    for state in ["idle", "reading", "generating"] {
        let a = app(state);
        for w in (1..130).chain([400]) { for h in 1..60 { plain(&a, w, h); } }
    }
    assert!(plain(&app("generating"), 30, 5).contains("Writing     96.0 tok/s"));
    assert!(plain(&app("generating"), 40, 24).contains("tool call") || plain(&app("generating"), 40, 24).contains("68,875"));
}

#[test]
fn a_prompt_shows_its_progress() {
    let s = plain(&app("reading"), 80, 24);
    assert!(s.contains("● Reading  a prompt of 4,000 tokens") && s.contains(" 1,000 read "), "{s}");
    let bar = s.lines().nth(2).unwrap();
    assert_eq!((bar.matches('━').count() as f64 / bar.matches(['━', '─']).count() as f64 * 100.0).round(), 25.0, "{bar}");
}

#[test]
fn missing_values_are_not_zero() {
    let mut a = App::new("x");
    a.server(Instant::now(), Ok(Stats { model: Some("m".into()), recent: vec![Request::default()], ..Default::default() }), 0);
    let s = plain(&a, 80, 24);
    for label in ["Writing", "GPU load", "GPU memory", "GPU temp", "GPU power", "CPU load", "System RAM", "Used RAM", "Context", "Expert hits", "Drafts used"] {
        let rest = s.split(label).nth(1).unwrap_or_else(|| panic!("{label}\n{s}"));
        assert!(rest.trim_start().starts_with("n/a"), "{label}\n{s}");
    }
}

#[test]
fn failures_say_what_to_do() {
    let mut a = app("idle");
    for (f, text) in [(Failure::Unreachable, "Not reachable  no answer from 127.0.0.1:8080, trying again"),
        (Failure::KeyMissing, "Key needed  use --api-key-file PATH or set STRATA_API_KEY"), (Failure::KeyRefused, "Wrong key  the server needs its admin key"),
        (Failure::NotStrata, "Unknown answer  127.0.0.1:8080 is not a RustyStrata server")] {
        a.server(Instant::now(), Err(f), 0);
        assert!(plain(&a, 80, 24).contains(text), "{text}");
    }
}

#[test]
fn the_footer_and_the_state_follow_the_model() {
    let mut a = app("generating");
    let see = |a: &App, state: &str, key: &str| {
        let s = plain(a, 80, 24);
        assert!(s.contains(state) && s.lines().last().unwrap().trim_end() == format!(" q quit   Space freeze{key}"), "{state}\n{s}");
    };
    see(&a, "● Writing", "   u unload");
    assert!(!draw(&a, true, 80, 24, false).join("").contains("u unload"));
    a.press('u');
    see(&a, "● Unloading  after the running reply", "");
    a.server(Instant::now(), Ok(stats("idle")), 0);
    see(&a, "● Unloading  the model", "");
    a.done(Action::Unload, Ok(()));
    see(&a, "● Unloaded  the next request loads the model", "   l load");
    a.press('l');
    see(&a, "● Loading  the model", "");
    a.done(Action::Load, Err("out of device memory".into()));
    see(&a, "● Not loaded  out of device memory", "   l load");
}

#[test]
fn a_name_cannot_control_the_terminal() {
    let mut a = App::new("x");
    a.server(Instant::now(), Ok(Stats { model: Some("a\x1b[2Jb".into()), ..Default::default() }), 0);
    assert!(plain(&a, 80, 24).contains("a?[2Jb"));
    assert!(draw(&a, true, 80, 24, true).join("").contains("\x1b[1mFROZEN \x1b[0m"));
}
