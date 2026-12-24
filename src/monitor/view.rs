//! The screen as lines of text. `draw` always gives exactly the lines and columns it is asked for.
use super::source::{Failure, Request};
use super::state::{Action, App, History, Phase};
use super::text::{Line, Style::{self, *}};
use crate::term::{braille_rows, format_compact_count as compact, format_count as count};
use std::time::Duration;

const NONE: &str = "n/a";
/// From this width on, graphs and readings stand side by side.
const TWO_COLUMNS: usize = 72;
const GAP: usize = 4;

pub fn draw(app: &App, frozen: bool, width: usize, height: usize, colour: bool) -> Vec<String> {
    let help = Line::new(Dim, match app.offered() {
        _ if frozen => " q quit   Space continue",
        Some(Action::Unload) => " q quit   Space freeze   u unload",
        Some(Action::Load) => " q quit   Space freeze   l load",
        None => " q quit   Space freeze",
    });
    let mut lines = vec![status(app, frozen, width)];
    if height >= 8 { lines.push(header(app, width)); }
    if height >= 12 { lines.push(progress(app, width)); }
    if width >= TWO_COLUMNS { wide(app, width, height, &mut lines); } else { narrow(app, width, height, &mut lines); }

    let body = if height >= 6 { height - 1 } else { height };
    let used = lines.len();
    if used + 2 <= body { lines.extend(requests(app, width, body - used)); }
    lines.resize(body, Line::default());
    if body < height { lines.push(help); }
    lines.into_iter().map(|l| l.pad(width).render(colour)).collect()
}

fn wide(app: &App, width: usize, height: usize, lines: &mut Vec<Line>) {
    let column = (width - 2 - GAP) / 2;
    let beside = |l: Line, r: Line| Line::new(Plain, " ").join(l.pad(column)).add(Plain, " ".repeat(GAP)).join(r.pad(column));
    let rows = match height { 0..18 => 0, h => ((h - 12) / 4).clamp(1, 8) };
    let (w, r) = (app.writing.newest(column * 2), app.reading.newest(column * 2));
    lines.push(beside(speed_title("Writing", app.writing_speed(), &w, column), speed_title("Reading", app.reading_speed(), &r, column)));
    for (w, r) in braille_rows(&w, column, rows, None).into_iter().zip(braille_rows(&r, column, rows, None)) {
        lines.push(beside(Line::new(Busy, w), Line::new(Reading, r)));
    }
    if height >= 18 { lines.push(Line::default()); }
    let m = meters(app);
    for i in 0..m.len().div_ceil(2) {
        let right = m.get(i + m.len().div_ceil(2)).map(|m| m.line(column)).unwrap_or_default();
        lines.push(beside(m[i].line(column), right));
    }
    if height >= 18 { lines.push(Line::default()); }
}

fn narrow(app: &App, width: usize, height: usize, lines: &mut Vec<Line>) {
    let column = width.saturating_sub(2);
    let indent = |l: Line| Line::new(Plain, " ").join(l);
    for (label, speed) in [("Writing", app.writing_speed()), ("Reading", app.reading_speed())] {
        lines.push(indent(speed_title(label, speed, &[], column)));
    }
    if height >= 20 { lines.push(Line::default()); }
    lines.extend(meters(app).iter().map(|m| indent(m.line(column))));
    if height >= 20 { lines.push(Line::default()); }
}

fn status(app: &App, frozen: bool, width: usize) -> Line {
    let tokens = |n: usize| format!("{} token{}", count(n), if n == 1 { "" } else { "s" });
    let live = |f: fn(&super::source::Stats) -> Option<usize>| app.live(f);
    let (style, word, detail) = match app.phase() {
        Phase::Connecting => (Dim, "Connecting", String::new()),
        Phase::Failed(Failure::Unreachable) => (Bad, "Not reachable", format!("no answer from {}, trying again", app.address)),
        Phase::Failed(Failure::KeyMissing) => (Bad, "Key needed", "use --api-key-file PATH or set STRATA_API_KEY".into()),
        Phase::Failed(Failure::KeyRefused) => (Bad, "Wrong key", "the server needs its admin key".into()),
        Phase::Failed(Failure::NotStrata) => (Bad, "Unknown answer", format!("{} is not a RustyStrata server with statistics", app.address)),
        Phase::Reading | Phase::Writing | Phase::Working if app.pending == Some(Action::Unload) => (Reading, "Unloading", "after the running reply".into()),
        _ if app.pending == Some(Action::Unload) => (Reading, "Unloading", "the model".into()),
        _ if app.pending == Some(Action::Load) => (Reading, "Loading", "the model".into()),
        Phase::Loading => (Reading, "Loading", "the model".into()),
        _ if let Some((action, why)) = &app.refused && app.offered() == Some(*action) =>
            (Bad, if *action == Action::Load { "Not loaded" } else { "Not unloaded" }, why.clone()),
        Phase::Unloaded => (Dim, "Unloaded", "the next request loads the model".into()),
        Phase::NoModel => (Dim, "No model", String::new()),
        Phase::Idle => (Good, "Idle", String::new()),
        Phase::Reading => (Reading, "Reading", format!("a prompt of {}", tokens(live(|s| s.live_prompt)))),
        Phase::Writing => (Busy, "Writing", format!("{} so far", tokens(live(|s| s.live_tokens)))),
        Phase::Working => (Busy, "Working", String::new()),
    };
    let mut l = Line::new(style, format!(" ● {word}"));
    if !detail.is_empty() { l = l.add(Plain, format!("  {detail}")); }
    if app.waiting > 0 && !matches!(app.phase(), Phase::Failed(_)) { l = l.add(Reading, format!("  {} queued", app.waiting)); }
    if frozen { l.right(Line::new(Bold, "FROZEN "), width) } else { l }
}

fn header(app: &App, width: usize) -> Line {
    let s = app.stats.as_ref();
    let model = s.and_then(|s| s.model.as_deref()).unwrap_or("RustyStrata");
    let up = s.and_then(|s| s.uptime_s).map_or(String::new(), |up| match (up / 3600, up / 60 % 60) {
        (0, m) => format!("  up {m} min"),
        (h, m) => format!("  up {h} h {m} min"),
    });
    Line::new(Bold, format!(" {model}")).right(Line::new(Dim, format!("{}{up} ", app.address)), width)
}

fn progress(app: &App, width: usize) -> Line {
    let (total, read) = (app.live(|s| s.live_prompt), app.live(|s| s.live_prompt_read));
    if app.phase() != Phase::Reading || total == 0 { return Line::default(); }
    let text = format!(" {} read ", count(read));
    let room = width.saturating_sub(text.chars().count() + 1);
    bar(Line::new(Plain, text), read as f64 / total as f64, room, Reading)
}

fn bar(line: Line, part: f64, width: usize, style: Style) -> Line {
    let full = (part.clamp(0.0, 1.0) * width as f64).round() as usize;
    line.add(style, "━".repeat(full)).add(Dim, "─".repeat(width - full))
}

fn speed_title(label: &str, (rate, now): (Option<f64>, bool), shown: &[f64], width: usize) -> Line {
    let l = Line::new(Dim, format!("{label:<12}")).add(Bold, rate.map_or(NONE.into(), tok_s));
    let l = if now || rate.is_none() { l } else { l.add(Dim, "  last request") };
    let best = shown.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
    if best > 0.0 { l.right(Line::new(Dim, format!("peak {}", count(best.round() as usize))), width) } else { l }
}

fn tok_s(v: f64) -> String { if v >= 1000.0 { format!("{} tok/s", count(v.round() as usize)) } else { format!("{v:.1} tok/s") } }

enum Shape<'a> {
    Bar(Option<f64>),
    /// With the top of the scale, which a higher value raises.
    Graph(&'a History, f64),
}

struct Meter<'a> {
    label: &'static str,
    value: Option<String>,
    shape: Shape<'a>,
}

impl Meter<'_> {
    fn line(&self, width: usize) -> Line {
        const TEXT: usize = 29;
        let l = Line::new(Dim, format!("{:<12}", self.label));
        let l = match &self.value { Some(v) => l.add(Plain, format!("{v:>15}  ")), None => l.add(Dim, format!("{NONE:>15}  ")) };
        let room = width.saturating_sub(TEXT);
        match &self.shape {
            _ if self.value.is_none() => l,
            Shape::Bar(Some(part)) => bar(l, *part, room, if *part > 0.95 { Reading } else { Good }),
            Shape::Bar(None) => l,
            Shape::Graph(h, top) => {
                let values = h.newest(room * 2);
                let top = values.iter().copied().fold(*top, f64::max);
                l.add(Good, braille_rows(&values, room, 1, Some(top)).remove(0))
            }
        }
    }
}

fn meters(app: &App) -> Vec<Meter<'_>> {
    let s = app.stats.clone().unwrap_or_default();
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let of = |label, v: Option<(u64, u64)>| Meter { label,
        value: v.map(|(u, t)| if gb(t) < 100.0 { format!("{:.1} / {:.1} GB", gb(u), gb(t)) } else { format!("{:.0} / {:.0} GB", gb(u), gb(t)) }),
        shape: Shape::Bar(v.filter(|v| v.1 > 0).map(|(u, t)| u as f64 / t as f64)) };
    let percent = |label, v: Option<(u64, u64)>| {
        let part = v.filter(|v| v.1 > 0).map(|(n, all)| n as f64 / all as f64);
        Meter { label, value: part.map(|p| format!("{:.1} %", 100.0 * p)), shape: Shape::Bar(part) }
    };
    let graph = |label, v: Option<f64>, unit: &str, h, top| Meter { label, value: v.map(|v| format!("{v:.0} {unit}")), shape: Shape::Graph(h, top) };
    let context = app.context();
    vec![
        graph("GPU load", app.pc.gpu_load, "%", &app.gpu_load, 100.0),
        of("GPU memory", app.vram()),
        graph("GPU temp", app.pc.gpu_temperature, "°C", &app.gpu_temperature, 100.0),
        graph("GPU power", app.pc.gpu_power, "W", &app.gpu_power, 300.0),
        graph("CPU load", s.system.cpu_pct, "%", &app.cpu, 100.0),
        of("System RAM", s.system.ram_used.zip(s.system.ram_total)),
        of("Server RAM", s.system.rss.zip(s.system.ram_total)),
        Meter { label: "Context", value: context.map(|(u, t)| format!("{} / {}", compact(u), compact(t))), shape: Shape::Bar(context.map(|(u, t)| u as f64 / t as f64)) },
        percent("Expert hits", s.experts.map(|(hit, miss)| (hit, hit + miss))),
        percent("Drafts used", s.drafts.map(|(tried, accepted)| (accepted, tried))),
    ]
}

/// The table's columns with their widths, the least important last.
const COLUMNS: [(&str, usize); 7] = [("Time", 8), ("Prompt", 8), ("Reply", 7), ("tok/s", 6), ("Ended", 9), ("Cached", 8), ("Took", 8)];
const ORDER: [usize; 7] = [0, 1, 5, 2, 3, 6, 4];

fn requests(app: &App, width: usize, height: usize) -> Vec<Line> {
    let recent = app.stats.as_ref().map(|s| &s.recent[..]).unwrap_or_default();
    let shown = (1..=COLUMNS.len()).rev().find(|&n| COLUMNS[..n].iter().map(|c| c.1 + 2).sum::<usize>() < width).unwrap_or(1);
    let spare = width.saturating_sub(COLUMNS[..shown].iter().map(|c| c.1 + 2).sum::<usize>() + 1);
    let wider = (spare / shown).min(6);
    let row = |cells: [String; 7], style| {
        let text = ORDER.iter().filter(|&&c| c < shown).map(|&c| {
            let w = COLUMNS[c].1 + if c == 0 { 0 } else { wider };
            if c == 0 || c == 4 { format!("  {:<w$}", cells[c]) } else { format!("  {:>w$}", cells[c]) }
        }).collect::<String>();
        Line::new(style, text.get(1..).unwrap_or_default())
    };
    let mut out = vec![row(COLUMNS.map(|c| c.0.into()), Dim)];
    if recent.is_empty() { out.push(Line::new(Dim, " No requests yet")); }
    let offset = local_offset();
    out.extend(recent.iter().rev().map(|r| row(cells(r, offset), if matches!(r.finish.as_deref(), Some("error" | "cut")) { Reading } else { Plain })));
    out.truncate(height);
    out
}

fn cells(r: &Request, offset: i64) -> [String; 7] {
    let n = |v: Option<usize>| v.map_or(NONE.into(), count);
    [
        r.at.map_or(NONE.into(), |t| hms((t as i64 + offset).rem_euclid(86400))),
        n(r.prompt_tokens),
        n(r.completion_tokens),
        r.writing().map_or("-".into(), |v| format!("{v:.1}")),
        match r.finish.as_deref() {
            Some("stop") => "done",
            Some("length") => "limit",
            Some("tool_calls") => "tool call",
            Some("cut") => "cancelled",
            Some("error") => "error",
            Some("") | None => NONE,
            Some(other) => other,
        }.into(),
        n(r.cached_tokens),
        r.duration().map_or(NONE.into(), took),
    ]
}

fn took(d: Duration) -> String {
    let s = d.as_secs();
    if s < 60 { format!("{:.1} s", d.as_secs_f64()) } else { format!("{}m {:02}s", s / 60, s % 60) }
}

fn hms(s: i64) -> String { format!("{:02}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) }

/// Seconds that this computer's clock is ahead of UTC.
fn local_offset() -> i64 {
    let (h, m, s) = crate::term::local_hms();
    let utc = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64);
    let ahead = (h * 3600 + m * 60 + s) as i64 - utc.rem_euclid(86400);
    (ahead as f64 / 60.0).round() as i64 * 60
}

#[cfg(test)]
#[path = "view_tests.rs"]
mod tests;
