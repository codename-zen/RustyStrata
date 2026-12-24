//! `rustystrata monitor`: one screen about a server that already runs. It asks with GET requests, one at a time, and only the keys
//! `u` and `l` change something there: they unload the model and load it again.
mod pc;
mod screen;
mod source;
mod state;
mod text;
mod view;

use anyhow::ensure;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use source::{Failure, Server, Stats};
use state::{Action, App};
use std::io::IsTerminal;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

const BUSY: Duration = Duration::from_millis(500);
const IDLE: Duration = Duration::from_secs(2);
const REFUSED: Duration = Duration::from_secs(5);
const SENSORS: Duration = Duration::from_secs(1);
/// Every how many answers a busy server is asked how many requests wait.
const ASK_WAITING: u32 = 4;

enum Message {
    Server(Instant, Result<Stats, Failure>, usize),
    Pc(Instant, pc::Reading),
    Key(KeyCode, KeyModifiers),
    Done(Action, Result<(), String>),
    Resized,
    InputClosed,
}

pub fn run(url: &str, key_file: Option<&Path>) -> anyhow::Result<()> {
    let server = Arc::new(Server::new(url, source::key(key_file)?)?);
    ensure!(std::io::stdout().is_terminal() && std::io::stdin().is_terminal(), "monitor needs a terminal");
    let colour = crate::term::out();
    let mut app = App::new(server.address());

    let mut screen = screen::Screen::open()?;
    let (tx, rx) = mpsc::channel();
    // Dropping these ends the threads.
    let (ask, asked) = mpsc::channel::<()>();
    let (card, cards) = mpsc::channel::<String>();
    let local = server.is_local();
    spawn("monitor-server", { let (server, tx) = (server.clone(), tx.clone()); move || poll(&server, &tx, &asked) })?;
    let sensors = spawn("monitor-sensors", { let tx = tx.clone(); move || sample(&cards, &tx) })?;
    spawn("monitor-keys", { let tx = tx.clone(); move || keys(&tx) })?;

    let mut frozen: Option<App> = None;
    let mut followed: Option<String> = None;
    loop {
        let size = screen.size();
        screen.show(view::draw(frozen.as_ref().unwrap_or(&app), frozen.is_some(), size.0, size.1, colour), size)?;
        match rx.recv()? {
            Message::Server(at, answer, waiting) => {
                if local && let Ok(s) = &answer && s.device != followed && let Some(name) = &s.device {
                    followed = s.device.clone();
                    let _ = card.send(name.clone());
                }
                app.server(at, answer, waiting);
            }
            Message::Pc(at, r) => app.pc(at, r),
            Message::Key(KeyCode::Char('q' | 'Q'), _) => break,
            Message::Key(KeyCode::Char('c'), m) if m.contains(KeyModifiers::CONTROL) => break,
            Message::Key(KeyCode::Char(' '), _) => frozen = if frozen.is_some() { None } else { Some(app.clone()) },
            Message::Key(KeyCode::Char(c), _) if frozen.is_none() => if let Some(action) = app.press(c) {
                let (server, tx) = (server.clone(), tx.clone());
                spawn("monitor-action", move || { let _ = tx.send(Message::Done(action, server.act(action))); })?;
            },
            Message::Done(action, result) => {
                app.done(action, result);
                let _ = ask.send(());
            }
            Message::Key(..) | Message::Resized => {}
            Message::InputClosed => break,
        }
    }
    drop(screen);
    // The driver's sensor session is closed before the process ends.
    drop(card);
    let _ = sensors.join();
    Ok(())
}

fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> std::io::Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new().name(name.into()).stack_size(512 << 10).spawn(f)
}

/// Asks the server until `asked` closes: twice a second while it works, less often while it does not, and at once for a
/// message in `asked`.
fn poll(server: &Server, tx: &Sender<Message>, asked: &Receiver<()>) {
    let (mut turn, mut open, mut waiting) = (0u32, 0usize, 0usize);
    loop {
        let answer = server.stats();
        let busy = answer.as_ref().map_or(0, |s| s.busy.unwrap_or(0));
        let working = answer.as_ref().is_ok_and(|s| busy > 0 || s.loading == Some(true));
        if !working { (turn, open, waiting) = (0, 0, 0); } else {
            if turn.is_multiple_of(ASK_WAITING) {
                // Twice in a row, because another program's short request also counts as open.
                let now = server.open_requests().unwrap_or(0).saturating_sub(busy);
                waiting = now.min(open);
                open = now;
            }
            turn += 1;
        }
        let pause = match answer {
            Ok(_) if working => BUSY,
            Err(Failure::KeyMissing | Failure::KeyRefused | Failure::NotStrata) => REFUSED,
            _ => IDLE,
        };
        if tx.send(Message::Server(Instant::now(), answer, waiting)).is_err() { return; }
        if asked.recv_timeout(pause) == Err(RecvTimeoutError::Disconnected) { return; }
    }
}

fn sample(cards: &Receiver<String>, tx: &Sender<Message>) {
    let mut sampler = pc::Sampler::default();
    // Without a card there is nothing to read, so this thread sleeps until the server names one.
    let Ok(mut name) = cards.recv() else { return };
    loop {
        sampler.follow(&name);
        name = loop {
            match cards.recv_timeout(SENSORS) {
                Ok(other) => break other,
                Err(RecvTimeoutError::Disconnected) => return,
                Err(RecvTimeoutError::Timeout) => if tx.send(Message::Pc(Instant::now(), sampler.read())).is_err() { return; },
            }
        };
    }
}

fn keys(tx: &Sender<Message>) {
    loop {
        let m = match event::read() {
            Ok(Event::Key(k)) if k.kind == KeyEventKind::Press => Message::Key(k.code, k.modifiers),
            Ok(Event::Resize(..)) => Message::Resized,
            Ok(_) => continue,
            Err(_) => Message::InputClosed,
        };
        let closed = matches!(m, Message::InputClosed);
        if tx.send(m).is_err() || closed { return; }
    }
}

#[cfg(test)]
#[path = "server_tests.rs"]
mod tests;
