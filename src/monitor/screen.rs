//! The terminal while the monitor runs. It is put back on every way out, a panic included.
use crossterm::{cursor, execute, terminal};
use std::io::{Write, stdout};

pub struct Screen {
    shown: Vec<String>,
    size: (usize, usize),
}

impl Screen {
    pub fn open() -> anyhow::Result<Screen> {
        let before = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore();
            before(info);
            // The other threads would go on without a screen.
            std::process::exit(101);
        }));
        terminal::enable_raw_mode()?;
        let screen = Screen { shown: Vec::new(), size: (0, 0) };
        execute!(stdout(), terminal::EnterAlternateScreen, cursor::Hide, terminal::DisableLineWrap)?;
        Ok(screen)
    }

    /// Columns and rows.
    pub fn size(&self) -> (usize, usize) { terminal::size().map_or((80, 24), |(w, h)| (w.into(), h.into())) }

    /// Writes the lines that changed.
    pub fn show(&mut self, lines: Vec<String>, size: (usize, usize)) -> std::io::Result<()> {
        let mut out = String::new();
        if size != self.size {
            self.shown.clear();
            self.size = size;
            out += "\x1b[2J";
        }
        for (i, l) in lines.iter().enumerate() {
            if self.shown.get(i) != Some(l) { out += &format!("\x1b[{};1H{l}", i + 1); }
        }
        self.shown = lines;
        if out.is_empty() { return Ok(()); }
        // Shown at once by terminals that know synchronized updates; others ignore the marks.
        let mut o = stdout().lock();
        write!(o, "\x1b[?2026h{out}\x1b[?2026l")?;
        o.flush()
    }
}

fn restore() {
    let _ = execute!(stdout(), terminal::EnableLineWrap, cursor::Show, terminal::LeaveAlternateScreen);
    let _ = terminal::disable_raw_mode();
}

impl Drop for Screen {
    fn drop(&mut self) { restore(); }
}
