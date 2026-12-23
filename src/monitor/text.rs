//! One line of the screen: styled pieces with a known width.
use crate::term::paint;

#[derive(Clone, Copy, PartialEq)]
pub enum Style {
    Plain,
    Bold,
    Dim,
    Good,
    Busy,
    Reading,
    Bad,
}

impl Style {
    fn code(self) -> &'static str {
        match self {
            Style::Plain => "",
            Style::Bold => "1",
            Style::Dim => "2",
            Style::Good => "32",
            Style::Busy => "36",
            Style::Reading => "33",
            Style::Bad => "1;31",
        }
    }
}

#[derive(Clone, Default)]
pub struct Line(Vec<(Style, String)>);

impl Line {
    pub fn new(style: Style, text: impl Into<String>) -> Line { Line::default().add(style, text) }

    pub fn add(mut self, style: Style, text: impl Into<String>) -> Line {
        self.0.push((style, text.into()));
        self
    }

    pub fn width(&self) -> usize { self.0.iter().map(|(_, t)| t.chars().count()).sum() }

    /// Spaces up to column `width`; a longer line is cut.
    pub fn pad(self, width: usize) -> Line {
        let mut left = width;
        let mut out = Line::default();
        for (style, text) in self.0 {
            let n = text.chars().count();
            if n > left {
                if left > 0 { out = out.add(style, text.chars().take(left - 1).chain(['…']).collect::<String>()); }
                return out;
            }
            left -= n;
            out = out.add(style, text);
        }
        out.add(Style::Plain, " ".repeat(left))
    }

    pub fn join(mut self, other: Line) -> Line {
        self.0.extend(other.0);
        self
    }

    /// `right` ends at column `width`, or is left out when it does not fit.
    pub fn right(self, right: Line, width: usize) -> Line {
        let room = width.saturating_sub(right.width());
        if self.width() + 2 > room { return self.pad(width); }
        self.pad(room).join(right)
    }

    pub fn render(&self, colour: bool) -> String {
        self.0.iter().map(|(style, text)| {
            // A name from the server must not send commands to the terminal.
            let text: String = text.chars().map(|c| if c.is_control() { '?' } else { c }).collect();
            paint(colour && *style != Style::Plain, style.code(), &text)
        }).collect()
    }
}
