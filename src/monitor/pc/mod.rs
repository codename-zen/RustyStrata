//! Readings of this computer. `None` is a value it does not offer.
#[cfg(windows)]
mod adl;
#[cfg(windows)]
mod dxgi;
#[cfg(windows)]
mod pdh;
#[cfg(windows)]
mod windows;

#[derive(Clone, Default, Debug, PartialEq)]
pub struct Reading {
    pub gpu_load: Option<f64>,
    /// Bytes in use by all programs, and in total.
    pub vram: Option<(u64, u64)>,
    pub gpu_temperature: Option<f64>,
    pub gpu_power: Option<f64>,
}

/// The sensors of the card the server runs on.
#[derive(Default)]
pub struct Sampler {
    #[cfg(windows)]
    card: Option<windows::Card>,
}

impl Sampler {
    /// Follows the card called `name`; one this computer does not have gives no readings.
    pub fn follow(&mut self, name: &str) {
        #[cfg(windows)]
        {
            self.card = windows::Card::open(name);
        }
        #[cfg(not(windows))]
        let _ = name;
    }

    pub fn read(&mut self) -> Reading {
        #[cfg(windows)]
        if let Some(c) = &mut self.card { return c.read(); }
        Reading::default()
    }
}
