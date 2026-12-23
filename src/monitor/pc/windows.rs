use super::{Reading, adl::Adl, dxgi, pdh::Counter};
use std::collections::HashMap;

pub struct Card {
    /// One card can be listed twice, the second time for a virtual display: the busy one is the real one.
    luids: Vec<String>,
    total: u64,
    memory: Option<Counter>,
    load: Option<Counter>,
    adl: Option<Adl>,
}

impl Card {
    pub fn open(name: &str) -> Option<Card> {
        let cards: Vec<_> = dxgi::cards().into_iter().filter(|c| c.name == name).collect();
        Some(Card {
            total: cards.first()?.memory,
            luids: cards.into_iter().map(|c| c.luid).collect(),
            memory: Counter::open(r"\GPU Adapter Memory(*)\Dedicated Usage"),
            load: Counter::open(r"\GPU Engine(*)\Utilization Percentage"),
            adl: Adl::open(name),
        })
    }

    pub fn read(&mut self) -> Reading {
        let mut used = vec![0.0; self.luids.len()];
        let found = self.memory.as_mut().and_then(|m| m.read(|name, v| {
            if let Some(i) = self.luids.iter().position(|l| name.starts_with(l.as_str())) { used[i] += v; }
        }));
        let busiest = (0..used.len()).max_by(|&a, &b| used[a].total_cmp(&used[b])).unwrap_or(0);
        let vram = found.filter(|_| used[busiest] > 0.0).map(|_| (used[busiest] as u64, self.total));
        let sensors = self.adl.as_mut().map(Adl::read).unwrap_or_default();
        Reading { gpu_load: self.load(busiest), vram, gpu_temperature: sensors.temperature, gpu_power: sensors.power }
    }

    /// Like Task Manager: the busiest engine of the card, each summed over all programs.
    fn load(&mut self, card: usize) -> Option<f64> {
        let luid = self.luids[card].as_str();
        let mut engines: HashMap<String, f64> = HashMap::new();
        self.load.as_mut()?.read(|name, v| {
            if let Some(at) = name.find("luid_") && name[at..].starts_with(luid) {
                match engines.get_mut(&name[at..]) {
                    Some(sum) => *sum += v,
                    None => { engines.insert(name[at..].to_string(), v); }
                }
            }
        })?;
        engines.into_values().reduce(f64::max).map(|v| v.min(100.0))
    }
}
