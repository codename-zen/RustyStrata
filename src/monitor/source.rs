//! What a running server says about itself, over `GET /api/stats` and `/health`, and the two requests that change it.
use super::state::Action;
use anyhow::{Context, ensure};
use serde::Deserialize;
use std::path::Path;
use std::time::Duration;

/// `GET /api/stats`. Every field is optional: another build of the server may not have it.
#[derive(Clone, Default, Debug, Deserialize)]
#[serde(default)]
pub struct Stats {
    pub model: Option<String>,
    pub device: Option<String>,
    pub loading: Option<bool>,
    pub unloaded: Option<bool>,
    pub state: Option<String>,
    pub ctx: Option<usize>,
    pub vram: Option<(u64, u64)>,
    pub ram_cap: Option<u64>,
    /// Hits and misses, and tried and accepted, since the model loaded.
    pub experts: Option<(u64, u64)>,
    pub drafts: Option<(u64, u64)>,
    pub busy: Option<usize>,
    pub live_tokens: Option<usize>,
    pub live_prompt: Option<usize>,
    /// Without the part taken from the cache, whose size the server only tells afterwards.
    pub live_prompt_read: Option<usize>,
    pub live_prefill_tok_s: Option<f64>,
    pub requests: Option<u64>,
    /// Oldest first.
    pub recent: Vec<Request>,
    pub system: System,
    pub uptime_s: Option<u64>,
}

#[derive(Clone, Default, Debug, Deserialize)]
#[serde(default)]
pub struct System {
    pub cpu_pct: Option<f64>,
    pub ram_total: Option<u64>,
    pub ram_used: Option<u64>,
    /// RAM of the server itself.
    pub rss: Option<u64>,
}

#[derive(Clone, Default, Debug, Deserialize)]
#[serde(default)]
pub struct Request {
    pub at: Option<u64>,
    pub cached_tokens: Option<usize>,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub prefill_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub finish: Option<String>,
}

impl Request {
    pub fn writing(&self) -> Option<f64> { rate(self.completion_tokens?, self.decode_ms?) }

    pub fn reading(&self) -> Option<f64> {
        rate(self.prompt_tokens?.saturating_sub(self.cached_tokens?), self.prefill_ms?)
    }

    pub fn duration(&self) -> Option<Duration> {
        Duration::try_from_secs_f64((self.prefill_ms? + self.decode_ms?) / 1e3).ok()
    }
}

fn rate(tokens: usize, ms: f64) -> Option<f64> { (tokens > 0 && ms > 0.0).then(|| tokens as f64 * 1e3 / ms) }

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Failure {
    Unreachable,
    KeyMissing,
    KeyRefused,
    NotStrata,
}

pub struct Server {
    agent: ureq::Agent,
    url: String,
    key: Option<String>,
}

impl Server {
    pub fn new(url: &str, key: Option<String>) -> anyhow::Result<Server> {
        let url = url.trim_end_matches('/');
        let url = if url.contains("://") { url.to_string() } else { format!("http://{url}") };
        ensure!(url.starts_with("http://") || url.starts_with("https://"), "--url: only http and https addresses");
        ensure!(!url.contains('@'), "--url: give the key with --api-key-file or STRATA_API_KEY, not in the address");
        // A proxy or a redirect would see the key.
        let agent = ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(3))).http_status_as_error(false)
            .proxy(None).max_redirects(0).build().into();
        Ok(Server { agent, url, key })
    }

    /// `host:port`, as shown.
    pub fn address(&self) -> &str { self.url.split("://").nth(1).unwrap_or(&self.url) }

    /// The server runs on this computer, so this computer's sensors are the server's.
    pub fn is_local(&self) -> bool {
        let host = self.address().split('/').next().unwrap_or_default();
        let host = host.rsplit_once(':').filter(|(_, port)| port.bytes().all(|b| b.is_ascii_digit())).map_or(host, |(h, _)| h);
        let host = host.trim_start_matches('[').trim_end_matches(']');
        host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
    }

    fn get(&self, path: &str) -> Result<(u16, String), Failure> {
        let mut r = self.agent.get(format!("{}{path}", self.url));
        if let Some(k) = &self.key { r = r.header("Authorization", format!("Bearer {k}")); }
        let mut r = r.call().map_err(|_| Failure::Unreachable)?;
        let body = r.body_mut().read_to_string().map_err(|_| Failure::Unreachable)?;
        Ok((r.status().as_u16(), body))
    }

    pub fn stats(&self) -> Result<Stats, Failure> {
        match self.get("/api/stats")? {
            (200, body) => {
                let v: serde_json::Value = serde_json::from_str(&body).map_err(|_| Failure::NotStrata)?;
                if v.get("requests").is_none() && v.get("recent").is_none() { return Err(Failure::NotStrata); }
                serde_json::from_value(v).map_err(|_| Failure::NotStrata)
            }
            (401 | 403, _) => Err(if self.key.is_some() { Failure::KeyRefused } else { Failure::KeyMissing }),
            _ => Err(Failure::NotStrata),
        }
    }

    /// Answered once it is done. An unload waits for the running replies, so this has no time limit.
    pub fn act(&self, action: Action) -> Result<(), String> {
        let path = match action { Action::Unload => "/api/unload", Action::Load => "/api/load" };
        let mut r = self.agent.post(format!("{}{path}", self.url)).config().timeout_global(None).build().content_type("application/json");
        if let Some(k) = &self.key { r = r.header("Authorization", format!("Bearer {k}")); }
        let mut r = r.send("{}").map_err(|_| "no answer from the server")?;
        if r.status().is_success() { return Ok(()); }
        let body = r.body_mut().read_to_string().unwrap_or_default();
        let said = serde_json::from_str::<serde_json::Value>(&body).ok().and_then(|v| v["error"]["message"].as_str().map(String::from));
        Err(said.unwrap_or_else(|| format!("the server answered {}", r.status())))
    }

    /// Requests that are open on the server: read, answered or waiting.
    pub fn open_requests(&self) -> Option<usize> {
        let (_, body) = self.get("/health").ok()?;
        serde_json::from_str::<serde_json::Value>(&body).ok()?["waiting"].as_u64().map(|n| n as usize)
    }
}

/// The key from `file`, else from `$STRATA_API_KEY`, the variable the server reads.
pub fn key(file: Option<&Path>) -> anyhow::Result<Option<String>> {
    let key = match file {
        Some(f) => {
            let text = std::fs::read_to_string(f).with_context(|| format!("--api-key-file {}", f.display()))?;
            let key = text.trim_start_matches('\u{feff}').trim().to_string();
            ensure!(!key.is_empty(), "--api-key-file {}: the file is empty", f.display());
            Some(key)
        }
        None => std::env::var("STRATA_API_KEY").ok().map(|k| k.trim().to_string()).filter(|k| !k.is_empty()),
    };
    ensure!(key.as_ref().is_none_or(|k| k.bytes().all(|b| b.is_ascii_graphic())), "the API key has characters a key cannot have (is it the right file?)");
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_with_missing_and_unknown_fields() {
        let s: Stats = serde_json::from_str(r#"{"model": "a", "vram": null, "later": {"x": 1}, "recent": [{"at": 5}]}"#).unwrap();
        assert_eq!(s.model.as_deref(), Some("a"));
        assert!(s.vram.is_none() && s.busy.is_none() && s.system.cpu_pct.is_none());
        assert_eq!((s.recent[0].at, s.recent[0].writing(), s.recent[0].duration()), (Some(5), None, None));
    }

    #[test]
    fn speeds_match_the_server_log() {
        // Its log line: prompt=68565 tok (68463 cached) -> 276 tok in 2.89 s, decode 95.5 tok/s, prefill 201.5 tok/s
        let r = Request { prompt_tokens: Some(68565), cached_tokens: Some(68463), completion_tokens: Some(276),
            prefill_ms: Some(506.3212), decode_ms: Some(2890.964), ..Default::default() };
        assert_eq!(format!("{:.1} {:.1}", r.writing().unwrap(), r.reading().unwrap()), "95.5 201.5");
    }

    #[test]
    fn addresses() {
        let s = |u: &str| Server::new(u, None).unwrap();
        assert_eq!(s("http://127.0.0.1:8080/").address(), "127.0.0.1:8080");
        for u in ["127.0.0.1:8080", "http://localhost", "http://[::1]:9", "https://LOCALHOST:1/x"] { assert!(s(u).is_local(), "{u}"); }
        for u in ["http://10.0.0.2:8080", "http://localhost.example.com", "http://pc:80"] { assert!(!s(u).is_local(), "{u}"); }
        for u in ["ftp://a", "http://key@a"] { assert!(Server::new(u, None).is_err(), "{u}"); }
    }

    #[test]
    fn key_files() {
        let p = std::env::temp_dir().join(format!("strata-monitor-key-{}", std::process::id()));
        std::fs::write(&p, "\u{feff}abc-1\r\n").unwrap();
        assert_eq!(key(Some(&p)).unwrap().as_deref(), Some("abc-1"));
        std::fs::write(&p, "two words").unwrap();
        let e = key(Some(&p)).unwrap_err().to_string();
        std::fs::write(&p, " \n").unwrap();
        assert!(!e.contains("words") && key(Some(&p)).is_err());
        std::fs::remove_file(&p).unwrap();
        assert!(key(Some(&p)).is_err());
    }
}
