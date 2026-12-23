//! `rustystrata update`: replaces the running binary with the newest GitHub release, and the one-line notice
//! `serve` prints at start when a newer release is out. `STRATA_NO_UPDATE_CHECK=1` turns the notice off.

use anyhow::{Context, bail, ensure};
use std::io::{Read, Write};
use std::time::Duration;

const LATEST: &str = "https://api.github.com/repos/codename-zen/RustyStrata/releases/latest";
/// Every release page and download of this project starts with this.
const RELEASES: &str = "https://github.com/codename-zen/RustyStrata/releases";

/// The release asset for this platform, as the release workflow names it.
const ASSET: Option<&str> = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    Some("rustystrata-linux-x86_64")
} else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
    Some("rustystrata-windows-x86_64.exe")
} else {
    None
};

fn agent(whole: Duration) -> ureq::Agent {
    let s = Some(Duration::from_secs(60));
    ureq::Agent::config_builder().timeout_connect(Some(Duration::from_secs(15))).timeout_recv_response(s)
        .timeout_per_read(s).timeout_global(Some(whole)).user_agent("rustystrata-update").build().into()
}

/// "v1.2.10" or "1.2.10" as numbers, so 1.2.10 is newer than 1.2.9.
fn version(s: &str) -> Option<Vec<u64>> { s.trim_start_matches('v').split('.').map(|p| p.parse().ok()).collect() }

fn newer(tag: &str, have: &str) -> bool { matches!((version(tag), version(have)), (Some(a), Some(b)) if a > b) }

/// `url` is below `RELEASES`. GitHub ignores case in the owner and the name of a repository.
fn ours(url: &str) -> bool {
    url.get(..RELEASES.len()).is_some_and(|p| p.eq_ignore_ascii_case(RELEASES)) && url[RELEASES.len()..].starts_with('/')
}

/// The latest release's tag, with the download URL and size of this platform's binary if it has one. `None` before the
/// first release, which GitHub answers with a 404.
fn latest(url: &str, whole: Duration) -> anyhow::Result<Option<(String, Option<(String, u64)>)>> {
    let mut r = match agent(whole).get(url).header("Accept", "application/vnd.github+json").call() {
        Err(ureq::Error::StatusCode(404)) => return Ok(None),
        r => r.context("ask GitHub for the latest release")?,
    };
    let v: serde_json::Value = serde_json::from_str(&r.body_mut().read_to_string()?)?;
    let tag = v["tag_name"].as_str().context("the release has no tag")?.to_string();
    ensure!(v["html_url"].as_str().is_some_and(ours), "GitHub answered with a release of another project; nothing was changed");
    let asset = v["assets"].as_array().into_iter().flatten().find(|a| Some(a["name"].as_str().unwrap_or("")) == ASSET)
        .and_then(|a| Some((a["browser_download_url"].as_str().filter(|u| ours(u))?.to_string(), a["size"].as_u64()?)));
    Ok(Some((tag, asset)))
}

/// A binary a package manager put in place (/usr/bin, winget's portable folder) is
/// updated by that package manager, so `update` leaves it alone.
fn managed(exe: &std::path::Path) -> bool {
    let p = exe.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
    p.starts_with("/usr/") || p.starts_with("/opt/") || p.contains("/winget/packages/") || p.contains("/scoop/apps/")
}

fn exe() -> anyhow::Result<std::path::PathBuf> {
    let e = std::env::current_exe().context("find the running binary")?;
    Ok(e.canonicalize().unwrap_or(e))
}

/// The line that says a newer release is out, and how to get it.
fn out_line(tag: &str) -> String {
    let how = if exe().is_ok_and(|e| managed(&e)) { "update it with your package manager" } else { "run `rustystrata update` to install it" };
    format!("RustyStrata {tag} is out (this is {}): {how}", env!("CARGO_PKG_VERSION"))
}

/// Prints one line if a newer release is out. It runs on its own thread and gives up after 5 s, so a machine
/// without internet starts as before.
pub fn notice() {
    if std::env::var("STRATA_NO_UPDATE_CHECK").is_ok_and(|v| v == "1") || ASSET.is_none() { return; }
    std::thread::spawn(|| {
        if let Ok(Some((tag, Some(_)))) = latest(LATEST, Duration::from_secs(5)) && newer(&tag, env!("CARGO_PKG_VERSION")) {
            crate::say!("{}", out_line(&tag));
        }
    });
}

/// Downloads the newest release next to the running binary and swaps it in. The old binary is kept as `<exe>.old`
/// until the next update: Windows cannot delete a running exe, but it can rename it.
pub fn run(check: bool) -> anyhow::Result<()> {
    let have = env!("CARGO_PKG_VERSION");
    let Some((tag, asset)) = latest(LATEST, Duration::from_secs(60))? else {
        crate::say!("RustyStrata has no releases yet (this is {have}). To update a source build: git pull, then cargo build --release --locked");
        return Ok(());
    };
    if !newer(&tag, have) {
        crate::say!("RustyStrata {have} is the newest release");
        return Ok(());
    }
    if check {
        crate::say!("{}", out_line(&tag));
        return Ok(());
    }
    let exe = exe()?;
    if managed(&exe) {
        bail!("{} was installed by a package manager; update it with that, \
               so the package manager knows the new version", exe.display());
    }
    let Some((url, size)) = asset else {
        bail!("release {tag} has no binary for this platform; build it from source or see {RELEASES}");
    };
    let (new, old) = (exe.with_extension("new"), exe.with_extension("old"));
    let _ = std::fs::remove_file(&old);
    crate::say!("downloading RustyStrata {tag} ({:.1} MB)", size as f64 / 1e6);
    let r = agent(Duration::from_secs(1800)).get(&url).call().with_context(|| format!("download {url}"))?;
    let mut out = std::fs::File::create(&new).with_context(|| format!("write {} (is the folder writable?)", new.display()))?;
    let (mut rd, mut buf, mut got) = (r.into_body().into_reader(), vec![0; 1 << 20], 0u64);
    loop {
        let n = rd.read(&mut buf).context("download")?;
        if n == 0 { break; }
        out.write_all(&buf[..n])?;
        got += n as u64;
    }
    drop(out);
    if got != size {
        let _ = std::fs::remove_file(&new);
        bail!("received {got} of {size} bytes; nothing was changed");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755))?;
    }
    std::fs::rename(&exe, &old).with_context(|| format!("move {} aside", exe.display()))?;
    if let Err(e) = std::fs::rename(&new, &exe) {
        let _ = std::fs::rename(&old, &exe);
        return Err(e).with_context(|| format!("put the new binary at {}", exe.display()));
    }
    ensure!(exe.exists(), "{} is missing after the update", exe.display());
    crate::say!("updated {have} -> {tag}: {}", exe.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_as_numbers() {
        assert!(newer("v1.3.10", "1.3.9"));
        assert!(newer("v1.4.0", "1.3.4"));
        assert!(!newer("v1.3.4", "1.3.4"));
        assert!(!newer("v1.3.3", "1.3.4"));
        assert!(!newer("nightly", "1.3.4"));
    }

    /// Asks a local server that answers once with `status` and `body`.
    fn ask(status: &str, body: String) -> anyhow::Result<Option<(String, Option<(String, u64)>)>> {
        use std::io::{BufRead, BufReader};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/latest", l.local_addr().unwrap());
        let status = status.to_string();
        let t = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            let n = BufReader::new(c.try_clone().unwrap()).lines().map_while(Result::ok).take_while(|l| !l.is_empty()).count();
            assert!(n > 0);
            write!(c, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        });
        let r = latest(&url, Duration::from_secs(10));
        t.join().unwrap();
        r
    }

    /// GitHub's answer for release `tag` of `page`'s repository, with this platform's binary at `files`.
    fn release(tag: &str, page: &str, files: &str) -> String {
        let name = ASSET.unwrap_or("none");
        serde_json::json!({"tag_name": tag, "html_url": format!("https://github.com/{page}/releases/tag/{tag}"),
            "assets": [{"name": name, "size": 7, "browser_download_url": format!("https://github.com/{files}/releases/download/{tag}/{name}")}]}).to_string()
    }

    #[test]
    fn only_this_project_is_asked() {
        assert_eq!(LATEST, "https://api.github.com/repos/codename-zen/RustyStrata/releases/latest");
        assert!(ASSET.is_none_or(|a| a.starts_with("rustystrata-")));
        assert!(ours("https://github.com/codename-zen/rustystrata/releases/tag/v2.0.0"));
        assert!(!ours("https://github.com/codename-zen/RustyStrata/releases-of-someone/x"));
        assert!(!ours("https://github.com/RustingStudio/RustingStrata/releases/tag/v2.0.0"));
    }

    #[test]
    fn no_release_is_not_an_error() {
        assert!(ask("404 Not Found", r#"{"message": "Not Found"}"#.into()).unwrap().is_none());
        assert!(ask("500 Internal Server Error", "{}".into()).is_err());
    }

    #[test]
    fn a_newer_release_is_found() {
        let (tag, asset) = ask("200 OK", release("v9.0.0", "codename-zen/RustyStrata", "codename-zen/RustyStrata")).unwrap().unwrap();
        assert!(newer(&tag, env!("CARGO_PKG_VERSION")));
        assert_eq!(asset.map(|a| a.1), ASSET.map(|_| 7));
    }

    #[test]
    fn a_release_of_another_repository_is_refused() {
        let theirs = "RustingStudio/RustingStrata";
        assert!(ask("200 OK", release("v9.0.0", theirs, theirs)).unwrap_err().to_string().contains("another project"));
        let (_, asset) = ask("200 OK", release("v9.0.0", "codename-zen/RustyStrata", theirs)).unwrap().unwrap();
        assert!(asset.is_none(), "a file from another repository is never downloaded");
    }

    #[test]
    fn package_manager_installs_are_left_alone() {
        use std::path::Path;
        assert!(managed(Path::new("/usr/bin/rustystrata")));
        assert!(managed(Path::new(r"C:\Users\a\AppData\Local\Microsoft\WinGet\Packages\x\rustystrata.exe")));
        assert!(!managed(Path::new("/home/a/.local/bin/rustystrata")));
        assert!(!managed(Path::new(r"C:\Users\a\AppData\Local\Programs\RustyStrata\rustystrata.exe")));
    }
}
