use super::*;
use state::Phase;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

/// Answers each request with `reply(path, authorization)`, until `n` were answered.
fn fake(l: TcpListener, n: usize, reply: impl Fn(&str, &str) -> (&'static str, String) + Send + 'static) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || for c in l.incoming().take(n) {
        let mut c = c.unwrap();
        let mut r = BufReader::new(c.try_clone().unwrap());
        let head: Vec<String> = r.by_ref().lines().map_while(Result::ok).take_while(|l| !l.is_empty()).collect();
        let field = |name: &str| head.iter().find_map(|l| l.to_lowercase().starts_with(name).then(|| l[name.len()..].trim().to_string())).unwrap_or_default();
        let path = head.first().and_then(|l| l.split(' ').nth(1)).unwrap_or_default().to_string();
        let auth = field("authorization:");
        // Closing with an unread body resets the connection on Windows.
        let _ = r.take(field("content-length:").parse().unwrap_or(0)).read_to_end(&mut vec![]);
        let (status, body) = reply(&path, &auth);
        let _ = write!(c, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    })
}

const IDLE_STATS: &str = r#"{"model": "tiny", "state": "idle", "busy": 0, "requests": 0, "recent": []}"#;

#[test]
fn keys_are_sent_and_refused() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let t = fake(l, 3, |_, auth| if auth == "Bearer right" { ("200 OK", IDLE_STATS.into()) } else { ("401 Unauthorized", r#"{"error": {}}"#.into()) });
    let ask = |k: Option<&str>| Server::new(&url, k.map(Into::into)).unwrap().stats();
    assert_eq!(ask(Some("right")).unwrap().model.as_deref(), Some("tiny"));
    assert_eq!(ask(Some("wrong")).unwrap_err(), Failure::KeyRefused);
    assert_eq!(ask(None).unwrap_err(), Failure::KeyMissing);
    t.join().unwrap();
}

#[test]
fn another_server_is_not_taken_for_strata() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let t = fake(l, 3, |path, _| match path { "/a/api/stats" => ("200 OK", "<html>".into()), "/b/api/stats" => ("200 OK", "{}".into()), _ => ("302 Found\r\nLocation: http://127.0.0.1:1/", String::new()) });
    for p in ["a", "b", "c"] { assert_eq!(Server::new(&format!("{url}/{p}"), None).unwrap().stats().unwrap_err(), Failure::NotStrata, "{p}"); }
    t.join().unwrap();
}

#[test]
fn the_server_goes_and_comes_back() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let server = Server::new(&format!("http://{addr}"), None).unwrap();
    let mut app = App::new(server.address());
    let mut ask = || { app.server(Instant::now(), server.stats(), 0); app.phase() };
    let t = fake(l, 1, |_, _| ("200 OK", IDLE_STATS.into()));
    assert_eq!(ask(), Phase::Idle);
    t.join().unwrap();
    assert_eq!(ask(), Phase::Failed(Failure::Unreachable));
    let t = fake(TcpListener::bind(addr).unwrap(), 1, |_, _| ("200 OK", IDLE_STATS.into()));
    assert_eq!(ask(), Phase::Idle);
    t.join().unwrap();
}

#[test]
fn actions_need_the_key_and_say_why_they_failed() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", l.local_addr().unwrap());
    let t = fake(l, 4, |path, auth| match (path, auth) {
        ("/api/unload", "Bearer right") => ("200 OK", "{}".into()),
        ("/api/load", "Bearer right") => ("500 Internal Server Error", r#"{"error": {"message": "out of device memory"}}"#.into()),
        _ => ("401 Unauthorized", r#"{"error": {"message": "missing or wrong API key"}}"#.into()),
    });
    let act = |k: Option<&str>, a| Server::new(&url, k.map(Into::into)).unwrap().act(a);
    assert_eq!(act(Some("right"), Action::Unload), Ok(()));
    assert_eq!(act(Some("right"), Action::Load), Err("out of device memory".into()));
    assert_eq!(act(Some("wrong"), Action::Unload), Err("missing or wrong API key".into()));
    assert_eq!(act(None, Action::Unload), Err("missing or wrong API key".into()));
    t.join().unwrap();
}

#[test]
fn watching_an_unloaded_model_only_reads_the_stats() {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = Server::new(&format!("http://{}", l.local_addr().unwrap()), None).unwrap();
    let (seen, paths) = mpsc::channel();
    let t = fake(l, 3, move |path, _| { seen.send(path.to_string()).unwrap(); ("200 OK", r#"{"model": "tiny", "unloaded": true, "state": "idle", "requests": 0}"#.into()) });
    let ((tx, rx), (ask, asked)) = (mpsc::channel(), mpsc::channel());
    let p = std::thread::spawn(move || poll(&server, &tx, &asked));
    for _ in 0..3 {
        assert!(matches!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), Message::Server(_, Ok(_), 0)));
        ask.send(()).unwrap();
    }
    drop((ask, rx));
    p.join().unwrap();
    t.join().unwrap();
    assert_eq!(paths.iter().collect::<Vec<_>>(), ["/api/stats"; 3]);
}

#[test]
fn queued_requests_are_asked_for_only_while_the_server_works() {
    // The second is the original project's server, which the monitor reads too.
    for service in ["rustystrata", "rustingstrata"] { queued_requests(service); }
}

fn queued_requests(service: &'static str) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let server = Server::new(&format!("http://{}", l.local_addr().unwrap()), None).unwrap();
    let busy = r#"{"model": "tiny", "state": "generating", "busy": 1, "live_tokens": 5, "requests": 0, "recent": []}"#;
    let t = fake(l, 7, move |path, _| ("200 OK", if path == "/health" { format!(r#"{{"status": "ok", "service": "{service}", "waiting": 3}}"#) } else { busy.into() }));
    let ((tx, rx), (_run, stop)) = (mpsc::channel(), mpsc::channel());
    let p = std::thread::spawn(move || poll(&server, &tx, &stop));
    let seen: Vec<usize> = (0..5).map(|_| match rx.recv_timeout(Duration::from_secs(10)).unwrap() { Message::Server(_, Ok(_), n) => n, _ => panic!() }).collect();
    assert_eq!(seen, [0, 0, 0, 0, 2], "{service}");
    drop((_run, rx));
    p.join().unwrap();
    t.join().unwrap();
}
