use super::super::kv_host::{tests::{lock, prompt, toy, with_model}, STEP};
use super::*;
use std::process::Command;

const GB: u64 = 1 << 30;

struct Folder(PathBuf);
impl Folder {
    fn new(tag: &str) -> Folder {
        let d = std::env::temp_dir().join(format!("strata_park_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Folder(d)
    }
    fn names(&self) -> Vec<String> {
        let mut v: Vec<_> = std::fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    }
}
impl Drop for Folder { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

/// The first `n` tokens of chat `c`. Every chat starts with another token.
fn chat(c: usize, n: usize) -> Vec<u32> { std::iter::once(c as u32).chain(prompt(n - 1, c)).collect() }

/// One turn of a chat: the bits of the logits and of a short reply, and the tokens taken from an earlier turn.
fn turn(gm: &mut GpuModel, ids: &[u32]) -> (Vec<u32>, usize) {
    let (l, reused) = gm.prefill_cached(ids, 0, ids.len() - 40).unwrap();
    let mut out: Vec<u32> = l.iter().map(|x| x.to_bits()).collect();
    let mut t = crate::ops::argmax(&l) as u32;
    for _ in 0..4 { t = gm.step_greedy(t).unwrap(); out.push(t); }
    (out, reused)
}

fn on_disk(gm: &GpuModel) -> Vec<usize> { gm.parked.iter().filter(|p| p.file.is_some()).map(|p| p.ids.len()).collect() }
fn in_ram(gm: &GpuModel) -> Vec<usize> { gm.parked.iter().filter(|p| p.file.is_none()).map(|p| p.ids.len()).collect() }

/// Two long chats (one with a V cache over two pieces) and a short one.
const TURNS: [(usize, usize); 8] = [(1, 2 * STEP + 3000), (2, 300), (3, STEP + 500), (1, 2 * STEP + 3100), (3, STEP + 900), (2, 420), (1, 2 * STEP + 3300), (2, 500)];

#[test]
fn chats_that_leave_answer_as_if_they_had_stayed() {
    let mut want = vec![(vec![], 0); TURNS.len()];
    for c in 1..=3 {
        with_model(&format!("stay{c}"), toy(true).0, 1, true, |gm| {
            for (i, &(_, n)) in TURNS.iter().enumerate().filter(|(_, t)| t.0 == c) { want[i] = turn(gm, &chat(c, n)); }
        });
    }
    let dir = Folder::new("turns");
    // Nothing in RAM, and room there for the short chat only.
    for ram in [0, 4 << 20] {
        with_model(&format!("leave{ram}"), toy(true).0, 1, true, |gm| {
            gm.cache_ram = ram;
            gm.park_on_disk(&dir.0, GB).unwrap();
            for (i, &(c, n)) in TURNS.iter().enumerate() {
                assert!(turn(gm, &chat(c, n)) == want[i], "turn {i} of chat {c} differs with {ram} B of RAM");
                assert!(gm.parked.iter().all(|p| p.file.is_some() == (ram == 0 || p.ids.len() > 1000)));
            }
            assert_eq!(gm.parked.len(), 2);
        });
        assert!(dir.names().is_empty(), "files are left after the server");
    }
}

#[test]
fn the_oldest_chats_leave_the_disk_first() {
    let dir = Folder::new("limit");
    with_model("limit", toy(true).0, 1, true, |gm| {
        gm.cache_ram = 0;
        gm.park_on_disk(&dir.0, GB).unwrap();
        for c in 1..=3 { turn(gm, &chat(c, 5000 + c)); }
        assert_eq!(on_disk(gm), [4962, 4961]);
        // Room for two and a half.
        let cap = gm.parked.iter().map(Parked::file_bytes).sum::<u64>() * 5 / 4;
        gm.park_on_disk(&dir.0, cap).unwrap();
        turn(gm, &chat(4, 5004));
        assert_eq!(on_disk(gm), [4963, 4962]);
        assert!(gm.parked.iter().map(Parked::file_bytes).sum::<u64>() <= cap);
        assert_eq!(turn(gm, &chat(2, 5100)).1, 4962);
        assert_eq!(on_disk(gm), [4964, 4963]);
        assert_eq!(turn(gm, &chat(1, 5100)).1, 0, "the oldest was dropped");
        // A chat larger than the limit does not push the others out for nothing.
        turn(gm, &chat(5, 2 * STEP));
        let before = on_disk(gm);
        turn(gm, &chat(6, 300));
        assert_eq!(on_disk(gm), before);
        // From RAM, chat 1 does not push out the newer ones on the disk; the small chat 6 fits beside them.
        gm.parked.clear();
        gm.cache_ram = 3 << 20;
        for (c, n) in [(1, 3000), (2, 5000), (3, 5000), (4, 3000), (5, 300)] { turn(gm, &chat(c, n)); }
        assert_eq!((in_ram(gm), on_disk(gm)), (vec![2960], vec![4960, 4960, 260]));
    });
}

/// Files that were cut off or changed behind the server's back: the chat is read again, with the same answer.
#[test]
fn a_damaged_file_costs_the_chat_its_copy_only() {
    let (dir, long) = (Folder::new("damage"), chat(1, STEP + 700));
    let spoil: [fn(&mut File); 3] = [
        |f| f.set_len(1 << 20).unwrap(),
        |f| f.set_len(0).unwrap(),
        // One page in the middle, whole, as unbuffered writes need it.
        |f| { f.seek(SeekFrom::Start(5 << 20)).unwrap(); f.write_all(bytes(&mut [Page([7; 512])])).unwrap(); },
    ];
    with_model("damage", toy(true).0, 1, true, |gm| {
        gm.cache_ram = 0;
        gm.park_on_disk(&dir.0, GB).unwrap();
        let want = turn(gm, &long).0;
        for (i, spoil) in spoil.iter().enumerate() {
            turn(gm, &chat(2, 300 + 20 * i));
            let p = gm.parked.iter_mut().find(|p| p.ids[0] == 1).unwrap();
            spoil(p.file.as_mut().unwrap());
            let (got, reused) = turn(gm, &long);
            assert!(got == want, "damage {i} changes the answer");
            assert_eq!(reused, 0);
            assert_eq!(turn(gm, &chat(2, 310 + 20 * i)).1, 260 + 20 * i, "the other chat lost its copy");
            assert_eq!(turn(gm, &long).1, long.len() - 40, "the chat is not parked again");
        }
    });
}

#[test]
fn a_disk_that_fails_does_not_stop_the_server() {
    let (dir, long) = (Folder::new("broken"), chat(1, STEP + 700));
    with_model("broken", toy(true).0, 1, true, |gm| {
        gm.cache_ram = 0;
        gm.park_on_disk(&dir.0, GB).unwrap();
        let want = turn(gm, &long).0;
        std::fs::remove_dir(&dir.0).unwrap();
        turn(gm, &chat(2, 300));
        assert!(gm.parked.is_empty());
        assert!(turn(gm, &long) == (want, 0));
        // A file where the folder should be, and a folder that cannot be made.
        std::fs::write(&dir.0, "x").unwrap();
        assert!(gm.park_on_disk(&dir.0, GB).is_err());
        assert!(gm.park_on_disk(&dir.0.join("a"), GB).is_err());
        std::fs::remove_file(&dir.0).unwrap();
    });
    // A write that stops half way leaves nothing.
    let dir = Folder::new("half");
    let (g, _) = toy(true);
    let b = g.alloc(100).unwrap();
    let part = Part { ple_prev: [0; 2], slot: vec![Src::Ram(&[1; 9000])], kv: vec![Src::Gpu(&*g, &b, 200)] };
    assert!(write(&dir.0, &[part]).is_err());
    assert!(dir.names().is_empty());
}

/// The driver refuses the RAM for a returning chat: its request fails alone, and the chat returns later from its file.
#[test]
fn a_chat_whose_cache_cannot_grow_stays_on_the_disk() {
    let (dir, long) = (Folder::new("grow"), chat(1, STEP + 700));
    let (g, mem) = toy(true);
    with_model("grow", g, 1, true, |gm| {
        gm.cache_ram = 0;
        gm.park_on_disk(&dir.0, GB).unwrap();
        let want = turn(gm, &long).0;
        let short = turn(gm, &chat(2, 300)).0;
        assert_eq!(gm.kv_host[0], STEP, "the short chat gives the RAM back");
        { let mut m = lock(&mem); m.room = Some(m.host); }
        let e = gm.prefill_cached(&long, 0, long.len() - 40).unwrap_err();
        assert!(format!("{e:#}").contains("no memory"), "{e:#}");
        assert!(turn(gm, &chat(2, 300)) == (short, 260), "the short chat goes on meanwhile");
        assert!(on_disk(gm).contains(&(long.len() - 40)));
        lock(&mem).room = None;
        assert!(turn(gm, &long) == (want, long.len() - 40));
    });
}

/// A model with other settings beside the first, and after it: neither reads nor removes the other's files.
#[test]
fn another_load_neither_reads_nor_takes_the_files() {
    let (dir, long) = (Folder::new("other"), chat(1, STEP + 700));
    let start = |gm: &mut GpuModel| {
        gm.cache_ram = 0;
        gm.park_on_disk(&dir.0, GB).unwrap();
        let r = turn(gm, &long);
        turn(gm, &chat(2, 300));
        r
    };
    with_model("other1", toy(true).0, 1, true, |a| {
        let want = start(a);
        with_model("other2", toy(false).0, 2, false, |b| {
            assert!(start(b) == want, "a second server starts with its own chats only");
            assert_eq!(turn(b, &long).1, long.len() - 40);
        });
        // The second one set where the caches of this thread's models are.
        crate::host_attn::TEST_FIRST.set(Some(0));
        assert_eq!(turn(a, &long).1, long.len() - 40, "the first server lost its file");
    });
    with_model("other3", toy(true).0, 1, true, |gm| assert_eq!(start(gm).1, 0));
    assert!(dir.names().is_empty());
}

#[test]
fn a_start_deletes_only_what_a_dead_server_left() {
    let dir = Folder::new("sweep");
    let mut head = MAGIC.to_vec();
    head.resize(3 * PAGE, 5);
    let foreign = ["notes.txt", "strata-parked-1-2-3.kv.bak", "strata-parked-my chats.kv", "strata-parked-.kv", "x-strata-parked-1-2-3.kv"];
    for f in foreign { std::fs::write(dir.0.join(f), &head).unwrap(); }
    // Our name, but not our header.
    std::fs::write(dir.0.join("strata-parked-a-b-c.kv"), "mine").unwrap();
    std::fs::write(dir.0.join("strata-parked-a-b-d.kv"), vec![0; 2 * PAGE]).unwrap();
    std::fs::create_dir(dir.0.join("strata-parked-a-b-e.kv")).unwrap();
    let keep = dir.names();
    let running = create(&dir.0, 1 << 20).unwrap();
    let live = dir.names();
    assert_eq!(live.len(), keep.len() + cfg!(windows) as usize);
    for f in ["strata-parked-1f4c-18c5-0.kv", "strata-parked-1f4c-18c5-1.kv"] { std::fs::write(dir.0.join(f), &head).unwrap(); }
    assert_eq!(sweep(&dir.0).unwrap(), 2);
    assert_eq!(dir.names(), live);
    drop(running);
    assert_eq!(dir.names(), keep);
}

/// Parks a file and waits to be killed, for the test below.
#[test]
#[ignore]
fn child_that_holds_a_file() {
    let dir = PathBuf::from(std::env::var_os("STRATA_TEST_PARK_DIR").unwrap());
    let _f = create(&dir, 1 << 20).unwrap();
    std::fs::write(dir.join("ready"), "").unwrap();
    std::thread::sleep(std::time::Duration::from_secs(30));
}

#[test]
fn a_killed_server_leaves_no_file() {
    let dir = Folder::new("kill");
    let mut c = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "gpu_model::park_disk::tests::child_that_holds_a_file"]).env("STRATA_TEST_PARK_DIR", &dir.0).spawn().unwrap();
    let t = Instant::now();
    while !dir.0.join("ready").exists() {
        assert!(t.elapsed().as_secs() < 20, "the child did not start");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(dir.names().len(), 1 + cfg!(windows) as usize);
    c.kill().unwrap();
    c.wait().unwrap();
    assert_eq!(dir.names(), ["ready"]);
}

/// Buffers of every awkward length come back whole, whichever are asked for.
#[test]
fn buffers_of_any_length_come_back() {
    let dir = Folder::new("lens");
    let (g, _) = toy(true);
    let data: Vec<Vec<u8>> = [0, 1, PAGE - 1, PAGE, PAGE + 1, PIECE - 1, PIECE, PIECE + 5].iter().enumerate()
        .map(|(i, &n)| (0..n).map(|j| (j * 31 + j / 251 + i) as u8).collect()).collect();
    let part = Part { ple_prev: [3, 4], slot: data[..3].iter().map(|d| Src::Ram(d)).collect(), kv: data[3..].iter().map(|d| Src::Ram(d)).collect() };
    let (file, parts, _) = write(&dir.0, &[part]).unwrap();
    let p = Parked { ids: vec![1], owner: 0, parts, sys: false, file: Some(file) };
    assert_eq!(p.file_bytes(), p.file.as_ref().unwrap().metadata().unwrap().len());
    let mut r = Reader::new(&p).unwrap();
    let blobs: Vec<_> = p.parts[0].slot.iter().chain(&p.parts[0].kv).collect();
    for (b, d) in blobs.into_iter().zip(&data).rev() {
        let to = g.alloc(d.len()).unwrap();
        r.put(b, &*g, &to).unwrap();
        assert!(g.get::<u8>(&to, 0, d.len()).unwrap() == *d, "{} bytes differ", d.len());
    }
}

/// The session of the growing cache with the real kernels: chats that leave for the disk against ones kept in RAM.
#[test]
fn vulkan_chats_return_from_the_disk() {
    let open = || crate::backend::open(Some("vulkan"), 0);
    if let Err(e) = open() { return eprintln!("SKIP: vulkan: {e:#}") }
    let dir = Folder::new("vulkan");
    let run = |disk: bool| {
        let mut out = vec![];
        with_model(if disk { "vk_disk" } else { "vk_ram" }, open().unwrap(), 1, true, |gm| {
            if disk {
                gm.cache_ram = 0;
                gm.park_on_disk(&dir.0, GB).unwrap();
            }
            for (c, n) in TURNS { out.push(turn(gm, &chat(c, n))); }
        });
        out
    };
    assert!(run(true) == run(false), "a chat back from the disk computes other results");
}

/// How fast this drive takes and gives back a state of 3.4 GB, without a device: `STRATA_TEST_PARK_DIR`, `--nocapture`.
#[test]
#[ignore]
fn disk_speed() {
    let dir = PathBuf::from(std::env::var_os("STRATA_TEST_PARK_DIR").unwrap());
    let (g, _) = toy(true);
    let from = g.alloc(170 << 20).unwrap();
    g.htod(&(0..170 << 20).map(|i| (i * 7 + i / 999) as u8).collect::<Vec<_>>(), &from, 0).unwrap();
    for n in [5, 10, 20] {
        let part = Part { ple_prev: [0; 2], slot: vec![], kv: (0..n).map(|_| Src::Gpu(&*g, &from, from.len())).collect() };
        let t = Instant::now();
        let (file, parts, _) = write(&dir, &[part]).unwrap();
        let (w, t) = (t.elapsed(), Instant::now());
        let p = Parked { ids: vec![1], owner: 0, parts, sys: false, file: Some(file) };
        let mut r = Reader::new(&p).unwrap();
        for b in &p.parts[0].kv { r.put(b, &*g, &from).unwrap(); }
        println!("{} MB: written in {w:.2?}, read in {:.2?}", p.file_bytes() >> 20, t.elapsed());
    }
}
