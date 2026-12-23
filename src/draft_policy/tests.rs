use super::*;
use crate::gpu_model::{adaptive_draft_len, adaptive_pause_after_miss};

/// Milliseconds measured on an RX 9070 XT with part of the experts on the CPU.
fn real_ms(copied: bool, k: usize) -> f32 {
    if copied { 12.5 + 3.4 * k as f32 } else { [10.7, 13.3, 17.1][k] }
}

/// One position of a recorded reply. `mtp`: MTP drafts that were right there.
#[derive(Clone, Copy)]
struct Spot { mtp: usize, offered: usize, right: usize, matched: usize }

fn recorded() -> Vec<(String, Vec<Spot>)> {
    let text = include_str!("../../tests/fixtures/draft_rounds.txt");
    let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
    lines.chunks(2).map(|c| (c[0].to_string(), c[1].split(' ').map(|p| {
        let v: Vec<usize> = p.split(',').map(|x| x.parse().unwrap()).collect();
        let at = |i: usize| v.get(i).copied().unwrap_or(0);
        Spot { mtp: v[0], offered: at(1), right: at(2), matched: at(3) }
    }).collect())).collect()
}

/// Milliseconds for the reply with the MTP rule of `spec_step` at `--mtp 2`, and copies chosen by `policy`.
fn replay(spots: &[Spot], mut policy: Option<&mut Policy>, slow: f32) -> f32 {
    let (mut i, mut ms, mut window, mut skip) = (0, 0.0, 0x0FFFu16, 0);
    if let Some(p) = policy.as_mut() { p.begin(); }
    while i < spots.len() {
        let s = spots[i];
        let (h12, h6) = (window.count_ones(), (window & 0x3F).count_ones());
        let depth = if skip > 0 { 0 } else { adaptive_draft_len(2, h12, h6, true, false) };
        let take = policy.as_mut().map_or(0, |p| p.choose(s.offered, s.matched, depth));
        let copied = take > 0;
        let k = if copied { take } else { depth };
        let accepted = k.min(if copied { s.right } else { s.mtp });
        let t = real_ms(copied, k) * slow;
        if copied {
            if accepted > 0 { (window, skip) = ((window << 1 | 1) & 0xFFF, 0); }
        } else if skip > 0 { skip -= 1; } else {
            window = (window << 1 | u16::from(accepted > 0)) & 0xFFF;
            if accepted == 0 && adaptive_pause_after_miss(h12, h6, true, false) { skip = 3; }
        }
        if let Some(p) = policy.as_mut() {
            let checked = s.offered.min(accepted + 1);
            p.observe(&Round { copied, drafted: k, accepted, ms: t }, s.matched, (checked, s.right.min(checked)), false);
        }
        i += accepted + 1;
        ms += t;
    }
    ms
}

#[test]
fn recorded_replies_get_faster_and_none_clearly_slower() {
    let mut p = Policy::new(&MTP);
    let (mut before, mut after) = (0.0, 0.0);
    for (name, spots) in recorded() {
        let (a, b) = (replay(&spots, None, 1.0), replay(&spots, Some(&mut p), 1.0));
        println!("{name}: {:+.1}%", 100.0 * (a / b - 1.0));
        assert!(b < 1.04 * a, "{name}: {b} ms against {a} ms");
        if name.starts_with("edit") || name.starts_with("quote") { assert!(1.3 * b < a, "{name}: {b} ms against {a} ms"); }
        before += a / spots.len() as f32;
        after += b / spots.len() as f32;
    }
    assert!(1.05 * after < before, "{after} against {before}");
}

/// The first reply runs while the experts for its text are still on their way to the card.
#[test]
fn a_slow_first_reply_does_not_slow_the_next_ones() {
    for (name, spots) in recorded().iter().filter(|(n, _)| n.starts_with("edit") || n.starts_with("quote")) {
        let mut p = Policy::new(&MTP);
        replay(spots, Some(&mut p), 1.7);
        let (a, b) = (replay(spots, None, 1.0), replay(spots, Some(&mut p), 1.0));
        assert!(1.25 * b < a, "{name}: {b} ms against {a} ms");
    }
}

#[test]
fn a_slower_machine_gets_the_same_choices() {
    for (_, spots) in recorded() {
        let (a, b) = (replay(&spots, Some(&mut Policy::new(&MTP)), 1.0), replay(&spots, Some(&mut Policy::new(&MTP)), 7.0));
        assert!((b / a / 7.0 - 1.0).abs() < 0.03, "{a} {b}");
    }
}

#[test]
fn copies_stop_when_their_measured_time_does_not_pay() {
    let mut p = Policy::new(&MTP);
    assert!(p.choose(16, 40, 2) > 0);
    p.cold = 0;
    for _ in 0..2 { p.observe(&Round { copied: false, drafted: 2, accepted: 2, ms: 17.0 }, 0, (0, 0), false); }
    for _ in 0..200 { p.observe(&Round { copied: true, drafted: 16, accepted: 16, ms: 400.0 }, 40, (16, 16), false); }
    let mut chosen = 0;
    for _ in 0..1000 {
        if p.choose(16, 40, 2) == 0 { continue; }
        chosen += 1;
        p.observe(&Round { copied: true, drafted: 16, accepted: 16, ms: 400.0 }, 40, (16, 16), false);
    }
    assert!((1..=10).contains(&chosen), "only rare retries: {chosen}");
}

#[test]
fn a_slow_moment_does_not_end_copies() {
    let mut p = Policy::new(&MTP);
    p.cold = 0;
    let head = Round { copied: false, drafted: 2, accepted: 2, ms: 17.0 };
    let (mut copies, mut late, mut elapsed) = (0, 0, 0.0);
    for i in 0..2000 {
        if i % 150 == 0 { p.begin(); }
        let k = p.choose(16, 40, 2);
        // The first copy compiles, and another program holds the card for the first five seconds.
        let ms = if k == 0 { 17.0 } else if copies == 0 { 1400.0 } else if elapsed < 5000.0 { 400.0 } else { real_ms(true, k) };
        elapsed += ms;
        copies += usize::from(k > 0);
        late += usize::from(k > 0 && i >= 1000);
        if k == 0 { p.observe(&head, 40, (3, 3), false); } else { p.observe(&Round { copied: true, drafted: k, accepted: k, ms }, 40, (k, k), false); }
    }
    assert!(late > 900, "{late} of 1000");
}

#[test]
fn an_unused_copy_that_was_right_is_learned() {
    let mut p = Policy::new(&MTP);
    assert_eq!(p.choose(16, 5, 2), 0);
    for _ in 0..40 { p.observe(&Round { copied: false, drafted: 2, accepted: 2, ms: 17.0 }, 5, (3, 3), false); }
    assert!(p.choose(16, 5, 2) >= 8);
}

#[test]
fn cold_and_catch_up_rounds_teach_no_cost() {
    let mut p = Policy::new(&MTP);
    let plain = |ms| Round { copied: false, drafted: 0, accepted: 0, ms };
    for _ in 0..COLD { p.observe(&plain(90.0), 0, (0, 0), false); }
    p.observe(&plain(90.0), 0, (0, 0), true);
    assert_eq!(p.costs.head[0], None);
    p.observe(&plain(900.0), 0, (0, 0), false);
    assert_eq!(p.costs.head[0], None, "the first round of a size compiles");
    p.observe(&plain(10.0), 0, (0, 0), false);
    assert_eq!(p.costs.head[0], Some(10.0));
    p.begin();
    assert_eq!((p.costs.head[0], p.cold), (Some(10.0), COLD));
}

#[test]
fn the_longest_match_wins_and_ends_at_the_end_of_a_turn() {
    let mut c = CopyDrafts::new(vec![99], &MTP, true);
    c.begin(&[1, 2, 3, 4, 5, 6, 7, 8, 50, 51, 9, 9, 5, 6, 7, 8, 60, 61, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(c.index.find(8), Some((8, 8)));
    assert_eq!(c.offer(8, 2, 1).tokens, [50, 51]);
    assert_eq!(c.index.find(77), None);
    c.begin(&[1, 2, 3, 4, 5, 99, 6, 7, 1, 2, 3]);
    assert_eq!(c.offer(4, 16, 1).tokens, [5, 99]);
}

#[test]
fn a_changed_context_finds_what_a_new_index_finds() {
    let mut rng = 7u32;
    let mut text = |n: usize| (0..n).map(|_| { rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); rng >> 30 }).collect::<Vec<u32>>();
    let mut kept = Index::new();
    for n in [300, 40, 500, 3, 0, 200] {
        let mut t = kept.tokens[..kept.tokens.len() / 2].to_vec();
        t.extend(text(n));
        kept.set(&t);
        let mut new = Index::new();
        new.set(&t);
        for next in 0..4 { assert_eq!(kept.find(next), new.find(next)); }
    }
}

#[test]
fn a_choice_takes_microseconds_in_a_full_context() {
    let mut c = CopyDrafts::new(vec![], &MTP, true);
    // The worst case: every run is a match, so the search always walks its full length.
    c.begin(&vec![5; 256 * 1024]);
    let t = std::time::Instant::now();
    for _ in 0..1000 { std::hint::black_box(c.offer(5, 16, 2)); }
    let us = t.elapsed().as_micros() / 1000;
    assert!(us < 200, "{us} us");
}

/// Tokens a second of a dense model with a DFlash drafter whose `i`-th draft is right with chance `right(i)`.
fn dense_rate(right: impl Fn(usize) -> f32, p: &mut Policy) -> f32 {
    let ms = |k: usize| match k { 0 => 22.0, 3 => 50.0, 7 => 66.0, _ => 74.0 };
    let (mut tokens, mut time, mut seed) = (0usize, 0.0, 1u32);
    p.begin();
    while tokens < 1500 {
        let d = p.head_depth(15);
        let accepted = (0..d).take_while(|&i| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / (1 << 24) as f32 <= right(i) }).count();
        p.observe(&Round { copied: false, drafted: d, accepted, ms: ms(d) }, 0, (0, 0), false);
        tokens += accepted + 1;
        time += ms(d);
    }
    1e3 * tokens as f32 / time
}

#[test]
fn a_drafter_runs_only_where_it_pays() {
    let mut p = Policy::new(&DENSE);
    let plain = 1e3 / 22.0;
    let story = dense_rate(|_| 0.4, &mut p);
    assert!(story > 0.95 * plain, "story {story} against {plain} without drafts");
    let code = dense_rate(|_| 0.85, &mut p);
    assert!(code > 1.5 * plain, "code {code} against {plain}");
    let edit = dense_rate(|_| 0.99, &mut p);
    assert!(edit > 3.5 * plain, "edit {edit} against {plain}");
}
