//! Runs a committed Vulkan kernel on the CPU, to compare kernels bit for bit on a machine without a GPU.
//!
//! Every invocation of a workgroup runs up to its next barrier or subgroup operation, then the next one does.
//! Pointers are host addresses. It knows the instructions of the kernels that use it and panics on any other. Float
//! operations round as IEEE says: how a driver fuses a product and a sum is not tested here.

use half::f16;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ty { Void, Bool, Int(u32), Float(u32), Many(u32, u32), Matrix(u32), Struct, Ptr(u32, u32) }

/// A kernel with its specialization constants set.
pub struct Kernel {
    w: Vec<u32>,
    ty: HashMap<u32, Ty>,
    members: HashMap<u32, Vec<u32>>,
    stride: HashMap<u32, u32>,
    offset: HashMap<(u32, u32), u32>,
    /// Result id: its type, and where its scalars are in the registers.
    of: Vec<(u32, usize)>,
    /// Registers with the constants in place.
    regs: Vec<u64>,
    /// Module variables: id, storage class, pointee, built-in.
    vars: Vec<(u32, u32, u32, Option<u32>)>,
    labels: HashMap<u32, usize>,
    entry: usize,
    size: [u32; 3],
    /// Row and column of element `e` of the 16 x 16 cooperative matrix share of lane `l` (of 32): the device's choice.
    pub place: fn(l: usize, e: usize) -> (usize, usize),
}
/// Elements of a 16 x 16 cooperative matrix a lane holds.
const SHARE: usize = 8;

struct Lane { r: Vec<u64>, pc: usize, block: u32, stack: Vec<Vec<u64>>, id: usize }
#[derive(Clone, Copy, PartialEq)]
enum Stop { Done, Barrier, Together }

const INPUT: u32 = 1;
const WORKGROUP: u32 = 4;
const PUSH: u32 = 9;
const BUFFER: u32 = 5349;

impl Kernel {
    /// `spec`: (constant id, value) pairs, floats as their bits.
    pub fn new(spv: &[u8], spec: &[(u32, u32)]) -> Kernel {
        let w: Vec<u32> = spv.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(w[0], 0x0723_0203);
        let mut k = Kernel { ty: HashMap::new(), members: HashMap::new(), stride: HashMap::new(), offset: HashMap::new(), of: vec![(0, 0); w[3] as usize],
            regs: vec![], vars: vec![], labels: HashMap::new(), entry: 0, size: [1; 3], place: |l, e| (l / 16 * 8 + e, l % 16), w };
        let (mut ids, mut builtin) = (HashMap::new(), HashMap::new());
        let mut at = 5;
        while at < k.w.len() {
            let (op, n) = (k.w[at] & 0xffff, (k.w[at] >> 16) as usize);
            let a = k.w[at + 1..at + n].to_vec();
            let set = |k: &mut Kernel, v: Vec<u64>| { k.of[a[1] as usize] = (a[0], k.regs.len()); k.regs.extend(v); };
            let over = |d: u32| ids.get(&a[1]).and_then(|i| spec.iter().find(|s| s.0 == *i)).map_or(d, |s| s.1);
            match op {
                16 if a[1] == 17 => k.size = [a[2], a[3], a[4]],
                71 => match a[1] {
                    1 => { ids.insert(a[0], a[2]); }
                    6 => { k.stride.insert(a[0], a[2]); }
                    11 => { builtin.insert(a[0], a[2]); }
                    _ => {}
                },
                72 if a[2] == 35 => { k.offset.insert((a[0], a[1]), a[3]); }
                19 | 33 => { k.ty.insert(a[0], Ty::Void); }
                20 => { k.ty.insert(a[0], Ty::Bool); }
                21 => { k.ty.insert(a[0], Ty::Int(a[1])); }
                22 => { k.ty.insert(a[0], Ty::Float(a[1])); }
                23 => { k.ty.insert(a[0], Ty::Many(a[1], a[2])); }
                28 => { let n = k.regs[k.of[a[2] as usize].1] as u32; k.ty.insert(a[0], Ty::Many(a[1], n)); }
                29 => { k.ty.insert(a[0], Ty::Many(a[1], 0)); }
                30 => { k.ty.insert(a[0], Ty::Struct); k.members.insert(a[0], a[1..].to_vec()); }
                32 => { k.ty.insert(a[0], Ty::Ptr(a[2], a[1])); }
                41 | 42 => set(&mut k, vec![(op == 41) as u64]),
                48 | 49 => { let v = over((op == 48) as u32); set(&mut k, vec![(v != 0) as u64]) }
                43 => { let v = (a[2] as u64 | (a.get(3).copied().unwrap_or(0) as u64) << 32) & mask(8 * k.bytes(a[0])); set(&mut k, vec![v]) }
                50 => { let v = over(a[2]) as u64; set(&mut k, vec![v]) }
                4456 => { k.ty.insert(a[0], Ty::Matrix(a[1])); }
                44 | 51 => { let v = k.compute(&k.regs, 80, a[0], &a[2..]); set(&mut k, v) }
                46 | 1 if k.entry == 0 => { let v = vec![0; k.scalars(a[0]).len()]; set(&mut k, v) }
                52 => { let v = k.compute(&k.regs, a[2], a[0], &a[3..]); set(&mut k, v) }
                59 if k.entry == 0 => { let Ty::Ptr(t, _) = k.ty[&a[0]] else { unreachable!() }; k.vars.push((a[1], a[2], t, builtin.get(&a[1]).copied())); set(&mut k, vec![0]) }
                54 => { assert_eq!(k.entry, 0, "one function"); k.entry = at + n; }
                248 => { k.labels.insert(a[0], at + n); }
                // Instructions of the body with a result: its registers.
                1 | 12 | 59 | 61 | 65 | 66 | 79..=82 | 109..=205 | 245 | 334 | 345 | 346 | 4450 | 4451 | 4457 | 4459 | 4460 => { let v = vec![0; k.scalars(a[0]).len()]; set(&mut k, v) }
                _ => {}
            }
            at += n;
        }
        k
    }

    fn bytes(&self, t: u32) -> u32 {
        match self.ty[&t] {
            Ty::Int(b) | Ty::Float(b) => b / 8,
            Ty::Bool => 4,
            Ty::Ptr(..) => 8,
            Ty::Many(e, n) => n * self.stride.get(&t).copied().unwrap_or_else(|| self.bytes(e)),
            Ty::Matrix(e) => SHARE as u32 * self.bytes(e),
            Ty::Struct => { let m = &self.members[&t]; (0..m.len()).map(|i| self.member(t, i) + self.bytes(m[i])).max().unwrap() }
            Ty::Void => 0,
        }
    }
    fn member(&self, t: u32, i: usize) -> u32 {
        self.offset.get(&(t, i as u32)).copied().unwrap_or_else(|| self.members[&t][..i].iter().map(|&m| self.bytes(m)).sum())
    }
    /// The scalars of a type: (byte offset, bytes).
    fn scalars(&self, t: u32) -> Vec<(u32, u32)> {
        let at = |o: u32, t: u32| self.scalars(t).into_iter().map(move |(p, b)| (o + p, b));
        match self.ty[&t] {
            Ty::Void => vec![],
            Ty::Many(e, n) => { let s = self.stride.get(&t).copied().unwrap_or_else(|| self.bytes(e)); (0..n).flat_map(|i| at(i * s, e)).collect() }
            Ty::Matrix(e) => (0..SHARE as u32).flat_map(|i| at(i * self.bytes(e), e)).collect(),
            Ty::Struct => { let m = &self.members[&t]; (0..m.len()).flat_map(|i| at(self.member(t, i), m[i])).collect() }
            _ => vec![(0, self.bytes(t))],
        }
    }
    fn get<'r>(&self, r: &'r [u64], id: u32) -> &'r [u64] { let (t, at) = self.of[id as usize]; &r[at..at + self.count(t)] }
    fn count(&self, t: u32) -> usize {
        match self.ty[&t] { Ty::Void => 0, Ty::Many(e, n) => n as usize * self.count(e), Ty::Matrix(_) => SHARE, Ty::Struct => self.scalars(t).len(), _ => 1 }
    }
    fn elem(&self, t: u32) -> Ty { match self.ty[&t] { Ty::Many(e, _) | Ty::Matrix(e) => self.elem(e), s => s } }

    /// An instruction without memory or control flow: result type `t`, operand words `a`.
    fn compute(&self, r: &[u64], op: u32, t: u32, a: &[u32]) -> Vec<u64> {
        let v = |i: usize| self.get(r, a[i]);
        match op {
            80 if matches!(self.ty[&t], Ty::Matrix(_)) => return vec![v(0)[0]; SHARE],
            80 => return a.iter().flat_map(|&i| self.get(r, i).to_vec()).collect(),
            81 => {
                let (mut ty, mut at) = (self.of[a[0] as usize].0, 0);
                for &i in &a[1..] {
                    let (Ty::Many(e, _) | Ty::Matrix(e)) = self.ty[&ty] else { panic!("extract from a struct") };
                    at += i as usize * self.count(e);
                    ty = e;
                }
                return v(0)[at..at + self.count(ty)].to_vec();
            }
            79 => { let all = [v(0), v(1)].concat(); return a[2..].iter().map(|&i| all[i as usize]).collect(); }
            142 => return v(0).iter().map(|&x| float2(133, self.elem(t), x, v(1)[0])).collect(),
            169 => { let c = v(0); return (0..self.count(t)).map(|i| if c[i % c.len()] != 0 { v(1)[i] } else { v(2)[i] }).collect(); }
            4450 | 4451 => {
                assert_eq!(a.len(), 3, "dot of packed 4 x 8 bits");
                let b = |x: u64, i: u32| if op == 4450 { (x >> (8 * i)) as i8 as i64 } else { (x >> (8 * i)) as u8 as i64 };
                return vec![(0..4).map(|i| b(v(0)[0], i) * b(v(1)[0], i)).sum::<i64>() as u32 as u64];
            }
            _ => {}
        }
        let (from, to) = (self.elem(self.of[a[if op == 12 { 2 } else { 0 }] as usize].0), self.elem(t));
        if op == 12 { return (0..self.count(t)).map(|i| ext(a[1], to, &a[2..].iter().map(|&x| self.get(r, x)[i]).collect::<Vec<_>>())).collect(); }
        (0..self.count(t)).map(|i| {
            let x = v(0)[i];
            match op {
                109..=127 | 156 | 157 | 168 | 200 | 205 => unary(op, from, to, x),
                129 | 131 | 133 | 136 | 141 | 180..=191 => float2(op, from, x, v(1)[i]),
                _ => int2(op, from, x, v(1)[i]),
            }
        }).collect()
    }

    fn address(&self, r: &[u64], a: &[u32]) -> u64 {
        let Ty::Ptr(mut t, _) = self.ty[&self.of[a[0] as usize].0] else { panic!("not a pointer") };
        let mut p = self.get(r, a[0])[0];
        for &i in &a[1..] {
            let i = self.get(r, i)[0] as u32;
            match self.ty[&t] {
                Ty::Many(e, _) | Ty::Matrix(e) => { p = p.wrapping_add((i as i32 as i64 * self.stride.get(&t).copied().unwrap_or_else(|| self.bytes(e)) as i64) as u64); t = e; }
                Ty::Struct => { p += self.member(t, i as usize) as u64; t = self.members[&t][i as usize]; }
                _ => panic!("index into a scalar"),
            }
        }
        p
    }

    fn jump(&self, l: &mut Lane, to: u32) {
        let mut pc = self.labels[&to];
        let mut new = vec![];
        while self.w[pc] & 0xffff == 245 {
            let n = (self.w[pc] >> 16) as usize;
            let a = &self.w[pc + 1..pc + n];
            let from = a[2..].chunks(2).find(|c| c[1] == l.block).expect("a phi without this block")[0];
            new.push((self.of[a[1] as usize].1, self.get(&l.r, from).to_vec()));
            pc += n;
        }
        for (at, v) in new { l.r[at..at + v.len()].copy_from_slice(&v); }
        (l.pc, l.block) = (pc, to);
    }

    /// `mem`: the address ranges a buffer or shared pointer may reach.
    fn run(&self, l: &mut Lane, mem: &[(u64, u64)]) -> Stop {
        loop {
            let (op, n) = (self.w[l.pc] & 0xffff, (self.w[l.pc] >> 16) as usize);
            let a = &self.w[l.pc + 1..l.pc + n];
            let set = |l: &mut Lane, v: &[u64]| { let at = self.of[a[1] as usize].1; l.r[at..at + v.len()].copy_from_slice(v); };
            match op {
                249 => { self.jump(l, a[0]); continue }
                250 => { let c = self.get(&l.r, a[0])[0]; self.jump(l, a[if c != 0 { 1 } else { 2 }]); continue }
                251 => { let v = self.get(&l.r, a[0])[0] as u32; let to = a[2..].chunks(2).find(|c| c[0] == v).map_or(a[1], |c| c[1]); self.jump(l, to); continue }
                253 => return Stop::Done,
                224 => return Stop::Barrier,
                334 | 345 | 346 | 4459 => return Stop::Together,
                4460 => set(l, &[SHARE as u64]),
                4457 => { let v = self.load_matrix(l, a); set(l, &v); }
                59 => {
                    let Ty::Ptr(t, _) = self.ty[&a[0]] else { unreachable!() };
                    l.stack.push(vec![0; self.bytes(t).div_ceil(8) as usize]);
                    let p = l.stack.last_mut().unwrap().as_mut_ptr() as u64;
                    set(l, &[p]);
                    if let Some(&i) = a.get(3) { let v = self.get(&l.r, i).to_vec(); self.store(p, t, &v); }
                }
                61 => { let p = self.checked(&l.r, a[2], a[0], mem); let v = self.load(p, a[0]); set(l, &v); }
                62 => { let v = self.get(&l.r, a[1]).to_vec(); let t = self.of[a[1] as usize].0; self.store(self.checked(&l.r, a[0], t, mem), t, &v); }
                65 | 66 => { let p = self.address(&l.r, &a[2..]); set(l, &[p]); }
                248 => l.block = a[0],
                1 | 8 | 225 | 246 | 247 | 317 => {}
                12 | 79..=81 | 109..=205 | 4450 | 4451 => { let v = self.compute(&l.r, op, a[0], &a[2..]); set(l, &v); }
                _ => panic!("SPIR-V instruction {op} is not supported"),
            }
            l.pc += n;
        }
    }
    fn checked(&self, r: &[u64], ptr: u32, t: u32, mem: &[(u64, u64)]) -> u64 {
        let p = self.get(r, ptr)[0];
        let Ty::Ptr(_, class) = self.ty[&self.of[ptr as usize].0] else { panic!("not a pointer") };
        if class == WORKGROUP || class == BUFFER {
            let end = p.wrapping_add(self.bytes(t) as u64);
            assert!(mem.iter().any(|&(a, b)| a <= p && end <= b), "{} of {} bytes at {p:#x}, {} bytes past the buffer before it: %{ptr}",
                if class == BUFFER { "a buffer access" } else { "a shared memory access" }, self.bytes(t),
                mem.iter().filter(|m| m.0 <= p).map(|m| end as i64 - m.1 as i64).min().unwrap_or(0));
        }
        p
    }
    fn load_matrix(&self, l: &Lane, a: &[u32]) -> Vec<u64> {
        let Ty::Matrix(e) = self.ty[&a[0]] else { unreachable!() };
        let Ty::Ptr(step, _) = self.ty[&self.of[a[2] as usize].0] else { unreachable!() };
        let (p, columns, stride) = (self.get(&l.r, a[2])[0], self.get(&l.r, a[3])[0] == 1, self.get(&l.r, a[4])[0] * self.bytes(step) as u64);
        (0..SHARE).map(|i| {
            let (r, c) = (self.place)(l.id, i);
            let (major, minor) = if columns { (c, r) } else { (r, c) };
            self.load(p + major as u64 * stride + (minor as u32 * self.bytes(e)) as u64, e)[0]
        }).collect()
    }
    /// The results of an operation of a whole subgroup, lane by lane.
    fn together(&self, lanes: &[Lane], op: u32, a: &[u32]) -> Vec<Vec<u64>> {
        let v = |l: usize, i: usize| self.get(&lanes[l].r, a[i]);
        match op {
            334 => { let all = (0..lanes.len()).all(|l| v(l, 3)[0] != 0); vec![vec![all as u64]; lanes.len()] }
            345 | 346 => (0..lanes.len()).map(|l| { let o = v(l, 4)[0] as usize; v(if op == 346 { l ^ o } else { o }, 3).to_vec() }).collect(),
            // A x B + C of int8 matrices into int32.
            _ => {
                assert_eq!(lanes.len(), 32, "cooperative matrices need subgroups of 32");
                let (mut x, mut y) = ([[0i64; 16]; 16], [[0i64; 16]; 16]);
                for l in 0..32 { for e in 0..SHARE { let (r, c) = (self.place)(l, e); (x[r][c], y[r][c]) = (signed(8, v(l, 2)[e]), signed(8, v(l, 3)[e])); } }
                (0..32).map(|l| (0..SHARE).map(|e| {
                    let (r, c) = (self.place)(l, e);
                    ((0..16).map(|k| x[r][k] * y[k][c]).sum::<i64>() + signed(32, v(l, 4)[e])) as u32 as u64
                }).collect()).collect()
            }
        }
    }
    fn load(&self, p: u64, t: u32) -> Vec<u64> {
        self.scalars(t).into_iter().map(|(o, b)| unsafe {
            let p = p + o as u64;
            match b { 1 => (p as *const u8).read() as u64, 2 => (p as *const u16).read() as u64, 4 => (p as *const u32).read() as u64, _ => (p as *const u64).read() }
        }).collect()
    }
    fn store(&self, p: u64, t: u32, v: &[u64]) {
        for ((o, b), &v) in self.scalars(t).into_iter().zip(v) { unsafe {
            let p = p + o as u64;
            match b { 1 => (p as *mut u8).write(v as u8), 2 => (p as *mut u16).write(v as u16), 4 => (p as *mut u32).write(v as u32), _ => (p as *mut u64).write(v) }
        } }
    }

    /// One dispatch with subgroups of `sg` lanes and the push constants `pc`. `backwards` runs the invocations from
    /// the last to the first: a kernel that lacks a barrier gives another result then. An access outside the buffers
    /// `mem` (address of the first byte and past the last) fails.
    ///
    /// # Safety
    /// `mem` must be live and written by nothing else.
    pub unsafe fn dispatch(&self, sg: u32, groups: [usize; 3], pc: &[u8], mem: &[(u64, u64)], backwards: bool) {
        let push: Vec<u64> = pc.chunks(8).map(|c| { let mut b = [0; 8]; b[..c.len()].copy_from_slice(c); u64::from_le_bytes(b) }).collect();
        let local = self.size.iter().product::<u32>();
        for g in 0..groups.iter().product::<usize>() {
            let g = [(g % groups[0]) as u32, (g / groups[0] % groups[1]) as u32, (g / groups[0] / groups[1]) as u32];
            let shared: Vec<Vec<u64>> = self.vars.iter().map(|v| if v.1 == WORKGROUP { vec![0x7fc0_1234_7fc0_1234; self.bytes(v.2).div_ceil(8) as usize] } else { vec![] }).collect();
            let reach: Vec<(u64, u64)> = mem.iter().copied().chain(shared.iter().map(|s| { let r = s.as_ptr_range(); (r.start as u64, r.end as u64) })).collect();
            let mut lanes: Vec<Lane> = (0..local).map(|i| {
                let id = [i % self.size[0], i / self.size[0] % self.size[1], i / self.size[0] / self.size[1]];
                let mut l = Lane { r: self.regs.clone(), pc: self.entry, block: 0, stack: vec![], id: (i % sg) as usize };
                for (v, sh) in self.vars.iter().zip(&shared) {
                    let p = match v.1 {
                        WORKGROUP => sh.as_ptr() as u64,
                        PUSH => push.as_ptr() as u64,
                        INPUT => {
                            let b: Vec<u32> = match v.3 {
                                Some(24) => groups.map(|x| x as u32).to_vec(),
                                Some(26) => g.to_vec(),
                                Some(27) => id.to_vec(),
                                Some(28) => (0..3).map(|d| g[d] * self.size[d] + id[d]).collect(),
                                Some(29) => vec![i],
                                Some(36) => vec![sg],
                                Some(38) => vec![local.div_ceil(sg)],
                                Some(40) => vec![i / sg],
                                Some(41) => vec![i % sg],
                                b => panic!("built-in {b:?} is not supported"),
                            };
                            l.stack.push(b.chunks(2).map(|c| c[0] as u64 | (c.get(1).copied().unwrap_or(0) as u64) << 32).collect());
                            l.stack.last().unwrap().as_ptr() as u64
                        }
                        c => panic!("storage class {c} is not supported"),
                    };
                    l.r[self.of[v.0 as usize].1] = p;
                }
                l
            }).collect();
            let mut stop = vec![None; lanes.len()];
            while stop.iter().any(|s| *s != Some(Stop::Done)) {
                let order: Vec<usize> = if backwards { (0..lanes.len()).rev().collect() } else { (0..lanes.len()).collect() };
                for i in order { if stop[i].is_none() { stop[i] = Some(self.run(&mut lanes[i], &reach)); } }
                let mut moved = false;
                for s in (0..lanes.len()).step_by(sg as usize) {
                    let e = (s + sg as usize).min(lanes.len());
                    if !stop[s..e].contains(&Some(Stop::Together)) { continue; }
                    let at = lanes[s].pc;
                    assert!((s..e).all(|i| stop[i] == Some(Stop::Together) && lanes[i].pc == at), "a subgroup operation without all its lanes");
                    let a = &self.w[at + 1..at + (self.w[at] >> 16) as usize];
                    let new = self.together(&lanes[s..e], self.w[at] & 0xffff, a);
                    let r = self.of[a[1] as usize].1;
                    for (i, v) in (s..e).zip(new) { lanes[i].r[r..r + v.len()].copy_from_slice(&v); lanes[i].pc += a.len() + 1; stop[i] = None; }
                    moved = true;
                }
                if !moved && stop.contains(&Some(Stop::Barrier)) {
                    let at = lanes[0].pc;
                    assert!((0..lanes.len()).all(|i| stop[i] == Some(Stop::Barrier) && lanes[i].pc == at), "a barrier without all invocations");
                    for l in &mut lanes { l.pc += (self.w[at] >> 16) as usize; }
                    stop.fill(None);
                }
            }
        }
    }
}

fn mask(b: u32) -> u64 { if b == 64 { !0 } else { (1 << b) - 1 } }
fn signed(b: u32, x: u64) -> i64 { ((x << (64 - b)) as i64) >> (64 - b) }
fn to_f64(t: Ty, x: u64) -> f64 { match t { Ty::Float(16) => f16::from_bits(x as u16).to_f64(), Ty::Float(32) => f32::from_bits(x as u32) as f64, _ => f64::from_bits(x) } }
fn of_f64(t: Ty, x: f64) -> u64 { match t { Ty::Float(16) => f16::from_f64(x).to_bits() as u64, Ty::Float(32) => (x as f32).to_bits() as u64, _ => x.to_bits() } }

fn unary(op: u32, from: Ty, to: Ty, x: u64) -> u64 {
    let bits = |t| match t { Ty::Int(b) => b, Ty::Bool => 1, _ => 64 };
    match op {
        109 => to_f64(from, x) as u64 & mask(bits(to)),
        110 => to_f64(from, x) as i64 as u64 & mask(bits(to)),
        // Straight to the target: an integer has more digits than a double.
        111 => { let v = signed(bits(from), x); if to == Ty::Float(32) { (v as f32).to_bits() as u64 } else { of_f64(to, v as f64) } }
        112 => if to == Ty::Float(32) { (x as f32).to_bits() as u64 } else { of_f64(to, x as f64) },
        113 | 117 | 120 | 124 => x & mask(bits(to)),
        114 => signed(bits(from), x) as u64 & mask(bits(to)),
        115 => of_f64(to, to_f64(from, x)),
        126 => x.wrapping_neg() & mask(bits(to)),
        127 => x ^ 1 << (match to { Ty::Float(b) => b, _ => unreachable!() } - 1),
        156 => to_f64(from, x).is_nan() as u64,
        157 => to_f64(from, x).is_infinite() as u64,
        168 => (x == 0) as u64,
        200 => !x & mask(bits(to)),
        205 => x.count_ones() as u64,
        _ => panic!("SPIR-V instruction {op} is not supported"),
    }
}

fn float2(op: u32, t: Ty, x: u64, y: u64) -> u64 {
    let (a, b) = (to_f64(t, x), to_f64(t, y));
    match op {
        // Sum, product and quotient of two floats rounded to 53 bits and then to theirs are those rounded once.
        129 => of_f64(t, a + b),
        131 => of_f64(t, a - b),
        133 => of_f64(t, a * b),
        136 => of_f64(t, a / b),
        180 => (a == b) as u64,
        182 => (a != b && !a.is_nan() && !b.is_nan()) as u64,
        183 => (a != b) as u64,
        184 => (a < b) as u64,
        186 => (a > b) as u64,
        188 => (a <= b) as u64,
        190 => (a >= b) as u64,
        _ => panic!("SPIR-V instruction {op} is not supported"),
    }
}

fn int2(op: u32, t: Ty, x: u64, y: u64) -> u64 {
    let b = match t { Ty::Int(b) => b, _ => 1 };
    let (sx, sy) = (signed(b, x), signed(b, y));
    let r = match op {
        128 => x.wrapping_add(y),
        130 => x.wrapping_sub(y),
        132 => x.wrapping_mul(y),
        134 => x / y,
        135 => (sx / sy) as u64,
        137 => x % y,
        138 => (sx % sy) as u64,
        166 | 197 => x | y,
        167 | 199 => x & y,
        165 | 198 => x ^ y,
        164 | 170 => (x == y) as u64,
        171 => (x != y) as u64,
        172 => (x > y) as u64,
        173 => (sx > sy) as u64,
        174 => (x >= y) as u64,
        175 => (sx >= sy) as u64,
        176 => (x < y) as u64,
        177 => (sx < sy) as u64,
        178 => (x <= y) as u64,
        179 => (sx <= sy) as u64,
        194 => x.checked_shr(y as u32).unwrap_or(0),
        195 => (sx >> y.min(63)) as u64,
        196 => x.checked_shl(y as u32).unwrap_or(0),
        _ => panic!("SPIR-V instruction {op} is not supported"),
    };
    r & mask(b)
}

/// GLSL.std.450.
fn ext(op: u32, t: Ty, a: &[u64]) -> u64 {
    if let Ty::Int(b) = t {
        let s = |i: usize| signed(b, a[i]);
        return match op {
            38 => a[0].min(a[1]),
            39 => s(0).min(s(1)) as u64 & mask(b),
            41 => a[0].max(a[1]),
            42 => s(0).max(s(1)) as u64 & mask(b),
            45 => s(0).max(s(1)).min(s(2)) as u64 & mask(b),
            _ => panic!("GLSL integer function {op} is not supported"),
        };
    }
    let f = |i: usize| to_f64(t, a[i]);
    match op {
        50 => match t {
            Ty::Float(32) => { let f = |i: usize| f32::from_bits(a[i] as u32); f(0).mul_add(f(1), f(2)).to_bits() as u64 }
            _ => of_f64(t, f(0).mul_add(f(1), f(2))),
        },
        1 => of_f64(t, f(0).round()),
        2 => of_f64(t, f(0).round_ties_even()),
        3 => of_f64(t, f(0).trunc()),
        4 => of_f64(t, f(0).abs()),
        6 => of_f64(t, if f(0) == 0.0 { 0.0 } else { f(0).signum() }),
        8 => of_f64(t, f(0).floor()),
        27 => of_f64(t, f(0).exp()),
        28 => of_f64(t, f(0).ln()),
        29 => of_f64(t, f(0).exp2()),
        31 => of_f64(t, f(0).sqrt()),
        37 => of_f64(t, f(0).min(f(1))),
        40 => of_f64(t, f(0).max(f(1))),
        43 => of_f64(t, f(0).max(f(1)).min(f(2))),
        _ => panic!("GLSL function {op} is not supported"),
    }
}
