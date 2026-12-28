//! Host experts of the grid types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) with AVX-512 VBMI. The grids hold few distinct
//! values, so each entry packs into two bytes, and byte permutes look up all entries of a 256-weight block at once
//! instead of a gather or table loads for each. A block ends in the eight integer lane sums of the AVX2 kernels and then
//! takes their float steps, so the bits are theirs.

use super::{Q8K, avx2};
use crate::quant::{GgmlType, tables::*};
use std::arch::x86_64::*;

type Dots<const N: usize> = fn(&[u8], [&[Q8K]; N]) -> [f32; N];

/// Kernels of one type for 1, 2, 3, 4 and 8 activations a row.
#[derive(Clone, Copy)]
pub(super) struct Kernels { pub one: fn(&[u8], &[Q8K]) -> f32, pub two: Dots<2>, pub three: Dots<3>, pub four: Dots<4>, pub eight: Dots<8> }

/// None for other types, and on a CPU without AVX-512 VBMI and VNNI.
pub(super) fn kernels(ty: GgmlType) -> Option<Kernels> {
    fn of<G: Grid>() -> Kernels {
        Kernels { one: |row, xq| dots::<G, 1>(row, [xq])[0], two: dots::<G, 2>, three: dots::<G, 3>, four: dots::<G, 4>, eight: dots::<G, 8> }
    }
    if !(avx2::has_avx512_tq() && is_x86_feature_detected!("bmi2")) { return None; }
    match ty {
        GgmlType::IQ2XXS => Some(of::<Iq2xxs>()), GgmlType::IQ2XS => Some(of::<Iq2xs>()), GgmlType::IQ2S => Some(of::<Iq2s>()),
        GgmlType::IQ3XXS => Some(of::<Iq3xxs>()), GgmlType::IQ3S => Some(of::<Iq3s>()), _ => None,
    }
}

#[repr(C, align(64))]
struct Bytes<const N: usize>([u8; N]);

/// The two code planes of a grid of 4 weights an entry: values 0 and 1, then 2 and 3, as nibbles of `value >> shift`.
const fn nibbles<const E: usize>(grid: &[u32; E], shift: u32) -> [Bytes<E>; 2] {
    let mut t = [const { Bytes([0; E]) }; 2];
    let mut i = 0;
    while i < 4 * E {
        t[i % 4 / 2].0[i / 4] |= ((grid[i / 4] >> (8 * (i % 4))) as u8 >> shift) << (4 * (i % 2));
        i += 1;
    }
    t
}

/// The two code planes of a grid of 8 weights an entry, all 8, 25 or 43: `value >> 4` in 2 bits each.
const fn crumbs<const E: usize>(grid: &[u64; E]) -> [Bytes<E>; 2] {
    let mut t = [const { Bytes([0; E]) }; 2];
    let mut i = 0;
    while i < 8 * E {
        t[i % 8 / 4].0[i / 8] |= ((grid[i / 8] >> (8 * (i % 8))) as u8 >> 4) << (2 * (i % 4));
        i += 1;
    }
    t
}

static IQ3S: [Bytes<512>; 2] = nibbles(&IQ3S_GRID, 0);
static IQ3XXS: [Bytes<256>; 2] = nibbles(&IQ3XXS_GRID, 3);
static IQ2XXS: [Bytes<256>; 2] = crumbs(&IQ2XXS_GRID);
static IQ2XS: [Bytes<512>; 2] = crumbs(&IQ2XS_GRID);
static IQ2S: [Bytes<1024>; 2] = crumbs(&IQ2S_GRID);
static SIGNS: Bytes<128> = Bytes(KSIGNS_IQ2XS);

/// Weights by code. The bits above a code belong to its neighbours, so the values repeat.
const fn values<const N: usize>(v: [u8; N]) -> Bytes<64> { let mut t = [0; 64]; let mut i = 0; while i < 64 { t[i] = v[i % N]; i += 1; } Bytes(t) }
static IQ3S_VALUES: Bytes<64> = values([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
static IQ3XXS_VALUES: Bytes<64> = values([4, 12, 20, 28, 36, 44, 52, 62]);
static IQ2_VALUES: Bytes<64> = values([8, 25, 43, 0]);

/// Bit offset of each weight's code (`bits` wide) in its 64-bit lane.
const fn offsets(bits: usize) -> Bytes<64> { let mut t = [0; 64]; let mut i = 0; while i < 64 { t[i] = (bits * (i % 8)) as u8; i += 1; } Bytes(t) }
static NIBBLES: Bytes<64> = offsets(4);
static CRUMBS: Bytes<64> = offsets(2);

/// For each quarter of a block, where a 64-bit lane finds the codes of its 8 weights in the two planes (the second
/// counts from 64). The lane has `per` grid entries; the entries lie `run` bytes together every `step` bytes.
const fn order(per: usize, run: usize, step: usize) -> [Bytes<64>; 4] {
    let mut t = [const { Bytes([0; 64]) }; 4];
    let mut i = 0;
    while i < 32 * per {
        let (at, to) = (i / run * step + i % run, i / per % 8 * 8 + i % per * 2);
        (t[i / per / 8].0[to], t[i / per / 8].0[to + 1]) = (at as u8, at as u8 + 64);
        i += 1;
    }
    t
}
static ORDER_IQ3: [Bytes<64>; 4] = order(2, 1, 1);
static ORDER_IQ2S: [Bytes<64>; 4] = order(1, 1, 1);
static ORDER_IQ2XS: [Bytes<64>; 4] = order(1, 1, 2);
static ORDER_IQ2XXS: [Bytes<64>; 4] = order(1, 4, 8);

/// For each quarter of a block, the byte of the scale of each 16-bit lane: `n` scales a quarter, `step` bytes apart.
const fn scale_bytes(n: usize, step: usize) -> [Bytes<64>; 4] {
    let mut t = [const { Bytes([0; 64]) }; 4];
    let mut i = 0;
    while i < 128 { t[i / 32].0[2 * (i % 32)] = (i * n / 32 * step) as u8; i += 1; }
    t
}
static SCALES_IQ3S: [Bytes<64>; 4] = scale_bytes(2, 1);
static SCALES_IQ3XXS: [Bytes<64>; 4] = scale_bytes(2, 4);
static SCALES_IQ2XXS: [Bytes<64>; 4] = scale_bytes(2, 8);
static SCALES_IQ2: [Bytes<64>; 4] = scale_bytes(4, 1);

/// The four quarters (64 weights each) of a block: grid values, sign masks and scales as 16-bit lanes.
type Block = ([__m512i; 4], [u64; 4], [__m512i; 4]);

// No closures around the intrinsics below: in a binary built without AVX-512 they would compile without it.
#[inline(always)]
unsafe fn load(p: *const u8) -> __m512i { unsafe { _mm512_loadu_si512(p.cast()) } }

#[inline(always)]
unsafe fn u64_at(p: *const u8) -> u64 { unsafe { p.cast::<u64>().read_unaligned() } }

/// 128 bytes of a table from `at`, by the low 7 bits of each byte of `idx`.
#[inline(always)]
unsafe fn look128(t: &[u8], at: usize, idx: __m512i) -> __m512i { unsafe {
    _mm512_permutex2var_epi8(load(t[at..at + 64].as_ptr()), idx, load(t[at + 64..at + 128].as_ptr()))
} }
/// 256 bytes; `b7` is bit 7 of the indices.
#[inline(always)]
unsafe fn look256(t: &[u8], at: usize, idx: __m512i, b7: u64) -> __m512i { unsafe { _mm512_mask_blend_epi8(b7, look128(t, at, idx), look128(t, at + 128, idx)) } }
#[inline(always)]
unsafe fn look512(t: &[u8], at: usize, idx: __m512i, b7: u64, b8: u64) -> __m512i { unsafe { _mm512_mask_blend_epi8(b8, look256(t, at, idx, b7), look256(t, at + 256, idx, b7)) } }

/// The weights of quarter `z`, from the codes in the two planes `p`.
#[inline(always)]
unsafe fn quarter(p: [__m512i; 2], order: &[Bytes<64>; 4], offsets: &Bytes<64>, values: &Bytes<64>, z: usize) -> __m512i { unsafe {
    let codes = _mm512_multishift_epi64_epi8(load(offsets.0.as_ptr()), _mm512_permutex2var_epi8(p[0], load(order[z].0.as_ptr()), p[1]));
    _mm512_permutexvar_epi8(codes, load(values.0.as_ptr()))
} }
#[inline(always)]
unsafe fn weights(p: [__m512i; 2], order: &[Bytes<64>; 4], offsets: &Bytes<64>, values: &Bytes<64>) -> [__m512i; 4] { unsafe {
    [quarter(p, order, offsets, values, 0), quarter(p, order, offsets, values, 1), quarter(p, order, offsets, values, 2), quarter(p, order, offsets, values, 3)]
} }

#[inline(always)]
unsafe fn scale_lane(s: __m512i, at: &Bytes<64>) -> __m512i { unsafe { _mm512_maskz_permutexvar_epi8(0x5555_5555_5555_5555, load(at.0.as_ptr()), s) } }
#[inline(always)]
unsafe fn scales(s: __m512i, at: &[Bytes<64>; 4]) -> [__m512i; 4] { unsafe { [scale_lane(s, &at[0]), scale_lane(s, &at[1]), scale_lane(s, &at[2]), scale_lane(s, &at[3])] } }
/// `2 * nibble + 1` of the 16 nibbles at `p`, low nibble first.
#[inline(always)]
unsafe fn nibble_scales(p: *const u8) -> __m512i { unsafe {
    let (b, low) = (_mm_loadl_epi64(p.cast()), _mm_set1_epi8(15));
    let n = _mm_unpacklo_epi8(_mm_and_si128(b, low), _mm_and_si128(_mm_srli_epi16::<4>(b), low));
    _mm512_castsi128_si512(_mm_add_epi8(_mm_add_epi8(n, n), _mm_set1_epi8(1)))
} }

/// Signs stored as a bit a weight.
#[inline(always)]
unsafe fn sign_bits(p: *const u8) -> [u64; 4] { unsafe { [u64_at(p), u64_at(p.add(8)), u64_at(p.add(16)), u64_at(p.add(24))] } }
/// The four fields of 7 sign bits in each half of a 64-bit lane, a byte each (bit 7 is not part of them).
const SIGN_FIELDS: i64 = 0x352e_2720_150e_0700;
/// Sign masks of the 32 groups of 8 weights whose bytes are `v`.
#[inline(always)]
unsafe fn sign_masks(v: __m256i) -> [u64; 4] { unsafe {
    let mut m = [0u64; 4];
    _mm256_storeu_si256(m.as_mut_ptr().cast(), v);
    m
} }

trait Grid {
    /// Bytes of a block, and the factor of the type.
    const BYTES: usize;
    const FACTOR: f32;
    /// Safety: `b` holds a block, and the CPU has the features of `dots`.
    unsafe fn decode(b: *const u8) -> Block;
}
struct Iq3s;
struct Iq3xxs;
struct Iq2xxs;
struct Iq2xs;
struct Iq2s;

impl Grid for Iq3s {
    const BYTES: usize = 110;
    const FACTOR: f32 = 1.0;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Block { unsafe {
        let (idx, b8) = (load(b.add(2)), u64_at(b.add(66)));
        let b7 = _mm512_movepi8_mask(idx);
        let p = [look512(&IQ3S[0].0, 0, idx, b7, b8), look512(&IQ3S[1].0, 0, idx, b7, b8)];
        let s = _pdep_u64(b.add(106).cast::<u32>().read_unaligned() as u64, 0x0f0f_0f0f_0f0f_0f0f) * 2 + 0x0101_0101_0101_0101;
        (weights(p, &ORDER_IQ3, &NIBBLES, &IQ3S_VALUES), sign_bits(b.add(74)), scales(_mm512_castsi128_si512(_mm_cvtsi64_si128(s as i64)), &SCALES_IQ3S))
    } }
}

impl Grid for Iq3xxs {
    const BYTES: usize = 98;
    const FACTOR: f32 = 0.25;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Block { unsafe {
        let idx = load(b.add(2));
        let b7 = _mm512_movepi8_mask(idx);
        let p = [look256(&IQ3XXS[0].0, 0, idx, b7), look256(&IQ3XXS[1].0, 0, idx, b7)];
        let aux = _mm256_loadu_si256(b.add(66).cast());
        let fields = _mm256_multishift_epi64_epi8(_mm256_set1_epi64x(SIGN_FIELDS), aux);
        let signs = _mm512_castsi512_si256(look128(&SIGNS.0, 0, _mm512_castsi256_si512(fields)));
        let n = _mm256_srli_epi32::<28>(aux);
        let s = _mm256_add_epi32(_mm256_add_epi32(n, n), _mm256_set1_epi32(1));
        (weights(p, &ORDER_IQ3, &NIBBLES, &IQ3XXS_VALUES), sign_masks(signs), scales(_mm512_castsi256_si512(s), &SCALES_IQ3XXS))
    } }
}

impl Grid for Iq2xxs {
    const BYTES: usize = 66;
    const FACTOR: f32 = 0.125;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Block { unsafe {
        // Each 64-bit lane: four grid indices, then four sign fields and the scale.
        let v = load(b.add(2));
        let b7 = _mm512_movepi8_mask(v);
        let p = [look256(&IQ2XXS[0].0, 0, v, b7), look256(&IQ2XXS[1].0, 0, v, b7)];
        let signs = look128(&SIGNS.0, 0, _mm512_multishift_epi64_epi8(_mm512_set1_epi64(SIGN_FIELDS >> 32), v));
        let n = _mm512_srli_epi64::<60>(v);
        let s = _mm512_add_epi64(_mm512_add_epi64(n, n), _mm512_set1_epi64(1));
        (weights(p, &ORDER_IQ2XXS, &CRUMBS, &IQ2_VALUES), sign_masks(_mm512_cvtepi64_epi32(signs)), scales(s, &SCALES_IQ2XXS))
    } }
}

impl Grid for Iq2xs {
    const BYTES: usize = 74;
    const FACTOR: f32 = 0.125;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Block { unsafe {
        // Each 16-bit lane: a 9-bit grid index and a sign field. Only the results of the even bytes are used.
        let v = load(b.add(2));
        let (b7, b8) = (_mm512_movepi8_mask(v), _mm512_movepi8_mask(_mm512_srli_epi16::<1>(v)));
        let p = [look512(&IQ2XS[0].0, 0, v, b7, b8), look512(&IQ2XS[1].0, 0, v, b7, b8)];
        let signs = _mm512_cvtepi16_epi8(look128(&SIGNS.0, 0, _mm512_srli_epi16::<9>(v)));
        (weights(p, &ORDER_IQ2XS, &CRUMBS, &IQ2_VALUES), sign_masks(signs), scales(nibble_scales(b.add(66)), &SCALES_IQ2))
    } }
}

impl Grid for Iq2s {
    const BYTES: usize = 82;
    const FACTOR: f32 = 0.125;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Block { unsafe {
        let idx = _mm512_castsi256_si512(_mm256_loadu_si256(b.add(2).cast()));
        let (b7, high) = (_mm512_movepi8_mask(idx), u64_at(b.add(66)));
        let (b8, b9) = (_pext_u64(high, 0x5555_5555_5555_5555), _pext_u64(high, 0xaaaa_aaaa_aaaa_aaaa));
        let p = [_mm512_mask_blend_epi8(b9, look512(&IQ2S[0].0, 0, idx, b7, b8), look512(&IQ2S[0].0, 512, idx, b7, b8)),
                 _mm512_mask_blend_epi8(b9, look512(&IQ2S[1].0, 0, idx, b7, b8), look512(&IQ2S[1].0, 512, idx, b7, b8))];
        (weights(p, &ORDER_IQ2S, &CRUMBS, &IQ2_VALUES), sign_bits(b.add(34)), scales(nibble_scales(b.add(74)), &SCALES_IQ2))
    } }
}

/// N dots of one row, each block decoded once.
fn dots<G: Grid, const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi,bmi2")]
    unsafe fn k<G: Grid, const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] { unsafe {
        let mut acc = [_mm256_setzero_ps(); N];
        let zero = _mm512_setzero_si512();
        for (i, b) in row.chunks_exact(G::BYTES).enumerate() {
            let (w, signs, scales) = G::decode(b.as_ptr());
            for k in 0..N {
                let x = &xq[k][i];
                let mut sum = zero;
                for z in 0..4 {
                    let q = load(x.qs.as_ptr().add(64 * z).cast());
                    let p = _mm512_maddubs_epi16(w[z], _mm512_mask_sub_epi8(q, signs[z], zero, q));
                    sum = _mm512_dpwssd_epi32(sum, p, scales[z]);
                }
                let lanes = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64::<1>(sum));
                acc[k] = _mm256_fmadd_ps(avx2::ds(b, x.d), _mm256_cvtepi32_ps(lanes), acc[k]);
            }
        }
        acc.map(|a| G::FACTOR * avx2::hsum(a))
    } }
    unsafe { k::<G, N>(row, xq) }
}
