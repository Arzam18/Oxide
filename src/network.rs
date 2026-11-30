#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

// Square: 0-63
// Piece: Pawn = 0, Knight = 1, Bishop = 2, Rook = 3, Queen = 4, King = 5
// Side: White = 0, Black = 1
// Network (768x8 -> 1536)x2 -> 1
const INPUT_SIZE: usize = 768;
const HL_SIZE: usize = 1536;

// Quantization factors
const QA: i32 = 255;
const QB: i32 = 64;
const QAB: i32 = QA * QB;

// Scaling factor
const SCALE: i32 = 400;
const NUM_BUCKETS: usize = 8;

#[rustfmt::skip]
static BUCKETS: [usize; 64] = [
    0, 1, 2, 3, 11, 10, 9, 8,
    4, 4, 5, 5, 13, 13, 12, 12,
    6, 6, 6, 6, 14, 14, 14, 14,
    6, 6, 6, 6, 14, 14, 14, 14,
    7, 7, 7, 7, 15, 15, 15, 15,
    7, 7, 7, 7, 15, 15, 15, 15,
    7, 7, 7, 7, 15, 15, 15, 15,
    7, 7, 7, 7, 15, 15, 15, 15,
];

static NNUE: Network = unsafe { std::mem::transmute(*include_bytes!("../resources/oxide-v5.bin")) };

#[repr(C)]
pub struct Network {
    pub feature_weights: [Accumulator; INPUT_SIZE * NUM_BUCKETS],
    pub feature_bias: Accumulator,
    output_weights: [Accumulator; 2],
    output_bias: i16,
}

impl Network {
    pub fn out(boys: &Accumulator, opps: &Accumulator) -> i32 {
        let weights = &NNUE.output_weights;
        unsafe {
            let sum = flatten(boys, &weights[0]) + flatten(opps, &weights[1]);
            (sum / QA + i32::from(NNUE.output_bias)) * SCALE / QAB
        }
    }

    #[inline]
    #[rustfmt::skip]
    pub const fn get_bucket<const SIDE: usize>(king_sq: usize) -> usize {
        BUCKETS[if SIDE == 1 { king_sq ^ 0b111000 } else { king_sq }]
    }

    pub const fn get_base_index<const SIDE: usize>(
        side: usize,
        pc: usize,
        mut king_sq: usize,
    ) -> usize {
        if king_sq % 8 > 3 {
            king_sq ^= 7;
        }

        if SIDE == 0 {
            INPUT_SIZE * Self::get_bucket::<0>(king_sq) + [0, 384][side] + 64 * pc
        } else {
            INPUT_SIZE * Self::get_bucket::<1>(king_sq) + [384, 0][side] + 64 * pc
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    vals: [i16; HL_SIZE],
}

impl Accumulator {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512f")))]
    #[inline]
    pub fn update_multi(&mut self, adds: &[u16], subs: &[u16]) {
        const REGS: usize = 8;
        const PER: usize = 128;
        const ITERATIONS: usize = HL_SIZE / PER;

        unsafe {
            for i in 0..ITERATIONS {
                let offset = i * PER;
                let mut regs = [_mm256_setzero_si256(); REGS];

                for (j, reg) in regs.iter_mut().enumerate() {
                    *reg = _mm256_load_si256(self.vals.as_ptr().add(offset + j * 16).cast());
                }

                for &add in adds {
                    let weights = NNUE.feature_weights[add as usize].vals.as_ptr().add(offset);
                    for (j, reg) in regs.iter_mut().enumerate() {
                        let w = _mm256_load_si256(weights.add(j * 16).cast());
                        *reg = _mm256_add_epi16(*reg, w);
                    }
                }

                for &sub in subs {
                    let weights = NNUE.feature_weights[sub as usize].vals.as_ptr().add(offset);
                    for (j, reg) in regs.iter_mut().enumerate() {
                        let w = _mm256_load_si256(weights.add(j * 16).cast());
                        *reg = _mm256_sub_epi16(*reg, w);
                    }
                }

                for (j, reg) in regs.iter().enumerate() {
                    _mm256_store_si256(self.vals.as_mut_ptr().add(offset + j * 16).cast(), *reg);
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    #[inline]
    pub fn update_multi(&mut self, adds: &[u16], subs: &[u16]) {
        const REGS: usize = 8;
        const PER: usize = 256;
        const ITERATIONS: usize = HL_SIZE / PER;

        unsafe {
            for i in 0..ITERATIONS {
                let offset = i * PER;
                let mut regs = [_mm512_setzero_si512(); REGS];

                for (j, reg) in regs.iter_mut().enumerate() {
                    *reg = _mm512_load_si512(self.vals.as_ptr().add(offset + j * 32).cast());
                }

                for &add in adds {
                    let weights = NNUE.feature_weights[add as usize].vals.as_ptr().add(offset);
                    for (j, reg) in regs.iter_mut().enumerate() {
                        let w = _mm512_load_si512(weights.add(j * 32).cast());
                        *reg = _mm512_add_epi16(*reg, w);
                    }
                }

                for &sub in subs {
                    let weights = NNUE.feature_weights[sub as usize].vals.as_ptr().add(offset);
                    for (j, reg) in regs.iter_mut().enumerate() {
                        let w = _mm512_load_si512(weights.add(j * 32).cast());
                        *reg = _mm512_sub_epi16(*reg, w);
                    }
                }

                for (j, reg) in regs.iter().enumerate() {
                    _mm512_store_si512(self.vals.as_mut_ptr().add(offset + j * 32).cast(), *reg);
                }
            }
        }
    }

    // AArch64 has Advanced SIMD (NEON) as part of the baseline architecture.
    // Keep this path separate from the x86-only AVX2/AVX-512 implementations.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn update_multi(&mut self, adds: &[u16], subs: &[u16]) {
        const PER: usize = 32;
        const LANES: usize = 8;
        const ITERATIONS: usize = HL_SIZE / PER;

        unsafe {
            for i in 0..ITERATIONS {
                let offset = i * PER;
                let ptr = self.vals.as_ptr().add(offset);
                let mut regs = [
                    vld1q_s16(ptr),
                    vld1q_s16(ptr.add(LANES)),
                    vld1q_s16(ptr.add(2 * LANES)),
                    vld1q_s16(ptr.add(3 * LANES)),
                ];

                for &add in adds {
                    let weights = NNUE.feature_weights[add as usize].vals.as_ptr().add(offset);
                    for (j, reg) in regs.iter_mut().enumerate() {
                        let w = vld1q_s16(weights.add(j * LANES));
                        *reg = vaddq_s16(*reg, w);
                    }
                }

                for &sub in subs {
                    let weights = NNUE.feature_weights[sub as usize].vals.as_ptr().add(offset);
                    for (j, reg) in regs.iter_mut().enumerate() {
                        let w = vld1q_s16(weights.add(j * LANES));
                        *reg = vsubq_s16(*reg, w);
                    }
                }

                let out = self.vals.as_mut_ptr().add(offset);
                for (j, reg) in regs.iter().enumerate() {
                    vst1q_s16(out.add(j * LANES), *reg);
                }
            }
        }
    }

    // Portable fallback for architectures without an explicit SIMD backend.
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[inline]
    pub fn update_multi(&mut self, adds: &[u16], subs: &[u16]) {
        for &add in adds {
            let weights = &NNUE.feature_weights[add as usize].vals;
            for (value, weight) in self.vals.iter_mut().zip(weights.iter()) {
                *value = value.wrapping_add(*weight);
            }
        }

        for &sub in subs {
            let weights = &NNUE.feature_weights[sub as usize].vals;
            for (value, weight) in self.vals.iter_mut().zip(weights.iter()) {
                *value = value.wrapping_sub(*weight);
            }
        }
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        NNUE.feature_bias
    }
}

#[derive(Clone, Copy)]
pub struct EvalEntry {
    pub bbs: [u64; 8], // Bitboards for pieces and sides
    pub white: Accumulator,
    pub black: Accumulator,
}

pub struct EvalTable {
    pub table: Box<[[EvalEntry; 2 * NUM_BUCKETS]; 2 * NUM_BUCKETS]>,
}

impl Default for EvalTable {
    fn default() -> Self {
        let bias = NNUE.feature_bias;
        let entry = EvalEntry {
            bbs: [0; 8],
            white: bias,
            black: bias,
        };
        Self {
            table: Box::new([[entry; 2 * NUM_BUCKETS]; 2 * NUM_BUCKETS]),
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512vnni")))]
#[inline]
unsafe fn flatten(acc: &Accumulator, weights: &Accumulator) -> i32 {
    const CHUNK: usize = 16;
    const NUM_ITERS: usize = HL_SIZE / CHUNK;

    let mut sum = _mm256_setzero_si256();
    let min = _mm256_setzero_si256();
    let max = _mm256_set1_epi16(QA as i16);

    for i in 0..NUM_ITERS {
        let mut v = load_i16s(acc, i * CHUNK);
        v = _mm256_min_epi16(_mm256_max_epi16(v, min), max);
        let w = load_i16s(weights, i * CHUNK);
        let product = _mm256_madd_epi16(v, _mm256_mullo_epi16(v, w));
        sum = _mm256_add_epi32(sum, product);
    }

    horizontal_sum_i32(sum)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512vnni")))]
#[inline]
unsafe fn load_i16s(acc: &Accumulator, start_idx: usize) -> __m256i {
    _mm256_load_si256(acc.vals.as_ptr().add(start_idx).cast())
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512vnni")))]
#[inline]
unsafe fn horizontal_sum_i32(sum: __m256i) -> i32 {
    let upper_128 = _mm256_extracti128_si256::<1>(sum);
    let lower_128 = _mm256_castsi256_si128(sum);
    let sum_128 = _mm_add_epi32(upper_128, lower_128);
    let upper_64 = _mm_unpackhi_epi64(sum_128, sum_128);
    let sum_64 = _mm_add_epi32(upper_64, sum_128);
    let upper_32 = _mm_shuffle_epi32::<0b00_00_00_01>(sum_64);
    let sum_32 = _mm_add_epi32(upper_32, sum_64);

    _mm_cvtsi128_si32(sum_32)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512vnni"))]
#[inline]
unsafe fn flatten(acc: &Accumulator, weights: &Accumulator) -> i32 {
    const CHUNK: usize = 32;
    const UNROLL: usize = 4;
    const NUM_ITERS: usize = HL_SIZE / (CHUNK * UNROLL);

    let mut sum0 = _mm512_setzero_si512();
    let mut sum1 = _mm512_setzero_si512();
    let mut sum2 = _mm512_setzero_si512();
    let mut sum3 = _mm512_setzero_si512();

    let min = _mm512_setzero_si512();
    let max = _mm512_set1_epi16(QA as i16);

    let acc_ptr = acc.vals.as_ptr();
    let w_ptr = weights.vals.as_ptr();

    for i in 0..NUM_ITERS {
        let offset = i * CHUNK * UNROLL;

        let mut v0 = _mm512_load_si512(acc_ptr.add(offset).cast());
        v0 = _mm512_min_epi16(_mm512_max_epi16(v0, min), max);
        let w0 = _mm512_load_si512(w_ptr.add(offset).cast());
        let prod0 = _mm512_mullo_epi16(v0, w0);
        sum0 = _mm512_dpwssd_epi32(sum0, v0, prod0);

        let mut v1 = _mm512_load_si512(acc_ptr.add(offset + 32).cast());
        v1 = _mm512_min_epi16(_mm512_max_epi16(v1, min), max);
        let w1 = _mm512_load_si512(w_ptr.add(offset + 32).cast());
        let prod1 = _mm512_mullo_epi16(v1, w1);
        sum1 = _mm512_dpwssd_epi32(sum1, v1, prod1);

        let mut v2 = _mm512_load_si512(acc_ptr.add(offset + 64).cast());
        v2 = _mm512_min_epi16(_mm512_max_epi16(v2, min), max);
        let w2 = _mm512_load_si512(w_ptr.add(offset + 64).cast());
        let prod2 = _mm512_mullo_epi16(v2, w2);
        sum2 = _mm512_dpwssd_epi32(sum2, v2, prod2);

        let mut v3 = _mm512_load_si512(acc_ptr.add(offset + 96).cast());
        v3 = _mm512_min_epi16(_mm512_max_epi16(v3, min), max);
        let w3 = _mm512_load_si512(w_ptr.add(offset + 96).cast());
        let prod3 = _mm512_mullo_epi16(v3, w3);
        sum3 = _mm512_dpwssd_epi32(sum3, v3, prod3);
    }

    let sum_a = _mm512_add_epi32(sum0, sum1);
    let sum_b = _mm512_add_epi32(sum2, sum3);
    let final_sum = _mm512_add_epi32(sum_a, sum_b);

    _mm512_reduce_add_epi32(final_sum)
}


// ARM64 NNUE output projection. This deliberately uses baseline NEON only:
// clamp to [0, QA], perform the same wrapping 16-bit product as AVX2, then
// accumulate signed 16x16 products into 32-bit lanes.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn flatten(acc: &Accumulator, weights: &Accumulator) -> i32 {
    const CHUNK: usize = 8;
    const NUM_ITERS: usize = HL_SIZE / CHUNK;

    let mut sum_lo = vdupq_n_s32(0);
    let mut sum_hi = vdupq_n_s32(0);
    let min = vdupq_n_s16(0);
    let max = vdupq_n_s16(QA as i16);
    let acc_ptr = acc.vals.as_ptr();
    let w_ptr = weights.vals.as_ptr();

    for i in 0..NUM_ITERS {
        let offset = i * CHUNK;
        let mut v = vld1q_s16(acc_ptr.add(offset));
        v = vminq_s16(vmaxq_s16(v, min), max);
        let w = vld1q_s16(w_ptr.add(offset));
        let product = vmulq_s16(v, w);

        let lo = vmull_s16(vget_low_s16(v), vget_low_s16(product));
        let hi = vmull_s16(vget_high_s16(v), vget_high_s16(product));
        sum_lo = vaddq_s32(sum_lo, lo);
        sum_hi = vaddq_s32(sum_hi, hi);
    }

    vaddvq_s32(vaddq_s32(sum_lo, sum_hi))
}

// Portable implementation used on non-x86/non-AArch64 targets and as the
// reference arithmetic in tests. wrapping_mul mirrors _mm256_mullo_epi16.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline]
unsafe fn flatten(acc: &Accumulator, weights: &Accumulator) -> i32 {
    let mut sum = 0i32;
    for i in 0..HL_SIZE {
        let value = acc.vals[i].clamp(0, QA as i16);
        let product = value.wrapping_mul(weights.vals[i]);
        sum = sum.wrapping_add(i32::from(value) * i32::from(product));
    }
    sum
}

#[cfg(test)]
mod simd_equivalence_tests {
    use super::*;

    fn scalar_flatten(acc: &Accumulator, weights: &Accumulator) -> i32 {
        let mut sum = 0i32;
        for i in 0..HL_SIZE {
            let value = acc.vals[i].clamp(0, QA as i16);
            let product = value.wrapping_mul(weights.vals[i]);
            sum = sum.wrapping_add(i32::from(value) * i32::from(product));
        }
        sum
    }

    #[test]
    fn output_projection_matches_scalar_reference() {
        let mut acc = Accumulator { vals: [0; HL_SIZE] };
        let mut weights = Accumulator { vals: [0; HL_SIZE] };
        for i in 0..HL_SIZE {
            acc.vals[i] = ((i * 37 % 601) as i32 - 150) as i16;
            weights.vals[i] = ((i * 17 % 33) as i32 - 16) as i16;
        }

        let expected = scalar_flatten(&acc, &weights);
        let actual = unsafe { flatten(&acc, &weights) };
        assert_eq!(actual, expected);
    }

    #[test]
    fn accumulator_updates_match_wrapping_scalar_reference() {
        let mut expected = Accumulator { vals: [0; HL_SIZE] };
        for i in 0..HL_SIZE {
            expected.vals[i] = ((i * 29 % 65536) as u32 as i32 - 32768) as i16;
        }
        let mut actual = expected;
        let adds = [0u16, 17, 511, 4095];
        let subs = [3u16, 91, 2048];

        for &index in &adds {
            for (value, weight) in expected
                .vals
                .iter_mut()
                .zip(NNUE.feature_weights[index as usize].vals.iter())
            {
                *value = value.wrapping_add(*weight);
            }
        }
        for &index in &subs {
            for (value, weight) in expected
                .vals
                .iter_mut()
                .zip(NNUE.feature_weights[index as usize].vals.iter())
            {
                *value = value.wrapping_sub(*weight);
            }
        }

        actual.update_multi(&adds, &subs);
        assert_eq!(actual.vals, expected.vals);
    }
}
