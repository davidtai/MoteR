//! Sampling, on the CPU over the best candidates of the GPU's logits: temperature, top-k, top-p, seed. Ported from
//! mote's src/sample.zig.
//!
//! What differs from mote: Zig's `std.Random.DefaultPrng` is written out here (Rattle's library has no such
//! generator): Xoshiro256++ seeded through SplitMix64, and Zig's `Random.float(f32)`, so that a seed gives the
//! numbers it gave in mote.

use crate::Cand;

/// Candidates read back per token: the widest top-k there is.
pub const MAX_CANDS: usize = 64;

/// Zig's `std.Random.DefaultPrng`: Xoshiro256++.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Zig's `Xoshiro256.init`: the state from SplitMix64 of the seed.
    pub fn new(seed: u64) -> Rng {
        let mut x = seed;
        let mut s = [0u64; 4];
        for i in 0..4 {
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            s[i] = z ^ (z >> 31);
        }
        Rng { s }
    }

    pub fn next(&mut self) -> u64 {
        let s = &mut self.s;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }

    /// Zig's `Random.float(f32)`: 23 random bits for the mantissa, and the leading zeros of the rest, and of more
    /// draws while they are all zero, for the exponent. In [0, 1).
    pub fn float(&mut self) -> f32 {
        let rand = self.next();
        let mut lz = rand.leading_zeros();
        if lz >= 41 {
            lz = 41 + self.next().leading_zeros();
            if lz == 41 + 64 {
                lz += ((self.next() as u32) | 0x7FF).leading_zeros();
            }
        }
        let mantissa = (rand as u32) & 0x7F_FFFF;
        let exponent = (126 - lz) << 23;
        f32::from_bits(exponent | mantissa)
    }
}

pub struct Sampler {
    pub temperature: f32,
    /// 0: every candidate.
    pub top_k: usize,
    pub top_p: f32,
    pub rng: Rng,
}

impl Sampler {
    /// Which of `cands` (best first) to emit.
    pub fn pick(&mut self, cands: &[Cand]) -> usize {
        if self.temperature <= 0.0 {
            return 0;
        }
        let n = if self.top_k == 0 || cands.len() < self.top_k { cands.len() } else { self.top_k };
        let mut weight = [0f32; MAX_CANDS];
        let mut total: f32 = 0.0;
        for i in 0..n {
            weight[i] = crate::zmath::exp((cands[i].logit - cands[0].logit) / self.temperature);
            total += weight[i];
        }
        // top-p: the fewest candidates holding that share of the mass.
        let mut keep: usize = 0;
        let mut mass: f32 = 0.0;
        while keep < n && mass < self.top_p * total {
            mass += weight[keep];
            keep += 1;
        }
        let mut left = self.rng.float() * mass;
        for i in 0..keep {
            left -= weight[i];
            if left < 0.0 {
                return i;
            }
        }
        keep.saturating_sub(1)
    }
}
