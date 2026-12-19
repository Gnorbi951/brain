//! Philox4x32-10 counter-based random numbers (Salmon et al. 2011, SC11).
//!
//! Every random draw in the engine comes from Philox keyed by the model seed, so a draw depends only on
//! (seed, counter) and never on thread order. The GPU kernels use the same function (`shaders/philox.wgsl`).

/// Stream tags: the fourth counter word, so that streams for different purposes never overlap.
pub mod tag {
    pub const BACKGROUND: u32 = 0;
    pub const POISSON_SOURCE: u32 = 1;
    pub const CONNECT: u32 = 2;
    pub const WEIGHT: u32 = 3;
    pub const DELAY: u32 = 4;
    pub const INIT: u32 = 5;
    pub const POSITION: u32 = 6;
}

/// One Philox4x32 block with 10 rounds.
pub fn philox4x32_10(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    const M0: u32 = 0xD251_1F53;
    const M1: u32 = 0xCD9E_8D57;
    const W0: u32 = 0x9E37_79B9;
    const W1: u32 = 0xBB67_AE85;
    let (mut c, mut k) = (ctr, key);
    for round in 0..10 {
        if round > 0 {
            k = [k[0].wrapping_add(W0), k[1].wrapping_add(W1)];
        }
        let p0 = M0 as u64 * c[0] as u64;
        let p1 = M1 as u64 * c[2] as u64;
        c = [
            (p1 >> 32) as u32 ^ c[1] ^ k[0],
            p1 as u32,
            (p0 >> 32) as u32 ^ c[3] ^ k[1],
            p0 as u32,
        ];
    }
    c
}

/// Splits a 64-bit seed into the two key words (low, high).
pub fn key(seed: u64) -> [u32; 2] {
    [seed as u32, (seed >> 32) as u32]
}

/// A sequence of random numbers from the counters `[a, b, draw, tag]`, `draw` = 0, 1, 2, …
pub struct Stream {
    key: [u32; 2],
    ctr: [u32; 4],
    buf: [u32; 4],
    used: usize,
}

impl Stream {
    pub fn new(seed: u64, tag: u32, a: u32, b: u32) -> Stream {
        Stream {
            key: key(seed),
            ctr: [a, b, 0, tag],
            buf: [0; 4],
            used: 4,
        }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.used == 4 {
            self.buf = philox4x32_10(self.ctr, self.key);
            self.ctr[2] = self.ctr[2].wrapping_add(1);
            self.used = 0;
        }
        self.used += 1;
        self.buf[self.used - 1]
    }

    /// Uniform in (0, 1], 53 bits.
    pub fn next_f64(&mut self) -> f64 {
        let bits = ((self.next_u32() as u64) << 32 | self.next_u32() as u64) >> 11;
        (bits + 1) as f64 / (1u64 << 53) as f64
    }

    /// Standard normal (Box–Muller).
    pub fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.next_f64(), self.next_f64());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Uniform integer in [0, n), unbiased (Lemire's method). `n` must be > 0.
    pub fn below(&mut self, n: u32) -> u32 {
        let threshold = n.wrapping_neg() % n;
        loop {
            let m = self.next_u32() as u64 * n as u64;
            if m as u32 >= threshold {
                return (m >> 32) as u32;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_known_answers() {
        // Random123 kat_vectors, philox4x32 10 (if the upstream file differs, upstream wins)
        assert_eq!(
            philox4x32_10([0; 4], [0; 2]),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        assert_eq!(
            philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
        );
        assert_eq!(
            philox4x32_10(
                [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
                [0xa4093822, 0x299f31d0]
            ),
            [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
        );
    }

    #[test]
    fn streams_reproducible_and_tags_distinct() {
        let draw = |t| {
            let mut s = Stream::new(42, t, 7, 9);
            (0..1000).map(|_| s.next_u32()).collect::<Vec<_>>()
        };
        assert_eq!(draw(tag::CONNECT), draw(tag::CONNECT));
        assert_ne!(draw(tag::CONNECT), draw(tag::WEIGHT));
    }

    #[test]
    fn normal_moments() {
        let mut s = Stream::new(1, tag::INIT, 0, 0);
        let n = 1_000_000;
        let xs: Vec<f64> = (0..n).map(|_| s.normal()).collect();
        let mean = xs.iter().sum::<f64>() / n as f64;
        let sd = (xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
        assert!(mean.abs() < 0.005, "mean {mean}");
        assert!((sd - 1.0).abs() < 0.005, "sd {sd}");
    }

    #[test]
    fn uniform_in_open_closed_unit_interval_and_below_in_range() {
        let mut s = Stream::new(3, tag::INIT, 0, 0);
        let mut sum = 0.0;
        for _ in 0..100_000 {
            let u = s.next_f64();
            assert!(u > 0.0 && u <= 1.0);
            sum += u;
        }
        assert!((sum / 100_000.0 - 0.5).abs() < 0.005);
        let mut counts = [0u32; 7];
        for _ in 0..70_000 {
            counts[s.below(7) as usize] += 1;
        }
        assert!(
            counts.iter().all(|&c| (9_500..10_500).contains(&c)),
            "{counts:?}"
        );
    }
}
