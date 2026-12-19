//! Fixed-point synaptic input.
//!
//! Spike delivery adds each synapse's weight to its target with an integer atomic add, so the sum does not
//! depend on the order in which GPU threads run. A ring channel's value `v` stands for `v · 2^-k`, where the
//! exponent `k` is chosen per channel so the largest possible sum still fits in an `i32`.

/// The largest `k ≤ 24` with `worst_sum · 2^k ≤ i32::MAX`.
pub fn scale_exponent(worst_sum: f64) -> anyhow::Result<u32> {
    (0..=24u32)
        .rev()
        .find(|&k| worst_sum * (1u64 << k) as f64 <= i32::MAX as f64)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "synaptic input sum {worst_sum} cannot fit a 32-bit fixed-point accumulator"
            )
        })
}

/// `x · 2^k`, rounded half to even like WGSL `round()`, computed in f32 like the GPU.
pub fn to_fixed(x: f32, k: u32) -> i32 {
    (x * (1u32 << k) as f32).round_ties_even() as i32
}

/// The value a fixed-point sum stands for.
pub fn from_fixed(v: i32, k: u32) -> f32 {
    v as f32 / (1u32 << k) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_exponent_bounds() {
        assert_eq!(scale_exponent(1.0).unwrap(), 24);
        assert_eq!(scale_exponent(0.0).unwrap(), 24);
        assert_eq!(scale_exponent(1e6).unwrap(), 11); // 2^11·1e6 ≤ 2^31−1 < 2^12·1e6
        assert!(scale_exponent(3e9).is_err());
        assert!(scale_exponent(f64::NAN).is_err());
    }

    #[test]
    fn fixed_roundtrip_error_le_half_unit() {
        let k = 16;
        for i in -1000..=1000 {
            let x = i as f32 * 0.0937;
            let back = from_fixed(to_fixed(x, k), k);
            assert!((back - x).abs() <= 0.5 / 65536.0, "{x} → {back}");
        }
    }

    #[test]
    fn to_fixed_rounds_half_to_even() {
        assert_eq!(to_fixed(2.5, 0), 2);
        assert_eq!(to_fixed(3.5, 0), 4);
        assert_eq!(to_fixed(-2.5, 0), -2);
        assert_eq!(to_fixed(0.75, 1), 2);
    }
}
