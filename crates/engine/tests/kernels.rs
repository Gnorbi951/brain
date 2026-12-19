//! Layer 3: GPU kernel tests on small networks, using the real kernels.

use brain_engine::philox::philox4x32_10;
use brain_engine::testing::philox_gpu;

#[test]
fn philox_gpu_matches_cpu() {
    let mut ctrs: Vec<[u32; 4]> = (0..4096u32)
        .map(|i| [i, i.wrapping_mul(0x9E37_79B9), !i, i.rotate_left(13)])
        .collect();
    ctrs.push([u32::MAX; 4]);
    ctrs.push([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344]);
    for key in [[0, 0], [u32::MAX, u32::MAX], [0xa4093822, 0x299f31d0]] {
        let gpu = philox_gpu(&ctrs, key).unwrap();
        for (c, g) in ctrs.iter().zip(&gpu) {
            assert_eq!(*g, philox4x32_10(*c, key), "counter {c:x?} key {key:x?}");
        }
    }
}
