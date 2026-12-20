//! Read-outs: response onset latencies and population rates from per-step population spike counts.

use crate::build::Network;
use crate::gpu::sim::BatchResult;
pub use crate::model::LatencyWindow;

/// How a response latency is measured; shown in the viewer and the model docs.
pub const LATENCY_DEFINITION: &str = "Population spikes are counted in 1 ms bins. The baseline is the 200 bins \
before onset. The threshold is mean + 3·max(sd, √max(mean, 1)). The latency is the start of the first run of 3 \
consecutive bins above threshold, within 0–300 ms after onset; otherwise there is none. A flash less than 200 ms \
after the start or a reset has no baseline, so no latency.";

const BASELINE_MS: usize = 200;
const WINDOW_MS: usize = 300;
const RUN: usize = 3;

/// `bins` holds spikes per 1 ms: `baseline_bins` bins before onset, then the bins after it. Returns the
/// latency in ms after onset, following [`LATENCY_DEFINITION`].
pub fn onset_latency(bins: &[f32], baseline_bins: usize) -> Option<f32> {
    let (base, post) = bins.split_at(baseline_bins.min(bins.len()));
    let n = base.len().max(1) as f64;
    let mean = base.iter().map(|&x| x as f64).sum::<f64>() / n;
    let sd = (base.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
    let threshold = mean + 3.0 * sd.max(mean.max(1.0).sqrt());
    post[..post.len().min(WINDOW_MS)]
        .windows(RUN)
        .position(|w| w.iter().all(|&x| x as f64 > threshold))
        .map(|i| i as f32)
}

/// Per population, over batch steps `[from, to)` of `r`: the mean rate (Hz) and the mean coefficient of
/// variation of the interspike intervals of neurons with at least 3 spikes (needs recorded spikes).
pub fn spike_stats(r: &BatchResult, net: &Network, from: u32, to: u32) -> Vec<(f64, Option<f64>)> {
    let secs = (to - from) as f64 * net.dt_ms / 1000.0;
    let (lo, hi) = (r.first_step + from as u64, r.first_step + to as u64);
    let mut times: Vec<Vec<Vec<u64>>> = net
        .pops
        .iter()
        .map(|p| vec![Vec::new(); p.n as usize])
        .collect();
    for s in r.spikes.iter().filter(|s| (lo..hi).contains(&s.step)) {
        times[s.id.population as usize][s.id.index as usize].push(s.step);
    }
    (0..net.pops.len())
        .map(|p| {
            let count: u64 = (from..to).map(|s| r.count(s, p as u16) as u64).sum();
            let cvs: Vec<f64> = times[p]
                .iter()
                .filter(|t| t.len() >= RUN)
                .map(|t| {
                    let isi: Vec<f64> = t.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
                    let mean = isi.iter().sum::<f64>() / isi.len() as f64;
                    (isi.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / isi.len() as f64).sqrt()
                        / mean
                })
                .collect();
            let cv = (!cvs.is_empty()).then(|| cvs.iter().sum::<f64>() / cvs.len() as f64);
            (count as f64 / (net.pops[p].n as f64 * secs), cv)
        })
        .collect()
}

/// Bins population spike counts into 1 ms bins and measures latencies from the latest flash.
pub struct LatencyTracker {
    steps_per_ms: u32,
    /// Complete 1 ms bins per population; `bins[pop][i]` covers ms `first_ms + i`.
    bins: Vec<Vec<f32>>,
    first_ms: u64,
    /// The bin being filled.
    partial: Vec<f32>,
    onset_ms: Option<u64>,
}

/// History kept for `rates_hz`, besides the baseline and window of the latest flash.
const KEEP_MS: u64 = 2000;

impl LatencyTracker {
    pub fn new(n_pops: u16, steps_per_ms: u32) -> Self {
        LatencyTracker {
            steps_per_ms: steps_per_ms.max(1),
            bins: vec![Vec::new(); n_pops as usize],
            first_ms: 0,
            partial: vec![0.0; n_pops as usize],
            onset_ms: None,
        }
    }

    /// Adds a batch; batches must arrive in step order.
    pub fn push(&mut self, batch: &BatchResult) {
        for s in 0..batch.steps {
            for (p, acc) in self.partial.iter_mut().enumerate() {
                *acc += batch.count(s, p as u16) as f32;
            }
            if (batch.first_step + s as u64 + 1).is_multiple_of(self.steps_per_ms as u64) {
                for (bins, acc) in self.bins.iter_mut().zip(&mut self.partial) {
                    bins.push(std::mem::take(acc));
                }
            }
        }
        // Drop history nobody needs any more, in large chunks.
        let now = self.first_ms + self.bins.first().map_or(0, Vec::len) as u64;
        let keep_from = self
            .onset_ms
            .map_or(now, |o| o.min(now))
            .saturating_sub(BASELINE_MS as u64)
            .min(now.saturating_sub(KEEP_MS));
        let excess = keep_from.saturating_sub(self.first_ms);
        if excess > 4096 {
            self.bins
                .iter_mut()
                .for_each(|b| drop(b.drain(..excess as usize)));
            self.first_ms += excess;
        }
    }

    /// Marks a stimulus onset at `step`; latencies are measured from the latest one.
    pub fn on_flash(&mut self, step: u64) {
        self.onset_ms = Some(step / self.steps_per_ms as u64);
    }

    /// Per population, the onset latency since the latest flash (`None` before any flash or without a response).
    pub fn latencies(&self) -> Vec<Option<f32>> {
        self.bins
            .iter()
            .map(|bins| {
                let onset = self.onset_ms?.checked_sub(self.first_ms)? as usize;
                let start = onset.checked_sub(BASELINE_MS)?; // too soon after the start or a reset
                let end = bins.len().min(onset + WINDOW_MS);
                (onset < end)
                    .then(|| onset_latency(&bins[start..end], BASELINE_MS))
                    .flatten()
            })
            .collect()
    }

    /// Mean rate (Hz) of a population of `n` neurons over its last `last_ms` complete 1 ms bins.
    pub fn rates_hz(&self, pop: u16, n: u32, last_ms: u32) -> f32 {
        let bins = &self.bins[pop as usize];
        let k = bins.len().min(last_ms as usize);
        if k == 0 || n == 0 {
            return 0.0;
        }
        bins[bins.len() - k..].iter().sum::<f32>() / (n as f32 * k as f32 / 1000.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::philox::Stream;

    fn poisson(r: &mut Stream, lambda: f64) -> f32 {
        let (limit, mut p, mut k) = ((-lambda).exp(), 1.0, 0);
        loop {
            p *= r.next_f64();
            if p <= limit {
                return k as f32;
            }
            k += 1;
        }
    }

    #[test]
    fn detects_step_rise_at_right_bin() {
        let mut r = Stream::new(1, 0, 0, 0);
        let bins: Vec<f32> = (0..500)
            .map(|i| poisson(&mut r, if i < 240 { 5.0 } else { 30.0 }))
            .collect();
        assert_eq!(onset_latency(&bins, 200), Some(40.0));
    }

    #[test]
    fn no_latency_on_baseline_noise() {
        let hits = (0..1000)
            .filter(|&trial| {
                let mut r = Stream::new(2, 0, trial, 0);
                let bins: Vec<f32> = (0..500).map(|_| poisson(&mut r, 5.0)).collect();
                onset_latency(&bins, 200).is_some()
            })
            .count();
        assert!(hits <= 10, "{hits} false detections");
    }

    #[test]
    fn silent_baseline_handled() {
        let mut bins = vec![0.0; 500];
        bins[212..].fill(5.0);
        assert_eq!(onset_latency(&bins, 200), Some(12.0));
        let mut stray = vec![0.0; 500];
        stray[250] = 1.0;
        assert_eq!(onset_latency(&stray, 200), None);
    }

    fn batch(first_step: u64, counts: &[[u32; 2]]) -> BatchResult {
        let mut b = BatchResult::default();
        b.first_step = first_step;
        b.steps = counts.len() as u32;
        b.n_pops = 2;
        b.pop_counts = counts.iter().flatten().copied().collect();
        b
    }

    #[test]
    fn tracker_bins_across_batch_boundaries() {
        // 0.1 ms steps: 10 per ms. Pop 0 rises 35 ms after a flash at step 3000; pop 1 stays quiet.
        let mut r = Stream::new(3, 0, 0, 0);
        let counts: Vec<[u32; 2]> = (0..6000u64)
            .map(|s| {
                [
                    poisson(&mut r, if s >= 3350 { 3.0 } else { 0.3 }) as u32,
                    poisson(&mut r, 0.3) as u32,
                ]
            })
            .collect();
        let mut one = LatencyTracker::new(2, 10);
        one.push(&batch(0, &counts[..3000]));
        one.on_flash(3000);
        one.push(&batch(3000, &counts[3000..]));
        let mut sevens = LatencyTracker::new(2, 10);
        let mut s = 0;
        while s < 6000 {
            if s == 3000 {
                sevens.on_flash(3000);
            }
            let end = (s + 7).min(6000).min(if s < 3000 { 3000 } else { 6000 });
            sevens.push(&batch(s as u64, &counts[s..end]));
            s = end;
        }
        assert_eq!(one.latencies(), sevens.latencies());
        assert_eq!(one.latencies()[0], Some(35.0));
        assert_eq!(one.latencies()[1], None);
    }

    #[test]
    fn no_latency_without_a_full_baseline() {
        // pop 0 is silent, then fires hard 10 ms after the flash: without 200 ms of history there is no baseline
        let rise = |flash: u64| {
            let counts: Vec<[u32; 2]> = (0..flash + 1000)
                .map(|s| [if s >= flash + 100 { 5 } else { 0 }, 0])
                .collect();
            let mut t = LatencyTracker::new(2, 10);
            t.push(&batch(0, &counts[..flash as usize]));
            t.on_flash(flash);
            t.push(&batch(flash, &counts[flash as usize..]));
            t.latencies()[0]
        };
        assert_eq!(rise(500), None, "50 ms of baseline");
        assert_eq!(rise(1990), None, "199 ms of baseline");
        assert_eq!(rise(2000), Some(10.0), "200 ms of baseline");
    }

    #[test]
    fn latency_window_parses_with_provenance() {
        use crate::testing::{lif, model};
        let w = "\n[[latency_window]]\npopulation = \"B\"\nlo_ms = 25.0\nhi_ms = 67.0\n\
                 source = \"Schmolesky et al. 1998\"\nstatus = \"data\"\n";
        let m = crate::parse_model(&model(
            1,
            &[lif("A", 2, "", ""), lif("B", 2, "", ""), w.to_string()],
        ))
        .unwrap();
        assert_eq!(
            m.latency_windows,
            vec![LatencyWindow {
                pop: 1,
                lo_ms: 25.0,
                hi_ms: 67.0
            }]
        );
        let p = m
            .provenance
            .iter()
            .find(|p| p.path == "latency_window.B.lo_ms")
            .expect("provenance");
        assert_eq!(p.source, "Schmolesky et al. 1998");
        let bad = w.replace("\"B\"", "\"nope\"");
        assert!(crate::parse_model(&model(1, &[lif("A", 2, "", ""), bad])).is_err());
    }

    #[test]
    fn tracker_history_stays_bounded() {
        let mut t = LatencyTracker::new(2, 10);
        let quiet = batch(0, &[[0, 0]; 1000]);
        for k in 0..200u64 {
            // 20 s in 100 ms batches; a flash at 19 s with a rise 10 ms later
            let mut b = quiet.clone();
            b.first_step = k * 1000;
            if k == 190 {
                t.on_flash(190_000);
            }
            if k >= 190 {
                b.pop_counts
                    .iter_mut()
                    .step_by(2)
                    .skip(if k == 190 { 100 } else { 0 })
                    .for_each(|c| *c = 5);
            }
            t.push(&b);
        }
        assert!(
            t.bins[0].len() <= (KEEP_MS + 4096 + 100) as usize,
            "{} bins kept",
            t.bins[0].len()
        );
        assert_eq!(t.latencies()[0], Some(10.0));
        assert_eq!(t.rates_hz(0, 1, 100), 50_000.0);
    }
}
