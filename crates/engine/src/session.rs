//! A running scenario: the simulator, the retina stimulus and the latency read-out on one clock.

use crate::build::Network;
use crate::gpu::sim::{BatchResult, Sim, SimOptions};
use crate::model::Model;
use crate::readout::LatencyTracker;
use crate::stim::{Bar, FlashInfo, Retina};

/// What the scenario tests and the server share: one model, its network on the GPU, the retina and the
/// latency read-out.
pub struct Session {
    pub model: Model,
    pub net: Network,
    sim: Sim,
    retina: Option<Retina>,
    tracker: LatencyTracker,
    steps_per_ms: u32,
}

impl Session {
    /// The caller builds `net`, so it chooses what `opts` records.
    pub fn new(model: Model, net: Network, opts: SimOptions) -> anyhow::Result<Session> {
        let sim = Sim::new(&net, opts)?;
        let retina = Retina::new(&model, &net);
        let steps_per_ms = (1.0 / net.dt_ms).round() as u32;
        let tracker = LatencyTracker::new(net.pops.len() as u16, steps_per_ms);
        Ok(Session {
            model,
            net,
            sim,
            retina,
            tracker,
            steps_per_ms,
        })
    }

    /// Runs `steps` steps. With a retina, its rates are refreshed at every 1 ms of model time, so the GPU
    /// work goes in 1 ms submissions; the results come back merged.
    pub fn run(&mut self, steps: u32) -> anyhow::Result<BatchResult> {
        let Some(retina) = &mut self.retina else {
            let r = self.sim.run(steps)?;
            self.tracker.push(&r);
            return Ok(r);
        };
        let mut out: Option<BatchResult> = None;
        let mut left = steps;
        while left > 0 {
            let into_ms = (self.sim.step() % self.steps_per_ms as u64) as u32;
            if into_ms == 0 {
                let t_ms = self.sim.step() as f64 * self.net.dt_ms;
                for (pop, rates) in retina.rates(t_ms) {
                    self.sim.set_rates(pop, &rates)?;
                }
            }
            let n = left.min(self.steps_per_ms - into_ms);
            let r = self.sim.run(n)?;
            self.tracker.push(&r);
            match &mut out {
                Some(o) => o.append(r),
                None => out = Some(r),
            }
            left -= n;
        }
        match out {
            Some(r) => Ok(r),
            None => self.sim.run(0), // zero steps: an empty result with the right shape
        }
    }

    /// Shows a bar from now on, replacing any bar already shown; latencies are measured from now.
    pub fn flash(&mut self, bar: Bar) -> FlashInfo {
        let t_ms = self.t_ms();
        self.tracker.on_flash(self.sim.step());
        match &mut self.retina {
            Some(r) => r.flash(bar, t_ms),
            None => FlashInfo {
                outside_field: true,
            },
        }
    }

    /// Per population, the onset latency (ms) since the latest flash.
    pub fn latencies(&self) -> Vec<Option<f32>> {
        self.tracker.latencies()
    }

    /// Back to model time 0: simulator, retina and read-out.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        self.sim.reset()?;
        if let Some(r) = &mut self.retina {
            r.reset();
        }
        self.tracker = LatencyTracker::new(self.net.pops.len() as u16, self.steps_per_ms);
        Ok(())
    }

    pub fn t_ms(&self) -> f64 {
        self.sim.step() as f64 * self.net.dt_ms
    }

    pub fn adapter_name(&self) -> &str {
        self.sim.adapter_name()
    }
}
