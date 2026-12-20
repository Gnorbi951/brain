//! Retina stimulus generator: turns a flashed bar into firing rates for the retinal populations.
//!
//! # Model (a choice the design leaves to the builder)
//!
//! - **Spatial drive.** Each ganglion cell i has a difference-of-Gaussians receptive field at its visual-field
//!   position x_i: D_i = contrast × ∫ bar(x)·[G_σc(x − x_i) − w_s·G_σs(x − x_i)] dx, with G a normalised
//!   isotropic Gaussian. Rotating x_i into the bar's frame turns each integral into a product of erf
//!   differences, so it is exact.
//! - **Temporal filter.** Every 1 ms tick, two first-order low-pass filters (exact exponential update) follow
//!   the delayed drive D(t − delay). The rate is r = max(0, baseline + gain·p·(LP_fast − w_t·LP_slow)), with
//!   p = +1 for ON cells and −1 for OFF cells: a transient response that adapts to a sustained level.
//! - **Outside the field.** A bar whose bounding box, grown by 3·σ_surround, overlaps no retina patch drives
//!   nothing and is reported as `outside_field` (for example any bar in the left visual field).

use crate::build::Network;
use crate::model::{Model, Patch, Polarity, RetinaSpec};

/// A bar flashed on the screen. Angles in degrees; positive azimuth is the right visual field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bar {
    pub az_deg: f32,
    pub el_deg: f32,
    pub width_deg: f32,
    pub length_deg: f32,
    /// 0 = vertical (long axis along elevation); positive turns clockwise as seen by the subject.
    pub orientation_deg: f32,
    /// 0..=1.
    pub contrast: f32,
    pub duration_ms: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashInfo {
    /// The bar falls outside every simulated retina patch, so it drives nothing.
    pub outside_field: bool,
}

struct RetinaPop {
    pop: u16,
    spec: RetinaSpec,
    positions: Vec<[f32; 2]>,
    drive: Vec<f64>,
    fast: Vec<f64>,
    slow: Vec<f64>,
}

/// The retina populations of a network and the bar currently shown.
pub struct Retina {
    pops: Vec<RetinaPop>,
    patches: Vec<Patch>,
    /// The bar and its onset (ms), if one is shown and inside the field.
    bar: Option<(Bar, f64)>,
    /// Model time the filters have reached (ms, whole ticks).
    t_ms: f64,
}

impl Retina {
    /// `None` when the model has no `retina` populations.
    pub fn new(model: &Model, net: &Network) -> Option<Retina> {
        let mut pops = Vec::new();
        let mut patches = Vec::new();
        for (i, p) in model.populations.iter().enumerate() {
            let (Some(spec), Some(positions), Some(patch)) = (
                p.retina.clone(),
                net.pops[i].positions.clone(),
                net.pops[i].patch,
            ) else {
                continue;
            };
            let n = positions.len();
            pops.push(RetinaPop {
                pop: i as u16,
                spec,
                positions,
                drive: vec![0.0; n],
                fast: vec![0.0; n],
                slow: vec![0.0; n],
            });
            patches.push(patch);
        }
        (!pops.is_empty()).then_some(Retina {
            pops,
            patches,
            bar: None,
            t_ms: 0.0,
        })
    }

    /// Shows `bar` from `t_ms` on, replacing any bar already shown.
    pub fn flash(&mut self, bar: Bar, t_ms: f64) -> FlashInfo {
        let b = bar;
        let fields = [
            b.az_deg,
            b.el_deg,
            b.width_deg,
            b.length_deg,
            b.orientation_deg,
            b.contrast,
            b.duration_ms,
        ];
        let valid = fields.iter().all(|x| x.is_finite())
            && b.width_deg > 0.0
            && b.length_deg > 0.0
            && b.duration_ms > 0.0;
        let grow = 3.0
            * self
                .pops
                .iter()
                .map(|p| p.spec.sigma_surround_deg)
                .fold(0.0, f64::max);
        let (s, c) = (b.orientation_deg as f64).to_radians().sin_cos();
        let (hw, hl) = (b.width_deg as f64 / 2.0, b.length_deg as f64 / 2.0);
        let ex = c.abs() * hw + s.abs() * hl + grow;
        let ey = s.abs() * hw + c.abs() * hl + grow;
        let (az, el) = (b.az_deg as f64, b.el_deg as f64);
        let overlaps = |p: &Patch| {
            az + ex >= p.az_deg[0]
                && az - ex <= p.az_deg[1]
                && el + ey >= p.el_deg[0]
                && el - ey <= p.el_deg[1]
        };
        let outside_field = !valid || !self.patches.iter().any(overlaps);
        let contrast = b.contrast.clamp(0.0, 1.0) as f64;
        for p in &mut self.pops {
            for (d, pos) in p.drive.iter_mut().zip(&p.positions) {
                *d = if outside_field {
                    0.0
                } else {
                    contrast * drive(&b, *pos, &p.spec)
                };
            }
        }
        self.bar = (!outside_field).then_some((b, t_ms));
        FlashInfo { outside_field }
    }

    /// Advances the filters in 1 ms ticks up to `t_ms` and returns each retina population's rates (Hz).
    pub fn rates(&mut self, t_ms: f64) -> Vec<(u16, Vec<f32>)> {
        let bar = self.bar;
        while self.t_ms + 1.0 <= t_ms + 1e-9 {
            self.t_ms += 1.0;
            for p in &mut self.pops {
                let t = self.t_ms - p.spec.delay_ms;
                let on =
                    bar.is_some_and(|(b, onset)| t >= onset && t < onset + b.duration_ms as f64);
                let (kf, ks) = (
                    -(-1.0 / p.spec.tau_fast_ms).exp_m1(),
                    -(-1.0 / p.spec.tau_slow_ms).exp_m1(),
                );
                for i in 0..p.drive.len() {
                    let x = if on { p.drive[i] } else { 0.0 };
                    p.fast[i] += (x - p.fast[i]) * kf;
                    p.slow[i] += (x - p.slow[i]) * ks;
                }
            }
        }
        self.pops
            .iter()
            .map(|p| {
                let sign = if p.spec.polarity == Polarity::On {
                    1.0
                } else {
                    -1.0
                };
                let r = p.fast.iter().zip(&p.slow).map(|(f, s)| {
                    (p.spec.baseline_hz + p.spec.gain_hz * sign * (f - p.spec.transient_weight * s))
                        .max(0.0) as f32
                });
                (p.pop, r.collect())
            })
            .collect()
    }

    pub fn reset(&mut self) {
        for p in &mut self.pops {
            p.drive.fill(0.0);
            p.fast.fill(0.0);
            p.slow.fill(0.0);
        }
        self.bar = None;
        self.t_ms = 0.0;
    }
}

/// Spatial drive of a cell at `pos` (before contrast).
fn drive(bar: &Bar, pos: [f32; 2], spec: &RetinaSpec) -> f64 {
    let (s, c) = (bar.orientation_deg as f64).to_radians().sin_cos();
    let (dx, dy) = ((pos[0] - bar.az_deg) as f64, (pos[1] - bar.el_deg) as f64);
    let (u, v) = (dx * c - dy * s, dx * s + dy * c); // across and along the bar
    let (hw, hl) = (bar.width_deg as f64 / 2.0, bar.length_deg as f64 / 2.0);
    let rect = |sigma: f64| {
        let k = 1.0 / (sigma * std::f64::consts::SQRT_2);
        0.25 * (erf((hw - u) * k) + erf((hw + u) * k)) * (erf((hl - v) * k) + erf((hl + v) * k))
    };
    rect(spec.sigma_center_deg) - spec.surround_weight * rect(spec.sigma_surround_deg)
}

/// Abramowitz & Stegun 7.1.26 (absolute error < 1.5e-7); std's erf is not stable yet.
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    (1.0 - poly * (-x * x).exp()).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::parse_model;
    use crate::testing::{model, poisson};

    const RETINA: &str = "sigma_center_deg = 0.03, sigma_surround_deg = 0.2, surround_weight = 0.8, tau_fast_ms = 8.0, \
        tau_slow_ms = 30.0, transient_weight = 0.7, gain_hz = 120.0, baseline_hz = 15.0, delay_ms = 20.0";

    fn retina_pop(name: &str, polarity: &str) -> String {
        poisson(name, 1000, "rate_hz = 15.0")
            + "retinotopy = { az_deg = [0.5, 10.5], el_deg = [-5.0, 5.0] }\n"
            + &format!("retina = {{ polarity = \"{polarity}\", eye = \"right\", {RETINA} }}\n")
    }

    fn retina() -> (Retina, Network) {
        let m = parse_model(&model(
            1,
            &[retina_pop("on", "on"), retina_pop("off", "off")],
        ))
        .unwrap();
        let net = crate::build(&m).unwrap();
        (Retina::new(&m, &net).expect("retina populations"), net)
    }

    fn bar(az: f32, orientation: f32) -> Bar {
        Bar {
            az_deg: az,
            el_deg: 0.0,
            width_deg: 0.5,
            length_deg: 4.0,
            orientation_deg: orientation,
            contrast: 1.0,
            duration_ms: 100.0,
        }
    }

    fn under_bar(p: [f32; 2], b: &Bar) -> bool {
        (p[0] - b.az_deg).abs() < b.width_deg / 2.0 && (p[1] - b.el_deg).abs() < b.length_deg / 2.0
    }

    fn mean_under(rates: &[(u16, Vec<f32>)], pop: u16, net: &Network, b: &Bar) -> f64 {
        let pos = net.pops[pop as usize].positions.as_ref().unwrap();
        let r = &rates.iter().find(|(p, _)| *p == pop).unwrap().1;
        let under: Vec<f64> = (0..r.len())
            .filter(|&i| under_bar(pos[i], b))
            .map(|i| r[i] as f64)
            .collect();
        assert!(!under.is_empty());
        under.iter().sum::<f64>() / under.len() as f64
    }

    #[test]
    fn on_cells_under_bar_increase_off_decrease() {
        let (mut ret, net) = retina();
        let b = bar(5.0, 0.0);
        assert!(!ret.flash(b, 100.0).outside_field);
        let r = ret.rates(100.0 + 20.0 + 20.0);
        let (on, off) = (mean_under(&r, 0, &net, &b), mean_under(&r, 1, &net, &b));
        assert!(on > 15.0 + 20.0, "ON {on} Hz");
        assert!(off < 15.0, "OFF {off} Hz");
    }

    #[test]
    fn no_response_before_delay() {
        let (mut ret, _) = retina();
        ret.flash(bar(5.0, 0.0), 100.0);
        for t in 1..120 {
            for (_, r) in ret.rates(t as f64) {
                assert!(r.iter().all(|&x| x == 15.0), "t = {t} ms");
            }
        }
    }

    #[test]
    fn left_field_bar_gives_no_drive_and_is_flagged() {
        let (mut ret, _) = retina();
        assert!(ret.flash(bar(-5.0, 0.0), 10.0).outside_field);
        for t in 1..400 {
            for (_, r) in ret.rates(t as f64) {
                assert!(r.iter().all(|&x| x == 15.0), "t = {t} ms");
            }
        }
    }

    #[test]
    fn rates_return_to_baseline_after_bar() {
        let (mut ret, _) = retina();
        let b = bar(5.0, 0.0);
        ret.flash(b, 100.0);
        // the drive ends at onset + delay + duration
        for (_, r) in ret.rates(100.0 + 20.0 + 100.0 + 300.0) {
            assert!(r.iter().all(|&x| (x - 15.0).abs() < 1.0));
        }
    }

    #[test]
    fn rotated_bar_drive_matches_numeric_integration() {
        let (ret, _) = retina();
        let spec = &ret.pops[0].spec;
        let b = bar(5.0, 30.0);
        let (s, c) = (
            b.orientation_deg.to_radians().sin() as f64,
            b.orientation_deg.to_radians().cos() as f64,
        );
        let gauss = |dx: f64, dy: f64, sigma: f64| {
            (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp()
                / (2.0 * std::f64::consts::PI * sigma * sigma)
        };
        let h = 0.002;
        let reach = 0.5 * (b.width_deg as f64).hypot(b.length_deg as f64);
        let cells = [[5.0, 0.0], [5.2, 0.4], [5.0, 1.9], [5.6, -0.3], [4.0, 0.0]];
        let center = drive(&b, [5.0, 0.0], spec);
        for cell in cells {
            let (mut sum, mut x) = (0.0, b.az_deg as f64 - reach);
            while x <= b.az_deg as f64 + reach {
                let mut y = b.el_deg as f64 - reach;
                while y <= b.el_deg as f64 + reach {
                    let (dx, dy) = (x - b.az_deg as f64, y - b.el_deg as f64);
                    let (u, v) = (dx * c - dy * s, dx * s + dy * c);
                    if u.abs() <= b.width_deg as f64 / 2.0 && v.abs() <= b.length_deg as f64 / 2.0 {
                        let (gx, gy) = (x - cell[0], y - cell[1]);
                        sum += (gauss(gx, gy, spec.sigma_center_deg)
                            - spec.surround_weight * gauss(gx, gy, spec.sigma_surround_deg))
                            * h
                            * h;
                    }
                    y += h;
                }
                x += h;
            }
            let d = drive(&b, [cell[0] as f32, cell[1] as f32], spec);
            assert!(
                (d - sum).abs() <= 0.01 * center.abs(),
                "cell {cell:?}: erf {d}, numeric {sum}"
            );
        }
    }
}
