//! The engine thread: runs the session in paced batches, applies controls between batches, and broadcasts
//! one JSON frame per batch (see [`crate::protocol`]).

use crate::protocol::{Control, error_message};
use brain_engine::readout::LATENCY_DEFINITION;
use brain_engine::session::Session;
use brain_engine::{Network, NeuronId};
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError, TryRecvError};
use std::time::{Duration, Instant};
use tokio::sync::broadcast;

/// Steps per second of model time: dt is fixed at 0.1 ms (a model file with another dt is rejected).
const STEPS_PER_S: f64 = 10_000.0;
/// Frames per second of wall time the batch size aims at.
const FPS: f64 = 20.0;
/// Speed when the engine starts (1/100 of real time, spec §8).
pub const DEFAULT_SPEED: f64 = 0.01;
/// Frames kept for a client that has not read them yet; one further behind skips to the newest.
const FRAME_BACKLOG: usize = 32;

/// What the server holds of the engine thread.
pub struct EngineHandle {
    pub controls: mpsc::Sender<Control>,
    pub frames: broadcast::Sender<Arc<str>>,
    pub hello: Arc<str>,
    /// The engine thread. It ends with the engine's error, or with `Ok` once every `controls` sender is
    /// dropped (the server stopped).
    pub thread: std::thread::JoinHandle<anyhow::Result<()>>,
}

/// Picks the neurons to record and show: each population gets min(n, max(20, round(b·n/N))) evenly strided
/// neurons, with b = `max` lowered until the total fits in `max` (unless the floors alone exceed it).
pub fn sample_neurons(net: &Network, max: u32) -> Vec<NeuronId> {
    let total = net.n_total() as f64;
    let counts = |b: u32| -> Vec<u32> {
        net.pops
            .iter()
            .map(|p| {
                p.n.min(((b as f64 * p.n as f64 / total).round() as u32).max(20))
            })
            .collect()
    };
    let mut b = max;
    let mut c = counts(b);
    while c.iter().sum::<u32>() > max && b > 0 {
        b -= 1;
        c = counts(b);
    }
    net.pops
        .iter()
        .zip(c)
        .enumerate()
        .flat_map(|(p, (info, k))| {
            (0..k).map(move |i| NeuronId {
                partition: 0,
                population: p as u16,
                index: (i as u64 * info.n as u64 / k as u64) as u32,
            })
        })
        .collect()
}

/// Steps to run per frame at `speed`, aiming at 20 frames per second of wall time.
pub fn steps_per_frame(speed: f64) -> u32 {
    (speed * STEPS_PER_S / FPS).round().clamp(1.0, 1000.0) as u32
}

/// Starts the engine thread. `sample` must be what `session` records (`SpikeRecord::Neurons`).
pub fn spawn_engine(mut session: Session, sample: Vec<NeuronId>) -> anyhow::Result<EngineHandle> {
    let hello: Arc<str> = hello(&session, &sample).into();
    let (controls, rx) = mpsc::channel();
    let (frames, _) = broadcast::channel(FRAME_BACKLOG);
    let tx = frames.clone();
    let thread = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let result = run(&mut session, &sample, &rx, &tx);
            if let Err(e) = &result {
                let _ = tx.send(error_message(&format!("engine failed: {e:#}")).into());
            }
            result
        })?;
    Ok(EngineHandle {
        controls,
        frames,
        hello,
        thread,
    })
}

fn hello(s: &Session, sample: &[NeuronId]) -> String {
    let (m, net) = (&s.model, &s.net);
    let populations: Vec<_> = net
        .pops
        .iter()
        .enumerate()
        .map(|(i, p)| {
            json!({"id": i, "name": p.name, "region": p.region, "model": p.model.name(), "n": p.n,
                   "represents": p.represents})
        })
        .collect();
    let sample: Vec<_> = sample
        .iter()
        .map(|id| {
            let pos = net.pops[id.population as usize]
                .positions
                .as_ref()
                .map(|v| v[id.index as usize]);
            json!({"pop": id.population, "az": pos.map(|p| p[0]), "el": pos.map(|p| p[1])})
        })
        .collect();
    let provenance: Vec<_> = m
        .provenance
        .iter()
        .map(|e| {
            json!({"path": e.path, "value": e.value, "unit": e.unit, "source": e.source, "status": e.status,
                   "note": e.note})
        })
        .collect();
    let windows: Vec<_> = m
        .latency_windows
        .iter()
        .map(|w| {
            let path = format!("latency_window.{}.lo_ms", net.pops[w.pop as usize].name);
            let source = m
                .provenance
                .iter()
                .find(|e| e.path == path)
                .map(|e| &e.source);
            json!({"pop": w.pop, "lo_ms": w.lo_ms, "hi_ms": w.hi_ms, "source": source})
        })
        .collect();
    let patches: Vec<_> = m
        .populations
        .iter()
        .filter(|p| p.retina.is_some())
        .filter_map(|p| p.retinotopy.as_ref())
        .collect();
    let span = |f: fn(&brain_engine::model::Patch) -> [f64; 2]| {
        let lo = patches
            .iter()
            .map(|p| f(p)[0])
            .fold(f64::INFINITY, f64::min);
        let hi = patches
            .iter()
            .map(|p| f(p)[1])
            .fold(f64::NEG_INFINITY, f64::max);
        [lo, hi]
    };
    let field =
        (!patches.is_empty()).then(|| json!({"az": span(|p| p.az_deg), "el": span(|p| p.el_deg)}));
    json!({
        "type": "hello", "model": m.name, "dt_ms": net.dt_ms, "neurons": net.n_total(),
        "populations": populations, "sample": sample, "provenance": provenance,
        "scenarios": [
            {"id": "vision", "name": "Visual stimulus", "available": true},
            {"id": "pain", "name": "Pain", "available": false},
            {"id": "movement", "name": "Movement", "available": false},
            {"id": "dreaming", "name": "Dreaming", "available": false}],
        "conditions": [
            {"id": "healthy", "name": "Healthy", "available": true},
            {"id": "parkinsons", "name": "Parkinson's disease", "available": false}],
        "latency_definition": LATENCY_DEFINITION, "latency_windows": windows, "field": field,
        "speed": DEFAULT_SPEED, "playing": true,
    })
    .to_string()
}

/// Rounds model time to the 0.1 ms step grid, so frames carry 1234.5 rather than 1234.5000000001.
fn ms(t: f64) -> f64 {
    (t * 10.0).round() / 10.0
}

fn run(
    s: &mut Session,
    sample: &[NeuronId],
    rx: &mpsc::Receiver<Control>,
    tx: &broadcast::Sender<Arc<str>>,
) -> anyhow::Result<()> {
    let sample_id: HashMap<(u16, u32), usize> = sample
        .iter()
        .enumerate()
        .map(|(i, id)| ((id.population, id.index), i))
        .collect();
    let dt = s.net.dt_ms;
    let (mut speed, mut playing) = (DEFAULT_SPEED, true);
    let mut flash: Option<(f64, bool)> = None;
    // pacing: wall time since the anchor = model time since the anchor / speed
    let mut anchor = (Instant::now(), s.t_ms());
    let mut history: VecDeque<(Instant, f64)> = VecDeque::new();
    loop {
        loop {
            let c = if playing {
                match rx.try_recv() {
                    Ok(c) => c,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return Ok(()),
                }
            } else {
                match rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(c) => c,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            };
            match c {
                Control::Play => playing = true,
                Control::Pause => playing = false,
                Control::Speed(v) => speed = v,
                Control::Reset => {
                    s.reset()?;
                    flash = None;
                }
                Control::Flash(bar) => {
                    let t = s.t_ms();
                    flash = Some((t, s.flash(bar).outside_field));
                }
            }
            anchor = (Instant::now(), s.t_ms());
            history.clear();
        }

        let steps = steps_per_frame(speed);
        let r = s.run(steps)?;
        let t = s.t_ms();
        let secs = steps as f64 * dt / 1000.0;
        let rates: Vec<f64> = s
            .net
            .pops
            .iter()
            .enumerate()
            .map(|(p, info)| {
                (0..steps)
                    .map(|st| r.count(st, p as u16) as f64)
                    .sum::<f64>()
                    / (info.n as f64 * secs)
            })
            .collect();
        let spikes: Vec<(usize, f64)> = r
            .spikes
            .iter()
            .filter_map(|sp| {
                let id = *sample_id.get(&(sp.id.population, sp.id.index))?;
                Some((id, ms(sp.step as f64 * dt)))
            })
            .collect();

        let target = anchor.0 + Duration::from_secs_f64((t - anchor.1) / 1000.0 / speed);
        let now = Instant::now();
        if target > now {
            std::thread::sleep(target - now);
        } else if now - target > Duration::from_millis(250) {
            anchor = (now, t); // slower than requested: do not build up a debt to race through later
        }
        let now = Instant::now();
        history.push_back((now, t));
        while history.len() > 2 && now - history[1].0 >= Duration::from_secs(1) {
            history.pop_front();
        }
        let achieved = match history.front() {
            Some(&(w0, t0)) if history.len() >= 2 => (t - t0) / ((now - w0).as_secs_f64() * 1000.0),
            _ => speed,
        };
        let frame = json!({
            "type": "frame", "t_ms": ms(t), "rates_hz": rates, "spikes": spikes, "dropped": r.dropped_spikes,
            "speed": {"requested": speed, "achieved": achieved},
            "latencies_ms": s.latencies(),
            "flash": flash.map(|(t, outside)| json!({"t_ms": ms(t), "outside_field": outside})),
        });
        let _ = tx.send(frame.to_string().into()); // no receivers: nobody is watching, keep running
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_engine::{build, load_model};
    use std::path::PathBuf;

    #[test]
    fn sample_is_deterministic_and_bounded() {
        let path =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/visual_pathway.toml");
        let net = build(&load_model(&path).unwrap()).unwrap();
        let s = sample_neurons(&net, 3000);
        assert!(s.len() <= 3000, "{}", s.len());
        for (p, info) in net.pops.iter().enumerate() {
            let k = s.iter().filter(|id| id.population as usize == p).count() as u32;
            assert!(k >= info.n.min(20), "{}: {k}", info.name);
        }
        assert_eq!(s, sample_neurons(&net, 3000));
    }

    #[test]
    fn steps_per_frame_targets_20_fps() {
        assert_eq!(steps_per_frame(0.01), 5);
        assert_eq!(steps_per_frame(1.0), 500);
        assert_eq!(steps_per_frame(1e-4), 1);
    }
}
