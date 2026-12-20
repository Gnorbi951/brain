//! Model files: TOML schema, provenance and validation.
//!
//! # Schema
//!
//! (A choice the design leaves to the builder.) A model file has a `[model]` table (`name`, `dt_ms`, `seed`,
//! optional `description`), named `[receptor_mix.<name>]` tables, and `[[population]]` and `[[projection]]`
//! arrays. See `models/brunel2000.toml` for a complete example.
//!
//! - A **parameter** is a number, or `{ value, unit?, source?, status?, note? }`.
//! - A **distribution** (`weight`, `delay_ms`, `init.<var>`) is `{ mean, sd, unit?, source?, status?, note? }`,
//!   drawn from a normal distribution.
//! - A **receptor mix** names its `transmitter` (`glutamate` or `gaba`) and gives each receptor's share of a
//!   synaptic weight, for example `ampa = 1.0, nmda = 0.3`.
//! - A **rule** is `{ kind = "pairwise", p }`, `{ kind = "fixed_indegree", k }` (drawn with replacement) or
//!   `{ kind = "fixed_total", p }` (Potjans & Diesmann 2014: K = ln(1−p) / ln(1 − 1/(N_pre·N_post)) pairs).
//! - A population may have `retinotopy = { az_deg = [lo, hi], el_deg = [lo, hi] }`: its neurons get visual-field
//!   positions (degrees; positive azimuth = right visual field) on a jittered grid over that patch.
//! - A `fixed_indegree` projection between two retinotopic populations may add `retinotopic = { sigma_deg }`:
//!   each target draws its sources around its own position with a 2D Gaussian of that width.
//! - A `poisson` population with a patch may have a `retina` table ([`RetinaSpec`]): the retina stimulus
//!   generator (`stim::Retina`) then sets its rates from the bar on screen.
//! - `delay_ms` may instead be `{ path_mm, velocity_m_per_s, sd_rel }`: mean = path / velocity, sd = sd_rel·mean.
//!
//! # Provenance
//!
//! Every number outside `[model]` must have a `source` and a `status` (`data`, `simplified` or `assumption`),
//! written on the number itself or inherited from the nearest enclosing table that has one. A parameter the
//! file leaves out takes the engine's default and is listed with status `assumption`. Units are not
//! converted: a `unit` that is given must equal the unit the engine expects.

use crate::neuron::{NeuronModel, model_by_name};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use toml::Value;

/// How well a number is grounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Data,
    Simplified,
    Assumption,
}

/// Where one number in the model comes from.
#[derive(Clone, Debug)]
pub struct Provenance {
    pub path: String,
    pub value: f64,
    pub unit: Option<String>,
    pub source: String,
    pub status: Status,
    pub note: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct Dist {
    pub mean: f64,
    pub sd: f64,
}

#[derive(Clone, Copy, Debug)]
pub enum Rule {
    Pairwise { p: f64 },
    FixedIndegree { k: u32 },
    FixedTotal { p: f64 },
}

/// Poisson input from regions that aren't modelled.
#[derive(Clone, Copy, Debug)]
pub struct Background {
    pub k: f64,
    pub rate_hz: f64,
    pub weight: f64,
    /// Index into the population model's `receptors()`.
    pub receptor: usize,
}

/// A rectangle of the visual field in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Patch {
    pub az_deg: [f64; 2],
    pub el_deg: [f64; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawPatch {
    az_deg: [f64; 2],
    el_deg: [f64; 2],
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Polarity {
    On,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Eye {
    Left,
    Right,
}

/// Retinal ganglion cells driven by the stimulus: see `stim::Retina` for the model these numbers feed.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetinaSpec {
    pub polarity: Polarity,
    pub eye: Eye,
    pub sigma_center_deg: f64,
    pub sigma_surround_deg: f64,
    pub surround_weight: f64,
    pub tau_fast_ms: f64,
    pub tau_slow_ms: f64,
    pub transient_weight: f64,
    pub gain_hz: f64,
    pub baseline_hz: f64,
    pub delay_ms: f64,
    #[allow(dead_code)]
    source: Option<String>,
    #[allow(dead_code)]
    status: Option<String>,
    #[allow(dead_code)]
    note: Option<String>,
}

#[derive(Clone)]
pub struct PopulationSpec {
    pub name: String,
    pub model: &'static dyn NeuronModel,
    pub region: String,
    pub n: u32,
    pub represents: f64,
    pub params: BTreeMap<String, f64>,
    pub init: BTreeMap<String, Dist>,
    pub background: Option<Background>,
    pub retinotopy: Option<Patch>,
    pub retina: Option<RetinaSpec>,
}

#[derive(Clone)]
pub struct ProjectionSpec {
    pub from: usize,
    pub to: usize,
    pub mix: usize,
    pub rule: Rule,
    pub allow_self: bool,
    pub weight: Dist,
    pub delay_ms: Dist,
    pub retinotopic_sigma_deg: Option<f64>,
}

/// A named receptor mix: the transmitter and the fraction of each synaptic weight given to each receptor.
#[derive(Clone, Debug)]
pub struct Mix {
    pub name: String,
    pub transmitter: String,
    pub fractions: BTreeMap<String, f64>,
}

#[derive(Clone)]
pub struct Model {
    pub name: String,
    pub dt_ms: f64,
    pub seed: u64,
    pub populations: Vec<PopulationSpec>,
    pub projections: Vec<ProjectionSpec>,
    pub mixes: Vec<Mix>,
    pub latency_windows: Vec<LatencyWindow>,
    pub provenance: Vec<Provenance>,
}

/// A published range for a population's response onset latency (`[[latency_window]]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatencyWindow {
    pub pop: u16,
    pub lo_ms: f64,
    pub hi_ms: f64,
}

/// Parses and validates a model. The error lists every problem found, one per line.
pub fn parse_model(text: &str) -> anyhow::Result<Model> {
    let raw: RawModel = toml::from_str(text).map_err(|e| anyhow::anyhow!("{}", e.message()))?;
    let tree: toml::Table = toml::from_str(text)?;
    let mut errs = Vec::new();
    let mut provenance = Vec::new();
    walk_tree(&tree, &mut provenance, &mut errs);

    if (raw.model.dt_ms - 0.1).abs() > 1e-12 {
        errs.push(format!(
            "model.dt_ms = {}: Phase 1 runs with dt = 0.1 ms only",
            raw.model.dt_ms
        ));
    }

    let mut mixes = Vec::new();
    for (name, table) in &raw.receptor_mix {
        if let Some(m) = parse_mix(name, table, &mut errs) {
            mixes.push(m);
        }
    }
    if mixes.len() > 16 {
        errs.push(format!(
            "receptor_mix: {} mixes, at most 16 fit the synapse format",
            mixes.len()
        ));
    }

    // None marks a population that failed validation: projections onto it are skipped, not reported again.
    let mut parsed: Vec<(String, Option<PopulationSpec>)> = Vec::new();
    for rp in &raw.population {
        if parsed.iter().any(|(name, _)| *name == rp.name) {
            errs.push(format!("population.{}: name used twice", rp.name));
        }
        parsed.push((
            rp.name.clone(),
            parse_population(rp, raw.model.dt_ms, &mut provenance, &mut errs),
        ));
    }

    let mut projections = Vec::new();
    for rp in &raw.projection {
        if let Some(p) = parse_projection(rp, &parsed, &mixes, &mut errs) {
            projections.push(p);
        }
    }
    let mut latency_windows = Vec::new();
    for w in &raw.latency_window {
        let path = format!("latency_window.{}", w.population);
        match parsed.iter().position(|(n, _)| *n == w.population) {
            None => errs.push(format!("{path}: unknown population \"{}\"", w.population)),
            Some(_) if !(w.lo_ms >= 0.0 && w.lo_ms < w.hi_ms) => {
                errs.push(format!("{path}: needs 0 ≤ lo_ms < hi_ms"))
            }
            Some(pop) => latency_windows.push(LatencyWindow {
                pop: pop as u16,
                lo_ms: w.lo_ms,
                hi_ms: w.hi_ms,
            }),
        }
    }
    let populations: Vec<PopulationSpec> = parsed.into_iter().filter_map(|(_, p)| p).collect();

    if !errs.is_empty() {
        anyhow::bail!("{}", errs.join("\n"));
    }
    Ok(Model {
        name: raw.model.name,
        dt_ms: raw.model.dt_ms,
        seed: raw.model.seed,
        populations,
        projections,
        mixes,
        latency_windows,
        provenance,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawModel {
    model: RawHeader,
    #[serde(default)]
    receptor_mix: BTreeMap<String, toml::Table>,
    #[serde(default)]
    population: Vec<RawPop>,
    #[serde(default)]
    projection: Vec<RawProj>,
    #[serde(default)]
    latency_window: Vec<RawWindow>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawWindow {
    population: String,
    lo_ms: f64,
    hi_ms: f64,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHeader {
    name: String,
    dt_ms: f64,
    seed: u64,
    #[allow(dead_code)]
    description: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawPop {
    name: String,
    model: String,
    #[serde(default)]
    region: String,
    n: Value,
    represents: Value,
    #[serde(default)]
    params: BTreeMap<String, Value>,
    #[serde(default)]
    init: BTreeMap<String, RawDist>,
    background: Option<RawBackground>,
    retinotopy: Option<RawPatch>,
    retina: Option<RetinaSpec>,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawDist {
    mean: f64,
    #[serde(default)]
    sd: f64,
    unit: Option<String>,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

/// `{ mean, sd }` or `{ path_mm, velocity_m_per_s, sd_rel }`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawDelay {
    mean: Option<f64>,
    sd: Option<f64>,
    path_mm: Option<f64>,
    velocity_m_per_s: Option<f64>,
    sd_rel: Option<f64>,
    unit: Option<String>,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawRetinotopic {
    sigma_deg: f64,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawBackground {
    k: f64,
    rate_hz: f64,
    weight: f64,
    receptor: String,
    /// Unit of `weight`.
    unit: Option<String>,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawRule {
    kind: String,
    p: Option<f64>,
    k: Option<u32>,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct RawProj {
    from: String,
    to: String,
    mix: String,
    rule: RawRule,
    #[serde(default)]
    allow_self: bool,
    weight: RawDist,
    delay_ms: RawDelay,
    retinotopic: Option<RawRetinotopic>,
    source: Option<String>,
    status: Option<String>,
    note: Option<String>,
}

const META: [&str; 4] = ["source", "status", "note", "unit"];

/// Provenance inherited from enclosing tables.
#[derive(Clone, Default)]
struct Inherited {
    source: Option<String>,
    status: Option<Status>,
    note: Option<String>,
}

fn parse_status(s: &str) -> Option<Status> {
    match s {
        "data" => Some(Status::Data),
        "simplified" => Some(Status::Simplified),
        "assumption" => Some(Status::Assumption),
        _ => None,
    }
}

fn walk_tree(tree: &toml::Table, out: &mut Vec<Provenance>, errs: &mut Vec<String>) {
    let top = Inherited::default();
    if let Some(Value::Table(mixes)) = tree.get("receptor_mix") {
        for (name, v) in mixes {
            walk(v, &format!("receptor_mix.{name}"), &top, None, out, errs);
        }
    }
    let name_of = |t: &Value, key: &str| {
        t.get(key)
            .and_then(Value::as_str)
            .unwrap_or("?")
            .to_string()
    };
    if let Some(Value::Array(pops)) = tree.get("population") {
        for p in pops {
            walk(
                p,
                &format!("population.{}", name_of(p, "name")),
                &top,
                None,
                out,
                errs,
            );
        }
    }
    if let Some(Value::Array(windows)) = tree.get("latency_window") {
        for w in windows {
            walk(
                w,
                &format!("latency_window.{}", name_of(w, "population")),
                &top,
                None,
                out,
                errs,
            );
        }
    }
    if let Some(Value::Array(projs)) = tree.get("projection") {
        for p in projs {
            let path = format!("projection.{}->{}", name_of(p, "from"), name_of(p, "to"));
            walk(p, &path, &top, None, out, errs);
        }
    }
}

fn walk(
    v: &Value,
    path: &str,
    inh: &Inherited,
    unit: Option<&str>,
    out: &mut Vec<Provenance>,
    errs: &mut Vec<String>,
) {
    match v {
        Value::Table(t) => {
            let mut own = inh.clone();
            if let Some(s) = t.get("source").and_then(Value::as_str) {
                own.source = Some(s.to_string());
            }
            if let Some(s) = t.get("status").and_then(Value::as_str) {
                own.status = parse_status(s).or_else(|| {
                    errs.push(format!(
                        "{path}.status = \"{s}\": must be data, simplified or assumption"
                    ));
                    Some(Status::Assumption) // keeps one bad status from producing an error per number
                });
            }
            if let Some(s) = t.get("note").and_then(Value::as_str) {
                own.note = Some(s.to_string());
            }
            let unit = t.get("unit").and_then(Value::as_str).or(unit);
            if let Some(value) = t.get("value") {
                walk(value, path, &own, unit, out, errs);
                return;
            }
            for (k, child) in t {
                if !META.contains(&k.as_str()) {
                    walk(child, &format!("{path}.{k}"), &own, unit, out, errs);
                }
            }
        }
        Value::Integer(_) | Value::Float(_) => {
            let value = v
                .as_float()
                .or_else(|| v.as_integer().map(|i| i as f64))
                .unwrap_or(f64::NAN);
            match (&inh.source, inh.status) {
                (Some(source), Some(status)) => out.push(Provenance {
                    path: path.to_string(),
                    value,
                    unit: unit.map(str::to_string),
                    source: source.clone(),
                    status,
                    note: inh.note.clone(),
                }),
                (None, _) => errs.push(format!("{path}: number has no source")),
                (_, None) => errs.push(format!("{path}: number has no status")),
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                walk(item, &format!("{path}[{i}]"), inh, unit, out, errs);
            }
        }
        _ => {}
    }
}

/// A parameter: a number or `{ value, unit?, source?, status?, note? }`. Returns the value and the unit.
fn num(v: &Value, path: &str) -> Result<(f64, Option<String>), String> {
    let as_f64 = |v: &Value| v.as_float().or_else(|| v.as_integer().map(|i| i as f64));
    if let Some(x) = as_f64(v) {
        return Ok((x, None));
    }
    let Value::Table(t) = v else {
        return Err(format!("{path}: expected a number"));
    };
    if let Some(k) = t
        .keys()
        .find(|k| !["value", "unit", "source", "status", "note"].contains(&k.as_str()))
    {
        return Err(format!("{path}: unknown key `{k}`"));
    }
    let x = t
        .get("value")
        .and_then(as_f64)
        .ok_or_else(|| format!("{path}: missing numeric `value`"))?;
    Ok((x, t.get("unit").and_then(Value::as_str).map(str::to_string)))
}

fn check_unit(path: &str, given: Option<&str>, expected: &str, errs: &mut Vec<String>) {
    if let Some(u) = given
        && u != expected
    {
        errs.push(format!(
            "{path}: unit \"{u}\" given, expected \"{expected}\""
        ));
    }
}

fn parse_mix(name: &str, t: &toml::Table, errs: &mut Vec<String>) -> Option<Mix> {
    let path = format!("receptor_mix.{name}");
    let transmitter = match t.get("transmitter").and_then(Value::as_str) {
        Some(s @ ("glutamate" | "gaba")) => s.to_string(),
        Some(s) => {
            errs.push(format!(
                "{path}.transmitter = \"{s}\": must be glutamate or gaba"
            ));
            return None;
        }
        None => {
            errs.push(format!("{path}: missing transmitter"));
            return None;
        }
    };
    let acts_on: &[&str] = if transmitter == "glutamate" {
        &["ex", "ampa", "nmda"]
    } else {
        &["in", "gaba_a", "gaba_b"]
    };
    let mut fractions = BTreeMap::new();
    let n_errs = errs.len();
    for (k, v) in t {
        if k == "transmitter" || ["source", "status", "note"].contains(&k.as_str()) {
            continue;
        }
        match v.as_float().or_else(|| v.as_integer().map(|i| i as f64)) {
            Some(f) if f >= 0.0 => {
                if !acts_on.contains(&k.as_str()) {
                    errs.push(format!(
                        "{path}: transmitter \"{transmitter}\" does not act on receptor \"{k}\""
                    ));
                }
                fractions.insert(k.clone(), f);
            }
            _ => errs.push(format!("{path}.{k}: must be a fraction ≥ 0")),
        }
    }
    (errs.len() == n_errs).then(|| Mix {
        name: name.to_string(),
        transmitter,
        fractions,
    })
}

fn parse_population(
    rp: &RawPop,
    dt_ms: f64,
    prov: &mut Vec<Provenance>,
    errs: &mut Vec<String>,
) -> Option<PopulationSpec> {
    let path = format!("population.{}", rp.name);
    let n_errs = errs.len();
    let Some(model) = model_by_name(&rp.model) else {
        errs.push(format!(
            "{path}.model = \"{}\": unknown model (lif, adex, poisson)",
            rp.model
        ));
        return None;
    };

    let n = match num(&rp.n, &format!("{path}.n")) {
        Ok((x, _)) if x >= 1.0 && x.fract() == 0.0 && x <= u32::MAX as f64 => x as u32,
        Ok((x, _)) => {
            errs.push(format!("{path}.n = {x}: must be a whole number ≥ 1"));
            0
        }
        Err(e) => {
            errs.push(e);
            0
        }
    };
    let represents = match num(&rp.represents, &format!("{path}.represents")) {
        Ok((x, _)) if x > 0.0 => x,
        Ok((x, _)) => {
            errs.push(format!("{path}.represents = {x}: must be > 0"));
            0.0
        }
        Err(e) => {
            errs.push(e);
            0.0
        }
    };

    let mut params = BTreeMap::new();
    for (k, v) in &rp.params {
        let ppath = format!("{path}.params.{k}");
        let Some(spec) = model.params().iter().find(|s| s.name == k) else {
            let known: Vec<_> = model.params().iter().map(|s| s.name).collect();
            errs.push(format!(
                "{ppath}: unknown parameter of model {} (known: {})",
                model.name(),
                known.join(", ")
            ));
            continue;
        };
        match num(v, &ppath) {
            Ok((x, unit)) => {
                check_unit(&ppath, unit.as_deref(), spec.unit, errs);
                if !(spec.min..=spec.max).contains(&x) {
                    let lo = if spec.min == f64::MIN_POSITIVE {
                        "(0".to_string()
                    } else {
                        format!("[{}", spec.min)
                    };
                    errs.push(format!(
                        "{ppath} = {x}: outside {lo}, {}] {}",
                        spec.max, spec.unit
                    ));
                }
                params.insert(k.clone(), x);
            }
            Err(e) => errs.push(e),
        }
    }
    for spec in model.params() {
        if params.contains_key(spec.name) {
            continue;
        }
        match spec.default {
            Some(d) => {
                params.insert(spec.name.to_string(), d);
                prov.push(Provenance {
                    path: format!("{path}.params.{}", spec.name),
                    value: d,
                    unit: Some(spec.unit.to_string()),
                    source: format!("engine default for model {}", model.name()),
                    status: Status::Assumption,
                    note: Some("not set in the model file".into()),
                });
            }
            None => errs.push(format!(
                "{path}.params.{}: missing ({})",
                spec.name, spec.unit
            )),
        }
    }
    if errs.len() == n_errs {
        errs.extend(
            model
                .check(&params)
                .into_iter()
                .map(|m| format!("{path}: {m}")),
        );
    }

    let mut init = BTreeMap::new();
    for (var, d) in &rp.init {
        if !model.state_vars().contains(&var.as_str()) {
            errs.push(format!(
                "{path}.init.{var}: not a state variable of model {}",
                model.name()
            ));
        } else if d.sd < 0.0 {
            errs.push(format!("{path}.init.{var}.sd: must be ≥ 0"));
        }
        init.insert(
            var.clone(),
            Dist {
                mean: d.mean,
                sd: d.sd,
            },
        );
    }

    let background = rp.background.as_ref().and_then(|b| {
        let bpath = format!("{path}.background");
        let Some(receptor) = model.receptors().iter().position(|r| *r == b.receptor) else {
            errs.push(format!(
                "{bpath}.receptor = \"{}\": model {} has inputs ({})",
                b.receptor,
                model.name(),
                model.receptors().join(", ")
            ));
            return None;
        };
        check_unit(&bpath, b.unit.as_deref(), model.weight_unit(), errs);
        let lambda = b.k * b.rate_hz * dt_ms / 1000.0;
        // shortcut: small-λ Poisson sampler, add a normal approximation above λ=50
        if b.k < 0.0 || b.rate_hz < 0.0 || lambda > 50.0 {
            errs.push(format!(
                "{bpath}: k and rate_hz must be ≥ 0 with k·rate·dt ≤ 50 (is {lambda})"
            ));
        }
        Some(Background {
            k: b.k,
            rate_hz: b.rate_hz,
            weight: b.weight,
            receptor,
        })
    });

    let retinotopy = rp.retinotopy.as_ref().map(|r| Patch {
        az_deg: r.az_deg,
        el_deg: r.el_deg,
    });
    if let Some(r) = retinotopy
        && !(r.az_deg[0] < r.az_deg[1] && r.el_deg[0] < r.el_deg[1])
    {
        errs.push(format!(
            "{path}.retinotopy: each range must be [low, high] with low < high"
        ));
    }

    if let Some(r) = &rp.retina {
        let rpath = format!("{path}.retina");
        if model.name() != "poisson" || rp.retinotopy.is_none() {
            errs.push(format!(
                "{rpath}: only a poisson population with a retinotopy patch can be a retina"
            ));
        }
        let positive = [
            r.sigma_center_deg,
            r.sigma_surround_deg,
            r.tau_fast_ms,
            r.tau_slow_ms,
        ];
        let non_negative = [
            r.surround_weight,
            r.transient_weight,
            r.gain_hz,
            r.baseline_hz,
            r.delay_ms,
        ];
        if positive.iter().any(|x| x.is_nan() || *x <= 0.0)
            || non_negative.iter().any(|x| x.is_nan() || *x < 0.0)
        {
            errs.push(format!(
                "{rpath}: sigmas and taus must be > 0; weights, gain, baseline and delay ≥ 0"
            ));
        }
    }

    (errs.len() == n_errs).then(|| PopulationSpec {
        name: rp.name.clone(),
        model,
        region: rp.region.clone(),
        n,
        represents,
        params,
        init,
        background,
        retinotopy,
        retina: rp.retina.clone(),
    })
}

fn parse_projection(
    rp: &RawProj,
    pops: &[(String, Option<PopulationSpec>)],
    mixes: &[Mix],
    errs: &mut Vec<String>,
) -> Option<ProjectionSpec> {
    let path = format!("projection.{}->{}", rp.from, rp.to);
    let find = |name: &str| pops.iter().position(|(n, _)| n == name);
    let (Some(from), Some(to)) = (find(&rp.from), find(&rp.to)) else {
        let missing = if find(&rp.from).is_none() {
            &rp.from
        } else {
            &rp.to
        };
        errs.push(format!("{path}: unknown population \"{missing}\""));
        return None;
    };
    let (Some(source), Some(target)) = (&pops[from].1, &pops[to].1) else {
        return None;
    };
    let both_retinotopic = source.retinotopy.is_some() && target.retinotopy.is_some();
    let target = target.model;
    if target.receptors().is_empty() {
        errs.push(format!(
            "{path}: a {} population cannot receive synapses",
            target.name()
        ));
        return None;
    }
    let Some(mix) = mixes.iter().position(|m| m.name == rp.mix) else {
        errs.push(format!("{path}.mix = \"{}\": no such receptor_mix", rp.mix));
        return None;
    };
    let n_errs = errs.len();
    for r in mixes[mix].fractions.keys() {
        if !target.receptors().contains(&r.as_str()) {
            errs.push(format!(
                "{path}: receptor \"{r}\" of mix \"{}\" is not an input of model {} ({})",
                rp.mix,
                target.name(),
                target.receptors().join(", ")
            ));
        }
    }

    let r = &rp.rule;
    let unit_p = |p: Option<f64>, hi_open: bool, errs: &mut Vec<String>| match p {
        Some(p) if p >= 0.0 && (p < 1.0 || (!hi_open && p == 1.0)) => p,
        _ => {
            errs.push(format!(
                "{path}.rule.p: needs a probability in [0, 1{}",
                if hi_open { ")" } else { "]" }
            ));
            0.0
        }
    };
    let rule = match r.kind.as_str() {
        "pairwise" => Rule::Pairwise {
            p: unit_p(r.p, false, errs),
        },
        "fixed_total" => Rule::FixedTotal {
            p: unit_p(r.p, true, errs),
        },
        "fixed_indegree" => match r.k {
            Some(k) => Rule::FixedIndegree { k },
            None => {
                errs.push(format!("{path}.rule.k: missing"));
                Rule::FixedIndegree { k: 0 }
            }
        },
        other => {
            errs.push(format!(
                "{path}.rule.kind = \"{other}\": must be pairwise, fixed_indegree or fixed_total"
            ));
            Rule::FixedIndegree { k: 0 }
        }
    };

    let w = &rp.weight;
    check_unit(
        &format!("{path}.weight"),
        w.unit.as_deref(),
        target.weight_unit(),
        errs,
    );
    if w.sd < 0.0 {
        errs.push(format!("{path}.weight.sd: must be ≥ 0"));
    }
    if target.weight_unit() == "nS" && w.mean < 0.0 {
        errs.push(format!("{path}.weight.mean: conductances must be ≥ 0"));
    }
    let d = &rp.delay_ms;
    check_unit(&format!("{path}.delay_ms"), d.unit.as_deref(), "ms", errs);
    let (mean, sd) = match (d.mean, d.path_mm, d.velocity_m_per_s) {
        (Some(mean), None, None) if d.sd_rel.is_none() => (mean, d.sd.unwrap_or(0.0)),
        (None, Some(mm), Some(v)) if d.sd.is_none() && v > 0.0 => {
            let mean = mm / v; // mm / (m/s) = ms
            (mean, d.sd_rel.unwrap_or(0.0) * mean)
        }
        _ => {
            errs.push(format!(
                "{path}.delay_ms: give {{ mean, sd }} or {{ path_mm, velocity_m_per_s > 0, sd_rel }}"
            ));
            (1.0, 0.0)
        }
    };
    if !(mean > 0.0 && mean <= 409.5) || sd < 0.0 {
        errs.push(format!(
            "{path}.delay_ms: mean must be in (0, 409.5] ms and sd ≥ 0"
        ));
    }
    if let Some(r) = &rp.retinotopic {
        if !matches!(rule, Rule::FixedIndegree { .. }) {
            errs.push(format!(
                "{path}.retinotopic: only works with rule fixed_indegree"
            ));
        }
        if !both_retinotopic {
            errs.push(format!(
                "{path}.retinotopic: both populations need a retinotopy patch"
            ));
        }
        if r.sigma_deg.is_nan() || r.sigma_deg <= 0.0 {
            errs.push(format!("{path}.retinotopic.sigma_deg: must be > 0"));
        }
    }

    (errs.len() == n_errs).then_some(ProjectionSpec {
        from,
        to,
        mix,
        rule,
        allow_self: rp.allow_self,
        weight: Dist {
            mean: w.mean,
            sd: w.sd,
        },
        delay_ms: Dist { mean, sd },
        retinotopic_sigma_deg: rp.retinotopic.as_ref().map(|r| r.sigma_deg),
    })
}

/// Reads, parses and validates a model file.
pub fn load_model(path: &Path) -> anyhow::Result<Model> {
    let text =
        std::fs::read_to_string(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))?;
    parse_model(&text).map_err(|e| anyhow::anyhow!("{}:\n{e}", path.display()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const MINI: &str = r#"
[model]
name = "mini"
dt_ms = 0.1
seed = 1

[receptor_mix.exc]
transmitter = "glutamate"
source = "test"
status = "assumption"
ex = 1.0

[[population]]
name = "E"
model = "lif"
source = "Brunel 2000, J Comput Neurosci 8:183"
status = "data"
n = 100
represents = 100
params = { tau_m = 20.0, C_m = { value = 250.0, unit = "pF", status = "assumption", source = "chosen" }, E_L = -70.0, V_th = -50.0, V_reset = -60.0, t_ref = 2.0, tau_syn_ex = 0.5, tau_syn_in = 0.5 }

[[population]]
name = "I"
model = "lif"
source = "Brunel 2000"
status = "data"
n = 25
represents = 25
params = { tau_m = 20.0, C_m = 250.0, E_L = -70.0, V_th = -50.0, V_reset = -60.0, t_ref = 2.0, tau_syn_ex = 0.5, tau_syn_in = 0.5 }

[[projection]]
from = "E"
to = "I"
mix = "exc"
source = "Brunel 2000"
status = "data"
rule = { kind = "fixed_indegree", k = 10 }
weight = { mean = 87.8, sd = 0.0 }
delay_ms = { mean = 1.5, sd = 0.0 }
"#;

    fn err(text: &str) -> String {
        match parse_model(text) {
            Ok(_) => panic!("expected an error"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn parses_minimal_model() {
        let m = parse_model(MINI).unwrap();
        assert_eq!(m.populations.len(), 2);
        assert_eq!(m.projections.len(), 1);
        assert_eq!(m.populations[0].params["tau_m"], 20.0);
        assert_eq!(m.populations[0].n, 100);
        let p = m
            .provenance
            .iter()
            .find(|p| p.path == "population.E.params.tau_m")
            .unwrap();
        assert_eq!(p.source, "Brunel 2000, J Comput Neurosci 8:183");
        assert_eq!(p.status, Status::Data);
        assert!(
            m.provenance
                .iter()
                .any(|p| p.path == "projection.E->I.weight.mean")
        );
        assert!(m.provenance.iter().any(|p| p.path == "receptor_mix.exc.ex"));
    }

    #[test]
    fn inline_provenance_overrides_inherited() {
        let m = parse_model(MINI).unwrap();
        let p = m
            .provenance
            .iter()
            .find(|p| p.path == "population.E.params.C_m")
            .unwrap();
        assert_eq!(p.status, Status::Assumption);
        assert_eq!(p.source, "chosen");
        assert_eq!(p.unit.as_deref(), Some("pF"));
    }

    #[test]
    fn defaults_are_listed_as_assumptions() {
        let m = parse_model(MINI).unwrap();
        let p = m
            .provenance
            .iter()
            .find(|p| p.path == "population.E.params.I_e")
            .unwrap();
        assert_eq!(p.status, Status::Assumption);
        assert_eq!(m.populations[0].params["I_e"], 0.0);
    }

    #[test]
    fn rejects_number_without_source() {
        let e = err(&MINI.replacen("source = \"Brunel 2000, J Comput Neurosci 8:183\"\n", "", 1));
        assert!(e.contains("population.E.n") && e.contains("source"), "{e}");
    }

    #[test]
    fn rejects_unknown_key() {
        let e = err(&MINI.replacen("n = 100\n", "n = 100\ntau_mm = 10\n", 1));
        assert!(e.contains("tau_mm"), "{e}");
        let e = err(&MINI.replacen("tau_m = 20.0, C_m = {", "tau_mm = 20.0, C_m = {", 1));
        assert!(e.contains("tau_mm"), "{e}");
    }

    #[test]
    fn rejects_wrong_unit() {
        let e = err(&MINI.replacen("unit = \"pF\"", "unit = \"ms\"", 1));
        assert!(e.contains("C_m") && e.contains("pF"), "{e}");
    }

    #[test]
    fn rejects_out_of_range() {
        let e = err(&MINI.replacen("tau_m = 20.0, C_m = {", "tau_m = -1.0, C_m = {", 1));
        assert!(e.contains("tau_m"), "{e}");
    }

    #[test]
    fn rejects_unknown_population() {
        let e = err(&MINI.replacen("to = \"I\"", "to = \"X\"", 1));
        assert!(e.contains("\"X\""), "{e}");
    }

    #[test]
    fn rejects_receptor_not_in_target() {
        let e = err(&MINI.replacen("ex = 1.0", "ampa = 1.0", 1));
        assert!(e.contains("ampa"), "{e}");
    }

    #[test]
    fn rejects_transmitter_that_does_not_fit_receptors() {
        let e = err(&MINI.replacen("transmitter = \"glutamate\"", "transmitter = \"gaba\"", 1));
        assert!(e.contains("gaba") && e.contains("ex"), "{e}");
    }

    #[test]
    fn rejects_dt_other_than_0_1() {
        let e = err(&MINI.replacen("dt_ms = 0.1", "dt_ms = 0.05", 1));
        assert!(e.contains("dt_ms"), "{e}");
    }

    #[test]
    fn reports_all_errors_at_once() {
        let text = MINI
            .replacen("tau_m = 20.0, C_m = {", "tau_m = -1.0, C_m = {", 1)
            .replacen("unit = \"pF\"", "unit = \"ms\"", 1)
            .replacen("to = \"I\"", "to = \"X\"", 1);
        let e = err(&text);
        assert_eq!(e.lines().count(), 3, "{e}");
    }

    #[test]
    fn retinotopic_requires_fixed_indegree_and_positions() {
        use crate::testing::{lif, model, proj};
        let patch = "retinotopy = { az_deg = [0.5, 10.5], el_deg = [-5.0, 5.0] }";
        let retino = "retinotopic = { sigma_deg = 0.5 }\n";
        let pairwise = proj(
            "A",
            "B",
            "exc",
            "{ kind = \"pairwise\", p = 0.1 }",
            "{ mean = 1.0, sd = 0.0 }",
            "{ mean = 1.0, sd = 0.0 }",
        );
        let e = err(&model(
            1,
            &[
                lif("A", 10, "", patch),
                lif("B", 10, "", patch),
                pairwise + retino,
            ],
        ));
        assert!(
            e.contains("projection.A->B") && e.contains("fixed_indegree"),
            "{e}"
        );
        let indeg = proj(
            "A",
            "B",
            "exc",
            "{ kind = \"fixed_indegree\", k = 2 }",
            "{ mean = 1.0, sd = 0.0 }",
            "{ mean = 1.0, sd = 0.0 }",
        );
        let e = err(&model(
            1,
            &[
                lif("A", 10, "", patch),
                lif("B", 10, "", ""),
                indeg + retino,
            ],
        ));
        assert!(
            e.contains("projection.A->B") && e.contains("retinotopy"),
            "{e}"
        );
        let bad = lif(
            "C",
            10,
            "",
            "retinotopy = { az_deg = [3.0, 1.0], el_deg = [-5.0, 5.0] }",
        );
        assert!(err(&model(1, &[bad])).contains("population.C.retinotopy"));
    }
}
