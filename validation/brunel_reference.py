"""Brian2 reference statistics for models/brunel2000.toml (Brunel 2000, g = 5, nu_ext = 2 nu_thr).

Writes crates/engine/tests/fixtures/brunel_reference.json: E and I rates and the mean CV of the
interspike intervals of E neurons over 0.2-1.2 s. Run from the repository root:
    validation/.venv/bin/python -I validation/brunel_reference.py

Same model as the TOML file: LIF with exponential currents (tau_syn 0.5 ms), integrated exactly; fixed
in-degree 1000 from E and 250 from I (sources drawn uniformly with replacement; the engine also redraws
self-connections, which changes ~0.01% of synapses); Poisson background of 1000 inputs at 20 Hz each.
Statistics only: the random connectivity differs from the engine's, so compare rates and CV, not spikes.
"""

import json
import pathlib

import brian2 as b2
import numpy as np
from brian2 import Hz, ms, mV, pA, pF

OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/engine/tests/fixtures/brunel_reference.json"
DT, T, T0 = 0.1, 1200.0, 200.0
NE, NI, CE, CI = 10000, 2500, 1000, 250
J = 54.9602  # pA: 0.1 mV x PSC/PSP(250 pF, 20 ms, 0.5 ms)
G_REL = 5.0
MIN_SPIKES = 3  # a neuron needs this many spikes in the window to have a CV

b2.defaultclock.dt = DT * ms
b2.seed(1)
rng = np.random.default_rng(1)
N = NE + NI

ns = dict(tau_m=20 * ms, E_L=-70 * mV, V_th=-50 * mV, V_reset=-60 * mV, C_m=250 * pF, tau_syn=0.5 * ms)
G = b2.NeuronGroup(N, "dv/dt = (E_L - v)/tau_m + I/C_m : volt (unless refractory)\ndI/dt = -I/tau_syn : amp",
                   threshold="v >= V_th", reset="v = V_reset", refractory=2 * ms, method="exact", namespace=ns)
G.v = rng.normal(-60.0, 5.0, N) * mV

post = np.repeat(np.arange(N), CE)
SE = b2.Synapses(G, G, on_pre=f"I_post += {J}*pA", delay=1.5 * ms)
SE.connect(i=rng.integers(0, NE, N * CE), j=post)
post = np.repeat(np.arange(N), CI)
SI = b2.Synapses(G, G, on_pre=f"I_post += {-G_REL * J}*pA", delay=1.5 * ms)
SI.connect(i=NE + rng.integers(0, NI, N * CI), j=post)
bg = b2.PoissonInput(G, "I", N=CE, rate=20 * Hz, weight=J * pA)
mon = b2.SpikeMonitor(G)

b2.Network(G, SE, SI, bg, mon).run(T * ms, report="text", report_period=60 * b2.second)

i, t = np.asarray(mon.i), np.asarray(mon.t / ms)
keep = (t >= T0) & (t < T)
i, t = i[keep], t[keep]
secs = (T - T0) / 1000
rate_e = np.sum(i < NE) / (NE * secs)
rate_i = np.sum(i >= NE) / (NI * secs)
order = np.lexsort((t, i))
i, t = i[order], t[order]
cvs = []
for n in range(NE):
    ts = t[np.searchsorted(i, n, "left"):np.searchsorted(i, n, "right")]
    if len(ts) >= MIN_SPIKES:
        isi = np.diff(ts)
        cvs.append(isi.std() / isi.mean())
doc = dict(generator="validation/brunel_reference.py", brian2_version=b2.__version__, dt_ms=DT, duration_ms=T,
           window_ms=[T0, T], rate_e_hz=float(rate_e), rate_i_hz=float(rate_i), cv_e_mean=float(np.mean(cvs)),
           cv_min_spikes=MIN_SPIKES, cv_neurons=len(cvs))
OUT.write_text(json.dumps(doc, indent=2) + "\n")
print(json.dumps(doc, indent=2))
