"""Reference traces for the engine's AdEx kernel, computed with Brian2 (numpy target, float64).

Writes crates/engine/tests/fixtures/adex_step.json and adex_receptors.json.
Run from the repository root:  validation/.venv/bin/python -I validation/adex_traces.py

Schedule match: the engine adds this step's inputs, then takes one forward-Euler step, then checks the
threshold. Brian2 applies on_pre effects in the 'synapses' slot, after that step's state update, so an input
the engine receives in step m is emitted here at (m - 1)·dt with zero delay. V is recorded at 'end', after
reset, like the engine's probes; conductances are recorded before the 'synapses' slot for the same reason.
"""

import json
import pathlib

import brian2 as b2
import numpy as np
from brian2 import ms, mV, nS, pA, pF

b2.prefs.codegen.target = "numpy"
DT = 0.1
b2.defaultclock.dt = DT * ms
OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/engine/tests/fixtures"

# Brette & Gerstner 2005, tonic spiking; receptor kinetics as in the engine's test helper.
TONIC = dict(
    C_m=281.0, g_L=30.0, E_L=-70.6, V_T=-50.4, Delta_T=2.0, V_reset=-70.6, V_peak=-40.4, t_ref=0.0,
    a=4.0, b=80.5, tau_w=144.0, I_e=0.0,
    E_ampa=0.0, tau_ampa=2.0, E_nmda=0.0, tau_nmda_rise=2.0, tau_nmda_decay=100.0, mg_mM=1.0,
    E_gaba_a=-70.0, tau_gaba_a=5.0, E_gaba_b=-95.0, tau_gaba_b_rise=50.0, tau_gaba_b_decay=200.0,
)
UNITS = dict(C_m=pF, g_L=nS, a=nS, b=pA, I_e=pA, t_ref=ms, mg_mM=1)
for k in TONIC:
    UNITS.setdefault(k, ms if k.startswith("tau") else mV)

EQS = """
dv/dt = (-g_L*(v - E_L) + g_L*Delta_T*exp(clip((v - V_T)/Delta_T, -1e9, 20)) - w - I_syn + I_e)/C_m : volt (unless refractory)
dw/dt = (a*(v - E_L) - w)/tau_w : amp
I_syn = g_ampa*(v - E_ampa) + g_nmda*B*(v - E_nmda) + g_gaba_a*(v - E_gaba_a) + g_gaba_b*(v - E_gaba_b) : amp
B = 1/(1 + exp(-0.062*v/mV)*mg_mM/3.57) : 1
dg_ampa/dt = -g_ampa/tau_ampa : siemens
dg_nmda/dt = (h_nmda - g_nmda)/tau_nmda_decay : siemens
dh_nmda/dt = -h_nmda/tau_nmda_rise : siemens
dg_gaba_a/dt = -g_gaba_a/tau_gaba_a : siemens
dg_gaba_b/dt = (h_gaba_b - g_gaba_b)/tau_gaba_b_decay : siemens
dh_gaba_b/dt = -h_gaba_b/tau_gaba_b_rise : siemens
"""


def peak_norm(tr, td):
    """1 / peak of the dual exponential for a unit jump in h (the engine's f)."""
    tp = tr * td * np.log(td / tr) / (td - tr)
    return 1.0 / (tr / (tr - td) * (np.exp(-tp / tr) - np.exp(-tp / td)))


def group(p, n):
    ns = {k: v * UNITS[k] for k, v in p.items()}
    ns["f_nmda"] = peak_norm(p["tau_nmda_rise"], p["tau_nmda_decay"])
    ns["f_gaba_b"] = peak_norm(p["tau_gaba_b_rise"], p["tau_gaba_b_decay"])
    g = b2.NeuronGroup(n, EQS, threshold="v >= V_peak", reset="v = V_reset; w += b",
                       refractory=p["t_ref"] * ms, method="euler", namespace=ns)
    g.v = p["E_L"] * mV
    return g


def save(name, p, **traces):
    doc = dict(generator="validation/adex_traces.py", brian2_version=b2.__version__, dt_ms=DT, params=p, **traces)
    (OUT / name).write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print("wrote", OUT / name)


def r(xs):
    return [float(f"{x:.9g}") for x in xs]


def step_fixture():
    p = dict(TONIC, I_e=800.0)
    g = group(p, 1)
    vm = b2.StateMonitor(g, "v", record=0, when="end")
    sm = b2.SpikeMonitor(g)
    b2.Network(g, vm, sm).run(5000 * DT * ms)
    v = vm.v[0] / mV
    assert len(v) == 5000
    save("adex_step.json", p, V=r(v), spike_steps=[int(round(t / (DT * ms))) for t in sm.t])


def receptor_fixture():
    p = dict(TONIC, E_L=-60.0, a=0.0, b=0.0)
    m = 101  # engine step in which the 1 nS input arrives
    g = group(p, 4)
    gen = b2.SpikeGeneratorGroup(1, [0], [(m - 1) * DT] * ms)
    effects = ["g_ampa_post += 1*nS", "h_nmda_post += f_nmda*nS", "g_gaba_a_post += 1*nS", "h_gaba_b_post += f_gaba_b*nS"]
    syns = []
    for j, eff in enumerate(effects):
        s = b2.Synapses(gen, g, on_pre=eff, namespace=g.namespace)
        s.connect(i=0, j=j)
        syns.append(s)
    names = ["ampa", "nmda", "gaba_a", "gaba_b"]
    vmon = b2.StateMonitor(g, "v", record=True, when="end")
    # g before this step's on_pre effects: the engine adds an input at the start of the next step instead.
    gmon = b2.StateMonitor(g, [f"g_{n}" for n in names], record=True, when="before_synapses")
    b2.Network(g, gen, vmon, gmon, *syns).run(3000 * DT * ms)
    traces = {}
    for j, n in enumerate(names):
        traces[n] = dict(V=r(vmon.v[j] / mV), g=r(getattr(gmon, f"g_{n}")[j] / nS))
        others = [o for o in names if o != n]
        assert all(np.all(getattr(gmon, f"g_{o}")[j] == 0) for o in others)
    save("adex_receptors.json", p, input_step=m, receptors=traces)


step_fixture()
receptor_fixture()
