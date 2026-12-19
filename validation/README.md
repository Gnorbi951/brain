# Validation

Reference data for the engine's tests, computed with independent simulators. The engine's tests read the
committed fixtures; you only need this folder to regenerate them.

```sh
python3 -m venv validation/.venv
validation/.venv/bin/pip install -r validation/requirements.txt
validation/.venv/bin/python -I validation/adex_traces.py
```

- `adex_traces.py`: AdEx traces from Brian2 (numpy target, float64, forward Euler), written to
  `crates/engine/tests/fixtures/adex_step.json` and `adex_receptors.json`. The script's docstring explains
  how its schedule matches the engine's step order.

Tested with Python 3.14 and the versions pinned in `requirements.txt`.
