# Synthetic study

`build_network.py` creates the small three-country PyPSA NetCDF input on first run. It contains an existing DE–GB TOOT interconnector, a candidate DE–GB PINT interconnector, and a GB–FR AC connection so a non-host country can participate in compensation.

Run from the repository root:

```bash
python examples/synthetic/run_example.py
```

The example uses HiGHS and writes results to `results/` beside this README. `expected/scenario_manifest.csv` and `expected/validation_checks.csv` define the reproducible scenario and accounting invariants checked by `tests/test_example.py`.
