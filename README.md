# pypsa-cba

Deterministic cost–benefit analysis (CBA) for TOOT and PINT projects in solved [PyPSA](https://pypsa.org/) networks. The package derives and re-optimizes counterfactual networks, calculates snapshot-weighted welfare by country, discounts costs and benefits, compares individual projects with their sum and bundle, and applies selectable compensation frameworks.

The implementation is based on the CBA parts of `pypsa-monte_carlo` branch `postproc_local_test`, generalized into a standalone workflow without study-specific paths or project names.

## Features

- One solved PyPSA NetCDF reference network as input.
- TOOT: remove explicitly named links, lines, generators, storage units, or transformers.
- PINT: add fixed-capacity PyPSA component records from YAML.
- Fixed existing capacities and re-optimized operation in every scenario.
- Parallel, resumable scenario solves with Snakemake; Gurobi by default and other PyPSA solvers configurable.
- Producer, storage, consumer, line-congestion, and link-congestion welfare with snapshot objective weights.
- Configurable NPV timing, country cost allocations, and Frameworks 1a–1c and 2a–2c.
- CSV tables, deterministic figures, a Python API/CLI, and a synthetic example notebook.

## Installation

Python 3.11 or newer is required.

```bash
python -m pip install -e ".[gurobi,dev]"
```

The `gurobi` extra installs the Python client; a working Gurobi license is still required. For a free solver, omit that extra and set `solver.name: highs` in the study YAML.

With pixi, the declared environment includes Gurobi, HiGHS, and development tools:

```bash
pixi install
pixi run test
```

## Quickstart

Copy `config/study.yaml`, `config/project_costs.csv`, and `config/country_costs.csv`, then adapt them to your network. Paths in the YAML are resolved relative to the YAML file.

```bash
pypsa-cba validate --config config/study.yaml
pypsa-cba run --config config/study.yaml --jobs 4
```

The CLI wraps Snakemake with `--keep-going --keep-incomplete --rerun-incomplete`: independent scenario solves can finish when another solve fails, failure metrics are retained, and CBA/compensation are not produced until every required scenario is optimal.

To rebuild only post-processing outputs after successful solves:

```bash
pypsa-cba analyze --config config/study.yaml
```

To inspect the generated scenario list:

```bash
pypsa-cba scenarios --config config/study.yaml
```

## TOOT/PINT comparisons

The reference contains TOOT assets and does not contain PINT assets. Existing optimized capacities are fixed before any scenario is solved.

| Comparison | Annual benefit |
|---|---|
| TOOT project | `welfare(reference) - welfare(reference without project)` |
| PINT project | `welfare(reference with project) - welfare(reference)` |
| Sum of projects | Sum of the individual project benefits |
| Bundle | `welfare(all projects) - welfare(no projects)` |

`all projects` adds every PINT project and retains every TOOT project. `no projects` removes every TOOT project and adds no PINT project. The bundle therefore captures interactions that reference-based individual benefits can miss.

## Project definition

```yaml
projects:
  - name: Existing interconnector
    type: toot
    assets:
      links: [EXISTING_IC]

  - name: Candidate interconnector
    type: pint
    components:
      links:
        - name: CANDIDATE_IC
          bus0: DE1
          bus1: GB1
          p_nom: 20
          efficiency: 0.98
          marginal_cost: 0
```

PINT assets must connect to existing buses and have fixed positive nominal capacities. See `docs/configuration.md` for all settings and cost CSV schemas.

## Selecting compensation frameworks

By default, all six cases run. Select any non-empty subset in the study YAML:

```yaml
compensation:
  cases: [1a, 2c]
  benefit_threshold: 0.10
  north_sea: [DE, DK, NL, BE, GB, FR]
```

Only selected cases appear in compensation tables and case-specific figures. Framework 1 implements minimum compensation; Framework 2 aligns cost and benefit shares. Both apply country CAPEX receipt caps. See `docs/methodology.md`.

## Synthetic example

The example builds a three-country network with one TOOT and one PINT interconnector and runs the complete workflow with HiGHS:

```bash
python examples/synthetic/run_example.py
```

Or open `examples/synthetic/example.ipynb` and run its cells. Results are written to `examples/synthetic/results/`; the expected scenario manifest and validation invariants are under `examples/synthetic/expected/`.

## Outputs

The configured results directory contains:

- `reference.nc`, `scenario_manifest.csv`, and derived `networks/<scenario>.nc` files;
- `scenarios/<scenario>/{network.nc,metrics.json,welfare.csv}` for successful solves;
- `welfare_by_country.csv` combining all scenarios;
- `analysis/project_benefits.csv`, `welfare_component_benefits.csv`, `project_summary.csv`, `project_costs_npv.csv`;
- `analysis/compensation.csv`, `country_positions.csv`, `transfer_volumes.csv`;
- `analysis/transition_matrix.csv`, `country_transitions.csv`, `volume_decomposition.csv`, `validation_checks.csv`;
- `analysis/run_summary.json` and deterministic figures under `analysis/figures/`.

Internal calculations use EUR. Input cost columns explicitly use millions of euros; exported monetary columns carry an `_eur` suffix.

## Development

```bash
pytest
ruff check .
python -m compileall pypsa_cba tests examples/synthetic
```

The solver integration test and example use HiGHS, while the default study solver remains Gurobi. Monte Carlo sampling, loss probabilities, ex-post adjustment, variability distributions, and no-regret percentile designs are intentionally outside this deterministic version.
