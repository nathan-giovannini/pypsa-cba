# Configuration reference

A study consists of one YAML file and two CSV files. All relative paths in YAML are resolved relative to the YAML file, not the process working directory.

## Study YAML

```yaml
study: my_study
network: ../inputs/solved_2040.nc
results_dir: ../results/my_study
project_costs: project_costs.csv
country_costs: country_costs.csv

solver:
  name: gurobi
  threads: 1
  options: {threads: 1}

economics:
  base_year: 2024
  study_year: 2040
  start_year: 2035
  lifespan_years: 25
  discount_rate: 0.04

welfare:
  voll: 3000
  country_column: country
  bus_prefix_length: 2
  country_aliases: {OBZ_BE: BE, OBZ_NL: NL}
  rent_split: 0.5

compensation:
  cases: [1a, 1b, 1c, 2a, 2b, 2c]
  benefit_threshold: 0.10
  north_sea: [DE, DK, NL, BE, GB, FR]
```

- `solver.name` is passed to `network.optimize`; `options` is passed as `solver_options`. `threads` also controls Snakemake resources and is used as a default solver option.
- Economic years must satisfy `base_year <= start_year <= study_year`; lifespan is positive and the discount rate is in `[0, 1)`.
- `welfare.country_column` is preferred when present. A `country` bus column is the next fallback, then the configured bus-name prefix. Aliases are applied after mapping, for example to merge offshore zones into home countries.
- `welfare.rent_split` is the fraction of line/link congestion rent assigned to the `bus0` country; the remainder goes to `bus1`.
- `compensation.cases` accepts a non-empty subset of `1a`, `1b`, `1c`, `2a`, `2b`, and `2c`, without duplicates.

## TOOT projects

TOOT uses explicit component names already present in the reference:

```yaml
- name: Existing assets
  type: toot
  assets:
    links: [HVDC_1]
    lines: [AC_1]
    generators: [OFFSHORE_GEN]
    storage_units: [STORAGE_1]
    transformers: [TRAFO_1]
```

Only include relevant component keys. An asset cannot belong to multiple TOOT projects.

## PINT projects

PINT uses complete PyPSA component records:

```yaml
- name: Candidate assets
  type: pint
  components:
    links:
      - name: HVDC_CANDIDATE
        bus0: DE1
        bus1: GB1
        p_nom: 1000
        efficiency: 0.98
        marginal_cost: 0
    generators:
      - name: OFFSHORE_CANDIDATE
        bus: GB1
        p_nom: 500
        marginal_cost: 0
```

Supported keys are `links`, `lines`, `generators`, `storage_units`, and `transformers`. Links/lines/transformers require existing `bus0` and `bus1`; generators/storage units require an existing `bus`. Required fixed capacities are `p_nom` for links, generators, and storage units, and `s_nom` for lines and transformers. Expansion flags must not be true. Names must be unique and cannot already exist in the reference.

## Project cost CSV

One row per YAML project:

```csv
project,capex_meur,opex_meur_per_year
Existing interconnector,400,5
Candidate interconnector,250,3
```

Values are real base-year millions of euros. CAPEX is a one-off payment at project start; OPEX is paid at each operating year-end. Both must be finite and non-negative, and each project must have a positive CAPEX or OPEX.

## Country cost CSV

One row per project-country allocation:

```csv
project,country,share,is_host
Existing interconnector,DE,0.5,true
Existing interconnector,GB,0.5,true
```

Shares apply to both CAPEX and OPEX, are in `[0, 1]`, and sum to one for every project. `is_host` accepts true/false, yes/no, or 1/0. Every project needs at least one host. Project names must exactly match the YAML and project cost CSV.
