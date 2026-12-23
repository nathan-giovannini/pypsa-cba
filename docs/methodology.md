# CBA methodology

## Network scenarios and signs

The supplied solved network is the reference. Existing generation, storage, line, link, transformer, and store capacities are set to their optimized values and expansion is disabled. The reference and every derived scenario are then re-optimized operationally.

For TOOT project `p`, the counterfactual removes its assets from the reference. For PINT project `p`, the counterfactual adds its configured fixed-capacity assets to the reference. Annual country benefits are:

- TOOT: `W(reference) - W(reference without p)`.
- PINT: `W(reference with p) - W(reference)`.
- Sum: the sum of all individual country benefits.
- Bundle: `W(all projects) - W(no projects)`.

The all-projects network contains every TOOT and PINT project. The no-projects network contains neither. Costs are positive investments for both TOOT and PINT projects. Gross project benefit is not reduced by cost; net system benefit is gross welfare NPV minus cost NPV. Country net position is benefit minus allocated cost plus signed compensation.

## Welfare

For snapshot `t`, objective weight `w_t`, nodal price `λ`, dispatch `p`, and demand `d`, welfare is summed with `w_t` applied to every energy, price, and cost term:

- Generator producer surplus: `Σ_t w_t (λ_bus - marginal_cost) p`.
- Storage surplus: `Σ_t w_t (λ_bus p - marginal_cost max(p, 0))`; charging is negative dispatch.
- Consumer surplus for inelastic demand: `Σ_t w_t (VOLL - λ_bus) d`.
- AC line congestion rent: `Σ_t w_t (λ_bus1 - λ_bus0) p0`.
- Link congestion rent: `Σ_t w_t (-λ_bus0 p0 - λ_bus1 p1 - marginal_cost p0)`, including efficiency losses through `p1`.

The default VOLL is 3000 EUR/MWh. Consumer surplus requires this assumption because fixed PyPSA loads do not specify a willingness-to-pay curve. Line and link rents are split 50/50 by default; the `bus0` share is configurable. Components are aggregated by the bus country mapping and optional aliases. The returned `total` is the sum of the five components.

## Economic conventions

Defaults are real 2024 euros, a 4% real discount rate, project start in 2035, a 25-year operating life, and a 2040 welfare study year. No inflation or tax adjustment is applied.

CAPEX is paid once at `start_year`. OPEX and the annual welfare estimate are constant real flows paid at each year-end from `start_year` through `start_year + lifespan_years - 1`. Each is discounted to `base_year`:

`DF(y) = (1 + r)^-(y - base_year)`.

`CAPEX_NPV = CAPEX × DF(start_year)`.

`OPEX_NPV = OPEX_annual × Σ_y DF(y)`.

`Benefit_NPV = annual_study_year_benefit × Σ_y DF(y)`.

Country shares allocate CAPEX and OPEX before discounting. The same operating present-value factor applies to annual welfare and OPEX. The study year identifies the annual operating estimate; it does not add a separate escalation or discount step.

## Compensation

Compensation is calculated on NPV positions. Hosts come from the country allocation CSV. The bundle's hosts are the union of all project hosts. The signed benefit threshold is `country benefit / total benefit`, evaluated only when total benefit over all countries is positive.

### Framework 1: minimum compensation

A host with negative benefit-minus-cost needs compensation, capped at its own CAPEX NPV. Eligible contributors with positive surplus pay pro rata to that surplus, up to the funded need. Receipts never exceed CAPEX and nobody is compensated beyond break-even. Unfunded need is the capped need that cannot be funded; losses above the CAPEX cap are not counted as unfunded.

- `1a`: hosts of the current project/bundle contribute.
- `1b`: current hosts plus other project hosts above the benefit threshold contribute.
- `1c`: current hosts plus any country above the threshold contribute.

Only hosts receive. Non-host losers therefore remain losers.

### Framework 2: align cost and benefit shares

Over member countries, raw compensation is `cost_share × total_member_benefit - country_benefit`. Positive values are receipts and negative values payments. Receipts are capped at country CAPEX NPV; all payments are scaled by one common factor so transfers remain balanced.

- `2a`: members are current hosts.
- `2b`: current hosts plus North Sea non-hosts above the threshold.
- `2c`: current hosts plus any non-host above the threshold.

Hosts are always members. The North Sea country set is configurable.

### Individual, sum, and bundle

Each individual project is compensated separately. `Sum of projects` then sums country transfers across projects; its transfer volume sums positive transfers project by project and does not net a country's receipt in one project against its payment in another. Country net positions are net totals. The bundle is compensated once on bundle benefits and the union of hosts. The transition matrix counts countries moving between Pays, Neutral, and Receives compensation states from the sum-of-projects view to the bundle view; the receiver-volume decomposition reports bundle minus sum receipts by country.

## Deterministic scope and differences from the source branch

This version retains the source branch's deterministic NPV, compensation, country-position, transfer-volume, transition, and decomposition methods. It adds mixed TOOT/PINT signs and applies snapshot objective weights. It intentionally omits Monte Carlo sampling, ex-post adjustment, loss probabilities, variability distributions, and no-regret percentile designs.
