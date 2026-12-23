import re

from pypsa_cba.analysis import run_analysis
from pypsa_cba.config import load_study
from pypsa_cba.networks import (
    derive_scenario,
    prepare_reference,
    scenario_definitions,
    scenario_manifest,
)
from pypsa_cba.optimize import aggregate_welfare, require_successful_scenarios, solve_and_measure

CONFIG_PATH = config.get("study_config", "config/study.yaml")
STUDY = load_study(CONFIG_PATH)
DEFINITIONS = scenario_definitions(STUDY.projects)
SCENARIOS = [item["scenario"] for item in DEFINITIONS]
RESULTS = str(STUDY.results_dir)
SCENARIO_PATTERN = "|".join(re.escape(item) for item in SCENARIOS)
ANALYSIS_TABLES = [
    "project_benefits.csv",
    "welfare_component_benefits.csv",
    "project_costs_npv.csv",
    "project_summary.csv",
    "compensation.csv",
    "country_positions.csv",
    "transfer_volumes.csv",
    "transition_matrix.csv",
    "country_transitions.csv",
    "volume_decomposition.csv",
    "validation_checks.csv",
    "run_summary.json",
]
BASE_FIGURES = [
    "gross_welfare_npv.png",
    "gross_welfare_annual.png",
    "net_benefit_npv.png",
    "transfer_volumes.png",
    "npv_timing.png",
]
CASE_FIGURE_PREFIXES = [
    "country_positions",
    "sum_vs_bundle",
    "compensation_heatmap",
    "transition_matrix",
    "volume_waterfall",
]
FIGURES = BASE_FIGURES + [
    f"{prefix}_{case}.png"
    for case in STUDY.compensation.cases
    for prefix in CASE_FIGURE_PREFIXES
]
ANALYSIS_OUTPUTS = [f"{RESULTS}/analysis/{name}" for name in ANALYSIS_TABLES]
FIGURE_OUTPUTS = [f"{RESULTS}/analysis/figures/{name}" for name in FIGURES]


def scenario_definition(wildcards):
    return next(item for item in DEFINITIONS if item["scenario"] == wildcards.scenario)


rule all:
    input:
        f"{RESULTS}/welfare_by_country.csv",
        ANALYSIS_OUTPUTS,
        FIGURE_OUTPUTS,


rule prepare:
    input:
        network=str(STUDY.network),
        config=str(STUDY.config_path),
        project_costs=str(STUDY.project_costs_path),
        country_costs=str(STUDY.country_costs_path),
    output:
        reference=f"{RESULTS}/reference.nc",
        manifest=f"{RESULTS}/scenario_manifest.csv",
    run:
        prepare_reference(input.network, output.reference)
        scenario_manifest(STUDY.projects).to_csv(output.manifest, index=False)


rule derive:
    input:
        f"{RESULTS}/reference.nc",
    output:
        f"{RESULTS}/networks/{{scenario}}.nc",
    wildcard_constraints:
        scenario=SCENARIO_PATTERN,
    params:
        definition=scenario_definition,
    run:
        derive_scenario(input[0], STUDY.projects, params.definition, output[0])


rule optimize:
    input:
        f"{RESULTS}/networks/{{scenario}}.nc",
    output:
        network=f"{RESULTS}/scenarios/{{scenario}}/network.nc",
        metrics=f"{RESULTS}/scenarios/{{scenario}}/metrics.json",
        welfare=f"{RESULTS}/scenarios/{{scenario}}/welfare.csv",
    wildcard_constraints:
        scenario=SCENARIO_PATTERN,
    threads: STUDY.solver.threads
    run:
        solve_and_measure(
            input[0], output.network, output.metrics, output.welfare, STUDY.solver, STUDY.welfare
        )


rule analyze:
    input:
        welfare=expand(f"{RESULTS}/scenarios/{{scenario}}/welfare.csv", scenario=SCENARIOS),
        metrics=expand(f"{RESULTS}/scenarios/{{scenario}}/metrics.json", scenario=SCENARIOS),
        config=str(STUDY.config_path),
        project_costs=str(STUDY.project_costs_path),
        country_costs=str(STUDY.country_costs_path),
    output:
        welfare=f"{RESULTS}/welfare_by_country.csv",
        tables=ANALYSIS_OUTPUTS,
        figures=FIGURE_OUTPUTS,
    run:
        require_successful_scenarios(input.metrics)
        combined = aggregate_welfare(input.welfare, SCENARIOS)
        combined.to_csv(output.welfare, index=False)
        run_analysis(STUDY, combined)
