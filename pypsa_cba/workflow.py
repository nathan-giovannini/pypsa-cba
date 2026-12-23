"""Snakemake step functions and command-line workflow orchestration."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pypsa

from pypsa_cba.config import StudyConfig, load_study
from pypsa_cba.networks import (
    derive_scenario,
    prepare_reference,
    scenario_definitions,
    scenario_manifest,
    validate_projects_against_network,
)
from pypsa_cba.optimize import aggregate_welfare, require_successful_scenarios, solve_and_measure

SNAKEFILE = Path(__file__).with_name("workflow.smk")


def validate_study(config_path: str | Path) -> StudyConfig:
    study = load_study(config_path)
    network = pypsa.Network(str(study.network))
    validate_projects_against_network(network, study.projects)
    return study


def prepare(study: StudyConfig) -> None:
    study.results_dir.mkdir(parents=True, exist_ok=True)
    prepare_reference(study.network, study.results_dir / "reference.nc")
    scenario_manifest(study.projects).to_csv(
        study.results_dir / "scenario_manifest.csv", index=False
    )


def derive(study: StudyConfig, scenario: str) -> None:
    definition = next(
        item for item in scenario_definitions(study.projects) if item["scenario"] == scenario
    )
    derive_scenario(
        study.results_dir / "reference.nc",
        study.projects,
        definition,
        study.results_dir / "networks" / f"{scenario}.nc",
    )


def solve(study: StudyConfig, scenario: str) -> None:
    scenario_dir = study.results_dir / "scenarios" / scenario
    solve_and_measure(
        study.results_dir / "networks" / f"{scenario}.nc",
        scenario_dir / "network.nc",
        scenario_dir / "metrics.json",
        scenario_dir / "welfare.csv",
        study.solver,
        study.welfare,
    )


def postprocess(study: StudyConfig):
    from pypsa_cba.analysis import run_analysis

    scenarios = [item["scenario"] for item in scenario_definitions(study.projects)]
    metrics = [study.results_dir / "scenarios" / scenario / "metrics.json" for scenario in scenarios]
    require_successful_scenarios(metrics)
    welfare = aggregate_welfare(
        [study.results_dir / "scenarios" / scenario / "welfare.csv" for scenario in scenarios],
        scenarios,
    )
    welfare.to_csv(study.results_dir / "welfare_by_country.csv", index=False)
    return run_analysis(study, welfare)


def run_snakemake(config_path: str | Path, jobs: int = 4, dry_run: bool = False) -> int:
    config_path = Path(config_path).resolve()
    command = [
        sys.executable,
        "-m",
        "snakemake",
        "--snakefile",
        str(SNAKEFILE),
        "--config",
        f"study_config={config_path}",
        "--jobs",
        str(jobs),
        "--keep-going",
        "--keep-incomplete",
        "--rerun-incomplete",
    ]
    if dry_run:
        command.append("--dry-run")
    return subprocess.run(command, check=False).returncode
