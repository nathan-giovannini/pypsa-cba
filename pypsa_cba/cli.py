"""Command-line interface for pypsa-cba."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pypsa_cba.config import ConfigurationError
from pypsa_cba.networks import scenario_definitions, scenario_manifest
from pypsa_cba.workflow import postprocess, run_snakemake, validate_study


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pypsa-cba",
        description="Deterministic TOOT/PINT cost-benefit analysis for PyPSA networks",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("validate", "Validate the study YAML, cost CSVs, and network assets"),
        ("run", "Run the complete Snakemake workflow"),
        ("analyze", "Rebuild CBA outputs from completed scenario solves"),
        ("scenarios", "List the scenarios generated from the study definition"),
    ):
        subparser = subparsers.add_parser(name, help=help_text)
        subparser.add_argument("--config", required=True, type=Path, help="Study YAML path")
        if name == "run":
            subparser.add_argument("--jobs", type=int, default=4, help="Parallel Snakemake jobs")
            subparser.add_argument("--dry-run", action="store_true", help="Preview Snakemake jobs")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        study = validate_study(args.config)
        if args.command == "validate":
            count = len(scenario_definitions(study.projects))
            print(f"Validated {study.name!r}: {len(study.projects)} projects, {count} scenarios")
            return 0
        if args.command == "scenarios":
            print(scenario_manifest(study.projects).to_string(index=False))
            return 0
        if args.command == "analyze":
            postprocess(study)
            print(f"Analysis written to {study.results_dir / 'analysis'}")
            return 0
        if args.jobs < 1:
            raise ConfigurationError("--jobs must be positive")
        return run_snakemake(args.config, jobs=args.jobs, dry_run=args.dry_run)
    except (ConfigurationError, FileNotFoundError, RuntimeError) as error:
        print(f"pypsa-cba: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
