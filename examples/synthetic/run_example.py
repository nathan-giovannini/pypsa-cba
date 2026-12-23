"""Generate the synthetic input and run the complete Snakemake workflow."""

import argparse
from pathlib import Path

from build_network import build_network

from pypsa_cba.workflow import run_snakemake, validate_study


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    network = folder / "network.nc"
    if not network.exists():
        build_network(network)
    validate_study(folder / "study.yaml")
    return run_snakemake(folder / "study.yaml", jobs=args.jobs)


if __name__ == "__main__":
    raise SystemExit(main())
