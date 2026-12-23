"""Solve scenario networks and persist welfare and machine-readable status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pypsa

from pypsa_cba.config import SolverConfig, WelfareConfig
from pypsa_cba.welfare import welfare_by_country


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def solve_and_measure(
    source: str | Path,
    network_output: str | Path,
    metrics_output: str | Path,
    welfare_output: str | Path,
    solver: SolverConfig,
    welfare: WelfareConfig,
) -> None:
    """Optimize one scenario; a failed solve never enters downstream CBA tables."""

    metrics: dict[str, Any] = {"solver": solver.name, "status": "failed"}
    try:
        network = pypsa.Network(str(source))
        options = dict(solver.options)
        options.setdefault("threads", solver.threads)
        result = network.optimize(solver_name=solver.name, solver_options=options)
        if isinstance(result, tuple) and len(result) == 2:
            status, condition = result
        else:
            status, condition = "ok", str(result)
        status = getattr(status, "value", status)
        condition = getattr(condition, "value", condition)
        metrics.update(
            {
                "status": str(status),
                "termination_condition": str(condition),
                "objective_eur": float(network.objective),
                "objective_constant_eur": float(getattr(network, "objective_constant", 0.0)),
            }
        )
        if str(status).lower() != "ok" or str(condition).lower() != "optimal":
            raise RuntimeError(f"Solver did not return an optimum: {status}/{condition}")
        welfare_frame = welfare_by_country(network, welfare)
        network_path = Path(network_output)
        welfare_path = Path(welfare_output)
        network_path.parent.mkdir(parents=True, exist_ok=True)
        welfare_path.parent.mkdir(parents=True, exist_ok=True)
        network.export_to_netcdf(str(network_path))
        welfare_frame.to_csv(welfare_path)
        _write_json(metrics_output, metrics)
    except Exception as error:
        metrics["status"] = "failed"
        metrics["error"] = str(error)
        _write_json(metrics_output, metrics)
        raise


def require_successful_scenarios(metrics_paths: list[str | Path]) -> None:
    failures = []
    for path in metrics_paths:
        path = Path(path)
        if not path.is_file():
            failures.append({"scenario": path.parent.name, "error": "missing metrics"})
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        if str(metrics.get("status", "")).lower() != "ok" or str(
            metrics.get("termination_condition", "")
        ).lower() != "optimal":
            failures.append(metrics)
    if failures:
        raise RuntimeError(f"CBA requires every scenario to solve optimally: {failures}")


def aggregate_welfare(paths: list[str | Path], scenarios: list[str]) -> pd.DataFrame:
    frames = []
    for path, scenario in zip(paths, scenarios, strict=True):
        frame = pd.read_csv(path)
        frame.insert(0, "scenario", scenario)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
