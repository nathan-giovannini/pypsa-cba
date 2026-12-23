"""End-to-end deterministic CBA tables, validation, and figures."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from pypsa_cba.benefits import BUNDLE, SUM, build_benefits, build_cost_scenarios, project_summary
from pypsa_cba.compensation import calculate_compensation
from pypsa_cba.config import StudyConfig
from pypsa_cba.figures import make_all_figures
from pypsa_cba.networks import scenario_definitions


def _close(values: pd.Series | np.ndarray, target: float = 0.0) -> bool:
    array = np.asarray(values, dtype=float)
    scale = max(float(np.max(np.abs(array))) if array.size else 0.0, 1.0)
    return bool(np.allclose(array, target, rtol=1e-9, atol=1e-6 + 1e-9 * scale))


def _validation_checks(
    study: StudyConfig,
    benefits: pd.DataFrame,
    costs: pd.DataFrame,
    compensation: pd.DataFrame,
    volumes: pd.DataFrame,
) -> pd.DataFrame:
    checks: list[dict[str, object]] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    selected = set(study.compensation.cases)
    actual = set(compensation["case"].unique())
    record("selected_compensation_cases", actual == selected, f"selected={sorted(actual)}")
    record(
        "finite_benefits",
        bool(np.isfinite(benefits[["annual_benefit_eur", "benefit_npv_eur"]]).all().all()),
        "All annual and NPV benefits are finite",
    )
    record(
        "finite_costs",
        bool(np.isfinite(costs[["cost_npv_eur", "capex_npv_eur"]]).all().all()),
        "All allocated costs are finite",
    )

    individual = benefits[~benefits["scenario"].isin([SUM, BUNDLE])]
    summed = individual.groupby("country")["benefit_npv_eur"].sum()
    reported = benefits[benefits["scenario"] == SUM].set_index("country")["benefit_npv_eur"]
    difference = summed.subtract(reported, fill_value=0.0)
    record("sum_of_project_benefits", _close(difference), "Sum equals separate project benefits")

    bundle_cost = costs[costs["scenario"] == BUNDLE].set_index("country")["cost_npv_eur"]
    project_cost = costs[~costs["scenario"].isin([SUM, BUNDLE])].groupby("country")[
        "cost_npv_eur"
    ].sum()
    record(
        "bundle_costs",
        _close(bundle_cost.subtract(project_cost, fill_value=0.0)),
        "Bundle cost equals the sum of project costs",
    )

    balance = compensation.groupby(["case", "scenario"])["compensation_npv_eur"].sum()
    record(
        "balanced_transfers",
        _close(balance),
        f"Maximum absolute imbalance={balance.abs().max():.6g} EUR",
    )
    receipts = compensation["compensation_npv_eur"].clip(lower=0.0)
    excess = receipts - compensation["capex_npv_eur"] - 1e-6
    record("capex_receipt_caps", bool((excess <= 0).all()), "Receipts do not exceed CAPEX caps")
    net_error = (
        compensation["pre_compensation_npv_eur"]
        + compensation["compensation_npv_eur"]
        - compensation["net_position_npv_eur"]
    )
    record("country_net_position_identity", _close(net_error), "Net = benefit - cost + compensation")
    volume_error = volumes["volume_npv_eur"] - volumes["payments_npv_eur"]
    record("volume_payment_balance", _close(volume_error), "Receipt volume equals funded payments")
    framework2 = compensation[compensation["case"].str.startswith("2")]
    record(
        "framework2_has_no_unfunded_need",
        bool((framework2["unfunded_need_npv_eur"].abs() <= 1e-6).all()),
        "Framework 2 scales payments to preserve balance",
    )
    return pd.DataFrame(checks)


def run_analysis(study: StudyConfig, welfare: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build every deterministic output from successful scenario welfare tables."""

    output = study.results_dir / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    benefits, component_benefits = build_benefits(study, welfare)
    countries = sorted(benefits["country"].unique())
    costs = build_cost_scenarios(study, countries)
    summary = project_summary(benefits, costs)
    result = calculate_compensation(
        benefits,
        costs,
        study.compensation.cases,
        threshold=study.compensation.benefit_threshold,
        north_sea=study.compensation.north_sea,
    )
    compensation = result["compensation"]
    net_positions = result["net_positions"]
    volumes = result["volumes"].rename(
        columns={
            "compensation_volume_npv_eur": "volume_npv_eur",
            "compensation_paid_npv_eur": "payments_npv_eur",
            "unfunded_need_npv_eur": "unfunded_npv_eur",
        }
    )
    decomposition = result["decomposition"].rename(
        columns={
            "sum_of_projects_receipts_npv_eur": "sum_of_projects_npv_eur",
            "bundle_receipts_npv_eur": "bundle_npv_eur",
            "receipt_change_npv_eur": "change_npv_eur",
        }
    )
    transition_matrix = result["transition_matrix"]
    country_transitions = result["transitions"]

    tables = {
        "project_benefits.csv": benefits,
        "welfare_component_benefits.csv": component_benefits,
        "project_costs_npv.csv": costs,
        "project_summary.csv": summary,
        "compensation.csv": compensation,
        "country_positions.csv": net_positions,
        "transfer_volumes.csv": volumes,
        "transition_matrix.csv": transition_matrix,
        "country_transitions.csv": country_transitions,
        "volume_decomposition.csv": decomposition,
    }
    for filename, frame in tables.items():
        frame.to_csv(output / filename, index=False)

    validation = _validation_checks(study, benefits, costs, compensation, volumes)
    validation.to_csv(output / "validation_checks.csv", index=False)
    failed = validation[~validation["passed"]]
    if not failed.empty:
        raise RuntimeError(f"CBA validation checks failed: {failed['check'].tolist()}")

    figure_paths = make_all_figures(
        output / "figures",
        project_summary=summary,
        project_benefits=benefits,
        compensation=compensation,
        transfer_volumes=volumes,
        transition_matrix=transition_matrix,
        volume_decomposition=decomposition,
        economics=study.economics,
    )
    run_summary = {
        "study": study.name,
        "network_scenarios": [
            item["scenario"] for item in scenario_definitions(study.projects)
        ],
        "comparisons": summary["scenario"].tolist(),
        "compensation_cases": list(study.compensation.cases),
        "economics": asdict(study.economics),
        "project_results": json.loads(summary.to_json(orient="records")),
        "validation_checks": int(len(validation)),
        "figures": [str(path.relative_to(output)) for path in figure_paths],
    }
    (output / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {**tables, "validation_checks.csv": validation}
