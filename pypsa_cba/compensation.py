"""Ex-ante country compensation for standalone projects and a bundle.

Compensation is signed: positive values are receipts and negative values are
payments. Every project is compensated separately before forming ``Sum of
projects``; the bundle is compensated once. All monetary values are NPV EUR.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd

BUNDLE = "Bundle"
SUM_OF_PROJECTS = "Sum of projects"
FRAMEWORK_1_CASES = ("1a", "1b", "1c")
FRAMEWORK_2_CASES = ("2a", "2b", "2c")
ALL_CASES = FRAMEWORK_1_CASES + FRAMEWORK_2_CASES
DEFAULT_NORTH_SEA = ("DE", "DK", "NL", "BE", "GB", "FR")
STATUS_TOLERANCE_EUR = 1.0

DETAIL_COLUMNS = [
    "case",
    "scenario",
    "country",
    "is_host",
    "benefit_npv_eur",
    "cost_npv_eur",
    "capex_npv_eur",
    "pre_compensation_npv_eur",
    "compensation_npv_eur",
    "compensation_received_npv_eur",
    "compensation_paid_npv_eur",
    "unfunded_need_npv_eur",
    "net_position_npv_eur",
]
NET_POSITION_COLUMNS = [
    "case",
    "scenario",
    "country",
    "is_host",
    "benefit_npv_eur",
    "cost_npv_eur",
    "pre_compensation_npv_eur",
    "compensation_npv_eur",
    "net_position_npv_eur",
]
VOLUME_COLUMNS = [
    "case",
    "scenario",
    "benefit_npv_eur",
    "cost_npv_eur",
    "system_net_benefit_npv_eur",
    "compensation_volume_npv_eur",
    "compensation_paid_npv_eur",
    "unfunded_need_npv_eur",
    "net_position_npv_eur",
]
TRANSITION_COLUMNS = [
    "case",
    "country",
    "sum_of_projects_compensation_npv_eur",
    "bundle_compensation_npv_eur",
    "compensation_change_npv_eur",
    "sum_of_projects_status",
    "bundle_status",
    "position_changes",
]
TRANSITION_MATRIX_COLUMNS = [
    "case",
    "sum_of_projects_status",
    "bundle_status",
    "countries",
]
DECOMPOSITION_COLUMNS = [
    "case",
    "country",
    "sum_of_projects_receipts_npv_eur",
    "bundle_receipts_npv_eur",
    "receipt_change_npv_eur",
]


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing {name} columns: {sorted(missing)}")


def _validate_labels(frame: pd.DataFrame, name: str) -> None:
    for column in ("scenario", "country"):
        values = frame[column]
        if values.isna().any() or not values.map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValueError(f"{name}.{column} must contain non-empty strings")


def _validate_numeric(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    for column in columns:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}.{column} must be numeric") from exc
        values = frame[column].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} must contain only finite values")
        if name == "costs_npv" and (values < 0).any():
            raise ValueError(f"{name}.{column} must not contain negative values")


def _validate_host_flags(frame: pd.DataFrame) -> None:
    def is_flag(value: object) -> bool:
        return isinstance(value, (bool, np.bool_)) or (
            isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value in (0, 1)
        )

    if not frame["is_host"].map(is_flag).all():
        raise ValueError("costs_npv.is_host must contain only boolean values")
    frame["is_host"] = frame["is_host"].astype(bool)


def _selected_cases(cases: Iterable[str]) -> list[str]:
    if isinstance(cases, str):
        selected = [cases]
    else:
        try:
            selected = list(cases)
        except TypeError as exc:
            raise ValueError("cases must be an iterable of compensation case names") from exc
    if any(not isinstance(case, str) for case in selected):
        raise ValueError("cases must contain only compensation case names")
    unknown = set(selected).difference(ALL_CASES)
    if unknown:
        raise ValueError(f"Unknown compensation cases: {sorted(unknown)}")
    return list(dict.fromkeys(selected))


def _validate_options(
    threshold: float,
    north_sea: Iterable[str] | None,
) -> tuple[float, set[str]]:
    try:
        threshold_value = float(threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("threshold must be numeric") from exc
    if not math.isfinite(threshold_value) or not 0 <= threshold_value <= 1:
        raise ValueError("threshold must be finite and between zero and one")
    if north_sea is None:
        countries = set(DEFAULT_NORTH_SEA)
    elif isinstance(north_sea, str):
        countries = {north_sea}
    else:
        try:
            countries = set(north_sea)
        except TypeError as exc:
            raise ValueError("north_sea must be an iterable of country names") from exc
    if any(not isinstance(country, str) or not country.strip() for country in countries):
        raise ValueError("north_sea must contain only non-empty country names")
    return threshold_value, countries


def _complete_benefits(
    benefits: pd.DataFrame,
    scenarios: list[str],
    countries: list[str],
) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [scenarios, countries],
        names=["scenario", "country"],
    )
    return (
        benefits.set_index(["scenario", "country"])
        .reindex(index, fill_value=0.0)
        .reset_index()
    )


def _complete_project_costs(
    costs: pd.DataFrame,
    projects: list[str],
    countries: list[str],
) -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [projects, countries],
        names=["scenario", "country"],
    )
    completed = costs.set_index(["scenario", "country"]).reindex(index)
    completed[["cost_npv_eur", "capex_npv_eur"]] = completed[
        ["cost_npv_eur", "capex_npv_eur"]
    ].fillna(0.0)
    completed["is_host"] = completed["is_host"].fillna(False).astype(bool)
    return completed.reset_index()


def _bundle_costs(project_costs: pd.DataFrame) -> pd.DataFrame:
    bundle = (
        project_costs.groupby("country", as_index=False, sort=True)
        .agg(
            cost_npv_eur=("cost_npv_eur", "sum"),
            capex_npv_eur=("capex_npv_eur", "sum"),
            is_host=("is_host", "any"),
        )
    )
    bundle.insert(0, "scenario", BUNDLE)
    return bundle[["scenario", "country", "cost_npv_eur", "capex_npv_eur", "is_host"]]


def _validate_provided_bundle(
    provided: pd.DataFrame,
    derived: pd.DataFrame,
    countries: list[str],
) -> None:
    if provided.empty:
        return
    actual = provided.set_index("country").reindex(countries)
    actual[["cost_npv_eur", "capex_npv_eur"]] = actual[
        ["cost_npv_eur", "capex_npv_eur"]
    ].fillna(0.0)
    actual["is_host"] = actual["is_host"].fillna(False).astype(bool)
    expected = derived.set_index("country").reindex(countries)
    for column in ("cost_npv_eur", "capex_npv_eur"):
        if not np.allclose(
            actual[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-6,
        ):
            raise ValueError(f"Bundle {column} must equal the sum of individual project costs")
    if not actual["is_host"].equals(expected["is_host"]):
        raise ValueError("Bundle hosts must be the union of individual project hosts")


def _prepare_inputs(
    benefits_npv: pd.DataFrame,
    costs_npv: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    _require_columns(
        benefits_npv,
        {"scenario", "country", "benefit_npv_eur"},
        "benefits_npv",
    )
    _require_columns(
        costs_npv,
        {"scenario", "country", "cost_npv_eur", "capex_npv_eur", "is_host"},
        "costs_npv",
    )
    benefits = benefits_npv[["scenario", "country", "benefit_npv_eur"]].copy()
    costs = costs_npv[
        ["scenario", "country", "cost_npv_eur", "capex_npv_eur", "is_host"]
    ].copy()
    _validate_labels(benefits, "benefits_npv")
    _validate_labels(costs, "costs_npv")
    if benefits.duplicated(["scenario", "country"]).any():
        raise ValueError("benefits_npv must not contain duplicate scenario-country rows")
    if costs.duplicated(["scenario", "country"]).any():
        raise ValueError("costs_npv must not contain duplicate scenario-country rows")
    _validate_numeric(benefits, ("benefit_npv_eur",), "benefits_npv")
    _validate_numeric(costs, ("cost_npv_eur", "capex_npv_eur"), "costs_npv")
    _validate_host_flags(costs)

    # Benefit/cost builders may already carry this aggregate; always recompute it
    # from separate project compensations so its volume cannot be netted.
    benefits = benefits[benefits["scenario"] != SUM_OF_PROJECTS].reset_index(drop=True)
    costs = costs[costs["scenario"] != SUM_OF_PROJECTS].reset_index(drop=True)
    projects = list(
        dict.fromkeys(scenario for scenario in benefits["scenario"] if scenario != BUNDLE)
    )
    if not projects:
        raise ValueError("benefits_npv must contain at least one individual project")
    if BUNDLE not in set(benefits["scenario"]):
        raise ValueError("benefits_npv must contain a Bundle scenario")
    cost_projects = set(costs["scenario"]).difference({BUNDLE})
    if cost_projects != set(projects):
        raise ValueError("Individual project scenarios must match in benefits_npv and costs_npv")

    countries = sorted(set(benefits["country"]).union(costs["country"]))
    scenarios = [*projects, BUNDLE]
    benefits = _complete_benefits(benefits, scenarios, countries)
    provided_bundle = costs[costs["scenario"] == BUNDLE].copy()
    project_costs = _complete_project_costs(
        costs[costs["scenario"] != BUNDLE],
        projects,
        countries,
    )
    bundle = _bundle_costs(project_costs)
    _validate_provided_bundle(provided_bundle, bundle, countries)
    costs = pd.concat([project_costs, bundle], ignore_index=True)
    return benefits, costs, projects, countries


def _above_threshold(benefit: pd.Series, threshold: float) -> pd.Series:
    total = float(benefit.sum())
    if total <= 0:
        return pd.Series(False, index=benefit.index)
    return benefit / total > threshold


def _contributor_mask(
    case: str,
    benefit: pd.Series,
    hosts: set[str],
    all_hosts: set[str],
    threshold: float,
) -> pd.Series:
    is_host = pd.Series(benefit.index.isin(hosts), index=benefit.index)
    if case == "1a":
        return is_host
    big = _above_threshold(benefit, threshold)
    if case == "1b":
        return is_host | (big & pd.Series(benefit.index.isin(all_hosts), index=benefit.index))
    if case == "1c":
        return is_host | big
    raise ValueError(f"No Framework 1 contributor rule for case {case!r}")


def _member_mask(
    case: str,
    benefit: pd.Series,
    hosts: set[str],
    north_sea: set[str],
    threshold: float,
) -> pd.Series:
    is_host = pd.Series(benefit.index.isin(hosts), index=benefit.index)
    if case == "2a":
        return is_host
    if case == "2b":
        candidates = pd.Series(benefit.index.isin(north_sea), index=benefit.index)
    elif case == "2c":
        candidates = pd.Series(True, index=benefit.index)
    else:
        raise ValueError(f"No Framework 2 membership rule for case {case!r}")
    return is_host | (candidates & _above_threshold(benefit, threshold))


def _minimum_compensation(
    case: str,
    benefit: pd.Series,
    cost: pd.Series,
    capex: pd.Series,
    hosts: set[str],
    all_hosts: set[str],
    threshold: float,
) -> tuple[pd.Series, pd.Series]:
    net = benefit - cost
    is_host = pd.Series(benefit.index.isin(hosts), index=benefit.index)
    need = pd.Series(
        np.minimum((-net).clip(lower=0.0), capex),
        index=benefit.index,
    ).where(is_host, 0.0)
    eligible = _contributor_mask(case, benefit, hosts, all_hosts, threshold)
    capacity = net.clip(lower=0.0).where(eligible, 0.0)
    transfer = min(float(need.sum()), float(capacity.sum()))
    compensation = pd.Series(0.0, index=benefit.index)
    unfunded = need.copy()
    if transfer > 0:
        receipts = need * (transfer / float(need.sum()))
        payments = capacity * (transfer / float(capacity.sum()))
        compensation = receipts - payments
        unfunded = (need - receipts).clip(lower=0.0)
    return compensation, unfunded


def _aligned_compensation(
    case: str,
    benefit: pd.Series,
    cost: pd.Series,
    capex: pd.Series,
    hosts: set[str],
    north_sea: set[str],
    threshold: float,
) -> pd.Series:
    members = _member_mask(case, benefit, hosts, north_sea, threshold)
    total_cost = float(cost[members].sum())
    if total_cost <= 0:
        return pd.Series(0.0, index=benefit.index)
    cost_share = cost[members] / total_cost
    raw = (cost_share * float(benefit[members].sum()) - benefit[members]).reindex(
        benefit.index,
        fill_value=0.0,
    )
    received = raw.clip(lower=0.0)
    total_received = float(received.sum())
    if total_received <= 0:
        return raw
    capped = pd.Series(np.minimum(received, capex), index=benefit.index)
    payment_scale = float(capped.sum()) / total_received
    return capped + raw.clip(upper=0.0) * payment_scale


def _compensate(
    case: str,
    benefit: pd.Series,
    cost: pd.Series,
    capex: pd.Series,
    hosts: set[str],
    all_hosts: set[str],
    north_sea: set[str],
    threshold: float,
) -> tuple[pd.Series, pd.Series]:
    if case in FRAMEWORK_1_CASES:
        return _minimum_compensation(
            case,
            benefit,
            cost,
            capex,
            hosts,
            all_hosts,
            threshold,
        )
    compensation = _aligned_compensation(
        case,
        benefit,
        cost,
        capex,
        hosts,
        north_sea,
        threshold,
    )
    return compensation, pd.Series(0.0, index=benefit.index)


def _scenario_series(
    frame: pd.DataFrame,
    scenario: str,
    column: str,
    countries: list[str],
) -> pd.Series:
    return frame.loc[frame["scenario"] == scenario].set_index("country")[column].reindex(countries)


def _detail_table(
    case: str,
    scenario: str,
    benefit: pd.Series,
    cost: pd.Series,
    capex: pd.Series,
    hosts: set[str],
    compensation: pd.Series,
    unfunded: pd.Series,
) -> pd.DataFrame:
    pre_compensation = benefit - cost
    detail = pd.DataFrame(
        {
            "country": benefit.index,
            "is_host": benefit.index.isin(hosts),
            "benefit_npv_eur": benefit.to_numpy(),
            "cost_npv_eur": cost.to_numpy(),
            "capex_npv_eur": capex.to_numpy(),
            "pre_compensation_npv_eur": pre_compensation.to_numpy(),
            "compensation_npv_eur": compensation.to_numpy(),
            "compensation_received_npv_eur": compensation.clip(lower=0.0).to_numpy(),
            "compensation_paid_npv_eur": (-compensation.clip(upper=0.0)).to_numpy(),
            "unfunded_need_npv_eur": unfunded.to_numpy(),
            "net_position_npv_eur": (pre_compensation + compensation).to_numpy(),
        }
    )
    detail.insert(0, "scenario", scenario)
    detail.insert(0, "case", case)
    return detail[DETAIL_COLUMNS]


def _sum_project_details(case: str, details: list[pd.DataFrame]) -> pd.DataFrame:
    value_columns = [
        column
        for column in DETAIL_COLUMNS
        if column not in {"case", "scenario", "country", "is_host"}
    ]
    combined = pd.concat(details, ignore_index=True)
    summed = combined.groupby("country", as_index=False, sort=True)[value_columns].sum()
    hosts = combined.groupby("country", sort=True)["is_host"].any()
    summed["is_host"] = summed["country"].map(hosts)
    summed.insert(0, "scenario", SUM_OF_PROJECTS)
    summed.insert(0, "case", case)
    return summed[DETAIL_COLUMNS]


def _volume_row(case: str, scenario: str, detail: pd.DataFrame) -> dict[str, object]:
    benefit = float(detail["benefit_npv_eur"].sum())
    cost = float(detail["cost_npv_eur"].sum())
    return {
        "case": case,
        "scenario": scenario,
        "benefit_npv_eur": benefit,
        "cost_npv_eur": cost,
        "system_net_benefit_npv_eur": benefit - cost,
        "compensation_volume_npv_eur": float(detail["compensation_received_npv_eur"].sum()),
        "compensation_paid_npv_eur": float(detail["compensation_paid_npv_eur"].sum()),
        "unfunded_need_npv_eur": float(detail["unfunded_need_npv_eur"].sum()),
        "net_position_npv_eur": float(detail["net_position_npv_eur"].sum()),
    }


def _status(value: float) -> str:
    if value > STATUS_TOLERANCE_EUR:
        return "Receives"
    if value < -STATUS_TOLERANCE_EUR:
        return "Pays"
    return "Neutral"


def _transition_rows(case: str, detail: pd.DataFrame) -> list[dict[str, object]]:
    separate = detail[detail["scenario"] == SUM_OF_PROJECTS].set_index("country")
    bundle = detail[detail["scenario"] == BUNDLE].set_index("country")
    rows = []
    for country in separate.index:
        separate_compensation = float(separate.at[country, "compensation_npv_eur"])
        bundle_compensation = float(bundle.at[country, "compensation_npv_eur"])
        separate_status = _status(separate_compensation)
        bundle_status = _status(bundle_compensation)
        rows.append(
            {
                "case": case,
                "country": country,
                "sum_of_projects_compensation_npv_eur": separate_compensation,
                "bundle_compensation_npv_eur": bundle_compensation,
                "compensation_change_npv_eur": bundle_compensation - separate_compensation,
                "sum_of_projects_status": separate_status,
                "bundle_status": bundle_status,
                "position_changes": separate_status != bundle_status,
            }
        )
    return rows


def _decomposition_rows(case: str, detail: pd.DataFrame) -> list[dict[str, object]]:
    separate = detail[detail["scenario"] == SUM_OF_PROJECTS].set_index("country")
    bundle = detail[detail["scenario"] == BUNDLE].set_index("country")
    rows = []
    for country in separate.index:
        separate_receipts = float(separate.at[country, "compensation_received_npv_eur"])
        bundle_receipts = float(bundle.at[country, "compensation_received_npv_eur"])
        change = bundle_receipts - separate_receipts
        if abs(change) > 1e-9:
            rows.append(
                {
                    "case": case,
                    "country": country,
                    "sum_of_projects_receipts_npv_eur": separate_receipts,
                    "bundle_receipts_npv_eur": bundle_receipts,
                    "receipt_change_npv_eur": change,
                }
            )
    return rows


def _empty_results() -> dict[str, pd.DataFrame]:
    return {
        "compensation": pd.DataFrame(columns=DETAIL_COLUMNS),
        "net_positions": pd.DataFrame(columns=NET_POSITION_COLUMNS),
        "volumes": pd.DataFrame(columns=VOLUME_COLUMNS),
        "transitions": pd.DataFrame(columns=TRANSITION_COLUMNS),
        "transition_matrix": pd.DataFrame(columns=TRANSITION_MATRIX_COLUMNS),
        "decomposition": pd.DataFrame(columns=DECOMPOSITION_COLUMNS),
    }


def calculate_compensation(
    benefits_npv: pd.DataFrame,
    costs_npv: pd.DataFrame,
    cases: Iterable[str],
    *,
    threshold: float = 0.1,
    north_sea: Iterable[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Calculate selected compensation cases and their aggregate comparison tables.

    Missing scenario-country rows are zero-filled. Bundle costs and hosts are derived
    from the individual projects and, when supplied, validated against those sums. Any
    input ``Sum of projects`` rows are ignored and recomputed from project transfers.
    The returned dictionary contains ``compensation``, ``net_positions``, ``volumes``,
    ``transitions``, ``transition_matrix`` and ``decomposition`` DataFrames.

    For ``Sum of projects``, signed compensation is the sum of project transfers, but
    receipts, payments and volume are summed per project without cross-project netting.
    ``compensation_paid_npv_eur`` is a positive payment magnitude throughout.
    """
    selected = _selected_cases(cases)
    threshold_value, north_sea_countries = _validate_options(threshold, north_sea)
    benefits, costs, projects, countries = _prepare_inputs(benefits_npv, costs_npv)
    if not selected:
        return _empty_results()

    all_hosts = set(
        costs.loc[
            costs["scenario"].isin(projects) & costs["is_host"],
            "country",
        ]
    )
    scenario_data = {}
    for scenario in [*projects, BUNDLE]:
        scenario_costs = costs[costs["scenario"] == scenario]
        scenario_data[scenario] = (
            _scenario_series(benefits, scenario, "benefit_npv_eur", countries),
            _scenario_series(costs, scenario, "cost_npv_eur", countries),
            _scenario_series(costs, scenario, "capex_npv_eur", countries),
            set(scenario_costs.loc[scenario_costs["is_host"], "country"]),
        )

    details = []
    volume_rows = []
    transition_rows = []
    decomposition_rows = []
    for case in selected:
        project_details = []
        for project in projects:
            benefit, cost, capex, hosts = scenario_data[project]
            compensation, unfunded = _compensate(
                case,
                benefit,
                cost,
                capex,
                hosts,
                all_hosts,
                north_sea_countries,
                threshold_value,
            )
            project_details.append(
                _detail_table(
                    case,
                    project,
                    benefit,
                    cost,
                    capex,
                    hosts,
                    compensation,
                    unfunded,
                )
            )
        benefit, cost, capex, hosts = scenario_data[BUNDLE]
        bundle_compensation, bundle_unfunded = _compensate(
            case,
            benefit,
            cost,
            capex,
            hosts,
            all_hosts,
            north_sea_countries,
            threshold_value,
        )
        summed = _sum_project_details(case, project_details)
        bundle_detail = _detail_table(
            case,
            BUNDLE,
            benefit,
            cost,
            capex,
            hosts,
            bundle_compensation,
            bundle_unfunded,
        )
        case_detail = pd.concat(
            [*project_details, summed, bundle_detail],
            ignore_index=True,
        )
        details.append(case_detail)
        for scenario in [*projects, SUM_OF_PROJECTS, BUNDLE]:
            scenario_detail = case_detail[case_detail["scenario"] == scenario]
            volume_rows.append(_volume_row(case, scenario, scenario_detail))
        transition_rows.extend(_transition_rows(case, case_detail))
        decomposition_rows.extend(_decomposition_rows(case, case_detail))

    compensation_table = pd.concat(details, ignore_index=True)[DETAIL_COLUMNS]
    transitions = pd.DataFrame(transition_rows, columns=TRANSITION_COLUMNS)
    if transitions.empty:
        transition_matrix = pd.DataFrame(columns=TRANSITION_MATRIX_COLUMNS)
    else:
        transition_matrix = (
            transitions.groupby(
                ["case", "sum_of_projects_status", "bundle_status"],
                as_index=False,
                sort=True,
            )
            .size()
            .rename(columns={"size": "countries"})[TRANSITION_MATRIX_COLUMNS]
        )
    return {
        "compensation": compensation_table,
        "net_positions": compensation_table[NET_POSITION_COLUMNS].copy(),
        "volumes": pd.DataFrame(volume_rows, columns=VOLUME_COLUMNS),
        "transitions": transitions,
        "transition_matrix": transition_matrix,
        "decomposition": pd.DataFrame(decomposition_rows, columns=DECOMPOSITION_COLUMNS),
    }
