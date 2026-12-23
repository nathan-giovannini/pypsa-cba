"""Construct individual, summed, and bundle benefits from scenario welfare."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pypsa_cba.config import StudyConfig
from pypsa_cba.economics import allocate_costs, annual_to_npv
from pypsa_cba.welfare import WELFARE_COMPONENT_COLUMNS

SUM = "Sum of projects"
BUNDLE = "Bundle"


def _scenario_map(welfare: pd.DataFrame, component: str) -> dict[str, pd.Series]:
    return {
        scenario: group.set_index("country")[component].astype(float)
        for scenario, group in welfare.groupby("scenario")
    }


def build_benefits(study: StudyConfig, welfare: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return total and component-level annual/NPV benefits by comparison and country."""

    required = {"reference", "all_projects", "no_projects"}
    for project in study.projects:
        required.add(
            f"without_{project.slug}" if project.kind == "toot" else f"with_{project.slug}"
        )
    missing = required - set(welfare["scenario"].unique())
    if missing:
        raise ValueError(f"Missing welfare scenarios: {sorted(missing)}")
    countries = sorted(
        set(welfare["country"].unique()) | set(study.country_costs["country"].unique())
    )
    totals = _scenario_map(welfare, "total")
    comparisons: list[tuple[str, str, str]] = []
    for project in study.projects:
        if project.kind == "toot":
            comparisons.append((project.name, "reference", f"without_{project.slug}"))
        else:
            comparisons.append((project.name, f"with_{project.slug}", "reference"))
    comparisons.append((BUNDLE, "all_projects", "no_projects"))

    total_rows: list[dict[str, object]] = []
    component_rows: list[dict[str, object]] = []
    individual_by_country: dict[str, pd.Series] = {}
    for name, positive, negative in comparisons:
        annual = totals[positive].reindex(countries, fill_value=0.0).subtract(
            totals[negative].reindex(countries, fill_value=0.0), fill_value=0.0
        )
        if name != BUNDLE:
            individual_by_country[name] = annual
        npv = annual_to_npv(annual, study.economics)
        for country in countries:
            total_rows.append(
                {
                    "scenario": name,
                    "country": country,
                    "annual_benefit_eur": annual.loc[country],
                    "benefit_npv_eur": npv.loc[country],
                }
            )
        for component in WELFARE_COMPONENT_COLUMNS:
            values = _scenario_map(welfare, component)
            component_annual = values[positive].reindex(countries, fill_value=0.0).subtract(
                values[negative].reindex(countries, fill_value=0.0), fill_value=0.0
            )
            component_npv = annual_to_npv(component_annual, study.economics)
            for country in countries:
                component_rows.append(
                    {
                        "scenario": name,
                        "country": country,
                        "component": component,
                        "annual_benefit_eur": component_annual.loc[country],
                        "benefit_npv_eur": component_npv.loc[country],
                    }
                )
    summed = sum(individual_by_country.values(), pd.Series(0.0, index=countries))
    summed_npv = annual_to_npv(summed, study.economics)
    for country in countries:
        total_rows.append(
            {
                "scenario": SUM,
                "country": country,
                "annual_benefit_eur": summed.loc[country],
                "benefit_npv_eur": summed_npv.loc[country],
            }
        )
    for component in WELFARE_COMPONENT_COLUMNS:
        component_frame = pd.DataFrame(component_rows)
        selected = component_frame[
            (component_frame["component"] == component)
            & (~component_frame["scenario"].isin([SUM, BUNDLE]))
        ]
        values = selected.groupby("country")["annual_benefit_eur"].sum().reindex(
            countries, fill_value=0.0
        )
        npv = annual_to_npv(values, study.economics)
        for country in countries:
            component_rows.append(
                {
                    "scenario": SUM,
                    "country": country,
                    "component": component,
                    "annual_benefit_eur": values.loc[country],
                    "benefit_npv_eur": npv.loc[country],
                }
            )
    benefits = pd.DataFrame(total_rows)
    components = pd.DataFrame(component_rows)
    numeric = ["annual_benefit_eur", "benefit_npv_eur"]
    if not np.isfinite(benefits[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Benefits must be finite")
    return benefits, components


def build_cost_scenarios(study: StudyConfig, countries: list[str]) -> pd.DataFrame:
    """Allocate project costs and add summed/bundle cost and host tables."""

    allocated = allocate_costs(study.project_costs, study.country_costs, study.economics)
    allocated = allocated.rename(columns={"project": "scenario"})
    value_columns = ["cost_npv_eur", "capex_npv_eur"]
    bundle = (
        allocated.groupby("country", as_index=False)[value_columns + ["capex_eur", "opex_eur_per_year"]]
        .sum()
    )
    bundle["is_host"] = allocated.groupby("country")["is_host"].any().reindex(bundle["country"]).to_numpy()
    frames = []
    for scenario in [project.name for project in study.projects] + [SUM, BUNDLE]:
        source = bundle if scenario in {SUM, BUNDLE} else allocated[allocated["scenario"] == scenario]
        source = source.drop(columns=["scenario"], errors="ignore")
        frame = pd.DataFrame({"country": countries})
        frame = frame.merge(source, on="country", how="left")
        frame.insert(0, "scenario", scenario)
        for column in ("cost_npv_eur", "capex_npv_eur", "capex_eur", "opex_eur_per_year"):
            frame[column] = frame[column].fillna(0.0)
        frame["is_host"] = frame["is_host"].fillna(False).astype(bool)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def project_summary(benefits: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    benefit = benefits.groupby("scenario", as_index=False)[
        ["annual_benefit_eur", "benefit_npv_eur"]
    ].sum()
    cost = costs.groupby("scenario", as_index=False)["cost_npv_eur"].sum()
    summary = benefit.merge(cost, on="scenario", how="left", validate="one_to_one")
    summary["net_benefit_npv_eur"] = summary["benefit_npv_eur"] - summary["cost_npv_eur"]
    summary["beneficial"] = summary["net_benefit_npv_eur"] > 0
    order = [scenario for scenario in benefits["scenario"].unique() if scenario not in {SUM, BUNDLE}]
    order += [SUM, BUNDLE]
    return summary.set_index("scenario").loc[order].reset_index()
