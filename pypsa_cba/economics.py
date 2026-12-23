"""Cost allocation and present-value calculations for cost-benefit analysis.

All monetary outputs are in EUR. CAPEX is paid at the start of the project, while
OPEX and annual welfare are paid at each operating year's end. Following the CBA
methodology, the first year-end flow is assigned to ``start_year``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pypsa_cba.config import EconomicConfig

MEUR = 1_000_000.0
ALLOCATED_COST_COLUMNS = [
    "capex_eur",
    "opex_eur_per_year",
    "capex_npv_eur",
    "opex_npv_eur",
    "cost_npv_eur",
]


def _economic_parameters(economics: EconomicConfig) -> tuple[int, int, int, float]:
    """Return validated timing parameters used by all present-value calculations."""
    try:
        base_year = economics.base_year
        start_year = economics.start_year
        lifespan_years = economics.lifespan_years
        discount_rate = float(economics.discount_rate)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("economics must define valid CBA timing parameters") from exc
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in (
        base_year,
        start_year,
        lifespan_years,
    )):
        raise ValueError("base_year, start_year and lifespan_years must be integers")
    if start_year < base_year:
        raise ValueError("start_year must not precede base_year")
    if lifespan_years <= 0:
        raise ValueError("lifespan_years must be positive")
    if not math.isfinite(discount_rate) or discount_rate <= -1:
        raise ValueError("discount_rate must be finite and greater than -100%")
    return base_year, start_year, lifespan_years, discount_rate


def discount_factor(payment_year: int, economics: EconomicConfig) -> float:
    """Return the factor discounting a flow in ``payment_year`` to ``base_year``."""
    base_year, _, _, discount_rate = _economic_parameters(economics)
    if not isinstance(payment_year, int) or isinstance(payment_year, bool):
        raise ValueError("payment_year must be an integer")
    if payment_year < base_year:
        raise ValueError("payment_year must not precede base_year")
    return (1.0 + discount_rate) ** (base_year - payment_year)


def operating_cashflow_pv_factor(economics: EconomicConfig) -> float:
    """Return the NPV factor for one unit paid at every operating year-end."""
    base_year, start_year, lifespan_years, discount_rate = _economic_parameters(economics)
    return sum(
        (1.0 + discount_rate) ** (base_year - year)
        for year in range(start_year, start_year + lifespan_years)
    )


def annual_to_npv(
    annual_value: float | pd.Series,
    economics: EconomicConfig,
) -> float | pd.Series:
    """Discount constant annual welfare or OPEX over the operating lifespan.

    A Series is converted elementwise and retains its index, which supports country
    benefit tables without a separate vectorized wrapper.
    """
    factor = operating_cashflow_pv_factor(economics)
    if isinstance(annual_value, pd.Series):
        try:
            values = pd.to_numeric(annual_value, errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("annual_value must be numeric") from exc
        if not np.isfinite(values.to_numpy()).all():
            raise ValueError("annual_value must contain only finite values")
        return values * factor
    try:
        value = float(annual_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("annual_value must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError("annual_value must be finite")
    return value * factor


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing {name} columns: {sorted(missing)}")


def _validate_labels(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> None:
    for column in columns:
        values = frame[column]
        if values.isna().any() or not values.map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValueError(f"{name}.{column} must contain non-empty strings")


def _numeric_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    name: str,
    *,
    nonnegative: bool = False,
) -> None:
    for column in columns:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}.{column} must be numeric") from exc
        values = frame[column].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"{name}.{column} must contain only finite values")
        if nonnegative and (values < 0).any():
            raise ValueError(f"{name}.{column} must not contain negative values")


def _validate_host_flags(frame: pd.DataFrame) -> None:
    def is_flag(value: object) -> bool:
        return isinstance(value, (bool, np.bool_)) or (
            isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value in (0, 1)
        )

    if not frame["is_host"].map(is_flag).all():
        raise ValueError("country_costs.is_host must contain only boolean values")
    frame["is_host"] = frame["is_host"].astype(bool)


def allocate_costs(
    project_costs: pd.DataFrame,
    country_costs: pd.DataFrame,
    economics: EconomicConfig,
) -> pd.DataFrame:
    """Allocate project CAPEX and OPEX to countries and discount the allocations.

    ``project_costs`` has one row per project with MEUR columns ``capex_meur`` and
    ``opex_meur_per_year``. ``country_costs`` supplies each project's country shares
    and host flags. Shares must sum to one within each project.
    """
    _require_columns(
        project_costs,
        {"project", "capex_meur", "opex_meur_per_year"},
        "project_costs",
    )
    _require_columns(country_costs, {"project", "country", "share", "is_host"}, "country_costs")
    _economic_parameters(economics)

    projects = project_costs[["project", "capex_meur", "opex_meur_per_year"]].copy()
    countries = country_costs[["project", "country", "share", "is_host"]].copy()
    _validate_labels(projects, ("project",), "project_costs")
    _validate_labels(countries, ("project", "country"), "country_costs")
    if projects["project"].duplicated().any():
        raise ValueError("project_costs must contain exactly one row per project")
    if countries.duplicated(["project", "country"]).any():
        raise ValueError("country_costs must not contain duplicate project-country rows")

    _numeric_columns(
        projects,
        ("capex_meur", "opex_meur_per_year"),
        "project_costs",
        nonnegative=True,
    )
    _numeric_columns(countries, ("share",), "country_costs", nonnegative=True)
    if (countries["share"] > 1).any():
        raise ValueError("country_costs.share must be between zero and one")
    _validate_host_flags(countries)

    project_names = set(projects["project"])
    country_projects = set(countries["project"])
    missing_allocations = project_names.difference(country_projects)
    unknown_projects = country_projects.difference(project_names)
    if missing_allocations:
        raise ValueError(f"Missing country allocations for projects: {sorted(missing_allocations)}")
    if unknown_projects:
        raise ValueError(
            f"Country allocations reference unknown projects: {sorted(unknown_projects)}"
        )

    share_totals = countries.groupby("project", sort=False)["share"].sum()
    invalid_shares = share_totals[~np.isclose(share_totals, 1.0, rtol=1e-9, atol=1e-12)]
    if not invalid_shares.empty:
        details = invalid_shares.to_dict()
        raise ValueError(f"Country cost shares must sum to one per project: {details}")

    allocated = countries.merge(
        projects,
        on="project",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    allocated["capex_eur"] = allocated["capex_meur"] * MEUR * allocated["share"]
    allocated["opex_eur_per_year"] = (
        allocated["opex_meur_per_year"] * MEUR * allocated["share"]
    )
    capex_factor = discount_factor(economics.start_year, economics)
    operating_factor = operating_cashflow_pv_factor(economics)
    allocated["capex_npv_eur"] = allocated["capex_eur"] * capex_factor
    allocated["opex_npv_eur"] = allocated["opex_eur_per_year"] * operating_factor
    allocated["cost_npv_eur"] = allocated["capex_npv_eur"] + allocated["opex_npv_eur"]
    columns = ["project", "country", "share", "is_host", *ALLOCATED_COST_COLUMNS]
    return allocated[columns].reset_index(drop=True)


def aggregate_project_costs(allocated_costs: pd.DataFrame) -> pd.DataFrame:
    """Sum allocated annual and discounted costs to one row per project."""
    _require_columns(
        allocated_costs,
        {"project", *ALLOCATED_COST_COLUMNS},
        "allocated_costs",
    )
    return allocated_costs.groupby("project", as_index=False, sort=False)[
        ALLOCATED_COST_COLUMNS
    ].sum()
