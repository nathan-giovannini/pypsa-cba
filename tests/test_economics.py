from __future__ import annotations

import pandas as pd
import pytest

from pypsa_cba.config import EconomicConfig
from pypsa_cba.economics import (
    allocate_costs,
    aggregate_project_costs,
    annual_to_npv,
    discount_factor,
    operating_cashflow_pv_factor,
)


def test_npv_timing_uses_start_capex_and_each_operating_year_end():
    economics = EconomicConfig()

    assert discount_factor(2035, economics) == pytest.approx(1.04**-11)
    expected_factor = sum(1.04 ** (2024 - year) for year in range(2035, 2060))
    assert operating_cashflow_pv_factor(economics) == pytest.approx(expected_factor)
    assert annual_to_npv(125.0, economics) == pytest.approx(125.0 * expected_factor)

    one_year = EconomicConfig(lifespan_years=1)
    assert annual_to_npv(1.0, one_year) == pytest.approx(1.04**-11)
    annual = pd.Series([100.0, -50.0], index=["A", "B"])
    discounted = annual_to_npv(annual, economics)
    assert isinstance(discounted, pd.Series)
    assert discounted.tolist() == pytest.approx((annual * expected_factor).tolist())
    assert discounted.index.equals(annual.index)


def test_allocate_costs_converts_meur_and_allocates_annual_and_discounted_costs():
    economics = EconomicConfig()
    project_costs = pd.DataFrame(
        {
            "project": ["P1", "P2"],
            "capex_meur": [120.0, 40.0],
            "opex_meur_per_year": [3.0, 1.0],
        }
    )
    country_costs = pd.DataFrame(
        {
            "project": ["P1", "P1", "P2"],
            "country": ["A", "B", "A"],
            "share": [0.75, 0.25, 1.0],
            "is_host": [True, False, True],
        }
    )

    allocated = allocate_costs(project_costs, country_costs, economics)

    assert len(allocated) == 3
    p1a = allocated.set_index(["project", "country"]).loc[("P1", "A")]
    p1b = allocated.set_index(["project", "country"]).loc[("P1", "B")]
    assert p1a["capex_eur"] == pytest.approx(90e6)
    assert p1a["opex_eur_per_year"] == pytest.approx(2.25e6)
    assert p1b["capex_eur"] == pytest.approx(30e6)
    assert p1b["opex_eur_per_year"] == pytest.approx(0.75e6)
    assert p1a["capex_npv_eur"] == pytest.approx(90e6 * 1.04**-11)
    assert p1a["opex_npv_eur"] == pytest.approx(annual_to_npv(2.25e6, economics))
    assert p1a["cost_npv_eur"] == pytest.approx(
        p1a["capex_npv_eur"] + p1a["opex_npv_eur"]
    )

    totals = aggregate_project_costs(allocated).set_index("project")
    assert totals.at["P1", "capex_eur"] == pytest.approx(120e6)
    assert totals.at["P1", "opex_eur_per_year"] == pytest.approx(3e6)
    assert totals.at["P1", "capex_npv_eur"] == pytest.approx(120e6 * 1.04**-11)
    assert totals.at["P1", "opex_npv_eur"] == pytest.approx(annual_to_npv(3e6, economics))
    assert totals.at["P2", "cost_npv_eur"] == pytest.approx(
        40e6 * 1.04**-11 + annual_to_npv(1e6, economics)
    )


def test_allocate_costs_rejects_duplicate_projects_and_invalid_shares():
    economics = EconomicConfig()
    projects = pd.DataFrame(
        {"project": ["P1", "P1"], "capex_meur": [1, 2], "opex_meur_per_year": [0, 0]}
    )
    countries = pd.DataFrame(
        {"project": ["P1"], "country": ["A"], "share": [1.0], "is_host": [True]}
    )
    with pytest.raises(ValueError, match="one row per project"):
        allocate_costs(projects, countries, economics)

    projects = projects.drop_duplicates("project")
    countries["share"] = 0.5
    with pytest.raises(ValueError, match="sum to one"):
        allocate_costs(projects, countries, economics)


def test_allocate_costs_rejects_unknown_projects_and_invalid_timing():
    projects = pd.DataFrame(
        {"project": ["P1"], "capex_meur": [1], "opex_meur_per_year": [0]}
    )
    countries = pd.DataFrame(
        {"project": ["P2"], "country": ["A"], "share": [1.0], "is_host": [True]}
    )
    with pytest.raises(ValueError, match="unknown projects"):
        allocate_costs(projects, countries, EconomicConfig())

    with pytest.raises(ValueError, match="must not precede"):
        allocate_costs(
            projects,
            countries.assign(project="P1"),
            EconomicConfig(base_year=2040, start_year=2035),
        )
