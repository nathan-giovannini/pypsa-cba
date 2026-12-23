from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pypsa_cba.compensation import (
    ALL_CASES,
    BUNDLE,
    SUM_OF_PROJECTS,
    calculate_compensation,
)


def _inputs(
    project_benefits: dict[str, dict[str, float]],
    bundle_benefits: dict[str, float],
    project_costs: dict[str, dict[str, tuple[float, float, bool]]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    countries = sorted(
        set(bundle_benefits)
        .union(*(benefits for benefits in project_benefits.values()))
        .union(*(costs for costs in project_costs.values()))
    )
    benefit_rows = []
    cost_rows = []
    for scenario, benefits in project_benefits.items():
        for country in countries:
            benefit_rows.append(
                {
                    "scenario": scenario,
                    "country": country,
                    "benefit_npv_eur": benefits.get(country, 0.0),
                }
            )
            cost, capex, is_host = project_costs[scenario].get(country, (0.0, 0.0, False))
            cost_rows.append(
                {
                    "scenario": scenario,
                    "country": country,
                    "cost_npv_eur": cost,
                    "capex_npv_eur": capex,
                    "is_host": is_host,
                }
            )
    for country in countries:
        benefit_rows.append(
            {
                "scenario": BUNDLE,
                "country": country,
                "benefit_npv_eur": bundle_benefits.get(country, 0.0),
            }
        )
        country_costs = [row for row in cost_rows if row["country"] == country]
        cost_rows.append(
            {
                "scenario": BUNDLE,
                "country": country,
                "cost_npv_eur": sum(row["cost_npv_eur"] for row in country_costs),
                "capex_npv_eur": sum(row["capex_npv_eur"] for row in country_costs),
                "is_host": any(row["is_host"] for row in country_costs),
            }
        )
    return pd.DataFrame(benefit_rows), pd.DataFrame(cost_rows)


def _row(
    tables: dict[str, pd.DataFrame],
    case: str,
    scenario: str,
    country: str,
) -> pd.Series:
    detail = tables["compensation"]
    selected = detail[
        (detail["case"] == case)
        & (detail["scenario"] == scenario)
        & (detail["country"] == country)
    ]
    assert len(selected) == 1
    return selected.iloc[0]


def _volume(tables: dict[str, pd.DataFrame], case: str, scenario: str) -> pd.Series:
    volumes = tables["volumes"]
    selected = volumes[(volumes["case"] == case) & (volumes["scenario"] == scenario)]
    assert len(selected) == 1
    return selected.iloc[0]


def _framework_one_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _inputs(
        {
            "P1": {"H": 0.0, "X": 60.0, "Y": 90.0},
            "P2": {"X": 0.0},
        },
        {"H": 0.0, "X": 60.0, "Y": 90.0},
        {
            "P1": {"H": (100.0, 80.0, True)},
            "P2": {"X": (10.0, 10.0, True)},
        },
    )


@pytest.mark.parametrize(
    ("case", "expected", "unfunded", "volume"),
    [
        ("1a", {"H": 0.0, "X": 0.0, "Y": 0.0}, 80.0, 0.0),
        ("1b", {"H": 60.0, "X": -60.0, "Y": 0.0}, 20.0, 60.0),
        ("1c", {"H": 80.0, "X": -32.0, "Y": -48.0}, 0.0, 80.0),
    ],
)
def test_framework_one_cases_use_minimum_capped_need_and_pro_rata_capacity(
    case, expected, unfunded, volume
):
    benefits, costs = _framework_one_inputs()

    tables = calculate_compensation(benefits, costs, [case])

    for country, compensation in expected.items():
        row = _row(tables, case, "P1", country)
        assert row["compensation_npv_eur"] == pytest.approx(compensation)
    host = _row(tables, case, "P1", "H")
    assert host["unfunded_need_npv_eur"] == pytest.approx(unfunded)
    assert host["compensation_npv_eur"] <= host["capex_npv_eur"]
    assert _volume(tables, case, "P1")["compensation_volume_npv_eur"] == pytest.approx(volume)
    assert _volume(tables, case, "P1")["compensation_paid_npv_eur"] == pytest.approx(volume)


def test_framework_one_unfunded_excludes_loss_above_capex_cap():
    benefits, costs = _framework_one_inputs()

    tables = calculate_compensation(benefits, costs, ["1c"])
    host = _row(tables, "1c", "P1", "H")

    assert host["pre_compensation_npv_eur"] == -100
    assert host["compensation_npv_eur"] == pytest.approx(80)
    assert host["net_position_npv_eur"] == pytest.approx(-20)
    assert host["unfunded_need_npv_eur"] == 0


def _framework_two_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    benefits = {"GB": 0.0, "DK": 30.0, "DE": 30.0, "ES": 70.0}
    return _inputs(
        {"P1": benefits},
        benefits,
        {"P1": {"GB": (60.0, 60.0, True), "DK": (40.0, 40.0, True)}},
    )


@pytest.mark.parametrize(
    ("case", "expected", "volume"),
    [
        ("2a", {"GB": 18.0, "DK": -18.0, "DE": 0.0, "ES": 0.0}, 18.0),
        ("2b", {"GB": 36.0, "DK": -6.0, "DE": -30.0, "ES": 0.0}, 36.0),
        ("2c", {"GB": 60.0, "DK": 22.0, "DE": -24.6, "ES": -57.4}, 82.0),
    ],
)
def test_framework_two_cases_align_members_and_scale_payments_after_caps(
    case, expected, volume
):
    benefits, costs = _framework_two_inputs()

    tables = calculate_compensation(benefits, costs, [case])

    for country, compensation in expected.items():
        row = _row(tables, case, "P1", country)
        assert row["compensation_npv_eur"] == pytest.approx(compensation)
        assert row["unfunded_need_npv_eur"] == 0
    assert _volume(tables, case, "P1")["compensation_volume_npv_eur"] == pytest.approx(volume)
    assert _volume(tables, case, "P1")["compensation_paid_npv_eur"] == pytest.approx(volume)
    detail = tables["compensation"]
    assert detail["compensation_npv_eur"].sum() == pytest.approx(0)


def test_framework_two_north_sea_membership_is_configurable():
    benefits, costs = _framework_two_inputs()

    tables = calculate_compensation(benefits, costs, ["2b"], north_sea={"ES"})

    assert _row(tables, "2b", "P1", "DE")["compensation_npv_eur"] == 0
    assert _row(tables, "2b", "P1", "GB")["compensation_npv_eur"] == pytest.approx(60)
    assert _row(tables, "2b", "P1", "DK")["compensation_npv_eur"] == pytest.approx(10)
    assert _row(tables, "2b", "P1", "ES")["compensation_npv_eur"] == pytest.approx(-70)


def test_threshold_is_strict_and_uses_signed_total_benefit():
    benefits, costs = _inputs(
        {"P1": {"H": 0.0, "N": 10.0, "M": 90.0}},
        {"H": 0.0, "N": 10.0, "M": 90.0},
        {"P1": {"H": (80.0, 80.0, True)}},
    )

    tables = calculate_compensation(benefits, costs, ["1c"], threshold=0.1)

    assert _row(tables, "1c", "P1", "H")["compensation_npv_eur"] == pytest.approx(80)
    assert _row(tables, "1c", "P1", "N")["compensation_npv_eur"] == 0
    assert _row(tables, "1c", "P1", "M")["compensation_npv_eur"] == pytest.approx(-80)


def test_nonpositive_total_benefit_disables_nonhost_framework_one_contributors():
    benefits, costs = _inputs(
        {"P1": {"H": 0.0, "N": 200.0, "M": -300.0}},
        {"H": 0.0, "N": 200.0, "M": -300.0},
        {"P1": {"H": (100.0, 100.0, True)}},
    )

    tables = calculate_compensation(benefits, costs, ["1c"])

    assert _volume(tables, "1c", "P1")["compensation_volume_npv_eur"] == 0
    assert _row(tables, "1c", "P1", "N")["compensation_npv_eur"] == 0
    assert _row(tables, "1c", "P1", "H")["unfunded_need_npv_eur"] == pytest.approx(100)


def test_nonpositive_total_benefit_does_not_remove_framework_two_hosts():
    benefits, costs = _inputs(
        {"P1": {"H1": -100.0, "H2": 50.0, "N": 200.0, "M": -350.0}},
        {"H1": -100.0, "H2": 50.0, "N": 200.0, "M": -350.0},
        {"P1": {"H1": (100.0, 100.0, True), "H2": (0.0, 0.0, True)}},
    )

    tables = calculate_compensation(benefits, costs, ["2c"])

    assert _row(tables, "2c", "P1", "H1")["compensation_npv_eur"] == pytest.approx(50)
    assert _row(tables, "2c", "P1", "H2")["compensation_npv_eur"] == pytest.approx(-50)
    assert _row(tables, "2c", "P1", "N")["compensation_npv_eur"] == 0
    assert _row(tables, "2c", "P1", "M")["compensation_npv_eur"] == 0


def test_sum_of_projects_does_not_net_receipts_and_payments_across_projects():
    benefits, costs = _inputs(
        {
            "P1": {"A": 0.0, "B": 100.0},
            "P2": {"A": 80.0, "B": 0.0},
        },
        {"A": 80.0, "B": 100.0},
        {
            "P1": {"A": (100.0, 100.0, True)},
            "P2": {"B": (80.0, 80.0, True)},
        },
    )

    tables = calculate_compensation(benefits, costs, ["1c"])

    separate_a = _row(tables, "1c", SUM_OF_PROJECTS, "A")
    separate_b = _row(tables, "1c", SUM_OF_PROJECTS, "B")
    assert separate_a["compensation_npv_eur"] == pytest.approx(20)
    assert separate_a["compensation_received_npv_eur"] == pytest.approx(100)
    assert separate_a["compensation_paid_npv_eur"] == pytest.approx(80)
    assert separate_b["compensation_npv_eur"] == pytest.approx(-20)
    assert separate_b["compensation_received_npv_eur"] == pytest.approx(80)
    assert separate_b["compensation_paid_npv_eur"] == pytest.approx(100)
    assert _volume(tables, "1c", SUM_OF_PROJECTS)[
        "compensation_volume_npv_eur"
    ] == pytest.approx(180)
    assert _volume(tables, "1c", BUNDLE)["compensation_volume_npv_eur"] == pytest.approx(20)
    assert _row(tables, "1c", BUNDLE, "A")["compensation_npv_eur"] == pytest.approx(20)
    assert _row(tables, "1c", BUNDLE, "B")["compensation_npv_eur"] == pytest.approx(-20)

    net_positions = tables["net_positions"]
    net_a = net_positions[
        (net_positions["scenario"] == SUM_OF_PROJECTS) & (net_positions["country"] == "A")
    ].iloc[0]
    assert net_a["net_position_npv_eur"] == pytest.approx(0)
    decomposition = tables["decomposition"].set_index("country")
    assert decomposition.at["A", "receipt_change_npv_eur"] == pytest.approx(-80)
    assert decomposition.at["B", "receipt_change_npv_eur"] == pytest.approx(-60)
    assert set(tables["transitions"]["position_changes"]) == {False}


def test_zero_inputs_are_safe_for_every_case():
    benefits, costs = _inputs(
        {"P1": {"A": 0.0}},
        {"A": 0.0},
        {"P1": {"A": (0.0, 0.0, True)}},
    )

    tables = calculate_compensation(benefits, costs, ALL_CASES)

    detail = tables["compensation"]
    assert np.isfinite(detail["compensation_npv_eur"]).all()
    assert (detail["compensation_npv_eur"] == 0).all()
    assert (detail["unfunded_need_npv_eur"] == 0).all()
    assert (tables["volumes"]["compensation_volume_npv_eur"] == 0).all()


def test_missing_rows_are_zero_filled_and_empty_selection_returns_empty_tables():
    benefits, costs = _inputs(
        {"P1": {"A": 10.0, "Z": 0.0}},
        {"A": 10.0, "Z": 0.0},
        {"P1": {"A": (5.0, 5.0, True), "Z": (0.0, 0.0, False)}},
    )
    benefits = benefits[benefits["country"] != "Z"]
    costs = costs[(costs["country"] != "Z") | (costs["scenario"] == BUNDLE)]

    tables = calculate_compensation(benefits, costs, "1a")
    assert _row(tables, "1a", "P1", "Z")["benefit_npv_eur"] == 0
    assert _row(tables, "1a", BUNDLE, "Z")["cost_npv_eur"] == 0

    empty = calculate_compensation(benefits, costs, [])
    assert set(empty) == {
        "compensation",
        "net_positions",
        "volumes",
        "transitions",
        "transition_matrix",
        "decomposition",
    }
    assert all(table.empty for table in empty.values())


def test_invalid_cases_and_inconsistent_bundle_costs_are_rejected():
    benefits, costs = _inputs(
        {"P1": {"A": 10.0}},
        {"A": 10.0},
        {"P1": {"A": (5.0, 5.0, True)}},
    )
    with pytest.raises(ValueError, match="Unknown compensation cases"):
        calculate_compensation(benefits, costs, ["1a", "3a"])

    costs.loc[costs["scenario"] == BUNDLE, "cost_npv_eur"] = 6.0
    with pytest.raises(ValueError, match="Bundle cost_npv_eur"):
        calculate_compensation(benefits, costs, ["1a"])
