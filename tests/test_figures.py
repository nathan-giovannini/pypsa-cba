from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd

from pypsa_cba.figures import make_all_figures


def test_make_all_figures_writes_required_files_and_handles_empty_case_data(tmp_path):
    scenarios = ["P1", "P2", "Sum of projects", "Bundle"]
    project_summary = pd.DataFrame(
        {
            "scenario": scenarios,
            "annual_benefit_eur": [4e6, 5e6, 9e6, 11e6],
            "benefit_npv_eur": [40e6, 50e6, 90e6, 110e6],
            "cost_npv_eur": [10e6, 15e6, 25e6, 28e6],
            "net_benefit_npv_eur": [30e6, 35e6, 65e6, 82e6],
            "beneficial": [True, True, True, True],
        }
    )
    project_benefits = pd.DataFrame(
        [
            {
                "scenario": scenario,
                "country": country,
                "annual_benefit_eur": annual / 2,
                "benefit_npv_eur": npv / 2,
            }
            for scenario, annual, npv in zip(
                scenarios,
                [4e6, 5e6, 9e6, 11e6],
                [40e6, 50e6, 90e6, 110e6],
                strict=True,
            )
            for country in ("DE", "FR")
        ]
    )

    compensation_rows = []
    transfer_rows = []
    for case in ("1a", "2c"):
        for scenario in ("Sum of projects", "Bundle"):
            transfer_rows.append(
                {
                    "case": case,
                    "scenario": scenario,
                    "volume_npv_eur": 8e6,
                    "payments_npv_eur": 5e6,
                    "unfunded_npv_eur": 3e6,
                }
            )
            for country in ("DE", "FR"):
                benefit = (90e6 if scenario == "Sum of projects" else 110e6) / 2
                cost = (25e6 if scenario == "Sum of projects" else 28e6) / 2
                signed_compensation = 2e6 if country == "DE" else -2e6
                compensation_rows.append(
                    {
                        "case": case,
                        "scenario": scenario,
                        "country": country,
                        "benefit_npv_eur": benefit,
                        "cost_npv_eur": cost,
                        "capex_npv_eur": cost * 0.7,
                        "is_host": country == "DE",
                        "compensation_npv_eur": signed_compensation,
                        "unfunded_npv_eur": 0.0,
                        "net_position_npv_eur": benefit - cost + signed_compensation,
                    }
                )
    compensation = pd.DataFrame(compensation_rows)
    transfer_volumes = pd.DataFrame(transfer_rows)

    transition_matrix = pd.DataFrame(
        [
            {
                "case": "1a",
                "sum_of_projects_status": "Pays",
                "bundle_status": "Neutral",
                "countries": 1,
            },
            {
                "case": "1a",
                "sum_of_projects_status": "Neutral",
                "bundle_status": "Receives",
                "countries": 1,
            },
        ]
    )
    volume_decomposition = pd.DataFrame(
        [
            {
                "case": "1a",
                "country": "DE",
                "sum_of_projects_npv_eur": 4e6,
                "bundle_npv_eur": 6e6,
                "change_npv_eur": 2e6,
            },
            {
                "case": "1a",
                "country": "FR",
                "sum_of_projects_npv_eur": 4e6,
                "bundle_npv_eur": 3e6,
                "change_npv_eur": -1e6,
            },
        ]
    )
    economics = SimpleNamespace(
        base_year=2020,
        study_year=2030,
        start_year=2025,
        lifespan_years=3,
        discount_rate=0.05,
    )

    output_dir = tmp_path / "nested" / "figures"
    figures_before = set(plt.get_fignums())
    paths = make_all_figures(
        output_dir,
        project_summary=project_summary,
        project_benefits=project_benefits,
        compensation=compensation,
        transfer_volumes=transfer_volumes,
        transition_matrix=transition_matrix,
        volume_decomposition=volume_decomposition,
        economics=economics,
    )

    expected_names = {
        "gross_welfare_npv.png",
        "gross_welfare_annual.png",
        "net_benefit_npv.png",
        "transfer_volumes.png",
        "npv_timing.png",
    }
    for case in ("1a", "2c"):
        expected_names.update(
            {
                f"country_positions_{case}.png",
                f"sum_vs_bundle_{case}.png",
                f"compensation_heatmap_{case}.png",
                f"transition_matrix_{case}.png",
                f"volume_waterfall_{case}.png",
            }
        )
    assert isinstance(paths, list)
    assert all(isinstance(path, Path) for path in paths)
    assert {path.name for path in paths} == expected_names
    assert {path.name for path in output_dir.glob("*.png")} == expected_names
    assert len(paths) == len(expected_names)
    for path in paths:
        assert path.parent == output_dir
        assert path.is_file()
        assert path.stat().st_size > 0
    assert set(plt.get_fignums()) == figures_before
