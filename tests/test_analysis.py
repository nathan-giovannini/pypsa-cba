from types import SimpleNamespace

import pandas as pd

from pypsa_cba.analysis import run_analysis
from pypsa_cba.config import CompensationConfig, EconomicConfig, Project
from pypsa_cba.welfare import WELFARE_COMPONENT_COLUMNS


def study(tmp_path):
    projects = (
        Project("Existing", "toot", assets={"links": ("IC0",)}),
        Project(
            "Candidate",
            "pint",
            components={"links": ({"name": "IC1", "p_nom": 10},)},
        ),
    )
    return SimpleNamespace(
        name="test",
        config_path=tmp_path / "study.yaml",
        results_dir=tmp_path / "results",
        projects=projects,
        economics=EconomicConfig(),
        compensation=CompensationConfig(cases=("1a", "2c")),
        project_costs=pd.DataFrame(
            {
                "project": ["Existing", "Candidate"],
                "capex_meur": [1.0, 2.0],
                "opex_meur_per_year": [0.0, 0.0],
            }
        ),
        country_costs=pd.DataFrame(
            {
                "project": ["Existing", "Existing", "Candidate", "Candidate"],
                "country": ["DE", "GB", "DE", "GB"],
                "share": [0.5, 0.5, 0.5, 0.5],
                "is_host": [True, True, True, True],
            }
        ),
    )


def welfare():
    totals = {
        "reference": (100e6, 80e6),
        "without_existing": (90e6, 70e6),
        "with_candidate": (110e6, 75e6),
        "all_projects": (130e6, 100e6),
        "no_projects": (80e6, 60e6),
    }
    rows = []
    for scenario, (de, gb) in totals.items():
        for country, total in (("DE", de), ("GB", gb)):
            rows.append(
                {
                    "scenario": scenario,
                    "country": country,
                    **{component: 0.0 for component in WELFARE_COMPONENT_COLUMNS},
                    "total": total,
                }
            )
    return pd.DataFrame(rows)


def test_analysis_exports_only_selected_cases_and_valid_tables(tmp_path, monkeypatch):
    monkeypatch.setattr("pypsa_cba.analysis.make_all_figures", lambda *args, **kwargs: [])
    tables = run_analysis(study(tmp_path), welfare())
    compensation = tables["compensation.csv"]
    assert set(compensation["case"]) == {"1a", "2c"}
    assert tables["validation_checks.csv"]["passed"].all()
    output = tmp_path / "results" / "analysis"
    assert (output / "run_summary.json").is_file()
    assert (output / "transition_matrix.csv").is_file()
    volumes = pd.read_csv(output / "transfer_volumes.csv")
    assert {"volume_npv_eur", "payments_npv_eur", "unfunded_npv_eur"}.issubset(
        volumes.columns
    )
