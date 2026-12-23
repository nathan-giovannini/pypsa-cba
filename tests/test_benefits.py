from types import SimpleNamespace

import pandas as pd
import pytest

from pypsa_cba.benefits import BUNDLE, SUM, build_benefits
from pypsa_cba.config import EconomicConfig, Project
from pypsa_cba.welfare import WELFARE_COMPONENT_COLUMNS


def welfare():
    totals = {
        "reference": (100.0, 80.0),
        "without_existing": (90.0, 70.0),
        "with_candidate": (110.0, 75.0),
        "all_projects": (130.0, 100.0),
        "no_projects": (80.0, 60.0),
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


def study():
    return SimpleNamespace(
        projects=(
            Project("Existing", "toot", assets={"links": ("IC0",)}),
            Project(
                "Candidate",
                "pint",
                components={"links": ({"name": "IC1", "p_nom": 10},)},
            ),
        ),
        economics=EconomicConfig(),
        country_costs=pd.DataFrame({"country": ["DE", "GB"]}),
    )


def test_toot_pint_sum_and_bundle_benefit_signs():
    benefits, _ = build_benefits(study(), welfare())
    values = benefits.set_index(["scenario", "country"])["annual_benefit_eur"]
    assert values.loc["Existing", "DE"] == 10
    assert values.loc["Existing", "GB"] == 10
    assert values.loc["Candidate", "DE"] == 10
    assert values.loc["Candidate", "GB"] == -5
    assert values.loc[SUM, "DE"] == 20
    assert values.loc[SUM, "GB"] == 5
    assert values.loc[BUNDLE, "DE"] == 50
    assert values.loc[BUNDLE, "GB"] == 40


def test_missing_counterfactual_is_rejected():
    incomplete = welfare().query("scenario != 'all_projects'")
    with pytest.raises(ValueError, match="Missing welfare scenarios"):
        build_benefits(study(), incomplete)
