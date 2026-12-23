from pathlib import Path

import pytest
import yaml

from pypsa_cba.config import ConfigurationError, load_study


def write_study(tmp_path: Path, cases=None) -> Path:
    (tmp_path / "network.nc").touch()
    (tmp_path / "project_costs.csv").write_text(
        "project,capex_meur,opex_meur_per_year\nExisting,100,2\nCandidate,200,3\n",
        encoding="utf-8",
    )
    (tmp_path / "country_costs.csv").write_text(
        "project,country,share,is_host\n"
        "Existing,DE,1,true\n"
        "Candidate,DE,0.5,true\n"
        "Candidate,GB,0.5,false\n",
        encoding="utf-8",
    )
    data = {
        "study": "test",
        "network": "network.nc",
        "project_costs": "project_costs.csv",
        "country_costs": "country_costs.csv",
        "compensation": {"cases": cases if cases is not None else ["1a", "2c"]},
        "projects": [
            {"name": "Existing", "type": "toot", "assets": {"links": ["IC0"]}},
            {
                "name": "Candidate",
                "type": "pint",
                "components": {
                    "links": [
                        {"name": "IC1", "bus0": "DE1", "bus1": "GB1", "p_nom": 100}
                    ]
                },
            },
        ],
    }
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_study_resolves_paths_and_selects_cases(tmp_path):
    study = load_study(write_study(tmp_path))
    assert study.network == tmp_path / "network.nc"
    assert study.results_dir == tmp_path / "results"
    assert study.compensation.cases == ("1a", "2c")
    assert study.solver.name == "gurobi"
    assert [project.slug for project in study.projects] == ["existing", "candidate"]


def test_unknown_compensation_case_is_rejected(tmp_path):
    with pytest.raises(ConfigurationError, match="Unknown compensation cases"):
        load_study(write_study(tmp_path, cases=["1a", "3a"]))


def test_empty_compensation_selection_is_rejected(tmp_path):
    with pytest.raises(ConfigurationError, match="at least one case"):
        load_study(write_study(tmp_path, cases=[]))


def test_cost_projects_must_match_yaml(tmp_path):
    path = write_study(tmp_path)
    (tmp_path / "project_costs.csv").write_text(
        "project,capex_meur,opex_meur_per_year\nExisting,100,2\nOther,200,3\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="projects do not match"):
        load_study(path)


def test_country_shares_must_sum_to_one(tmp_path):
    path = write_study(tmp_path)
    (tmp_path / "country_costs.csv").write_text(
        "project,country,share,is_host\n"
        "Existing,DE,0.8,true\n"
        "Candidate,DE,0.5,true\n"
        "Candidate,GB,0.5,false\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="must sum to one"):
        load_study(path)


def test_pint_assets_must_have_fixed_positive_capacity(tmp_path):
    path = write_study(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["projects"][1]["components"]["links"][0]["p_nom_extendable"] = True
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="fixed capacities"):
        load_study(path)
