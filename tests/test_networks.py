import pypsa
import pytest

from pypsa_cba.config import ConfigurationError, Project
from pypsa_cba.networks import (
    build_scenario_network,
    fix_expansion,
    scenario_definitions,
    validate_projects_against_network,
)


def network():
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.add("Bus", "DE1", country="DE")
    n.add("Bus", "GB1", country="GB")
    n.add(
        "Generator",
        "DE_GEN",
        bus="DE1",
        p_nom=100,
        p_nom_opt=90,
        p_nom_extendable=True,
    )
    n.add("Link", "EXISTING", bus0="DE1", bus1="GB1", p_nom=20, efficiency=1)
    return n


def projects():
    return (
        Project("Existing", "toot", assets={"links": ("EXISTING",)}),
        Project(
            "Candidate",
            "pint",
            components={
                "links": (
                    {"name": "NEW", "bus0": "DE1", "bus1": "GB1", "p_nom": 30},
                )
            },
        ),
    )


def test_fix_expansion_uses_optimized_capacity():
    n = fix_expansion(network())
    assert n.generators.loc["DE_GEN", "p_nom"] == 90
    assert not n.generators.loc["DE_GEN", "p_nom_extendable"]


def test_mixed_toot_pint_scenarios_have_explicit_extremes():
    n = fix_expansion(network())
    definitions = {item["scenario"]: item for item in scenario_definitions(projects())}
    assert set(definitions) == {
        "reference",
        "without_existing",
        "with_candidate",
        "all_projects",
        "no_projects",
    }
    assert set(build_scenario_network(n, projects(), definitions["reference"]).links.index) == {
        "EXISTING"
    }
    assert set(
        build_scenario_network(n, projects(), definitions["without_existing"]).links.index
    ) == set()
    assert set(build_scenario_network(n, projects(), definitions["with_candidate"]).links.index) == {
        "EXISTING",
        "NEW",
    }
    assert set(build_scenario_network(n, projects(), definitions["all_projects"]).links.index) == {
        "EXISTING",
        "NEW",
    }
    assert set(build_scenario_network(n, projects(), definitions["no_projects"]).links.index) == set()


def test_pint_asset_must_use_existing_bus():
    n = network()
    invalid = (
        Project(
            "Bad",
            "pint",
            components={
                "links": ({"name": "NEW", "bus0": "DE1", "bus1": "XX", "p_nom": 30},)
            },
        ),
    )
    with pytest.raises(ConfigurationError, match="unknown bus1"):
        validate_projects_against_network(n, invalid)


def test_toot_asset_cannot_belong_to_two_projects():
    n = network()
    duplicate = (
        Project("One", "toot", assets={"links": ("EXISTING",)}),
        Project("Two", "toot", assets={"links": ("EXISTING",)}),
    )
    with pytest.raises(ConfigurationError, match="multiple projects"):
        validate_projects_against_network(n, duplicate)
