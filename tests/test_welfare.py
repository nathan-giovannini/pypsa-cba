import pypsa
import pytest

from pypsa_cba.config import WelfareConfig
from pypsa_cba.welfare import welfare_by_country


def solved_network():
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.snapshot_weightings.loc[:, "objective"] = [2.0, 3.0]
    n.add("Bus", "A", country="OBZ_DE")
    n.add("Bus", "B", country="GB")
    n.add("Generator", "G", bus="A", p_nom=100, marginal_cost=5)
    n.add("Load", "D", bus="A", p_set=[4.0, 6.0])
    n.add("StorageUnit", "S", bus="B", p_nom=10, max_hours=2, marginal_cost=10)
    n.add("Line", "AC", bus0="A", bus1="B", s_nom=100, x=0.1)
    n.add("Link", "DC", bus0="A", bus1="B", p_nom=100, efficiency=0.9, marginal_cost=2)
    n.buses_t.marginal_price.loc[:, "A"] = [100.0, 200.0]
    n.buses_t.marginal_price.loc[:, "B"] = [150.0, 250.0]
    n.generators_t.p.loc[:, "G"] = [10.0, 20.0]
    n.storage_units_t.p.loc[:, "S"] = [2.0, -3.0]
    n.lines_t.p0.loc[:, "AC"] = [4.0, 5.0]
    n.links_t.p0.loc[:, "DC"] = [3.0, 4.0]
    n.links_t.p1.loc[:, "DC"] = [-2.7, -3.6]
    return n


def test_all_welfare_components_use_snapshot_objective_weights():
    n = solved_network()
    result = welfare_by_country(
        n, WelfareConfig(country_aliases={"OBZ_DE": "DE"}, rent_split=0.5)
    )
    assert result.loc["DE", "producer_surplus"] == pytest.approx(13_600)
    assert result.loc["GB", "storage_surplus"] == pytest.approx(-1_690)
    assert result.loc["DE", "consumer_surplus"] == pytest.approx(73_600)
    assert result.loc["DE", "line_congestion_rent"] == pytest.approx(575)
    assert result.loc["GB", "line_congestion_rent"] == pytest.approx(575)
    assert result.loc["DE", "link_congestion_rent"] == pytest.approx(237)
    assert result.loc["GB", "link_congestion_rent"] == pytest.approx(237)
    assert result.loc["DE", "total"] == pytest.approx(88_012)
    assert result.loc["GB", "total"] == pytest.approx(-878)


def test_static_loads_are_retained_alongside_time_varying_loads():
    n = solved_network()
    n.add("Load", "STATIC", bus="B", p_set=7.0)
    result = welfare_by_country(n, WelfareConfig(country_aliases={"OBZ_DE": "DE"}))
    assert result.loc["GB", "consumer_surplus"] == pytest.approx(97_650)


def test_congestion_rent_split_is_configurable():
    result = welfare_by_country(
        solved_network(), WelfareConfig(country_aliases={"OBZ_DE": "DE"}, rent_split=0.25)
    )
    assert result.loc["DE", "line_congestion_rent"] == pytest.approx(287.5)
    assert result.loc["GB", "line_congestion_rent"] == pytest.approx(862.5)
    assert result.loc["DE", "link_congestion_rent"] == pytest.approx(118.5)
    assert result.loc["GB", "link_congestion_rent"] == pytest.approx(355.5)
