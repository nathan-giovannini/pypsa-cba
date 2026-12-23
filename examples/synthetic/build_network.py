"""Build the tiny three-country network used by the example and integration test."""

from pathlib import Path

import pypsa


def build_network(output: Path) -> None:
    network = pypsa.Network()
    network.set_snapshots([0, 1, 2])
    network.snapshot_weightings.loc[:, "objective"] = [1.0, 2.0, 1.0]
    for bus, country in (("DE1", "DE"), ("GB1", "GB"), ("FR1", "FR")):
        network.add("Bus", bus, country=country)

    network.add("Load", "DE_LOAD", bus="DE1", p_set=[80.0, 100.0, 120.0])
    network.add("Load", "GB_LOAD", bus="GB1", p_set=[70.0, 90.0, 110.0])
    network.add("Load", "FR_LOAD", bus="FR1", p_set=[40.0, 50.0, 60.0])
    network.add("Generator", "DE_CHEAP", bus="DE1", p_nom=100, marginal_cost=10)
    network.add("Generator", "DE_EXPENSIVE", bus="DE1", p_nom=150, marginal_cost=60)
    network.add("Generator", "GB_CHEAP", bus="GB1", p_nom=30, marginal_cost=25)
    network.add("Generator", "GB_EXPENSIVE", bus="GB1", p_nom=150, marginal_cost=50)
    network.add("Generator", "FR_GEN", bus="FR1", p_nom=100, marginal_cost=35)
    network.add("Line", "GB_FR_AC", bus0="GB1", bus1="FR1", s_nom=30, x=0.1)
    network.add(
        "Link",
        "EXISTING_IC",
        bus0="DE1",
        bus1="GB1",
        p_nom=20,
        efficiency=0.98,
    )

    for component, nominal in (
        (network.generators, "p_nom"),
        (network.lines, "s_nom"),
        (network.links, "p_nom"),
    ):
        component[f"{nominal}_opt"] = component[nominal]
        component[f"{nominal}_extendable"] = False
    output.parent.mkdir(parents=True, exist_ok=True)
    network.export_to_netcdf(str(output))


if __name__ == "__main__":
    build_network(Path(__file__).with_name("network.nc"))
