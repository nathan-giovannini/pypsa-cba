"""Snapshot-weighted market welfare decomposition by country."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pypsa

from pypsa_cba.config import WelfareConfig

WELFARE_COMPONENT_COLUMNS = [
    "producer_surplus",
    "storage_surplus",
    "consumer_surplus",
    "line_congestion_rent",
    "link_congestion_rent",
]


def bus_country_map(network: pypsa.Network, config: WelfareConfig) -> pd.Series:
    buses = network.buses
    column = config.country_column
    if column is not None and column in buses:
        countries = buses[column]
    elif "country" in buses:
        countries = buses["country"]
    elif config.bus_prefix_length is not None:
        countries = buses.index.to_series().str[: config.bus_prefix_length]
    else:
        raise ValueError("No bus country column found and no prefix length configured")
    if countries.isna().any():
        raise ValueError("Every bus must map to a non-empty country")
    countries = countries.astype(str).replace(config.country_aliases)
    if (countries.str.strip() == "").any():
        raise ValueError("Every bus must map to a non-empty country")
    return countries


def snapshot_weights(network: pypsa.Network) -> pd.Series:
    weights = network.snapshot_weightings["objective"].reindex(network.snapshots)
    if weights.isna().any() or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Snapshot objective weights must be finite and non-negative")
    return weights.astype(float)


def _weighted_sum(frame: pd.DataFrame, weights: pd.Series) -> pd.Series:
    return frame.mul(weights, axis=0).sum()


def _prices(network: pypsa.Network, buses: pd.Series, index: pd.Index) -> pd.DataFrame:
    prices = network.buses_t.marginal_price.loc[network.snapshots, buses.tolist()]
    prices.columns = index
    return prices


def _static_or_time_cost(
    network: pypsa.Network,
    component: str,
    assets: pd.DataFrame,
    snapshots: pd.Index,
) -> pd.DataFrame:
    static = assets["marginal_cost"] if "marginal_cost" in assets else pd.Series(0.0, index=assets.index)
    dynamic = getattr(getattr(network, f"{component}_t"), "marginal_cost", pd.DataFrame())
    if dynamic.empty:
        return pd.DataFrame(
            np.broadcast_to(static.to_numpy(dtype=float), (len(snapshots), len(assets))),
            index=snapshots,
            columns=assets.index,
        )
    dynamic = dynamic.reindex(index=snapshots, columns=assets.index)
    return dynamic.fillna(static)


def producer_surplus_by_country(
    network: pypsa.Network, bus_country: pd.Series, weights: pd.Series
) -> pd.Series:
    generators = network.generators
    if generators.empty:
        return pd.Series(dtype=float)
    dispatch = network.generators_t.p.reindex(
        index=network.snapshots, columns=generators.index
    ).fillna(0.0)
    prices = _prices(network, generators["bus"], generators.index)
    costs = _static_or_time_cost(network, "generators", generators, network.snapshots)
    surplus = _weighted_sum((prices - costs) * dispatch, weights)
    return surplus.groupby(generators["bus"].map(bus_country)).sum()


def storage_surplus_by_country(
    network: pypsa.Network, bus_country: pd.Series, weights: pd.Series
) -> pd.Series:
    storage = network.storage_units
    if storage.empty:
        return pd.Series(dtype=float)
    dispatch = network.storage_units_t.p.reindex(
        index=network.snapshots, columns=storage.index
    ).fillna(0.0)
    prices = _prices(network, storage["bus"], storage.index)
    costs = _static_or_time_cost(network, "storage_units", storage, network.snapshots)
    surplus = _weighted_sum(prices * dispatch - costs * dispatch.clip(lower=0), weights)
    return surplus.groupby(storage["bus"].map(bus_country)).sum()


def consumer_surplus_by_country(
    network: pypsa.Network,
    bus_country: pd.Series,
    weights: pd.Series,
    voll: float,
) -> pd.Series:
    loads = network.loads
    if loads.empty:
        return pd.Series(dtype=float)
    demand = network.loads_t.p_set.reindex(index=network.snapshots, columns=loads.index)
    if "p_set" in loads:
        demand = demand.fillna(loads["p_set"])
    demand = demand.fillna(0.0)
    prices = _prices(network, loads["bus"], loads.index)
    surplus = _weighted_sum((voll - prices) * demand, weights)
    return surplus.groupby(loads["bus"].map(bus_country)).sum()


def congestion_rent_by_country(
    network: pypsa.Network,
    bus_country: pd.Series,
    weights: pd.Series,
    rent_split: float,
) -> pd.Series:
    lines = network.lines
    if lines.empty:
        return pd.Series(dtype=float)
    flow = network.lines_t.p0.reindex(index=network.snapshots, columns=lines.index).fillna(0.0)
    end0 = lines["zone0"] if "zone0" in lines else lines["bus0"]
    end1 = lines["zone1"] if "zone1" in lines else lines["bus1"]
    price0 = _prices(network, end0, lines.index)
    price1 = _prices(network, end1, lines.index)
    rent = _weighted_sum((price1 - price0) * flow, weights)
    country0 = end0.map(bus_country)
    country1 = end1.map(bus_country)
    return pd.concat(
        [
            (rent * rent_split).groupby(country0).sum(),
            (rent * (1 - rent_split)).groupby(country1).sum(),
        ]
    ).groupby(level=0).sum()


def link_congestion_rent_by_country(
    network: pypsa.Network,
    bus_country: pd.Series,
    weights: pd.Series,
    rent_split: float,
) -> pd.Series:
    links = network.links
    if links.empty:
        return pd.Series(dtype=float)
    p0 = network.links_t.p0.reindex(index=network.snapshots, columns=links.index).fillna(0.0)
    p1 = network.links_t.p1.reindex(index=network.snapshots, columns=links.index).fillna(0.0)
    price0 = _prices(network, links["bus0"], links.index)
    price1 = _prices(network, links["bus1"], links.index)
    costs = _static_or_time_cost(network, "links", links, network.snapshots)
    rent = _weighted_sum(-(price0 * p0 + price1 * p1) - costs * p0, weights)
    country0 = links["bus0"].map(bus_country)
    country1 = links["bus1"].map(bus_country)
    return pd.concat(
        [
            (rent * rent_split).groupby(country0).sum(),
            (rent * (1 - rent_split)).groupby(country1).sum(),
        ]
    ).groupby(level=0).sum()


def welfare_by_country(
    network: pypsa.Network, config: WelfareConfig | None = None
) -> pd.DataFrame:
    """Return welfare components and their row-wise total, in EUR per study year."""

    config = config or WelfareConfig()
    countries = bus_country_map(network, config)
    weights = snapshot_weights(network)
    components = {
        "producer_surplus": producer_surplus_by_country(network, countries, weights),
        "storage_surplus": storage_surplus_by_country(network, countries, weights),
        "consumer_surplus": consumer_surplus_by_country(
            network, countries, weights, config.voll
        ),
        "line_congestion_rent": congestion_rent_by_country(
            network, countries, weights, config.rent_split
        ),
        "link_congestion_rent": link_congestion_rent_by_country(
            network, countries, weights, config.rent_split
        ),
    }
    frame = pd.DataFrame(components).reindex(columns=WELFARE_COMPONENT_COLUMNS).fillna(0.0)
    frame["total"] = frame.sum(axis=1)
    frame.index.name = "country"
    return frame.sort_index()
