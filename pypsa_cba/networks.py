"""Build deterministic TOOT, PINT, and bundle scenarios from a solved network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pypsa

from pypsa_cba.config import NOMINAL_ATTRIBUTE, ConfigurationError, Project

SINGULAR = {
    "links": "Link",
    "lines": "Line",
    "generators": "Generator",
    "storage_units": "StorageUnit",
    "transformers": "Transformer",
}
CAPACITY_COMPONENTS = {**NOMINAL_ATTRIBUTE, "stores": "e_nom"}


def fix_expansion(network: pypsa.Network) -> pypsa.Network:
    """Fix existing capacities to their optimized values and disable expansion."""

    for component, nominal in CAPACITY_COMPONENTS.items():
        assets = getattr(network, component)
        if assets.empty:
            continue
        optimized = f"{nominal}_opt"
        extendable = f"{nominal}_extendable"
        if optimized in assets:
            values = assets[optimized].where(assets[optimized].notna(), assets[nominal])
            assets[nominal] = values
        if extendable in assets:
            assets[extendable] = False
    return network


def scenario_definitions(projects: tuple[Project, ...]) -> list[dict[str, Any]]:
    """Return the explicit network operations required for every comparison."""

    definitions: list[dict[str, Any]] = [
        {"scenario": "reference", "operation": "reference", "project": "", "projects": ()}
    ]
    for project in projects:
        if project.kind == "toot":
            definitions.append(
                {
                    "scenario": f"without_{project.slug}",
                    "operation": "toot",
                    "project": project.name,
                    "projects": (project.name,),
                }
            )
        else:
            definitions.append(
                {
                    "scenario": f"with_{project.slug}",
                    "operation": "pint",
                    "project": project.name,
                    "projects": (project.name,),
                }
            )
    definitions.extend(
        [
            {
                "scenario": "all_projects",
                "operation": "all",
                "project": "",
                "projects": tuple(p.name for p in projects if p.kind == "pint"),
            },
            {
                "scenario": "no_projects",
                "operation": "none",
                "project": "",
                "projects": tuple(p.name for p in projects if p.kind == "toot"),
            },
        ]
    )
    return definitions


def scenario_manifest(projects: tuple[Project, ...]) -> pd.DataFrame:
    rows = []
    for definition in scenario_definitions(projects):
        rows.append(
            {
                "scenario": definition["scenario"],
                "operation": definition["operation"],
                "project": definition["project"],
                "affected_projects": ";".join(definition["projects"]),
            }
        )
    return pd.DataFrame(rows)


def validate_projects_against_network(
    network: pypsa.Network, projects: tuple[Project, ...]
) -> None:
    """Check asset existence, PINT buses, and cross-project name collisions."""

    toot_seen: set[tuple[str, str]] = set()
    pint_seen: set[tuple[str, str]] = set()
    for project in projects:
        for component, names in project.assets.items():
            existing = set(getattr(network, component).index)
            missing = set(names) - existing
            if missing:
                raise ConfigurationError(
                    f"TOOT project {project.name} has missing {component}: {sorted(missing)}"
                )
            duplicates = toot_seen.intersection((component, name) for name in names)
            if duplicates:
                raise ConfigurationError(f"TOOT assets belong to multiple projects: {duplicates}")
            toot_seen.update((component, name) for name in names)
        for component, records in project.components.items():
            existing = set(getattr(network, component).index)
            for record in records:
                key = (component, record["name"])
                if key in pint_seen or record["name"] in existing:
                    raise ConfigurationError(f"Duplicate or existing PINT asset: {key}")
                pint_seen.add(key)
                buses = (
                    ("bus0", "bus1")
                    if component in {"links", "lines", "transformers"}
                    else ("bus",)
                )
                for bus_key in buses:
                    bus = record.get(bus_key)
                    if not isinstance(bus, str) or bus not in network.buses.index:
                        raise ConfigurationError(
                            f"PINT asset {record['name']} has unknown {bus_key}: {bus!r}"
                        )
    overlap = toot_seen & pint_seen
    if overlap:
        raise ConfigurationError(f"Assets cannot be both TOOT and PINT: {sorted(overlap)}")


def build_scenario_network(
    reference: pypsa.Network,
    projects: tuple[Project, ...],
    definition: dict[str, Any],
) -> pypsa.Network:
    """Copy a fixed-capacity reference and apply one scenario definition."""

    validate_projects_against_network(reference, projects)
    network = reference.copy()
    by_name = {project.name: project for project in projects}
    operation = definition["operation"]
    selected = [by_name[name] for name in definition["projects"]]
    if operation in {"toot", "none"}:
        for project in selected:
            for component, names in project.assets.items():
                network.remove(SINGULAR[component], list(names))
    elif operation in {"pint", "all"}:
        for project in selected:
            for component, records in project.components.items():
                for record in records:
                    attributes = dict(record)
                    name = attributes.pop("name")
                    nominal = NOMINAL_ATTRIBUTE[component]
                    attributes[f"{nominal}_extendable"] = False
                    network.add(SINGULAR[component], name, **attributes)
    elif operation != "reference":
        raise ConfigurationError(f"Unknown scenario operation: {operation}")
    return network


def prepare_reference(source: str | Path, output: str | Path) -> None:
    network = pypsa.Network(str(source))
    fix_expansion(network)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    network.export_to_netcdf(str(output))


def derive_scenario(
    reference_path: str | Path,
    projects: tuple[Project, ...],
    definition: dict[str, Any],
    output: str | Path,
) -> None:
    reference = pypsa.Network(str(reference_path))
    network = build_scenario_network(reference, projects, definition)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    network.export_to_netcdf(str(output))
