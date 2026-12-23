"""Configuration models and validation for a deterministic CBA study."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

COMPONENTS = ("links", "lines", "generators", "storage_units", "transformers")
CASES = ("1a", "1b", "1c", "2a", "2b", "2c")
NOMINAL_ATTRIBUTE = {
    "links": "p_nom",
    "lines": "s_nom",
    "generators": "p_nom",
    "storage_units": "p_nom",
    "transformers": "s_nom",
}


class ConfigurationError(ValueError):
    """Raised when study inputs are inconsistent or invalid."""


@dataclass(frozen=True)
class SolverConfig:
    name: str = "gurobi"
    threads: int = 1
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EconomicConfig:
    base_year: int = 2024
    study_year: int = 2040
    start_year: int = 2035
    lifespan_years: int = 25
    discount_rate: float = 0.04


@dataclass(frozen=True)
class WelfareConfig:
    voll: float = 3000.0
    country_column: str | None = "country"
    bus_prefix_length: int | None = 2
    country_aliases: dict[str, str] = field(default_factory=dict)
    rent_split: float = 0.5


@dataclass(frozen=True)
class CompensationConfig:
    cases: tuple[str, ...] = CASES
    benefit_threshold: float = 0.10
    north_sea: tuple[str, ...] = ("DE", "DK", "NL", "BE", "GB", "FR")


@dataclass(frozen=True)
class Project:
    name: str
    kind: str
    assets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    components: dict[str, tuple[dict[str, Any], ...]] = field(default_factory=dict)

    @property
    def slug(self) -> str:
        return slugify(self.name)


@dataclass(frozen=True)
class StudyConfig:
    config_path: Path
    name: str
    network: Path
    results_dir: Path
    project_costs_path: Path
    country_costs_path: Path
    projects: tuple[Project, ...]
    project_costs: pd.DataFrame
    country_costs: pd.DataFrame
    solver: SolverConfig
    economics: EconomicConfig
    welfare: WelfareConfig
    compensation: CompensationConfig

    def project(self, name: str) -> Project:
        for project in self.projects:
            if project.name == name:
                return project
        raise KeyError(f"Unknown project: {name}")


def slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_").lower()
    if not slug:
        raise ConfigurationError(f"Project name has no usable identifier: {name!r}")
    return slug


def _mapping(value: Any, section: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigurationError(f"{section} must be a mapping")
    return value


def _known_keys(data: dict[str, Any], allowed: set[str], section: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ConfigurationError(f"Unknown keys in {section}: {sorted(unknown)}")


def _string_list(value: Any, section: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ConfigurationError(f"{section} must be a list of non-empty strings")
    return tuple(value)


def _path(root: Path, value: Any, section: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{section} must be a non-empty path")
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _solver(raw: dict[str, Any]) -> SolverConfig:
    data = _mapping(raw.get("solver"), "solver")
    _known_keys(data, {"name", "threads", "options"}, "solver")
    name = data.get("name", "gurobi")
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("solver.name must be a non-empty string")
    threads = data.get("threads", 1)
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ConfigurationError("solver.threads must be a positive integer")
    options = _mapping(data.get("options"), "solver.options")
    return SolverConfig(name=name, threads=threads, options=options)


def _economics(raw: dict[str, Any]) -> EconomicConfig:
    data = _mapping(raw.get("economics"), "economics")
    allowed = {"base_year", "study_year", "start_year", "lifespan_years", "discount_rate"}
    _known_keys(data, allowed, "economics")
    config = EconomicConfig(**data)
    for key in ("base_year", "study_year", "start_year", "lifespan_years"):
        value = getattr(config, key)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ConfigurationError(f"economics.{key} must be an integer")
    if config.lifespan_years < 1:
        raise ConfigurationError("economics.lifespan_years must be positive")
    if not isinstance(config.discount_rate, (int, float)) or isinstance(
        config.discount_rate, bool
    ):
        raise ConfigurationError("economics.discount_rate must be numeric")
    if not math.isfinite(config.discount_rate) or not 0 <= config.discount_rate < 1:
        raise ConfigurationError("economics.discount_rate must be in [0, 1)")
    if not config.base_year <= config.start_year <= config.study_year:
        raise ConfigurationError("Expected economics base_year <= start_year <= study_year")
    return config


def _welfare(raw: dict[str, Any]) -> WelfareConfig:
    data = _mapping(raw.get("welfare"), "welfare")
    allowed = {
        "voll",
        "country_column",
        "bus_prefix_length",
        "country_aliases",
        "rent_split",
    }
    _known_keys(data, allowed, "welfare")
    config = WelfareConfig(**data)
    if not isinstance(config.voll, (int, float)) or not math.isfinite(config.voll):
        raise ConfigurationError("welfare.voll must be finite and numeric")
    if config.voll < 0:
        raise ConfigurationError("welfare.voll cannot be negative")
    if config.country_column is not None and not isinstance(config.country_column, str):
        raise ConfigurationError("welfare.country_column must be a string or null")
    if config.bus_prefix_length is not None and (
        not isinstance(config.bus_prefix_length, int)
        or isinstance(config.bus_prefix_length, bool)
        or config.bus_prefix_length < 1
    ):
        raise ConfigurationError("welfare.bus_prefix_length must be a positive integer or null")
    if config.country_column is None and config.bus_prefix_length is None:
        raise ConfigurationError("Configure a country column or bus prefix length")
    if not isinstance(config.country_aliases, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in config.country_aliases.items()
    ):
        raise ConfigurationError("welfare.country_aliases must map strings to strings")
    if not isinstance(config.rent_split, (int, float)) or not math.isfinite(config.rent_split):
        raise ConfigurationError("welfare.rent_split must be finite and numeric")
    if not 0 <= config.rent_split <= 1:
        raise ConfigurationError("welfare.rent_split must be in [0, 1]")
    return config


def _compensation(raw: dict[str, Any]) -> CompensationConfig:
    data = _mapping(raw.get("compensation"), "compensation")
    _known_keys(data, {"cases", "benefit_threshold", "north_sea"}, "compensation")
    cases = _string_list(data.get("cases", list(CASES)), "compensation.cases")
    if not cases:
        raise ConfigurationError("compensation.cases must select at least one case")
    if len(set(cases)) != len(cases):
        raise ConfigurationError("compensation.cases cannot contain duplicates")
    unknown = set(cases) - set(CASES)
    if unknown:
        raise ConfigurationError(f"Unknown compensation cases: {sorted(unknown)}")
    threshold = data.get("benefit_threshold", 0.10)
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ConfigurationError("compensation.benefit_threshold must be finite and numeric")
    if not 0 <= threshold <= 1:
        raise ConfigurationError("compensation.benefit_threshold must be in [0, 1]")
    north_sea = _string_list(
        data.get("north_sea", ["DE", "DK", "NL", "BE", "GB", "FR"]),
        "compensation.north_sea",
    )
    return CompensationConfig(cases, threshold, north_sea)


def _projects(raw: dict[str, Any]) -> tuple[Project, ...]:
    records = raw.get("projects")
    if not isinstance(records, list) or not records:
        raise ConfigurationError("projects must be a non-empty list")
    projects: list[Project] = []
    for index, record in enumerate(records):
        section = f"projects[{index}]"
        data = _mapping(record, section)
        _known_keys(data, {"name", "type", "assets", "components"}, section)
        name = data.get("name")
        kind = data.get("type")
        if not isinstance(name, str) or not name.strip():
            raise ConfigurationError(f"{section}.name must be a non-empty string")
        if kind not in {"toot", "pint"}:
            raise ConfigurationError(f"{section}.type must be 'toot' or 'pint'")
        assets_raw = _mapping(data.get("assets"), f"{section}.assets")
        components_raw = _mapping(data.get("components"), f"{section}.components")
        _known_keys(assets_raw, set(COMPONENTS), f"{section}.assets")
        _known_keys(components_raw, set(COMPONENTS), f"{section}.components")
        assets: dict[str, tuple[str, ...]] = {}
        components: dict[str, tuple[dict[str, Any], ...]] = {}
        if kind == "toot":
            if components_raw:
                raise ConfigurationError(f"{section}: TOOT uses assets, not components")
            for component, names in assets_raw.items():
                assets[component] = _string_list(names, f"{section}.assets.{component}")
            if not any(assets.values()):
                raise ConfigurationError(f"{section}: TOOT requires at least one asset")
        else:
            if assets_raw:
                raise ConfigurationError(f"{section}: PINT uses components, not assets")
            for component, items in components_raw.items():
                if not isinstance(items, list) or not items:
                    raise ConfigurationError(f"{section}.components.{component} must be a list")
                parsed: list[dict[str, Any]] = []
                for item in items:
                    if (
                        not isinstance(item, dict)
                        or not isinstance(item.get("name"), str)
                        or not item["name"].strip()
                    ):
                        raise ConfigurationError(
                            f"{section}.components.{component} records need a name"
                        )
                    nominal = NOMINAL_ATTRIBUTE[component]
                    capacity = item.get(nominal)
                    if not isinstance(capacity, (int, float)) or not math.isfinite(capacity):
                        raise ConfigurationError(
                            f"PINT {item['name']} requires finite numeric {nominal}"
                        )
                    if capacity <= 0:
                        raise ConfigurationError(f"PINT {item['name']} capacity must be positive")
                    extendable = item.get(f"{nominal}_extendable", False)
                    if extendable:
                        raise ConfigurationError("PINT assets must use fixed capacities")
                    parsed.append(dict(item))
                components[component] = tuple(parsed)
            if not components:
                raise ConfigurationError(f"{section}: PINT requires at least one component")
        projects.append(Project(name=name, kind=kind, assets=assets, components=components))
    names = [project.name for project in projects]
    slugs = [project.slug for project in projects]
    if len(set(names)) != len(names):
        raise ConfigurationError("Project names must be unique")
    if len(set(slugs)) != len(slugs):
        raise ConfigurationError("Project names must have unique filesystem-safe slugs")
    return tuple(projects)


def _boolean(value: Any, section: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in {"true", "yes", "1"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "no", "0"}:
        return False
    raise ConfigurationError(f"{section} must be true or false, got {value!r}")


def _read_costs(
    project_path: Path, country_path: Path, projects: tuple[Project, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not project_path.is_file():
        raise ConfigurationError(f"Project cost CSV not found: {project_path}")
    if not country_path.is_file():
        raise ConfigurationError(f"Country cost CSV not found: {country_path}")
    project_costs = pd.read_csv(project_path)
    country_costs = pd.read_csv(country_path)
    required_projects = {"project", "capex_meur", "opex_meur_per_year"}
    required_countries = {"project", "country", "share", "is_host"}
    if missing := required_projects - set(project_costs.columns):
        raise ConfigurationError(f"Missing project cost columns: {sorted(missing)}")
    if missing := required_countries - set(country_costs.columns):
        raise ConfigurationError(f"Missing country cost columns: {sorted(missing)}")
    for frame, label in ((project_costs, "project costs"), (country_costs, "country costs")):
        if not frame["project"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ConfigurationError(f"{label} contains an empty or non-string project name")
    if project_costs["project"].duplicated().any():
        raise ConfigurationError("project_costs.csv must contain one row per project")
    if country_costs[["project", "country"]].duplicated().any():
        raise ConfigurationError("country_costs.csv project-country rows must be unique")
    if not country_costs["country"].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    ).all():
        raise ConfigurationError("country_costs.csv contains an empty or non-string country")
    expected = {project.name for project in projects}
    for label, values in (
        ("project costs", set(project_costs["project"].dropna())),
        ("country costs", set(country_costs["project"].dropna())),
    ):
        if values != expected:
            raise ConfigurationError(
                f"{label} projects do not match YAML; missing={sorted(expected - values)}, "
                f"extra={sorted(values - expected)}"
            )
    for column in ("capex_meur", "opex_meur_per_year"):
        project_costs[column] = pd.to_numeric(project_costs[column], errors="raise")
        values = project_costs[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ConfigurationError(f"{column} values must be finite and non-negative")
    if ((project_costs["capex_meur"] + project_costs["opex_meur_per_year"]) <= 0).any():
        raise ConfigurationError("Every project must have a positive CAPEX or OPEX")
    country_costs["share"] = pd.to_numeric(country_costs["share"], errors="raise")
    shares = country_costs["share"].to_numpy(dtype=float)
    if not np.isfinite(shares).all() or ((shares < 0) | (shares > 1)).any():
        raise ConfigurationError("Country cost shares must be finite and in [0, 1]")
    country_costs["is_host"] = [
        _boolean(value, f"is_host for {row.project}/{row.country}")
        for value, row in zip(country_costs["is_host"], country_costs.itertuples(), strict=True)
    ]
    for project, group in country_costs.groupby("project"):
        if not math.isclose(group["share"].sum(), 1.0, abs_tol=1e-9):
            raise ConfigurationError(f"Country shares for {project} must sum to one")
        if not group["is_host"].any():
            raise ConfigurationError(f"Project {project} must have at least one host")
        if group["country"].isna().any() or (group["country"].astype(str).str.strip() == "").any():
            raise ConfigurationError(f"Project {project} has an empty country")
    return project_costs, country_costs


def load_study(path: str | Path) -> StudyConfig:
    """Load a study YAML and its cost CSVs, resolving paths relative to the YAML."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigurationError(f"Study configuration not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw = _mapping(raw, "study")
    _known_keys(
        raw,
        {
            "study",
            "network",
            "results_dir",
            "project_costs",
            "country_costs",
            "solver",
            "economics",
            "welfare",
            "compensation",
            "projects",
        },
        "study",
    )
    root = config_path.parent
    network = _path(root, raw.get("network"), "network")
    if not network.is_file():
        raise ConfigurationError(f"Reference network not found: {network}")
    projects = _projects(raw)
    name = raw.get("study", config_path.stem)
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("study must be a non-empty string")
    project_cost_path = _path(root, raw.get("project_costs"), "project_costs")
    country_cost_path = _path(root, raw.get("country_costs"), "country_costs")
    project_costs, country_costs = _read_costs(project_cost_path, country_cost_path, projects)
    return StudyConfig(
        config_path=config_path,
        name=name,
        network=network,
        results_dir=_path(root, raw.get("results_dir", "results"), "results_dir"),
        project_costs_path=project_cost_path,
        country_costs_path=country_cost_path,
        projects=projects,
        project_costs=project_costs,
        country_costs=country_costs,
        solver=_solver(raw),
        economics=_economics(raw),
        welfare=_welfare(raw),
        compensation=_compensation(raw),
    )
