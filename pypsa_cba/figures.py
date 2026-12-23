"""Deterministic publication figures for mixed TOOT/PINT cost-benefit analysis."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from pypsa_cba.config import EconomicConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MEUR = 1_000_000.0
DPI = 160
CASE_ORDER = ("1a", "1b", "1c", "2a", "2b", "2c")
BLUE = "#2878b5"
ORANGE = "#d1495b"
GREEN = "#2a9d8f"
RED = "#c44e52"
PURPLE = "#7a5195"
GRAY = "#6c757d"


@contextmanager
def _close_on_exit(fig: Figure) -> Iterator[Figure]:
    try:
        yield fig
    finally:
        plt.close(fig)


def _save_figure(fig: Figure, output_dir: Path, filename: str) -> Path:
    path = output_dir / filename
    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
        metadata={"Software": "pypsa-cba"},
    )
    return path


def _case_key(case: str) -> tuple[int, int | str, str]:
    if case in CASE_ORDER:
        return (0, CASE_ORDER.index(case), case)
    return (1, case.casefold(), case)


def _scenario_key(scenario: str) -> tuple[int, str, str]:
    special = {"Sum of projects": 1, "Bundle": 2}
    return (special.get(scenario, 0), scenario.casefold(), scenario)


def _sorted_labels(values: pd.Series, *, scenarios: bool = False) -> list[str]:
    labels = {str(value) for value in values.dropna().unique()}
    key = _scenario_key if scenarios else lambda value: (value.casefold(), value)
    return sorted(labels, key=key)


def _style_axis(ax: Axes) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.7, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def _blank_panel(ax: Axes, title: str, message: str) -> None:
    ax.set_title(title)
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)


def _category_ticks(ax: Axes, labels: list[str]) -> None:
    positions = np.arange(len(labels))
    ax.set_xticks(positions, labels=labels, rotation=40, ha="right", rotation_mode="anchor")


def _plot_gross_welfare(
    project_summary: pd.DataFrame,
    value_column: str,
    title: str,
    ylabel: str,
    filename: str,
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    with _close_on_exit(fig):
        if project_summary.empty:
            _blank_panel(ax, title, "No project summary data available.")
        else:
            scenarios = _sorted_labels(project_summary["scenario"], scenarios=True)
            values_by_scenario = project_summary.groupby("scenario", sort=False)[
                value_column
            ].sum()
            values = np.array(
                [values_by_scenario.get(scenario, np.nan) / MEUR for scenario in scenarios]
            )
            colors = [BLUE if value >= 0 else ORANGE for value in values]
            ax.bar(np.arange(len(scenarios)), values, color=colors, width=0.7)
            _category_ticks(ax, scenarios)
            ax.set_xlabel("Scenario")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.axhline(0, color="black", linewidth=0.8)
            _style_axis(ax)
        return _save_figure(fig, output_dir, filename)


def _plot_net_benefit(project_summary: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    with _close_on_exit(fig):
        title = "Gross benefit, cost and net benefit by scenario"
        if project_summary.empty:
            _blank_panel(ax, title, "No project summary data available.")
        else:
            scenarios = _sorted_labels(project_summary["scenario"], scenarios=True)
            columns = ["benefit_npv_eur", "cost_npv_eur", "net_benefit_npv_eur"]
            grouped = project_summary.groupby("scenario", sort=False)[columns].sum()
            gross = np.array([grouped["benefit_npv_eur"].get(s, np.nan) for s in scenarios])
            cost = np.array([grouped["cost_npv_eur"].get(s, np.nan) for s in scenarios])
            net = np.array([grouped["net_benefit_npv_eur"].get(s, np.nan) for s in scenarios])
            gross, cost, net = gross / MEUR, -cost / MEUR, net / MEUR
            positions = np.arange(len(scenarios))
            width = 0.26
            ax.bar(positions - width, gross, width, label="Gross benefit", color=BLUE)
            ax.bar(positions, cost, width, label="Cost (shown negative)", color=ORANGE)
            net_colors = [GREEN if value >= 0 else RED for value in net]
            ax.bar(positions + width, net, width, label="Net benefit", color=net_colors)
            _category_ticks(ax, scenarios)
            ax.set_xlabel("Scenario")
            ax.set_ylabel("NPV (MEUR)")
            ax.set_title(title)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.legend(frameon=False, ncol=3)
            _style_axis(ax)
        return _save_figure(fig, output_dir, "net_benefit_npv.png")


def _plot_transfer_volumes(transfer_volumes: pd.DataFrame, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    with _close_on_exit(fig):
        title = "Transfer volumes, payments and unfunded amounts"
        if transfer_volumes.empty:
            _blank_panel(ax, title, "No transfer volume data available.")
        else:
            columns = ["volume_npv_eur", "payments_npv_eur", "unfunded_npv_eur"]
            grouped = transfer_volumes.groupby(["case", "scenario"], sort=False)[columns].sum()
            keys = sorted(
                grouped.index,
                key=lambda key: (_case_key(str(key[0])), _scenario_key(str(key[1]))),
            )
            labels = [f"{case}: {scenario}" for case, scenario in keys]
            values = np.array(
                [[grouped.loc[key, column] for column in columns] for key in keys], dtype=float
            ) / MEUR
            positions = np.arange(len(keys))
            width = 0.26
            for index, (label, color) in enumerate(
                zip(
                    ("Receiver volume", "Payments", "Unfunded"),
                    (BLUE, GREEN, ORANGE),
                    strict=True,
                )
            ):
                ax.bar(
                    positions + (index - 1) * width,
                    values[:, index],
                    width,
                    label=label,
                    color=color,
                )
            _category_ticks(ax, labels)
            ax.set_xlabel("Compensation case and scenario")
            ax.set_ylabel("NPV magnitude (MEUR)")
            ax.set_title(title)
            ax.legend(frameon=False, ncol=3)
            _style_axis(ax)
        return _save_figure(fig, output_dir, "transfer_volumes.png")


def _country_benefits(
    case_data: pd.DataFrame, project_benefits: pd.DataFrame
) -> pd.DataFrame:
    data = case_data.copy()
    if project_benefits.empty:
        data["gross_benefit_npv_eur"] = data["benefit_npv_eur"]
        return data
    benefits = project_benefits.groupby(["scenario", "country"], sort=False)[
        "benefit_npv_eur"
    ].sum()
    lookup = benefits.rename("gross_benefit_npv_eur").reset_index()
    data = data.merge(lookup, on=["scenario", "country"], how="left", validate="many_to_one")
    data["gross_benefit_npv_eur"] = data["gross_benefit_npv_eur"].fillna(
        data["benefit_npv_eur"]
    )
    return data


def _plot_country_positions(
    case_data: pd.DataFrame,
    project_benefits: pd.DataFrame,
    case: str,
    output_dir: Path,
) -> Path:
    width = max(10, min(20, 0.65 * len(case_data) + 5))
    fig, axes = plt.subplots(2, 1, figsize=(width, 10), sharex=True, layout="constrained")
    with _close_on_exit(fig):
        if case_data.empty:
            _blank_panel(axes[0], f"Case {case}: country positions", "No country data available.")
            axes[1].axis("off")
        else:
            data = _country_benefits(case_data, project_benefits)
            scenarios = _sorted_labels(data["scenario"], scenarios=True)
            scenario_rank = {scenario: rank for rank, scenario in enumerate(scenarios)}
            data = data.assign(_rank=data["scenario"].map(scenario_rank)).sort_values(
                ["_rank", "country"]
            )
            labels = [
                f"{scenario}\n{country}"
                for scenario, country in zip(
                    data["scenario"], data["country"], strict=True
                )
            ]
            positions = np.arange(len(data))
            bar_width = 0.26
            gross = data["gross_benefit_npv_eur"].to_numpy(dtype=float) / MEUR
            cost = -data["cost_npv_eur"].to_numpy(dtype=float) / MEUR
            net_before = gross + cost
            compensation_values = data["compensation_npv_eur"].to_numpy(dtype=float) / MEUR
            final_net = data["net_position_npv_eur"].to_numpy(dtype=float) / MEUR

            axes[0].bar(
                positions - bar_width, gross, bar_width, label="Gross benefit", color=BLUE
            )
            axes[0].bar(
                positions, cost, bar_width, label="Cost (shown negative)", color=ORANGE
            )
            axes[0].bar(
                positions + bar_width,
                net_before,
                bar_width,
                label="Net before compensation",
                color=PURPLE,
            )
            axes[0].set_title(f"Case {case}: country positions before compensation")
            axes[0].set_ylabel("NPV (MEUR)")
            axes[0].legend(frameon=False, ncol=3)

            axes[1].bar(
                positions - bar_width / 2,
                compensation_values,
                bar_width,
                label="Compensation (receipts + / payments −)",
                color=[GREEN if value >= 0 else RED for value in compensation_values],
            )
            axes[1].bar(
                positions + bar_width / 2,
                final_net,
                bar_width,
                label="Final net position",
                color=BLUE,
            )
            axes[1].set_title("Signed compensation and final net position")
            axes[1].set_ylabel("NPV (MEUR)")
            axes[1].set_xlabel("Scenario and country")
            axes[1].legend(frameon=False, ncol=2)
            _category_ticks(axes[1], labels)
            for ax in axes:
                ax.axhline(0, color="black", linewidth=0.8)
                _style_axis(ax)
        return _save_figure(fig, output_dir, f"country_positions_{case}.png")


def _plot_sum_vs_bundle(case_data: pd.DataFrame, case: str, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
    with _close_on_exit(fig):
        title = f"Case {case}: country net positions — sum vs bundle"
        scenarios = ["Sum of projects", "Bundle"]
        selected = case_data[case_data["scenario"].isin(scenarios)]
        if selected.empty:
            _blank_panel(ax, title, "No sum-of-projects or bundle positions available.")
        else:
            matrix = selected.pivot_table(
                index="country",
                columns="scenario",
                values="net_position_npv_eur",
                aggfunc="sum",
            ).reindex(columns=scenarios)
            matrix = matrix.sort_index()
            positions = np.arange(len(matrix.index))
            width = 0.36
            for index, (scenario, color) in enumerate(
                zip(scenarios, (PURPLE, BLUE), strict=True)
            ):
                values = matrix[scenario].to_numpy(dtype=float) / MEUR
                ax.bar(
                    positions + (index - 0.5) * width,
                    values,
                    width,
                    label=scenario,
                    color=color,
                )
            _category_ticks(ax, matrix.index.astype(str).tolist())
            ax.set_xlabel("Country")
            ax.set_ylabel("Net position NPV (MEUR)")
            ax.set_title(title)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.legend(frameon=False)
            _style_axis(ax)
        return _save_figure(fig, output_dir, f"sum_vs_bundle_{case}.png")


def _draw_heatmap(
    ax: Axes,
    matrix: pd.DataFrame,
    *,
    title: str,
    colorbar_label: str,
    xlabel: str,
    ylabel: str,
    signed: bool,
    value_format: str = ".1f",
) -> None:
    values = matrix.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(values)
    finite = values[np.isfinite(values)]
    maximum = float(np.max(np.abs(finite))) if finite.size else 0.0
    if maximum == 0.0:
        maximum = 1.0
    cmap = plt.get_cmap("RdBu" if signed else "Blues").copy()
    cmap.set_bad("#e8e8e8")
    image = ax.imshow(
        masked,
        aspect="auto",
        cmap=cmap,
        vmin=-maximum if signed else 0,
        vmax=maximum,
    )
    ax.set_xticks(np.arange(matrix.shape[1]), labels=matrix.columns.astype(str))
    ax.set_yticks(np.arange(matrix.shape[0]), labels=matrix.index.astype(str))
    ax.tick_params(axis="x", labelrotation=40)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = values[row, column]
            if not np.isfinite(value):
                continue
            intensity = abs(value) / maximum
            ax.text(
                column,
                row,
                format(value, value_format),
                ha="center",
                va="center",
                color="white" if intensity > 0.62 else "black",
                fontsize=9,
            )
    colorbar = ax.figure.colorbar(image, ax=ax, shrink=0.88)
    colorbar.set_label(colorbar_label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def _plot_compensation_heatmap(case_data: pd.DataFrame, case: str, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    with _close_on_exit(fig):
        title = f"Case {case}: signed compensation by country and scenario"
        if case_data.empty:
            _blank_panel(ax, title, "No compensation data available.")
        else:
            matrix = case_data.pivot_table(
                index="country",
                columns="scenario",
                values="compensation_npv_eur",
                aggfunc="sum",
            )
            countries = _sorted_labels(case_data["country"])
            scenarios = _sorted_labels(case_data["scenario"], scenarios=True)
            matrix = matrix.reindex(index=countries, columns=scenarios) / MEUR
            _draw_heatmap(
                ax,
                matrix,
                title=title,
                colorbar_label="Compensation NPV (MEUR): receipts + / payments −",
                xlabel="Scenario",
                ylabel="Country",
                signed=True,
            )
        return _save_figure(fig, output_dir, f"compensation_heatmap_{case}.png")


def _plot_transition_matrix(case_data: pd.DataFrame, case: str, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    with _close_on_exit(fig):
        title = f"Case {case}: Pays/Neutral/Receives transition matrix"
        if case_data.empty:
            _blank_panel(ax, title, f"No status transitions available for case {case}.")
        else:
            statuses = ["Pays", "Neutral", "Receives"]
            matrix = case_data.pivot_table(
                index="sum_of_projects_status",
                columns="bundle_status",
                values="countries",
                aggfunc="sum",
                fill_value=0,
            )
            matrix = matrix.reindex(index=statuses, columns=statuses, fill_value=0)
            _draw_heatmap(
                ax,
                matrix,
                title=title,
                colorbar_label="Country count",
                xlabel="Bundle status",
                ylabel="Sum of projects status",
                signed=False,
                value_format=".0f",
            )
        return _save_figure(fig, output_dir, f"transition_matrix_{case}.png")


def _plot_volume_waterfall(case_data: pd.DataFrame, case: str, output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    with _close_on_exit(fig):
        title = f"Case {case}: receiver volume change (Bundle − Sum of projects)"
        if case_data.empty:
            _blank_panel(ax, title, f"No volume decomposition available for case {case}.")
        else:
            changes_by_country = case_data.groupby("country", sort=True)["change_npv_eur"].sum()
            changes = changes_by_country.to_numpy(dtype=float) / MEUR
            levels = np.concatenate(([0.0], np.cumsum(changes)))
            width = 0.65
            for index, change in enumerate(changes):
                bottom = min(levels[index], levels[index + 1])
                ax.bar(
                    index,
                    abs(change),
                    width,
                    bottom=bottom,
                    color=GREEN if change >= 0 else RED,
                )
                ax.text(
                    index,
                    max(levels[index], levels[index + 1]),
                    f"{change:+.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            total = levels[-1]
            ax.bar(
                len(changes),
                abs(total),
                width,
                bottom=min(0.0, total),
                color=BLUE,
                label="Total change",
            )
            ax.text(
                len(changes),
                max(0.0, total),
                f"{total:+.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
            for index in range(len(changes)):
                ax.plot(
                    [index + width / 2, index + 1 - width / 2],
                    [levels[index + 1], levels[index + 1]],
                    color=GRAY,
                    linewidth=0.9,
                )
            _category_ticks(ax, [*changes_by_country.index.astype(str), "Total"])
            ax.set_xlabel("Receiving country")
            ax.set_ylabel("Change in receiver volume NPV (MEUR)")
            ax.set_title(title)
            ax.axhline(0, color="black", linewidth=0.8)
            _style_axis(ax)
        return _save_figure(fig, output_dir, f"volume_waterfall_{case}.png")


def _preferred_scenario(project_summary: pd.DataFrame) -> str:
    scenarios = _sorted_labels(project_summary["scenario"], scenarios=True)
    for candidate in ("Bundle", "Sum of projects"):
        if candidate in scenarios:
            return candidate
    return scenarios[0]


def _plot_npv_timing(
    project_summary: pd.DataFrame,
    compensation: pd.DataFrame,
    economics: EconomicConfig,
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    with _close_on_exit(fig):
        title = "NPV timing: discounted CAPEX, OPEX and annual benefits"
        if project_summary.empty:
            _blank_panel(ax, title, "No project summary data available.")
        else:
            scenario = _preferred_scenario(project_summary)
            summary_row = project_summary[
                project_summary["scenario"] == scenario
            ].iloc[0]
            cost_rows = compensation[compensation["scenario"] == scenario]
            if not cost_rows.empty:
                cost_case = sorted(
                    _sorted_labels(cost_rows["case"]), key=_case_key
                )[0]
                cost_rows = cost_rows[cost_rows["case"].astype(str) == cost_case]
            capex_npv = float(cost_rows["capex_npv_eur"].sum()) if not cost_rows.empty else 0.0
            cost_npv = float(cost_rows["cost_npv_eur"].sum()) if not cost_rows.empty else 0.0

            base_year = int(economics.base_year)
            start_year = int(economics.start_year)
            lifespan = int(economics.lifespan_years)
            discount_rate = float(economics.discount_rate)
            years = np.arange(start_year, start_year + lifespan)
            factors = np.array(
                [(1 + discount_rate) ** (base_year - int(year)) for year in years]
            )
            operating_factor = float(factors.sum())
            annual_benefit = float(summary_row["annual_benefit_eur"])
            annual_opex = (cost_npv - capex_npv) / operating_factor
            discounted_benefits = annual_benefit * factors / MEUR
            discounted_opex = -annual_opex * factors / MEUR
            discounted_capex = -capex_npv / MEUR

            width = 0.25
            ax.bar(
                years - 0.27,
                discounted_benefits,
                width,
                label="Discounted annual benefits",
                color=BLUE,
            )
            ax.bar(
                years + 0.27,
                discounted_opex,
                width,
                label="Discounted annual OPEX",
                color=ORANGE,
            )
            ax.bar(
                [start_year],
                [discounted_capex],
                width,
                label="Discounted CAPEX at start",
                color=PURPLE,
            )
            ax.set_xticks(years)
            ax.tick_params(axis="x", labelrotation=45 if lifespan > 12 else 0)
            ax.set_xlabel("Payment year")
            ax.set_ylabel(f"Value discounted to {base_year} (MEUR)")
            ax.set_title(
                f"{title}\n{scenario}; operation {start_year}–{years[-1]}; "
                f"discount rate {discount_rate:.1%}; study year {economics.study_year}"
            )
            ax.axhline(0, color="black", linewidth=0.8)
            ax.legend(frameon=False, ncol=3)
            _style_axis(ax)
        return _save_figure(fig, output_dir, "npv_timing.png")


def make_all_figures(
    output_dir: str | Path,
    *,
    project_summary: pd.DataFrame,
    project_benefits: pd.DataFrame,
    compensation: pd.DataFrame,
    transfer_volumes: pd.DataFrame,
    transition_matrix: pd.DataFrame,
    volume_decomposition: pd.DataFrame,
    economics: EconomicConfig,
) -> list[Path]:
    """Create all deterministic CBA figures and return their paths in creation order."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    style = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "savefig.dpi": DPI,
    }
    with plt.rc_context(style):
        paths.append(
            _plot_gross_welfare(
                project_summary,
                "benefit_npv_eur",
                "Gross welfare by scenario",
                "Gross benefit NPV (MEUR)",
                "gross_welfare_npv.png",
                output,
            )
        )
        paths.append(
            _plot_gross_welfare(
                project_summary,
                "annual_benefit_eur",
                "Annual gross welfare by scenario",
                "Annual gross benefit (MEUR/year)",
                "gross_welfare_annual.png",
                output,
            )
        )
        paths.append(_plot_net_benefit(project_summary, output))
        paths.append(_plot_transfer_volumes(transfer_volumes, output))
        paths.append(_plot_npv_timing(project_summary, compensation, economics, output))

        cases = sorted(
            _sorted_labels(compensation["case"]) if not compensation.empty else [],
            key=_case_key,
        )
        for case in cases:
            case_compensation = compensation[compensation["case"].astype(str) == case]
            case_transitions = (
                transition_matrix[transition_matrix["case"].astype(str) == case]
                if not transition_matrix.empty
                else transition_matrix
            )
            case_decomposition = (
                volume_decomposition[volume_decomposition["case"].astype(str) == case]
                if not volume_decomposition.empty
                else volume_decomposition
            )
            paths.append(
                _plot_country_positions(case_compensation, project_benefits, case, output)
            )
            paths.append(_plot_sum_vs_bundle(case_compensation, case, output))
            paths.append(_plot_compensation_heatmap(case_compensation, case, output))
            paths.append(_plot_transition_matrix(case_transitions, case, output))
            paths.append(_plot_volume_waterfall(case_decomposition, case, output))
    return paths
