"""Generate the rebuilt CompostGATE Figures 1-7 in PNG and PDF."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, Normalize
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_ROOT = PROJECT_ROOT / "tables"
FIGURE_ROOT = PROJECT_ROOT / "figures/archive/initial"
PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_and_screen_features import ENDPOINT_ORDER  # noqa: E402
from figure_style import (  # noqa: E402
    GRID,
    INK,
    LIGHT,
    MUTED,
    NATURE_NEW,
    TC_COLOR,
    TN_COLOR,
    WHITE,
    darken,
    density_cmap,
    lighten,
    save_figure,
    setup_style,
    style_axis,
)


PRIMARY = ["TC", "TN"]
ENDPOINT_COLORS = dict(zip(ENDPOINT_ORDER, NATURE_NEW[:7]))
ENDPOINT_DISPLAY = {
    "CH4": r"$\mathrm{CH}_{4}$-C",
    "CO2": r"$\mathrm{CO}_{2}$-C",
    "N2O": r"$\mathrm{N}_{2}\mathrm{O}$-N",
    "NH3": r"$\mathrm{NH}_{3}$-N",
    "TC": "TC",
    "TN": "TN",
    "GI": "GI",
}
MODEL_COLORS = {
    "XGBoost-common": NATURE_NEW[2],
    "Expert ensemble": NATURE_NEW[3],
    "Independent gated": NATURE_NEW[4],
    "CompostGATE": NATURE_NEW[0],
}
DISPLAY_FEATURE = {
    "Initial C/N (%)": "Initial C/N ratio",
    "Initial Moisture Content (%)": "Initial moisture",
    "Turning times": "Turning variable",
    "Period (d)": "Duration",
    "Application Rate (%DW)": "Additive rate",
    "Compost volume (m3)": "Compost volume",
    "V2_Ventilation Interval (min)": "Ventilation interval",
    "V3_Ventilation Duration (min)": "Ventilation duration",
    "V4_Ventilation Day": "Ventilation days",
    "V5_Ventilation rate (L/min/kg iniDW)": "Ventilation rate",
    "Material_Main": "Main feedstock code",
    "Material_2": "Secondary feedstock code",
    "Material_3": "Tertiary feedstock code",
    "Additive_1": "Primary additive code",
    "Additive_2": "Secondary additive code",
    "Composting Method": "Composting method code",
    "M1_is Enclosed": "Enclosure indicator",
    "V1_Ventilation Type": "Ventilation type code",
}


def arrow(ax, start: tuple[float, float], end: tuple[float, float], color: str = MUTED) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        xycoords=ax.transAxes,
        arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.5, shrinkA=1, shrinkB=1),
    )


def rounded_box(ax, xy, width, height, face, edge=None, radius=0.018) -> patches.FancyBboxPatch:
    box = patches.FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.008,rounding_size={radius}",
        transform=ax.transAxes,
        facecolor=face,
        edgecolor=edge or darken(face, 0.78),
        linewidth=1.0,
    )
    ax.add_patch(box)
    return box


def make_figure_1() -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(7.15, 3.45))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    stages = [
        (0.015, 0.17, NATURE_NEW[2], "Process data"),
        (0.215, 0.16, NATURE_NEW[5], "Sparse labels"),
        (0.410, 0.19, NATURE_NEW[1], "Expert routing"),
        (0.635, 0.16, NATURE_NEW[7], "Task transfer"),
        (0.825, 0.16, NATURE_NEW[6], "C-N decisions"),
    ]
    for index, (x, width, color, label) in enumerate(stages):
        rounded_box(ax, (x, 0.12), width, 0.77, lighten(color, 0.79), darken(color, 0.78))
        ax.text(
            x + width / 2,
            0.845,
            label,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.2,
            color=INK,
            fontweight="normal",
        )
        ax.text(x + 0.006, 0.925, chr(ord("a") + index), transform=ax.transAxes, fontsize=13, color=INK)

    # a: record icons
    x0 = 0.035
    for offset, color in [(0.00, NATURE_NEW[0]), (0.035, NATURE_NEW[1]), (0.070, NATURE_NEW[3])]:
        ax.add_patch(
            patches.FancyBboxPatch(
                (x0 + offset, 0.57),
                0.055,
                0.13,
                boxstyle="round,pad=0.004,rounding_size=0.008",
                transform=ax.transAxes,
                facecolor=lighten(color, 0.55),
                edgecolor=darken(color),
                linewidth=0.9,
            )
        )
        for y in [0.59, 0.62, 0.65]:
            ax.plot([x0 + offset + 0.010, x0 + offset + 0.045], [y, y], transform=ax.transAxes, color=MUTED, lw=0.7)
    # simple process pictograms
    ax.add_patch(patches.Circle((0.070, 0.39), 0.034, transform=ax.transAxes, facecolor=TC_COLOR, edgecolor=darken(TC_COLOR)))
    for angle in np.linspace(0, 2 * np.pi, 6, endpoint=False):
        ax.plot([0.070, 0.070 + 0.054 * np.cos(angle)], [0.39, 0.39 + 0.054 * np.sin(angle)], transform=ax.transAxes, color=darken(TC_COLOR), lw=1)
    ax.add_patch(patches.Ellipse((0.132, 0.39), 0.045, 0.075, transform=ax.transAxes, facecolor=TN_COLOR, edgecolor=darken(TN_COLOR)))
    ax.text(0.100, 0.245, "Feedstock · operation\nState · time", transform=ax.transAxes, ha="center", va="center", fontsize=7.9, color=MUTED)

    # b: sparse label matrix with TC/TN highlighted
    bx, by = 0.238, 0.35
    rng = np.random.default_rng(9)
    sparse = rng.random((7, 7)) < np.array([0.25, 0.18, 0.22, 0.34, 0.26, 0.40, 0.27])[:, None]
    for i in range(7):
        for j in range(7):
            color = ENDPOINT_COLORS[ENDPOINT_ORDER[i]] if sparse[i, j] else WHITE
            rect = patches.Rectangle(
                (bx + j * 0.015, by + (6 - i) * 0.043),
                0.012,
                0.032,
                transform=ax.transAxes,
                facecolor=color,
                edgecolor=LIGHT,
                linewidth=0.55,
            )
            ax.add_patch(rect)
    for endpoint, yy in [("TC", by + 2 * 0.043 + 0.016), ("TN", by + 1 * 0.043 + 0.016)]:
        ax.text(bx - 0.008, yy, endpoint, transform=ax.transAxes, ha="right", va="center", fontsize=8.8, color=INK)
    ax.text(0.295, 0.245, "Observed only\nTC + TN outputs", transform=ax.transAxes, ha="center", va="center", fontsize=7.9, color=MUTED)

    # c: parallel expert branches
    cx = 0.435
    ax.add_patch(patches.Circle((cx + 0.025, 0.55), 0.025, transform=ax.transAxes, facecolor=NATURE_NEW[2], edgecolor=darken(NATURE_NEW[2])))
    for y, color, name in [(0.66, NATURE_NEW[0], "XGB"), (0.55, NATURE_NEW[3], "LGBM"), (0.44, NATURE_NEW[4], "ET")]:
        rounded_box(ax, (cx + 0.070, y - 0.032), 0.062, 0.064, lighten(color, 0.60), darken(color), radius=0.012)
        ax.text(cx + 0.101, y, name, transform=ax.transAxes, ha="center", va="center", fontsize=8.8, color=INK)
        ax.plot([cx + 0.050, cx + 0.070], [0.55, y], transform=ax.transAxes, color=MUTED, lw=0.9)
        ax.plot([cx + 0.132, cx + 0.155], [y, 0.55], transform=ax.transAxes, color=MUTED, lw=0.9)
    ax.add_patch(patches.Circle((cx + 0.160, 0.55), 0.027, transform=ax.transAxes, facecolor=NATURE_NEW[1], edgecolor=darken(NATURE_NEW[1])))
    ax.text(cx + 0.095, 0.31, "Two data views\nInner-OOF routing", transform=ax.transAxes, ha="center", va="center", fontsize=7.9, color=MUTED)

    # d: task graph and gate with skip path
    center = np.array([0.712, 0.58])
    angles = np.linspace(0, 2 * np.pi, 7, endpoint=False) + np.pi / 2
    nodes = center + np.c_[np.cos(angles), np.sin(angles)] * np.array([0.055, 0.13])
    for i, j in [(0, 3), (1, 5), (3, 5), (4, 5), (2, 4), (0, 6)]:
        ax.plot([nodes[i, 0], nodes[j, 0]], [nodes[i, 1], nodes[j, 1]], transform=ax.transAxes, color=NATURE_NEW[7], lw=1.0, alpha=0.8)
    for i, (x, y) in enumerate(nodes):
        endpoint = ENDPOINT_ORDER[i]
        ax.add_patch(patches.Circle((x, y), 0.014, transform=ax.transAxes, facecolor=ENDPOINT_COLORS[endpoint], edgecolor=darken(ENDPOINT_COLORS[endpoint]), linewidth=0.8))
    ax.plot([0.662, 0.773], [0.335, 0.335], transform=ax.transAxes, color=INK, lw=1.0)
    ax.add_patch(patches.Circle((0.725, 0.335), 0.016, transform=ax.transAxes, facecolor=NATURE_NEW[6], edgecolor=darken(NATURE_NEW[6])))
    ax.text(0.717, 0.245, "Self + task residuals\nNo-harm gates", transform=ax.transAxes, ha="center", va="center", fontsize=7.7, color=MUTED)

    # e: two outputs and decision envelope
    for y, color, endpoint in [(0.66, TC_COLOR, "TC loss"), (0.50, TN_COLOR, "TN loss")]:
        ax.add_patch(patches.Wedge((0.873, y), 0.046, 0, 180, transform=ax.transAxes, facecolor=lighten(color, 0.55), edgecolor=darken(color)))
        ax.plot([0.873, 0.873 + 0.038 * np.cos(2.4)], [y, y + 0.038 * np.sin(2.4)], transform=ax.transAxes, color=darken(color), lw=1.4)
        ax.text(0.935, y, endpoint, transform=ax.transAxes, ha="center", va="center", fontsize=9.4, color=INK)
    curve_x = np.array([0.855, 0.875, 0.900, 0.932, 0.965])
    curve_y = np.array([0.29, 0.255, 0.235, 0.226, 0.222])
    ax.plot(curve_x, curve_y, transform=ax.transAxes, color=darken(NATURE_NEW[6]), lw=1.8)
    ax.scatter(curve_x, curve_y, transform=ax.transAxes, s=16, color=NATURE_NEW[6], edgecolor=darken(NATURE_NEW[6]), linewidth=0.5, zorder=3)
    ax.text(0.905, 0.165, "Uncertainty\n+ support", transform=ax.transAxes, ha="center", va="center", fontsize=7.9, color=MUTED)

    for start, end in [((0.185, 0.505), (0.210, 0.505)), ((0.375, 0.505), (0.405, 0.505)), ((0.600, 0.505), (0.630, 0.505)), ((0.795, 0.505), (0.820, 0.505))]:
        arrow(ax, start, end)
    return save_figure(fig, FIGURE_ROOT, "Fig01_CompostGATE_workflow")


def make_figure_2(observations: pd.DataFrame) -> tuple[Path, Path]:
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.25), constrained_layout=True)
    ax = axes[0, 0]
    counts = observations.groupby("endpoint").size().reindex(ENDPOINT_ORDER)
    y = np.arange(len(counts))
    colors = [TC_COLOR if endpoint == "TC" else TN_COLOR if endpoint == "TN" else LIGHT for endpoint in counts.index]
    edges = [darken(color) if color != LIGHT else MUTED for color in colors]
    ax.hlines(y, 0, counts.values, color=GRID, lw=1.4, zorder=1)
    ax.scatter(counts.values, y, s=54, c=colors, edgecolors=edges, linewidths=0.8, zorder=3)
    for yi, value in zip(y, counts.values):
        ax.text(value + 9, yi, str(value), va="center", ha="left", fontsize=9.4, color=INK)
    ax.set_yticks(y, [ENDPOINT_DISPLAY.get(endpoint, endpoint) for endpoint in counts.index])
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.16)
    ax.set_xlabel("Model observations")
    style_axis(ax, grid=None)

    ax = axes[0, 1]
    availability = (
        observations.assign(observed=1)
        .pivot_table(index="profile_id", columns="endpoint", values="observed", aggfunc="max", fill_value=0)
        .reindex(columns=ENDPOINT_ORDER, fill_value=0)
    )
    coverage = availability.sum(axis=1).value_counts().reindex(range(1, 8), fill_value=0)
    ax.bar(coverage.index, coverage.values, color=NATURE_NEW[2], edgecolor=darken(NATURE_NEW[2]), width=0.72, linewidth=0.8)
    for x, value in zip(coverage.index, coverage.values):
        ax.text(x, value + 18, str(value), ha="center", va="bottom", fontsize=9.2, color=INK)
    ax.set_xticks(range(1, 8))
    ax.set_xlabel("Observed endpoints per configuration")
    ax.set_ylabel("Configurations")
    ax.set_ylim(0, coverage.max() * 1.14)
    style_axis(ax, grid=None)

    ax = axes[1, 0]
    binary = availability.astype(bool).astype(int)
    inter = binary.T @ binary
    union = np.zeros_like(inter, dtype=float)
    for i in range(len(ENDPOINT_ORDER)):
        for j in range(len(ENDPOINT_ORDER)):
            union[i, j] = int(((binary.iloc[:, i] + binary.iloc[:, j]) > 0).sum())
    jaccard = inter.to_numpy(dtype=float) / np.maximum(union, 1)
    cmap = LinearSegmentedColormap.from_list("overlap", [WHITE, NATURE_NEW[3], darken(NATURE_NEW[3], 0.62)])
    image = ax.imshow(jaccard, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{jaccard[i, j]:.2f}", ha="center", va="center", fontsize=7.8, color=WHITE if jaccard[i, j] > 0.58 else INK)
    endpoint_labels = [ENDPOINT_DISPLAY.get(endpoint, endpoint) for endpoint in ENDPOINT_ORDER]
    ax.set_xticks(range(7), endpoint_labels, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(7), endpoint_labels)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = axes[1, 1]
    primary_data = observations.loc[observations["endpoint"].isin(PRIMARY)]
    sns.violinplot(
        data=primary_data,
        x="endpoint",
        y="target",
        order=PRIMARY,
        hue="endpoint",
        palette={"TC": TC_COLOR, "TN": TN_COLOR},
        legend=False,
        inner=None,
        cut=0,
        linewidth=0.8,
        ax=ax,
    )
    for xpos, endpoint in enumerate(PRIMARY):
        values = primary_data.loc[primary_data["endpoint"] == endpoint, "target"]
        q1, median, q3 = values.quantile([0.25, 0.50, 0.75])
        ax.plot([xpos, xpos], [q1, q3], color=INK, lw=4.0, solid_capstyle="round")
        ax.scatter([xpos], [median], s=30, color=WHITE, edgecolor=INK, linewidth=0.8, zorder=4)
        ax.text(xpos, values.max() + 2.0, f"n={len(values)}", ha="center", va="bottom", fontsize=9.2, color=MUTED)
    ax.set_xlabel("")
    ax.set_ylabel("Loss (%)")
    ax.set_ylim(bottom=0)
    style_axis(ax, grid=None)
    return save_figure(fig, FIGURE_ROOT, "Fig02_data_structure", panel_grid=axes)


def predicted_scatter(ax, data: pd.DataFrame, endpoint: str, color: str) -> None:
    extent = [min(data.y_true.min(), data.y_pred.min()), max(data.y_true.max(), data.y_pred.max())]
    pad = 0.04 * (extent[1] - extent[0])
    extent = [extent[0] - pad, extent[1] + pad]
    hb = ax.hexbin(
        data.y_true,
        data.y_pred,
        gridsize=20,
        mincnt=1,
        cmap=density_cmap(color),
        linewidths=0.25,
        edgecolors=WHITE,
        extent=[extent[0], extent[1], extent[0], extent[1]],
    )
    ax.plot(extent, extent, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.set_xlim(extent)
    ax.set_ylim(extent)
    ax.set_xlabel(f"Observed {endpoint} loss (%)")
    ax.set_ylabel(f"Predicted {endpoint} loss (%)")
    r2 = 1 - np.sum((data.y_true - data.y_pred) ** 2) / np.sum((data.y_true - data.y_true.mean()) ** 2)
    rmse_value = np.sqrt(np.mean((data.y_true - data.y_pred) ** 2))
    ax.text(0.05, 0.94, f"R² = {r2:.3f}\nRMSE = {rmse_value:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=10.0, color=INK)
    ax.text(0.95, 0.06, "Darker = denser", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2, color=MUTED)
    style_axis(ax, grid=None)


def make_figure_3() -> tuple[Path, Path]:
    primary = pd.read_csv(TABLE_ROOT / "primary_oof_predictions.csv")
    bootstrap = pd.read_csv(TABLE_ROOT / "primary_metric_bootstrap.csv")
    comparisons = pd.read_csv(TABLE_ROOT / "primary_paired_comparisons.csv")
    fig = plt.figure(figsize=(7.15, 5.45), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.03, 0.97])
    panel_axes = np.empty((2, 2), dtype=object)
    for index, (endpoint, color) in enumerate([("TC", TC_COLOR), ("TN", TN_COLOR)]):
        ax = fig.add_subplot(gs[0, index])
        panel_axes[0, index] = ax
        data = primary.loc[(primary.endpoint == endpoint) & (primary.model == "CompostGATE")]
        predicted_scatter(ax, data, endpoint, color)

    ax = fig.add_subplot(gs[1, 0])
    panel_axes[1, 0] = ax
    forest = bootstrap.loc[bootstrap.metric == "r2"].copy()
    model_order = ["XGBoost-common", "Expert ensemble", "CompostGATE"]
    endpoint_offsets = {"TC": -0.10, "TN": 0.10}
    for endpoint, color in [("TC", TC_COLOR), ("TN", TN_COLOR)]:
        subset = forest.loc[forest.endpoint == endpoint].set_index("model").reindex(model_order)
        y = np.arange(len(model_order)) + endpoint_offsets[endpoint]
        ax.errorbar(
            subset.estimate,
            y,
            xerr=[subset.estimate - subset.ci_low, subset.ci_high - subset.estimate],
            fmt="o",
            color=darken(color),
            ecolor=color,
            elinewidth=2.0,
            capsize=2.7,
            markersize=5.5,
            label=endpoint,
        )
    ax.set_yticks(np.arange(len(model_order)), ["XGBoost", "Expert ensemble", "CompostGATE"])
    ax.invert_yaxis()
    ax.set_xlabel("Outer-OOF R² (95% profile bootstrap CI)", fontsize=9.8)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 1.16), ncol=2, handletextpad=0.35, columnspacing=0.7)
    style_axis(ax, grid=None)

    ax = fig.add_subplot(gs[1, 1])
    panel_axes[1, 1] = ax
    comp = comparisons.loc[comparisons.metric == "rmse"].copy()
    comp["label"] = comp["endpoint"] + " vs " + comp["baseline"].replace({"XGBoost-common": "XGBoost", "Expert ensemble": "experts"})
    comp = comp.sort_values(["endpoint", "baseline"])
    y = np.arange(len(comp))
    colors = [TC_COLOR if endpoint == "TC" else TN_COLOR for endpoint in comp.endpoint]
    for yi, (_, row), color in zip(y, comp.iterrows(), colors):
        ax.plot([row.ci_low, row.ci_high], [yi, yi], color=color, lw=2.2, solid_capstyle="round")
        ax.scatter(row.improvement, yi, s=38, color=color, edgecolor=darken(color), linewidth=0.8, zorder=3)
        ax.text(row.ci_high + 0.035, yi, f"Pr={row.bootstrap_probability_improvement:.2f}", va="center", ha="left", fontsize=8.8, color=MUTED)
    ax.axvline(0, color=INK, lw=0.9, ls=(0, (3, 3)))
    ax.set_yticks(y, comp.label)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE reduction", fontsize=9.8)
    right = max(comp.ci_high.max() + 0.35, 0.45)
    ax.set_xlim(min(comp.ci_low.min() - 0.12, -0.22), right)
    style_axis(ax, grid=None)
    return save_figure(fig, FIGURE_ROOT, "Fig03_predictive_performance", panel_grid=panel_axes)


def make_figure_4() -> tuple[Path, Path]:
    weights = pd.read_csv(TABLE_ROOT / "compostgate_expert_weights.csv")
    graph = pd.read_csv(TABLE_ROOT / "compostgate_task_graph.csv")
    gates = pd.read_csv(TABLE_ROOT / "compostgate_transfer_gates.csv")
    fold_metrics = pd.read_csv(TABLE_ROOT / "compostgate_fold_metrics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.55), constrained_layout=True)

    ax = axes[0, 0]
    candidate_order = [
        "XGBoost-common",
        "XGBoost-heterogeneous",
        "LightGBM-common",
        "LightGBM-heterogeneous",
        "ExtraTrees-common",
        "ExtraTrees-heterogeneous",
    ]
    pivot = weights.groupby(["candidate", "endpoint"])["weight"].mean().unstack().reindex(index=candidate_order, columns=ENDPOINT_ORDER)
    cmap = LinearSegmentedColormap.from_list("weights", [WHITE, NATURE_NEW[1], darken(NATURE_NEW[1], 0.62)])
    image = ax.imshow(pivot, cmap=cmap, vmin=0, vmax=max(0.75, float(pivot.max().max())), aspect="auto")
    labels = [item.replace("-heterogeneous", "\nendpoint view").replace("-common", "\ncommon view") for item in candidate_order]
    ax.set_yticks(range(len(labels)), labels, fontsize=8.2)
    ax.set_xticks(range(7), [ENDPOINT_DISPLAY.get(endpoint, endpoint) for endpoint in ENDPOINT_ORDER])
    plt.setp(
        ax.get_xticklabels(),
        rotation=38,
        ha="right",
        rotation_mode="anchor",
        fontsize=7.8,
    )
    ax.tick_params(length=0)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.iloc[i, j]
            if value >= 0.08:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.5, color=WHITE if value > 0.48 else INK)
    cax = ax.inset_axes([1.055, 0.15, 0.030, 0.70])
    cb = fig.colorbar(image, cax=cax)
    cb.set_label("Mean weight", fontsize=9.1, fontweight="normal")
    cb.ax.tick_params(labelsize=8.2)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax = axes[0, 1]
    mean_graph = graph.groupby(["source", "target"])["weight"].mean().unstack().reindex(index=ENDPOINT_ORDER, columns=ENDPOINT_ORDER)
    G = nx.Graph()
    for endpoint in ENDPOINT_ORDER:
        G.add_node(endpoint)
    for i, source in enumerate(ENDPOINT_ORDER):
        for j in range(i + 1, len(ENDPOINT_ORDER)):
            target_endpoint = ENDPOINT_ORDER[j]
            weight = float(mean_graph.loc[source, target_endpoint])
            if abs(weight) >= 0.12:
                G.add_edge(source, target_endpoint, weight=weight)
    positions = {
        "CH4": (-0.78, 0.53),
        "CO2": (-0.13, 0.93),
        "TC": (0.58, 0.63),
        "TN": (0.72, -0.15),
        "NH3": (0.05, -0.78),
        "N2O": (-0.67, -0.55),
        "GI": (-0.15, 0.12),
    }
    for source, target_endpoint, data in G.edges(data=True):
        weight = data["weight"]
        x = [positions[source][0], positions[target_endpoint][0]]
        y = [positions[source][1], positions[target_endpoint][1]]
        ax.plot(x, y, color=NATURE_NEW[3] if weight > 0 else NATURE_NEW[0], lw=0.8 + 4.0 * abs(weight), alpha=0.78, zorder=1)
    for endpoint in ENDPOINT_ORDER:
        x, y = positions[endpoint]
        size = 600 if endpoint in PRIMARY else 400
        ax.scatter(x, y, s=size, color=ENDPOINT_COLORS[endpoint], edgecolor=darken(ENDPOINT_COLORS[endpoint]), linewidth=1.0, zorder=3)
        ax.text(x, y, ENDPOINT_DISPLAY.get(endpoint, endpoint), ha="center", va="center", fontsize=9.6, color=INK, zorder=4)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.axis("off")
    legend = [Line2D([0], [0], color=NATURE_NEW[3], lw=2.2, label="+ residual link"), Line2D([0], [0], color=NATURE_NEW[0], lw=2.2, label="- residual link")]
    ax.legend(handles=legend, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=7.8, ncol=2, columnspacing=0.8, handlelength=1.7)

    ax = axes[1, 0]
    graph_gates = gates.loc[(gates.calibrator == "TaskGraph") & gates.endpoint.isin(PRIMARY)].copy()
    for endpoint, color, offset in [("TC", TC_COLOR, -0.055), ("TN", TN_COLOR, 0.055)]:
        subset = graph_gates.loc[graph_gates.endpoint == endpoint].sort_values("outer_fold")
        ax.plot(subset.outer_fold + offset, subset.gate, color=darken(color), lw=1.3, alpha=0.9)
        ax.scatter(subset.outer_fold + offset, subset.gate, s=54, color=color, edgecolor=darken(color), linewidth=0.8, label=endpoint, zorder=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(1, 6))
    ax.set_ylim(-0.10, 1.02)
    ax.set_xlabel("Outer fold")
    ax.set_ylabel("Transfer gate")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    style_axis(ax, grid=None)

    ax = axes[1, 1]
    subset = fold_metrics.loc[fold_metrics.endpoint.isin(PRIMARY)].copy()
    baseline = subset.loc[subset.model == "XGBoost-common", ["outer_fold", "endpoint", "rmse"]].rename(columns={"rmse": "baseline_rmse"})
    subset = subset.merge(baseline, on=["outer_fold", "endpoint"])
    subset["relative_rmse"] = subset.rmse / subset.baseline_rmse
    model_order = ["XGBoost-common", "Expert ensemble", "Independent gated", "CompostGATE"]
    display = ["XGBoost", "Experts", "Independent gate", "CompostGATE"]
    for yi, model in enumerate(model_order):
        values = subset.loc[subset.model == model, "relative_rmse"].to_numpy()
        jitter = np.linspace(-0.08, 0.08, len(values))
        ax.scatter(values, yi + jitter, s=32, color=MODEL_COLORS[model], edgecolor=darken(MODEL_COLORS[model]), linewidth=0.55, alpha=0.88)
        ax.plot([np.median(values) - 0.015, np.median(values) + 0.015], [yi, yi], color=INK, lw=2.1)
    ax.axvline(1, color=INK, lw=0.9, ls=(0, (3, 3)))
    ax.set_yticks(range(4), display)
    ax.invert_yaxis()
    ax.set_xlabel("Relative fold RMSE", fontsize=9.8)
    style_axis(ax, grid=None)
    return save_figure(
        fig,
        FIGURE_ROOT,
        "Fig04_model_mechanism",
        panel_grid=axes,
        visual_column_gap=0.045,
    )


def calibration_curve(primary: pd.DataFrame, endpoint: str) -> tuple[np.ndarray, np.ndarray]:
    data = primary.loc[(primary.endpoint == endpoint) & (primary.model == "CompostGATE")]
    nominal = np.array([0.50, 0.60, 0.70, 0.80, 0.90, 0.95])
    empirical = []
    for coverage in nominal:
        hits = []
        for fold in sorted(data.outer_fold.unique()):
            calibration = data.loc[data.outer_fold != fold]
            test = data.loc[data.outer_fold == fold]
            residual = np.abs(calibration.y_true - calibration.y_pred).to_numpy()
            n = len(residual)
            level = min(1.0, np.ceil((n + 1) * coverage) / n)
            q = np.quantile(residual, level, method="higher")
            hits.extend((np.abs(test.y_true - test.y_pred) <= q).tolist())
        empirical.append(np.mean(hits))
    return nominal, np.asarray(empirical)


def make_figure_5() -> tuple[Path, Path]:
    primary = pd.read_csv(TABLE_ROOT / "primary_oof_predictions.csv")
    intervals = pd.read_csv(TABLE_ROOT / "primary_cross_fold_intervals.csv")
    applicability = pd.read_csv(TABLE_ROOT / "primary_applicability_rows.csv")
    support = pd.read_csv(TABLE_ROOT / "primary_applicability_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.25), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot([0.45, 0.98], [0.45, 0.98], color=INK, lw=0.9, ls=(0, (4, 3)))
    for endpoint, color in [("TC", TC_COLOR), ("TN", TN_COLOR)]:
        nominal, empirical = calibration_curve(primary, endpoint)
        ax.plot(nominal, empirical, marker="o", markersize=4.8, color=darken(color), lw=1.6, label=endpoint)
    ax.set_xlim(0.47, 0.98)
    ax.set_ylim(0.47, 0.98)
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.legend(frameon=False, loc="lower right")
    style_axis(ax, grid=None)

    ax = axes[0, 1]
    width_frame = intervals.copy()
    width_frame["Width 95%"] = width_frame.upper95 - width_frame.lower95
    sns.violinplot(data=width_frame, x="endpoint", y="Width 95%", order=PRIMARY, hue="endpoint", palette={"TC": TC_COLOR, "TN": TN_COLOR}, legend=False, inner=None, cut=0, linewidth=0.8, ax=ax)
    for xpos, endpoint in enumerate(PRIMARY):
        values = width_frame.loc[width_frame.endpoint == endpoint, "Width 95%"]
        q1, med, q3 = values.quantile([0.25, 0.5, 0.75])
        ax.plot([xpos, xpos], [q1, q3], color=INK, lw=4, solid_capstyle="round")
        ax.scatter(xpos, med, s=28, color=WHITE, edgecolor=INK, linewidth=0.8, zorder=4)
    ax.set_xlabel("")
    ax.set_ylabel("95% interval width")
    style_axis(ax, grid=None)

    ax = axes[1, 0]
    for endpoint, color in [("TC", TC_COLOR), ("TN", TN_COLOR)]:
        data = applicability.loc[applicability.endpoint == endpoint].copy()
        scale = max(float(data.y_true.std(ddof=1)), 1e-12)
        data["standardized_error"] = data.absolute_error / scale
        ax.scatter(data.novelty_percentile, data.standardized_error, s=11, color=color, alpha=0.24, edgecolor="none")
        data["bin"] = pd.qcut(data.novelty_percentile.rank(method="first"), q=10, labels=False)
        summary = data.groupby("bin").agg(x=("novelty_percentile", "median"), y=("standardized_error", "median"))
        ax.plot(summary.x, summary.y, color=darken(color), lw=2.0, label=endpoint)
    ax.set_xlabel("Configuration novelty percentile")
    ax.set_ylabel("Absolute error / target SD")
    ax.legend(frameon=False, loc="upper left")
    style_axis(ax, grid=None)

    ax = axes[1, 1]
    support_order = ["Core", "Edge", "Outside-like"]
    x = np.arange(3)
    width = 0.34
    for offset, endpoint, color in [(-width / 2, "TC", TC_COLOR), (width / 2, "TN", TN_COLOR)]:
        data = support.loc[support.endpoint == endpoint].set_index("support_bin").reindex(support_order)
        ax.bar(x + offset, data.mae, width=width * 0.90, color=color, edgecolor=darken(color), linewidth=0.8, label=endpoint)
        for xi, value, n in zip(x + offset, data.mae, data.n):
            ax.text(xi, value + 0.18, f"{int(n)}", ha="center", va="bottom", fontsize=8.3, color=MUTED)
    ax.set_xticks(x, support_order)
    ax.set_ylabel("MAE (percentage points)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    style_axis(ax, grid=None)
    return save_figure(fig, FIGURE_ROOT, "Fig05_uncertainty_applicability", panel_grid=axes)


def response_panel(ax, endpoint: str, features: list[str], responses: pd.DataFrame, color_cycle: list[str]) -> None:
    endpoint_data = responses.loc[(responses.endpoint == endpoint) & responses.feature.isin(features)].copy()
    for feature, color in zip(features, color_cycle):
        data = endpoint_data.loc[endpoint_data.feature == feature]
        summary = data.groupby("grid_index").agg(
            feature_value=("feature_value", "mean"),
            mean=("mean_prediction", "mean"),
            sd=("mean_prediction", "std"),
        )
        x = np.linspace(0, 1, len(summary))
        y = summary["mean"].to_numpy() - summary["mean"].mean()
        ax.plot(x, y, color=darken(color), lw=1.8, label=DISPLAY_FEATURE.get(feature, feature))
        ax.fill_between(x, y - summary.sd.fillna(0).to_numpy(), y + summary.sd.fillna(0).to_numpy(), color=color, alpha=0.16, linewidth=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks([0, 0.5, 1], ["Low", "Midpoint", "High"])
    ax.set_xlabel("Observed range (P5–P95)")
    ax.set_ylabel(f"Change in predicted {endpoint} loss")
    ax.legend(frameon=False, loc="upper left", fontsize=8.2)
    style_axis(ax, grid=None)


def make_figure_6() -> tuple[Path, Path]:
    importance = pd.read_csv(TABLE_ROOT / "process_permutation_importance_summary.csv")
    responses = pd.read_csv(TABLE_ROOT / "process_response_curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.65), constrained_layout=True)
    for index, (endpoint, color) in enumerate([("TC", TC_COLOR), ("TN", TN_COLOR)]):
        ax = axes[0, index]
        data = importance.loc[importance.endpoint == endpoint].nlargest(9, "mean_delta_nrmse").sort_values("mean_delta_nrmse")
        y = np.arange(len(data))
        ax.hlines(y, 0, data.mean_delta_nrmse, color=lighten(color, 0.35), lw=2.2)
        ax.scatter(data.mean_delta_nrmse, y, s=42, color=color, edgecolor=darken(color), linewidth=0.8, zorder=3)
        ax.set_yticks(y, [DISPLAY_FEATURE.get(feature, feature) for feature in data.feature], fontsize=8.4)
        ax.set_xlabel("ΔnRMSE", fontsize=10.0)
        style_axis(ax, grid=None)

    tc_features = ["Period (d)", "Compost volume (m3)", "Initial C/N (%)"]
    tn_features = ["Period (d)", "V5_Ventilation rate (L/min/kg iniDW)", "Initial Moisture Content (%)"]
    ax = axes[1, 0]
    response_panel(ax, "TC", tc_features, responses, [TC_COLOR, NATURE_NEW[6], NATURE_NEW[3]])
    ax = axes[1, 1]
    response_panel(ax, "TN", tn_features, responses, [TN_COLOR, NATURE_NEW[4], NATURE_NEW[2]])
    return save_figure(
        fig,
        FIGURE_ROOT,
        "Fig06_process_interpretation",
        panel_grid=axes,
        visual_column_gap=0.045,
    )


def pareto_mask(values: np.ndarray) -> np.ndarray:
    mask = np.ones(len(values), dtype=bool)
    for i, point in enumerate(values):
        if not mask[i]:
            continue
        dominated = np.all(values <= point, axis=1) & np.any(values < point, axis=1)
        if np.any(dominated):
            mask[i] = False
    return mask


def decision_data() -> tuple[pd.DataFrame, list[str]]:
    predictions = pd.read_csv(TABLE_ROOT / "primary_oof_predictions.csv")
    intervals = pd.read_csv(TABLE_ROOT / "primary_cross_fold_intervals.csv")
    applicability = pd.read_csv(TABLE_ROOT / "primary_applicability_rows.csv")
    observations = pd.read_csv(PROCESSED_ROOT / "heterogeneous_observations.csv")
    pred = predictions.loc[predictions.model == "CompostGATE"].pivot_table(index="profile_id", columns="endpoint", values="y_pred", aggfunc="median")
    upper = intervals.pivot_table(index="profile_id", columns="endpoint", values="upper95", aggfunc="median").add_prefix("upper_")
    lower = intervals.pivot_table(index="profile_id", columns="endpoint", values="lower95", aggfunc="median").add_prefix("lower_")
    novelty = applicability.pivot_table(index="profile_id", columns="endpoint", values="novelty_percentile", aggfunc="max").max(axis=1).rename("joint_novelty")
    controllable = [
        "Period (d)",
        "Initial Moisture Content (%)",
        "Initial C/N (%)",
        "Turning times",
        "Compost volume (m3)",
        "V4_Ventilation Day",
        "V5_Ventilation rate (L/min/kg iniDW)",
    ]
    profile_features = observations.groupby("profile_id")[controllable].median()
    frame = pred.join([upper, lower, novelty, profile_features], how="inner").dropna(subset=["TC", "TN", "upper_TC", "upper_TN"])
    frame["pareto"] = pareto_mask(frame[["TC", "TN"]].to_numpy())
    supported = frame.joint_novelty <= 0.80
    robust = np.zeros(len(frame), dtype=bool)
    robust_indices = np.where(supported.to_numpy())[0]
    if len(robust_indices):
        robust[robust_indices] = pareto_mask(frame.loc[supported, ["upper_TC", "upper_TN"]].to_numpy())
    frame["robust_pareto"] = robust
    return frame, controllable


def choose_prototypes(frame: pd.DataFrame) -> pd.DataFrame:
    candidates = frame.loc[frame.robust_pareto].copy()
    if len(candidates) < 3:
        candidates = frame.loc[frame.pareto].copy()
    if len(candidates) < 3:
        candidates = frame.nsmallest(8, ["upper_TC", "upper_TN"])
    picks = []
    picks.append(("C-retaining", candidates.upper_TC.idxmin()))
    picks.append(("N-retaining", candidates.upper_TN.idxmin()))
    tc = (candidates.upper_TC - frame.upper_TC.min()) / max(frame.upper_TC.max() - frame.upper_TC.min(), 1e-12)
    tn = (candidates.upper_TN - frame.upper_TN.min()) / max(frame.upper_TN.max() - frame.upper_TN.min(), 1e-12)
    order = np.argsort(np.sqrt(tc**2 + tn**2).to_numpy())
    balanced = None
    used = {index for _, index in picks}
    for position in order:
        index = candidates.index[position]
        if index not in used:
            balanced = index
            break
    if balanced is None:
        balanced = candidates.index[order[0]]
    picks.append(("Balanced", balanced))
    result = frame.loc[[index for _, index in picks]].copy()
    result["archetype"] = [name for name, _ in picks]
    return result


def make_figure_7() -> tuple[Path, Path]:
    frame, controllable = decision_data()
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.55), constrained_layout=True)

    ax = axes[0, 0]
    scatter = ax.scatter(frame.TC, frame.TN, c=frame.joint_novelty, cmap=LinearSegmentedColormap.from_list("support", [NATURE_NEW[2], NATURE_NEW[6], NATURE_NEW[0]]), s=27, alpha=0.78, edgecolor=WHITE, linewidth=0.45)
    pareto = frame.loc[frame.pareto].sort_values("TC")
    ax.plot(pareto.TC, pareto.TN, color=INK, lw=1.5, zorder=3)
    ax.scatter(pareto.TC, pareto.TN, s=48, facecolor=WHITE, edgecolor=INK, linewidth=1.0, zorder=4)
    ax.set_xlabel("Predicted TC loss (%)")
    ax.set_ylabel("Predicted TN loss (%)")
    cax = ax.inset_axes([0.065, 0.885, 0.31, 0.030])
    cb = fig.colorbar(scatter, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=7.2, pad=1.0)
    cb.outline.set_linewidth(0.55)
    cax.text(0.5, 1.45, "Novelty", transform=cax.transAxes, ha="center", va="bottom", fontsize=7.8, color=MUTED)
    style_axis(ax, grid=None)

    ax = axes[0, 1]
    ax.scatter(frame.upper_TC, frame.upper_TN, s=19, color=LIGHT, edgecolor=MUTED, linewidth=0.35, alpha=0.65)
    robust = frame.loc[frame.robust_pareto].sort_values("upper_TC")
    if len(robust) > 12:
        robust = robust.iloc[np.linspace(0, len(robust) - 1, 12).astype(int)]
    xerr = np.vstack([robust.TC - robust.lower_TC, robust.upper_TC - robust.TC])
    yerr = np.vstack([robust.TN - robust.lower_TN, robust.upper_TN - robust.TN])
    ax.errorbar(robust.TC, robust.TN, xerr=xerr, yerr=yerr, fmt="o", markersize=4.6, color=darken(NATURE_NEW[6]), ecolor=NATURE_NEW[6], elinewidth=0.8, capsize=1.6)
    ax.plot(robust.upper_TC, robust.upper_TN, color=darken(NATURE_NEW[6]), lw=1.4)
    ax.set_xlabel("TC loss with 95% bounds")
    ax.set_ylabel("TN loss with 95% bounds")
    style_axis(ax, grid=None)

    ax = axes[1, 0]
    group = frame.loc[frame.robust_pareto]
    if len(group) < 2:
        group = frame.loc[frame.pareto]
    effect_rows = []
    for feature in controllable:
        sd = max(float(frame[feature].std(ddof=1)), 1e-12)
        effect_rows.append((feature, float((group[feature].mean() - frame[feature].mean()) / sd)))
    effect = pd.DataFrame(effect_rows, columns=["feature", "effect"]).sort_values("effect")
    y = np.arange(len(effect))
    colors = [TN_COLOR if value < 0 else TC_COLOR for value in effect.effect]
    ax.hlines(y, 0, effect.effect, color=colors, lw=2.3)
    ax.scatter(effect.effect, y, c=colors, s=38, edgecolors=[darken(color) for color in colors], linewidths=0.7)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [DISPLAY_FEATURE.get(feature, feature) for feature in effect.feature], fontsize=8.3)
    ax.set_xlabel("Standardized shift in robust Pareto profiles", fontsize=10.0)
    style_axis(ax, grid=None)

    ax = axes[1, 1]
    prototypes = choose_prototypes(frame)
    shown_features = [
        "Period (d)",
        "Initial Moisture Content (%)",
        "Initial C/N (%)",
        "Turning times",
        "V5_Ventilation rate (L/min/kg iniDW)",
    ]
    percentile = np.zeros((len(shown_features), len(prototypes)))
    for i, feature in enumerate(shown_features):
        ranks = frame[feature].rank(pct=True)
        percentile[i] = ranks.reindex(prototypes.index).to_numpy()
    cmap = LinearSegmentedColormap.from_list("profiles", [lighten(TN_COLOR, 0.72), WHITE, TC_COLOR])
    image = ax.imshow(percentile, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(shown_features)), [DISPLAY_FEATURE.get(feature, feature) for feature in shown_features], fontsize=8.2)
    labels = [
        {"C-retaining": "C\nretain", "N-retaining": "N\nretain"}.get(name, name)
        for name in prototypes.archetype
    ]
    ax.set_xticks(range(len(prototypes)), labels, fontsize=7.4)
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")
        label.set_linespacing(0.90)
    ax.set_xlabel("Representative profile", fontsize=10.0, labelpad=5.0)
    ax.tick_params(length=0)
    for i in range(percentile.shape[0]):
        for j in range(percentile.shape[1]):
            ax.text(j, i, f"{percentile[i, j]:.2f}", ha="center", va="center", fontsize=8.0, color=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = ax.inset_axes([1.065, 0.17, 0.030, 0.66])
    cb = fig.colorbar(image, cax=cax)
    cb.set_label("Observed percentile", fontsize=8.8, fontweight="normal")
    cb.ax.tick_params(labelsize=8.0)
    return save_figure(
        fig,
        FIGURE_ROOT,
        "Fig07_carbon_nitrogen_decision",
        panel_grid=axes,
        visual_column_gap=0.045,
    )


def write_captions(outputs: dict[str, tuple[Path, Path]]) -> None:
    captions = """# Figure captions

## Figure 1 | CompostGATE workflow

Process records are aligned by an exact 20-field configuration identity, while
endpoint-specific initial states remain available to endpoint experts. Sparse
labels enter only their observed task losses. Inner out-of-fold predictions
route XGBoost, LightGBM and ExtraTrees experts. A gated independent residual head
corrects the expert output before cross-fitted residuals define an
overlap-shrunk signed task graph. A second no-harm gate applies graph transfer
only when calibration evidence improves error, otherwise preserving the
independent prediction. The two reported outputs are TC and TN losses with
uncertainty and applicability status for support-constrained decisions.

## Figure 2 | Heterogeneous and sparsely overlapping endpoint evidence

The upper-left plot shows unique observation counts across the seven endpoints;
TC and TN are the primary targets. The upper-right plot shows the number of
observed endpoints per exact process configuration. The lower-left heatmap
shows pairwise Jaccard overlap of endpoint availability. The lower-right
violins show the two primary loss distributions with median and interquartile
range.

## Figure 3 | Configuration-blocked predictive performance

The upper plots show outer out-of-fold CompostGATE predictions for TC and TN
loss. Hexagon intensity indicates local sample count and the dashed line denotes
identity. The lower-left plot shows R² with 95% profile-cluster bootstrap
intervals for XGBoost, the cross-fitted expert ensemble and CompostGATE. The
lower-right plot shows paired reduction in RMSE by CompostGATE; intervals are
profile-cluster bootstrap 95% intervals and Pr is the bootstrap probability of
improvement.

## Figure 4 | Selective expert routing and task transfer

The upper-left heatmap shows mean convex expert weights learned from inner
out-of-fold predictions. The upper-right network is the average signed residual
task graph; edge width represents absolute overlap-shrunk residual correlation.
The lower-left plot shows fold-specific TC and TN graph-transfer gates. A zero
graph gate exactly returns the independently gated prediction. The lower-right
plot shows fold RMSE normalized to the matched XGBoost fold for the model
ablations.

## Figure 5 | Calibrated uncertainty and applicability boundary

The upper-left plot compares nominal and empirical cross-fold residual interval
coverage, and the upper-right plot shows the distribution of 95% interval
widths. The lower-left plot relates standardized absolute error to configuration
novelty; lines are decile medians. The lower-right bars show MAE across core,
edge and outside-like support bins; numbers above bars are sample counts.

## Figure 6 | Cross-fitted process interpretation

The upper plots show held-out permutation importance for the TC and TN expert
skip branches. Category variables remain coded because no semantic dictionary
is available. The lower plots show cross-fitted response profiles for leading
adjustable variables over the observed P5-P95 range. Shading shows between-fold
variation. Curves are predictive associations and are not causal effects.

## Figure 7 | Uncertainty-aware carbon-nitrogen conservation envelope

The upper-left plot is the joint TC-TN loss map for configurations observed in
both endpoint tables; color indicates configuration novelty and outlined points
form the predicted Pareto boundary. The upper-right plot shows robust Pareto
profiles evaluated by upper 95% bounds. The lower-left plot shows standardized
process-variable shifts among robust Pareto profiles relative to all co-observed
configurations. The lower-right heatmap shows three observed decision
archetypes; cells show each process variable's percentile in the co-observed
evidence. These profiles are computational candidates, not experimentally
verified optima.
"""
    path = PROJECT_ROOT / "docs" / "figure_captions.md"
    path.write_text(captions, encoding="utf-8")
    manifest = {
        figure: {"png": str(paths[0].resolve()), "pdf": str(paths[1].resolve())}
        for figure, paths in outputs.items()
    }
    (TABLE_ROOT / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    setup_style()
    observations = pd.read_csv(PROCESSED_ROOT / "heterogeneous_observations.csv")
    figure_1_png = FIGURE_ROOT / "Fig01_CompostGATE_workflow.png"
    figure_1_pdf = FIGURE_ROOT / "Fig01_CompostGATE_workflow.pdf"
    figure_1_paths = (
        (figure_1_png, figure_1_pdf)
        if figure_1_png.exists() and figure_1_pdf.exists()
        else make_figure_1()
    )
    outputs = {
        "Figure 1": figure_1_paths,
        "Figure 2": make_figure_2(observations),
        "Figure 3": make_figure_3(),
        "Figure 4": make_figure_4(),
        "Figure 5": make_figure_5(),
        "Figure 6": make_figure_6(),
        "Figure 7": make_figure_7(),
    }
    write_captions(outputs)
    for figure, paths in outputs.items():
        print(figure, paths[0].name, paths[1].name)


if __name__ == "__main__":
    main()
