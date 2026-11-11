"""Shared regular-weight Nature-new style for the CompostGATE figure system."""

from __future__ import annotations

from pathlib import Path
import json
import string

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb
from matplotlib.transforms import Bbox
import numpy as np


NATURE_NEW = [
    "#DF9E9B",
    "#99BADF",
    "#D8E7CA",
    "#99CDCE",
    "#999ACD",
    "#FFD0E9",
    "#F6D58B",
    "#C7A3CC",
]
INK = "#24313A"
MUTED = "#66747C"
LIGHT = "#E7ECEF"
GRID = "#D7DEE2"
WHITE = "#FFFFFF"
TC_COLOR = NATURE_NEW[0]
TN_COLOR = NATURE_NEW[1]


def darken(color: str, factor: float = 0.70) -> str:
    return to_hex(np.clip(np.asarray(to_rgb(color)) * factor, 0.0, 1.0))


def lighten(color: str, amount: float = 0.72) -> str:
    rgb = np.asarray(to_rgb(color))
    return to_hex(rgb + (1.0 - rgb) * amount)


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.weight": "normal",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "axes.titlesize": 12.2,
            "axes.labelsize": 11.2,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "legend.fontsize": 9.6,
            "legend.title_fontsize": 9.8,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def style_axis(ax, grid: str | None = None) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(colors=INK, labelcolor=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6, alpha=0.72, zorder=0)


def panel_label(ax, label: str, x: float = -0.10, y: float = 1.05):
    return ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=13.0,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def density_cmap(color: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "density", [WHITE, lighten(color, 0.78), color, darken(color, 0.58)]
    )


def _panel_visual_bbox(ax, renderer) -> Bbox:
    """Return the complete visible footprint of one panel in display units."""
    candidates = [ax.get_tightbbox(renderer)]
    candidates.extend(child.get_tightbbox(renderer) for child in ax.child_axes)
    legend = ax.get_legend()
    if legend is not None and legend.get_visible():
        candidates.append(legend.get_window_extent(renderer))
    valid = [
        bbox
        for bbox in candidates
        if bbox is not None and np.all(np.isfinite(bbox.extents))
    ]
    if not valid:
        return ax.get_window_extent(renderer)
    return Bbox.union(valid)


def _panel_visual_bounds(fig, panel_grid) -> list[list[Bbox]]:
    """Measure panel footprints, including labels, legends, and inset colorbars."""
    axes = np.asarray(panel_grid, dtype=object)
    if axes.ndim != 2 or axes.size == 0:
        raise ValueError("panel_grid must be a non-empty two-dimensional axes array")
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    return [
        [
            _panel_visual_bbox(axes[row, col], renderer).transformed(to_figure)
            for col in range(axes.shape[1])
        ]
        for row in range(axes.shape[0])
    ]


def calibrate_panel_grid(fig, panel_grid, iterations: int = 6) -> None:
    """Align complete visible row/column boundaries, not only axes rectangles."""
    axes = np.asarray(panel_grid, dtype=object)
    if axes.ndim != 2 or axes.size == 0:
        raise ValueError("panel_grid must be a non-empty two-dimensional axes array")

    for _ in range(iterations):
        fig.canvas.draw()
        visual = _panel_visual_bounds(fig, axes)
        positions = [
            [axes[row, col].get_position() for col in range(axes.shape[1])]
            for row in range(axes.shape[0])
        ]

        row_bottoms = [max(visual[row][col].y0 for col in range(axes.shape[1])) for row in range(axes.shape[0])]
        row_tops = [min(visual[row][col].y1 for col in range(axes.shape[1])) for row in range(axes.shape[0])]
        column_lefts = [max(visual[row][col].x0 for row in range(axes.shape[0])) for col in range(axes.shape[1])]
        column_rights = [min(visual[row][col].x1 for row in range(axes.shape[0])) for col in range(axes.shape[1])]

        for row in range(axes.shape[0]):
            for col in range(axes.shape[1]):
                position = positions[row][col]
                footprint = visual[row][col]
                left = column_lefts[col] + (position.x0 - footprint.x0)
                right = column_rights[col] - (footprint.x1 - position.x1)
                bottom = row_bottoms[row] + (position.y0 - footprint.y0)
                top = row_tops[row] - (footprint.y1 - position.y1)
                if right <= left or top <= bottom:
                    raise RuntimeError("Visual-boundary calibration collapsed a panel")
                axes[row, col].set_position([left, bottom, right - left, top - bottom])


def compact_panel_columns(fig, panel_grid, visual_gap: float = 0.045) -> None:
    """Pack aligned columns by their complete visual footprints."""
    axes = np.asarray(panel_grid, dtype=object)
    if axes.ndim != 2 or axes.shape[1] < 2:
        return
    if visual_gap < 0:
        raise ValueError("visual_gap must be non-negative")

    fig.canvas.draw()
    visual = _panel_visual_bounds(fig, axes)
    column_lefts = [
        float(np.mean([visual[row][col].x0 for row in range(axes.shape[0])]))
        for col in range(axes.shape[1])
    ]
    column_rights = [
        float(np.mean([visual[row][col].x1 for row in range(axes.shape[0])]))
        for col in range(axes.shape[1])
    ]
    widths = [right - left for left, right in zip(column_lefts, column_rights)]
    overall_center = 0.5 * (column_lefts[0] + column_rights[-1])
    packed_width = sum(widths) + visual_gap * (axes.shape[1] - 1)
    target_left = overall_center - 0.5 * packed_width

    for col in range(axes.shape[1]):
        shift = target_left - column_lefts[col]
        for row in range(axes.shape[0]):
            position = axes[row, col].get_position()
            axes[row, col].set_position(
                [position.x0 + shift, position.y0, position.width, position.height]
            )
        target_left += widths[col] + visual_gap


def panel_grid_alignment_error(fig, panel_grid) -> dict[str, float]:
    """Return maximum full-footprint mismatch for row/column QA."""
    axes = np.asarray(panel_grid, dtype=object)
    visual = _panel_visual_bounds(fig, axes)
    row_bottom = max(float(np.ptp([visual[row][col].y0 for col in range(axes.shape[1])])) for row in range(axes.shape[0]))
    row_top = max(float(np.ptp([visual[row][col].y1 for col in range(axes.shape[1])])) for row in range(axes.shape[0]))
    column_left = max(float(np.ptp([visual[row][col].x0 for row in range(axes.shape[0])])) for col in range(axes.shape[1]))
    column_right = max(float(np.ptp([visual[row][col].x1 for row in range(axes.shape[0])])) for col in range(axes.shape[1]))
    return {
        "row_bottom": row_bottom,
        "row_top": row_top,
        "column_left": column_left,
        "column_right": column_right,
    }


def save_figure(
    fig,
    figure_root: Path,
    stem: str,
    panel_grid=None,
    visual_column_gap: float | None = None,
) -> tuple[Path, Path]:
    figure_root.mkdir(parents=True, exist_ok=True)
    png = figure_root / f"{stem}.png"
    pdf = figure_root / f"{stem}.pdf"
    panel_artists = []
    # Resolve constrained layout exactly once.  This prevents inset axes from
    # being repositioned differently during the second (vector) save pass.
    fig.canvas.draw()
    if panel_grid is not None:
        # Reserve a header above each complete panel footprint.  Labels stay
        # outside the data area and participate in the layout calculation.
        renderer = fig.canvas.get_renderer()
        for letter, ax in zip(string.ascii_lowercase, np.asarray(panel_grid).flat):
            bbox = _panel_visual_bbox(ax, renderer)
            x, y = ax.transAxes.inverted().transform((bbox.x0, bbox.y1 + fig.dpi * 0.06))
            panel_artists.append((ax, panel_label(ax, letter, x=float(x), y=float(y))))
        fig.canvas.draw()
    try:
        fig.set_layout_engine("none")
    except (AttributeError, RuntimeError):
        fig.set_constrained_layout(False)
    if panel_grid is not None:
        calibrate_panel_grid(fig, panel_grid)
        if visual_column_gap is not None:
            compact_panel_columns(fig, panel_grid, visual_gap=visual_column_gap)
        fig.canvas.draw()
        alignment_error = panel_grid_alignment_error(fig, panel_grid)
        max_error = max(alignment_error.values())
        if max_error > 2e-4:
            raise RuntimeError(f"Visual panel-boundary alignment failed: {alignment_error}")
        message = f"{stem}: maximum visible-boundary mismatch = {max_error:.3e}"
        if visual_column_gap is not None:
            axes = np.asarray(panel_grid, dtype=object)
            visual = _panel_visual_bounds(fig, axes)
            actual_gaps = [
                float(
                    np.mean([visual[row][col + 1].x0 for row in range(axes.shape[0])])
                    - np.mean([visual[row][col].x1 for row in range(axes.shape[0])])
                )
                for col in range(axes.shape[1] - 1)
            ]
            gap_error = max(abs(gap - visual_column_gap) for gap in actual_gaps)
            if gap_error > 2e-4:
                raise RuntimeError(
                    f"Visual column-gap calibration failed: {actual_gaps}"
                )
            message += "; visible column gaps = " + ", ".join(
                f"{gap:.3f}" for gap in actual_gaps
            )
        print(message)
    if panel_grid is not None:
        # Align the letter itself with the final complete panel boundary,
        # including long y tick labels; keep its reserved header height.
        renderer = fig.canvas.get_renderer()
        for ax, artist in panel_artists:
            bbox = _panel_visual_bbox(ax, renderer)
            x, y = ax.transAxes.inverted().transform((bbox.x0, bbox.y1))
            artist.set_position((float(x), float(y)))
            artist.set_verticalalignment("top")
        fig.canvas.draw()
    fig.savefig(png, dpi=600, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.035)
    if panel_grid is not None:
        # Adapted from nature-research-figures export_subfigures. Include inset
        # colorbars and outside legends in each panel's complete footprint.
        subdir = figure_root / "subfigures" / stem
        subdir.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        manifest = []
        for letter, ax in zip(string.ascii_lowercase, np.asarray(panel_grid).flat):
            bbox = _panel_visual_bbox(ax, renderer).transformed(fig.dpi_scale_trans.inverted())
            bbox = Bbox.from_extents(bbox.x0 - 0.025, bbox.y0 - 0.025, bbox.x1 + 0.025, bbox.y1 + 0.025)
            for extension in ("png", "pdf"):
                fig.savefig(subdir / f"{stem}_{letter}.{extension}", dpi=600, bbox_inches=bbox)
            manifest.append({"label": letter, "bbox_inches": list(bbox.extents)})
        (subdir / "panel_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plt.close(fig)
    return png, pdf
