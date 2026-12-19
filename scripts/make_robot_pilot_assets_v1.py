#!/usr/bin/env python3
"""Generate the K3 robot-pilot figure, paper macros, and traceability files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

from qcotrust.figures_v7 import (
    CORAL,
    HAZE,
    INK,
    MIST,
    PAPER,
    PERIWINKLE,
    SLATE,
    SPECTRAL,
    TEAL,
    VIOLET,
    _style,
)
from qcotrust.stats import bootstrap_ci


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotate_svg(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    source = re.sub(r"<text(\s+)", r'<text data-containment="free"\1', source)
    path.write_text(source, encoding="utf-8")


def save_figure(fig: plt.Figure, stem: Path) -> dict[str, str]:
    from matplotlib.text import Text
    for ax in fig.axes:
        ax.patch.set_visible(False)
    for text in fig.findobj(Text):
        text.set_fontsize(max(9.5, text.get_fontsize()))
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix(f".{suffix}")
        fig.savefig(path, dpi=300 if suffix == "png" else None, pad_inches=0)
        if suffix == "svg":
            annotate_svg(path)
        if not path.is_file() or path.stat().st_size < 1024:
            raise OSError(f"incomplete figure export: {path}")
        outputs[suffix] = str(path)
    plt.close(fig)
    return outputs


def panel_title(ax: plt.Axes, letter: str, title: str, *, y: float=1.055) -> None:
    ax.text(0.0, y, letter, transform=ax.transAxes, color=SPECTRAL,
            fontsize=10.8, fontweight="semibold", va="bottom")
    ax.text(0.085, y, title, transform=ax.transAxes, color=INK,
            fontsize=10.8, fontweight="semibold", va="bottom")


def draw_robot(ax: plt.Axes, x: float, y: float, color: str, scale: float = 1.0) -> None:
    width, height = 0.105 * scale, 0.075 * scale
    body = FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=PAPER, edgecolor=color, lw=1.25, zorder=5,
    )
    ax.add_patch(body)
    ax.add_patch(Circle((x - width * .22, y + height * .08), .010 * scale,
                        facecolor=color, edgecolor="none", zorder=6))
    ax.add_patch(Circle((x + width * .22, y + height * .08), .010 * scale,
                        facecolor=color, edgecolor="none", zorder=6))
    ax.add_patch(Circle((x - width * .28, y - height * .52), .012 * scale,
                        facecolor=INK, edgecolor=PAPER, lw=.5, zorder=6))
    ax.add_patch(Circle((x + width * .28, y - height * .52), .012 * scale,
                        facecolor=INK, edgecolor=PAPER, lw=.5, zorder=6))
    ax.plot([x, x], [y + height / 2, y + height * .72], color=color, lw=1.0, zorder=6)
    ax.add_patch(Circle((x, y + height * .78), .007 * scale,
                        facecolor=color, edgecolor="none", zorder=6))


def draw_supervisor(ax: plt.Axes, x: float, y: float) -> None:
    ax.add_patch(Circle((x, y + .055), .026, facecolor=PAPER,
                        edgecolor=VIOLET, lw=1.2, zorder=4))
    ax.add_patch(Arc((x, y - .015), .105, .105, theta1=20, theta2=160,
                     color=VIOLET, lw=1.3, zorder=4))
    ax.add_patch(Rectangle((x + .045, y - .035), .11, .075,
                           facecolor=MIST, edgecolor=VIOLET, lw=1.0, zorder=3))
    ax.plot([x + .06, x + .135], [y + .02, y + .02], color=PERIWINKLE, lw=1.0)
    ax.plot([x + .06, x + .12], [y, y], color=TEAL, lw=1.0)
    ax.plot([x + .06, x + .105], [y - .02, y - .02], color=SLATE, lw=.9)


def draw_no_radio(ax: plt.Axes, x: float, y: float) -> None:
    ax.add_patch(Arc((x, y), .08, .08, theta1=45, theta2=135, color=SLATE, lw=1.0))
    ax.add_patch(Arc((x, y), .12, .12, theta1=45, theta2=135, color=SLATE, lw=.9))
    ax.add_patch(Circle((x, y - .01), .008, facecolor=SLATE, edgecolor="none"))
    ax.plot([x - .055, x + .055], [y + .055, y - .055], color=CORAL, lw=1.6,
            solid_capstyle="round")


def draw_scene(ax: plt.Axes) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    panel_title(ax, "a", r"Human-supervised $K_3$ pilot")

    draw_supervisor(ax, .10, .80)
    ax.text(.02, .64, "human sets\nvalue/risk gate", fontsize=7.5,
            color=SLATE, ha="left", va="top", linespacing=1.15)
    ax.add_patch(FancyArrowPatch((.27, .79), (.40, .79), arrowstyle="-|>",
                                 mutation_scale=8, color=HAZE, lw=1.0))

    ax.add_patch(Circle((.46, .82), .026, facecolor=PAPER, edgecolor=SPECTRAL, lw=1.2))
    ax.add_patch(Circle((.56, .82), .026, facecolor=PAPER, edgecolor=TEAL, lw=1.2))
    ax.add_patch(Arc((.51, .82), .11, .08, theta1=0, theta2=180,
                     color=PERIWINKLE, lw=1.2))
    ax.add_patch(Arc((.51, .82), .11, .08, theta1=180, theta2=360,
                     color=PERIWINKLE, lw=1.2))
    ax.text(.56, .70, "pre-shared pair", fontsize=7.4,
            color=SLATE, ha="center", va="top")

    triangle = np.array([[.47, .20], [.86, .20], [.665, .55]])
    ax.add_patch(Polygon(triangle, closed=True, fill=False, edgecolor=HAZE, lw=1.4))
    for px, py in triangle:
        ax.add_patch(Circle((px, py), .018, facecolor=PAPER, edgecolor=SLATE, lw=1.0, zorder=2))
    draw_robot(ax, .49, .28, SPECTRAL, .88)
    draw_robot(ax, .82, .28, TEAL, .88)
    ax.add_patch(Circle((.665, .55), .031, facecolor=PAPER, edgecolor=CORAL, lw=1.6, zorder=3))
    ax.add_patch(Circle((.665, .55), .010, facecolor=CORAL, edgecolor="none", zorder=4))
    ax.add_patch(FancyArrowPatch((.54, .31), (.64, .50), connectionstyle="arc3,rad=.12",
                                 arrowstyle="-|>", mutation_scale=8, color=SPECTRAL, lw=1.1))
    ax.add_patch(FancyArrowPatch((.78, .31), (.69, .50), connectionstyle="arc3,rad=-.12",
                                 arrowstyle="-|>", mutation_scale=8, color=TEAL, lw=1.1))
    draw_no_radio(ax, .66, .33)
    ax.text(.60, -.025, "one local move · no message\naudit after mission",
            fontsize=7.15, color=INK, ha="center", va="bottom", linespacing=1.42)


def draw_protocol_bounds(ax: plt.Axes, bounds: pd.DataFrame) -> None:
    panel_title(ax, "b", "Communication controls")
    order = [
        "classical_no_communication",
        "ideal_quantum_no_communication",
        "classical_one_way_one_bit",
        "classical_one_bit_each_way",
        "classical_full_location_sharing",
    ]
    labels = [
        "Classic · no comm",
        "Quantum · no comm",
        "Classic · A→B bit",
        "Classic · two bits",
        "Classic · locations",
    ]
    colors = [SLATE, SPECTRAL, TEAL, TEAL, TEAL]
    markers = ["o", "D", "s", "s", "s"]
    data = bounds.set_index("protocol").loc[order]
    y = np.arange(len(order))[::-1]
    baseline = float(data.loc["classical_no_communication", "success_probability"])
    ax.axvline(baseline, color=SLATE, lw=.9, ls=(0, (2, 2)), alpha=.8, zorder=0)
    for yy, value, color, marker in zip(y, data.success_probability, colors, markers):
        line_end = .84 if value > .98 else value
        ax.plot([.52, line_end], [yy, yy], color=HAZE, lw=1.0, zorder=1)
        ax.scatter(value, yy, s=36, marker=marker, facecolor=PAPER,
                   edgecolor=color, linewidth=1.35, zorder=3)
        label_x = value - .055 if value > .98 else value + .055
        ax.text(label_x, yy, f"{value:.3f}", fontsize=8.2,
                va="center", ha="right" if value > .98 else "left", color=INK)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xlim(.52, 1.085)
    ax.set_ylim(-.7, 4.65)
    ax.set_xlabel("One-step rendezvous probability")
    ax.set_xticks([.55, .70, .85, 1.00])
    ax.tick_params(length=2.3, width=.7, color=HAZE, pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(HAZE)
    ax.text(.55, 1.20, r"ideal gain $=1/36$", transform=ax.transAxes,
            fontsize=9.5, color=SPECTRAL, ha="center")


def mean_ci(values: np.ndarray, key: str) -> tuple[float, float, float]:
    values = values[np.isfinite(values)]
    mean = float(np.mean(values))
    low, high = bootstrap_ci(values, key, draws=5000)
    return mean, low, high


def draw_resource_results(ax: plt.Axes, seed_metrics: pd.DataFrame) -> None:
    panel_title(ax, "c", "Resource-adjusted pilot", y=1.48)
    centers = np.asarray(sorted(seed_metrics.visibility_center.unique()), dtype=float)
    deltas, delta_low, delta_high = [], [], []
    rates, rate_low, rate_high = [], [], []
    for center in centers:
        group = seed_metrics[np.isclose(seed_metrics.visibility_center, center)]
        mean, low, high = mean_ci(group.net_utility_delta.to_numpy(float), f"robot|delta|{center}")
        deltas.append(mean); delta_low.append(low); delta_high.append(high)
        mean, low, high = mean_ci(group.pair_use_rate.to_numpy(float), f"robot|use|{center}")
        rates.append(mean); rate_low.append(low); rate_high.append(high)
    deltas = np.asarray(deltas); delta_low = np.asarray(delta_low); delta_high = np.asarray(delta_high)
    rates = np.asarray(rates); rate_low = np.asarray(rate_low); rate_high = np.asarray(rate_high)

    ax.axhline(0.0, color=INK, lw=.85, alpha=.7, zorder=0)
    ax.errorbar(
        centers, deltas, yerr=np.vstack([deltas-delta_low, delta_high-deltas]),
        color=SPECTRAL, lw=1.35, marker="o", ms=4.2, mfc=PAPER, mec=SPECTRAL,
        mew=1.1, capsize=2.0, zorder=3,
    )
    ax.set_xlim(.892, 1.008)
    ax.set_ylim(-.001, .0152)
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{item:.2f}" for item in centers])
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_xlabel("Pair-visibility center")
    ax.set_ylabel("Full − classical net utility", color=SPECTRAL)
    ax.tick_params(axis="y", colors=SPECTRAL)
    ax.tick_params(length=2.3, width=.7, color=HAZE, pad=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(HAZE)
    ax.spines["bottom"].set_color(HAZE)

    other = ax.twinx()
    other.errorbar(
        centers, 100.0*rates,
        yerr=np.vstack([100.0*(rates-rate_low), 100.0*(rate_high-rates)]),
        color=TEAL, lw=1.15, ls=(0, (3, 2)), marker="D", ms=3.8,
        mfc=PAPER, mec=TEAL, mew=1.0, capsize=2.0, zorder=2,
    )
    other.set_ylim(-3, 66)
    other.set_yticks([0, 20, 40, 60])
    other.tick_params(axis="y", colors=TEAL, length=2.3, width=.7, pad=3)
    other.spines["top"].set_visible(False)
    other.spines["left"].set_visible(False)
    other.spines["right"].set_color(HAZE)

    threshold = float(seed_metrics.break_even_visibility.iloc[0])
    cost = float(seed_metrics.quantum_incremental_cost.iloc[0])
    ax.text(.02, 1.30, "○ utility", transform=ax.transAxes, fontsize=9.5,
            color=SPECTRAL, va="top")
    ax.text(.32, 1.30, "◇ pair use (%)", transform=ax.transAxes, fontsize=9.5,
            color=TEAL, va="top")
    ax.text(.02, 1.10, rf"gate: $\nu>{threshold:.3f}$ · $c={cost:.3f}$",
            transform=ax.transAxes, fontsize=7.45, color=SLATE, va="top")
    ax.text(.55, 1.10, r"$v=2$ · high risk · 30 seeds", transform=ax.transAxes,
            fontsize=7.45, color=SLATE, va="top")


def make_figure(bounds: pd.DataFrame, seed_metrics: pd.DataFrame, output_dir: Path) -> dict[str, str]:
    _style()
    plt.rcParams.update({
        "font.size": 8.6,
        "axes.labelsize": 8.7,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
    })
    fig = plt.figure(figsize=(7.2, 5.6))
    draw_scene(fig.add_axes([.025,.54,.37,.34]))
    draw_protocol_bounds(fig.add_axes([.61,.57,.32,.31]), bounds)
    draw_resource_results(fig.add_axes([.15,.18,.70,.20]), seed_metrics)
    fig.text(.5, .055,
             "Pilot scope: labelled K3 · one synchronous move · check-later · exact expected scoring; no robot or QPU was run.",
             ha="center", va="center", fontsize=7.8, color=SLATE)
    return save_figure(fig, output_dir / "fig_robot_rendezvous_pilot_v75")


def write_macros(bounds: pd.DataFrame, seed_metrics: pd.DataFrame, path: Path) -> None:
    data = bounds.set_index("protocol")
    classical = float(data.loc["classical_no_communication", "success_probability"])
    quantum = float(data.loc["ideal_quantum_no_communication", "success_probability"])
    threshold = float(seed_metrics.break_even_visibility.iloc[0])
    def at(center: float, column: str) -> float:
        return float(seed_metrics[np.isclose(seed_metrics.visibility_center, center)][column].mean())
    lines = [
        "% Generated from results/robot_pilot_v1; do not edit by hand.",
        f"\\newcommand{{\\RobotClassicalSuccess}}{{{classical:.4f}}}",
        f"\\newcommand{{\\RobotIdealSuccess}}{{{quantum:.4f}}}",
        f"\\newcommand{{\\RobotIdealDelta}}{{{quantum-classical:+.4f}}}",
        f"\\newcommand{{\\RobotNoiseThreshold}}{{{8.0/9.0:.3f}}}",
        f"\\newcommand{{\\RobotValueThreshold}}{{{threshold:.3f}}}",
        f"\\newcommand{{\\RobotOneWaySuccess}}{{{float(data.loc['classical_one_way_one_bit', 'success_probability']):.4f}}}",
        f"\\newcommand{{\\RobotTwoWaySuccess}}{{{float(data.loc['classical_one_bit_each_way', 'success_probability']):.4f}}}",
        f"\\newcommand{{\\RobotNinetySixDelta}}{{{at(.96, 'net_utility_delta'):+.4f}}}",
        f"\\newcommand{{\\RobotNinetySixUse}}{{{100*at(.96, 'pair_use_rate'):.1f}\\%}}",
        f"\\newcommand{{\\RobotPerfectDelta}}{{{at(1.0, 'net_utility_delta'):+.4f}}}",
        f"\\newcommand{{\\RobotPerfectUse}}{{{100*at(1.0, 'pair_use_rate'):.1f}\\%}}",
        "\\newcommand{\\RobotPilotSeeds}{30}",
        "\\newcommand{\\RobotPilotMissions}{20{,}000}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/robot_pilot_v1")
    parser.add_argument("--output", default="figures_v7")
    parser.add_argument("--artifacts", default="artifacts/robot_pilot_v1")
    args = parser.parse_args()

    results = Path(args.results)
    output = Path(args.output)
    artifacts = Path(args.artifacts)
    bounds = pd.read_csv(results / "protocol_bounds.csv")
    seed_metrics = pd.read_csv(results / "seed_metrics.csv")
    exports = make_figure(bounds, seed_metrics, output)
    macro_path = artifacts / "robot_pilot_macros.tex"
    write_macros(bounds, seed_metrics, macro_path)

    mapping = {
        "figure": "fig_robot_rendezvous_pilot_v75",
        "input_files": {
            "protocol_bounds": str(results / "protocol_bounds.csv"),
            "seed_metrics": str(results / "seed_metrics.csv"),
            "config": str(results / "config_resolved.json"),
        },
        "input_sha256": {
            name: sha256(Path(path))
            for name, path in {
                "protocol_bounds": results / "protocol_bounds.csv",
                "seed_metrics": results / "seed_metrics.csv",
                "config": results / "config_resolved.json",
            }.items()
        },
        "exports": exports,
        "export_sha256": {name: sha256(Path(path)) for name, path in exports.items()},
        "panels": {
            "a": "original vector technical scene; illustrative protocol architecture",
            "b": "exact enumeration and literature closed-form success probabilities",
            "c": "30-seed finite-pair-stock simulation with exact expected scoring",
        },
        "evidence_scope": "synthetic pilot; no robot, QPU, network, or human participant",
    }
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "source_data_mapping_robot_pilot_v1.json").write_text(
        json.dumps(mapping, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote robot-pilot assets to {output} and {artifacts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
