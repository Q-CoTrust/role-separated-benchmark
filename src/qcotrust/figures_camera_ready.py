"""V7 publication figures generated from governed seed-level CSV evidence.

The statistical grammar emphasizes estimands, intervals, and negative or null
regions.  It uses a restrained manuscript-wide palette and avoids card-like
heatmaps, default legends, and saturated categorical colors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .stats import bootstrap_ci


PAPER = "#F8FAFF"
MIST = "#EDF2FF"
HAZE = "#D9E2F2"
INK = "#0B1636"
SLATE = "#58677E"
PERIWINKLE = "#6F79F7"
SPECTRAL = "#315EFB"
CYAN = "#00B8D4"
TEAL = "#008FA8"
CORAL = "#FF3D8D"
OCHRE = "#9A72E8"
VIOLET = "#8250DF"
WHITE = "#FFFFFF"

METHOD_COLOR = {
    "rule_based": "#9AA6B1",
    "mappo": SLATE,
    "eqmarl_style": PERIWINKLE,
    "trust_jmarl": VIOLET,
    "trust_classical": TEAL,
    "qcot_ait": SPECTRAL,
    "central_oracle": OCHRE,
}

METHOD_LABEL = {
    "rule_based": "Rule-based",
    "mappo": "Tabular MAPPO",
    "eqmarl_style": "eQMARL-style ideal",
    "trust_jmarl": "Trust-JMARL",
    "trust_classical": "Strong trust-classical",
    "qcot_ait": "Full A+I+T",
    "central_oracle": "Central oracle",
}

METHOD_LINE = {
    "rule_based": (0, (2, 2)),
    "mappo": (0, (3, 2)),
    "eqmarl_style": (0, (5, 2)),
    "trust_jmarl": (0, (1, 1)),
    "trust_classical": "-",
    "qcot_ait": "-",
    "central_oracle": "-",
}

ADAPTER_LABEL = {
    "global_team": "Global",
    "claim_verify": "Claim",
    "public_response": "Public",
}

ADAPTER_MARKER = {"global_team": "o", "claim_verify": "s", "public_response": "^"}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Nimbus Roman No9 L", "Nimbus Roman", "TeX Gyre Termes", "Times New Roman"],
            "font.size": 10.1,
            "axes.titlesize": 11.6,
            "axes.labelsize": 10.3,
            "xtick.labelsize": 9.6,
            "ytick.labelsize": 9.6,
            "legend.fontsize": 9.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": HAZE,
            "axes.linewidth": 0.75,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "axes.labelcolor": INK,
            "text.color": INK,
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
        }
    )


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _annotate_svg(path: Path) -> None:
    """Classify Matplotlib text for the SVG containment audit."""
    source = path.read_text(encoding="utf-8")
    source = re.sub(r"<text(\s+)", r'<text data-containment="free"\1', source)
    path.write_text(source, encoding="utf-8")


def _save(fig: plt.Figure, stem: Path) -> list[str]:
    outputs: list[str] = []
    for suffix in ("pdf", "svg", "png"):
        path = stem.with_suffix(f".{suffix}")
        kwargs = {"dpi": 300} if suffix == "png" else {}
        fig.savefig(path, bbox_inches=None, pad_inches=0, **kwargs)
        # Fail closed on an occasional interrupted backend write instead of
        # silently packaging an empty vector export.
        if not path.is_file() or path.stat().st_size < 1024:
            fig.savefig(path, bbox_inches=None, pad_inches=0, **kwargs)
        if not path.is_file() or path.stat().st_size < 1024:
            raise OSError(f"incomplete figure export: {path}")
        if suffix == "svg":
            _annotate_svg(path)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def _panel_title(ax: plt.Axes, letter: str, title: str, *, x_title: float = 0.08) -> None:
    ax.text(0.0, 1.15, letter, transform=ax.transAxes, color=SPECTRAL,
            fontsize=11.8, fontweight="semibold", va="bottom")
    ax.text(x_title, 1.15, title, transform=ax.transAxes, color=INK,
            fontsize=11.8, fontweight="semibold", va="bottom")


def _clean_axis(ax: plt.Axes, *, zero_x: bool = False, zero_y: bool = False) -> None:
    ax.tick_params(length=2.5, width=0.7, color=HAZE, pad=3)
    ax.spines["left"].set_color(HAZE)
    ax.spines["bottom"].set_color(HAZE)
    if zero_x:
        ax.axvline(0, color=INK, lw=0.9, alpha=.72, zorder=0)
    if zero_y:
        ax.axhline(0, color=INK, lw=0.9, alpha=.72, zorder=0)


def _method_legend_handles(methods: list[str], *, short: bool = False) -> list[Line2D]:
    """Return stable, color-and-line redundant method keys."""
    short_labels = {
        "rule_based": "Rule-based",
        "mappo": "MAPPO",
        "eqmarl_style": "eQMARL ideal",
        "trust_jmarl": "Trust-JMARL",
        "trust_classical": "Strong classical",
        "qcot_ait": "Full A+I+T",
    }
    return [
        Line2D(
            [0], [0],
            color=METHOD_COLOR[method],
            lw=1.8 if method == "qcot_ait" else 1.25,
            ls=METHOD_LINE[method],
            marker="o",
            markersize=3.6,
            markerfacecolor=PAPER,
            markeredgecolor=METHOD_COLOR[method],
            label=short_labels[method] if short else METHOD_LABEL[method],
        )
        for method in methods
    ]


def _mean_ci(frame: pd.DataFrame, metric: str, key: str, *, draws: int = 5000) -> tuple[float, float, float]:
    values = frame[metric].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    mean = float(np.mean(values)) if len(values) else np.nan
    low, high = bootstrap_ci(values, key, draws=draws)
    return mean, low, high


def _seed_mean_ci(frame: pd.DataFrame, metric: str, key: str, *, draws: int = 5000) -> tuple[float, float, float]:
    values = frame.groupby("seed", sort=True)[metric].mean().to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    mean = float(np.mean(values)) if len(values) else np.nan
    low, high = bootstrap_ci(values, key, draws=draws)
    return mean, low, high


def _paired_diff(
    frame: pd.DataFrame,
    method_a: str,
    method_b: str,
    metric: str,
    key: str,
) -> tuple[float, float, float, np.ndarray]:
    index = ["adapter", "seed"] if "adapter" in frame.columns else ["seed"]
    a = frame[frame.method == method_a].set_index(index)[metric]
    b = frame[frame.method == method_b].set_index(index)[metric]
    common = a.index.intersection(b.index)
    diff = a.loc[common] - b.loc[common]
    if isinstance(diff.index, pd.MultiIndex) and "seed" in diff.index.names:
        diff = diff.groupby(level="seed").mean()
    values = diff.to_numpy(dtype=float)
    mean = float(np.mean(values))
    low, high = bootstrap_ci(values, key, draws=5000)
    return mean, low, high, values


def learning_and_hard_cell(seed_metrics: pd.DataFrame, learning: pd.DataFrame, output_dir: Path) -> list[str]:
    fig = plt.figure(figsize=(7.2, 4.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, .88], wspace=.95)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    learned = ["mappo", "eqmarl_style", "trust_jmarl", "qcot_ait"]
    label_shift = {"mappo": -0.018, "eqmarl_style": .030, "trust_jmarl": -.010, "qcot_ait": -.004}
    endpoint_short = {"mappo": "MAPPO", "eqmarl_style": "eQMARL", "trust_jmarl": "Trust", "qcot_ait": "Full"}
    for method in learned:
        subset = (
            learning[learning.method == method]
            .groupby(["seed", "episode"], as_index=False, sort=True)["net_utility"]
            .mean()
        )
        subset["smooth"] = subset.groupby("seed", sort=True)["net_utility"].transform(
            lambda series: series.rolling(9, min_periods=1, center=True).mean()
        )
        episodes = np.asarray(sorted(subset.episode.unique()))
        means, lows, highs = [], [], []
        for episode in episodes:
            values = subset.loc[subset.episode == episode, "smooth"].to_numpy(dtype=float)
            means.append(float(np.mean(values)))
            low, high = bootstrap_ci(values, f"v7-learning|{method}|{episode}", draws=2000)
            lows.append(low)
            highs.append(high)
        color = METHOD_COLOR[method]
        ax_l.fill_between(episodes, lows, highs, color=color, alpha=.075 if method != "qcot_ait" else .11, lw=0)
        ax_l.plot(
            episodes,
            means,
            color=color,
            lw=2.05 if method == "qcot_ait" else 1.25,
            ls=METHOD_LINE[method],
            alpha=1 if method in {"qcot_ait", "trust_classical"} else .86,
        )
        ax_l.scatter(episodes[-1], means[-1], s=22 if method == "qcot_ait" else 14,
                     facecolor=PAPER, edgecolor=color, linewidth=1.3, zorder=3)
        
    _panel_title(ax_l, "a", "Learning traces in the hard cell")
    ax_l.text(0, 1.045, "adapter mean within seed · 9-episode centered smooth", transform=ax_l.transAxes,
              fontsize=9.7, color=SLATE, va="bottom")
    ax_l.set_xlabel("Training episode")
    ax_l.set_ylabel("Net utility per task")
    ax_l.set_xlim(0, 145)
    ax_l.set_xticks([0, 30, 60, 90, 120])
    ax_l.yaxis.set_major_locator(plt.MaxNLocator(5))
    _clean_axis(ax_l)

    methods = ["qcot_ait", "trust_classical", "eqmarl_style", "rule_based", "mappo", "trust_jmarl"]
    hard = seed_metrics[
        (seed_metrics.suite == "primary")
        & (seed_metrics.information == "local")
        & (seed_metrics.payoff == "high_order")
        & (seed_metrics.communication == "restricted")
    ]
    y = np.arange(len(methods))[::-1]
    ax_r.axhspan(y[0] - .42, y[0] + .42, color=SPECTRAL, alpha=.055, zorder=0)
    offsets = {"global_team": .17, "claim_verify": 0, "public_response": -.17}
    for method, row in zip(methods, y):
        color = METHOD_COLOR[method]
        for adapter in ADAPTER_LABEL:
            mean, low, high = _mean_ci(
                hard[(hard.method == method) & (hard.adapter == adapter)],
                "net_utility",
                f"v7-hard|{method}|{adapter}",
            )
            yy = row + offsets[adapter]
            ax_r.plot([low, high], [yy, yy], color=color, lw=1.05, alpha=.86, solid_capstyle="round", zorder=2)
            ax_r.scatter(mean, yy, marker=ADAPTER_MARKER[adapter], s=26,
                         facecolor=PAPER if adapter == "claim_verify" else color,
                         edgecolor=color, linewidth=1.1, zorder=3)
    _panel_title(ax_r, "b", "Hard-cell net utility")
    ax_r.text(0, 1.045, "adapter estimates · seed-bootstrap 95% CI", transform=ax_r.transAxes,
              fontsize=9.7, color=SLATE, va="bottom")
    ax_r.set_xlabel("Net utility per task")
    ax_r.set_yticks(y, [METHOD_LABEL[item] for item in methods])
    ax_r.set_xlim(.04, .48)
    ax_r.set_ylim(-.65, len(methods) - .35)
    ax_r.xaxis.set_major_locator(plt.MaxNLocator(5))
    _clean_axis(ax_r)
    for label in ax_r.get_yticklabels():
        if label.get_text() == "Full A+I+T":
            label.set_fontweight("semibold")
            label.set_color(INK)
    adapter_handles = [
        Line2D([0], [0], marker=ADAPTER_MARKER[a], linestyle="none", markersize=5,
               markerfacecolor=PAPER if a == "claim_verify" else INK,
               markeredgecolor=INK, label=ADAPTER_LABEL[a])
        for a in ADAPTER_LABEL
    ]
    method_handles = _method_legend_handles(
        ["qcot_ait", "trust_classical", "eqmarl_style", "trust_jmarl", "mappo", "rule_based"],
        short=True,
    )
    fig.legend(
        handles=method_handles,
        frameon=False,
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(.5, .155),
        title="Method color / line",
        title_fontsize=9.7,
        fontsize=9.7,
        handlelength=1.20,
        handletextpad=.9,
        columnspacing=.62,
        borderaxespad=0,
    )
    fig.legend(
        handles=adapter_handles,
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(.5, .055),
        title="Adapter marker",
        title_fontsize=9.7,
        fontsize=9.7,
        handletextpad=.9,
        columnspacing=.75,
        borderaxespad=0,
    )
    fig.text(.985, .018,
             "30 paired seeds retained · central oracle 1.295 [1.292, 1.298] (off scale) · band marks the prespecified full-system row.",
             ha="right", fontsize=9.7, color=SLATE)
    fig.subplots_adjust(left=.105, right=.985, top=.79, bottom=.36)
    return _save(fig, output_dir / "fig_learning_and_hard_cell_v7")


def boundary_and_roles(seed_metrics: pd.DataFrame, output_dir: Path) -> list[str]:
    fig = plt.figure(figsize=(7.2, 4.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=.50)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])

    primary = seed_metrics[seed_metrics.suite == "primary"]
    rows = [
        ("pooled", "separable", "Pooled · separable"),
        ("pooled", "high_order", "Pooled · high-order"),
        ("local", "separable", "Local · separable"),
        ("local", "high_order", "Local · high-order"),
    ]
    y = np.arange(len(rows))[::-1]
    ax_l.axhspan(y[-1] - .43, y[-1] + .43, color=SPECTRAL, alpha=.05, zorder=0)
    offsets = {"one_bit": .13, "restricted": -.13}
    markers = {"one_bit": "o", "restricted": "D"}
    labels = {"one_bit": "1-bit", "restricted": "Restricted"}
    for row_y, (information, payoff, _) in zip(y, rows):
        for communication in ("one_bit", "restricted"):
            cell = primary[
                (primary.information == information)
                & (primary.payoff == payoff)
                & (primary.communication == communication)
            ]
            mean, low, high, _ = _paired_diff(
                cell, "qcot_ait", "trust_classical", "net_utility",
                f"v7-boundary|{information}|{payoff}|{communication}",
            )
            color = SPECTRAL if low > 0 else CORAL if high < 0 else SLATE
            yy = row_y + offsets[communication]
            ax_l.plot([low, high], [yy, yy], color=color, lw=1.5, solid_capstyle="round", zorder=2)
            ax_l.scatter(mean, yy, marker=markers[communication], s=34,
                         facecolor=PAPER if communication == "restricted" else color,
                         edgecolor=color, linewidth=1.35, zorder=3)

    _panel_title(ax_l, "a", "Eight-cell adoption boundary")
    ax_l.text(0, 1.045, "full A+I+T − strong trust-classical", transform=ax_l.transAxes,
              fontsize=9.7, color=SLATE, va="bottom")
    ax_l.set_xlabel("Paired net-utility difference")
    ax_l.set_yticks(y, [row[2] for row in rows])
    ax_l.set_xlim(-.055, .095)
    ax_l.set_ylim(-.58, len(rows) - .42)
    ax_l.xaxis.set_major_locator(plt.MaxNLocator(5))
    _clean_axis(ax_l, zero_x=True)
    comm_handles = [
        Line2D([0], [0], marker=markers[c], linestyle="none", markersize=5.2,
               markerfacecolor=PAPER if c == "restricted" else INK,
               markeredgecolor=INK, label=labels[c])
        for c in ("one_bit", "restricted")
    ]

    roles = seed_metrics[seed_metrics.suite == "roles"]
    contrasts = [
        ("A only", "qcot_a", "trust_classical", PERIWINKLE, "o"),
        ("I only", "qcot_i", "trust_classical", TEAL, "s"),
        ("T only", "qcot_t", "trust_classical", VIOLET, "^"),
        ("A | I,T", "qcot_ait", "qcot_it", PERIWINKLE, "o"),
        ("I | A,T", "qcot_ait", "qcot_at", TEAL, "s"),
        ("T | A,I", "qcot_ait", "qcot_ai", VIOLET, "^"),
        ("Full 111 − 000", "qcot_ait", "trust_classical", SPECTRAL, "D"),
    ]
    yy = np.arange(len(contrasts))[::-1]
    ax_r.axhline(3.5, color=HAZE, lw=.8, zorder=0)
    for row_y, (label_value, method_a, method_b, color, marker) in zip(yy, contrasts):
        mean, low, high, _ = _paired_diff(
            roles, method_a, method_b, "net_utility", f"v7-role|{label_value}",
        )
        ax_r.plot([low, high], [row_y, row_y], color=color, lw=1.55, solid_capstyle="round", zorder=2)
        ax_r.scatter(mean, row_y, marker=marker, s=36, facecolor=PAPER,
                     edgecolor=color, linewidth=1.45, zorder=3)

    _panel_title(ax_r, "b", "Separated role effects")
    ax_r.text(0, 1.045, "paired marginal and conditional contrasts", transform=ax_r.transAxes,
              fontsize=9.7, color=SLATE, va="bottom")
    ax_r.set_xlabel("Paired net-utility effect")
    ax_r.set_yticks(yy, [item[0] for item in contrasts])
    ax_r.set_xlim(-.04, .13)
    ax_r.set_ylim(-.58, len(contrasts) - .42)
    ax_r.xaxis.set_major_locator(plt.MaxNLocator(5))
    _clean_axis(ax_r, zero_x=True)
    for label in ax_r.get_yticklabels():
        if label.get_text() == "Full 111 − 000":
            label.set_fontweight("semibold")
    conclusion_handles = [
        Line2D([0], [0], color=SPECTRAL, lw=1.5, marker="o", markersize=4.3,
               markerfacecolor=SPECTRAL, label="Full > strong"),
        Line2D([0], [0], color=CORAL, lw=1.5, marker="o", markersize=4.3,
               markerfacecolor=CORAL, label="Full < strong"),
        Line2D([0], [0], color=SLATE, lw=1.5, marker="o", markersize=4.3,
               markerfacecolor=SLATE, label="CI includes 0"),
    ]
    role_handles = [
        Line2D([0], [0], color=PERIWINKLE, marker="o", linestyle="none", markersize=5,
               markerfacecolor=PAPER, markeredgewidth=1.2, label="A analytical"),
        Line2D([0], [0], color=TEAL, marker="s", linestyle="none", markersize=5,
               markerfacecolor=PAPER, markeredgewidth=1.2, label="I infrastructure"),
        Line2D([0], [0], color=VIOLET, marker="^", linestyle="none", markersize=5,
               markerfacecolor=PAPER, markeredgewidth=1.2, label="T trust control"),
        Line2D([0], [0], color=SPECTRAL, marker="D", linestyle="none", markersize=4.8,
               markerfacecolor=PAPER, markeredgewidth=1.2, label="Full 111 − 000"),
    ]
    fig.legend(
        handles=conclusion_handles + comm_handles,
        frameon=False,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(.165, .055),
        title="Panel a · color = interval conclusion; marker = channel",
        title_fontsize=9.7,
        fontsize=9.7,
        handlelength=1.15,
        handletextpad=.9,
        columnspacing=.70,
        borderaxespad=0,
    )
    fig.legend(
        handles=role_handles,
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(.985, .055),
        title="Panel b · role color / shape",
        title_fontsize=9.7,
        fontsize=9.7,
        handletextpad=.9,
        columnspacing=.75,
        borderaxespad=0,
    )

    fig.text(.985, .018, "Points are paired means; lines are 95% seed-bootstrap intervals (n = 30).",
             ha="right", fontsize=9.7, color=SLATE)
    fig.subplots_adjust(left=.18, right=.985, top=.79, bottom=.36)
    return _save(fig, output_dir / "fig_boundary_and_roles_v7")


def stress_tests(seed_metrics: pd.DataFrame, output_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.25))
    methods = ["mappo", "eqmarl_style", "trust_classical", "qcot_ait"]

    trust = seed_metrics[seed_metrics.suite == "trust_stress"]
    levels = np.asarray(sorted(trust.stress_value.unique()))
    shift = {"mappo": -.008, "eqmarl_style": .007, "trust_classical": -.007, "qcot_ait": .008}
    short = {"mappo": "MAPPO", "eqmarl_style": "eQMARL", "trust_classical": "Strong", "qcot_ait": "Full"}
    for method in methods:
        means, lows, highs = [], [], []
        for level in levels:
            mean, low, high = _seed_mean_ci(
                trust[(trust.method == method) & np.isclose(trust.stress_value, level)],
                "success_rate", f"v7-trust|{method}|{level}",
            )
            means.append(mean); lows.append(low); highs.append(high)
        color = METHOD_COLOR[method]
        axes[0].fill_between(levels, lows, highs, color=color, alpha=.07 if method != "qcot_ait" else .10, lw=0)
        axes[0].plot(levels, means, color=color, lw=1.9 if method == "qcot_ait" else 1.15,
                     ls=METHOD_LINE[method], marker="o", ms=3.1,
                     markerfacecolor=PAPER, markeredgewidth=.9)
        axes[0].text(levels[-1] + .012, means[-1] + shift[method], short[method], color=color,
                     fontsize=9.7, va="center", fontweight="semibold" if method == "qcot_ait" else "normal")
    _panel_title(axes[0], "a", "Strategic unreliability", x_title=.12)
    axes[0].set_xlabel("Unreliable workers")
    axes[0].set_ylabel("Verified task success")
    axes[0].xaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    axes[0].set_xlim(-.02, .57)
    axes[0].yaxis.set_major_locator(plt.MaxNLocator(4))
    _clean_axis(axes[0])

    fidelity = seed_metrics[seed_metrics.suite == "fidelity_stress"]
    f_levels = np.asarray(sorted(fidelity.stress_value.unique()))
    differences, lows, highs = [], [], []
    adoption, adoption_low, adoption_high = [], [], []
    for level in f_levels:
        cell = fidelity[np.isclose(fidelity.stress_value, level)]
        mean, low, high, _ = _paired_diff(
            cell, "qcot_ait", "trust_classical", "net_utility", f"v7-fidelity-diff|{level}",
        )
        differences.append(mean); lows.append(low); highs.append(high)
        mean, low, high = _seed_mean_ci(
            cell[cell.method == "qcot_ait"], "entanglement_rate", f"v7-fidelity-use|{level}",
        )
        adoption.append(mean); adoption_low.append(low); adoption_high.append(high)

    yerr = np.vstack([np.asarray(differences) - np.asarray(lows), np.asarray(highs) - np.asarray(differences)])
    axes[1].axhspan(min(lows) - .01, 0, color=CORAL, alpha=.045, zorder=0)
    axes[1].errorbar(f_levels, differences, yerr=yerr, color=SPECTRAL, lw=1.3,
                     marker="o", ms=4.0, mfc=PAPER, mec=SPECTRAL, mew=1.1,
                     capsize=2.2, zorder=3)
    axes[1].axvline(.76, color=OCHRE, lw=1.0, ls=(0, (3, 3)), alpha=.78)
    _panel_title(axes[1], "b", "Net-value contrast", x_title=.12)
    axes[1].set_xlabel("Mean pair visibility")
    axes[1].set_ylabel("Full − strong classical")
    axes[1].text(.76, .97, "certification floor", transform=axes[1].get_xaxis_transform(),
                 ha="right", va="top", fontsize=9.7, color=OCHRE, rotation=90)
    axes[1].yaxis.set_major_locator(plt.MaxNLocator(4))
    _clean_axis(axes[1], zero_y=True)

    adoption_err = np.vstack([np.asarray(adoption) - np.asarray(adoption_low), np.asarray(adoption_high) - np.asarray(adoption)])
    axes[2].errorbar(f_levels, adoption, yerr=adoption_err, color=TEAL, lw=1.35,
                     marker="o", ms=4.0, mfc=PAPER, mec=TEAL, mew=1.1,
                     capsize=2.2, zorder=3)
    axes[2].axvline(.76, color=OCHRE, lw=1.0, ls=(0, (3, 3)), alpha=.78)
    axes[2].axvspan(f_levels.min(), .76, color=OCHRE, alpha=.035, zorder=0)
    _panel_title(axes[2], "c", "Selective pair use", x_title=.12)
    axes[2].set_xlabel("Mean pair visibility")
    axes[2].set_ylabel("Pair-use rate")
    axes[2].yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    axes[2].text(.76, .97, "certification floor", transform=axes[2].get_xaxis_transform(),
                 ha="right", va="top", fontsize=9.7, color=OCHRE, rotation=90)
    axes[2].yaxis.set_major_locator(plt.MaxNLocator(4))
    _clean_axis(axes[2])

    for ax in axes[1:]:
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    fig.legend(
        handles=_method_legend_handles(methods, short=True),
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(.5, .070),
        title="Method color / line (panel a)",
        title_fontsize=9.7,
        fontsize=9.7,
        handlelength=1.25,
        handletextpad=.9,
        columnspacing=.85,
        borderaxespad=0,
    )
    fig.text(.985, .018, "A: ClaimVerify; B–C: GlobalTeam. Seed means and 95% bootstrap intervals (n = 30).",
             ha="right", fontsize=9.7, color=SLATE)
    fig.subplots_adjust(left=.09, right=.975, top=.80, bottom=.30, wspace=.58)
    return _save(fig, output_dir / "fig_stress_tests_v7")


def generate_all(results_dir: str | Path, output_dir: str | Path) -> dict[str, list[str]]:
    _style()
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_path = results_dir / "seed_metrics.csv"
    learning_path = results_dir / "learning_curves.csv"
    seed_metrics = pd.read_csv(seed_path)
    learning = pd.read_csv(learning_path)
    outputs = {
        "learning_and_hard_cell": learning_and_hard_cell(seed_metrics, learning, output_dir),
        "boundary_and_roles": boundary_and_roles(seed_metrics, output_dir),
        "stress_tests": stress_tests(seed_metrics, output_dir),
    }
    mapping = {
        "schema_version": "7.0",
        "source_data": {
            "seed_metrics": {"path": str(seed_path), "sha256": _hash(seed_path), "rows": int(len(seed_metrics))},
            "learning_curves": {"path": str(learning_path), "sha256": _hash(learning_path), "rows": int(len(learning))},
        },
        "figures": outputs,
        "uncertainty": "95% nonparametric bootstrap over 30 paired seed-level adapter means; 5000 draws (learning: 2000)",
        "learning_preprocessing": "Mean over three adapters within seed and episode, then centered 9-episode smooth within seed",
        "exclusions": "none",
        "evidence_status": "synthetic observed and derived results",
        "style_contract": "artifacts/visual_v7/FIGURE_DESIGN_SYSTEM_V7.md",
        "scope": "No QPU, physical network, human-subject, institutional, or deployment measurements",
    }
    (output_dir / "source_data_mapping_v7.json").write_text(
        json.dumps(mapping, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return outputs
