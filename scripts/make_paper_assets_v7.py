#!/usr/bin/env python3
"""Generate V7 manuscript macros and restrained native-LaTeX tables."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


PRIMARY_METHODS = [
    ("rule_based", "Rule-based"),
    ("mappo", "Tabular MAPPO"),
    ("eqmarl_style", "eQMARL-style ideal"),
    ("trust_jmarl", "Trust-JMARL"),
    ("trust_classical", "Strong trust-classical"),
    ("qcot_ait", "Full A+I+T"),
    ("central_oracle", "Central oracle"),
]

ROLE_METHODS = [
    ("trust_classical", "000"), ("qcot_a", "100"), ("qcot_i", "010"),
    ("qcot_t", "001"), ("qcot_ai", "110"), ("qcot_at", "101"),
    ("qcot_it", "011"), ("qcot_ait", "111"),
]


def stable_seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "little")


def estimate(values: np.ndarray, key: str, draws: int = 5_000) -> tuple[float, float, float]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(clean))
    if len(clean) == 1:
        return mean, mean, mean
    rng = np.random.default_rng(stable_seed(key))
    sampled = clean[rng.integers(0, len(clean), size=(draws, len(clean)))].mean(axis=1)
    low, high = np.quantile(sampled, [.025, .975])
    return mean, float(low), float(high)


def paired(frame: pd.DataFrame, method_a: str, method_b: str, metric_name: str,
           key: str) -> tuple[float, float, float]:
    """Pair by adapter and seed, then bootstrap the 30 seed-level means."""
    index = ["adapter", "seed"]
    a = frame[frame.method == method_a].set_index(index)[metric_name]
    b = frame[frame.method == method_b].set_index(index)[metric_name]
    common = a.index.intersection(b.index)
    differences = (a.loc[common] - b.loc[common]).groupby(level="seed").mean()
    return estimate(differences.to_numpy(dtype=float), key)


def metric(frame: pd.DataFrame, method: str, column: str, key: str) -> tuple[float, float, float]:
    selected = frame.loc[frame.method == method, ["seed", "adapter", column]]
    values = selected.groupby("seed", sort=True)[column].mean().to_numpy(dtype=float)
    return estimate(values, key)


def text_ci(value: tuple[float, float, float], digits: int = 3) -> str:
    mean, low, high = value
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def text_signed(value: tuple[float, float, float], digits: int = 3) -> str:
    mean, low, high = value
    return f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def text_percent(value: tuple[float, float, float], digits: int = 1) -> str:
    mean, low, high = value
    return f"{100*mean:.{digits}f}\\% [{100*low:.{digits}f}, {100*high:.{digits}f}]"


def primary(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.suite == "primary"]


def hard(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[
        (frame.suite == "primary")
        & (frame.information == "local")
        & (frame.payoff == "high_order")
        & (frame.communication == "restricted")
    ]


def write_macros(frame: pd.DataFrame, path: Path) -> None:
    hard_frame = hard(frame)
    role_frame = frame[frame.suite == "roles"]
    fidelity = frame[frame.suite == "fidelity_stress"]
    trust = frame[frame.suite == "trust_stress"]
    boundary = primary(frame)

    def boundary_cell(information: str, payoff: str, communication: str):
        cell = boundary[
            (boundary.information == information)
            & (boundary.payoff == payoff)
            & (boundary.communication == communication)
        ]
        return paired(cell, "qcot_ait", "trust_classical", "net_utility",
                      f"boundary|{information}|{payoff}|{communication}")

    def adoption_cell(information: str, payoff: str, communication: str, column: str):
        cell = boundary[
            (boundary.information == information)
            & (boundary.payoff == payoff)
            & (boundary.communication == communication)
        ]
        return metric(cell, "qcot_ait", column,
                      f"adoption|{information}|{payoff}|{communication}|{column}")

    values = {
        "NSeeds": str(int(frame.seed.nunique())),
        "NSeedRows": f"{len(frame):,}",
        "HardFullNet": text_ci(metric(hard_frame, "qcot_ait", "net_utility", "hard|full|net")),
        "HardClassicalNet": text_ci(metric(hard_frame, "trust_classical", "net_utility", "hard|classical|net")),
        "HardDelta": text_signed(paired(hard_frame, "qcot_ait", "trust_classical", "net_utility", "hard|full-minus-classical")),
        "HardEntUse": text_percent(metric(hard_frame, "qcot_ait", "entanglement_rate", "hard|full|ent")),
        "HardEscalation": text_percent(metric(hard_frame, "qcot_ait", "escalation_rate", "hard|full|esc")),
        "HardIdealNet": text_ci(metric(hard_frame, "eqmarl_style", "net_utility", "hard|ideal|net")),
        "PooledHighRestrictedDelta": text_signed(boundary_cell("pooled", "high_order", "restricted")),
        "LocalHighMessageDelta": text_signed(boundary_cell("local", "high_order", "one_bit")),
        "LocalHighMessageEntUse": text_percent(adoption_cell("local", "high_order", "one_bit", "entanglement_rate")),
        "LocalSeparableMessageDelta": text_signed(boundary_cell("local", "separable", "one_bit")),
        "LocalSeparableMessageEntUse": text_percent(adoption_cell("local", "separable", "one_bit", "entanglement_rate")),
        "PooledSeparableMessageDelta": text_signed(boundary_cell("pooled", "separable", "one_bit")),
        "PooledSeparableMessageEntUse": text_percent(adoption_cell("pooled", "separable", "one_bit", "entanglement_rate")),
        "LocalSeparableRestrictedDelta": text_signed(boundary_cell("local", "separable", "restricted")),
        "RoleAOnly": text_signed(paired(role_frame, "qcot_a", "trust_classical", "net_utility", "roles|a")),
        "RoleIOnly": text_signed(paired(role_frame, "qcot_i", "trust_classical", "net_utility", "roles|i")),
        "RoleTOnly": text_signed(paired(role_frame, "qcot_t", "trust_classical", "net_utility", "roles|t")),
        "RoleAOnIT": text_signed(paired(role_frame, "qcot_ait", "qcot_it", "net_utility", "roles|a-on-it")),
        "RoleIOnAT": text_signed(paired(role_frame, "qcot_ait", "qcot_at", "net_utility", "roles|i-on-at")),
        "RoleTOnAI": text_signed(paired(role_frame, "qcot_ait", "qcot_ai", "net_utility", "roles|t-on-ai")),
        "RoleFull": text_signed(paired(role_frame, "qcot_ait", "trust_classical", "net_utility", "roles|full")),
    }
    for visibility, suffix in [(.72, "LowVisibility"), (.96, "HighVisibility")]:
        cell = fidelity[np.isclose(fidelity.visibility_center, visibility)]
        values[f"{suffix}Delta"] = text_signed(
            paired(cell, "qcot_ait", "trust_classical", "net_utility", f"fidelity|{visibility}")
        )
        values[f"{suffix}EntUse"] = text_percent(
            metric(cell, "qcot_ait", "entanglement_rate", f"fidelity|{visibility}|ent")
        )
    for fraction, suffix in [(0., "Reliable"), (.4, "Unreliable")]:
        cell = trust[np.isclose(trust.unreliable_fraction, fraction)]
        values[f"{suffix}Delta"] = text_signed(
            paired(cell, "qcot_ait", "trust_classical", "net_utility", f"trust|{fraction}")
        )
    lines = ["% Generated from results/reference_v2/seed_metrics.csv; do not edit by hand."]
    lines.extend(f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in values.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_hard_table(frame: pd.DataFrame, path: Path) -> None:
    cell = hard(frame)
    lines = [
        r"\begin{table}[t]",
        r"\caption{\textbf{Prespecified hard cell.} Adapter-averaged seed means with 95\% seed-bootstrap intervals ($n=30$). The ideal-entanglement baseline pays no physical-pair charge and is intentionally optimistic.}",
        r"\label{tab:hard}", r"\centering", r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.16}", r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.20\linewidth}cccc}",
        r"\toprule",
        "Method & Net utility $\\uparrow$ & Success $\\uparrow$ & Cost $\\downarrow$ & Pair use $\\downarrow$ \\\\",
        r"\midrule",
    ]
    for method, method_label in PRIMARY_METHODS:
        values = [
            text_ci(metric(cell, method, column, f"hard-table|{method}|{column}"))
            for column in ("net_utility", "success_rate", "resource_cost", "entanglement_rate")
        ]
        if method in {"trust_classical", "central_oracle"}:
            lines.append(r"\addlinespace[1.5pt]")
        prefix = r"\rowcolor{qcTealTint}" if method == "trust_classical" else r"\rowcolor{qcBlueTint}" if method == "qcot_ait" else ""
        if method == "central_oracle":
            method_label = r"\emph{Central oracle}"
        if method in {"trust_classical", "qcot_ait"}:
            method_label = f"\\textbf{{{method_label}}}"
        lines.append(prefix + method_label + " & " + " & ".join(values) + " \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_boundary_table(frame: pd.DataFrame, path: Path) -> None:
    prim = primary(frame)
    lines = [
        r"\begin{table}[h]",
        r"\caption{\textbf{Complete causal-cube boundary.} Paired full-system minus strong-classical net utility with 95\% seed-bootstrap intervals ($n=30$); no cell is excluded.}",
        r"\label{tab:boundary}", r"\centering", r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.16}", r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.17\linewidth}p{0.22\linewidth}p{0.20\linewidth}p{0.31\linewidth}}",
        r"\toprule", "Information & Payoff & Communication & Paired difference \\\\", r"\midrule",
    ]
    for information in ("pooled", "local"):
        if information == "local":
            lines.append(r"\addlinespace[1.5pt]")
        for payoff in ("separable", "high_order"):
            for communication in ("one_bit", "restricted"):
                cell = prim[
                    (prim.information == information)
                    & (prim.payoff == payoff)
                    & (prim.communication == communication)
                ]
                value = paired(cell, "qcot_ait", "trust_classical", "net_utility",
                               f"boundary-table|{information}|{payoff}|{communication}")
                mean, low, high = value
                if low > 0:
                    rendered = r"\cellcolor{qcBlueTint}\bfseries " + text_signed(value)
                elif high < 0:
                    rendered = r"\cellcolor{qcCoralTint}\bfseries " + text_signed(value)
                else:
                    rendered = text_signed(value)
                prefix = r"\rowcolor{qcBlueTint}" if (information, payoff, communication) == ("local", "high_order", "restricted") else ""
                comm = "1-bit" if communication == "one_bit" else "restricted"
                lines.append(prefix + f"{information} & {payoff.replace('_', '-')} & {comm} & {rendered} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_role_table(frame: pd.DataFrame, path: Path) -> None:
    roles = frame[frame.suite == "roles"]
    role_cells = {
        "000": r"\Aoff\Ioff\Toff\,(000)", "100": r"\Aon\Ioff\Toff\,(100)",
        "010": r"\Aoff\Ion\Toff\,(010)", "001": r"\Aoff\Ioff\Ton\,(001)",
        "110": r"\Aon\Ion\Toff\,(110)", "101": r"\Aon\Ioff\Ton\,(101)",
        "011": r"\Aoff\Ion\Ton\,(011)", "111": r"\Aon\Ion\Ton\,(111)",
    }
    adapters = [("global_team", "Global"), ("claim_verify", "Claim"), ("public_response", "Public")]
    lines = [
        r"\begin{table}[t]",
        r"\caption{\textbf{Complete $2^3$ role cube in the hard cell.} Entries are adapter-specific mean net utility; A=analytical policy, I=simulated pair stock, and T=certification/abstention/review.}",
        r"\label{tab:roles}", r"\centering", r"\footnotesize",
        r"\renewcommand{\arraystretch}{1.16}", r"\setlength{\tabcolsep}{4.0pt}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{0.25\linewidth}cccc}",
        r"\toprule", "Roles (A / I / T) & Global & Claim & Public & Mean \\\\", r"\midrule",
    ]
    for method, bits in ROLE_METHODS:
        if bits in {"110", "111"}:
            lines.append(r"\addlinespace[1.5pt]")
        cells = [f"{roles[(roles.method == method) & (roles.adapter == adapter)].net_utility.mean():.3f}" for adapter, _ in adapters]
        overall = roles[roles.method == method].net_utility.mean()
        prefix = r"\rowcolor{qcGreyTint}" if bits == "000" else r"\rowcolor{qcBlueTint}" if bits == "111" else ""
        weight = r"\bfseries " if bits in {"000", "111"} else ""
        lines.append(prefix + weight + role_cells[bits] + " & " + " & ".join(cells) + f" & {overall:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results/reference_v2/seed_metrics.csv")
    parser.add_argument("--paper", required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.results)
    target = Path(args.paper) / "tables"
    target.mkdir(parents=True, exist_ok=True)
    write_macros(frame, target / "results_macros.tex")
    write_hard_table(frame, target / "hard_cell_results.tex")
    write_boundary_table(frame, target / "boundary_results.tex")
    write_role_table(frame, target / "role_cube.tex")
    print(f"wrote V7 manuscript assets to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
