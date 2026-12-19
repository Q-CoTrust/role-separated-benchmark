"""Seed-level summaries and paired bootstrap contrasts."""

from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd


METRICS = (
    "net_utility",
    "gross_utility",
    "verified_value",
    "success_rate",
    "coordination_rate",
    "resource_cost",
    "message_rate",
    "quantum_model_rate",
    "entanglement_rate",
    "certification_rate",
    "escalation_rate",
    "fallback_rate",
    "certification_rejection_rate",
    "audit_rate",
    "trust_mae",
    "mean_used_visibility",
)

CONTRAST_METRICS = (
    "net_utility",
    "success_rate",
    "coordination_rate",
    "resource_cost",
    "entanglement_rate",
    "escalation_rate",
)


def _stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "little")


def bootstrap_ci(
    values: np.ndarray,
    key: str,
    draws: int = 5000,
) -> tuple[float, float]:
    clean = np.asarray(values, dtype=float)
    clean = clean[np.isfinite(clean)]
    if len(clean) == 0:
        return np.nan, np.nan
    if len(clean) == 1:
        return float(clean[0]), float(clean[0])
    rng = np.random.default_rng(_stable_seed(key))
    indices = rng.integers(0, len(clean), size=(draws, len(clean)))
    means = clean[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def summarize(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    group_keys = [
        "suite",
        "adapter",
        "information",
        "payoff",
        "communication",
        "method",
        "unreliable_fraction",
        "visibility_center",
        "stress_name",
        "stress_value",
    ]
    rows: list[dict[str, object]] = []
    for group, frame in seed_metrics.groupby(group_keys, sort=True, dropna=False):
        group_map = dict(zip(group_keys, group))
        group_text = "|".join(str(group_map[key]) for key in group_keys)
        for metric in METRICS:
            values = frame[metric].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            low, high = bootstrap_ci(finite, f"summary|{group_text}|{metric}")
            rows.append(
                {
                    **group_map,
                    "metric": metric,
                    "n_seeds": int(len(finite)),
                    "mean": float(np.mean(finite)) if len(finite) else np.nan,
                    "std": float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    return pd.DataFrame(rows)


def _contrast_rows(
    seed_metrics: pd.DataFrame,
    comparisons: tuple[tuple[str, str, str], ...],
    suite: str,
) -> list[dict[str, object]]:
    condition_keys = [
        "adapter",
        "information",
        "payoff",
        "communication",
        "unreliable_fraction",
        "visibility_center",
        "stress_name",
        "stress_value",
    ]
    rows: list[dict[str, object]] = []
    selected = seed_metrics[seed_metrics.suite == suite]
    for condition, frame in selected.groupby(condition_keys, sort=True, dropna=False):
        condition_map = dict(zip(condition_keys, condition))
        condition_text = "|".join(str(value) for value in condition)
        for label, method_a, method_b in comparisons:
            a = frame[frame.method == method_a].set_index("seed")
            b = frame[frame.method == method_b].set_index("seed")
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            for metric in CONTRAST_METRICS:
                differences = (
                    a.loc[common, metric].to_numpy(dtype=float)
                    - b.loc[common, metric].to_numpy(dtype=float)
                )
                low, high = bootstrap_ci(
                    differences,
                    f"contrast|{suite}|{condition_text}|{label}|{metric}",
                )
                rows.append(
                    {
                        "suite": suite,
                        **condition_map,
                        "contrast_label": label,
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        "n_pairs": int(len(common)),
                        "mean_difference": float(np.mean(differences)),
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    return rows


def paired_contrasts(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        ("trust minus MAPPO", "trust_jmarl", "mappo"),
        ("trust-classical minus MAPPO", "trust_classical", "mappo"),
        ("eQMARL minus MAPPO", "eqmarl_style", "mappo"),
        ("full minus trust-classical", "qcot_ait", "trust_classical"),
        ("full minus eQMARL", "qcot_ait", "eqmarl_style"),
        ("full minus MAPPO", "qcot_ait", "mappo"),
    )
    rows = _contrast_rows(seed_metrics, comparisons, "primary")
    rows += _contrast_rows(seed_metrics, comparisons, "trust_stress")
    rows += _contrast_rows(seed_metrics, comparisons, "fidelity_stress")
    return pd.DataFrame(rows)


def role_contrasts(seed_metrics: pd.DataFrame) -> pd.DataFrame:
    comparisons = (
        ("A only minus classical", "qcot_a", "trust_classical"),
        ("I only minus classical", "qcot_i", "trust_classical"),
        ("T only minus classical", "qcot_t", "trust_classical"),
        ("A conditional on I", "qcot_ai", "qcot_i"),
        ("I conditional on A", "qcot_ai", "qcot_a"),
        ("A conditional on T", "qcot_at", "qcot_t"),
        ("T conditional on A", "qcot_at", "qcot_a"),
        ("I conditional on T", "qcot_it", "qcot_t"),
        ("T conditional on I", "qcot_it", "qcot_i"),
        ("A conditional on I+T", "qcot_ait", "qcot_it"),
        ("I conditional on A+T", "qcot_ait", "qcot_at"),
        ("T conditional on A+I", "qcot_ait", "qcot_ai"),
        ("full A+I+T minus classical", "qcot_ait", "trust_classical"),
    )
    return pd.DataFrame(_contrast_rows(seed_metrics, comparisons, "roles"))
