"""Retrain paired role configurations under prices and review-quality changes.

Exploratory camera-ready analysis. Original V7.5 source/config/results stay intact.
Every scenario uses the original 120/80/12 training/evaluation/horizon budget.
Independent configurations share exogenous trajectories; policy RNGs remain
method-specific as in the original experiment. Adapters are averaged within
seed, then 5,000 paired-seed bootstrap resamples estimate uncertainty.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd

from qcotrust.benchmark import train_and_evaluate
from qcotrust.config import load_config
from qcotrust.stats import bootstrap_ci


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("qcot_t", "qcot_at", "qcot_ait")
PAIR_PRICES = (0.0, 0.01, 0.025, 0.055, 0.10, 0.20)
REVIEW_PRICES = (0.50, 0.95, 1.40)
REVIEW_QUALITY = (0.50, 0.70, 0.85, 0.96, 1.0)


def evaluate(task):
    pair, review, quality, method, adapter, seed = task
    base = load_config(ROOT / "configs/paper_v2.json")
    cfg = replace(base, quantum_pair_cost=pair, escalation_cost=review,
                  escalation_success_high_risk=quality)
    metrics, _ = train_and_evaluate(seed, adapter, "local", "high_order",
        "restricted", method, cfg, cfg.default_unreliable_fraction,
        cfg.default_visibility_center)
    return dict(pair_cost=pair, review_cost=review, review_quality=quality,
                method=method, adapter=adapter, seed=seed, **metrics)


def summarise(frame):
    rows = []
    groups = ["suite", "pair_cost", "review_cost", "review_quality"]
    metrics = ("net_utility", "success_rate", "coordination_rate",
               "entanglement_rate", "escalation_rate", "resource_cost")
    for condition, data in frame.groupby(groups, sort=True):
        for adapter in (*sorted(data.adapter.unique()), "all"):
            d = data if adapter == "all" else data[data.adapter == adapter]
            # Average adapters before treating seeds as the independent units.
            d = d.groupby(["seed", "method"])[list(metrics)].mean().reset_index()
            pivot = d.pivot(index="seed", columns="method", values=list(metrics))
            for label, a, b in (("111-001", "qcot_ait", "qcot_t"),
                                 ("111-101", "qcot_ait", "qcot_at"),
                                 ("101-001", "qcot_at", "qcot_t")):
                for metric in metrics:
                    vals = (pivot[metric][a] - pivot[metric][b]).to_numpy()
                    low, high = bootstrap_ci(vals, f"camera_ready|{condition}|{adapter}|{label}|{metric}")
                    rows.append(dict(zip(groups, condition), adapter=adapter,
                        contrast=label, metric=metric, n_pairs=len(vals),
                        mean=float(vals.mean()), ci95_low=low, ci95_high=high))
            for method in METHODS:
                for metric in metrics:
                    vals = pivot[metric][method].to_numpy()
                    low, high = bootstrap_ci(vals, f"camera_ready|{condition}|{adapter}|{method}|{metric}")
                    rows.append(dict(zip(groups, condition), adapter=adapter,
                        contrast=method, metric=metric, n_pairs=len(vals),
                        mean=float(vals.mean()), ci95_low=low, ci95_high=high))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", default="results/camera_ready_sensitivity")
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs/paper_v2.json")
    conditions = [("cost_grid", p, r, .96) for p in PAIR_PRICES for r in REVIEW_PRICES]
    conditions += [("review_quality", .055, .95, q) for q in REVIEW_QUALITY]
    tasks = set()
    for _, p, r, q in conditions:
        for method in METHODS:
            # Pair prices cannot affect roles without physical pairs: reuse
            # exactly the same trained path rather than duplicating runs.
            price_key = p if method == "qcot_ait" else .055
            for adapter in cfg.adapters:
                for seed in cfg.seeds:
                    tasks.add((price_key, r, q, method, adapter, seed))
    checkpoint = out / "unique_runs.jsonl"
    completed = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            row = json.loads(line)
            key = tuple(row[k] for k in ("pair_cost", "review_cost", "review_quality", "method", "adapter", "seed"))
            completed[key] = row
    original = pd.read_csv(ROOT / "results/reference_v2/seed_metrics.csv")
    reference = original[original.suite == "roles"]
    metrics = list(reference.columns[15:])
    for task in tasks:
        p, r, q, method, adapter, seed = task
        if (p, r, q) == (.055, .95, .96) and task not in completed:
            row = reference[(reference.method == method) & (reference.adapter == adapter) & (reference.seed == seed)].iloc[0]
            completed[task] = dict(pair_cost=p, review_cost=r, review_quality=q,
                method=method, adapter=adapter, seed=seed,
                **{m:float(row[m]) for m in metrics})
    pending = sorted(tasks - completed.keys())
    start = time.perf_counter()
    print(f"{len(tasks)} unique trained runs; {len(completed)} archived/checkpoint runs; {len(pending)} new runs", flush=True)
    with checkpoint.open("a") as stream, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate, task): task for task in pending}
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            completed[futures[future]] = row
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if index % 90 == 0:
                print(f"{index}/{len(pending)} new runs complete; {time.perf_counter()-start:.1f}s", flush=True)
    rows = []
    for suite, p, r, q in conditions:
        for method in METHODS:
            price_key = p if method == "qcot_ait" else .055
            for adapter in cfg.adapters:
                for seed in cfg.seeds:
                    row = dict(completed[(price_key, r, q, method, adapter, seed)])
                    row.update(suite=suite, pair_cost=p)
                    rows.append(row)
    frame = pd.DataFrame(rows).sort_values(["suite", "pair_cost", "review_cost", "review_quality", "method", "adapter", "seed"])
    frame.to_csv(out / "seed_metrics.csv", index=False, float_format="%.10f")
    summarise(frame).to_csv(out / "summary.csv", index=False, float_format="%.10f")
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        evidence="exploratory synthetic paired-seed sensitivity; no people or hardware",
        pair_prices=PAIR_PRICES, review_prices=REVIEW_PRICES,
        review_quality=REVIEW_QUALITY, n_seeds=len(cfg.seeds),
        adapters=cfg.adapters, methods=METHODS, bootstrap_draws=5000,
        budget=dict(train=cfg.train_episodes, evaluation=cfg.eval_episodes, horizon=cfg.horizon),
        n_unique_runs=len(tasks), n_new_runs=len(pending), n_output_rows=len(frame),
        wall_seconds=time.perf_counter()-start, python=platform.python_version(),
        numpy=np.__version__, pandas=pd.__version__,
        original_seed_sha256=hashlib.sha256((ROOT / "results/reference_v2/seed_metrics.csv").read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        excluded_seeds=[])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
