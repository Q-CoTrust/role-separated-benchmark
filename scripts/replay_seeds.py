"""Optional clean replay by seed. Compare to the frozen files without updating them."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
from qcotrust.config import load_config
from qcotrust.experiment import run_experiment

def replay(seed):
    cfg = load_config("configs/paper_v2.json")
    return run_experiment(cfg, seeds=[seed])

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workers", type=int, default=2)
    opt = cli.parse_args()
    base = Path("results/reference_v2")
    cfg = load_config("configs/paper_v2.json")
    seq = list(cfg.seeds)
    start = time.monotonic()
    evidence = {
        "seed_metrics": ["suite","seed","method","adapter","information","payoff","communication","stress_name","stress_value"],
        "learning_curves": ["suite","adapter","seed","method","episode"],
    }
    expected = {n: pd.read_csv(base/(n+".csv")) for n in evidence}
    total = dict.fromkeys(evidence, 0)
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        tasks = {pool.submit(replay, s): s for s in seq}
        for i, task in enumerate(as_completed(tasks), 1):
            s = tasks[task]
            for name, actual in zip(evidence, task.result()):
                frame = expected[name]
                frozen = frame[frame.seed == s]
                def ordered(df):
                    return df.sort_values(evidence[name]).reset_index(drop=True)
                pd.testing.assert_frame_equal(ordered(frozen), ordered(actual), check_dtype=False,
                                              check_exact=False, atol=1e-9, rtol=0)
                total[name] += len(actual)
            print(f"Matched {i}/{len(seq)} seeds including {s} in {time.monotonic()-start:.1f}s",flush=True)
    if any(total[n]!=len(expected[n]) for n in expected):
        raise ValueError("Incomplete replay")
    print("Matched row counts",total)
if __name__ == "__main__":
    main()
