"""Verify the original benchmark, the two sensitivity sweeps and Table 2."""
from pathlib import Path

import hashlib
import itertools
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from qcotrust.cli import verify_reference, verify_robot_pilot
from qcotrust.stats import bootstrap_ci

def require(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    tracked = set()
    for line in (ROOT / "FROZEN.sha256").read_text().splitlines():
        expected, rel = line.split("  ",1)
        require(hashlib.sha256((ROOT/rel).read_bytes()).hexdigest() == expected, "Changed file: "+rel)
        tracked.add(rel)
    known = {p.relative_to(ROOT).as_posix() for name in ("configs","results","src","tests","figures")
             for p in (ROOT / name).rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and not p.name.endswith((".pyc",".pyo")) and ".egg-info" not in str(p)}
    require(not known-tracked, "Unexpected evidence or source file(s): "+str(known-tracked))
    verify_reference(ROOT)
    verify_robot_pilot(ROOT)
    output=ROOT/"results/camera_ready_sensitivity"
    frame=pd.read_csv(output/"seed_metrics.csv")
    dims=["pair_cost","review_cost","review_quality"]
    costs=set(itertools.product([0,.01,.025,.055,.1,.2],[.50,.95,1.40],[.96]))
    quality=set(itertools.product([.055],[.95],[.50,.70,.85,.96,1.]))
    require(len(costs|quality)==22 and len(frame)==6210, "Unexpected sensitivity design")
    require(set(frame.suite)=={"cost_grid","review_quality"},"Unexpected sensitivity suite")
    for name,design in [("cost_grid",costs),("review_quality",quality)]:
        part=frame[frame.suite==name]
        require(set(map(tuple,part[dims].values))==design, "Wrong settings in "+name)
        ids=list(itertools.product(["qcot_t","qcot_at","qcot_ait"],
                                   ["global_team","claim_verify","public_response"],range(30)))
        for pars,rows in part.groupby(dims):
            keys=rows[["method","adapter","seed"]]
            require(len(rows)==270 and set(map(tuple,keys.values))==set(ids), "Incomplete matched data")
    print("Verified frozen files and both sensitivity sweeps: 18 + 5 - 1 = 22 unique settings.")
    ref=pd.read_csv(ROOT/"results/reference_v2/seed_metrics.csv")
    require(len(ref)==7560 and set(ref.seed)==set(range(30)), "Unexpected original counts")
    hard=ref[ref.suite=="roles"]
    require(len(hard)==8*3*30,"Unexpected role design")
    control=pd.read_csv(output/"matched_role_contrasts.csv")
    contrasts={"111--000":("qcot_ait","trust_classical"),"111--001":("qcot_ait","qcot_t"),
               "111--101":("qcot_ait","qcot_at"),"110--000":("qcot_ai","trust_classical")}
    require(len(control)==16 and not control.duplicated(["adapter","contrast"]).any(), "Missing contrasts")
    for row in control.itertuples():
        part=hard if row.adapter=="all" else hard[hard.adapter==row.adapter]
        vals=part.groupby(["seed","method"]).net_utility.mean().unstack()
        a,b=contrasts[row.contrast]
        diff=(vals[a]-vals[b]).to_numpy()
        require(len(diff)==30, "Incomplete seed pairs")
        low,high=bootstrap_ci(diff,"camera_ready_roles|"+row.adapter+"|"+row.contrast)
        np.testing.assert_allclose([diff.mean(),low,high],[row.mean,row.ci95_low,row.ci95_high],
                                   rtol=0,atol=1e-9)
        if row.adapter=="all":print(f"{row.contrast:9} {diff.mean():+.5f} [{low:+.5f}, {high:+.5f}]")
    print("All 16 matched contrasts and pointwise 95% bootstrap intervals agree.")
if __name__=="__main__":
    main()
