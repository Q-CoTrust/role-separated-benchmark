"""Regenerate the paper's quantitative exports in a disposable copy of the original tree."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,shutil,subprocess,os,sys
ROOT=Path(__file__).resolve().parents[1]
target=ROOT/"reproduced"/"exports"

def table_digest(path):
    """Canonicalize only generated text exports. Frozen input hashes are byte-exact."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def main():
    if target.exists():
        sys.exit(f"Move {target} before generating a new export.")
    subprocess.run([sys.executable,"scripts/check_evidence.py"],cwd=ROOT,check=True)
    with TemporaryDirectory(prefix="qct-rebuild-") as td:
        tree=Path(td)
        for n in ("src","scripts","configs","results"):
            shutil.copytree(ROOT/n,tree/n,ignore=shutil.ignore_patterns("__pycache__","*.egg-info"))
        def run(*args):
            subprocess.run([sys.executable,*args],cwd=tree,check=True,
                           env=dict(os.environ,PYTHONPATH=str(tree/"src"),MPLBACKEND="Agg",
                                    MPLCONFIGDIR=str(tree/"mpl"),PYTHONDONTWRITEBYTECODE="1",
                                    PYTHONUTF8="1"))
        run("-m","qcotrust.cli","figures","--results","results/reference_v2","--output","export/figs")
        run("scripts/make_robot_pilot_assets_v1.py","--output","export/figs","--artifacts","export/robot")
        run("scripts/make_paper_assets_v7.py","--paper","export")
        run("scripts/build_camera_ready_evidence.py","--paper","export")
        run("scripts/write_complete_role_cube.py","--paper","export")
        for f in (tree/"export/tables").glob("*.tex"):
            if f.name!="role_cube.tex":
                shutil.copy2(f,tree/"export/tabs"/f.name)
        shutil.rmtree(tree/"export/tables")
        shutil.copy2(tree/"export/robot/robot_pilot_macros.tex",tree/"export/tabs/robot_pilot_macros.tex")
        run("scripts/classify_camera_ready_vectors.py","export/figs")
        for line in (ROOT/"docs/TABLES.sha256").read_text().splitlines():
            digest, name = line.split("  ",1)
            if table_digest(tree/"export"/name)!=digest:
                raise ValueError("Mismatch with the original table export: "+name)
        print("Matched all 9 camera-ready table and macro files.")
        shutil.copytree(tree/"export",target)
        print("Regenerated outputs:",target)
if __name__=="__main__":
    main()
