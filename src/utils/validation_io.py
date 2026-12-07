# src/utils/validation_io.py
#
# Saves the outputs of the validation scripts of validation/. Each run is a folder
#   data/validation_plots/<topic>/<name>_<YYYYmmdd_HHMMSS>/
# with:
#   plot.png (or several <label>.png): the figure(s) of the run
#   metadata.yml: date, git commit, script and the parameters / numerical results of the run
# Same metadata.yml convention as the datasets (src/utils/dataset_io.py).

import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from src.utils.dataset_io import DATA_DIR, REPO_ROOT

VALIDATION_DIR = DATA_DIR / "validation_plots"


# As dataset_io.git_state, but the outputs of the validations themselves (the folder of this run,
# already created when this is called) do not count as uncommitted changes
def git_state():

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--", ".",
                                 f":(exclude){VALIDATION_DIR.relative_to(REPO_ROOT).as_posix()}"],
                                cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        return commit, bool(status)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", None


# topic: sub-folder of data/validation_plots (e.g. "field/field_symmetry", "rk_convergence")
# name: prefix of the run folder (e.g. "proton_low")
# Returns: the new (empty) folder of the run, as a Path
def run_dir(topic, name):

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = VALIDATION_DIR / topic / f"{name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# Converts numpy scalars/arrays, Paths and tuples into plain python objects that yaml.safe_dump accepts
def to_plain(obj):

    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_plain(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


# out_dir: folder of the run (from run_dir)
# script: __file__ of the validation script (stored relative to the repo)
# metadata: dict with the parameters and results of the run, written after the date and git info
# figures: {label: matplotlib Figure}, saved as <label>.png (use "plot" for a single figure)
# Returns: out_dir
def save_run(out_dir, script, metadata, figures=None, dpi=130):

    out_dir = Path(out_dir)
    for label, fig in (figures or {}).items():
        fig.savefig(out_dir / f"{label}.png", dpi=dpi)

    commit, dirty = git_state()
    script = Path(script).resolve()
    try:
        script = script.relative_to(REPO_ROOT)
    except ValueError:
        pass
    header = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
        "script": script.as_posix(),
    }
    with open(out_dir / "metadata.yml", "w", encoding="utf-8") as f:
        yaml.safe_dump(to_plain({**header, **metadata}), f, sort_keys=False)

    return out_dir
