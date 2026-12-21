"""Every directory the pipeline reads or writes (override the output home with $TRAIN_HOME)."""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("TRAIN_HOME", HERE))
GENERATED = HERE.parent / "dataset_pipeline" / "generated_data"   # raw per-model folders (input of summarize_data.py)
SUMMARY = HOME / "summary"      # summarize_data.py : all models in a few arrays
BASES = HOME / "bases"          # compute_coders.py : bases/<true|map>/AS_<param|data>_*.npy
REDUCED = HOME / "reduced"      # reduce_data.py    : reduced/<fwd|inv>/{x,y,J}.npy
GRID = HOME / "dof_grid.npy"      # grid.py          : parameter dof -> 65x65 image index (conv nets)
RESULTS = HOME / "results"      # run.py            : results/<task>/<exp>/<tag>/
CONFIG = HERE.parent / "dataset_pipeline" / "config" / "default.json"
