"""Usage (from msh/train_models):
    python run.py --exp died rbno_h1 --n_train 50 100 200 --device cuda:0
    python run.py --exp all --n_train 800
Run first (once, after data generation): summarize_data.py -> compute_coders.py -> reduce_data.py   (see README.md); afterwards evaluate.py and eval_plots.py
Outputs: results/<task>/<exp>/ntrain<N>.../{model.pth, config.json, history.json, metrics.json, plots/*.png}
"""
import argparse
import os
import sys
from pathlib import Path

# The env's libstdc++ is newer than the system one; matplotlib needs it. Re-exec once with it first on the path.
_lib = os.path.join(sys.prefix, "lib")
if _lib not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["LD_LIBRARY_PATH"] = _lib + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.execv(sys.executable, [sys.executable] + sys.argv)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import train
from experiments import EXPERIMENTS

p = argparse.ArgumentParser()
p.add_argument("--exp", nargs="+", required=True, help=f"'all' or any of {list(EXPERIMENTS)}")
p.add_argument("--n_train", nargs="+", type=int, required=True)
p.add_argument("--n_val", type=int, default=200)
p.add_argument("--rQ", type=int, default=256, help="data-space reduced rank")
p.add_argument("--rM", type=int, default=400, help="parameter-space reduced rank")
p.add_argument("--beta", type=float, default=1.0, help="Jacobian loss weight")
p.add_argument("--epochs", type=int, default=None, help="override the per-experiment epoch count")
p.add_argument("--device", default="cuda:0")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
a = p.parse_args()

exps = [e.strip("[],'\"") for e in a.exp if e.strip("[],'\"")]      # tolerate commas / brackets typed between names
assert exps == ["all"] or set(exps) <= set(EXPERIMENTS), f"unknown experiments {set(exps) - set(EXPERIMENTS)}; choose from {list(EXPERIMENTS)}"
for exp in (EXPERIMENTS if exps == ["all"] else exps):
    for n in a.n_train:
        train(exp, n, a.n_val, a.rQ, a.rM, a.beta, a.device, a.seed, a.epochs, a.workers)
