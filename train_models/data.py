"""Training-time data access. Reads only summary/ (full space) or reduced/ (reduced space); never the raw model folders.

split: train = first n_train samples, validation = last n_val samples (disjoint).
"""
import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset

from paths import BASES, REDUCED, SUMMARY

# x -> y with Jacobian J = dy/dx, all from summary/.  point = where the reduced bases are linearized.
# reduce: side -> space of the active-subspace basis used by reduce_data.py (a missing side stays full).
TASKS = {
    "fwd": dict(x="true_parameter", y="clean_data", J="forward_jacobian_at_true", point="true",
                reduce=dict(x="param", y="data")),
    # same samples as fwd, reduced in the MAP point's bases = the coordinates of the inv task (so a forward net can be reversed / flipped into an inverse one)
    "fwd_map": dict(x="true_parameter", y="clean_data", J="forward_jacobian_at_true", point="map",
                    reduce=dict(x="param", y="data")),
    "inv": dict(x="data", y="map_estimate", J="posa_jacobian", point="map", reduce=dict(x="data", y="param")),
}


class Lazy(Dataset):
    """Full-space samples; Jacobians (35MB each) are read from the memory map one sample at a time."""
    def __init__(self, x, y, J, lo, hi):
        self.x, self.y, self.J, self.lo, self.n = x, y, J, lo, hi - lo

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        i += self.lo
        out = [torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])]
        return tuple(out + ([torch.from_numpy(np.array(self.J[i]))] if self.J is not None else []))


def build_data(cfg, n_train, n_val, rQ, rM):
    """-> train_ds, val_ds, info(d_in, d_out, lift: reduced y -> full y, y_val_full)."""
    t, h1 = TASKS[cfg["task"]], cfg["mode"] == "h1"
    P = np.load(SUMMARY / "parameters.npz")
    N = len(P["model_ids"])
    assert n_train + n_val <= N, f"need {n_train}+{n_val} samples, summary has {N}"
    split = {"train": (0, n_train), "val": (N - n_val, N)}
    y_full = torch.from_numpy(P[t["y"]][N - n_val:])

    if not cfg["reduce"]:
        J = np.load(SUMMARY / f"{t['J']}.npy", mmap_mode="r") if h1 else None
        tr, va = (Lazy(P[t["x"]], P[t["y"]], J, *split[s]) for s in ("train", "val"))
        return tr, va, dict(d_in=P[t["x"]].shape[1], d_out=P[t["y"]].shape[1], lift=lambda y: y, y_val_full=y_full)

    rank = dict(param=rM, data=rQ)
    cut = {s: slice(None, rank[t["reduce"][s]]) if s in t["reduce"] else slice(None) for s in "xy"}   # leading columns
    R = {k: np.load(REDUCED / cfg["task"] / f"{k}.npy", mmap_mode="r") for k in (("x", "y", "J") if h1 else ("x", "y"))}
    sl = {"x": lambda a: a[:, cut["x"]], "y": lambda a: a[:, cut["y"]], "J": lambda a: a[:, cut["y"], cut["x"]]}
    ds = lambda s: TensorDataset(*(torch.from_numpy(np.ascontiguousarray(sl[k](R[k][slice(*split[s])]))) for k in R))
    tr, va = ds("train"), ds("val")
    lift = lambda y: y
    if "y" in t["reduce"]:                      # lift reduced predictions back to the full space with the decoder
        sp = t["reduce"]["y"]
        dec = torch.from_numpy(np.load(BASES / t["point"] / f"AS_{sp}_decoder.npy")[:, :rank[sp]]).float()
        lift = lambda y: y @ dec.T
    return tr, va, dict(d_in=tr[0][0].numel(), d_out=tr[0][1].numel(), lift=lift, y_val_full=y_full)
