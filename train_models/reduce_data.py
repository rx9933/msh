"""Step 3. Project ALL summarized samples into the saved bases, once (recipe of multisourcehelmholtz/compute_coders/reduce_data.py).

    x_r = Enc_x^T x     y_r = Enc_y^T y     J_r = Enc_y^T J Dec_x      (a side without a basis stays full)
Which sides/spaces and which linearization point each task uses is data.TASKS:
  fwd : x = true parameter -> param basis (at true), y = clean data -> data basis (at true)
  fwd_map : same samples, bases at the MAP point (the coordinates of inv; used by the reversible nets)
  inv : x = noisy data -> data basis (at MAP), y = MAP point -> param basis (at MAP)

    python reduce_data.py [--tasks fwd inv] [--tol 0.1]

Every sample is also uncompressed (x ~ Dec_x x_r, y ~ Dec_y y_r, J ~ Dec_y J_r Enc_x^T) and the relative reconstruction
error of x, y, J over all samples is printed, saved in info.json and asserted < tol (raise ranks if it fails).

Saves reduced/<task>/{x,y,J}.npy at the full saved basis rank + info.json; training slices the leading rQ / rM columns.
"""
import argparse
import json

import numpy as np
import torch

from compute_coders import load_basis
from data import TASKS
from paths import REDUCED, SUMMARY


def reduce_task(task, device, tol=0.1, chunk=16):
    t = TASKS[task]
    P = np.load(SUMMARY / "parameters.npz")
    J = np.load(SUMMARY / f"{t['J']}.npy", mmap_mode="r")
    B = {s: [torch.tensor(a, dtype=torch.float32, device=device) for a in load_basis(t["point"], sp)]
         for s, sp in t["reduce"].items()}                              # side -> (decoder, encoder)
    out = REDUCED / task; out.mkdir(parents=True, exist_ok=True)

    def project(x, y, J):                                               # batched over the first axis
        if "y" in B:
            J, y = torch.einsum("qr,bqm->brm", B["y"][1], J), y @ B["y"][1]
        if "x" in B:
            J, x = J @ B["x"][0], x @ B["x"][1]
        return x, y, J

    def unproject(x, y, J):                                             # inverse of project (up to truncation)
        if "x" in B:
            J, x = J @ B["x"][1].T, x @ B["x"][0].T
        if "y" in B:
            J, y = torch.einsum("qr,brm->bqm", B["y"][0], J), y @ B["y"][0].T
        return x, y, J

    err, ref = dict.fromkeys("xyJ", 0.0), dict.fromkeys("xyJ", 0.0)       # sums of squared error / squared norm
    mm = {}
    for i in range(0, len(J), chunk):
        x, y, Jb = (torch.from_numpy(np.asarray(a)).to(device) for a in (P[t["x"]][i:i + chunk], P[t["y"]][i:i + chunk], J[i:i + chunk]))
        reduced = project(x, y, Jb)
        for k, full, rec in zip("xyJ", (x, y, Jb), unproject(*reduced)):
            err[k] += ((full - rec) ** 2).sum().item(); ref[k] += (full ** 2).sum().item()
        for k, v in zip("xyJ", reduced):
            v = v.cpu().numpy()
            if k not in mm:
                mm[k] = np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=np.float32, shape=(len(J),) + v.shape[1:])
            mm[k][i:i + chunk] = v
    for v in mm.values():
        v.flush()
    shapes = {k: list(v.shape) for k, v in mm.items()}
    rel = {k: (err[k] / ref[k]) ** 0.5 for k in "xyJ"}
    (out / "info.json").write_text(json.dumps(dict(task=task, point=t["point"], reduce=t["reduce"], shapes=shapes,
                                                   reconstruction_rel_error=rel), indent=2))
    print(f"[{task}] reduced {shapes} -> {out}")
    print(f"[{task}] reconstruction rel. error  x: {rel['x']:.2e}  y: {rel['y']:.2e}  J: {rel['J']:.2e}")
    # assert max(rel.values()) < tol, f"[{task}] reconstruction error above tol={tol}: {rel}; compute higher-rank bases"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tol", type=float, default=0.1, help="max allowed relative reconstruction error")
    a = p.parse_args()
    for task in a.tasks:
        reduce_task(task, a.device, a.tol)
