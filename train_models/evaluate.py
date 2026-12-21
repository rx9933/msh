"""Step 5. Test the trained models: predict the MAP point of held-out samples and score it against the true MAP.

    python evaluate.py [--exp ...] [--n_train ...] [--n_test 10] [--iters 100]

Test samples are the last n_test of the summary (inside the validation block used while training).
  inverse models (task inv): MAP prediction = surrogate(noisy data)
  forward models (task fwd): MAP = argmin_m  0.5 sum (d - q(m))^2 / sigma_f^2 + 0.5 (m - m_pr)^T R (m - m_pr)
                             solved with L-BFGS through the surrogate q(m), started at the prior mean (as in ip_utilities.map_estimate_full)
Error = ||m_pred - m_MAP|| / ||m_MAP||  (Euclidean).  Saved per run in <run>/test/{predictions.npy, errors.npy}.
Needs the dolfin env only for the forward models (to apply the prior precision R).
"""
import argparse
import json

import numpy as np
import torch
from torch import nn

from archs import build
from compute_coders import load_basis
from data import TASKS
from paths import RESULTS, SUMMARY


class Surrogate(nn.Module):
    """A trained net acting on full-space vectors: x -> Enc_x^T x (if reduced) -> net -> Dec_y (if reduced)."""
    def __init__(self, net, enc_x=None, dec_y=None):
        super().__init__()
        self.net, self.enc_x, self.dec_y = net, enc_x, dec_y

    def forward(self, x):
        x = x if self.enc_x is None else x @ self.enc_x
        y = self.net(x)
        return y if self.dec_y is None else y @ self.dec_y.T


def load_surrogate(run, device):
    cfg = json.loads((run / "config.json").read_text())
    ckpt = torch.load(run / "model.pth", map_location=device)
    net = build(ckpt["arch"], ckpt["d_in"], ckpt["d_out"], **ckpt["arch_kw"]).to(device)
    net.load_state_dict(ckpt["state_dict"]); net.eval()
    t, rank = TASKS[cfg["task"]], dict(param=cfg["rM"], data=cfg["rQ"])
    B = {s: load_basis(t["point"], sp, rank[sp]) for s, sp in t["reduce"].items()} if cfg["reduce"] else {}
    to = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    return Surrogate(net, to(B["x"][1]) if "x" in B else None, to(B["y"][0]) if "y" in B else None), cfg


class PriorCost(torch.autograd.Function):
    """0.5 r^T R r with the symmetric precision R applied by `apply_R` (outside torch); gradient R r."""
    @staticmethod
    def forward(ctx, r, apply_R):
        Rr = apply_R(r)
        ctx.save_for_backward(Rr)
        return 0.5 * r @ Rr

    @staticmethod
    def backward(ctx, g):
        return g * ctx.saved_tensors[0], None


def solve_map(sur, d, var, m_pr, apply_R, iters):
    """L-BFGS MAP solve through the forward surrogate. d, var, m_pr: (dim,) tensors; apply_R: r -> R r."""
    m = m_pr.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([m], line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = 0.5 * ((d - sur(m)) ** 2 / var).sum() + PriorCost.apply(m - m_pr, apply_R)
        loss.backward()
        return loss

    best = m.detach().clone()
    for _ in range(iters):
        opt.step(closure)
        if not torch.isfinite(m).all():                 # diverged (e.g. an untrained surrogate): keep the last good iterate
            print("  L-BFGS diverged; returning the last finite iterate")
            break
        best = m.detach().clone()
    return best


def predict(sur, cfg, test, device, iters, apply_R):
    """-> (n_test, dM) MAP predictions."""
    T = lambda k: torch.from_numpy(test[k]).to(device)
    out = []
    for i in range(len(test["data"])):
        if cfg["task"] == "inv":
            with torch.no_grad():
                out.append(sur(T("data")[i]))
        else:   # one noise variance per frequency, repeated over that frequency's observations
            var = T("observation_noise_variances")[i].repeat_interleave(test["data"].shape[1] // test["observation_noise_variances"].shape[1])
            out.append(solve_map(sur, T("data")[i], var, T("prior_mean")[i], apply_R, iters))
    return torch.stack(out).cpu().numpy()


def find_runs(exps, n_trains):
    """All run folders results/<task>/<exp>/<tag>/ that hold a trained model."""
    runs = sorted(p.parent for p in RESULTS.glob("*/*/*/model.pth"))
    return [r for r in runs if r.parent.name in exps and (not n_trains or int(r.name.split("_")[0][6:]) in n_trains)]


if __name__ == "__main__":
    from experiments import EXPERIMENTS
    p = argparse.ArgumentParser()
    p.add_argument("--exp", nargs="+", default=list(EXPERIMENTS))
    p.add_argument("--n_train", nargs="+", type=int, default=None)
    p.add_argument("--n_test", type=int, default=10)
    p.add_argument("--iters", type=int, default=100, help="L-BFGS steps for the forward-model MAP solve")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()

    P = np.load(SUMMARY / "parameters.npz")
    test = {k: P[k][-a.n_test:] for k in ("data", "map_estimate", "prior_mean", "observation_noise_variances")}
    truth = test["map_estimate"]
    runs, apply_R = find_runs(a.exp, a.n_train), None
    for run in runs:
        sur, cfg = load_surrogate(run, a.device)
        if cfg["task"] == "fwd" and apply_R is None:             # builds the dolfin model once
            from pde import load_pde, precision_action
            apply_R = precision_action(load_pde(), a.device)
        pred = predict(sur, cfg, test, a.device, a.iters, apply_R)
        err = np.linalg.norm(pred - truth, axis=1) / np.linalg.norm(truth, axis=1)
        (run / "test").mkdir(exist_ok=True)
        np.save(run / "test" / "predictions.npy", pred); np.save(run / "test" / "errors.npy", err)
        print(f"[{run.parent.name} {run.name}] rel. error over {a.n_test} test samples: {err.mean():.4f} +/- {err.std():.4f}")
