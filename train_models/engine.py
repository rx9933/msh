"""One generic trainer for every experiment: L2 or H1 (autodiff Jacobian), optional plateau LR + early stopping."""
import copy
import json

import torch
from torch.func import jacfwd, jacrev, jvp, vmap
from torch.utils.data import DataLoader

from archs import build, flip_init, load_net
from data import build_data
from experiments import EXPERIMENTS, run_dir
from plotting import plot_history


def normalized_f_mse(pred, true):
    """mean_i ||pred_i - true_i||_F^2 / mean_i ||true_i||_F^2  (same as the old normalized_l2 / normalized_f_mse)."""
    dims = tuple(range(1, pred.dim()))
    return ((pred - true) ** 2).sum(dims).mean() / (true ** 2).sum(dims).mean()


def jacobian_pair(model, d_in, d_out, probes=None):
    """-> f(x, J) = (network Jacobian, data Jacobian J), comparable tensors, by autodiff. Exact (B, d_out, d_in) by default (forward
    mode if d_in <= d_out, else reverse); with `probes` = k, the Jacobians are applied to k random Gaussian directions v,
    (B, k, d_out): E ||(J_net - J) v||^2 = ||J_net - J||_F^2, an unbiased estimate that is far cheaper for large networks."""
    if probes is None:
        net_jac = vmap((jacfwd if d_in <= d_out else jacrev)(model))
        return lambda x, J: (net_jac(x), J)
    jvps = vmap(lambda x, V: vmap(lambda v: jvp(model, (x,), (v,))[1])(V))

    def pair(x, J):
        V = torch.randn(len(x), probes, d_in, device=x.device)
        return jvps(x, V), torch.einsum("bqm,bkm->bkq", J, V)
    return pair


def train(exp, n_train, n_val=200, rQ=256, rM=400, beta=1.0, device="cuda:0", seed=0, epochs=None, workers=4):
    cfg = copy.deepcopy(EXPERIMENTS[exp])
    cfg["epochs"] = cfg["epochs"] if epochs is None else epochs
    torch.manual_seed(seed)
    out = run_dir(exp, n_train, rQ, rM, beta)
    out.mkdir(parents=True, exist_ok=True)
    h1 = cfg["mode"] == "h1"

    train_ds, val_ds, info = build_data(cfg, n_train, n_val, rQ, rM)
    lazy = not hasattr(train_ds, "tensors")
    loader = lambda ds, shuffle: DataLoader(ds, cfg["batch"], shuffle=shuffle, num_workers=workers if lazy else 0,
                                            pin_memory=True, persistent_workers=lazy and workers > 0)
    tl, vl = loader(train_ds, True), loader(val_ds, False)

    model = build(cfg["arch"], info["d_in"], info["d_out"], **cfg["arch_kw"]).to(device)
    if cfg["init"]:       # flipped copy of a trained source network (same n_train)
        flip_init(load_net(run_dir(cfg["init"], n_train, rQ, rM, beta), device), model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", **cfg["sched"]) if cfg["sched"] else None
    jac = jacobian_pair(model, info["d_in"], info["d_out"], cfg["jac_probes"]) if h1 else None

    def step(batch, training):
        batch = [b.to(device, non_blocking=True) for b in batch]
        x, y = batch[:2]
        l2 = normalized_f_mse(model(x), y)
        jl = normalized_f_mse(*jac(x, batch[2])) if h1 else torch.zeros((), device=device)
        loss = l2 + beta * jl
        if training:
            opt.zero_grad(); loss.backward(); opt.step()
        return len(x), loss.item(), l2.item(), jl.item()

    def epoch(loader, training):
        model.train(training)
        tot, n = torch.zeros(3), 0
        with torch.set_grad_enabled(training):
            for b in loader:
                k, *l = step(b, training)
                tot, n = tot + k * torch.tensor(l), n + k
        return (tot / n).tolist()

    keys = ["loss", "l2"] + (["jac"] if h1 else [])
    hist = {f"{s}_{k}": [] for s in ("train", "val") for k in keys} | {"lr": []}
    best, best_state, best_ep, bad = epoch(vl, False)[0], copy.deepcopy(model.state_dict()), -1, 0   # best_ep -1: initial weights
    for ep in range(cfg["epochs"]):
        for s, ld, tr in (("train", tl, True), ("val", vl, False)):
            for k, v in zip(["loss", "l2", "jac"], epoch(ld, tr)):
                if k in keys:
                    hist[f"{s}_{k}"].append(v)
        hist["lr"].append(opt.param_groups[0]["lr"])
        v = hist["val_loss"][-1]
        if sched:
            sched.step(v)
        if v < best:
            best, best_state, best_ep, bad = v, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if cfg["patience"] and bad >= cfg["patience"]:
                print(f"[{exp}] early stop at epoch {ep}"); break
        if ep % 10 == 0:
            print(f"[{exp}] ep {ep} " + " ".join(f"{k}={hist[k][-1]:.3e}" for k in hist if k != "lr"), flush=True)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():   # full-space relative error of the lifted prediction on the validation set
        pred = torch.cat([model(b[0].to(device)).cpu() for b in vl])
    y = info["y_val_full"]
    rel = ((info["lift"](pred) - y).norm(dim=1) / y.norm(dim=1)).mean().item()
    metrics = dict(best_epoch=best_ep, best_val_loss=best, val_rel_l2_fullspace=rel,
                   **{k: v[-1] for k, v in hist.items() if v})

    torch.save(dict(state_dict=model.state_dict(), arch=cfg["arch"], arch_kw=cfg["arch_kw"],
                    d_in=info["d_in"], d_out=info["d_out"]), out / "model.pth")
    (out / "history.json").write_text(json.dumps(hist))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps(dict(exp=exp, n_train=n_train, n_val=n_val, rQ=rQ, rM=rM, beta=beta,
                                                      seed=seed, **cfg), indent=2))
    if cfg["epochs"]:
        plot_history(hist, f"{exp} (n_train={n_train})", out)
    print(f"[{exp}] saved to {out}  val rel L2 (full space) = {rel:.4e}")
    return out, metrics
