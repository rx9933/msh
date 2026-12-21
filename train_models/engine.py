"""One generic trainer for every experiment: L2 or H1 (autodiff Jacobian), optional plateau LR + early stopping."""
import copy
import json

import torch
from torch.func import jacfwd, jacrev, vmap
from torch.utils.data import DataLoader

from archs import build
from data import build_data
from experiments import EXPERIMENTS, run_dir
from plotting import plot_history


def normalized_f_mse(pred, true):
    """mean_i ||pred_i - true_i||_F^2 / mean_i ||true_i||_F^2  (same as the old normalized_l2 / normalized_f_mse)."""
    dims = tuple(range(1, pred.dim()))
    return ((pred - true) ** 2).sum(dims).mean() / (true ** 2).sum(dims).mean()


def train(exp, n_train, n_val=200, rQ=256, rM=400, beta=1.0, device="cuda:0", seed=0, epochs=None, workers=4):
    cfg = copy.deepcopy(EXPERIMENTS[exp])
    cfg["epochs"] = epochs or cfg["epochs"]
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
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", **cfg["sched"]) if cfg["sched"] else None
    # forward-mode Jacobian is cheaper when there are fewer inputs than outputs
    jac = vmap((jacfwd if info["d_in"] <= info["d_out"] else jacrev)(model)) if h1 else None

    def step(batch, training):
        batch = [b.to(device, non_blocking=True) for b in batch]
        x, y = batch[:2]
        l2 = normalized_f_mse(model(x), y)
        jl = normalized_f_mse(jac(x), batch[2]) if h1 else torch.zeros((), device=device)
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
    best, best_state, best_ep, bad = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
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
                   **{k: v[-1] for k, v in hist.items()})

    torch.save(dict(state_dict=model.state_dict(), arch=cfg["arch"], arch_kw=cfg["arch_kw"],
                    d_in=info["d_in"], d_out=info["d_out"]), out / "model.pth")
    (out / "history.json").write_text(json.dumps(hist))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps(dict(exp=exp, n_train=n_train, n_val=n_val, rQ=rQ, rM=rM, beta=beta,
                                                      seed=seed, **cfg), indent=2))
    plot_history(hist, f"{exp} (n_train={n_train})", out)
    print(f"[{exp}] saved to {out}  val rel L2 (full space) = {rel:.4e}")
    return out, metrics
