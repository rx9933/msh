"""Training-history plots: loss.png (train vs val total), components.png (L2 / Jacobian parts, h1 only), lr.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _fig(title, series, ylabel, path, log=True):
    plt.figure(figsize=(8, 5))
    for label, y, style in series:
        plt.plot(range(1, len(y) + 1), y, style, label=label)
    plt.xlabel("Epoch"); plt.ylabel(ylabel); plt.title(title); plt.grid(True, which="both", ls="--", alpha=0.5)
    if log:
        plt.yscale("log")
    plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()


def plot_history(h, title, out_dir):
    """h: dict of per-epoch lists (train_loss, val_loss, train_l2, val_l2, [train_jac, val_jac], lr)."""
    p = out_dir / "plots"; p.mkdir(parents=True, exist_ok=True)
    _fig(f"{title}: total loss", [("train", h["train_loss"], "b-"), ("val", h["val_loss"], "r--")], "Loss", p / "loss.png")
    if "val_jac" in h:
        _fig(f"{title}: L2 / Jacobian components",
             [("train L2", h["train_l2"], "b-"), ("val L2", h["val_l2"], "r--"),
              ("train Jac", h["train_jac"], "c-"), ("val Jac", h["val_jac"], "m--")], "Normalized loss", p / "components.png")
    _fig(f"{title}: learning rate", [("lr", h["lr"], "k-")], "Learning rate", p / "lr.png")
