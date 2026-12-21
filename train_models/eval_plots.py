"""Step 6. Comparison figures from the saved test results (style of multisourcehelmholtz/eval_models/plotting_utils.py).

    python eval_plots.py [--n_train 100 800] [--sample 0]

results/figures/
  solutions_ntrain<N>_sample<i>.pdf   forward models + true MAP, then inverse models; colorbar = range of the true MAP
  errors_ntrain<N>_sample<i>.pdf      |prediction - true MAP|; colorbar = 0 .. max error of DI-ED (else of all models)
  error_vs_ntrain.png, average_errors.txt   mean +/- std relative error over the test samples vs training-set size
Needs the dolfin env (dl.plot on the parameter mesh).
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from experiments import EXPERIMENTS
from paths import RESULTS, SUMMARY

plt.rcParams.update({'font.family': 'serif', 'font.size': 14, 'axes.labelsize': 14, 'axes.titlesize': 18,
                     'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12, 'figure.titlesize': 20})

# experiment -> (title, color, marker)
STYLE = {
    "rbno_l2": ("RB-NO", "#8B0000", "o"), "rbno_h1": ("RB-DINO", "#A0522D", "s"),
    "ed": ("ED", "#004953", "^"), "died": ("DI-ED", "#006400", "v"),
    "mlp": ("MLP", "#555555", "X"), "posa_l2": ("PONO", "#4B0082", "D"), "posa": ("POSINO", "#800080", "d"),
    "edinv": ("ED-Inv", "#064E93", "<"),
    "poed": ("PO-ED", "#FF4500", ">"), "posied": ("POSI-ED", "#2E8B57", "p"),
    "conv_fwd_l2": ("Conv-NO", "#C71585", "H"), "conv_fwd_h1": ("Conv-DINO", "#FF1493", "h"),
    "conv_inv_l2": ("Conv-Inv", "#0B6E4F", "8"), "conv_inv_h1": ("DI-Conv-Inv", "#20B2AA", "*"),
    "rbno_h1_map": ("RB-DINO (MAP basis)", "#D2691E", "P"), "rev_rbno": ("RB-DINO reversed", "#B8860B", "x"),
    "posa_flip": ("POSINO (flip-init)", "#C71585", "1"), "posied_flip": ("POSI-ED (flip-init)", "#228B22", "2"),
}
FIGURES = RESULTS / "figures"


def load_tests():
    """-> {exp: {n_train: (predictions (n_test, dM), errors (n_test,))}} from every run that was evaluated."""
    out = {}
    for f in sorted(RESULTS.glob("*/*/ntrain*/test/errors.npy")):
        run = f.parent.parent
        if run.parent.name not in STYLE:                # stale results of a removed experiment
            continue
        out.setdefault(run.parent.name, {})[int(run.name.split("_")[0][6:])] = (np.load(f.parent / "predictions.npy"), np.load(f))
    return out


def to_function(Vh, values):
    import dolfin as dl
    f = dl.Function(Vh)
    f.vector().set_local(values)
    return f


def plot_fields(preds, truth, Vh, n_train, kind, out):
    """preds: {exp: (dM,)}; truth: (dM,). kind: 'solution' or 'error'. Forward models + truth first, then inverse models (<= 6 per row)."""
    import dolfin as dl
    group = lambda inv: [e for e in EXPERIMENTS if (EXPERIMENTS[e]["task"] == "inv") == inv and e in preds]
    wrap = lambda names: [names[i:i + 6] for i in range(0, len(names), 6)]
    rows = wrap(group(False) + ["truth"]) + wrap(group(True))
    ncol = max(map(len, rows))
    fields = {e: to_function(Vh, np.abs(v - truth) if kind == "error" else v) for e, v in preds.items()}
    fields["truth"] = to_function(Vh, truth)

    if kind == "error":                         # colorbar from DI-ED's error (else the largest error)
        ref = fields["died"].vector().max() if "died" in fields else max(f.vector().max() for e, f in fields.items() if e != "truth")
        vmin, vmax, label, name = 0.0, ref, "Absolute Error", "Errors"
    else:                                       # colorbar from the true MAP
        vmin, vmax, label, name = truth.min(), truth.max(), "Magnitude", "Solutions"

    fig = plt.figure(figsize=(4 * ncol, 4 * len(rows)))
    gs = plt.GridSpec(len(rows), ncol + 1, figure=fig, width_ratios=[1] * ncol + [0.05], hspace=0.25, wspace=0.005)
    fig.suptitle(f'{name} Comparison (N={n_train})', fontsize=20, y=0.98)
    for r, row in enumerate(rows):
        for c, e in enumerate(row):
            ax = fig.add_subplot(gs[r, c])
            own = e == "truth" and kind == "error"          # the true MAP keeps its own scale in the error figure
            dl.plot(fields[e], vmin=truth.min() if own else vmin, vmax=truth.max() if own else vmax)
            ax.axis('off')
            ax.set_title("True MAP" if e == "truth" else STYLE[e][0] + (" Error" if kind == "error" else ""), fontsize=14, pad=5)
    cax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(vmin=vmin, vmax=vmax), cmap=plt.cm.viridis); sm.set_array([])
    cb = plt.colorbar(sm, cax=cax); cb.ax.tick_params(labelsize=12); cb.set_label(label, fontsize=14)
    fig.savefig(out, dpi=300, bbox_inches='tight'); plt.close(fig)
    print("saved", out)


def plot_error_vs_ntrain(tests, out):
    """Mean +/- std relative error over test samples vs training-set size, one curve per model."""
    plt.figure(figsize=(12, 8))
    for e, runs in tests.items():
        n = sorted(runs)
        title, color, marker = STYLE[e]
        plt.errorbar(n, [runs[k][1].mean() for k in n], yerr=[runs[k][1].std() for k in n], fmt=marker + '-', color=color,
                     label=title, capsize=5, capthick=2, markersize=8, linewidth=2)
    plt.xlabel('Training dataset size (N)', fontsize=16); plt.ylabel('Relative L2 error', fontsize=16)
    plt.title('Model Performance vs Training Size', fontsize=18)
    plt.yscale('log'); plt.xscale('log'); plt.grid(True, which="both", ls="-", alpha=0.3); plt.legend(fontsize=12, loc='upper right')
    plt.tight_layout(); plt.savefig(out, dpi=300, bbox_inches='tight'); plt.close()
    print("saved", out)


def write_table(tests, out):
    with open(out, "w") as f:
        f.write("model, n_train, mean_rel_error, std_rel_error\n")
        for e, runs in tests.items():
            for n in sorted(runs):
                f.write(f"{STYLE[e][0]}, {n}, {runs[n][1].mean():.6f}, {runs[n][1].std():.6f}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n_train", nargs="+", type=int, default=None, help="field figures for these sizes (default: all)")
    p.add_argument("--sample", type=int, default=0, help="which test sample to draw")
    a = p.parse_args()
    tests = load_tests()
    assert tests, f"no test results under {RESULTS}; run `python evaluate.py` first (after run.py has trained models)"
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_error_vs_ntrain(tests, FIGURES / "error_vs_ntrain.png")
    write_table(tests, FIGURES / "average_errors.txt")

    import hippylib as hp
    from pde import load_pde
    Vh = load_pde().Vh[hp.PARAMETER]
    n_test = len(next(iter(next(iter(tests.values())).values()))[0])
    truth = np.load(SUMMARY / "parameters.npz")["map_estimate"][-n_test:][a.sample]
    for n in a.n_train or sorted({n for r in tests.values() for n in r}):
        preds = {e: r[n][0][a.sample] for e, r in tests.items() if n in r}
        for kind, name in (("solution", "solutions"), ("error", "errors")):
            plot_fields(preds, truth, Vh, n, kind, FIGURES / f"{name}_ntrain{n}_sample{a.sample}.pdf")
