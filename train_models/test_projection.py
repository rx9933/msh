"""Test projecting and unprojecting parameters, data, and Jacobians.
Plots parameter fields on the FEniCS mesh using dolfin/hippylib just like main.py.

Usage:
    python3 test_projection.py --point map --idx 0
    python3 test_projection.py --point true --idx 0 --rank_param 400 --rank_data 256
    python3 test_projection.py --point map --idx 0 --subtract_mean
"""
import argparse
import json
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import dolfin as dl
sys.path.append("../../hippylib/")
import hippylib as hp

from paths import BASES, CONFIG, HERE, SUMMARY
sys.path.insert(0, str(HERE.parent / "pde_setup"))
from helmholtz_model import MultiFrequencyHelmholtzModel, helmholtz_settings


def rel_err(orig, recon):
    return float(np.linalg.norm(orig - recon) / (np.linalg.norm(orig) + 1e-15))


def load_basis(point, space, rank=None):
    d = BASES / point
    dec = np.load(d / f"AS_{space}_decoder.npy")
    enc = np.load(d / f"AS_{space}_encoder.npy")
    if rank is not None:
        assert rank <= dec.shape[1], f"{space} basis only has rank {dec.shape[1]} < {rank}"
        dec, enc = dec[:, :rank], enc[:, :rank]
    return dec, enc


def vec_to_func(arr, Vh_param):
    f = dl.Function(Vh_param)
    f.vector().set_local(np.asarray(arr, dtype=np.float64))
    f.vector().apply("insert")
    return f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--point", choices=["true", "map"], default="map")
    p.add_argument("--idx", type=int, default=0)
    p.add_argument("--rank_param", type=int, default=None)
    p.add_argument("--rank_data", type=int, default=None)
    p.add_argument("--subtract_mean", action="store_true",
                   help="Subtract prior_mean before projecting the parameter")
    p.add_argument("--out", type=str, default=None)
    a = p.parse_args()

    # Build mesh / parameter function space (same as compute_coders.py)
    settings = helmholtz_settings()
    settings.update(json.loads(CONFIG.read_text())["model_settings"])
    model = MultiFrequencyHelmholtzModel(settings)
    Vh_param = model.Vh[hp.PARAMETER]

    # Load bases
    dec_m, enc_m = load_basis(a.point, "param", a.rank_param)
    dec_q, enc_q = load_basis(a.point, "data", a.rank_data)
    r_m, r_q = dec_m.shape[1], dec_q.shape[1]

    # Load summary data
    P = np.load(SUMMARY / "parameters.npz")
    param_key = "true_parameter" if a.point == "true" else "map_estimate"
    data_key = "clean_data" if a.point == "true" else "data"

    m = np.asarray(P[param_key][a.idx], dtype=np.float64)
    m_prior = np.asarray(P["prior_mean"][a.idx], dtype=np.float64)
    q = np.asarray(P[data_key][a.idx], dtype=np.float64)
    J = np.asarray(
        np.load(SUMMARY / f"forward_jacobian_at_{a.point}.npy", mmap_mode="r")[a.idx],
        dtype=np.float64,
    )

    # Project -> Unproject
    if a.subtract_mean:
        m_centered = m - m_prior
        m_hat = m_prior + dec_m @ (enc_m.T @ m_centered)
    else:
        m_hat = dec_m @ (enc_m.T @ m)

    m_err_arr = m_hat - m

    q_hat = dec_q @ (enc_q.T @ q)
    J_hat = dec_q @ (enc_q.T @ J @ dec_m) @ enc_m.T
    J_data_only = dec_q @ (enc_q.T @ J)
    J_param_only = (J @ dec_m) @ enc_m.T

    err_m = rel_err(m, m_hat)
    err_q = rel_err(q, q_hat)
    err_J = rel_err(J, J_hat)

    print(f"=== Point: {a.point} | Sample: {a.idx} | r_param={r_m}, r_data={r_q} | subtract_mean={a.subtract_mean} ===")
    print(f"  Parameter ({param_key}) rel err : {err_m:.4e}")
    print(f"  Data      ({data_key})  rel err : {err_q:.4e}")
    print(f"  Jacobian  (both sides)  rel err : {err_J:.4e}")
    print(f"    -> data-side only             : {rel_err(J, J_data_only):.4e}")
    print(f"    -> param-side only            : {rel_err(J, J_param_only):.4e}")

    # Convert parameter vectors to dolfin Functions
    m_func = vec_to_func(m, Vh_param)
    m_hat_func = vec_to_func(m_hat, Vh_param)
    m_err_func = vec_to_func(m_err_arr, Vh_param)

    # --- 1) Parameter plot using dl.plot (same style as main.py) ---
    vmin_param = min(m.min(), m_hat.min())
    vmax_param = max(m.max(), m_hat.max())
    err_max = max(np.abs(m_err_arr).max(), 1e-12)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    plt.sca(axes[0])
    c1 = dl.plot(m_func, vmin=vmin_param, vmax=vmax_param)
    plt.colorbar(c1, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title(f"{param_key} (orig)")

    plt.sca(axes[1])
    c2 = dl.plot(m_hat_func, vmin=vmin_param, vmax=vmax_param)
    plt.colorbar(c2, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title(f"Reconstructed (r={r_m})")

    plt.sca(axes[2])
    c3 = dl.plot(m_err_func, cmap="RdBu_r", vmin=-err_max, vmax=err_max)
    plt.colorbar(c3, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title(f"Difference (Recon - Orig)\nrel err = {err_m:.3f}")

    tag = "_centered" if a.subtract_mean else ""
    out_param = a.out or str(HERE / f"test_param_{a.point}_idx{a.idx}{tag}.png")
    fig.savefig(out_param, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved parameter plot to {out_param}")

    # --- 2) Data & Jacobian plot ---
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))

    axes2[0, 0].plot(q, lw=0.8); axes2[0, 0].set_title(f"Data {data_key} (orig)")
    axes2[0, 1].plot(q_hat, lw=0.8); axes2[0, 1].set_title(f"Data recon (r={r_q})")
    axes2[0, 2].plot(q - q_hat, lw=0.8, color="tab:red"); axes2[0, 2].set_title(f"Data error (rel={err_q:.3f})")
    for ax in axes2[0]:
        ax.grid(True, alpha=0.3); ax.set_xlabel("Obs index")

    vmax_j = np.max(np.abs(J))
    im0 = axes2[1, 0].imshow(J, aspect="auto", cmap="RdBu_r", vmin=-vmax_j, vmax=vmax_j)
    axes2[1, 0].set_title("Jacobian J (orig)")
    fig2.colorbar(im0, ax=axes2[1, 0], fraction=0.046, pad=0.04)

    im1 = axes2[1, 1].imshow(J_hat, aspect="auto", cmap="RdBu_r", vmin=-vmax_j, vmax=vmax_j)
    axes2[1, 1].set_title("Jacobian recon")
    fig2.colorbar(im1, ax=axes2[1, 1], fraction=0.046, pad=0.04)

    J_err = J - J_hat
    emax_j = np.max(np.abs(J_err))
    im2 = axes2[1, 2].imshow(J_err, aspect="auto", cmap="RdBu_r", vmin=-emax_j, vmax=emax_j)
    axes2[1, 2].set_title(f"J error (rel={err_J:.3f})")
    fig2.colorbar(im2, ax=axes2[1, 2], fraction=0.046, pad=0.04)
    for ax in axes2[1]:
        ax.set_xlabel("param DOF"); ax.set_ylabel("obs index")

    fig2.tight_layout()
    out_dj = str(HERE / f"test_data_jacobian_{a.point}_idx{a.idx}{tag}.png")
    fig2.savefig(out_dj, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved data/Jacobian plot to {out_dj}")


if __name__ == "__main__":
    main()