"""Step 2. Compute and SAVE the reduced bases from ALL summarized samples (recipe of multisourcehelmholtz/compute_coders.py).

Active subspaces of the forward Jacobians J = dq/dm, at two linearization points:
  true : J at the true parameter  (used by the forward models)
  map  : J at the MAP point       (used by the inverse / post-optimality models)
  param space: mean(J^T J) v = lambda R v  (R = prior precision) -> decoder V, encoder R V
  data  space: mean(J J^T) v = lambda v                          -> decoder V, encoder V^T
Solved with hippylib's randomized doublePassG (needs dolfin: set PKG_CONFIG_PATH to the env's lib/pkgconfig).

    python compute_coders.py --rank_param 400 --rank_data 256

Saves bases/<point>/AS_<param|data>_{decoder,encoder,d}.npy, AS_<space>_eigenvalues.pdf and info.json.
Training later slices the leading rQ / rM columns, so compute the largest ranks you will want.
"""
import argparse
import json
import sys

import numpy as np

from paths import BASES, CONFIG, HERE, SUMMARY

POINTS = ("true", "map")


def load_basis(point, space, rank=None):
    """-> (decoder, encoder), each (dim, rank), for point in {"true","map"}, space in {"param","data"}; rank=None -> all saved columns."""
    d = BASES / point
    dec, enc = (np.load(d / f"AS_{space}_{k}.npy") for k in ("decoder", "encoder"))
    rank = rank or dec.shape[1]
    assert rank <= dec.shape[1], f"{d} holds rank {dec.shape[1]} < requested {rank}; rerun compute_coders.py"
    return dec[:, :rank], enc[:, :rank]


class DenseOperator:
    """hippylib operator y = G x for a dense symmetric matrix G."""
    def __init__(self, G):
        self.G = G

    def init_vector(self, x, dim):
        x.init(self.G.shape[0])

    def mult(self, x, y):
        y.set_local(self.G @ x.get_local())


class IdentityOperator:
    def __init__(self, size):
        self.size = size

    def init_vector(self, x, dim):
        x.init(self.size)

    def mult(self, x, y):
        y.zero(); y.axpy(1.0, x)

    def solve(self, y, x):
        y.zero(); y.axpy(1.0, x)


def mean_grams(J_file, device, chunk=16):
    """mean J^T J (dM x dM) and mean J J^T (dQ x dQ) over all samples, streamed from the memory-mapped J."""
    import torch
    J = np.load(J_file, mmap_mode="r")
    GTJ = GJJ = 0
    for i in range(0, len(J), chunk):
        b = torch.from_numpy(np.asarray(J[i:i + chunk])).to(device)
        GTJ, GJJ = GTJ + torch.einsum("bqm,bqn->mn", b, b), GJJ + torch.einsum("bqm,bpm->qp", b, b)
    return (GTJ / len(J)).double().cpu().numpy(), (GJJ / len(J)).double().cpu().numpy()


def active_subspace(G, B, Binv, rank, oversample):
    """Generalized eigenproblem G v = lambda B v -> (eigenvalues, MultiVector of eigenvectors)."""
    import dolfin as dl
    import hippylib as hp
    A = DenseOperator(G)
    v = dl.Vector(); A.init_vector(v, 0)
    Omega = hp.MultiVector(v, rank + oversample)
    hp.parRandom.normal(1.0, Omega)
    return hp.doublePassG(A, B, Binv, Omega, rank, s=1)


def save_space(out, space, d, V, W):
    """Save decoder V, encoder W (= metric * V) and the spectrum; check W^T V = I."""
    import hippyflow as hf
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    decoder, encoder = hf.mv_to_dense(V), hf.mv_to_dense(W)
    err = float(np.linalg.norm(encoder.T @ decoder - np.eye(decoder.shape[1])))
    print(f"[{out.name}/{space}] ||Psi^* Psi - I|| = {err:.2e}")
    assert err < 1e-5, "basis not orthonormal"
    for k, a in (("decoder", decoder), ("encoder", encoder), ("d", np.asarray(d))):
        np.save(out / f"AS_{space}_{k}.npy", a)
    fig, ax = plt.subplots()
    ax.semilogy(np.arange(len(d)), d); ax.grid()
    ax.set(xlabel="index", ylabel="eigenvalue", title=f"AS spectrum ({out.name} point, {space} space)")
    fig.savefig(out / f"AS_{space}_eigenvalues.pdf"); plt.close(fig)
    return err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank_param", type=int, default=400)
    p.add_argument("--rank_data", type=int, default=256)
    p.add_argument("--oversample", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()

    import hippylib as hp
    sys.path.insert(0, str(HERE.parent / "pde_setup"))
    from helmholtz_model import MultiFrequencyHelmholtzModel, helmholtz_settings
    settings = helmholtz_settings()
    settings.update(json.loads(CONFIG.read_text())["model_settings"])
    prior = MultiFrequencyHelmholtzModel(settings).prior

    n = len(np.load(SUMMARY / "parameters.npz")["model_ids"])
    info = dict(n_samples=n, rank_param=a.rank_param, rank_data=a.rank_data, oversample=a.oversample)
    for point in POINTS:
        out = BASES / point; out.mkdir(parents=True, exist_ok=True)
        GTJ, GJJ = mean_grams(SUMMARY / f"forward_jacobian_at_{point}.npy", a.device)

        d, V = active_subspace(GTJ, prior.R, prior.Rsolver, a.rank_param, a.oversample)       # encoder = R V
        RV = hp.MultiVector(V[0], V.nvec()); RV.zero(); hp.MatMvMult(prior.R, V, RV)
        info[f"orth_err_{point}_param"] = save_space(out, "param", d, V, RV)

        I = IdentityOperator(GJJ.shape[0])
        d, V = active_subspace(GJJ, I, I, a.rank_data, a.oversample)
        info[f"orth_err_{point}_data"] = save_space(out, "data", d, V, V)
        (out / "info.json").write_text(json.dumps(info, indent=2))
    print("saved bases to", BASES)


if __name__ == "__main__":
    main()
