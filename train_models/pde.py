"""The Helmholtz PDE model (needs dolfin: set PKG_CONFIG_PATH to the env's lib/pkgconfig). Used by compute_coders.py and evaluate.py."""
import json
import sys

import numpy as np

from paths import CONFIG, HERE


def load_pde():
    """MultiFrequencyHelmholtzModel built from the dataset pipeline's model_settings."""
    sys.path.insert(0, str(HERE.parent / "pde_setup"))
    from helmholtz_model import MultiFrequencyHelmholtzModel, helmholtz_settings
    settings = helmholtz_settings()
    settings.update(json.loads(CONFIG.read_text())["model_settings"])
    return MultiFrequencyHelmholtzModel(settings)


def precision_action(pde, device):
    """r -> R r for the (matrix-free) prior precision, as a torch function of a float32 tensor."""
    import dolfin as dl
    import torch
    R = pde.prior.R
    x, y = dl.Vector(R.mpi_comm()), dl.Vector(R.mpi_comm())
    R.init_vector(x, 0); R.init_vector(y, 0)

    def apply(r):
        if not torch.isfinite(r).all() or r.abs().max() > 1e6:   # diverged optimizer iterate (parameters are O(1)): skip PETSc, propagate NaN
            return torch.full_like(r, float("nan"))
        x.set_local(r.detach().cpu().numpy().astype(np.float64))
        R.mult(x, y)
        return torch.from_numpy(y.get_local()).float().to(device)
    apply(torch.zeros(x.size()))        # first PETSc solve before any GPU kernel runs (otherwise KSPSolve fails here)
    return apply
