#!/usr/bin/env python3
"""Check a saved POSA Jacobian using the MAP finite-difference helper."""

import sys
from pathlib import Path

import dolfin as dl
import hippylib as hp
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pde_setup"))
sys.path.insert(0, str(ROOT.parent.parent))

from helmholtz_model import MultiFrequencyHelmholtzModel, helmholtz_settings
from map_point_generator import finite_difference_posa_jacobian


results = ROOT / "multifreq_main_700_800_1000_1500"
# results = ROOT / "multifreq_main_800"
rank = 260
metadata_file = results / "observation_metadata.npz"
frequencies = (
    np.load(metadata_file)["frequencies"].astype(float).tolist()
    if metadata_file.exists()
    else [800.0]
)

settings = helmholtz_settings()
settings["source_frequencies"] = [frequencies] * settings["n_sources"]
model = MultiFrequencyHelmholtzModel(settings)
model.prior.mean.set_local(np.load(results / "prior_mean.npy"))
model.prior.mean.apply("insert")

true_parameter = model.generate_vector(hp.PARAMETER)
true_parameter.set_local(np.load(results / "true_parameter.npy"))
true_parameter.apply("insert")
data = np.load(results / "data.npy")

if metadata_file.exists():
    with np.load(metadata_file) as metadata:
        data_order = metadata["frequencies"].astype(float).tolist()
        noise_variances = dict(
            zip(data_order, metadata["noise_variances"].astype(float).tolist())
        )
else:
    data_order = list(model.frequency_models)
    noise_variances = {}

offset = 0
noise_std = []
for freq in data_order:
    info = model.frequency_models[freq]
    misfit = info["misfit"]
    observed = dl.Vector()
    misfit.B.init_vector(observed, 0)
    end = offset + observed.size()
    observed.set_local(data[offset:end])
    observed.apply("insert")
    misfit.d = observed
    offset = end

    if freq not in noise_variances:
        state = info["pde"].generate_state()
        info["pde"].solveFwd(state, [state, true_parameter, None])
        clean_data = dl.Vector()
        misfit.B.init_vector(clean_data, 0)
        misfit.B.mult(state, clean_data)
        std = 0.01 * clean_data.norm("linf")
        noise_variances[freq] = max(std, 1e-6) ** 2
    misfit.noise_variance = noise_variances[freq]
    noise_std.extend([np.sqrt(noise_variances[freq])] * observed.size())

if offset != data.size:
    raise ValueError(f"Loaded {offset} of {data.size} saved observations.")

x_map = model.model.generate_vector("ALL")
x_map[hp.PARAMETER].set_local(np.load(results / "map_estimate.npy"))
x_map[hp.PARAMETER].apply("insert")
model.model.solveFwd(x_map[hp.STATE], x_map)

posa = np.load(results / f"map_data_jacobian_rank_{rank}.npy")
rng = np.random.default_rng(2)
direction = np.asarray(noise_std) * rng.standard_normal(data.size)
data_test = dl.Vector(model.mesh.mpi_comm(), data.size)
data_test.set_local(direction)
data_test.apply("insert")


# --- Step 1: Check saved forward Jacobian J against -dg/dd ---
eps_check = 1e-4
orig_data = []
misfits = [model.frequency_models[f]["misfit"] for f in data_order]
data_sizes = []
for m in misfits:
    orig_data.append(m.d.copy())
    data_sizes.append(m.d.size())
offsets = np.cumsum([0] + data_sizes)

def _set_d(sign):
    for i, m in enumerate(misfits):
        m.d.set_local(orig_data[i].get_local() + sign * eps_check * direction[offsets[i]:offsets[i + 1]])
        m.d.apply("insert")

g_plus = model.generate_vector(hp.PARAMETER)
g_minus = model.generate_vector(hp.PARAMETER)
_set_d(1.0)
model.model.evalGradientParameter(x_map, g_plus)
_set_d(-1.0)
model.model.evalGradientParameter(x_map, g_minus)
for m, d0 in zip(misfits, orig_data):
    m.d.zero()
    m.d.axpy(1.0, d0)

rhs_fd = -(g_plus.get_local() - g_minus.get_local()) / (2.0 * eps_check)

J_saved = np.load(results / "forward_jacobian_at_map.npy")
noise_var_vec = np.asarray(noise_std) ** 2
rhs_from_J = J_saved.T @ (direction / noise_var_vec)

print("=== Step 1: Forward Jacobian check ===")
print("  noise_variances:", noise_variances)
print("  ||rhs_from_J|| / ||rhs_fd||:", np.linalg.norm(rhs_from_J) / np.linalg.norm(rhs_fd))
print("  cos_sim(rhs_from_J, rhs_fd):", np.dot(rhs_from_J, rhs_fd) / (np.linalg.norm(rhs_from_J) * np.linalg.norm(rhs_fd)))


errors = finite_difference_posa_jacobian(
    model.model, x_map, data_test, posa, base_dir=str(results)
)
print(f"FD errors by step size: {errors}")
