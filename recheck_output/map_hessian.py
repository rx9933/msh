import os, sys
import dolfin as dl
import numpy as np
import matplotlib.pyplot as plt
import hippylib as hp
# Resolve paths relative to map_hessian.py's location (recheck_output/)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MHS_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(MHS_DIR, 'pde_setup'))
sys.path.insert(0, os.path.abspath(os.path.join(MHS_DIR, '..', '..')))
from helmholtz_model import MultiFrequencyHelmholtzModel, helmholtz_settings

# 1. Initialize the model (must match the settings used to generate map.npy)
settings = helmholtz_settings()
settings['source_frequencies'] = [[800], [800], [800], [800]]
settings['source_frequencies'] = [
    [700, 800, 1000, 1500],
    [700, 800, 1000, 1500],
    [700, 800, 1000, 1500],
    [700, 800, 1000, 1500],]
settings['use_tv_regularization'] = False
model = MultiFrequencyHelmholtzModel(settings)

# Load prior_mean.npy and data.npy if saved alongside map_estimate.npy
fig_dir = "../multifreq_main_700_800_1000_1500"
model.prior.mean.set_local(np.load(os.path.join(fig_dir, "prior_mean.npy")))
model.prior.mean.apply("insert")

# Restore each frequency's observations and noise model before building its
# exact-Hessian linearization point.
data_values = np.load(os.path.join(fig_dir, "data.npy"))
metadata_path = os.path.join(fig_dir, "observation_metadata.npz")
if os.path.exists(metadata_path):
    with np.load(metadata_path) as metadata:
        saved_frequencies = metadata["frequencies"].tolist()
        saved_noise_variances = dict(
            zip(saved_frequencies, metadata["noise_variances"].tolist())
        )
else:
    # Older runs stored only the concatenated data vector; those runs used set()
    # iteration to order the unique frequencies.
    saved_frequencies = list(set(model.flat_frequencies))
    saved_noise_variances = {}
    print("Noise metadata not found; reconstructing the configured 1% noise level.")

if set(saved_frequencies) != set(model.frequency_models):
    raise ValueError(
        "Saved data frequencies do not match the configured model frequencies: "
        f"{saved_frequencies} vs {list(model.frequency_models)}."
    )

true_parameter = model.model.generate_vector(hp.PARAMETER)
true_parameter.set_local(np.load(os.path.join(fig_dir, "true_parameter.npy")))
true_parameter.apply("insert")
data_offset = 0
for freq in saved_frequencies:
    info = model.frequency_models[freq]
    misfit = info["misfit"]
    observed = dl.Vector()
    misfit.B.init_vector(observed, 0)
    data_end = data_offset + observed.size()
    if data_end > data_values.size:
        raise ValueError("Saved data vector is shorter than the model observations.")
    observed.set_local(data_values[data_offset:data_end])
    observed.apply("insert")
    misfit.d = observed
    data_offset = data_end

    if freq in saved_noise_variances:
        misfit.noise_variance = saved_noise_variances[freq]
    else:
        state_true = info["pde"].generate_state()
        info["pde"].solveFwd(state_true, [state_true, true_parameter, None])
        clean_observations = dl.Vector()
        misfit.B.init_vector(clean_observations, 0)
        misfit.B.mult(state_true, clean_observations)
        noise_std_dev = 0.01 * clean_observations.norm("linf")
        if noise_std_dev < 1e-12:
            noise_std_dev = 1e-6
        misfit.noise_variance = noise_std_dev * noise_std_dev

if data_offset != data_values.size:
    raise ValueError(
        f"Saved data vector has {data_values.size - data_offset} unused values."
    )

# 2. Reconstruct x_map = [state, parameter, adjoint] from map.npy
x_map = model.model.generate_vector("ALL")
x_map[hp.PARAMETER].set_local(np.load(os.path.join(fig_dir, "map_estimate.npy")))
x_map[hp.PARAMETER].apply("insert")

# Solve forward problem at m_map to populate u_map
model.model.solveFwd(x_map[hp.STATE], x_map)

# 3. Set the linearization point for every frequency and build the Hessian.
gauss_newton = False
model.setPointForHessianEvaluations(x_map, gauss_newton)

# Hmisfit: H_misfit v = lambda * R v  (eigenvalues lambda_i decay toward 0)
# Full H:  (H_misfit + R) v = (1 + lambda) * R v  (eigenvalues decay toward 1)
H_misfit = hp.ReducedHessian(model.model, misfit_only=True)
H_misfit.gauss_newton_approx = gauss_newton

# 4. Compute top-k generalized eigenvalues via randomized double-pass GEVP
rank = 300
oversampling = 10
m_dummy = model.model.generate_vector(hp.PARAMETER)
Omega = hp.MultiVector(m_dummy, rank + oversampling)
hp.parRandom.normal(1.0, Omega)

eigvals_misfit, eigvecs = hp.doublePassG(
    H_misfit,
    model.prior.R,
    model.prior.Rsolver,
    Omega,
    rank,
    s=1,
    check=False
)

# Sort descending
eigvals_misfit = np.sort(np.array(eigvals_misfit))[::-1]
eigvals_full = 1.0 + eigvals_misfit  # Eigenvalues of full prior-preconditioned Hessian

# Save spectrum
np.savez(
    os.path.join(fig_dir, f"hessian_spectrum_rank{rank}.npz"),
    eigvals_misfit=eigvals_misfit,
    eigvals_full=eigvals_full
)

# 5. Plot the eigenspectra
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: Raw generalized eigenvalues (Data-Misfit vs Full Hessian)
axes[0].semilogy(np.arange(1, rank + 1), eigvals_misfit, "o-", markersize=4, label=r"$H_{\mathrm{misfit}}$ ($\lambda_i$)")
axes[0].semilogy(np.arange(1, rank + 1), eigvals_full, "s-", markersize=4, label=r"Full $H$ ($1 + \lambda_i$)")
axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Prior noise floor ($\lambda = 1$)")
axes[0].set_xlabel("Eigenvalue Index $i$")
axes[0].set_ylabel("Generalized Eigenvalue")
axes[0].set_title("Prior-Preconditioned Hessian Eigenspectrum")
axes[0].legend()
axes[0].grid(True, which="both", alpha=0.3)

# Right: Normalized decay & cumulative energy (for truncation rank selection)
axes[1].semilogy(np.arange(1, rank + 1), eigvals_misfit / eigvals_misfit[0], "o-", markersize=4, label=r"Normalized $\lambda_i / \lambda_1$")
cum_energy = np.cumsum(eigvals_misfit) / np.sum(eigvals_misfit)
ax2_twin = axes[1].twinx()
ax2_twin.plot(np.arange(1, rank + 1), cum_energy, "r--", linewidth=2, label="Cumulative Energy")
ax2_twin.set_ylabel("Cumulative Fraction", color="r")
ax2_twin.set_ylim([0, 1.05])

axes[1].set_xlabel("Eigenvalue Index $i$")
axes[1].set_ylabel(r"$\lambda_i / \lambda_1$")
axes[1].set_title("Spectral Decay & Truncation Rank")
axes[1].grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(fig_dir, f"hessian_eigenspectrum_rank{rank}.png"), dpi=200)
plt.close()