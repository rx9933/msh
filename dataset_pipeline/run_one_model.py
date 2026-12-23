#!/usr/bin/env python3
"""Solve the configured inverse problem for one model-array entry."""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
MSH = HERE.parent
sys.path.insert(0, str(MSH / "pde_setup"))
# hippylib is not pip-installed in the env; use the checkout next to msh/ unless already importable.
for _extra in (MSH.parent / "hippylib", MSH.parent / "hippyflow"):
    if _extra.is_dir() and str(_extra) not in sys.path:
        sys.path.append(str(_extra))


def load_config(path: Path) -> dict[str, Any]:
    config_path = path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ("model_dir", "output_dir"):
        value = Path(config[key]).expanduser()
        config[key] = (config_path.parent / value).resolve() if not value.is_absolute() else value
    return config


def discover_models(config: dict[str, Any]) -> list[Path]:
    def natural_key(path: Path):
        return tuple(
            (0, int(part)) if part.isdigit() else (1, part.lower())
            for part in re.split(r"(\d+)", path.name)
        )

    files = sorted(
        (
            path for path in Path(config["model_dir"]).iterdir()
            if path.is_file() and fnmatch.fnmatch(path.name, config["model_glob"])
        ),
        key=natural_key,
    )
    if not files:
        raise FileNotFoundError(f"No {config['model_glob']} files in {config['model_dir']}")
    return files


def count_models(files: list[Path]) -> int:
    count = 0
    for path in files:
        array = np.load(path, mmap_mode="r")
        if array.ndim not in (3, 4):
            raise ValueError(f"Expected [N,H,W] or [N,C,H,W] array, got {array.shape}: {path}")
        count += int(array.shape[0])
    return count


def get_model(files: list[Path], model_id: int):
    remaining = model_id
    for path in files:
        array = np.load(path, mmap_mode="r")
        if remaining < array.shape[0]:
            return np.asarray(array[remaining]), {
                "model_id": model_id,
                "model_file": str(path),
                "model_index_in_file": remaining,
            }
        remaining -= int(array.shape[0])
    raise IndexError(f"Model ID {model_id} is outside the discovered model files")


def atomic_save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, np.asarray(array))
    os.replace(temporary, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(temporary, path)


def ensure_observation_metadata(directory: Path, manifest: dict[str, Any]) -> None:
    metadata_path = directory / "observation_metadata.npz"
    if metadata_path.exists():
        return

    frequencies_path = directory / "observation_frequencies.npy"
    variances_path = directory / "observation_noise_variances.npy"
    if frequencies_path.exists() and variances_path.exists():
        frequencies = np.load(frequencies_path)
        noise_variances = np.load(variances_path)
    else:
        variances_by_frequency = manifest.get("noise_variances_by_frequency", {})
        if not variances_by_frequency:
            raise FileNotFoundError(
                f"Cannot create {metadata_path}: saved frequency and noise variance arrays are missing."
            )
        frequencies = np.asarray(list(variances_by_frequency), dtype=float)
        noise_variances = np.asarray(list(variances_by_frequency.values()), dtype=float)
    atomic_savez(
        metadata_path,
        frequencies=np.asarray(frequencies, dtype=float),
        noise_variances=np.asarray(noise_variances, dtype=float),
    )


def make_parameter(model, velocity: np.ndarray, config: dict[str, Any]):
    import dolfin as dl
    import hippylib as hp
    from scipy.interpolate import RegularGridInterpolator

    channel = int(config["velocity_channel"])
    if velocity.ndim == 3:
        if not 0 <= channel < velocity.shape[0]:
            raise IndexError(f"velocity_channel {channel} outside shape {velocity.shape}")
        field = velocity[channel]
    elif velocity.ndim == 2:
        field = velocity
    else:
        raise ValueError(f"Expected a [H,W] or [C,H,W] model, got {velocity.shape}")

    box_pml = model.settings["box_pml"]
    ny, nx = field.shape
    interpolator = RegularGridInterpolator(
        (
            np.linspace(box_pml[1], box_pml[3], ny),
            np.linspace(box_pml[0], box_pml[2], nx),
        ),
        field,
        method="linear",
        bounds_error=False,
        fill_value=float(np.mean(field)),
    )
    space = model.Vh[hp.PARAMETER]
    xy = space.tabulate_dof_coordinates().reshape(-1, 2)
    values = interpolator(np.column_stack((xy[:, 1], xy[:, 0])))
    values = values * float(config["velocity_scale"])
    parameter = dl.Function(space)
    parameter.vector().set_local(values)
    parameter.vector().apply("insert")
    return parameter, field


def make_observations(model, parameter, rng, config):
    import dolfin as dl
    import hippylib as hp

    observations = {}
    states = {}
    noise_variances = {}
    for frequency, info in model.frequency_models.items():
        point = info["model"].generate_vector()
        point[hp.PARAMETER] = parameter.vector()
        info["model"].solveFwd(point[hp.STATE], point)

        data = dl.Vector()
        info["misfit"].B.init_vector(data, 0)
        info["misfit"].B.mult(point[hp.STATE], data)
        clean = data.get_local().copy()
        noise_std = float(config["noise_relative_std"]) * float(np.max(np.abs(clean)))
        if noise_std < float(config["noise_zero_threshold"]):
            noise_std = float(config["noise_fallback_std"])
        noisy = clean + rng.normal(0.0, noise_std, clean.shape)
        data.set_local(noisy)
        data.apply("insert")
        info["misfit"].d = data
        info["misfit"].noise_variance = noise_std**2

        observations[frequency] = (clean, noisy)
        states[frequency] = point[hp.STATE].get_local().copy()
        noise_variances[frequency] = noise_std**2
        print(
            f"  {frequency:g} Hz: {clean.size} observations, noise std={noise_std:.6e}",
            flush=True,
        )
    return observations, states, noise_variances


def solve_map(model, prior_mean, true_parameter, config):
    import hippylib as hp

    point = model.model.generate_vector("ALL")
    point[hp.PARAMETER].zero()
    options = config["map_solver"]
    initial_guess = options.get("initial_guess", "prior_mean")
    if initial_guess == "prior_mean":
        initial_parameter = prior_mean
    elif initial_guess == "true_parameter":
        initial_parameter = true_parameter.vector()
    else:
        raise ValueError("map_solver.initial_guess must be 'prior_mean' or 'true_parameter'")
    point[hp.PARAMETER].axpy(1.0, initial_parameter)
    model.model.solveFwd(point[hp.STATE], point)

    solver = hp.ReducedSpaceNewtonCG(model.model)
    solver.parameters["rel_tolerance"] = options["rel_tolerance"]
    solver.parameters["abs_tolerance"] = options["abs_tolerance"]
    solver.parameters["max_iter"] = options["max_iter"]
    solver.parameters["GN_iter"] = options["gauss_newton_iterations"]
    solver.parameters["globalization"] = "LS"
    solver.parameters["LS"]["c_armijo"] = options["line_search_armijo"]
    solver.parameters["LS"]["max_backtracking_iter"] = options["line_search_max_backtracking"]
    solver.parameters["cg_max_iter"] = options["cg_max_iter"]
    solver.parameters["cg_coarse_tolerance"] = options["cg_coarse_tolerance"]
    solver.solve(point)

    model.model.solveFwd(point[hp.STATE], point)
    model.model.solveAdj(point[hp.ADJOINT], point)
    print(
        f"  MAP converged={solver.converged}, iterations={solver.it}, "
        f"final gradient norm={solver.final_grad_norm:.6e}",
        flush=True,
    )
    if not solver.converged:
        raise RuntimeError("MAP solver did not converge; refusing to mark this model complete.")
    return point, initial_parameter.get_local().copy()


def process_model(config: dict[str, Any], model_id: int, velocity: np.ndarray, provenance: dict[str, Any]):
    import hippylib as hp
    from helmholtz_model import MultiFrequencyHelmholtzModel, helmholtz_settings
    from map_point_generator import JacobianAtMAP, LowRankMAPJacobian
    from smooth_prior import create_smooth_prior_mean

    settings = helmholtz_settings()
    settings.update(config["model_settings"])
    model = MultiFrequencyHelmholtzModel(settings)
    parameter, velocity_field = make_parameter(model, velocity, config)
    prior_mean = create_smooth_prior_mean(
        parameter,
        model.Vh[hp.PARAMETER],
        **config["prior_mean_smoothing"],
    )
    model.prior.mean = prior_mean.vector()

    observations, true_states, noise_variances = make_observations(
        model, parameter, np.random.default_rng(int(config["seed"]) + model_id), config
    )
    output_dir = Path(config["output_dir"]) / f"model_{model_id:07d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_savez(
        output_dir / "observation_metadata.npz",
        frequencies=np.asarray(list(model.frequency_models), dtype=float),
        noise_variances=np.asarray(
            [noise_variances[f] for f in model.frequency_models], dtype=float
        ),
    )

    print("  Solving MAP...", flush=True)
    map_point, initial_parameter = solve_map(model, model.prior.mean, parameter, config)

    outputs = config["outputs"]
    rank = int(config["map_sensitivity"]["rank"])
    saved = {
        "true_parameter.npy": parameter.vector().get_local(),
        "prior_mean.npy": model.prior.mean.get_local(),
        "velocity_field.npy": velocity_field,
        "map_estimate.npy": map_point[hp.PARAMETER].get_local(),
        "map_initial_parameter.npy": initial_parameter,
        "state.npy": map_point[hp.STATE].get_local(),
        "adjoint.npy": map_point[hp.ADJOINT].get_local(),
        "data.npy": np.concatenate([observations[f][1] for f in model.frequency_models]),
        "clean_data.npy": np.concatenate([observations[f][0] for f in model.frequency_models]),
        "observation_noise_variances.npy": np.asarray(
            [noise_variances[f] for f in model.frequency_models], dtype=float
        ),
        "observation_frequencies.npy": np.asarray(list(model.frequency_models), dtype=float),
    }
    for frequency, state in true_states.items():
        saved[f"true_state_{frequency:g}Hz.npy"] = state

    if outputs["forward_jacobian_at_map"] or outputs["map_data_jacobian"]:
        print("  Computing forward Jacobian at MAP...", flush=True)
        jacobian = JacobianAtMAP(model.model).compute_jacobian_adjoint(map_point)
        saved["forward_jacobian_at_map.npy"] = jacobian
    if outputs["map_data_jacobian"]:
        print(f"  Computing rank-{rank} POSA...", flush=True)
        noise_vector = np.concatenate([
            np.full(observations[f][1].size, noise_variances[f])
            for f in model.frequency_models
        ])
        posa = LowRankMAPJacobian(
            model.model,
            rank=rank,
            oversampling=int(config["map_sensitivity"]["oversampling"]),
        ).compute_matrix(map_point, forward_jacobian=jacobian, noise_variance=noise_vector)
        saved[f"map_data_jacobian_rank_{rank}.npy"] = posa
    if outputs["forward_jacobian_at_true"]:
        print("  Computing forward Jacobian at true parameter...", flush=True)
        true_point = model.model.generate_vector("ALL")
        true_point[hp.PARAMETER] = parameter.vector()
        model.model.solveFwd(true_point[hp.STATE], true_point)
        model.model.solveAdj(true_point[hp.ADJOINT], true_point)
        saved["forward_jacobian_at_true.npy"] = (
            JacobianAtMAP(model.model).compute_jacobian_adjoint(true_point)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, enabled in (
        ("true_parameter.npy", outputs["true_parameter"]),
        ("prior_mean.npy", outputs["prior_mean"]),
        ("map_initial_parameter.npy", outputs["map_initial_parameter"]),
        ("velocity_field.npy", outputs["velocity_field"]),
        ("map_estimate.npy", outputs["map_estimate"]),
        ("state.npy", outputs["state"]),
        ("adjoint.npy", outputs["adjoint"]),
        ("data.npy", outputs["observations"]),
        ("clean_data.npy", outputs["observations"]),
        ("observation_noise_variances.npy", outputs["observations"]),
        ("observation_frequencies.npy", outputs["observations"]),
        ("forward_jacobian_at_map.npy", outputs["forward_jacobian_at_map"]),
        (f"map_data_jacobian_rank_{rank}.npy", outputs["map_data_jacobian"]),
        ("forward_jacobian_at_true.npy", outputs["forward_jacobian_at_true"]),
    ):
        if enabled and name in saved:
            atomic_save(output_dir / name, saved[name])
    if outputs["state"]:
        for frequency in model.frequency_models:
            atomic_save(
                output_dir / f"true_state_{frequency:g}Hz.npy",
                saved[f"true_state_{frequency:g}Hz.npy"],
            )

    manifest = {
        "status": "complete",
        **provenance,
        "noise_variances_by_frequency": {
            str(freq): variance for freq, variance in noise_variances.items()
        },
        "model_settings": settings,
        "map_solver": config["map_solver"],
        "outputs": outputs,
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    print(f"  Saved model {model_id} outputs to {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config/default.json")
    parser.add_argument("--count", action="store_true", help="Print number of model entries")
    parser.add_argument("--next-id", action="store_true",
                        help="Print 1 + the highest model id with a complete manifest (0 if none)")
    parser.add_argument("--list-pending", action="store_true",
                        help="Print ids START, START+STEP, ... that are not complete, one per line")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--task-id", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    files = discover_models(config)
    total = count_models(files)
    count = total if config["sample_count"] is None else min(total, int(config["sample_count"]))

    if args.count:
        print(count)
        return
    if args.list_pending:
        for model_id in range(args.start, count, args.step):
            manifest = Path(config["output_dir"]) / f"model_{model_id:07d}" / "manifest.json"
            try:
                if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
                    continue
            except (ValueError, OSError):
                pass
            print(model_id)
        return
    if args.next_id:
        last = -1
        for manifest in Path(config["output_dir"]).glob("model_*/manifest.json"):
            try:
                if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
                    last = max(last, int(manifest.parent.name.split("_")[1]))
            except (ValueError, OSError):
                pass
        print(last + 1)
        return
    if args.task_id is None or not 0 <= args.task_id < count:
        raise ValueError(f"--task-id must be in 0..{count - 1}")

    output_dir = Path(config["output_dir"]) / f"model_{args.task_id:07d}"
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "complete":
            ensure_observation_metadata(output_dir, manifest)
            print(f"Model {args.task_id} is already complete; skipping.", flush=True)
            return

    velocity, provenance = get_model(files, args.task_id)
    print(
        f"Processing model {args.task_id}/{count - 1} from {provenance['model_file']} "
        f"(entry {provenance['model_index_in_file']})",
        flush=True,
    )
    process_model(config, args.task_id, velocity, provenance)


if __name__ == "__main__":
    main()
