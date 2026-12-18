#!/usr/bin/env python3
"""Plot saved parameter, prior, MAP, and Helmholtz state arrays for one model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
sys.path.insert(0,  "../pde_setup")


def load_field(path: Path, function_space, dolfin):
    values = np.asarray(np.load(path)).reshape(-1)
    field = dolfin.Function(function_space)
    if values.size != field.vector().size():
        raise ValueError(
            f"{path.name} has {values.size} values; expected "
            f"{field.vector().size()} for this model's function space."
        )
    field.vector().set_local(values)
    field.vector().apply("insert")
    return field


def plot_parameter_fields(directory: Path, model, dolfin, hp) -> Path:
    space = model.Vh[hp.PARAMETER]
    true_field = load_field(directory / "true_parameter.npy", space, dolfin)
    prior_field = load_field(directory / "prior_mean.npy", space, dolfin)
    map_path = directory / "map_estimate.npy"
    if not map_path.exists():
        map_path = directory / "map_parameter.npy"
    map_field = load_field(map_path, space, dolfin)

    true_values = true_field.vector().get_local()
    prior_values = prior_field.vector().get_local()
    map_values = map_field.vector().get_local()
    vmin = min(true_values.min(), prior_values.min(), map_values.min())
    vmax = max(true_values.max(), prior_values.max(), map_values.max())
    if vmin == vmax:
        vmax = vmin + np.finfo(float).eps

    difference = dolfin.Function(space)
    difference.vector().set_local(map_values - true_values)
    difference.vector().apply("insert")
    error_max = max(float(np.max(np.abs(map_values - true_values))), np.finfo(float).eps)

    fig = plt.figure(figsize=(24, 5))
    grid = fig.add_gridspec(
        1,
        6,
        width_ratios=(0.08, 1, 1, 1, 1, 0.08),
        left=0.06,
        right=0.98,
        bottom=0.12,
        top=0.88,
        wspace=0.25,
    )
    parameter_colorbar_axis = fig.add_subplot(grid[0, 0])
    axes = [fig.add_subplot(grid[0, index]) for index in range(1, 5)]
    difference_colorbar_axis = fig.add_subplot(grid[0, 5])

    plt.sca(axes[0])
    image = dolfin.plot(true_field, vmin=vmin, vmax=vmax)
    fig.colorbar(image, cax=parameter_colorbar_axis, location="left")
    axes[0].set_title("True Parameter")

    plt.sca(axes[1])
    dolfin.plot(prior_field, vmin=vmin, vmax=vmax)
    axes[1].set_title("Prior Mean")

    plt.sca(axes[2])
    dolfin.plot(map_field, vmin=vmin, vmax=vmax)
    axes[2].set_title("MAP Estimate")

    plt.sca(axes[3])
    image = dolfin.plot(
        difference,
        cmap="RdBu_r",
        vmin=-error_max,
        vmax=error_max,
    )
    fig.colorbar(image, cax=difference_colorbar_axis)
    axes[3].set_title("Difference (MAP - True)")

    output = directory / "parameter_map_prior.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_state_vector(directory: Path, values: np.ndarray, frequency, info, model, dolfin, label: str):
    import hippylib as hp

    state_space = info["pde"].Vh[hp.STATE]
    state = dolfin.Function(state_space)
    values = np.asarray(values).reshape(-1)
    if values.size != state.vector().size():
        raise ValueError(
            f"{label} state at {frequency:g} Hz has {values.size} values; "
            f"expected {state.vector().size()}."
        )
    state.vector().set_local(values)
    state.vector().apply("insert")

    sources = info["source_indices"]
    fig, axes = plt.subplots(2, len(sources), figsize=(4 * len(sources), 8), squeeze=False)
    for column, source_index in enumerate(sources):
        source = state.sub(column)
        real_space = state_space.sub(column).sub(0).collapse()
        imag_space = state_space.sub(column).sub(1).collapse()
        real_field = dolfin.interpolate(source.sub(0), real_space)
        imag_field = dolfin.interpolate(source.sub(1), imag_space)

        for row, (field, component) in enumerate(
            ((real_field, "Real"), (imag_field, "Imag"))
        ):
            axis = axes[row, column]
            plt.sca(axis)
            image = dolfin.plot(field)
            axis.set_title(f"{label} — source {source_index + 1}, {component}")
            axis.set_aspect("equal")
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            fig.colorbar(image, ax=axis)
            if model.targets is not None:
                axis.scatter(model.targets[:, 0], model.targets[:, 1], c="red", s=10, alpha=0.5)

    fig.tight_layout()
    output = directory / f"state_{label.lower().replace(' ', '_')}_{frequency:g}Hz.png"
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_states(directory: Path, model, dolfin) -> list[Path]:
    outputs = []
    map_state_path = directory / "state.npy"
    first_frequency = next(iter(model.frequency_models))
    if map_state_path.exists():
        outputs.append(
            plot_state_vector(
                directory,
                np.load(map_state_path),
                first_frequency,
                model.frequency_models[first_frequency],
                model,
                dolfin,
                "MAP State",
            )
        )

    for frequency, info in model.frequency_models.items():
        true_state_path = directory / f"true_state_{frequency:g}Hz.npy"
        if true_state_path.exists():
            outputs.append(
                plot_state_vector(
                    directory,
                    np.load(true_state_path),
                    frequency,
                    info,
                    model,
                    dolfin,
                    "True State",
                )
            )
    if not outputs:
        raise FileNotFoundError(f"No state.npy or true_state_<frequency>Hz.npy found in {directory}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_directory", type=Path, help="Directory containing one model's saved arrays")
    args = parser.parse_args()
    directory = args.model_directory.expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    from helmholtz_model import MultiFrequencyHelmholtzModel, helmholtz_settings

    settings = helmholtz_settings()
    settings.update(manifest.get("model_settings", {}))
    model = MultiFrequencyHelmholtzModel(settings)

    import dolfin as dl
    import hippylib as hp

    parameter_plot = plot_parameter_fields(directory, model, dl, hp)
    state_plots = plot_states(directory, model, dl)
    print(f"Saved parameter plot: {parameter_plot}")
    for path in state_plots:
        print(f"Saved state plot: {path}")


if __name__ == "__main__":
    main()
