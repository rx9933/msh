"""Step 1. Read every complete model folder ONCE and consolidate what training needs into summary/.

    python summarize_data.py

summary/parameters.npz        model_ids, true_parameter, map_estimate, clean_data, data (noisy), prior_mean,
                              observation_noise_variances (per frequency)                             each (N, dim)
summary/forward_jacobian_at_true.npy   (N, dQ, dM)  dq/dm at the true parameter
summary/forward_jacobian_at_map.npy    (N, dQ, dM)  dq/dm at the MAP point
summary/posa_jacobian.npy              (N, dM, dQ)  post-optimality sensitivity dm_MAP/d(data)
Jacobians are float32 memory-mapped files written one model at a time. Re-run after generating more models.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from paths import GENERATED, SUMMARY

VECTORS = ["true_parameter", "map_estimate", "clean_data", "data", "prior_mean", "observation_noise_variances"]
JACOBIANS = {"forward_jacobian_at_true": "forward_jacobian_at_true.npy",
             "forward_jacobian_at_map": "forward_jacobian_at_map.npy",
             "posa_jacobian": "map_data_jacobian_rank_*.npy"}


def _file(d, pattern):
    hit = sorted(d.glob(pattern))
    return hit[0] if hit else None


def complete_models(root=GENERATED):
    """Model folders whose manifest says complete and that hold every file we summarize."""
    ok = []
    for d in sorted(root.glob("model_*")):
        try:
            done = json.loads((d / "manifest.json").read_text())["status"] == "complete"
        except (OSError, KeyError, ValueError):
            done = False
        if done and all(_file(d, f"{v}.npy") for v in VECTORS) and all(_file(d, p) for p in JACOBIANS.values()):
            ok.append(d)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(GENERATED))
    dirs = complete_models(Path(p.parse_args().root))
    assert dirs, "no complete models found"
    SUMMARY.mkdir(parents=True, exist_ok=True)

    np.savez(SUMMARY / "parameters.npz", model_ids=np.array([d.name for d in dirs]),
             **{v: np.stack([np.load(d / f"{v}.npy") for d in dirs]).astype(np.float32) for v in VECTORS})

    for name, pattern in JACOBIANS.items():
        shape = np.load(_file(dirs[0], pattern), mmap_mode="r").shape
        out = np.lib.format.open_memmap(SUMMARY / f"{name}.npy", mode="w+", dtype=np.float32, shape=(len(dirs),) + shape)
        for i, d in enumerate(dirs):
            out[i] = np.load(_file(d, pattern), mmap_mode="r")
        out.flush()
        print(f"{name}: {out.shape}")
    print(f"summarized {len(dirs)} models into {SUMMARY}")


if __name__ == "__main__":
    main()
