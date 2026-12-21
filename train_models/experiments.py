"""One table = every model we train. Hyperparameters mirror the old train_models_1 scripts.

task  : "fwd" = parameter -> clean data (true_parameter, clean_data, forward_jacobian_at_true)
        "inv" = noisy data -> MAP point (data, map_estimate, map_data_jacobian_rank_*)
mode  : "l2" (value loss only) or "h1" (value + beta * Jacobian loss, Jacobian by autodiff)
reduce: True = train on the task's reduced data (data.TASKS[task]["reduce"]: reduced/ from reduce_data.py)
sched : ReduceLROnPlateau kwargs (or None); patience: early-stop patience on val loss (or None)
"""
from data import TASKS
from paths import RESULTS


def _e(task, arch, mode, lr, batch, epochs, reduce=False, sched=None, patience=None, **arch_kw):
    return dict(task=task, arch=arch, arch_kw=arch_kw, mode=mode, lr=lr, batch=batch, epochs=epochs,
                reduce=reduce, sched=sched, patience=patience)


_plateau = lambda p: dict(factor=0.5, patience=p, min_lr=1e-5)

EXPERIMENTS = {
    # forward surrogates (train_l2_h1.py, train_died_2.py)
    "rbno_l2": _e("fwd", "dense", "l2", 1e-3, 32, 400, True, width=200),
    "rbno_h1": _e("fwd", "dense", "h1", 1e-3, 32, 500, True, width=200),
    "ed":      _e("fwd", "encoder_larger", "l2", 1e-3, 32, 200, sched=_plateau(50), patience=50),
    "died":    _e("fwd", "encoder_larger", "h1", 1e-2, 32, 200, sched=_plateau(5), patience=50),
    # inverse surrogates (train_mlp.py, train_posa.py, train_posied.py, train_encoder*.py)
    "mlp":     _e("inv", "mlp", "l2", 1e-3, 32, 200, sched=_plateau(50)),
    "posa_l2": _e("inv", "dense_skip", "l2", 1e-3, 32, 300, True),
    "posa":    _e("inv", "dense_skip", "h1", 1e-4, 32, 300, True),
    "poed":    _e("inv", "m2q", "l2", 1e-3, 32, 1000, width=200),
    "posied":  _e("inv", "m2q", "h1", 1e-3, 32, 1000, width=200),
    "edinv":    _e("inv", "q2m", "l2", 1e-3, 32, 100, latent=256),
    "edinv_h1": _e("inv", "q2m", "h1", 1e-3, 32, 100, latent=256, width=200),
}


def run_dir(exp, n_train, rQ, rM, beta):
    """results/<task>/<exp>/ntrain<N>[_rQ<>][_rM<>][_beta<>]/"""
    c = EXPERIMENTS[exp]
    spaces = set(TASKS[c["task"]]["reduce"].values()) if c["reduce"] else set()
    tag = f"ntrain{n_train}" + (f"_rQ{rQ}" if "data" in spaces else "") + (f"_rM{rM}" if "param" in spaces else "") \
        + (f"_beta{beta:.0e}" if c["mode"] == "h1" else "")
    return RESULTS / c["task"] / exp / tag
