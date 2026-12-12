"""Linear probes from layer activations to the hidden property (docs/03 §4, H1).

Per layer: standardize, ridge regression, alpha chosen by inner cross-validation, R² measured on
held-out *episodes* (GroupKFold by episode — timesteps within an episode are autocorrelated, so a
timestep split would let the probe memorize episodes; CLAUDE.md §7).

Probes are fitted on in-range rows (common, rare, hole). Beyond-range rows are never fitted on;
they are predicted by the probe fitted on all in-range rows and reported separately.

Controls (docs/03 §4):
  shuffled     labels permuted across episodes (an episode keeps one label for all its rows)
  random_init  activations of a randomly initialized network of the same architecture on the same
               observations (drdiag.analysis.record.control_activations)

Nonlinear variant (`kind="mlp"`, a side experiment): a one-hidden-layer MLP regressor in place of
ridge, same episode splits and controls. Linear R² that falls with depth can mean the information
was discarded or only that it is no longer linearly readable; the MLP probe separates the two. A
flexible probe can also read more out of random features, so compare it with its own random-init
control, not with the linear numbers.

`fit_probe` also returns the probe in raw activation units (w, b with value = h @ w + b), which is
what the patching interventions need (drdiag.policies.interventions; docs/03 §6 step 3).
"""

import dataclasses
import warnings
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor

DEFAULT_ALPHAS = tuple(np.logspace(-2, 4, 7))  # in standardized units


@dataclasses.dataclass
class Probe:
    w: np.ndarray  # (d,) raw activation units: value = h @ w + b
    b: float
    alpha: float

    def predict(self, h: np.ndarray) -> np.ndarray:
        return h @ self.w + self.b


@dataclasses.dataclass
class ProbeFit:
    oof: np.ndarray  # out-of-fold predictions for the fitted rows
    probe: Probe  # refitted on all fitted rows
    alphas: np.ndarray  # alpha chosen in each outer fold


SCALE_FLOOR = 0.1  # relative to the layer's RMS unit std (0.01 was too low, 06 Q27)


def _standardize(x: np.ndarray):
    """Column mean and scale. The scale is floored at SCALE_FLOOR × the RMS of the unit stds: a nearly
    dead unit (std ~1e-6 in the fitted rows) would otherwise be blown up to unit variance, and one
    held-out episode where it fires gives predictions off by orders of magnitude (h1 of
    m3_friction_h15_s0: R² = −6897, 06 Q27). RMS, not median: in that layer most units are near-dead,
    so the median std is itself tiny (a median floor still gave R² = −2.5)."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    rms = float(np.sqrt(np.mean(scale**2)))
    floor = max(SCALE_FLOOR * rms, 1e-8) if rms > 0 else 1.0
    return mean, np.maximum(scale, floor)


def _ridge_path(xs: np.ndarray, y: np.ndarray, alphas: np.ndarray):
    """Ridge coefficients for every alpha from one SVD. xs must be column-centred (standardized
    on these rows); the intercept is then mean(y). Returns (coefs (n_alphas, d), intercept)."""
    y_mean = y.mean()
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    uty = u.T @ (y - y_mean)
    coefs = np.stack([vt.T @ (s / (s**2 + a) * uty) for a in alphas])
    return coefs, y_mean


def _choose_alpha(x, y, groups, alphas, n_splits) -> float:
    n_groups = len(np.unique(groups))
    k = min(n_splits, n_groups)
    if k < 2:
        return float(alphas[len(alphas) // 2])
    errs = np.zeros(len(alphas))
    for tr, va in GroupKFold(n_splits=k).split(x, y, groups):
        mean, scale = _standardize(x[tr])
        coefs, c0 = _ridge_path((x[tr] - mean) / scale, y[tr], alphas)
        pred = ((x[va] - mean) / scale) @ coefs.T + c0  # (rows, n_alphas)
        errs += np.sum((pred - y[va][:, None]) ** 2, axis=0)
    return float(alphas[int(np.argmin(errs))])


def fit_probe(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    n_splits: int = 5,
    inner_splits: int = 3,
) -> ProbeFit:
    """Ridge probe x -> y with episode-grouped outer CV (out-of-fold predictions) and inner CV for alpha."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    groups = np.asarray(groups)
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"need at least {n_splits} episodes for {n_splits}-fold CV, got {len(np.unique(groups))}")
    alphas = np.asarray(alphas, dtype=np.float64)
    oof = np.empty_like(y)
    chosen = []
    for tr, te in GroupKFold(n_splits=n_splits).split(x, y, groups):
        a = _choose_alpha(x[tr], y[tr], groups[tr], alphas, inner_splits)
        chosen.append(a)
        mean, scale = _standardize(x[tr])
        coefs, c0 = _ridge_path((x[tr] - mean) / scale, y[tr], np.array([a]))
        oof[te] = ((x[te] - mean) / scale) @ coefs[0] + c0
    # Final probe on all rows, alpha by the same inner CV, mapped back to raw activation units.
    a = _choose_alpha(x, y, groups, alphas, inner_splits)
    mean, scale = _standardize(x)
    coefs, c0 = _ridge_path((x - mean) / scale, y, np.array([a]))
    w = coefs[0] / scale
    b = float(c0 - np.dot(coefs[0], mean / scale))
    return ProbeFit(oof=oof, probe=Probe(w=w, b=b, alpha=a), alphas=np.asarray(chosen))


@dataclasses.dataclass(frozen=True)
class MLPProbeConfig:
    hidden: tuple[int, ...] = (256,)
    l2: float = 1e-3
    epochs: int = 60
    batch_size: int = 512
    lr: float = 1e-3
    seed: int = 0


def fit_mlp_probe(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, x_extra: np.ndarray | None = None,
    cfg: MLPProbeConfig = MLPProbeConfig(), n_splits: int = 5,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Out-of-fold MLP predictions for (x, y) with episode-grouped CV, and the fold models' mean
    prediction for `x_extra` (rows never fitted on, e.g. beyond range). Fixed epoch budget, no early
    stopping (a row-level validation split would leak episodes)."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"need at least {n_splits} episodes for {n_splits}-fold CV")
    oof = np.empty_like(y)
    extra = [] if x_extra is not None else None
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(x, y, groups)):
        mean, scale = _standardize(x[tr])
        y_mean, y_scale = y[tr].mean(), y[tr].std() or 1.0
        model = MLPRegressor(
            hidden_layer_sizes=cfg.hidden, alpha=cfg.l2, batch_size=cfg.batch_size,
            learning_rate_init=cfg.lr, max_iter=cfg.epochs, early_stopping=False,
            tol=0.0, n_iter_no_change=cfg.epochs + 1, random_state=cfg.seed + fold,
        )
        with warnings.catch_warnings():  # a fixed epoch budget always "fails to converge"
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit((x[tr] - mean) / scale, (y[tr] - y_mean) / y_scale)
        oof[te] = model.predict((x[te] - mean) / scale) * y_scale + y_mean
        if x_extra is not None:
            extra.append(model.predict((np.asarray(x_extra, np.float32) - mean) / scale) * y_scale + y_mean)
    return oof, (np.mean(extra, axis=0) if extra is not None else None)


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def window_average(x: np.ndarray, meta: pd.DataFrame, window: int) -> np.ndarray:
    """Causal moving average of rows over the last `window` recorded samples of the same episode
    (fewer at the start of an episode). Rows may be in any order; `meta` needs episode and step.
    An estimate the policy integrates over time may be readable only from such averages (06 Q28 (a))."""
    x = np.asarray(x, dtype=np.float64)
    if window <= 1:
        return x.copy()
    order = np.lexsort((meta["step"].to_numpy(), meta["episode"].to_numpy()))
    ep = meta["episode"].to_numpy()[order]
    xs = x[order]
    cs = np.concatenate([np.zeros((1,) + xs.shape[1:]), np.cumsum(xs, axis=0)])
    idx = np.arange(len(xs))
    first = np.r_[0, np.flatnonzero(ep[1:] != ep[:-1]) + 1]
    start = np.maximum(first[np.searchsorted(first, idx, side="right") - 1], idx - window + 1)
    out = np.empty_like(xs)
    out[order] = (cs[idx + 1] - cs[start]) / (idx + 1 - start)[:, None]
    return out


def shuffle_labels_by_episode(meta: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Permute values across episodes; every row of an episode gets the same shuffled value."""
    per_ep = meta.groupby("episode")["value"].first()
    rng = np.random.default_rng(seed)
    shuffled = pd.Series(rng.permutation(per_ep.to_numpy()), index=per_ep.index)
    return meta["episode"].map(shuffled).to_numpy(dtype=np.float64)


def _summaries(layer, control, meta, y, pred, fitted_mask, alpha) -> list[dict]:
    rows = []
    groups = [("all_in_range", fitted_mask)]
    for region in ("common", "rare", "hole", "beyond"):
        groups.append((region, (meta["region"].to_numpy() == region)))
    for name, mask in groups:
        if not mask.any():
            continue
        yy, pp = y[mask], pred[mask]
        rows.append(
            {
                "layer": layer,
                "control": control,
                "region": name,
                "r2": r2(yy, pp),
                "mae": float(np.mean(np.abs(yy - pp))),
                "bias": float(np.mean(pp - yy)),
                "rows": int(mask.sum()),
                "episodes": int(meta.loc[mask, "episode"].nunique()),
                "alpha": alpha,
                "held_out": name != "beyond",
            }
        )
    return rows


def probe_layers(
    acts: Mapping[str, np.ndarray],
    meta: pd.DataFrame,
    control_acts: Mapping[str, np.ndarray] | None = None,
    layers: Sequence[str] | None = None,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    n_splits: int = 5,
    seed: int = 0,
    kind: str = "linear",
    controls: Sequence[str] = ("shuffled", "random_init"),
    mlp_cfg: MLPProbeConfig = MLPProbeConfig(),
) -> tuple[pd.DataFrame, dict[str, Probe], pd.DataFrame]:
    """Probe every layer, with the shuffled-label control and (if given) the random-init control.

    kind: "linear" (ridge; probes returned) or "mlp" (nonlinear side experiment; no probes returned).
    controls: which of "shuffled", "random_init" to run ("random_init" needs control_acts).
    Returns (summary table, real probes by layer, per-row predictions of the real probes).
    Summary rows: one per (layer, control, region) with r2, mae, bias, rows, episodes, alpha.
    Regions "common"/"rare"/"hole" and "all_in_range" use out-of-fold predictions (held-out episodes);
    "beyond" uses the probe fitted on all in-range rows (beyond rows are never fitted on).
    """
    layers = tuple(layers) if layers is not None else tuple(acts)
    y_true = meta["value"].to_numpy(dtype=np.float64)
    groups = meta["episode"].to_numpy()
    in_range = meta["region"].to_numpy() != "beyond"
    beyond = ~in_range
    y_shuf = shuffle_labels_by_episode(meta, seed)

    if kind not in ("linear", "mlp"):
        raise ValueError(f"kind must be 'linear' or 'mlp', got {kind!r}")
    runs = [("none", acts, y_true)]
    if "shuffled" in controls:
        runs.append(("shuffled", acts, y_shuf))
    if "random_init" in controls and control_acts is not None:
        runs.append(("random_init", control_acts, y_true))

    summary, probes = [], {}
    preds = pd.DataFrame({"episode": meta["episode"], "value": y_true, "region": meta["region"]})
    for layer in layers:
        for control, source, y in runs:
            x = source[layer]
            pred = np.full(len(y), np.nan)
            if kind == "linear":
                fit = fit_probe(x[in_range], y[in_range], groups[in_range], alphas, n_splits)
                pred[in_range] = fit.oof
                if beyond.any():
                    pred[beyond] = fit.probe.predict(x[beyond])
                alpha = fit.probe.alpha
            else:
                oof, extra = fit_mlp_probe(
                    x[in_range], y[in_range], groups[in_range], x[beyond] if beyond.any() else None, mlp_cfg, n_splits
                )
                pred[in_range] = oof
                if extra is not None:
                    pred[beyond] = extra
                alpha = mlp_cfg.l2
            rows = _summaries(layer, control, meta, y, pred, in_range, alpha)
            for r in rows:
                r["probe"] = kind
            summary += rows
            if control == "none":
                if kind == "linear":
                    probes[layer] = fit.probe
                preds[f"pred/{layer}"] = pred
    return pd.DataFrame(summary), probes, preds


def save_probes(path, probes: Mapping[str, Probe]) -> None:
    arrays = {}
    for layer, p in probes.items():
        arrays[f"{layer}__w"] = p.w
        arrays[f"{layer}__b"] = np.array(p.b)
        arrays[f"{layer}__alpha"] = np.array(p.alpha)
    np.savez(path, **arrays)


def load_probes(path) -> dict[str, Probe]:
    with np.load(path) as z:
        layers = sorted({k.split("__")[0] for k in z.files})
        return {l: Probe(w=z[f"{l}__w"], b=float(z[f"{l}__b"]), alpha=float(z[f"{l}__alpha"])) for l in layers}


def decodability(
    acts: Mapping[str, np.ndarray],
    meta: pd.DataFrame,
    control_acts: Mapping[str, np.ndarray] | None = None,
    layers: Sequence[str] | None = None,
    rows: np.ndarray | None = None,
    windows: Sequence[int] = (1, 5, 15),
    mlp_windows: Sequence[int] = (1, 15),
    mlp_cfg: MLPProbeConfig = MLPProbeConfig(),
    n_splits: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Is the property decodable at all on a subset of rows (e.g. the low-μ range where it changes the
    gait; 06 Q28 (a))? Probes are fitted on the subset itself, so a probe's bias from the rest of the
    range does not count against it. Per (layer, source, probe, window): out-of-fold R², MAE and
    Spearman ρ on held-out episodes. Sources: trained, random_init (if given), and shuffled labels
    (linear only). Windows are causal moving averages over recorded samples (`window_average`);
    the MLP runs only at `mlp_windows`."""
    from scipy.stats import spearmanr

    layers = tuple(layers) if layers is not None else tuple(acts)
    rows = np.ones(len(meta), bool) if rows is None else np.asarray(rows, bool)
    m = meta[rows].reset_index(drop=True)
    y = m["value"].to_numpy(np.float64)
    groups = m["episode"].to_numpy()
    y_shuf = shuffle_labels_by_episode(m, seed)
    sources = [("trained", acts)] + ([("random_init", control_acts)] if control_acts is not None else [])
    out = []
    for layer in layers:
        for w in windows:
            for source, a in sources:
                x = window_average(np.asarray(a[layer])[rows], m, w)
                fits = [("linear", y, fit_probe(x, y, groups, n_splits=n_splits).oof)]
                if source == "trained":
                    fits.append(("linear_shuffled", y_shuf, fit_probe(x, y_shuf, groups, n_splits=n_splits).oof))
                if w in mlp_windows:
                    fits.append(("mlp", y, fit_mlp_probe(x, y, groups, None, mlp_cfg, n_splits)[0]))
                for probe, target, pred in fits:
                    out.append({
                        "layer": layer, "source": source, "probe": probe, "window": w,
                        "r2": r2(target, pred), "mae": float(np.mean(np.abs(target - pred))),
                        "spearman": float(spearmanr(target, pred).statistic),
                        "rows": len(y), "episodes": int(len(np.unique(groups))),
                    })
    return pd.DataFrame(out)
