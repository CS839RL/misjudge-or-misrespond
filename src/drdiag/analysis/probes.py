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

`fit_probe` also returns the probe in raw activation units (w, b with value = h @ w + b), which is
what the patching interventions need (drdiag.policies.interventions; docs/03 §6 step 3).
"""

import dataclasses
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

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


def _standardize(x: np.ndarray):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return mean, scale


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


def r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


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
) -> tuple[pd.DataFrame, dict[str, Probe], pd.DataFrame]:
    """Probe every layer, with the shuffled-label control and (if given) the random-init control.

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

    runs = [("none", acts, y_true), ("shuffled", acts, y_shuf)]
    if control_acts is not None:
        runs.append(("random_init", control_acts, y_true))

    summary, probes = [], {}
    preds = pd.DataFrame({"episode": meta["episode"], "value": y_true, "region": meta["region"]})
    for layer in layers:
        for control, source, y in runs:
            x = source[layer]
            fit = fit_probe(x[in_range], y[in_range], groups[in_range], alphas, n_splits)
            pred = np.full(len(y), np.nan)
            pred[in_range] = fit.oof
            if beyond.any():
                pred[beyond] = fit.probe.predict(x[beyond])
            summary += _summaries(layer, control, meta, y, pred, in_range, fit.probe.alpha)
            if control == "none":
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
