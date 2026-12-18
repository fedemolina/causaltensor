"""Counterfactual predictions and treatment summaries for complete panels."""
from dataclasses import dataclass, field
import numpy as np

from .nonnegative import NonnegativePanelResult, _fit_panel


@dataclass
class EffectStandardErrors:
    """Experimental marginal HC2 errors under independent cell noise."""
    treatment_effect: float
    unit_effects: np.ndarray
    time_effects: np.ndarray
    effect_matrix: np.ndarray
    coefficients: np.ndarray
    coefficient_covariance: np.ndarray
    linear_counterfactual_contrast: float | None


@dataclass
class NonnegativeEffects:
    """Exposed-cell summaries. Unexposed cells and empty margins are NaN."""
    counterfactual: np.ndarray
    observed_gaps: np.ndarray
    treated: np.ndarray
    diagnostics: dict
    fit: NonnegativePanelResult
    coefficients: np.ndarray | None = None
    treatment_effect: float | None = None
    unit_effects: np.ndarray | None = None
    time_effects: np.ndarray | None = None
    effect_matrix: np.ndarray | None = None
    linear_counterfactual: np.ndarray | None = None
    linear_counterfactual_contrast: float | None = None
    standard_errors: EffectStandardErrors | None = None
    inference_valid: bool = field(default=False, init=False)


def _group_design(z, mask, axis):
    count = mask.sum(axis=axis, keepdims=False)[:, None]
    return np.divide(z.sum(axis=axis), count,
                     out=np.full((len(count), z.shape[2]), np.nan), where=count > 0)


def _refit(outcome, z, triangular, geometry, floor, weights, info):
    projected, _, tangent = geometry
    q, r = np.linalg.qr(projected, mode="reduced")
    influence = np.linalg.solve(triangular, np.linalg.solve(r, q.T))
    beta = influence @ outcome.ravel()
    adjusted = outcome - z @ beta
    linear = tangent.project(adjusted)
    leverage = np.clip(tangent.leverage() + (q*q).sum(axis=1), 0, 1)
    scale = (adjusted-linear).ravel() / np.sqrt(np.maximum(1-leverage, floor))
    weighted = influence * scale
    covariance = weighted @ weighted.T
    info.update(hc2_floor=floor, floored_cells=int(np.sum(1-leverage < floor)),
                max_joint_leverage=float(leverage.max()),
                clipped_cells=int(np.sum(linear < 0)))
    contrast = contrast_se = None
    if weights is not None:
        a = tangent.project(weights).ravel()
        coeff = z.reshape(outcome.size, -1).T @ a
        row = a - influence.T @ coeff
        contrast = float(np.vdot(weights, linear))
        contrast_se = float(np.linalg.norm(row * scale))
    return beta, linear, covariance, contrast, contrast_se


def estimate_nonnegative_effects(
    O, Z, *, mu, method="penalized", hc2_floor=0.05, counterfactual_weights=None,
    **solver_options,
):
    """Predict a nonnegative untreated panel and summarize fitted increments.

    O is a complete unit-by-time matrix. Z is one design matrix, a list of
    matrices or an (n, T, K) array with channels last. Any nonzero channel
    marks exposure. Use pre-specified interactions for heterogeneous effects.
    Treatment effects are signed linear predictions averaged with equal
    weight per exposed cell. Observed gaps include outcome noise.

    'penalized' reports the constrained fit. 'refit' projects onto the
    estimated tangent and clips the resulting counterfactual for prediction.
    If the geometry blocks the refit, only the penalized forecast and gaps
    are returned, with None for all requested effect and uncertainty fields.
    Optional counterfactual_weights specify one preselected linear contrast
    of the *unclipped* refit. Standard errors are experimental, pointwise
    and assume independent errors. See fit_nonnegative_panel for options.
    """
    if method not in ("penalized", "refit"):
        raise ValueError("method must be 'penalized' or 'refit'")
    if not 0 < hc2_floor <= 1:
        raise ValueError("hc2_floor must be in (0, 1]")
    weights = counterfactual_weights
    if weights is not None:
        if method != "refit" or np.iscomplexobj(weights):
            raise ValueError("real counterfactual_weights require method='refit'")
        weights = np.asarray(weights, dtype=float)
        if weights.shape != np.shape(O) or not np.isfinite(weights).all():
            raise ValueError("counterfactual_weights must be finite with the panel shape")

    fit, y, z, triangular, geometry = _fit_panel(O, Z, mu=mu, **solver_options)
    treated = np.any(z != 0, axis=2)
    info = dict(fit.diagnostics, requested_method=method, forecast_method="penalized",
                exposed_cells=int(treated.sum()), effects_available=False)
    result = NonnegativeEffects(fit.baseline.copy(), np.where(treated, y-fit.baseline, np.nan),
                                treated, info, fit)
    beta = fit.tau.copy()
    if method == "refit":
        if fit.tau_debiased is None:
            return result
        beta, linear, cov, contrast, contrast_se = _refit(
            y, z, triangular, geometry, hc2_floor, weights, info)
        result.linear_counterfactual = linear
        result.linear_counterfactual_contrast = contrast
        result.counterfactual = np.maximum(linear, 0)
        result.observed_gaps = np.where(treated, y-result.counterfactual, np.nan)
        info["forecast_method"] = "refit_positive"

    mean = z[treated].mean(axis=0)
    units = _group_design(z, treated, 1)
    times = _group_design(z, treated, 0)
    result.coefficients = beta
    result.treatment_effect = float(mean @ beta)
    result.unit_effects = units @ beta
    result.time_effects = times @ beta
    result.effect_matrix = np.where(treated, z @ beta, np.nan)
    info["effects_available"] = True
    if method == "refit":
        def se(rows):
            return np.sqrt(np.maximum(0, np.sum((rows @ cov)*rows, axis=-1)))

        result.standard_errors = EffectStandardErrors(
            float(se(mean)), se(units), se(times), np.where(treated, se(z), np.nan),
            np.sqrt(np.diag(cov)), cov, contrast_se)
    return result
