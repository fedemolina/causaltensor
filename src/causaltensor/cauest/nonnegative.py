"""Experimental nonnegative nuclear-norm regression for fully observed panels."""

from dataclasses import dataclass, field

import numpy as np

from causaltensor.utils.linalg import transform_to_3D


@dataclass
class NonnegativePanelResult:
    """Penalized fit, split KKT diagnostics and optional research estimates.

    Treatment vectors always have shape (K,). The nuclear subgradient is at
    split_baseline, which agrees with baseline up to the primal residual.
    The multiplier uses the loss normalized by the number of observations.
    """

    baseline: np.ndarray
    tau: np.ndarray
    split_baseline: np.ndarray
    nuclear_subgradient: np.ndarray
    multiplier: np.ndarray
    diagnostics: dict
    tau_debiased: np.ndarray | None = None
    experimental_covariance: np.ndarray | None = None
    inference_valid: bool = field(default=False, init=False)
    std: None = field(default=None, init=False)


def _joint_update(y, design, center, b, t, budget, max_iter):
    """Solve for W and the treatment coordinates in an orthonormal design."""
    def evaluate(x):
        z = y - design @ x
        w = np.maximum((z + b * center) / (1 + b), 0.0)
        return w, design.T @ (w - z)

    w, g = evaluate(t)
    identity = np.eye(t.size)
    for step in range(1, max_iter + 1):
        error = np.linalg.norm(g)
        if error <= b / (1 + b) * budget:
            return w, t, error, step
        # Generalized Hessian of the profiled loss. Its eigenvalues
        # are in [b/(1+b), 1], including at a change of active face.
        active = design[w == 0]
        jac = (b * identity + active.T @ active) / (1 + b)
        trial = t - np.linalg.solve(jac, g)
        w_next, g_next = evaluate(trial)
        if np.linalg.norm(g_next) > error / (1 + b):
            # The fixed-point step contracts by at least this factor.
            trial = t - g
            w_next, g_next = evaluate(trial)
        t, w, g = trial, w_next, g_next
    raise RuntimeError("Joint positivity/treatment update did not converge")


def _fit_admm(outcome, design, triangular, mu, b, tol, max_iter, inner_max_iter):
    y = outcome.ravel()
    n = y.size
    penalty = n * mu
    w = np.maximum(y, 0.0)
    dual = np.zeros_like(w)
    t = design.T @ (y - w)
    inner_steps = 0
    absolute = np.sqrt(n) * tol

    for step in range(1, max_iter + 1):
        old_w = w
        u, singular, vh = np.linalg.svd(
            (w - dual).reshape(outcome.shape), full_matrices=False
        )
        shrunk = np.maximum(singular - penalty / b, 0.0)
        m = ((u * shrunk) @ vh).ravel()
        w, t, score, count = _joint_update(
            y, design, m + dual, b, t, absolute / step**1.25, inner_max_iter
        )
        inner_steps += count
        dual += m - w
        primal_error = np.linalg.norm(m - w)
        dual_error = b * np.linalg.norm(w - old_w)
        primal_tol = absolute + tol * max(np.linalg.norm(m), np.linalg.norm(w))
        dual_tol = absolute + tol * b * np.linalg.norm(dual)
        if primal_error <= primal_tol and dual_error <= dual_tol:
            break
    else:
        raise RuntimeError("Nonnegative panel ADMM did not converge")

    residual = y - w - design @ t
    # At a finite iterate the old and new W differ. The subgradient
    # belongs to the SVT output, the nonnegative multiplier to W.
    grad = b * (old_w - w - dual) / penalty
    multiplier = (-b * dual - residual) / n
    baseline = w.reshape(outcome.shape)
    grad = grad.reshape(outcome.shape)
    split = m.reshape(outcome.shape)
    objective = (0.5 * (residual @ residual) + penalty * np.linalg.norm(baseline, 'nuc')) / n
    diagnostics = {
        "iterations": step,
        "inner_iterations": inner_steps,
        "objective": float(objective),
        "primal_residual": float(primal_error),
        "dual_residual": float(dual_error),
        "primal_tolerance": float(primal_tol),
        "dual_tolerance": float(dual_tol),
        "treatment_score_norm": float(score),
        "split_rank": int(np.count_nonzero(shrunk)),
        "subgradient_op_norm": float(np.linalg.norm(grad, 2)),
        "subgradient_gap": float(abs(np.vdot(grad, split) - shrunk.sum())),
        "min_multiplier": float(multiplier.min()),
        "complementarity": float(np.linalg.norm(multiplier * w)),
        "baseline_min": float(w.min()),
    }
    return NonnegativePanelResult(
        baseline, np.linalg.solve(triangular, t), split, grad,
        multiplier.reshape(outcome.shape), diagnostics
    )


@dataclass
class _Tangent:
    u: np.ndarray
    v: np.ndarray
    i: np.ndarray
    j: np.ndarray
    gram: np.ndarray | None

    def rank_project(self, z):
        left = self.u @ (self.u.T @ z)
        return left + ((z - left) @ self.v) @ self.v.T

    def project(self, z):
        result = self.rank_project(z)
        if self.i.size:
            adjust = np.zeros_like(result)
            adjust[self.i, self.j] = np.linalg.solve(self.gram, result[self.i, self.j])
            result -= self.rank_project(adjust)
            result[self.i, self.j] = 0.0
        return result

    def leverage(self):
        a = np.sum(self.u**2, axis=1)[:, None]
        b = np.sum(self.v**2, axis=1)
        diag = a + b - a * b
        if self.i.size:
            # Columns of R C' chol(C R C')^(-T) are orthonormal. Accumulate
            # their squared entries without allocating an N by active matrix.
            chol = np.linalg.cholesky(self.gram)
            directions = np.linalg.solve(chol, np.eye(len(chol)))
            adjust = np.zeros_like(diag)
            for values in directions:
                adjust[self.i, self.j] = values
                diag -= self.rank_project(adjust)**2
        return diag.ravel()


def _project_design(fit, design, rank_rtol, active_tol, geometry_tol, max_active):
    """Project off the intersection without materializing an N by N matrix."""
    baseline = fit.baseline
    info = fit.diagnostics
    u, s, vh = np.linalg.svd(baseline, full_matrices=False)
    cutoff = max(rank_rtol * s[0], info["primal_residual"])
    r = int(np.count_nonzero(s > cutoff))
    u, v = u[:, :r], vh[:r].T
    i, j = np.nonzero(baseline <= active_tol)
    info.update(rank=r, rank_threshold=float(cutoff), active_count=i.size,
                active_tolerance=active_tol)
    if i.size > r * (sum(baseline.shape) - r):
        info["correction_status"] = "nontransverse_face"
        return None
    if i.size > max_active:
        info["correction_status"] = "active_gram_too_large"
        return None
    if r != info["split_rank"]:
        info["correction_status"] = "ambiguous_rank"
        return None

    # W is projected onto the orthant exactly. A threshold that turns
    # strictly positive entries into structural zeros changes the model.
    if np.any(baseline[i, j] > 0):
        info["correction_status"] = "ambiguous_face"
        return None

    gram = None
    if i.size:
        # Gram of active coordinate functionals on the rank tangent.
        left = u[i] @ u[i].T
        right = v[j] @ v[j].T
        gram = left * (j[:, None] == j) + right * (i[:, None] == i) - left * right
        smallest = np.linalg.eigvalsh(gram)[0]
        info["transversality"] = float(np.sqrt(max(smallest, 0.0)))
        if smallest <= geometry_tol**2:
            info["correction_status"] = "nontransverse_face"
            return None
    else:
        info["transversality"] = 1.0

    tangent = _Tangent(u, v, i, j, gram)
    projected = np.empty_like(design)
    for k, column in enumerate(design.T):
        projected[:, k] = column - tangent.project(column.reshape(baseline.shape)).ravel()
    return projected, u @ v.T, tangent


def _correct(fit, outcome, design, triangular, mu, projected, polar, geometry_tol):
    """Work in QR coordinates, then transform both estimates back to X."""
    info = fit.diagnostics
    singular = np.linalg.svd(projected, compute_uv=False)
    info["min_relative_information"] = float(singular[-1] ** 2)
    info["projected_gram_condition_qr"] = (
        float((singular[0] / singular[-1]) ** 2) if singular[-1] else np.inf
    )
    if singular[-1] <= geometry_tol:
        info["correction_status"] = "weak_projected_design"
        return

    q, r = np.linalg.qr(projected, mode="reduced")
    y = (outcome - fit.baseline).ravel()
    residual = y - design @ (triangular @ fit.tau)
    penalty = outcome.size * mu
    tangent = design - projected
    info["max_leverage"] = float(np.max(np.sum(q**2, axis=1)))
    info["projection_error"] = float(np.linalg.norm(tangent.T @ projected))
    info["baseline_projection_norm"] = float(np.linalg.norm(projected.T @ fit.baseline.ravel()))
    info["score_identity_error"] = float(np.linalg.norm(
        projected.T @ residual + penalty * tangent.T @ polar.ravel()
    ))
    correction = np.linalg.solve(r, q.T @ residual)
    fit.tau_debiased = fit.tau + np.linalg.solve(triangular, correction)
    e = y - design @ (triangular @ fit.tau_debiased)
    influence = np.linalg.solve(triangular, np.linalg.solve(r, q.T)) * e
    fit.experimental_covariance = influence @ influence.T
    info["correction_status"] = "experimental"


def _panel_arrays(O, Z):
    """Canonicalize every treatment as the last axis before flattening."""
    if np.iscomplexobj(O) or (isinstance(Z, np.ndarray) and np.iscomplexobj(Z)):
        raise ValueError("O and Z must be real")
    outcome = np.asarray(O, dtype=float)
    if outcome.ndim != 2 or not outcome.size or not np.isfinite(outcome).all():
        raise ValueError("O must be a nonempty finite matrix")
    if isinstance(Z, list):
        if not Z or any(np.ndim(matrix) != 2 or np.iscomplexobj(matrix) for matrix in Z):
            raise ValueError("Z must be a nonempty list of matrices")
    elif not isinstance(Z, np.ndarray):
        raise ValueError("Z must be an array or a list of matrices")
    z = transform_to_3D(Z)
    if (z.ndim != 3 or z.shape[:2] != outcome.shape or not z.shape[2]
            or not np.isfinite(z).all()):
        raise ValueError("Z must contain finite matrices with the same shape as O")
    return outcome, z


def _restore_units(fit, scale):
    fit.baseline *= scale
    fit.split_baseline *= scale
    fit.tau *= scale
    fit.multiplier *= scale
    info = fit.diagnostics
    info["outcome_scale"] = scale
    for key in ("primal_residual", "dual_residual", "primal_tolerance",
                "dual_tolerance", "treatment_score_norm", "subgradient_gap",
                "min_multiplier", "baseline_min"):
        info[key] *= scale
    for key in ("objective", "complementarity"):
        info[key] *= scale * scale


def fit_nonnegative_panel(
    O, Z, *, mu, rho=None, tol=1e-8, max_iter=3000, inner_max_iter=100,
    rank_rtol=1e-6, active_tol=None, geometry_tol=1e-6, max_active=1024,
):
    """Fit an experimental fully observed nonnegative convex panel model.

    Minimize ||O-M-X tau||_F^2 / (2*N) + mu * ||M||_* over M >= 0.
    Z is a single matrix, a list of matrices or an (n, T, K) array.
    rho defaults to 1/N in the normalized objective. tol is the absolute
    and relative stopping tolerance after dividing O and mu by max(abs(O))
    (one for a zero panel). Returned estimates use the original units.

    rank_rtol is relative to the largest singular value. active_tol is
    an absolute entry threshold (default 1e-9 times the scale). geometry_tol bounds the smallest singular
    values of the active restriction and projected orthonormal design
    from below. max_active caps the dense active-coordinate Gram size.

    Returns a NonnegativePanelResult. The penalized treatment vector is
    tau. Check diagnostics['correction_status'] before using tau_debiased
    or experimental_covariance. These are research outputs with no
    coverage guarantee. Nonconvergence raises RuntimeError.
    """
    return _fit_panel(O, Z, mu=mu, rho=rho, tol=tol, max_iter=max_iter,
                      inner_max_iter=inner_max_iter, rank_rtol=rank_rtol,
                      active_tol=active_tol, geometry_tol=geometry_tol,
                      max_active=max_active)[0]


def _fit_panel(O, Z, *, mu, rho=None, tol=1e-8, max_iter=3000, inner_max_iter=100,
               rank_rtol=1e-6, active_tol=None, geometry_tol=1e-6, max_active=1024):
    if any(not np.isfinite(x) or x <= 0 for x in (mu, tol)):
        raise ValueError("mu and tol must be finite and positive")
    if not (0 <= rank_rtol < 1 and 0 < geometry_tol < 1
            and (active_tol is None or (np.isfinite(active_tol) and active_tol >= 0))):
        raise ValueError("Invalid rank, active-set or geometry tolerance")
    for value in (max_iter, inner_max_iter, max_active):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("Iteration and active-set limits must be positive integers")

    outcome, z = _panel_arrays(O, Z)
    x = z.reshape(outcome.size, -1)
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Z must have full column rank")
    design, triangular = np.linalg.qr(x, mode="reduced")
    b = 1.0 if rho is None else rho * outcome.size
    if not np.isfinite(b) or b <= 0:
        raise ValueError("rho must be finite and positive")

    # Scaling M, tau, y and mu by the same positive constant preserves
    # the optimizer in original units. Keep tolerances independent of currency.
    scale = float(np.max(np.abs(outcome))) or 1.0
    if active_tol is None:
        active_tol = 1e-9 * scale
    fit = _fit_admm(outcome / scale, design, triangular, mu / scale, b,
                    tol, max_iter, inner_max_iter)
    _restore_units(fit, scale)
    fit.diagnostics["design_condition"] = float(np.linalg.cond(triangular))
    geometry = _project_design(fit, design, rank_rtol, active_tol, geometry_tol, max_active)
    if geometry is not None:
        projected, polar, _ = geometry
        _correct(fit, outcome, design, triangular, mu, projected, polar, geometry_tol)
    return fit, outcome, z, triangular, geometry
