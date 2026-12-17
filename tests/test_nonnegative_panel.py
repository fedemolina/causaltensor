import cvxpy as cp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from causaltensor import fit_nonnegative_panel


def active_case():
    # Prescribe a KKT solution with an oblique intersection, one active
    # entry, and two correlated treatments orthogonal to the residual.
    left = np.array([[1, 0], [2, 1], [1, 1], [1, 2], [1, 3.0]])
    right = np.array([[0, 1], [2, 1], [1, 2], [3, 1.0]])
    m = left @ right.T
    u, _, vh = np.linalg.svd(m, full_matrices=False)
    residual = 0.5 * u[:, :2] @ vh[:2]
    residual[0, 0] -= 1
    x = np.random.default_rng(11).normal(size=(m.size, 2))
    x -= np.outer(residual.ravel(), residual.ravel() @ x) / np.sum(residual**2)
    y = m + (x @ [0.7, -0.45]).reshape(m.shape) + residual
    return y, x.reshape(*m.shape, 2), m


@pytest.mark.parametrize("b", [0.3, 1.0, 3.0])
def test_joint_solution_and_split_kkt(b):
    y, z, m = active_case()
    mu = 0.5 / y.size
    fit = fit_nonnegative_panel(y, list(z.transpose(2, 0, 1)), mu=mu,
                                rho=b/y.size, tol=1e-10)
    assert_allclose(fit.baseline, m, atol=1e-7)
    assert_allclose(fit.tau, [0.7, -0.45], atol=1e-7)
    assert fit.baseline.min() == 0
    assert fit.multiplier.min() >= -1e-12
    assert_allclose(fit.multiplier[0, 0], 1/y.size, atol=1e-8)
    assert_allclose(fit.multiplier * fit.baseline, 0, atol=1e-12)
    g = fit.nuclear_subgradient
    assert np.linalg.norm(g, 2) <= 1 + 1e-9
    assert_allclose(np.vdot(g, fit.split_baseline), np.linalg.norm(fit.split_baseline, "nuc"))
    residual = y - fit.baseline - z @ fit.tau
    assert_allclose(residual/y.size, mu*g - fit.multiplier, atol=1e-9)
    assert_allclose(z.reshape(-1, 2).T @ residual.ravel(), 0, atol=1e-8)
    assert fit.diagnostics["primal_residual"] <= fit.diagnostics["primal_tolerance"]
    assert fit.diagnostics["dual_residual"] <= fit.diagnostics["dual_tolerance"]


def test_debias_and_sandwich_against_dense_null_space_reference():
    y, z, m = active_case()
    fit = fit_nonnegative_panel(y, z, mu=0.5/y.size, tol=1e-10)
    # Compute the joint null space of the normal projection and the
    # active coordinate. This dense construction is for small tests only.
    u, _, vh = np.linalg.svd(m)
    normal = np.kron(u[:, 2:], vh[2:].T)
    constraints = np.vstack([normal.T, np.eye(m.size)[0]])
    basis = np.linalg.svd(constraints)[2][constraints.shape[0]:].T
    x = z.reshape(-1, 2)
    projected = x - basis @ (basis.T @ x)
    gram = projected.T @ projected
    influence = np.linalg.solve(gram, projected.T)
    tau = influence @ y.ravel()
    e = (y - m).ravel() - x @ tau
    expected = influence @ np.diag(e**2) @ influence.T
    assert_allclose(fit.tau_debiased, tau, atol=1e-8)
    assert_allclose(fit.experimental_covariance, expected, atol=1e-8)
    assert fit.diagnostics["active_count"] == 1
    assert fit.diagnostics["rank"] == 2
    assert fit.diagnostics["score_identity_error"] < 1e-8
    assert 0 < fit.diagnostics["transversality"] < 1
    assert fit.inference_valid is False and fit.std is None


@pytest.mark.parametrize("k", [1, 2])
def test_objective_against_independent_conic_solve(k):
    rng = np.random.default_rng(123)
    y = rng.normal(size=(5, 6))
    z = rng.normal(size=(*y.shape, k))
    mu = 1.1/y.size
    fit = fit_nonnegative_panel(y, z, mu=mu, tol=1e-9)
    baseline = cp.Variable(y.shape, nonneg=True)
    tau = cp.Variable(k)
    error = y - baseline - sum(z[:, :, i] * tau[i] for i in range(k))
    problem = cp.Problem(cp.Minimize(cp.sum_squares(error)/(2*y.size) +
                                     mu * cp.normNuc(baseline)))
    problem.solve(solver="SCS", eps=1e-7)
    assert problem.status == cp.OPTIMAL
    assert_allclose(fit.diagnostics["objective"], problem.value, atol=2e-7)
    assert_allclose(fit.baseline, baseline.value, atol=2e-5)
    assert_allclose(fit.tau, tau.value, atol=2e-5)


def test_interior_reduces_to_unconstrained_shrinkage():
    y = np.full((6, 8), 2.0)
    z = np.outer([1, -1]*3, [1, -1]*4)
    fit = fit_nonnegative_panel(y + 0.25*z, z, mu=0.5/y.size)
    assert_allclose(fit.baseline, y - 0.5/np.sqrt(y.size), atol=1e-7)
    assert_allclose(fit.tau_debiased, [0.25], atol=1e-7)
    assert fit.diagnostics["active_count"] == 0
    assert_allclose(fit.multiplier, 0, atol=1e-12)


def test_rank_selection_counterexample_and_ambiguous_threshold():
    m = 12
    v = np.repeat([1, -1, 0], m//3) * np.sqrt(1.5/m)
    w = np.repeat([1, 1, -2], m//3) / np.sqrt(2*m)
    z = 1.4 + m * (np.outer(v, v) + 0.5*np.outer(w, w))
    y = np.ones_like(z)
    fit = fit_nonnegative_panel(y, z, mu=1/y.size, tol=1e-10)
    assert_allclose(fit.baseline, 1 - 3.24/m - 0.6*np.outer(v, v), atol=1e-8)
    assert_allclose(fit.tau*m, [1.6], atol=1e-7)
    assert fit.diagnostics["rank"] == 2
    assert_allclose(fit.tau_debiased*m, [0], atol=1e-7)
    truncated = fit_nonnegative_panel(y, z, mu=1/y.size, rank_rtol=m**-0.5)
    assert truncated.diagnostics["correction_status"] == "ambiguous_rank"
    assert truncated.tau_debiased is None


def test_weak_projected_single_treatment_is_not_identified():
    y = np.ones((4, 5))
    z = np.outer([1, -1, 1, -1], np.ones(5))
    fit = fit_nonnegative_panel(y, z, mu=0.5/y.size)
    assert fit.diagnostics["correction_status"] == "weak_projected_design"
    assert fit.diagnostics["min_relative_information"] < 1e-12
    assert fit.tau_debiased is None and fit.experimental_covariance is None


def test_zero_row_and_active_memory_limit():
    y = np.ones((5, 6))
    y[0] = -1
    z = np.outer([0, 1, -1, 1, -1], [1, -1]*3)
    fit = fit_nonnegative_panel(y, z, mu=0.5/y.size)
    assert fit.diagnostics["correction_status"] == "nontransverse_face"
    assert fit.tau_debiased is None
    limited = fit_nonnegative_panel(y, z, mu=0.5/y.size, max_active=2)
    assert limited.diagnostics["correction_status"] == "active_gram_too_large"
    assert_allclose(fit.baseline, limited.baseline)


def test_invalid_inputs_and_iteration_limits():
    y, z, _ = active_case()
    for options in ({"mu": 0}, {"mu": 1, "rho": -1}, {"mu": 1, "tol": np.nan}):
        with pytest.raises(ValueError):
            fit_nonnegative_panel(y, z, **options)
    with pytest.raises(ValueError, match="full column rank"):
        fit_nonnegative_panel(y, [y, y], mu=1)
    with pytest.raises(ValueError, match="finite"):
        fit_nonnegative_panel(y * np.nan, z, mu=1)
    with pytest.raises(ValueError, match="shape"):
        fit_nonnegative_panel(y, z[1:], mu=1)
    with pytest.raises(RuntimeError, match="ADMM"):
        fit_nonnegative_panel(y, z, mu=0.05, max_iter=1)
    with pytest.raises(RuntimeError, match="Joint"):
        fit_nonnegative_panel(y, z, mu=0.05, inner_max_iter=1)


def test_multiple_active_coordinates_and_threshold_sensitivity():
    # Two independent constraints. Both zeros are in the first column.
    a = np.array([[1, 0], [2, 0], [2, 1], [1, 2], [1, 3.0]])
    m = a @ np.array([[0, 2, 1, 3], [1, 1, 2, 1]])
    u, _, vh = np.linalg.svd(m, full_matrices=False)
    residual = 0.5 * u[:, :2] @ vh[:2]
    residual[:2, 0] -= [0.75, 1.5]
    z = np.random.default_rng(10).normal(size=m.shape)
    z -= residual * np.vdot(residual, z) / np.vdot(residual, residual)
    y = m + 0.3*z + residual
    fit = fit_nonnegative_panel(y, z, mu=0.5/m.size, tol=1e-10)
    assert fit.diagnostics["active_count"] == 2
    assert fit.diagnostics["correction_status"] == "experimental"
    assert fit.diagnostics["score_identity_error"] < 1e-8
    assert_allclose(fit.baseline, m, atol=1e-7)
    assert_allclose(fit.tau, [0.3], atol=1e-7)
    uncertain = fit_nonnegative_panel(y, z, mu=0.5/m.size, active_tol=1.1)
    assert uncertain.diagnostics["correction_status"] == "ambiguous_face"
    assert uncertain.tau_debiased is None


@pytest.mark.parametrize("scale", [1e-8, 1e6])
def test_scale_equivariance(scale):
    y, z, _ = active_case()
    ref = fit_nonnegative_panel(y, z, mu=0.5/y.size)
    fit = fit_nonnegative_panel(y*scale, z, mu=0.5*scale/y.size)
    assert fit.diagnostics["correction_status"] == "experimental"
    for name in ("baseline", "tau", "tau_debiased", "multiplier"):
        assert_allclose(getattr(fit, name)/scale, getattr(ref, name), atol=1e-9)
    assert_allclose(fit.experimental_covariance / scale**2, ref.experimental_covariance, atol=1e-10)
    assert_allclose(fit.diagnostics["objective"] / scale**2, ref.diagnostics["objective"])


def test_complex_values_are_not_silently_discarded():
    y, z, _ = active_case()
    for outcome, design in [(y + 1j, z), (y, z+1j), (y, [z[:,:,0]+1j])]:
        with pytest.raises(ValueError):
            fit_nonnegative_panel(outcome, design, mu=0.1)
