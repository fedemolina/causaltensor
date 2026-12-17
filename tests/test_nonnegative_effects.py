import numpy as np
from numpy.testing import assert_allclose
import pytest

from causaltensor import estimate_nonnegative_effects


def panel():
    rng = np.random.default_rng(28)
    g = rng.integers(0, 3, (24, 21))
    g[0] = 0
    g[:, -1] = 0
    x = np.stack([g == 1, g == 2], axis=2).astype(float)
    y = np.outer(np.linspace(1, 2, 24), np.linspace(1, 2, 21))
    y += x @ [.7, -.4] + rng.normal(0, .1, g.shape)
    return y, x


@pytest.mark.parametrize("method", ["penalized", "refit"])
def test_summaries_and_channel_order(method):
    y, x = panel()
    x[3, 2] = [1, 1]  # overlap
    y[3, 2] += .3
    mask = x.any(2)
    a, b = [estimate_nonnegative_effects(y, design, mu=2.5/y.size, method=method)
            for design in (x, [x[:, :, 0], x[:, :, 1]])]
    for field in ("counterfactual", "observed_gaps", "unit_effects", "time_effects",
                  "effect_matrix", "coefficients", "treatment_effect"):
        assert_allclose(getattr(a, field), getattr(b, field))
    assert np.isfinite(a.counterfactual).all() and a.counterfactual.min() >= 0
    assert_allclose(a.observed_gaps[mask], (y - a.counterfactual)[mask])
    assert np.isnan(a.observed_gaps[~mask]).all()
    assert np.isnan(a.effect_matrix[~mask]).all()
    assert_allclose(a.effect_matrix[mask], (x @ a.coefficients)[mask])
    assert_allclose(a.treatment_effect, np.nanmean(a.effect_matrix))
    assert_allclose(a.unit_effects[1:], np.nanmean(a.effect_matrix[1:], axis=1))
    assert_allclose(a.time_effects[:-1], np.nanmean(a.effect_matrix[:, :-1], axis=0))
    assert np.isnan(a.unit_effects[0]) and np.isnan(a.time_effects[-1])
    assert not a.inference_valid and a.diagnostics["effects_available"]
    if method == "penalized":
        assert a.standard_errors is None
        assert_allclose(a.coefficients, a.fit.tau)
    else:
        assert_allclose(a.coefficients, [.7, -.4], atol=.05)
        assert_allclose(a.standard_errors.effect_matrix, b.standard_errors.effect_matrix)
        cov = a.standard_errors.coefficient_covariance
        w = x[mask].mean(0)
        assert_allclose(a.standard_errors.treatment_effect**2, w @ cov @ w)
        assert np.isnan(a.standard_errors.unit_effects[0])
        assert np.isnan(a.standard_errors.time_effects[-1])


def test_face_refit_matches_independent_dense_design():
    # Two active constraints, two channels, one contrast and heteroskedastic HC2.
    m = np.array([[1, 0], [2, 0], [2, 1], [1, 2], [1, 3.]]) @ np.array(
        [[0, 2, 1, 3.], [1, 1, 2, 1]])
    u, _, vh = np.linalg.svd(m)
    residual = .5*u[:, :2] @ vh[:2]
    residual[:2, 0] -= [.75, 1.5]
    rng = np.random.default_rng(63)
    x = rng.normal(size=(m.size, 2))
    x -= np.outer(residual.ravel(), residual.ravel() @ x)/np.vdot(residual, residual)
    z = x.reshape(*m.shape, 2)
    y = m + residual + z @ [.3, -.2]
    w = rng.normal(size=m.shape)
    out = estimate_nonnegative_effects(y, list(z.transpose(2, 0, 1)), mu=.5/y.size,
                                       method="refit", tol=1e-11, counterfactual_weights=w)
    normals = np.kron(u[:, 2:], vh[2:].T)
    constraints = np.vstack([normals.T, np.eye(m.size)[m.ravel() == 0]])
    t = np.linalg.svd(constraints)[2][len(constraints):].T
    design = np.column_stack([t, x])
    inv = np.linalg.pinv(design)
    coef = inv @ y.ravel()
    assert_allclose(out.coefficients, coef[-2:], atol=1e-8)
    assert_allclose(out.linear_counterfactual.ravel(), t @ coef[:-2], atol=1e-8)
    assert_allclose(out.counterfactual, np.maximum(out.linear_counterfactual, 0))
    leverage = np.diag(design @ inv)
    scale = (y.ravel()-design @ coef)/np.sqrt(np.maximum(1-leverage, .05))
    cov = (inv*scale) @ (inv*scale).T
    se = out.standard_errors
    assert_allclose(se.coefficient_covariance, cov[-2:, -2:], atol=1e-8)
    assert_allclose(se.effect_matrix.ravel()**2,
                    np.diag(x @ cov[-2:, -2:] @ x.T), atol=1e-8)
    a = np.r_[t.T @ w.ravel(), 0., 0.]
    assert_allclose(out.linear_counterfactual_contrast, a @ coef, atol=1e-8)
    assert_allclose(se.linear_counterfactual_contrast**2, a @ cov @ a, atol=1e-8)


def test_withheld_refit_keeps_only_forecast_and_gaps():
    y = np.ones((5, 6))
    y[0] = -1
    z = np.outer([0, 1, -1, 1, -1], [1, -1]*3)
    a = estimate_nonnegative_effects(y, z, mu=.5/y.size, method="refit")
    assert a.diagnostics["correction_status"] == "nontransverse_face"
    assert not a.diagnostics["effects_available"]
    assert_allclose(a.counterfactual, a.fit.baseline)
    assert np.isfinite(a.observed_gaps[a.treated]).all()
    assert a.treatment_effect is a.unit_effects is a.time_effects is None
    assert a.standard_errors is a.coefficients is a.effect_matrix is None


def test_invalid_effect_requests():
    y, x = panel()
    for options in (dict(method="auto"), dict(hc2_floor=0),
                    dict(counterfactual_weights=y),
                    dict(method="refit", counterfactual_weights=x)):
        with pytest.raises(ValueError):
            estimate_nonnegative_effects(y, x, mu=.1, **options)


def test_single_binary_channel_preserves_negative_increments():
    y, x = panel()
    y -= x @ [.7, -.4]
    mask = x[:, :, 0] > 0
    y -= .5*mask
    out = estimate_nonnegative_effects(y, mask, mu=2.5/y.size, method="refit")
    assert out.treatment_effect < 0
    assert_allclose(out.effect_matrix[mask], out.treatment_effect)
    assert_allclose(out.standard_errors.effect_matrix[mask],
                    out.standard_errors.treatment_effect)
    assert np.ptp(out.observed_gaps[mask]) > 0
