# Experimental nonnegative convex panel regression

[Run the weekly sales tutorial](../tutorials/guides/05_nonnegative_counterfactuals.ipynb) for a complete example with synthetic counts, placebo tuning and group effects.

`fit_nonnegative_panel` fits a fully observed panel with nonnegative untreated
means and unrestricted additive treatment coefficients. The new entry point
leaves the existing `DCPanelSolver.fit` API and its experimental
[`method_non_neg="svd"` heuristic](debiasconvex_nonnegative_guardrails.md)
unchanged.

```python
import numpy as np
from causaltensor import fit_nonnegative_panel

rng = np.random.default_rng(7)
z = rng.binomial(1, 0.25, size=(20, 16))
baseline = np.outer(np.linspace(1, 2, 20), np.linspace(1, 2, 16))
y = baseline + 0.5 * z + rng.normal(scale=0.05, size=z.shape)
fit = fit_nonnegative_panel(y, z, mu=0.6 / y.size)
print(fit.tau, fit.diagnostics["correction_status"])
print(fit.tau_debiased)
```

The example uses an illustrative penalty. For a loss of half the sum of
squared errors plus a nuclear penalty of weight `lambda_`, pass
`mu=lambda_ / y.size`. Here the loss is divided by the number of cells.
Use a 2D treatment, a list of 2D arrays, or a 3D array with treatments
on the last axis. Coefficients are always one-dimensional arrays.

## What the fit computes

Two-block ADMM alternates singular-value thresholding with a joint update
of the nonnegative matrix and treatment coefficients. A thin QR factorization
of the treatment design makes the reduced update well scaled. The inner
gradient tolerance decreases as the iteration number to the power -1.25.
The default penalty for ADMM is `rho=1 / y.size`. Reaching an iteration
limit raises `RuntimeError`.

- `baseline` is the feasible matrix. `tau` is its penalized treatment fit.
- `nuclear_subgradient` is evaluated at `split_baseline`. The two baseline
  copies agree up to the reported primal residual. `multiplier` corresponds
  to the nonnegative constraint in normalized units.
- `tau_debiased` adds the regression of the penalized residual on the
  projected treatments. Projection removes directions tangent both to
  fixed rank and to the estimated face of the nonnegative orthant.
- `experimental_covariance` is the cellwise HC0 calculation with residuals
  using the corrected treatment vector and the original feasible baseline.
  It presumes independent errors and additional model selection, curvature
  and design conditions. Coverage has not been established. The result
  always has `inference_valid=False` and `std=None`.

## When the correction is unavailable

The penalized fit is preserved. Both research outputs are `None` for any
status other than `experimental`.

| `diagnostics["correction_status"]` | Interpretation |
| --- | --- |
| `experimental` | Numerical checks permitted the calculation. |
| `ambiguous_rank` | Numerical rank of the feasible matrix disagrees with the SVT split. |
| `ambiguous_face` | The active tolerance would classify a positive entry as exactly zero. |
| `nontransverse_face` | Active coordinate constraints are dependent or poorly conditioned on the rank tangent. |
| `active_gram_too_large` | Active set exceeds `max_active`, which defaults to 1024 to bound dense linear algebra. |
| `weak_projected_design` | Too little treatment variation survives projection, measured relative to the input design. |

Review `min_relative_information`, `max_leverage`, `score_identity_error`,
`baseline_projection_norm` and convergence diagnostics when available.
The score checks use QR coordinates. Vary rank and active thresholds and
the penalty to assess sensitivity. Neither numerical convergence nor a small
score error ensures correct selection of the true rank and zeros.

Each iteration requires a full thin SVD. The correction solves a dense
system on the active coordinates. This implementation targets small to
moderate panels. It does not estimate a missing-data model, handle serial
dependence, or identify arbitrary heterogeneous treatment effects.

The solver divides the outcome and penalty by the largest absolute outcome
(one on an all-zero panel) before applying numerical stopping tolerances.
It returns the original units. The default active tolerance is 1e-9 times
this scale. An explicit active tolerance is in original outcome units.
When changing currency units, scale mu together with the sales values.

## A product-by-week counterfactual and effect summaries

Use `estimate_nonnegative_effects` for the reporting API. Each nonzero
design row marks one exposed cell. Include a binary exposure channel when
a zero-valued modifier would otherwise hide an exposed cell. Any interactions
must be defined before inspecting the estimated effects.

```python
import numpy as np
from causaltensor import estimate_nonnegative_effects

rng = np.random.default_rng(28)
n, t = 30, 24
exposed = rng.random((n, t)) < .3
exposed[:, :4] = False
small = (np.arange(n) < 12)[:, None]
late = (np.arange(t) >= 16)[None, :]
design = [exposed, exposed & small, exposed & late]
sales = np.outer(np.linspace(1, 2, n), np.linspace(1, 2, t))
sales += .5*exposed - .3*design[1] + .2*design[2]
sales += rng.normal(0, .08, sales.shape)
result = estimate_nonnegative_effects(
    sales, design, mu=2.5/sales.size, method="refit",
    counterfactual_weights=exposed/exposed.sum(),
)
print(result.diagnostics["correction_status"])
print(result.counterfactual[0], result.observed_gaps[0])
if result.diagnostics["effects_available"]:
    print(result.treatment_effect, result.unit_effects[0], result.time_effects[-1])
    print(result.effect_matrix[0])
    print(result.standard_errors.treatment_effect)
```

- `counterfactual` is the nonnegative estimated untreated mean on the full
  panel. `observed_gaps` contains observed minus predicted sales only where
  exposed. It includes noise and estimation error.
- `effect_matrix` is the signed design times the estimated coefficient
  vector on exposed cells. A single binary channel imposes one common effect.
  The example allows different increments for small products and late weeks.
  These are conditional means under the specified model.
- `treatment_effect` is the equal-cell mean of exposed increments.
  `unit_effects` averages within each unit and `time_effects` within each
  date. Empty groups and unexposed entries have NaN values. Overlapping
  channels count once per cell.
- The default `method="penalized"` returns penalized estimates without
  standard errors. With `method="refit"`, both the baseline and coefficients
  are estimated again on the selected tangent. The unclipped baseline is
  in `linear_counterfactual`. Clipping for prediction can change its rank.
  If correction is withheld, the penalized forecast and gaps remain available.
  Effects, contrast and standard errors are None. Check `diagnostics`.
- `standard_errors` on a successful refit contains experimental pointwise
  HC2 estimates for the four effect summaries and the coefficients, using
  joint leverage and a default denominator floor of 0.05. Margins use the
  covariance of the shared coefficients. The optional weight matrix specifies
  one preselected contrast of the linear baseline. Its estimate and standard
  error are named `linear_counterfactual_contrast` on the result and on
  `standard_errors`. They do not describe a clipped or realized outcome.
- `fit` exposes the original solver result, including its distinct HC0
  diagnostic. `inference_valid` stays false. Selection mistakes, weak
  information, serial dependence and choosing the largest increment after
  fitting can invalidate pointwise inference. A valid causal interpretation
  also requires a defensible treatment design, stable untreated means and
  absence of unmodeled anticipation or spillovers.
