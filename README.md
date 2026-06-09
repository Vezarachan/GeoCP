# geocp — GeoConformal Prediction

Finite-sample-valid **weighted** and **Bayesian** conformal prediction with
spatial / localized weights. A single framework that instantiates standard CP,
weighted CP under covariate shift (Tibshirani et al. 2019), GeoConformal
Prediction (GeoCP), its Bayesian variant (GeoBCP), and localized/k-NN CP — by
plugging in different weight functions.

## Why this package

Localized conformal methods reweight the calibration scores toward the test
point (e.g. with a spatial kernel). The valid threshold is the `1 - α` quantile
of

```
Σ_i p_i(x) · δ_{S_i}   +   p_{n+1}(x) · δ_{+∞}
p_i(x)     = w(X_i) / (Σ_j w(X_j) + w(x))
p_{n+1}(x) = w(x)   / (Σ_j w(X_j) + w(x))
```

The unobserved test point contributes its **own atom at +∞** with weight `w(x)`
(Tibshirani, Barber, Candès & Ramdas, *Conformal Prediction Under Covariate
Shift*, NeurIPS 2019). Dropping that atom — as naive weighted/GeoCP
implementations do — silently breaks the finite-sample guarantee and
**undercovers when the calibration set is small or the test point sits in a
sparsely-covered region**. `geocp` includes the atom by default, so coverage is
restored; where local support is genuinely insufficient the interval becomes
`+∞` (honest abstention) rather than quietly undercovering.

## Install

```bash
pip install geocp              # core (numpy only)
pip install "geocp[spatial]"   # + scikit-learn, for k-NN / adaptive-bandwidth weights
```

## Quick start

```python
import numpy as np
from geocp import GeoConformalPrediction
from geocp.weights import spatial_kernel_weights

# model.predict: features -> prediction;  coords: (n, 2) lon/lat or projected xy
weight_fn = spatial_kernel_weights(coord_calib, bandwidth=0.15)
geo = GeoConformalPrediction(model.predict, x_calib, y_calib, weight_fn,
                             miscoverage_level=0.1)            # 90% coverage

# point-estimate GeoCP (pass coordinates as the test argument for spatial weights)
res = geo.conformalize(coord_test, y_test)
print(res.coverage, res.mean_width_finite, res.frac_infinite)

# Bayesian GeoCP (GeoBCP): posterior over the threshold, HPD at confidence beta
bres = geo.bayesian_conformalize(coord_test, y_test, beta=0.9)
print(bres.coverage, bres.mean_n_eff, bres.summary())
```

To reproduce the old (invalid) behavior for ablations, pass
`include_test_atom=False`.

## Weight functions

`geocp.weights` provides factories returning a `WeightFunction` (callable, and
carrying the exact test self-weight `w(x)`):

| factory | method | self-weight `w(x)` |
|---|---|---|
| `spatial_kernel_weights` | GeoCP / GeoBCP (Gaussian kernel on coordinates) | `K(0)=1` |
| `adaptive_spatial_weights` | adaptive-bandwidth GeoCP | `K(0)=1` |
| `covariate_shift_weights` | weighted CP (Tibshirani 2019) | density ratio at `x` |
| `knn_weights` | localized CP (Guan 2023) | `1` |
| `uniform_weights` | standard split CP / BQ-CP | `1` |
| `rbf_feature_weights` | RBF kernel in feature space | `K(0)=1` |

With `uniform_weights`, `geocp` reduces **exactly** to standard split conformal
prediction (including a `+∞` interval when `⌈(1-α)(n+1)⌉ > n`).

## Result object

`GeoCPResults` exposes `coverage`, `mean_width`, `mean_width_finite`,
`frac_infinite`, and — for the Bayesian path — `posterior_mean`,
`posterior_std`, `n_eff`, `posterior_samples`, `prob_infinite`, plus a
`.summary()` dict.

## Validation (small-sample, King County house sales)

Spatial GeoCP, log-price, random-forest predictor, target coverage 0.90; mean
over random splits:

| n_calib | legacy (no atom) | corrected | GeoBCP |
|---|---|---|---|
| 20  | 0.801 | 1.000 | 1.000 |
| 80  | 0.873 | 0.988 | 1.000 |
| 320 | 0.898 | 0.939 | 0.975 |

The legacy method undercovers throughout (worse as `n` shrinks); the corrected
method holds `≥ 0.90`. See `experiments/`.

## References

- Tibshirani, Barber, Candès & Ramdas (2019). *Conformal Prediction Under
  Covariate Shift.* NeurIPS.
- Snell & Griffiths (2025). *Conformal Prediction as Bayesian Quadrature.* ICML.
- Guan (2023). *Localized Conformal Prediction.* Biometrika.
- Lou et al. (2025). *GeoConformal Prediction.*

## Links

- Repository: https://github.com/Vezarachan/GeoCP
- Issues: https://github.com/Vezarachan/GeoCP/issues

## License

MIT — see [LICENSE](LICENSE).
