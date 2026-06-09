[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff)](#)
[![PyPI](https://img.shields.io/badge/PyPI-geocp-3775A9?logo=pypi&logoColor=fff)](https://pypi.org/project/geocp/)

# GeoConformal Prediction (GeoCP)

A powerful, **model-agnostic** tool to measure the spatially varying uncertainty
of machine learning models. GeoCP attaches a distribution-free prediction
interval to every location, reweighting calibration residuals toward the test
point with a spatial kernel.

This release adds the **finite-sample correctness fix** that the original
implementation was missing: following Tibshirani et al. (2019), the unobserved
test point contributes its own atom at `+∞` with weight `w(x)`. Without it,
spatial/weighted conformal prediction **undercovers when the calibration set is
small or the test point sits in a sparsely sampled region**; with it, coverage
is restored (and where local support is genuinely insufficient the interval
becomes `+∞` — an honest abstention rather than silent undercoverage).

## Install

```bash
pip install geocp              # core (numpy only)
pip install "geocp[spatial]"   # + scikit-learn (k-NN / adaptive-bandwidth weights)
```

## Usage — regression / interpolation

```python
from geocp import GeoConformalRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp, loc_train, loc_temp = train_test_split(X, y, loc, train_size=0.8, random_state=42)
X_calib, X_test, y_calib, y_test, loc_calib, loc_test = train_test_split(X_temp, y_temp, loc_temp, train_size=0.5, random_state=42)

model = XGBRegressor(n_estimators=500, max_depth=3).fit(X_train.values, y_train.values)

geocp_regressor = GeoConformalRegressor(
    predict_f=model.predict,
    x_calib=X_calib.values, y_calib=y_calib.values, coord_calib=loc_calib.values,
    bandwidth=0.15, miscoverage_level=0.1,           # 90% target coverage
)

results = geocp_regressor.geo_conformalize(X_test.values, y_test.values, loc_test.values)
print(results.coverage, results.mean_width_finite, results.frac_infinite)
```

`results` is a `GeoCPResults`: per-point `lower_bound` / `upper_bound` /
`uncertainty`, plus `coverage`, `mean_width_finite`, and `frac_infinite`.

### Bayesian GeoCP (GeoBCP)

Put a posterior over the threshold and report an HPD interval at confidence
`beta`; `n_eff` / `posterior_std` / `prob_infinite` quantify how much local data
supports each location:

```python
res = geocp_regressor.geo_conformalize(X_test.values, y_test.values, loc_test.values,
                                       bayesian=True, beta=0.9, num_mc=1000)
print(res.coverage, res.mean_n_eff, res.summary())
```

Pass `adaptive=True` (with `k=`) for a k-NN adaptive-bandwidth kernel.

## Advanced — arbitrary weight schemes

The high-level regressor is a thin layer over `GeoConformalPrediction`, which
accepts any weight function. `geocp.weights` provides factories returning a
`WeightFunction` that also carries the exact test self-weight `w(x)`:

| factory | method | self-weight `w(x)` |
|---|---|---|
| `spatial_kernel_weights` | GeoCP / GeoBCP (Gaussian kernel on coordinates) | `K(0)=1` |
| `adaptive_spatial_weights` | adaptive-bandwidth GeoCP | `K(0)=1` |
| `covariate_shift_weights` | weighted CP (Tibshirani 2019) | density ratio at `x` |
| `knn_weights` | localized CP (Guan 2023) | `1` |
| `uniform_weights` | standard split CP / BQ-CP | `1` |
| `rbf_feature_weights` | RBF kernel in feature space | `K(0)=1` |

```python
from geocp import GeoConformalPrediction
from geocp.weights import spatial_kernel_weights

weight_fn = spatial_kernel_weights(loc_calib, bandwidth=0.15)
geo = GeoConformalPrediction(model.predict, X_calib, y_calib, weight_fn, miscoverage_level=0.1)
res = geo.conformalize(X_test, y_test, coord_test=loc_test)          # point estimate
bres = geo.bayesian_conformalize(X_test, y_test, coord_test=loc_test, beta=0.9)
```

With `uniform_weights`, GeoCP reduces **exactly** to standard split conformal
prediction: the threshold is the order statistic at rank `⌈(1-α)(n+1)⌉`
(and `+∞` when that rank exceeds `n`).

## Validation (small-sample, King County house sales)

Spatial GeoCP, log-price, random-forest predictor, target coverage 0.90; mean
over random splits:

| n_calib | legacy (no atom) | corrected | GeoBCP |
|---|---|---|---|
| 20  | 0.801 | 1.000 | 1.000 |
| 80  | 0.873 | 0.988 | 1.000 |
| 320 | 0.898 | 0.939 | 0.975 |

The legacy method undercovers throughout (worse as `n` shrinks); the corrected
method holds `≥ 0.90`. Reproduce with `experiments/kingcounty_smalln.py`.

## Citation

```bibtex
@article{lou2025geoconformal,
  title={GeoConformal Prediction: a model-agnostic framework for measuring the uncertainty of spatial prediction},
  author={Lou, Xiayin and Luo, Peng and Meng, Liqiu},
  journal={Annals of the American Association of Geographers},
  pages={1--28},
  year={2025},
  publisher={Taylor \& Francis}
}
```

## References

- Lou, Luo & Meng (2025). *GeoConformal Prediction: a model-agnostic framework
  for measuring the uncertainty of spatial prediction.* Annals of the AAG.
- Tibshirani, Barber, Candès & Ramdas (2019). *Conformal Prediction Under
  Covariate Shift.* NeurIPS.
- Snell & Griffiths (2025). *Conformal Prediction as Bayesian Quadrature.* ICML.
- Guan (2023). *Localized Conformal Prediction.* Biometrika.

## Links

- Repository: https://github.com/Vezarachan/GeoCP
- Issues: https://github.com/Vezarachan/GeoCP/issues

## License

MIT — see [LICENSE](LICENSE).
