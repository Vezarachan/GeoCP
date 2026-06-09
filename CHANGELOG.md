# Changelog

## 0.1.0

Initial public release (renamed from the internal `LBCP` package).

### Added
- `GeoConformalPrediction` (alias `LocalizedBayesianCP`) and `GeoCPResults`
  (alias `LBCPResults`).
- `WeightFunction` contract carrying the exact test self-weight `w(x)`.
- Weight factories: spatial / adaptive-spatial / covariate-shift / k-NN /
  uniform / RBF.
- Diagnostics: `frac_infinite`, `mean_width_finite`, `prob_infinite`.

### Fixed (finite-sample validity)
- Include the test point's `δ_{+∞}` atom with weight `w(x)` in both the
  point-estimate and Bayesian weighted quantiles (Tibshirani et al. 2019). The
  previous code normalized over calibration weights only (point estimate) and
  discarded the future Dirichlet bin before taking the quantile (Bayesian),
  which undercovered at small `n` / low effective sample size.
- Default to the conformal-valid **step** quantile `inf{z : F(z) ≥ q}`; linear
  interpolation (which can undercover) is now opt-in via `interpolate=True`.
- Inf-safe Bayesian HPD via `method='inverted_cdf'` and warning-free posterior
  mean/std over finite samples.
