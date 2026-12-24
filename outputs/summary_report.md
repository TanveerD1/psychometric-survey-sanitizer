# Psychometric Survey Sanitizer — Execution Summary

- **Raw Respondents:** 2,500
- **Low-Quality Respondents Quarantined:** 457 (18.28%)
- **Validated Respondents Retained:** 2,043
- **Flag Breakdown:** {"speeder": 200, "straight_liner": 175, "contradictory": 82}
- **Anomaly Detector Accuracy (vs. Injected Ground Truth):** Precision = 1.000, Recall = 0.914, F1 = 0.955

## Subscale Reliability (Cronbach's Alpha)

| Construct | Raw α | Cleaned α | Δα Gain |
|---|---:|---:|---:|
| Program Trust | 0.775 | 0.871 | +0.096 |
| Perceived Utility | 0.830 | 0.870 | +0.040 |
| Cognitive Friction | 0.775 | 0.872 | +0.097 |
| Adoption Intent | 0.822 | 0.866 | +0.044 |

## Exploratory Factor Analysis (Varimax)

- **Method:** `numpy_scipy_paf_varimax_fallback`
- **KMO Sampling Adequacy:** 0.9370
- **Bartlett's Test:** χ² = 22,749.89, p = 0.00e+00
- **Total Variance Explained (4 Factors):** 54.25%
- **Cross-Loading Items Flagged (|λ| > 0.4):** PU_4, AI_4
