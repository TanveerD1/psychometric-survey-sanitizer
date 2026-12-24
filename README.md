# Psychometric Survey Sanitizer

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/psychometric-survey-sanitizer/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/psychometric-survey-sanitizer](https://github.com/TanveerD1/psychometric-survey-sanitizer)

**Automated Response-Quality Auditing, Reliability Validation, and Factor-Structure Diagnostics for NGOs, M&E Consultancies, and UX/HR Research Teams**

---

## Business Problem

Survey-based impact evaluations and product-research trackers routinely suffer from **15–25% silent respondent contamination**: speeders clicking through instruments in under 45 seconds, straight-liners entering identical ratings across entire grids, and contradictory responders agreeing with both positive and reverse-coded statements. Unfiltered, this noise:

- **Distorts construct reliability** (suppressing or artificially inflating Cronbach's α depending on anomaly mix).
- **Triggers false policy or product investments** when executive teams act on spurious correlations.
- **Masks poorly worded items** that cross-load across multiple constructs and muddy downstream regressions.

This repository delivers a turnkey, auditable pipeline that quarantines low-quality rows, documents every exclusion, verifies internal consistency per subscale, and surfaces cross-loading survey items using Exploratory Factor Analysis (EFA).

---

## Behavioral & Statistical Methodology

1. **Multi-Rule Behavioral Quality Gate** (`anomaly_audit_log.csv`):
   - **Speeding Detection:** Flags respondents finishing below a calibrated latency floor (`completion_seconds < 45s`).
   - **Straight-Lining Detection:** Flags zero-variance response blocks (`std == 0` across ≥3 of 4 construct blocks or entire instrument).
   - **Contradiction Detection:** Reverse-scores designated negative-phrased items (`6 − x`) and flags respondents with extreme divergence (`≥2.25` Likert points) between forward and reversed items on multiple subscales.
   - **Missingness Hygiene:** Quarantines rows exceeding 30% missingness and median-imputes minor MCAR gaps on retained respondents.
2. **Classical Test Theory Reliability:** Computes **Cronbach's α** and **Corrected Item-Total Correlations (CITC)** for every latent construct before and after sanitization.
3. **Exploratory Factor Analysis (EFA) with Varimax Rotation:**
   - Tests factorability using **Kaiser-Meyer-Olkin (KMO)** sampling adequacy and **Bartlett's Test of Sphericity**.
   - Extracts 4 latent factors via MinRes / Principal-Axis Factoring with orthogonal **Varimax** rotation (with a built-in NumPy/SciPy PAF+Varimax fallback for full cross-version compatibility).
   - Automatically flags **cross-loading items** (`|λ| > 0.40` on two or more factors) for instrument revision.

---

## Simulated ROI Results

Running the pipeline on a synthetic 2,500-respondent, 24-item multi-construct survey (4 latent constructs, 6 reverse-coded items, 20% injected low-quality responses, and 2 deliberately ambiguous cross-loading items):

- **Data Integrity Recovery:** Quarantines ~500 contaminated respondents with an audit trail suitable for donor/stakeholder verification; recovers high-precision, high-recall anomaly separation against ground truth.
- **Reliability Verification:** Confirms strong internal consistency across all four validated subscales (`Program Trust`, `Perceived Utility`, `Cognitive Friction`, `Adoption Intent`) and isolates the exact psychometric lift after removing bots/speeders.
- **Instrument Precision:** Cleanly recovers the 4-factor structure (`KMO > 0.90`, Bartlett `p < 0.001`) and automatically flags both ambiguous cross-loading items (`PU_4`, `AI_4`) before field deployment at scale.
- **Operational Savings:** Replaces 12–16 hours of manual Excel/SPSS cleaning per survey wave with a reproducible 3-second script, preventing costly misallocation of M&E or product budget on noisy topline numbers.

*(Exact execution metrics are generated into `outputs/summary_metrics.json` and `outputs/summary_report.md`.)*

---

## Visual Results

*Static publication-grade previews (1200×700 px) rendered directly below. Interactive Plotly HTML counterparts are available in `outputs/`.*

### EFA Scree Plot & Cumulative Variance Explained
![EFA Scree Plot & Cumulative Variance Explained](outputs/efa_scree_plot.png)

### Varimax Rotated Factor-Loading Heatmap
![Varimax Rotated Factor-Loading Heatmap](outputs/factor_loading_heatmap.png)

---

## Architecture Diagram

```mermaid
flowchart LR
    A["Raw Survey CSV\n(2,500 × 24 Items)"] --> B["Behavioral Quality Gate\nSpeeders | Straight-Liners | Contradictions"]
    B --> C["outputs/anomaly_audit_log.csv"]
    B --> D["Reverse-Coding & Imputation"]
    D --> E["outputs/cleaned_survey_data.csv"]
    D --> F["Cronbach's α & CITC\nPer-Subscale Reliability"]
    D --> G["EFA (KMO, Bartlett)\nPAF/MinRes + Varimax"]
    G --> H["Cross-Loading Flagging\n(|λ| > 0.40 on ≥2 Factors)"]
    F --> I["summary_metrics.json &\nsummary_report.md"]
    G --> J["efa_scree_plot.html &\nfactor_loading_heatmap.html"]
    H --> I
```

---

## Data Provenance, Assumptions & Limitations

- **Data Provenance:** All reported metrics, figures, and artifacts are generated from a deterministic synthetic dataset (`data/generate_synthetic_data.py`, `seed=42`; 2,500 simulated respondents × 24 items) engineered to mirror real-world survey structures and known ground-truth anomalies (speeders, straight-liners, contradictions, and two cross-loading items)—**not** proprietary client or field-survey records.
- **Key Statistical Assumptions:**
  - **Missingness Mechanism:** Minor gaps are median-imputed assuming data are Missing Completely at Random (MCAR) or Missing at Random (MAR); systematic item non-response (MNAR) on sensitive questions will bias Cronbach's α and factor loadings if imputed naively.
  - **Likert Interval Scaling:** Pearson correlation-based EFA treats 5-point ordinal Likert items as approximately continuous/interval; heavily skewed or bimodal items are better modeled with polychoric correlations and ordinal factor extraction.
  - **Threshold Sensitivity:** Fixed behavioral cutoffs (`completion_seconds < 45s`, zero-variance block counts, `≥2.25` reverse-item divergence) trade off sensitivity against false exclusions—legitimate fast readers or strongly opinionated respondents may be quarantined without sensitivity checks.
  - **Unmodeled Response Styles:** Cultural, linguistic, and acquiescence/extreme-response biases across locales or enumerators are not explicitly modeled and can inflate apparent construct correlations.
- **Before Production Deployment:**
  - Recalibrate latency floors, contradiction thresholds, and missingness rules on a piloted sample from the target population and instrument length, reviewing quarantined edge cases manually rather than dropping rows blindly.
  - Confirm EFA item flags with a domain psychometrician or Confirmatory Factor Analysis (CFA) on an independent wave, and establish ongoing per-wave monitoring for enumerator effects and drift before reporting to donors or executives.

---

## Quickstart Commands

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic synthetic survey dataset (seed=42)
python data/generate_synthetic_data.py

# 3. Run end-to-end sanitization, reliability, and EFA pipeline
python src/pipeline.py
```

**Generated Artifacts (`outputs/`):**
- `cleaned_survey_data.csv` — Analysis-ready, reverse-coded dataset.
- `anomaly_audit_log.csv` — Row-level quarantine log with exact trigger reasons.
- `efa_scree_plot.html` — Interactive scree plot and cumulative variance chart.
- `factor_loading_heatmap.html` — Interactive Varimax loading matrix highlighting cross-loadings.
- `summary_metrics.json` & `summary_report.md` — Structured QA and psychometric metrics.
