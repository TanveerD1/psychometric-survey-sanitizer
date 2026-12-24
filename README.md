# Psychometric Survey Sanitizer

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/psychometric-survey-sanitizer/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/psychometric-survey-sanitizer](https://github.com/TanveerD1/psychometric-survey-sanitizer)

**Automated Bad-Response Quarantine, Reliability Auditing, and Bad-Question Detection for NGOs, M&E Teams, UX Researchers, and HR People Analytics**

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** A 3-second automated quality-control pipeline that inspects raw survey spreadsheets, quarantines careless or contradictory respondents with a full paper trail, verifies whether your rating scales are trustworthy, and flags confusing survey questions.
- **Who it is for:** NGO Directors, Monitoring & Evaluation (M&E) leads, UX researchers, HR survey owners, and consultants who submit findings to donors, executives, or product boards.
- **What goes in:** One raw survey CSV (`raw_survey_responses.csv`, here `2,500` respondents × `24` rating questions across 4 themes, plus completion time and metadata).
- **What comes out:** An analysis-ready cleaned CSV, a row-by-row quarantine audit log explaining every dropped row, interactive & static factor-analysis charts, and summary metrics in JSON and Markdown.
- **Bottom-line business impact:** Catches **457 / 500** contaminated respondents (**100% precision**, **91.4% recall**, **F1 = 0.955**), lifts Cronbach's α reliability on *Program Trust* from **0.775 → 0.871** and *Cognitive Friction* from **0.775 → 0.872**, flags both ambiguous questions (**`PU_4`**, **`AI_4`**), and replaces **12-16 hours** of manual spreadsheet cleaning per wave.

---

## 3. The Real-World Business Problem (In Plain English)

Imagine an NGO reporting donor-funded impact, or a company running an annual employee or customer survey. You collect `2,500` responses, calculate simple averages in Excel, and present the findings to the board.

What nobody sees is the **15-25% silent contamination** hiding inside the sheet:
- Paid panel takers or rushed respondents finishing a 24-question survey in **under 45 seconds**.
- Tired respondents clicking `"4 – Agree"` straight down every single line (*straight-lining*).
- Inattentive respondents saying `"Strongly Agree"` to *"This tool is easy to use"* **and** `"Strongly Agree"` to its exact opposite, *"This tool is confusing to use."*

If you average those rows into your dashboard, you get **false trends, weak reliability scores, and bad budget calls**, pouring money into programs that aren't working or scrapping programs that actually are. This pipeline builds an auditable **"customs checkpoint"** before anyone calculates a single executive average.

---

## 4. The Psychology Behind Human Behavior Here

Three well-known survey psychology behaviors explain every check in this tool:

- **Survey Satisficing (Shortcuts Under Fatigue):** Humans don't treat every survey like an exam. When fatigued or distracted, respondents substitute "good enough to finish fast" for thoughtful answering, producing speeding and straight-lining patterns.
- **Acquiescence Bias ("Yea-Saying"):** Some respondents reflexively agree with positively worded statements regardless of meaning. Mixing in **reverse-worded questions** catches people who agree with *both* sides of the same statement.
- **Double-Barreled Question Confusion:** If a survey question accidentally blends two ideas (e.g., *"This program is useful and easy to trust"*), honest respondents mentally answer *different* halves of the question. Factor analysis exposes this split immediately as a **cross-loading item**.

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

> **Everyday Analogy:** Think of this pipeline as a **water treatment plant + lab test** for survey data. First the screens catch debris (speeders, straight-liners, contradictions). Next, chemical tests confirm the water is clean and consistent (Cronbach's α). Finally, a microscope checks whether every survey question is actually measuring the bucket you think it is (Exploratory Factor Analysis).

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| --- | --- | --- |
| **Speeder** | Someone who finished faster than a human can reasonably read the questions (`< 45` seconds). | Prevents bots and click-through respondents from diluting real customer feedback. |
| **Straight-Liner** | Someone who clicked the exact same number across an entire block of questions (`std == 0`). | Removes flat-line noise that masks differences between working and failing features. |
| **Contradictory Responder** | Someone who strongly agreed with both a positive statement and its flipped negative twin (`≥ 2.25` point gap after flipping). | Catches careless or acquiescent answers without guessing based on opinions alone. |
| **Reverse-Coding (`6 − x`)** | Mathematically flipping negatively worded `1–5` questions so `5` always means "good/high" before scoring. | Prevents accidental opposite-sign math errors that ruin entire reports. |
| **Cronbach's Alpha (α)** | A `0` to `1` consistency score asking: *"Do questions on the same topic move together?"* (`≥ 0.70` pass, `≥ 0.80` strong). | Gives donors and executives hard proof your KPI survey is reliable. |
| **Corrected Item-Total Corr. (CITC)** | How strongly one question agrees with the rest of its group (`≥ 0.30` is healthy; all 24 items here are `0.607–0.725`). | Spots single "odd-ball" questions that drag down a scale's reliability. |
| **KMO & Bartlett's Test** | Readiness checks confirming survey answers contain genuine underlying themes (`KMO ≥ 0.80` strong; `p < 0.05` required). | Guarantees factor analysis findings are real patterns, not coincidence. |
| **Eigenvalue & Kaiser Rule (`≥ 1.0`)** | A score showing how many questions' worth of information a theme explains. We keep themes scoring `1.0` or higher. | Tells you *how many* distinct concepts your survey actually measures (here: `4`). |
| **Varimax Rotation** | Rotating the mathematical viewpoint so each question lines up cleanly under one main theme. | Makes survey results readable for non-statisticians in a single table. |
| **Cross-Loading Item (`|λ| > 0.40`)** | A fuzzy question that strongly taps *two or more* themes at once. | Alerts you to rewrite confusing questions *before* launching an expensive field wave. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A["Raw Survey CSV\n(2,500 × 24 Items)"] --> B["Step 1: Behavioral Quality Gate\nSpeeders | Straight-Liners | Contradictions"]
    B --> C["outputs/anomaly_audit_log.csv\n(457 Quarantined + Reasons)"]
    B --> D["Step 2: Reverse-Coding &\nMedian Imputation (Minor Gaps)"]
    D --> E["outputs/cleaned_survey_data.csv\n(2,043 Validated Rows)"]
    D --> F["Step 3: Cronbach's α & CITC\n(Before vs. After Cleaning)"]
    D --> G["Step 4: EFA (KMO, Bartlett)\nPAF + Varimax Rotation"]
    G --> H["Step 5: Cross-Loading Flagging\n(PU_4 & AI_4 Caught)"]
    F --> I["summary_metrics.json &\nsummary_report.md"]
    G --> J["efa_scree_plot (.png/.html) &\nfactor_loading_heatmap (.png/.html)"]
    H --> I
```

### Exact Input Columns (`data/raw_survey_responses.csv`)
- **Metadata:** `respondent_id`, `region`, `survey_channel`, `wave`, `completion_seconds`
- **24 Five-Point Likert Items (4 Constructs × 6 Questions):**
  - `PT_1`-`PT_6` (**Program Trust**)
  - `PU_1`-`PU_6` (**Perceived Utility**)
  - `CF_1`-`CF_6` (**Cognitive Friction**)
  - `AI_1`-`AI_6` (**Adoption Intent**)
- *(Benchmark validation only: `data/ground_truth_manifest.csv` with `respondent_id`, `ground_truth_status`)*

### Numbered Processing Steps
1. **Quarantine Bad Rows:** Flags speeders (`completion_seconds < 45s`), straight-liners (`std == 0` across ≥3 of 4 blocks), contradictions (`≥2.25` gap on reverse-coded pairs), and rows with `>30%` missing answers. **Every dropped row is saved** with its exact reason in `anomaly_audit_log.csv`, zero silent deletion.
2. **Reverse-Code & Impute Minor Gaps:** Flips negatively phrased items (`6 − x`) and median-imputes small sporadic missing values on the `2,043` retained rows.
3. **Measure Reliability Before vs. After:** Computes Cronbach's α on raw vs. cleaned data plus CITC for every item.
4. **Discover & Verify Hidden Themes (EFA):** Runs KMO and Bartlett's tests, extracts 4 factors via Principal-Axis Factoring with Varimax rotation (built-in NumPy/SciPy fallback), and checks the Kaiser criterion (`Eigenvalue ≥ 1.0`).
5. **Flag Ambiguous Questions:** Highlights any item with `|λ| > 0.40` on two or more factors and exports `outputs/`:
   - `cleaned_survey_data.csv`, Analysis-ready validated dataset.
   - `anomaly_audit_log.csv`, Row-level audit log for donor/ethics review.
   - `efa_scree_plot.png` & `.html`, Scree plot + cumulative variance chart.
   - `factor_loading_heatmap.png` & `.html`, Rotated factor-loading matrix.
   - `summary_metrics.json` & `summary_report.md`, Exact QA & psychometric scorecard.

---

## 7. Visual Results & "How to Read Every Chart" Guide

Interactive Plotly versions live at [tanveerd1.github.io/psychometric-survey-sanitizer](https://tanveerd1.github.io/psychometric-survey-sanitizer/).

### Chart 1: EFA Scree Plot & Cumulative Variance Explained
![EFA Scree Plot & Cumulative Variance Explained](outputs/efa_scree_plot.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **X-axis:** `Factor / Component Index` (`1` to `24` possible themes, ordered from strongest to weakest).
  - **Left Y-axis (navy line):** **Eigenvalue**, how many questions' worth of information each theme captures.
  - **Right Y-axis (light-purple bars):** **Cumulative Variance Explained (%)**, running total of survey information explained so far.
- **What to Look For:**
  - Follow the **dark-blue curve** from left to right. Components **`1`-`4`** sit well **above the dashed red Kaiser line at `1.0`** (`7.33`, `3.10`, `2.48`, `1.92`). Right after the **vertical dotted line**, component `5` crashes down to **`0.69`**, creating a sharp "elbow" that visually proves there are exactly **4 real themes**.
  - *Honest technical footnote:* Unrotated eigenvalues for the first 4 components sum to **`61.8%`** of total variance (shown in the plot callout box), while the rotated 4-factor Principal-Axis solution explains **`54.25%`** of *shared* common variance (shown in the subtitle). Both confirm a strong 4-factor instrument.
- **Business Decision Rule:** Count how many dots stay **above the red dashed `1.0` line**. If your 4-topic survey shows only 2 dots above `1.0`, customers aren't distinguishing between your topics, simplify the survey before reporting separate scores.

### Chart 2: Varimax Rotated Factor-Loading Heatmap
![Varimax Rotated Factor-Loading Heatmap](outputs/factor_loading_heatmap.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **X-axis:** The 4 discovered survey themes (`Program Trust`, `Perceived Utility`, `Cognitive Friction`, `Adoption Intent`).
  - **Y-axis:** All 24 individual survey questions (`PT_1`-`AI_6`).
  - **Cell Color & Number:** How strongly each question belongs to each theme (darker **blue** = strong positive tie up to `+0.78`; pale peach/white = near zero, meaning cleanly *unrelated*).
- **What to Look For:**
  - Look for **4 clean dark-blue diagonal blocks**, `PT_1`-`PT_6` under *Program Trust* (`0.62–0.76`), `PU_1`-`PU_6` under *Perceived Utility*, `CF_1`-`CF_6` under *Cognitive Friction* (`0.64–0.78`), and `AI_1`-`AI_6` under *Adoption Intent*.
  - Spot the **2 dashed orange-red warning boxes** automatically tagged `[CROSS]`:
    - **`PU_4 [CROSS]`** loads strongly on *Perceived Utility* (**`0.56`**) **and** *Adoption Intent* (**`0.50`**).
    - **`AI_4 [CROSS]`** loads strongly on *Adoption Intent* (**`0.53`**) **and** *Program Trust* (**`0.49`**).
- **Business Decision Rule:** **Reword or split any question wrapped in a dashed orange `[CROSS]` box** before the next survey wave. Never average a cross-loading question into a single KPI score without noting the overlap.

---

## 8. Benchmark Results & Concrete ROI Impact

All numbers below come directly from [`outputs/summary_metrics.json`](outputs/summary_metrics.json) (deterministic synthetic benchmark, `seed=42`).

### Anomaly Quarantine & Ground-Truth Audit Accuracy

| Metric | Exact Result | Plain-English Meaning |
| --- | ---: | --- |
| **Raw Respondents** | **2,500** | Total incoming survey rows |
| **Quarantined Rows** | **457 (18.28%)** | `200` speeders · `175` straight-liners · `82` contradictory responders |
| **Retained Clean Rows** | **2,043** | Analysis-ready responses forwarded to scoring & EFA |
| **Precision / Recall / F1** | **1.000 / 0.914 / 0.9551** | **0 false positives** (not one honest respondent wrongly dropped); `457` true positives, `43` false negatives |

### Subscale Reliability Before vs. After Sanitization (Cronbach's α)

| Construct (6 Items Each) | Raw α | Cleaned α | Δα Gain | CITC Range (Cleaned) |
| --- | ---: | ---: | ---: | ---: |
| **Program Trust (`PT`)** | 0.7748 | **0.8709** | **+0.0961** | `0.607`, `0.722` |
| **Perceived Utility (`PU`)** | 0.8298 | **0.8695** | **+0.0397** | `0.624`, `0.724` |
| **Cognitive Friction (`CF`)** | 0.7753 | **0.8722** | **+0.0969** | `0.614`, `0.725` |
| **Adoption Intent (`AI`)** | 0.8224 | **0.8661** | **+0.0437** | `0.611`, `0.703` |

- **EFA Readiness & Structure:** `KMO = 0.937`, Bartlett's `χ² = 22,749.89 (p = 0.0)`, **4 factors retained**, **54.25%** rotated common variance explained, **2 / 2** planted cross-loading items (`PU_4`, `AI_4`) caught automatically.
- **Operational Savings:** Replaces an estimated **12-16 hours** of manual Excel/SPSS cleaning per survey wave with a reproducible **3-second** script plus a donor-auditable `anomaly_audit_log.csv`.

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

- **Data Provenance:** All reported metrics, figures, and CSV outputs come from a deterministic synthetic dataset (`data/generate_synthetic_data.py`, `seed=42`; `2,500` simulated respondents × `24` items, `500` injected anomalies, and `2` planted cross-loading items), **not** proprietary client or field-survey records.
- **Honest Statistical Assumptions & Limitations:**
  - *Missingness Mechanism:* Median imputation assumes minor gaps are Missing Completely at Random (MCAR) or Missing at Random (MAR); if respondents systematically skip a sensitive item, naive imputation biases averages and reliability.
  - *Ordinal Likert Scaling:* Pearson-based EFA treats `1–5` Likert ratings as approximately interval; heavily skewed items are better modeled with polychoric correlations.
  - *Fixed Cutoff Sensitivity:* Latency (`< 45s`), zero-variance block counts, and contradiction (`≥ 2.25`) thresholds must be calibrated to your real survey length and population reading speed, always review borderline quarantined rows manually instead of blindly dropping them.
  - *Unmodeled Response Styles:* Cultural acquiescence or enumerator effects across regions are not explicitly adjusted.
- **Before Production Deployment:** Pilot latency and contradiction cutoffs on your target population, validate EFA-flagged items with Confirmatory Factor Analysis (CFA) on an independent wave, and monitor quarantine rates per enumerator/channel.

### 3-Command Quickstart (CPU-Only Python)
```powershell
pip install -r requirements.txt
python data/generate_synthetic_data.py
python src/pipeline.py
```
