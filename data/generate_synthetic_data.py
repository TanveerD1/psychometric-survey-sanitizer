"""Deterministic synthetic generator for a 24-item multi-construct survey
with injected response-quality anomalies (speeders, straight-liners,
contradictory responders, minor missingness) and embedded cross-loading items.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


CONSTRUCT_ITEMS: dict[str, list[str]] = {
    "program_trust": [f"PT_{i}" for i in range(1, 7)],
    "perceived_utility": [f"PU_{i}" for i in range(1, 7)],
    "cognitive_friction": [f"CF_{i}" for i in range(1, 7)],
    "adoption_intent": [f"AI_{i}" for i in range(1, 7)],
}

# Six reverse-coded items across the survey
REVERSE_CODED_ITEMS: list[str] = [
    "PT_5", "PT_6",
    "PU_6",
    "CF_5", "CF_6",
    "AI_6",
]

ALL_ITEMS: list[str] = [item for items in CONSTRUCT_ITEMS.values() for item in items]


def generate_survey_dataset(
    n_respondents: int = 2500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate raw survey responses and a latent ground-truth manifest."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    # Correlated latent traits (4 factors)
    cov_matrix = np.array([
        [1.00, 0.35, -0.25, 0.42],
        [0.35, 1.00, -0.20, 0.48],
        [-0.25, -0.20, 1.00, -0.35],
        [0.42, 0.48, -0.35, 1.00],
    ])
    latent = rng.multivariate_normal(mean=np.zeros(4), cov=cov_matrix, size=n_respondents)

    # Factor loading matrix (24 x 4)
    # Inject two realistic cross-loading items (PU_4 cross-loads on AI, AI_4 cross-loads on PT)
    loadings = np.zeros((len(ALL_ITEMS), 4))
    primary_map = {
        "program_trust": 0,
        "perceived_utility": 1,
        "cognitive_friction": 2,
        "adoption_intent": 3,
    }
    item_load_strengths = [0.82, 0.79, 0.80, 0.76, 0.74, 0.72]
    row_idx = 0
    for construct, items in CONSTRUCT_ITEMS.items():
        col_idx = primary_map[construct]
        for j, item in enumerate(items):
            loadings[row_idx, col_idx] = item_load_strengths[j]
            row_idx += 1

    # Deliberate cross-loadings (realistic ambiguous survey phrasing)
    pu4_idx = ALL_ITEMS.index("PU_4")
    loadings[pu4_idx, 1] = 0.58
    loadings[pu4_idx, 3] = 0.50

    ai4_idx = ALL_ITEMS.index("AI_4")
    loadings[ai4_idx, 3] = 0.56
    loadings[ai4_idx, 0] = 0.49

    # Error variance such that total variance ~ 1.0
    common_var = np.sum(loadings ** 2, axis=1)
    error_sd = np.sqrt(np.clip(1.0 - common_var, 0.15, 0.75))

    continuous_scores = latent @ loadings.T + rng.normal(0.0, 1.0, size=(n_respondents, len(ALL_ITEMS))) * error_sd

    # Map continuous latent scores to 1..5 Likert scale
    likert = np.clip(np.rint(3.1 + 1.05 * continuous_scores), 1, 5).astype(float)

    # Reverse-code designated items in the *raw* collected survey
    for item in REVERSE_CODED_ITEMS:
        idx = ALL_ITEMS.index(item)
        likert[:, idx] = 6.0 - likert[:, idx]

    # Completion time (lognormal centered ~ 210s for genuine respondents)
    completion_seconds = np.round(rng.lognormal(mean=np.log(210), sigma=0.38, size=n_respondents), 1)
    completion_seconds = np.clip(completion_seconds, 60.0, 1200.0)

    # Metadata
    regions = rng.choice(["East", "West", "North", "South", "Central"], size=n_respondents, p=[0.24, 0.21, 0.18, 0.20, 0.17])
    channels = rng.choice(["Mobile_App", "SMS_Link", "Web_Portal", "Field_Tablet"], size=n_respondents, p=[0.35, 0.20, 0.25, 0.20])
    cohort = rng.choice(["Baseline", "Midline", "Endline"], size=n_respondents, p=[0.30, 0.35, 0.35])

    # Inject disjoint response anomalies:
    # 8% speeders (< 45s), 7% straight-liners, 5% contradictory responders
    perm = rng.permutation(n_respondents)
    n_speeders = int(round(0.08 * n_respondents))
    n_straight = int(round(0.07 * n_respondents))
    n_contra = int(round(0.05 * n_respondents))

    speeder_idx = perm[:n_speeders]
    straight_idx = perm[n_speeders:n_speeders + n_straight]
    contra_idx = perm[n_speeders + n_straight:n_speeders + n_straight + n_contra]

    true_anomaly = np.array(["valid"] * n_respondents, dtype=object)

    # Speeders: completion_seconds < 45 and noisy random Likert values
    completion_seconds[speeder_idx] = np.round(rng.uniform(14.0, 43.5, size=n_speeders), 1)
    likert[speeder_idx, :] = rng.integers(1, 6, size=(n_speeders, len(ALL_ITEMS))).astype(float)
    true_anomaly[speeder_idx] = "speeder"

    # Straight-liners: pick a single value (e.g., 3, 4, or 5) across entire blocks
    for idx in straight_idx:
        choice_val = float(rng.choice([1, 2, 3, 4, 5], p=[0.08, 0.07, 0.45, 0.25, 0.15]))
        likert[idx, :] = choice_val
    true_anomaly[straight_idx] = "straight_liner"

    # Contradictory responders: agree strongly (5) with *both* forward-coded and reverse-coded items in same construct
    pt_pos = [ALL_ITEMS.index(x) for x in ["PT_1", "PT_2", "PT_3", "PT_4"]]
    pt_rev = [ALL_ITEMS.index(x) for x in ["PT_5", "PT_6"]]
    cf_pos = [ALL_ITEMS.index(x) for x in ["CF_1", "CF_2", "CF_3", "CF_4"]]
    cf_rev = [ALL_ITEMS.index(x) for x in ["CF_5", "CF_6"]]
    for idx in contra_idx:
        high_val = float(rng.choice([4, 5], p=[0.35, 0.65]))
        likert[idx, pt_pos] = high_val
        likert[idx, pt_rev] = high_val  # Raw high on reverse-coded => severe contradiction after reversal
        likert[idx, cf_pos] = high_val
        likert[idx, cf_rev] = high_val
    true_anomaly[contra_idx] = "contradictory"

    # Minor missingness (~1.5% MCAR across valid and non-straight-liner rows)
    valid_or_other = np.setdiff1d(np.arange(n_respondents), straight_idx)
    miss_mask = rng.random((len(valid_or_other), len(ALL_ITEMS))) < 0.015
    sub_block = likert[valid_or_other, :]
    sub_block[miss_mask] = np.nan
    likert[valid_or_other, :] = sub_block

    df = pd.DataFrame(likert, columns=ALL_ITEMS)
    df.insert(0, "respondent_id", [f"RESP_{i:05d}" for i in range(1, n_respondents + 1)])
    df.insert(1, "region", regions)
    df.insert(2, "survey_channel", channels)
    df.insert(3, "wave", cohort)
    df.insert(4, "completion_seconds", completion_seconds)

    manifest = pd.DataFrame({
        "respondent_id": df["respondent_id"],
        "ground_truth_status": true_anomaly,
    })

    return df, manifest


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    data_dir.mkdir(parents=True, exist_ok=True)

    df, manifest = generate_survey_dataset(n_respondents=2500, seed=42)
    raw_path = data_dir / "raw_survey_responses.csv"
    manifest_path = data_dir / "ground_truth_manifest.csv"

    df.to_csv(raw_path, index=False)
    manifest.to_csv(manifest_path, index=False)

    print(f"Saved {len(df):,} survey rows to {raw_path}")
    print("Injected anomaly counts:")
    print(manifest["ground_truth_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
