"""End-to-end psychometric survey sanitization, reliability validation,
and Exploratory Factor Analysis (EFA) pipeline with Varimax rotation
and interactive Plotly diagnostics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats


CONSTRUCT_ITEMS: dict[str, list[str]] = {
    "program_trust": [f"PT_{i}" for i in range(1, 7)],
    "perceived_utility": [f"PU_{i}" for i in range(1, 7)],
    "cognitive_friction": [f"CF_{i}" for i in range(1, 7)],
    "adoption_intent": [f"AI_{i}" for i in range(1, 7)],
}

REVERSE_CODED_ITEMS: list[str] = ["PT_5", "PT_6", "PU_6", "CF_5", "CF_6", "AI_6"]
ALL_ITEMS: list[str] = [item for items in CONSTRUCT_ITEMS.values() for item in items]


@dataclass
class EFAResult:
    """Container for Exploratory Factor Analysis results."""
    method_used: str
    kmo_overall: float
    bartlett_chi2: float
    bartlett_pvalue: float
    eigenvalues: np.ndarray
    loadings: pd.DataFrame
    variance_explained: list[float]
    cross_loading_items: list[dict[str, Any]]


def varimax_rotation(phi: np.ndarray, gamma: float = 1.0, q: int = 50, tol: float = 1e-6) -> np.ndarray:
    """Orthogonal Varimax rotation for a factor loading matrix."""
    p, k = phi.shape
    r_mat = np.eye(k)
    d = 0.0
    for _ in range(q):
        d_old = d
        lam = phi @ r_mat
        u, s, vt = np.linalg.svd(
            phi.T @ (lam ** 3 - (gamma / p) * lam @ np.diag(np.diag(lam.T @ lam)))
        )
        r_mat = u @ vt
        d = float(np.sum(s))
        if d_old != 0 and d / d_old < 1.0 + tol:
            break
    return phi @ r_mat


def compute_kmo_and_bartlett(data_matrix: np.ndarray) -> tuple[float, float, float]:
    """Compute overall Kaiser-Meyer-Olkin (KMO) MSA and Bartlett's test of sphericity."""
    n_obs, p = data_matrix.shape
    corr = np.corrcoef(data_matrix, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)

    # Regularized inverse correlation matrix for numerical stability
    inv_corr = np.linalg.pinv(corr)
    diag_inv = np.sqrt(np.clip(np.diag(inv_corr), 1e-12, None))
    partial_corr = -inv_corr / np.outer(diag_inv, diag_inv)
    np.fill_diagonal(partial_corr, 0.0)

    corr_off = corr.copy()
    np.fill_diagonal(corr_off, 0.0)

    r2_sum = float(np.sum(corr_off ** 2))
    p2_sum = float(np.sum(partial_corr ** 2))
    kmo = r2_sum / (r2_sum + p2_sum) if (r2_sum + p2_sum) > 0 else 0.0

    sign, logdet = np.linalg.slogdet(corr)
    if sign <= 0:
        logdet = np.log(max(float(np.prod(np.clip(np.linalg.eigvalsh(corr), 1e-12, None))), 1e-300))

    chi2_stat = -(n_obs - 1.0 - (2.0 * p + 5.0) / 6.0) * logdet
    chi2_stat = max(float(chi2_stat), 0.0)
    df_val = p * (p - 1) / 2
    p_value = float(stats.chi2.sf(chi2_stat, df_val))

    return float(kmo), float(chi2_stat), p_value


def run_efa(df_items: pd.DataFrame, n_factors: int = 4, cross_load_threshold: float = 0.40) -> EFAResult:
    """Run Exploratory Factor Analysis using factor_analyzer with a robust
    NumPy/SciPy Principal-Axis + Varimax fallback for sklearn/numpy compatibility.
    """
    mat = df_items.to_numpy(dtype=float)
    kmo, chi2_val, p_val = compute_kmo_and_bartlett(mat)

    corr = np.corrcoef(mat, rowvar=False)
    eigvals_full, eigvecs_full = np.linalg.eigh(corr)
    order = np.argsort(eigvals_full)[::-1]
    eigvals = eigvals_full[order]
    eigvecs = eigvecs_full[:, order]

    method_used = "factor_analyzer_minres_varimax"
    rotated_loadings: np.ndarray | None = None

    try:
        from factor_analyzer import FactorAnalyzer  # type: ignore

        fa = FactorAnalyzer(n_factors=n_factors, rotation="varimax", method="minres")
        fa.fit(df_items)
        rotated_loadings = np.asarray(fa.loadings_, dtype=float)
    except Exception:
        method_used = "numpy_scipy_paf_varimax_fallback"
        # Principal Axis Factoring (PAF) iterative communality estimation
        inv_corr = np.linalg.pinv(corr)
        h2 = np.clip(1.0 - 1.0 / np.clip(np.diag(inv_corr), 1e-6, None), 0.1, 0.99)
        unrotated = None
        for _ in range(25):
            reduced = corr.copy()
            np.fill_diagonal(reduced, h2)
            ev, evec = np.linalg.eigh(reduced)
            idx = np.argsort(ev)[::-1][:n_factors]
            ev_top = np.clip(ev[idx], 1e-9, None)
            unrotated = evec[:, idx] * np.sqrt(ev_top)
            new_h2 = np.clip(np.sum(unrotated ** 2, axis=1), 0.05, 0.99)
            if np.max(np.abs(new_h2 - h2)) < 1e-5:
                h2 = new_h2
                break
            h2 = new_h2
        if unrotated is None:
            unrotated = eigvecs[:, :n_factors] * np.sqrt(np.clip(eigvals[:n_factors], 1e-9, None))
        rotated_loadings = varimax_rotation(unrotated)

    # Order factors nicely by which construct dominates each column
    col_names = [f"Factor_{i + 1}" for i in range(n_factors)]
    loadings_df = pd.DataFrame(rotated_loadings, index=df_items.columns, columns=col_names)

    # Flip factor signs so dominant loading on each factor is positive
    for col in loadings_df.columns:
        dominant_idx = loadings_df[col].abs().idxmax()
        if loadings_df.loc[dominant_idx, col] < 0:
            loadings_df[col] = -loadings_df[col]

    # Map factor names to constructs by highest mean absolute loading
    used_cols: set[str] = set()
    rename_map: dict[str, str] = {}
    for construct, items in CONSTRUCT_ITEMS.items():
        scores = {c: float(loadings_df.loc[items, c].abs().mean()) for c in col_names if c not in used_cols}
        best_col = max(scores, key=scores.get)  # type: ignore[arg-type]
        used_cols.add(best_col)
        rename_map[best_col] = f"F_{construct}"
    loadings_df = loadings_df.rename(columns=rename_map)
    ordered_cols = [f"F_{c}" for c in CONSTRUCT_ITEMS.keys()]
    loadings_df = loadings_df[ordered_cols]

    var_explained = [
        float(np.sum(loadings_df[col].to_numpy() ** 2) / len(df_items.columns))
        for col in ordered_cols
    ]

    # Detect cross-loading items (|loading| > threshold on >= 2 factors)
    cross_items: list[dict[str, Any]] = []
    for item in loadings_df.index:
        high_factors = {
            col: round(float(loadings_df.loc[item, col]), 3)
            for col in ordered_cols
            if abs(float(loadings_df.loc[item, col])) > cross_load_threshold
        }
        if len(high_factors) >= 2:
            cross_items.append({"item": str(item), "loadings": high_factors})

    return EFAResult(
        method_used=method_used,
        kmo_overall=kmo,
        bartlett_chi2=chi2_val,
        bartlett_pvalue=p_val,
        eigenvalues=eigvals,
        loadings=loadings_df,
        variance_explained=var_explained,
        cross_loading_items=cross_items,
    )


def cronbach_alpha_and_citc(df_sub: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """Compute Cronbach's alpha and corrected item-total correlations (CITC)."""
    mat = df_sub.to_numpy(dtype=float)
    k = mat.shape[1]
    item_vars = np.var(mat, axis=0, ddof=1)
    total_scores = np.sum(mat, axis=1)
    total_var = float(np.var(total_scores, ddof=1))
    alpha = (k / (k - 1.0)) * (1.0 - float(np.sum(item_vars)) / total_var) if total_var > 0 else 0.0

    citc: dict[str, float] = {}
    for j, col in enumerate(df_sub.columns):
        rest_sum = total_scores - mat[:, j]
        r_val = float(np.corrcoef(mat[:, j], rest_sum)[0, 1]) if np.std(mat[:, j]) > 0 else 0.0
        citc[col] = round(r_val, 3)

    return round(float(alpha), 4), citc


class SurveySanitizerPipeline:
    """Sanitizes messy multi-construct survey data and validates psychometric structure."""

    def __init__(self, speed_threshold_sec: float = 45.0, cross_load_threshold: float = 0.40) -> None:
        self.speed_threshold_sec = speed_threshold_sec
        self.cross_load_threshold = cross_load_threshold

    def flag_anomalies(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Flag speeders, straight-liners, and contradictory responders."""
        work = df.copy()
        for col in ALL_ITEMS:
            work[col] = pd.to_numeric(work[col], errors="coerce")

        # 1. Speeders
        is_speeder = work["completion_seconds"] < self.speed_threshold_sec

        # 2. Straight-liners: zero variance across >= 3 of the 4 construct blocks OR overall std == 0
        block_zero_var_count = np.zeros(len(work), dtype=int)
        for items in CONSTRUCT_ITEMS.values():
            block_std = work[items].std(axis=1, skipna=True)
            block_zero_var_count += (block_std == 0.0).astype(int).to_numpy()
        overall_std = work[ALL_ITEMS].std(axis=1, skipna=True)
        is_straightliner = (overall_std == 0.0) | (block_zero_var_count >= 3)

        # 3. Contradictory responders (evaluated AFTER reverse-coding)
        reversed_df = work[ALL_ITEMS].copy()
        for col in REVERSE_CODED_ITEMS:
            reversed_df[col] = 6.0 - reversed_df[col]

        # Compare mean of forward items vs mean of reversed items in PT and CF blocks
        pt_diff = (reversed_df[["PT_1", "PT_2", "PT_3", "PT_4"]].mean(axis=1) -
                   reversed_df[["PT_5", "PT_6"]].mean(axis=1)).abs()
        cf_diff = (reversed_df[["CF_1", "CF_2", "CF_3", "CF_4"]].mean(axis=1) -
                   reversed_df[["CF_5", "CF_6"]].mean(axis=1)).abs()
        is_contradictory = (pt_diff >= 2.25) & (cf_diff >= 2.25)

        # Missingness rate > 30%
        miss_rate = work[ALL_ITEMS].isna().mean(axis=1)
        is_high_missing = miss_rate > 0.30

        audit_rows: list[dict[str, Any]] = []
        keep_mask = np.ones(len(work), dtype=bool)
        for i in range(len(work)):
            reasons: list[str] = []
            if bool(is_speeder.iloc[i]):
                reasons.append("speeder")
            if bool(is_straightliner.iloc[i]):
                reasons.append("straight_liner")
            if bool(is_contradictory.iloc[i]):
                reasons.append("contradictory")
            if bool(is_high_missing.iloc[i]):
                reasons.append("high_missingness")

            if reasons:
                keep_mask[i] = False
                audit_rows.append({
                    "respondent_id": work.iloc[i]["respondent_id"],
                    "completion_seconds": float(work.iloc[i]["completion_seconds"]),
                    "overall_item_std": round(float(overall_std.iloc[i]), 3) if pd.notna(overall_std.iloc[i]) else None,
                    "pt_pos_rev_gap": round(float(pt_diff.iloc[i]), 3) if pd.notna(pt_diff.iloc[i]) else None,
                    "cf_pos_rev_gap": round(float(cf_diff.iloc[i]), 3) if pd.notna(cf_diff.iloc[i]) else None,
                    "primary_flag": reasons[0],
                    "all_flags": "|".join(reasons),
                })

        audit_df = pd.DataFrame(audit_rows)

        # Cleaned dataset with reverse-coded items corrected and minor missingness median-imputed
        clean_df = work.loc[keep_mask].copy().reset_index(drop=True)
        for col in REVERSE_CODED_ITEMS:
            clean_df[col] = 6.0 - clean_df[col]
        for col in ALL_ITEMS:
            median_val = float(clean_df[col].median())
            clean_df[col] = clean_df[col].fillna(median_val)

        return clean_df, audit_df

    def build_scree_plot(self, efa: EFAResult, out_path: Path) -> None:
        """Save interactive Plotly Scree Plot & Variance Explained chart."""
        n_comp = len(efa.eigenvalues)
        x_vals = list(range(1, n_comp + 1))
        var_pct = (efa.eigenvalues / float(np.sum(efa.eigenvalues))) * 100.0
        cum_var_pct = np.cumsum(var_pct)

        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=efa.eigenvalues,
                mode="lines+markers",
                name="Eigenvalue",
                line=dict(color="#1E40AF", width=3),
                marker=dict(size=8, color="#0D9488"),
                hovertemplate="Factor %{x}<br>Eigenvalue: %{y:.2f}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Bar(
                x=x_vals,
                y=cum_var_pct,
                name="Cumulative Variance (%)",
                marker_color="rgba(99, 102, 241, 0.22)",
                hovertemplate="Factors 1–%{x}<br>Cumulative Var: %{y:.1f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig.add_hline(
            y=1.0,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Kaiser Criterion (Eigenvalue = 1.0)",
            annotation_position="top right",
            secondary_y=False,
        )
        fig.update_layout(
            title=(
                f"EFA Scree Plot & Cumulative Variance Explained "
                f"(KMO = {efa.kmo_overall:.3f}, Bartlett χ² = {efa.bartlett_chi2:,.0f}, p < 0.001)"
            ),
            template="plotly_white",
            xaxis=dict(title="Factor / Component Index", dtick=1),
            yaxis=dict(title="Eigenvalue"),
            yaxis2=dict(title="Cumulative Variance Explained (%)", range=[0, 105]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            height=520,
        )
        fig.write_html(out_path, include_plotlyjs="cdn")

    def build_scree_plot_png(self, efa: EFAResult, out_path: Path) -> None:
        """Save crisp 1200x700 static PNG Scree Plot & Cumulative Variance chart."""
        n_comp = len(efa.eigenvalues)
        x_vals = np.arange(1, n_comp + 1)
        var_pct = (efa.eigenvalues / float(np.sum(efa.eigenvalues))) * 100.0
        cum_var_pct = np.cumsum(var_pct)
        n_retained = int(np.sum(efa.eigenvalues >= 1.0))

        fig, ax1 = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
        ax1.set_facecolor("#FFFFFF")
        ax2 = ax1.twinx()

        bars = ax2.bar(
            x_vals,
            cum_var_pct,
            width=0.68,
            color="#6366F1",
            alpha=0.18,
            edgecolor="#6366F1",
            linewidth=0.6,
            label="Cumulative Variance (%)",
            zorder=1,
        )
        line = ax1.plot(
            x_vals,
            efa.eigenvalues,
            color="#1E40AF",
            linewidth=2.6,
            marker="o",
            markersize=6.5,
            markerfacecolor="#0D9488",
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.0,
            label="Eigenvalue",
            zorder=4,
        )
        kaiser_line = ax1.axhline(
            1.0,
            color="#DC2626",
            linestyle="--",
            linewidth=1.8,
            label="Kaiser Criterion (Eigenvalue = 1.0)",
            zorder=3,
        )

        # Annotate first 4 retained factors cleanly
        for i in range(min(n_retained, 4)):
            ax1.annotate(
                f"{efa.eigenvalues[i]:.2f}",
                (x_vals[i], efa.eigenvalues[i]),
                textcoords="offset points",
                xytext=(12 if i == 1 else 0, 11),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
            )

        if n_retained > 0 and n_retained <= n_comp:
            ax1.axvline(n_retained + 0.5, color="#475569", linestyle=":", linewidth=1.2, zorder=2)
            ax2.text(
                n_retained + 0.72,
                97,
                f"Retained: {n_retained} factors\n({cum_var_pct[n_retained - 1]:.1f}% cum. var.)",
                fontsize=8.5,
                color="#0F172A",
                va="top",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.8),
            )

        ax1.set_zorder(ax2.get_zorder() + 1)
        ax1.patch.set_visible(False)

        ax1.set_xlabel("Factor / Component Index", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
        ax1.set_ylabel("Eigenvalue", fontsize=11, fontweight="bold", color="#1E40AF", labelpad=8)
        ax2.set_ylabel("Cumulative Variance Explained (%)", fontsize=11, fontweight="bold", color="#4F46E5", labelpad=10)

        ax1.set_xticks(x_vals)
        ax1.set_xlim(0.3, n_comp + 0.7)
        y_max = max(float(np.max(efa.eigenvalues)) * 1.18, 2.0)
        ax1.set_ylim(0, y_max)
        ax2.set_ylim(0, 105)

        ax1.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
        ax1.tick_params(colors="#0F172A", labelsize=9.5)
        ax2.tick_params(colors="#334155", labelsize=9.5)
        ax1.spines["top"].set_visible(False)
        ax2.spines["top"].set_visible(False)
        ax1.spines["left"].set_color("#CBD5E1")
        ax1.spines["bottom"].set_color("#CBD5E1")
        ax2.spines["right"].set_color("#CBD5E1")

        p_str = "p < 0.001" if efa.bartlett_pvalue < 0.001 else f"p = {efa.bartlett_pvalue:.3f}"
        fig.text(
            0.075,
            0.935,
            "EFA Scree Plot & Cumulative Variance Explained",
            fontsize=15.5,
            fontweight="bold",
            color="#0F172A",
        )
        fig.text(
            0.075,
            0.892,
            f"KMO = {efa.kmo_overall:.3f}  |  Bartlett χ² = {efa.bartlett_chi2:,.0f} ({p_str})  |  4-Factor Rotated Var. Explained: {100.0 * sum(efa.variance_explained):.1f}%",
            fontsize=10.5,
            color="#475569",
        )

        handles = [line[0], bars, kaiser_line]
        labels = [h.get_label() for h in handles]
        ax1.legend(
            handles,
            labels,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.10),
            ncol=3,
            frameon=False,
            fontsize=9.5,
        )

        fig.subplots_adjust(left=0.075, right=0.915, top=0.805, bottom=0.115)
        fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
        plt.close(fig)

    def build_loading_heatmap(self, efa: EFAResult, out_path: Path) -> None:
        """Save interactive Plotly Varimax Factor Loading Heatmap."""
        z_mat = efa.loadings.to_numpy()
        cross_set = {c["item"] for c in efa.cross_loading_items}
        y_labels = [f"{idx} [CROSS-LOAD]" if idx in cross_set else idx for idx in efa.loadings.index]
        x_labels = [col.replace("F_", "").replace("_", " ").title() for col in efa.loadings.columns]

        text_mat = [[f"{val:.2f}" for val in row] for row in z_mat]

        fig = go.Figure(
            data=go.Heatmap(
                z=z_mat,
                x=x_labels,
                y=y_labels,
                text=text_mat,
                texttemplate="%{text}",
                textfont={"size": 10},
                colorscale="RdBu",
                zmid=0.0,
                zmin=-0.9,
                zmax=0.9,
                colorbar=dict(title="Varimax<br>Loading"),
                hovertemplate="Item: %{y}<br>Factor: %{x}<br>Loading: %{z:.3f}<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"Rotated Factor-Loading Matrix (Varimax) — {len(cross_set)} Cross-Loading Items Flagged (>0.40)",
            template="plotly_white",
            xaxis=dict(title="Extracted Latent Construct", side="top"),
            yaxis=dict(title="Survey Item", autorange="reversed"),
            height=780,
            margin=dict(l=140, r=60, t=110, b=50),
        )
        fig.write_html(out_path, include_plotlyjs="cdn")

    def build_loading_heatmap_png(self, efa: EFAResult, out_path: Path) -> None:
        """Save crisp 1200x700 static PNG Varimax Factor Loading Heatmap."""
        z_mat = efa.loadings.to_numpy(dtype=float)
        n_rows, n_cols = z_mat.shape
        cross_set = {c["item"] for c in efa.cross_loading_items}
        items = list(efa.loadings.index)
        x_labels = [col.replace("F_", "").replace("_", " ").title() for col in efa.loadings.columns]

        fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
        ax.set_facecolor("#FFFFFF")

        im = ax.imshow(z_mat, cmap="RdBu", vmin=-0.9, vmax=0.9, aspect="auto", interpolation="nearest")

        # Value annotations
        for i in range(n_rows):
            for j in range(n_cols):
                val = z_mat[i, j]
                txt_color = "#FFFFFF" if abs(val) >= 0.52 else "#0F172A"
                weight = "bold" if abs(val) >= self.cross_load_threshold else "normal"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight=weight)

        # Highlight cross-loading rows cleanly
        for i, item in enumerate(items):
            if item in cross_set:
                rect = Rectangle(
                    (-0.495, i - 0.48),
                    n_cols - 0.01,
                    0.96,
                    fill=False,
                    edgecolor="#C2410C",
                    linewidth=1.8,
                    linestyle="--",
                    zorder=5,
                )
                ax.add_patch(rect)

        # Subtle white grid between cells and stronger construct-block dividers
        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False, top=False)
        for div_y in [5.5, 11.5, 17.5]:
            ax.axhline(div_y, color="#0F172A", linewidth=1.2, alpha=0.55)

        ax.set_xticks(np.arange(n_cols))
        ax.set_xticklabels(x_labels, fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.xaxis.tick_top()

        y_labels = [f"{item}  [CROSS]" if item in cross_set else item for item in items]
        ax.set_yticks(np.arange(n_rows))
        ax.set_yticklabels(y_labels, fontsize=8.7, color="#0F172A")
        for tick_label, item in zip(ax.get_yticklabels(), items):
            if item in cross_set:
                tick_label.set_color("#C2410C")
                tick_label.set_fontweight("bold")

        for spine in ax.spines.values():
            spine.set_color("#CBD5E1")
            spine.set_linewidth(0.8)

        cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
        cbar.set_label("Varimax Rotated Loading (λ)", fontsize=10, fontweight="bold", color="#0F172A", labelpad=8)
        cbar.ax.tick_params(labelsize=9, colors="#0F172A")
        cbar.outline.set_edgecolor("#CBD5E1")

        # Legend note for dashed highlight box
        legend_handle = Line2D(
            [0], [0], color="#C2410C", linestyle="--", linewidth=1.8,
            label=f"Cross-loading item (|λ| > {self.cross_load_threshold:.2f} on ≥ 2 factors)"
        )
        ax.legend(
            handles=[legend_handle],
            loc="lower center",
            bbox_to_anchor=(0.5, -0.075),
            frameon=False,
            fontsize=9.3,
        )

        fig.text(
            0.055,
            0.94,
            "Rotated Factor-Loading Matrix (Varimax)",
            fontsize=15.5,
            fontweight="bold",
            color="#0F172A",
        )
        fig.text(
            0.055,
            0.90,
            f"24 Survey Items Across 4 Latent Constructs  |  {len(cross_set)} Cross-Loading Items Flagged  |  Method: {efa.method_used}",
            fontsize=10.2,
            color="#475569",
        )

        fig.subplots_adjust(left=0.145, right=0.895, top=0.825, bottom=0.075)
        fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
        plt.close(fig)

    def run(self, data_dir: Path, outputs_dir: Path) -> dict[str, Any]:
        """Execute complete sanitization, reliability, and EFA workflow."""
        outputs_dir.mkdir(parents=True, exist_ok=True)
        raw_df = pd.read_csv(data_dir / "raw_survey_responses.csv")
        manifest_path = data_dir / "ground_truth_manifest.csv"
        manifest = pd.read_csv(manifest_path) if manifest_path.exists() else None

        clean_df, audit_df = self.flag_anomalies(raw_df)

        # Export cleaned data and audit log
        clean_df.to_csv(outputs_dir / "cleaned_survey_data.csv", index=False)
        audit_df.to_csv(outputs_dir / "anomaly_audit_log.csv", index=False)

        # Compute reliability: RAW (with reverse coding) vs CLEANED
        raw_rev = raw_df[ALL_ITEMS].copy()
        for col in ALL_ITEMS:
            raw_rev[col] = pd.to_numeric(raw_rev[col], errors="coerce")
        for col in REVERSE_CODED_ITEMS:
            raw_rev[col] = 6.0 - raw_rev[col]
        for col in ALL_ITEMS:
            raw_rev[col] = raw_rev[col].fillna(float(raw_rev[col].median()))

        raw_reliability: dict[str, float] = {}
        clean_reliability: dict[str, dict[str, Any]] = {}
        for construct, items in CONSTRUCT_ITEMS.items():
            alpha_raw, _ = cronbach_alpha_and_citc(raw_rev[items])
            alpha_clean, citc_clean = cronbach_alpha_and_citc(clean_df[items])
            raw_reliability[construct] = alpha_raw
            clean_reliability[construct] = {
                "cronbach_alpha": alpha_clean,
                "alpha_gain": round(alpha_clean - alpha_raw, 4),
                "corrected_item_total_corr": citc_clean,
            }

        # Run EFA on cleaned dataset
        efa = run_efa(clean_df[ALL_ITEMS], n_factors=4, cross_load_threshold=self.cross_load_threshold)

        # Evaluate anomaly detection accuracy against manifest if available
        detection_eval: dict[str, float] = {}
        if manifest is not None:
            flagged_ids = set(audit_df["respondent_id"].tolist())
            truth_bad = set(manifest.loc[manifest["ground_truth_status"] != "valid", "respondent_id"].tolist())
            tp = len(flagged_ids & truth_bad)
            fp = len(flagged_ids - truth_bad)
            fn = len(truth_bad - flagged_ids)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            detection_eval = {
                "true_positives": tp,
                "false_positives": fp,
                "false_negatives": fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1_score": round(f1, 4),
            }

        # Visualizations
        self.build_scree_plot(efa, outputs_dir / "efa_scree_plot.html")
        self.build_scree_plot_png(efa, outputs_dir / "efa_scree_plot.png")
        self.build_loading_heatmap(efa, outputs_dir / "factor_loading_heatmap.html")
        self.build_loading_heatmap_png(efa, outputs_dir / "factor_loading_heatmap.png")

        flag_counts = audit_df["primary_flag"].value_counts().to_dict() if not audit_df.empty else {}

        summary: dict[str, Any] = {
            "total_respondents_raw": int(len(raw_df)),
            "respondents_removed": int(len(audit_df)),
            "respondents_retained": int(len(clean_df)),
            "removal_rate_pct": round(100.0 * len(audit_df) / len(raw_df), 2),
            "flag_breakdown": {k: int(v) for k, v in flag_counts.items()},
            "anomaly_detection_eval": detection_eval,
            "reliability_raw_alpha": raw_reliability,
            "reliability_cleaned": clean_reliability,
            "efa_summary": {
                "method_used": efa.method_used,
                "kmo_overall": round(efa.kmo_overall, 4),
                "bartlett_chi2": round(efa.bartlett_chi2, 2),
                "bartlett_pvalue": efa.bartlett_pvalue,
                "eigenvalues_top6": [round(float(x), 3) for x in efa.eigenvalues[:6]],
                "variance_explained_per_factor": [round(x, 4) for x in efa.variance_explained],
                "total_variance_explained_pct": round(100.0 * sum(efa.variance_explained), 2),
                "cross_loading_items": efa.cross_loading_items,
            },
        }

        (outputs_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        md_lines = [
            "# Psychometric Survey Sanitizer — Execution Summary",
            "",
            f"- **Raw Respondents:** {summary['total_respondents_raw']:,}",
            f"- **Low-Quality Respondents Quarantined:** {summary['respondents_removed']:,} ({summary['removal_rate_pct']:.2f}%)",
            f"- **Validated Respondents Retained:** {summary['respondents_retained']:,}",
            f"- **Flag Breakdown:** {json.dumps(summary['flag_breakdown'])}",
        ]
        if detection_eval:
            md_lines.append(
                f"- **Anomaly Detector Accuracy (vs. Injected Ground Truth):** "
                f"Precision = {detection_eval['precision']:.3f}, Recall = {detection_eval['recall']:.3f}, F1 = {detection_eval['f1_score']:.3f}"
            )
        md_lines += [
            "",
            "## Subscale Reliability (Cronbach's Alpha)",
            "",
            "| Construct | Raw α | Cleaned α | Δα Gain |",
            "|---|---:|---:|---:|",
        ]
        for c, stats_c in clean_reliability.items():
            md_lines.append(
                f"| {c.replace('_', ' ').title()} | {raw_reliability[c]:.3f} | "
                f"{stats_c['cronbach_alpha']:.3f} | +{stats_c['alpha_gain']:.3f} |"
            )
        md_lines += [
            "",
            "## Exploratory Factor Analysis (Varimax)",
            "",
            f"- **Method:** `{efa.method_used}`",
            f"- **KMO Sampling Adequacy:** {efa.kmo_overall:.4f}",
            f"- **Bartlett's Test:** χ² = {efa.bartlett_chi2:,.2f}, p = {efa.bartlett_pvalue:.2e}",
            f"- **Total Variance Explained (4 Factors):** {summary['efa_summary']['total_variance_explained_pct']:.2f}%",
            f"- **Cross-Loading Items Flagged (|λ| > {self.cross_load_threshold}):** "
            + ", ".join(x["item"] for x in efa.cross_loading_items),
        ]
        (outputs_dir / "summary_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pipeline = SurveySanitizerPipeline(speed_threshold_sec=45.0, cross_load_threshold=0.40)
    summary = pipeline.run(repo_root / "data", repo_root / "outputs")
    print(json.dumps({
        "removed": summary["respondents_removed"],
        "retained": summary["respondents_retained"],
        "kmo": summary["efa_summary"]["kmo_overall"],
        "cross_loadings": [x["item"] for x in summary["efa_summary"]["cross_loading_items"]],
    }, indent=2))


if __name__ == "__main__":
    main()
