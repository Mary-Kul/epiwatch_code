import logging
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.stats.multitest as multitest

logger = logging.getLogger(__name__)


def dersimonian_laird_meta(
    betas: np.ndarray, ses: np.ndarray
) -> Tuple[float, float, float, float, float, float]:
    """
    DerSimonian-Laird inverse-variance random-effects meta-analysis.
    Returns:
        (beta_re, se_re, z_score, p_value, tau2, Q)
    """
    betas = np.asarray(betas, dtype=np.float64)
    ses = np.asarray(ses, dtype=np.float64)

    valid_mask = np.isfinite(betas) & np.isfinite(ses) & (ses > 1e-12)
    betas = betas[valid_mask]
    ses = ses[valid_mask]

    K = len(betas)
    if K == 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    if K == 1:
        z = betas[0] / ses[0]
        p = 2.0 * stats.norm.sf(abs(z))
        return float(betas[0]), float(ses[0]), float(z), float(p), 0.0, 0.0

    vars_k = ses**2
    weights_fe = 1.0 / vars_k
    sum_w_fe = np.sum(weights_fe)
    beta_fe = np.sum(weights_fe * betas) / sum_w_fe

    Q = np.sum(weights_fe * (betas - beta_fe) ** 2)
    df = K - 1

    c = sum_w_fe - (np.sum(weights_fe**2) / sum_w_fe)
    if c > 0:
        tau2 = max(0.0, (Q - df) / c)
    else:
        tau2 = 0.0

    weights_re = 1.0 / (vars_k + tau2)
    sum_w_re = np.sum(weights_re)
    beta_re = np.sum(weights_re * betas) / sum_w_re
    se_re = np.sqrt(1.0 / sum_w_re)

    z = beta_re / se_re
    p_val = 2.0 * stats.norm.sf(abs(z))

    return float(beta_re), float(se_re), float(z), float(p_val), float(tau2), float(Q)


def analyze_hc_age_cpgs(
    attributions: np.ndarray,
    ages: np.ndarray,
    dataset_ids: Optional[np.ndarray] = None,
    cpg_names: Optional[List[str]] = None,
    cov_type: str = "HC1",
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Performs per-CpG linear regression of attributions vs Age in Healthy Controls.
    Supports global OLS + DerSimonian-Laird meta-analysis across DatasetIDs.
    """
    S, N = attributions.shape
    if cpg_names is None:
        cpg_names = [f"CpG_{i}" for i in range(N)]

    ages = np.asarray(ages, dtype=np.float64)

    # 1. Global OLS
    X_global = sm.add_constant(ages)
    betas_global = np.zeros(N, dtype=np.float64)
    ses_global = np.zeros(N, dtype=np.float64)
    pvals_global = np.ones(N, dtype=np.float64)
    r2_global = np.zeros(N, dtype=np.float64)

    for i in range(N):
        y = attributions[:, i]
        try:
            model = sm.OLS(y, X_global).fit(cov_type=cov_type)
            betas_global[i] = model.params[1]
            ses_global[i] = model.bse[1]
            pvals_global[i] = model.pvalues[1]
            r2_global[i] = model.rsquared
        except Exception:
            betas_global[i] = np.nan
            ses_global[i] = np.nan
            pvals_global[i] = 1.0

    # Pearson & Spearman correlations
    pearson_r = np.zeros(N, dtype=np.float64)
    spearman_r = np.zeros(N, dtype=np.float64)
    for i in range(N):
        r_p, _ = stats.pearsonr(ages, attributions[:, i])
        r_s, _ = stats.spearmanr(ages, attributions[:, i])
        pearson_r[i] = r_p if np.isfinite(r_p) else 0.0
        spearman_r[i] = r_s if np.isfinite(r_s) else 0.0

    # 2. Meta-analysis across DatasetIDs if provided
    betas_meta = np.full(N, np.nan, dtype=np.float64)
    ses_meta = np.full(N, np.nan, dtype=np.float64)
    pvals_meta = np.ones(N, dtype=np.float64)
    tau2_meta = np.zeros(N, dtype=np.float64)
    n_studies = np.zeros(N, dtype=np.int32)

    if dataset_ids is not None:
        dataset_ids = np.asarray(dataset_ids)
        unique_ds, ds_counts = np.unique(dataset_ids, return_counts=True)
        valid_ds = unique_ds[ds_counts >= 8]  # Require at least 8 samples per study

        if len(valid_ds) > 1:
            # Per-dataset OLS fit
            ds_models = {}
            for ds in valid_ds:
                mask = dataset_ids == ds
                sub_ages = ages[mask]
                X_ds = sm.add_constant(sub_ages)
                sub_attr = attributions[mask]

                ds_betas = np.zeros(N)
                ds_ses = np.zeros(N)
                for i in range(N):
                    try:
                        res = sm.OLS(sub_attr[:, i], X_ds).fit(cov_type=cov_type)
                        ds_betas[i] = res.params[1]
                        ds_ses[i] = res.bse[1]
                    except Exception:
                        ds_betas[i] = np.nan
                        ds_ses[i] = np.nan
                ds_models[ds] = (ds_betas, ds_ses)

            for i in range(N):
                c_betas = [ds_models[ds][0][i] for ds in valid_ds]
                c_ses = [ds_models[ds][1][i] for ds in valid_ds]
                b_re, se_re, z, p, tau2, Q = dersimonian_laird_meta(c_betas, c_ses)
                betas_meta[i] = b_re
                ses_meta[i] = se_re
                pvals_meta[i] = p if np.isfinite(p) else 1.0
                tau2_meta[i] = tau2
                n_studies[i] = len([b for b in c_betas if np.isfinite(b)])

    # 3. FDR BH correction
    _, fdr_global, _, _ = multitest.multipletests(np.where(np.isnan(pvals_global), 1.0, pvals_global), method="fdr_bh")
    _, fdr_meta, _, _ = multitest.multipletests(np.where(np.isnan(pvals_meta), 1.0, pvals_meta), method="fdr_bh")

    df = pd.DataFrame({
        "cpg_site": cpg_names,
        "mean_abs_attribution": np.mean(np.abs(attributions), axis=0),
        "beta_age": betas_global,
        "se_age": ses_global,
        "p_value": pvals_global,
        "fdr_bh": fdr_global,
        "r2": r2_global,
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
        "beta_meta": betas_meta,
        "se_meta": ses_meta,
        "p_meta": pvals_meta,
        "fdr_meta": fdr_meta,
        "n_studies": n_studies,
        "tau2": tau2_meta,
    })

    return df.sort_values(by="fdr_bh", ascending=True).reset_index(drop=True)


def analyze_disease_differential_cpgs(
    attributions: np.ndarray,
    diseases: np.ndarray,
    ages: Optional[np.ndarray] = None,
    dataset_ids: Optional[np.ndarray] = None,
    cpg_names: Optional[List[str]] = None,
    cov_type: str = "HC1",
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Performs differential attribution testing for Disease (1) vs Control (0), adjusting for Age.
    """
    S, N = attributions.shape
    if cpg_names is None:
        cpg_names = [f"CpG_{i}" for i in range(N)]

    diseases = np.asarray(diseases, dtype=np.float64)

    if ages is not None:
        ages = np.asarray(ages, dtype=np.float64)
        X_global = np.column_stack([np.ones(S), diseases, ages])
    else:
        X_global = sm.add_constant(diseases)

    betas_disease = np.zeros(N, dtype=np.float64)
    ses_disease = np.zeros(N, dtype=np.float64)
    pvals_disease = np.ones(N, dtype=np.float64)

    for i in range(N):
        y = attributions[:, i]
        try:
            model = sm.OLS(y, X_global).fit(cov_type=cov_type)
            betas_disease[i] = model.params[1]
            ses_disease[i] = model.bse[1]
            pvals_disease[i] = model.pvalues[1]
        except Exception:
            betas_disease[i] = np.nan
            ses_disease[i] = np.nan
            pvals_disease[i] = 1.0

    # DSL Meta-analysis across DatasetIDs if provided
    betas_meta = np.full(N, np.nan, dtype=np.float64)
    ses_meta = np.full(N, np.nan, dtype=np.float64)
    pvals_meta = np.ones(N, dtype=np.float64)
    n_studies = np.zeros(N, dtype=np.int32)

    if dataset_ids is not None:
        dataset_ids = np.asarray(dataset_ids)
        unique_ds, ds_counts = np.unique(dataset_ids, return_counts=True)
        valid_ds = []
        for ds in unique_ds:
            mask = dataset_ids == ds
            d_sub = diseases[mask]
            if len(d_sub) >= 8 and len(np.unique(d_sub)) > 1:
                valid_ds.append(ds)

        if len(valid_ds) > 0:
            ds_models = {}
            for ds in valid_ds:
                mask = dataset_ids == ds
                sub_d = diseases[mask]
                sub_attr = attributions[mask]

                if ages is not None:
                    X_ds = np.column_stack([np.ones(len(sub_d)), sub_d, ages[mask]])
                else:
                    X_ds = sm.add_constant(sub_d)

                ds_b = np.zeros(N)
                ds_s = np.zeros(N)
                for i in range(N):
                    try:
                        res = sm.OLS(sub_attr[:, i], X_ds).fit(cov_type=cov_type)
                        ds_b[i] = res.params[1]
                        ds_s[i] = res.bse[1]
                    except Exception:
                        ds_b[i] = np.nan
                        ds_s[i] = np.nan
                ds_models[ds] = (ds_b, ds_s)

            for i in range(N):
                c_betas = [ds_models[ds][0][i] for ds in valid_ds]
                c_ses = [ds_models[ds][1][i] for ds in valid_ds]
                b_re, se_re, z, p, tau2, Q = dersimonian_laird_meta(c_betas, c_ses)
                betas_meta[i] = b_re
                ses_meta[i] = se_re
                pvals_meta[i] = p if np.isfinite(p) else 1.0
                n_studies[i] = len([b for b in c_betas if np.isfinite(b)])

    # BH-FDR correction
    _, fdr_global, _, _ = multitest.multipletests(np.where(np.isnan(pvals_disease), 1.0, pvals_disease), method="fdr_bh")
    _, fdr_meta, _, _ = multitest.multipletests(np.where(np.isnan(pvals_meta), 1.0, pvals_meta), method="fdr_bh")

    df = pd.DataFrame({
        "cpg_site": cpg_names,
        "mean_abs_attribution": np.mean(np.abs(attributions), axis=0),
        "beta_disease": betas_disease,
        "se_disease": ses_disease,
        "p_value": pvals_disease,
        "fdr_bh": fdr_global,
        "beta_meta": betas_meta,
        "se_meta": ses_meta,
        "p_meta": pvals_meta,
        "fdr_meta": fdr_meta,
        "n_studies": n_studies,
    })

    return df.sort_values(by="fdr_bh", ascending=True).reset_index(drop=True)


def analyze_age_bin_importance(
    attributions: np.ndarray,
    ages: np.ndarray,
    cpg_names: Optional[List[str]] = None,
    min_n: int = 8,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, int]]:
    """
    Per age-bin ranking of CpGs by mean |IG attribution|.
    Bins: <18, 18-45, 45-75, 75+.
    """
    from src.gnn.interpretability.artifacts import AGE_BIN_EDGES, assign_age_bin

    attributions = np.asarray(attributions, dtype=np.float64)
    ages = np.asarray(ages, dtype=np.float64)
    _, N = attributions.shape
    if cpg_names is None:
        cpg_names = [f"CpG_{i}" for i in range(N)]

    labels = assign_age_bin(ages)
    bin_tables: Dict[str, pd.DataFrame] = {}
    bin_counts: Dict[str, int] = {}

    for bin_name, _, _ in AGE_BIN_EDGES:
        mask = labels == bin_name
        n = int(mask.sum())
        bin_counts[bin_name] = n
        if n < min_n:
            bin_tables[bin_name] = pd.DataFrame(
                columns=["cpg_site", "mean_abs_attribution", "mean_attribution", "n_samples"]
            )
            continue
        attr = attributions[mask]
        df = pd.DataFrame(
            {
                "cpg_site": cpg_names,
                "mean_abs_attribution": np.mean(np.abs(attr), axis=0),
                "mean_attribution": np.mean(attr, axis=0),
                "n_samples": n,
            }
        ).sort_values("mean_abs_attribution", ascending=False).reset_index(drop=True)
        bin_tables[bin_name] = df

    return bin_tables, bin_counts
