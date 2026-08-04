import numpy as np
import pytest

from src.gnn.interpretability.statistics import (
    analyze_disease_differential_cpgs,
    analyze_hc_age_cpgs,
    dersimonian_laird_meta,
)


def test_dersimonian_laird_meta():
    # Case with identical studies
    betas = np.array([0.5, 0.5, 0.5])
    ses = np.array([0.1, 0.1, 0.1])
    b_re, se_re, z, p, tau2, Q = dersimonian_laird_meta(betas, ses)

    assert np.isclose(b_re, 0.5, atol=1e-4)
    assert np.isclose(se_re, 0.1 / np.sqrt(3), atol=1e-3)
    assert p < 0.001
    assert np.isclose(tau2, 0.0, atol=1e-4)


def test_analyze_hc_age_cpgs():
    np.random.seed(42)
    S, N = 50, 5
    ages = np.linspace(20, 80, S)

    # CpG 0: strongly positively correlated with age
    # CpG 1: noise
    attr = np.random.randn(S, N) * 0.1
    attr[:, 0] += 0.05 * ages

    df_stats = analyze_hc_age_cpgs(attr, ages, cpg_names=[f"CpG_{i}" for i in range(N)])

    assert len(df_stats) == N
    # CpG_0 should be ranked first with small FDR
    top_cpg = df_stats.iloc[0]["cpg_site"]
    assert top_cpg == "CpG_0"
    assert df_stats.iloc[0]["fdr_bh"] < 0.05
    assert df_stats.iloc[0]["beta_age"] > 0


def test_analyze_disease_differential_cpgs():
    np.random.seed(42)
    S, N = 40, 5
    diseases = np.array([0] * 20 + [1] * 20)
    ages = np.random.uniform(20, 70, S)

    attr = np.random.randn(S, N) * 0.1
    # CpG 1: increased attribution in disease
    attr[:, 1] += 0.5 * diseases

    df_stats = analyze_disease_differential_cpgs(attr, diseases, ages=ages, cpg_names=[f"CpG_{i}" for i in range(N)])

    assert len(df_stats) == N
    top_cpg = df_stats.iloc[0]["cpg_site"]
    assert top_cpg == "CpG_1"
    assert df_stats.iloc[0]["fdr_bh"] < 0.05
    assert df_stats.iloc[0]["beta_disease"] > 0
