"""Analisis statistik evaluasi utama: Friedman, Kendall's W, Wilcoxon + Bonferroni.

Membaca  : results/accuracy_per_fold.csv   (keluaran knn_experiment.py)
Menulis  : results/friedman_results.csv    (Tabel 4 naskah, + eta kuadrat)
           results/wilcoxon_results.csv    (Tabel 5 naskah)
           results/average_ranks.csv       (peringkat rata-rata per lipatan, Gambar 4 naskah)
           results/shapiro_wilk.csv        (uji normalitas akurasi per lipatan)
           results/anova_tukey_exploratory.csv  (ANOVA satu arah + Tukey HSD; HANYA eksploratif)

Unit analisis (lihat subbab "Unit Analisis dan Struktur Data Statistik" pada naskah):
  satuan observasi = 1 lipatan; satuan analisis untuk Friedman/Wilcoxon = rata-rata 10 lipatan
  per pengulangan (seed). Matriks uji berukuran 10 blok (seed) x 10 perlakuan (k).

Jalankan:  python src/statistical_analysis.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

from knn_experiment import K_VALUES, RESULTS_DIR

ALPHA_FAMILY = 0.05
N_COMPARISONS = len(K_VALUES) - 1            # k terbaik vs 9 nilai k lain
ALPHA_BONF = ALPHA_FAMILY / N_COMPARISONS    # 0,05/9 = 0,00556


def repeat_mean_matrix(g: pd.DataFrame) -> pd.DataFrame:
    """Matriks 10 blok (seed) x 10 perlakuan (k): rata-rata 10 lipatan per seed (Persamaan 3)."""
    M = g.pivot_table(index="seed", columns="k", values="accuracy", aggfunc="mean")[K_VALUES]
    # Pembulatan 10 desimal sebelum uji peringkat (Friedman DAN Wilcoxon): derau floating-point
    # ~1e-14 pada rata-rata 10 lipatan dapat memecah nilai yang secara eksak sama (ties).
    return M.round(10)


def friedman_uncorrected(M: np.ndarray) -> float:
    """Statistik Friedman tanpa koreksi nilai kembar (Persamaan 4), untuk perbandingan."""
    n, t = M.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, M)
    R = ranks.sum(axis=0)
    return 12.0 / (n * t * (t + 1)) * np.sum(R**2) - 3 * n * (t + 1)


def eta_squared(g: pd.DataFrame) -> float:
    """Persamaan (6): SS_between / SS_total atas 100 nilai lipatan per k (eksploratif)."""
    grand = g["accuracy"].mean()
    ss_total = ((g["accuracy"] - grand) ** 2).sum()
    ss_between = sum(len(x) * (x["accuracy"].mean() - grand) ** 2 for _, x in g.groupby("k"))
    return ss_between / ss_total


def anova_and_tukey(ds: str, g: pd.DataFrame) -> list[dict]:
    """ANOVA satu arah + Tukey HSD atas 100 nilai lipatan per k.

    PERINGATAN (lihat subbab "ANOVA dan Tukey HSD sebagai Analisis Eksploratif" pada naskah):
    lipatan dan pengulangan memakai data yang sama sehingga asumsi independensi TIDAK terpenuhi;
    nilai F, p, dan keputusan Tukey tidak boleh dipakai sebagai dasar inferensi. Naskah hanya
    melaporkan eta kuadrat. Simpulan inferensial bertumpu pada Friedman dan Wilcoxon.
    """
    groups = [g.loc[g.k == k, "accuracy"].to_numpy() for k in K_VALUES]
    F, p = stats.f_oneway(*groups)
    rows = [dict(dataset=ds, analysis="anova", group1="", group2="", statistic=F, p_value=p,
                 eta_squared=eta_squared(g), meandiff=np.nan, reject_h0=np.nan,
                 note="eksploratif; independensi tidak terpenuhi")]
    tk = pairwise_tukeyhsd(g["accuracy"].to_numpy(), g["k"].to_numpy(), alpha=0.05)
    for r in tk.summary().data[1:]:
        rows.append(dict(dataset=ds, analysis="tukey_hsd", group1=r[0], group2=r[1], statistic=np.nan,
                         p_value=r[3], eta_squared=np.nan, meandiff=r[2], reject_h0=bool(r[6]),
                         note="eksploratif; tidak dipakai untuk keputusan"))
    return rows


def main() -> None:
    df = pd.read_csv(RESULTS_DIR / "accuracy_per_fold.csv")
    anova_rows = []
    fried_rows, wil_rows, rank_rows, sw_rows = [], [], [], []

    for ds, g in df.groupby("dataset", sort=False):
        M = repeat_mean_matrix(g)
        n_blocks, n_treat = M.shape

        # k terbaik = rata-rata tertinggi dari 100 nilai lipatan (data yang sama dengan pengujian)
        mean_by_k = g.groupby("k")["accuracy"].mean()
        best_k = int(mean_by_k.idxmax())

        # ---- Friedman (scipy: terkoreksi untuk nilai kembar) + Kendall's W (Persamaan 5) ----
        chi2, p = stats.friedmanchisquare(*[M[k].to_numpy() for k in K_VALUES])
        W = chi2 / (n_blocks * (n_treat - 1))
        fried_rows.append(dict(
            dataset=ds, best_k=best_k, best_k_accuracy=mean_by_k[best_k],
            n_blocks=n_blocks, n_treatments=n_treat, df=n_treat - 1,
            chi2_corrected=chi2, p_value=p, kendall_w=W,
            chi2_uncorrected=friedman_uncorrected(M.to_numpy()),
            eta_squared=eta_squared(g),
        ))

        # ---- Wilcoxon signed-rank dua sisi: k terbaik vs 9 nilai k lain ----
        best_vec = M[best_k].round(10).to_numpy()          # bulatkan 10 desimal (derau floating-point)
        for k in K_VALUES:
            if k == best_k:
                continue
            other = M[k].round(10).to_numpy()
            diff = best_vec - other
            n_eff = int(np.count_nonzero(diff))
            res = stats.wilcoxon(best_vec, other, zero_method="wilcox",
                                 alternative="two-sided", method="auto")
            res_approx = stats.wilcoxon(best_vec, other, zero_method="wilcox",
                                        alternative="two-sided", method="approx")
            p_raw = float(res.pvalue)
            p_corr = min(1.0, N_COMPARISONS * p_raw)
            # p minimum yang mungkin pada n efektif tersebut (uji dua sisi eksak): 2 / 2^n
            p_min = 2.0 / (2 ** n_eff) if n_eff > 0 else 1.0
            wil_rows.append(dict(
                dataset=ds, best_k=best_k, k_vs=k, n_effective=n_eff,
                statistic_W=float(res.statistic), p_raw=p_raw, p_bonferroni=p_corr,
                alpha_bonferroni=ALPHA_BONF,
                significant=bool(p_raw < ALPHA_BONF),
                p_min_possible=p_min,
                cannot_be_significant=bool(p_min >= ALPHA_BONF),   # tanda † pada Tabel 5
                p_raw_normal_approx=float(res_approx.pvalue),
                decision_changes_under_approx=bool((p_raw < ALPHA_BONF) != (res_approx.pvalue < ALPHA_BONF)),
                mean_diff_points=float(np.mean(diff)),
            ))

        # ---- Peringkat rata-rata per lipatan (1 = terbaik), rata-rata atas 100 lipatan ----
        wide = g.pivot_table(index=["seed", "fold"], columns="k", values="accuracy")[K_VALUES]
        ranks = wide.apply(lambda r: stats.rankdata(-r.round(10).to_numpy()), axis=1, result_type="expand")
        ranks.columns = K_VALUES
        for k in K_VALUES:
            rank_rows.append(dict(dataset=ds, k=k, mean_rank=ranks[k].mean()))

        anova_rows += anova_and_tukey(ds, g)

        # ---- Shapiro-Wilk per k (100 nilai lipatan) ----
        for k in K_VALUES:
            vals = g.loc[g.k == k, "accuracy"].to_numpy()
            sw = stats.shapiro(vals)
            sw_rows.append(dict(dataset=ds, k=k, n=len(vals), shapiro_W=sw.statistic, p_value=sw.pvalue))

    ranks_df = pd.DataFrame(rank_rows)
    agg = ranks_df.groupby("k", as_index=False)["mean_rank"].mean().assign(dataset="Rata-rata tiga dataset")
    ranks_df = pd.concat([ranks_df, agg[["dataset", "k", "mean_rank"]]], ignore_index=True)

    pd.DataFrame(fried_rows).to_csv(RESULTS_DIR / "friedman_results.csv", index=False, float_format="%.10g")
    pd.DataFrame(wil_rows).to_csv(RESULTS_DIR / "wilcoxon_results.csv", index=False, float_format="%.10g")
    ranks_df.to_csv(RESULTS_DIR / "average_ranks.csv", index=False, float_format="%.6f")
    pd.DataFrame(sw_rows).to_csv(RESULTS_DIR / "shapiro_wilk.csv", index=False, float_format="%.10g")
    pd.DataFrame(anova_rows).to_csv(RESULTS_DIR / "anova_tukey_exploratory.csv", index=False, float_format="%.10g")
    print("Tersimpan: friedman_results.csv, wilcoxon_results.csv, average_ranks.csv, "
          "shapiro_wilk.csv, anova_tukey_exploratory.csv")


if __name__ == "__main__":
    main()
