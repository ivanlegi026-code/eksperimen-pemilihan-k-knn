"""Analisis pendukung: nested cross-validation untuk memeriksa optimisme pemilihan k.

Protokol (subbab "Bias Pemilihan Nilai k dan Nested Cross-Validation" pada naskah):
  * Lipatan luar : Stratified 10-fold dengan partisi SAMA seperti evaluasi utama
                   (random_state = seed pengulangan r, r = 0..9).
  * Lipatan dalam: Stratified 5-fold pada data latih lipatan luar (90% data);
                   standardisasi Z-score dihitung ulang di dalam setiap lipatan dalam.
  * Seleksi      : 10 kandidat k yang sama; k dengan rata-rata akurasi lipatan dalam tertinggi;
                   bila seri, dipilih k terkecil.
  * Uji          : model dengan k terpilih dilatih ulang pada seluruh data latih lipatan luar,
                   diuji pada data uji lipatan luar (tidak ikut dalam pemilihan).
  * Realisasi   : seed lipatan dalam = r (realisasi utama, offset 0) dan r+100, r+200, r+300,
                   r+400 -> lima realisasi partisi lipatan dalam (pemeriksaan kepekaan).

Prasyarat: results/accuracy.csv dari knn_experiment.py (untuk k* dan akurasi k=1).

Berkas keluaran (folder results/):
  nested_cv_folds.csv         per lipatan luar: k terpilih dan akurasi (5 realisasi x 100 lipatan)
  nested_cv_results.csv       per dataset x realisasi: akurasi nested, selisih terhadap k*, dst.
  nested_cv_summary.csv       ringkasan per dataset (Tabel 7 dan Tabel 8 naskah)

Jalankan:  python src/nested_cv.py            (semua 5 realisasi; beberapa menit)
           python src/nested_cv.py --offsets 0   (hanya realisasi utama; lebih cepat)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from knn_experiment import DATASETS, K_VALUES, N_SPLITS, RESULTS_DIR, SEEDS, load_dataset, make_model

INNER_SPLITS = 5
INNER_OFFSETS = [0, 100, 200, 300, 400]


def select_k_inner(X_tr, y_tr, inner_seed: int) -> int:
    """Pilih k dengan 5-fold lipatan dalam; seri -> k terkecil."""
    inner = list(StratifiedKFold(INNER_SPLITS, shuffle=True, random_state=inner_seed).split(X_tr, y_tr))
    scores = []
    for k in K_VALUES:
        accs = []
        for itr, ite in inner:
            m = make_model(k).fit(X_tr[itr], y_tr[itr])          # scaler dihitung ulang di sini
            accs.append(np.mean(m.predict(X_tr[ite]) == y_tr[ite]))
        scores.append(round(100.0 * float(np.mean(accs)), 10))  # bulatan 10 desimal -> ties andal
    scores = np.array(scores)
    return K_VALUES[int(np.flatnonzero(scores == scores.max())[0])]  # K_VALUES menaik -> k terkecil


def run_nested(offsets) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        X, y, _ = load_dataset(ds)
        for off in offsets:
            for seed in SEEDS:
                outer = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
                for fold, (tr, te) in enumerate(outer.split(X, y), start=1):
                    k_sel = select_k_inner(X[tr], y[tr], inner_seed=seed + off)
                    m = make_model(k_sel).fit(X[tr], y[tr])
                    acc = 100.0 * float(np.mean(m.predict(X[te]) == y[te]))
                    rows.append(dict(dataset=ds, offset=off, seed=seed, outer_fold=fold,
                                     selected_k=k_sel, n_test=len(te), outer_accuracy=acc))
            print(f"[selesai] {ds} offset={off}", flush=True)
    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame, offsets) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = pd.read_csv(RESULTS_DIR / "accuracy.csv")
    per_real, summ = [], []
    for ds, g in folds.groupby("dataset", sort=False):
        sub = main[main.dataset == ds]
        k_star = int(sub.loc[sub.accuracy_mean.idxmax(), "k"])
        acc_star = float(sub.loc[sub.k == k_star, "accuracy_mean"].iloc[0])
        acc_k1 = float(sub.loc[sub.k == 1, "accuracy_mean"].iloc[0])

        for off, h in g.groupby("offset"):
            acc = h.outer_accuracy.mean()
            vc = h.selected_k.value_counts()
            per_real.append(dict(
                dataset=ds, inner_seed_offset=off, k_star=k_star,
                main_accuracy_k_star=acc_star, nested_accuracy=acc,
                diff_points=acc_star - acc,
                nested_improvement_vs_k1=acc - acc_k1,
                sd_of_10_repeat_means=h.groupby("seed").outer_accuracy.mean().std(ddof=1),
                most_frequent_k=int(vc.index[0]), most_frequent_k_pct=100 * vc.iloc[0] / len(h),
                n_distinct_k_selected=int(vc.size),
                selected_equals_k_star_pct=100 * float((h.selected_k == k_star).mean()),
            ))
    per_real = pd.DataFrame(per_real)

    for ds, r in per_real.groupby("dataset", sort=False):
        pooled = folds[folds.dataset == ds]
        main_r = r[r.inner_seed_offset == 0].iloc[0]
        summ.append(dict(
            dataset=ds, k_star=int(main_r.k_star),
            main_accuracy_k_star=main_r.main_accuracy_k_star,
            nested_accuracy_main=main_r.nested_accuracy,
            diff_main=main_r.diff_points,
            nested_accuracy_min=r.nested_accuracy.min(), nested_accuracy_max=r.nested_accuracy.max(),
            diff_min=r.diff_points.min(), diff_max=r.diff_points.max(),
            improvement_main_eval_vs_k1=main_r.main_accuracy_k_star
                                        - float(pd.read_csv(RESULTS_DIR / "accuracy.csv")
                                                .query("dataset == @ds and k == 1").accuracy_mean.iloc[0]),
            improvement_nested_main=main_r.nested_improvement_vs_k1,
            improvement_nested_min=r.nested_improvement_vs_k1.min(),
            improvement_nested_max=r.nested_improvement_vs_k1.max(),
            most_frequent_k_main=int(main_r.most_frequent_k), most_frequent_k_main_pct=main_r.most_frequent_k_pct,
            n_distinct_k_main=int(main_r.n_distinct_k_selected),
            selected_equals_k_star_main_pct=main_r.selected_equals_k_star_pct,
            selected_equals_k_star_pooled_pct=100 * float((pooled.selected_k == main_r.k_star).mean()),
            sd_of_repeat_means_main=main_r.sd_of_10_repeat_means,
            n_realizations=len(offsets),
        ))
    return per_real, pd.DataFrame(summ)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", type=int, nargs="+", default=INNER_OFFSETS,
                    help="offset seed lipatan dalam (default: 0 100 200 300 400)")
    args = ap.parse_args()

    folds = run_nested(args.offsets)
    folds.to_csv(RESULTS_DIR / "nested_cv_folds.csv", index=False)
    per_real, summ = summarise(folds, args.offsets)
    per_real.to_csv(RESULTS_DIR / "nested_cv_results.csv", index=False, float_format="%.6f")
    summ.to_csv(RESULTS_DIR / "nested_cv_summary.csv", index=False, float_format="%.6f")
    print("Tersimpan: nested_cv_folds.csv, nested_cv_results.csv, nested_cv_summary.csv")


if __name__ == "__main__":
    main()
