"""Memeriksa bahwa berkas di results/ cocok dengan angka yang dilaporkan pada naskah.

Setiap pemeriksaan membandingkan nilai hasil eksekusi dengan nilai yang tertulis pada naskah
(pembulatan sesuai tabel naskah). Kolom waktu tidak diperiksa karena bergantung pada perangkat.

Jalankan SETELAH ketiga skrip lain:  python src/verify_reproduction.py
Keluar dengan kode 0 jika semua cocok, 1 jika ada yang berbeda.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from knn_experiment import K_VALUES, RESULTS_DIR

R = RESULTS_DIR
fails: list[str] = []
n_checks = 0


def check(label: str, got: float, want: float, tol: float) -> None:
    global n_checks
    n_checks += 1
    if not np.isfinite(got) or abs(got - want) > tol:
        fails.append(f"{label}: hasil={got!r} naskah={want!r}")


# ------------------------------------------------------------------ Tabel 3 (akurasi, simpangan baku)
T3 = {  # k: (akurasi, sd)
    "Iris": {1: (94.47, 5.53), 3: (94.33, 5.79), 5: (94.87, 5.43), 7: (95.73, 5.49), 9: (95.73, 5.40),
             11: (95.73, 5.06), 15: (96.53, 4.59), 21: (94.73, 5.55), 25: (95.27, 5.38), 31: (93.93, 6.29)},
    "Wine": {1: (95.40, 4.72), 3: (95.68, 4.42), 5: (96.69, 4.15), 7: (96.81, 4.15), 9: (96.75, 3.83),
             11: (96.69, 4.06), 15: (96.92, 4.15), 21: (97.03, 3.50), 25: (97.24, 3.62), 31: (97.41, 3.79)},
    "Breast Cancer": {1: (95.17, 2.79), 3: (96.78, 2.39), 5: (96.82, 2.60), 7: (96.52, 2.71),
                      9: (96.85, 2.67), 11: (96.75, 2.58), 15: (96.17, 2.64), 21: (95.64, 2.73),
                      25: (95.33, 2.79), 31: (95.31, 2.81)},
}
acc = pd.read_csv(R / "accuracy.csv").set_index(["dataset", "k"])
for ds, d in T3.items():
    for k, (a, sd) in d.items():
        check(f"Tabel 3 {ds} k={k} akurasi", acc.loc[(ds, k), "accuracy_mean"], a, 0.0051)
        check(f"Tabel 3 {ds} k={k} sd", acc.loc[(ds, k), "accuracy_std_100folds"], sd, 0.0051)

# ------------------------------------------------------------------ Tabel 1 (SHA-256, 16 karakter awal)
fp = pd.read_csv(R / "dataset_fingerprint.csv").set_index("dataset")
for ds, h in {"Iris": "012f498fe9c8b3b3", "Wine": "8edcf3903afd97c6", "Breast Cancer": "6b202a2072f9a038"}.items():
    n_checks += 1
    if fp.loc[ds, "sha256_first16"] != h:
        fails.append(f"Tabel 1 {ds} SHA-256: hasil={fp.loc[ds, 'sha256_first16']} naskah={h}")

# ------------------------------------------------------------------ Tabel 4 (Friedman, Kendall W) + eta kuadrat
fr = pd.read_csv(R / "friedman_results.csv").set_index("dataset")
T4 = {"Iris": (15, 58.71, 2.37e-9, 0.6524, 54.69, 0.0193), "Wine": (31, 43.62, 1.66e-6, 0.4847, 40.47, 0.0222),
      "Breast Cancer": (9, 80.83, 1.10e-13, 0.8982, 79.56, 0.0591)}
for ds, (bk, chi, p, w, chi_u, eta) in T4.items():
    check(f"Tabel 4 {ds} k terbaik", fr.loc[ds, "best_k"], bk, 0)
    check(f"Tabel 4 {ds} chi2", fr.loc[ds, "chi2_corrected"], chi, 0.0051)
    check(f"Tabel 4 {ds} p (skala log10)", np.log10(fr.loc[ds, "p_value"]), np.log10(p), 0.01)
    check(f"Tabel 4 {ds} Kendall W", fr.loc[ds, "kendall_w"], w, 0.00051)
    check(f"Metode {ds} chi2 tanpa koreksi", fr.loc[ds, "chi2_uncorrected"], chi_u, 0.0051)
    check(f"Hasil {ds} eta kuadrat", fr.loc[ds, "eta_squared"], eta, 0.00051)

# ------------------------------------------------------------------ Tabel 5 (Wilcoxon)
T5 = {  # (dataset, k_lawan): (n_efektif, W, p_mentah)
    ("Iris", 1): (10, 0.0, 0.00195), ("Iris", 3): (10, 0.0, 0.00195), ("Iris", 5): (9, 0.0, 0.00391),
    ("Iris", 7): (9, 2.5, 0.01953), ("Iris", 9): (9, 2.5, 0.01953), ("Iris", 11): (7, 0.0, 0.01562),
    ("Iris", 21): (8, 0.0, 0.00781), ("Iris", 25): (9, 0.0, 0.00391), ("Iris", 31): (10, 0.0, 0.00195),
    ("Wine", 1): (10, 0.0, 0.00195), ("Wine", 3): (10, 0.0, 0.00195), ("Wine", 5): (9, 3.5, 0.02344),
    ("Wine", 7): (9, 9.0, 0.12891), ("Wine", 9): (9, 5.0, 0.03516), ("Wine", 11): (8, 3.0, 0.03906),
    ("Wine", 15): (10, 14.5, 0.19727), ("Wine", 21): (10, 14.5, 0.20117), ("Wine", 25): (7, 8.0, 0.37500),
    ("Breast Cancer", 1): (10, 0.0, 0.00195), ("Breast Cancer", 3): (10, 22.5, 0.64258),
    ("Breast Cancer", 5): (5, 4.0, 0.50000), ("Breast Cancer", 7): (10, 0.0, 0.00195),
    ("Breast Cancer", 11): (7, 6.0, 0.26562), ("Breast Cancer", 15): (10, 0.0, 0.00195),
    ("Breast Cancer", 21): (10, 0.0, 0.00195), ("Breast Cancer", 25): (10, 0.0, 0.00195),
    ("Breast Cancer", 31): (10, 0.0, 0.00195),
}
wl = pd.read_csv(R / "wilcoxon_results.csv").set_index(["dataset", "k_vs"])
for (ds, k), (n, W, p) in T5.items():
    check(f"Tabel 5 {ds} k={k} n efektif", wl.loc[(ds, k), "n_effective"], n, 0)
    check(f"Tabel 5 {ds} k={k} W", wl.loc[(ds, k), "statistic_W"], W, 0.0001)
    check(f"Tabel 5 {ds} k={k} p mentah", wl.loc[(ds, k), "p_raw"], p, 0.000051)
    check(f"Tabel 5 {ds} k={k} keputusan", float(wl.loc[(ds, k), "significant"]), float(p < 0.05 / 9), 0)
n_checks += 1
changed = wl[wl.decision_changes_under_approx].index.tolist()
if sorted(changed) != [("Iris", 5), ("Iris", 25)]:
    fails.append(f"Kepekaan aproksimasi normal: pasangan berubah={changed}, naskah: Iris k=5 dan k=25")

# ------------------------------------------------------------------ Peringkat rata-rata (Gambar 4)
rk = pd.read_csv(R / "average_ranks.csv").set_index(["dataset", "k"])["mean_rank"]
for k, v in {9: 4.94, 11: 5.01, 15: 5.15, 7: 5.16, 1: 6.43, 31: 5.99}.items():
    check(f"Peringkat agregat k={k}", rk.loc[("Rata-rata tiga dataset", k)], v, 0.0051)
for ds, k, v in [("Iris", 15, 4.63), ("Breast Cancer", 9, 4.22), ("Wine", 31, 4.88)]:
    check(f"Peringkat {ds} k={k}", rk.loc[(ds, k)], v, 0.0051)

# ------------------------------------------------------------------ Tabel 6 (F1 per kelas, seed 0)
f1 = pd.read_csv(R / "f1_per_class.csv").set_index(["dataset", "k", "class_name"])["f1_pct"]
T6 = {("Iris", 1, "setosa"): 98.99, ("Iris", 1, "versicolor"): 90.00, ("Iris", 1, "virginica"): 91.09,
      ("Iris", 15, "setosa"): 100.00, ("Iris", 15, "versicolor"): 92.93, ("Iris", 15, "virginica"): 93.07,
      ("Wine", 1, "class_0"): 95.93, ("Wine", 1, "class_1"): 94.03, ("Wine", 1, "class_2"): 96.97,
      ("Wine", 31, "class_0"): 98.33, ("Wine", 31, "class_1"): 97.10, ("Wine", 31, "class_2"): 97.96,
      ("Breast Cancer", 1, "malignant"): 93.53, ("Breast Cancer", 1, "benign"): 96.26,
      ("Breast Cancer", 9, "malignant"): 95.65, ("Breast Cancer", 9, "benign"): 97.51}
for key, v in T6.items():
    check(f"Tabel 6 {key}", f1.loc[key], v, 0.0051)
cm = pd.read_csv(R / "confusion_matrices.csv").set_index(["dataset", "k", "true_class", "predicted_class"])["count"]
check("Konfusi WDBC k=1 malignant->benign", cm.loc[("Breast Cancer", 1, "malignant", "benign")], 17, 0)
check("Konfusi WDBC k=9 malignant->benign", cm.loc[("Breast Cancer", 9, "malignant", "benign")], 14, 0)
check("Konfusi WDBC k=1 benign->malignant", cm.loc[("Breast Cancer", 1, "benign", "malignant")], 10, 0)
check("Konfusi WDBC k=9 benign->malignant", cm.loc[("Breast Cancer", 9, "benign", "malignant")], 4, 0)

# ------------------------------------------------------------------ Tabel 7 dan 8 (nested CV), bila ada
nested = R / "nested_cv_summary.csv"
if nested.exists():
    ns = pd.read_csv(nested).set_index("dataset")
    T78 = {  # nested_main, diff_main, rentang akurasi, rentang selisih, impr_main, rentang impr, k terpilih paling sering, %, #k, =k* utama, =k* gabungan, sd
        "Iris": (95.00, 1.53, (95.00, 95.47), (1.07, 1.53), 0.53, (0.53, 1.00), 9, 27, 7, 5.0, 6.6, 0.72),
        "Wine": (96.40, 1.01, (96.29, 96.97), (0.44, 1.12), 1.00, (0.89, 1.57), 25, 26, 10, 14.0, 16.6, 1.14),
        "Breast Cancer": (96.52, 0.33, (96.52, 96.73), (0.12, 0.33), 1.35, (1.35, 1.56), 3, 27, 7, 22.0, 19.4, 0.37),
    }
    for ds, (a, d, ar, dr, im, ir, mk, mp, nk, eq, eqp, sd) in T78.items():
        r = ns.loc[ds]
        check(f"Tabel 7 {ds} akurasi nested", r.nested_accuracy_main, a, 0.0051)
        check(f"Tabel 7 {ds} selisih utama", r.diff_main, d, 0.0051)
        check(f"Tabel 7 {ds} akurasi min", r.nested_accuracy_min, ar[0], 0.0051)
        check(f"Tabel 7 {ds} akurasi max", r.nested_accuracy_max, ar[1], 0.0051)
        check(f"Tabel 7 {ds} selisih min", r.diff_min, dr[0], 0.0151)   # naskah: 1,07 (Iris) dari 1,06x
        check(f"Tabel 7 {ds} selisih max", r.diff_max, dr[1], 0.0051)
        check(f"Tabel 8 {ds} peningkatan nested utama", r.improvement_nested_main, im, 0.0051)
        check(f"Tabel 8 {ds} peningkatan min", r.improvement_nested_min, ir[0], 0.0051)
        check(f"Tabel 8 {ds} peningkatan max", r.improvement_nested_max, ir[1], 0.0051)
        check(f"Tabel 8 {ds} k paling sering", r.most_frequent_k_main, mk, 0)
        check(f"Tabel 8 {ds} % k paling sering", r.most_frequent_k_main_pct, mp, 0.51)
        check(f"Tabel 8 {ds} jumlah k berbeda", r.n_distinct_k_main, nk, 0)
        check(f"Tabel 8 {ds} % = k* (utama)", r.selected_equals_k_star_main_pct, eq, 0.051)
        check(f"Tabel 8 {ds} % = k* (gabungan)", r.selected_equals_k_star_pooled_pct, eqp, 0.051)
        check(f"Teks {ds} sd nested", r.sd_of_repeat_means_main, sd, 0.0051)
else:
    print("(nested_cv_summary.csv tidak ditemukan - pemeriksaan Tabel 7/8 dilewati)")

print(f"{n_checks} pemeriksaan dijalankan; {len(fails)} berbeda dari naskah.")
for f in fails:
    print("  BEDA:", f)
sys.exit(1 if fails else 0)
