"""Eksperimen utama: pengaruh nilai k pada KNN (Iris, Wine, Breast Cancer Wisconsin).

Desain (sesuai naskah JAMASTIKA):
  * 10 taraf k  : 1, 3, 5, 7, 9, 11, 15, 21, 25, 31
  * Pipeline    : StandardScaler (Z-score, dihitung dari data latih tiap lipatan)
                  -> KNeighborsClassifier (Euclidean, bobot seragam)
  * Validasi    : Stratified 10-fold CV, diulang 10 kali (seed 0-9);
                  partisi lipatan SAMA untuk semua k dalam satu pengulangan
  * Keluaran    : akurasi, makro-F1, waktu latih+prediksi per lipatan

Berkas keluaran (folder results/):
  accuracy_per_fold.csv      data mentah: 3 dataset x 10 k x 10 seed x 10 lipatan = 3.000 baris
  accuracy.csv               ringkasan per dataset-k (Tabel 3 naskah, + makro-F1, waktu, CI 95%)
  f1_per_class.csv           F1 per kelas pada k=1 dan k terbaik, seed 0 (Tabel 6 naskah)
  confusion_matrices.csv     matriks konfusi gabungan 10 lipatan seed 0 (k=1 dan k terbaik)
  dataset_fingerprint.csv    SHA-256 matriks fitur X (Tabel 1 naskah)

Jalankan:  python src/knn_experiment.py
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Konfigurasi (satu sumber kebenaran; dipakai juga oleh nested_cv.py)
# --------------------------------------------------------------------------- #
K_VALUES = [1, 3, 5, 7, 9, 11, 15, 21, 25, 31]
SEEDS = list(range(10))          # seed 0-9 = 10 pengulangan
N_SPLITS = 10                    # Stratified 10-fold
TIMING_REPEATS = 5               # waktu dilaporkan sebagai median 5 pengukuran per lipatan
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

DATASETS = {
    "Iris": load_iris,
    "Wine": load_wine,
    "Breast Cancer": load_breast_cancer,
}


def load_dataset(name: str):
    """Kembalikan (X, y, nama_kelas) dari pustaka scikit-learn."""
    bunch = DATASETS[name]()
    return bunch.data, bunch.target, list(bunch.target_names)


def make_model(k: int):
    """Pipeline KNN: standardisasi di dalam pipeline agar tidak ada kebocoran data uji."""
    return make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k, metric="euclidean", weights="uniform"),
    )


def sha256_of_matrix(X: np.ndarray) -> str:
    """SHA-256 atas X.tobytes() (float64, urutan C) - sama dengan Tabel 1 naskah."""
    return hashlib.sha256(np.ascontiguousarray(X, dtype=np.float64).tobytes()).hexdigest()


def timed_fit_predict(model, X_tr, y_tr, X_te):
    """Latih + prediksi; waktu (ms) = median dari TIMING_REPEATS kali pengukuran."""
    times = []
    pred = None
    for _ in range(TIMING_REPEATS):
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        times.append((time.perf_counter() - t0) * 1000.0)
    return pred, float(np.median(times))


# --------------------------------------------------------------------------- #
# Evaluasi utama
# --------------------------------------------------------------------------- #
def run_main_experiment() -> pd.DataFrame:
    rows = []
    for ds_name in DATASETS:
        X, y, _ = load_dataset(ds_name)
        for seed in SEEDS:
            skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
            splits = list(skf.split(X, y))          # partisi sama untuk semua k
            for k in K_VALUES:
                model = make_model(k)
                for fold, (tr, te) in enumerate(splits, start=1):
                    pred, t_ms = timed_fit_predict(model, X[tr], y[tr], X[te])
                    rows.append(
                        dict(
                            dataset=ds_name, k=k, seed=seed, fold=fold,
                            n_test=len(te),
                            n_correct=int(np.sum(pred == y[te])),
                            accuracy=100.0 * accuracy_score(y[te], pred),
                            macro_f1=100.0 * f1_score(y[te], pred, average="macro"),
                            time_ms=t_ms,
                        )
                    )
        print(f"[selesai] {ds_name}")
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan per dataset-k (Tabel 3 naskah).

    accuracy_mean / accuracy_std_100folds : dari 100 nilai lipatan (10 lipatan x 10 seed),
        simpangan baku dengan pembagi n-1 (deskriptif, bukan inferensial).
    ci95_low / ci95_high : selang kepercayaan 95% dari 10 rata-rata pengulangan
        (satuan analisis), rata-rata +/- t(0,975; 9) * s / sqrt(10).
    """
    out = []
    for (ds, k), g in df.groupby(["dataset", "k"], sort=False):
        rep_means = g.groupby("seed")["accuracy"].mean().to_numpy()
        m, s = rep_means.mean(), rep_means.std(ddof=1)
        half = stats.t.ppf(0.975, df=len(rep_means) - 1) * s / np.sqrt(len(rep_means))
        out.append(
            dict(
                dataset=ds, k=k,
                n_values=len(g),
                accuracy_mean=g["accuracy"].mean(),
                accuracy_std_100folds=g["accuracy"].std(ddof=1),
                accuracy_cv_pct=100 * g["accuracy"].std(ddof=1) / g["accuracy"].mean(),
                ci95_low=m - half, ci95_high=m + half,
                macro_f1_mean=g["macro_f1"].mean(),
                time_ms_mean=g["time_ms"].mean(),
                time_ms_min=g["time_ms"].min(), time_ms_max=g["time_ms"].max(),
            )
        )
    return pd.DataFrame(out)


def per_class_f1_and_confusion(summary: pd.DataFrame):
    """F1 per kelas dan matriks konfusi pada k=1 dan k terbaik, seed 0 (Tabel 6 naskah)."""
    f1_rows, cm_rows = [], []
    for ds_name in DATASETS:
        X, y, class_names = load_dataset(ds_name)
        sub = summary[summary.dataset == ds_name]
        best_k = int(sub.loc[sub["accuracy_mean"].idxmax(), "k"])
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=0)
        for k in (1, best_k):
            y_true, y_pred = [], []
            for tr, te in skf.split(X, y):
                m = make_model(k).fit(X[tr], y[tr])
                y_true.append(y[te])
                y_pred.append(m.predict(X[te]))
            y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
            f1s = f1_score(y_true, y_pred, average=None)
            for ci, cn in enumerate(class_names):
                f1_rows.append(dict(dataset=ds_name, k=k, is_best_k=(k == best_k),
                                    class_index=ci, class_name=str(cn), f1_pct=100 * f1s[ci]))
            cm = confusion_matrix(y_true, y_pred)
            for i, cn_i in enumerate(class_names):
                for j, cn_j in enumerate(class_names):
                    cm_rows.append(dict(dataset=ds_name, k=k, true_class=str(cn_i),
                                        predicted_class=str(cn_j), count=int(cm[i, j])))
    return pd.DataFrame(f1_rows), pd.DataFrame(cm_rows)


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    fp = []
    for name in DATASETS:
        X, y, _ = load_dataset(name)
        h = sha256_of_matrix(X)
        fp.append(dict(dataset=name, n_samples=X.shape[0], n_features=X.shape[1],
                       n_classes=len(np.unique(y)),
                       class_counts="/".join(map(str, np.bincount(y))),
                       sha256_full=h, sha256_first16=h[:16]))
    pd.DataFrame(fp).to_csv(RESULTS_DIR / "dataset_fingerprint.csv", index=False)

    df = run_main_experiment()
    # Presisi penuh (tanpa float_format): pembulatan CSV akan memecah nilai kembar pada uji peringkat.
    df.to_csv(RESULTS_DIR / "accuracy_per_fold.csv", index=False)

    summary = summarise(df)
    summary.to_csv(RESULTS_DIR / "accuracy.csv", index=False, float_format="%.6f")

    f1_df, cm_df = per_class_f1_and_confusion(summary)
    f1_df.to_csv(RESULTS_DIR / "f1_per_class.csv", index=False, float_format="%.4f")
    cm_df.to_csv(RESULTS_DIR / "confusion_matrices.csv", index=False)
    print("Tersimpan di", RESULTS_DIR)


if __name__ == "__main__":
    main()
