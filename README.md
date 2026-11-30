# Pengaruh Nilai *k* pada KNN terhadap Akurasi Klasifikasi Dataset Publik

Kode dan data hasil untuk naskah **"Pengaruh Nilai K pada KNN terhadap Akurasi Klasifikasi Dataset Publik"**
(Gosal, Legi, Yusupa, Diane; Program Studi Teknik Informatika, Universitas Sam Ratulangi, Manado).

Repositori ini memungkinkan pembaca (1) menjalankan ulang eksperimen dari nol dan (2) menelusuri setiap
angka pada tabel naskah ke berkas hasil dan baris kode yang menghasilkannya.

## Ringkasan eksperimen

| Aspek | Nilai |
|---|---|
| Dataset | Iris (150x4), Wine (178x13), Breast Cancer Wisconsin/WDBC (569x30), dimuat dari scikit-learn |
| Faktor | *k* = 1, 3, 5, 7, 9, 11, 15, 21, 25, 31 (10 taraf) |
| Model | `StandardScaler` -> `KNeighborsClassifier` (Euclidean, bobot seragam) dalam satu `Pipeline` |
| Evaluasi utama | Stratified 10-fold CV x 10 pengulangan (seed 0-9); partisi sama untuk semua *k* |
| Uji statistik | Friedman + Kendall's W; post-hoc Wilcoxon signed-rank + Bonferroni (α = 0,05/9) |
| Analisis pendukung | Nested CV (luar 10-fold, dalam 5-fold) dengan lima realisasi partisi lipatan dalam |
| Keluaran | 3.000 baris akurasi per lipatan (3 dataset x 10 *k* x 10 seed x 10 lipatan) |

## Struktur repositori

```
eksperimen-pemilihan-k-knn/
├── README.md
├── requirements.txt              versi paket persis seperti pada naskah
├── LICENSE                       MIT (kode dan hasil)
├── CITATION.cff
├── data/
│   └── dataset_information.md    sumber, DOI, lisensi, dan SHA-256 ketiga dataset
├── src/
│   ├── knn_experiment.py         evaluasi utama (repeated stratified 10-fold CV)
│   ├── statistical_analysis.py   Friedman, Kendall's W, Wilcoxon, Bonferroni, peringkat, η², Shapiro-Wilk, ANOVA/Tukey
│   ├── nested_cv.py              analisis pendukung nested CV
│   └── verify_reproduction.py    mencocokkan hasil dengan angka yang tertulis pada naskah
└── results/
    ├── accuracy_per_fold.csv     DATA MENTAH: 3.000 baris (akurasi, makro-F1, waktu per lipatan)
    ├── accuracy.csv              ringkasan per dataset-k
    ├── friedman_results.csv
    ├── wilcoxon_results.csv
    ├── nested_cv_results.csv     per dataset x realisasi lipatan dalam
    ├── nested_cv_summary.csv     ringkasan Tabel 7 dan 8
    ├── nested_cv_folds.csv       per lipatan luar: k terpilih dan akurasi
    ├── average_ranks.csv         peringkat rata-rata per lipatan (Gambar 4)
    ├── f1_per_class.csv          F1 per kelas, seed 0 (Tabel 6)
    ├── confusion_matrices.csv    matriks konfusi seed 0
    ├── shapiro_wilk.csv          uji normalitas per lipatan
    ├── anova_tukey_exploratory.csv   ANOVA + Tukey (eksploratif saja)
    └── dataset_fingerprint.csv   SHA-256 matriks fitur (Tabel 1)
```

Dataset **tidak** disalin ke repositori; ketiganya dimuat dari `sklearn.datasets` dan keabsahannya diperiksa
dengan SHA-256 (lihat [`data/dataset_information.md`](data/dataset_information.md)).

## Cara menjalankan

Kebutuhan: Python 3.11 atau lebih baru. Naskah melaporkan Python 3.14.5; pipeline ini juga diuji pada
Python 3.12 dengan versi paket pada `requirements.txt` dan menghasilkan angka yang sama.

```bash
git clone https://github.com/ivanlegi026-code/eksperimen-pemilihan-k-knn.git
cd eksperimen-pemilihan-k-knn

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/knn_experiment.py         # 1. evaluasi utama     -> results/accuracy*.csv, f1_*, confusion_*, fingerprint
python src/statistical_analysis.py   # 2. uji statistik       -> results/friedman_*, wilcoxon_*, ranks, shapiro, anova_*
python src/nested_cv.py              # 3. nested CV           -> results/nested_cv_*.csv
python src/verify_reproduction.py    # 4. cocokkan dengan naskah
```

Urutan 1 -> 2 -> 3 harus dijaga karena skrip 2 membaca keluaran skrip 1, dan skrip 3 membaca `accuracy.csv`.
Skrip 3 menerima `--offsets 0` untuk menjalankan hanya realisasi utama (lima kali lebih cepat).

Perkiraan waktu pada satu inti CPU: skrip 1 sekitar satu menit, skrip 2 beberapa detik, skrip 3 beberapa menit
untuk kelima realisasi.

## Menelusuri angka naskah ke berkas hasil

| Naskah | Berkas | Kolom / catatan |
|---|---|---|
| Tabel 1 (karakteristik, SHA-256) | `results/dataset_fingerprint.csv` | `sha256_first16` = 16 karakter awal |
| Tabel 3 (akurasi dan simpangan baku) | `results/accuracy.csv` | `accuracy_mean`, `accuracy_std_100folds` |
| Gambar 2 (selang kepercayaan 95%) | `results/accuracy.csv` | `ci95_low`, `ci95_high`, dari 10 rata-rata pengulangan, t(0,975; 9) |
| Gambar 3 (sebaran per lipatan) | `results/accuracy_per_fold.csv` | kolom `accuracy` |
| Makro-F1, koefisien variasi, waktu | `results/accuracy.csv` | `macro_f1_mean`, `accuracy_cv_pct`, `time_ms_*` |
| Tabel 4 (Friedman, Kendall's W) | `results/friedman_results.csv` | `chi2_corrected`, `p_value`, `kendall_w`; juga `chi2_uncorrected` dan `eta_squared` |
| Tabel 5 (Wilcoxon + Bonferroni) | `results/wilcoxon_results.csv` | `n_effective`, `statistic_W`, `p_raw`, `p_bonferroni`, `significant`; tanda † = `cannot_be_significant` |
| Pemeriksaan kepekaan aproksimasi normal | `results/wilcoxon_results.csv` | `p_raw_normal_approx`, `decision_changes_under_approx` |
| Gambar 4 (peringkat rata-rata) | `results/average_ranks.csv` | `mean_rank` |
| Tabel 6 (F1 per kelas) | `results/f1_per_class.csv` | seed 0; matriks konfusi di `confusion_matrices.csv` |
| Tabel 7 dan 8 (nested CV) | `results/nested_cv_summary.csv` | rincian per realisasi di `nested_cv_results.csv`, per lipatan di `nested_cv_folds.csv` |
| Shapiro-Wilk (Pembahasan) | `results/shapiro_wilk.csv` | per dataset dan *k*, 100 nilai lipatan |
| η² (ANOVA eksploratif) | `results/friedman_results.csv`, `results/anova_tukey_exploratory.csv` | `eta_squared` |

## Rincian metodologis yang memengaruhi keterulangan

1. **Satuan analisis.** Uji Friedman dan Wilcoxon memakai matriks 10 blok (seed) x 10 perlakuan (*k*) berisi
   rata-rata 10 lipatan per pengulangan, bukan 100 lipatan sebagai pengamatan independen
   (`repeat_mean_matrix` di `src/statistical_analysis.py`).
2. **Pembulatan dan penanganan ties.** Untuk Friedman, rata-rata pengulangan dibulatkan ke **10 desimal**;
   untuk peringkat per lipatan, akurasi tiap lipatan dibulatkan ke 10 desimal sebelum diberi peringkat.
   Ini mencegah derau floating-point ~1e-14 memecah nilai yang secara eksak sama (ties). Untuk Wilcoxon,
   rata-rata mentah **tidak** dibulatkan lebih dulu; selisihnya yang dibulatkan 10 desimal:
   `d = (raw_mean_best - raw_mean_k).round(10)`. Membulatkan rata-rata sebelum
   pengurangan dapat memecah selisih sejati yang sama (misalnya 1/180 pada Wine) menjadi dua nilai yang
   berbeda ~1e-10, sehingga peringkat rata-rata, W, dan p berubah. Tanpa pembulatan deret, χ² Friedman
   Iris tidak stabil karena ties pecah; nilai 58,71 adalah hasil dengan pembulatan 10 desimal. Karena itu
   `results/accuracy_per_fold.csv` disimpan dengan presisi penuh; pembulatan kolom CSV sendiri akan
   mengubah hasil.
3. **Friedman terkoreksi ties.** Nilai χ² yang dilaporkan berasal dari `scipy.stats.friedmanchisquare`
   (terkoreksi); kolom `chi2_uncorrected` memuat Persamaan (4) tanpa koreksi.
4. **Wilcoxon.** `zero_method="wilcox"`, dua sisi, `method="auto"`; selisih dihitung dari rata-rata
   pengulangan mentah lalu dibulatkan 10 desimal, dan peringkat rata-rata dipakai untuk ties.
   *p* terkoreksi = min(1; 9 x *p*); ambang keputusan 0,05/9 = 0,00556.
5. **Pemilihan *k* terbaik.** *k** = *k* dengan rata-rata akurasi 100 lipatan tertinggi pada data yang sama
   dengan yang diuji, sehingga akurasinya berpotensi optimistis; nested CV hanya perkiraan kasar optimisme itu
   (lihat naskah). Pada nested CV, bila terdapat seri pada lipatan dalam, dipilih *k* terkecil.
6. **Partisi.** Lipatan luar nested CV identik dengan lipatan evaluasi utama (`StratifiedKFold(10, shuffle=True,
   random_state=seed)`); partisi lipatan dalam memakai seed `r + offset` dengan offset 0, 100, 200, 300, 400.
7. **Waktu komputasi.** Kolom `time_ms` bergantung pada perangkat dan beban sistem, jadi **tidak** akan identik
   dengan naskah dan tidak diperiksa oleh `verify_reproduction.py`. Naskah melaporkannya sebagai indikator relatif
   pada satu mesin (AMD Ryzen 7 4800H); skrip ini mengukurnya sebagai median 5 pengulangan per lipatan.

## Verifikasi

`python src/verify_reproduction.py` membandingkan hasil dengan angka yang tertulis pada naskah: Tabel 1, 3, 4, 5,
6, 7, 8, peringkat rata-rata pada teks, η², dan pemeriksaan kepekaan aproksimasi normal. Sejak perbaikan Wilcoxon,
skrip juga menghitung ulang rata-rata per seed dari data mentah dan memverifikasi W/p dengan permutasi tanda eksak
(peringkat rata-rata untuk ties). Skrip keluar dengan kode 0 bila semuanya cocok; saat ini 352 pemeriksaan lulus.

Pipeline lengkap dijalankan ulang pada 30 November 2026 di environment bersih Python 3.12.13 dengan versi persis
`requirements.txt`. Seluruh nilai akurasi, F1, Friedman, Kendall's W, peringkat, ANOVA/Tukey, dan nested CV cocok
dengan hasil yang dikomit; satu-satunya perubahan numerik yang disengaja adalah lima baris Wilcoxon (lihat riwayat
di bawah). Analisis statistik juga diuji dengan SciPy 1.18.1, NumPy 2.5.5, pandas 3.1.1, dan scikit-learn 1.9.1
dan memberi W/p yang sama. KNN bersifat deterministik; yang rentan hanyalah pembulatan nilai kembar.

## Riwayat perbaikan (30 November 2026)

Rerun lingkungan bersih menemukan bahwa `repeat_mean_matrix` membulatkan rata-rata per seed **sebelum** Wilcoxon.
Dua selisih sejati yang sama (misalnya 1/180 pada Wine) dapat berbeda ~1e-10 setelah masing-masing rata-rata
dibulatkan, sehingga ties pecah dan peringkat rata-rata berubah. Perbaikannya: rata-rata mentah dipakai untuk
mengurangkan, lalu selisih akhir dibulatkan 10 desimal, `d = (raw_mean_best - raw_mean_k).round(10)`.

Dampaknya pada 27 perbandingan Wilcoxon:

- 5 baris berubah pada W dan/atau p mentah: Wine k = 5, 9, 21, 25 dan Breast Cancer k = 3.
- 2 baris berubah pada p terkoreksi Bonferroni: Wine k = 5 (0,2109 → 0,1758) dan k = 9 (0,3164 → 0,4219).
- 0 baris berubah pada n efektif, tanda †, atau keputusan signifikansi.
- Friedman, Kendall's W, peringkat, ANOVA/Tukey, dan seluruh hasil nested CV tidak berubah.
- Nilai p aproksimasi normal berubah pada 19 baris karena tie yang dipulihkan; dua keputusan yang sensitif
  (Iris k = 5 dan k = 25) tetap sama.

Rincian before/after ada di [`validation/wilcoxon_before_after.csv`](validation/wilcoxon_before_after.csv) dan
laporan validasi di [`validation/LAPORAN_VALIDASI_2026-11-30.md`](validation/LAPORAN_VALIDASI_2026-11-30.md).

## Batasan

- Hanya tiga dataset kecil sampai sedang, satu konfigurasi KNN (Euclidean, bobot seragam), dan *k* sampai 31.
- Dataset WDBC bersifat medis, tetapi penelitian ini tidak mengevaluasi penerapan klinis.
- Uji Friedman dan Wilcoxon tidak dihitung ulang pada nested CV.

## Sumber dataset

Lihat [`data/dataset_information.md`](data/dataset_information.md) untuk DOI dan lisensi (CC BY 4.0) masing-masing:
[Iris](https://archive.ics.uci.edu/dataset/53/iris),
[Wine](https://archive.ics.uci.edu/dataset/109/wine),
[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic);
salinan scikit-learn: <https://scikit-learn.org/stable/datasets/toy_dataset.html>.

## Cara mengutip

Gunakan berkas [`CITATION.cff`](CITATION.cff) (GitHub menampilkannya pada tombol "Cite this repository").

## Lisensi

Kode dan berkas hasil: MIT ([`LICENSE`](LICENSE)). Ketiga dataset tunduk pada lisensi aslinya (CC BY 4.0).
