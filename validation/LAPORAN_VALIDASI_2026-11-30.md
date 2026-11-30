# Laporan Validasi Perbaikan Wilcoxon dan Rerun Lingkungan Bersih

Tanggal: 30 November 2026
Repositori: <https://github.com/ivanlegi026-code/eksperimen-pemilihan-k-knn>
Commit dasar: `16ca449` ("Add files via upload")
Branch perbaikan: `fix/wilcoxon-rounding-reproducibility`
Naskah: `Naskah_Revisi_JAMASTIKA_v16_bias_pemilihan_k.docx` → `Naskah_Revisi_JAMASTIKA_v17_wilcoxon_fix.docx`

## 1. Ringkasan

Rerun lingkungan bersih mengonfirmasi masalah pembulatan pada Wilcoxon: rata-rata per seed dibulatkan
**sebelum** dikurangkan, sehingga selisih sejati yang sama (misalnya 1/180 pada Wine) dapat berbeda
~1e-10 dan ties pecah. Perbaikan yang diterapkan:

```python
d = np.round(raw_mean_best - raw_mean_k, 10)
stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
```

Hasil utama:

- 5 dari 27 baris Wilcoxon berubah pada W dan/atau p mentah; 2 baris berubah pada p Bonferroni.
- 0 dari 27 keputusan signifikansi berubah; n efektif dan tanda † tidak berubah.
- Friedman, Kendall's W, peringkat, ANOVA/Tukey, dan seluruh hasil nested CV **identik** dengan commit dasar.
- 352 pemeriksaan `verify_reproduction.py` lulus; kontrol negatif pada hasil lama menghasilkan 20 kegagalan.
- Naskah v17 dan README diperbarui; tidak ada perubahan seed, fold, dataset, nilai k, atau metode eksperimen.

## 2. Lingkungan bersih dan waktu eksekusi

| Komponen | Versi |
|---|---|
| Python | 3.12.13 |
| NumPy | 2.4.6 |
| pandas | 3.0.3 |
| SciPy | 1.17.1 |
| scikit-learn | 1.9.0 |
| statsmodels | 0.15.0 |

Environment dibuat baru dengan `uv venv --python 3.12` dan dependensi diinstal dari `requirements.txt`
(log: `logs/00_pip_install.log`, `logs/00_pip_freeze.log`, `logs/00_environment.log`).

| Tahap | Skrip | Waktu | Exit | Log |
|---|---|---:|---:|---|
| 1 | `knn_experiment.py` | 65,4 dtk | 0 | `logs/01_knn_experiment.log` |
| 2 | `statistical_analysis.py` | 7,1 dtk | 0 | `logs/02_statistical_analysis.log` |
| 3 | `nested_cv.py` (5 realisasi) | 282 dtk | 0 | `logs/03_nested_cv.log` |
| 4 | `verify_reproduction.py` | 2,1 dtk | 0 | `logs/04_verify_reproduction.log` |

Tahap statistik dijalankan dua kali; hash seluruh CSV keluaran tidak berubah
(`logs/02b_statistical_determinism.log`).

## 3. Perbaikan kode Wilcoxon

### 3.1 Penyebab

`repeat_mean_matrix` mengembalikan rata-rata 10 lipatan per seed yang sudah dibulatkan 10 desimal.
Kode lama kemudian mengurangkan dua deret yang sudah dibulatkan tersebut. Contoh Wine k* = 31 vs k = 5:
tiga selisih sejati bernilai 1/180, tetapi setelah masing-masing rata-rata dibulatkan muncul sebagai
`0,5555555555999945` dan `0,5555555555000069`. Peringkat rata-rata untuk ties tidak terbentuk, sehingga
W berubah dari 2,5 (eksak) menjadi 3,5 (pipeline lama).

### 3.2 Perbaikan

- `repeat_mean_matrix(g, round_decimals=None)` mengembalikan rata-rata mentah.
- Friedman tetap memakai rata-rata pengulangan yang dibulatkan 10 desimal; peringkat per lipatan tetap
  membulatkan akurasi tiap lipatan. Ini sudah terbukti setara dengan aritmetika rasional eksak
  (χ² = 58,7137 / 43,6185 / 80,8337).
- Wilcoxon memakai rata-rata mentah dan membulatkan **selisih akhir** 10 desimal.
- `zero_method="wilcox"`, uji dua sisi, `method="auto"`, dan Bonferroni 9 perbandingan tidak berubah.

### 3.3 Verifikasi independen

Skrip `verify_reproduction.py` sekarang:

1. menghitung ulang rata-rata per seed dari `accuracy_per_fold.csv`;
2. membentuk `d = round(raw_best - raw_k, 10)`;
3. menghitung W dan p dengan enumerasi 2^n permutasi tanda dan peringkat rata-rata untuk ties;
4. membandingkan hasilnya dengan `wilcoxon_results.csv`.

Untuk semua 27 perbandingan, W dan p hasil SciPy 1.17.1 sama dengan enumerasi eksak. Kasus diagnostik
Wine k* = 31 vs k = 5 juga diperiksa: 4 nilai |d| unik dengan pembulatan selisih, versus 6 dengan
pembulatan deret (kondisi bug).

## 4. Perubahan hasil Wilcoxon

| Dataset | k lawan | W lama | W baru | p mentah lama | p mentah baru | p Bonf. lama | p Bonf. baru | n efektif | Keputusan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Wine | 5 | 3,5 | 2,5 | 0,023438 | 0,019531 | 0,210938 | 0,175781 | 9 | Tetap tidak signifikan |
| Wine | 9 | 5,0 | 5,0 | 0,035156 | 0,046875 | 0,316406 | 0,421875 | 9 | Tetap tidak signifikan |
| Wine | 21 | 14,5 | 14,0 | 0,201172 | 0,177734 | 1,000000 | 1,000000 | 10 | Tetap tidak signifikan |
| Wine | 25 | 8,0 | 8,0 | 0,375000 | 0,406250 | 1,000000 | 1,000000 | 7 | Tetap tidak signifikan |
| Breast Cancer | 3 | 22,5 | 23,0 | 0,642578 | 0,699219 | 1,000000 | 1,000000 | 10 | Tetap tidak signifikan |

Ringkasan 27 baris:

| Kolom | Jumlah baris berubah |
|---|---:|
| `n_effective` | 0 |
| `statistic_W` | 3 |
| `p_raw` | 5 |
| `p_bonferroni` | 2 |
| `significant` | 0 |
| `cannot_be_significant` | 0 |
| `p_raw_normal_approx` | 19 |
| `decision_changes_under_approx` | 0 |

`p_raw_normal_approx` berubah pada 19 baris karena aproksimasi normal memakai koreksi ties; setelah ties
dipulihkan, varians peringkat berubah. Dua keputusan yang sensitif terhadap aproksimasi tetap sama
(Iris k = 5 dan k = 25). Nilai yang dikutip naskah diperbarui: 0,00737 dan 0,00691 (p mentah), serta
0,066 dan 0,062 (p terkoreksi); keduanya tetap tidak signifikan.

Tabel before/after lengkap: `wilcoxon_before_after.csv`; log: `logs/05_wilcoxon_before_after.log`.

## 5. Hasil lain dan perbandingan dengan commit dasar

`validation/compare_results.py` membandingkan 13 CSV, mengabaikan kolom waktu, dengan toleransi
`1e-12` (`comparison_summary.csv`). Hasil akhir:

| Berkas | Baris | Status |
|---|---:|---|
| `accuracy.csv` | 30 | Identik (kolom waktu dipertahankan) |
| `accuracy_per_fold.csv` | 3.000 | Identik (kolom waktu dipertahankan) |
| `friedman_results.csv` | 3 | Identik |
| `average_ranks.csv` | 40 | Identik |
| `shapiro_wilk.csv` | 30 | Identik (lihat catatan) |
| `anova_tukey_exploratory.csv` | 138 | Identik |
| `f1_per_class.csv` | 16 | Identik |
| `confusion_matrices.csv` | 44 | Identik |
| `dataset_fingerprint.csv` | 3 | Identik |
| `nested_cv_folds.csv` | 1.500 | Identik |
| `nested_cv_results.csv` | 15 | Identik |
| `nested_cv_summary.csv` | 3 | Identik |
| `wilcoxon_results.csv` | 27 | Berubah sesuai Bagian 4 |

Nilai Friedman yang dipertahankan: χ² = 58,71372804 (Iris), 43,61854997 (Wine), 80,83374384
(Breast Cancer); Kendall's W = 0,652374756 / 0,484650555 / 0,898152709. Semua nilai ini sama dengan
commit dasar.

### Catatan tentang kolom waktu dan Shapiro-Wilk

- Kolom waktu (`time_ms`, `time_ms_mean`, `time_ms_min`, `time_ms_max`) dari rerun berbeda karena
  perangkat dan beban sistem. Sesuai README, kolom ini tidak diperiksa dan bukan bagian dari perbaikan;
  nilai dari commit dasar dipertahankan agar diff hanya berisi perubahan yang disengaja. Pengukuran
  runtime rerun tetap tercatat di `logs/01_knn_experiment.log`.
- Rerun segar menghasilkan `shapiro_wilk.csv` yang berbeda ≤1e-10 pada 16 sel. Kode lama yang dijalankan
  pada data baru di environment yang sama menghasilkan nilai yang sama persis dengan kode baru, sehingga
  perbedaan ini berasal dari environment/implementasi numerik, bukan dari perubahan kode. Karena
  naskah hanya mengklaim p < 0,001 (dan seluruh 30 nilai memenuhi), nilai commit dasar dipertahankan.
  Perbedaan ini tercatat di `logs/05_compare_fresh_rerun.log` (perbandingan rerun segar).
- README lama menyebut χ² Friedman Iris tanpa pembulatan = 57,63. Angka itu tidak dapat direproduksi.
  Pada data float tersimpan, nilai tanpa pembulatan adalah 55,5381; pada rerun dengan rata-rata rasional
  dilaporkan 58,74–59,73 bergantung jalur penjumlahan. Dengan pembulatan 10 desimal hasilnya stabil
  58,7137 dan sama dengan aritmetika rasional eksak. README sekarang tidak lagi mengutip angka tanpa
  pembulatan yang tidak stabil.

## 6. Verifikasi dan kontrol negatif

- `verify_reproduction.py`: **352 pemeriksaan, 0 perbedaan** (exit 0). Cakupan: Tabel 1, 3, 4, 5, 6, 7, 8,
  peringkat, η², kepekaan aproksimasi normal, klaim Shapiro-Wilk, serta rekomputasi eksak Wilcoxon.
- Kontrol negatif: skrip verifikasi baru dijalankan pada `results/` lama (sebelum perbaikan). Hasilnya
  **20 perbedaan** (exit 1), termasuk 5 baris Wilcoxon dan nilai aproksimasi normal yang dikutip naskah
  (`logs/05_negative_control_old_results.log`). Ini menunjukkan pemeriksaan benar-benar mendeteksi bug lama.

## 7. Koreksi naskah dan README

Naskah v17 dibuat dari v16 tanpa mengubah format; v16 tetap utuh. Perubahan (diff lengkap:
`manuscript_v16_to_v17.diff`):

- Tabel 5: 5 baris Wilcoxon diperbarui (W, p mentah, p terkoreksi).
- Metode dan catatan Tabel 5: "rata-rata dibulatkan" → "selisih dihitung dari nilai mentah lalu dibulatkan".
- Iris k = 1 → k = 31: penurunan 0,54 → **0,53** poin.
- Breast Cancer k = 9 vs k = 5: 0,03 → **0,04** poin (tiga tempat).
- Tabel 6: ΔF1 malignant +2,12 → **+2,13**; benign +1,25 → **+1,26**; narasi terkait diperbarui.
- Aproksimasi normal: 0,00758/0,00726 → **0,00737/0,00691**; 0,068/0,065 → **0,066/0,062**.

Tidak ada perubahan pada Tabel 1–4, 7–9, abstrak, simpulan, atau daftar pustaka. Klaim metodologis
(nested CV sebagai analisis pendukung, keterbatasan generalisasi, ketergantungan antar-blok,
selection bias, runtime bukan benchmark) tetap dipertahankan.

## 8. Tabel 9 dan referensi

- 22 referensi: 20 dengan DOI dan 2 dengan URL JMLR (Cawley & Talbot, 2010; Pedregosa et al., 2011).
  Seluruh DOI/URL berhasil diakses; metadata judul/tahun/jurnal cocok (`reference_audit.csv`,
  `logs/07_reference_audit.log`). Semua referensi dikutip di badan naskah.
- Tabel 9 (perbandingan penelitian terdahulu) tidak diubah karena angka-angka tersebut berasal dari
  artikel eksternal, bukan pipeline. Verifikasi tingkat abstrak: Kartini et al. (2022), Gunawan et al.
  (2025), Pratama & Salam (2025), dan Ibrahim Akbar et al. (2026) cocok. Untuk Çelik (2022), abstrak
  mengonfirmasi k = 15 dan akurasi 98,67%, tetapi nilai terendah 96,00% pada k = 3 dan rentang 3–23
  tidak terlihat di abstrak; teks lengkap tidak diakses ulang, sehingga angka itu dibiarkan.
- Yepdjio Nkouanga & Vajda: Crossref mencantumkan tanggal online 2022, sedangkan naskah menulis 2023
  (volume 4, issue 1). Tidak diubah karena tahun terbit volume dapat berbeda dari tanggal online.

## 9. Checklist metodologi dan klaim

| Butir | Status |
|---|---|
| Nested CV dijelaskan sebagai analisis pendukung | Ya, berulang di Metode, Hasil, dan Keterbatasan |
| Klaim generalisasi tidak berlebihan | Ya, dibatasi pada tiga dataset |
| Tiga dataset tidak digeneralisasi universal | Ya |
| Ketergantungan antar-fold dan keterbatasan repeated CV | Ya, termasuk asumsi independensi blok |
| Pemilihan k dan evaluasi tidak diklaim bebas selection bias | Ya, eksplisit |
| Runtime tidak diklaim sebagai benchmark universal | Ya, satu mesin dan indikator relatif |
| Simpulan ilmiah tidak diubah | Ya; tidak ada keputusan signifikansi yang berubah |

## 10. Keterbatasan validasi

- Teks lengkap Çelik (2022) tidak diakses ulang; hanya abstrak Crossref yang diperiksa.
- Dokumen tanggapan reviewer tidak tersedia di folder `Hasil_Revisi_JAMASTIKA`, sehingga hanya naskah
  v16 yang diperbarui.
- Waktu komputasi hanya diukur pada satu mesin dan tidak dibandingkan lintas perangkat.
- Perbaikan diterapkan pada branch lokal; push ke GitHub bergantung pada kredensial pemilik repositori.

## 11. Cara mereproduksi

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/knn_experiment.py
python src/statistical_analysis.py
python src/nested_cv.py
python src/verify_reproduction.py
python validation/compare_results.py <results_lama> results --out validation/comparison_summary.csv
```

Log lengkap ada di `validation/logs/`; ringkasan before/after ada di
`validation/wilcoxon_before_after.csv`.
