# Informasi Dataset

Penelitian ini memakai tiga dataset publik. **Tidak ada berkas data yang disalin ke repositori ini**:
ketiganya dimuat langsung dari pustaka scikit-learn (`sklearn.datasets`), yang membundel salinan
datanya di dalam paket. Dengan cara ini data yang dipakai identik dengan yang dipakai pada naskah,
dan integritasnya dapat diperiksa lewat sidik jari SHA-256 di bawah.

| Dataset | Fungsi pemuat | Sampel | Fitur | Kelas | Distribusi kelas | Rasio kelas |
|---|---|---|---|---|---|---|
| Iris | `sklearn.datasets.load_iris` | 150 | 4 | 3 | 50 / 50 / 50 | 1,00 |
| Wine | `sklearn.datasets.load_wine` | 178 | 13 | 3 | 59 / 71 / 48 | 1,48 |
| Breast Cancer Wisconsin (Diagnostic), WDBC | `sklearn.datasets.load_breast_cancer` | 569 | 30 | 2 | 212 / 357 | 1,68 |

Rasio kelas = jumlah kelas mayoritas : minoritas. Pada WDBC, label 0 = *malignant* (212) dan
label 1 = *benign* (357) menurut urutan `target_names` scikit-learn.

## Sidik jari data (SHA-256)

Sidik jari dihitung atas matriks fitur `X` dengan `X.tobytes()` (float64, urutan C), identik dengan
Tabel 1 naskah. Nilai lengkap juga dihasilkan otomatis ke `results/dataset_fingerprint.csv`.

| Dataset | SHA-256 (lengkap) |
|---|---|
| Iris | `012f498fe9c8b3b34212c3c5d98e1f03f2f79931cd49349beb1bad64dcf164a7` |
| Wine | `8edcf3903afd97c64d51e0212eb10b213f7943da650574d1c055b836c5c35d37` |
| Breast Cancer | `6b202a2072f9a0385f405a8f8605b1b06f6f36ae6d23d9cd6cbbc0974a416bc7` |

Untuk memeriksa sendiri:

```python
from knn_experiment import load_dataset, sha256_of_matrix
for nama in ["Iris", "Wine", "Breast Cancer"]:
    X, y, _ = load_dataset(nama)
    print(nama, sha256_of_matrix(X))
```

Bila hash Anda berbeda dari `results/dataset_fingerprint.csv`, berarti versi scikit-learn Anda
membundel data yang berbeda dan hasil tidak dapat dibandingkan langsung dengan naskah.

## Sumber asli

### Iris
- Pencipta: R. A. Fisher (1936). *The use of multiple measurements in taxonomic problems.*
  *Annals of Eugenics*, 7, Part II, 179-188.
- UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/53/iris>
- DOI: <https://doi.org/10.24432/C56C76>
- Lisensi: CC BY 4.0
- Sitasi: Fisher, R. (1936). *Iris* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C56C76>
- Catatan: halaman UCI untuk Iris mencatat bahwa datanya berbeda dari artikel Fisher pada sampel ke-35 dan ke-38. Dokumentasi scikit-learn menyatakan Iris yang dibundelnya mengikuti artikel Fisher (sama seperti di R), bukan salinan UCI tersebut. Karena itu pembaca yang mengunduh Iris langsung dari UCI sebaiknya mencocokkan SHA-256 sebelum membandingkan hasil.

### Wine
- Pencipta: S. Aeberhard dan M. Forina (1992). Analisis kimia anggur dari satu wilayah di Italia
  yang berasal dari tiga kultivar; 13 konstituen kimia.
- UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/109/wine>
- DOI: <https://doi.org/10.24432/C5PC7J>
- Lisensi: CC BY 4.0
- Sitasi: Aeberhard, S. & Forina, M. (1992). *Wine* [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5PC7J>
- Makalah pengantar: Aeberhard, S., Coomans, D., & de Vel, O. (1994). Comparative analysis of
  statistical pattern recognition methods in high dimensional settings. *Pattern Recognition*.
  <https://doi.org/10.1016/0031-3203(94)90145-7>

### Breast Cancer Wisconsin (Diagnostic), WDBC
- Pencipta: W. Wolberg, O. Mangasarian, N. Street, W. Street (1993). Fitur dihitung dari citra
  digital *fine needle aspirate* (FNA) massa payudara; 10 sifat inti sel x 3 statistik = 30 fitur.
- UCI Machine Learning Repository: <https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic>
- DOI: <https://doi.org/10.24432/C5DW2B>
- Lisensi: CC BY 4.0
- Sitasi: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin
  (Diagnostic)* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5DW2B>
- Makalah pengantar: Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature
  extraction for breast tumor diagnosis. *IS&T/SPIE Electronic Imaging*, vol. 1905, 861-870.

## Salinan di scikit-learn

- Dokumentasi: <https://scikit-learn.org/stable/datasets/toy_dataset.html>
- Sitasi pustaka: Pedregosa, F. dkk. (2011). Scikit-learn: Machine learning in Python.
  *Journal of Machine Learning Research*, 12, 2825-2830. <https://jmlr.org/papers/v12/pedregosa11a.html>

## Status verifikasi tautan

Tautan UCI (Iris melalui API metadata UCI, Wine, WDBC) dan dokumentasi scikit-learn dibuka dan dicocokkan dengan isi
halamannya (jumlah sampel/fitur, DOI, lisensi) pada 30 November 2026. Tautan `doi.org` disalin dari kutipan resmi pada
halaman UCI tersebut.

## Catatan penggunaan

Dataset WDBC berisi data medis. Pada penelitian ini ia dipakai semata sebagai dataset klasifikasi
publik untuk menilai pengaruh nilai *k*; hasilnya **tidak** mengevaluasi penerapan klinis dan tidak
boleh ditafsirkan sebagai bukti manfaat sistem diagnosis.
