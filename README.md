# Adaptasi SMOTE-ENN untuk Prediksi Kematian Pasien Gagal Jantung

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-siap%20jalan-F9AB00?logo=googlecolab&logoColor=white)

Proyek UAS mata kuliah **Pemrograman untuk Data Sains dan Kecerdasan Buatan (PDSAI) 2026**,
Magister Kecerdasan Buatan, Universitas Syiah Kuala — **Kelompok 10**, kategori *machine learning* tabular.

🎥 Video presentasi: https://youtu.be/8CUQaP8593g
📁 Drive kelompok: https://s.id/Kelompok_10_UAS_PDSAI

## Anggota Kelompok

| No | Nama | NIM |
|---|---|---|
| 1 | Muhammad Fairuza | 260820701100003 |
| 2 | Dwi Hamdan Sukran | 2308107010065 |

## Ringkasan Penelitian

Penelitian ini mengadaptasi metode **hybrid sampling SMOTE-ENN + Random Forest** dari Paper B ke dataset dan protokol evaluasi **Paper A**, lalu membandingkannya dengan **Random Forest tanpa penanganan data tidak seimbang** (metode asli Paper A).

| | Paper | Peran |
|---|---|---|
| **A** | Moreno-Sánchez, P. A. (2023). *Improvement of a prediction model for heart failure survival through explainable artificial intelligence.* Frontiers in Cardiovascular Medicine, 10, 1219586. [doi:10.3389/fcvm.2023.1219586](https://doi.org/10.3389/fcvm.2023.1219586) | Dataset + metode asli |
| **B** | Yang, F., et al. (2022). *A hybrid sampling algorithm combining synthetic minority over-sampling technique and edited nearest neighbor for missed abortion diagnosis.* BMC Medical Informatics and Decision Making, 22, 344. [doi:10.1186/s12911-022-02075-2](https://doi.org/10.1186/s12911-022-02075-2) | Metode yang diadaptasi |

Hal yang dikerjakan:
- reproduksi Random Forest Paper A dari kode asli penulis (split stratified 70/30, `random_state=42`, 3 fitur);
- implementasi SMOTE dan ENN dari awal (mengikuti default `imblearn.combine.SMOTEENN`), resampling **hanya di data latih**;
- evaluasi 100 split acak + uji Wilcoxon (koreksi Holm) dan uji t terkoreksi Nadeau–Bengio;
- ablasi (SMOTE saja, ENN saja, class weight), uji *data leakage*, uji noise pengukuran, dan perbandingan 3 vs 11 fitur.

## Dataset

**Heart Failure Clinical Records** (Ahmad dkk., 2017; Chicco & Jurman, 2020) — UCI Machine Learning Repository, [doi:10.24432/C5Z89R](https://doi.org/10.24432/C5Z89R), lisensi CC BY 4.0.
299 pasien, 12 fitur klinis, target `DEATH_EVENT` (203 selamat, 96 meninggal = 32,1%). File: [`data/heart_failure_clinical_records_dataset.csv`](data/heart_failure_clinical_records_dataset.csv).

## Ringkasan Hasil Eksperimen

**Split asli Paper A (90 pasien uji)**

| Sumber | Accuracy | Balanced Acc | Sensitivity | F1 |
|---|---|---|---|---|
| Paper A (dilaporkan) | 0,750 | 0,710 | 0,580 | 0,600 |
| Metode A: RF (reproduksi) | 0,733 | 0,686 | 0,552 | 0,571 |
| Metode B: SMOTE-ENN + RF | 0,667 | 0,673 | **0,690** | 0,571 |

**100 split acak 70/30 (rata-rata, 3 fitur)**

| Metrik | A: RF | B: SMOTE-ENN + RF | Δ (B − A) | p Wilcoxon-Holm | p Nadeau–Bengio |
|---|---|---|---|---|---|
| Sensitivity | 0,520 | **0,682** | +0,163 | <0,001 | **0,005** |
| Specificity | **0,812** | 0,746 | −0,066 | <0,001 | 0,097 |
| Balanced Acc | 0,666 | **0,714** | +0,048 | <0,001 | 0,093 |
| F1 | 0,541 | **0,616** | +0,075 | <0,001 | 0,063 |
| MCC | 0,341 | **0,413** | +0,071 | <0,001 | 0,200 |
| ROC-AUC | 0,752 | 0,749 | −0,003 | 0,638 | 0,918 |

**Uji data leakage (10-fold CV, 3 fitur)**

| Protokol | n | Balanced Acc | MCC |
|---|---|---|---|
| Resampling sebelum split (ala Paper B) | 213 | 0,977 | 0,955 |
| Resampling hanya di fold latih (bebas leakage) | 299 | 0,721 | 0,428 |

**Kesimpulan:** SMOTE-ENN menaikkan deteksi pasien yang meninggal (sensitivitas 0,52 → 0,68) dengan imbalan alarm palsu bertambah, sedangkan ROC-AUC tetap. Skor sangat tinggi ala Paper B sebagian besar berasal dari *data leakage*.

## Cara Menjalankan

**Notebook (Google Colab, ±2–3 menit di CPU)**
1. Buka [colab.research.google.com](https://colab.research.google.com) → *File → Upload notebook* → pilih `1. CODE_PROGRAM_SMOTEENN_HEART_FAILURE.ipynb`.
2. Unggah `data/heart_failure_clinical_records_dataset.csv` ke panel Files (atau biarkan notebook mengunduhnya otomatis).
3. *Runtime → Run all*.

**Demo aplikasi lokal (Streamlit)**
```bash
pip install -r requirements.txt
streamlit run app.py
```
Di Windows cukup klik dua kali `Jalankan_Demo_Streamlit.bat`. Aplikasi melatih Metode A dan B pada 299 pasien saat dibuka (beberapa detik), lalu menampilkan probabilitas risiko dari serum creatinine, ejection fraction, dan jenis kelamin. Demo ini hanya untuk keperluan akademik, bukan alat diagnosis.

## Struktur Berkas

```
UAS-PDSAI2026-Kelompok10/
├── 1. CODE_PROGRAM_SMOTEENN_HEART_FAILURE.ipynb   # eksperimen lengkap + output
├── app.py                                        # demo Streamlit
├── model_engine.py                               # SMOTE, ENN, Random Forest, preprocessing
├── Jalankan_Demo_Streamlit.bat                   # peluncur demo (Windows)
├── requirements.txt
├── data/
│   └── heart_failure_clinical_records_dataset.csv
├── output/
│   ├── Output_Program_UAS_SMOTEENN.pdf           # notebook + seluruh output
│   ├── tabel_hasil/                              # semua tabel hasil (CSV)
│   └── gambar/                                   # grafik hasil (PNG)
├── paper/
│   ├── Paper_SMOTEENN_HeartFailure_IEEE.pdf
│   ├── Paper_SMOTEENN_HeartFailure_IEEE.docx
│   └── latex/                                    # sumber IEEEtran (siap Overleaf)
└── presentasi/
    └── UAS_Presentasi_SMOTEENN_HeartFailure.pptx
```

## Referensi

1. P. A. Moreno-Sánchez, "Improvement of a prediction model for heart failure survival through explainable artificial intelligence," *Front. Cardiovasc. Med.*, vol. 10, 1219586, 2023. doi:10.3389/fcvm.2023.1219586
2. F. Yang *et al.*, "A hybrid sampling algorithm combining synthetic minority over-sampling technique and edited nearest neighbor for missed abortion diagnosis," *BMC Med. Inform. Decis. Mak.*, vol. 22, 344, 2022. doi:10.1186/s12911-022-02075-2
3. D. Chicco and G. Jurman, "Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone," *BMC Med. Inform. Decis. Mak.*, vol. 20, 16, 2020. doi:10.1186/s12911-020-1023-5
4. N. V. Chawla *et al.*, "SMOTE: Synthetic minority over-sampling technique," *J. Artif. Intell. Res.*, vol. 16, pp. 321–357, 2002.
