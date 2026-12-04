# Perbandingan K-Nearest Neighbor dan Support Vector Machine untuk Klasifikasi Citra Biji Kopi

Repositori tugas **Pengolahan Citra Digital** yang membandingkan **K-Nearest Neighbor (KNN)** dan **Support Vector Machine (SVM)** untuk mengklasifikasikan citra biji kopi ke dalam empat kelas menggunakan fitur warna, bentuk, dan tekstur.

Isi repositori:

- `eksperimen_pcd_.ipynb` — notebook eksperimen (kode tidak diubah).
- `README.md` — deskripsi, dataset, panduan menjalankan, dan ringkasan hasil.
- `.gitignore` — mengecualikan folder hasil, checkpoint, dan file zip.

## 1. Deskripsi

**Tujuan.** Membandingkan performa KNN dan SVM pada klasifikasi citra biji kopi, baik dengan fitur hasil rekayasa (warna, bentuk, tekstur) maupun dengan baseline piksel mentah.

**Kelas.** `defect`, `longberry`, `peaberry`, `premium`.

**Alur eksperimen.**

1. **Audit data** — memeriksa jumlah, resolusi, kanal, format, keterbacaan, dan duplikat byte-identik.
2. **Pembagian data** — split 80:20 secara stratified dengan `random_state=42`.
3. **Preprocessing dan segmentasi** — baseline hanya melakukan resize dan konversi warna/grayscale; eksperimen utama melakukan resize 224×224, Gaussian blur 3×3, dan segmentasi Otsu pada ruang CIELAB untuk mendapatkan mask biji.
4. **Ekstraksi fitur** — 77 fitur: 42 warna, 17 bentuk, dan 18 tekstur.
5. **Klasifikasi** — KNN (K=3 dan K=5) serta SVM RBF default, dengan `StandardScaler`; diuji pada 7 kombinasi kelompok fitur.
6. **Evaluasi** — accuracy, precision, recall, F1-score macro, confusion matrix, 95% bootstrap CI, dan waktu komputasi.

**Baseline piksel mentah.** Sebagai pembanding, piksel mentah di-resize ke 32, 64, 128, dan 256 px dalam mode color dan gray, lalu dinormalisasi ke [0, 1]. Baseline tidak memakai segmentasi atau ekstraksi fitur manual. KNN memakai k=5 dan jarak Euclidean; SVM memakai grid search kernel linear/RBF, gamma 0.1/auto, dan C=1 dengan 3-fold CV pada data latih.

## 2. Dataset

**Coffee Bean Classification Dataset**  
https://www.kaggle.com/datasets/ardiyanto24/coffee-bean-classification-dataset

Dataset diunduh otomatis oleh notebook melalui `kagglehub.dataset_download("ardiyanto24/coffee-bean-classification-dataset")`. Dataset tidak disertakan dalam repositori.

Berdasarkan audit di notebook:

- 1.411 file citra ditemukan: 1.211 berlabel di folder `train/` dan 200 tanpa label di folder `test/`. Citra tanpa label tidak digunakan.
- Seluruh 1.211 citra berlabel berukuran 256×256 px, 3 kanal, format JPG, dan terbaca semua.
- 11 duplikat byte-identik dibuang, menyisakan **1.200 citra** (300 per kelas).
- Split bawaan dataset tidak dipakai; notebook membuat split baru 80:20 stratified dari 1.200 citra: **960 latih / 240 uji** (60 uji per kelas).
- Pemeriksaan near-duplicate pada 32×32 grayscale: **0 dari 240** citra uji memiliki jarak RMS ≤ 2.0 ke citra latih.

## 3. Panduan Menjalankan

**Prasyarat:** Python 3.12 (notebook dijalankan dengan Python 3.12.10) dan koneksi internet untuk mengunduh dataset.

1. Buka terminal di folder repositori.
2. Instal dependensi:

   ```bash
   pip install numpy pandas opencv-python matplotlib scikit-learn scikit-image joblib tqdm kagglehub jupyter
   ```

3. Jalankan Jupyter:

   ```bash
   jupyter notebook
   ```

   atau `jupyter lab`.

4. Buka `eksperimen_pcd_.ipynb`, lalu jalankan sel **berurutan dari atas ke bawah**.
5. Pada bagian 2 (sel pemuatan dataset), notebook akan mengunduh dataset melalui `kagglehub` (butuh koneksi internet).
6. Folder `results/` dibuat otomatis. Di dalamnya terdapat `hasil_baseline.csv`, `knn_pemilihan_k.csv`, `rekap_metrik_lengkap.csv`, `prediksi_per_citra.csv`, `split_data.csv`, serta folder `utama/` untuk hasil eksperimen fitur (CSV, NPY, dan PNG). Jika `QUICK_MODE = True`, output masuk ke `results_quick/`.
7. Folder `results/`, `results_quick/`, `.ipynb_checkpoints/`, dan file `*.zip` sudah diabaikan oleh `.gitignore`; jangan diunggah ke GitHub.

> Catatan runtime: pada contoh output notebook, training SVM baseline 256px color memerlukan 2.488,6 detik. Waktu aktual bergantung pada perangkat.

## 4. Ringkasan Hasil

Evaluasi dilakukan pada 240 citra uji (60 per kelas). Tabel berikut menunjukkan accuracy (%) eksperimen utama.

| Kombinasi fitur | Jumlah fitur | KNN (K=3) | KNN (K=5) | SVM (RBF default) |
|---|---:|---:|---:|---:|
| Warna | 42 | 77.08 | 77.50 | 84.17 |
| Bentuk | 17 | 55.83 | 60.42 | 65.42 |
| Tekstur | 18 | 53.75 | 55.83 | 59.58 |
| Warna + Bentuk | 59 | 82.50 | 80.83 | 91.25 |
| Warna + Tekstur | 60 | 77.50 | 80.42 | 89.17 |
| Bentuk + Tekstur | 35 | 71.25 | 72.92 | 80.42 |
| Warna + Bentuk + Tekstur | 77 | 83.75 | 84.17 | **92.92** |

**Model terbaik:** SVM RBF default dengan **Warna + Bentuk + Tekstur** (77 fitur), accuracy **92.92%**, F1-score macro **92.90%**, precision **92.90%**, dan recall **92.92%**. F1-score per kelas: `defect` 0.9412; `longberry` 0.9672; `peaberry` 0.9076; `premium` 0.9000. Pemilihan model terbaik di notebook menggunakan F1-score macro, lalu waktu total.

**KNN terbaik:** KNN K=5 dengan Warna + Bentuk + Tekstur, accuracy **84.17%** dan F1-score macro **83.84%**.

**Baseline piksel mentah.** Konfigurasi terbaik baseline:

| Model | Konfigurasi | Accuracy | F1-score macro |
|---|---|---:|---:|
| KNN (k=5) | 64px color | 58.33% | 55.77% |
| SVM | 32px color | 67.50% | 68.04% |

**Peningkatan dibanding baseline:**

| Model | Baseline | Fitur lengkap | Selisih accuracy |
|---|---:|---:|---:|
| KNN | 58.33% | 84.17% | +25.84 poin |
| SVM | 67.50% | 92.92% | +25.42 poin |

Catatan: pada accuracy baseline, terdapat nilai yang sama pada konfigurasi lain (KNN 58.33% juga pada 128px color dan 256px gray; SVM 67.50% juga pada 128px color). Konfigurasi di atas adalah yang dipilih notebook melalui `idxmax`.

**Temuan utama:**

- SVM mengungguli KNN pada ketujuh kombinasi fitur.
- Kombinasi Warna + Bentuk + Tekstur memberi accuracy tertinggi untuk ketiga model.
- Warna adalah kelompok fitur tunggal terbaik; tekstur adalah yang terendah.
- Pada eksperimen ini, penggunaan fitur warna, bentuk, dan tekstur menghasilkan accuracy lebih dari 25 poin lebih tinggi dibanding baseline piksel mentah.
- F1-score terendah pada model terbaik ada di kelas `premium` (0.9000) dan `peaberry` (0.9076).

## 5. Penulis

- Nur Ilhamsyah B
- Ahmad Fawsi Karim
- Muhammad Fadhlullah Khalilullah Taqwal Qulub
- Dyah Darma Andayani
#
