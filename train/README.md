# Training Ogi Resto di PC

Folder ini mengoperasikan algoritma yang sudah ada pada `../ogi_ml`. Urutannya: unit test, ambil data, evaluasi temporal, training RFM dan rekomendasi, simpan hasil lokal, tinjau, kemudian publikasikan hasil yang sama ke Supabase. Backend VPS membaca hasil aktif dari Supabase; pembaruan rutin ini tidak membutuhkan upload model ke VPS atau restart backend.

## Isi folder ml

| Lokasi                       | Fungsi                                                                 |
| ---------------------------- | ---------------------------------------------------------------------- |
| `ogi_ml/data.py`             | Konfigurasi dan pengambilan transaksi Supabase dengan pagination.      |
| `ogi_ml/rfm_segmentation.py` | Fitur RFM dan K-Means.                                                 |
| `ogi_ml/recommender.py`      | Popularity baseline, Item-CF, Implicit ALS, dan minat menu per segmen. |
| `ogi_ml/evaluation.py`       | Evaluasi rekomendasi berdasarkan pemisahan waktu.                      |
| `ogi_ml/pipeline.py`         | Pipeline inti dan publikasi ke database. CLI lama tetap tersedia.      |
| `ogi_ml/synthetic.py`        | Dataset sintetis untuk latihan tanpa data pelanggan nyata.             |
| `tests/`                     | Unit test dan regression test.                                         |
| `requirements.txt`           | Versi dependency Python.                                               |
| `.env.example`               | Contoh konfigurasi; `.env` pribadi tidak masuk Git.                    |
| `train/`                     | Skrip pengoperasian dari PC dan panduan ini.                           |

## 1. Setup sekali di Windows PowerShell

Gunakan Python 3.10 atau 3.11 untuk dependency yang dipin saat ini.

```powershell
cd E:\Antigravity\Catering\6\ml
.\train\setup.ps1
```

Jika Python Anda 3.11:

```powershell
.\train\setup.ps1 -PythonVersion 3.11
```

Setup membuat `.venv` bila belum ada dan memasang `requirements.txt`. Tidak mengubah `.env` atau menghubungi database. Skrip lainnya otomatis memilih Python dari `.venv`; `-Python C:\path\python.exe` dapat digunakan untuk memilih interpreter lain.

Jika PowerShell menolak eksekusi skrip, gunakan perintah per-proses berikut tanpa mengubah kebijakan sistem:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\train\setup.ps1
```

Alternatif manual:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Konfigurasi Supabase

Periksa `ml/.env` (jangan menimpa file yang sudah berisi konfigurasi):

```dotenv
SUPABASE_URL=https://PROJECT_ANDA.supabase.co
SUPABASE_KEY=KUNCI_SERVICE_ROLE_ANDA
ML_ANALYSIS_DAYS=90
ML_TOP_K=6
```

URL harus project yang sama dengan backend VPS. Key rahasia tidak boleh masuk Git/frontend. Loader juga mendukung fallback ke `../backend/.env`. Artifact hanya menyimpan origin project untuk mencegah publikasi salah tujuan, tanpa service key.

Pastikan migrasi database 009?013 diterapkan sesuai urutan untuk aplikasi v6. Data training saat ini hanya mengambil orders dengan customer_id; jumlah aktivitas website bukan jumlah sampel ML. Data legacy yang belum dipetakan admin tidak otomatis masuk training.

## 3. Latihan tanpa mengubah produksi

```powershell
.\train\train.ps1 -Source synthetic
```

Ini menjalankan seluruh unit test lalu pipeline sintetis dan menyimpan hasil lokal. Hasil sintetis selalu ditolak oleh skrip publish.

## 4. Training rutin dengan satu perintah

```powershell
.\train\train.ps1
```

Default: Supabase, Item-CF, analisis RFM 90 hari, evaluasi K=5, kandidat rekomendasi 6. Skrip menjalankan seluruh rangkaian dan tidak mempublikasikan otomatis.

Untuk konfigurasi lain:

```powershell
.\train\train.ps1 -Source supabase -Model implicit_als -Days 90 -K 5 -TopK 6
```

`-SkipTests` hanya untuk sengaja melewati test setelah pemeriksaan sebelumnya. PowerShell mempunyai default eksplisit `-Days 90 -TopK 6`; bila ingin mengikuti default environment secara langsung, gunakan CLI Python di bagian 8 tanpa opsi tersebut.

## 5. Meninjau hasil lokal

Terminal menampilkan path lengkap, misalnya:

```text
train/artifacts/20261210T020000000000Z-ab12cd34/
  artifact.json     # Snapshot hasil RFM dan rekomendasi yang siap diterbitkan
  report.json       # Metrik, jumlah data, periode, konfigurasi, dan ringkasan segmen
  manifest.json     # Checksum SHA-256 artifact untuk mendeteksi perubahan file
```

Folder ini diabaikan Git karena hasil personal berisi customer_id. Jangan membagikan artifact pelanggan ke portofolio publik. Artifact berupa JSON hasil komputasi, bukan pickle atau bobot estimator: cukup untuk menerbitkan hasil ke aplikasi, tetapi tidak digunakan untuk inferensi pelanggan baru di PC. Pelanggan baru tetap memperoleh fallback hingga training berikutnya.

Periksa pada `report.json`:

- `is_synthetic`: harus false untuk publikasi nyata.
- `row_counts`: jumlah pesanan, pelanggan, dan menu yang terbaca.
- `rfm_status`, `rfm_metrics`, dan `rfm_summaries`: kecukupan dan karakteristik kelompok.
- `evaluation`: train/test orders, evaluated_customers, Recall@K, Precision@K, serta perbandingan baseline, Item-CF dan ALS.
- `config`: model, days, k, top_k.

`insufficient_data` bukan instalasi gagal; model mungkin memerlukan tambahan pelanggan/transaksi atau variasi data. Skor tinggi pada test sangat kecil belum membuktikan kualitas produksi. Pipeline tidak mengambil keputusan go/no-go otomatis. Tinjau hasil sebelum publish.

Jika hanya ingin evaluasi dan laporan lokal:

```powershell
.\train\evaluate.ps1 -Source supabase
```

Evaluasi tetap menggunakan pipeline inti yang juga menghitung snapshot training. Perintah ini tidak menjalankan ulang unit test dan tidak mempublikasikan database.

## 6. Publikasi hasil yang sudah ditinjau

Pilih path artifact dari run yang Anda tinjau (ganti contoh di bawah):

```powershell
.\train\publish.ps1 -Artifact '.\train\artifacts\20261210T020000000000Z-ab12cd34\artifact.json'
```

Langkah ini menulis hasil ke Supabase produksi sesuai `.env`. Tidak mengambil dataset baru dan tidak melakukan training ulang. Skrip memeriksa checksum, sumber data nyata, project tujuan yang sama, dan bukti publikasi lokal sebelumnya.

Jika berhasil akan muncul:

```text
published.json  # rfm_run_id, rec_run_id, waktu dan tujuan publikasi
```

Satu artifact yang sudah memiliki published.json tidak diterbitkan ulang. Untuk pembaruan berikutnya buat run training baru. Jangan mengedit artifact/manifest secara manual. Checksum melindungi dari perubahan tidak sengaja, bukan tanda tangan keamanan.

## 7. Memeriksa hasil di aplikasi/VPS

1. Buka portal admin `/ogi` dan tab Analitik ML.
2. Cocokkan waktu/versi model dan run_id dengan published.json.
3. Login pelanggan dan muat ulang menu. Backend mengambil hasil aktif dari Supabase serta menyaring ketersediaan menu.
4. Tidak perlu SCP, git pull, build Rust, atau restart VPS untuk pembaruan hasil ML saja. Jika kode aplikasi berubah, deployment kode tetap dilakukan terpisah.
5. PC boleh dimatikan setelah publikasi selesai. Bot WhatsApp di PC tetap membutuhkan PC menyala untuk menerima laporan otomatis.

## 8. Alternatif CLI Python lintas platform

Jalankan dari folder `ml`:

```powershell
python -B train/run_pipeline.py evaluate --source synthetic
python -B train/run_pipeline.py train --source supabase --model item_cf
python -B train/run_pipeline.py publish --artifact 'train/artifacts/RUN_YANG_DIPILIH/artifact.json'
```

CLI membaca ML_ANALYSIS_DAYS/ML_TOP_K dan argumen CLI mengalahkan environment. Gunakan interpreter `.venv` bila tersedia. Evaluasi dan training dapat memakai `--output-dir` lain; jika diubah, pastikan hasil pelanggan tetap tidak masuk Git. Default `train/artifacts/` sudah diabaikan.

## 9. Jika proses gagal

- Unit test gagal: training berhenti sebelum mengambil data Supabase.
- Pengambilan data/training gagal: tidak ada publikasi produksi; periksa error dan ulangi setelah diperbaiki.
- Project berbeda: periksa `.env`, jangan mengubah target_project pada artifact.
- Checksum tidak cocok: gunakan artifact asli atau ulangi training.
- Lock ditemukan: pastikan proses sebelumnya benar-benar berhenti, lalu hapus hanya training.lock/publish.lock yang disebut dalam error. Jangan menjalankan proses bertumpuk.
- Publikasi RFM dan rekomendasi atomik per model, bukan satu transaksi gabungan. Jika terputus, salah satu model mungkin sudah aktif. Periksa ml_model_runs di Supabase sebelum mencoba ulang. Indeks running mencegah publikasi bersamaan; run yang tertinggal perlu ditinjau operator sesuai README utama.
- Jika database berhasil dipublikasikan tetapi penyimpanan published.json gagal/PC mati, bukti lokal mungkin tidak ada. Cocokkan rfm_version/rec_version artifact dengan ml_model_runs sebelum mencoba ulang agar tidak membuat run duplikat.
- Snapshot hasil tidak memasukkan transaksi setelah waktu training; training berikutnya mengambil data terbaru.

Jadwal awal dapat mingguan, disesuaikan pertumbuhan transaksi. Tidak perlu menjalankan training setiap pesanan masuk.

## 10. Membaca evaluasi urutan rekomendasi

Run baru menyertakan `evaluation.models.<model>.ndcg_at_K` pada `report.json` dan `artifact.json`, bersama Recall, Precision, dan Coverage. NDCG menilai apakah menu yang dibeli pada periode test muncul di urutan teratas. `evaluation.top_k_comparison.item_cf_vs_implicit_als` menunjukkan jumlah pelanggan uji dengan himpunan dan urutan top-K identik. Angka sintetis merupakan sanity check; tidak membuktikan dampak klik atau penjualan.

Artifacts lama tanpa NDCG tetap dapat dibaca dan dipublikasikan sesuai aturan yang sudah ada; file historis tidak ditulis ulang. Untuk mendapat metrik baru, buat run baru. Publikasi meneruskan JSON evaluasi ke kolom `metrics` yang sudah ada, sehingga penambahan ini tidak memerlukan migrasi database atau deployment backend. NDCG belum ditambahkan sebagai tampilan khusus pada dashboard.

Dokumentasi portofolio utama berada di `../docs/PORTOFOLIO_ML_OGI_RESTO.md` (relatif terhadap folder `ml`), dengan salinan di `../backend/docs/project-guides/PORTOFOLIO_ML_OGI_RESTO.md`. Keduanya diperbarui pada bagian hasil evaluasi ini; struktur dan tautan lain tetap mengikuti masing-masing dokumen.

cd E:\Antigravity\Catering\6\ml
.\.venv\Scripts\Activate.ps1

python -B train/run_pipeline.py train --source supabase --model item_cf

python -B train/run_pipeline.py publish --artifact "train/artifacts/NAMA_FOLDER_RUN/artifact.json"
