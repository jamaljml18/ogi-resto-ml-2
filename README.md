# Ogi Resto Traditional Machine Learning Pipeline (v6 — Python)

Komponen **Machine Learning tradisional** berbasis **Python 3.10+** untuk **Ogi Resto v6**. Pipeline ini dijalankan secara *batch* (terjadwal atau lewat CLI operasional) untuk menghasilkan:

1. **Segmentasi Pelanggan (K-Means pada fitur RFM)** — membantu admin memahami pola transaksi pelanggan di dashboard `/ogi`.
2. **Rekomendasi Menu Personal (Item-Based Collaborative Filtering & pembanding Implicit ALS vs Popularity Baseline)** — menyajikan daftar menu relevan pada bagian *"Rekomendasi untuk Anda"* di aplikasi pelanggan.

> Hasil training dipublikasikan secara atomik ke tabel `ml_*` pada **Supabase PostgreSQL**, lalu disajikan oleh **Backend Rust** dengan penyaringan ketersediaan menu harian secara *real-time*. Tidak diperlukan microservice API Python tambahan.

---

## 1. Arsitektur Batch ML

```text
Supabase PostgreSQL (orders, customers, menus, recommendation_events)
        |
   ogi_ml/data.py (ambil dataset tanpa PII nama/email; auto-load .env)
        |
   +----+--------------------------------------------------+
   |                                                       |
   v                                                       v
ogi_ml/rfm_segmentation.py                        ogi_ml/recommender.py
 - Agregasi RFM (Asia/Jakarta)                     - Baseline: Menu Populer
 - Clip outlier + log1p + StandardScaler           - Model Utama: Item-Based CF (Cosine)
 - Evaluasi K-Means k=2..5 (Silhouette)            - Pembanding: Implicit ALS (SVD/ALS)
 - Label bisnis pasca-inspeksi cluster             - Filter non-makanan (Alat Makan)
 - Kondisi < min pelanggan: "Belum Cukup Data"     - Evaluasi temporal (Recall@K, Precision@K)
   |                                                       |
   +----+--------------------------------------------------+
        |
   ogi_ml/pipeline.py (publikasi atomik ke ml_model_runs, ml_customer_segments,
                       ml_customer_recommendations + retensi run lama)
        |
   Backend Rust (GET /api/recommendations, /api/admin/ml/*)
     - Cek menu aktif & jadwal hari pilihan user secara live
     - Fallback otomatis ke Popularity Baseline jika pelanggan baru / model kosong
```

---

## 2. Struktur Modul

| Berkas | Fungsi Teknis |
| --- | --- |
| `ogi_ml/data.py` | Memuat `.env` lokal (dengan fallback otomatis ke `../backend/.env`), klien REST Supabase (`service_role`), filter transaksi valid, serta pembersihan PII (hanya memakai `customer_id` dan `menu_id`). |
| `ogi_ml/rfm_segmentation.py` | Rekayasa fitur **Recency, Frequency, Monetary** pada zona waktu `Asia/Jakarta`, penanganan outlier (persentil ke-99), `log1p` + `StandardScaler`, pemilihan jumlah cluster K-Means terbaik berbasis **Silhouette Score**, dan pemberian label bisnis pasca-inspeksi karakteristik centroid. |
| `ogi_ml/recommender.py` | Implementasi **Popularity Baseline**, **Item-Based Collaborative Filtering (Cosine Similarity)** dengan pembobotan frekuensi/kuantitas `log1p`, serta model pembanding **Implicit ALS** (`confidence = 1 + alpha * r_ui`). Mengecualikan kategori `Alat Makan` dan mempertahankan pembelian berulang khas makanan harian. |
| `ogi_ml/evaluation.py` | Evaluasi temporal bebas kebocoran data masa depan (*time-based train/test split* berdasarkan `cutoff_date`), menghitung `Recall@K`, `Precision@K`, dan `Catalog Coverage`, lalu membandingkan langsung Item-CF & ALS terhadap Popularity Baseline. |
| `ogi_ml/synthetic.py` | Generator dataset sintetis deterministik untuk reproduksi eksperimen portofolio dan pengujian lokal. Seluruh keluaran sintetis ditandai eksplisit `"is_synthetic": true` dan terpisah dari data produksi. |
| `ogi_ml/pipeline.py` | Antarmuka CLI (`train`, `evaluate`), *lock* sederhana pencegah job tumpang tindih, publikasi atomik (`is_active`), dan pembersihan retensi run lama. |
| `tests/test_ml_pipeline.py` | 5 unit test otomatis (akurasi RFM, anti future-leakage, cold-start/pelanggan baru, data terlalu sedikit, dan eksklusi `Alat Makan` + validitas rekomendasi berulang). |
| `requirements.txt` | Dependensi Python yang dapat direproduksi (`numpy`, `scipy`, `scikit-learn`, `pandas`, `requests`). |

---

## 3. Definisi Dataset & Aturan Bisnis ML

### Transaksi Valid
- **Diikutsertakan**: pesanan selesai di tabel `public.orders` yang memiliki `customer_id` valid, mencakup metode **Cash/Transfer lunas** maupun **Kasbon yang sah** (kasbon karyawan bukan transaksi gagal).
- **Dikecualikan**: pesanan yang masih di `waiting_payments` (belum dikonfirmasi bayar) atau dibatalkan, serta transaksi historis tanpa `customer_id` (pelanggan anonim tidak digabungkan otomatis hanya dari kesamaan nama).
- **Satuan Pesanan**: `Frequency` dihitung dari **jumlah pesanan unik** (`order_number` / `id`), bukan jumlah baris item menu.
- **Zona Waktu**: Seluruh kalkulasi `Recency` dan `cutoff_date` menggunakan `Asia/Jakarta` (WIB).
- **Non-Makanan**: Kategori `Alat Makan` dikeluarkan dari kandidat rekomendasi menu utama.
- **Pembelian Berulang**: Menu yang pernah dibeli pelanggan **tetap boleh direkomendasikan kembali**, karena makanan harian bersifat *repeat purchase*.

---

## 4. Instalasi & Konfigurasi

Prasyarat: **Python 3.10+**.

```powershell
cd ml
python -m pip install -r requirements.txt
```

Salin `.env.example` menjadi `.env` (jika `../backend/.env` sudah berisi `SUPABASE_URL` dan `SUPABASE_KEY`, `ogi_ml/data.py` otomatis menggunakannya sebagai fallback):

```dotenv
SUPABASE_URL=https://your-project-ref.supabase.co
SUPABASE_KEY=your_supabase_service_role_key
ML_ANALYSIS_WINDOW_DAYS=90
ML_TOP_K=6
ML_RETENTION_RUNS=10
```

| Variabel | Default | Fungsi |
| --- | --- | --- |
| `SUPABASE_URL` | — | URL project Supabase (wajib untuk `--source supabase`). |
| `SUPABASE_KEY` | — | Kunci `service_role` Supabase (wajib untuk baca `orders` & tulis tabel `ml_*`). |
| `ML_ANALYSIS_WINDOW_DAYS` | `90` | Periode jendela analisis RFM dalam hari. |
| `ML_TOP_K` | `6` | Jumlah kandidat rekomendasi yang disimpan per pelanggan. |
| `ML_RETENTION_RUNS` | `10` | Jumlah versi run lama yang dipertahankan sebelum dibersihkan. |

> Pastikan migrasi `../backend/migrations/011_ml_pipeline_tables.sql` sudah dijalankan di Supabase sebelum memakai opsi `--publish`.

---

## 5. Perintah Operasional CLI

Jalankan seluruh perintah dari dalam folder `ml/`:

```powershell
# 1. Evaluasi eksperimen pada data sintetis (tanpa menyentuh Supabase, ditandai is_synthetic: true)
python -m ogi_ml.pipeline evaluate --source synthetic --k 5

# 2. Evaluasi temporal pada data nyata Supabase (hanya baca & cetak metrik JSON)
python -m ogi_ml.pipeline evaluate --source supabase --k 5

# 3. Training + publikasi atomik ke Supabase (Item-Based CF + K-Means RFM)
python -m ogi_ml.pipeline train --source supabase --model item_cf --publish

# 4. Training pembanding menggunakan Implicit ALS
python -m ogi_ml.pipeline train --source supabase --model als --publish

# 5. Menjalankan seluruh unit tests ML
python -m unittest discover -s tests -v
```

### Penjadwalan Berkala (Opsional di VPS / Windows)
Pipeline cukup dijalankan 1× sehari (misalnya pukul `02:00 WIB`) lewat `cron` Linux atau *Windows Task Scheduler*:

```cron
0 2 * * * cd /opt/ogi/ml && /opt/ogi/ml/.venv/bin/python -m ogi_ml.pipeline train --source supabase --model item_cf --publish >> /var/log/ogi-ml.log 2>&1
```

---

## 6. Interpretasi Status & Batasan Model

- **Kondisi `insufficient_data` (Belum Cukup Data)**: Bila jumlah pelanggan bertransaksi valid masih terlalu sedikit untuk membentuk minimal 2 cluster yang bermakna, pipeline **tidak memaksakan K-Means** — melainkan memublikasikan status `insufficient_data` agar dashboard admin menampilkan pesan jujur (*"Belum Cukup Data"*) dan pelanggan tetap mendapat fallback **Menu Populer Tersedia**.
- **Cluster ID tidak bersifat tetap lintas retraining**: Nomor cluster (`0, 1, 2, ...`) dapat berpindah setelah retraining, sehingga label bisnis (*Pelanggan Rutin*, *Bernilai Tinggi*, *Perlu Diaktifkan Kembali*) selalu ditetapkan ulang berdasarkan inspeksi statistik centroid (`avg_recency`, `avg_frequency`, `avg_monetary`).
- **Keterbatasan Evaluasi Offline**: Metrik offline (`Recall@K`, `Precision@K`) mengukur kecocokan pada data historis tanpa histori lengkap stok/ketersediaan harian masa lampau, dan tidak otomatis membuktikan kenaikan omzet nyata. Dampak bisnis nyata diukur melalui funnel interaksi produksi (`impression → click → add_to_cart → purchase`) di tab **Analitik ML** portal admin.
- **Privasi & Etika**: Model tidak menyimpan email/nama lengkap di dataset fitur dan tidak membuat klaim preferensi alergi, halal, atau kesehatan dari pola pembelian semata.
