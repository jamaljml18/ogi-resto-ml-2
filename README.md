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
 - Evaluasi K-Means k=2..5 (Silhouette)            - Pembanding: Implicit ALS
 - Label bisnis pasca-inspeksi cluster             - Filter non-makanan (Alat Makan)
 - Kondisi < min pelanggan: "Belum Cukup Data"     - Evaluasi temporal (Recall@K, Precision@K, NDCG@K)
   |                                                       |
   +----+--------------------------------------------------+
        |
   ogi_ml/pipeline.py (publikasi atomik ke ml_model_runs, ml_customer_segments,
                       ml_menu_recommendations; tanpa retensi otomatis)
        |
   Backend Rust (GET /api/recommendations, /api/admin/ml/*)
     - Cek menu aktif & jadwal hari pilihan user secara live
     - Fallback otomatis ke Popularity Baseline jika pelanggan baru / model kosong
```

---

## 2. Study Case & Peta Implementasi Algoritma di Kode

Bagian ini menjelaskan **masalah bisnis (study case)**, **algoritma tradisional yang dipilih beserta alasannya**, dan **lokasi kode persis (berkas, fungsi/kelas, dan nomor baris)** tempat algoritma tersebut diimplementasikan.

### Study Case 1 — Segmentasi Pelanggan Katering Kantor (*Unsupervised Clustering*)

#### Masalah Bisnis
Pengelola katering kantor kesulitan membedakan pelanggan yang memesan rutin hampir setiap hari kerja, pelanggan bernilai belanja tinggi, pelanggan baru, dan pelanggan yang mulai jarang memesan. Data transaksi historis tidak memiliki label kelas (*unlabeled*), sehingga klasifikasi supervised tidak tepat digunakan.

#### Algoritma yang Digunakan: **K-Means Clustering pada Fitur RFM**
- **Rekayasa Fitur RFM** (zona waktu `Asia/Jakarta`, hanya transaksi valid yang memiliki `customer_id`):
  - **Recency ($R$)**: jumlah hari sejak transaksi valid terakhir hingga tanggal referensi.
  - **Frequency ($F$)**: jumlah **pesanan unik** dalam periode analisis (bukan jumlah baris item).
  - **Monetary ($M$)**: total nilai belanja valid (termasuk Cash/Transfer lunas dan Kasbon sah).
- **Pra-pemrosesan**:
  1. Pelanggan tanpa transaksi valid dipisahkan sebagai **`Belum Cukup Data`** agar tidak merusak centroid.
  2. Nilai ekstrem dipangkas (*clip*) pada persentil ke-99 (`np.percentile(..., 99)`).
  3. Transformasi $\log(1 + x)$ (`np.log1p`) untuk meredam *skewness* pada $R, F, M$.
  4. Standardisasi skala fitur menggunakan `StandardScaler` agar jarak Euclidean K-Means tidak didominasi oleh `Monetary` (satuan ribuan Rupiah).
- **Pemilihan Jumlah Cluster & Pelabelan**:
  - Membandingkan kandidat $k \in \{2, 3, 4, 5\}$ (sesuai ukuran data) menggunakan **Silhouette Score** (`silhouette_score`) dan kestabilan ukuran cluster.
  - Karena nomor cluster K-Means dapat berpindah setelah retraining, **label bisnis** (*Pelanggan Rutin & Bernilai Tinggi*, *Pelanggan Aktif Berkembang*, *Pelanggan Sesekali / Perlu Diaktifkan Kembali*) ditetapkan **pasca-inspeksi centroid** berdasarkan skor komposit $(F, M, -R)$.

#### Peta Lokasi Kode — Study Case 1 (RFM + K-Means)
| Tahap Algoritma | Berkas | Fungsi / Simbol | Baris |
| --- | --- | --- | --- |
| Filter transaksi valid & tanpa PII | `ogi_ml/data.py` | `load_supabase_dataset`, `jakarta_today`, `parse_iso_date` | **42–55, 142–186** |
| Perhitungan fitur $R, F, M$ per `customer_id` | `ogi_ml/rfm_segmentation.py` | `compute_rfm_features` | **15–81** |
| Penanganan kondisi data terlalu sedikit (`insufficient_data`) | `ogi_ml/rfm_segmentation.py` | `train_rfm_kmeans` (guard jumlah pelanggan) | **126–189** |
| Clipping outlier p99 + `np.log1p` + `StandardScaler` | `ogi_ml/rfm_segmentation.py` | `train_rfm_kmeans` | **191–204** |
| Training `KMeans(n_clusters=k, n_init=10)` & evaluasi `silhouette_score` | `ogi_ml/rfm_segmentation.py` | `train_rfm_kmeans` | **226–254** |
| Pemberian nama segmen bisnis pasca-inspeksi centroid | `ogi_ml/rfm_segmentation.py` | `_assign_business_labels` | **84–123** |
| Penyajian ringkasan & daftar segmen untuk dashboard admin | `../backend/src/ml_store.rs` | Endpoint `GET /api/admin/ml/segments` | *(sisi Rust)* |

---

### Study Case 2 — Rekomendasi Menu Harian Personal (*Implicit-Feedback Recommender*)

#### Masalah Bisnis
Pelanggan katering harian cenderung memiliki preferensi lauk dan karbohidrat berulang, tetapi pilihan menu berubah mengikuti jadwal hari (`Senin`–`Minggu`). Sistem rekomendasi harus:
1. Menampilkan menu relevan yang **benar-benar aktif & tersedia pada hari pilihan pelanggan**.
2. **Mengecualikan item non-makanan** (`Alat Makan`, misalnya sendok/garpu).
3. Tetap mengizinkan rekomendasi menu yang **pernah dibeli** (karena makanan adalah *repeat purchase*).
4. Memiliki **fallback jujur** ke menu populer bagi pelanggan baru (*cold-start*) atau saat data belum cukup.

#### Algoritma yang Digunakan (3 Model Dibandingkan Secara Adil)
1. **Baseline — Popularity Baseline (`PopularityBaseline`)**:
   - Menghitung skor popularitas menu dari total kuantitas dan frekuensi pesanan historis seluruh pelanggan. Digunakan sebagai tolok ukur (*benchmark*) wajib sekaligus *fallback* *cold-start*.
2. **Model Utama — Item-Based Collaborative Filtering (`ItemBasedCFRecommender`)**:
   - Membangun matriks interaksi pelanggan–menu $R \in \mathbb{R}^{|U| \times |I|}$ dengan pembobotan sinyal pembelian implisit $r_{ui} = \log(1 + \text{total\_qty}_{ui})$ agar satu pesanan berjumlah besar tidak mendominasi pola selera.
   - Menghitung kemiripan antar-menu berbasis pola pembelian bersama menggunakan **Cosine Similarity**:
     $$\text{sim}(i, j) = \frac{\mathbf{r}_{\cdot i} \cdot \mathbf{r}_{\cdot j}}{\|\mathbf{r}_{\cdot i}\|_2 \|\mathbf{r}_{\cdot j}\|_2}$$
   - Skor kandidat menu $j$ untuk pelanggan $u$: $\hat{s}_{uj} = \sum_{i} r_{ui} \cdot \text{sim}(i, j) + \beta \cdot r_{uj}$ dengan `repeat_boost` ($\beta = 0.35$) karena pembelian ulang makanan merupakan sinyal preferensi yang sah.
3. **Model Pembanding — Implicit Alternating Least Squares (`ImplicitALSRecommender`)**:
   - Memodelkan interaksi pembelian sebagai *implicit feedback* dengan tingkat kepercayaan (*confidence*) $c_{ui} = 1 + \alpha \cdot r_{ui}$ dan preferensi biner $p_{ui} = \mathbb{I}(r_{ui} > 0)$.
   - Mengoptimalkan faktor laten pelanggan $X$ dan item $Y$ secara bergantian (*Alternating Least Squares*) dengan regularisasi L2 ($\lambda$) untuk menangani matriks interaksi yang *sparse* saat data mulai membesar.

#### Peta Lokasi Kode — Study Case 2 (Rekomendasi & Evaluasi Temporal)
| Tahap Algoritma | Berkas | Kelas / Fungsi | Baris |
| --- | --- | --- | --- |
| Eksklusi item non-makanan (`Alat Makan`) | `ogi_ml/data.py` | `is_food_menu` | **56–60** |
| Pembentukan matriks interaksi `log1p(total_qty)` | `ogi_ml/recommender.py` | `build_interaction_matrix` | **13–53** |
| **Model 1**: Popularity Baseline | `ogi_ml/recommender.py` | `PopularityBaseline` (`fit`, `recommend`) | **56–88** |
| **Model 2**: Item-Based CF (`cosine_similarity` + `repeat_boost`) | `ogi_ml/recommender.py` | `ItemBasedCFRecommender` (`fit`, `recommend`) | **91–165** |
| **Model 3**: Implicit ALS (`c_ui = 1 + alpha * r_ui`, L2 ALS) | `ogi_ml/recommender.py` | `ImplicitALSRecommender` (`fit`, `recommend`) | **168–269** |
| Agregasi minat menu per segmen RFM untuk admin | `ogi_ml/recommender.py` | `compute_segment_menu_affinity` | **272–315** |
| Pembagian train/test temporal (anti *future leakage*) | `ogi_ml/evaluation.py` | `split_orders_by_cutoff`, `_ground_truth_by_customer` | **17–51** |
| Kalkulasi `Recall@K`, `Precision@K`, `Catalog Coverage`, & `NDCG@K` | `ogi_ml/evaluation.py` | `_evaluate_recommender`, `evaluate_temporal_models` | **54–156** |
| Orkestrasi training & publikasi atomik per model | `ogi_ml/pipeline.py` | `run_offline_pipeline`, `publish_to_supabase`, `main` | **23–209** |
| Filter ketersediaan harian live & fallback populer | `../backend/src/ml_store.rs` | `filter_and_hydrate_ml_recommendations`, `build_popular_fallback_recommendations` | **111–310** |

#### Contoh Hasil Evaluasi Reproduksibel (Dataset Sintetis — `is_synthetic: true`)
Hasil berikut dijalankan melalui `python -m ogi_ml.pipeline evaluate --source synthetic --k 5` untuk membuktikan cara kerja algoritma secara reproduksibel (**bukan** klaim performa pada pelanggan nyata):

| Komponen / Model | Metrik (Data Sintetis, `K=5`) | Catatan |
| --- | --- | --- |
| RFM K-Means | `k = 3`, Silhouette = `0.57` | Membentuk 3 segmen jelas sesuai profil sintetis. |
| Popularity Baseline | `Recall@5 = 0.4318`, `NDCG@5 = 0.4493` | Tolok ukur menu paling populer secara global. |
| Item-Based CF (Cosine) | `Recall@5 = 1.0000`, `NDCG@5 = 0.9859` | Mengungguli baseline pada pola pembelian berulang sintetis. |
| Implicit ALS | `Recall@5 = 1.0000`, `NDCG@5 = 0.9806` | Kompetitif sebagai model pembanding saat interaksi memadai. |

Evaluasi sintetis ini mencakup 22 pelanggan uji dengan paket selera tetap berisi empat menu, sementara evaluasi meminta lima rekomendasi; kondisi tersebut membuat Recall@5 sempurna lebih mudah dicapai. Kesamaan metrik agregat tidak berarti prediksi identik: himpunan top-5 sama pada 9 dari 22 pelanggan, tetapi urutan top-5 tidak sama untuk satu pun pelanggan uji.

Seed tetap mendukung reproduksibilitas; keterbatasannya terletak pada pola data yang sederhana dan stabil. Hasil ini merupakan sanity check pipeline, bukan bukti performa produksi, kesetaraan algoritma, atau signifikansi keunggulan model. `repeat_boost` hanya digunakan Item-Based CF, bukan ALS; pengaruhnya belum diukur melalui eksperimen ablasi.

NDCG@5 membedakan kualitas urutan pada eksperimen ini: Item-CF `0.9859` dan ALS `0.9806`. Selisih tersebut belum membuktikan keunggulan pada data nyata.

- **Recall@K:** proporsi menu relevan periode test yang tercakup dalam top-K, dirata-ratakan per pelanggan.
- **Precision@K:** jumlah menu relevan unik yang direkomendasikan dibagi jumlah prediksi yang dikembalikan (maksimal K), lalu dirata-ratakan per pelanggan. Jika model mengembalikan kurang dari K item, penyebut mengikuti jumlah tersebut; prediksi kosong bernilai nol.
- **Coverage@K:** jumlah menu unik yang direkomendasikan kepada seluruh pelanggan uji dibagi ukuran katalog makanan aktif.
- **NDCG@K:** kualitas urutan dengan relevansi biner dari pembelian periode test. DCG menjumlahkan `rel_i / log2(i + 1)` untuk posisi mulai 1; IDCG menempatkan `min(K, jumlah menu relevan)` menu relevan di urutan teratas. Nilai pelanggan dirata-ratakan lalu dibulatkan empat desimal. Menu duplikat tetap menempati posisi aslinya dan hanya kemunculan pertama yang memperoleh kredit. Prediksi kosong bernilai nol; pelanggan tanpa ground truth relevan dikecualikan dari seluruh rata-rata per pelanggan.

Ground truth berasal dari pembelian dalam periode test, bukan label klik atau bukti kausal. NDCG tidak membuktikan peningkatan klik atau penjualan. Evaluasi juga menggunakan status aktif menu saat ini, karena histori ketersediaan harian belum tersimpan.

Output `evaluation.top_k_comparison.item_cf_vs_implicit_als` menyimpan `evaluated_customers`, `identical_sets`, dan `identical_rankings` pada pelanggan, cutoff, katalog, dan K yang sama, tanpa mencantumkan ID pelanggan.

*(Pada data Supabase awal yang belum memiliki cukup transaksi ber-`customer_id`, pipeline melaporkan `status: "insufficient_data"` secara jujur dan sistem otomatis menggunakan fallback menu populer live.)*

---

## 3. Struktur Modul Lengkap

| Berkas | Fungsi Teknis |
| --- | --- |
| `ogi_ml/data.py` | Memuat `.env` lokal (fallback otomatis ke `../backend/.env`), klien REST Supabase (`service_role`), filter transaksi valid, serta pembersihan PII. |
| `ogi_ml/rfm_segmentation.py` | Rekayasa fitur RFM (`Asia/Jakarta`), clipping outlier p99, `log1p`, `StandardScaler`, pemilihan cluster K-Means via Silhouette Score, dan label bisnis pasca-inspeksi. |
| `ogi_ml/recommender.py` | Implementasi `PopularityBaseline`, `ItemBasedCFRecommender` (Cosine Similarity), `ImplicitALSRecommender`, dan `compute_segment_menu_affinity`. |
| `ogi_ml/evaluation.py` | Split temporal bebas kebocoran data masa depan, `Recall@K`, `Precision@K`, `Catalog Coverage`, dan `NDCG@K`. |
| `ogi_ml/synthetic.py` | Generator dataset sintetis deterministik bertanda eksplisit `"is_synthetic": true` untuk reproduksi eksperimen dan pengujian lokal. |
| `ogi_ml/pipeline.py` | CLI (`train`, `evaluate`), publikasi atomik per model, dan penolakan publikasi bersamaan melalui indeks database. Retensi otomatis belum tersedia. |
| `tests/test_*.py` | 30 unit test otomatis (akurasi RFM, anti future-leakage, pelanggan baru, data terlalu sedikit, eksklusi `Alat Makan`, dan validitas rekomendasi berulang). |
| `requirements.txt` | Dependensi Python (`numpy`, `scipy`, `scikit-learn`, `pandas`, `requests`). |

---

## 4. Instalasi & Konfigurasi

Prasyarat: **Python 3.10+**.

```powershell
cd ml
python -m pip install -r requirements.txt
```

Salin `.env.example` menjadi `.env` (jika `../backend/.env` sudah berisi `SUPABASE_URL` dan `SUPABASE_KEY`, `ogi_ml/data.py` otomatis memakainya sebagai fallback):

```dotenv
SUPABASE_URL=https://your-project-ref.supabase.co
SUPABASE_KEY=your_supabase_service_role_key
ML_ANALYSIS_DAYS=90
ML_TOP_K=6

```

| Variabel | Default | Fungsi |
| --- | --- | --- |
| `SUPABASE_URL` | — | URL project Supabase (wajib untuk `--source supabase`). |
| `SUPABASE_KEY` | — | Kunci `service_role` Supabase (server-only). |
| `ML_ANALYSIS_DAYS` | `90` | Jendela periode analisis RFM dalam hari. |
| `ML_TOP_K` | `6` | Jumlah kandidat rekomendasi yang disimpan per pelanggan. |


> Pastikan migrasi `../backend/migrations/011_ml_pipeline_tables.sql` sudah dijalankan di Supabase sebelum menggunakan `--publish`.

---

## 5. Perintah Operasional CLI & Penjadwalan

```powershell
# 1. Reproduksi eksperimen pada dataset sintetis (is_synthetic: true, tidak menulis ke Supabase)
python -m ogi_ml.pipeline evaluate --source synthetic --k 5

# 2. Evaluasi temporal pada data nyata Supabase
python -m ogi_ml.pipeline evaluate --source supabase --k 5

# 3. Training & publikasi atomik (Item-Based CF + K-Means RFM)
python -m ogi_ml.pipeline train --source supabase --model item_cf --publish

# 4. Training model pembanding (Implicit ALS + K-Means RFM)
python -m ogi_ml.pipeline train --source supabase --model implicit_als --publish

# 5. Menjalankan seluruh 30 unit test ML
python -m unittest discover -s tests -v
```

Contoh penjadwalan harian di VPS (`crontab -e`, pukul `02:00 WIB`):

```cron
0 2 * * * cd /opt/ogi/ml && flock -n /tmp/ogi-ml.lock /opt/ogi/ml/.venv/bin/python -m ogi_ml.pipeline train --source supabase --model item_cf --publish >> /var/log/ogi-ml.log 2>&1
```

---

## 6. Batasan Model & Prinsip Evaluasi Jujur

- **Kondisi `insufficient_data`**: Pipeline tidak memaksakan pembentukan cluster ketika jumlah pelanggan aktif belum mencukupi; status `insufficient_data` dipublikasikan agar dashboard admin tampil jujur dan pelanggan tetap mendapat fallback menu populer.
- **Label cluster tidak terikat nomor ID**: Setiap retraining mengevaluasi ulang centroid sehingga nama bisnis tetap akurat meskipun indeks cluster berubah.
- **Keterbatasan Evaluasi Offline**: Metrik `Recall@K` dan `Precision@K` dihitung tanpa histori lengkap perubahan stok/jadwal masa lalu, dan hasil offline yang bagus tidak otomatis berarti kenaikan penjualan nyata. Dampak bisnis nyata dipantau melalui funnel event (`impression → click → add_to_cart → purchase`) di portal admin `/ogi`.
- **Privasi & Etika**: Dataset fitur tidak menyimpan nama lengkap/email (hanya `customer_id`), dan rekomendasi tidak pernah membuat klaim preferensi alergi, halal, atau kesehatan hanya dari riwayat pembelian.


Perbaikan operasional:
- `--k` (default 5) mengatur evaluasi; `--top-k` / `ML_TOP_K` (default 6) mengatur kandidat yang disimpan.
- `--days` / `ML_ANALYSIS_DAYS` (default 90); `.env` dimuat sebelum default dibaca, argumen CLI paling diutamakan.
- Dataset dipaginasi dengan urutan stabil dan cutoff `created_at`; kegagalan halaman menghentikan publikasi. Ini bukan snapshot transaksi database penuh: jalankan pada waktu tenang agar perubahan histori tidak terjadi selama ekstraksi.
- Retensi otomatis belum diimplementasikan. `ML_RETENTION_RUNS` tidak digunakan. Jangan menghapus run aktif.
- Indeks unik `status=running` menolak publikasi bersamaan per model, tetapi tidak mengunci seluruh proses training. Di VPS gunakan `flock -n /tmp/ogi-ml.lock` sebelum perintah Python.
- Jika job mati dan run tertinggal `running`, pastikan prosesnya sudah berhenti. Tinjau run_id di dashboard database, lalu tandai hanya run itu `failed`, `is_active=false` melalui akun operator sebelum menjalankan ulang. Jangan mengubah run aktif yang valid.
- Migrasi 013 diperlukan untuk analytics pembelian terverifikasi. Event purchase lama tetap disimpan, tetapi tidak dihitung pada funnel baru.


## Training di PC dengan skrip folder train

Panduan lengkap: [train/README.md](train/README.md).

```powershell
# Dari folder ml, sekali untuk menyiapkan dependency
.\train\setup.ps1
# Seluruh unit test, pemuatan data, evaluasi, training, dan simpan hasil lokal
.\train\train.ps1
# Setelah meninjau report.json, publikasikan snapshot run yang dipilih
.\train\publish.ps1 -Artifact '.\train\artifacts\RUN_YANG_DIPILIH\artifact.json'
```

Training tidak mempublikasikan otomatis. Snapshot JSON beserta report/checksum disimpan di train/artifacts/ (diabaikan Git). Publish menggunakan hasil yang sama tanpa training ulang, menolak data sintetis dan project Supabase yang berbeda, serta menyimpan published.json setelah berhasil. Backend VPS langsung membaca hasil aktif; tidak perlu upload model atau restart. CLI lama `python -m ogi_ml.pipeline ...` tetap tersedia, tetapi alur terpisah ini memakai `train/run_pipeline.py`.


### Langkah lengkap: hasil training sampai masuk Supabase

Jalankan perintah berikut dari folder `6/ml`. Jika memakai virtual environment hasil `setup.ps1`, aktifkan terlebih dahulu dengan `.\.venv\Scripts\Activate.ps1`, lalu gunakan `python` dari environment tersebut.

1. **Siapkan koneksi.** Pastikan `6/ml/.env` berisi `SUPABASE_URL` dan `SUPABASE_KEY` berupa service_role key milik project tujuan. Key ini hanya untuk proses Python di PC; jangan masukkan ke frontend atau bagikan isinya. Pastikan migrasi tabel ML yang diperlukan sudah diterapkan (lihat bagian instalasi di atas).

2. **Training menggunakan data nyata dari Supabase.**

   ```powershell
   python -B train/run_pipeline.py train --source supabase --model item_cf
   ```

   Skrip menjalankan unit test, mengambil data Supabase, mengevaluasi model, melatih segmentasi serta rekomendasi, kemudian menyimpan hasil lokal. Tahap ini belum memperbarui hasil aktif di Supabase. Gunakan `--model implicit_als` jika ingin menerbitkan hasil model pembanding ALS.

3. **Pilih dan tinjau hasil run.** Terminal menampilkan lokasi `artifact.json` yang baru dibuat. Folder tersebut berisi:

   ```text
   train/artifacts/NAMA_FOLDER_RUN/
   ??? artifact.json   # Snapshot lengkap hasil yang akan dipublikasikan
   ??? report.json     # Ringkasan data, segmentasi, dan metrik evaluasi
   ??? manifest.json   # Checksum untuk memeriksa integritas artifact
   ```

   Buka `report.json` dari run yang sama. Periksa sumber data, jumlah data, status RFM, serta Recall, Precision, Coverage, dan NDCG pada bagian `evaluation.models`. Jika data belum cukup, status tersebut bukan bukti model sudah berkualitas; jangan menilai kelayakan hanya dari satu angka. Jangan mengedit artifact atau manifest secara manual.

4. **Publikasikan snapshot yang sudah ditinjau.** Ganti `NAMA_FOLDER_RUN` dengan nama folder persis dari langkah sebelumnya:

   ```powershell
   python -B train/run_pipeline.py publish --artifact "train/artifacts/NAMA_FOLDER_RUN/artifact.json"
   ```

   Pilih `artifact.json`, bukan `report.json`. Perintah ini mengirim hasil tersimpan tanpa mengambil dataset atau melatih ulang. Project tujuan harus sama dengan project saat training. Hasil dari `--source synthetic` ditolak untuk publikasi.

5. **Pastikan berhasil.** Terminal menampilkan pesan publikasi selesai dan file `published.json` muncul di folder run yang sama. File ini mencatat ID run (`rfm_run_id`, `rec_run_id`), waktu, dan tujuan publikasi. Muat ulang portal admin `/ogi` pada Analitik ML, cocokkan versi/ID run yang tersedia dengan bukti publikasi, lalu periksa rekomendasi pelanggan.

Supabase menyimpan hasil segmentasi dan daftar rekomendasi yang dihitung pipeline, bukan file bobot estimator seperti `.pkl`. Backend VPS membaca hasil aktif tersebut; pembaruan hasil ML ini tidak membutuhkan SCP, build Rust, atau restart backend. NDCG baru tersedia di laporan/JSON evaluasi; belum ada tampilan khusus NDCG di dashboard.

Untuk pembaruan berikutnya, ulangi training lalu publikasikan artifact dari run baru. Artifacts lama tanpa NDCG tetap kompatibel, tetapi tidak otomatis memperoleh metrik baru.

Jika publikasi gagal atau koneksi terputus, periksa status run di Supabase sebelum mengulang: publikasi RFM dan rekomendasi dilakukan secara atomik per model, sehingga salah satunya mungkin sudah berhasil. Tidak adanya `published.json` saja belum membuktikan database belum berubah. Panduan penanganan kegagalan tersedia di [train/README.md](train/README.md#9-jika-proses-gagal).
