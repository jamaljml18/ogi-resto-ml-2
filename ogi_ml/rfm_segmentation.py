"""ML 1: Segmentasi Pelanggan menggunakan K-Means pada fitur RFM (Recency, Frequency, Monetary)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import parse_iso_date


def compute_rfm_features(
    customers: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    analysis_end_date: date,
    analysis_days: int = 90,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Menghitung fitur RFM per customer_id pada periode analisis [start, end].

    - Recency: hari sejak transaksi valid terakhir (Asia/Jakarta).
    - Frequency: jumlah order_number unik (bukan jumlah baris item).
    - Monetary: total nilai total_price transaksi valid.
    - Pelanggan tanpa transaksi valid dipisahkan ke `insufficient`.
    """
    start_date = analysis_end_date - timedelta(days=max(1, analysis_days))
    stats: dict[str, dict[str, Any]] = {}

    for ord_row in orders:
        cid = str(ord_row.get("customer_id") or "").strip()
        if not cid:
            continue
        odate = parse_iso_date(ord_row.get("order_date"))
        if odate is None or odate < start_date or odate > analysis_end_date:
            continue
        order_num = str(ord_row.get("order_number") or "").strip()
        if not order_num:
            continue
        total = max(0, int(ord_row.get("total_price") or 0))
        entry = stats.setdefault(
            cid,
            {"order_numbers": set(), "last_date": odate, "monetary": 0},
        )
        if order_num not in entry["order_numbers"]:
            entry["order_numbers"].add(order_num)
            entry["monetary"] += total
        if odate > entry["last_date"]:
            entry["last_date"] = odate

    all_customer_ids = {str(c["id"]).strip() for c in customers if c.get("id")} | set(stats.keys())
    active_rows: list[dict[str, Any]] = []
    insufficient_rows: list[dict[str, Any]] = []

    for cid in sorted(all_customer_ids):
        st = stats.get(cid)
        if not st or not st["order_numbers"]:
            insufficient_rows.append(
                {
                    "customer_id": cid,
                    "status": "insufficient_data",
                    "cluster_id": None,
                    "segment_label": "Belum Cukup Data",
                    "recency_days": None,
                    "frequency_orders": 0,
                    "monetary_total": 0,
                }
            )
            continue
        recency = max(0, (analysis_end_date - st["last_date"]).days)
        active_rows.append(
            {
                "customer_id": cid,
                "recency_days": recency,
                "frequency_orders": len(st["order_numbers"]),
                "monetary_total": int(st["monetary"]),
            }
        )

    return active_rows, insufficient_rows


def _assign_business_labels(cluster_stats: list[dict[str, Any]]) -> dict[int, tuple[str, str]]:
    """Memberi nama bisnis yang mudah dipahami admin berdasarkan karakteristik centroid,
    bukan asumsi nomor cluster tetap sama setelah retraining.
    """
    # Urutkan dari paling bernilai (frequency & monetary tinggi, recency rendah)
    def score(item: dict[str, Any]) -> float:
        return (item["avg_frequency"] * 2.0) + (item["avg_monetary"] / 25000.0) - (item["avg_recency"] * 0.12)

    ranked = sorted(cluster_stats, key=score, reverse=True)
    k = len(ranked)
    templates: dict[int, list[tuple[str, str]]] = {
        2: [
            ("Pelanggan Aktif & Rutin", "Sering memesan baru-baru ini dengan kontribusi transaksi lebih tinggi."),
            ("Pelanggan Sesekali", "Frekuensi pemesanan lebih rendah atau sudah cukup lama tidak memesan."),
        ],
        3: [
            ("Pelanggan Setia & Bernilai Tinggi", "Frekuensi tinggi, nilai transaksi besar, dan baru saja memesan."),
            ("Pelanggan Rutin", "Aktif memesan secara berkala dengan nilai transaksi menengah."),
            ("Pelanggan Sesekali / Perlu Perhatian", "Jarang memesan atau jeda transaksi terakhir cukup lama."),
        ],
        4: [
            ("Pelanggan Setia & Bernilai Tinggi", "Paling rutin memesan dengan total belanja tertinggi dan aktivitas terbaru."),
            ("Pelanggan Rutin", "Pemesanan stabil secara berkala dengan nilai belanja konsisten."),
            ("Pelanggan Sesekali", "Memesan sesekali dengan frekuensi dan nilai belanja moderat."),
            ("Berisiko Tidak Aktif", "Jeda sejak pesanan terakhir paling lama dan frekuensi rendah."),
        ],
        5: [
            ("Pelanggan Inti / VIP", "Aktivitas terbaru sangat tinggi dengan frekuensi & total belanja tertinggi."),
            ("Pelanggan Setia", "Pemesanan rutin dan konsisten sepanjang periode analisis."),
            ("Pelanggan Potensial", "Cukup baru memesan dengan peluang meningkat menjadi pelanggan rutin."),
            ("Pelanggan Sesekali", "Frekuensi pemesanan rendah dan nilai transaksi ringan."),
            ("Berisiko Tidak Aktif", "Sudah lama tidak melakukan transaksi pada periode analisis."),
        ],
    }
    chosen = templates.get(k, templates[4])
    mapping: dict[int, tuple[str, str]] = {}
    for idx, item in enumerate(ranked):
        label, desc = chosen[min(idx, len(chosen) - 1)]
        mapping[int(item["cluster_id"])] = (label, desc)
    return mapping


def train_rfm_kmeans(
    customers: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    analysis_end_date: date,
    analysis_days: int = 90,
    min_customers_for_clustering: int = 6,
    random_state: int = 42,
) -> dict[str, Any]:
    """Melatih K-Means RFM, membandingkan beberapa k dengan silhouette score,
    dan mengembalikan ringkasan segmen serta daftar pelanggan.
    """
    active_rows, insufficient_rows = compute_rfm_features(
        customers, orders, analysis_end_date=analysis_end_date, analysis_days=analysis_days
    )
    start_date = analysis_end_date - timedelta(days=max(1, analysis_days))

    if len(active_rows) < min_customers_for_clustering:
        # Jangan paksa clustering jika data terlalu sedikit
        all_rows = [
            {
                **r,
                "status": "insufficient_data",
                "cluster_id": None,
                "segment_label": "Belum Cukup Data",
            }
            for r in active_rows
        ] + insufficient_rows
        return {
            "status": "insufficient_data",
            "analysis_start_date": start_date.isoformat(),
            "analysis_end_date": analysis_end_date.isoformat(),
            "selected_k": 0,
            "candidates": [],
            "metrics": {
                "active_customers": len(active_rows),
                "insufficient_customers": len(insufficient_rows),
                "silhouette_score": None,
                "note": f"Minimal {min_customers_for_clustering} pelanggan bertransaksi valid diperlukan untuk clustering.",
            },
            "summaries": [
                {
                    "cluster_id": None,
                    "segment_label": "Belum Cukup Data",
                    "customer_count": len(all_rows),
                    "avg_recency": None,
                    "avg_frequency": 0.0,
                    "avg_monetary": 0.0,
                    "description": "Jumlah pelanggan bertransaksi valid belum mencukupi untuk membentuk segmen K-Means.",
                }
            ],
            "customer_segments": all_rows,
        }

    raw_matrix = np.array(
        [
            [
                float(r["recency_days"]),
                float(r["frequency_orders"]),
                float(r["monetary_total"]),
            ]
            for r in active_rows
        ],
        dtype=np.float64,
    )

    # Tangani outlier (clip p99) + log1p pada Frequency & Monetary + StandardScaler
    clipped = raw_matrix.copy()
    for col in range(3):
        hi = float(np.percentile(clipped[:, col], 99))
        clipped[:, col] = np.clip(clipped[:, col], 0.0, max(hi, 1.0))
    transformed = np.column_stack(
        [
            np.log1p(clipped[:, 0]),
            np.log1p(clipped[:, 1]),
            np.log1p(clipped[:, 2]),
        ]
    )
    scaled = StandardScaler().fit_transform(transformed)

    # Jika seluruh titik identik, hindari error silhouette
    unique_points = np.unique(np.round(scaled, 6), axis=0).shape[0]
    max_k = min(5, len(active_rows) - 1, unique_points)
    if max_k < 2:
        return {
            "status": "insufficient_data",
            "analysis_start_date": start_date.isoformat(),
            "analysis_end_date": analysis_end_date.isoformat(),
            "selected_k": 0,
            "candidates": [],
            "metrics": {
                "active_customers": len(active_rows),
                "insufficient_customers": len(insufficient_rows),
                "silhouette_score": None,
                "note": "Variasi fitur RFM terlalu kecil untuk membentuk lebih dari 1 cluster.",
            },
            "summaries": [{
                "cluster_id": None, "segment_label": "Belum Cukup Data",
                "customer_count": len(active_rows) + len(insufficient_rows),
                "avg_recency": None, "avg_frequency": 0.0, "avg_monetary": 0.0,
                "description": "Variasi fitur RFM belum cukup untuk membentuk cluster.",
            }],
            "customer_segments": [dict(r, status="insufficient_data", cluster_id=None,
                                       segment_label="Belum Cukup Data") for r in active_rows] + insufficient_rows,
        }

    candidates: list[dict[str, Any]] = []
    best_model: KMeans | None = None
    best_labels: np.ndarray | None = None
    best_score = -2.0
    best_k = 2

    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(scaled)
        counts = np.bincount(labels, minlength=k)
        min_cluster_size = int(counts.min())
        sil = float(silhouette_score(scaled, labels))
        # Penalti ringan jika ada cluster tunggal yang tidak stabil pada data >= 12 pelanggan
        stable = min_cluster_size >= 2 or len(active_rows) < 12
        candidates.append(
            {
                "k": k,
                "silhouette_score": round(sil, 4),
                "min_cluster_size": min_cluster_size,
                "cluster_sizes": [int(c) for c in counts],
                "stable": stable,
            }
        )
        adjusted = sil if stable else sil - 0.15
        if adjusted > best_score:
            best_score = adjusted
            best_k = k
            best_model = model
            best_labels = labels

    assert best_model is not None and best_labels is not None

    cluster_buckets: dict[int, list[dict[str, Any]]] = {}
    for row, cid_label in zip(active_rows, best_labels):
        cluster_buckets.setdefault(int(cid_label), []).append(row)

    cluster_stats = []
    for cl_id, members in cluster_buckets.items():
        cluster_stats.append(
            {
                "cluster_id": cl_id,
                "customer_count": len(members),
                "avg_recency": round(float(np.mean([m["recency_days"] for m in members])), 2),
                "avg_frequency": round(float(np.mean([m["frequency_orders"] for m in members])), 2),
                "avg_monetary": round(float(np.mean([m["monetary_total"] for m in members])), 2),
            }
        )

    label_map = _assign_business_labels(cluster_stats)

    summaries: list[dict[str, Any]] = []
    for st in sorted(cluster_stats, key=lambda x: x["customer_count"], reverse=True):
        lbl, desc = label_map[st["cluster_id"]]
        summaries.append({**st, "segment_label": lbl, "description": desc})

    if insufficient_rows:
        summaries.append(
            {
                "cluster_id": None,
                "segment_label": "Belum Cukup Data",
                "customer_count": len(insufficient_rows),
                "avg_recency": None,
                "avg_frequency": 0.0,
                "avg_monetary": 0.0,
                "description": "Pelanggan terdaftar yang belum memiliki transaksi valid pada periode analisis.",
            }
        )

    customer_segments: list[dict[str, Any]] = []
    for row, cl_id in zip(active_rows, best_labels):
        lbl, _ = label_map[int(cl_id)]
        customer_segments.append(
            {
                **row,
                "status": "segmented",
                "cluster_id": int(cl_id),
                "segment_label": lbl,
            }
        )
    customer_segments.extend(insufficient_rows)

    chosen_candidate = next(c for c in candidates if c["k"] == best_k)
    return {
        "status": "segmented",
        "analysis_start_date": start_date.isoformat(),
        "analysis_end_date": analysis_end_date.isoformat(),
        "selected_k": best_k,
        "candidates": candidates,
        "metrics": {
            "selected_k": best_k,
            "silhouette_score": chosen_candidate["silhouette_score"],
            "active_customers": len(active_rows),
            "insufficient_customers": len(insufficient_rows),
            "candidates": candidates,
        },
        "summaries": summaries,
        "customer_segments": customer_segments,
    }
