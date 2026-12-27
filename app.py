"""
app.py
======
Backend FastAPI untuk Aplikasi Web Sistem Rekomendasi Musik berbasis Aljabar Matriks.

Menjalankan server:
    python app.py
atau:
    uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from matrix_core import (
    build_user_similarity_matrix,
    compute_eigen_analysis,
    manual_cosine_similarity,
    manual_determinant_detail,
    manual_gauss_jordan,
    manual_linear_transformation,
    manual_matrix_add,
    manual_matrix_multiply,
    manual_scalar_multiply,
    manual_transpose,
    matrix_dimensions,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
SONGS_CSV = DATA_DIR / "songs.csv"
RATINGS_CSV = DATA_DIR / "ratings.csv"

# Preset skenario SPL A * w = b untuk pencarian bobot 3 kriteria:
# w1 = Genre, w2 = Rating Rata-rata / Kolaboratif, w3 = Popularitas
SPL_PRESETS: Dict[str, Dict[str, Any]] = {
    "normal": {
        "name": "Kasus Normal (Non-singular, Solusi Tunggal)",
        "description": (
            "Tiga lagu acuan bebas linier dengan target skor kalibrasi [4.3, 3.3, 2.1]. "
            "det(A) = 58 != 0 sehingga menghasilkan bobot tunggal w = [0.50, 0.30, 0.20]."
        ),
        "A": [
            [5.0, 4.0, 3.0],
            [2.0, 5.0, 4.0],
            [1.0, 2.0, 5.0],
        ],
        "b": [4.3, 3.3, 2.1],
    },
    "singular_infinite": {
        "name": "Kasus Batas Singular (det = 0, Tak Hingga Banyak Solusi)",
        "description": (
            "Baris 2 merupakan kelipatan 2x dari Baris 1 (bergantung linier) dengan target b konsisten "
            "(b2 = 2 * b1). Akibatnya det(A) = 0 dan rank(A) = rank([A|b]) = 2 < 3."
        ),
        "A": [
            [2.0, 4.0, 2.0],
            [4.0, 8.0, 4.0],
            [1.0, 3.0, 5.0],
        ],
        "b": [2.6, 5.2, 2.4],
    },
    "singular_none": {
        "name": "Kasus Batas Singular (det = 0, Tidak Ada Solusi / Inkonsisten)",
        "description": (
            "Baris 2 tetap kelipatan 2x dari Baris 1 (det(A) = 0), tetapi b2 = 6.0 != 2 * 2.6 = 5.2. "
            "Menghasilkan kontradiksi [0, 0, 0 | c != 0] sehingga tidak ada solusi."
        ),
        "A": [
            [2.0, 4.0, 2.0],
            [4.0, 8.0, 4.0],
            [1.0, 3.0, 5.0],
        ],
        "b": [2.6, 6.0, 2.4],
    },
}


class RatingUpdatePayload(BaseModel):
    user_id: str
    song_id: str
    rating: Optional[float] = Field(default=None, ge=1.0, le=5.0)


class NewUserPayload(BaseModel):
    user_name: str = Field(..., min_length=1, max_length=40)


class NewSongPayload(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)
    artist: str = Field(..., min_length=1, max_length=60)
    genre: str = Field(..., min_length=1, max_length=30)
    popularity: float = Field(..., ge=0.0, le=100.0)
    duration_sec: int = Field(default=210, ge=30, le=900)
    year: int = Field(default=2024, ge=1950, le=2030)


class SplUpdatePayload(BaseModel):
    preset: Optional[str] = None
    A: Optional[List[List[float]]] = None
    b: Optional[List[float]] = None


class CsvImportPayload(BaseModel):
    csv_text: str = Field(..., min_length=1)


class MusicMatrixStore:
    """Penyimpanan data in-memory yang dimuat dari dataset CSV."""

    def __init__(self) -> None:
        self.songs: List[Dict[str, Any]] = []
        self.users: List[Dict[str, str]] = []
        self.rating_matrix: List[List[Optional[float]]] = []
        self.spl_preset_key: str = "normal"
        self.spl_A: List[List[float]] = [row[:] for row in SPL_PRESETS["normal"]["A"]]
        self.spl_b: List[float] = SPL_PRESETS["normal"]["b"][:]
        self.load_from_csv()

    def load_from_csv(self) -> None:
        """Memuat dataset awal lagu dan matriks rating dari folder data/."""
        songs: List[Dict[str, Any]] = []
        with SONGS_CSV.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                songs.append(
                    {
                        "song_id": row["song_id"].strip(),
                        "title": row["title"].strip(),
                        "artist": row["artist"].strip(),
                        "genre": row["genre"].strip(),
                        "popularity": float(row["popularity"]),
                        "duration_sec": int(row["duration_sec"]),
                        "year": int(row["year"]),
                    }
                )

        users: List[Dict[str, str]] = []
        rating_matrix: List[List[Optional[float]]] = []
        with RATINGS_CSV.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                users.append(
                    {
                        "user_id": row["user_id"].strip(),
                        "user_name": row["user_name"].strip(),
                    }
                )
                user_ratings: List[Optional[float]] = []
                for song in songs:
                    raw = (row.get(song["song_id"]) or "").strip()
                    if raw == "" or raw == "-" or raw.lower() in {"none", "nan", "null"}:
                        # Aturan Kritis: belum dirating wajib None, bukan 0
                        user_ratings.append(None)
                    else:
                        val = float(raw)
                        if not (1.0 <= val <= 5.0):
                            raise ValueError(f"Rating di luar skala 1-5: {val}")
                        user_ratings.append(val)
                rating_matrix.append(user_ratings)

        self.songs = songs
        self.users = users
        self.rating_matrix = rating_matrix
        self.set_spl_preset("normal")

    def set_spl_preset(self, preset_key: str) -> None:
        if preset_key not in SPL_PRESETS:
            raise ValueError(f"Preset SPL tidak dikenal: {preset_key}")
        preset = SPL_PRESETS[preset_key]
        self.spl_preset_key = preset_key
        self.spl_A = [row[:] for row in preset["A"]]
        self.spl_b = preset["b"][:]

    def find_user_index(self, user_id: str) -> int:
        for idx, user in enumerate(self.users):
            if user["user_id"] == user_id:
                return idx
        raise KeyError(f"User tidak ditemukan: {user_id}")

    def find_song_index(self, song_id: str) -> int:
        for idx, song in enumerate(self.songs):
            if song["song_id"] == song_id:
                return idx
        raise KeyError(f"Lagu tidak ditemukan: {song_id}")

    def enriched_songs(self) -> List[Dict[str, Any]]:
        """Menambahkan statistik rating rata-rata (mengabaikan None) untuk setiap lagu."""
        m = len(self.users)
        enriched: List[Dict[str, Any]] = []
        for j, song in enumerate(self.songs):
            rated_vals = [
                float(self.rating_matrix[i][j])
                for i in range(m)
                if self.rating_matrix[i][j] is not None
            ]
            avg_rating = round(sum(rated_vals) / len(rated_vals), 2) if rated_vals else None
            enriched.append(
                {
                    **song,
                    "avg_rating": avg_rating,
                    "rated_count": len(rated_vals),
                    "popularity_score_5": round(song["popularity"] / 20.0, 2),
                }
            )
        return enriched

    def get_active_weights(self) -> Dict[str, Any]:
        """Menyelesaikan SPL A*w = b via manual_gauss_jordan untuk mendapatkan bobot kriteria."""
        spl_result = manual_gauss_jordan(self.spl_A, self.spl_b)
        det_result = manual_determinant_detail(self.spl_A)
        if spl_result["solution"] is not None:
            weights = spl_result["solution"]
            using_fallback = False
            fallback_note = None
        else:
            # Jika SPL singular/inkonsisten, tidak ada bobot tunggal dari SPL.
            # Gunakan bobot rata sementara hanya agar tampilan rekomendasi tetap aman,
            # sambil menampilkan peringatan eksplisit pada UI.
            weights = [round(1.0 / 3.0, 4), round(1.0 / 3.0, 4), round(1.0 / 3.0, 4)]
            using_fallback = True
            fallback_note = (
                f"SPL sedang berada pada status '{spl_result['solution_type']}' (det(A) = {det_result['determinant']}). "
                "Karena tidak ada solusi tunggal, skor rekomendasi sementara memakai bobot netral [0.3333, 0.3333, 0.3333]. "
                "Kembalikan ke Kasus Normal pada Laboratorium Matriks untuk memakai bobot hasil SPL."
            )

        return {
            "weights": weights,
            "using_fallback": using_fallback,
            "fallback_note": fallback_note,
            "spl": spl_result,
            "determinant": det_result,
        }

    def compute_recommendations(self, user_id: str) -> Dict[str, Any]:
        """
        Core Engine Rekomendasi Musik:
        1. Ambil vektor profil user u dari matriks R (nilai None dipertahankan).
        2. Hitung kemiripan antar-user dengan manual_cosine_similarity (hanya pada irisan lagu).
        3. Ambil bobot kriteria w = [w1, w2, w3] dari SPL A*w = b (manual_gauss_jordan).
        4. Bentuk vektor fitur x = [skor_genre, skor_kolaboratif_atau_rata2, skor_popularitas]
           untuk setiap lagu yang BELUM dirating user u.
        5. Terapkan Transformasi Linier y = T * x secara manual untuk menghasilkan skor prediksi
           dan urutkan menjadi Top 3 Rekomendasi Lagu.
        """
        u_idx = self.find_user_index(user_id)
        user_obj = self.users[u_idx]
        songs_info = self.enriched_songs()
        user_vec = self.rating_matrix[u_idx]

        # Kumpulkan lagu yang sudah dirating oleh user u
        rated_items: List[Dict[str, Any]] = []
        genre_ratings: Dict[str, List[float]] = {}
        for j, val in enumerate(user_vec):
            if val is not None:
                song = songs_info[j]
                rated_items.append(
                    {
                        "song_id": song["song_id"],
                        "title": song["title"],
                        "artist": song["artist"],
                        "genre": song["genre"],
                        "rating": val,
                    }
                )
                genre_ratings.setdefault(song["genre"], []).append(float(val))

        user_overall_avg = (
            round(sum(item["rating"] for item in rated_items) / len(rated_items), 4)
            if rated_items
            else 3.0
        )

        # Langkah 2: Kemiripan vektor user u terhadap seluruh user lain (manual_cosine_similarity)
        similarities: List[Dict[str, Any]] = []
        sim_by_index: Dict[int, float] = {}
        for v_idx, other_user in enumerate(self.users):
            if v_idx == u_idx:
                continue
            sim_res = manual_cosine_similarity(user_vec, self.rating_matrix[v_idx])
            common_titles = [self.songs[i]["song_id"] for i in sim_res["common_indices"]]
            sim_by_index[v_idx] = sim_res["similarity"]
            similarities.append(
                {
                    "user_id": other_user["user_id"],
                    "user_name": other_user["user_name"],
                    "common_song_ids": common_titles,
                    **sim_res,
                }
            )
        similarities.sort(key=lambda item: item["similarity"], reverse=True)

        # Langkah 3: Ambil bobot dari SPL A*w = b
        weight_bundle = self.get_active_weights()
        weights = weight_bundle["weights"]

        # Langkah 4: Bangun vektor fitur x_j untuk seluruh lagu yang BELUM dirating user u
        candidate_features: List[Dict[str, Any]] = []
        candidate_meta: Dict[str, Dict[str, Any]] = {}

        for j, song in enumerate(songs_info):
            if user_vec[j] is not None:
                continue

            # Kriteria 1 (x1): Preferensi genre user (rata-rata rating user pada genre lagu ini)
            g_vals = genre_ratings.get(song["genre"], [])
            if g_vals:
                genre_score = round(sum(g_vals) / len(g_vals), 4)
                genre_source = f"Rata-rata rating {user_obj['user_name']} pada genre {song['genre']} ({len(g_vals)} lagu)"
            else:
                genre_score = user_overall_avg
                genre_source = (
                    f"Belum ada rating genre {song['genre']}; memakai rata-rata umum user ({user_overall_avg:.2f})"
                )

            # Kriteria 2 (x2): Prediksi rating kolaboratif dari tetangga mirip (berbasis cosine similarity)
            weighted_sum = 0.0
            sim_total = 0.0
            neighbor_terms: List[str] = []
            for v_idx, other_user in enumerate(self.users):
                if v_idx == u_idx:
                    continue
                other_rating = self.rating_matrix[v_idx][j]
                sim_val = sim_by_index.get(v_idx, 0.0)
                if other_rating is not None and sim_val > 0.0:
                    weighted_sum += sim_val * float(other_rating)
                    sim_total += abs(sim_val)
                    neighbor_terms.append(f"{other_user['user_id']}({sim_val:.3f}*{other_rating:g})")

            if sim_total > 0.0:
                collab_rating = round(weighted_sum / sim_total, 4)
                rating_source = f"Kolaboratif Cosine Similarity: ({' + '.join(neighbor_terms)}) / {sim_total:.3f}"
            elif song["avg_rating"] is not None:
                collab_rating = float(song["avg_rating"])
                rating_source = f"Rata-rata global katalog ({collab_rating:.2f}) karena belum ada tetangga beririsan"
            else:
                collab_rating = 3.0
                rating_source = "Belum ada rating di katalog; memakai baseline netral 3.00"

            # Kriteria 3 (x3): Popularitas lagu dikonversi ke skala 0..5 (popularity / 20)
            pop_score_5 = round(song["popularity"] / 20.0, 4)

            candidate_features.append(
                {
                    "song_id": song["song_id"],
                    "title": song["title"],
                    "artist": song["artist"],
                    "genre": song["genre"],
                    "vector_before": [genre_score, collab_rating, pop_score_5],
                }
            )
            candidate_meta[song["song_id"]] = {
                **song,
                "genre_score": genre_score,
                "genre_source": genre_source,
                "collab_rating": collab_rating,
                "rating_source": rating_source,
                "pop_score_5": pop_score_5,
            }

        # Langkah 5: Transformasi Linier y = T * x
        lt_result = manual_linear_transformation(weights, candidate_features)

        ranked_recommendations: List[Dict[str, Any]] = []
        for item in lt_result["items"]:
            meta = candidate_meta[item["song_id"]]
            ranked_recommendations.append(
                {
                    **meta,
                    "vector_before": item["vector_before"],
                    "vector_after_scale": item["vector_after_scale"],
                    "predicted_score": item["predicted_score"],
                    "formula_trace": item["formula_trace"],
                }
            )

        ranked_recommendations.sort(key=lambda r: r["predicted_score"], reverse=True)
        for idx, rec in enumerate(ranked_recommendations, start=1):
            rec["rank"] = idx

        return {
            "user": user_obj,
            "user_vector": user_vec,
            "rated_count": len(rated_items),
            "unrated_count": len(self.songs) - len(rated_items),
            "rated_items": rated_items,
            "similarities": similarities,
            "weights": {
                "w1_genre": weights[0],
                "w2_rating": weights[1],
                "w3_popularity": weights[2],
                "using_fallback": weight_bundle["using_fallback"],
                "fallback_note": weight_bundle["fallback_note"],
                "solution_type": weight_bundle["spl"]["solution_type"],
            },
            "linear_transformation": lt_result,
            "top_3": ranked_recommendations[:3],
            "all_candidates": ranked_recommendations,
        }

    def compute_lab_analysis(self, user_id: str, scalar: float = 0.2) -> Dict[str, Any]:
        """Menghasilkan seluruh data pembuktian 7 materi Aljabar Matriks untuk Laboratorium Matriks."""
        m, n = matrix_dimensions(self.rating_matrix)
        r_transpose = manual_transpose(self.rating_matrix)
        r_scaled = manual_scalar_multiply(self.rating_matrix, scalar)

        # Demonstrasi penjumlahan & perkalian matriks manual menggunakan matriks A dan vektor w
        weight_bundle = self.get_active_weights()
        weights = weight_bundle["weights"]
        a_plus_a = manual_matrix_add(self.spl_A, self.spl_A)
        w_col = [[w] for w in weights]
        a_times_w = manual_matrix_multiply(self.spl_A, w_col)

        # Ruang Vektor: Matriks kemiripan S (m x m)
        sim_matrix, _ = build_user_similarity_matrix(self.rating_matrix)
        rec_data = self.compute_recommendations(user_id)

        # Determinan 3x3 (matriks A) + sub-matriks 2x2 dari A dan S
        det_a_3x3 = weight_bundle["determinant"]
        sub_a_2x2 = [
            [self.spl_A[0][0], self.spl_A[0][1]],
            [self.spl_A[1][0], self.spl_A[1][1]],
        ]
        det_sub_a_2x2 = manual_determinant_detail(sub_a_2x2)

        sub_s_2x2 = (
            [
                [sim_matrix[0][0], sim_matrix[0][1]],
                [sim_matrix[1][0], sim_matrix[1][1]],
            ]
            if m >= 2
            else [[1.0, 0.0], [0.0, 1.0]]
        )
        det_sub_s_2x2 = manual_determinant_detail(sub_s_2x2)

        # Nilai & Vektor Eigen pada matriks kemiripan simetris S + verifikasi numerik S*v ≈ lambda*v
        eigen_analysis = compute_eigen_analysis(sim_matrix)

        return {
            "active_user": rec_data["user"],
            "dasar_matriks": {
                "order_R": f"{m} x {n}",
                "order_RT": f"{n} x {m}",
                "rows": m,
                "cols": n,
                "scalar": scalar,
                "R": self.rating_matrix,
                "R_transpose": r_transpose,
                "R_scaled": r_scaled,
                "demo_addition": {
                    "label": "A + A (Penjumlahan Matriks Manual 3x3)",
                    "matrix": a_plus_a,
                },
                "demo_multiplication": {
                    "label": "A * w (Perkalian Matriks 3x3 dengan Vektor Bobot 3x1)",
                    "A": self.spl_A,
                    "w": weights,
                    "result": [row[0] for row in a_times_w],
                    "target_b": self.spl_b,
                },
            },
            "ruang_vektor": {
                "user_vector": rec_data["user_vector"],
                "similarities_for_user": rec_data["similarities"],
                "similarity_matrix": sim_matrix,
                "user_labels": [f"{u['user_id']} ({u['user_name']})" for u in self.users],
            },
            "spl_obe": {
                "preset_key": self.spl_preset_key,
                "presets": {
                    k: {"name": v["name"], "description": v["description"]}
                    for k, v in SPL_PRESETS.items()
                },
                "A": self.spl_A,
                "b": self.spl_b,
                "criteria_labels": ["w1 (Genre)", "w2 (Rating/Kolaboratif)", "w3 (Popularitas)"],
                **weight_bundle["spl"],
            },
            "determinan": {
                "matrix_A_3x3": self.spl_A,
                "detail_3x3": det_a_3x3,
                "sub_A_2x2": sub_a_2x2,
                "detail_sub_A_2x2": det_sub_a_2x2,
                "sub_S_2x2": sub_s_2x2,
                "detail_sub_S_2x2": det_sub_s_2x2,
            },
            "transformasi_linier": {
                "weights": weights,
                "using_fallback": weight_bundle["using_fallback"],
                "fallback_note": weight_bundle["fallback_note"],
                **rec_data["linear_transformation"],
            },
            "eigen": {
                "similarity_matrix": sim_matrix,
                "user_ids": [u["user_id"] for u in self.users],
                **eigen_analysis,
            },
        }


store = MusicMatrixStore()

app = FastAPI(
    title="Sonora Matriks - Sistem Rekomendasi Musik Aljabar Matriks",
    description="Aplikasi Web Sistem Rekomendasi Musik berbasis Aljabar Matriks (Proyek 1 TI PCR).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html belum tersedia.")
    return FileResponse(str(index_path))


@app.get("/api/state")
def get_state() -> Dict[str, Any]:
    m, n = matrix_dimensions(store.rating_matrix)
    return {
        "users": store.users,
        "songs": store.enriched_songs(),
        "rating_matrix": store.rating_matrix,
        "dimensions": {"rows": m, "cols": n, "label": f"{m} x {n}"},
        "spl": {
            "preset_key": store.spl_preset_key,
            "A": store.spl_A,
            "b": store.spl_b,
        },
    }


@app.get("/api/recommendations/{user_id}")
def get_recommendations(user_id: str) -> Dict[str, Any]:
    try:
        return store.compute_recommendations(user_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/lab")
def get_lab(
    user_id: Optional[str] = Query(default=None),
    scalar: float = Query(default=0.2, ge=-10.0, le=10.0),
) -> Dict[str, Any]:
    target_user = user_id or (store.users[0]["user_id"] if store.users else "")
    try:
        return store.compute_lab_analysis(target_user, scalar=scalar)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/rate")
def update_rating(payload: RatingUpdatePayload) -> Dict[str, Any]:
    try:
        u_idx = store.find_user_index(payload.user_id)
        s_idx = store.find_song_index(payload.song_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    store.rating_matrix[u_idx][s_idx] = (
        None if payload.rating is None else round(float(payload.rating), 1)
    )
    return {
        "status": "ok",
        "message": (
            f"Rating {payload.user_id} untuk {payload.song_id} dihapus (kembali menjadi None / -)."
            if payload.rating is None
            else f"Rating {payload.user_id} untuk {payload.song_id} disimpan: {payload.rating:g}/5."
        ),
        "state": get_state(),
        "recommendations": store.compute_recommendations(payload.user_id),
    }


@app.post("/api/users")
def add_user(payload: NewUserPayload) -> Dict[str, Any]:
    clean_name = payload.user_name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Nama pengguna tidak boleh kosong.")

    next_num = len(store.users) + 1
    existing_ids = {u["user_id"] for u in store.users}
    while f"U{next_num:02d}" in existing_ids:
        next_num += 1
    new_id = f"U{next_num:02d}"

    store.users.append({"user_id": new_id, "user_name": clean_name})
    # Seluruh lagu awal belum dirating -> wajib None
    store.rating_matrix.append([None for _ in store.songs])

    return {
        "status": "ok",
        "user": {"user_id": new_id, "user_name": clean_name},
        "state": get_state(),
    }


@app.post("/api/songs")
def add_song(payload: NewSongPayload) -> Dict[str, Any]:
    next_num = len(store.songs) + 1
    existing_ids = {s["song_id"] for s in store.songs}
    while f"L{next_num:02d}" in existing_ids:
        next_num += 1
    new_id = f"L{next_num:02d}"

    new_song = {
        "song_id": new_id,
        "title": payload.title.strip(),
        "artist": payload.artist.strip(),
        "genre": payload.genre.strip(),
        "popularity": round(float(payload.popularity), 1),
        "duration_sec": int(payload.duration_sec),
        "year": int(payload.year),
    }
    store.songs.append(new_song)
    for row in store.rating_matrix:
        row.append(None)

    return {
        "status": "ok",
        "song": new_song,
        "state": get_state(),
    }


@app.post("/api/spl")
def update_spl(payload: SplUpdatePayload) -> Dict[str, Any]:
    if payload.preset:
        try:
            store.set_spl_preset(payload.preset)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elif payload.A is not None and payload.b is not None:
        if len(payload.A) != 3 or any(len(row) != 3 for row in payload.A):
            raise HTTPException(status_code=400, detail="Matriks A harus berukuran tepat 3x3.")
        if len(payload.b) != 3:
            raise HTTPException(status_code=400, detail="Vektor target b harus memiliki tepat 3 elemen.")
        store.spl_preset_key = "custom"
        store.spl_A = [[float(v) for v in row] for row in payload.A]
        store.spl_b = [float(v) for v in payload.b]
    else:
        raise HTTPException(status_code=400, detail="Kirim preset atau pasangan matriks A dan vektor b.")

    active_user = store.users[0]["user_id"] if store.users else ""
    return {
        "status": "ok",
        "lab": store.compute_lab_analysis(active_user),
    }


@app.post("/api/reset")
def reset_dataset() -> Dict[str, Any]:
    store.load_from_csv()
    return {
        "status": "ok",
        "message": "Dataset dan matriks SPL dikembalikan ke kondisi awal (6 pengguna x 10 lagu).",
        "state": get_state(),
    }


@app.get("/api/export/ratings", response_class=PlainTextResponse)
def export_ratings_csv() -> PlainTextResponse:
    output = io.StringIO()
    fieldnames = ["user_id", "user_name"] + [s["song_id"] for s in store.songs]
    writer = csv.writer(output)
    writer.writerow(fieldnames)
    for idx, user in enumerate(store.users):
        row = [user["user_id"], user["user_name"]]
        for val in store.rating_matrix[idx]:
            row.append("" if val is None else f"{val:g}")
        writer.writerow(row)

    return PlainTextResponse(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="ratings_matriks_R.csv"'},
    )


@app.post("/api/import/ratings")
def import_ratings_csv(payload: CsvImportPayload) -> Dict[str, Any]:
    reader = csv.DictReader(io.StringIO(payload.csv_text.strip()))
    if not reader.fieldnames or "user_id" not in reader.fieldnames or "user_name" not in reader.fieldnames:
        raise HTTPException(
            status_code=400,
            detail="Format CSV tidak valid. Header wajib memuat kolom 'user_id', 'user_name', dan ID lagu (misal L01, L02, ...).",
        )

    song_ids = [s["song_id"] for s in store.songs]
    new_users: List[Dict[str, str]] = []
    new_matrix: List[List[Optional[float]]] = []

    for row_num, row in enumerate(reader, start=2):
        uid = (row.get("user_id") or "").strip()
        uname = (row.get("user_name") or "").strip()
        if not uid or not uname:
            raise HTTPException(
                status_code=400,
                detail=f"Baris {row_num}: user_id dan user_name tidak boleh kosong.",
            )
        ratings_row: List[Optional[float]] = []
        for sid in song_ids:
            raw = (row.get(sid) or "").strip()
            if raw == "" or raw == "-" or raw.lower() in {"none", "nan", "null"}:
                ratings_row.append(None)
            else:
                try:
                    val = float(raw)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Baris {row_num}, kolom {sid}: nilai '{raw}' bukan angka valid.",
                    ) from exc
                if not (1.0 <= val <= 5.0):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Baris {row_num}, kolom {sid}: rating harus dalam rentang 1 sampai 5.",
                    )
                ratings_row.append(val)
        new_users.append({"user_id": uid, "user_name": uname})
        new_matrix.append(ratings_row)

    if len(new_users) < 2:
        raise HTTPException(
            status_code=400,
            detail="Dataset CSV minimal harus berisi 2 pengguna agar matriks kemiripan dapat dibentuk.",
        )

    store.users = new_users
    store.rating_matrix = new_matrix

    return {
        "status": "ok",
        "message": f"Berhasil memuat {len(new_users)} pengguna x {len(song_ids)} lagu dari CSV.",
        "state": get_state(),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
