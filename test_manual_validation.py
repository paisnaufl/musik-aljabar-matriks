"""
test_manual_validation.py
=========================
Skrip pengujian dan validasi hitungan manual (skala kecil 2x2 / 3x3 dan kasus batas singular det = 0)
untuk membuktikan akurasi seluruh fungsi di matrix_core.py terhadap perhitungan tangan.

Cara menjalankan:
    python test_manual_validation.py
"""

from __future__ import annotations

import math

from matrix_core import (
    build_user_similarity_matrix,
    compute_eigen_analysis,
    manual_cosine_similarity,
    manual_determinant,
    manual_determinant_detail,
    manual_gauss_jordan,
    manual_linear_transformation,
    manual_matrix_add,
    manual_matrix_multiply,
    manual_scalar_multiply,
    manual_transpose,
)


def assert_close(actual: float, expected: float, tol: float = 1e-5, label: str = "") -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"[GAGAL] {label}: hasil={actual}, ekspektasi={expected}")


def test_1_dasar_matriks() -> None:
    print("1. Uji Dasar Matriks (Transpose, Skalar, Penjumlahan, Perkalian)")
    R_small = [
        [5.0, None, 3.0],
        [4.0, 2.0, None],
    ]
    R_T = manual_transpose(R_small)
    assert R_T == [
        [5.0, 4.0],
        [None, 2.0],
        [3.0, None],
    ], "Transpose harus mempertahankan None tanpa mengubahnya menjadi 0."

    R_scaled = manual_scalar_multiply(R_small, 0.2)
    assert R_scaled[0][0] == 1.0 and R_scaled[0][1] is None and R_scaled[1][2] is None

    A = [[1.0, 2.0], [3.0, 4.0]]
    B = [[2.0, 0.0], [1.0, 2.0]]
    assert manual_matrix_add(A, B) == [[3.0, 2.0], [4.0, 6.0]]
    # Hitung manual: [[1*2+2*1, 1*0+2*2], [3*2+4*1, 3*0+4*2]] = [[4, 4], [10, 8]]
    assert manual_matrix_multiply(A, B) == [[4.0, 4.0], [10.0, 8.0]]
    print("   [LULUS] Transpose mempertahankan None, penjumlahan & perkalian sesuai hitungan tangan.")


def test_2_cosine_similarity_intersection() -> None:
    print("2. Uji Ruang Vektor: manual_cosine_similarity hanya pada irisan lagu dirating")
    # User U: [5, 4, None, 2], User V: [5, None, 4, 4]
    # Irisan HANYA indeks 0 dan 3 -> u_I = [5, 2], v_I = [5, 4]
    # Hitung manual:
    #   dot = 5*5 + 2*4 = 25 + 8 = 33
    #   ||u_I|| = sqrt(25 + 4) = sqrt(29) ≈ 5.385165
    #   ||v_I|| = sqrt(25 + 16) = sqrt(41) ≈ 6.403124
    #   cos = 33 / (sqrt(29)*sqrt(41)) = 33 / sqrt(1189) ≈ 0.957024
    u = [5.0, 4.0, None, 2.0]
    v = [5.0, None, 4.0, 4.0]
    res = manual_cosine_similarity(u, v)

    expected_dot = 33.0
    expected_cos = 33.0 / math.sqrt(29.0 * 41.0)
    assert res["common_indices"] == [0, 3], f"Irisan salah: {res['common_indices']}"
    assert_close(res["dot_product"], expected_dot, label="Dot product irisan")
    assert_close(res["similarity"], expected_cos, label="Cosine similarity irisan")

    # Kasus batas: irisan kosong (tidak ada lagu yang sama-sama dirating)
    res_empty = manual_cosine_similarity([5.0, None], [None, 4.0])
    assert res_empty["common_count"] == 0 and res_empty["similarity"] == 0.0
    print(f"   [LULUS] Irisan = [0, 3], dot = {res['dot_product']}, cos = {res['similarity']:.6f} (manual: {expected_cos:.6f}).")


def test_3_determinan_normal_dan_singular() -> None:
    print("3. Uji Determinan 2x2 & 3x3 (Kasus Normal & Kasus Batas Singular det = 0)")
    # Matriks 2x2: [[4, 3], [2, 5]] -> det = 4*5 - 3*2 = 14
    assert_close(manual_determinant([[4.0, 3.0], [2.0, 5.0]]), 14.0, label="Det 2x2 normal")

    # Matriks 3x3 default aplikasi:
    # [[5, 4, 3], [2, 5, 4], [1, 2, 5]]
    # Hitung manual: 5*(25-8) - 4*(10-4) + 3*(4-5) = 85 - 24 - 3 = 58
    A_normal = [
        [5.0, 4.0, 3.0],
        [2.0, 5.0, 4.0],
        [1.0, 2.0, 5.0],
    ]
    det_normal = manual_determinant(A_normal)
    assert_close(det_normal, 58.0, label="Det 3x3 normal")

    # Kasus batas singular: Baris 2 = 2 * Baris 1 -> det = 0
    A_singular = [
        [2.0, 4.0, 2.0],
        [4.0, 8.0, 4.0],
        [1.0, 3.0, 5.0],
    ]
    det_sing_detail = manual_determinant_detail(A_singular)
    assert_close(det_sing_detail["determinant"], 0.0, label="Det 3x3 singular")
    assert det_sing_detail["is_singular"] is True
    print(f"   [LULUS] det(A_normal) = {det_normal:g} (Non-singular), det(A_singular) = {det_sing_detail['determinant']:g} (Singular).")


def test_4_spl_dan_obe_gauss_jordan() -> None:
    print("4. Uji OBE Gauss-Jordan & 3 Jenis Solusi SPL (Tunggal, Tak Hingga, Tidak Ada)")
    # 4a. Solusi Tunggal: A_normal * [0.5, 0.3, 0.2]^T = [4.3, 3.3, 2.1]^T
    A_normal = [
        [5.0, 4.0, 3.0],
        [2.0, 5.0, 4.0],
        [1.0, 2.0, 5.0],
    ]
    b_normal = [4.3, 3.3, 2.1]
    res_unique = manual_gauss_jordan(A_normal, b_normal)
    assert res_unique["solution_type"] == "Solusi Tunggal"
    assert res_unique["solution"] is not None
    assert_close(res_unique["solution"][0], 0.5, label="w1")
    assert_close(res_unique["solution"][1], 0.3, label="w2")
    assert_close(res_unique["solution"][2], 0.2, label="w3")
    assert len(res_unique["steps"]) > 3

    # 4b. Pivoting test: elemen (0,0) = 0, harus ditukar baris tanpa division by zero!
    A_pivot = [
        [0.0, 2.0, 1.0],
        [1.0, -2.0, -3.0],
        [-1.0, 1.0, 2.0],
    ]
    b_pivot = [-8.0, 0.0, 3.0]
    # Solusi manual: x = -4, y = -5, z = 2
    res_pivot = manual_gauss_jordan(A_pivot, b_pivot)
    assert res_pivot["solution_type"] == "Solusi Tunggal"
    assert_close(res_pivot["solution"][0], -4.0, label="pivot x")
    assert_close(res_pivot["solution"][1], -5.0, label="pivot y")
    assert_close(res_pivot["solution"][2], 2.0, label="pivot z")

    # 4c. Kasus Batas Singular: Tak Hingga Banyak Solusi
    A_sing = [
        [2.0, 4.0, 2.0],
        [4.0, 8.0, 4.0],
        [1.0, 3.0, 5.0],
    ]
    res_inf = manual_gauss_jordan(A_sing, [2.6, 5.2, 2.4])
    assert res_inf["solution_type"] == "Tak Hingga Banyak Solusi"
    assert res_inf["solution"] is None

    # 4d. Kasus Batas Singular: Tidak Ada Solusi (Inkonsisten)
    res_none = manual_gauss_jordan(A_sing, [2.6, 6.0, 2.4])
    assert res_none["solution_type"] == "Tidak Ada Solusi"
    assert res_none["solution"] is None
    print(
        f"   [LULUS] Solusi Tunggal w={res_unique['solution']} ({len(res_unique['steps']) - 1} langkah OBE), "
        "Pivoting nol aman, Tak Hingga & Tidak Ada Solusi terdeteksi akurat."
    )


def test_5_transformasi_linier() -> None:
    print("5. Uji Transformasi Linier y = T * x")
    weights = [0.5, 0.3, 0.2]
    features = [
        {
            "song_id": "L04",
            "title": "To the Bone",
            "artist": "Pamungkas",
            "genre": "Pop",
            "vector_before": [5.0, 4.0, 4.7],
        }
    ]
    # Hitung manual:
    # T_scale * x = [0.5*5.0, 0.3*4.0, 0.2*4.7] = [2.5, 1.2, 0.94]
    # y = T_proj * x = 2.5 + 1.2 + 0.94 = 4.64
    res = manual_linear_transformation(weights, features)
    item = res["items"][0]
    assert_close(item["vector_after_scale"][0], 2.5, label="scaled x1")
    assert_close(item["vector_after_scale"][1], 1.2, label="scaled x2")
    assert_close(item["vector_after_scale"][2], 0.94, label="scaled x3")
    assert_close(item["predicted_score"], 4.64, label="predicted score y")
    print(f"   [LULUS] x_sebelum={item['vector_before']} -> x_skala={item['vector_after_scale']} -> y={item['predicted_score']}.")


def test_6_eigen_verification() -> None:
    print("6. Uji Nilai & Vektor Eigen + Verifikasi Numerik S * v ≈ lambda * v")
    small_R = [
        [5.0, 4.0, None, 2.0],
        [5.0, 5.0, 4.0, 2.0],
        [2.0, None, 5.0, 5.0],
    ]
    S, _ = build_user_similarity_matrix(small_R)
    eigen = compute_eigen_analysis(S)
    assert eigen["all_verified"] is True, "Semua pasangan eigen harus lolos verifikasi S*v ≈ lambda*v."
    top_pair = eigen["pairs"][0]
    print(
        f"   [LULUS] {len(eigen['pairs'])} pasangan eigen terverifikasi. "
        f"lambda_1 = {top_pair['eigenvalue']:.6f}, galat ||S*v - lambda*v||_2 = {top_pair['l2_error']:.2e}."
    )


if __name__ == "__main__":
    print("=" * 72)
    print("VALIDASI PERHITUNGAN MANUAL - SISTEM REKOMENDASI MUSIK ALJABAR MATRIKS")
    print("=" * 72)
    test_1_dasar_matriks()
    test_2_cosine_similarity_intersection()
    test_3_determinan_normal_dan_singular()
    test_4_spl_dan_obe_gauss_jordan()
    test_5_transformasi_linier()
    test_6_eigen_verification()
    print("=" * 72)
    print("SELURUH 6 SKENARIO VALIDASI MANUAL & KASUS BATAS LULUS 100%.")
    print("=" * 72)
