"""
matrix_core.py
==============
Implementasi manual algoritma inti Aljabar Matriks untuk Aplikasi Sistem Rekomendasi Musik.

Aturan Implementasi:
- Operasi inti (dasar matriks, cosine similarity pada irisan item, determinan 2x2/3x3,
  eliminasi Gauss-Jordan/OBE dengan pivoting, dan transformasi linier) ditulis murni
  dengan perulangan Python (pure Python loop) TANPA memanggil solver instan seperti
  numpy.dot, numpy.linalg.solve, atau numpy.linalg.det.
- NumPy hanya dipakai secara khusus pada modul eksplorasi Nilai & Vektor Eigen
  (compute_eigen_analysis), lalu hasilnya diverifikasi kembali secara numerik
  menggunakan perkalian matriks-vektor manual untuk membuktikan S * v ≈ lambda * v.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


NumericMatrix = List[List[float]]
RatingMatrix = List[List[Optional[float]]]


# ==============================================================================
# 1. DASAR-DASAR MATRIKS (IMPLEMENTASI MANUAL)
# ==============================================================================

def matrix_dimensions(matrix: Sequence[Sequence[Any]]) -> Tuple[int, int]:
    """Mengembalikan ukuran/ordo matriks sebagai pasangan (jumlah_baris, jumlah_kolom)."""
    rows = len(matrix)
    cols = len(matrix[0]) if rows > 0 else 0
    return rows, cols


def manual_transpose(matrix: Sequence[Sequence[Any]]) -> List[List[Any]]:
    """
    Menghitung transpose matriks M^T secara manual.
    Elemen (i, j) pada matriks asal dipindahkan ke posisi (j, i).
    Nilai None (lagu belum dirating) tetap dipertahankan sebagai None, bukan diubah jadi 0.
    """
    rows, cols = matrix_dimensions(matrix)
    if rows == 0 or cols == 0:
        return []

    transposed: List[List[Any]] = []
    for j in range(cols):
        new_row: List[Any] = []
        for i in range(rows):
            new_row.append(matrix[i][j])
        transposed.append(new_row)
    return transposed


def manual_scalar_multiply(matrix: Sequence[Sequence[Optional[float]]], scalar: float) -> List[List[Optional[float]]]:
    """
    Perkalian skalar k * M secara manual.
    Jika elemen bernilai None (belum dirating), nilai tetap None agar tidak dianggap rating 0.
    """
    result: List[List[Optional[float]]] = []
    for row in matrix:
        new_row: List[Optional[float]] = []
        for val in row:
            if val is None:
                new_row.append(None)
            else:
                new_row.append(round(float(val) * float(scalar), 6))
        result.append(new_row)
    return result


def manual_matrix_add(A: NumericMatrix, B: NumericMatrix) -> NumericMatrix:
    """
    Penjumlahan dua matriks numerik A + B berordo sama secara manual.
    Rumus: (A + B)[i][j] = A[i][j] + B[i][j].
    """
    rows_a, cols_a = matrix_dimensions(A)
    rows_b, cols_b = matrix_dimensions(B)
    if rows_a != rows_b or cols_a != cols_b:
        raise ValueError(f"Ordo matriks tidak sama untuk penjumlahan: ({rows_a}x{cols_a}) vs ({rows_b}x{cols_b}).")

    result: NumericMatrix = []
    for i in range(rows_a):
        row_res: List[float] = []
        for j in range(cols_a):
            row_res.append(round(float(A[i][j]) + float(B[i][j]), 6))
        result.append(row_res)
    return result


def manual_matrix_multiply(A: NumericMatrix, B: NumericMatrix) -> NumericMatrix:
    """
    Perkalian dua matriks numerik C = A * B secara manual dengan 3 loop bersarang.
    Syarat: jumlah kolom A == jumlah baris B.
    Rumus: C[i][j] = sum_{k=0}^{p-1} A[i][k] * B[k][j].
    """
    rows_a, cols_a = matrix_dimensions(A)
    rows_b, cols_b = matrix_dimensions(B)
    if cols_a != rows_b:
        raise ValueError(
            f"Perkalian matriks tidak terdefinisi: kolom A ({cols_a}) != baris B ({rows_b})."
        )

    result: NumericMatrix = []
    for i in range(rows_a):
        row_res: List[float] = []
        for j in range(cols_b):
            total = 0.0
            for k in range(cols_a):
                total += float(A[i][k]) * float(B[k][j])
            row_res.append(round(total, 6))
        result.append(row_res)
    return result


def manual_matrix_vector_multiply(M: NumericMatrix, v: Sequence[float]) -> List[float]:
    """
    Perkalian matriks M (m x n) dengan vektor kolom v (n x 1) secara manual.
    Rumus: (M * v)[i] = sum_{j=0}^{n-1} M[i][j] * v[j].
    Digunakan pada Transformasi Linier (y = T * x) dan verifikasi Eigen (S * v).
    """
    rows, cols = matrix_dimensions(M)
    if cols != len(v):
        raise ValueError(f"Dimensi tidak cocok: kolom matriks ({cols}) != panjang vektor ({len(v)}).")

    output: List[float] = []
    for i in range(rows):
        acc = 0.0
        for j in range(cols):
            acc += float(M[i][j]) * float(v[j])
        output.append(acc)
    return output


# ==============================================================================
# 2. RUANG VEKTOR: COSINE SIMILARITY PADA IRISAN ITEM (IMPLEMENTASI MANUAL)
# ==============================================================================

def manual_cosine_similarity(
    vec_u: Sequence[Optional[float]],
    vec_v: Sequence[Optional[float]],
) -> Dict[str, Any]:
    """
    Menghitung dot product, magnitudo vektor, dan cosine similarity secara manual
    HANYA pada irisan (intersection) indeks lagu yang sama-sama sudah dirating
    oleh kedua pengguna (vec_u[i] is not None dan vec_v[i] is not None).

    Rumus pada himpunan irisan I = {i | u_i != None dan v_i != None}:
      dot(u, v) = sum_{i in I} (u_i * v_i)
      ||u||_I   = sqrt(sum_{i in I} u_i^2)
      ||v||_I   = sqrt(sum_{i in I} v_i^2)
      cos(u, v) = dot(u, v) / (||u||_I * ||v||_I)

    Item yang belum dirating (None) TIDAK pernah diubah menjadi 0 agar tidak
    mendistorsi sudut vektor preferensi.
    """
    if len(vec_u) != len(vec_v):
        raise ValueError(f"Panjang vektor tidak sama: {len(vec_u)} vs {len(vec_v)}.")

    common_indices: List[int] = []
    u_common: List[float] = []
    v_common: List[float] = []

    dot_product = 0.0
    sum_sq_u = 0.0
    sum_sq_v = 0.0

    for idx in range(len(vec_u)):
        val_u = vec_u[idx]
        val_v = vec_v[idx]
        if val_u is not None and val_v is not None:
            fu = float(val_u)
            fv = float(val_v)
            common_indices.append(idx)
            u_common.append(fu)
            v_common.append(fv)
            dot_product += fu * fv
            sum_sq_u += fu * fu
            sum_sq_v += fv * fv

    if len(common_indices) == 0:
        return {
            "similarity": 0.0,
            "dot_product": 0.0,
            "norm_u": 0.0,
            "norm_v": 0.0,
            "common_indices": [],
            "u_common": [],
            "v_common": [],
            "common_count": 0,
            "note": "Tidak ada lagu yang sama-sama dirating (irisan kosong), kemiripan ditetapkan 0.",
        }

    norm_u = math.sqrt(sum_sq_u)
    norm_v = math.sqrt(sum_sq_v)

    if norm_u == 0.0 or norm_v == 0.0:
        return {
            "similarity": 0.0,
            "dot_product": round(dot_product, 6),
            "norm_u": round(norm_u, 6),
            "norm_v": round(norm_v, 6),
            "common_indices": common_indices,
            "u_common": u_common,
            "v_common": v_common,
            "common_count": len(common_indices),
            "note": "Salah satu vektor irisan memiliki magnitudo nol.",
        }

    similarity = dot_product / (norm_u * norm_v)
    # Penjagaan presisi floating point agar tetap berada di rentang [-1, 1]
    similarity = max(-1.0, min(1.0, similarity))

    return {
        "similarity": round(similarity, 6),
        "dot_product": round(dot_product, 6),
        "norm_u": round(norm_u, 6),
        "norm_v": round(norm_v, 6),
        "common_indices": common_indices,
        "u_common": u_common,
        "v_common": v_common,
        "common_count": len(common_indices),
        "note": f"Dihitung dari {len(common_indices)} lagu yang sama-sama dirating.",
    }


def build_user_similarity_matrix(rating_matrix: RatingMatrix) -> Tuple[NumericMatrix, List[List[Dict[str, Any]]]]:
    """
    Membentuk matriks kemiripan antar-pengguna S berukuran (m x m) yang simetris
    menggunakan manual_cosine_similarity.
    Diagonal utama S[i][i] = 1.0 jika user i memiliki minimal 1 rating, atau 0.0 jika belum ada rating.
    """
    m = len(rating_matrix)
    sim_matrix: NumericMatrix = [[0.0 for _ in range(m)] for _ in range(m)]
    details: List[List[Dict[str, Any]]] = [[{} for _ in range(m)] for _ in range(m)]

    for i in range(m):
        for j in range(i, m):
            res = manual_cosine_similarity(rating_matrix[i], rating_matrix[j])
            sim_val = res["similarity"]
            sim_matrix[i][j] = sim_val
            sim_matrix[j][i] = sim_val
            details[i][j] = res
            details[j][i] = {
                **res,
                "u_common": res["v_common"],
                "v_common": res["u_common"],
                "norm_u": res["norm_v"],
                "norm_v": res["norm_u"],
            }

    return sim_matrix, details


# ==============================================================================
# 3. DETERMINAN MATRIKS 2x2 DAN 3x3 (IMPLEMENTASI MANUAL)
# ==============================================================================

def manual_determinant(matrix: NumericMatrix) -> float:
    """
    Menghitung determinan matriks persegi 2x2 atau 3x3 secara manual tanpa library.
    - Untuk 2x2: det([[a, b], [c, d]]) = a*d - b*c
    - Untuk 3x3: ekspansi kofaktor sepanjang baris pertama:
      det(A) = a11*(a22*a33 - a23*a32)
             - a12*(a21*a33 - a23*a31)
             + a13*(a21*a32 - a22*a31)
    """
    rows, cols = matrix_dimensions(matrix)
    if rows != cols:
        raise ValueError(f"Determinan hanya terdefinisi untuk matriks persegi, bukan {rows}x{cols}.")

    if rows == 1:
        return round(float(matrix[0][0]), 6)

    if rows == 2:
        a, b = float(matrix[0][0]), float(matrix[0][1])
        c, d = float(matrix[1][0]), float(matrix[1][1])
        return round(a * d - b * c, 6)

    if rows == 3:
        a11, a12, a13 = float(matrix[0][0]), float(matrix[0][1]), float(matrix[0][2])
        a21, a22, a23 = float(matrix[1][0]), float(matrix[1][1]), float(matrix[1][2])
        a31, a32, a33 = float(matrix[2][0]), float(matrix[2][1]), float(matrix[2][2])

        minor_11 = a22 * a33 - a23 * a32
        minor_12 = a21 * a33 - a23 * a31
        minor_13 = a21 * a32 - a22 * a31

        det_val = a11 * minor_11 - a12 * minor_12 + a13 * minor_13
        return round(det_val, 6)

    raise ValueError(f"manual_determinant mendukung matriks 2x2 dan 3x3 (diterima {rows}x{cols}).")


def manual_determinant_detail(matrix: NumericMatrix, tol: float = 1e-9) -> Dict[str, Any]:
    """
    Mengembalikan nilai determinan manual beserta rincian langkah ekspansi rumus
    dan interpretasi status Non-singular vs Singular untuk ditampilkan di UI.
    """
    rows, cols = matrix_dimensions(matrix)
    det_val = manual_determinant(matrix)
    is_singular = abs(det_val) <= tol

    steps: List[str] = []
    if rows == 2:
        a, b = float(matrix[0][0]), float(matrix[0][1])
        c, d = float(matrix[1][0]), float(matrix[1][1])
        steps.append("Rumus 2x2: det(A) = (a11 * a22) - (a12 * a21)")
        steps.append(f"det(A) = ({a:g} * {d:g}) - ({b:g} * {c:g})")
        steps.append(f"det(A) = {a * d:.4f} - {b * c:.4f} = {det_val:.4f}")
    elif rows == 3:
        a11, a12, a13 = float(matrix[0][0]), float(matrix[0][1]), float(matrix[0][2])
        a21, a22, a23 = float(matrix[1][0]), float(matrix[1][1]), float(matrix[1][2])
        a31, a32, a33 = float(matrix[2][0]), float(matrix[2][1]), float(matrix[2][2])

        m11 = a22 * a33 - a23 * a32
        m12 = a21 * a33 - a23 * a31
        m13 = a21 * a32 - a22 * a31

        steps.append("Ekspansi kofaktor baris ke-1: det(A) = a11*M11 - a12*M12 + a13*M13")
        steps.append(f"M11 = ({a22:g}*{a33:g}) - ({a23:g}*{a32:g}) = {m11:.4f}")
        steps.append(f"M12 = ({a21:g}*{a33:g}) - ({a23:g}*{a31:g}) = {m12:.4f}")
        steps.append(f"M13 = ({a21:g}*{a32:g}) - ({a22:g}*{a31:g}) = {m13:.4f}")
        steps.append(
            f"det(A) = ({a11:g} * {m11:.4f}) - ({a12:g} * {m12:.4f}) + ({a13:g} * {m13:.4f}) = {det_val:.4f}"
        )

    if is_singular:
        status = "Singular (det = 0)"
        explanation = (
            "Matriks koefisien A bersifat singular (det(A) = 0), artinya baris-baris kriteria "
            "bergantung linier sehingga matriks A tidak memiliki invers. Akibatnya, SPL A*w = b "
            "tidak mempunyai solusi tunggal (bisa tak hingga banyak solusi atau tidak ada solusi). "
            "Catatan: determinan bukan skor kualitas lagu, melainkan indikator invertibilitas sistem."
        )
    else:
        status = "Non-singular (det ≠ 0)"
        explanation = (
            f"Matriks koefisien A bersifat non-singular (det(A) = {det_val:.4f} ≠ 0), artinya "
            "baris-baris kriteria bebas linier dan matriks A dapat diinvers. Akibatnya, SPL A*w = b "
            "dijamin memiliki tepat satu solusi bobot tunggal w. "
            "Catatan: determinan bukan skor kualitas lagu, melainkan syarat eksistensi solusi tunggal SPL."
        )

    return {
        "order": f"{rows}x{cols}",
        "determinant": det_val,
        "is_singular": is_singular,
        "status": status,
        "steps": steps,
        "explanation": explanation,
    }


# ==============================================================================
# 4. OBE & SPL: ELIMINASI GAUSS-JORDAN MANUAL DENGAN PIVOTING
# ==============================================================================

def _snapshot_matrix(mat: NumericMatrix) -> NumericMatrix:
    """Membuat salinan matriks dengan pembulatan rapi untuk log langkah OBE."""
    cleaned: NumericMatrix = []
    for row in mat:
        clean_row: List[float] = []
        for val in row:
            # Hilangkan angka -0.0 akibat presisi floating point
            num = 0.0 if abs(val) < 1e-10 else round(val, 6)
            clean_row.append(num)
        cleaned.append(clean_row)
    return cleaned


def manual_gauss_jordan(
    A: NumericMatrix,
    b: Sequence[float],
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """
    Menyelesaikan Sistem Persamaan Linier (SPL) A * w = b secara manual menggunakan
    Operasi Baris Elementer (OBE) metode Gauss-Jordan dengan Partial Pivoting.

    Tiga jenis OBE yang direkam ke dalam log langkah:
    1. Pertukaran baris (R_i <-> R_j) saat pivoting untuk mencegah pembagian nol.
    2. Perkalian baris dengan skalar tak nol (R_i <- (1/pivot) * R_i).
    3. Penjumlahan kelipatan satu baris ke baris lain (R_k <- R_k - factor * R_i).

    Mengembalikan:
    - augmented_initial : Matriks augmented awal [A | b]
    - ref_matrix        : Matriks bentuk eselon baris (REF) setelah eliminasi maju
    - rref_matrix       : Matriks bentuk eselon baris tereduksi (RREF)
    - steps             : Daftar log langkah OBE secara berurutan
    - rank_a            : Rank matriks koefisien A
    - rank_augmented    : Rank matriks augmented [A | b]
    - solution_type     : "Solusi Tunggal", "Tak Hingga Banyak Solusi", atau "Tidak Ada Solusi"
    - solution          : Vektor solusi w (list float) jika tunggal, atau None
    - interpretation    : Penjelasan matematis jenis solusi
    """
    rows, cols = matrix_dimensions(A)
    if rows == 0 or cols == 0:
        raise ValueError("Matriks A tidak boleh kosong.")
    if len(b) != rows:
        raise ValueError(f"Panjang vektor b ({len(b)}) harus sama dengan jumlah baris A ({rows}).")

    # Susun matriks augmented [A | b] berukuran rows x (cols + 1)
    aug: NumericMatrix = []
    for i in range(rows):
        aug.append([float(A[i][j]) for j in range(cols)] + [float(b[i])])

    initial_snapshot = _snapshot_matrix(aug)
    steps: List[Dict[str, Any]] = [
        {
            "step": 0,
            "phase": "Inisialisasi",
            "operation": "Matriks Augmented Awal [A | b]",
            "notation": "[A | b]",
            "description": "Menyusun koefisien kriteria A dan vektor target b ke dalam matriks augmented.",
            "matrix": initial_snapshot,
        }
    ]

    step_counter = 0
    pivot_positions: List[Tuple[int, int]] = []
    pivot_row = 0

    # --- FASE 1: Eliminasi Maju (Menuju Bentuk Eselon Baris / REF) ---
    for col in range(cols):
        if pivot_row >= rows:
            break

        # Partial Pivoting: cari elemen dengan nilai absolut terbesar pada kolom saat ini
        max_row = pivot_row
        max_val = abs(aug[pivot_row][col])
        for r in range(pivot_row + 1, rows):
            if abs(aug[r][col]) > max_val:
                max_val = abs(aug[r][col])
                max_row = r

        # Jika seluruh entri di bawah kolom ini bernilai nol, kolom tidak memiliki pivot
        if max_val <= tol:
            continue

        # OBE 1: Pertukaran baris jika baris pivot bukan baris dengan nilai maksimum
        if max_row != pivot_row:
            aug[pivot_row], aug[max_row] = aug[max_row], aug[pivot_row]
            step_counter += 1
            steps.append(
                {
                    "step": step_counter,
                    "phase": "Eliminasi Maju (REF)",
                    "operation": "Pertukaran Baris (Pivoting)",
                    "notation": f"R{pivot_row + 1} <-> R{max_row + 1}",
                    "description": (
                        f"Menukar baris {pivot_row + 1} dengan baris {max_row + 1} agar elemen pivot "
                        f"di kolom {col + 1} bernilai terbesar ({aug[pivot_row][col]:.4f}) dan tidak nol."
                    ),
                    "matrix": _snapshot_matrix(aug),
                }
            )

        # OBE 2: Normalisasi baris pivot agar elemen pivot menjadi 1 (leading 1)
        pivot_val = aug[pivot_row][col]
        if abs(pivot_val - 1.0) > tol:
            for c in range(col, cols + 1):
                aug[pivot_row][c] = aug[pivot_row][c] / pivot_val
            step_counter += 1
            steps.append(
                {
                    "step": step_counter,
                    "phase": "Eliminasi Maju (REF)",
                    "operation": "Perkalian Skalar Tak Nol",
                    "notation": f"R{pivot_row + 1} <- (1 / {pivot_val:.4f}) * R{pivot_row + 1}",
                    "description": f"Membagi baris {pivot_row + 1} dengan {pivot_val:.4f} untuk membentuk pivot bernilai 1.",
                    "matrix": _snapshot_matrix(aug),
                }
            )

        # OBE 3: Eliminasi elemen di bawah pivot pada kolom yang sama menjadi 0
        for r in range(pivot_row + 1, rows):
            factor = aug[r][col]
            if abs(factor) > tol:
                for c in range(col, cols + 1):
                    aug[r][c] = aug[r][c] - factor * aug[pivot_row][c]
                step_counter += 1
                sign = "-" if factor >= 0 else "+"
                steps.append(
                    {
                        "step": step_counter,
                        "phase": "Eliminasi Maju (REF)",
                        "operation": "Penjumlahan Kelipatan Baris",
                        "notation": f"R{r + 1} <- R{r + 1} {sign} {abs(factor):.4f} * R{pivot_row + 1}",
                        "description": (
                            f"Mengeliminasi elemen kolom {col + 1} pada baris {r + 1} menjadi 0 "
                            f"menggunakan baris pivot {pivot_row + 1}."
                        ),
                        "matrix": _snapshot_matrix(aug),
                    }
                )

        pivot_positions.append((pivot_row, col))
        pivot_row += 1

    ref_snapshot = _snapshot_matrix(aug)

    # --- FASE 2: Eliminasi Mundur (Menuju Bentuk Eselon Baris Tereduksi / RREF) ---
    for p_row, p_col in reversed(pivot_positions):
        for r in range(p_row - 1, -1, -1):
            factor = aug[r][p_col]
            if abs(factor) > tol:
                for c in range(p_col, cols + 1):
                    aug[r][c] = aug[r][c] - factor * aug[p_row][c]
                step_counter += 1
                sign = "-" if factor >= 0 else "+"
                steps.append(
                    {
                        "step": step_counter,
                        "phase": "Eliminasi Mundur (RREF)",
                        "operation": "Penjumlahan Kelipatan Baris",
                        "notation": f"R{r + 1} <- R{r + 1} {sign} {abs(factor):.4f} * R{p_row + 1}",
                        "description": (
                            f"Mengeliminasi elemen di atas pivot kolom {p_col + 1} pada baris {r + 1} "
                            f"menjadi 0 untuk membentuk matriks eselon baris tereduksi (RREF)."
                        ),
                        "matrix": _snapshot_matrix(aug),
                    }
                )

    rref_snapshot = _snapshot_matrix(aug)

    # --- ANALISIS RANK & JENIS SOLUSI SPL ---
    rank_a = 0
    rank_aug = 0
    inconsistent_row: Optional[int] = None

    for i in range(rows):
        row_a_nonzero = any(abs(aug[i][j]) > tol for j in range(cols))
        b_nonzero = abs(aug[i][cols]) > tol
        if row_a_nonzero:
            rank_a += 1
            rank_aug += 1
        elif b_nonzero:
            rank_aug += 1
            if inconsistent_row is None:
                inconsistent_row = i + 1

    solution: Optional[List[float]] = None
    if rank_a < rank_aug:
        solution_type = "Tidak Ada Solusi"
        interpretation = (
            f"Sistem inkonsisten karena rank(A) = {rank_a} < rank([A|b]) = {rank_aug}. "
            f"Pada baris {inconsistent_row} RREF muncul kontradiksi [0, ..., 0 | c != 0], "
            "sehingga tidak ada vektor bobot w yang memenuhi seluruh persamaan secara bersamaan."
        )
    elif rank_a == cols:
        solution_type = "Solusi Tunggal"
        sol_vec = [0.0 for _ in range(cols)]
        for p_row, p_col in pivot_positions:
            val = aug[p_row][cols]
            sol_vec[p_col] = 0.0 if abs(val) < 1e-10 else round(val, 6)
        solution = sol_vec
        weight_sum = round(sum(sol_vec), 6)
        interpretation = (
            f"Sistem konsisten dengan solusi tunggal karena rank(A) = rank([A|b]) = {cols}. "
            f"Vektor bobot w = [{', '.join(f'{x:.4f}' for x in sol_vec)}] (jumlah bobot = {weight_sum:.4f})."
        )
    else:
        solution_type = "Tak Hingga Banyak Solusi"
        free_vars = cols - rank_a
        interpretation = (
            f"Sistem konsisten namun bergantung linier karena rank(A) = rank([A|b]) = {rank_a} < {cols}. "
            f"Terdapat {free_vars} variabel bebas, sehingga ada tak hingga banyak kombinasi bobot w "
            "yang memenuhi A*w = b (sistem underdetermined / singular)."
        )

    return {
        "augmented_initial": initial_snapshot,
        "ref_matrix": ref_snapshot,
        "rref_matrix": rref_snapshot,
        "steps": steps,
        "rank_a": rank_a,
        "rank_augmented": rank_aug,
        "num_variables": cols,
        "solution_type": solution_type,
        "solution": solution,
        "interpretation": interpretation,
    }


# ==============================================================================
# 5. TRANSFORMASI LINIER (IMPLEMENTASI MANUAL)
# ==============================================================================

def manual_linear_transformation(
    weights: Sequence[float],
    feature_vectors: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Menerapkan Transformasi Linier menggunakan bobot w = [w1, w2, w3]^T terhadap
    setiap vektor fitur lagu x = [x_genre, x_rating, x_pop]^T.

    Dua bentuk transformasi ditampilkan secara transparan:
    1. Matriks skala diagonal T_scale = diag(w1, w2, w3) (3x3) memetakan R^3 -> R^3:
       x' = T_scale * x  (menunjukkan kontribusi tiap fitur sebelum & sesudah pembobotan).
    2. Matriks proyeksi T_proj = [[w1, w2, w3]] (1x3) memetakan R^3 -> R^1:
       y = T_proj * x    (menghasilkan skor prediksi akhir skala 0..5).
    """
    if len(weights) != 3:
        raise ValueError("Transformasi linier membutuhkan tepat 3 bobot [w1, w2, w3].")

    w1, w2, w3 = float(weights[0]), float(weights[1]), float(weights[2])
    t_scale: NumericMatrix = [
        [round(w1, 6), 0.0, 0.0],
        [0.0, round(w2, 6), 0.0],
        [0.0, 0.0, round(w3, 6)],
    ]
    t_proj: NumericMatrix = [[round(w1, 6), round(w2, 6), round(w3, 6)]]

    transformed_items: List[Dict[str, Any]] = []
    for item in feature_vectors:
        x_before = [float(v) for v in item["vector_before"]]
        x_weighted = [round(v, 6) for v in manual_matrix_vector_multiply(t_scale, x_before)]
        y_proj = manual_matrix_vector_multiply(t_proj, x_before)
        predicted_score = round(y_proj[0], 4)

        transformed_items.append(
            {
                "song_id": item["song_id"],
                "title": item["title"],
                "artist": item["artist"],
                "genre": item["genre"],
                "vector_before": [round(v, 4) for v in x_before],
                "vector_after_scale": [round(v, 4) for v in x_weighted],
                "predicted_score": predicted_score,
                "formula_trace": (
                    f"({w1:.4f} * {x_before[0]:.2f}) + "
                    f"({w2:.4f} * {x_before[1]:.2f}) + "
                    f"({w3:.4f} * {x_before[2]:.2f}) = {predicted_score:.4f}"
                ),
            }
        )

    return {
        "T_scale": t_scale,
        "T_projection": t_proj,
        "items": transformed_items,
    }


# ==============================================================================
# 6. NILAI & VEKTOR EIGEN (MODUL EKSPLORASI + VERIFIKASI NUMERIK S*v ≈ lambda*v)
# ==============================================================================

def compute_eigen_analysis(similarity_matrix: NumericMatrix, tol: float = 1e-6) -> Dict[str, Any]:
    """
    Menghitung pasangan eigenvalue (lambda) dan eigenvector (v) dari matriks persegi
    simetris S (matriks kemiripan antar-pengguna) menggunakan numpy.linalg.eig, lalu
    MEMVERIFIKASI secara numerik persamaan S * v ≈ lambda * v menggunakan perkalian
    matriks-vektor MANUAL (manual_matrix_vector_multiply).
    """
    rows, cols = matrix_dimensions(similarity_matrix)
    if rows == 0 or rows != cols:
        raise ValueError("Matriks untuk analisis eigen harus matriks persegi tak kosong.")

    np_s = np.array(similarity_matrix, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(np_s)

    # Karena matriks kemiripan S real dan simetris, seluruh nilai eigen bernilai real.
    # Ambil bagian real dan urutkan dari nilai eigen terbesar ke terkecil.
    real_vals = np.real(eigenvalues)
    real_vecs = np.real(eigenvectors)
    order = np.argsort(real_vals)[::-1]

    pairs: List[Dict[str, Any]] = []
    all_verified = True

    for rank_idx, idx in enumerate(order, start=1):
        lam = float(real_vals[idx])
        vec = [float(real_vecs[r, idx]) for r in range(rows)]

        # Hitung S * v menggunakan fungsi MANUAL (bukan numpy.dot / @)
        sv = manual_matrix_vector_multiply(similarity_matrix, vec)
        # Hitung lambda * v secara manual
        lv = [lam * val for val in vec]

        # Hitung galat (error) per elemen dan norma Euclidean ||S*v - lambda*v||_2
        abs_errors = [abs(sv[i] - lv[i]) for i in range(rows)]
        max_error = max(abs_errors) if abs_errors else 0.0
        l2_error = math.sqrt(sum((sv[i] - lv[i]) ** 2 for i in range(rows)))
        is_valid = l2_error < tol
        if not is_valid:
            all_verified = False

        pairs.append(
            {
                "index": rank_idx,
                "eigenvalue": round(lam, 6),
                "eigenvector": [round(val, 6) for val in vec],
                "S_times_v": [round(val, 6) for val in sv],
                "lambda_times_v": [round(val, 6) for val in lv],
                "abs_errors": [float(f"{err:.2e}") for err in abs_errors],
                "max_error": float(f"{max_error:.2e}"),
                "l2_error": float(f"{l2_error:.2e}"),
                "verified": is_valid,
            }
        )

    return {
        "matrix_order": f"{rows}x{cols}",
        "tolerance": tol,
        "all_verified": all_verified,
        "pairs": pairs,
        "formula": "S * v = lambda * v",
        "explanation": (
            "Matriks kemiripan antar-pengguna S bersifat persegi dan simetris (S = S^T). "
            "Nilai eigen terbesar mencerminkan pola klaster selera musik paling dominan di antara pengguna. "
            "Kolom verifikasi membuktikan bahwa perkalian manual S*v cocok dengan lambda*v hingga galat numerik sangat kecil."
        ),
    }
