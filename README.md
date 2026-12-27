# Sonora Matriks: Aplikasi Sistem Rekomendasi Musik Berbasis Aljabar Matriks

Aplikasi web **Sistem Rekomendasi Musik** untuk Proyek 1 Mata Kuliah **Aljabar Matriks (2 SKS)**, Program Studi Teknologi Informasi, Politeknik Caltex Riau (PCR).

Backend dibangun menggunakan **Python (FastAPI)** dengan implementasi algoritma matriks manual dari nol pada `matrix_core.py`, sedangkan antarmuka web menggunakan **HTML, Tailwind CSS (bundel lokal offline), dan Vanilla JavaScript**.

---

## 1. Struktur Folder Proyek

```text
musik-aljabar-matriks/
├── app.py                      # Server backend FastAPI dan endpoint REST API
├── matrix_core.py              # Algoritma Aljabar Matriks MANUAL (pure Python loop)
├── test_manual_validation.py   # Pengujian validasi hitungan manual 2x2/3x3 & kasus singular
├── requirements.txt            # Daftar dependensi Python
├── README.md                   # Panduan instalasi, struktur, dan cara menjalankan
├── data/
│   ├── songs.csv               # Dataset awal 10 lagu (judul, artis, genre, popularitas, durasi, tahun)
│   └── ratings.csv             # Matriks rating R awal (6 pengguna x 10 lagu, kosong = None)
└── static/
    ├── index.html              # Antarmuka web 2 tab (Core Engine vs Laboratorium Matriks)
    ├── styles.css              # Sistem desain editorial studio musik (Tema Terang & Gelap)
    ├── app.js                  # Logika interaksi UI, pemutar simulasi, dan panggilan API
    └── vendor/
        └── tailwind.min.css    # Tailwind CSS lokal agar 100% dapat dijalankan offline
```

---

## 2. Pemisahan Jujur: Fitur Utama (Core Engine) vs Modul Eksplorasi

Sesuai prinsip Kejujuran Matematis pada modul proyek:

| No | Materi Aljabar Matriks | Peran pada Aplikasi | Implementasi & Lokasi |
|----|------------------------|---------------------|-----------------------|
| 1 | **Dasar-dasar Matriks** | Representasi Utama & Eksplorasi | Matriks rating `R` (`m x n`), transpose `R^T`, perkalian skalar `k * R`, penjumlahan `A + A`, dan perkalian `A * w` di `matrix_core.py`. |
| 2 | **Ruang Vektor** | **Core Engine** | Vektor profil pengguna dan `manual_cosine_similarity` hanya pada irisan lagu yang sama-sama sudah dirating (`None` tidak pernah diubah menjadi `0`). |
| 3 | **Sistem Persamaan Linier (SPL)** | **Core Engine** | Menyusun dan menyelesaikan `A * w = b` untuk bobot 3 kriteria (`w1` genre, `w2` rating/kolaboratif, `w3` popularitas) serta klasifikasi 3 jenis solusi. |
| 4 | **Operasi Baris Elementer (OBE)** | **Core Engine & Validasi** | `manual_gauss_jordan` dengan partial pivoting yang merekam log langkah tukar baris, kali skalar, dan eliminasi baris hingga REF dan RREF. |
| 5 | **Transformasi Linier** | **Core Engine** | `manual_linear_transformation` menerapkan matriks skala `T_scale` (3x3) dan matriks proyeksi `T_proj` (1x3) untuk memetakan vektor fitur `x` ke skor prediksi `y = T * x`. |
| 6 | **Determinan** | **Modul Eksplorasi** | `manual_determinant` untuk matriks 2x2 dan 3x3, menjelaskan status Non-singular (`det != 0`) vs Singular (`det = 0`) + tombol uji kasus batas singular. Determinan tidak diklaim sebagai skor kualitas lagu. |
| 7 | **Nilai & Vektor Eigen** | **Modul Eksplorasi** | `compute_eigen_analysis` pada matriks kemiripan simetris `S` (`numpy.linalg.eig`) dilengkapi tabel verifikasi numerik manual `S * v ≈ lambda * v` dan galat Euclidean. |

---

## 3. Aturan Kritis Representasi Data

- Dataset awal berisi **6 Pengguna x 10 Lagu** (skala rating 1 sampai 5).
- Lagu yang belum dirating pengguna **wajib** direpresentasikan sebagai `None` di Python, sel kosong di CSV, dan tanda `-` pada UI.
- Pada `manual_cosine_similarity`, perhitungan dot product dan magnitudo vektor hanya dilakukan pada irisan indeks lagu yang sama-sama sudah dirating oleh kedua pengguna.

---

## 4. Panduan Instalasi dan Menjalankan Aplikasi

Pastikan **Python 3.10+** sudah terpasang di komputer Anda.

### Langkah 1: Masuk ke Folder Proyek
```powershell
cd "D:\.KULIAH\.SEMESTER 3\AljabarMatriks\Projek\musik-aljabar-matriks"
```

### Langkah 2: Buat & Aktifkan Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Untuk Linux/macOS: `source .venv/bin/activate`)*

### Langkah 3: Instal Dependensi
```powershell
pip install -r requirements.txt
```

### Langkah 4: Jalankan Uji Validasi Perhitungan Manual
```powershell
python test_manual_validation.py
```
Pastikan seluruh 6 skenario pengujian (Dasar Matriks, Cosine Similarity irisan, Determinan normal & singular, OBE Gauss-Jordan + 3 jenis solusi SPL, Transformasi Linier, dan verifikasi Eigen) mencetak `[LULUS]`.

### Langkah 5: Jalankan Server Web Aplikasi
```powershell
python app.py
```
atau:
```powershell
uvicorn app:app --reload --port 8000
```

Buka browser dan kunjungi:
- **Aplikasi Web:** `http://127.0.0.1:8000`
- **Dokumentasi API (Swagger):** `http://127.0.0.1:8000/docs`

---

## 5. Skenario Pengujian Cepat untuk Demonstrasi Dosen

1. **Ubah Rating & Lihat Perubahan Rekomendasi (Tab 01):**
   Pilih profil `U01 - Nadya`, klik tombol rating `1-5` atau `-` pada katalog lagu, dan amati **Top 3 Rekomendasi** serta vektor profil berubah secara langsung.
2. **Simulasi Pemutar & Filter Katalog (Tab 01):**
   Klik `Putar Simulasi` pada kartu rekomendasi atau baris lagu, gunakan filter genre/status, atau tambah pengguna/lagu baru serta impor/ekspor CSV.
3. **Uji Kasus Batas Singular `det = 0` (Tab 02 > Materi 03 & 06):**
   Buka tab **Laboratorium Matriks**, lalu klik tombol **Uji Kasus Batas (Singular / det = 0, Tak Hingga)** dan **Uji Kasus Batas (Singular / det = 0, Tidak Ada Solusi)**. Periksa perubahan nilai `det(A) = 0`, log langkah OBE hingga RREF, dan klasifikasi solusi SPL.
4. **Verifikasi Numerik Eigen `S * v ≈ lambda * v` (Tab 02 > Materi 07):**
   Gulir ke bagian Nilai & Vektor Eigen untuk melihat pembuktian numerik hasil perkalian manual `S * v` dibandingkan dengan `lambda * v` beserta nilai galat `||S*v - lambda*v||_2`.
