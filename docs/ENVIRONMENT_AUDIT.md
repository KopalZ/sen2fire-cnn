# Laporan Audit Lingkungan Pengembangan (Environment Audit)

**Proyek:** Multispectral Wildfire Detection Using Convolutional Neural Networks on the Sen2Fire Dataset  
**Domain:** Deep Learning / Computer Vision / Remote Sensing  
**Tanggal Audit:** 15 November 2026  
**Status Evaluasi:** Selesai (Audit Menyeluruh)

---

## 1. Ringkasan Eksekutif

Audit ini dilakukan untuk mengevaluasi kelayakan perangkat keras dan perangkat lunak lokal sebelum memulai pengunduhan dataset **Sen2Fire** serta pengembangan model Convolutional Neural Network (CNN) multispektral.

Berdasarkan hasil audit:
- Perangkat lokal beroperasi menggunakan prosesor **AMD Ryzen 5 5500U (6 core, 12 logical processors)** dengan **RAM total 8 GB** (hanya tersisa **~576 MB RAM bebas** saat audit).
- Grafis perangkat hanya menggunakan **AMD Radeon(TM) Graphics (iGPU)** dengan alokasi memori internal 512 MB. **Tidak terdapat discrete GPU NVIDIA**, sehingga akselerasi **NVIDIA CUDA tidak dapat digunakan** pada mesin lokal.
- Kapasitas disk sangat terbatas: **Drive C: tersisa 8.33 GB** dan **Drive D: tersisa 16.18 GB**.
- Versi Python yang terpasang adalah **Python 3.14.4** dengan **PyTorch 2.14.1+cpu**. PyTorch lokal hanya berjalan pada mode CPU (`torch.cuda.is_available() == False`), dan pustaka computer vision seperti `torchvision` belum terpasang.
- **Kesimpulan Utama:** Pelatihan model CNN multispektral **sangat tidak disarankan dilakukan secara lokal** karena keterbatasan fatal pada GPU (tanpa CUDA), RAM bebas yang kritis (<600 MB), serta ruang disk yang sempit. **Google Colab direkomendasikan secara penuh** sebagai lingkungan utama untuk preprocessing skala penuh dan training model.

---

## 2. Spesifikasi Sistem Operasi & Perangkat Keras

Hasil verifikasi langsung terhadap sistem operasi dan komponen perangkat keras lokal disajikan pada tabel di bawah ini:

| Komponen | Spesifikasi / Nilai Terdeteksi | Status & Catatan |
| :--- | :--- | :--- |
| **Sistem Operasi** | Microsoft Windows 11 Home Single Language | 64-bit OS, Versi 10.0.26300 (Build 26300) |
| **CPU** | AMD Ryzen 5 5500U with Radeon Graphics | 6 Physical Cores, 12 Logical Processors, Base Clock 2.10 GHz |
| **Total RAM** | 7.35 GB (~8.00 GB Fisik) | `TotalVisibleMemorySize`: 7.711.036 KB |
| **RAM Bebas (Available)** | **~576.30 MB** (590.128 KB) | **Kritis** (>92% terpakai oleh sistem & aplikasi background) |
| **Penyimpanan Drive C:** | Total: 182.70 GB \| **Bebas: 8.33 GB** | NTFS, Sisa ruang ~4.5% (**Kritis**) |
| **Penyimpanan Drive D:** | Total: 292.97 GB \| **Bebas: 16.18 GB** | NTFS, Sisa ruang ~5.5% (**Terbatas**) |
| **GPU Terdeteksi** | AMD Radeon(TM) Graphics | Integrated GPU (APU), Adapter RAM: 512 MB |
| **Discrete GPU (NVIDIA)** | **Tidak ada** | Perintah `nvidia-smi` tidak ditemukan di sistem |
| **Dukungan CUDA** | **TIDAK DIDUKUNG / TIDAK TERSEDIA** | CUDA adalah teknologi eksklusif GPU NVIDIA |

---

## 3. Spesifikasi Perangkat Lunak Pengembangan

Hasil pemeriksaan dependensi pemrograman dan ekosistem AI lokal:

| Perangkat Lunak | Versi Terpasang | Status Verifikasi | Catatan Teknis |
| :--- | :--- | :--- | :--- |
| **Python** | 3.14.4 (64-bit) | Terverifikasi | Path: `C:\Users\User\AppData\Local\Programs\Python\Python314` |
| **pip** | 26.2.1 | Terverifikasi | Berjalan di bawah Python 3.14 |
| **Git** | 2.51.0.windows.1 | Terverifikasi | Siap digunakan untuk version control |
| **PyTorch (`torch`)** | 2.14.1+cpu | Terpasang (CPU-only) | Menggunakan binary instruksi CPU |
| **Deteksi CUDA di PyTorch**| `False` | Terverifikasi | `torch.cuda.is_available()` mengembalikan nilai `False` |
| **Pustaka Pelengkap AI** | NumPy 2.4.4, OpenCV 5.0.0.93, Pandas 3.0.2, Scikit-Learn 1.9.0, Matplotlib 3.11.2 | Terpasang | Pustaka dasar manipulasi data sudah ada |
| **Pustaka Visi Komputer PyTorch**| `torchvision` **Belum Terpasang** | Belum ada | Dibutuhkan untuk transformasi citra & pretrained backbone |

---

## 4. Analisis Kendala & Keterbatasan Lokal (Bottleneck Analysis)

1. **Bottleneck GPU / Ketiadaan Akselerasi CUDA:**
   - Model CNN multispektral memproses tensor berdimensi tinggi (tinggi $\times$ lebar $\times$ banyak kanal spektral, misalnya 12 kanal Sentinel-2). Operasi konvolusi 2D/3D pada tensor multispektral sangat intensif secara matematis.
   - Tanpa NVIDIA GPU, PyTorch harus mengeksekusi operasi floating-point pada CPU. Pada CPU AMD Ryzen 5 5500U, satu epoch training kemungkinan membutuhkan waktu belasan hingga puluhan kali lebih lama dibandingkan GPU standar, serta memicu panas termal laptop dalam jangka waktu lama.

2. **Bottleneck Memori Sistem (RAM < 600 MB Bebas):**
   - RAM bebas saat ini hanya **~576 MB**.
   - Dataset citra satelit biasanya dimuat menggunakan `DataLoader` dengan `num_workers > 0` dan batch size tertentu. Citra multispektral disimpan dalam format float32 atau uint16 per kanal. Membaca batch data citra ke dalam memori lokal akan segera memicu `MemoryError` (Out Of Memory / OOM) atau menyebabkan sistem Windows mengalami freeze/thrashing karena pembengkakan paging file.

3. **Bottleneck Kapasitas Penyimpanan (Storage):**
   - Drive C hanya menyisakan **8.33 GB**, sedangkan Drive D menyisakan **16.18 GB**.
   - Mengunduh raw dataset Sen2Fire, melakukan ekstraksi archive, menyimpan cache preprocessing (misal: patch/tiling), serta menyimpan checkpoint model (`.pt` / `.pth`) berisiko menghabiskan seluruh sisa ruang penyimpanan di Drive D dan berpotensi mengganggu stabilitas OS di Drive C jika cache lokal bertambah.

4. **Kompatibilitas Versi Python (Python 3.14.4):**
   - Python 3.14 adalah versi yang sangat baru (bleeding-edge). Di ekosistem deep learning, banyak package remote sensing (seperti `rasterio`, `gdal`, `tifffile`, atau `albumentations`) serta pre-built wheel PyTorch dengan akselerasi GPU memiliki stabilitas terbaik pada versi Python 3.10, 3.11, atau 3.12.

---

## 5. Evaluasi Google Colab sebagai Alternatif Komputasi

Google Colab merupakan platform cloud berbasis Jupyter Notebook dari Google yang sangat cocok mengatasi seluruh keterbatasan perangkat keras lokal di atas.

| Kriteria Komparasi | Lingkungan Lokal Saat Ini | Google Colab (Free Tier) |
| :--- | :--- | :--- |
| **Akselerator (GPU)** | Hanya iGPU AMD (Tidak ada CUDA) | **NVIDIA Tesla T4 (15–16 GB VRAM)** dengan dukungan CUDA penuh |
| **Kecepatan Training CNN**| Sangat lambat (CPU bound) | **Akselerasi tinggi** via CUDA Core & Tensor Core |
| **Kapasitas RAM** | 8 GB total (**~576 MB bebas**) | **~12.7 GB high-speed system RAM** |
| **Penyimpanan Kerja** | Drive D: 16.18 GB bebas | **~75–100 GB ephemeral disk** + integrasi Google Drive |
| **Kesiapan Ekosistem** | Butuh build manual, `torchvision` nihil | Pre-installed: PyTorch + CUDA, Torchvision, Scikit-learn, OpenCV |
| **Biaya** | Gratis (menggunakan laptop sendiri) | **Gratis** (dapat ditingkatkan ke Colab Pro jika butuh V100/A100) |

**Kesimpulan Evaluasi:** Google Colab bukan hanya alternatif, melainkan **kebutuhan esensial** untuk mengeksekusi proyek ini secara efektif dan tepat waktu.

---

## 6. Rekomendasi Lingkungan Pengembangan & Strategi Pelaksanaan

### A. Rekomendasi Preprocessing (Lokal vs. Google Colab)
- **Keputusan:** **Preprocessing skala penuh dilakukan di Google Colab.**
- **Rasional:**
  - Citra multispektral Sentinel-2 pada Sen2Fire memerlukan proses normalisasi reflektansi kanal, pemotongan patch (tile slicing), penyaringan awan/nodata, dan augmentasi data. Melakukan proses ini terhadap seluruh dataset membutuhkan throughput disk dan RAM yang besar.
  - Di Colab, dataset dapat diunduh langsung dari server cloud dengan kecepatan unduh puluhan MB/s (menghemat kuota dan waktu lokal), lalu diproses menggunakan RAM Colab dan disimpan dalam format terkompresi (misal `.h5`, `.npz`, atau archive zip) ke Google Drive.
  - **Pengecualian Lokal:** Lingkungan lokal hanya digunakan untuk membuat script / modul Python, menguji logika preprocessing pada 1–2 file sampel tiruan (toy data), serta memeriksa struktur data dan pipeline model.

### B. Rekomendasi Training Model
- **Keputusan:** **Training dilakukan sepenuhnya di Google Colab.**
- **Rasional:**
  - Training CNN pada citra multispektral mustahil efisien tanpa CUDA. GPU T4 di Google Colab memungkinkan penggunaan `batch_size` 16 hingga 64 dengan `mixed precision` (`torch.cuda.amp`), yang mempercepat training hingga puluhan kali lipat dibandingkan CPU AMD 5500U.
  - Checkpoint model dengan performa terbaik (`best_model.pth`) dan log metrik (IoU, F1-score, Precision, Recall) dapat disimpan otomatis ke Google Drive yang ter-mount di Colab.

### C. Rekomendasi Versi Python & PyTorch
- **Versi Python yang Direkomendasikan:** **Python 3.10.x atau 3.11.x**
  - *Alasan:* Python 3.10 dan 3.11 memiliki kompatibilitas binary wheel paling stabil untuk ekosistem geospasial dan deep learning (`torch`, `torchvision`, `gdal`, `rasterio`, `h5py`). Google Colab secara standar menggunakan Python versi ini.
- **Versi PyTorch yang Direkomendasikan:** **PyTorch 2.2+ atau 2.3+ dengan CUDA 12.x**
  - *Alasan:* Mendukung fitur `torch.compile`, otomatisasi mixed precision (`autocast`), dan integrasi optimal dengan torchvision modern untuk arsitektur backbone (misal: ResNet, EfficientNet, atau UNet multispektral).
  - *Lokal:* Jika membuat virtual environment lokal untuk code editing/linting, gunakan Python 3.11/3.12 dengan PyTorch CPU untuk verifikasi sintaks dan pengujian unit (`forward pass` dengan tensor tiruan).

---

## 7. Rencana Alur Kerja (End-to-End Workflow)

Untuk menyiasati batasan hardware lokal tanpa mengorbankan kenyamanan penulisan kode:

```mermaid
flowchart TD
    subgraph Lokal ["Lingkungan Lokal (Laptop Acer / VS Code)"]
        A[Desain Arsitektur CNN & Script Pipeline] --> B[Pengujian Sintaks & Unit Test Dummy Tensor]
        B --> C[Push Kode ke Repositori Git / GitHub]
    end

    subgraph Cloud ["Lingkungan Cloud (Google Colab & Google Drive)"]
        C --> D[Git Clone / Sinkronisasi Kode di Colab]
        E[(Download Dataset Sen2Fire)] --> F[Preprocessing & Patch Tiling di Colab]
        F --> G[Training Model CNN dengan GPU NVIDIA T4]
        G --> H[Evaluasi Metrik & Validasi Model]
        H --> I[(Simpan Best Checkpoint .pth ke Google Drive)]
    end

    subgraph Hasil ["Analisis Akhir"]
        I --> J[Download Bobot Ringan .pth ke Lokal untuk Laporan & Visualisasi]
    end
```

1. **Fase 1 (Lokal):** Menulis kode arsitektur model, loss function (misal: Focal Loss / Dice Loss untuk fire detection), dan dataset loader di VS Code/Antigravity.
2. **Fase 2 (Git/Drive):** Menghubungkan script ke repository GitHub atau Google Drive.
3. **Fase 3 (Colab GPU):** Menjalankan notebook training di Colab, membaca dataset, mengeksekusi training loop dengan CUDA, dan memantau kurva loss.
4. **Fase 4 (Penyimpanan):** Menyimpan weights/checkpoint model terbaik (`best_metric.pth`) dan log evaluasi ke Google Drive.
5. **Fase 5 (Analisis):** Mengunduh file checkpoint kecil (~50–200 MB) ke komputer lokal untuk inferensi sampel atau pembuatan visualisasi laporan akhir.

---
*Laporan ini disusun secara otomatis oleh agen audit sistem dan siap dijadikan acuan teknis proyek.*
