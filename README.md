# ANN Modification Experiment Framework

Eksperimen Artificial Neural Network (ANN) menggunakan dataset **Wine Quality Red** untuk task **Regresi**. Framework eksperimen ini membandingkan teknik pembelajaran (Optimizer), fungsi aktivasi, dan arsitektur hidden layer yang berbeda guna mencari konfigurasi paling optimal (Test MSE terkecil dengan meminimalisir overfitting).

> **Konfigurasi Default (Baseline):** Learning Rate = `0.001`, Epochs = `500`, Batch Size = `32`, Loss Function = `MSE`.

---

## 🚀 Cara Menjalankan (How to Run)

1. Pastikan Anda memiliki Python (opsional dalam *virtual environment*).
2. Install *dependency*:
   ```bash
   pip install tensorflow matplotlib scikit-learn tabulate
   ```
3. Jalankan file `main.py` menggunakan argumen Command Line:
   ```bash
   # Menjalankan spesifik phase:
   python main.py 1   # -> Uji Optimizer (Phase 1)
   python main.py 2   # -> Uji Fungsi Aktivasi (Phase 2)
   python main.py 3   # -> Uji Arsitektur (Phase 3)
   python main.py 4   # -> Final Run (Perbandingan Konfigurasi Terbaik)

   # ATAU Jalankan SEMUA phase secara berurutan
   python main.py all
   ```
   *Jika tidak menggunakan CLI argument (menjalankan `python main.py`), program akan menampilkan prompt input di terminal.*

---

## 🛠 Apa yang Diubah dari Kode Awal?

1. **Refactoring Codebase (`modelANN.py`)**:
   - Fungsi build dan compile dinamis. Sekarang bisa menerima input `optimizer_name`, `architecture` (custom units list), dan `activation`.
   - Menambahkan tracking waktu eksekusi training dan jumlah parameter layer (`Cost`).
   - Plotting sekarang langsung **disimpan ke folder** (`hasil/`) dan dibuat lebih rapi (multi-subplot untuk membandingkan loss/prediksi).
2. **Memisahkan Logic Eksperimen (`experiment_runner.py`)**:
   - Skrip utama untuk menjalankan loop eksperimen berdasarkan Phase 1, Phase 2, Phase 3, dan Final Run.
   - Fitur autogenerate hasil output berupa Terminal Table (dibuat menggunakan `tabulate`) dan CSV Report.
3. **Orchestrator Selection (`main.py`)**:
   - Menambahkan selektor argumen untuk memudahkan eksekusi terpisah / debugging, serta memastikan konfigurasi `Best Result` dari masing-masing phase diestafetkan ke phase selanjutnya.

---

## 📊 Hasil Eksperimen Singkat

Eksperimen mencari metrik **Test MSE terendah** dan **Overfitting Gap terendah (Good Fit)**:

1. **Phase 1 (Uji Optimizer)**
   - Kandidat: GD vs SGD(Momentum=0.9) vs ADAM
   - *Pemenang:* **SGD**. ADAM menghasilkan Train Error terkecil, namun overfit paling parah.
2. **Phase 2 (Uji Aktivasi)**
   - Kandidat: ReLU vs Tanh vs Sigmoid
   - *Pemenang:* **ReLU** (Konsisten dan tidak mengalami *vanishing gradient* separah Sigmoid).
3. **Phase 3 (Uji Arsitektur)**
   - Kandidat: `[128,128]` vs `[64,64]` vs `[32,32]` vs `[128,64,32]`
   - *Pemenang:* **`[32, 32]`**. Kapasitas yang lebih kecil justru mencegah model *memorizing* data training, menghasilkan test generalisasi yang lebih luar biasa dengan parameter sangat hemat (hanya ~1.400 params).

### 🏆 Konfigurasi Optimal Akhir (Final Best)
- **Optimizer**   : SGD (dengan Momentum)
- **Aktivasi**    : ReLU
- **Arsitektur**  : `[32, 32]` (2 Hidden Layer Kecil)
- **Test MSE**    : ~`0.373`
- *Model sangat stabil dan zero-overfitting.* (Lihat laporan lengkap di folder `hasil/`).

---
📁 Seluruh output, grafik `.png`, dan laporan CSV dari testing di-generate otomatis ke dalam directory `hasil/` ketika Anda me-run script ini.
