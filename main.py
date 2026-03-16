import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL']  = '2'

from loader_csv    import load_csv, split_features_target
from preprocessing import MinMaxNormalisasi, splitDataset
from experiment_runner import (
    runPhase1_Optimizer,
    runPhase2_Activation,
    runPhase3_Architecture,
    runFinal,
    HASIL_DIR
)

# ─── Load & Preprocess ──────────────────────────────────────────────────────────
data = load_csv("dataset/winequality_red.csv")
X, y = split_features_target(data)
X    = MinMaxNormalisasi(X)
X_train, X_test, y_train, y_test = splitDataset(X, y)

print("\n╔══════════════════════════════════════════════════════════════════════╗")
print("║          ANN MODIFICATION – EXPERIMENT FRAMEWORK                    ║")
print("╠══════════════════════════════════════════════════════════════════════╣")
print(f"║  Dataset  : Wine Quality Red                                         ║")
print(f"║  X_train  : {X_train.shape}                                          ║")
print(f"║  X_test   : {X_test.shape}                                           ║")
print(f"║  Output   : Grafik & CSV → folder '{HASIL_DIR}/'                     ║")
print("╚══════════════════════════════════════════════════════════════════════╝")

# ─── Menu ───────────────────────────────────────────────────────────────────────
print("""
Pilih mode eksperimen:
  [1] Phase 1 – Uji Optimizer (GD, SGD, ADAM)
  [2] Phase 2 – Uji Aktivasi  (ReLU, Tanh, Sigmoid)
  [3] Phase 3 – Uji Arsitektur
  [4] Final Run – Perbandingan Konfigurasi Terbaik
  [all] Jalankan semua phase secara berurutan (REKOMENDASI)
""")

import sys
if len(sys.argv) > 1:
    pilihan = sys.argv[1].strip().lower()
    print(f"Menggunakan input argumen: {pilihan}")
else:
    pilihan = input("Masukkan pilihan (1/2/3/4/all): ").strip().lower()

# State best config (default baseline jika phase sebelumnya tidak dijalankan)
best_optimizer   = 'adam'
best_activation  = 'relu'
best_architecture= [64, 64]

phase1_results = []
phase2_results = []
phase3_results = []

# ─── Jalankan Phase ─────────────────────────────────────────────────────────────

if pilihan in ('1', 'all'):
    phase1_results, best_optimizer = runPhase1_Optimizer(
        X_train, X_test, y_train, y_test
    )

if pilihan in ('2', 'all'):
    phase2_results, best_activation = runPhase2_Activation(
        X_train, X_test, y_train, y_test, best_optimizer
    )

if pilihan in ('3', 'all'):
    phase3_results, best_architecture = runPhase3_Architecture(
        X_train, X_test, y_train, y_test, best_optimizer, best_activation
    )

if pilihan in ('4', 'all'):
    # Jika tidak ada hasil phase sebelumnya, gunakan default baseline
    if not phase1_results:
        print("\n  [INFO] Phase 1 tidak dijalankan sebelumnya. "
              "Menggunakan baseline: Optimizer=ADAM")
    if not phase2_results:
        print("  [INFO] Phase 2 tidak dijalankan sebelumnya. "
              "Menggunakan baseline: Aktivasi=ReLU")
    if not phase3_results:
        print("  [INFO] Phase 3 tidak dijalankan sebelumnya. "
              "Menggunakan baseline: Arsitektur=[64,64]")

    runFinal(
        X_train, X_test, y_train, y_test,
        best_optimizer, best_activation, best_architecture,
        phase1_results or [{'test_mse': 9999, 'label': 'ADAM'}],
        phase2_results or [{'test_mse': 9999, 'label': 'ReLU'}],
        phase3_results or [{'test_mse': 9999, 'label': '[64,64]'}],
    )

if pilihan not in ('1', '2', '3', '4', 'all'):
    print("\n  [ERROR] Pilihan tidak valid. Jalankan ulang dan pilih 1/2/3/4/all.")

print("\n  Semua eksperimen selesai. Lihat hasil di folder 'hasil/'.")