"""
experiment_runner.py
====================
Modul utama untuk menjalankan eksperimen ANN secara terstruktur.

Phase 1 – Uji Optimizer   : GD, SGD, ADAM
Phase 2 – Uji Aktivasi    : ReLU, Tanh, Sigmoid
Phase 3 – Uji Arsitektur  : [128,128], [64,64], [32,32], [128,64,32]
Final   – Konfigurasi Terbaik vs Semua Best Runner-Up
"""

import os
import csv
import numpy as np
from tabulate import tabulate

from modelANN import (
    modelBuild, modelCompile, modelTrain,
    modelEvaluate, modelCost,
    plotLossComparison, plotPredictionComparison, plotFinalComparison
)

# Folder output
HASIL_DIR   = "hasil"
EPOCH       = 500
BATCH       = 32
LR_DEFAULT  = 0.001

# ─── Utilities ─────────────────────────────────────────────────────────────────

def _ensureDir():
    os.makedirs(HASIL_DIR, exist_ok=True)


def _saveCSV(filename: str, rows: list, headers: list):
    """Simpan rows (list of list) ke CSV."""
    _ensureDir()
    path = os.path.join(HASIL_DIR, filename)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"  [CSV disimpan]    → {path}")


def _printTable(headers: list, rows: list, title: str):
    """Print tabel rapi ke terminal."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")
    print(tabulate(rows, headers=headers, tablefmt='fancy_grid', floatfmt='.6f'))
    print()


def _runSingleExperiment(X_train, X_test, y_train, y_test,
                          architecture, activation, optimizer_name,
                          label, lr=LR_DEFAULT, epoch=EPOCH, batch=BATCH):
    """
    Jalankan 1 skenario eksperimen, kembalikan dict hasil lengkap.
    """
    print(f"  ▶ Menjalankan [{label}] ...", end=' ', flush=True)
    model = modelBuild(X_train, architecture=architecture, activation=activation)
    model = modelCompile(model, optimizer_name=optimizer_name, learning_rate=lr)
    hist, model, train_time = modelTrain(model, X_train, y_train, epoch=epoch, batch=batch)
    metrics = modelEvaluate(model, X_test, y_test, hist)
    cost    = modelCost(model, train_time)
    y_pred  = model.predict(X_test, verbose=0).flatten()
    print(f"✓  (Test MSE: {metrics['test_mse']:.4f}, Time: {cost['train_time_s']}s)")
    return {
        'label'       : label,
        'architecture': architecture,
        'activation'  : activation,
        'optimizer'   : optimizer_name,
        **metrics,
        **cost,
        'history'     : hist,
        'y_pred'      : y_pred,
    }


# ─── Phase 1: Optimizer ────────────────────────────────────────────────────────

def runPhase1_Optimizer(X_train, X_test, y_train, y_test):
    """
    Bandingkan GD, SGD, ADAM.
    Fixed: Arsitektur=[64,64], Aktivasi=ReLU.
    """
    print("\n" + "█" * 70)
    print("  PHASE 1 – UJI TEKNIK PEMBELAJARAN (OPTIMIZER)")
    print("█" * 70)
    print(f"  Config: Arsitektur=[64,64], Aktivasi=ReLU, LR={LR_DEFAULT}, Epochs={EPOCH}")

    configs = [
        ('GD',   'gd'),
        ('SGD',  'sgd'),
        ('ADAM', 'adam'),
    ]

    results   = []
    histories = {}
    preds     = {}

    for label, opt_name in configs:
        r = _runSingleExperiment(
            X_train, X_test, y_train, y_test,
            architecture=[64, 64], activation='relu',
            optimizer_name=opt_name, label=label
        )
        results.append(r)
        histories[label] = r['history']
        preds[label]     = r['y_pred']

    # Tabel terminal
    headers = ['Optimizer', 'Train MSE', 'Val MSE', 'Test MSE', 'Test MAE',
               'Params', 'Train Time (s)']
    rows = [
        [r['label'], r['train_mse'], r['val_mse'], r['test_mse'],
         r['test_mae'], r['params'], r['train_time_s']]
        for r in results
    ]
    _printTable(headers, rows, "HASIL PHASE 1 – OPTIMIZER")

    # CSV
    _saveCSV('phase1_optimizer_results.csv', rows, headers)

    # Plot Loss
    plotLossComparison(
        histories,
        title="Phase 1 – Loss per Epoch (Optimizer Comparison)",
        save_path=os.path.join(HASIL_DIR, 'phase1_loss.png')
    )

    # Plot Prediction
    plotPredictionComparison(
        preds, y_test,
        title="Phase 1 – Actual vs Prediction (Optimizer Comparison)",
        save_path=os.path.join(HASIL_DIR, 'phase1_prediction.png')
    )

    # Pilih best berdasarkan Test MSE terkecil
    best = min(results, key=lambda r: r['test_mse'])
    print(f"\n  ★ OPTIMIZER TERBAIK: {best['label']} (Test MSE = {best['test_mse']:.6f})\n")

    return results, best['optimizer']


# ─── Phase 2: Activation ───────────────────────────────────────────────────────

def runPhase2_Activation(X_train, X_test, y_train, y_test, best_optimizer: str):
    """
    Bandingkan ReLU, Tanh, Sigmoid.
    Fixed: Arsitektur=[64,64], Optimizer=best dari Phase 1.
    """
    print("\n" + "█" * 70)
    print("  PHASE 2 – UJI FUNGSI AKTIVASI")
    print("█" * 70)
    print(f"  Config: Arsitektur=[64,64], Optimizer={best_optimizer.upper()}, LR={LR_DEFAULT}, Epochs={EPOCH}")

    configs = [
        ('ReLU',    'relu'),
        ('Tanh',    'tanh'),
        ('Sigmoid', 'sigmoid'),
    ]

    results   = []
    histories = {}
    preds     = {}

    for label, act in configs:
        r = _runSingleExperiment(
            X_train, X_test, y_train, y_test,
            architecture=[64, 64], activation=act,
            optimizer_name=best_optimizer, label=label
        )
        results.append(r)
        histories[label] = r['history']
        preds[label]     = r['y_pred']

    headers = ['Aktivasi', 'Train MSE', 'Val MSE', 'Test MSE', 'Test MAE',
               'Params', 'Train Time (s)']
    rows = [
        [r['label'], r['train_mse'], r['val_mse'], r['test_mse'],
         r['test_mae'], r['params'], r['train_time_s']]
        for r in results
    ]
    _printTable(headers, rows, "HASIL PHASE 2 – FUNGSI AKTIVASI")
    _saveCSV('phase2_activation_results.csv', rows, headers)

    plotLossComparison(
        histories,
        title="Phase 2 – Loss per Epoch (Activation Comparison)",
        save_path=os.path.join(HASIL_DIR, 'phase2_loss.png')
    )
    plotPredictionComparison(
        preds, y_test,
        title="Phase 2 – Actual vs Prediction (Activation Comparison)",
        save_path=os.path.join(HASIL_DIR, 'phase2_prediction.png')
    )

    best = min(results, key=lambda r: r['test_mse'])
    print(f"\n  ★ AKTIVASI TERBAIK: {best['label']} (Test MSE = {best['test_mse']:.6f})\n")

    return results, best['activation']


# ─── Phase 3: Architecture ─────────────────────────────────────────────────────

def runPhase3_Architecture(X_train, X_test, y_train, y_test,
                            best_optimizer: str, best_activation: str):
    """
    Bandingkan arsitektur [128,128], [64,64], [32,32], [128,64,32].
    Fixed: Optimizer & Aktivasi = best dari Phase 1 & 2.
    """
    print("\n" + "█" * 70)
    print("  PHASE 3 – UJI ARSITEKTUR")
    print("█" * 70)
    print(f"  Config: Optimizer={best_optimizer.upper()}, "
          f"Aktivasi={best_activation.upper()}, LR={LR_DEFAULT}, Epochs={EPOCH}")

    configs = [
        ('[128, 128]',      [128, 128]),
        ('[64, 64]',        [64, 64]),
        ('[32, 32]',        [32, 32]),
        ('[128, 64, 32]',   [128, 64, 32]),
    ]

    results   = []
    histories = {}
    preds     = {}

    for label, arch in configs:
        r = _runSingleExperiment(
            X_train, X_test, y_train, y_test,
            architecture=arch, activation=best_activation,
            optimizer_name=best_optimizer, label=label
        )
        results.append(r)
        histories[label] = r['history']
        preds[label]     = r['y_pred']

    headers = ['Arsitektur', 'Train MSE', 'Val MSE', 'Test MSE', 'Test MAE',
               'Params (Cost)', 'Train Time (s)']
    rows = [
        [r['label'], r['train_mse'], r['val_mse'], r['test_mse'],
         r['test_mae'], r['params'], r['train_time_s']]
        for r in results
    ]
    _printTable(headers, rows, "HASIL PHASE 3 – ARSITEKTUR")
    _saveCSV('phase3_architecture_results.csv', rows, headers)

    plotLossComparison(
        histories,
        title="Phase 3 – Loss per Epoch (Architecture Comparison)",
        save_path=os.path.join(HASIL_DIR, 'phase3_loss.png')
    )
    plotPredictionComparison(
        preds, y_test,
        title="Phase 3 – Actual vs Prediction (Architecture Comparison)",
        save_path=os.path.join(HASIL_DIR, 'phase3_prediction.png')
    )

    best = min(results, key=lambda r: r['test_mse'])
    print(f"\n  ★ ARSITEKTUR TERBAIK: {best['label']} (Test MSE = {best['test_mse']:.6f})\n")

    return results, best['architecture']


# ─── Final Run ─────────────────────────────────────────────────────────────────

def runFinal(X_train, X_test, y_train, y_test,
             best_optimizer: str, best_activation: str, best_architecture: list,
             phase1_results, phase2_results, phase3_results):
    """
    Ambil konfigurasi terbaik dari masing-masing phase,
    bandingkan dalam 1 tabel dan grafik.
    """
    print("\n" + "█" * 70)
    print("  FINAL RUN – PERBANDINGAN KONFIGURASI TERBAIK")
    print("█" * 70)

    # Ambil runner-up terbaik dari setiap phase
    best_p1 = min(phase1_results, key=lambda r: r['test_mse'])
    best_p2 = min(phase2_results, key=lambda r: r['test_mse'])
    best_p3 = min(phase3_results, key=lambda r: r['test_mse'])

    scenarios = [
        {
            'label'       : f"Best Optimizer\n({best_p1['label']})",
            'architecture': [64, 64],
            'activation'  : 'relu',
            'optimizer'   : best_optimizer,
        },
        {
            'label'       : f"Best Activation\n({best_p2['label']})",
            'architecture': [64, 64],
            'activation'  : best_activation,
            'optimizer'   : best_optimizer,
        },
        {
            'label'       : f"Best Architecture\n({best_p3['label']})",
            'architecture': best_architecture,
            'activation'  : best_activation,
            'optimizer'   : best_optimizer,
        },
        {
            'label'       : '★ FINAL BEST\n(All Best)',
            'architecture': best_architecture,
            'activation'  : best_activation,
            'optimizer'   : best_optimizer,
        },
    ]

    final_results = []
    histories     = {}
    preds         = {}

    print("\n  Menjalankan ulang semua konfigurasi terbaik ...")
    for sc in scenarios:
        clean_label = sc['label'].replace('\n', ' ')
        r = _runSingleExperiment(
            X_train, X_test, y_train, y_test,
            architecture=sc['architecture'],
            activation=sc['activation'],
            optimizer_name=sc['optimizer'],
            label=clean_label
        )
        final_results.append(r)
        histories[clean_label] = r['history']
        preds[clean_label]     = r['y_pred']

    headers = ['Konfigurasi', 'Optimizer', 'Aktivasi', 'Arsitektur',
               'Train MSE', 'Val MSE', 'Test MSE', 'Test MAE',
               'Params', 'Train Time (s)']
    rows = [
        [r['label'], r['optimizer'].upper(), r['activation'],
         str(r['architecture']),
         r['train_mse'], r['val_mse'], r['test_mse'], r['test_mae'],
         r['params'], r['train_time_s']]
        for r in final_results
    ]
    _printTable(headers, rows, "HASIL FINAL RUN – PERBANDINGAN SEMUA KONFIGURASI TERBAIK")
    _saveCSV('final_comparison.csv', rows, headers)

    # Loss comparison
    plotLossComparison(
        histories,
        title="Final Run – Loss per Epoch (All Best Configs)",
        save_path=os.path.join(HASIL_DIR, 'final_loss.png')
    )

    # Prediction comparison
    plotPredictionComparison(
        preds, y_test,
        title="Final Run – Actual vs Prediction (All Best Configs)",
        save_path=os.path.join(HASIL_DIR, 'final_prediction.png')
    )

    # Bar chart Test MSE
    bar_data = [{'label': r['label'], 'test_mse': r['test_mse']} for r in final_results]
    plotFinalComparison(
        bar_data,
        title="Final Run – Test MSE Comparison (Bar Chart)",
        save_path=os.path.join(HASIL_DIR, 'final_barchart.png')
    )

    best_final = min(final_results, key=lambda r: r['test_mse'])
    print(f"\n  ★★ KONFIGURASI OPTIMAL AKHIR ★★")
    print(f"     Optimizer   : {best_final['optimizer'].upper()}")
    print(f"     Aktivasi    : {best_final['activation'].upper()}")
    print(f"     Arsitektur  : {best_final['architecture']}")
    print(f"     Test MSE    : {best_final['test_mse']:.6f}")
    print(f"     Test MAE    : {best_final['test_mae']:.6f}")
    print(f"     Params      : {best_final['params']}")
    print(f"     Train Time  : {best_final['train_time_s']} s\n")

    return final_results
