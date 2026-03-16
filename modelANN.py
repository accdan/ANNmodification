import os
import time
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')   # non-interactive backend, supaya bisa disimpan

# ─── Helper ────────────────────────────────────────────────────────────────────

def _makeOptimizer(optimizer_name: str, learning_rate: float = 0.001):
    """
    Buat instance optimizer.
    - 'gd'   → SGD tanpa momentum (pure Gradient Descent)
    - 'sgd'  → SGD dengan momentum=0.9
    - 'adam' → Adam
    """
    name = optimizer_name.lower()
    if name == 'gd':
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.0)
    elif name == 'sgd':
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    elif name == 'adam':
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    else:
        raise ValueError(f"Optimizer '{optimizer_name}' tidak dikenal. Pilih: gd, sgd, adam")


# ─── Build ──────────────────────────────────────────────────────────────────────

def modelBuild(X, architecture: list = None, activation: str = 'relu'):
    """
    Bangun model Sequential.

    Parameters
    ----------
    X            : data input (diambil shape-nya)
    architecture : list of int, jumlah unit per hidden layer.
                   Default [64, 64]
    activation   : 'relu' | 'tanh' | 'sigmoid'
    """
    if architecture is None:
        architecture = [64, 64]

    hidden_layers = [layers.Dense(units, activation=activation) for units in architecture]
    output_layer  = layers.Dense(1)   # regresi → 1 output, tanpa aktivasi

    model = keras.Sequential(
        [keras.Input(shape=(X.shape[1],))] + hidden_layers + [output_layer]
    )
    return model


# ─── Compile ────────────────────────────────────────────────────────────────────

def modelCompile(model, optimizer_name: str = 'adam', learning_rate: float = 0.001):
    """
    Compile model.

    Parameters
    ----------
    model          : keras.Sequential
    optimizer_name : 'gd' | 'sgd' | 'adam'
    learning_rate  : float, default 0.001
    """
    opt = _makeOptimizer(optimizer_name, learning_rate)
    model.compile(optimizer=opt, loss='mse', metrics=['mae'])
    return model


# ─── Train ──────────────────────────────────────────────────────────────────────

def modelTrain(model, X, y, epoch: int = 500, batch: int = 32):
    """
    Latih model. Kembalikan (history, model, train_time_seconds).
    """
    start = time.time()
    hist = model.fit(
        X, y,
        epochs=epoch,
        batch_size=batch,
        validation_split=0.2,
        verbose=0               # silent — output dikelola experiment_runner
    )
    train_time = time.time() - start
    return hist, model, train_time


# ─── Evaluate ───────────────────────────────────────────────────────────────────

def modelEvaluate(model, X_test, y_test, hist):
    """Evaluasi model, kembalikan dict metric."""
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

    return {
        'train_mse' : hist.history['loss'][-1],
        'train_mae' : hist.history['mae'][-1],
        'val_mse'   : hist.history['val_loss'][-1],
        'val_mae'   : hist.history['val_mae'][-1],
        'test_mse'  : test_loss,
        'test_mae'  : test_mae,
    }


# ─── Cost Info ──────────────────────────────────────────────────────────────────

def modelCost(model, train_time: float) -> dict:
    """Kembalikan info 'cost' model: jumlah parameter dan waktu training."""
    total_params = model.count_params()
    return {
        'params'       : total_params,
        'train_time_s' : round(train_time, 2),
    }


# ─── Plots ──────────────────────────────────────────────────────────────────────

def plotLossComparison(histories: dict, title: str, save_path: str = None):
    """
    Plot loss curve dari beberapa eksperimen dalam 1 figure.

    Parameters
    ----------
    histories  : {label: history_object}
    title      : judul figure
    save_path  : path gambar, jika None → tampilkan langsung
    """
    n = len(histories)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (label, hist) in zip(axes, histories.items()):
        ax.plot(hist.history['loss'],     label='Train Loss',      color='#1f77b4')
        ax.plot(hist.history['val_loss'], label='Validation Loss', color='#ff7f0e', linestyle='--')
        ax.set_title(f"{label}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.legend()
        ax.grid(True, alpha=0.4)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  [Grafik disimpan] → {save_path}")
    else:
        plt.show()
    plt.close()


def plotPredictionComparison(predictions: dict, y_test, title: str, save_path: str = None):
    """
    Plot Actual vs Prediction per eksperimen.

    Parameters
    ----------
    predictions : {label: y_pred_array}
    y_test      : nilai aktual
    title       : judul figure
    """
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, (label, y_pred) in zip(axes, predictions.items()):
        ax.plot(y_test,  label='Actual',     color='#2ca02c', linewidth=1.5)
        ax.plot(y_pred,  label='Prediction', color='#d62728', linewidth=1.0, linestyle='--')
        ax.set_title(f"{label}", fontsize=12, fontweight='bold')
        ax.set_xlabel("Data Index")
        ax.set_ylabel("Wine Quality")
        ax.legend()
        ax.grid(True, alpha=0.4)

    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  [Grafik disimpan] → {save_path}")
    else:
        plt.show()
    plt.close()


def plotFinalComparison(all_results: list, title: str, save_path: str = None):
    """
    Bar chart perbandingan Test MSE semua konfigurasi terbaik (Final Run).

    Parameters
    ----------
    all_results : list of dict, setiap dict punya keys 'label' dan 'test_mse'
    """
    labels   = [r['label']    for r in all_results]
    test_mse = [r['test_mse'] for r in all_results]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    fig, ax = plt.subplots(figsize=(max(8, 3 * len(labels)), 5))
    bars = ax.bar(labels, test_mse, color=colors[:len(labels)], alpha=0.85, edgecolor='black')

    for bar, val in zip(bars, test_mse):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.001,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("Konfigurasi")
    ax.set_ylabel("Test MSE")
    ax.grid(axis='y', alpha=0.4)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  [Grafik disimpan] → {save_path}")
    else:
        plt.show()
    plt.close()