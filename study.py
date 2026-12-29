"""Double Descent with Random Fourier Features: reproducible research pilot."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from common import RESULTS, SEED, images, save_result


def min_norm_fit(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(features, targets, rcond=1e-10)[0]


def plot_double_descent(rows: list[dict], n_train: int, output: Path) -> None:
    widths = sorted({row["width"] for row in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, noise in enumerate((0.0, 0.1)):
        subset = [row for row in rows if row["noise_fraction"] == noise]
        for row_idx, (metric, color) in enumerate((("test_mse", "#d57858"), ("train_mse", "#397e91"))):
            ax = axes[row_idx, col]
            arr = np.asarray([[row[metric] for row in subset if row["width"] == width] for width in widths])
            if arr.shape != (len(widths), 3):
                raise ValueError(f"Incomplete double-descent observations: {metric}")
            ax.plot(widths, np.median(arr, axis=1), marker="o", color=color, label=metric)
            ax.fill_between(widths, arr.min(axis=1), arr.max(axis=1), alpha=0.15, color=color)
            ax.axvline(n_train, color="#777777", linestyle="--", label="Training sample count")
            ax.set(ylabel="Mean squared error", yscale="log" if row_idx == 0 else "linear")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
            if row_idx == 0:
                ax.set_title(f"Training label flips: {noise:.0%}")
            else:
                ax.set_xlabel("Random-feature width")
    fig.suptitle("Minimum-norm interpolation: median and range across 3 seeds\n"
                 "Test MSE uses a log scale; training MSE uses a linear scale")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def run_double_descent(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray,
                       y_test: np.ndarray, output: Path) -> None:
    train_mask = np.isin(y_train, [0, 6])
    test_mask = np.isin(y_test, [0, 6])
    x, y = x_train[train_mask], np.where(y_train[train_mask] == 0, -1.0, 1.0)
    xt, yt = x_test[test_mask], np.where(y_test[test_mask] == 0, -1.0, 1.0)
    if len(x) < 256 or len(xt) < 100:
        raise ValueError("Insufficient examples for binary double-descent pilot")
    x, y = x[:256], y[:256]
    widths = [16, 32, 64, 96, 128, 160, 192, 224, 240, 256, 272, 320, 384, 512]
    rows = []
    for seed in (SEED, SEED + 1, SEED + 2):
        rng = np.random.default_rng(seed)
        weights = rng.normal(size=(x.shape[1], max(widths))) / np.sqrt(x.shape[1])
        bias = rng.uniform(0, 2 * np.pi, size=max(widths))
        phi = np.cos(x @ weights + bias)
        phit = np.cos(xt @ weights + bias)
        permutation = rng.permutation(len(y))
        for noise in (0.0, 0.1):
            targets = y.copy()
            targets[permutation[:round(noise * len(y))]] *= -1
            for width in widths:
                coefficients = min_norm_fit(phi[:, :width], targets)
                train_pred = phi[:, :width] @ coefficients
                test_pred = phit[:, :width] @ coefficients
                rows.append({"seed": seed, "noise_fraction": noise, "width": width,
                             "train_mse": float(np.mean((train_pred - targets) ** 2)),
                             "test_mse": float(np.mean((test_pred - yt) ** 2)),
                             "test_accuracy": float(np.mean((test_pred >= 0) == (yt >= 0)))})
        print(f"Double descent seed {seed} completed", flush=True)
    folder = save_result("19-double-descent", {"dataset": "Fashion-MNIST classes 0 vs 6",
        "n_train": len(y), "n_test": len(yt), "rows": rows,
        "notes": "Minimum-norm random Fourier features; training labels only are flipped. No result assumed."}, output)
    plot_double_descent(rows, len(y), folder / "figure.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Double Descent with Random Fourier Features")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads and epochs must be positive")
    folder = args.output / "19-double-descent"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {folder}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):

        train_images, labels = images("fashion-train.parquet", "image", 5000)
        test_images, y_test = images("fashion-test.parquet", "image", 3000)
        x = train_images.reshape(len(train_images), -1).astype(np.float32) / 255
        x_test = test_images.reshape(len(test_images), -1).astype(np.float32) / 255
        x_train, x_val, y_train, y_val = train_test_split(x, labels, test_size=1000, stratify=labels,
                                                         random_state=SEED)

        run_double_descent(x_train, y_train, x_test, y_test, args.output)


if __name__ == "__main__":
    main()
