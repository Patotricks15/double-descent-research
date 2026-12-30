"""Random-feature double descent under sample, noise and ridge variations."""
from __future__ import annotations

import argparse
import io
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

from common import HASHES, checked_path

PAIRS = ((0, 6), (5, 7))
TRAIN_SIZES = (128, 256, 512)
RATIOS = (.25, .5, .75, .9, .97, 1., 1.03, 1.1, 1.25, 1.5, 2.)
NOISE = (0., .1)
ALPHAS = (0., .0001, .01)
RCOND = 1e-10


def decode_pair(name: str, pair: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_parquet(checked_path(name), columns=["image", "label"])
    frame = frame[frame["label"].isin(pair)]
    labels = frame["label"].to_numpy()
    images = []
    for cell in frame["image"]:
        with Image.open(io.BytesIO(cell["bytes"])) as image:
            images.append(np.asarray(image, dtype=np.float64).reshape(-1) / 255.)
    return np.stack(images), np.where(labels == pair[0], -1., 1.)


def balanced_indices(y: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    if count % 2:
        raise ValueError("Balanced sampling requires an even count")
    selected = np.concatenate([rng.choice(np.flatnonzero(y == label), count // 2, replace=False)
                               for label in (-1., 1.)])
    return rng.permutation(selected)


def svd_predictions(train: np.ndarray, test: np.ndarray, targets: np.ndarray,
                    alphas: tuple[float, ...] = ALPHAS) -> tuple[dict[float, tuple], dict]:
    u, s, vt = np.linalg.svd(train, full_matrices=False)
    if len(s) == 0 or s[0] == 0:
        raise ValueError("Feature matrix has zero rank")
    keep = s > RCOND * s[0]
    projection = u.T @ targets
    test_basis = test @ vt.T
    output = {}
    for alpha in alphas:
        if alpha < 0:
            raise ValueError("Ridge alpha cannot be negative")
        if alpha == 0:
            scale = np.divide(1., s, out=np.zeros_like(s), where=keep)
        else:
            scale = s / (s * s + alpha)
        output[alpha] = (train @ (vt.T @ (scale[:, None] * projection)),
                         test_basis @ (scale[:, None] * projection))
    return output, {"rank": int(keep.sum()), "min_singular": float(s[-1]),
                    "max_singular": float(s[0]),
                    "condition_number": float(s[0] / s[-1]) if s[-1] > 0 else None}


def run_one(pair: tuple[int, int], n: int, seed: int,
            train_data: tuple[np.ndarray, np.ndarray], test_data: tuple[np.ndarray, np.ndarray]) -> list[dict]:
    x, y = train_data
    xt, yt = test_data
    rng = np.random.default_rng(seed)
    # Sampling the maximum balanced set first keeps smaller training sets nested.
    classes = [rng.permutation(np.flatnonzero(y == label)) for label in (-1., 1.)]
    train_ids = np.concatenate([ids[:n // 2] for ids in classes])
    train_ids = rng.permutation(train_ids)
    test_ids = balanced_indices(yt, 1000, np.random.default_rng(2026))
    x, y, xt, yt = x[train_ids], y[train_ids], xt[test_ids], yt[test_ids]
    widths = sorted({max(1, round(n * ratio)) for ratio in RATIOS})
    weights = rng.normal(size=(x.shape[1], max(widths))) / np.sqrt(x.shape[1])
    bias = rng.uniform(0, 2 * np.pi, size=max(widths))
    phi, phit = np.cos(x @ weights + bias), np.cos(xt @ weights + bias)
    noisy = y.copy()
    noisy[rng.permutation(n)[:round(.1 * n)]] *= -1
    targets = np.column_stack((y, noisy))
    rows = []
    for width in widths:
        scale = np.sqrt(2. / width)
        predictions, spectrum = svd_predictions(phi[:, :width] * scale, phit[:, :width] * scale, targets)
        for alpha, (pred_train, pred_test) in predictions.items():
            for idx, noise in enumerate(NOISE):
                rows.append({"pair": list(pair), "n_train": n, "n_test": len(yt), "seed": seed,
                             "width": width, "ratio": width / n, "noise_fraction": noise, "alpha": alpha,
                             "train_mse": float(np.mean((pred_train[:, idx] - targets[:, idx]) ** 2)),
                             "test_mse": float(np.mean((pred_test[:, idx] - yt) ** 2)),
                             "test_accuracy": float(np.mean((pred_test[:, idx] >= 0) == (yt >= 0))),
                             **spectrum})
        print(f"pair={pair} n={n} seed={seed} width={width}", flush=True)
    return rows


def plot(rows: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for row_index, pair in enumerate(PAIRS):
        for col, n in enumerate(TRAIN_SIZES):
            ax = axes[row_index, col]
            for alpha in ALPHAS:
                subset = [r for r in rows if r["pair"] == list(pair) and r["n_train"] == n
                          and r["noise_fraction"] == .1 and r["alpha"] == alpha]
                widths = sorted({r["width"] for r in subset})
                values = [[r["test_mse"] for r in subset if r["width"] == width] for width in widths]
                ax.plot(np.asarray(widths) / n, [np.median(v) for v in values], marker="o", label=f"alpha={alpha}")
                ax.fill_between(np.asarray(widths) / n, [min(v) for v in values], [max(v) for v in values], alpha=.1)
            ax.axvline(1, color="#777", linestyle="--")
            ax.set(yscale="log", title=f"Classes {pair[0]} vs {pair[1]}, n={n}",
                   xlabel="Feature width / training size", ylabel="Test MSE (log)")
            ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("10% training-label flips: median and range across sampling/feature seeds")
    fig.tight_layout()
    fig.savefig(output / "ridge-and-interpolation.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, pair in zip(axes, PAIRS, strict=True):
        for noise in NOISE:
            subset = [r for r in rows if r["pair"] == list(pair) and r["n_train"] == 256
                      and r["noise_fraction"] == noise and r["alpha"] == 0.]
            widths = sorted({r["width"] for r in subset})
            values = [[r["test_mse"] for r in subset if r["width"] == width] for width in widths]
            ax.plot(np.asarray(widths) / 256, [np.median(v) for v in values], marker="o", label=f"noise={noise:.0%}")
        ax.axvline(1, color="#777", linestyle="--")
        ax.set(yscale="log", title=f"Classes {pair[0]} vs {pair[1]}, n=256",
               xlabel="Feature width / training size", ylabel="Test MSE (log)")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Minimum-norm regression: effect of training-label flips")
    fig.tight_layout()
    fig.savefig(output / "noise-and-interpolation.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, pair in zip(axes, PAIRS, strict=True):
        subset = [r for r in rows if r["pair"] == list(pair) and r["n_train"] == 256
                  and r["noise_fraction"] == 0 and r["alpha"] == 0]
        widths = sorted({r["width"] for r in subset})
        values = [[r["condition_number"] for r in subset if r["width"] == width] for width in widths]
        ax.plot(np.asarray(widths) / 256, [np.median(v) for v in values], marker="o")
        ax.fill_between(np.asarray(widths) / 256, [min(v) for v in values], [max(v) for v in values], alpha=.15)
        ax.axvline(1, color="#777", linestyle="--")
        ax.set(yscale="log", title=f"Classes {pair[0]} vs {pair[1]}, n=256",
               xlabel="Feature width / training size", ylabel="Spectral condition number (log)")
        ax.grid(alpha=.2)
    fig.suptitle("Feature-matrix conditioning: median and range across seeds")
    fig.tight_layout()
    fig.savefig(output / "spectral-conditioning.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, pair in zip(axes, PAIRS, strict=True):
        for alpha in ALPHAS:
            subset = [r for r in rows if r["pair"] == list(pair) and r["n_train"] == 256
                      and r["noise_fraction"] == .1 and r["alpha"] == alpha]
            widths = sorted({r["width"] for r in subset})
            values = [[r["test_accuracy"] for r in subset if r["width"] == width] for width in widths]
            ax.plot(np.asarray(widths) / 256, [np.median(v) for v in values], marker="o", label=f"alpha={alpha}")
        ax.axvline(1, color="#777", linestyle="--")
        ax.set(ylim=(0, 1), title=f"Classes {pair[0]} vs {pair[1]}, n=256",
               xlabel="Feature width / training size", ylabel="Test classification accuracy")
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("Classification accuracy under 10% training-label flips: median across seeds")
    fig.tight_layout()
    fig.savefig(output / "classification-accuracy.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.threads < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("threads must be positive and seeds unique")
    config = {"pairs": PAIRS, "train_sizes": TRAIN_SIZES, "ratios": RATIOS, "alphas": ALPHAS,
              "noise": NOISE, "rcond": RCOND, "seeds": args.seeds, "threads": args.threads,
              "dataset_sha256": HASHES, "python": platform.python_version(), "numpy": np.__version__}
    config = json.loads(json.dumps(config))
    if args.output.exists() and any(args.output.iterdir()):
        if not args.resume:
            raise FileExistsError(f"Output directory is not empty: {args.output}")
        if json.loads((args.output / "run-config.json").read_text()) != config:
            raise ValueError("Resume configuration does not match")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "run-config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    with threadpool_limits(limits=args.threads):
        for pair in PAIRS:
            train_data = decode_pair("fashion-train.parquet", pair)
            test_data = decode_pair("fashion-test.parquet", pair)
            for n in TRAIN_SIZES:
                for seed in args.seeds:
                    path = args.output / f"pair-{pair[0]}-{pair[1]}-n{n}-seed{seed}.json"
                    if path.exists():
                        run = json.loads(path.read_text())
                        if len(run) != len(RATIOS) * len(NOISE) * len(ALPHAS) or any(
                                r["pair"] != list(pair) or r["n_train"] != n or r["seed"] != seed for r in run):
                            raise ValueError(f"Invalid checkpoint: {path}")
                    else:
                        run = run_one(pair, n, seed, train_data, test_data)
                        temporary = path.with_suffix(".json.tmp")
                        temporary.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
                        temporary.replace(path)
                    rows.extend(run)
    plot(rows, args.output)


if __name__ == "__main__":
    main()
