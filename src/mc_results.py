"""Build z_pred vs z_true density maps (heatmaps) for every run in ``res/``.

Launch it with::

    python -m src.mc_results

The train/validation/test splits are reproduced with :func:`load_all_splits`, so
they match the current training pipeline:

* ``train`` / ``validation`` are the two parts of ``data/epoch_40_train_results.npy``
  (the same ``random_split`` seed as training),
* ``test`` is the independent dataset ``data/epoch_40_val_results.npy``.

For each ``<run>.json`` / ``<run>.pth`` pair the script predicts the interval
``[y_low, y_sup]`` and writes a heatmap of ``z_true`` against the interval
centre ``(y_low + y_sup) / 2`` to ``mc_res/<run>/<dataset>_heatmap.png``.
A ``mc_res/heatmap_summary.csv`` file collects the photo-z statistics.
"""

from __future__ import annotations

import argparse
import csv
import gc
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

from src.training.pipeline import VALIDATION_SIZE_DEFAULT
from src.utils.plots import (
    BATCH_SIZE,
    CENTER_KEY,
    INDEPENDENT_TEST_DATASET,
    MAX_SAMPLES,
    OUTLIER_THRESHOLD,
    RES_DIR,
    SEED,
    TRAIN_DATASET,
    VALIDATION_DATASET,
    build_run_values,
    interval_stats,
    load_all_splits,
    load_model,
    load_results,
    photoz_stats,
    save_figure,
)

OUT_DIR = Path("mc_res")
N_BINS = 200
ALPHA = 0.1


def plot_heatmap(
    run_name: str,
    dataset_name: str,
    values: dict[str, np.ndarray],
    out_path: str | Path,
    n_bins: int = N_BINS,
    threshold: float = OUTLIER_THRESHOLD,
    alpha: float = ALPHA,
) -> Path:
    """Save the density map of ``z_true`` vs the predicted interval centre.

    The binning range covers every finite prediction (including negative
    centres) instead of starting at zero, so no sample is silently dropped
    from the histogram while still being counted in the statistics.
    """
    z_true = np.asarray(values["y_true"], dtype=np.float64)
    z_pred = np.asarray(values[CENTER_KEY], dtype=np.float64)
    ok = np.isfinite(z_true) & np.isfinite(z_pred)
    z_true, z_pred = z_true[ok], z_pred[ok]
    if z_true.size == 0:
        raise ValueError(f"No finite values for {run_name} / {dataset_name}")

    stats = photoz_stats(z_true, z_pred, threshold)
    istats = interval_stats(values, alpha)

    z_min = min(0.0, float(z_true.min()), float(z_pred.min()))
    z_max = max(float(z_true.max()), float(z_pred.max()))
    if z_max - z_min < 1e-6:
        z_max = z_min + 1.0
    span = z_max - z_min
    edges = np.linspace(z_min, z_max, n_bins + 1)

    fig, ax = plt.subplots(figsize=(7, 7))
    *_, image = ax.hist2d(
        z_true,
        z_pred,
        bins=[edges, edges],
        cmin=1,
        cmap="jet",
        norm=LogNorm(),
    )

    # Marginal distributions (grey outlines): z_true along the bottom,
    # z_pred along the left.
    counts_true, _ = np.histogram(z_true, bins=edges)
    counts_pred, _ = np.histogram(z_pred, bins=edges)
    if counts_true.max() > 0:
        ax.stairs(
            counts_true / counts_true.max() * 0.2 * span,
            edges,
            baseline=z_min,
            color="gray",
            lw=1,
        )
    if counts_pred.max() > 0:
        ax.stairs(
            counts_pred / counts_pred.max() * 0.2 * span,
            edges,
            baseline=z_min,
            color="gray",
            lw=1,
            orientation="horizontal",
        )

    x = np.linspace(max(0.0, z_min), z_max, 200)
    ax.plot(x, x, color="k", lw=1)
    ax.plot(x, x + threshold * (1 + x), color="gray", lw=1.2)
    ax.plot(x, x - threshold * (1 + x), color="gray", lw=1.2)

    ax.text(
        0.04,
        0.96,
        f"N={stats['n']}\n"
        f"$\\sigma_{{MAD}}$={stats['sigma_mad']:.5f}\n"
        f"$b$ = {stats['bias']:.5f}\n"
        f"$\\eta$(>{threshold:g})={100 * stats['eta']:.2f}%\n"
        f"Winkler ($\\alpha$={alpha:g}) = {istats['winkler']:.4f}\n"
        f"width = {istats['width']:.4f}\n"
        f"IR = {100 * istats['ir']:.2f}%",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
    )

    ax.set_xlim(z_min, z_max)
    ax.set_ylim(z_min, z_max)
    ax.set_aspect("equal")
    ax.set_xlabel("z_true")
    ax.set_ylabel("z_pred = (y_low + y_sup) / 2")
    ax.set_title(f"{run_name} - {dataset_name}")

    cax = ax.inset_axes([0.84, 0.10, 0.03, 0.35])
    fig.colorbar(image, cax=cax)

    fig.tight_layout()
    return save_figure(fig, out_path)


def main():
    parser = argparse.ArgumentParser(
        description="Plot z_pred vs z_true heatmaps for every run in res/."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[TRAIN_DATASET, VALIDATION_DATASET, INDEPENDENT_TEST_DATASET],
        choices=[TRAIN_DATASET, VALIDATION_DATASET, INDEPENDENT_TEST_DATASET],
        help="datasets to plot (default: train validation test)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=MAX_SAMPLES,
        help="maximum samples per split (0 = all samples, default: %(default)s)",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=VALIDATION_SIZE_DEFAULT,
        help="fraction of the training dataset used as validation set (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--bins",
        type=int,
        default=N_BINS,
        help="number of bins per axis (default: %(default)s)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=OUTLIER_THRESHOLD,
        help="outlier threshold for eta (default: %(default)s)",
    )
    args = parser.parse_args()

    if args.max_samples < 0:
        parser.error("--max-samples must be >= 0 (0 = use every sample)")
    if not 0 < args.validation_size < 1:
        parser.error("--validation-size must be between 0 and 1")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.bins <= 0:
        parser.error("--bins must be positive")
    if args.threshold <= 0:
        parser.error("--threshold must be positive")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(
        f"Loading train/validation/test splits "
        f"(validation_size={args.validation_size})..."
    )
    splits = load_all_splits(
        validation_size=args.validation_size,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    for name in args.datasets:
        split = splits[name]
        print(f"  {name}: {len(split.target)} samples")

    runs = load_results(RES_DIR)
    if not runs:
        print(f"No result files found in {RES_DIR.resolve()}")
        return

    summary_rows = []

    for run_name, results in runs.items():
        pth_path = RES_DIR / f"{run_name}.pth"
        if not pth_path.exists():
            warnings.warn(f"Skipping {run_name}: missing {pth_path}")
            continue

        config = results.get("config") or {}
        run_dir = OUT_DIR / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        model = None
        try:
            model = load_model(config, pth_path, device)
            for dataset_name in args.datasets:
                split = splits[dataset_name]
                print(f"[{run_name}] predicting on '{dataset_name}'...")
                values = build_run_values(
                    split, model, device, batch_size=args.batch_size
                )

                out_path = run_dir / f"{dataset_name}_heatmap.png"
                print(f"[{run_name}] writing {out_path}")
                plot_heatmap(
                    run_name,
                    dataset_name,
                    values,
                    out_path,
                    n_bins=args.bins,
                    threshold=args.threshold,
                )

                stats = photoz_stats(values["y_true"], values[CENTER_KEY], args.threshold)
                istats = interval_stats(values, ALPHA)
                summary_rows.append(
                    {
                        "run_name": run_name,
                        "dataset": dataset_name,
                        "n": stats["n"],
                        "sigma_mad": stats["sigma_mad"],
                        "bias": stats["bias"],
                        "eta": stats["eta"],
                        "winkler": istats["winkler"],
                        "width": istats["width"],
                        "ir": istats["ir"],
                        "plot": str(out_path),
                    }
                )
        except Exception as exc:
            warnings.warn(f"Skipping {run_name}: could not build the heatmap ({exc})")
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if summary_rows:
        csv_path = OUT_DIR / "heatmap_summary.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSummary CSV written to {csv_path.resolve()}")

    print(f"Done: figures written to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
