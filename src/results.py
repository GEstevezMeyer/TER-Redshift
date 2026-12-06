import argparse
import csv
import gc
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import torch

from src.training.pipeline import TEST_SIZE_DEFAULT
from src.utils.plots import (
    BATCH_SIZE,
    METRIC_KEYS,
    RES_DIR,
    SEED,
    TEST_DATASET,
    TRAIN_DATA_PATH,
    TRAIN_DATASET,
    VALIDATION_DATA_PATH,
    VALIDATION_DATASET,
    build_run_values,
    INDEPENDENT_TEST_DATASET,
    get_dataset_names,
    get_datasets,
    get_names,
    load_model,
    load_results,
    load_split,
    load_test_split,
    photoz_stats,
    plot_all_metrics,
    plot_metric,
    plot_zphot_vs_zspec,
)


def load_scatter_splits(names, test_size, max_samples, seed):
    """Load the splits used for the z_pred vs z_true plots."""
    splits = {}
    for name in names:
        if name == TEST_DATASET:
            splits[name] = load_test_split(
                TRAIN_DATA_PATH, test_size=test_size, max_samples=max_samples, seed=seed
            )
        elif name == TRAIN_DATASET:
            splits[name] = load_split(TRAIN_DATA_PATH, name, max_samples=max_samples, seed=seed)
        elif name == VALIDATION_DATASET:
            splits[name] = load_split(VALIDATION_DATA_PATH, name, max_samples=max_samples, seed=seed)
        else:
            raise ValueError(f"Unknown dataset '{name}'")
    return splits


def main():
    parser = argparse.ArgumentParser(
        description="Plot metrics and z_pred vs z_true for every run in res/."
    )
    parser.add_argument(
        "--scatter-datasets",
        nargs="*",
        default=[TEST_DATASET],
        choices=[TRAIN_DATASET, VALIDATION_DATASET, TEST_DATASET],
        help="datasets for the z_pred vs z_true plot (empty = skip, default: test)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE_DEFAULT,
        help="must match the value used during training (default: %(default)s)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="max samples per split for the scatter plot (0 = all, default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    res_dir = RES_DIR
    out_root = Path("./res_plots")
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Working directory : {Path.cwd()}")
    print(f"Results directory : {res_dir.resolve()}")
    print(f"Output directory  : {out_root.resolve()}")

    results = load_results(res_dir)
    print(f"Runs found        : {list(results)}")
    if not results:
        print("No .json file found in res/ -> nothing to do.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device            : {device}")
    print(f"Scatter datasets requested: {args.scatter_datasets}")

    # ------------------------------------------------------------------
    # Splits used for the z_pred vs z_true plots
    # ------------------------------------------------------------------
    scatter_splits = {}
    if args.scatter_datasets:
        print("Loading splits for scatter plots...")
        try:
            scatter_splits = load_scatter_splits(
                args.scatter_datasets, args.test_size, args.max_samples, args.seed
            )
            for name, split in scatter_splits.items():
                print(f"  {name}: {len(split.target)} samples")
        except Exception:
            print("ERROR while loading the scatter splits (scatter plots will be skipped):")
            traceback.print_exc()
            scatter_splits = {}
    else:
        print("Scatter plots disabled (--scatter-datasets is empty).")

    summary_rows = []

    for run_name, data in results.items():
        print(f"\n=== [{run_name}] ===")
        run_dir = out_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        # --------------------------------------------------------------
        # Metric curves
        # --------------------------------------------------------------
        names = get_dataset_names(data)
        print(f"[{run_name}] datasets in json: {names}")
        split_validation = VALIDATION_DATASET in names and len(names) > 1
        exclude_validation = {VALIDATION_DATASET} if split_validation else set()
        split_independent_test = INDEPENDENT_TEST_DATASET in names and len(names) > 1
        exclude_independent_test = {INDEPENDENT_TEST_DATASET} if split_independent_test else set()

        for key in METRIC_KEYS:
            plot_metric(run_name, data, run_dir, key, exclude=exclude_independent_test)
            if split_independent_test:
                plot_metric(
                    run_name,
                    data,
                    run_dir,
                    key,
                    include={INDEPENDENT_TEST_DATASET},
                    filename_suffix=f"_{INDEPENDENT_TEST_DATASET}",
                )

                                                                     
        plot_all_metrics(run_name, data, run_dir, exclude=exclude_independent_test)
        if split_independent_test:
            plot_all_metrics(
                run_name,
                data,
                run_dir,
                include={INDEPENDENT_TEST_DATASET},
                filename_suffix=f"_{INDEPENDENT_TEST_DATASET}",
            )
        print(f"[{run_name}] metric figures written to {run_dir.resolve()}")

        # --------------------------------------------------------------
        # CSV row (last value of each metric)
        # --------------------------------------------------------------
        loss_name, metric_name = get_names(data)
        datasets = get_datasets(data)

        row = {
            "run_name": run_name,
            "loss_name": loss_name,
            "metric_name": metric_name,
        }
        for dataset_name in get_dataset_names(data):
            dataset_metrics = datasets.get(dataset_name, {})
            for key in METRIC_KEYS:
                values = dataset_metrics.get(key, [])
                row[f"{key}_last_{dataset_name}"] = values[-1] if values else None

        # --------------------------------------------------------------
        # z_pred (interval center) vs z_true
        # --------------------------------------------------------------
        pth_path = res_dir / f"{run_name}.pth"

        if not scatter_splits:
            print(f"[{run_name}] scatter plot SKIPPED: no split loaded "
                  f"(empty --scatter-datasets or loading error above)")
        elif not pth_path.exists():
            print(f"[{run_name}] scatter plot SKIPPED: weights file not found: {pth_path.resolve()}")
        else:
            model = None
            try:
                print(f"[{run_name}] loading model from {pth_path}")
                model = load_model(data.get("config") or {}, pth_path, device)

                for dataset_name, split in scatter_splits.items():
                    print(f"[{run_name}] predicting on '{dataset_name}' ({len(split.target)} samples)...")
                    values = build_run_values(split, model, device, batch_size=args.batch_size)

                    out_path = run_dir / f"zpred_vs_ztrue_{dataset_name}_{run_name}.png"
                    print(f"[{run_name}] plotting -> {out_path.resolve()}")
                    plot_zphot_vs_zspec(run_name, dataset_name, values, out_path)
                    print(f"[{run_name}] saved: {out_path.exists()}")

                    stats = photoz_stats(values["y_true"], values["center"])
                    print(
                        f"[{run_name}] {dataset_name}: N={stats['n']} "
                        f"sigma_MAD={stats['sigma_mad']:.5f} "
                        f"bias={stats['bias']:.5f} "
                        f"eta={100 * stats['eta']:.2f}%"
                    )
                    row[f"sigma_mad_center_{dataset_name}"] = stats["sigma_mad"]
                    row[f"bias_center_{dataset_name}"] = stats["bias"]
                    row[f"eta_center_{dataset_name}"] = stats["eta"]
            except Exception:
                print(f"[{run_name}] ERROR while building the scatter plot:")
                traceback.print_exc()
            finally:
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        summary_rows.append(row)

    # ------------------------------------------------------------------
    # Summary CSV
    # ------------------------------------------------------------------
    if summary_rows:
        fieldnames = []
        for row in summary_rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)

        csv_path = out_root / "results_summary.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSummary CSV written to {csv_path.resolve()}")

    print("Done.")


if __name__ == "__main__":
    main()