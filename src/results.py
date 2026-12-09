import csv
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from src.utils.plots import (
    INDEPENDENT_TEST_DATASET,
    METRIC_KEYS,
    RES_DIR,
    get_dataset_names,
    get_datasets,
    get_names,
    load_results,
    plot_all_metrics,
    plot_metric,
)


def main(unique_graphique=False):
    """Plot training/evaluation metric curves and export a summary CSV for all runs in res/.

    Implemented by: Gabriel Estévez Meyer, modified by: Donia Alfonsi (--unique_graphique option)
    """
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
        split_independent_test = INDEPENDENT_TEST_DATASET in names and len(names) > 1

        if unique_graphique:
            split_independent_test = False

        exclude_independent_test = (
            {INDEPENDENT_TEST_DATASET} if split_independent_test else set()
        )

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
    parser = argparse.ArgumentParser(description="Graphiques des resultats")
    parser.add_argument("--unique_graphique", action="store_true",
                        help="train, validation et test dans le meme graphique")
    args = parser.parse_args()
    main(args.unique_graphique)