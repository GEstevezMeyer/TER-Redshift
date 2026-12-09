import numpy as np
import torch
from torch.utils.data import Subset

from src.training import pipeline
from src.training.training import _unwrap_dataset, save_results


def _save_dataset(path, x, y):
    """Save synthetic latent features and targets to a NumPy file for pipeline tests.

    Implemented by: Gabriel Estévez Meyer
    """
    np.save(
        path,
        {
            pipeline.LATENT_KEY: np.asarray(x, dtype=np.float32),
            pipeline.TARGET_KEY: np.asarray(y, dtype=np.float32),
        },
        allow_pickle=True,
    )


def test_calcul_stats_uses_both_files_and_filters_invalid_targets(tmp_path):
    """Verify that calcul_stats computes joint feature bounds and filters invalid targets across datasets.

    Implemented by: Gabriel Estévez Meyer
    """
    train_path = tmp_path / "train.npy"
    test_path = tmp_path / "test.npy"

    train_x = [[0.0, 0.0], [100.0, 100.0], [4.0, 4.0]]
    train_y = [1.0, np.nan, 3.0]
    test_x = [[-1.0, -1.0], [200.0, 200.0]]
    test_y = [2.0, -5.0]

    _save_dataset(train_path, train_x, train_y)
    _save_dataset(test_path, test_x, test_y)

    stats = pipeline.calcul_stats(str(train_path), str(test_path))

    np.testing.assert_allclose(stats["x_min"], [-1.0, -1.0])
    np.testing.assert_allclose(stats["x_max"], [4.0, 4.0])
    assert stats["y_min"] == 1.0
    assert stats["y_max"] == 3.0
    assert stats["y_range"] == 2.0


def test_calcul_stats_sanitizes_zero_ranges(tmp_path):
    """Verify that calcul_stats replaces near-zero feature and target spans with 1.0.

    Implemented by: Gabriel Estévez Meyer
    """
    train_path = tmp_path / "train.npy"
    test_path = tmp_path / "test.npy"

    _save_dataset(train_path, [[1.0, 2.0], [1.0, 4.0]], [2.0, 2.0])
    _save_dataset(test_path, [[1.0, 3.0]], [5.0])

    stats = pipeline.calcul_stats(str(train_path), str(test_path))

    np.testing.assert_allclose(stats["x_range"], [1.0, 2.0])
    assert stats["y_range"] == 1.0


def test_espace_latent_sanitizes_provided_stats(tmp_path):
    """Verify that EspaceLatent replaces zero ranges in externally provided statistics with 1.0.

    Implemented by: Gabriel Estévez Meyer
    """
    path = tmp_path / "data.npy"
    _save_dataset(path, [[1.0, 2.0], [1.0, 4.0]], [1.0, 2.0])

    dataset = pipeline.EspaceLatent(
        str(path),
        x_min=[1.0, 2.0],
        x_max=[1.0, 4.0],
        x_range=[0.0, 2.0],
        y_min=1.0,
        y_max=1.0,
        y_range=0.0,
    )

    torch.testing.assert_close(dataset.x_range, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(dataset.y_range, torch.tensor(1.0))


def test_main_pipeline_exposes_three_datasets_with_shared_stats(tmp_path, monkeypatch):
    """Verify that main_pipeline builds train, validation, and test loaders sharing identical normalization stats.

    Implemented by: Gabriel Estévez Meyer
    """
    train_path = tmp_path / "train.npy"
    test_path = tmp_path / "test.npy"

    n_train = 10
    train_x = np.arange(n_train * 2, dtype=np.float32).reshape(n_train, 2)
    train_y = np.arange(1, n_train + 1, dtype=np.float32)
    test_x = np.array(
        [[-1.0, -1.0], [30.0, 30.0], [4.0, 5.0], [6.0, 7.0]], dtype=np.float32
    )
    test_y = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)

    _save_dataset(train_path, train_x, train_y)
    _save_dataset(test_path, test_x, test_y)

    monkeypatch.setattr(pipeline, "TRAINING_DATA_DEFAULT_PATH", str(train_path))
    monkeypatch.setattr(pipeline, "INDEPENDENT_TEST_DATA_DEFAULT_PATH", str(test_path))

    train_loader, eval_dataloaders = pipeline.main_pipeline(batch_size=2, validation_size=0.2)

    assert set(eval_dataloaders) == {"train", "validation", "test"}
    assert len(train_loader.dataset) == 8
    assert len(eval_dataloaders["validation"].dataset) == 2
    assert len(eval_dataloaders["test"].dataset) == 4

    training_dataset = eval_dataloaders["train"].dataset.dataset
    independent_test_dataset = eval_dataloaders["test"].dataset
    torch.testing.assert_close(training_dataset.x_min, independent_test_dataset.x_min)
    torch.testing.assert_close(training_dataset.y_range, independent_test_dataset.y_range)


def test_main_pipeline_rejects_invalid_validation_size():
    """Verify that main_pipeline raises a ValueError when validation_size is outside (0, 1).

    Implemented by: Gabriel Estévez Meyer
    """
    try:
        pipeline.main_pipeline(batch_size=2, validation_size=1.5)
    except ValueError as exc:
        assert "validation_size" in str(exc)
    else:
        raise AssertionError("main_pipeline should reject validation_size=1.5")


def test_unwrap_dataset_handles_nested_subsets(tmp_path):
    """Verify that _unwrap_dataset retrieves the base EspaceLatent dataset from nested Subsets.

    Implemented by: Gabriel Estévez Meyer
    """
    path = tmp_path / "data.npy"
    _save_dataset(path, [[0.0], [1.0], [2.0]], [1.0, 2.0, 3.0])

    dataset = pipeline.EspaceLatent(str(path))
    nested = Subset(Subset(dataset, [0, 1, 2]), [0, 1])

    assert _unwrap_dataset(nested) is dataset


def test_save_results_creates_res_directory(tmp_path, monkeypatch):
    """Verify that save_results creates the res directory and writes both JSON and checkpoint files.

    Implemented by: Gabriel Estévez Meyer
    """
    monkeypatch.chdir(tmp_path)
    model = torch.nn.Linear(2, 2)

    save_results({"ok": True}, model, "unit_test")

    assert (tmp_path / "res" / "unit_test.json").exists()
    assert (tmp_path / "res" / "unit_test.pth").exists()
