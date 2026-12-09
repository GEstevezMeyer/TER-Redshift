import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split

TRAINING_DATA_DEFAULT_PATH = "data/epoch_40_train_results.npy"
INDEPENDENT_TEST_DATA_DEFAULT_PATH = "data/epoch_40_val_results.npy"

TARGET_KEY = "z_true"
LATENT_KEY = "final_latent"

VALIDATION_SIZE_DEFAULT = 0.2


def _load_valid_xy(chemin):
    """Load one ``.npy`` file and drop samples with an invalid target.

    Implemented by: Gabriel Estévez Meyer
    """
    donnees = np.load(chemin, allow_pickle=True).item()
    x = np.asarray(donnees[LATENT_KEY], dtype=np.float32)
    y = np.asarray(donnees[TARGET_KEY], dtype=np.float32)

    valid = np.isfinite(y) & (y > 0)
    if not valid.any():
        raise ValueError(f"No valid samples found in {chemin}")

    return x[valid], y[valid]


def calcul_stats(chemin_train, chemin_eval):
    """Compute min-max statistics shared by the train, validation and test sets.
    
    Implemented by: Donia Alfonsi
    """
    train_x, train_y = _load_valid_xy(chemin_train)
    eval_x, _ = _load_valid_xy(chemin_eval)

    x_min = np.minimum(train_x.min(axis=0), eval_x.min(axis=0))
    x_max = np.maximum(train_x.max(axis=0), eval_x.max(axis=0))

    x_range = x_max - x_min
    x_range = np.where(x_range < 1e-6, 1.0, x_range)

    y_min = float(train_y.min())
    y_max = float(train_y.max())
    y_range = y_max - y_min
    if y_range < 1e-6:
        y_range = 1.0

    stats = {}
    stats["x_min"] = x_min
    stats["x_max"] = x_max
    stats["x_range"] = x_range
    stats["y_min"] = y_min
    stats["y_max"] = y_max
    stats["y_range"] = y_range

    return stats


class EspaceLatent(Dataset):
    """Latent-space dataset with min-max normalisation to [-1, 1].

    Implemented by: Gabriel Estévez Meyer, modified by: Donia Alfonsi (shared statistics with **stats)
    """
    def __init__(self, path, **stats):
        """Load the data and store the normalisation statistics.

        Implemented by: Gabriel Estévez Meyer, modified by: Donia Alfonsi (statistics passed with **stats, stored as tensors)
        """
        super().__init__()

        data: dict = np.load(path, allow_pickle=True).item()

        x = np.asarray(data[LATENT_KEY])
        y = np.asarray(data[TARGET_KEY])

        valid = np.isfinite(y) & (y > 0)

        self.x = x[valid]
        self.y = y[valid].astype(np.float32)

        if len(stats) == 0:
            x_min = torch.tensor(np.min(self.x, axis=0), dtype=torch.float32)
            x_max = torch.tensor(np.max(self.x, axis=0), dtype=torch.float32)
            y_min = torch.tensor(np.min(self.y), dtype=torch.float32)
            y_max = torch.tensor(np.max(self.y), dtype=torch.float32)

            x_range = x_max - x_min
            y_range = y_max - y_min
            x_range = torch.where(x_range < 1e-6, 1.0, x_range)
            y_range = torch.where(y_range < 1e-6, 1.0, y_range)

            stats = {}
            stats["x_min"] = x_min
            stats["x_max"] = x_max
            stats["x_range"] = x_range
            stats["y_min"] = y_min
            stats["y_max"] = y_max
            stats["y_range"] = y_range

        self.x_min = torch.as_tensor(stats["x_min"], dtype=torch.float32)
        self.x_max = torch.as_tensor(stats["x_max"], dtype=torch.float32)
        self.x_range = torch.as_tensor(stats["x_range"], dtype=torch.float32)
        self.y_min = torch.as_tensor(stats["y_min"], dtype=torch.float32)
        self.y_max = torch.as_tensor(stats["y_max"], dtype=torch.float32)
        self.y_range = torch.as_tensor(stats["y_range"], dtype=torch.float32)

        self.x_range = torch.where(
            self.x_range < 1e-6, torch.ones_like(self.x_range), self.x_range
        )
        self.y_range = torch.where(
            self.y_range < 1e-6, torch.ones_like(self.y_range), self.y_range
        )

        self.final_latent = self.x
        self.targets = self.y

    def __len__(self):
        """Implemented by: Gabriel Estévez Meyer"""
        return len(self.y)

    def __getitem__(self, idx):
        """Return one normalised galaxy (x, y).

        Implemented by: Gabriel Estévez Meyer
        """
        x = torch.tensor(self.x[idx].copy(), dtype=torch.float32)
        y = torch.tensor(self.y[idx].copy(), dtype=torch.float32)

        x = 2 * (x - self.x_min) / self.x_range - 1
        y = 2 * (y - self.y_min) / self.y_range - 1

        return x, y

    def get_stats(self):
        """Return the normalisation statistics.

        Implemented by: Gabriel Estévez Meyer
        """
        stats = {}

        stats["x_min"] = self.x_min
        stats["x_max"] = self.x_max
        stats["x_range"] = self.x_range

        stats["y_min"] = self.y_min
        stats["y_max"] = self.y_max
        stats["y_range"] = self.y_range

        return stats

    @property
    def min(self):
        """Implemented by: Gabriel Estévez Meyer"""
        return self.x_min.tolist(), self.y_min.tolist()

    @property
    def max(self):
        """Implemented by: Gabriel Estévez Meyer"""
        return self.x_max.tolist(), self.y_max.tolist()

    @property
    def range(self):
        """Implemented by: Gabriel Estévez Meyer"""
        return self.x_range.tolist(), self.y_range.tolist()


def main_pipeline(
    batch_size: int, validation_size: float = VALIDATION_SIZE_DEFAULT
) -> tuple[DataLoader, dict[str, DataLoader]]:
    """Build the train loader and the train / validation / test evaluation loaders.

    Implemented by: Gabriel Estévez Meyer, modified by: Donia Alfonsi (same statistics for all sets with calcul_stats)
    """

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be strictly between 0 and 1")

    stats = calcul_stats(TRAINING_DATA_DEFAULT_PATH, INDEPENDENT_TEST_DATA_DEFAULT_PATH)
    training_dataset = EspaceLatent(TRAINING_DATA_DEFAULT_PATH, **stats)
    independent_test_dataset = EspaceLatent(INDEPENDENT_TEST_DATA_DEFAULT_PATH, **stats)

    n_total = len(training_dataset)
    n_validation = int(round(n_total * validation_size))
    n_train = n_total - n_validation
    if n_train <= 0 or n_validation <= 0:
        raise ValueError(
            f"validation_size={validation_size} gives an empty split for {n_total} samples"
        )

    generator = torch.Generator().manual_seed(42)
    train_dataset, validation_dataset = random_split(
        training_dataset, [n_train, n_validation], generator=generator
    )

    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)

    eval_dataloaders = {
        "train": DataLoader(train_dataset, batch_size, shuffle=False),
        "validation": DataLoader(validation_dataset, batch_size, shuffle=False),
        "test": DataLoader(independent_test_dataset, batch_size, shuffle=False),
    }

    return train_loader, eval_dataloaders


if __name__ == "__main__":
    train_loader, eval_dataloaders = main_pipeline(32)
    print(f"train batches: {len(train_loader)}")
    for name, loader in eval_dataloaders.items():
        print(f"{name}: {len(loader.dataset)} samples")
