import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod


class WinklerScore(nn.Module):
    """Winkler score of the predicted intervals.

    Implemented by: Donia Alfonsi
    """
    def __init__(self, alpha:float):
        """Implemented by: Donia Alfonsi"""
        super().__init__()

        self.alpha = alpha

    def forward(self, pred:list[list[float]], reel:list[float])-> float:
        """Return the mean Winkler score.

        Implemented by: Donia Alfonsi
        """
        pred, reel = torch.as_tensor(pred, dtype=torch.float), torch.as_tensor(reel, dtype=torch.float)
        
        reel = reel.reshape(-1)
        if pred.dim() > 2:
            pred = pred.reshape(pred.shape[0], -1)
        if pred.dim() == 1:
            pred = pred.reshape(-1, 2)

        lower = pred[:, 0]
        upper = pred[:, 1]
        
        score = upper - lower
        score += (2/self.alpha) * (reel - upper) * (reel > upper)
        score += (2/self.alpha) * (lower - reel) * (lower > reel)
        
        return score.mean().item()


class GeneralMetricsEvaluation(nn.Module):
    """MAE, RMSE, oob_mae, oob_rmse and inclusion rate.

    Implemented by: Donia Alfonsi, modified by : Gabriel Estévez Meyer
    """
    def __init__(self) -> None:
        """Implemented by: Donia Alfonsi, modified by : Gabriel Estévez Meyer"""
        super().__init__()

    def forward(
        self, pred: torch.Tensor | list, target: torch.Tensor | list
    ) -> tuple[float, float, float, float, float]:
        """Return mae, rmse, oob_mae, oob_rmse and in_range_rate.

        Implemented by: Donia Alfonsi, modified by : Gabriel Estévez Meyer
        """
        pred = torch.as_tensor(pred, dtype=torch.float32)
        target = torch.as_tensor(target, dtype=torch.float32)

        target = target.view(-1)

        if pred.dim() > 2:
            pred = pred.view(pred.shape[0], -1)
        elif pred.dim() == 1:
            pred = pred.view(-1, 2)

        lower: torch.Tensor = pred[:, 0]
        upper: torch.Tensor = pred[:, 1]
        center: torch.Tensor = (lower + upper) / 2.0

        errors: torch.Tensor = target - center
        abs_errors: torch.Tensor = errors.abs()
        sq_errors: torch.Tensor = errors.pow(2)

        is_inside: torch.Tensor = (target >= lower) & (target <= upper)
        is_outside: torch.Tensor = ~is_inside

        num_samples: int = len(target)

        mae: float = abs_errors.mean().item()
        rmse: float = sq_errors.mean().sqrt().item()

        oob_mae: float = abs_errors[is_outside].sum().item() / num_samples
        oob_rmse: float = (sq_errors[is_outside].sum().item() / num_samples) ** 0.5
        in_range_rate: float = is_inside.float().mean().item()

        return mae, rmse, oob_mae, oob_rmse, in_range_rate


class IntervalWidth(nn.Module):
    """Mean width of the predicted intervals.

    Implemented by: Donia Alfonsi
    """
    def __init__(self):
        """Implemented by: Donia Alfonsi"""
        super().__init__()

    def forward(self, pred: list[list[float]], reel: list[float] = None) -> float:
        """Return the mean interval width.

        Implemented by: Donia Alfonsi
        """
        pred = torch.as_tensor(pred, dtype=torch.float32)

        if pred.dim() > 2:
            pred = pred.reshape(pred.shape[0], -1)
        if pred.dim() == 1:
            pred = pred.reshape(-1, 2)

        lower = pred[:, 0]
        upper = pred[:, 1]

        width = upper - lower
        return width.mean().item()


class SigmaMAD(nn.Module):
    """Sigma MAD of the normalised residuals.

    Implemented by: Donia Alfonsi
    """
    def __init__(self):
        """Implemented by: Donia Alfonsi"""
        super().__init__()

    def forward(self, pred: list[list[float]], reel: list[float]) -> float:
        """Return sigma MAD computed on the centre of the intervals.

        Implemented by: Donia Alfonsi
        """
        pred, reel = torch.as_tensor(pred, dtype=torch.float), torch.as_tensor(reel, dtype=torch.float)
        
        reel = reel.reshape(-1)
        if pred.dim() > 2:
            pred = pred.reshape(pred.shape[0], -1)
        if pred.dim() == 1:
            pred = pred.reshape(-1, 2)

        lower = pred[:, 0]
        upper = pred[:, 1]

        center = (upper + lower)/2
        err = (center - reel)/(1 + reel)
        med_err = torch.quantile(err, 0.5)
        med_abs = torch.quantile(torch.abs(err - med_err), 0.5)
        mad = 1.4826 * med_abs
        
        return mad.item()


class Biais(nn.Module):
    """Bias of the normalised residuals.

    Implemented by: Donia Alfonsi
    """
    def __init__(self):
        """Implemented by: Donia Alfonsi"""
        super().__init__()

    def forward(self, pred: list[list[float]], reel: list[float]) -> float:
        """Return the bias computed on the centre of the intervals.

        Implemented by: Donia Alfonsi
        """
        pred, reel = torch.as_tensor(pred, dtype=torch.float), torch.as_tensor(reel, dtype=torch.float)

        reel = reel.reshape(-1)
        if pred.dim() > 2:
            pred = pred.reshape(pred.shape[0], -1)
        if pred.dim() == 1:
            pred = pred.reshape(-1, 2)

        lower = pred[:, 0]
        upper = pred[:, 1]

        center = (upper + lower)/2
        err = (center - reel)/(1 + reel)

        return torch.quantile(err, 0.5).item()


class Outliers(nn.Module):
    """Share of catastrophic predictions (|dz| > 0.15).

    Implemented by: Donia Alfonsi
    """
    def __init__(self, seuil=0.15):
        """Return 1 for each outlier galaxy and 0 otherwise.

        Implemented by: Donia Alfonsi
        """
        super().__init__()
        self.seuil = seuil

    def par_galaxie(self, pred: list[list[float]], reel: list[float]) -> torch.Tensor:
        """Return the outlier fraction.

        Implemented by: Donia Alfonsi
        """
        pred, reel = torch.as_tensor(pred, dtype=torch.float), torch.as_tensor(reel, dtype=torch.float)

        reel = reel.reshape(-1)
        if pred.dim() > 2:
            pred = pred.reshape(pred.shape[0], -1)
        if pred.dim() == 1:
            pred = pred.reshape(-1, 2)

        lower = pred[:, 0]
        upper = pred[:, 1]

        centre = (lower + upper)/2

        err = (centre - reel) / (1 + reel)
        outlier = err.abs() > self.seuil

        return outlier.float()

    def forward(self, pred: list[list[float]], reel: list[float]) -> float:
        """Return the mean outlier fraction across galaxies.

        Implemented by: Donia Alfonsi
        """
        return self.par_galaxie(pred, reel).mean().item()
