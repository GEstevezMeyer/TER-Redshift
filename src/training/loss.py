import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSELoss(nn.Module):
    """Compute the root mean squared error loss between predicted and target tensors.

    Implemented by: Anthony Miranda
    """
    def __init__(self, reduction: str = "mean", eps: float = 1e-8):
        """Initialize the RMSE reduction mode and numerical stability epsilon.

        Implemented by: Anthony Miranda
        """
        super().__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        """Compute the RMSE loss for a batch of predictions and targets.

        Implemented by: Anthony Miranda
        """
        mse = F.mse_loss(y_pred, y_true, reduction=self.reduction)
        return torch.sqrt(mse + self.eps)


class IntervalRMSELoss(nn.Module):
    """Compute RMSE-based loss over predicted lower and upper interval bounds using combined, separate, or midpoint mode.

    Implemented by: Anthony Miranda
    """
    def __init__(self, mode: str = "combined", eps: float = 1e-8):
        """Initialize the interval RMSE aggregation mode and numerical stability epsilon.

        Implemented by: Anthony Miranda
        """
        super().__init__()
        assert mode in ("combined", "separate", "midpoint"), \
            "mode doit être 'combined', 'separate' ou 'midpoint'"
        self.mode = mode
        self.eps = eps

    def forward(
        self, 
        y_low: Tensor, 
        y_sup: Tensor, 
        target: Tensor | tuple[Tensor, Tensor]
    ) -> Tensor:
        """Compute the interval RMSE loss according to the configured aggregation mode.

        Implemented by: Anthony Miranda
        """

        if isinstance(target, (tuple, list)):
            t_low, t_sup = target
        else:
            t_low = t_sup = target

        if self.mode == "combined":
            mse_total = torch.mean((y_low - t_low) ** 2 + (y_sup - t_sup) ** 2)
            return torch.sqrt(mse_total + self.eps)

        elif self.mode == "separate":
            rmse_low = torch.sqrt(F.mse_loss(y_low, t_low) + self.eps)
            rmse_sup = torch.sqrt(F.mse_loss(y_sup, t_sup) + self.eps)
            return rmse_low + rmse_sup

        elif self.mode == "midpoint":
            y_mid = 0.5 * (y_low + y_sup)
            t_mid = 0.5 * (t_low + t_sup)
            return torch.sqrt(F.mse_loss(y_mid, t_mid) + self.eps)


class IntervalQuantileLoss(nn.Module):
    """Compute pinball quantile loss on lower and upper interval bounds with optional center regularization.

    Implemented by: Gabriel Estévez Meyer
    """

    def __init__(self, alpha: float = 0.1, center_weight: float = 1.0):
        """Initialize the target miscoverage level and center loss weight.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        assert 0.0 < alpha < 1.0, "alpha must be in (0, 1)"
        self.alpha = alpha
        self.q_low = alpha / 2.0
        self.q_high = 1.0 - alpha / 2.0
        self.center_weight = center_weight

    @staticmethod
    def _pinball(error: Tensor, q: float) -> Tensor:
        """Compute the pinball quantile loss for a given error tensor and quantile level.

        Implemented by: Gabriel Estévez Meyer
        """
        return torch.maximum(q * error, (q - 1.0) * error)

    def forward(
        self,
        y_low: Tensor,
        y_sup: Tensor,
        target: Tensor | tuple[Tensor, Tensor],
    ) -> Tensor:
        """Compute the combined quantile and midpoint MSE loss for predicted intervals.

        Implemented by: Gabriel Estévez Meyer
        """
        if isinstance(target, (tuple, list)):
            t_low, t_sup = target
        else:
            t_low = t_sup = target
            
        if t_low.dim() < y_low.dim():
            t_low = t_low.unsqueeze(-1)
        if t_sup.dim() < y_sup.dim():
            t_sup = t_sup.unsqueeze(-1)

        loss_low = self._pinball(t_low - y_low, self.q_low).mean()
        loss_sup = self._pinball(t_sup - y_sup, self.q_high).mean()
        center = 0.5 * (y_low + y_sup)
        center_loss = torch.mean((center - t_low) ** 2)

        return loss_low + loss_sup + self.center_weight * center_loss


class WinklerLoss(nn.Module):
    """Compute the differentiable Winkler interval score loss.

    Implemented by: Gabriel Estévez Meyer
    """

    def __init__(self, alpha: float = 0.1):
        """Initialize the Winkler loss miscoverage level alpha.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        assert 0.0 < alpha < 1.0, "alpha must be in (0, 1)"
        self.alpha = alpha

    def forward(
        self,
        y_low: Tensor,
        y_sup: Tensor,
        target: Tensor | tuple[Tensor, Tensor],
    ) -> Tensor:
        """Compute the mean differentiable Winkler score for predicted intervals.

        Implemented by: Gabriel Estévez Meyer
        """
        if isinstance(target, (tuple, list)):
            t_low, t_sup = target
        else:
            t_low = t_sup = target

        width = (y_sup - y_low).clamp(min=0.0)
        above = torch.relu(t_low - y_sup)
        below = torch.relu(y_low - t_sup)
        return (width + (2.0 / self.alpha) * (above + below)).mean()


class SWRMSE_WS(nn.Module):
    """Compute the sample-wise switch loss between interval width inside bounds and center RMSE outside.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self, eps=1e-8):
        """Initialize the numerical stability epsilon term.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        self.eps = eps

    def forward(self, y_low, y_sup, y_true):
        """Compute the mean sample-wise width/center-RMSE switch loss.

        Implemented by: Gabriel Estévez Meyer
        """
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(1)
        if y_low.dim() == 1:
            y_low = y_low.unsqueeze(1)
        if y_sup.dim() == 1:
            y_sup = y_sup.unsqueeze(1)

        ir_i = (y_true >= y_low) & (y_true <= y_sup)
        width = torch.abs(y_sup - y_low)
        center = (y_low + y_sup) / 2.0
        rmse_per_sample = torch.sqrt((y_true - center) ** 2 + self.eps)

        loss_per_sample = torch.where(ir_i, width, rmse_per_sample)

        return loss_per_sample.mean()

class SWRMSE_RMSEb(nn.Module):
    """Compute the sample-wise switch loss between symmetric bound RMSE inside bounds and center RMSE outside.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self, eps=1e-8):
        """Initialize the numerical stability epsilon term.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        self.eps = eps

    def forward(self, y_low, y_sup, y_true):
        """Compute the mean sample-wise RMSEb/center-RMSE switch loss.

        Implemented by: Gabriel Estévez Meyer
        """
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(1)
        if y_low.dim() == 1:
            y_low = y_low.unsqueeze(1)
        if y_sup.dim() == 1:
            y_sup = y_sup.unsqueeze(1)

        ir_i = (y_true >= y_low) & (y_true <= y_sup)
        
        
        center = (y_low + y_sup) / 2.0
        rmse_center = torch.sqrt((y_true - center) ** 2 + self.eps)


        rmseb = torch.sqrt((((y_true - y_low) ** 2 + (y_true - y_sup) ** 2) / 2.0) + self.eps)
        loss_per_sample = torch.where(ir_i, rmseb, rmse_center)

        return loss_per_sample.mean()

class RMSEb(nn.Module):
    """Compute the symmetric root mean squared error over both predicted interval bounds.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self, eps: float = 1e-8):
        """Initialize the numerical stability epsilon term.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        self.eps = eps

    def forward(self, y_low: Tensor, y_sup: Tensor, y_true: Tensor) -> Tensor:
        """Compute the mean symmetric bound RMSE against the true target.

        Implemented by: Gabriel Estévez Meyer
        """
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(1)
        if y_low.dim() == 1:
            y_low = y_low.unsqueeze(1)
        if y_sup.dim() == 1:
            y_sup = y_sup.unsqueeze(1)

        rmseb = torch.sqrt(
            ((y_true - y_low) ** 2 + (y_true - y_sup) ** 2) / 2.0 + self.eps
        )
        return rmseb.mean()


class WorstBound_RMSE(nn.Module): 
    """Compute the mean worst-case RMSE across the lower and upper predicted interval bounds.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self,eps):
        """Initialize the numerical stability epsilon term.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        self.eps = eps

    def forward(self,y_low,y_sup,y_true) -> float:
        """Compute the mean elementwise maximum RMSE between the two bounds and the target.

        Implemented by: Gabriel Estévez Meyer
        """

        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(1)
        if y_low.dim() == 1:
            y_low = y_low.unsqueeze(1)
        if y_sup.dim() == 1:
            y_sup = y_sup.unsqueeze(1)

        rmse_low = torch.sqrt((y_true -y_low) ** 2 + self.eps)
        rmse_sup = torch.sqrt((y_true - y_sup)**2 + self.eps)

        return torch.maximum(rmse_low,rmse_sup).mean()




if __name__ == "__main__":
    
    criterion = IntervalRMSELoss(mode="combined")
    
    low = torch.tensor([[0.8], [1.9]], requires_grad=True)
    sup = torch.tensor([[1.2], [2.1]], requires_grad=True)
    target = torch.tensor([[1.0], [2.0]])

    loss = criterion((low, sup), target)
    loss.backward()
    print(f"Test IntervalRMSELoss : {loss.item():.4f}")
