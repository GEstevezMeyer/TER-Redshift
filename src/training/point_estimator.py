import torch
import torch.nn as nn


class MeanEstim(nn.Module):
    """Compute a point estimate as the midpoint of predicted interval bounds.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self):
        """Initialize the midpoint point estimator module.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()

    def forward(self, bounds):
        """Return the average of lower and upper interval bounds.

        Implemented by: Gabriel Estévez Meyer
        """
        low, up = bounds
        return (low + up) / 2

