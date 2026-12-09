import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from src.training.point_estimator import MeanEstim


POINT_ESTIM_FUNCTION = {"mean": MeanEstim}

ACTIVATION_FUNCTION_REGISTERY = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "prelu": nn.PReLU,
    "elu": nn.ELU,
    "selu": nn.SELU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "mish": nn.Mish,
    "softplus": nn.Softplus,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "hardswish": nn.Hardswish,
    "identity": nn.Identity,
}



class NeuroneMacSum(nn.Module):
    """Differentiable Choquet-like neuron producing interval bounds from real-valued inputs.

    Implemented by: Gabriel Estévez Meyer
    """
    @staticmethod
    def _diff(c: Tensor) -> Tensor:
        """Compute discrete first differences along the last dimension.

        Implemented by: Gabriel Estévez Meyer
        """
        zeros = torch.zeros_like(c[..., :1])
        return c - torch.cat([zeros, c[..., :-1]], dim=-1)

    @staticmethod
    def _reorder(x: Tensor, idx: Tensor) -> Tensor:
        """Reorder input features along the last dimension using sorted weight indices.

        Implemented by: Gabriel Estévez Meyer
        """
        return x.gather(2, idx.unsqueeze(0).expand(x.shape[0], -1, -1))

    @staticmethod
    def _dot(w: Tensor, d: Tensor) -> Tensor:
        """Compute the batched dot product between weights and cumulative differences.

        Implemented by: Gabriel Estévez Meyer
        """
        return (w.unsqueeze(-2) @ d.unsqueeze(-1)).squeeze(-1).squeeze(-1)

    def __init__(self, n_in: int, n_out: int):
        """Initialize the neuron weight parameters with scaled normal initialization.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        std = 1.0 / (n_in ** 0.5)
        self.parametres = nn.Parameter(torch.empty(n_out, n_in).normal_(0.0, std))

    def forward(self, x):
        """Compute lower and upper interval bounds for point-valued inputs.

        Implemented by: Gabriel Estévez Meyer
        """
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)

        w = self.parametres

        w_plus, idx_d = torch.sort(w.clamp(min=0), dim=1, descending=True)
        w_moin, idx_c = torch.sort(w.clamp(max=0), dim=1, descending=False)

        xp, xm = x.clamp(min=0), x.clamp(max=0)

        xp_d, xm_d = xp[:, idx_d], xm[:, idx_d]
        xp_c, xm_c = xp[:, idx_c], xm[:, idx_c]

        beta_sup = torch.cummax(xp_d, -1).values + torch.cummax(xm_d, -1).values
        gamma_sup = torch.cummin(xp_c, -1).values + torch.cummin(xm_c, -1).values

        beta_low = torch.cummin(xp_d, -1).values + torch.cummin(xm_d, -1).values
        gamma_low = torch.cummax(xp_c, -1).values + torch.cummax(xm_c, -1).values

        y_sup = self._dot(w_plus, self._diff(beta_sup)) + self._dot(w_moin, self._diff(gamma_sup))
        y_low = self._dot(w_plus, self._diff(beta_low)) + self._dot(w_moin, self._diff(gamma_low))

        if squeeze:
            y_low, y_sup = y_low.squeeze(0), y_sup.squeeze(0)
        return y_low, y_sup


class ConjunctiveExtension(NeuroneMacSum):
    """Interval-valued MacSum neuron using the conjunctive extension operator.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self, *args, **kwargs):
        """Initialize the conjunctive MacSum neuron parameters.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__(*args, **kwargs)

    def forward(self, x_low: torch.Tensor, x_sup: torch.Tensor):
        """Propagate lower and upper input bounds through the conjunctive extension.

        Implemented by: Gabriel Estévez Meyer
        """
        squeeze = x_low.dim() == 1
        if squeeze:
            x_low = x_low.unsqueeze(0)
            x_sup = x_sup.unsqueeze(0)

        w = self.parametres

        with torch.no_grad():
            mask_neg = (w < 0).unsqueeze(0)

        x_lower_exp = x_low.unsqueeze(1)
        x_upper_exp = x_sup.unsqueeze(1)

        x_star = torch.where(mask_neg, x_lower_exp, x_upper_exp)
        x_star_lower = torch.where(mask_neg, x_upper_exp, x_lower_exp)

        w_plus, idx_d = torch.sort(w.clamp(min=0.0), dim=1, descending=True)
        w_moin, idx_c = torch.sort(w.clamp(max=0.0), dim=1, descending=False)

        xp_star, xm_star = x_star.clamp(min=0.0), x_star.clamp(max=0.0)
        xp_star_low, xm_star_low = x_star_lower.clamp(min=0.0), x_star_lower.clamp(max=0.0)

        xp_d = self._reorder(xp_star, idx_d)
        xm_d = self._reorder(xm_star, idx_d)

        xp_c_low = self._reorder(xp_star_low, idx_c)
        xm_c_low = self._reorder(xm_star_low, idx_c)

        beta_low = torch.cummin(xp_d, -1).values + torch.cummin(xm_d, -1).values
        gamma_sup = torch.cummin(xp_c_low, -1).values + torch.cummin(xm_c_low, -1).values

        y1_low = self._dot(w_plus, self._diff(beta_low))
        y2_sup = self._dot(w_moin, self._diff(gamma_sup))

        y_low = torch.minimum(y1_low, y2_sup)
        y_sup = torch.maximum(y1_low, y2_sup)

        if squeeze:
            y_low, y_sup = y_low.squeeze(0), y_sup.squeeze(0)

        return y_low, y_sup


class DisjunctiveExtension(NeuroneMacSum):
    """Interval-valued MacSum neuron using the disjunctive extension operator.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self, *args, **kwargs):
        """Initialize the disjunctive MacSum neuron parameters.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__(*args, **kwargs)

    def forward(self, x_low: torch.Tensor, x_sup: torch.Tensor):
        """Propagate lower and upper input bounds through the disjunctive extension.

        Implemented by: Gabriel Estévez Meyer
        """
        squeeze = x_low.dim() == 1
        if squeeze:
            x_low = x_low.unsqueeze(0)
            x_sup = x_sup.unsqueeze(0)

        w = self.parametres

        with torch.no_grad():
            mask_neg = (w < 0).unsqueeze(0)

        x_lower_exp = x_low.unsqueeze(1)
        x_upper_exp = x_sup.unsqueeze(1)

        x_star = torch.where(mask_neg, x_lower_exp, x_upper_exp)
        x_star_lower = torch.where(mask_neg, x_upper_exp, x_lower_exp)

        w_plus, idx_d = torch.sort(w.clamp(min=0.0), dim=1, descending=True)
        w_moin, idx_c = torch.sort(w.clamp(max=0.0), dim=1, descending=False)

        xp_star, xm_star = x_star.clamp(min=0.0), x_star.clamp(max=0.0)
        xp_star_low, xm_star_low = x_star_lower.clamp(min=0.0), x_star_lower.clamp(max=0.0)

        xp_c = self._reorder(xp_star, idx_c)
        xm_c = self._reorder(xm_star, idx_c)

        xp_d_low = self._reorder(xp_star_low, idx_d)
        xm_d_low = self._reorder(xm_star_low, idx_d)

        beta_low = torch.cummin(xp_d_low, -1).values + torch.cummin(xm_d_low, -1).values
        gamma_sup = torch.cummin(xp_c, -1).values + torch.cummin(xm_c, -1).values

        y1_low = self._dot(w_plus, self._diff(beta_low))
        y2_sup = self._dot(w_moin, self._diff(gamma_sup))

        y_low = torch.minimum(y1_low, y2_sup)
        y_sup = torch.maximum(y1_low, y2_sup)

        if squeeze:
            y_low, y_sup = y_low.squeeze(0), y_sup.squeeze(0)

        return y_low, y_sup

class MinMax(nn.Module):
    """Module ordering two bound tensors elementwise into (min, max).

    Implemented by: Gabriel Estévez Meyer
    """
    def forward(self, a, b):
        """Return elementwise minimum and maximum of two tensors.

        Implemented by: Gabriel Estévez Meyer
        """
        return torch.minimum(a, b), torch.maximum(a, b)


class MacSumDenseMinMax(nn.Module):
    """MacSum layer followed by a dense MLP head and elementwise min-max bound ordering.

    Implemented by: Gabriel Estévez Meyer
    """
    def reset_parameters(self):
        """Initialize linear layers in the dense head with Kaiming normal weights and zero biases.

        Implemented by: Gabriel Estévez Meyer
        """
        for module in self.ForwardPass.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="leaky_relu")
                nn.init.zeros_(module.bias)


    def __init__(self, MacSumIn: int, MacSumOut: int, output_size: int, linearStart: int,
                 linearN: int, increment: int,p_dropout:int, extension_type: str = "point", 
                 activation_function: str = "relu"):
        """Build the MacSum layer, dropout, dense MLP head, and min-max ordering block.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        self.MacSumIn = MacSumIn
        self.MacSumOut = MacSumOut
        self.linearStart = linearStart
        self.linearN = linearN
        self.increment = increment
        self.output_size = output_size
        self.extension_type = extension_type
        self.p_dropout = p_dropout

        last_size = MacSumOut - increment * linearN * (linearN + 1) // 2

        assert activation_function in ACTIVATION_FUNCTION_REGISTERY, "activation function not in registery"
        assert linearN >= 0, "linearN can't be negative"
        assert increment >= 0, "increment can't be negative"
        assert linearStart <= MacSumOut, "linearStart can't be bigger than MacSumOut"
        assert output_size >= 1, "output_size must be positive"
        assert output_size <= last_size, "output size can't be bigger than the last linear layer input size"
        assert 0 <= p_dropout < 1, "dropout needs to be in range [0;1[ " 

        if extension_type == "point":
            self.MacSum = NeuroneMacSum(self.MacSumIn, self.MacSumOut)
        elif extension_type == "disjunctive":
            self.MacSum = DisjunctiveExtension(self.MacSumIn, self.MacSumOut)
        elif extension_type == "conjunctive":
            self.MacSum = ConjunctiveExtension(self.MacSumIn, self.MacSumOut)
        else:
            raise ValueError(f"Unknown extension_type: {extension_type}")

        self.MinMax = MinMax()
        self.activation_function = ACTIVATION_FUNCTION_REGISTERY[activation_function]
        self.dropout = nn.Dropout(p_dropout)

        listLinear = []
        current_input = self.MacSumOut

        for i in range(0, linearN):
            listLinear.append(nn.Linear(current_input, current_input - (i + 1) * increment))
            listLinear.append(self.activation_function())
            current_input = current_input - (i + 1) * increment

        listLinear.append(nn.Linear(current_input, output_size))

        self.ForwardPass = nn.Sequential(*listLinear)

        self.reset_parameters()

        
        

    def forward(self, x_low: torch.Tensor, x_sup: torch.Tensor = None):
        """Compute ordered lower and upper interval predictions through the MacSum and MLP layers.

        Implemented by: Gabriel Estévez Meyer
        """
        if self.extension_type == "point":
            x_low_mac, x_sup_mac = self.MacSum(x_low)
            x_low_mac, x_sup_mac = self.dropout(x_low_mac), self.dropout(x_sup_mac)
            low_pass, sup_pass = self.MinMax(self.ForwardPass(x_low_mac), self.ForwardPass(x_sup_mac))
            return low_pass , sup_pass
        else:
            x_low_mac, x_sup_mac = self.MacSum(x_low, x_sup)
            low_pass, sup_pass = self.MinMax(self.ForwardPass(x_low_mac), self.ForwardPass(x_sup_mac))

            return low_pass, sup_pass


class ArchitectureMacSum(nn.Module):
    """Multi-block MacSum network alternating point, disjunctive, and conjunctive interval layers.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self, input_shape, lis_MacSumOut, lis_output_size, lis_activation,
                 lis_increments, lis_linears_start, lis_LinearN,p_dropout:int):
        """Construct sequential MacSumDenseMinMax blocks from per-layer configuration lists.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()

        assert all(i in ACTIVATION_FUNCTION_REGISTERY for i in lis_activation), "one of the activation function is not in the registery"
        assert (len(lis_MacSumOut) == len(lis_output_size) == len(lis_activation) == len(lis_increments)
                == len(lis_linears_start) == len(lis_LinearN)), "lengths do not match"

        self.input_shape = input_shape
        current_input_shape = input_shape
        self.blocks = nn.ModuleList()
        

        for i, (macsumout, output_size, activation, increments,
                linears_start, linearN) in enumerate(zip(
                    lis_MacSumOut, lis_output_size, lis_activation, lis_increments,
                    lis_linears_start, lis_LinearN)):

            if i == 0:
                extension_type = "point"
            elif i % 2 == 1:
                extension_type = "disjunctive"
            else:
                extension_type = "conjunctive"

            self.blocks.append(
                MacSumDenseMinMax(
                    MacSumIn=current_input_shape,
                    MacSumOut=macsumout,
                    output_size=output_size,
                    linearStart=linears_start,
                    linearN=linearN,
                    increment=increments,p_dropout=p_dropout,
                    extension_type=extension_type,
                    activation_function=activation
                )
            )
            current_input_shape = output_size

    def forward(self, x: torch.Tensor, x_sup: torch.Tensor = None):
        """Propagate inputs sequentially through all MacSumDenseMinMax blocks.

        Implemented by: Gabriel Estévez Meyer
        """
        x_low = x
        for i, block in enumerate(self.blocks):
            if i == 0:
                x_low, x_sup = block(x_low)
            else:
                x_low, x_sup = block(x_low, x_sup)

        return x_low, x_sup



class SimpleMacSum(nn.Module): 
    """Single-neuron MacSum baseline model mapping input features to an interval.

    Implemented by: Gabriel Estévez Meyer
    """
    def __init__(self,input_size): 
        """Initialize the single-output NeuroneMacSum layer.

        Implemented by: Gabriel Estévez Meyer
        """
        super().__init__()
        self.Macsum = NeuroneMacSum(input_size,1)

    def forward(self,x):
        """Compute lower and upper interval bounds for the input tensor.

        Implemented by: Gabriel Estévez Meyer
        """
        return self.Macsum(x)



if __name__ == "__main__":
    pass
