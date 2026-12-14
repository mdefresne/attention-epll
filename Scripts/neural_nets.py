import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from torch import Tensor


def weights_init(m):
    """
    For initializing weights of linear layers (bias are put to 0).
    """

    if isinstance(m, nn.Linear):
        torch.nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="relu")
        torch.nn.init.zeros_(m.bias)


class ResBlock(nn.Module):
    """
    Residual block of 2 hidden layer for resMLP
    Init: size of the input (the output layer as the same dimension for the sum)
          size of the 1st hidden layer
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()

        self.MLP = nn.Sequential(
            nn.BatchNorm1d(num_features=input_size),
            nn.ReLU(),
            nn.Linear(input_size, hidden_size),
            nn.BatchNorm1d(num_features=hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, x):
        x_out = self.MLP(x)
        x = x_out + x

        return x


class ResMLP(nn.Module):
    """
    ResMLP with nblocks residual blocks of 2 hidden layers.
    Init: size of the output output size (int)
          size of the input (int)
          size of the hidden layers
    """

    def __init__(self, output_size, input_size, hidden_size, nblocks=2):
        super().__init__()

        self.ResNet = torch.nn.Sequential()
        self.ResNet.add_module("In_layer", nn.Linear(input_size, hidden_size))
        self.ResNet.add_module("relu_1", torch.nn.ReLU())
        for k in range(nblocks):
            self.ResNet.add_module(
                "ResBlock" + str(k), ResBlock(hidden_size, hidden_size)
            )
        self.ResNet.add_module("Final_BN", nn.BatchNorm1d(num_features=hidden_size))
        self.ResNet.add_module("relu_n", torch.nn.ReLU())
        self.ResNet.add_module("Out_layer", nn.Linear(hidden_size, output_size))

    def forward(self, x):
        x = self.ResNet(x)

        return x


class ResNet(nn.Module):
    """
    Network composed of embedding + MLP
    Init: grid_size (int)
          hiddensize (int): number of neurons in hidden layer (suggestion: 128 or 256)
          resNet (bool). If False (default), use a regular MLP. Else, use a ResMLP
          nblocks (int): number of residual blocks. Default is 2
          pair_ft_size (int): number of features of each pair of variables, read from
              the first input (bs, nb_var * nb_var), as AttentionNet (eg Futoshiki's
              inequalities). Default is 0
    """

    def __init__(self, grid_size, hidden_size=128, nblocks=2, feature_size=2, pair_ft_size=0):
        super().__init__()

        self.feature_size = feature_size
        self.pair_ft_size = pair_ft_size
        embedding_dim = 1
        input_size = 2 * embedding_dim * self.feature_size + pair_ft_size
        self.grid_size = grid_size

        self.MLP = ResMLP(self.grid_size**2, input_size, hidden_size, nblocks)
        self.MLP.apply(weights_init)

    def forward(self, x):
        input_grid = None
        if len(x) == 2:
            input_grid, x = x
        bs, nb_var, nb_ft = x.shape

        t = torch.triu_indices(nb_var, nb_var, 1)
        r = x[:, t]
        rr = torch.swapaxes(r, 1, 2).reshape(-1, 2 * nb_ft)
        if self.pair_ft_size > 0:  # the features of each pair (i, j), i < j
            inp_ft = input_grid.reshape(bs, nb_var, nb_var)[:, t[0], t[1]]
            rr = torch.cat((rr, inp_ft.reshape(-1, self.pair_ft_size)), dim=-1)
        pred = self.MLP(rr)

        pred = pred.reshape(bs, -1, self.grid_size, self.grid_size)
        r, c = t
        out = torch.zeros(
            bs, nb_var, nb_var, self.grid_size, self.grid_size, device=x.device
        )
        out[:, r, c] = pred
        pred = torch.swapaxes(pred, 2, 3)
        out[:, c, r] = pred

        return out


class CFN_Sigmoid(nn.Module):
    """
    Applies the CFN Sigmoid function element-wise.
    Init : - top (int): the maximum cost value (ie forbidden assignment)
           - resolution (int): number of digits after coma for precision
    """

    def __init__(self, top=10, resolution=2):
        super().__init__()

        self.delta = top / 2
        self.min = 10**-resolution
        self.tau = top / (2 * math.log(top / (self.min) - 1))
        self.top = top

    def forward(self, input: Tensor) -> Tensor:

        return self.top * torch.sigmoid((input - self.delta) / self.tau) - self.min


class MatrixOnly(nn.Module):
    """To apply backprop directly on a matrix (no neural prediction)"""

    def __init__(self, domain_size, h, arity=2, apply_sig=False):
        super().__init__()
        initial_tensor = 0.42 * torch.ones((1, domain_size**arity, h))
        self.W_V = nn.Parameter(initial_tensor)
        self.apply_sig = apply_sig
        self.cfn_sig = CFN_Sigmoid(top=10, resolution=1)

    def forward(self, x):

        if self.apply_sig:
            return self.cfn_sig(self.W_V)
        return self.W_V


class AttentionNet(nn.Module):
    def __init__(
        self,
        grid_size,
        hidden_size=128,
        nblocks=2,
        unary_ft_size=2,
        pair_ft_size=0,
        h=1,
        return_full_W=False,
        factorize_coef=None,
        apply_sig=False,
        all_pairs=False,
    ):
        super().__init__()

        self.domain_size = grid_size
        # weights predicted for all ordered pairs (i, j), i != j, not only i < j: the cost
        # on (i, j) is then W(i, j) + W(j, i)^T, so that an oriented relation (eg >)
        # needs a single head instead of one per orientation
        self.all_pairs = all_pairs
        self.h = h
        self.pair_ft_size = pair_ft_size

        self.factorize_coef = factorize_coef
        if self.factorize_coef is not None:
            self.NN_Q = ResMLP(self.factorize_coef, unary_ft_size, hidden_size, nblocks)
            # self.NN_K = ResMLP(self.factorize_coef, unary_ft_size, hidden_size, nblocks)
        else:
            input_size = 2 * unary_ft_size + self.pair_ft_size
            self.NN_pairs = ResMLP(self.h, input_size, hidden_size, nblocks)

        if False:  # to predict W_V with a neural net
            output_size = self.domain_size**2 * self.h
            nb_var = self.domain_size**2  # here, the size is fixed
            input_size = nb_var * unary_ft_size
            self.NN_value = nn.Sequential(
                nn.ReLU(),
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, output_size),
            )

        self.apply_sig = apply_sig
        self.W_V = MatrixOnly(self.domain_size, h, apply_sig=self.apply_sig)

        self.T = 1
        self.full_W = return_full_W

    def forward(self, x):
        input_grid, x = x
        bs, nb_var, nb_ft = x.shape

        # W_V = self.NN_value(x.view(bs, -1))
        # W_V = W_V.view(bs, self.domain_size * self.domain_size, self.h)

        W_V = self.W_V(x)

        if self.all_pairs:
            t = (~torch.eye(nb_var, dtype=torch.bool)).nonzero().T
        else:
            t = torch.triu_indices(nb_var, nb_var, 1)
        if self.factorize_coef is not None:  # case where h=1
            W_QK = self.NN_Q(x.view(bs * nb_var, nb_ft))
            # W_Q = W_QK[:, : self.factorize_coef]
            # W_K = W_QK[:, self.factorize_coef :]
            pred = W_QK  # @ W_K.T
            pred = pred / 2 + (pred.T) / 2
        else:
            # we only predict cost matrices for pari of variables (i,j) with i<j
            # ie triangular superior part of the CFN tensor
            r = x[:, t]
            rr = torch.swapaxes(r, 1, 2).reshape(-1, 2 * nb_ft)

            if self.pair_ft_size > 0:  # concatenate ft pairs
                inp_ft = input_grid[:, t]
                inp_ft = input_grid.reshape(bs, nb_var, nb_var)[:, t[0], t[1]]
                rr = torch.cat((rr, inp_ft.reshape(-1, self.pair_ft_size)), dim=-1)

            pred = self.NN_pairs(rr)
            pred = torch.sigmoid(pred / self.T)
            pred = pred.reshape(bs, -1, self.h)

        # in eval mode, harden the constraints (ie put the pred value <0.1 to 0)
        if not self.training:
            pred = torch.where(pred < 0.1, 0, pred)
            # if self.apply_sig:
            #   W_V = torch.where(W_V < 0.1, 0, W_V)  # here harden at the resolution
        #  print('Number of predicted constraints: ', torch.sum(pred.flatten()>0.01).item())

        idx_pairs = t.swapaxes(0, 1).repeat(bs, 1, 1)
        if self.factorize_coef is not None:
            pred = torch.sigmoid(pred / self.T)
            pred = pred.squeeze()[idx_pairs[:, :, 0], idx_pairs[:, :, 1]].unsqueeze(-1)
        nb_pairs = idx_pairs.shape[1]
        W = W_V.repeat(bs, nb_pairs, 1, 1) * pred.unsqueeze(2)
        W = torch.sum(W, dim=-1).view(bs, nb_pairs, self.domain_size, self.domain_size)

        if not self.full_W:
            return W, idx_pairs  # not compatible with training and test loops

        # Compute W of shape bs, nb_var, nb_var, domain_size, domain_size for compatibility with code
        r, c = t
        out = torch.zeros(
            bs, nb_var, nb_var, self.domain_size, self.domain_size, device=x.device
        )
        out[:, r, c] = W
        if self.all_pairs:  # out[i, j, a, b] += out[j, i, b, a]
            out = out + out.permute(0, 2, 1, 4, 3)
        else:
            out[:, c, r] = torch.swapaxes(W, 2, 3)

        return out


class DigitConv(nn.Module):
    """
    Convolutional neural network for MNIST digit recognition. From:
    https://github.com/pytorch/examples/blob/master/mnist/main.py
    """

    def __init__(self, n_output=10):
        super(DigitConv, self).__init__()
        self.conv1 = nn.Conv2d(1, 20, 5, 1)
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.fc1 = nn.Linear(4 * 4 * 50, 500)
        self.fc2 = nn.Linear(500, n_output)

    def forward(self, x):
        if x.shape[-1] == 32:
            x = x[:, :, 2:-2, 2:-2]
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 4 * 4 * 50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x


class SharedNet(nn.Module):
    """
    Cost functions of a given arity on given scopes (eg all the triples of variables),
    each the shared cost table W_V (h of them, summed) times a weight in (0, 1) predicted
    from the features of the variables of its scope (weights below 0.1 are dropped in
    eval mode, and the others set to 1 with hard_coef). Optional unary costs, predicted
    from each variable's features.
    Input of forward: (_, NN_input (bs, nb_var, ft_size), scopes (bs, nb_terms, arity))
    """

    def __init__(
        self,
        domain_size,
        arity,
        ft_size,
        h=1,
        T=1,
        unary=False,
        apply_sig=False,
        hard_coef=False,
    ):
        super().__init__()

        self.h = h
        self.arity = arity
        self.ft_size = ft_size
        self.T = T
        self.domain_size = domain_size
        self.apply_sig = apply_sig
        self.hard_coef = hard_coef

        self.input_size = self.arity * self.ft_size
        self.ternary_predictor = ResMLP(
            self.h, self.input_size, hidden_size=32, nblocks=2
        )
        # predict coefficients for each triplet
        self.W_V = MatrixOnly(
            self.domain_size, self.h, self.arity, self.apply_sig
        )  # with apply_sig, a sigmoid on the shared table (parity.py)
        # initial_tensor = 0.42 * torch.ones((1, self.domain_size**self.arity, self.h))
        # self.W_V = nn.Parameter(initial_tensor)

        self.unary = unary
        if self.unary:
            self.unary_predictor = ResMLP(
                self.domain_size, input_size=1 * self.ft_size, hidden_size=32, nblocks=2
            )

    def forward(self, x):

        _, NN_input, ternary_idx = x

        ## Coefficient prediction
        bs = NN_input.shape[0]
        # ternary idx is bs, nb_terms, arity
        ter_input = NN_input[torch.arange(bs).view(-1, 1), ternary_idx]
        pred_coef = self.ternary_predictor(
            ter_input.view(-1, self.input_size)
        )  # nb_pairs, h

        pred_coef = torch.sigmoid(pred_coef / self.T)
        pred_coef = pred_coef.reshape(bs, -1, self.h)
        # in eval mode, harden the constraints (ie put the pred value <0.1 to 0, and the
        # others to 1 with hard_coef, as for parity)
        if not self.training:
            pred_coef = torch.where(pred_coef < 0.1, 0, 1 if self.hard_coef else pred_coef)

        ## CF prediction
        W_V = self.W_V(x)  # bs, d**arity, h
        nb_terms = ternary_idx.shape[1]
        W = W_V.repeat(bs, nb_terms, 1, 1) * pred_coef.unsqueeze(2)
        W = torch.sum(W, dim=-1).view(bs, nb_terms, self.domain_size**self.arity)

        ## Unary prediction
        if self.unary:
            unary_cf = self.unary_predictor(NN_input.view(-1, self.ft_size))
            unary_cf = unary_cf.view(bs, -1, self.ft_size)  # bs, nb_var, ft_size
            return W, unary_cf

        return W
