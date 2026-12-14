import math

import torch
import torch.nn.functional as F
import torch.nn as nn
from random import sample
import numpy as np

from Scripts.Solver import parallel_solve, make_CFN, add_hints
from Scripts.utils import to_device


def EPLL_loss(
    W,
    y_true,
    idx_pairs=None,
    nb_neigh=0,
    T=1,
    unary_costs=None,
    val=False,
    domain_shift=0,
    reduction="sum",
):
    """
    Compute the total PLL loss over all variables and all batch samples

    Input: - the predicted cost tensor W. Of shape (bs,nb_var,nb_var,nb_value,nb_value) if idx_pairs is None
                (cost functions of all variable pairs. In this case, the input W should be symmetric)
                If idx_pairs is not None, W has shape (bs, nb_pairs, nb_value, nb_value)
           - the true sequence y_true (tensor (bs, nb_var))
           - idx_pairs, either None (default) or a tensor indicating the variable pairs given in W (in this case, shape(bs, nb_pairs, 2)).
           - the E-PLL parameters nb_neigh, int (default is 0, ie vanilla PLL).
               It indicates the number of neighbours to mask for each variable (if idx_pairs is None) OR the number of pairs to mask.
           - temperature T, float (default is 1)
           - unary_costs, tensor or None (default). If tensor, must be of shape (bs, nb_var, nb_value)
           - whether to compute validation metric, Bool (default False). If True,
                   return both the predicted values and their associated cost.
           - domain_shift, int (default 0): if possible values in y_true does not start at 0, indicates the shift in value
           - reduction, str (default 'sum'): 'sum' adds up the per-variable log-likelihoods
                over the whole batch, 'none' keeps one value per sample (shape (bs,))

    Output: the E-PLL loss
    """

    bs, nb_var = y_true.shape
    y_true = y_true - domain_shift

    if val:
        T, nb_neigh = 1, 0

    if (
        idx_pairs is None
    ):  # W contains all cost functions (shape bs, nb_var, nb_var, nb_value, nb_value)
        costs_per_value = calc_costs_per_value(W, y_true, nb_neigh=nb_neigh)
    else:
        costs_per_value = calc_costs_idx_pairs(W, y_true, idx_pairs, nb_neigh=nb_neigh)

    if unary_costs is not None:
        costs_per_value += unary_costs
    if val:
        _, pred = torch.min(costs_per_value, -1)

    PLLs = local_terms(costs_per_value, y_true, T)
    if val:
        return torch.stack([pred, PLLs])
    if reduction == "none":
        return torch.sum(PLLs, dim=-1)
    return torch.sum(PLLs)


def local_terms(costs_per_value, y_true, T=1):
    """
    The term of each variable i (bs, nb_var), to maximise, from its costs c_i
    (bs, nb_var, nb_val) given the other (unmasked) variables y_true: the log-likelihood
    of the E-PLL, log softmax_v(-c_i(v) / T) at v = y_i
    """

    y = y_true.unsqueeze(-1)
    logits = -costs_per_value
    return F.log_softmax(logits / T, dim=-1).gather(-1, y).squeeze(-1)


def log1mexp(x):
    """log(1 - exp(-x)) for x > 0, stable on both sides of log(2). Used by the bounded
    -log(1 - PLL) loss on incorrect grids (see SudokuProblem.loss)"""

    x = x.clamp(min=1e-7)
    return torch.where(
        x > math.log(2), torch.log1p(-torch.exp(-x)), torch.log(-torch.expm1(-x))
    )


def calc_costs_per_value(W, y_true, nb_neigh=0):
    """Same input as EPLL_loss, outputs a tensor of unary costs for each variable (bs, nb_var, nb_val)"""

    bs, nb_var, _, grid_size, _ = W.shape
    y_indices = y_true.unsqueeze(-1).expand(bs, nb_var, grid_size).unsqueeze(1)
    Wr = W.reshape(bs, nb_var, nb_var, grid_size, grid_size)
    L_cost = Wr[
        torch.arange(bs)[:, None, None, None],
        torch.arange(nb_var)[None, :, None, None],
        torch.arange(nb_var)[None, None, :, None],
        torch.arange(grid_size)[None, None, None, :],
        y_indices,
    ]

    if nb_neigh > 0:  # number of neighbours to ignore
        nb_neigh = int(nb_neigh)
        samp = [sample([i for i in range(nb_var)], nb_neigh) for j in range(nb_var)]
        samp = torch.tensor(samp).reshape(nb_var, -1)

        neigh = torch.ones_like(L_cost)
        neigh[:, torch.arange(nb_var)[:, None], samp] = 0
        L_cost *= neigh

    costs_per_value = torch.sum(L_cost, dim=2)
    return costs_per_value


def calc_costs_idx_pairs(W, y_true, idx_pairs, nb_neigh=0):
    """Same input as EPLL_loss, outputs a tensor of unary costs for each variable (bs, nb_var, nb_val)"""

    bs, nb_pairs, nb_value, _ = W.shape
    nb_var = y_true.shape[-1]

    batch_idx = torch.arange(bs, device=W.device).view(-1, 1)
    if nb_neigh > 0:  # masking, nb_neigh pairs of each sample
        nb_neigh = int(nb_neigh)
        pba = torch.ones((bs, nb_pairs)).to(W.device) / nb_pairs
        idx_to_mask = pba.multinomial(num_samples=nb_neigh, replacement=False)
        W[batch_idx, idx_to_mask] = 0

    pair_values = y_true[batch_idx[:, :, None], idx_pairs]  # true pair values
    v1 = pair_values[:, :, 0]  # value of the first variable in each pair
    v2 = pair_values[:, :, 1]  # value of the second variable in each pair

    # for each pair of variables (i,j), fetch the unary cost knowing i (cost_per_neigh_i) or j (cost_per_neigh_j)
    k_idx = torch.arange(nb_pairs, device=W.device).view(1, -1)
    cost_per_neigh_i = W[batch_idx, k_idx, v1]  # bs, 2*nb_pairs, nb_val
    cost_per_neigh_j = W[
        batch_idx, k_idx, :, v2
    ]  # symmetric contribution from var i to var j and j to i

    # for all variables, costs_per_value gives the unary costs obtained by aggregating all its neighbours (known)
    costs_per_value = torch.zeros((bs, nb_var, nb_value)).to(W.device)

    # On variables i
    indices_i = idx_pairs[:, :, 0]  # bs, nb_pairs
    indices_i = indices_i.unsqueeze(-1).expand(-1, -1, nb_value)
    costs_per_value.scatter_add_(1, indices_i, cost_per_neigh_j)
    # On variables j
    indices_j = idx_pairs[:, :, 1]  # bs, nb_pairs
    indices_j = indices_j.unsqueeze(-1).expand(-1, -1, nb_value)
    costs_per_value.scatter_add_(1, indices_j, cost_per_neigh_i)

    return costs_per_value


def calc_costs_scopes(W, y_true, var_idx, nb_neigh=0):
    """
    Cost functions of any arity: the unary costs of each variable given the others
    (y_true), from the cost functions W (bs, nb_terms, domain_size**arity) of scopes
    var_idx (bs, nb_terms, arity). nb_neigh cost functions of each sample are masked
    (if 0 < nb_neigh < 1, this fraction of them).
    Output is of shape (bs, nb_var, domain_size)
    """

    bs, nb_terms, term_size = W.shape
    nb_var = y_true.shape[-1]
    arity = var_idx.shape[-1]
    domain_size = round(term_size ** (1 / arity))

    batch_idx = torch.arange(bs, device=W.device).view(-1, 1)
    if 0 < nb_neigh < 1:
        nb_neigh = int(nb_terms * nb_neigh)
    else:
        nb_neigh = int(nb_neigh)
    if nb_neigh > 0:  # masking
        pba = torch.ones((bs, nb_terms)).to(W.device) / nb_terms
        idx_to_mask = pba.multinomial(num_samples=nb_neigh, replacement=False)
        W = W.clone()
        W[batch_idx, idx_to_mask] = 0

    true_values = y_true[batch_idx[:, :, None], var_idx]  # bs, nb_terms, arity
    W = W.reshape((bs, nb_terms) + (domain_size,) * arity)

    # for each scope and each of its variables i, the costs of i given the others
    term_idx = torch.arange(nb_terms, device=W.device).view(1, -1)
    costs_per_value = torch.zeros((bs, nb_var, domain_size), device=W.device)
    for i in range(arity):
        slicing = tuple(
            slice(None) if j == i else true_values[:, :, j] for j in range(arity)
        )
        costs = W[(batch_idx, term_idx) + slicing]  # bs, nb_terms, domain_size
        indices_i = var_idx[:, :, i].unsqueeze(-1).expand(-1, -1, domain_size)
        costs_per_value.scatter_add_(1, indices_i, costs)

    return costs_per_value


def EPLL_loss_scopes(
    all_CF,
    y_true,
    all_scopes,
    nb_neigh=0,
    T=1,
    val=False,
    domain_shift=0,
    var_weight=None,
):
    """
    E-PLL of cost functions of any arity, summed over all variables and samples.

    Input: - a dictionary all_CF of cost functions: the key is the arity, the value a
                cost tensor of shape (bs, nb_terms, domain_size**arity)
           - the true assignment y_true (tensor or array (bs, nb_var))
           - a dictionary all_scopes of the corresponding scopes, of shape
                (bs, nb_terms, arity)
           - nb_neigh, T, val, domain_shift: as EPLL_loss
           - var_weight, None or tensor (bs, nb_var, 1): the weight of each variable in
                the PLL, eg 0 for unobserved ones

    Output: the E-PLL, or with val=True the predicted values and the PLLs
    """

    if not torch.is_tensor(y_true):
        y_true = torch.tensor(np.array(y_true))
    device = next(iter(all_CF.values())).device
    y_true = y_true.to(device) - domain_shift
    bs, nb_var = y_true.shape

    if val:
        T, nb_neigh = 1, 0

    costs_per_value = 0
    for k in all_scopes:  # all arities (unary, binary, ternary, ...)
        costs_per_value = costs_per_value + calc_costs_scopes(
            all_CF[k], y_true, all_scopes[k].to(device), nb_neigh
        )

    if var_weight is not None:
        costs_per_value = costs_per_value * var_weight.to(device)
    PLLs = local_terms(costs_per_value, y_true, T)

    if val:
        _, pred = torch.min(costs_per_value, -1)
        return torch.stack([pred, PLLs])
    return torch.sum(PLLs)


def val_metrics(W, targets, pb, idx_pairs=None):
    """return the number of correctly predicted values and the value of -PLL"""

    best_acc = 0
    for target in targets:
        target = target - pb.domain_shift
        y_pred, PLL = EPLL_loss(W, target.reshape(1, -1), idx_pairs=idx_pairs, val=True)
        target_acc = torch.sum((target - y_pred) == 0)
        target_nPLL = -torch.sum(PLL)

        if target_acc >= best_acc:
            best_acc = target_acc
            nPLL = target_nPLL

    return (best_acc, nPLL)


class EPLLproblem(object):
    """
    Define a problem to be learnt with the E-PLL.
    This class should be inherited by any problem example.
    Init: - name of the problem (str)
          - cost_fn_size (int): the size of the domain of the variables
          - domain (list or None): the list of the values of the domain.
                If list of int, it is assumed to be a list of consecutive integer
                If None, domains will be [0, 1, ..., cost_fn_size]
          - unknown_val (int, default -1): value to indicate a variable is unkown
    """

    def __init__(self, name, cost_fn_size, domain=None, unknown_val=-1):

        self.name = name
        self.cost_fn_size = cost_fn_size
        if domain is None:
            self.domain = [i for i in range(cost_fn_size)]
        else:
            self.domain = domain
        if isinstance(self.domain[0], int):
            self.domain_shift = self.domain[0]
        else:
            self.domain_shift = 0
        self.unknown_val = unknown_val

        self.unary_terms = False
        self.imputation = False
        self.test_step = 1  # number of epochs between two full test runs
        self.default_k = 10  # E-PLL parameter to use when --k is not given
        self.default_lr = 0.01  # learning rate when --lr is not given
        self.default_reg = 1e-4  # L1 weight when --reg_term is not given
        self.default_path = "Data_raw/sudoku-hard/"  # data when --path_to_data is not given
        self.default_train_size = 1000  # when --train_size is not given
        self.default_valid_size = 32  # when --valid_size is not given
        self.hidden_size = None  # width of the neural net (None: the problem's default)
        self.workers = None  # toulbar2 processes solving in test (None: one per core)

    def dataloaders(self, path_to_data, train_size=1000, valid_size=64, batch_size=1):
        """
        Must return training and validation DataLoader
        the output of __get_item__() must be (data, target) with:
            - data a tensor or tuple of tensors, input of neural_net
            - target must be a tensor (type long) representing the target solution
                OR a couple (target, true_cost) giving the solution and its true cost (DFL setting)
        """

        raise NotImplementedError()

    def testloader(self, path_to_data):
        """Must return test DataLoader"""

        raise NotImplementedError()

    def neural_net(self):
        """
        Must define the neural network used in the task.
        It should output a single tensor of shape bs*nb_var*nb_var*cost_fn_size*cost_fn_size
        Or 2 tensors: the previous one and one with unary costs (shape bs*nb_var*cost_fn_size)
        """

        raise NotImplementedError()

    def loss(self, model, data, target, reg_term=0.0, nb_neigh=0):
        """
        Loss of one batch, as the E-PLL of the target solution plus an L1 penalty on the
        predicted costs. Problems whose supervision is not a target assignment (eg a label
        on the whole instance) should overload it.
        Input: the model, one batch (data, target), the L1 weight and the E-PLL parameter
        Output: the loss to backpropagate and the (detached) -PLL, for monitoring
        """

        if self.unary_terms:
            W, unary = model(data)
        else:
            W, unary = model(data), None
        L1 = torch.linalg.vector_norm(W, ord=1)  # L1 penalty on predicted cost
        # on the rule costs W only, not the unary ones (eg digits)

        if isinstance(target, list):
            target, _ = target
        if self.imputation:
            target = self._fill_missing(W, target, resolution=1)

        PLL = -EPLL_loss(
            W,
            target.to(W.device),
            idx_pairs=None,
            nb_neigh=nb_neigh,
            unary_costs=unary,
            domain_shift=self.domain_shift,
        )

        return PLL + reg_term * L1, PLL.detach()

    def validate(self, model, loader, device):
        """Validation metric to monitor, -PLL of the target solutions by default."""

        PLL_tot = 0.0
        for _, (data, target) in enumerate(loader):
            data = to_device(data, device)
            W = model(data)[0] if self.unary_terms else model(data)
            if isinstance(target, list):
                target, _ = target
            target = to_device(target.reshape(-1, W.shape[1]), device)
            _, PLL = val_metrics(W, target, self)
            PLL_tot += PLL.item()

        return PLL_tot

    def hardening(self, resolution=1):
        """The costs below this value are dropped in test: those below the solver
        resolution"""

        return 10 ** (-resolution)

    def hints(self, data):
        """The partial assignment given to the solver in test (unknown values are
        unknown_val), shape (bs, nb_var), or None: by default the first input (eg the
        Sudoku hints)"""

        return data[0].detach().cpu().reshape(data[0].shape[0], -1)

    def assess_solution(self, sol, target, data=None):
        """
        Given one solutions found and the target solution, must return
        a dict {'metric_name': metric}. data: the inputs of the instance, for problems
        whose solutions are not unique.
        Alternatively, the entire test function can be overloaded.
        """

        metrics = {"accuracy": 0.0, "solved": 0}
        nb_correct_var = np.sum(sol == target.flatten().item())
        nb_var = len(sol)
        metrics["accuracy"] = nb_correct_var / nb_var
        if nb_correct_var == nb_var:
            metrics["solved"] = 1

        return metrics

    def test(
        self, model, loader, device, quick=True, resolution=1, filename="", valid=False
    ):
        """
        Test function.
        Input: - the trained neural net model (nn.Module)
               - the test loader (torch DataLoader)
               - the device
               - whether to run a quick test, ie find only 0-cost solutions (Bool, default is True)
               - the solver resolution (int, default is 1)
               - a filename to save results (str)
               - valid (Bool, default is False) to run in validation mode (otherwise, test)
        """

        model.eval()
        metrics = {}
        thresh = nn.Threshold(self.hardening(resolution), 0)
        num_sample = len(loader)

        with torch.no_grad():
            L = []
            L_target = []
            for _, (data, target) in enumerate(loader):
                data = [d.to(device) for d in data]
                instance = self.hints(data)
                bs = data[0].shape[0]

                ### Prediction
                cfn = model(data)
                if len(cfn) == 2:
                    W, unary = cfn
                    unary = unary.detach().cpu()
                else:
                    W, unary = cfn, None
                nb_var = W.shape[1]
                W = W.view(bs, nb_var, nb_var, self.cost_fn_size**2)
                W = thresh(W)
                W = W.detach().cpu()

                L.append((W, unary, None, instance))
                L_target.append((target, [d.detach().cpu() for d in data]))

            L_sols = parallel_solve(
                L,
                self.workers,
                quick=quick,
                all_solutions=False,
                resolution=resolution,
                domain=self.domain,
                unknown_val=self.unknown_val,
            )

            for L_sol, (target, data) in zip(L_sols, L_target):
                for b, sol in enumerate(L_sol):
                    if sol is not None:
                        metric = self.assess_solution(
                            np.array(sol), target[b].numpy(), [d[b].numpy() for d in data]
                        )
                        if len(metrics) == 0:  # not init
                            metrics = metric
                        else:
                            for key in metrics.keys():
                                metrics[key] += metric[key]

        num_sample = len(loader.dataset)
        print("Test metrics: ", end="")
        if len(metrics.keys()) == 0:
            print("No instance solved")
        if filename != "":
            file = open("Results/" + filename + ".txt", "a")
            for key in metrics.keys():
                metrics[key] /= num_sample
                file.write(key + str(metrics[key]) + "\n")
                print(key, metrics[key])
            file.close()
        return metrics

    def _fill_missing(self, W, targets, top=999999, resolution=2, backtrack=500000):
        """
        Fill missing values in targets (indicated with 0) using the current W and the
        observed values. The unary costs are left out: a classifier that helps impute its
        own target can confirm its first guess, and training then collapses on one class.
        Will be used only if imputation = True
        """

        bs = W.shape[0]
        thresh = nn.Threshold(
            10 ** (-resolution), 0
        )  # MUCH faster but kills all negative W (fine with L1)

        W = thresh(W)
        nb_var = W.shape[1]
        W = W.view(bs, nb_var, nb_var, -1).detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()

        solutions = []
        for b in range(bs):
            Problem = make_CFN(W[b], top=top, resolution=resolution, domain=self.domain)
            target = targets[b]
            add_hints(
                Problem,
                target,
                self.cost_fn_size,
                top=top,
                domain=self.domain,
                unknown_val=self.unknown_val,
            )

            solved = Problem.Solve()
            if solved is not None:
                sol, _, _ = solved
                # ok = Sudoku(sol).check_sudoku()
            else:
                print("No solution found")
                sol = np.random.randint(0, self.cost_fn_size + 1, len(target))
                sol[target != 0] = target[target != 0]
            solutions.append(sol)

        solutions = torch.Tensor(np.array(solutions)).type(torch.LongTensor)
        return solutions
