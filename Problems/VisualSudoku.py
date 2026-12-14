# -*- coding: utf-8 -*-

import zlib

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision

from Scripts.neural_nets import AttentionNet, DigitConv, ResNet
from Scripts.EPLL import EPLLproblem
from Problems.SudokuProblem import SudokuDataset, get_NN_input
from Scripts.Solver import make_CFN, add_hints


class VisualSudoku(EPLLproblem):
    """Sudoku with hints given as MNIST images. With attention, the rules are a cost table
    shared by all pairs of cells, weighted per pair (AttentionNet), instead of a cost table
    per pair (ResNet)."""

    def __init__(self, grounding, attention=False):

        self.grid_size = 9
        domain = [i for i in range(1, self.grid_size + 1)]
        super().__init__(
            name="visual_sudoku",
            cost_fn_size=self.grid_size,
            domain=domain,
            unknown_val=0,
        )
        self.unary_terms = True
        self.imputation = grounding
        self.attention = attention
        if attention:  # the shared cost table needs a smaller step and no L1
            self.default_lr, self.default_reg = 0.001, 0.0

    def dataloaders(
        self, path_to_data, train_size=1000, valid_size=64, batch_size=1, epoch=0
    ):

        if epoch == 0 or epoch > 5:
            max_hints = None
        else:
            N_hints = [17, 20, 25, 30, 35]
            max_hints = N_hints[epoch - 1]

        train_set = VisualSudokuDataset(
            path_to_data,
            phase="train",
            size=train_size,
            max_hints=max_hints,
            grounding=self.imputation,
        )
        valid_set = VisualSudokuDataset(
            path_to_data,
            phase="valid",
            size=valid_size,
            max_hints=max_hints,
            grounding=self.imputation,
        )

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(valid_set, batch_size=1, shuffle=False)

        return train_loader, val_loader

    def testloader(self, path_to_data, test_size=100):
        """The first test_size hard test grids (17 hints)"""

        test_set = VisualSudokuDataset(
            path_to_data, phase="test", size=None, max_hints=17
        )
        test_set.X, test_set.Y = test_set.X[:test_size], test_set.Y[:test_size]
        test_loader = DataLoader(test_set, batch_size=1, shuffle=False)

        return test_loader

    def neural_net(self):

        return VisualNet(
            self.cost_fn_size, hidden_size=64, nblocks=2, attention=self.attention
        )

    def test(
        self, model, loader, device, quick=True, resolution=1, filename="", valid=False
    ):

        """Solve each grid in two stages (see _decode): only the first one if quick."""

        mnist_loader = DataLoader(loader.dataset.mnist_set, batch_size=1, shuffle=True)
        permutation = model.permute if self.imputation else None
        self._test_mnist(model.LeNet, mnist_loader, device, permutation)

        model.eval()
        thresh = nn.Threshold(self.hardening(resolution), 0)
        metrics = {"accuracy": 0.0, "solved": 0}
        with torch.no_grad():
            for data, target in loader:
                data = [d.to(device) for d in data]
                W, unary = model(data)
                W = thresh(W)[0].detach().cpu().numpy().astype(np.float64)
                unary = unary[0].detach().cpu().numpy().astype(np.float64)
                unary -= unary.min(axis=1, keepdims=True)
                hints = data[0][0].cpu().numpy()
                reading = np.where(hints != 0, unary.argmin(axis=1) + 1, 0)

                sol = self._decode(W, unary, reading, quick, resolution)
                if sol is not None:
                    metric = self.assess_solution(np.array(sol), target[0].numpy())
                    for key in metrics:
                        metrics[key] += metric[key]

        print("Test metrics: ", end="")
        file = open("Results/" + filename + ".txt", "a") if filename else None
        for key in metrics:
            metrics[key] /= len(loader.dataset)
            print(key, metrics[key])
            if file:
                file.write(key + str(metrics[key]) + "\n")
        if file:
            file.close()
        return metrics

    def _decode(self, W, unary, reading, quick, resolution=1, backtrack=100000):
        """
        Most likely grid under the rules W (nb_var, nb_var, d, d) and the digit costs unary
        (nb_var, d), in two stages:
          1. the hints fixed to their reading (the most likely digits) and a solution
             breaking no rule searched for (as for symbolic Sudoku, fast)
          2. unless quick, the joint problem, where the hints only appear through the digit
             costs, with the cost of stage 1 as initial upper bound: only a better
             solution, ie one correcting a misreading, replaces it. Without this bound,
             toulbar2 returns poor solutions within its backtrack limit.
        Returns the grid (values of the domain), or None.
        """

        nb_var = W.shape[0]
        W = W.reshape(nb_var, nb_var, -1)
        top = 999999
        try:
            Problem = make_CFN(
                W, top=top, resolution=resolution, backtrack=backtrack, domain=self.domain
            )
            add_hints(Problem, reading, self.cost_fn_size, top, self.domain, 0)
            Problem.UpdateUB(10 ** (-resolution))
            first = Problem.Solve()
        except Exception:  # no solution breaking no rule (Contradiction)
            first = None
        first = None if first is None else np.array(first[0])
        if quick:
            return first

        ub = top
        if first is not None:
            v = first - self.domain_shift
            i, j = np.triu_indices(nb_var, 1)
            W4 = W.reshape(nb_var, nb_var, self.cost_fn_size, self.cost_fn_size)
            cost = W4[i, j, v[i], v[j]].sum() + unary[np.arange(nb_var), v].sum()
            ub = cost + 10 ** (-resolution)
        try:
            Problem = make_CFN(
                W,
                unary=unary,
                top=ub,
                resolution=resolution,
                backtrack=backtrack,
                domain=self.domain,
            )
            best = Problem.Solve()
        except Exception:
            best = None

        return first if best is None else np.array(best[0])

    def _test_mnist(self, network, test_loader, device, permutation, topk=1):
        network.eval()
        correct, nb_non0 = [0] * topk, 0
        with torch.no_grad():
            for data, target in test_loader:
                data = data.to(device)
                target = target.to(device)
                output = network(data)[:, : self.grid_size].contiguous()
                if permutation is not None:
                    output = permutation(output)
                output = nn.functional.softmax(output, dim=1)
                pred = output.data.sort(descending=True)[1] + 1
                if target.item() != 0:
                    for k in range(1, topk + 1):
                        correct[k - 1] += target in pred[:, :k]
                    nb_non0 += 1

            print("MNIST test set Accuracy:")
            for k in range(1, topk + 1):
                print(
                    "Top-{}: {}/{} ({:.1f}%)\n".format(
                        k, correct[k - 1], nb_non0, 100.0 * correct[k - 1] / nb_non0
                    )
                )
        return 100.0 * correct[0] / nb_non0

    def assess_solution(self, sol, target):

        metrics = {"accuracy": 0.0, "solved": 0}
        acc = np.sum(target == sol) / len(target)
        metrics["accuracy"] += acc
        metrics["solved"] += acc == 1
        # metrics["corrected"] += acc == 1 and (acc_mnist < 1)

        return metrics


class VisualSudokuDataset(Dataset):
    """
    Dataset for the Visual Sudoku problem.
    Items (data, target) are:
        - data (input to neural net):
            - the sudoku (tensor of dim 1 with 0 for cells to be completed)
            - the input grid (tensor with all pairs of cells)
            - the MNIST images
        - target: the filled Sudoku (list)
    """

    def __init__(
        self,
        path_to_data,
        phase="train",
        size=None,
        n_hints=None,
        max_hints=None,
        grounding=True,
    ):

        self.grounding = grounding
        # Loading data: 3x3 sudoku
        dataset = pd.read_csv(path_to_data + phase + ".csv", names=["x", "y"], dtype='str')
        dataset = dataset[:size]
        self.grid_size = np.sqrt(len(dataset['x'][0])).astype(int)

        ### MNIST
        self.train = True if phase == "train" else False
        self.mnist_set = self._get_mnist_set(path_to_data, train=self.train)

        ### Table of the indices of each digit by type
        # img_table[label, idx] contains the idx-th data with label label
        self.img_table = -np.ones((10, 10000, 1))
        for idx, (img, label) in enumerate(self.mnist_set):
            self.img_table[label, np.argmin(self.img_table[label] != -1)] = idx

        self.label_len = np.argmin(
            self.img_table != -1, axis=1
        ).flatten()  # number of ex of each digit

        X = SudokuDataset._list_from_dataframe(
            self, dataset["x"].reset_index(drop=True)
        )
        Y = SudokuDataset._list_from_dataframe(
            self, dataset["y"].reset_index(drop=True)
        )
        if (n_hints is None) and (max_hints is None):
            self.X, self.Y = torch.LongTensor(X), torch.LongTensor(Y)
        else:  # restrict grids to grids with n_hints or below max_hints
            self.X, self.Y = self._select_grids_based_on_hints(
                X, Y, size, n_hints, max_hints
            )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):

        data = self.X[idx]
        NN_input = get_NN_input(self.grid_size)
        target = self.Y[idx]

        # getting the corresponding MNIST image
        X_mnist = []
        for cell_idx, c in enumerate(data):
            c = int(c.item())
            if c != 0:
                img_idx = zlib.crc32(f"{c}-{cell_idx}-{idx}".encode()) % self.label_len[c]
                x, _ = self.mnist_set[int(self.img_table[c, img_idx].squeeze())]  # y=c
                X_mnist.append(x)

        X_mnist = torch.stack(X_mnist)

        # Mask the hints for training
        if self.train and self.grounding:
            target[torch.where(data != 0)] = 0

        return (data, NN_input, X_mnist), target

    def _get_mnist_set(self, path_to_data, train=True):

        mnist_set = torchvision.datasets.MNIST(
            path_to_data,
            train=train,
            download=True,
            transform=torchvision.transforms.Compose(
                [
                    torchvision.transforms.Resize((32, 32)),
                    torchvision.transforms.ToTensor(),
                    torchvision.transforms.Normalize((0.1307,), (0.3081,)),
                ]
            ),
        )

        return mnist_set

    def _select_grids_based_on_hints(
        self, X, Y, size=None, n_hints=None, max_hints=None
    ):

        L_x, L_y = [], []
        for i, x in enumerate(X):
            x = np.array(x)
            n = np.sum(x != 0)
            if n_hints is not None:
                cond = n == n_hints
            if max_hints is not None:
                cond = n <= max_hints
            if size is not None:
                cond = cond and (len(L_x) < size)
            if cond:
                L_x.append(torch.LongTensor(x))
                L_y.append(torch.LongTensor(np.array(Y[i])))

        return torch.stack(L_x), torch.stack(L_y)


class VisualNet(nn.Module):
    def __init__(self, grid_size, hidden_size, nblocks, attention=False):
        """Neural net for VisualSudoku: a digit classifier for the hints and a rule
        network, the ResNet or, with attention, AttentionNet."""
        super(VisualNet, self).__init__()

        self.n_class = grid_size
        self.LeNet = DigitConv()

        if attention:  # as in SudokuProblem
            self.resnet = AttentionNet(
                grid_size, hidden_size=32, nblocks=1, return_full_W=True
            )
        else:
            self.resnet = ResNet(
                grid_size, hidden_size=hidden_size, nblocks=nblocks, feature_size=2
            )

        self.permute = nn.Linear(grid_size, grid_size, bias=False)
        nn.init.normal_(self.permute.weight, mean=1, std=0)

    def forward(self, data):

        ### recognition of hints
        data, NN_input, X_mnist = data
        hints_idx = (data > 0).squeeze()
        bs, nb_var = data.shape[0], data.shape[1]
        hints_pba = torch.zeros((bs, nb_var, self.n_class), device=data.device)
        digit_pred = self.LeNet(X_mnist[0])
        hints_pba[:, hints_idx] = digit_pred[:, : self.n_class].contiguous()

        ### rule prediction
        hints_pba = self.permute(hints_pba)
        W = self.resnet((data, NN_input))

        return W, -hints_pba
