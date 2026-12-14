import glob
import torch
import numpy as np
import pandas as pd
import pickle

from torch.utils.data import DataLoader, Dataset

from Scripts.neural_nets import ResNet, AttentionNet
from Scripts.EPLL import EPLLproblem, EPLL_loss, log1mexp
from Scripts.Solver import solve


class SudokuProblem(EPLLproblem):
    """The symbolic Sudoku problem with unique or many solutions. With noise > 0, this
    fraction of the training solutions is replaced by incorrect grids (see
    incorrect_grids). With negatives > 0, this fraction of incorrect grids is instead
    added, labelled as such, with the bounded loss -log(1 - PLL). The validation grids
    are hard ones (17 hints), as the test grids."""

    def __init__(self, one_of_many, attention=False, noise=0.0, negatives=0.0):

        cost_fn_size = 9
        domain = [i for i in range(1, cost_fn_size + 1)]
        super().__init__(
            name="sudoku",
            cost_fn_size=cost_fn_size,
            domain=domain,
            unknown_val=0,
        )
        self.one_of_many = one_of_many
        self.attention = attention
        if attention:  # the shared cost table needs a smaller step and no L1
            self.default_lr, self.default_reg = 0.001, 0.0
        self.noise = noise
        self.negatives = negatives

    def dataloaders(self, path_to_data, train_size=1000, valid_size=64, batch_size=1):

        if self.one_of_many:
            train_set = OneOfManyDataset(path_to_data, valid=False, size=train_size)
            valid_set = OneOfManyDataset(path_to_data, valid=True, size=valid_size)

        else:
            train_set = SudokuDataset(path_to_data, phase="train", size=train_size)
            valid_set = SudokuDataset(path_to_data, phase="valid", size=valid_size, hard=True)
            if self.noise > 0:
                rng = np.random.default_rng(0)  # the same noisy grids in every run
                nb_noisy = round(self.noise * len(train_set))
                noisy = rng.choice(len(train_set), nb_noisy, replace=False)
                wrong = incorrect_grids()
                for i, j in zip(noisy, rng.choice(len(wrong), nb_noisy, replace=False)):
                    train_set.Y[i] = wrong[j]
            if self.negatives > 0:  # labelled incorrect grids (no hints), the same ones
                rng = np.random.default_rng(1)  # in every run
                wrong = incorrect_grids()
                nb_neg = round(self.negatives * len(train_set))
                train_set.label = [1] * len(train_set) + [0] * nb_neg
                for j in rng.choice(len(wrong), nb_neg, replace=False):
                    train_set.X.append([0] * len(wrong[j]))
                    train_set.Y.append(wrong[j])

        assert train_set.grid_size == self.cost_fn_size
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(valid_set, batch_size=1, shuffle=True)

        return train_loader, val_loader

    def testloader(self, path_to_data):
        """Hard test grids"""

        if self.one_of_many:
            file = open(path_to_data + "sudoku_9_test_e_big_amb.pkl", "rb")
            many_data_test = pickle.load(file)
            file.close()
            return many_data_test

        else:
            hard_test_set = SudokuDataset(path_to_data, phase="test", hard=True)
            return DataLoader(hard_test_set, batch_size=1, shuffle=False)

    def neural_net(self):

        if self.attention:
            return AttentionNet(
                self.cost_fn_size,
                hidden_size=self.hidden_size or 128,
                nblocks=1,
                return_full_W=True,
            )
        return ResNet(self.cost_fn_size, hidden_size=self.hidden_size or 64, nblocks=2)

    def loss(self, model, data, target, reg_term=0.0, nb_neigh=0):
        """With labelled negatives, the E-PLL of the correct grids plus, for each incorrect
        one, the bounded -log(1 - PLL)"""

        if not isinstance(target, list):  # correct grids only
            return EPLLproblem.loss(self, model, data, target, reg_term, nb_neigh)

        target, label = target
        W = model(data)
        target, correct = target.to(W.device), label.to(W.device) == 1

        fit = torch.zeros((), device=W.device)
        if correct.any():
            fit = fit - EPLL_loss(
                W[correct],
                target[correct],
                nb_neigh=nb_neigh,
                domain_shift=self.domain_shift,
            )
        for b in torch.nonzero(~correct).flatten().tolist():  # one bounded term per grid
            PLL = EPLL_loss(
                W[b : b + 1], target[b : b + 1], nb_neigh=nb_neigh,
                domain_shift=self.domain_shift,
            )
            fit = fit - log1mexp(-PLL)
        L1 = torch.linalg.vector_norm(W, ord=1)

        return fit + reg_term * L1, fit.detach()

    def assess_solution(self, sol, targets, data=None):
        # data (the inputs of the instance) is unused: the target solution is enough

        metrics = {"accuracy": 0.0, "solved": 0}
        nb_var = len(sol)
        if self.one_of_many:
            best_acc = 0
            for target in targets.squeeze():
                target_acc = np.sum(sol == target) / nb_var
                best_acc = max(best_acc, target_acc)
            metrics["accuracy"] = best_acc
            if best_acc == 1:
                metrics["solved"] = 1

        else:
            nb_correct_box = np.sum(sol == targets)
            metrics["accuracy"] = nb_correct_box.item() / nb_var
            if nb_correct_box == nb_var:
                metrics["solved"] = 1

        return metrics

    def test(
        self, model, loader, device, quick=True, resolution=1, filename="", valid=False
    ):

        if self.one_of_many and not valid:
            return None, test_1oM(model, loader, device, resolution, filename)

        else:
            return EPLLproblem.test(
                self, model, loader, device, quick, resolution, filename, valid
            )


class SudokuDataset(Dataset):
    """Dataset for the Sudoku problem."""

    def __init__(self, path_to_data, phase="train", size=None, hard=False):

        self.phase = phase
        fname = self.phase + ".csv"
        dataset = pd.read_csv(path_to_data + fname, names=["x", "y"], dtype="str")
        self.grid_size = int(len(dataset["x"][0]) ** 0.5)
        if hard:  # only the grids with 17 hints (then the first size ones)
            dataset = dataset[dataset["x"].apply(lambda x: len(x) - x.count("0") == 17)]
        if isinstance(size, int):
            dataset = dataset[:size]

        self.X = self._list_from_dataframe(dataset["x"]).tolist()
        self.Y = self._list_from_dataframe(dataset["y"]).tolist()
        self.label = None  # 1 for a correct grid, 0 for an incorrect one (if labelled)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):

        data = torch.Tensor(self.X[idx])
        NN_input = get_NN_input(self.grid_size)
        data = data.reshape(1, -1)
        target = torch.Tensor(np.array(self.Y[idx])).type(torch.LongTensor)

        if self.label is not None:
            return (data, NN_input), [target, self.label[idx]]
        return (data, NN_input), target

    def _list_from_dataframe(self, df):
        return df.apply(lambda X: [int(x) for x in X])


def incorrect_grids(path="Data_raw/ViSudo-PC/mnist_9x9/"):
    """The distinct incorrect 9x9 grids of ViSudo-PC (correct grids corrupted by replacing
    or swapping digits), from all its splits, sorted. Its digits 0-8 become 1-9."""

    grids = set()
    for f in glob.glob(path + "**/*_cell_labels.txt", recursive=True):
        cells = np.loadtxt(f, dtype=str, ndmin=2)
        labels = np.loadtxt(f.replace("cell_labels", "puzzle_labels"), ndmin=2)
        for c, label in zip(cells, labels):
            if label[0] == 0:  # one-hot [correct, incorrect]
                grids.add(tuple(int(x.rsplit("_", 1)[1]) + 1 for x in c))
    assert grids, "the ViSudo-PC 9x9 data is needed, see download_data.sh"

    return [list(g) for g in sorted(grids)]


def get_NN_input(grid_size):
    """
    Returns the input used by the neural network [row_j, col_j]
    """
    r = torch.linspace(0.0, 1.0, steps=grid_size)
    return torch.cartesian_prod(r, r)


class OneOfManyDataset(Dataset):
    """Dataset for the one-of-many Sudoku problem."""

    def __init__(self, path_to_data, valid=False, size=1000):

        self.valid = valid

        fname = "sudoku_9_dev_e.pkl" if valid else "sudoku_9_train_e.pkl"
        file = open(path_to_data + fname, "rb")
        self.many_data = pickle.load(file)
        file.close()
        self.many_data = self.many_data[:size]
        # list of dict {query, target_set}. Query is 1 array, traget_set is a list of arrays
        self.grid_size = int(len(self.many_data[0]["query"]) ** 0.5)

    def __len__(self):
        return len(self.many_data)

    def __getitem__(self, idx):

        dico = self.many_data[idx]
        data = torch.Tensor(dico["query"])
        NN_input = get_NN_input(self.grid_size)
        data = data.reshape(1, -1)
        targets = dico["target_set"]

        if self.valid:  # return all valid solutions
            target = torch.Tensor(np.array(targets)).type(torch.LongTensor)
        else:  # sample 5 of the solutions (thus, incomplete info)
            sol_idx = np.random.randint(0, min(5, len(targets)))
            target = torch.Tensor(targets[sol_idx]).type(torch.LongTensor)

        return (data, NN_input), target


def test_1oM(model, many_data_test, device, resolution=1, filename=None):
    nb_var = model.grid_size**2
    bs = 1
    L = []
    model.eval()
    with torch.no_grad():
        for dico in many_data_test[:256]:
            data = torch.Tensor(dico["query"])
            targets = dico["target_set"]

            NN_input = get_NN_input(model.grid_size).unsqueeze(0).to(device)
            W = model(NN_input)
            bs = W.shape[0]
            W = W.view(bs, nb_var, nb_var, -1)
            W = (W > 1) * 99999  # thresholding

            L_sol = solve(
                W,
                unary=None,
                instance=data.reshape(bs, nb_var),
                quick=False,
                all_solutions=True,
                domain=range(1, model.grid_size + 1),
                resolution=resolution,
                top=999999,
            )

            correct_sol = 0
            for b in range(len(L_sol)):
                if np.any(np.all(np.array(L_sol[b]) == targets, axis=1)):
                    correct_sol += 1
            L.append(correct_sol / len(targets))

    print(
        f"In average, {np.mean(L) * 100}% of the feasible solutions are predicted per test instance."
    )
    if filename:
        file = open("Results/" + filename + ".txt", "a")
        file.write(
            f"\nIn average, {np.mean(L) * 100}% of the feasible solutions are predicted per test instance."
        )
        file.close()
    return np.mean(L)
