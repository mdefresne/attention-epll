import torch
import numpy as np
import pickle

from torch.utils.data import Dataset, DataLoader

from Scripts.neural_nets import AttentionNet, ResNet
from Scripts.EPLL import EPLLproblem


class FutoshikiDataset(Dataset):
    """Dataset for the Futoshiki problem."""

    def __init__(self, path_to_data, phase="train", size=None):

        with open(path_to_data + "futoshi.pkl", "rb") as f:
            data = pickle.load(f)
            grid_dim, empty_grids, full_grids = data

        self.grid_size = grid_dim[1]  # assume squared grids, all same shape
        self.size = 100 if size is None else size
        self.phase = phase

        if self.phase == "valid":
            start = 10000
        elif self.phase == "test":
            start = 15000
        else:  # train
            start = 0

        stop = start + self.size
        self.X = empty_grids[start:stop]
        self.Y = full_grids[start:stop]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):

        data = torch.Tensor(self.X[idx])  # only inequalities, no hints given
        # coordinates of each variable, normalized (shape 81*2)
        NN_input = self.get_NN_input()
        data = data.flatten()
        target = torch.Tensor(np.array(self.Y[idx])).type(torch.LongTensor).flatten()

        return (data, NN_input), target

    def _list_from_dataframe(self, df):
        return df.apply(lambda X: [int(x) for x in X])

    def get_NN_input(self):
        """
        Returns the input used by the neural network [row_j, col_j]
        """
        r = torch.linspace(0.0, 1.0, steps=self.grid_size)
        return torch.cartesian_prod(r, r)


class FutoshikiProblem(EPLLproblem):
    """The Futoshiki problem (5x5 grids, no hints, inequalities between adjacent cells).
    Solutions are not unique: a grid is solved if it satisfies the rules."""

    def __init__(self, attention=False):

        name = "futo"
        self.cost_fn_size = 5  # size of the domains of the variable
        domain = [
            i for i in range(1, self.cost_fn_size + 1)
        ]  # variables take value between 1 and 9
        unknown_val = 0

        super().__init__(  # inherit the EPLLproblem class
            name=name,
            cost_fn_size=self.cost_fn_size,
            domain=domain,
            unknown_val=unknown_val,
        )
        self.attention = attention
        self.default_path = "Data_raw/futoshiki/"
        # as ../emmental_pll (dense) and run_attention.py (attention), without L1
        self.default_lr = 0.005 if attention else 0.001
        self.default_reg = 0.0

    def dataloaders(self, path_to_data, train_size=1000, valid_size=64, batch_size=1):

        train_set = FutoshikiDataset(path_to_data, phase="train", size=train_size)
        valid_set = FutoshikiDataset(path_to_data, phase="valid", size=valid_size)

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(valid_set, batch_size=1, shuffle=True)

        return train_loader, val_loader

    def testloader(self, path_to_data, test_size=100):

        test_set = FutoshikiDataset(path_to_data, phase="test", size=test_size)
        return DataLoader(test_set, batch_size=1, shuffle=False)

    def neural_net(self):
        """Both read the coordinates of the 2 cells and the inequality between them"""

        if self.attention:
            return AttentionNet(
                self.cost_fn_size,
                hidden_size=64,
                nblocks=2,
                unary_ft_size=2,
                pair_ft_size=1,
                h=2,  # one head for !=, one for > (< is > on the reversed pair)
                return_full_W=True,
                all_pairs=True,
            )
        return ResNet(self.cost_fn_size, hidden_size=128, nblocks=2, pair_ft_size=1)

    def hints(self, data):
        """No hints: the first input holds the inequalities"""

        return None

    def assess_solution(self, sol, target, data=None):
        """
        Define the metrics to evaluate the predicted solution sol vs the target.
        Accuracy is the % of cells equal to the target (solutions are not unique).
        Solved indicates whether the grid satisfies the rules of the instance data.
        """

        metrics = {"accuracy": 0.0, "solved": 0}
        nb_var = len(sol)

        nb_correct_box = np.sum(sol == target.flatten())
        metrics["accuracy"] = nb_correct_box.item() / nb_var
        if self.check_validity(data[0], sol):
            metrics["solved"] = 1

        return metrics

    def check_validity(self, instance, solution):

        domain_size = self.cost_fn_size
        solution = solution.reshape(domain_size, domain_size)
        ine = instance.reshape(domain_size, domain_size, domain_size, domain_size)

        for i in range(domain_size):
            if np.unique(solution[i]).shape[0] != domain_size:
                return False
            if np.unique(solution[:, i].flatten()).shape[0] != domain_size:
                return False
            for j in range(domain_size):
                for u in [i + 1, i, i - 1]:
                    for v in [j + 1, j, j - 1]:
                        if (
                            u < 0
                            or v < 0
                            or u >= domain_size
                            or v >= domain_size
                            or (u != i and v != j)
                        ):
                            continue
                        if ine[i, j, u, v] == 1 and solution[i, j] < solution[u, v]:
                            return False
                        if ine[i, j, u, v] == -1 and solution[i, j] > solution[u, v]:
                            return False

        return True
