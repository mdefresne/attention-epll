import numpy as np
import torch

from torch.utils.data import DataLoader, Dataset

from Scripts.neural_nets import SharedNet
from Scripts.EPLL import EPLLproblem, EPLL_loss_scopes
from Scripts.Solver import solve_scopes
from Scripts.utils import to_device


class ParityProblem(EPLLproblem):
    """The Parity problem: predict the parity of a binary word, given its observed
    bits, with hidden state variables between them (as in SATNet). The words are
    synthetic (lengths 2 to 50), so no data file is needed. Each word is one batch
    (batch_size must be 1): the cost functions of any arity (here ternary plus unary)
    are scored with the E-PLL of the scopes, and the target is imputed by solving the
    predicted CFN. Training stops once every validation parity is correct (the
    'solved' metric is 1 when the validation accuracy is 1)."""

    def __init__(self):

        super().__init__(
            name="parity",
            cost_fn_size=2,
            domain=[0, 1],
            unknown_val=-1,
        )
        self.unary_terms = True
        self.test_step = 1  # test the validation set every epoch
        self.arity = 3  # CF order: ternary cost functions, plus unary ones
        self.train_length = 50  # longest word seen in training and validation
        self.test_length = 100  # longest word of the out-of-distribution test
        self.ood_loader = None  # set by testloader, evaluated in the final test
        self.step = 0  # optimizer steps since the start, to derive the epoch
        # the lr and regularization of parity.py (L1 on the unary costs only)
        self.default_lr = 0.0005
        self.default_reg = 1e-4
        self.default_k = 0.1  # E-PLL masks a fraction of the cost functions
        self.default_path = ""  # synthetic data: no file is read
        self.default_train_size = 800
        self.default_valid_size = 200

    def dataloaders(self, path_to_data, train_size=800, valid_size=200, batch_size=1):
        """The validation words are the first valid_size training ones (same seed),
        as in parity.py"""

        train_set = ParityDataset(size=train_size, max_length=self.train_length, seed=0)
        valid_set = ParityDataset(size=valid_size, max_length=self.train_length, seed=0)

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(valid_set, batch_size=1, shuffle=False)

        self.nb_batches = len(train_loader)
        self.step = 0
        return train_loader, val_loader

    def testloader(self, path_to_data):
        """In-distribution test words (lengths up to train_length + 1); the
        out-of-distribution ones (longer words) are kept for the final test"""

        self.ood_loader = DataLoader(
            ParityDataset(
                size=2000,
                max_length=self.test_length,
                min_length=self.train_length + 1,
                seed=1,
            ),
            batch_size=1,
            shuffle=False,
        )
        test_set_id = ParityDataset(
            size=2000, max_length=self.train_length + 1, seed=1
        )
        return DataLoader(test_set_id, batch_size=1, shuffle=False)

    def neural_net(self):
        """SharedNet predicts one coefficient in (0, 1) per ternary scope (set to 1
        in eval mode above 0.1), times a shared cost table, plus unary costs"""

        return SharedNet(
            self.cost_fn_size,
            arity=self.arity,
            ft_size=2,
            h=1,
            T=1,
            unary=True,
            hard_coef=True,
        )

    def loss(self, model, data, target, reg_term=0.0, nb_neigh=0.1):

        self.step += 1
        epoch = (self.step - 1) // self.nb_batches  # 0-based epoch

        init_assign, _, ternary_idx = data
        nb_var = init_assign.shape[1]
        length = (init_assign != -1).sum()

        all_scopes = {str(self.arity): ternary_idx}
        all_CF = {}
        ternary_CF, unary_CF = model(data)
        all_CF[str(self.arity)] = ternary_CF

        ## Imputation: fill the hidden state variables by solving the predicted CFN
        y_true = solve_scopes(all_CF, all_scopes, target, quick=False, unknown_val=-1)

        # the PLL of the observed variables only for the first 20 epochs, then of all
        var_weight = (target != -1).unsqueeze(-1) if epoch < 20 else None

        unary_idx = torch.arange(nb_var).view(1, -1, 1)
        all_CF["1"] = unary_CF
        all_scopes["1"] = unary_idx

        PLL = -EPLL_loss_scopes(
            all_CF, y_true, all_scopes, nb_neigh, var_weight=var_weight
        )
        L1 = reg_term * torch.linalg.vector_norm(unary_CF, ord=1) / nb_var

        return PLL / length + L1, PLL.detach()

    def validate(self, model, loader, device):
        """The parity accuracy on the validation set, as the validation metric"""

        return self.parity_accuracy(model, loader, device)

    def parity_accuracy(self, model, loader, device):
        """Fraction of the words whose solved last variable is the right parity"""

        model.eval()
        acc = 0
        with torch.no_grad():
            for _, (data, target) in enumerate(loader):
                data = to_device(data, device)
                init_assign, _, ternary_idx = data

                ternary_CF, unary_CF = model(data)
                all_scopes = {
                    str(self.arity): ternary_idx,
                    "1": torch.arange(init_assign.shape[1]).view(1, -1, 1),
                }
                all_CF = {str(self.arity): ternary_CF, "1": unary_CF}

                pred = solve_scopes(
                    all_CF, all_scopes, init_assign, quick=False, unknown_val=-1
                )
                acc += int(pred[0][-1] == target[0][-1])

        return acc / len(loader)

    def test(
        self, model, loader, device, quick=True, resolution=1, filename="", valid=False
    ):
        """Parity accuracy, and solved 1 once every parity is correct. The final test
        (not valid) also evaluates the out-of-distribution words."""

        # main.py tests every epoch while parity.py only validates between epochs:
        # keep the training RNG stream intact so both runs see the same sequence
        rng_state = torch.get_rng_state()
        np_state = np.random.get_state()

        acc = self.parity_accuracy(model, loader, device)
        metrics = {"accuracy": acc, "solved": float(acc == 1.0)}

        if not valid and self.ood_loader is not None:
            metrics["accuracy_ood"] = self.parity_accuracy(
                model, self.ood_loader, device
            )

        torch.set_rng_state(rng_state)
        np.random.set_state(np_state)

        print("Test metrics: ", end="")
        if filename != "":
            file = open("Results/" + filename + ".txt", "a")
            for key in metrics.keys():
                file.write(key + str(metrics[key]) + "\n")
                print(key, metrics[key])
            file.close()
        return metrics


class ParityDataset(Dataset):
    """Dataset for the Parity problem."""

    def __init__(self, size=200, max_length=10, min_length=2, seed=0):
        # In satnet, 2 datasets of length 20 and 40. No generalization to any length

        self.dataset = []
        np.random.seed(seed)
        for i in range(size):
            length = min_length + i % (max_length - min_length + 1)
            word = np.random.randint(0, 2, length)
            label = int(np.sum(word) % 2 == 1)
            self.dataset.append((word, label))

        self.missing_val = -1

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        init_assign, parity_label = self.dataset[idx]
        n = len(init_assign)
        # add latent state variables Q (unobserved)
        init_assign = torch.cat((torch.tensor(init_assign), -1 * torch.ones(n + 1)))
        init_assign = init_assign.to(torch.long)
        target = torch.cat((init_assign[:-1], torch.tensor(parity_label).view(1)))

        # NN_input : is it observed or state var + which one (2 crd)
        X_var = torch.cat(
            (torch.zeros(n, 1), torch.linspace(0.0, 1.0, steps=n).unsqueeze(1)), dim=1
        )
        Q_var = torch.cat(
            (torch.ones(n + 1, 1), torch.linspace(0.0, 1.0, steps=n + 1).unsqueeze(1)),
            dim=1,
        )
        NN_input = torch.cat((X_var, Q_var), dim=0)  # shape n_var * n_ft

        # idx of all candidate CF
        ternary_idx = torch.zeros((n, 3)).type(torch.long)
        for i in range(n):
            ternary_idx[i] = torch.tensor([i, n + i, n + i + 1])

        return (init_assign, NN_input, ternary_idx), target