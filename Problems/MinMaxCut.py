import torch
import numpy as np
import json
import torch.nn as nn
import os

from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image, ImageReadMode

from Scripts.neural_nets import DigitConv
from Scripts.EPLL import EPLLproblem
from Scripts.Solver import make_CFN
from Scripts.utils import to_device


class MinMaxCut(EPLLproblem):
    """The symbolic Sudoku problem with unique or many solutions"""

    def __init__(self, pb_name, path_to_graph):
        """
        Init: pb_name is 'mincut' or 'maxcut'
              n_domain is the size of domains (default is 2 for Boolean variables)
        """

        self.pb_name = pb_name
        assert self.pb_name in ["mincut", "maxcut"]
        self.cost_fn_size = 2
        with open(path_to_graph, "r") as f:
            self.graph = json.load(f, parse_float=np.float32)
        super().__init__(
            name=self.pb_name,
            cost_fn_size=self.cost_fn_size,
        )

    def dataloaders(self, path_to_data, train_size=100, valid_size=50, batch_size=1):

        dataset = GraphBridgeDataset(
            path_to_data,
            self,
            n_sample=train_size,
            augment=True,
        )
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        valset = GraphBridgeDataset(path_to_data, self, n_sample=valid_size)
        val_loader = DataLoader(valset, batch_size=1, shuffle=False)

        return train_loader, val_loader

    def testloader(self, path_to_data):
        """Hard test grids"""

        testset = GraphBridgeDataset(path_to_data, self, n_sample=50)
        testloader = DataLoader(testset, batch_size=1, shuffle=False)

        return testloader

    def neural_net(self):

        return BridgeNet(n_output=1, pb=self.pb_name, n_domain=self.cost_fn_size)

    def test(
        self, model, loader, device, quick=True, resolution=1, filename="", valid=False
    ):
        reg = self._regret(loader, model, device, resolution)
        print("Regret: ", reg)

        return {"Regret": reg}

    def _def_W(self, instance_capacities, graph):
        """Given capacities, build the CFN (known constraints)."""

        n_var = len(graph["vertices"])
        W = torch.zeros((n_var, n_var, self.cost_fn_size, self.cost_fn_size))
        for i, edge in enumerate(graph["edges"]):
            node1, node2 = np.sort(edge)
            capacity = instance_capacities[i]
            if self.pb_name == "mincut":
                W[node1, node2] = capacity * (1 - torch.eye(self.cost_fn_size))
            elif self.pb_name == "maxcut":
                W[node1, node2] = capacity * torch.eye(self.cost_fn_size)

        return W

    def _compute_cost(self, graph, sol, true_costs):
        cost = 0
        for i, edge in enumerate(graph["edges"]):
            node1, node2 = np.sort([edge[0].item(),edge[1].item()])
            if sol[node1] != sol[node2]:
                cost += true_costs.squeeze()[i]
        return cost.item()

    def _ind_regret(self, true_costs, true_sol, pred_sol, graph):
        true_costs = true_costs.squeeze()
        cost = self._compute_cost(graph, true_sol, true_costs)
        pred_cost = self._compute_cost(graph, pred_sol, true_costs)

        return abs(pred_cost - cost)

    def _regret(self, testloader, model, device, resolution=2, top=9999999):
        reg = 0
        model.eval()
        with torch.no_grad():
            for _, (data, (target, true_costs)) in enumerate(testloader):
                img, (source, well), graph = data
                data = to_device(data, device)
                true_sol = target.squeeze().detach().cpu().numpy()
                W = model(data)
                pred_sol, pred_cost = self.solve_cut(
                    W, source.item(), well.item(), resolution=resolution, top=top
                )
                reg += self._ind_regret(true_costs, true_sol, pred_sol, graph)
                break

        return reg / len(testloader)

    def solve_cut(self, W, source, well, resolution=2, top=9999999):
        # enforce source_node=0, end_node = 1 with unary
        n_var = W.shape[1]
        unary_cost = torch.zeros((n_var, 2))
        unary_cost[source] = torch.tensor(np.array([0, top]))
        unary_cost[well] = torch.tensor(np.array([top, 0]))

        Problem = make_CFN(
            W.reshape(n_var, n_var, -1).detach().cpu().numpy(),
            unary=unary_cost.detach().cpu().numpy(),
            resolution=resolution,
            top=top,
        )
        pred = Problem.Solve()

        return np.array(pred[0]), pred[1]


class GraphBridgeDataset(Dataset):
    """Dataset of graphs with bridge images at each edges for min/max cut."""

    def __init__(self, img_path, problem, n_sample=100, augment=False):
        self.problem = problem
        self.graph = self.problem.graph
        self.n_sample = n_sample

        self.bridge_img = []
        for name in os.listdir(img_path):
            img = read_image(img_path + name, ImageReadMode.GRAY)
            img = img.type(torch.Tensor)
            self.bridge_img.append(img)
        self.bridge_img = torch.stack(self.bridge_img)
        n_bridge = len(self.bridge_img)

        self.true_capacities = torch.tensor(np.array([1, 2, 5]))
        assert len(self.true_capacities) == n_bridge
        rng = np.random.default_rng(42)
        self.capacity_per_edge = rng.choice(
            np.arange(n_bridge), size=(self.n_sample, len(self.graph["edges"]))
        )

        ### Computing true solutions with solver
        self.all_targets = []
        self.source_well = []
        for idx in range(self.n_sample):
            source, well = self._source_node(idx)
            self.source_well.append([source, well])
            # Edge to/from source and well have max capacity:
            for i, edge in enumerate(self.graph["edges"]):
                if source in edge or well in edge:
                    self.capacity_per_edge[idx, i] = torch.argmax(self.true_capacities)

            true_costs = self.true_capacities[self.capacity_per_edge[idx]]
            true_sol, cost = self._solve_true_param(true_costs, source, well)
            self.all_targets.append(true_sol)

            # Debiasing augmentation: create a second sample with all variables switched
            if augment:
                self.source_well.append([well, source])
                self.all_targets.append(1 - np.array(true_sol))
        if augment:
            self.capacity_per_edge = np.repeat(self.capacity_per_edge, 2, axis=0)

    def __len__(self):
        return self.n_sample

    def __getitem__(self, idx):
        bridge_type = self.capacity_per_edge[idx]
        img = self.bridge_img[bridge_type]
        img /= 256

        true_costs = self.true_capacities[self.capacity_per_edge[idx]]
        target = self.all_targets[idx]
        target = torch.Tensor(target).type(torch.LongTensor)

        return (img, self.source_well[idx], self.graph), (target, true_costs)

    def _solve_true_param(
        self, instance_capacities, source, well, resolution=2, top=9999999
    ):
        W = self.problem._def_W(instance_capacities, self.graph)

        return self.problem.solve_cut(W, source, well, resolution, top)

    def _source_node(self, i):
        """Identify source node and end node"""

        crd = np.array(self.graph["vertices"])
        n_var = len(crd)
        source = i % n_var
        well = np.argmax(
            [np.linalg.norm(crd[source] - crd[j], 2) for j in range(n_var)]
        )

        return source, well


class BridgeNet(nn.Module):
    def __init__(self, n_output, pb="mincut", n_domain=2):
        super(BridgeNet, self).__init__()

        assert pb in ["mincut", "maxcut"]
        self.pb = pb
        self.CNN = DigitConv(n_output)
        self.cost_fn_size = n_domain

    def forward(self, data):

        x, _, graph = data
        n_var = len(graph["vertices"])
        W = torch.zeros(
            (n_var, n_var, self.cost_fn_size, self.cost_fn_size), device=x.device
        )

        for i, edge in enumerate(graph["edges"]):
            node1, node2 = torch.sort(torch.stack(edge).flatten())[0]
            bridge_img = x[:, i]
            # cost_fn = self.CNN(bridge_img).reshape(bs, n_domain, n_domain)
            c = self.CNN(bridge_img)
            if self.pb == "mincut":
                cost_fn = c * (1 - torch.eye(self.cost_fn_size, device=c.device))
            elif self.pb == "maxcut":
                cost_fn = c * torch.eye(self.cost_fn_size, device=c.device)
            W[node1, node2] = cost_fn

        return W.unsqueeze(0)
