# -*- coding: utf-8 -*-
"""
Tests of the E-PLL on cost functions given as variable pairs (idx_pairs), against the
dense version. Run with: python tests/test_epll.py (or pytest)
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from Scripts.EPLL import EPLL_loss, calc_costs_idx_pairs


def random_cfn(bs=4, nb_var=6, nb_value=3):
    """A batch of random CFNs on a few pairs, as idx_pairs and as dense cost tensors,
    and random assignments."""

    torch.manual_seed(0)
    pairs = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 4], [4, 5], [3, 5], [1, 5]])
    W = torch.rand(bs, len(pairs), nb_value, nb_value) + 0.1
    y = torch.randint(0, nb_value, (bs, nb_var))
    dense = torch.zeros(bs, nb_var, nb_var, nb_value, nb_value)
    for p, (i, j) in enumerate(pairs.tolist()):
        dense[:, i, j], dense[:, j, i] = W[:, p], W[:, p].transpose(1, 2)

    return W, pairs.repeat(bs, 1, 1), dense, y


def test_idx_pairs_matches_dense():
    W, idx, dense, y = random_cfn()

    assert torch.allclose(EPLL_loss(W, y, idx_pairs=idx), EPLL_loss(dense, y))


def test_idx_pairs_masks_each_sample():
    W, idx, _, y = random_cfn()
    calc_costs_idx_pairs(W, y, idx, nb_neigh=2)  # masks W in place

    assert (W == 0).all(-1).all(-1).sum(1).tolist() == [2] * len(W)


def costs_given_others(dense, y):
    """c[b, i, v]: the cost of x_i = v given the other variables of y"""
    bs, nb_var = y.shape
    c = torch.zeros(bs, nb_var, dense.shape[-1])
    for i in range(nb_var):
        for j in range(nb_var):
            c[:, i] += dense[torch.arange(bs), i, j, :, y[:, j]]
    return c


def test_epll_matches_log_likelihood():
    W, idx, dense, y = random_cfn()
    c = costs_given_others(dense, y)
    at_y = lambda t: t.gather(-1, y.unsqueeze(-1)).squeeze(-1)

    plain = at_y(torch.log_softmax(-c, -1)).sum()
    assert torch.allclose(EPLL_loss(dense, y), plain)
    assert torch.allclose(EPLL_loss(W, y, idx_pairs=idx), plain)


if __name__ == "__main__":
    test_idx_pairs_matches_dense()
    test_idx_pairs_masks_each_sample()
    test_epll_matches_log_likelihood()
    print("ok")
