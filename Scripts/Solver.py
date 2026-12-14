import numpy as np
import os

import pytoulbar2
from pytoulbar2 import CFN
from functools import partial
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

def make_CFN(
    W,
    unary=None,
    idx_pairs=None,
    top=999999,
    resolution=1,
    backtrack=500000,
    allSolutions=0,
    domain=None,
):

    """
    Input: - the CFN W, a numpy array (without batch dimension). Must be of shape n_var*n_var*(domain_len**2) if idx_pairs is None 
                or n_pairs*(domain_len**2) if idx_pairs is given.
           - idx_pairs (numpy array, default None) : gives the indexes of the cost functions
           - top is the max cost value (int)
           - resolution (int)
           - backtrack (int)
           - domain is the list of domain names (if None, domain are from 0 to domain_len)
    """

    Problem = CFN(top, resolution, vac=True)
    pytoulbar2.pytb2.option.backtrackLimit = backtrack
    pytoulbar2.tb2.allSolutions = allSolutions

    if idx_pairs is None:    
        n_var = W.shape[0] 
    else:
        n_var = idx_pairs.max() + 1
        
    cost_fn_size = int(W.shape[-1] ** 0.5)

    if domain is None:
        domain = [i for i in range(cost_fn_size)]
    else:
        assert len(domain) == cost_fn_size

    # Create variables
    for i in range(n_var):
        Problem.AddVariable("x" + str(i), domain)

    # Costs
    if idx_pairs is None:
        for i in range(n_var):
            for j in range(i + 1, n_var):
                Problem.AddFunction([i, j], W[i, j])
    else:
        for idx in range(len(W)):
            Problem.AddFunction(idx_pairs[idx], W[idx])

    # Unary costs
    if unary is not None:
        for i in range(n_var):
            if np.max(unary[i]) > 0:
                Problem.AddFunction([i], unary[i])  # *2*top)

    return Problem
            
def add_hints(
    Problem, hints, cost_fn_size, top=999999, domain=None, unknown_val=0
):
    if domain is None:
        domain = [i for i in range(cost_fn_size)]

    for i in range(len(hints)):
        if hints[i] != unknown_val:
            costs = 2 * top * np.ones(cost_fn_size)
            costs[int(domain.index(hints[i]))] = 0
            Problem.AddFunction([i], costs)


def solve(
    W,
    unary=None,
    idx_pairs=None,
    instance=None,
    quick=True,
    all_solutions=False,
    resolution=1,
    top=999999,
    domain=None,
    unknown_val=0,
):
    """
    Solve the problem defined by the CFN (W, unary).
    If an instance is given, it is used as a partial assignment (eg hints in Sudoku)
    To only test whether a 0-cost solution exists, use quick=True.
    """

    bs = W.shape[0]
    if hasattr(W, 'detach'):
        W = W.detach().cpu().numpy()

    L_sol = []
    for b in range(bs):
        ### Create the CFN problem
        if unary is not None:
            unary_cost = unary[b]
            if hasattr(unary_cost, 'detach'):
                unary_cost = unary_cost.detach().cpu().numpy()
            unary_cost -= np.min(unary_cost)  # all costs positive
        else:
            unary_cost = None

        idx_p = None
        if idx_pairs is not None:
            idx_p = idx_pairs[b]
        
        Problem = make_CFN(
            W[b],
            unary=unary_cost,
            idx_pairs=idx_p,
            top=top,
            resolution=resolution,
            allSolutions=1000 * all_solutions,
            domain=domain,
        )
        if instance is not None:
            inst = instance[b]
            if hasattr(inst, 'detach'):
                inst = inst.detach().cpu().numpy()
            add_hints(Problem, inst, len(domain), top, domain, unknown_val)

        ### Solve CFN
        UB = Problem.SolveFirst()
        try:
            Problem.UpdateUB(10 ** (-resolution))
            sol = Problem.SolveNext()
        except:
            sol = None

        if not quick and sol is None:  # no solution found
            Problem.SetUB(UB)
            sol = Problem.SolveNext()

        if sol is not None:
            if all_solutions:
                all_sol = Problem.GetSolutions()
                L_sol += [sol[1] for sol in all_sol]
            else:
                L_sol.append(sol[0])
        else:  # no solution found
            L_sol.append(None)

    return L_sol


def parallel_solve(L,k,
    quick=True,
    all_solutions=False,
    resolution=1,
    top=999999,
    domain=None,
    unknown_val=0,):
    
    solver = partial(
        solve,
        quick=quick,
        all_solutions=all_solutions,
        resolution=resolution,
        top=top,
        domain=domain,
        unknown_val=unknown_val)

    if k is None:
        k = os.cpu_count() or 1
    
    multiprocessing.set_start_method('spawn', force=True)
    
    # Convert any PyTorch tensors in L to NumPy arrays before passing to multiprocessing.
    # This avoids PyTorch's shared memory file descriptor leak when pickling many tensors.
    L_numpy = []
    for args in L:
        L_numpy.append(tuple(a.detach().cpu().numpy() if hasattr(a, 'detach') else a for a in args))
        
    with ProcessPoolExecutor(max_workers=k) as executor:
        futures = [executor.submit(solver, *args) for args in L_numpy]
        return [future.result() for future in futures]


def make_CFN_scopes(
    all_CF,
    all_scopes,
    top=999999,
    resolution=1,
    backtrack=500000,
    allSolutions=0,
    domain=None,
):
    """
    CFN with cost functions of any arity.
    Input: - a dictionary all_CF of cost functions: the key is the arity, the value a
                cost array of shape (nb_terms, domain_size**arity)
           - a dictionary all_scopes of the corresponding scopes, of shape
                (nb_terms, arity)
           - top is the max cost value (int)
           - resolution (int)
           - backtrack limit for the solver (int)
           - domain is the list of domain names (if None, domain are from 0 to domain_len)
    """

    Problem = pytoulbar2.CFN(top, resolution, vac=True, verbose=-1)
    pytoulbar2.pytb2.option.backtrackLimit = backtrack
    pytoulbar2.tb2.allSolutions = allSolutions

    arity = next(iter(all_CF.keys()))
    domain_size = round(all_CF[arity].shape[-1] ** (1 / int(arity)))
    nb_var = max(int(scopes.max()) + 1 for scopes in all_scopes.values())

    if domain is None:
        domain = [i for i in range(domain_size)]
    else:
        assert len(domain) == domain_size

    for i in range(nb_var):
        Problem.AddVariable("x" + str(i), domain)

    for k in all_scopes:  # k is the arity
        W = all_CF[k]
        var_idx = all_scopes[k]
        for idx in range(len(W)):
            Problem.AddFunction(var_idx[idx], W[idx])

    return Problem


def solve_scopes(
    all_CF,
    all_scopes,
    init_assign=None,
    quick=True,
    all_solutions=False,
    resolution=1,
    top=999999,
    domain=None,
    unknown_val=0,
):
    """
    Solve the CFN of cost functions all_CF on scopes all_scopes (as make_CFN_scopes,
    with an optional leading batch dimension of size 1). If an instance is given, it is
    used as a partial assignment (eg hints in Sudoku).
    To only test whether a 0-cost solution exists, use quick=True.
    """

    def to_numpy(dico):
        return {
            k: v.squeeze(0).detach().cpu().numpy() if hasattr(v, "detach") else v.squeeze(0)
            for k, v in dico.items()
        }

    all_CF = to_numpy(all_CF)
    all_scopes = to_numpy(all_scopes)

    Problem = make_CFN_scopes(
        all_CF,
        all_scopes,
        top=top,
        resolution=resolution,
        allSolutions=1000 * all_solutions,
        domain=domain,
    )

    if init_assign is not None:
        inst = init_assign.squeeze()
        if hasattr(inst, "detach"):
            inst = inst.detach().cpu().numpy()
        arity = next(iter(all_CF.keys()))
        domain_size = (
            len(domain)
            if domain is not None
            else round(all_CF[arity].shape[-1] ** (1 / int(arity)))
        )
        add_hints(Problem, inst, domain_size, top, domain, unknown_val)

    L_sol = []
    if quick:  # search for a zero-cost solution only
        Problem.SolveFirst()
        try:
            Problem.UpdateUB(10 ** (-resolution))
            sol = Problem.SolveNext()
        except:  # noqa: E722
            sol = None
    else:  # a min cost solution, which has cost 0 if one has (searching for a 0-cost
        # solution first and then again from the initial upper bound crashes toulbar2)
        sol = Problem.Solve()

    if sol is not None:
        if all_solutions:  # enumerate solution
            all_sol = Problem.GetSolutions()
            L_sol += [sol[1] for sol in all_sol]
        else:
            L_sol.append(sol[0])
    else:  # no solution found
        L_sol.append(None)

    return L_sol
