# -*- coding: utf-8 -*-

import sys

import torch
import numpy as np
import argparse
import random
import time

from Scripts.utils import guess_device, synchronize, to_device
from Problems.SudokuProblem import SudokuProblem
from Problems.VisualSudoku import VisualSudoku
from Problems.MinMaxCut import MinMaxCut
from Problems.FutoshikiProblem import FutoshikiProblem
from Problems.ParityProblem import ParityProblem

# unbuffered stdout, so that logs piped to a file (tee) update live
sys.stdout.reconfigure(line_buffering=True)


def train_EPLL(pb, args, device):

    #### Loading data ####
    train_loader, val_loader = pb.dataloaders(
        args.path_to_data,
        train_size=args.train_size,
        valid_size=args.valid_size,
        batch_size=args.batch_size,
    )

    #### MODEL ####
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    model = pb.neural_net()
    model.to(device)
    print(
        "Number of learnable parameters: ",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    # LR schedules per problem. visual_sudoku: the epoch-6 /10 step was tuned for the
    # ResNet variant. With attention, the loss diverges early at any constant base lr,
    # but a larger lr at least reaches solved grids: cosine annealing from --lr to 0
    # over epoch_max keeps the early steps large and settles late.
    LR_scheduler = {"visual_sudoku": [6] if not args.attention else []}.get(pb.name, [])
    lr_cosine = bool(args.attention) and pb.name == "visual_sudoku"
    if lr_cosine:
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epoch_max, eta_min=args.lr / 100
        )

    #### Result file ####
    file = open("Results/" + args.filename + ".txt", "a")
    file.write(
        "\n Training with the following parameters:"
        + "\n lr: "
        + str(args.lr)
        + "\n weight decay: "
        + str(args.weight_decay)
        + "\n batch size: "
        + str(args.batch_size)
        + "\n L1: "
        + str(args.reg_term)
        + "\n Train size: "
        + str(args.train_size)
        + "\n Seed: "
        + str(args.seed)
        + "\n E-PLL parameter: "
        + str(args.k)
        + "\n Noise: "
        + str(args.noise)
        + "\n Negatives: "
        + str(args.negatives)
        + "\n"
    )
    file.close()

    #### TRAINING ####
    test_step = int(1 / args.train_size * 2000) if pb.name == "sudoku" else pb.test_step
    solved_in_a_row = 0  # consecutive validations solving every grid
    for epoch in range(1, args.epoch_max + 1):
        PLL_epoch, loss_epoch = 0, 0
        model.train()
        if epoch in LR_scheduler:
            optimizer.param_groups[0]["lr"] /= 10
        if pb.name == "visual_sudoku":  # restrict first epochs to easy grids
            train_loader, _ = pb.dataloaders(
                args.path_to_data,
                train_size=args.train_size,
                valid_size=args.valid_size,
                batch_size=args.batch_size,
                epoch=epoch,
            )
        for batch_idx, (data, target) in enumerate(train_loader):
            optimizer.zero_grad()
            data = to_device(data, device)

            loss, PLL = pb.loss(
                model,
                data,
                target,
                reg_term=args.reg_term,
                nb_neigh=args.k,
            )
            PLL_epoch += PLL

            loss.backward()
            optimizer.step()
            loss_epoch += loss.item()

        if lr_cosine:  # after the epoch's optimizer steps (PyTorch order)
            cosine.step()

        print(f"Training loss: {loss_epoch:.1f}")

        ### Validation ###
        with torch.no_grad():
            model.eval()
            PLL_tot = pb.validate(model, val_loader, device)

        print(f"Epoch: {epoch}\t validation: {PLL_tot:.3f}")

        file = open("Results/" + args.filename + ".txt", "a")
        file.write(
            "\n Epoch "
            + str(epoch)
            + " - training loss: "
            + str(loss_epoch)
            + "\n Validation: "
            + str(PLL_tot)
        )
        file.close()

        if epoch % test_step == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                "Results/tb2/" + args.filename,
            )  # + "_" + str(epoch))

            metrics = pb.test(
                model,
                val_loader,
                device,
                quick=True,
                resolution=1,
                filename=args.filename,
                valid=True,
            )

            if metrics.get("solved") == 1:
                solved_in_a_row += 1
                if solved_in_a_row >= args.patience:  # training ends
                    return model
            else:
                solved_in_a_row = 0
    return model


def main():
    argparser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    argparser.add_argument(
        "--path_to_data",
        type=str,
        default=None,
        help="path for loading training data (default: Data_raw/sudoku-hard/, or "
        "Data_raw/futoshiki/ for futoshiki)",
    )
    # with 1oM: Data_raw/one_of_many/
    argparser.add_argument(
        "--epoch_max", type=int, default=301, help="maximum number of epochs"
    )
    argparser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="learning rate (default: 0.01, or 0.001 with attention; futoshiki: 0.001, "
        "or 0.005 with attention)",
    )
    argparser.add_argument(
        "--weight_decay", type=float, default=0.0, help="weight_decay"
    )
    argparser.add_argument(
        "--reg_term",
        type=float,
        default=None,
        help="L1 regularization on costs (default: 1e-4, or 0 with attention or futoshiki)",
    )
    argparser.add_argument(
        "--k",
        type=float,
        default=None,
        help="E-PLL parameter, ie number of masked neighbours per variable, or fraction "
        "between 0 and 1 of the cost functions (parity: default 0.1; otherwise: 10)",
    )
    argparser.add_argument(
        "--batch_size", type=int, default=1, help="training batch size"
    )
    argparser.add_argument(
        "--train_size",
        type=int,
        default=None,
        help="number of training samples (default: 1000)",
    )
    argparser.add_argument(
        "--valid_size",
        type=int,
        default=None,
        help="number of validation samples (default: 32)",
    )
    argparser.add_argument("--seed", type=int, default=0, help="manual seed")
    argparser.add_argument(
        "--filename", type=str, default="PLL", help="filename to save results"
    )
    argparser.add_argument(
        "--One_of_Many",
        type=bool,
        default=False,
        help="Whether to train on instances with many solutions",
    )
    argparser.add_argument(
        "--problem",
        type=str,
        default="sudoku",
        help="sudoku, visual_sudoku, futoshiki, parity, mincut or maxcut",
    )
    argparser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="fraction of the training solutions replaced by incorrect grids (sudoku)",
    )
    argparser.add_argument(
        "--negatives",
        type=float,
        default=0.0,
        help="number of incorrect grids added to the training solutions, labelled as "
        "such, as a fraction of them (sudoku)",
    )
    argparser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cpu, cuda, cuda:1, mps ... (default: the best one available, or TORCH_DEVICE)",
    )
    argparser.add_argument(
        "--patience",
        type=int,
        default=1,
        help="training stops once this many consecutive validations solve every "
        "validation grid",
    )
    argparser.add_argument(
        "--hidden_size",
        type=int,
        default=None,
        help="hidden size of the neural net (sudoku; default: 128 with attention, 64 "
        "otherwise)",
    )
    argparser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="number of toulbar2 processes solving the validation and test grids "
        "(default: one per core; use 1 when running several trainings in parallel)",
    )
    argparser.add_argument(
        "--attention",
        type=int,
        default=0,
        help="Whether to use the attention architecture (sudoku, visual_sudoku, futoshiki)",
    )

    args = argparser.parse_args()

    ### Defining problem ###
    if args.problem == "sudoku":
        pb = SudokuProblem(
            args.One_of_Many, attention=bool(args.attention), noise=args.noise,
            negatives=args.negatives,
        )
    elif args.problem == "visual_sudoku":
        pb = VisualSudoku(grounding=True, attention=bool(args.attention))
    elif args.problem == "futoshiki":
        pb = FutoshikiProblem(attention=bool(args.attention))
    elif args.problem == "parity":
        pb = ParityProblem()
    elif args.problem in ["mincut", "maxcut"]:
        path_to_graph = "Data_raw/truncated_icosahedron.json"
        pb = MinMaxCut(args.problem, path_to_graph)
    else:
        print("Please select an implemented problem.")
        raise NotImplementedError()

    if args.path_to_data is None:
        args.path_to_data = pb.default_path
    if args.k is None:  # each problem has its own sensible default
        args.k = pb.default_k
    if args.train_size is None:
        args.train_size = pb.default_train_size
    if args.valid_size is None:
        args.valid_size = pb.default_valid_size
    pb.workers = args.workers
    pb.hidden_size = args.hidden_size
    if args.lr is None:
        args.lr = pb.default_lr
    if args.reg_term is None:
        args.reg_term = pb.default_reg

    device = torch.device(guess_device(args.device))

    ### TRAINING ###
    t0 = time.time()
    model = train_EPLL(pb, args, device)
    synchronize(device)  # the device work is asynchronous: wait for it before stopping
    total_time = time.time() - t0

    print("Total training time: ", total_time)
    file = open("Results/" + args.filename + ".txt", "a")
    file.write(f"\n Total training time: {total_time:.1f} s on {device}")
    file.close()

    ### TEST ###
    print("Test in progress (can take several minutes)")

    test_loader = pb.testloader(args.path_to_data)
    pb.test(
        model,
        test_loader,
        device,
        quick=False,
        resolution=1,
        filename=args.filename,
    )


if __name__ == "__main__":
    main()
