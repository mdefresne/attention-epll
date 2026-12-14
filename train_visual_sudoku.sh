#!/bin/bash

# Visual Sudoku (SATNet grids completed from MNIST images), dense and attention,
# seed 0. Data: Data_raw/sudoku-hard/ (default path; the MNIST images are
# downloaded there on the first run).

# Dense, 1000 grids, 40 epochs
uv run main.py --problem visual_sudoku --train_size 1000 --epoch_max 40 --seed 0

# Attention, 1000 grids, 40 epochs
uv run main.py --problem visual_sudoku --train_size 1000 --epoch_max 40 --seed 0 --attention 1
