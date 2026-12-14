#!/bin/bash

# Symbolic Sudoku from few grids: dense vs attention, then noisy grids.

# Dense, 100 training grids
uv run main.py --problem sudoku --seed 0 --train_size 100

# Attention, 100 training grids
uv run main.py --problem sudoku --seed 0 --train_size 100 --attention 1

# Dense, 50 training grids
uv run main.py --problem sudoku --seed 0 --train_size 50

# Attention, 50 training grids
uv run main.py --problem sudoku --seed 0 --train_size 50 --attention 1

# Dense, 30 correct + 30 incorrect grids
uv run main.py --problem sudoku --seed 0 --train_size 30 --negatives 1.0

# Attention, 30 correct + 30 incorrect grids
uv run main.py --problem sudoku --seed 0 --train_size 30 --negatives 1.0 --attention 1

# Dense, 100 grids, 1% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.01

# Attention, 100 grids, 1% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.01 --attention 1

# Dense, 100 grids, 5% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.05

# Attention, 100 grids, 5% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.05 --attention 1

# Dense, 100 grids, 10% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.1

# Attention, 100 grids, 10% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.1 --attention 1

# Dense, 100 grids, 15% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.15

# Attention, 100 grids, 15% noise
uv run main.py --problem sudoku --seed 0 --train_size 100 --noise 0.15 --attention 1
