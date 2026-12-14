#!/bin/bash

# Parity (parity of binary words with hidden state variables), seed 0.
# Synthetic data: no download needed. Early stopping at a perfect validation
# (default patience). --device cpu reproduces the old parity.py bit for bit.

# Dense
uv run main.py --problem parity --seed 0

# All 10 seeds, as in the original parity.py
# for seed in 0 1 2 3 4 5 6 7 8 9; do
#     uv run main.py --problem parity --seed $seed --device cpu
# done