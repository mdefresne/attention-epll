#!/bin/bash

# Futoshiki, attention, seed 0. For the dense version, please use the https://github.com/mdefresne/emmental-pll repo.
# Uses 2 attention heads of arity 2.

# Attention
uv run main.py --problem futoshiki --seed 0 --attention 1
