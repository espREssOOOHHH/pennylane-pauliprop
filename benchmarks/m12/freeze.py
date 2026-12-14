"""Freeze one local CH-SIMS batch. Keep this private file outside the repository."""

import sys

import torch
from q4multi.data import make_loaders

torch.set_num_threads(1)
train, _, _, means, stds = make_loaders(batch_size=32, seed=42)
batch = next(iter(train))
torch.save((batch, means, stds), sys.argv[1])
