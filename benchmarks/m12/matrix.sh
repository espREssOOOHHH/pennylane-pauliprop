#!/bin/sh
# Set PYTHONPATH to q4multi and v0.0.6, M12_TARGET to an isolated install.
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for batch in 32 1 8; do
  for threads in 1 4; do
    for checkpoint in "" "--interval 16"; do
      for mode in shift joint; do
        path=$PYTHONPATH
        if [ "$mode" = joint ]; then path="$M12_TARGET:$path"; fi
        PYTHONPATH="$path" "$1" benchmarks/m12/step.py "$2" "$mode" --batch "$batch" --threads "$threads" $checkpoint
      done
    done
  done
done
