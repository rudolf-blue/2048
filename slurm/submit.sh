#!/bin/bash
# run from the top folder
mkdir -p logs
RUN=net6 CELLS=6 ARGS="--wd 1e-7" sbatch --export=ALL slurm/train.sh
RUN=net7 CELLS=7 sbatch --export=ALL slurm/train.sh
sbatch --begin=now+13hours slurm/eval.sh
