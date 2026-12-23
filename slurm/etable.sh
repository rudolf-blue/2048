#!/bin/bash
#SBATCH --job-name=2048-etable
#SBATCH --partition=work1
#SBATCH --cpus-per-task=64
#SBATCH --mem=72G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# exact endgame with the big tiles stuck in the top row
set -uo pipefail
G=${G:-10}; mkdir -p runs; O=runs/t$G.et; [ -s $O ] && exit 0
module load gcc/14.2.0
B=$(mktemp -d); trap 'rm -rf "$B"' EXIT
g++ -std=c++17 -O3 -march=native -pthread -o $B/etable etable.cpp || exit 1
$B/etable build $O.tmp --g $G --smax $((2 << G)) --threads ${SLURM_CPUS_PER_TASK:-64} \
    --fixed "0,0=14;0,1=15;0,2=12;0,3=13;1,2=$G;1,3=$((G + 1))" --goal 1,2 && mv $O.tmp $O
