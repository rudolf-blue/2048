#!/bin/bash
#SBATCH --job-name=2048-bench
#SBATCH --partition=work1
#SBATCH --cpus-per-task=64
#SBATCH --mem=110G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-207
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.out
# full games with both nets
# NET6=a.bin NET7=b.bin
set -uo pipefail
i=$SLURM_ARRAY_TASK_ID; T=${SLURM_CPUS_PER_TASK:-64}; O=runs/bench; mkdir -p $O
SOLVE="--downgrade 15 --dg-max-sum 62464 --downgrade-leaf 15 --deep-sum 62464:10:1e-3 --apart-pen 1e5:60416 --layout-pen 3e4:63488:1"
[ -s $O/$i.tsv ] && exit 0

module load gcc/14.2.0
B=$(mktemp -d); trap 'rm -rf "$B"' EXIT
g++ -std=c++17 -O3 -march=native -DTILE16 -DNTUPLE_QUANT16 -DDUAL_NET -DNTUPLE_LEN=${CELLS6:-6} -DNTUPLE_STAGES=5 \
    -DNTUPLE2_LEN=${CELLS7:-7} -DNTUPLE2_STAGES=5 -pthread -o $B/solver solver.cpp || exit 1
$B/solver --weights ${NET6:?} --net2 ${NET7:?} --net2-sum 60416 --workers $((T / 8)) --search-threads 8 --games ${GAMES:-120} --tsv \
    --depth 5 --cutoff 1e-2 $SOLVE --seed $((5000000 + 100000 * i)) > $O/$i.tmp && mv $O/$i.tmp $O/$i.tsv
cat $O/*.tsv | awk '{n++; x += $1; c += $2 >= 15; h += $2 >= 16} END {printf "%d games, mean %.0f, 32768 %.1f%%, 65536 %d\n", n, x/n, 100*c/n, h}'
