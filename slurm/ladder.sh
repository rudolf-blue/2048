#!/bin/bash
#SBATCH --job-name=2048-ladder
#SBATCH --partition=work1
#SBATCH --cpus-per-task=64
#SBATCH --mem=110G
#SBATCH --time=3-00:00:00
#SBATCH --array=0-3
#SBATCH --requeue
#SBATCH --output=logs/%x-%A_%a.out
# 65536 is too rare to count so this multiplies the odds of each step
# NET6=a.bin NET7=b.bin
set -uo pipefail
i=$SLURM_ARRAY_TASK_ID; T=${SLURM_CPUS_PER_TASK:-64}; D=runs/ladder/$i; mkdir -p $D
SOLVE="--downgrade 15 --dg-max-sum 62464 --downgrade-leaf 15 --deep-sum 62464:10:1e-3 --apart-pen 1e5:60416 --layout-pen 3e4:63488:1"
SUMS=(${SUMS:-57344 59392 61440 62464 63488 64000 64512 64768 65024})

module load gcc/14.2.0
B=$(mktemp -d); trap 'rm -rf "$B"' EXIT
g++ -std=c++17 -O3 -march=native -DTILE16 -DNTUPLE_QUANT16 -DDUAL_NET -DNTUPLE_LEN=${CELLS6:-6} -DNTUPLE_STAGES=5 \
    -DNTUPLE2_LEN=${CELLS7:-7} -DNTUPLE2_STAGES=5 -pthread -o $B/solver solver.cpp || exit 1
play() {
    $B/solver --weights ${NET6:?} --net2 ${NET7:?} --net2-sum 60416 --workers $T --games ${GAMES:-63} --tsv --depth 5 --cutoff 1e-2 $SOLVE "$@"
}

# each level starts from boards that reached the one before
[ -s $D/0.bin ] || { rm -f $D/tmp.bin; play --seed $((6000000 + 100000 * i)) --dump $D/tmp.bin --dump-sum ${SUMS[0]} --stop-sum ${SUMS[0]} > $D/start.tsv &&
    mv $D/tmp.bin $D/0.bin; } || exit 1
for k in ${!SUMS[@]}; do
    [ -s $D/odds$k ] && continue
    next=${SUMS[$((k + 1))]:-}; rm -f $D/$((k + 1)).bin; UP=
    [ -n "$next" ] && UP="--dump $D/$((k + 1)).bin --dump-sum $next --stop-sum $next"
    play --start-file $D/$k.bin --seed $((7000000 + 100000 * i + 1000 * k)) $UP > $D/$k.tsv || exit 1
    n=$(wc -l < $D/$k.tsv)
    if [ -n "$next" ]; then
        # 16 bytes a board
        up=$(($(cat $D/$((k + 1)).bin 2>/dev/null | wc -c) / 16))
    else
        up=$(awk '$2 >= 16' $D/$k.tsv | wc -l)
    fi
    echo ${SUMS[$k]} $n $up > $D/odds$k
    [ $up -eq 0 ] && break
done
cat $D/odds* | sort -n | awk 'BEGIN {p = 1} {p *= $3 / $2; print} END {print "odds from the first sum", p}'
