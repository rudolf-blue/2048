#!/bin/bash
#SBATCH --job-name=2048-eval
#SBATCH --partition=work1
#SBATCH --cpus-per-task=64
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# scores every new snapshot then queues itself again
set -uo pipefail
T=${SLURM_CPUS_PER_TASK:-64}; GAMES=${GAMES:-960}; S=runs/scores.tsv; mkdir -p runs; touch $S
if squeue -h -u $USER -n 2048-train | grep -q . && ! squeue -h -u $USER -n 2048-eval -t PENDING | grep -q .; then
    sbatch --begin=now+6hours slurm/eval.sh
fi

module load gcc/14.2.0
for snap in runs/*/snaps/*.bin; do
    [ -s $snap ] || continue
    grep -qF "$snap	" $S && continue
    c=$(cat ${snap%/snaps/*}/cells)
    [ -x runs/solver$c ] || g++ -std=c++17 -O3 -march=native -DTILE16 -DNTUPLE_QUANT16 -DNTUPLE_LEN=$c -DNTUPLE_STAGES=5 \
        -pthread -o runs/solver$c solver.cpp || exit 1
    # same seeds for every net
    runs/solver$c --weights $snap --workers $T --games $((GAMES / T)) --tsv --depth 3 --cutoff 3e-3 --downgrade 15 --seed 990000 |
        awk -v s=$snap '{n++; x += $1; q += $1*$1; c += $2 >= 15; h += $2 >= 16}
            END {if (n < 2) exit; m = x/n; printf "%s\t%d\t%.0f\t%.0f\t%.1f\t%d\n", s, n, m, sqrt((q - n*m*m)/(n-1)/n), 100*c/n, h}' >> $S
done
# net games mean stderr 32768% 65536s
sort -t'	' -k3nr $S | head
