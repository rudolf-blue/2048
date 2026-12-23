#!/bin/bash
#SBATCH --job-name=2048-train
#SBATCH --partition=work1
#SBATCH --cpus-per-task=64
#SBATCH --mem=170G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/%x-%j.out
# RUN=name CELLS=6 HOURS=168 START=old.bin ARGS="--wd 1e-7"
set -uo pipefail
CELLS=${CELLS:-6}; HOURS=${HOURS:-168}; LINK=${LINK:-0}; T=${SLURM_CPUS_PER_TASK:-64}
SNAP=${SNAP:-43200}; LIMIT=${LIMIT:-237600}; TICK=${TICK:-60}
R=runs/${RUN:?}; mkdir -p $R/snaps; echo $CELLS > $R/cells
END=$((HOURS * 3600)); T0=$(cat $R/seconds 2>/dev/null || echo 0)
[ $T0 -ge $END ] && exit 0

module load gcc/14.2.0
g++ -std=c++17 -O3 -march=native -DTILE16 -DNTUPLE_LEN=$CELLS -DNTUPLE_STAGES=5 -pthread -o $R/train train.cpp || exit 1

[ -s $R/net.bin ] || [ -z "${START:-}" ] || cp $START $R/net.bin
RESUME=; [ -s $R/net.bin ] && RESUME="--resume $R/net.bin"
LEFT=$((END - T0)); [ $LEFT -gt $LIMIT ] && LEFT=$LIMIT
$R/train $RESUME --out $R/net.bin --games 100000000000 --threads $T --sround ${ARGS:-} \
    --tc-warmup-seconds ${WARM:-1200} --tc-save-seconds 21600 --min-save-seconds ${SAVE:-600} --max-seconds $LEFT >> $R/train.log 2>&1 &
PID=$!

t=$T0; next=$(((t / SNAP + 1) * SNAP))
while kill -0 $PID 2>/dev/null; do
    sleep $TICK; t=$((t + TICK)); echo $t > $R/seconds
    if [ $t -ge $next ] && [ -s $R/net.bin ]; then
        cp $R/net.bin $R/snaps/tmp && mv $R/snaps/tmp $R/snaps/$(printf %04d $((t / 3600)))h.bin
        next=$((next + SNAP))
    fi
done
# dont keep training a broken net
wait $PID || exit 1
if [ $t -ge $END ]; then
    cp $R/net.bin $R/snaps/tmp && mv $R/snaps/tmp $R/snaps/$(printf %04d $HOURS)h.bin
    exit 0
fi

# a requeued job would start a second chain without this
mkdir $R/link$((LINK + 1)) 2>/dev/null || exit 0
LINK=$((LINK + 1)) sbatch --export=ALL slurm/train.sh
