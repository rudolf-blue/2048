# Slurm

![workflow](diagram.png)

```
./slurm/submit.sh
NET6=... NET7=... sbatch --export=ALL slurm/bench.sh
NET6=... NET7=... sbatch --export=ALL slurm/ladder.sh
sbatch slurm/etable.sh
```

`bench.sh` plays 200,000 full games. `ladder.sh` estimates the odds of 65536 without playing that many. `etable.sh` solves an endgame table for `./solver --etable`.
