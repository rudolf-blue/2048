#!/usr/bin/env python3
# trains the dense net that mlp.h loads

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TARGET_SCALE = 10000.0


def _play_batch(args):
    solver, games, depth, weights, seed = args
    cmd = [solver, "--headless", "--games", str(games), "--seed", str(seed)]
    if depth:
        cmd += ["--depth", str(depth)]
    if weights:
        cmd += ["--weights", weights]
    else:
        cmd += ["--heuristic"]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired as exc:
        print(f"[generate] worker timed out; salvaging its completed games", flush=True)
        class _P: pass
        proc = _P()
        proc.stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")

    boards, scores, out_b, out_y = [], [], [], []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "S" and len(parts) >= 3:
            boards.append(int(parts[1], 16))
            scores.append(int(parts[2]))
        elif parts[0] == "GAMEOVER" and len(parts) >= 2:
            final = int(parts[1])
            for b, s in zip(boards, scores):
                out_b.append(b)
                out_y.append((final - s) / TARGET_SCALE)
            boards, scores = [], []

    return (np.array(out_b, dtype=np.uint64).astype(np.int64),
            np.array(out_y, dtype=np.float32))


def generate(args):
    out = Path(args.out)
    staging = out.parent / (out.name + ".building")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    weights = args.weights if args.weights and Path(args.weights).exists() else None
    print(f"generating with {'n-tuple ' + weights if weights else 'heuristic'} "
          f"evaluator, {args.workers} workers", flush=True)

    n_workers = max(1, min(args.workers, args.games))
    base, extra = divmod(args.games, n_workers)
    counts = [base + (1 if i < extra else 0) for i in range(n_workers)]
    jobs = [(args.solver, c, args.depth, weights, args.seed_base + i)
            for i, c in enumerate(counts) if c > 0]

    t0 = time.time()
    shard, total = 0, 0
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for b, y in pool.map(_play_batch, jobs):
            if len(b) == 0:
                continue
            np.savez(staging / f"shard_{shard:04d}.npz", boards=b, targets=y)
            shard += 1
            total += len(b)
            print(f"  shard {shard:4d}  {len(b):8d} positions  "
                  f"({total} total, {time.time()-t0:.0f}s)", flush=True)

    if total == 0:
        print("generated nothing: leaving any existing dataset untouched", flush=True)
        shutil.rmtree(staging, ignore_errors=True)
        return
    if out.exists():
        shutil.rmtree(out.parent / (out.name + ".old"), ignore_errors=True)
        out.rename(out.parent / (out.name + ".old"))
    staging.rename(out)
    shutil.rmtree(out.parent / (out.name + ".old"), ignore_errors=True)
    print(f"wrote {total} positions to {out} in {time.time()-t0:.0f}s", flush=True)


def build_model(arch, blocks=8, channels=256):
    import torch.nn as nn

    if arch == "mlp":
        model = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        for m in model:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
        return model

    import torch

    class Residual(nn.Module):
        def __init__(self, ch):
            super().__init__()
            self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.n1 = nn.BatchNorm2d(ch)
            self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
            self.n2 = nn.BatchNorm2d(ch)

        def forward(self, x):
            h = torch.relu(self.n1(self.c1(x)))
            return torch.relu(x + self.n2(self.c2(h)))

    ch = channels
    return nn.Sequential(
        nn.Conv2d(16, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
        *[Residual(ch) for _ in range(blocks)],
        nn.Flatten(), nn.Linear(ch * 16, 512), nn.ReLU(), nn.Linear(512, 1),
    )


def encode(boards, arch, device):
    import torch

    shifts = (torch.arange(16, device=device, dtype=torch.int64) * 4)
    nib = (boards.unsqueeze(1) >> shifts) & 0xF
    b = boards.shape[0]
    if arch == "mlp":
        idx = torch.arange(16, device=device).unsqueeze(0) * 16 + nib
        x = torch.zeros(b, 256, device=device)
        return x.scatter_(1, idx, 1.0)
    x = torch.zeros(b, 16, 16, device=device)
    return x.scatter_(2, nib.unsqueeze(2), 1.0).permute(0, 2, 1).reshape(b, 16, 4, 4)


def export_mlp(model, path):
    import torch.nn as nn

    layers = [m for m in model.modules() if isinstance(m, nn.Linear)]
    with open(path, "wb") as f:
        for lin in layers:
            f.write(lin.weight.detach().cpu().numpy().astype(np.float32).tobytes())
            f.write(lin.bias.detach().cpu().numpy().astype(np.float32).tobytes())
    print(f"exported {path} ({Path(path).stat().st_size/1024:.0f} KB): "
          f"run with ./solver --mlp {path}", flush=True)


def train(args):
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, TensorDataset, DistributedSampler

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world > 1

    if distributed:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    def log(msg):
        if rank == 0:
            print(msg, flush=True)

    shards = sorted(glob.glob(str(Path(args.data) / "shard_*.npz")))
    if not shards:
        log(f"no shards in {args.data}: run `generate` first")
        sys.exit(1)

    boards, targets = [], []
    for s in shards:
        z = np.load(s)
        boards.append(z["boards"])
        targets.append(z["targets"])
    boards = torch.from_numpy(np.concatenate(boards))
    targets = torch.from_numpy(np.concatenate(targets))
    log(f"loaded {len(boards):,} positions from {len(shards)} shards")

    n_val = max(1, int(0.02 * len(boards)))
    perm = torch.randperm(len(boards), generator=torch.Generator().manual_seed(0))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    bs = args.batch_size
    resident = False
    if args.data_on_gpu != "never" and device.type == "cuda" and not distributed:
        need = boards.numel() * 8 + targets.numel() * 4
        room = torch.cuda.get_device_properties(0).total_memory
        resident = args.data_on_gpu == "always" or need < 0.25 * room
        if not resident:
            log(f"corpus is {need/2**30:.1f} GB against a {room/2**30:.0f} GB card -- "
                f"streaming it instead of keeping it resident")

    if resident:
        b_dev, t_dev = boards.to(device), targets.to(device)
        tr_dev, val_dev = tr_idx.to(device), val_idx.to(device)
        log(f"corpus resident on the card ({(b_dev.numel()*8 + t_dev.numel()*4)/2**30:.1f} GB)")

        def train_batches():
            p = tr_dev[torch.randperm(tr_dev.numel(), device=device)]
            for i in range(0, p.numel() - bs + 1, bs):
                j = p[i:i + bs]
                yield b_dev[j], t_dev[j]

        def val_batches():
            for i in range(0, val_dev.numel(), bs):
                j = val_dev[i:i + bs]
                yield b_dev[j], t_dev[j]

        steps_per_epoch = tr_dev.numel() // bs
    else:
        train_ds = TensorDataset(boards[tr_idx], targets[tr_idx])
        val_ds = TensorDataset(boards[val_idx], targets[val_idx])
        sampler = DistributedSampler(train_ds) if distributed else None
        train_dl = DataLoader(train_ds, batch_size=bs, shuffle=sampler is None,
                              sampler=sampler, num_workers=2, pin_memory=True, drop_last=True)
        val_dl = DataLoader(val_ds, batch_size=bs, shuffle=False)
        train_batches, val_batches = (lambda: train_dl), (lambda: val_dl)
        steps_per_epoch = len(train_dl)

    model = build_model(args.arch, args.blocks, args.channels).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"arch {args.arch}, {n_params:,} parameters, world size {world}")
    if distributed:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * max(1, steps_per_epoch))
    if hasattr(torch.amp, "GradScaler"):
        _scaler_cls = lambda **kw: torch.amp.GradScaler("cuda", **kw)
        _autocast = lambda **kw: torch.amp.autocast("cuda", **kw)
    else:
        _scaler_cls = torch.cuda.amp.GradScaler
        _autocast = torch.cuda.amp.autocast
    scaler = _scaler_cls(enabled=(device.type == "cuda"))
    loss_fn = nn.SmoothL1Loss()

    best = float("inf")
    rates = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        if not resident and sampler:
            sampler.set_epoch(epoch)
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for xb, yb in train_batches():
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with _autocast(enabled=(device.type == "cuda")):
                pred = model(encode(xb, args.arch, device)).squeeze(-1)
                loss = loss_fn(pred, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(yb)
            seen += len(yb)

        model.eval()
        vtotal, vseen = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_batches():
                xb, yb = xb.to(device), yb.to(device)
                pred = model(encode(xb, args.arch, device)).squeeze(-1)
                vtotal += loss_fn(pred, yb).item() * len(yb)
                vseen += len(yb)
        vloss = vtotal / max(1, vseen)

        rates.append(seen * world / max(1e-9, time.time() - t0))
        log(f"epoch {epoch:3d}/{args.epochs}  train {total/max(1,seen):.5f}  "
            f"val {vloss:.5f}  ({time.time()-t0:.0f}s, {rates[-1]:,.0f} pos/s)")

        if rank == 0 and vloss < best:
            best = vloss
            raw = model.module if distributed else model
            torch.save(raw.state_dict(), args.checkpoint)
            if args.arch == "mlp":
                export_mlp(raw, args.export)

        if args.max_seconds and time.time() - t_start > args.max_seconds:
            log(f"stopping at epoch {epoch}/{args.epochs}: "
                f"{time.time()-t_start:.0f}s exceeds the {args.max_seconds:.0f}s budget "
                f"-- THE LR SCHEDULE DID NOT COMPLETE")
            break

    if distributed:
        dist.destroy_process_group()
    log(f"best val loss {best:.5f}")
    if rates:
        log(f"realized {sum(rates)/len(rates):,.0f} positions/s over {len(rates)} epochs")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="self-play data collection")
    g.add_argument("--solver", default="./solver")
    g.add_argument("--games", type=int, default=2000)
    g.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    g.add_argument("--depth", type=int, default=0)
    g.add_argument("--weights", default="ntuple.bin")
    g.add_argument("--out", default="data")
    g.add_argument("--seed-base", type=int, default=1000,
                   help="worker i plays with seed SEED_BASE+i; vary it between "
                        "calls or they replay identical games")
    g.set_defaults(func=generate)

    t = sub.add_parser("train", help="train the dense evaluator")
    t.add_argument("--data", default="data")
    t.add_argument("--arch", choices=["mlp", "cnn"], default="mlp")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=8192)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--blocks", type=int, default=8, help="residual blocks (cnn only)")
    t.add_argument("--channels", type=int, default=256, help="channel width (cnn only)")
    t.add_argument("--data-on-gpu", choices=["auto", "always", "never"], default="auto",
                   help="keep the whole corpus in device memory (auto: when it is "
                        "under a quarter of the card)")
    t.add_argument("--max-seconds", type=float, default=0,
                   help="stop after this wall-clock budget (0 = run every epoch)")
    t.add_argument("--checkpoint", default="evaluator.pt")
    t.add_argument("--export", default="nn_weights.bin")
    t.set_defaults(func=train)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
