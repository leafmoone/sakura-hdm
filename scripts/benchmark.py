"""One isolated real-TAR replay point; invoke separately for each microbatch under torchrun."""
import argparse
from collections import defaultdict
from dataclasses import replace
from itertools import cycle, islice
import json
import os
from pathlib import Path
import random
from time import perf_counter

os.environ.setdefault('PYTORCH_ALLOC_CONF', 'garbage_collection_threshold:0.8,max_split_size_mb:256')

import torch
import torch.distributed as dist

from sakura_hdm.config import load_train_config
from sakura_hdm.data import CudaPrefetcher, make_loader
from scripts.train import (Update, batch_overrides, checkpoint_load, create_run, optimizer_update,
                           read_trainer_state, setup)


def cached_tars(roots: list[Path], seed: int, max_tars: int) -> tuple[Path, ...]:
    sources: dict[str, list[Path]] = defaultdict(list)
    seen: set[str] = set()
    for root in roots:
        for path in sorted(root.rglob('*.tar')):
            relative = path.relative_to(root).as_posix()
            if relative not in seen:
                seen.add(relative)
                sources[relative.split('/', 1)[0]].append(path)
    rng = random.Random(seed)
    picked: list[Path] = []
    for paths in sources.values():
        rng.shuffle(paths)
    while len(picked) < max_tars and any(sources.values()):
        for paths in sources.values():
            if paths and len(picked) < max_tars:
                picked.append(paths.pop())
    rng.shuffle(picked)
    if not picked:
        raise FileNotFoundError(f'No real TARs found under: {roots}')
    return tuple(picked)


def stage_seconds(update: Update) -> list[float]:
    if update.opt_markers is None:
        raise ValueError('Timed update has no optimizer markers')
    totals = [sum(row[i].elapsed_time(row[i + 1]) for row in update.markers) / 1000 for i in range(4)]
    start, end = update.opt_markers
    return [*totals, start.elapsed_time(end) / 1000]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='Benchmark from a checkpoint at its absolute step')
    parser.add_argument('--stage', choices=('A', 'B'), help='Select a synthetic cold-start stage without --resume')
    parser.add_argument('--cache', type=Path, action='append', required=True)
    parser.add_argument('--micro-batch-size', type=int, required=True)
    parser.add_argument('--grad-accum-steps', type=int)
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction,
                        help='Override XUT compilation; --no-compile disables pointwise and block compilation')
    parser.add_argument('--block-compile', action=argparse.BooleanOptionalAction,
                        help='Override whole-block XUT compilation without changing the pointwise setting')
    parser.add_argument('--vae-compile', action=argparse.BooleanOptionalAction,
                        help='Override static EQ-SDXL encoder compilation; disable for variable ARB shapes')
    parser.add_argument('--powlu-checkpoint', action=argparse.BooleanOptionalAction)
    parser.add_argument('--gradient-checkpointing', action=argparse.BooleanOptionalAction)
    parser.add_argument('--max-tars', type=int, default=64)
    parser.add_argument('--replay-workers', type=int, help='Override CPU fixture preparation workers per rank')
    parser.add_argument('--timed-updates', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.resume is not None and args.stage is not None:
        parser.error('--resume and --stage cannot be combined')
    root = args.project_root.resolve()
    cfg = load_train_config(root / args.config)
    if args.replay_workers is not None:
        if args.replay_workers < 0:
            parser.error('--replay-workers cannot be negative')
        cfg = replace(cfg, data=replace(cfg.data, num_workers=args.replay_workers))
    xut = cfg.model.xut
    overrides = {name: value for name in ('compile', 'block_compile', 'powlu_checkpoint', 'gradient_checkpointing')
                 if (value := getattr(args, name)) is not None}
    if args.compile is False:
        overrides['block_compile'] = False
    if overrides:
        cfg = replace(cfg, model=replace(cfg.model, xut=replace(xut, **overrides)))
    if args.vae_compile is not None:
        cfg = replace(cfg, model=replace(cfg.model, vae=replace(cfg.model.vae, compile=args.vae_compile)))
    device, rank, world = setup()
    try:
        if world != 2:
            raise ValueError('Use torchrun --nproc_per_node=2 for the dual-device benchmark')
        cfg = batch_overrides(cfg, args.micro_batch_size, args.grad_accum_steps, world)
        vae_compile = cfg.model.vae.kind == 'eq_sdxl' and cfg.model.vae.compile and device.type == 'cuda'
        block_compile = cfg.model.xut.block_compile and device.type == 'cuda'
        paths = cached_tars([root / p for p in args.cache], cfg.runtime.seed, args.max_tars)
        print(json.dumps({'event': 'prepare', 'rank': rank, 'micro': cfg.optim.micro_batch_size,
                          'accum': cfg.optim.grad_accum_steps, 'compile': cfg.model.xut.compile,
                          'block_compile': block_compile, 'precision': cfg.runtime.precision,
                          'vae_compile': vae_compile, 'block_checkpoint': cfg.model.xut.gradient_checkpointing,
                          'powlu_checkpoint': cfg.model.xut.powlu_checkpoint, 'tars': len(paths)}), flush=True)
        loader = make_loader(cfg, root, rank, world, paths)
        batches = list(islice(loader, cfg.optim.grad_accum_steps))
        del loader
        if len(batches) != cfg.optim.grad_accum_steps:
            raise RuntimeError('Replay did not produce a full optimizer update of real TAR batches')
        print(json.dumps({'event': 'replay_ready', 'rank': rank, 'length_min': min(min(b.lengths) for b in batches),
                          'length_max': max(max(b.lengths) for b in batches),
                          'length_mean': sum(sum(b.lengths) for b in batches) / (len(batches) * cfg.optim.micro_batch_size)}), flush=True)
        resume = root / args.resume if args.resume is not None else None
        state = read_trainer_state(resume) if resume is not None else None
        completed = state['step'] if state is not None else cfg.optim.freeze_base_steps if args.stage == 'B' else 0
        stage = 'B' if completed >= cfg.optim.freeze_base_steps else 'A'
        if args.stage is not None and stage != args.stage:
            raise ValueError(f'Stage {args.stage} is not enabled for this configuration')
        end = completed + 1 + args.timed_updates
        if end > cfg.optim.max_steps or (stage == 'A' and end > cfg.optim.freeze_base_steps):
            raise ValueError('Timed replay would cross the stage boundary or training horizon; use another checkpoint')
        run = create_run(cfg, root, resume, device, rank, state, completed_step=completed)
        if resume is not None:
            checkpoint_load(run, resume, rank, state)
        del state
        source = CudaPrefetcher(cycle(batches), device)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(12):
            if optimizer_update(run, source, cfg, completed + 1, False, []).applied:
                break
        else:
            raise FloatingPointError('Replay could not warm one successful optimizer update')
        torch.cuda.synchronize(device)
        dist.barrier()
        print(json.dumps({'event': 'warmup_done', 'rank': rank, 'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30,
                          'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30}), flush=True)
        totals = [0.0] * 5
        walls: list[float] = []
        for step in range(completed + 2, end + 1):
            begin = perf_counter()
            result = optimizer_update(run, source, cfg, step, True, [])
            torch.cuda.synchronize(device)
            wall = perf_counter() - begin
            if not result.applied:
                raise FloatingPointError(f'{cfg.runtime.precision.upper()} skipped timed optimizer update {step}')
            durations = stage_seconds(result)
            walls.append(wall)
            totals = [a + b for a, b in zip(totals, durations, strict=True)]
            print(json.dumps({'event': 'timed_update', 'rank': rank, 'step': step, 'seconds': wall}), flush=True)
        fields = torch.tensor([*totals, sum(walls), torch.cuda.max_memory_allocated(device) / 2**30,
                               torch.cuda.max_memory_reserved(device) / 2**30,
                               torch.cuda.memory_stats(device)['num_alloc_retries']], dtype=torch.float64, device=device)
        per_rank = [torch.empty_like(fields) for _ in range(world)]
        dist.all_gather(per_rank, fields)
        if rank == 0:
            rows = [t.tolist() for t in per_rank]
            slow = max(rows, key=lambda row: row[5])
            names = ('vae_sec', 'qwen_mcp_sec', 'xut_fwd_sec', 'bwd_sec', 'optim_sec')
            print(json.dumps({'event': 'replay_result', 'micro': cfg.optim.micro_batch_size,
                              'accum': cfg.optim.grad_accum_steps, 'global_batch': cfg.optim.global_batch_size,
                              'compile': cfg.model.xut.compile, 'block_compile': block_compile,
                              'vae_compile': vae_compile, 'timed_updates': args.timed_updates,
                              'stage': stage, 'start_step': completed, 'resumed': resume is not None,
                              'block_checkpoint': cfg.model.xut.gradient_checkpointing,
                              'powlu_checkpoint': cfg.model.xut.powlu_checkpoint,
                              'sec_per_step': slow[5] / args.timed_updates,
                              'images_per_second': args.timed_updates * cfg.optim.global_batch_size / slow[5],
                              **{key: slow[i] / args.timed_updates for i, key in enumerate(names)},
                              'peak_allocated_gib': max(row[6] for row in rows),
                              'peak_reserved_gib': max(row[7] for row in rows),
                              'alloc_retries': [int(row[8]) for row in rows]}, allow_nan=False), flush=True)
    except torch.OutOfMemoryError:
        print(json.dumps({'event': 'oom', 'rank': rank, 'micro': args.micro_batch_size,
                          'peak_allocated_gib': torch.cuda.max_memory_allocated(device) / 2**30,
                          'peak_reserved_gib': torch.cuda.max_memory_reserved(device) / 2**30,
                          'alloc_retries': torch.cuda.memory_stats(device)['num_alloc_retries']}), flush=True)
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
