"""Run with torchrun -m scripts.train --project-root ... --config ... ."""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from time import perf_counter
from typing import NotRequired, TypedDict

os.environ.setdefault('PYTORCH_ALLOC_CONF', 'garbage_collection_threshold:0.8,max_split_size_mb:256')

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from safetensors.torch import load_file, save_file

from sakura_hdm.config import TrainConfig, load_train_config
from sakura_hdm.connector import SimpleTokenConnector
from sakura_hdm.data import CudaPrefetcher, PreparedMicroBatch, make_loader
from sakura_hdm.optim import HybridCMuon, clear_qk_logits, set_cosine_lr
from sakura_hdm.sample import reservoir_add, save_preview
from sakura_hdm.text_encoder import FrozenQwenTextEncoder
from sakura_hdm.vae import FrozenVae, load_vae
from sakura_hdm.xut_flat import FlatXUDiT, load_depth_expanded_weights, transfer_widened_weights


class Trainable(nn.Module):
    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.connector = SimpleTokenConnector(config.model.connector)
        self.dit = FlatXUDiT(config.model.xut)

    def forward(self, hidden: tuple[torch.Tensor, ...], noisy: torch.Tensor, t: torch.Tensor,
                lengths: tuple[int, ...], pos: torch.Tensor, aspect: torch.Tensor,
                connector_done: torch.cuda.Event | None) -> torch.Tensor:
        text = self.connector(hidden)
        if connector_done is not None:
            connector_done.record()
        return self.dit(noisy, t, text, lengths, pos, aspect)


@dataclass
class Run:
    device: torch.device
    model: Trainable
    ddp: DistributedDataParallel
    qwen: FrozenQwenTextEncoder
    vae: FrozenVae
    optimizer: HybridCMuon
    scaler: torch.amp.GradScaler
    base_trainable: bool
    resume_contract: dict[str, object]


@dataclass(frozen=True)
class Update:
    applied: bool
    loss: torch.Tensor
    grad_norm: torch.Tensor
    markers: list[tuple[torch.cuda.Event, ...]]
    opt_markers: tuple[torch.cuda.Event, torch.cuda.Event] | None
    max_tokens: int
    min_tokens: int


class TrainerState(TypedDict):
    step: int
    optimizer: dict[str, object]
    scaler: dict[str, object]
    rng: list[tuple[torch.Tensor, torch.Tensor]]
    reservoir: list[str]
    reservoir_seen: int
    reservoir_rng: object
    resume_contract: NotRequired[dict[str, object]]


def setup() -> tuple[torch.device, int, int]:
    if not torch.cuda.is_available() or 'LOCAL_RANK' not in os.environ:
        raise RuntimeError('Launch via torchrun with one process per CUDA/HIP device')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    return device, dist.get_rank(), dist.get_world_size()


def base_trainable(config: TrainConfig, completed_step: int) -> bool:
    if completed_step < 0:
        raise ValueError('Completed update count cannot be negative')
    return completed_step >= config.optim.freeze_base_steps


def wrap_ddp(model: Trainable, config: TrainConfig, device: torch.device) -> DistributedDataParallel:
    return DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None,
                                   gradient_as_bucket_view=config.runtime.ddp_bucket_view)


def enter_update_stage(run: Run, config: TrainConfig, completed_step: int) -> None:
    enabled = base_trainable(config, completed_step)
    if enabled == run.base_trainable:
        return
    run.optimizer.zero_grad(set_to_none=True)
    # DDP captures the trainable parameter set at construction. Retire its old reducer hooks first.
    run.ddp.reducer._remove_autograd_hooks()
    del run.ddp
    run.model.dit.set_base_trainable(enabled)
    run.ddp = wrap_ddp(run.model, config, run.device)
    run.base_trainable = enabled


def resume_contract(config: TrainConfig) -> dict[str, object]:
    x = config.model.xut
    return {'init_mode': x.init_mode, 'vae': config.model.vae.kind, 'patch_size': x.patch_size,
            'official_residual': x.official_residual, 'official_skip': x.official_skip,
            'official_unpatch': x.official_unpatch, 'clamp_adaln_gate': x.clamp_adaln_gate,
            'base_enc_blocks': x.base_enc_blocks, 'base_dec_blocks': x.base_dec_blocks}


def create_run(config: TrainConfig, root: Path, resume: Path | None, device: torch.device, rank: int,
               state: TrainerState | None = None, *, completed_step: int = 0) -> Run:
    contract = resume_contract(config)
    step = completed_step
    if resume is not None:
        state = read_trainer_state(resume) if state is None else state
        saved = state.get('resume_contract')
        # Older draft checkpoints stored the freeze schedule alongside structural fields.
        if saved is not None:
            saved = {key: value for key, value in saved.items() if key != 'freeze_base_steps'}
        legacy = config.model.xut.init_mode == 'widen'
        if saved != contract and not (saved is None and legacy):
            raise ValueError('Checkpoint architecture does not match the run configuration')
        step = state['step']
    enabled = base_trainable(config, step)
    torch.manual_seed(config.runtime.seed)
    model = Trainable(config)
    if resume is None:
        weights = root / config.paths.xut_init_dir / 'diffusion_pytorch_model.safetensors'
        if config.model.xut.init_mode == 'depth_expand':
            load_depth_expanded_weights(weights, model.dit)
        else:
            transfer_widened_weights(weights, model.dit)
    else:
        model.load_state_dict(load_file(resume / 'trainable.safetensors', device='cpu'), strict=True)
    model.to(device=device, dtype=torch.float32)
    model.dit.set_base_trainable(enabled)
    if config.model.xut.block_compile and device.type == 'cuda':
        model.dit.compile_blocks()
    ddp = wrap_ddp(model, config, device)
    qwen = FrozenQwenTextEncoder(root / config.paths.qwen_dir, config.model.qwen, config.model.connector, device)
    vae = load_vae(config, root, device)
    optimizer = HybridCMuon(model.dit, model.connector, config.optim)
    scaler = torch.amp.GradScaler('cuda', init_scale=64.0, growth_interval=2000,
                                  enabled=(config.runtime.precision == 'fp16'))
    torch.manual_seed(config.runtime.seed + rank)
    return Run(device, model, ddp, qwen, vae, optimizer, scaler, enabled, contract)


def flow_inputs(clean: torch.Tensor, mean: float, std: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    t = (torch.randn(clean.shape[0], dtype=torch.float32, device=clean.device) * std + mean).sigmoid()
    sigma = t[:, None, None, None]
    noise = torch.randn_like(clean, dtype=torch.float32)
    return t, (1 - sigma) * clean + sigma * noise, noise - clean


def marker() -> torch.cuda.Event:
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def optimizer_update(run: Run, source: Iterator[PreparedMicroBatch], config: TrainConfig, step: int,
                     timed: bool, prompts: list[str]) -> Update:
    enter_update_stage(run, config, step - 1)
    run.optimizer.zero_grad(set_to_none=True)
    clear_qk_logits(run.model.dit)
    set_cosine_lr(run.optimizer, config.optim, step)
    accum = config.optim.grad_accum_steps
    amp_dtype = torch.bfloat16 if config.runtime.precision == 'bf16' else torch.float16
    mean_loss = torch.zeros((), device=run.device, dtype=torch.float32)
    timings: list[tuple[torch.cuda.Event, ...]] = []
    max_tokens = 0
    min_tokens = config.model.qwen.max_tokens
    for i in range(accum):
        batch = next(source)
        prompts.extend(batch.prompts)
        max_tokens = max(max_tokens, max(batch.lengths))
        min_tokens = min(min_tokens, min(batch.lengths))
        events: list[torch.cuda.Event] = [marker()] if timed else []
        clean = run.vae.encode_uint8_to_fp32(batch.pixels_uint8)
        if timed:
            events.append(marker())
        hidden = run.qwen(batch.input_ids, None, batch.lengths)
        text_lengths = run.qwen.output_lengths(batch.lengths)
        t, noisy, target = flow_inputs(clean, config.flow.logit_mean, config.flow.logit_std)
        connector_done = torch.cuda.Event(enable_timing=True) if timed else None
        with run.ddp.no_sync() if i + 1 < accum else nullcontext():
            with torch.autocast('cuda', dtype=amp_dtype):
                pred = run.ddp(hidden, noisy, t, text_lengths, batch.pos_map, batch.aspect_ratio, connector_done)
            if connector_done is not None:
                events.append(connector_done)
            loss = F.mse_loss(pred.float(), target.float()) / accum
            if timed:
                events.append(marker())
            run.scaler.scale(loss).backward()
        if timed:
            events.append(marker())
            timings.append(tuple(events))
        mean_loss.add_(loss.detach())
        del batch, clean, hidden, noisy, target, pred, loss
    opt_start = marker() if timed else None
    run.scaler.unscale_(run.optimizer)
    norm = nn.utils.clip_grad_norm_(run.model.parameters(), config.optim.grad_clip, foreach=True)
    # The loss is local to each rank; all ranks must make the same update decision.
    finite = (torch.isfinite(norm) & torch.isfinite(mean_loss)).to(torch.int32)
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    applied = bool(finite.item())
    if run.scaler.is_enabled():
        before = run.scaler.get_scale()
        if applied:
            run.scaler.step(run.optimizer)
            run.scaler.update()
            applied = run.scaler.get_scale() >= before
        else:
            run.scaler.update(new_scale=before * run.scaler.get_backoff_factor())
    elif applied:
        run.optimizer.step()
    opt_events = (opt_start, marker()) if opt_start is not None else None
    return Update(applied, mean_loss, norm, timings, opt_events, max_tokens, min_tokens)


def write_checkpoint(model: nn.Module, state: TrainerState, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.checkpoint-', dir=target.parent))
    try:
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, temporary / 'trainable.safetensors')
        torch.save(state, temporary / 'trainer.pt')
        temporary.rename(target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def read_trainer_state(path: Path) -> TrainerState:
    return torch.load(path / 'trainer.pt', map_location='cpu', weights_only=True)


def prune_checkpoints(parent: Path, keep_last: int) -> None:
    saved = sorted((p for p in parent.iterdir() if p.is_dir() and not p.is_symlink() and re.fullmatch(r'step-\d{6,}', p.name)),
                   key=lambda p: int(p.name[5:]))
    for old in saved[:-keep_last]:
        shutil.rmtree(old)


def checkpoint_save(run: Run, output: Path, step: int, rank: int, world: int, prompts: list[str], seen: int,
                    rng: random.Random, keep_last: int) -> Path:
    states: list[tuple[torch.Tensor, torch.Tensor]] = [None] * world  # type: ignore[list-item]
    dist.all_gather_object(states, (torch.get_rng_state(), torch.cuda.get_rng_state(run.device)))
    parent = output / 'checkpoints'
    target = parent / f'step-{step:06d}'
    failure: list[str | None] = [None]
    if rank == 0:
        try:
            state = TrainerState(step=step, optimizer=run.optimizer.state_dict(), scaler=run.scaler.state_dict(),
                                 rng=states, reservoir=prompts, reservoir_seen=seen, reservoir_rng=rng.getstate(),
                                 resume_contract=run.resume_contract)
            write_checkpoint(run.model, state, target)
            prune_checkpoints(parent, keep_last)
        except OSError as error:
            failure[0] = str(error)
    dist.broadcast_object_list(failure, src=0)
    if failure[0] is not None:
        raise OSError(f'Checkpoint {target}: {failure[0]}')
    return target


def checkpoint_load(run: Run, path: Path, rank: int, state: TrainerState | None = None) -> TrainerState:
    state = read_trainer_state(path) if state is None else state
    run.optimizer.load_state_dict(state['optimizer'])
    run.scaler.load_state_dict(state['scaler'])
    if rank < len(state['rng']):
        cpu, gpu = state['rng'][rank]
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu, run.device)
    return state


def batch_overrides(config: TrainConfig, micro: int | None, accum: int | None, world: int) -> TrainConfig:
    if micro is None and accum is None:
        actual = world * config.optim.micro_batch_size * config.optim.grad_accum_steps
        if config.optim.global_batch_size != actual:
            raise ValueError(f'Configured global batch {config.optim.global_batch_size} does not match torchrun world × micro × accum = {actual}')
        return config
    m = config.optim.micro_batch_size if micro is None else micro
    a = max(1, round(config.optim.global_batch_size / (m * world))) if accum is None and m > 0 else accum
    if m < 1 or a is None or a < 1:
        raise ValueError('Microbatch size and accumulation must both be positive')
    return replace(config, optim=replace(config.optim, micro_batch_size=m, grad_accum_steps=a, global_batch_size=m * a * world))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--stop-step', type=int, help='Stop at this absolute update without changing the LR horizon')
    parser.add_argument('--micro-batch-size', type=int)
    parser.add_argument('--grad-accum-steps', type=int)
    parser.add_argument('--sds-socket', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--compile', action=argparse.BooleanOptionalAction,
                        help='Override XUT compilation; --no-compile disables pointwise and block compilation')
    parser.add_argument('--save-last', action='store_true')
    parser.add_argument('--sample-last', action='store_true')
    parser.add_argument('--initial-preview-prompt', action='append', default=[],
                        help='Use fixed prompts for previews, including step 0; repeat to add prompts')
    parser.add_argument('--log-every-step', action='store_true')
    parser.add_argument('--swanlab-mode', choices=('online', 'offline', 'disabled'))
    args = parser.parse_args()
    if args.initial_preview_prompt and (args.resume is not None or any(not p.strip() for p in args.initial_preview_prompt)):
        parser.error('--initial-preview-prompt requires a fresh run and nonempty prompts')
    root = args.project_root.resolve()
    config = load_train_config(root / args.config)
    config = replace(config, paths=replace(config.paths, sds_socket=args.sds_socket or config.paths.sds_socket,
                                          output_dir=args.output_dir or config.paths.output_dir))
    if args.compile is not None:
        xut = replace(config.model.xut, compile=args.compile,
                      block_compile=args.compile and config.model.xut.block_compile)
        config = replace(config, model=replace(config.model, xut=xut))
    output = root / config.paths.output_dir
    resume = root / args.resume if args.resume is not None else None
    stop_step = config.optim.max_steps if args.stop_step is None else args.stop_step
    if not 1 <= stop_step <= config.optim.max_steps:
        parser.error('--stop-step must be within the configured training horizon')
    device, rank, world = setup()
    try:
        config = batch_overrides(config, args.micro_batch_size, args.grad_accum_steps, world)
        state = read_trainer_state(resume) if resume is not None else None
        run = create_run(config, root, resume, device, rank, state)
        reservoir: list[str] = []
        rng = random.Random(config.runtime.seed)
        step, seen = 0, 0
        if resume is not None:
            state = checkpoint_load(run, resume, rank, state)
            step, seen, reservoir = state['step'], state['reservoir_seen'], state['reservoir']
            rng.setstate(state['reservoir_rng'])
            del state
        if stop_step <= step:
            raise ValueError(f'Resume checkpoint is already at step {step}; --stop-step must be later')
        swan = None
        mode = args.swanlab_mode or config.runtime.swanlab_mode
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        if rank == 0 and mode != 'disabled':
            import swanlab
            settings = swanlab.Settings(
                interactive=False,
                terminal=swanlab.Settings.Terminal(proxy_type='none'),
                probe=swanlab.Settings.Probe(
                    hardware=False, runtime=False, requirements=False,
                    conda=False, git=False, monitor=False, swanlab=False,
                ),
            )
            swan_run = swanlab.init(
                project=config.runtime.swanlab_project,
                name=output.name,
                mode=mode,
                logdir=str(output / 'swanlab'),
                on_online_error='offline',
                settings=settings,
            )
            print(f'SWANLAB mode={swan_run.mode} id={swan_run.id}' + (f' url={swan_run.url}' if swan_run.mode == 'online' else ''), flush=True)
            swan = swanlab
        try:
            if rank == 0:
                print(json.dumps({'event': 'start', 'resume_step': step, 'global_batch': config.optim.global_batch_size,
                                  'micro': config.optim.micro_batch_size, 'accum': config.optim.grad_accum_steps,
                                  'precision': config.runtime.precision, 'grad_scaler': run.scaler.is_enabled(),
                                  'base_trainable': run.base_trainable, 'freeze_base_steps': config.optim.freeze_base_steps,
                                  'attention_stat': 'max softmax LSE on HIP FlashAttention; max logit in fallback',
                                  'data_stream': 'live SDS; worker buffers are not restored'}), flush=True)
            if args.initial_preview_prompt:
                if rank == 0:
                    grid = save_preview(run.model.dit, run.model.connector, run.qwen, run.vae,
                                        args.initial_preview_prompt, config, root, output, 0, device)
                    print(f'PREVIEW {grid}', flush=True)
                dist.barrier()
            source = CudaPrefetcher(make_loader(config, root, rank, world, ()), device)
            failed = 0
            while step < stop_step:
                tick = perf_counter()
                prompts: list[str] = []
                was_trainable = run.base_trainable
                update = optimizer_update(run, source, config, step + 1, False, prompts)
                if rank == 0 and run.base_trainable != was_trainable:
                    print(json.dumps({'event': 'unfreeze_base', 'next_step': step + 1}), flush=True)
                if not update.applied:
                    failed += 1
                    if rank == 0:
                        retry = f'retrying at scale {run.scaler.get_scale()}' if run.scaler.is_enabled() else 'retrying without loss scaling'
                        print(f'{config.runtime.precision.upper()} overflow before update {step + 1}, {retry}', flush=True)
                    if failed >= 12:
                        raise FloatingPointError(f'{config.runtime.precision.upper()} repeatedly skipped optimizer updates')
                    continue
                failed = 0
                step += 1
                if rank == 0:
                    seen = reservoir_add(reservoir, prompts, seen, config.runtime.sample_count, rng)
                r = config.runtime
                if args.log_every_step or step % r.log_every_steps == 0 or step == stop_step:
                    stats = torch.stack((update.loss.detach(), update.grad_norm.detach()))
                    dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                    seconds = torch.tensor(perf_counter() - tick, device=device, dtype=torch.float64)
                    dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
                    if rank == 0:
                        loss, grad = (stats / world).tolist()
                        wall = seconds.item()
                        metrics = {'loss': loss, 'grad_norm': grad, 'sec_per_step': wall, 'images_per_second': config.optim.global_batch_size / wall,
                                   'max_attn_logit': run.optimizer.last_max_logit, 'qk_clipped_heads': run.optimizer.last_clipped_heads}
                        lrs = {group['name']: group['lr'] for group in run.optimizer.param_groups}
                        metrics.update(lr_xut_cmuon=lrs['xut_cmuon'], lr_xut_adamw=lrs['xut_adamw'],
                                       lr_latent_io=lrs['latent_io_adamw'], lr_connector=lrs['connector_adamw'])
                        metrics.update({f'lr_{name}': lrs[name] for name in ('inserted_cmuon', 'inserted_adamw', 'ctx_proj_adamw') if name in lrs})
                        record = json.dumps({'event': 'step', 'step': step, 'base_trainable': run.base_trainable, **metrics}, allow_nan=False)
                        with (output / 'metrics.jsonl').open('a', encoding='utf-8') as metrics_file:
                            metrics_file.write(record + '\n')
                        print(record, flush=True)
                        if swan is not None:
                            swan.log(metrics, step=step)
                save = step % r.save_every_steps == 0 or (args.save_last and step == stop_step)
                sample = step % r.sample_every_steps == 0 or (args.sample_last and step == stop_step)
                if save or sample:
                    run.optimizer.zero_grad(set_to_none=True)
                if save:
                    checkpoint = checkpoint_save(run, output, step, rank, world, reservoir, seen, rng, r.keep_last_checkpoints)
                    if rank == 0:
                        print(f'CHECKPOINT {checkpoint}', flush=True)
                if sample:
                    if rank == 0:
                        grid = save_preview(run.model.dit, run.model.connector, run.qwen, run.vae,
                                            args.initial_preview_prompt or reservoir, config, root, output, step, device)
                        print(f'PREVIEW {grid}', flush=True)
                        if swan is not None:
                            swan.log({'samples/grid': swan.Image(str(grid))}, step=step)
                    dist.barrier()
        finally:
            if swan is not None:
                swan.finish()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
