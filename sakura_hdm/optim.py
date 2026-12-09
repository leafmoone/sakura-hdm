from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import math
import re
from typing import TypedDict, cast

import torch
from torch import nn  # type: ignore[import-not-found]
from torch.optim import Optimizer, _functional

from .config import OptimConfig
from .xut_flat import CrossAttention, FlatXUDiT, SelfAttention

_GROUPS = ('xut_cmuon', 'xut_adamw', 'latent_io_adamw', 'connector_adamw')
_EXPANDED_GROUPS = ('inserted_cmuon', 'inserted_adamw', 'ctx_proj_adamw')
_BASE_GROUPS = {'xut_cmuon', 'xut_adamw', 'latent_io_adamw'}
_LR_FALLBACKS = dict(zip(_EXPANDED_GROUPS, ('xut_cmuon', 'xut_adamw', 'xut_adamw'), strict=True))
_BLOCK = re.compile(r'model\.(?:backbone\.(?:enc|dec)_blocks\.\d+\.\d+|(?:prev|post)_tread_trns\.blocks\.\d+)\.(.+)\.weight')
_COUNTS = {'attn.qkv': 3, 'attn.out': 1, 'xattn.q': 1, 'xattn.kv': 2, 'xattn.out': 1, 'mlp.w12': 2, 'mlp.w3': 1}
_SHARED_MOD_PREFIXES = ('model.time_emb.', 'model.addon_info_embs_proj.', 'model.shared_adaln_')
_SHARED_MOD_LR_SCALE = 1.0 / 20.0
_QK_CLIP_TAU = 200.0


class Group(TypedDict):
    name: str
    params: list[nn.Parameter]
    chunks: list[int]
    lr_scales: list[float]
    lr: float
    momentum: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float


@dataclass(frozen=True)
class Chunk:
    param: nn.Parameter
    start: int
    rows: int


def cmuon_chunks(name: str) -> int:
    block = _BLOCK.fullmatch(name)
    return _COUNTS.get(block[1], 0) if block is not None else 0


def ns4(matrices: torch.Tensor) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    transpose = matrices.shape[-2] > matrices.shape[-1]
    x = matrices.float()
    if transpose:
        x = x.transpose(-1, -2)
    norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
    x = x / (norm * 1.01 + 1e-12)
    for _ in range(4):
        gram = torch.bmm(x, x.transpose(-1, -2))
        poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, poly, x, beta=a)
    if transpose:
        x = x.transpose(-1, -2)
    valid = (norm > 0) & norm.isfinite() & x.isfinite().all(dim=(-2, -1), keepdim=True) & (x.abs().amax(dim=(-2, -1), keepdim=True) <= 2.0)
    return torch.where(valid, x, 0.0)


@torch.no_grad()
def clear_qk_logits(dit: nn.Module) -> None:
    for mod in dit.modules():
        if isinstance(mod, (SelfAttention, CrossAttention)):
            mod.max_logits.clear()


@torch.no_grad()
def apply_qk_clip(dit: nn.Module, tau: float = _QK_CLIP_TAU) -> tuple[float, int]:
    """Kimi K2 Muon QK-Clip: rescale W_Q and W_K per head only when max attention logit exceeds tau."""
    attns = [m for m in dit.modules() if isinstance(m, (SelfAttention, CrossAttention))]
    recorded = [m for m in attns if m.max_logits]
    if not recorded:
        return 0.0, 0
    stacked = torch.stack([m.max_logits[0] for m in recorded])
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.MAX)
    worst = float(stacked.max().item())
    clipped_heads = 0
    for mod, hmax in zip(recorded, stacked.unbind(0), strict=True):
        mod.max_logits.clear()
        if isinstance(mod, SelfAttention):
            if not mod.qkv.weight.requires_grad:
                continue
        elif not (mod.q.weight.requires_grad and mod.kv.weight.requires_grad):
            continue
        over = hmax > tau
        if not over.any():
            continue
        clipped_heads += int(over.sum().item())
        gamma = (tau / hmax.clamp_min(tau)).sqrt()
        heads, dim_head = mod.head_shape
        if isinstance(mod, SelfAttention):
            w = mod.qkv.weight.view(3, heads, dim_head, -1)
            w[0].mul_(gamma[:, None, None])
            w[1].mul_(gamma[:, None, None])
        else:
            mod.q.weight.view(heads, dim_head, -1).mul_(gamma[:, None, None])
            mod.kv.weight.view(2, heads, dim_head, -1)[0].mul_(gamma[:, None, None])
    return worst, clipped_heads


def peak_lr(config: OptimConfig, group: str) -> float:
    value = getattr(config.peak_lrs, group)
    return getattr(config.peak_lrs, _LR_FALLBACKS[group]) if value is None else value


class HybridCMuon(Optimizer):
    def __init__(self, dit: nn.Module, connector: nn.Module, config: OptimConfig) -> None:
        inserted = dit.inserted_param_ids() if isinstance(dit, FlatXUDiT) else set()
        # The schedule can change on resume; only topology determines group membership.
        expanded = bool(inserted)
        names = _GROUPS + (_EXPANDED_GROUPS if expanded else ())
        groups: dict[str, Group] = {name: Group(name=name, params=[], chunks=[], lr_scales=[], lr=peak_lr(config, name),
                                               momentum=config.cmuon_momentum, weight_decay=config.weight_decay,
                                               betas=config.betas, eps=config.eps) for name in names}
        for name, p in dit.named_parameters():
            count = cmuon_chunks(name)
            if id(p) in inserted:
                route = 'inserted_cmuon' if count else 'inserted_adamw'
            elif expanded and name.startswith('model.ctx_proj.'):
                route = 'ctx_proj_adamw'
            else:
                route = 'xut_cmuon' if count else 'latent_io_adamw' if name.startswith(('model.in_patch.', 'model.out_patch.')) else 'xut_adamw'
            if count and (p.ndim != 2 or p.shape[0] % count):
                raise ValueError(f'Invalid CMuon matrix/chunk shape: {name}')
            groups[route]['params'].append(p)
            groups[route]['chunks'].append(count)
            groups[route]['lr_scales'].append(_SHARED_MOD_LR_SCALE if name.startswith(_SHARED_MOD_PREFIXES) else 1.0)
        groups['connector_adamw']['params'].extend(connector.parameters())
        groups['connector_adamw']['lr_scales'].extend(1.0 for _ in connector.parameters())
        if any(not groups[name]['params'] for name in _GROUPS):
            raise ValueError('Expected XUT CMuon, XUT AdamW, latent I/O AdamW and connector AdamW groups')
        if any(p.dtype != torch.float32 for group in groups.values() for p in group['params']):
            raise ValueError('HybridCMuon requires FP32 master parameters')
        super().__init__(cast(list[dict[str, object]], list(groups.values())), {})
        self.by_shape: dict[str, dict[tuple[int, int], list[Chunk]]] = {}
        for name, group in groups.items():
            if name.endswith('_cmuon'):
                by_shape: defaultdict[tuple[int, int], list[Chunk]] = defaultdict(list)
                for p, count in zip(group['params'], group['chunks'], strict=True):
                    rows, cols = p.shape[0] // count, p.shape[1]
                    by_shape[rows, cols].extend(Chunk(p, j * rows, rows) for j in range(count))
                self.by_shape[name] = dict(by_shape)
        self._dit = dit
        self._shared = {p for n, p in dit.named_parameters() if n.startswith(_SHARED_MOD_PREFIXES)}
        self.last_max_logit = 0.0
        self.last_clipped_heads = 0

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        saved = state_dict.get('param_groups')
        if not isinstance(saved, list) or [(g.get('name'), len(g['params'])) for g in saved] != [
            (g['name'], len(g['params'])) for g in self.param_groups
        ]:
            raise ValueError('Optimizer checkpoint parameter groups do not match this architecture')
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            typed = cast(Group, group)
            typed['lr_scales'] = [_SHARED_MOD_LR_SCALE if p in self._shared else 1.0 for p in typed['params']]
        for p, st in self.state.items():
            had_legacy_proj = ('mod_blocks' in st) or ('row_gain' in st)
            st.pop('mod_blocks', None)
            st.pop('row_gain', None)
            st.pop('transport_legacy', None)
            if 'step' in st and not torch.is_tensor(st['step']):
                st['step'] = torch.tensor(float(st['step']), dtype=torch.float32, device='cpu')
            if had_legacy_proj and 'exp_avg' in st:
                st['exp_avg'].zero_()

    def _adamw(self, group: Group) -> None:
        lr_scales = group.get('lr_scales')
        if lr_scales is None or len(lr_scales) != len(group['params']):
            lr_scales = [_SHARED_MOD_LR_SCALE if p in self._shared else 1.0 for p in group['params']]
            group['lr_scales'] = lr_scales
        buckets: dict[float, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = {}
        for p, lr_scale in zip(group['params'], lr_scales, strict=True):
            if not p.requires_grad or p.grad is None or lr_scale <= 0.0:
                continue
            if p.grad.is_sparse:
                raise ValueError('Hybrid AdamW requires dense gradients')
            state = self.state[p]
            if 'step' not in state:
                state['step'] = torch.zeros((), dtype=torch.float32, device='cpu')
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            bucket = buckets.setdefault(lr_scale, ([], [], [], [], []))
            bucket[0].append(p)
            bucket[1].append(p.grad)
            bucket[2].append(state['exp_avg'])
            bucket[3].append(state['exp_avg_sq'])
            bucket[4].append(state['step'])
        for lr_scale, (params, grads, avgs, sqs, steps) in buckets.items():
            _functional.adamw(params, grads, avgs, sqs, [], steps, foreach=True, fused=False, amsgrad=False,
                              beta1=group['betas'][0], beta2=group['betas'][1], lr=group['lr'] * lr_scale,
                              weight_decay=group['weight_decay'], eps=group['eps'], maximize=False)

    def _cmuon(self, group: Group) -> None:
        mu, lr, wd = group['momentum'], group['lr'], group['weight_decay']
        for p in group['params']:
            if not p.requires_grad or p.grad is None:
                continue
            if p.grad.is_sparse:
                raise ValueError('CMuon requires dense gradients')
            state = self.state[p]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(p)
            buf = state['momentum_buffer'] = state['momentum_buffer'].float()
            buf.lerp_(p.grad.float(), 1 - mu)
            p.mul_(1 - lr * wd)
        for (rows, cols), chunks in self.by_shape[group['name']].items():
            # Bound temporary FP32 workspaces independently of model depth.
            batch = max(1, min(16, 16_000_000 // (rows * cols)))
            active = [chunk for chunk in chunks if chunk.param.requires_grad and chunk.param.grad is not None]
            for start in range(0, len(active), batch):
                current = active[start:start + batch]
                directions: list[torch.Tensor] = []
                for chunk in current:
                    sl = slice(chunk.start, chunk.start + chunk.rows)
                    buf = self.state[chunk.param]['momentum_buffer'][sl]
                    directions.append(chunk.param.grad[sl].float().lerp(buf, mu))
                orthogonal = ns4(torch.stack(directions))
                alpha = -lr * 0.2 * math.sqrt(max(rows, cols))
                for chunk, patch in zip(current, orthogonal.unbind(), strict=True):
                    chunk.param[chunk.start:chunk.start + chunk.rows].add_(patch, alpha=alpha)

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            typed = cast(Group, group)
            if not typed['params'] or not typed['lr']:
                continue
            if typed['name'].endswith('_cmuon'):
                with torch.autocast(typed['params'][0].device.type, enabled=False):
                    self._cmuon(typed)
            else:
                self._adamw(typed)
        self.last_max_logit, self.last_clipped_heads = apply_qk_clip(self._dit)
        return loss


def set_cosine_lr(optimizer: HybridCMuon, config: OptimConfig, step: int) -> None:
    if config.lr_schedule == 'wsd':
        level = config.stable_lr_ratio
        decay_start = config.max_steps if config.decay_start_step is None else config.decay_start_step
        if step <= config.warmup_steps and config.warmup_steps:
            ratio = level * (step / config.warmup_steps)
        elif step <= decay_start:
            ratio = level
        else:
            progress = min(1.0, (step - decay_start) / max(1, config.max_steps - decay_start))
            ratio = config.min_lr_ratio + (level - config.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    elif step <= config.warmup_steps and config.warmup_steps:
        ratio = step / config.warmup_steps
    else:
        progress = min(1.0, (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps))
        ratio = config.min_lr_ratio + (1 - config.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    for group in optimizer.param_groups:
        name = group['name']
        base_warmup = 1.0
        if config.freeze_base_steps and name in _BASE_GROUPS:
            age = step - config.freeze_base_steps
            base_warmup = 0.0 if age <= 0 else min(1.0, age / max(1, config.warmup_steps))
        group['lr'] = peak_lr(config, name) * ratio * base_warmup
