from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import math
import re
from typing import TypedDict, cast

import torch
from torch import nn
from torch.optim import Optimizer, _functional

from .config import OptimConfig

_GROUPS = ('xut_cmuon', 'xut_adamw', 'latent_io_adamw', 'connector_adamw')
_BLOCK = re.compile(r'model\.(?:backbone\.(?:enc|dec)_blocks\.\d+\.\d+|(?:prev|post)_tread_trns\.blocks\.\d+)\.(.+)\.weight')
_COUNTS = {'attn.qkv': 3, 'attn.out': 1, 'xattn.q': 1, 'xattn.kv': 2, 'xattn.out': 1, 'mlp.w12': 2, 'mlp.w3': 1}
_SHARED_MOD_PREFIXES = ('model.time_emb.', 'model.addon_info_embs_proj.', 'model.shared_adaln_')
_SHARED_MOD_LR_SCALE = 1.0 / 20.0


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


# Optimizer state only: inference and the model checkpoint layout do not change.
_ZERO_AC_BUDGET = 0.05


def _mod_blocks(x: torch.Tensor, time_features: bool, widths: tuple[int, ...] = ()) -> tuple[torch.Tensor, ...]:
    # Preserve the old four fifths in each Fourier half (one segment elsewhere).
    view = x.unflatten(-1, (2 if time_features else 1, -1))
    width = view.shape[-1]
    old = 4 * width // 5
    return view.split(widths or ((old, width - old) if old else (width,)), dim=-1)


def _dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x * y).sum(dim=(-2, -1), keepdim=True)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)


def _unit(x: torch.Tensor, norm: torch.Tensor) -> torch.Tensor:
    return x / torch.where(norm > 0, norm, 1.0)


def _anchor_block(w: torch.Tensor, mean: torch.Tensor, row_norm: torch.Tensor,
                  width: int) -> tuple[torch.Tensor, ...]:
    u = _unit(mean, _norm(mean))
    c = _dot(w, u)
    r = _norm(w - c * u)
    # A sphere of radius zero is a point. Give numerically degenerate AC rows
    # a *ball*, not a minimum norm: no noise injection, but room to learn.
    ball = r <= 1e-12 + 8 * torch.finfo(w.dtype).eps * row_norm
    fraction = math.sqrt(w.shape[1] * w.shape[2] / width)
    cap = row_norm.clamp_min(1 / math.sqrt(3)) * (_ZERO_AC_BUDGET * fraction)
    return u, c, torch.where(ball, cap, r), ball


def _mod_block_step(w: torch.Tensor, grad: torch.Tensor, m: torch.Tensor, v: torch.Tensor,
                    anchor: tuple[torch.Tensor, ...], betas: tuple[float, float],
                    step_size: float, sqrt_bc2: float, eps: float, transport_legacy: bool) -> None:
    u, coeff, radius, ball = anchor
    q = w - _dot(w, u) * u
    q_norm = _norm(q)
    radial = _unit(q, q_norm)
    # load_state_dict can cast bool state to FP32 on load.
    sphere = ball == 0
    boundary = q_norm >= radius * (1 - 4 * torch.finfo(w.dtype).eps)

    def tangent(g: torch.Tensor) -> torch.Tensor:
        ac = g - _dot(g, u) * u
        component = _dot(ac, radial)
        # On a ball only remove directions whose *descent* points outwards.
        normal = torch.where(sphere | (boundary & (component < 0)), component, 0.)
        out = ac - normal * radial
        # Otherwise Adam can turn projection roundoff from a purely normal input
        # into a full-sized update. Compare per row, not to an absolute grad floor.
        roundoff = 8 * torch.finfo(g.dtype).eps * _norm(g)
        return torch.where(_norm(out) <= roundoff, 0., out)

    b1, b2 = betas
    g = tangent(grad)
    if transport_legacy:
        m.copy_(tangent(m))  # native moments are already transported at the end of each step
    m.lerp_(g, 1 - b1)
    v.mul_(b2).addcmul_(g, g, value=1 - b2)  # diagonal metric, not a tangent vector
    update = tangent(m / (v.sqrt() / sqrt_bc2 + eps))
    q.add_(update, alpha=-step_size)
    n = _norm(q)
    # For a regular sphere the step starts tangent: ||q + delta|| >= ||q||.
    # Never normalize a zero/cancelled proposal into a large arbitrary vector.
    ratio = radius / torch.where(n > 0, n, 1.)
    q = torch.where(sphere & (n < 0.5 * radius), radial * radius,
                    q * torch.where(sphere, ratio, ratio.clamp_max(1.)))
    w.copy_(coeff * u + q)
    # Store/checkpoint m in the new tangent space, not the one just left.
    length = _norm(q)
    radial = _unit(q, length)
    boundary = length >= radius * (1 - 4 * torch.finfo(w.dtype).eps)
    m.copy_(tangent(m))


def _shared_mod_means(model: nn.Module) -> dict[nn.Parameter, torch.Tensor]:
    # Fixed calibration distribution; not the instantaneous batch mean.
    time, addon = model.time_emb, model.addon_info_embs_proj
    t = torch.linspace(0.01, 0.99, 64, device=time.freqs.device, dtype=torch.float32)
    aspect = torch.ones_like(t[:, None])
    phase = (1000.0 * t[:, None]) * time.freqs.float()
    features = torch.cat((phase.cos(), phase.sin()), dim=-1)
    aspect_hidden = addon[1](addon[0](aspect))
    te = time.proj(features) + addon[2](aspect_hidden)
    means = {time.proj[0].weight: features.mean(0, keepdim=True),
             addon[2].weight: aspect_hidden.mean(0, keepdim=True)}
    for mod in (model.shared_adaln_attn, model.shared_adaln_xattn, model.shared_adaln_ffw):
        h = mod[0](te)
        means[mod[1].weight] = h.mean(0, keepdim=True)
        means[mod[3].weight] = mod[2](mod[1](h)).mean(0, keepdim=True)
    return means


class HybridCMuon(Optimizer):
    def __init__(self, dit: nn.Module, connector: nn.Module, config: OptimConfig) -> None:
        groups: dict[str, Group] = {name: Group(name=name, params=[], chunks=[], lr_scales=[], lr=getattr(config.peak_lrs, name),
                                               momentum=config.cmuon_momentum, weight_decay=config.weight_decay,
                                               betas=config.betas, eps=config.eps) for name in _GROUPS}
        for name, p in dit.named_parameters():
            count = cmuon_chunks(name)
            route = 'xut_cmuon' if count else 'latent_io_adamw' if name.startswith(('model.in_patch.', 'model.out_patch.')) else 'xut_adamw'
            if count and (p.ndim != 2 or p.shape[0] % count):
                raise ValueError(f'Invalid CMuon matrix/chunk shape: {name}')
            groups[route]['params'].append(p)
            groups[route]['chunks'].append(count)
            groups[route]['lr_scales'].append(_SHARED_MOD_LR_SCALE if name.startswith(_SHARED_MOD_PREFIXES) else 1.0)
        groups['connector_adamw']['params'].extend(connector.parameters())
        groups['connector_adamw']['lr_scales'].extend(1.0 for _ in connector.parameters())
        if any(not group['params'] for group in groups.values()):
            raise ValueError('Expected XUT CMuon, XUT AdamW, latent I/O AdamW and connector AdamW groups')
        if any(p.dtype != torch.float32 for group in groups.values() for p in group['params']):
            raise ValueError('HybridCMuon requires FP32 master parameters')
        super().__init__(cast(list[dict[str, object]], list(groups.values())), {})
        by_shape: defaultdict[tuple[int, int], list[Chunk]] = defaultdict(list)
        muon = groups['xut_cmuon']
        for p, count in zip(muon['params'], muon['chunks'], strict=True):
            rows, cols = p.shape[0] // count, p.shape[1]
            by_shape[rows, cols].extend(Chunk(p, j * rows, rows) for j in range(count))
        self.by_shape = dict(by_shape)
        self._core = dit.model
        self._shared = {p for n, p in dit.named_parameters() if n.startswith(_SHARED_MOD_PREFIXES)}
        self._wide = tuple(p for p in self._shared if p.ndim == 2 and p.shape[1] > 1)

    def _anchor_missing_blocks(self) -> None:
        # Snapshot all missing anchors together, before any conditioning weights move.
        with torch.autocast(self._core.time_emb.freqs.device.type, enabled=False):
            for p, mean in _shared_mod_means(self._core).items():
                st = self.state[p]
                if 'mod_blocks' in st:
                    continue
                time = p is self._core.time_emb.proj[0].weight
                row_norm = p.norm(dim=1)[:, None, None]
                st['mod_blocks'] = tuple(_anchor_block(w, h, row_norm, p.shape[1]) for w, h in
                                         zip(_mod_blocks(p, time), _mod_blocks(mean, time), strict=True))
                if 'exp_avg' in st:
                    st['step'] = int(st['step'])  # legacy non-capturable Adam counters are CPU scalars
                    st['transport_legacy'] = st['step'] > 0

    def _adamw(self, group: Group) -> None:
        params, grads, avgs, sqs, steps = [], [], [], [], []
        if group['name'] == 'xut_adamw' and any('mod_blocks' not in self.state[p] for p in self._wide):
            self._anchor_missing_blocks()
        if 'lr_scales' not in group:
            group['lr_scales'] = [_SHARED_MOD_LR_SCALE if p in self._shared else 1.0 for p in group['params']]
        for p, lr_scale in zip(group['params'], group['lr_scales'], strict=True):
            if p.grad is None or lr_scale <= 0.0:
                continue
            if p.grad.is_sparse:
                raise ValueError('Hybrid AdamW requires dense gradients')
            state = self.state[p]
            if p in self._shared and 'mod_blocks' not in state:
                continue  # these tensors have no trainable tangent direction
            if 'step' not in state:
                state['step'] = 0 if p in self._shared else torch.zeros((), dtype=torch.float32, device='cpu')
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            if p in self._shared:
                t = state['step'] = state['step'] + 1
                legacy = state.pop('transport_legacy', False)
                b1, b2 = group['betas']
                time = p is self._core.time_emb.proj[0].weight
                widths = tuple(u.shape[-1] for u, *_ in state['mod_blocks'])
                blocks = (_mod_blocks(x, time, widths) for x in (p, p.grad, state['exp_avg'], state['exp_avg_sq']))
                for w, grad, m, v, anchor in zip(*blocks, state['mod_blocks'], strict=True):
                    _mod_block_step(w, grad, m, v, anchor, (b1, b2), group['lr'] * lr_scale / (1 - b1**t),
                                    math.sqrt(1 - b2**t), group['eps'], legacy)
                continue
            params.append(p)
            grads.append(p.grad)
            avgs.append(state['exp_avg'])
            sqs.append(state['exp_avg_sq'])
            steps.append(state['step'])
        if params:
            _functional.adamw(params, grads, avgs, sqs, [], steps, foreach=True, fused=False, amsgrad=False,
                              beta1=group['betas'][0], beta2=group['betas'][1], lr=group['lr'],
                              weight_decay=group['weight_decay'], eps=group['eps'], maximize=False)

    def _cmuon(self, group: Group) -> None:
        mu, lr, wd = group['momentum'], group['lr'], group['weight_decay']
        for p in group['params']:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise ValueError('CMuon requires dense gradients')
            state = self.state[p]
            if 'momentum_buffer' not in state:
                state['momentum_buffer'] = torch.zeros_like(p)
            buf = state['momentum_buffer'] = state['momentum_buffer'].float()
            buf.lerp_(p.grad.float(), 1 - mu)
            p.mul_(1 - lr * wd)
        for (rows, cols), chunks in self.by_shape.items():
            # Bound temporary FP32 workspaces independently of model depth.
            batch = max(1, min(16, 16_000_000 // (rows * cols)))
            active = [chunk for chunk in chunks if chunk.param.grad is not None]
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
            if typed['name'] == 'xut_cmuon':
                with torch.autocast(typed['params'][0].device.type, enabled=False):
                    self._cmuon(typed)
            else:
                self._adamw(typed)
        return loss


def set_cosine_lr(optimizer: HybridCMuon, config: OptimConfig, step: int) -> None:
    if step <= config.warmup_steps and config.warmup_steps:
        ratio = step / config.warmup_steps
    else:
        progress = min(1.0, (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps))
        ratio = config.min_lr_ratio + (1 - config.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
    for group in optimizer.param_groups:
        group['lr'] = getattr(config.peak_lrs, group['name']) * ratio
