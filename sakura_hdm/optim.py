from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import math
import re
from typing import TypedDict, cast

import torch
from torch import nn
from torch.nn import functional as F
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


def _mod_col_slices(cols: int) -> tuple[slice, ...]:
    if cols == 1280:
        return (slice(0, 1024), slice(1024, 1280))
    if cols == 5120:
        return (slice(0, 4096), slice(4096, 5120))
    return (slice(0, cols),)


@torch.no_grad()
def _shared_mod_dc_dirs(dit: nn.Module) -> dict[nn.Parameter, torch.Tensor]:
    model = getattr(dit, 'model', dit)
    time_emb = getattr(model, 'time_emb', None)
    addon = getattr(model, 'addon_info_embs_proj', None)
    if time_emb is None or addon is None:
        return {}
    ref = time_emb.proj[0].weight
    t_grid = torch.linspace(0.01, 0.99, 64, device=ref.device, dtype=torch.float32)
    aspect_grid = torch.ones(64, 1, device=ref.device, dtype=ref.dtype)
    phase = (1000.0 * t_grid[:, None]) * time_emb.freqs.float()
    in_t0 = torch.cat((phase.cos(), phase.sin()), dim=-1)
    u_t0 = in_t0.mean(dim=0, keepdim=True).cpu()
    in_a2 = F.mish(addon[0](aspect_grid)).float()
    u_a2 = in_a2.mean(dim=0, keepdim=True).cpu()
    te = time_emb(t_grid).to(ref.dtype) + addon(aspect_grid)
    raw: dict[nn.Parameter, torch.Tensor] = {
        time_emb.proj[0].weight: u_t0,
        addon[2].weight: u_a2,
    }
    for aln in ('attn', 'xattn', 'ffw'):
        mod = getattr(model, f'shared_adaln_{aln}', None)
        if mod is not None:
            h0 = mod[0](te)
            h2 = mod[2](mod[1](h0))
            raw[mod[1].weight] = h0.float().mean(dim=0, keepdim=True).cpu()
            raw[mod[3].weight] = h2.float().mean(dim=0, keepdim=True).cpu()
    dirs: dict[nn.Parameter, torch.Tensor] = {}
    for p, vec in raw.items():
        normed = torch.zeros_like(vec)
        for sl in _mod_col_slices(vec.shape[-1]):
            normed[:, sl] = F.normalize(vec[:, sl], dim=-1)
        dirs[p] = normed
    return dirs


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
        self._dc_dirs = _shared_mod_dc_dirs(dit)

    def _adamw(self, group: Group) -> None:
        buckets: defaultdict[float, tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]] = defaultdict(lambda: ([], [], [], [], []))
        scales = group.get('lr_scales') or [1.0] * len(group['params'])
        for p, lr_scale in zip(group['params'], scales, strict=True):
            if p.grad is None or lr_scale <= 0.0:
                continue
            if p.grad.is_sparse:
                raise ValueError('Hybrid AdamW requires dense gradients')
            state = self.state[p]
            if not state:
                state['step'] = torch.zeros((), dtype=torch.float32, device='cpu')
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            if lr_scale < 1.0:
                if 'row_gain' not in state:
                    state['row_gain'] = p.detach().float().norm(dim=-1, keepdim=True) if p.ndim >= 2 else p.detach().float().clone()
                u_dc = self._dc_dirs.get(p)
                if u_dc is not None and ('dc_dir' not in state or 'dc_coeff' not in state or 'orth_gain' not in state):
                    w = p.detach().float()
                    u = u_dc.to(device=w.device, dtype=torch.float32)
                    slices = _mod_col_slices(w.shape[-1])
                    coeffs = [w[:, sl] @ u[:, sl].T for sl in slices]
                    orths = [(w[:, sl] - c @ u[:, sl]).norm(dim=-1, keepdim=True).clamp_min(1e-12) for sl, c in zip(slices, coeffs)]
                    state['dc_dir'] = u_dc.clone()
                    state['dc_coeff'] = torch.cat(coeffs, dim=-1).cpu()
                    state['orth_gain'] = torch.cat(orths, dim=-1).cpu()
            params, grads, avgs, sqs, steps = buckets[float(lr_scale)]
            params.append(p)
            grads.append(p.grad)
            avgs.append(state['exp_avg'])
            sqs.append(state['exp_avg_sq'])
            steps.append(state['step'])
        for lr_scale, (params, grads, avgs, sqs, steps) in buckets.items():
            wd = 0.0 if lr_scale < 1.0 else group['weight_decay']
            _functional.adamw(params, grads, avgs, sqs, [], steps, foreach=True, fused=False, amsgrad=False,
                              beta1=group['betas'][0], beta2=group['betas'][1], lr=group['lr'] * lr_scale,
                              weight_decay=wd, eps=group['eps'], maximize=False)
            if lr_scale < 1.0:
                for p in params:
                    st = self.state[p]
                    if p.ndim >= 2 and 'dc_dir' in st and 'dc_coeff' in st and 'orth_gain' in st:
                        u = st['dc_dir'].to(device=p.device, dtype=p.dtype)
                        coeff_all = st['dc_coeff'].to(device=p.device, dtype=p.dtype)
                        orth_all = st['orth_gain'].to(device=p.device, dtype=p.dtype)
                        for idx, sl in enumerate(_mod_col_slices(p.shape[-1])):
                            u_sl = u[:, sl]
                            c_sl = coeff_all[:, idx:idx + 1]
                            g_sl = orth_all[:, idx:idx + 1]
                            w_sl = p[:, sl]
                            orth = w_sl - (w_sl @ u_sl.T) @ u_sl
                            w_sl.copy_(c_sl @ u_sl + orth * (g_sl / orth.norm(dim=-1, keepdim=True).clamp_min(1e-12)))
                    elif p.ndim >= 2:
                        gain = st['row_gain'].to(device=p.device, dtype=p.dtype)
                        p.mul_(gain / p.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                    else:
                        gain = st['row_gain'].to(device=p.device, dtype=p.dtype)
                        p.copy_(gain)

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
