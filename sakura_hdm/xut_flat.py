"""Native 2D flat-token XUT with checkpoint-compatible parameter names."""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import accumulate
import math
from pathlib import Path
import re
from typing import Callable, TypeVar

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import XutConfig

Modulation = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Modulations = tuple[Modulation, ...]
Function = TypeVar('Function', bound=Callable[..., torch.Tensor])


@lru_cache(maxsize=8)
def pointwise(fn: Function, enabled: bool) -> Function:
    return torch.compile(fn, dynamic=True, fullgraph=True) if enabled else fn


def apply_adaln(normed: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    return normed * scale + shift


def gated_residual(x: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return x.float() + branch.float() * gate.float()


def expand_modulations(packed: torch.Tensor, ids: torch.Tensor, compute_dtype: torch.dtype) -> Modulations:
    # Keep per-sample gradient sums and residual gates in FP32.
    with torch.autocast(packed.device.type, enabled=False):
        selector = (ids[:, None] == torch.arange(packed.shape[0], device=ids.device)).float()
        sa, ha, ga, sx, hx, gx, sf, hf, gf = (selector @ packed.float()).chunk(9, dim=-1)
    return ((sa.to(compute_dtype), ha.to(compute_dtype), ga),
            (sx.to(compute_dtype), hx.to(compute_dtype), gx),
            (sf.to(compute_dtype), hf.to(compute_dtype), gf))


def axial_rope(x: torch.Tensor, pos: torch.Tensor, log_freqs: torch.Tensor) -> torch.Tensor:
    phase = (pos[:, None, None, :].float() * log_freqs.float().exp()).flatten(-2)
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cos, sin = phase.cos(), phase.sin()
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2).to(x.dtype)


def powlu_mul(w12_out: torch.Tensor, m: float) -> torch.Tensor:
    gate, val = w12_out.chunk(2, dim=-1)
    gf = gate.float()
    pos = gf.clamp_min(1e-6)
    act = torch.where(gf > 0, pos.pow(m / (pos.sqrt() + 1.0)) * torch.sigmoid(gf), F.silu(gf))
    product = act * val.float()
    return (product.clamp(-65504.0, 65504.0) if w12_out.dtype == torch.float16 else product).to(w12_out.dtype)


@dataclass(frozen=True)
class FlatLayout:
    lengths: tuple[int, ...]
    cu_seqlens: torch.Tensor
    image_indices: torch.Tensor
    text_indices: torch.Tensor
    sample_ids: torch.Tensor
    max_seqlen: int


def make_layout(img_len: int, text_lengths: tuple[int, ...], device: torch.device) -> FlatLayout:
    lengths = tuple(img_len + n for n in text_lengths)
    cu = torch.tensor(tuple(accumulate(lengths, initial=0)), dtype=torch.int32, device='cpu').to(device, non_blocking=True)
    starts = cu[:-1].to(torch.long)
    img = starts[:, None] + torch.arange(img_len, device=device)
    rows = torch.arange(len(text_lengths), device=device)
    n_txt = sum(text_lengths)
    n_total = n_txt + img_len * len(text_lengths)
    txt_len = cu.diff().to(torch.long) - img_len
    txt = torch.arange(n_txt, device=device) + (torch.repeat_interleave(rows, txt_len, output_size=n_txt) + 1) * img_len
    ids = torch.repeat_interleave(rows, txt_len + img_len, output_size=n_total)
    return FlatLayout(lengths, cu, img, txt, ids, max(lengths))


@torch.compiler.disable
def varlen_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layout: FlatLayout,
                     max_logits: list[torch.Tensor] | None = None) -> torch.Tensor:
    if q.is_cuda:
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise TypeError('CUDA/HIP XUT attention requires FP16 or BF16 autocast')
        from flash_attn import flash_attn_varlen_func
        # DAS backward needs dense token strides, not qkv projection views.
        if max_logits is not None:
            out, lse, _ = flash_attn_varlen_func(q.contiguous(), k.contiguous(), v.contiguous(),
                                                 layout.cu_seqlens, layout.cu_seqlens, layout.max_seqlen,
                                                 layout.max_seqlen, dropout_p=0.0, causal=False,
                                                 return_attn_probs=True)
            with torch.no_grad():
                cur = lse.amax(dim=-1).float()
                if not max_logits:
                    max_logits.append(cur)
                else:
                    max_logits[0] = torch.maximum(max_logits[0], cur)
            return out
        return flash_attn_varlen_func(q.contiguous(), k.contiguous(), v.contiguous(),
                                     layout.cu_seqlens, layout.cu_seqlens, layout.max_seqlen,
                                     layout.max_seqlen, dropout_p=0.0, causal=False)
    outputs: list[torch.Tensor] = []
    scale = 1.0 / math.sqrt(q.shape[-1])
    for qi, ki, vi in zip(q.split(layout.lengths), k.split(layout.lengths), v.split(layout.lengths), strict=True):
        qh, kh, vh = qi.transpose(0, 1), ki.transpose(0, 1), vi.transpose(0, 1)
        if max_logits is not None:
            with torch.no_grad():
                cur = torch.matmul(qh.float(), kh.float().transpose(-1, -2)).amax(dim=(-1, -2)) * scale
                if not max_logits:
                    max_logits.append(cur)
                else:
                    max_logits[0] = torch.maximum(max_logits[0], cur)
        outputs.append(F.scaled_dot_product_attention(qh, kh, vh).transpose(0, 1))
    return torch.cat(outputs)


class AxialRoPE(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        log_freqs = torch.linspace(math.log(math.pi), math.log(5 * math.pi), config.dim_head // 4)
        self.freqs = nn.Parameter(log_freqs[None, :, None].expand(config.heads, -1, 2).clone())
        self.rotate = pointwise(axial_rope, config.compile)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.rotate(x, pos, self.freqs)


class SelfAttention(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.head_shape = (config.heads, config.dim_head)
        self.qkv = nn.Linear(config.dim, 3 * config.dim, bias=False)
        self.out = nn.Linear(config.dim, config.dim)
        self.rope = AxialRoPE(config)
        self.max_logits: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor, pos: torch.Tensor, layout: FlatLayout) -> torch.Tensor:
        q, k, v = self.qkv(x).unflatten(-1, (3, *self.head_shape)).unbind(1)
        tracker = self.max_logits if self.training else None
        return self.out(varlen_attention(self.rope(q, pos), self.rope(k, pos), v, layout, tracker).flatten(1))


class CrossAttention(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.head_shape = (config.heads, config.dim_head)
        self.q = nn.Linear(config.dim, config.dim, bias=False)
        self.kv = nn.Linear(config.dim, 2 * config.dim, bias=False)
        self.out = nn.Linear(config.dim, config.dim)
        self.rope = AxialRoPE(config)
        self.max_logits: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor, context: torch.Tensor, pos: torch.Tensor, layout: FlatLayout) -> torch.Tensor:
        q = self.q(x).unflatten(-1, self.head_shape)
        k, v = self.kv(context.to(q.dtype)).unflatten(-1, (2, *self.head_shape)).unbind(1)
        tracker = self.max_logits if self.training else None
        return self.out(varlen_attention(self.rope(q, pos), self.rope(k, pos), v, layout, tracker).flatten(1))


class FeedForward(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.w12 = nn.Linear(config.dim, 2 * config.mlp_dim)
        self.w3 = nn.Linear(config.mlp_dim, config.dim)
        self.activation = partial(pointwise(powlu_mul, config.compile), m=config.powlu_m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w12 = self.w12(x)
        if self.training and torch.is_grad_enabled():
            act = checkpoint(self.activation, w12, use_reentrant=False, preserve_rng_state=False)
        else:
            act = self.activation(w12)
        return self.w3(act)


class IndexedAdaLN(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(config.dim, eps=1e-6)
        self.modulate = pointwise(apply_adaln, config.compile)

    def forward(self, x: torch.Tensor, modulation: Modulation) -> torch.Tensor:
        normed = F.rms_norm(x.float(), self.norm.normalized_shape, self.norm.weight.float(), 1e-6).to(modulation[0].dtype)
        return self.modulate(normed, modulation[0], modulation[1])


class FlatBlock(nn.Module):
    def __init__(self, config: XutConfig, cross: bool) -> None:
        super().__init__()
        self.ctx_from_self = cross
        self.attn = SelfAttention(config)
        self.attn_pre_norm = IndexedAdaLN(config)
        self.xattn = CrossAttention(config) if cross else None
        self.xattn_pre_norm = IndexedAdaLN(config) if cross else None
        self.mlp = FeedForward(config)
        self.mlp_pre_norm = IndexedAdaLN(config)
        self.residual = pointwise(gated_residual, config.compile)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None, pos: torch.Tensor, layout: FlatLayout,
                mods: Modulations) -> torch.Tensor:
        normed = self.attn_pre_norm(x, mods[0])
        x = self.residual(x, self.attn(normed, pos, layout), mods[0][2])
        if self.xattn is not None and self.xattn_pre_norm is not None:
            if context is None:
                raise ValueError('Decoder cross-attention requires its paired encoder output')
            normed = self.xattn_pre_norm(x, mods[1])
            x = self.residual(x, self.xattn(normed, context, pos, layout), mods[1][2])
        return self.residual(x, self.mlp(self.mlp_pre_norm(x, mods[2])), mods[2][2])


def run_block(block: FlatBlock, x: torch.Tensor, context: torch.Tensor | None, pos: torch.Tensor,
              layout: FlatLayout, mods: Modulations, recompute: bool) -> torch.Tensor:
    if recompute and torch.is_grad_enabled():
        return checkpoint(block, x, context, pos, layout, mods, use_reentrant=False, preserve_rng_state=False)
    return block(x, context, pos, layout, mods)


class FlatStack(nn.Module):
    def __init__(self, config: XutConfig, depth: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(FlatBlock(config, False) for _ in range(depth))
        self.recompute = config.gradient_checkpointing

    def forward(self, x: torch.Tensor, pos: torch.Tensor, layout: FlatLayout, mods: Modulations) -> torch.Tensor:
        for block in self.blocks:
            x = run_block(block, x, None, pos, layout, mods, self.recompute)
        return x


class FlatBackbone(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.enc_blocks = nn.ModuleList(nn.ModuleList(FlatBlock(config, False) for _ in range(config.enc_blocks)) for _ in range(config.depth))
        self.dec_blocks = nn.ModuleList(nn.ModuleList(FlatBlock(config, i == 0) for i in range(config.dec_blocks)) for _ in range(config.depth))
        self.recompute = config.gradient_checkpointing

    def forward(self, x: torch.Tensor, pos: torch.Tensor, layout: FlatLayout, mods: Modulations) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        for group in self.enc_blocks:
            for block in group:
                x = run_block(block, x, None, pos, layout, mods, self.recompute)
            skips.append(x)
        for group, skip in zip(self.dec_blocks, reversed(skips), strict=True):
            for block in group:
                x = run_block(block, x, skip if block.ctx_from_self else None, pos, layout, mods, self.recompute)
        return x


class InPatch(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.proj = nn.Conv2d(config.input_dim, config.dim, config.patch_size, stride=config.patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2).contiguous()


class OutPatch(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.proj = nn.Linear(config.dim, config.input_dim * config.patch_size**2)
        self.patch_size = config.patch_size
        nn.init.normal_(self.proj.weight, std=0.02 / math.sqrt(config.dim))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return F.pixel_shuffle(self.proj(x).transpose(1, 2).reshape(x.shape[0], -1, height, width), self.patch_size)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer('freqs', torch.exp(-math.log(10000) * torch.arange(dim // 2).float() / (dim // 2))[None])
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.Mish())

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        phase = (1000.0 * t.float())[:, None] * self.freqs.float()
        return self.proj(torch.cat((phase.cos(), phase.sin()), dim=-1))


def shared_adaln(dim: int) -> nn.Sequential:
    module = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.Mish(), nn.Linear(dim * 4, dim * 3))
    nn.init.zeros_(module[-1].weight)
    nn.init.zeros_(module[-1].bias)
    return module


class FlatCore(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.in_patch = InPatch(config)
        self.out_patch = OutPatch(config)
        self.time_emb = TimeEmbedding(config.dim)
        self.addon_info_embs_proj = nn.Sequential(nn.Linear(1, config.dim), nn.Mish(), nn.Linear(config.dim, config.dim))
        nn.init.zeros_(self.addon_info_embs_proj[-1].weight)
        nn.init.zeros_(self.addon_info_embs_proj[-1].bias)
        self.ctx_proj = nn.Linear(config.ctx_dim, config.dim)
        self.shared_adaln_attn = shared_adaln(config.dim)
        self.shared_adaln_xattn = shared_adaln(config.dim)
        self.shared_adaln_ffw = shared_adaln(config.dim)
        self.prev_tread_trns = FlatStack(config, config.prev_tread_depth)
        self.backbone = FlatBackbone(config)
        self.post_tread_trns = FlatStack(config, config.post_tread_depth)
        self.tread_dropout = config.tread_dropout
        self.patch_size = config.patch_size

    def forward(self, latent: torch.Tensor, t: torch.Tensor, text: torch.Tensor, lengths: tuple[int, ...],
                pos_map: torch.Tensor, aspect: torch.Tensor) -> torch.Tensor:
        device_type = latent.device.type
        compute_dtype = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else latent.dtype
        img = self.in_patch(latent)
        b, n_img, dim = img.shape
        if len(lengths) != b or not lengths or min(lengths) < 1 or sum(lengths) != text.shape[0] or pos_map.shape != (b, n_img, 2):
            raise ValueError('XUT expects aligned image positions and one positive length per flat text sequence')
        layout = make_layout(n_img, lengths, latent.device)
        img_idx = layout.image_indices.flatten()
        txt = self.ctx_proj(text)
        x = img.new_empty((b * n_img + txt.shape[0], dim), dtype=torch.float32).index_copy_(0, img_idx, img.flatten(0, 1).float())
        x.index_copy_(0, layout.text_indices, txt.float())
        pos = pos_map.new_zeros((x.shape[0], 2), dtype=torch.float32).index_copy_(0, img_idx, pos_map.float().flatten(0, 1))
        total_blocks = len(self.prev_tread_trns.blocks) + sum(len(g) for g in self.backbone.enc_blocks) + sum(len(g) for g in self.backbone.dec_blocks) + len(self.post_tread_trns.blocks)
        inv_depth = 1.0 / max(total_blocks, 1)
        with torch.autocast(device_type, enabled=False):
            time = self.time_emb(t.float()) + self.addon_info_embs_proj(aspect[:, None].float())
            packed_parts: list[torch.Tensor] = []
            for module in (self.shared_adaln_attn, self.shared_adaln_xattn, self.shared_adaln_ffw):
                raw = module(time)
                raw = raw * inv_depth + raw.detach() * (1.0 - inv_depth)
                scale, shift, gate = raw.chunk(3, dim=-1)
                packed_parts.extend((scale.clamp(-12.0, 12.0) + 1.0, shift.clamp(-12.5, 12.5), gate.clamp(-2.0, 2.55) + 1.0))
            packed = torch.cat(packed_parts, dim=-1)
            mods = expand_modulations(packed, layout.sample_ids, compute_dtype)
        x = self.prev_tread_trns(x, pos, layout, mods)
        keep = n_img - int(n_img * self.tread_dropout)
        if self.training and keep < n_img:
            short = make_layout(keep, lengths, latent.device)
            selection = torch.rand((b, n_img), device=x.device).topk(keep, sorted=False).indices.sort(dim=1).values
            chosen = torch.empty_like(short.sample_ids)
            chosen.index_copy_(0, short.image_indices.flatten(), layout.image_indices.gather(1, selection).flatten())
            chosen.index_copy_(0, short.text_indices, layout.text_indices)
            short_mods = expand_modulations(packed, short.sample_ids, compute_dtype)
            y = self.backbone(x.index_select(0, chosen), pos.index_select(0, chosen), short, short_mods)
            x = x.index_copy(0, chosen, y.float())
        else:
            x = self.backbone(x, pos, layout, mods)
        img = self.post_tread_trns(x, pos, layout, mods).index_select(0, img_idx).reshape(b, n_img, dim)
        with torch.autocast(device_type, enabled=False):
            return self.out_patch(img.float(), latent.shape[-2] // self.patch_size, latent.shape[-1] // self.patch_size)


class FlatXUDiT(nn.Module):
    def __init__(self, config: XutConfig) -> None:
        super().__init__()
        self.model = FlatCore(config)

    def forward(self, latent: torch.Tensor, t: torch.Tensor, text: torch.Tensor, lengths: tuple[int, ...],
                pos_map: torch.Tensor, aspect: torch.Tensor) -> torch.Tensor:
        return self.model(latent, t, text, lengths, pos_map, aspect)


_PROJECTIONS = {'attn.qkv': (3, False), 'attn.out': (1, False), 'xattn.q': (1, False),
                'xattn.kv': (2, False), 'xattn.out': (1, False), 'mlp.w12': (2, True), 'mlp.w3': (1, False)}


def transfer_tensor(name: str, src: torch.Tensor, dst: torch.Tensor, old: int, new: int, old_mlp: int, new_mlp: int) -> None:
    tail = name.removeprefix('model.')
    if tail == 'time_emb.freqs' and src.shape == (1, old // 2) and dst.shape == (1, new // 2):
        dst[:, :old // 2].copy_(src)
        return
    if tail == 'time_emb.proj.0.weight' and src.shape == (old, old) and dst.shape == (new, new):
        dst[:old].zero_()
        dst[:old, :old // 2].copy_(src[:, :old // 2])
        dst[:old, new // 2:new // 2 + old // 2].copy_(src[:, old // 2:])
        dst[old:].mul_(0.25)
        return
    if tail.endswith('.rope.freqs') and src.ndim == dst.ndim == 3 and src.shape[1:] == dst.shape[1:] and new * src.shape[0] == old * dst.shape[0]:
        dst[:src.shape[0]].copy_(src)
        return
    if re.search(r'(?:\.(?:attn|xattn|mlp)_pre_norm\.norm|^shared_adaln_(?:attn|xattn|ffw)\.0)\.(?:weight|bias)$', tail) and src.shape == (old,) and dst.shape == (new,):
        dst[:old].copy_(src)
        if tail.endswith('.norm.weight'):
            dst[:old].mul_(math.sqrt(old / new))
        return
    stem = tail.rsplit('.', 1)[0]
    projection = next((p for suffix, p in _PROJECTIONS.items() if stem.endswith('.' + suffix)), None)
    cols = old, new
    if projection is not None:
        split, mlp = projection
        old_out, new_out = (old_mlp, new_mlp) if mlp else (old, new)
        if stem.endswith('.mlp.w3'):
            cols = old_mlp, new_mlp
    elif re.fullmatch(r'shared_adaln_(attn|xattn|ffw)\.3', stem):
        split, old_out, new_out = 3, old, new
        cols = 4 * old, 4 * new
    elif re.fullmatch(r'shared_adaln_(attn|xattn|ffw)\.1', stem):
        split, old_out, new_out = 1, 4 * old, 4 * new
    elif stem in ('time_emb.proj.0', 'ctx_proj', 'addon_info_embs_proj.0', 'addon_info_embs_proj.2'):
        split, old_out, new_out = 1, old, new
        if stem == 'ctx_proj':
            cols = 1024, 1024
        elif stem == 'addon_info_embs_proj.0':
            cols = 1, 1
        elif stem == 'time_emb.proj.0' and tail.endswith('.weight'):
            raise ValueError('Invalid widened timestep projection')
    else:
        raise ValueError(f'Unrecognized XUT weight layout: {name} {tuple(src.shape)} -> {tuple(dst.shape)}')
    old_rows, new_rows = split * old_out, split * new_out
    if src.ndim == dst.ndim == 1 and src.shape == (old_rows,) and dst.shape == (new_rows,):
        for a, b in zip(src.chunk(split), dst.chunk(split), strict=True):
            b.zero_()
            b[:old_out].copy_(a)
    elif src.shape == (old_rows, cols[0]) and dst.shape == (new_rows, cols[1]):
        for a, b in zip(src.chunk(split), dst.chunk(split), strict=True):
            b[old_out:, :cols[0]].mul_(0.25)
            b[:old_out].zero_()
            b[:old_out, :cols[0]].copy_(a)
    else:
        raise ValueError(f'Invalid XUT projection shape: {name} {tuple(src.shape)} -> {tuple(dst.shape)}')


@torch.no_grad()
def transfer_widened_weights(checkpoint_path: Path, target: FlatXUDiT) -> None:
    from safetensors import safe_open

    tensors: Mapping[str, torch.Tensor] = target.state_dict()
    with safe_open(checkpoint_path, framework='pt', device='cpu') as state:
        if set(state.keys()) != set(tensors):
            raise ValueError(f'XUT source architecture differs; keys: {sorted(set(state.keys()) ^ set(tensors))[:12]}')
        for name, dst in tensors.items():
            if not name.startswith(('model.in_patch.', 'model.out_patch.')):
                transfer_tensor(name, state.get_tensor(name), dst, 1024, 1280, 3072, 4096)
    target.model.in_patch.proj.weight[1024:].mul_(0.25)
    target.model.in_patch.proj.bias[1024:].mul_(0.25)
