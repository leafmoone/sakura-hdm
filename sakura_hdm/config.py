"""Typed configuration. Relative paths are interpreted only at the run entry point."""
from dataclasses import MISSING, dataclass, fields, is_dataclass
import math
from pathlib import Path
from types import UnionType
from typing import TypeVar, cast, get_args, get_origin, get_type_hints

import yaml


@dataclass(frozen=True)
class Paths:
    qwen_dir: Path
    xut_init_dir: Path
    sds_socket: Path
    output_dir: Path
    mage_vae_file: Path | None = None
    eq_sdxl_vae_dir: Path | None = None


@dataclass(frozen=True)
class QwenConfig:
    dtype: str
    max_tokens: int
    use_fla: bool
    attn_implementation: str
    prompt_framing: str = 'none'


@dataclass(frozen=True)
class ConnectorConfig:
    num_layers: int
    layer_indices: tuple[int, ...]
    learnable_layer_weights: bool
    input_dim: int
    output_dim: int
    norm_eps: float
    bias: bool
    init_std: float | None = None


@dataclass(frozen=True)
class VaeConfig:
    dtype: str
    latent_channels: int
    downsample_factor: int
    kind: str = 'mage_flow'
    compile: bool = False


@dataclass(frozen=True)
class XutConfig:
    input_dim: int
    patch_size: int
    dim: int
    ctx_dim: int
    heads: int
    dim_head: int
    mlp_dim: int
    depth: int
    enc_blocks: int
    dec_blocks: int
    powlu_m: float
    tread_dropout: float
    prev_tread_depth: int
    post_tread_depth: int
    compile: bool
    gradient_checkpointing: bool
    official_residual: bool = False
    official_skip: bool = False
    official_unpatch: bool = False
    clamp_adaln_gate: bool = True
    base_enc_blocks: int | None = None
    base_dec_blocks: int | None = None
    powlu_checkpoint: bool = True
    init_mode: str = 'widen'
    block_compile: bool = False


@dataclass(frozen=True)
class ModelConfig:
    qwen: QwenConfig
    connector: ConnectorConfig
    vae: VaeConfig
    xut: XutConfig


@dataclass(frozen=True)
class NlDropout:
    long_names: float
    long_no_names: float
    short_vibes: float
    nl2: float
    nl3: float


@dataclass(frozen=True)
class CaptionDropout:
    all_condition: float
    tag: float
    candidate_source: float
    nl_all: float
    nl: NlDropout
    character_bind: float = 0.0
    artist_bind: float = 0.0
    bind_pure_ratio: float = 0.5
    bind_short_tags: tuple[int, int] = (2, 5)


@dataclass(frozen=True)
class CaptionConfig:
    dropout: CaptionDropout


@dataclass(frozen=True)
class TransparentConfig:
    enabled: bool
    trigger_tag: str
    replacement_tag: str
    composite_color: str
    conflict_background_tags: tuple[str, ...]
    special_alpha_tags: tuple[str, ...]


@dataclass(frozen=True)
class ArbConfig:
    enabled: bool
    base_area: int
    quantum: int
    min_short_edge: int
    max_aspect_ratio: float
    min_crop_retention: float


@dataclass(frozen=True)
class DataConfig:
    resolution: tuple[int, int]
    crop_alignment: int
    num_workers: int
    prefetch_factor: int
    pin_memory: bool
    length_sort_window_batches: int
    shuffle_buffer: int
    request_timeout_seconds: float
    no_upscale: bool
    arb: ArbConfig
    transparent_background: TransparentConfig
    aspect_mode: str = 'linear'


@dataclass(frozen=True)
class FlowConfig:
    logit_mean: float
    logit_std: float


@dataclass(frozen=True)
class PeakLrs:
    xut_cmuon: float
    xut_adamw: float
    latent_io_adamw: float
    connector_adamw: float
    inserted_cmuon: float | None = None
    inserted_adamw: float | None = None
    ctx_proj_adamw: float | None = None


@dataclass(frozen=True)
class OptimConfig:
    global_batch_size: int
    micro_batch_size: int
    grad_accum_steps: int
    max_steps: int
    warmup_steps: int
    min_lr_ratio: float
    grad_clip: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float
    cmuon_momentum: float
    peak_lrs: PeakLrs
    freeze_base_steps: int = 0
    lr_schedule: str = 'cosine'
    stable_lr_ratio: float = 1.0
    decay_start_step: int | None = None


@dataclass(frozen=True)
class SampleCameraConfig:
    x_shift: float = 0.0
    y_shift: float = 0.0
    zoom: float = 1.0


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int
    precision: str
    ddp_bucket_view: bool
    log_every_steps: int
    save_every_steps: int
    keep_last_checkpoints: int
    sample_every_steps: int
    sample_count: int
    sample_steps: int
    sample_cfg: float
    swanlab_mode: str
    swanlab_project: str
    sample_negative_prompt: str = ''
    sample_tread_gamma: float = 0.0
    sample_prompts: tuple[str, ...] = ()
    sample_cameras: tuple[SampleCameraConfig, ...] = ()
    sample_seed_groups: tuple[int, ...] = ()


@dataclass(frozen=True)
class TrainConfig:
    paths: Paths
    model: ModelConfig
    caption: CaptionConfig
    data: DataConfig
    flow: FlowConfig
    optim: OptimConfig
    runtime: RuntimeConfig


T = TypeVar('T')


def _parse(kind: type[T], value: object, key: str) -> T:
    if is_dataclass(kind):
        hints = get_type_hints(kind)
        required = {f.name for f in fields(kind) if f.default is MISSING and f.default_factory is MISSING}
        actual = set(value) if isinstance(value, dict) else set()
        if not isinstance(value, dict) or required - actual or actual - hints.keys():
            raise ValueError(f'{key}: missing {sorted(required - actual)}; unexpected {sorted(map(str, actual - hints.keys()))}')
        return kind(**{name: _parse(hints[name], item, f'{key}.{name}') for name, item in value.items()})
    if get_origin(kind) is UnionType and type(None) in get_args(kind):
        if value is None:
            return cast(T, None)
        inner, = (t for t in get_args(kind) if t is not type(None))
        return _parse(inner, value, key)
    if get_origin(kind) is tuple and isinstance(value, list):
        args = get_args(kind)
        if args[-1] is Ellipsis:
            args = (args[0],) * len(value)
        if len(args) == len(value):
            return cast(T, tuple(_parse(t, v, f'{key}[{i}]') for i, (t, v) in enumerate(zip(args, value, strict=True))))
    if kind is Path and isinstance(value, str) and value.strip():
        return cast(T, Path(value))
    if kind is float and type(value) in (int, float) and math.isfinite(float(cast(float, value))):
        return cast(T, float(cast(float, value)))
    if kind in (int, bool, str) and type(value) is kind:
        return cast(T, value)
    raise ValueError(f'{key}: expected {kind}, got {value!r}')


def _check(condition: bool, error: str) -> None:
    if not condition:
        raise ValueError(error)


def load_train_config(config_path: Path) -> TrainConfig:
    config = _parse(TrainConfig, yaml.safe_load(config_path.read_text(encoding='utf-8')), 'train')
    m, d, o, r = config.model, config.data, config.optim, config.runtime
    x, c = m.xut, m.connector
    _check(r.precision in ('fp16', 'bf16'), "runtime.precision must be 'fp16' or 'bf16'")
    _check(m.qwen.dtype in ('float16', 'bfloat16') and m.vae.dtype == 'bfloat16', 'Expected FP16 or BF16 Qwen, and BF16 VAE')
    _check(m.qwen.attn_implementation in ('flash_attention_2', 'sdpa', 'eager') and 1 <= m.qwen.max_tokens <= 512, 'Invalid Qwen attention or token limit')
    _check(m.qwen.prompt_framing in ('none', 'qwen_image'), "model.qwen.prompt_framing must be 'none' or 'qwen_image'")
    _check(c.num_layers == len(c.layer_indices) == len(set(c.layer_indices)) == 4 and all(-24 <= i < 0 for i in c.layer_indices), 'Connector requires four distinct negative Qwen layer indices')
    _check(c.input_dim == 2048 and c.output_dim == x.ctx_dim == 1024 and c.norm_eps > 0, 'Invalid connector dimensions or norm epsilon')
    _check(c.init_std is None or c.init_std > 0, 'Connector init_std must be positive')
    latent_geometry = (m.vae.latent_channels, m.vae.downsample_factor, x.input_dim, x.patch_size)
    architecture = (x.dim, x.heads, x.dim_head, x.mlp_dim, x.depth, x.enc_blocks, x.dec_blocks, x.prev_tread_depth, x.post_tread_depth)
    _check(x.init_mode in ('widen', 'depth_expand'), 'Invalid XUT init_mode')
    if x.init_mode == 'widen':
        _check(m.vae.kind == 'mage_flow' and config.paths.mage_vae_file is not None
               and latent_geometry == (128, 16, 128, 1), 'Widened XUT requires the 128-channel 16x Mage VAE')
        _check(architecture == (1280, 20, 64, 4096, 4, 1, 3, 1, 3)
               and x.base_enc_blocks is None and x.base_dec_blocks is None, 'Unexpected widened XUT architecture')
    else:
        _check(m.vae.kind == 'eq_sdxl' and config.paths.eq_sdxl_vae_dir is not None
               and latent_geometry == (4, 8, 4, 2), 'Native XUT requires the 4-channel 8x EQ-SDXL VAE')
        _check(architecture == (1024, 16, 64, 3072, 4, 2, 5, 1, 3)
               and (x.base_enc_blocks, x.base_dec_blocks) == (1, 3), 'Unexpected depth-expanded XUT architecture')
        _check(x.official_residual and x.official_skip and x.official_unpatch and not x.clamp_adaln_gate,
               'Depth expansion requires the official residual, skip and unpatch behavior without AdaLN clamps')
    _check(d.aspect_mode in ('linear', 'log_target', 'log_source'), 'Invalid aspect_mode')
    _check(x.powlu_m > 0 and 0 <= x.tread_dropout < 1, 'Invalid XUT activation or TREAD rate')
    alignment = m.vae.downsample_factor * x.patch_size
    _check(d.crop_alignment == alignment and all(edge > 0 and edge % alignment == 0 for edge in d.resolution),
           f'Resolution dimensions must be positive multiples of {alignment}, with matching crop_alignment')
    arb = d.arb
    _check(arb.base_area > 0 and math.isqrt(arb.base_area) ** 2 == arb.base_area
           and arb.quantum > 0 and arb.min_short_edge > 0
           and arb.max_aspect_ratio >= 1 and 0 < arb.min_crop_retention <= 1,
           'ARB requires square positive base area, positive quantum and short edge, aspect >= 1, and retention in (0, 1]')
    if arb.enabled:
        _check(d.resolution[0] == d.resolution[1] and d.resolution[0] in (256, 512, 768, 1024),
               'ARB requires a square stage resolution of 256, 512, 768 or 1024')
    _check(d.num_workers >= 0 and min(d.prefetch_factor, d.length_sort_window_batches, d.shuffle_buffer, d.request_timeout_seconds) > 0, 'Invalid data workers, buffers, or timeout')
    _check(d.transparent_background.composite_color == 'white', 'Only white alpha compositing is supported')
    p = config.caption.dropout
    _check(all(0 <= v <= 1 for v in (p.all_condition, p.tag, p.candidate_source, p.nl_all,
                                     p.character_bind, p.artist_bind, p.bind_pure_ratio,
                                     *(getattr(p.nl, f.name) for f in fields(p.nl)))),
           'Caption dropout probabilities must be in [0, 1]')
    _check(len(p.bind_short_tags) == 2 and 0 <= p.bind_short_tags[0] <= p.bind_short_tags[1],
           'caption.dropout.bind_short_tags must be a [min, max] pair with 0 <= min <= max')
    _check(config.flow.logit_std > 0, 'Flow logit standard deviation must be positive')
    _check(min(o.global_batch_size, o.micro_batch_size, o.grad_accum_steps, o.max_steps, o.eps, o.grad_clip) > 0, 'Batch sizes, max_steps, eps, and gradient clip must be positive')
    _check(0 <= o.warmup_steps <= o.max_steps and 0 <= o.min_lr_ratio <= 1 and o.weight_decay >= 0 and all(0 <= v < 1 for v in (*o.betas, o.cmuon_momentum)), 'Invalid optimizer/schedule hyperparameters')
    _check(o.lr_schedule in ('cosine', 'wsd'), "optim.lr_schedule must be 'cosine' or 'wsd'")
    _check(o.min_lr_ratio <= o.stable_lr_ratio <= 1.0, 'optim.stable_lr_ratio must be in [min_lr_ratio, 1.0]')
    _check(o.decay_start_step is None or o.warmup_steps <= o.decay_start_step <= o.max_steps, 'optim.decay_start_step must be within [warmup_steps, max_steps]')
    _check(0 <= o.freeze_base_steps < o.max_steps, 'freeze_base_steps must be within the training horizon')
    _check(all(v is None or v > 0 for v in (getattr(o.peak_lrs, f.name) for f in fields(o.peak_lrs))), 'Peak LRs must be positive')
    _check(r.seed >= 0 and r.swanlab_mode in ('offline', 'online', 'disabled') and r.sample_count in (6, 8) and r.sample_cfg >= 0 and 0 <= r.sample_tread_gamma < 1 and min(r.log_every_steps, r.save_every_steps, r.keep_last_checkpoints, r.sample_every_steps, r.sample_steps) > 0, 'Invalid logging/checkpoint/preview policy')
    _check(not r.sample_prompts or (len(r.sample_prompts) == r.sample_count and all(p.strip() for p in r.sample_prompts)), 'sample_prompts must match sample_count with nonempty entries')
    _check(not r.sample_cameras or (len(r.sample_cameras) == r.sample_count and all(c.zoom > 0 for c in r.sample_cameras)), 'sample_cameras must match sample_count with positive zoom')
    _check(not r.sample_seed_groups or (len(r.sample_seed_groups) == r.sample_count and all(g >= 0 for g in r.sample_seed_groups)), 'sample_seed_groups must match sample_count with nonnegative group ids')
    return config
