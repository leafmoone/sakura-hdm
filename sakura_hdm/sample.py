import json
from pathlib import Path
import random

from PIL import Image
import torch
from torch import nn

from .config import TrainConfig
from .data import image_aspect, load_tokenizer, make_cropped_pos, pack_sequences, padding_id, tokenize_prompt
from .text_encoder import FrozenQwenTextEncoder
from .vae import FrozenVae


def reservoir_add(reservoir: list[str], prompts: list[str], seen: int, capacity: int, rng: random.Random) -> int:
    for prompt in prompts:
        if not prompt.strip():
            continue
        seen += 1
        if len(reservoir) < capacity:
            reservoir.append(prompt)
        else:
            index = rng.randrange(seen)
            if index < capacity:
                reservoir[index] = prompt
    return seen


@torch.inference_mode()
def save_preview(dit: nn.Module, connector: nn.Module, qwen: FrozenQwenTextEncoder, vae: FrozenVae,
                 prompts: list[str], config: TrainConfig, root: Path, output: Path, step: int,
                 device: torch.device) -> Path:
    count = config.runtime.sample_count
    active_prompts = list(config.runtime.sample_prompts) if config.runtime.sample_prompts else prompts
    if not active_prompts:
        raise RuntimeError('Cannot sample a preview: no nonempty training captions have been observed')
    captions = [active_prompts[i % len(active_prompts)] for i in range(count)]
    tokenizer = load_tokenizer(root / config.paths.qwen_dir)
    pad = padding_id(tokenizer)
    suffix_reserve = 5 if config.model.qwen.prompt_framing == 'qwen_image' else 0
    token_limit = max(1, config.model.qwen.max_tokens - suffix_reserve)
    rows = [tokenize_prompt(p, tokenizer, token_limit) for p in captions]
    neg_prompt = config.runtime.sample_negative_prompt.strip()
    neg_row = tokenize_prompt(neg_prompt, tokenizer, token_limit) if neg_prompt else (pad,)
    ids, lengths = pack_sequences([*rows, *([neg_row] * count)])
    hidden = qwen(ids.to(device), None, lengths)
    lengths = qwen.output_lengths(lengths)
    target_h, target_w = config.data.resolution
    factor = config.model.vae.downsample_factor
    lat_h, lat_w = target_h // factor, target_w // factor
    token_h, token_w = lat_h // config.model.xut.patch_size, lat_w // config.model.xut.patch_size
    base_pos = make_cropped_pos(0, 0, token_h, token_w, token_h, token_w).to(device)
    if config.runtime.sample_cameras:
        per_sample_pos: list[torch.Tensor] = []
        for cam in config.runtime.sample_cameras:
            p = base_pos.clone()
            p[..., 0] = p[..., 0] + cam.y_shift
            p[..., 1] = p[..., 1] + cam.x_shift
            p = p / cam.zoom
            per_sample_pos.append(p)
        pos_half = torch.stack(per_sample_pos, dim=0).contiguous()
        pos = torch.cat((pos_half, pos_half), dim=0).contiguous()
    else:
        pos = base_pos.expand(2 * count, -1, -1).contiguous()
        pos_half = pos[:count]
    ratio = image_aspect(config.data.aspect_mode, target_h, target_w, target_w / target_h)
    aspect = torch.full((2 * count,), ratio, device=device, dtype=torch.float32)
    seed = config.runtime.seed if config.model.xut.init_mode == 'depth_expand' else config.runtime.seed + step
    if config.runtime.sample_seed_groups:
        lat_by_group: dict[int, torch.Tensor] = {}
        latent_rows: list[torch.Tensor] = []
        for group in config.runtime.sample_seed_groups:
            if group not in lat_by_group:
                gen = torch.Generator(device=device).manual_seed(seed + group)
                lat_by_group[group] = torch.randn((1, config.model.vae.latent_channels, lat_h, lat_w), generator=gen,
                                                  dtype=torch.float32, device=device)
            latent_rows.append(lat_by_group[group])
        latents = torch.cat(latent_rows, dim=0).contiguous()
    else:
        generator = torch.Generator(device=device).manual_seed(seed)
        latents = torch.randn((count, config.model.vae.latent_channels, lat_h, lat_w), generator=generator,
                              dtype=torch.float32, device=device)
    steps, cfg = config.runtime.sample_steps, config.runtime.sample_cfg
    tread_gamma = config.runtime.sample_tread_gamma
    amp_dtype = torch.bfloat16 if config.runtime.precision == 'bf16' else torch.float16
    was_training = dit.training
    dit.eval()
    try:
        with torch.autocast(device.type, dtype=amp_dtype):
            text = connector(hidden)
        cond_text_len = sum(lengths[:count])
        cond_text, uncond_text = text.split((cond_text_len, sum(lengths[count:])))
        cond_lengths, uncond_lengths = lengths[:count], lengths[count:]
        aspect_half = aspect[:count]
        for index in range(steps):
            t_val = 1 - index / steps
            if tread_gamma > 0:
                t_half = torch.full((count,), t_val, device=device, dtype=torch.float32)
                with torch.autocast(device.type, dtype=amp_dtype):
                    cond = dit(latents, t_half, cond_text, cond_lengths, pos_half, aspect_half, tread_rate=0.0).float()
                    uncond = dit(latents, t_half, uncond_text, uncond_lengths, pos_half, aspect_half, tread_rate=tread_gamma).float()
            else:
                t = torch.full((2 * count,), t_val, device=device, dtype=torch.float32)
                with torch.autocast(device.type, dtype=amp_dtype):
                    v = dit(torch.cat((latents, latents)), t, text, lengths, pos, aspect)
                cond, uncond = v.float().chunk(2)
            if index == 0 and config.model.xut.init_mode == 'depth_expand':
                stats = torch.stack([x.float().square().mean().sqrt() for x in
                                     (cond_text, uncond_text, cond, uncond, cond - uncond)]).tolist()
                keys = ('connector_cond_rms', 'connector_uncond_rms', 'velocity_cond_rms',
                        'velocity_uncond_rms', 'velocity_delta_rms')
                print(json.dumps({'event': 'preview_conditioning', 'step': step,
                                  **dict(zip(keys, stats, strict=True))}), flush=True)
            latents = latents - (uncond + cfg * (cond - uncond)) / steps
    finally:
        dit.train(was_training)
    images = vae.decode_fp32_to_uint8(latents).cpu().numpy()
    height, width = images.shape[1:3]
    cols = 4 if count == 8 else 3
    rows_grid = (count + cols - 1) // cols
    grid = Image.new('RGB', (cols * width, rows_grid * height))
    for index, pixels in enumerate(images):
        grid.paste(Image.fromarray(pixels), ((index % cols) * width, (index // cols) * height))
    directory = output / 'samples' / f'step-{step:06d}'
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / '.grid.png'
    grid.save(temporary)
    path = directory / 'grid.png'
    temporary.replace(path)
    return path
