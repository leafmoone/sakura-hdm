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
    if not prompts:
        raise RuntimeError('Cannot sample a preview: no nonempty training captions have been observed')
    captions = [prompts[i % len(prompts)] for i in range(count)]
    tokenizer = load_tokenizer(root / config.paths.qwen_dir)
    pad = padding_id(tokenizer)
    rows = [tokenize_prompt(p, tokenizer, config.model.qwen.max_tokens) for p in captions]
    ids, lengths = pack_sequences([*rows, *([(pad,)] * count)])
    hidden = qwen(ids.to(device), None, lengths)
    target_h, target_w = config.data.resolution
    factor = config.model.vae.downsample_factor
    lat_h, lat_w = target_h // factor, target_w // factor
    token_h, token_w = lat_h // config.model.xut.patch_size, lat_w // config.model.xut.patch_size
    pos = make_cropped_pos(0, 0, token_h, token_w, token_h, token_w).to(device).expand(2 * count, -1, -1).contiguous()
    ratio = image_aspect(config.data.aspect_mode, target_h, target_w, target_w / target_h)
    aspect = torch.full((2 * count,), ratio, device=device, dtype=torch.float32)
    seed = config.runtime.seed if config.model.xut.init_mode == 'depth_expand' else config.runtime.seed + step
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((count, config.model.vae.latent_channels, lat_h, lat_w), generator=generator,
                          dtype=torch.float32, device=device)
    steps, cfg = config.runtime.sample_steps, config.runtime.sample_cfg
    amp_dtype = torch.bfloat16 if config.runtime.precision == 'bf16' else torch.float16
    was_training = dit.training
    dit.eval()
    try:
        with torch.autocast(device.type, dtype=amp_dtype):
            text = connector(hidden)
        for index in range(steps):
            t = torch.full((2 * count,), 1 - index / steps, device=device, dtype=torch.float32)
            with torch.autocast(device.type, dtype=amp_dtype):
                v = dit(torch.cat((latents, latents)), t, text, lengths, pos, aspect)
            cond, uncond = v.float().chunk(2)
            if index == 0 and config.model.xut.init_mode == 'depth_expand':
                conditioned, unconditioned = text.split((sum(lengths[:count]), sum(lengths[count:])))
                stats = torch.stack([x.float().square().mean().sqrt() for x in
                                     (conditioned, unconditioned, cond, uncond, cond - uncond)]).tolist()
                keys = ('connector_cond_rms', 'connector_uncond_rms', 'velocity_cond_rms',
                        'velocity_uncond_rms', 'velocity_delta_rms')
                print(json.dumps({'event': 'preview_conditioning', 'step': step,
                                  **dict(zip(keys, stats, strict=True))}), flush=True)
            latents = latents - (uncond + cfg * (cond - uncond)) / steps
    finally:
        dit.train(was_training)
    images = vae.decode_fp32_to_uint8(latents).cpu().numpy()
    height, width = images.shape[1:3]
    grid = Image.new('RGB', (3 * width, 2 * height))
    for index, pixels in enumerate(images):
        grid.paste(Image.fromarray(pixels), ((index % 3) * width, (index // 3) * height))
    directory = output / 'samples' / f'step-{step:06d}'
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / '.grid.png'
    grid.save(temporary)
    path = directory / 'grid.png'
    temporary.replace(path)
    return path
