from pathlib import Path
import random

from PIL import Image
import torch
from torch import nn

from .config import TrainConfig
from .data import load_tokenizer, make_cropped_pos, pack_sequences, padding_id, tokenize_prompt
from .text_encoder import FrozenQwenTextEncoder
from .vae import FrozenMageVAE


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
def save_preview(dit: nn.Module, connector: nn.Module, qwen: FrozenQwenTextEncoder, vae: FrozenMageVAE,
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
    edge = config.data.resolution[0] // config.model.vae.downsample_factor
    pos = make_cropped_pos(0, 0, edge, edge, edge).to(device).expand(2 * count, -1, -1).contiguous()
    aspect = torch.ones(2 * count, device=device, dtype=torch.float32)
    generator = torch.Generator(device=device).manual_seed(config.runtime.seed + step)
    latents = torch.randn((count, config.model.vae.latent_channels, edge, edge), generator=generator,
                          dtype=torch.float32, device=device)
    steps, cfg = config.runtime.sample_steps, config.runtime.sample_cfg
    was_training = dit.training
    dit.eval()
    try:
        with torch.autocast(device.type, dtype=torch.float16):
            text = connector(hidden)
        for index in range(steps):
            t = torch.full((2 * count,), 1 - index / steps, device=device, dtype=torch.float32)
            with torch.autocast(device.type, dtype=torch.float16):
                v = dit(torch.cat((latents, latents)), t, text, lengths, pos, aspect)
            cond, uncond = v.float().chunk(2)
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
