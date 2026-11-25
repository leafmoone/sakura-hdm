from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import random
import tarfile

from PIL import Image, PngImagePlugin
import pytest
from safetensors.torch import load_file
import torch

from sakura_hdm.config import TrainConfig, load_train_config
from sakura_hdm.data import make_cropped_pos, pack_sequences, pad_sequences, read_rows, shifted_square_crop
from sakura_hdm.text_encoder import FrozenQwenTextEncoder
from sakura_hdm.optim import HybridCMuon
from sakura_hdm.xut_flat import (FlatXUDiT, expand_modulations, gated_residual, powlu_mul,
                                 transfer_tensor, transfer_widened_weights)
from scripts.train import TrainerState, Trainable, read_trainer_state, write_checkpoint

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'train_256_mage_xut.yaml'


def _small_config(config: TrainConfig) -> TrainConfig:
    return replace(config, model=replace(config.model,
        connector=replace(config.model.connector, input_dim=8, output_dim=8),
        xut=replace(config.model.xut, input_dim=4, ctx_dim=8, dim=16, heads=2,
                    dim_head=8, mlp_dim=32, depth=2, dec_blocks=2,
                    post_tread_depth=1, compile=False)))


def test_config_and_segmented_widen() -> None:
    config = load_train_config(CONFIG)
    assert config.model.connector.layer_indices == (-4, -3, -2, -1)
    assert (config.optim.micro_batch_size, config.optim.grad_accum_steps, config.optim.global_batch_size) == (48, 11, 1056)
    assert config.optim.micro_batch_size * config.optim.grad_accum_steps * 2 == config.optim.global_batch_size
    assert config.caption.dropout.all_condition == 0.10
    assert config.model.qwen.dtype == 'bfloat16'
    r = config.runtime
    assert (r.save_every_steps, r.sample_every_steps) == (1000, 1000)
    old = torch.arange(3 * 4 * 4).view(12, 4).float()
    new = torch.ones(24, 8)
    transfer_tensor('model.backbone.enc_blocks.0.0.attn.qkv.weight', old, new, 4, 8, 8, 16)
    torch.testing.assert_close(new.view(3, 8, 8)[:, :4, :4], old.view(3, 4, 4))
    assert not new.view(3, 8, 8)[:, :4, 4:].any()
    torch.testing.assert_close(new.view(3, 8, 8)[:, 4:, :4], torch.full((3, 4, 4), 0.25))


def test_compact_crop_and_token_order() -> None:
    image = Image.new('RGB', (1536, 1024), color=(20, 40, 60))
    a, p, aspect = shifted_square_crop(image, image.size, 256, 16, 42)
    drafted = image.resize((768, 512))
    b, q, draft_aspect = shifted_square_crop(drafted, image.size, 256, 16, 42)
    assert a.shape == (3, 256, 256) and a.dtype == torch.uint8
    assert aspect == draft_aspect == 1.5
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(p, q)
    ids, lengths = pack_sequences([(17, 29), (7,), (6, 8, 12)])
    assert ids.tolist() == [17, 29, 7, 6, 8, 12] and lengths == (2, 1, 3)


def test_read_rows_skips_bad_png_exif(tmp_path: Path) -> None:
    pytest.importorskip('sakuramoon.data.pipeline')
    pytest.importorskip('webdataset')

    class TokenizerStub:
        pad_token_id: int | None = 0
        eos_token_id: int | None = None
        bos_token_id: int | None = None

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            return [1] if text else []

    path = tmp_path / 'siblings.tar'
    bad_exif = PngImagePlugin.PngInfo()
    bad_exif.add_text('Raw profile type exif', '\nexif\n  3\n00zz00\n')
    with tarfile.open(path, 'w') as shard:
        for i, red in enumerate((12, 34, 56), start=1):
            png = BytesIO()
            Image.new('RGB', (256, 256), (red, 0, 0)).save(png, 'PNG', pnginfo=bad_exif if i == 2 else None)
            if i == 2:
                with Image.open(BytesIO(png.getvalue())) as bad, pytest.raises(ValueError, match='non-hexadecimal'):
                    bad.getexif()
            metadata = {'schema_version': 1, 'id': i, 'source': {'dataset': 'test'}, 'image': {},
                        'tags': {'general': [], 'character': [], 'artist': [], 'copyright': []}, 'captions': {}}
            for suffix, payload in [('png', png.getvalue()), ('json', json.dumps(metadata).encode())]:
                member = tarfile.TarInfo(f'{i}.{suffix}')
                member.size = len(payload)
                shard.addfile(member, BytesIO(payload))

    rows = list(read_rows(path, path.name, 0, load_train_config(CONFIG), TokenizerStub()))
    assert [row.pixels[0, 0, 0].item() for row in rows] == [12, 56]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Packed Qwen requires CUDA/HIP')
def test_qwen_varlen_parity_and_sample_isolation() -> None:
    config = load_train_config(CONFIG)
    path = ROOT / config.paths.qwen_dir
    if not path.is_dir():
        pytest.skip('Qwen weights not installed')
    device = torch.device('cuda', 0)
    encoder = FrozenQwenTextEncoder(path, config.model.qwen, config.model.connector, device)
    assert encoder.use_varlen and next(encoder.parameters()).dtype == torch.bfloat16
    rows = [tuple(range(21, 86)), tuple(range(330, 541)), (4,)]
    ids, lengths = pack_sequences(rows)
    dense, mask, _ = pad_sequences(rows, 0)
    reference = encoder(dense.to(device), mask.to(device), lengths)
    packed = encoder(ids.to(device), None, lengths)
    changed, _ = pack_sequences([rows[0], tuple(reversed(rows[1])), (19,)])
    isolated = encoder(changed.to(device), None, lengths)
    changed_first, _ = pack_sequences([tuple(reversed(rows[0])), *rows[1:]])
    isolated_tail = encoder(changed_first.to(device), None, lengths)
    for flat, ref, other, tail in zip(packed, reference, isolated, isolated_tail, strict=True):
        assert flat.shape == (sum(lengths), 2048) and not flat.is_inference() and torch.isfinite(flat).all()
        rel = (flat.float() - ref.float()).norm() / ref.float().norm()
        # BF16 packed and padded paths use different convolution kernels.
        assert rel < 0.02, f'Packed Qwen relative error {rel.item():.5f}'
        torch.testing.assert_close(flat[:lengths[0]], other[:lengths[0]], rtol=0, atol=0)
        torch.testing.assert_close(flat[lengths[0]:], tail[lengths[0]:], rtol=0, atol=0)


def test_real_widened_checkpoint() -> None:
    config = load_train_config(CONFIG)
    path = ROOT / config.paths.xut_init_dir / 'diffusion_pytorch_model.safetensors'
    if not path.is_file():
        pytest.skip('Original XUT weights not installed')
    dit = FlatXUDiT(replace(config.model.xut, compile=False))
    before = dit.model.in_patch.proj.weight[:1024].detach().clone()
    transfer_widened_weights(path, dit)
    torch.testing.assert_close(before, dit.model.in_patch.proj.weight[:1024])
    assert dit.model.backbone.dec_blocks[0][0].xattn is not None


def test_train_step_isolation_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(2)
    config = _small_config(load_train_config(CONFIG))
    model = Trainable(config)
    states = tuple(torch.randn(6, 8) + i for i in range(4))
    latent = torch.randn(2, 4, 2, 2)
    t = torch.tensor([0.2, 0.7])
    pos = make_cropped_pos(0, 0, 2, 2, 2).repeat(2, 1, 1)
    aspect = torch.tensor([1.0, 0.8])
    model.eval()
    with torch.no_grad():
        assert model.connector(states).shape == (6, 8)
        packed = model(states, latent, t, (2, 4), pos, aspect, None)
        alone = model(tuple(s[:2] for s in states), latent[:1], t[:1], (2,), pos[:1], aspect[:1], None)
    torch.testing.assert_close(packed[:1], alone, atol=2e-6, rtol=2e-5)
    # The residual and per-sample gradient sum exceed the FP16 finite range.
    large = torch.tensor([60000.0], dtype=torch.float16)
    result = gated_residual(large, large, large.new_ones(1))
    assert result.dtype == torch.float32 and result.item() == 120000
    pow_input = torch.tensor([[4.0, 60000.0]], dtype=torch.float16, requires_grad=True)
    product = powlu_mul(pow_input, 3.0)
    assert product.item() == torch.finfo(torch.float16).max
    product.sum().backward()
    assert torch.isfinite(pow_input.grad).all()
    packed_mod = torch.ones(1, 9, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.float16):
        scale, shift, gate = expand_modulations(packed_mod, torch.zeros(8000, dtype=torch.long), torch.float16)[0]
    assert scale.dtype == shift.dtype == torch.float16 and gate.dtype == torch.float32
    ((scale.float() + shift.float() + gate).sum() * 10).backward()
    torch.testing.assert_close(packed_mod.grad[0, :3], torch.full((3,), 80000.0))

    model.train()
    optimizer = HybridCMuon(model.dit, model.connector, config.optim)
    prediction = model(states, latent, t, (2, 4), pos, aspect, None)
    prediction.float().square().mean().backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    before = model.dit.model.backbone.enc_blocks[0][0].attn.qkv.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.dit.model.backbone.enc_blocks[0][0].attn.qkv.weight)
    assert len(optimizer.param_groups) == 4
    state = TrainerState(step=4, optimizer=optimizer.state_dict(), scaler={}, rng=[], reservoir=['test'],
                         reservoir_seen=1, reservoir_rng=random.Random(42).getstate())
    target = tmp_path / 'run' / 'step-000004'
    write_checkpoint(model, state, target)
    resumed_config = replace(config, optim=replace(config.optim, micro_batch_size=8, grad_accum_steps=64),
                             paths=replace(config.paths, output_dir=Path('other'), sds_socket=Path('other.sock')))
    resumed = Trainable(resumed_config)
    resumed.load_state_dict(load_file(target / 'trainable.safetensors'), strict=True)
    resumed_opt = HybridCMuon(resumed.dit, resumed.connector, resumed_config.optim)
    restored = read_trainer_state(target)
    resumed_opt.load_state_dict(restored['optimizer'])
    assert restored['step'] == 4 and restored['reservoir'] == ['test']
    assert len(resumed_opt.state) == len(optimizer.state)
    for actual, expected in zip(resumed.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
