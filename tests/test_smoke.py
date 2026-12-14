from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO
import hashlib
import json
from pathlib import Path
import random
import tarfile
import threading
import time
from typing import TYPE_CHECKING
from unittest.mock import patch

import yaml

from PIL import Image, PngImagePlugin
import pytest
from safetensors.torch import load_file, save_file
import torch

from sakura_hdm.config import TrainConfig, load_train_config
from sakura_hdm.data import apply_name_binding, arb_buckets, bucketed_crop, image_aspect, make_cropped_pos, pack_sequences, pad_sequences, read_rows, render_prompt, shifted_crop
from sakura_hdm.text_encoder import FrozenQwenTextEncoder
from sakura_hdm.optim import HybridCMuon, apply_qk_clip, clear_qk_logits, cmuon_chunks, ns4, set_cosine_lr
from sakura_hdm.vae import EqSdxlVae
from sakura_hdm.xut_flat import (FlatXUDiT, OutPatch, expand_modulations, gated_residual, load_depth_expanded_weights, pointwise, powlu_mul,
                                 transfer_tensor, transfer_widened_weights)
from scripts import redeploy
from scripts.ms_publish import Options, PrivateRepoRequired, PublishError, Publisher, ensure_repo, locked
from scripts.train import (Run, TrainerState, Trainable, base_trainable, checkpoint_load, create_run, enter_update_stage,
                           flow_inputs, prune_checkpoints, read_trainer_state, resume_contract, wrap_ddp, write_checkpoint)

if TYPE_CHECKING:
    from sakuradatasetservice.manifest import DatasetManifest, ShardRecord
    from sakuradatasetservice.modelscope import DownloadProgress, FetchedShard

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs' / 'train_256_mage_xut.yaml'


def _small_config(config: TrainConfig) -> TrainConfig:
    return replace(config, model=replace(config.model,
        connector=replace(config.model.connector, input_dim=8, output_dim=8),
        xut=replace(config.model.xut, input_dim=4, ctx_dim=8, dim=16, heads=2,
                    dim_head=8, mlp_dim=32, depth=2, dec_blocks=2,
                    post_tread_depth=1, compile=False)))


def _small_eq_config() -> TrainConfig:
    cfg = load_train_config(ROOT / 'configs' / 'train_512_eq_xut32.yaml')
    return replace(cfg, model=replace(cfg.model,
        connector=replace(cfg.model.connector, input_dim=8, output_dim=8),
        xut=replace(cfg.model.xut, ctx_dim=8, dim=16, heads=2, dim_head=8, mlp_dim=32,
                    compile=False, block_compile=False, tread_dropout=0.0)))


def test_eq_geometry_and_vae(tmp_path: Path) -> None:
    old = load_train_config(CONFIG)
    assert old.model.vae.kind == 'mage_flow' and old.model.xut.powlu_checkpoint
    assert old.data.aspect_mode == 'linear' and not old.optim.freeze_base_steps
    assert old.model.vae.compile is False
    assert old.model.xut.compile and not old.model.xut.block_compile
    cfg = load_train_config(ROOT / 'configs' / 'train_512_eq_xut32.yaml')
    starter = load_train_config(ROOT / 'configs' / 'train_256_eq_xut32.yaml')
    assert cfg.model.vae.kind == 'eq_sdxl' and cfg.data.resolution == (512, 512)
    assert starter.data.resolution == (256, 256) and resume_contract(starter) == resume_contract(cfg)
    assert starter.model.vae.compile is True and cfg.model.vae.compile is True
    assert all(c.model.xut.compile and c.model.xut.block_compile for c in (starter, cfg))
    with patch('sakura_hdm.xut_flat.pointwise', wraps=pointwise) as inner:
        dit = FlatXUDiT(replace(_small_eq_config().model.xut, compile=True, block_compile=True))
    assert inner.call_args_list and all(not call.args[1] for call in inner.call_args_list)
    keys = dit.state_dict().keys()
    # Install lazy wrappers without executing a compiled graph on the test host.
    with patch('torch.compile', wraps=torch.compile) as compile_fn:
        dit.compile_blocks()
        dit.compile_blocks()
    assert compile_fn.call_count == 32
    assert all(call.kwargs == {'mode': 'default', 'dynamic': True} for call in compile_fn.call_args_list)
    assert dit.state_dict().keys() == keys
    assert image_aspect('linear', 16, 32, 3.0) == 3.0
    assert image_aspect('log_target', 16, 16, 3.0) == 0.0
    assert image_aspect('log_target', 16, 32, 3.0) == pytest.approx(0.69314718056)
    assert image_aspect('log_target', 32, 16, 3.0) == pytest.approx(-0.69314718056)
    assert image_aspect('log_source', 16, 16, 2.0) == pytest.approx(0.69314718056)
    assert image_aspect('log_source', 16, 16, 0.5) == pytest.approx(-0.69314718056)
    assert cfg.data.aspect_mode == 'log_source' and starter.data.aspect_mode == 'log_source'
    with torch.no_grad():
        out_patch = OutPatch(cfg.model.xut)
        out_patch.proj.weight.zero_()
        out_patch.proj.bias.copy_(torch.arange(16))
        y = out_patch(torch.zeros(1, 2, cfg.model.xut.dim), 1, 2)
    torch.testing.assert_close(y[0, 2], torch.tensor([[2., 6., 2., 6.], [10., 14., 10., 14.]]))

    vae_config = {'_class_name': 'AutoencoderKL', 'act_fn': 'silu', 'in_channels': 3, 'out_channels': 3,
                  'latent_channels': 4, 'block_out_channels': [8, 16, 32, 32], 'norm_num_groups': 4,
                  'layers_per_block': 2, 'down_block_types': ['DownEncoderBlock2D'] * 4,
                  'up_block_types': ['UpDecoderBlock2D'] * 4, 'mid_block_add_attention': True,
                  'latents_mean': [0.12345, -0.25, 0.5, 1.0], 'latents_std': [0.51, 1.0, 2.0, 4.0],
                  'scaling_factor': 0.13025}
    with pytest.raises(ValueError, match='positive stds'):
        EqSdxlVae({**vae_config, 'latents_std': [1, 1, 0, 1]})
    (tmp_path / 'config.json').write_text(json.dumps(vae_config), encoding='utf-8')
    weights = tmp_path / 'diffusion_pytorch_model.safetensors'
    torch.manual_seed(29)
    state = EqSdxlVae(vae_config).state_dict()
    assert state['encoder.down_blocks.0.downsamplers.0.conv.weight'].shape == (8, 8, 3, 3)
    assert state['decoder.mid_block.attentions.0.to_out.0.weight'].shape == (32, 32)
    assert state['decoder.up_blocks.2.resnets.2.conv2.weight'].shape == (16, 16, 3, 3)
    save_file({k: v for k, v in state.items() if k != 'quant_conv.bias'}, weights)
    with pytest.raises(RuntimeError, match='quant_conv.bias'):
        EqSdxlVae.from_pretrained(tmp_path, torch.device('cpu'))
    save_file(state, weights)
    vae = EqSdxlVae.from_pretrained(tmp_path, torch.device('cpu')).train()
    assert not vae.training and all(p.dtype == torch.bfloat16 and not p.requires_grad for p in vae.parameters())
    torch.testing.assert_close(vae.latents_mean.flatten(), torch.tensor(vae_config['latents_mean']), rtol=0, atol=0)
    torch.testing.assert_close(vae.latents_std.flatten(), torch.tensor(vae_config['latents_std']), rtol=0, atol=0)
    torch.testing.assert_close(vae.decoder.conv_in.weight, state['decoder.conv_in.weight'].bfloat16())
    pixels = torch.randint(0, 256, (1, 3, 16, 24), dtype=torch.uint8, generator=torch.Generator().manual_seed(29))
    clean = vae.encode_uint8_to_fp32(pixels)
    assert clean.shape == (1, 4, 2, 3) and clean.dtype == torch.float32
    assert not clean.is_inference() and not clean.requires_grad and torch.isfinite(clean).all()
    raw = vae.quant_conv(vae.encoder((pixels.float() / 127.5 - 1).bfloat16()))[:, :4]
    torch.testing.assert_close(vae.denormalize(clean), raw.float(), rtol=0, atol=1e-6)
    reconstructed = vae.decode_fp32_to_uint8(clean)
    expected = vae.decoder(vae.post_quant_conv(raw)).float().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
    assert reconstructed.shape == (1, 16, 24, 3)
    torch.testing.assert_close(reconstructed, expected.permute(0, 2, 3, 1), rtol=0, atol=0)
    _, noisy, velocity = flow_inputs(clean, 0.0, 1.0)
    layer = torch.nn.Conv2d(4, 4, 1)
    ((layer(noisy) - velocity).square().mean() + layer(clean).square().mean()).backward()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()


def test_eq_depth_expansion_identity_and_cold_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(73)
    cfg = _small_eq_config()
    cfg = replace(cfg, optim=replace(cfg.optim, freeze_base_steps=2, warmup_steps=2))
    x = cfg.model.xut
    base = FlatXUDiT(replace(x, enc_blocks=1, dec_blocks=3)).eval()
    # Exercise modulation besides its default all-zero initialization.
    with torch.no_grad():
        for head in (base.model.shared_adaln_attn, base.model.shared_adaln_xattn, base.model.shared_adaln_ffw):
            head[-1].weight.normal_(std=0.02)
    source = tmp_path / 'official.safetensors'
    save_file(base.state_dict(), source)
    model = Trainable(cfg)
    bad = tmp_path / 'missing.safetensors'
    save_file({k: v for k, v in base.state_dict().items() if k != 'model.addon_info_embs_proj.0.weight'}, bad)
    with pytest.raises(ValueError, match='addon_info_embs_proj'):
        load_depth_expanded_weights(bad, model.dit)
    load_depth_expanded_weights(source, model.dit)
    for name, w in base.state_dict().items():
        assert torch.equal(model.dit.state_dict()[name], w), name
    inserted = [m for m in model.dit.modules() if getattr(m, 'inserted', False)]
    assert len(inserted) == 12 and all(m.xattn is None and not m.use_official_residual for m in inserted)
    assert all(not m.mlp.recompute for m in inserted)
    for stack, count in ((model.dit.model.backbone.enc_blocks, 1), (model.dit.model.backbone.dec_blocks, 3)):
        for group in stack:
            donor = group[count-1]
            for block in group[count:]:
                assert torch.equal(block.attn.qkv.weight, donor.attn.qkv.weight)
                assert block.attn.qkv.weight.data_ptr() != donor.attn.qkv.weight.data_ptr()
                assert not block.attn.out.weight.any() and not block.attn.out.bias.any()
                assert not block.mlp.w3.weight.any() and not block.mlp.w3.bias.any()
    lengths = (2, 1)
    hidden = tuple(torch.randn(3, 8) for _ in range(4))
    latent, t, aspect = torch.randn(2, 4, 4, 6), torch.tensor([0.37, 0.83]), torch.full((2,), 0.4055)
    pos = make_cropped_pos(0, 0, 2, 3, 2, 3)[None].repeat(2, 1, 1)
    with torch.no_grad():
        expanded = model.eval()(hidden, latent, t, lengths, pos, aspect, None)
        expected = base(latent, t, model.connector(hidden), lengths, pos, aspect)
        torch.testing.assert_close(expanded, expected, atol=9e-5, rtol=0.0)
    frozen = model.dit.model.backbone.enc_blocks[0][0].attn
    frozen_w = frozen.qkv.weight.detach().clone()
    model.dit.set_base_trainable(False)
    opt = HybridCMuon(model.dit, model.connector, cfg.optim)
    model.train()
    set_cosine_lr(opt, cfg.optim, 1)
    assert next(g['lr'] for g in opt.param_groups if g['name'] == 'xut_cmuon') == 0.0
    model(hidden, latent, t, lengths, pos, aspect, None).square().mean().backward()
    for block in inserted:
        for p in (block.attn.out.weight, block.mlp.w3.weight):
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0
    p = model.connector.proj.weight
    assert p.grad is not None and p.grad.abs().max() > 0
    frozen.max_logits[:] = [torch.full(frozen.head_shape[:1], 800.0)]
    opt.step()
    assert not frozen.max_logits and frozen.qkv.weight not in opt.state
    assert torch.equal(frozen.qkv.weight, frozen_w) and opt.last_clipped_heads == 0
    assert opt.state[p]['step'].item() == 1
    if not torch.distributed.is_gloo_available():
        pytest.skip('Gloo unavailable for stage transition/resume')
    # One local CPU rank exercises actual reducer replacement, no DCU/environment needed.
    torch.distributed.init_process_group('gloo', init_method=(tmp_path / 'gloo').as_uri(), rank=0, world_size=1)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        run = Run(torch.device('cpu'), model, wrap_ddp(model, cfg, torch.device('cpu')),
                  None, None, opt, scaler, False, resume_contract(cfg))
        monkeypatch.setattr('scripts.train.FrozenQwenTextEncoder', lambda *args: None)
        monkeypatch.setattr('scripts.train.load_vae', lambda *args: None)
        def reload(step: int, new_freeze: int | None = None) -> Run:
            contract = resume_contract(cfg)
            assert 'freeze_base_steps' not in contract
            # Verify both new and previous draft metadata can be resumed after a schedule edit.
            if new_freeze is not None:
                contract['freeze_base_steps'] = cfg.optim.freeze_base_steps
            new_cfg = cfg if new_freeze is None else replace(cfg, optim=replace(cfg.optim, freeze_base_steps=new_freeze))
            snapshot = TrainerState(step=step, optimizer=opt.state_dict(), scaler={}, rng=[], reservoir=[],
                                    reservoir_seen=0, reservoir_rng=random.Random(0).getstate(), resume_contract=contract)
            dest = tmp_path / f'checkpoint-{step}-{new_freeze}'
            write_checkpoint(model, snapshot, dest)
            loaded = read_trainer_state(dest)
            resumed = create_run(new_cfg, tmp_path, dest, torch.device('cpu'), 0, loaded)
            checkpoint_load(resumed, dest, 0, loaded)
            return resumed

        a = reload(1)
        for freeze_until in (0, 1):
            shortened = reload(1, new_freeze=freeze_until)
            assert shortened.base_trainable
            assert shortened.model.dit.model.backbone.enc_blocks[0][0].attn.qkv.weight.requires_grad
            assert shortened.optimizer.state[shortened.model.connector.proj.weight]['step'].item() == 1
        opt.zero_grad(set_to_none=True)
        set_cosine_lr(opt, cfg.optim, 2)
        run.ddp(hidden, latent, t, lengths, pos, aspect, None).square().mean().backward()
        opt.step()
        boundary = reload(2)
        assert not a.base_trainable and boundary.base_trainable
        assert not base_trainable(cfg, 1) and base_trainable(cfg, 2)
        old_ddp = run.ddp
        enter_update_stage(run, cfg, 2)
        assert run.base_trainable and run.ddp is not old_ddp and run.optimizer is opt
        assert opt.state[p]['step'].item() == 2
        for variant in (run, boundary):
            variant.optimizer.zero_grad(set_to_none=True)
            set_cosine_lr(variant.optimizer, cfg.optim, 3)
            variant.ddp(hidden, latent, t, lengths, pos, aspect, None).square().mean().backward()
            variant.optimizer.step()
        assert frozen.qkv.weight in opt.state and not torch.equal(frozen.qkv.weight, frozen_w)
        assert opt.state[p]['step'].item() == 3
        for a_w, b_w in zip(run.model.parameters(), boundary.model.parameters(), strict=True):
            torch.testing.assert_close(a_w, b_w, rtol=0, atol=0)
        b = reload(3)
        assert b.base_trainable and b.optimizer.state[b.model.connector.proj.weight]['step'].item() == 3
        extended = reload(3, new_freeze=4)
        inherited = extended.model.dit.model.backbone.enc_blocks[0][0].attn.qkv.weight
        assert not extended.base_trainable and not inherited.requires_grad
        momentum = extended.optimizer.state[inherited]['momentum_buffer']
        torch.testing.assert_close(momentum, opt.state[frozen.qkv.weight]['momentum_buffer'], rtol=0, atol=0)
        longer = replace(cfg, optim=replace(cfg.optim, freeze_base_steps=4))
        with pytest.raises(ValueError, match='cannot be negative'):
            enter_update_stage(extended, longer, -1)
        before = extended.ddp
        enter_update_stage(extended, longer, 3)
        assert extended.ddp is before and not extended.base_trainable
        enter_update_stage(extended, longer, 4)
        assert extended.ddp is not before and extended.base_trainable and inherited.requires_grad
        assert extended.optimizer.state[inherited]['momentum_buffer'] is momentum
    finally:
        torch.distributed.destroy_process_group()


def test_qwen_single_sequence_uses_dense_without_varlen_kwargs() -> None:
    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.calls = []

        def forward(self, input_ids, **kwargs):
            self.calls.append((input_ids.shape, kwargs))
            return self.layers[0](input_ids[..., None].float())

    encoder = FrozenQwenTextEncoder.__new__(FrozenQwenTextEncoder)
    torch.nn.Module.__init__(encoder)
    spy = Spy()
    encoder.model = spy
    encoder.indices = (-1,)
    encoder.use_varlen = True
    for lengths in ((1,), (3,), (1, 2)):
        ids = torch.arange(sum(lengths))
        actual, = encoder(ids, None, lengths)
        torch.testing.assert_close(actual, ids[:, None].float())
        shape, kwargs = spy.calls[-1]
        assert shape == (1, ids.numel())
        if len(lengths) == 1:
            assert kwargs['attention_mask'] is None and kwargs['position_ids'] is None
            assert not any('seq_len' in key or 'max_length' in key for key in kwargs)
        else:
            assert kwargs['cu_seq_lens_q'].tolist() == [0, 1, 3] and kwargs['max_length_q'] == 2


def test_config_and_segmented_widen() -> None:
    config = load_train_config(CONFIG)
    assert config.model.connector.layer_indices == (-4, -3, -2, -1)
    assert (config.optim.micro_batch_size, config.optim.grad_accum_steps, config.optim.global_batch_size) == (48, 11, 1056)
    assert config.optim.micro_batch_size * config.optim.grad_accum_steps * 2 == config.optim.global_batch_size
    assert config.caption.dropout.all_condition == 0.10
    assert config.model.qwen.dtype == 'bfloat16'
    r = config.runtime
    assert r.precision == 'bf16'
    assert (r.save_every_steps, r.keep_last_checkpoints, r.sample_every_steps) == (100, 5, 500)
    old = torch.arange(3 * 4 * 4).view(12, 4).float()
    new = torch.ones(24, 8)
    transfer_tensor('model.backbone.enc_blocks.0.0.attn.qkv.weight', old, new, 4, 8, 8, 16)
    torch.testing.assert_close(new.view(3, 8, 8)[:, :4, :4], old.view(3, 4, 4))
    assert not new.view(3, 8, 8)[:, :4, 4:].any()
    torch.testing.assert_close(new.view(3, 8, 8)[:, 4:, :4], torch.full((3, 4, 4), 0.25))


@dataclass(frozen=True)
class FakeRepoInfo:
    visibility: int
    private: bool


@dataclass(frozen=True)
class FakeRemoteFile:
    path: str
    size: int


class FakePublishHub:
    def __init__(self, repo: FakeRepoInfo | None) -> None:
        self.repo = repo
        self.files: dict[str, bytes] = {}
        self.folders: list[str] = []
        self.deleted: list[str] = []
        self.listings = 0
        self.bad_size = False

    def repo_exists(self, repo_id: str, repo_type: str) -> bool:
        return self.repo is not None

    def create_repo(self, repo_id: str, repo_type: str, *, visibility: str, description: str) -> FakeRepoInfo:
        assert visibility == 'private'
        self.repo = FakeRepoInfo(1, True)
        return self.repo

    def get_repo(self, repo_id: str, repo_type: str) -> FakeRepoInfo:
        assert self.repo is not None
        return self.repo

    def list_repo_files(self, repo_id: str, repo_type: str, *, recursive: bool) -> list[FakeRemoteFile]:
        assert recursive
        self.listings += 1
        directories = {Path(path).parent.as_posix() for path in self.files}
        return [FakeRemoteFile(path, len(data)) for path, data in self.files.items()] + [
            FakeRemoteFile(path, 0) for path in sorted(directories)]

    def upload_folder(self, repo_id: str, repo_type: str, folder_path: Path, *, path_in_repo: str,
                      commit_message: str, max_workers: int, use_cache: bool, disable_tqdm: bool,
                      tracker_path: Path) -> None:
        assert (max_workers, use_cache, disable_tqdm) == (8, True, True)
        assert tracker_path.parent.name == 'tracker' and tracker_path.parent != folder_path
        tracker_path.write_text('test tracker', encoding='utf-8')
        self.folders.append(path_in_repo)
        for file in folder_path.rglob('*'):
            if file.is_file():
                name = file.relative_to(folder_path).as_posix()
                self.files[f'{path_in_repo}/{name}'] = file.read_bytes() + (b'x' if self.bad_size else b'')

    def upload_file(self, repo_id: str, repo_type: str, path_or_fileobj: bytes,
                    path_in_repo: str, *, disable_tqdm: bool) -> None:
        assert disable_tqdm
        self.files[path_in_repo] = path_or_fileobj

    def delete_files(self, repo_id: str, repo_type: str, file_paths: list[str], *, commit_message: str) -> None:
        self.deleted.extend(file_paths)
        for path in file_paths:
            del self.files[path]


def publisher_options(root: Path) -> Options:
    output = root / 'run'
    output.mkdir()
    config = root / 'train.yaml'
    config.write_bytes(b'runtime: {}\n')
    return Options(output, config, root / 'state', 'test/model', 'run', 300.0, 8, 5, 0, root / 'sds' / 'data.sock')


def write_publish_fixture(root: Path, step: str, kind: str, files: tuple[str, ...]) -> None:
    folder = root / kind / step
    folder.mkdir(parents=True)
    for name in files:
        (folder / name).write_bytes(b'artifact')


def test_publisher_incremental_retention_and_privacy(tmp_path: Path) -> None:
    opt = publisher_options(tmp_path)
    weights = ('trainable.safetensors', 'trainer.pt')
    for step in (500, 600, 700, 800, 900, 1000):
        write_publish_fixture(opt.output, f'step-{step:06}', 'checkpoints', weights)
    write_publish_fixture(opt.output, '.tmp-step-002000', 'checkpoints', weights)
    write_publish_fixture(opt.output, 'step-003000', 'checkpoints', weights[:1])
    write_publish_fixture(opt.output, 'step-004000', 'checkpoints', weights)
    (opt.output / 'checkpoints/step-004000/trainer.pt').write_bytes(b'')
    write_publish_fixture(opt.output, 'step-000500', 'samples', ('grid.png',))
    (opt.output / 'metrics.jsonl').write_bytes(b'{"step":1000}\n{"unfinished":')
    hub = FakePublishHub(None)
    ensure_repo(hub, opt.repo_id)
    assert hub.repo == FakeRepoInfo(1, True)
    for step in (50, 100):
        name = f'step-{step:06}'
        hub.files.update({f'run/checkpoints/{name}/{file}': b'older' for file in weights})
    with locked(opt.state_dir / 'publisher.lock'):
        pub = Publisher(hub, opt)
        (pub.tracker / 'step-000100').write_bytes(b'tracked')
        pub.cycle(threading.Event(), False)
        assert [p.rsplit('/', 1)[1] for p in hub.folders if '/checkpoints/' in p] == [
            'step-001000', 'step-000900', 'step-000800', 'step-000700', 'step-000600']
        assert hub.folders[1] == 'run/samples/step-000500' and hub.listings == len(hub.folders) + 1
        assert set(hub.deleted) == {f'run/checkpoints/step-{step:06}/{file}'
                                    for step in (50, 100) for file in weights}
        assert not (pub.tracker / 'step-000100').exists()
        pointer = json.loads(hub.files['run/latest.json'])
        assert pointer['latest_step'] == 1000 and pointer['latest_checkpoint'] == 'run/checkpoints/step-001000'
        assert pointer['verified_checkpoints'] == [p.rsplit('/', 1)[1] for p in hub.folders if '/checkpoints/' in p]
        assert pointer['verified_samples'] == ['step-000500']
        assert hub.files['run/metrics.jsonl'] == b'{"step":1000}\n'
        pub.cycle(threading.Event(), False)
        assert len(hub.folders) == 6 and hub.listings == 7
        Publisher(hub, opt).cycle(threading.Event(), False)
        assert len(hub.folders) == 6 and hub.listings == 8
    public = FakePublishHub(FakeRepoInfo(5, False))
    with pytest.raises(PrivateRepoRequired):
        ensure_repo(public, opt.repo_id)
    with pytest.raises(PrivateRepoRequired):
        Publisher(public, opt).cycle(threading.Event(), False)
    assert not public.folders and not public.files


def test_publisher_rejects_mismatched_remote_size(tmp_path: Path) -> None:
    opt = publisher_options(tmp_path)
    write_publish_fixture(opt.output, 'step-000100', 'checkpoints', ('trainable.safetensors', 'trainer.pt'))
    hub = FakePublishHub(FakeRepoInfo(1, True))
    hub.bad_size = True
    publisher = Publisher(hub, opt)
    with pytest.raises(PublishError, match='Remote size verification failed'):
        publisher.cycle(threading.Event(), False)
    assert not publisher.state['checkpoints'] and not publisher.path.exists() and not hub.deleted
    assert 'run/latest.json' not in hub.files and not (publisher.tracker / 'step-000100').exists()


def test_publisher_syncs_redeploy_telemetry(tmp_path: Path) -> None:
    opt = publisher_options(tmp_path)
    socket_dir = opt.sds_socket.parent
    socket_dir.mkdir()
    (socket_dir / 'data.sock').write_bytes(b'ignored')
    (socket_dir / 'data.sock.owner.lock').write_bytes(b'ignored')
    queue = socket_dir / 'data.sock.queue.json'
    queue.write_bytes(b'{"cycle":0,"completed":[]}\n')
    ack = socket_dir / 'data.sock.queue.ack.log'
    ack.write_bytes(b'0\tshard.tar\n0\tincomplete')
    (opt.output / 'train.log').write_bytes(b'log line\n')
    swan = opt.output / 'swanlab/run-example'
    swan.mkdir(parents=True)
    (swan / 'run.swanlab').write_bytes(b'swanlab')
    (swan / 'private.env').write_bytes(b'excluded')
    (swan / 'process.pid').write_bytes(b'excluded')
    hub = FakePublishHub(FakeRepoInfo(1, True))
    pub = Publisher(hub, opt)
    pub.path.write_text(json.dumps({'repo_id': opt.repo_id, 'repo_prefix': opt.prefix, 'checkpoints': {},
                                  'samples': {}, 'telemetry_size': 0, 'telemetry_at': 0.0}), encoding='utf-8')
    pub = Publisher(hub, opt)
    pub.cycle(threading.Event(), False)
    assert hub.files['run/sds-state/data.sock.queue.json'] == queue.read_bytes()
    assert hub.files['run/sds-state/data.sock.queue.ack.log'] == b'0\tshard.tar\n'
    assert hub.files['run/train.log'] == b'log line\n'
    assert hub.files['run/swanlab/run-example/run.swanlab'] == b'swanlab'
    assert not any(p.endswith(('.sock', '.env', '.pid', '.lock')) for p in hub.files)
    pointer = json.loads(hub.files['run/latest.json'])
    assert pointer['sds_state_files'] == ['data.sock.queue.ack.log', 'data.sock.queue.json'] and pointer['has_swanlab']
    ack.write_bytes(b'')
    pub._telemetry(pub.state['telemetry_at'] + 301)
    assert 'run/sds-state/data.sock.queue.ack.log' not in hub.files and hub.folders == ['run/swanlab']


def archive_bytes(entries: dict[str, bytes]) -> bytes:
    data = BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as handle:
        for path, contents in entries.items():
            member = tarfile.TarInfo(path)
            member.size = len(contents)
            handle.addfile(member, BytesIO(contents))
    return data.getvalue()


def test_redeploy_restores_latest_verified_checkpoint(tmp_path: Path) -> None:
    class DownloadHub(FakePublishHub):
        def download_file(self, repo_id: str, repo_type: str, file_path: str, *, local_dir: Path,
                          revision: str | None, file_size: int | None) -> Path:
            target = local_dir / file_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.files[file_path])
            return target

        def download_repo(self, repo_id: str, repo_type: str, *, local_dir: Path, revision: str | None,
                          max_workers: int) -> Path:
            assert repo_id == redeploy.QWEN_REPO and revision == 'a' * 40
            local_dir.mkdir(parents=True, exist_ok=True)
            for name in (redeploy.QWEN_WEIGHTS, 'config.json', 'tokenizer.json'):
                (local_dir / name).write_bytes(b'qwen')
            return local_dir

    hub = DownloadHub(FakeRepoInfo(1, True))
    assets = {name: b'weight' for name in redeploy.MODELS}
    assets.update({'data-mix-inventory.tar.gz': archive_bytes({'inventory/artist.json': b'{}', 'combined.json': b'{}'}),
                   'deps-src.tar.gz': archive_bytes({'SakuraMoon/src/sakuramoon/__init__.py': b'',
                                                      'Sakuradatasetservice/src/sakuradatasetservice/__init__.py': b''}),
                   'env-dtk2604-py311.tar.gz': b'skipped', 'kernel-cache-gfx936.tar.gz': b'skipped'})
    hub.files.update({f'bootstrap/{name}': data for name, data in assets.items()})
    hub.files['bootstrap/MANIFEST.json'] = json.dumps({'schema_version': 1, 'qwen_model_id': redeploy.QWEN_REPO,
        'qwen_revision': 'a' * 40, 'files': {name: {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                                           for name, data in assets.items()}}).encode()
    hub.files['run/latest.json'] = json.dumps({'repo_prefix': 'run', 'latest_step': 100,
        'latest_checkpoint': 'run/checkpoints/step-000100', 'verified_checkpoints': ['step-000100']}).encode()
    hub.files.update({f'run/checkpoints/step-000100/{f}': b'latest' for f in redeploy.CHECKPOINT_FILES})
    hub.files.update({'run/checkpoints/step-000001/trainer.pt': b'old', 'run/swanlab/run-example/abc': b'abc',
                      'run/samples/step-000100/grid.png': b'png', 'run/metrics.jsonl': b'metrics',
                      'run/sds-state/data.sock.queue.json': b'{}'})
    project, stage = tmp_path / 'sakura-hdm', tmp_path / 'stage'
    project.mkdir()
    opt = redeploy.Options(tmp_path, 'test/model', 'run', redeploy.QWEN_REPO, True, True)
    result = redeploy.restore(hub, opt, project, stage)
    assert result.name == 'step-000100' and (result / 'trainer.pt').read_bytes() == b'latest'
    assert not (result.parent / 'step-000001').exists()
    assert (project / 'tmp/data-mix/inventory/artist.json').is_file()
    assert (tmp_path / 'SakuraMoon/src/sakuramoon/__init__.py').is_file()
    assert (project / 'tmp/data-mix/state-24-workers/data.sock.queue.json').is_file()
    assert (project / 'runs/run/samples/step-000100/grid.png').is_file()
    assert 'max_split_size_mb:256' in redeploy.commands(opt, project, result)[2]
    unsafe = tmp_path / 'unsafe.tar.gz'
    unsafe.write_bytes(archive_bytes({'inventory/../../escape': b'no'}))
    with pytest.raises(redeploy.RestoreError, match='Unsafe'):
        redeploy.extract_archive(unsafe, project, ('inventory',), False)


def test_runtime_precision(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    path = tmp_path / 'precision.yaml'
    for precision in ('bf16', 'fp16', 'fp32'):
        raw['runtime']['precision'] = precision
        path.write_text(yaml.safe_dump(raw), encoding='utf-8')
        if precision == 'fp32':
            with pytest.raises(ValueError, match='runtime.precision'):
                load_train_config(path)
        else:
            assert load_train_config(path).runtime.precision == precision


def test_compact_crop_and_token_order() -> None:
    image = Image.new('RGB', (1536, 1024), color=(20, 40, 60))
    a, p, aspect = shifted_crop(image, image.size, (256, 256), 16, 42)
    drafted = image.resize((768, 512))
    b, q, draft_aspect = shifted_crop(drafted, image.size, (256, 256), 16, 42)
    assert a.shape == (3, 256, 256) and a.dtype == torch.uint8
    assert aspect == draft_aspect == 1.5
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(p, q)
    ids, lengths = pack_sequences([(17, 29), (7,), (6, 8, 12)])
    assert ids.tolist() == [17, 29, 7, 6, 8, 12] and lengths == (2, 1, 3)


class TokenizerStub:
    pad_token_id: int | None = 0
    eos_token_id: int | None = None
    bos_token_id: int | None = None

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [1] * len(text.split())


def test_read_rows_skips_bad_png_exif(tmp_path: Path) -> None:
    pytest.importorskip('sakuramoon.data.pipeline')
    pytest.importorskip('webdataset')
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


def test_plain_prompt_and_tag_boundaries() -> None:
    pytest.importorskip('sakuramoon.data.caption')
    from sakuramoon.data.caption import CaptionPlan, CaptionTag, ConditionRequest, Tag, empty_caption_dropout_hits

    tags = (CaptionTag('copyright', Tag('series', 'series')), CaptionTag('general', Tag('sky', 'sky')),
            CaptionTag('character', Tag('hero', 'hero')), CaptionTag('artist', Tag('painter', 'painter')),
            CaptionTag('general', Tag('river', 'river')))
    for route, role in [('artist_text', 'style'), ('character_text', 'identity')]:
        plan = CaptionPlan(tags, ConditionRequest(route, role, (Tag('hidden', 'hidden'),)),
                           'blue sky', 'nl2', False, empty_caption_dropout_hits())
        assert render_prompt(plan, TokenizerStub(), 50)[0] == 'painter, hero, series, sky, river\n\nblue sky'
        assert render_prompt(plan, TokenizerStub(), 5)[0] == 'painter, hero, series, sky, river'
        assert render_prompt(plan, TokenizerStub(), 2)[0] == 'painter, hero'


def test_apply_name_binding_routes_and_preserves_nl() -> None:
    pytest.importorskip('sakuramoon.data.caption')
    from sakura_hdm.config import CaptionDropout, NlDropout
    from sakuramoon.data.caption import CaptionFields, CaptionPlan, CaptionTag, NlCandidates, Tag, empty_caption_dropout_hits

    fields = CaptionFields(
        nsfw=(), character=(Tag('hero', 'hero'),), copyright=(),
        general=(Tag('blue hair', 'blue_hair'), Tag('smile', 'smile'), Tag('outdoors', 'outdoors')),
        artists=(Tag('painter', 'painter'),), candidate_tags=frozenset({'blue_hair'}),
        nl=NlCandidates(None, None, None, None, None),
    )
    base_tags = (CaptionTag('artist', Tag('painter', 'painter')), CaptionTag('character', Tag('hero', 'hero')),
                 CaptionTag('general', Tag('blue hair', 'blue_hair')))
    nl_cfg = NlDropout(0.3, 0.3, 0.3, 0.3, 0.3)

    # Active NL or all-condition-dropped plans are untouched.
    plan_nl = CaptionPlan(base_tags, None, 'desc', 'nl2', False, empty_caption_dropout_hits())
    drop_all = CaptionDropout(0.1, 0.1, 0.6, 0.7, nl_cfg, character_bind=1.0, artist_bind=1.0)
    assert apply_name_binding(plan_nl, fields, drop_all, seed=7) is plan_nl

    no_nl_hits = replace(empty_caption_dropout_hits(), nl_all=True)
    plan_no_nl = CaptionPlan(base_tags, None, None, None, False, no_nl_hits)

    # Pure character binding keeps only the character tag.
    pure_char = apply_name_binding(plan_no_nl, fields, CaptionDropout(0.1, 0.1, 0.6, 0.7, nl_cfg, character_bind=1.0, bind_pure_ratio=1.0), seed=7)
    assert [t.tag.text for t in pure_char.tags] == ['hero']

    # Character + short non-candidate tags excludes candidate_tags ('blue_hair').
    short_char = apply_name_binding(plan_no_nl, fields, CaptionDropout(0.1, 0.1, 0.6, 0.7, nl_cfg, character_bind=1.0, bind_pure_ratio=0.0, bind_short_tags=(2, 2)), seed=7)
    assert short_char.tags[0].tag.text == 'hero'
    assert {t.tag.text for t in short_char.tags[1:]} == {'smile', 'outdoors'}

    # Pure artist binding keeps only the artist tag.
    pure_art = apply_name_binding(plan_no_nl, fields, CaptionDropout(0.1, 0.1, 0.6, 0.7, nl_cfg, character_bind=0.0, artist_bind=1.0, bind_pure_ratio=1.0), seed=7)
    assert [t.tag.text for t in pure_art.tags] == ['painter']


@pytest.mark.parametrize('shape', [(256, 256), (512, 512), (256, 384)])
def test_configured_resolution(tmp_path: Path, shape: tuple[int, int]) -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    config['data']['resolution'] = list(shape)
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    loaded = load_train_config(path)
    image = Image.new('RGB', (640, 512), (21, 43, 65))
    pixels, pos, aspect = shifted_crop(image, image.size, loaded.data.resolution, loaded.data.crop_alignment, 2)
    h, w = shape
    assert pixels.shape == (3, h, w)
    assert pos.shape == (h * w // 16**2, 2) and aspect == 1.25
    assert pos[w // 16, 0] > pos[0, 0] and pos[w // 16, 1] == pos[0, 1]


def test_arb_routes_portrait_landscape_and_square(tmp_path: Path) -> None:
    pytest.importorskip('sakuramoon.data.buckets')
    pytest.importorskip('webdataset')
    source_sizes = ((2048, 1024), (1024, 2048), (1536, 1536))
    tar = tmp_path / 'arb.tar'
    with tarfile.open(tar, 'w') as shard:
        for i, size in enumerate(source_sizes, 1):
            image = BytesIO()
            Image.new('RGB', size, (i * 30, 40, 60)).save(image, 'JPEG')
            meta = {'schema_version': 1, 'id': i, 'source': {'dataset': 'test'}, 'image': {},
                    'tags': {'general': [], 'character': [], 'artist': [], 'copyright': []}, 'captions': {}}
            for ext, payload in (('jpg', image.getvalue()), ('json', json.dumps(meta).encode())):
                member = tarfile.TarInfo(f'{i}.{ext}')
                member.size = len(payload)
                shard.addfile(member, BytesIO(payload))
    raw = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    raw['data']['resolution'] = [1024, 1024]
    path = tmp_path / 'arb.yaml'
    for enabled in (False, True):
        raw['data']['arb']['enabled'] = enabled
        path.write_text(yaml.safe_dump(raw), encoding='utf-8')
        config = load_train_config(path)
        buckets = arb_buckets(config.data)
        assert len(buckets) == (17 if enabled else 0)
        rows = list(read_rows(tar, tar.name, 0, config, TokenizerStub()))
        assert len(rows) == 3
        shapes = [row.pixels.shape[-2:] for row in rows]
        if enabled:
            assert len(set(shapes)) == 3 and shapes[0] == shapes[1][::-1] and shapes[0][0] < shapes[0][1]
            assert shapes[2] == (1024, 1024)
        else:
            assert shapes == [(1024, 1024)] * 3
        for row, (h, w), (src_w, src_h) in zip(rows, shapes, source_sizes, strict=True):
            assert h % 16 == w % 16 == 0 and 900_000 < h * w < 1_200_000
            assert row.pos.shape == (h * w // 256, 2) and torch.isfinite(row.pos).all()
            assert row.aspect == src_w / src_h
    # Verify bucketed_crop preserves real resized-canvas crop coordinates (not centered 0,0) for camera control.
    @dataclass(frozen=True)
    class _B:
        width: int
        height: int
    @dataclass(frozen=True)
    class _A:
        bucket: _B
        resized_width: int
        resized_height: int
        source_width: int
        source_height: int
    img = Image.new('RGB', (1400, 1024), (10, 20, 30))
    assign = _A(_B(1024, 1024), 1400, 1024, 1400, 1024)
    _, pos_a, _ = bucketed_crop(img, assign, 16, 1)  # type: ignore[arg-type]
    _, pos_b, _ = bucketed_crop(img, assign, 16, 2)  # type: ignore[arg-type]
    centered = make_cropped_pos(0, 0, 64, 64, 64, 64)
    assert pos_a.shape == (64 * 64, 2) and not torch.allclose(pos_a, centered)
    assert not torch.allclose(pos_a, pos_b)


def test_five_checkpoint_retention(tmp_path: Path) -> None:
    keep = load_train_config(CONFIG).runtime.keep_last_checkpoints
    steps = (100, 2000, 2100, 2200, 2300, 2400, 2500)
    for step in steps:
        (tmp_path / f'step-{step:06d}').mkdir()
        prune_checkpoints(tmp_path, keep)
        assert len(tuple(tmp_path.iterdir())) <= 5
    assert {path.name for path in tmp_path.iterdir()} == {f'step-{step:06d}' for step in steps[-5:]}


def test_fast_sds_wire_cache_and_journal(tmp_path: Path) -> None:
    pytest.importorskip('fcntl')
    pytest.importorskip('sakuradatasetservice')
    from sakuradatasetservice import DataServiceClient, RankedDataServiceClient
    from sakuradatasetservice.cache import CacheQuota
    from sakuradatasetservice.manifest import DatasetManifest, DatasetSourceIdentity, ShardRecord, write_dataset_manifest
    from sakuradatasetservice.modelscope import FetchedShard
    from scripts.sds_serve import CACHE_MARKER, FastRpcServer, FastShardCache, FastSupplyService, SupplyLimits, cycle_paths, mix_groups

    fetching, release = threading.Event(), threading.Event()

    class Provider:
        def fetch_shard(self, manifest: 'DatasetManifest', record: 'ShardRecord', cache_root: Path,
                        progress: 'DownloadProgress | None', cancelled: Callable[[], bool]) -> 'FetchedShard':
            if record.path == cold:
                fetching.set()
                if not release.wait(5):
                    raise TimeoutError('Cold fetch was not released')
            path = cache_root / record.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'abcd')
            return FetchedShard(path, record.path, record.bytes, False)

    names = tuple(f'artist_seven_sources/artist/group-{i}/1.tar' for i in range(3))
    manifest = DatasetManifest.from_shards(DatasetSourceIdentity(repo_id='test/mix', revision='main'),
                                          tuple(ShardRecord(path=name, bytes=4) for name in names))
    records = {record.path: record for record in manifest.shards}
    first, cold, last = cycle_paths(mix_groups(records, None), 42, 0)
    root = tmp_path / 'cache'
    root.mkdir()
    write_dataset_manifest(manifest, root / CACHE_MARKER)
    for name in (first, last):
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b'abcd')
    queue, sock = tmp_path / 'data.sock.queue.json', tmp_path / 'data.sock'

    def launch() -> tuple[FastSupplyService, threading.Event, threading.Thread]:
        cache = FastShardCache(root, manifest, records, Provider(), CacheQuota(8, 13), [])
        service = FastSupplyService(cache, queue, SupplyLimits(1, 1, 1), 42, False, None)
        stop, ready = threading.Event(), threading.Event()
        server = FastRpcServer(service, sock, 5.0)
        thread = threading.Thread(target=partial(server.serve, stop, ready.set), daemon=True)
        thread.start()
        if not ready.wait(10):
            stop.set()
            thread.join(10)
            pytest.fail('SDS did not reach the readiness barrier')
        return service, stop, thread

    service, stop, thread = launch()
    try:
        client = DataServiceClient(sock, worker_count=1, request_timeout_seconds=5.0)
        ranked = RankedDataServiceClient(client, rank=0, workers_per_rank=1, world_size=1)
        lease = ranked.lease(0)
        assert lease is not None and lease.record.path == first
        assert client.lease(0) == lease and service.cache_hits == 1
        old_snapshot = queue.read_bytes()
        ranked.acknowledge(lease)
        client.acknowledge(lease)
        log = service.journal_path.read_bytes()
        assert log == f'0\t{first}\n'.encode()
        assert fetching.wait(5) and client.health() is False
        assert not (root / last).exists() and service.cache.try_hit(cold) is None
        release.set()
        found = client.lease(0)
        assert found is not None and found.record.path == cold and service.downloads >= 1
    finally:
        release.set()
        stop.set()
        thread.join(12)
        assert not thread.is_alive()
    # Restore the on-disk state that would survive an unclean shutdown.
    queue.write_bytes(old_snapshot)
    service.journal_path.write_bytes(log + b'0\tunfinished')
    restored, stop, thread = launch()
    try:
        client = DataServiceClient(sock, worker_count=1, request_timeout_seconds=5.0)
        assert restored.completed == {first}
        paths = []
        for _ in range(2):
            found = client.lease(0)
            assert found is not None
            paths.append(found.record.path)
            client.acknowledge(found)
        assert set(paths) == {cold, last} and client.health() is True
    finally:
        stop.set()
        thread.join(12)
        assert not thread.is_alive()


def test_sds_warm_promotion_retry_and_cycle_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('fcntl')
    pytest.importorskip('sakuradatasetservice')
    from sakuradatasetservice.cache import CacheQuota
    from sakuradatasetservice.manifest import DatasetManifest, DatasetSourceIdentity, ShardRecord, write_dataset_manifest
    from sakuradatasetservice.modelscope import DatasetTransientError, FetchedShard
    from scripts import sds_serve as sds

    clock = [10.0]
    monkeypatch.setattr(sds, 'monotonic', lambda: clock[0])
    first_fetch, fail_first, healthy_fetch = threading.Event(), threading.Event(), threading.Event()
    attempts: list[str] = []

    class Provider:
        def fetch_shard(self, manifest: 'DatasetManifest', record: 'ShardRecord', cache_root: Path,
                        progress: 'DownloadProgress | None', cancelled: Callable[[], bool]) -> 'FetchedShard':
            name = record.path
            attempts.append(name)
            if name == retry and attempts.count(name) == 1:
                first_fetch.set()
                if not fail_first.wait(5):
                    raise TimeoutError('First transfer was not released')
                raise DatasetTransientError('Transient test transfer')
            if name == healthy:
                healthy_fetch.set()
            path = cache_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x')
            return FetchedShard(path, name, record.bytes, False)

    names = tuple(f'artist_seven_sources/artist/group-{i}/1.tar' for i in range(4))
    manifest = DatasetManifest.from_shards(DatasetSourceIdentity(repo_id='test/mix', revision='main'),
                                          tuple(ShardRecord(path=name, bytes=1) for name in names))
    records = {record.path: record for record in manifest.shards}
    retry, healthy, warm_a, warm_b = sds.cycle_paths(sds.mix_groups(records, None), 42, 0)
    root = tmp_path / 'cache'
    root.mkdir()
    write_dataset_manifest(manifest, root / sds.CACHE_MARKER)
    for name in (warm_a, warm_b):
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_bytes(b'x')
    cache = sds.FastShardCache(root, manifest, records, Provider(), CacheQuota(20, 30), [])
    service = sds.FastSupplyService(cache, tmp_path / 'queue.json', sds.SupplyLimits(1, 4, 2), 42, True, None)
    service.start()
    try:
        assert first_fetch.wait(5)
        with service.cond:
            assert service.cond.wait_for(lambda: len(service.ready) == 2, timeout=5)
            assert list(service.in_flight) == [retry]
            assert list(service.pending) == [healthy]
            assert [path for _, path, _ in service.ready] == [warm_a, warm_b]
        fail_first.set()
        assert healthy_fetch.wait(5)
        with service.cond:
            assert list(service.delayed) == [(11.0, 0, retry)]
            assert attempts == [retry, healthy]
            clock[0] = 12.0
            service.cond.notify_all()
            assert service.cond.wait_for(lambda: len(service.ready) == 4, timeout=5)
        held = service.lease(0, 0.0)
        assert held is not None and held.cycle_index == 0
        for _ in range(3):
            lease = service.lease(1, 0.0)
            assert lease is not None and lease.cycle_index == 0
            service.acknowledge(lease.lease_id, lease.worker_id, lease.state_revision)
        with service.cond:
            assert service.cond.wait_for(lambda: service.cycle == 1 and bool(service.ready), timeout=5)
            nxt = service.lease(1, 0.0)
            assert nxt is not None and nxt.cycle_index == 1 and nxt.record.path != held.record.path
            before = service.remaining, service.completed.copy(), service.journal_path.read_bytes()
            service.acknowledge(held.lease_id, held.worker_id, held.state_revision)
            service.acknowledge(held.lease_id, held.worker_id, held.state_revision)
            assert before == (service.remaining, service.completed, service.journal_path.read_bytes())
    finally:
        fail_first.set()
        service.close()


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
    pos = make_cropped_pos(0, 0, 2, 2, 2, 2).repeat(2, 1, 1)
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
    bf16_input = pow_input.detach().to(torch.bfloat16).requires_grad_(True)
    bf16_product = powlu_mul(bf16_input, 3.0)
    assert bf16_product.dtype == torch.bfloat16 and 65504.0 < bf16_product.item() < 240000.0
    bf16_product.sum().backward()
    assert torch.isfinite(bf16_input.grad).all() and torch.all(bf16_input.grad != 0)
    packed_mod = torch.ones(1, 9, requires_grad=True)
    with torch.autocast('cpu', dtype=torch.float16):
        scale, shift, gate = expand_modulations(packed_mod, torch.zeros(8000, dtype=torch.long), torch.float16)[0]
    assert scale.dtype == shift.dtype == torch.float16 and gate.dtype == torch.float32
    ((scale.float() + shift.float() + gate).sum() * 10).backward()
    torch.testing.assert_close(packed_mod.grad[0, :3], torch.full((3,), 80000.0))

    model.train()
    optimizer = HybridCMuon(model.dit, model.connector, config.optim)
    assert cmuon_chunks('model.shared_adaln_ffw.3.weight') == 0
    xut_adamw_group = next(g for g in optimizer.param_groups if g['name'] == 'xut_adamw')
    assert set(xut_adamw_group['lr_scales']) == {1.0, 0.05}
    adaln_w = model.dit.model.shared_adaln_ffw[3].weight
    with torch.no_grad():
        adaln_w.normal_(0.0, 0.2)
    prediction = model(states, latent, t, (2, 4), pos, aspect, None)
    prediction.float().square().mean().backward()
    for param in model.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()
    before = model.dit.model.backbone.enc_blocks[0][0].attn.qkv.weight.detach().clone()
    adaln_before = adaln_w.detach().clone()
    optimizer.step()
    assert not torch.equal(before, model.dit.model.backbone.enc_blocks[0][0].attn.qkv.weight)
    assert not torch.equal(adaln_before, adaln_w)
    assert optimizer.last_max_logit > 0.0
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
    # Also verify legacy mod_blocks/row_gain checkpoint states are stripped cleanly on resume.
    legacy = read_trainer_state(target)['optimizer']
    legacy_state = legacy['state']
    assert isinstance(legacy_state, dict)
    for st in legacy_state.values():
        st['mod_blocks'] = ('legacy',)
        st['row_gain'] = torch.ones(1)
        st['step'] = 4
    resumed_opt.load_state_dict(legacy)
    for st in resumed_opt.state.values():
        assert 'mod_blocks' not in st and 'row_gain' not in st
        if 'step' in st:
            assert torch.is_tensor(st['step']) and st['step'].device.type == 'cpu'


def test_qk_clip_rescales_only_exceeding_heads() -> None:
    torch.manual_seed(7)
    config = _small_config(load_train_config(CONFIG))
    dit = FlatXUDiT(config.model.xut)
    sa = dit.model.post_tread_trns.blocks[0].attn
    xa = dit.model.backbone.dec_blocks[0][0].xattn
    assert xa is not None
    # Inflate head 0 of SA and head 1 of XA, leave other heads untouched.
    sa_before = sa.qkv.weight.detach().clone().view(3, 2, 8, -1)
    xa_q_before = xa.q.weight.detach().clone().view(2, 8, -1)
    xa_kv_before = xa.kv.weight.detach().clone().view(2, 2, 8, -1)
    clear_qk_logits(dit)
    sa.max_logits.append(torch.tensor([800.0, 50.0]))
    xa.max_logits.append(torch.tensor([90.0, 400.0]))
    worst, clipped = apply_qk_clip(dit, tau=200.0)
    assert worst == 800.0 and clipped == 2
    assert not sa.max_logits and not xa.max_logits
    sa_after = sa.qkv.weight.detach().view(3, 2, 8, -1)
    # Head 0 Q & K scaled by sqrt(200/800) = 0.5; V and head 1 unchanged.
    torch.testing.assert_close(sa_after[0, 0], sa_before[0, 0] * 0.5)
    torch.testing.assert_close(sa_after[1, 0], sa_before[1, 0] * 0.5)
    torch.testing.assert_close(sa_after[2], sa_before[2])
    torch.testing.assert_close(sa_after[:2, 1], sa_before[:2, 1])
    # CrossAttention head 1 Q & K scaled by sqrt(200/400); V and head 0 unchanged.
    xa_q_after = xa.q.weight.detach().view(2, 8, -1)
    xa_kv_after = xa.kv.weight.detach().view(2, 2, 8, -1)
    s = (200.0 / 400.0) ** 0.5
    torch.testing.assert_close(xa_q_after[0], xa_q_before[0])
    torch.testing.assert_close(xa_q_after[1], xa_q_before[1] * s)
    torch.testing.assert_close(xa_kv_after[0, 0], xa_kv_before[0, 0])
    torch.testing.assert_close(xa_kv_after[0, 1], xa_kv_before[0, 1] * s)
    torch.testing.assert_close(xa_kv_after[1], xa_kv_before[1])


def test_ns4_heavy_tailed_rank1_stability() -> None:
    torch.manual_seed(0)
    u = torch.randn(16, 128, 1).pow(9)
    v = torch.randn(16, 1, 512).pow(9)
    scales = (1e-4 * (1.5 ** torch.arange(16))).view(16, 1, 1)
    out = ns4((u @ v) * scales)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert float(out.norm(dim=(-2, -1)).max()) <= 1.2
    assert float(out.abs().max()) <= 1.2
    zeros = ns4(torch.zeros(2, 64, 64))
    assert torch.count_nonzero(zeros) == 0


def test_cycle_paths_round_robin_and_cooldown() -> None:
    pytest.importorskip('fcntl')
    pytest.importorskip('sakuradatasetservice')
    from collections import Counter

    from sakuradatasetservice.manifest import ShardRecord  # pyright: ignore[reportMissingImports]
    from scripts.sds_serve import COOLDOWN_STRIDE, FULL_PASSES, cycle_paths, mix_groups

    shards: list[ShardRecord] = []
    for i in range(8):
        shards.append(ShardRecord(path=f'artist_50_100_seven_sources/artist/solo-{i}/1.tar', bytes=1))
    for i in range(4):
        for j in (1, 2):
            shards.append(ShardRecord(path=f'artist_seven_sources/artist/pair-{i}/{j}.tar', bytes=1))
    for j in (1, 2, 3):
        shards.append(ShardRecord(path=f'character_seven_sources/character/trio/{j}.tar', bytes=1))
    for j in range(1, 26):
        shards.append(ShardRecord(path=f'character_seven_sources/character/popular/{j}.tar', bytes=1))
    groups = mix_groups({s.path: s for s in shards}, None)

    legacy_rng0 = random.Random('sds-mix-v1:42:0')
    legacy_c0 = [p for quota, g in groups for p in legacy_rng0.sample(g, min(quota, len(g)))]
    legacy_rng0.shuffle(legacy_c0)
    assert cycle_paths(groups, 42, 0) == legacy_c0

    cycles = [cycle_paths(groups, 42, c) for c in range(15)]
    # Pair folders (n=2): cycles 0..1 draw 1/cycle (round-robin pass 1), cycle 2 draws round(2**0.75)=2 (full pass 2 in one cycle, then cooldown).
    for i in range(4):
        prefix = f'artist_seven_sources/artist/pair-{i}/'
        seq = [p for c in cycles for p in c if p.startswith(prefix)]
        assert len(set(seq[:2])) == 2 and len(set(seq[2:4])) == 2
        assert all(len([p for p in c if p.startswith(prefix)]) == len({p for p in c if p.startswith(prefix)}) for c in cycles)
    # Trio folder (n=3): cycles 0..1 draw 1/cycle, cycle 2+ draws round(3**0.5)=2 unique TARs per cycle.
    trio_by_cycle = [[p for p in c if '/trio/' in p] for c in cycles]
    assert len(trio_by_cycle[0]) == 1 and len(trio_by_cycle[1]) == 1 and len(trio_by_cycle[2]) == 2
    assert all(len(items) == len(set(items)) for items in trio_by_cycle)
    trio_counts = Counter(p for items in trio_by_cycle for p in items)
    assert len(trio_counts) == 3 and max(trio_counts.values()) - min(trio_counts.values()) <= 1
    # Popular folder (n=25): cycles 0..1 draw 1/cycle, cycles 2..6 draw round(25**0.75)=11 unique TARs/cycle (warmup=7 for 2 full passes), then cooldown.
    assert sum(1 for p in cycles[0] if '/popular/' in p) == 1
    assert sum(1 for p in cycles[1] if '/popular/' in p) == 1
    for c in range(2, 7):
        pop_c = [p for p in cycles[c] if '/popular/' in p]
        assert len(pop_c) == 11 and len(set(pop_c)) == 11
    pop_all = [p for c in cycles[:7] for p in c if '/popular/' in p]
    assert len(set(pop_all)) == 25 and len(pop_all) == 57
    # Verify unique within every cycle across all folders (including crossing epoch boundaries when k >= 3).
    assert all(len(c) == len(set(c)) for c in cycles)
    # Singleton folders (n=1): active in cycles 0..FULL_PASSES-1, then reviewed once per COOLDOWN_STRIDE=4 cycles.
    for i in range(8):
        target = f'artist_50_100_seven_sources/artist/solo-{i}/1.tar'
        active = [c for c, items in enumerate(cycles) if target in items]
        assert active[:FULL_PASSES] == list(range(FULL_PASSES))
        assert len(active[FULL_PASSES:FULL_PASSES + 3]) == 3
        assert all(b - a == COOLDOWN_STRIDE for a, b in zip(active[FULL_PASSES + 1:], active[FULL_PASSES + 2:]))


def test_wsd_lr_schedule_and_configs() -> None:
    cfg512 = load_train_config(ROOT / 'configs' / 'train_512_eq_xut32.yaml')
    cfg1024 = load_train_config(ROOT / 'configs' / 'train_1024_eq_xut32.yaml')
    cfg256 = load_train_config(ROOT / 'configs' / 'train_256_eq_xut32.yaml')
    assert cfg256.optim.lr_schedule == 'cosine' and cfg256.optim.stable_lr_ratio == 1.0
    assert cfg512.optim.lr_schedule == 'wsd' and cfg512.optim.stable_lr_ratio == pytest.approx(0.80) and cfg512.optim.decay_start_step == 80000
    assert cfg1024.optim.lr_schedule == 'wsd' and cfg1024.optim.stable_lr_ratio == pytest.approx(0.45) and cfg1024.optim.decay_start_step == 80000
    model = Trainable(_small_eq_config())
    opt = HybridCMuon(model.dit, model.connector, cfg512.optim)
    lr = lambda name: next(g['lr'] for g in opt.param_groups if g['name'] == name)
    # 512 WSD plateau holds exact 0.80x across 28k..80k, then cosine-decays smoothly to min_lr_ratio at 95k.
    set_cosine_lr(opt, cfg512.optim, 28000)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.80)
    assert lr('inserted_cmuon') == pytest.approx(1e-4 * 0.80)
    assert lr('connector_adamw') == pytest.approx(2e-4 * 0.80)
    set_cosine_lr(opt, cfg512.optim, 65000)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.80)
    set_cosine_lr(opt, cfg512.optim, 80000)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.80)
    set_cosine_lr(opt, cfg512.optim, 95000)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.01)
    # 1024 WSD plateau holds 0.45x across 65k..80k, midpoints cleanly at 87.5k, and reaches min_lr_ratio at 95k.
    set_cosine_lr(opt, cfg1024.optim, 65000)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.45)
    set_cosine_lr(opt, cfg1024.optim, 80000)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.45)
    set_cosine_lr(opt, cfg1024.optim, 87500)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * (0.45 + 0.01) / 2)
    set_cosine_lr(opt, cfg1024.optim, 95000)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.01)
    # Warmup and freeze_base_steps still apply under WSD.
    set_cosine_lr(opt, cfg512.optim, 250)
    assert lr('xut_cmuon') == 0.0 and lr('connector_adamw') == pytest.approx(2e-4 * 0.80 * 0.5)
    set_cosine_lr(opt, cfg512.optim, 750)
    assert lr('xut_cmuon') == pytest.approx(5e-5 * 0.80 * 0.5) and lr('connector_adamw') == pytest.approx(2e-4 * 0.80)


def test_preview_sampling_config_and_eval_tread_override() -> None:
    cfg512 = load_train_config(ROOT / 'configs/train_512_eq_xut32.yaml')
    cfg1024 = load_train_config(ROOT / 'configs/train_1024_eq_xut32.yaml')
    assert cfg512.runtime.sample_count == 8 and cfg512.runtime.sample_steps == 32 and cfg512.runtime.sample_cfg == pytest.approx(4.5)
    assert cfg512.runtime.sample_tread_gamma == pytest.approx(0.25)
    assert 'low quality' in cfg512.runtime.sample_negative_prompt
    assert len(cfg512.runtime.sample_prompts) == 8 and len(cfg512.runtime.sample_cameras) == 8
    assert cfg512.runtime.sample_seed_groups == (0, 1, 2, 3, 4, 5, 0, 0)
    assert cfg512.runtime.sample_cameras[6].x_shift == pytest.approx(0.25) and cfg512.runtime.sample_cameras[6].zoom == pytest.approx(1.33)
    assert cfg1024.runtime.sample_count == 8 and cfg1024.runtime.sample_steps == 32 and cfg1024.runtime.sample_cfg == pytest.approx(4.5)
    assert cfg1024.runtime.sample_tread_gamma == 0.0
    assert 'low quality' in cfg1024.runtime.sample_negative_prompt
    assert len(cfg1024.runtime.sample_prompts) == 8 and len(cfg1024.runtime.sample_cameras) == 8
    # Eval-time tread_rate override enables Auto-Guidance without enabling training mode.
    dit = FlatXUDiT(_small_eq_config().model.xut).eval()
    lat = torch.randn(2, 4, 4, 4)
    t = torch.full((2,), 0.5)
    txt = torch.randn(6, dit.model.ctx_proj.in_features)
    pos = make_cropped_pos(0, 0, 2, 2, 2, 2)[None].repeat(2, 1, 1)
    aspect = torch.zeros(2)
    out0 = dit(lat, t, txt, (3, 3), pos, aspect, tread_rate=0.0)
    out25 = dit(lat, t, txt, (3, 3), pos, aspect, tread_rate=0.25)
    assert out0.shape == lat.shape and out25.shape == lat.shape
    assert torch.isfinite(out0).all() and torch.isfinite(out25).all()
    assert not dit.training


def test_sds_skips_persistently_unreachable_shard_and_rolls_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip('fcntl')
    pytest.importorskip('sakuradatasetservice')
    from sakuradatasetservice.cache import CacheQuota
    from sakuradatasetservice.manifest import DatasetManifest, DatasetSourceIdentity, ShardRecord, write_dataset_manifest
    from sakuradatasetservice.modelscope import DatasetTransientError, FetchedShard

    from scripts import sds_serve as sds

    clock = [100.0]
    monkeypatch.setattr(sds, 'monotonic', lambda: clock[0])
    dead_name = 'artist_seven_sources/artist/dead_%2B/1.tar'
    good_name = 'artist_seven_sources/artist/good/1.tar'

    class Provider:
        def fetch_shard(self, manifest: 'DatasetManifest', record: 'ShardRecord', cache_root: Path,
                        progress: 'DownloadProgress | None', cancelled: Callable[[], bool]) -> 'FetchedShard':
            if record.path == dead_name:
                raise DatasetTransientError('HTTP 404 permanently unreachable')
            path = cache_root / record.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x')
            return FetchedShard(path, record.path, record.bytes, False)

    manifest = DatasetManifest.from_shards(DatasetSourceIdentity(repo_id='test/mix', revision='main'),
                                           (ShardRecord(path=dead_name, bytes=1), ShardRecord(path=good_name, bytes=1)))
    records = {record.path: record for record in manifest.shards}
    root = tmp_path / 'cache'
    root.mkdir()
    write_dataset_manifest(manifest, root / sds.CACHE_MARKER)
    cache = sds.FastShardCache(root, manifest, records, Provider(), CacheQuota(20, 30), [])
    service = sds.FastSupplyService(cache, tmp_path / 'queue.json', sds.SupplyLimits(1, 2, 1), 42, True, None)
    service.start()
    try:
        # Advance simulated clock across bounded backoff retries so the dead shard is skipped instead of deadlocking rollover.
        for _ in range(12):
            with service.cond:
                if dead_name in service.completed:
                    break
                clock[0] += 30.0
                service.cond.notify_all()
            time.sleep(0.05)
        assert dead_name in service.completed
        lease = service.lease(0, 2.0)
        assert lease is not None and lease.record.path == good_name and lease.cycle_index == 0
        service.acknowledge(lease.lease_id, lease.worker_id, lease.state_revision)
        with service.cond:
            assert service.cond.wait_for(lambda: service.cycle == 1, timeout=5)
    finally:
        service.close()


def test_qwen_image_prompt_framing_slices_prefix_and_keeps_suffix() -> None:
    class Spy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.calls = []

        def forward(self, input_ids, **kwargs):
            self.calls.append((input_ids.clone(), kwargs))
            return self.layers[0](input_ids[..., None].float())

    encoder = FrozenQwenTextEncoder.__new__(FrozenQwenTextEncoder)
    torch.nn.Module.__init__(encoder)
    spy = Spy()
    encoder.model = spy
    encoder.indices = (-1,)
    encoder.use_varlen = True
    encoder.prompt_framing = 'qwen_image'
    encoder.prefix_ids = (900, 901, 902)
    encoder.suffix_ids = (990, 991)

    # Packed varlen: two bodies [10, 11] and [20] -> framed [900,901,902, 10,11, 990,991] + [900,901,902, 20, 990,991]
    ids = torch.tensor([10, 11, 20], dtype=torch.long)
    out, = encoder(ids, None, (2, 1))
    assert encoder.output_lengths((2, 1)) == (4, 3)
    assert out.squeeze(-1).tolist() == [10.0, 11.0, 990.0, 991.0, 20.0, 990.0, 991.0]
    seen_ids, kwargs = spy.calls[-1]
    assert seen_ids.squeeze(0).tolist() == [900, 901, 902, 10, 11, 990, 991, 900, 901, 902, 20, 990, 991]
    assert kwargs['cu_seq_lens_q'].tolist() == [0, 7, 13] and kwargs['max_length_q'] == 7

    # Single-sequence flat path
    single, = encoder(torch.tensor([42], dtype=torch.long), None, (1,))
    assert single.squeeze(-1).tolist() == [42.0, 990.0, 991.0]

    # Padded dense path matches packed path exactly
    dense = torch.tensor([[10, 11], [20, 0]], dtype=torch.long)
    mask = torch.tensor([[True, True], [True, False]])
    out_dense, = encoder(dense, mask, (2, 1))
    torch.testing.assert_close(out_dense, out)





