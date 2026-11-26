from collections.abc import Callable
from dataclasses import replace
from functools import partial
from io import BytesIO
import json
from pathlib import Path
import random
import tarfile
import threading
from typing import TYPE_CHECKING

import yaml

from PIL import Image, PngImagePlugin
import pytest
from safetensors.torch import load_file
import torch

from sakura_hdm.config import TrainConfig, load_train_config
from sakura_hdm.data import arb_buckets, make_cropped_pos, pack_sequences, pad_sequences, read_rows, render_prompt, shifted_crop
from sakura_hdm.text_encoder import FrozenQwenTextEncoder
from sakura_hdm.optim import HybridCMuon
from sakura_hdm.xut_flat import (FlatXUDiT, expand_modulations, gated_residual, powlu_mul,
                                 transfer_tensor, transfer_widened_weights)
from scripts.train import TrainerState, Trainable, prune_checkpoints, read_trainer_state, write_checkpoint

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
