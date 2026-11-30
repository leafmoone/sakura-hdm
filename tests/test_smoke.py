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
from typing import TYPE_CHECKING
from unittest.mock import patch

import yaml

from PIL import Image, PngImagePlugin
import pytest
from safetensors.torch import load_file
import torch

from sakura_hdm.config import TrainConfig, load_train_config
from sakura_hdm.data import arb_buckets, make_cropped_pos, pack_sequences, pad_sequences, read_rows, render_prompt, shifted_crop
from sakura_hdm.text_encoder import FrozenQwenTextEncoder
from sakura_hdm.optim import HybridCMuon, _anchor_block, _mod_blocks, _mod_block_step, cmuon_chunks, ns4
from sakura_hdm.xut_flat import (FlatXUDiT, expand_modulations, gated_residual, powlu_mul,
                                 transfer_tensor, transfer_widened_weights)
from scripts import redeploy
from scripts.ms_publish import Options, PrivateRepoRequired, PublishError, Publisher, ensure_repo, locked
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
    adaln_row_norms = adaln_before.norm(dim=-1)
    optimizer.step()
    assert not torch.equal(before, model.dit.model.backbone.enc_blocks[0][0].attn.qkv.weight)
    assert not torch.equal(adaln_before, adaln_w)
    torch.testing.assert_close(adaln_w.norm(dim=-1), adaln_row_norms, rtol=1e-5, atol=1e-6)
    anchors = optimizer.state[adaln_w]['mod_blocks']
    assert [a[0].shape[-1] for a in anchors] == [51, 13]  # small model, not just production width
    for w, (u, c, _, _) in zip(_mod_blocks(adaln_w, False), anchors, strict=True):
        torch.testing.assert_close((w * u).sum((-2, -1), keepdim=True), c, rtol=1e-5, atol=1e-6)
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
    resumed_w = resumed.dit.model.shared_adaln_ffw[3].weight
    optimizer.zero_grad(set_to_none=True)
    resumed_w.grad = torch.randn_like(adaln_w)
    adaln_w.grad = resumed_w.grad.clone()
    optimizer.step()
    with patch('sakura_hdm.optim._shared_mod_means', side_effect=AssertionError('resume recalibrated')):
        resumed_opt.step()
    torch.testing.assert_close(resumed_w, adaln_w, rtol=0, atol=0)


@pytest.mark.parametrize('width,time', [(1280, True), (1280, False), (5120, False)])
@torch.no_grad()
def test_modulation_widened_tangent_and_zero_tail(width: int, time: bool) -> None:
    cols = torch.arange(width).reshape(1, -1)
    old_ids, new_ids = _mod_blocks(cols, time)
    halves = 2 if time else 1
    expected = cols % (width // halves) < (1024 if width == 1280 else 4096) // halves
    torch.testing.assert_close(old_ids.flatten(), cols[expected])
    torch.testing.assert_close(new_ids.flatten(), cols[~expected])
    w = torch.zeros(3, width)
    old, tail = _mod_blocks(w, time)
    old[0, 0, 0], old[0, 0, 1], tail[1, 0, 2] = 0.5, 0.75, 1e-14
    for blk in (old, tail):
        mean = torch.zeros_like(blk[:1]); mean[0, 0, 0] = 1.
        anchor = _anchor_block(blk, mean, w.norm(dim=1)[:, None, None], width)
        u, c, r, ball = anchor
        grad = torch.zeros_like(blk); m = torch.zeros_like(blk); v = torch.zeros_like(blk)
        # Pure DC / sphere-radial gradient, and legacy normal first moment.
        grad[:, 0, 0] = 2.; m[:, 0, 0] = 3.
        if blk is old:
            grad[0, 0, 1] = 4.; m[0, 0, 1] = 5.
        initial = blk.clone()
        def step() -> None:
            _mod_block_step(blk, grad, m, v, anchor, (0.9, 0.999), 0.01, 1., 1e-8, transport_legacy=True)
        step()
        torch.testing.assert_close(blk, initial, rtol=0, atol=0)
        assert m.count_nonzero() == v.count_nonzero() == 0
        grad.zero_(); grad[:, 0, 3] = 3.
        step(); step()
        torch.testing.assert_close((blk * u).sum((-2, -1), keepdim=True), c)
        ac_norm = (blk - c * u).norm(dim=(-2, -1), keepdim=True)
        torch.testing.assert_close(ac_norm[~ball], r[~ball])
        radial_m = (m * (blk - c * u)).sum((-2, -1), keepdim=True)
        torch.testing.assert_close(radial_m[~ball], torch.zeros_like(radial_m[~ball]), atol=1e-7, rtol=0)
        assert (ac_norm[ball] > 0).all() and (ac_norm[ball] <= r[ball] + 1e-7).all()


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
    groups = mix_groups({s.path: s for s in shards}, None)

    legacy_rng0 = random.Random('sds-mix-v1:42:0')
    legacy_c0 = [p for quota, g in groups for p in legacy_rng0.sample(g, min(quota, len(g)))]
    legacy_rng0.shuffle(legacy_c0)
    assert cycle_paths(groups, 42, 0) == legacy_c0

    cycles = [cycle_paths(groups, 42, c) for c in range(15)]
    # Pair folders (n=2): 3 full passes = cycles 0..5, zero back-to-back repeat across all active turns.
    for i in range(4):
        prefix = f'artist_seven_sources/artist/pair-{i}/'
        seq = [next(p for p in c if p.startswith(prefix)) for c in cycles if any(p.startswith(prefix) for p in c)]
        assert len(set(seq[:2])) == 2 and len(set(seq[2:4])) == 2 and len(set(seq[4:6])) == 2
        assert all(a != b for a, b in zip(seq, seq[1:]))
    # Trio folder (n=3): 3 full passes = cycles 0..8, each chunk of 3 covers all 3 TARs without back-to-back repeat.
    trio_seq = [next(p for p in c if '/trio/' in p) for c in cycles if any('/trio/' in p for p in c)]
    for start in (0, 3, 6):
        assert len(set(trio_seq[start:start + 3])) == 3
    assert all(a != b for a, b in zip(trio_seq, trio_seq[1:]))
    # Singleton folders (n=1): active in cycles 0, 1, 2 (FULL_PASSES=3), then reviewed once per COOLDOWN_STRIDE=4 cycles.
    for i in range(8):
        target = f'artist_50_100_seven_sources/artist/solo-{i}/1.tar'
        active = [c for c, items in enumerate(cycles) if target in items]
        assert active[:FULL_PASSES] == [0, 1, 2]
        assert len(active[FULL_PASSES:FULL_PASSES + 3]) == 3
        assert all(b - a == COOLDOWN_STRIDE for a, b in zip(active[FULL_PASSES + 1:], active[FULL_PASSES + 2:]))


