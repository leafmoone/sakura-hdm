"""Serve the four-repository ModelScope mix from an existing SDS inventory."""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable
from functools import lru_cache
import json
import os
from pathlib import Path, PurePosixPath
import random
import signal
import tempfile
import threading
from typing import BinaryIO

from sakuradatasetservice import DataServiceLimits, DataServiceServer, DataServiceSessionIdentity, DataSupplyService
from sakuradatasetservice.cache import CacheQuota, ShardCache
from sakuradatasetservice.config import DataTransportConfig
from sakuradatasetservice.manifest import DatasetManifest, DatasetSourceIdentity, ShardRecord, parse_dataset_manifest_bytes
from sakuradatasetservice.modelscope import FetchedShard, ModelScopeDatasetTransport, fetch_dataset_shard
from sakuradatasetservice.service import DataServiceError, _QueueState, _QueueStore, _Row

SOURCES = {'artist_seven_sources': 1, 'character_seven_sources': 1,
           'artist_50_100_seven_sources': 2, 'character_50_100_seven_sources': 2}


def catalog(root: Path) -> tuple[DatasetManifest, dict[str, DatasetManifest]]:
    inventory = root / 'inventory' if (root / 'inventory').is_dir() else root
    origins = {name: parse_dataset_manifest_bytes((inventory / f'{name}.json').read_bytes()) for name in SOURCES}
    for name, origin in origins.items():
        if origin.source.repo_id != f'leafmoone/{name}':
            raise ValueError(f'Unexpected source for {name}: {origin.source.repo_id}')
    records = tuple(ShardRecord(path=f'{name}/{s.path}', bytes=s.bytes)
                    for name, m in origins.items() for s in m.shards if s.path.split('/', 1)[0] in ('artist', 'character'))
    combined = root / 'combined.json'
    if combined.is_file():
        manifest = parse_dataset_manifest_bytes(combined.read_bytes())
        if {s.path: s.bytes for s in manifest.shards} != {s.path: s.bytes for s in records}:
            raise ValueError(f'{combined} does not match the four inventories')
    else:
        manifest = DatasetManifest.from_shards(DatasetSourceIdentity(repo_id='localops/modelscope-sakura-mix',
                                                                     revision='folder-mix-v1'), records)
    return manifest, origins


class MixQueue(_QueueStore):
    def __init__(self, path: Path, manifest: DatasetManifest, seed: int, missing: frozenset[str]) -> None:
        super().__init__(path, manifest, missing, sampling='balance', seed=seed)
        groups: defaultdict[str, list[str]] = defaultdict(list)
        for shard in sorted(self.paths):
            groups[PurePosixPath(shard).parent.as_posix()].append(shard)
        self.groups = tuple((SOURCES[folder.split('/', 1)[0]], paths) for folder, paths in sorted(groups.items()))

    @lru_cache(maxsize=3)
    def new(self, cycle: int) -> _QueueState:
        rng = random.Random(f'sds-mix-v1:{self.seed}:{cycle}')
        paths = [p for quota, group in self.groups for p in rng.sample(group, min(quota, len(group)))]
        rng.shuffle(paths)
        return _QueueState(cycle, tuple(_Row(p, 'pending') for p in paths))

    def load(self) -> _QueueState | None:
        if not self.path.exists():
            return None
        raw = json.loads(self.path.read_bytes())
        cycle = raw.get('cycle')
        paths = raw.get('completed')
        if type(cycle) is not int or cycle < 0 or not isinstance(paths, list) or any(not isinstance(p, str) for p in paths):
            raise DataServiceError(f'Invalid mixed queue state: {self.path}')
        completed = set(paths)
        rows = self.new(cycle).rows
        if not completed <= {row.path for row in rows}:
            raise DataServiceError(f'Completed shards do not match the selected cycle: {self.path}')
        return _QueueState(cycle, tuple(_Row(row.path, 'completed') if row.path in completed else row for row in rows))

    def save(self, state: _QueueState) -> None:
        # Pending order is deterministic; active leases become pending after restart.
        # Do not rewrite the full 448k-shard inventory on each lease/ACK.
        payload = {'cycle': state.cycle, 'completed': [row.path for row in state.rows if row.status == 'completed']}
        with tempfile.NamedTemporaryFile('w', dir=self.path.parent, prefix='.queue-', delete=False, encoding='utf-8') as file:
            temporary = Path(file.name)
            try:
                json.dump(payload, file, separators=(',', ':'))
                file.flush()
                os.fsync(file.fileno())
            except OSError:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)


class ModelScopeRouter:
    def __init__(self, origins: dict[str, DatasetManifest], transport: ModelScopeDatasetTransport | None,
                 policy: DataTransportConfig) -> None:
        self.origins = origins
        self.index = {name: {s.path: s for s in manifest.shards} for name, manifest in origins.items()}
        self.transport = transport
        self.streams_per_shard = policy.streams_per_shard
        self.stream_chunk_bytes = policy.stream_chunk_bytes

    def download(self, manifest: DatasetManifest, shard: ShardRecord, output: BinaryIO, **kwargs: object) -> None:
        name, path = shard.path.split('/', 1)
        origin = self.index[name][path]
        if origin.bytes != shard.bytes:
            raise DataServiceError(f'Shard size mismatch for {shard.path}')
        if self.transport is None:
            raise DataServiceError(f'Warm cache does not have {shard.path}; enable ModelScope downloads')
        self.transport.download(self.origins[name], origin, output, **kwargs)

    def fetch_shard(self, manifest: DatasetManifest, shard_path: str, cache_root: Path,
                    **kwargs: Callable[..., object] | None) -> FetchedShard:
        return fetch_dataset_shard(self, manifest, shard_path, cache_root, **kwargs)


def import_cached_shards(manifest: DatasetManifest, cache_dir: Path, origins: list[Path]) -> frozenset[str]:
    records = {record.path: record.bytes for record in manifest.shards}
    cached: set[str] = set()
    for root in [cache_dir, *origins]:
        for path in root.rglob('*.tar'):
            relative = path.relative_to(root).as_posix()
            if relative in cached or path.is_symlink() or records.get(relative) != path.stat().st_size:
                continue
            target = cache_dir / relative
            if root != cache_dir and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(path, target)
            if not target.is_symlink() and target.stat().st_size == records[relative]:
                cached.add(relative)
    return frozenset(cached)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--inventory-root', type=Path, default=Path('tmp/data-mix'))
    parser.add_argument('--socket', type=Path, default=Path('tmp/data-mix/state-24-workers/data.sock'))
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--import-cache', type=Path, action='append', default=[])
    parser.add_argument('--cache-only', action='store_true')
    parser.add_argument('--workers', type=int, default=24, help='Total SDS workers across ranks')
    parser.add_argument('--download-concurrency', type=int, default=24)
    parser.add_argument('--lookahead', type=int, default=256)
    parser.add_argument('--cache-soft-gib', type=int, default=580)
    parser.add_argument('--cache-hard-gib', type=int, default=660)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not (1 <= args.workers <= args.lookahead and args.download_concurrency > 0):
        parser.error('require positive workers/concurrency and lookahead >= global workers')
    if not 0 < args.cache_soft_gib < args.cache_hard_gib:
        parser.error('require 0 < --cache-soft-gib < --cache-hard-gib')
    root = args.project_root.resolve()
    manifest, origins = catalog(root / args.inventory_root)
    policy = DataTransportConfig()
    transport = None if args.cache_only else ModelScopeDatasetTransport.from_token_environment('MODELSCOPE_API_TOKEN', policy)
    socket = (root / args.socket).absolute()
    cache_dir = (root / args.cache_dir).absolute()
    pending_quota = CacheQuota(args.cache_soft_gib * 2**30, args.cache_hard_gib * 2**30)
    cache = ShardCache(cache_dir, manifest, ModelScopeRouter(origins, transport, policy), pending_quota)
    cached = import_cached_shards(manifest, cache_dir, [root / path for path in args.import_cache])
    missing = frozenset(s.path for s in manifest.shards if s.path not in cached) if args.cache_only else frozenset()
    if args.cache_only and ({p.split('/', 1)[0] for p in cached} != SOURCES.keys() or len(cached) < args.workers):
        parser.error('cache-only requires all four sources and at least one cached TAR per worker')
    if args.cache_only and sum(s.bytes for s in manifest.shards if s.path in cached) > pending_quota.high_bytes:
        parser.error('cache-only working set exceeds the serving cache quota')
    socket.parent.mkdir(parents=True, exist_ok=True)
    queue = socket.with_name(f'{socket.name}.queue.json')
    service = DataSupplyService(manifest, cache, queue, socket.with_name(f'{socket.name}.owner.lock'),
                                DataServiceSessionIdentity(manifest.dataset_id, args.workers),
                                DataServiceLimits(args.download_concurrency, args.lookahead, args.workers, args.workers), repeat=True)
    service.store = MixQueue(queue, manifest, args.seed, missing)
    server = DataServiceServer(service, socket, request_timeout_seconds=300.0)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    print(f'SDS cache_only={args.cache_only} cached_tars={len(cached)} cycle_tars={len(service.store.new(0).rows)} '
          f'cache_soft_gib={args.cache_soft_gib} cache_hard_gib={args.cache_hard_gib}', flush=True)
    server.serve(stop, ready_callback=lambda: print(f'Ready: {server.socket_path}', flush=True))


if __name__ == '__main__':
    main()
