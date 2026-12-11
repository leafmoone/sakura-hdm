"""Serve the four-repository ModelScope mix using the SDS v4 client protocol."""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict, deque
from collections.abc import Callable, Mapping
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
from functools import partial
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import signal
import socket
import stat
import tempfile
import threading
from time import monotonic
from typing import BinaryIO, Protocol, TextIO

from sakuradatasetservice.cache import CacheQuota
from sakuradatasetservice.config import DataTransportConfig
from sakuradatasetservice.manifest import (DatasetManifest, DatasetSourceIdentity, ShardRecord,
                                             parse_dataset_manifest_bytes, write_dataset_manifest)
from sakuradatasetservice.modelscope import (DatasetAuthenticationError, DatasetTransientError, DatasetTransportError,
                                               DownloadProgress, FetchedShard, ModelScopeDatasetTransport, fetch_dataset_shard)
from sakuradatasetservice.service import DataServiceError
from sakuradatasetservice.service_protocol import (MAX_SERVICE_FRAME_BYTES, SERVICE_PROTOCOL_VERSION,
    DataServiceProtocolError, DataServiceSessionIdentity, ShardLeaseDescriptor, canonical_json_bytes, parse_frame)

SOURCES = {'artist_seven_sources': 1, 'character_seven_sources': 1,
           'artist_50_100_seven_sources': 1, 'character_50_100_seven_sources': 1}
FULL_PASSES = 2
COOLDOWN_STRIDE = 4
CYCLE_QUOTA_POWER = 0.75
CYCLE_QUOTA_CAP = 128
WEIGHTED_START_CYCLE = 2
CACHE_MARKER = '.sakuradatasetservice-manifest.json'
PARTIAL = re.compile(r'(.+\.tar)\.partial(?:\.assembling|\.range-[^/]+)?\Z')
ACK_COMPACT_INTERVAL = 2000


class ShardProvider(Protocol):
    def fetch_shard(self, manifest: DatasetManifest, record: ShardRecord, cache_root: Path,
                    progress: DownloadProgress | None, cancelled: Callable[[], bool]) -> FetchedShard: ...


class Writer(Protocol):
    def write(self, payload: bytes) -> int: ...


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


class ModelScopeRouter:
    def __init__(self, origins: dict[str, DatasetManifest], transport: ModelScopeDatasetTransport | None,
                 policy: DataTransportConfig) -> None:
        self.origins = origins
        self.index = {name: {s.path: s for s in manifest.shards} for name, manifest in origins.items()}
        self.transport = transport
        self.streams_per_shard = policy.streams_per_shard
        self.stream_chunk_bytes = policy.stream_chunk_bytes

    def download(self, manifest: DatasetManifest, shard: ShardRecord, output: Writer, *, start_offset: int,
                 end_offset: int | None, cancelled: Callable[[], bool] | None) -> None:
        name, path = shard.path.split('/', 1)
        origin = self.index[name][path]
        if origin.bytes != shard.bytes or self.transport is None:
            raise DataServiceError(f'Cannot download mixed shard {shard.path}: missing transport or wrong inventory size')
        self.transport.download(self.origins[name], origin, output, start_offset=start_offset, end_offset=end_offset,
                                cancelled=cancelled)

    def fetch_shard(self, manifest: DatasetManifest, record: ShardRecord, cache_root: Path,
                    progress: DownloadProgress | None, cancelled: Callable[[], bool]) -> FetchedShard:
        # The upstream transfer helper scans its manifest; give it only the indexed record.
        transfer_manifest = DatasetManifest.from_shards(manifest.source, (record,))
        return fetch_dataset_shard(self, transfer_manifest, record.path, cache_root,
                                   progress=progress, cancelled=cancelled)


class CacheBusy(DatasetTransientError):
    """Only live pins or reservations prevent this shard from fitting."""


class FastShardCache:
    def __init__(self, root: Path, manifest: DatasetManifest, records: Mapping[str, ShardRecord],
                 router: ShardProvider, quota: CacheQuota, imports: list[Path]) -> None:
        self.root, self.manifest, self.records, self.router, self.quota = root.absolute(), manifest, records, router, quota
        self.lock = threading.Lock()
        self.lru: OrderedDict[str, int] = OrderedDict()
        self.partials: dict[str, int] = {}
        self.reservations: dict[str, int] = {}
        self.pinned: set[str] = set()
        self.cached_bytes = self.partial_bytes = self.other_bytes = self.reserved_bytes = 0
        self._load(imports)

    def _load(self, imports: list[Path]) -> None:
        marker = self.root / CACHE_MARKER
        if self.root.is_symlink() or marker.is_symlink():
            raise DataServiceError('Cache root and manifest marker must not be symlinks')
        self.root.mkdir(parents=True, exist_ok=True)
        if marker.exists():
            if parse_dataset_manifest_bytes(marker.read_bytes()) != self.manifest:
                raise DataServiceError(f'Cache belongs to a different manifest: {self.root}')
        elif any(self.root.iterdir()):
            raise DataServiceError(f'Nonempty cache has no manifest marker: {self.root}')
        else:
            write_dataset_manifest(self.manifest, marker)
        for source in imports:
            for src in source.rglob('*.tar'):
                name = src.relative_to(source).as_posix()
                record = self.records.get(name)
                if record is None or src.is_symlink() or src.stat().st_size != record.bytes:
                    continue
                dest = self.root / name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    os.link(src, dest)
        complete: list[tuple[int, str, int]] = []
        for path in self.root.rglob('*'):
            if path == marker:
                continue
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise DataServiceError(f'Cache entry is not a regular file: {path}')
            name = path.relative_to(self.root).as_posix()
            record = self.records.get(name)
            partial = PARTIAL.fullmatch(name)
            if record is not None and info.st_size == record.bytes:
                complete.append((info.st_mtime_ns, name, info.st_size))
            elif partial is not None and partial[1] in self.records:
                owner = partial[1]
                self.partials[owner] = self.partials.get(owner, 0) + info.st_size
            else:
                self.other_bytes += info.st_size
        self.lru.update((name, size) for _, name, size in sorted(complete))
        self.cached_bytes = sum(self.lru.values())
        self.partial_bytes = sum(self.partials.values())

    def pin(self, path: str) -> None:
        with self.lock:
            self.pinned.add(path)

    def unpin(self, path: str) -> None:
        with self.lock:
            self.pinned.remove(path)

    def try_hit(self, path: str) -> Path | None:
        with self.lock:
            if path not in self.lru:
                return None
            self.lru.move_to_end(path)
            return self.root / path

    def _reserve(self, record: ShardRecord, protected: frozenset[str]) -> None:
        path = record.path
        previous = self.partials.get(path, 0)
        peak = max(2 * record.bytes, previous)
        if self.other_bytes + peak > self.quota.high_bytes:
            raise DataServiceError(f'Shard {path} cannot fit in the cache hard quota')
        fixed = self.other_bytes + self.partial_bytes + self.reserved_bytes + peak - previous
        projected = fixed + self.cached_bytes
        if projected > self.quota.high_bytes:
            target = max(self.quota.low_bytes, fixed)
            evictable = (name for name in self.lru if name not in self.pinned and
                         name not in protected and name not in self.reservations)
            evict: list[str] = []
            for name in evictable:
                evict.append(name)
                projected -= self.lru[name]
                if projected <= target:
                    break
            if projected > self.quota.high_bytes:
                raise CacheBusy(f'Cache quota temporarily blocked while reserving {path}')
            for name in evict:
                (self.root / name).unlink()
                self.cached_bytes -= self.lru.pop(name)
        self.reservations[path] = peak
        self.reserved_bytes += peak - previous

    def fetch(self, path: str, protected: frozenset[str], progress: DownloadProgress | None,
              cancelled: Callable[[], bool]) -> tuple[Path, bool]:
        record = self.records[path]
        with self.lock:
            if path in self.lru:
                self.lru.move_to_end(path)
                return self.root / path, True
            if path in self.reservations:
                raise DataServiceError(f'Duplicate cache reservation for {path}')
            self._reserve(record, protected)
        success = False
        try:
            result = self.router.fetch_shard(self.manifest, record, self.root, progress, cancelled)
            success = True
            return result.path, result.cache_hit
        finally:
            dest = self.root / path
            remaining = 0
            try:
                if not success and dest.parent.is_dir():
                    for entry in dest.parent.glob(f'{dest.name}.partial*'):
                        if PARTIAL.fullmatch(entry.name) and entry.is_file():
                            remaining += entry.stat().st_size
            finally:
                with self.lock:
                    previous = self.partials.pop(path, 0)
                    self.partial_bytes += remaining - previous
                    self.reserved_bytes -= self.reservations.pop(path) - previous
                    if remaining:
                        self.partials[path] = remaining
                    if success:
                        self.lru[path] = record.bytes
                        self.cached_bytes += record.bytes


def mix_groups(records: Mapping[str, ShardRecord], eligible: frozenset[str] | None) -> tuple[tuple[int, list[str]], ...]:
    groups: defaultdict[str, list[str]] = defaultdict(list)
    for path in sorted(records if eligible is None else eligible):
        groups[PurePosixPath(path).parent.as_posix()].append(path)
    return tuple((SOURCES[folder.split('/', 1)[0]], paths) for folder, paths in sorted(groups.items()))


def _folder_deck(group: list[str], first: list[str], folder: str, seed: int, pass_index: int, sep: int = 1) -> list[str]:
    n = len(group)
    if n == 1:
        return group
    first_set = set(first)
    rest = [path for path in group if path not in first_set]
    random.Random(f'sds-rr-v2:{seed}:{folder}:0').shuffle(rest)
    deck = [*first, *rest]
    window = min(n - 1, max(1, sep))
    for epoch in range(1, pass_index + 1):
        rng = random.Random(f'sds-rr-v2:{seed}:{folder}:{epoch}')
        head: list[str] = []
        used: set[str] = set()
        for j in range(window):
            forbidden = used | set(deck[-(window - j):])
            pick = rng.choice([path for path in group if path not in forbidden])
            head.append(pick)
            used.add(pick)
        tail = [path for path in group if path not in used]
        rng.shuffle(tail)
        deck = [*head, *tail]
    return deck


def _folder_slice(group: list[str], first: list[str], folder: str, seed: int, start: int, count: int) -> list[str]:
    n = len(group)
    if n == 1:
        return [group[0]] * count
    sep = max(1, count - 1)
    out: list[str] = []
    cached_ep = -1
    deck: list[str] = []
    for idx in range(start, start + count):
        ep, pos = divmod(idx, n)
        if ep != cached_ep:
            deck = _folder_deck(group, first, folder, seed, ep, sep=sep)
            cached_ep = ep
        out.append(deck[pos])
    return out


def _cycle_quota(quota: int, n: int, cycle: int) -> int:
    if cycle < WEIGHTED_START_CYCLE:
        return min(quota, n)
    return min(n, CYCLE_QUOTA_CAP, max(quota, round(n ** CYCLE_QUOTA_POWER)))


def cycle_paths(groups: tuple[tuple[int, list[str]], ...], seed: int, cycle: int, *,
                full_passes: int = FULL_PASSES, cooldown: int = COOLDOWN_STRIDE) -> list[str]:
    if type(cycle) is not int or cycle < 0:
        raise DataServiceError('invalid mixed queue cycle')
    rng0 = random.Random(f'sds-mix-v1:{seed}:0')
    first_picks = [rng0.sample(group, min(quota, len(group))) for quota, group in groups]
    if cycle == 0:
        paths = [path for picked in first_picks for path in picked]
        rng0.shuffle(paths)
        return paths
    paths = []
    for (quota, group), first in zip(groups, first_picks):
        n = len(group)
        k_base = min(quota, n)
        k = _cycle_quota(quota, n, cycle)
        folder = PurePosixPath(group[0]).parent.as_posix()
        # Cumulative shards already drawn in pre-weighted cycles (< WEIGHTED_START_CYCLE).
        pre_cycles = min(cycle, WEIGHTED_START_CYCLE)
        if cycle < WEIGHTED_START_CYCLE:
            warmup = (full_passes * n + k_base - 1) // k_base
            if cycle < warmup:
                start = cycle * k_base
            else:
                rel = cycle - warmup
                phase = int.from_bytes(hashlib.blake2b(f'{seed}:{folder}'.encode(), digest_size=8).digest(), 'little') % cooldown
                if rel % cooldown != phase:
                    continue
                start = (warmup + rel // cooldown) * k_base
            paths.extend(_folder_slice(group, first, folder, seed, start, k_base))
            continue
        drawn_pre = pre_cycles * k_base
        rem_warmup = max(0, full_passes * n - drawn_pre)
        warmup = WEIGHTED_START_CYCLE + (rem_warmup + k - 1) // k
        if cycle < warmup:
            start = drawn_pre + (cycle - WEIGHTED_START_CYCLE) * k
        else:
            rel = cycle - warmup
            phase = int.from_bytes(hashlib.blake2b(f'{seed}:{folder}'.encode(), digest_size=8).digest(), 'little') % cooldown
            if rel % cooldown != phase:
                continue
            start = drawn_pre + (warmup - WEIGHTED_START_CYCLE + rel // cooldown) * k
        paths.extend(_folder_slice(group, first, folder, seed, start, k))
    if not paths and groups:
        (quota, group), first = groups[cycle % len(groups)], first_picks[cycle % len(groups)]
        k = _cycle_quota(quota, len(group), cycle)
        folder = PurePosixPath(group[0]).parent.as_posix()
        paths.extend(_folder_slice(group, first, folder, seed, cycle * k, k))
    random.Random(f'sds-mix-v2:{seed}:{cycle}').shuffle(paths)
    return paths


def load_queue(queue: Path, journals: tuple[Path, Path]) -> tuple[int, set[str]]:
    cycle, completed = 0, set()
    if queue.exists():
        raw: object = json.loads(queue.read_bytes())
        if not isinstance(raw, dict) or type(raw.get('cycle')) is not int or raw['cycle'] < 0:
            raise DataServiceError(f'Invalid queue snapshot: {queue}')
        paths = raw.get('completed')
        if not isinstance(paths, list) or any(not isinstance(p, str) for p in paths):
            raise DataServiceError(f'Invalid completed paths: {queue}')
        cycle, completed = raw['cycle'], set(paths)
    for journal in journals:
        if not journal.exists():
            continue
        with journal.open(encoding='utf-8') as file:
            for line in file:
                if not line.endswith('\n'):
                    break  # A crash may leave only the final append incomplete.
                index, sep, path = line[:-1].partition('\t')
                if not sep or not index.isdecimal() or not path:
                    raise DataServiceError(f'Invalid ACK journal line: {journal}')
                if int(index) == cycle:
                    completed.add(path)
    return cycle, completed


def write_queue(queue: Path, cycle: int, completed: set[str]) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=queue.parent, prefix='.queue-', delete=False, encoding='utf-8') as file:
            temporary = Path(file.name)
            json.dump({'cycle': cycle, 'completed': sorted(completed)}, file, separators=(',', ':'))
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(queue)
        descriptor = os.open(queue.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class SupplyLimits:
    downloads: int
    lookahead: int
    workers: int


class FastSupplyService:
    def __init__(self, cache: FastShardCache, queue: Path, limits: SupplyLimits, seed: int, repeat: bool,
                 eligible: frozenset[str] | None) -> None:
        self.cache, self.queue, self.limits, self.seed, self.repeat = cache, queue, limits, seed, repeat
        self.identity = DataServiceSessionIdentity(cache.manifest.dataset_id, limits.workers)
        self.groups = mix_groups(cache.records, eligible)
        if not self.groups:
            raise DataServiceError('No eligible shards for the service')
        self.journal_path = queue.with_suffix('.ack.log')
        self.rotated = self.journal_path.with_suffix('.compact')
        self.cond = threading.Condition()
        self.stop = threading.Event()
        self.pending: deque[str] = deque()
        self.next_pending: deque[str] = deque()
        self.ready: deque[tuple[int, str, Path]] = deque()
        self.next_ready: deque[tuple[int, str, Path]] = deque()
        self.ready_paths: set[str] = set()
        self.in_flight: dict[str, tuple[int, Future[tuple[Path, bool]]]] = {}
        self.outstanding: dict[str, ShardLeaseDescriptor] = {}
        self.worker_leases: dict[int, str] = {}
        self.leased_paths: set[str] = set()
        self.retired: OrderedDict[str, tuple[str, int, int]] = OrderedDict()
        self.completed: set[str] = set()
        self.cycle = self.remaining = self.next_count = self.revision = self.new_acks = 0
        self.cache_hits = self.downloads = self._auth_streak = 0
        self._path_auth_retries: dict[str, int] = {}
        self._path_transient_retries: dict[str, int] = {}
        self.delayed: deque[tuple[float, int, str]] = deque()
        self.failure: Exception | None = None
        self.journal: TextIO | None = None
        self.executor = ThreadPoolExecutor(max_workers=limits.downloads, thread_name_prefix='sds-fetch')
        self.scheduler = threading.Thread(target=self._maintain, name='sds-scheduler')

    def start(self) -> None:
        self.cycle, self.completed = load_queue(self.queue, (self.rotated, self.journal_path))
        paths = cycle_paths(self.groups, self.seed, self.cycle)
        path_set = set(paths)
        if not self.completed <= path_set:
            dropped = len(self.completed - path_set)
            print(f'SDS pruning {dropped} completed shard(s) outside updated cycle {self.cycle} schedule', flush=True)
            self.completed &= path_set
        self.pending.extend(p for p in paths if p not in self.completed)
        self.remaining = len(self.pending)
        write_queue(self.queue, self.cycle, self.completed)
        self.rotated.unlink(missing_ok=True)
        self.journal = self.journal_path.open('w', encoding='utf-8', newline='\n')
        print(f'SDS cycle={self.cycle} remaining={self.remaining} workers={self.limits.workers} '
              f'downloads={self.limits.downloads} lookahead={self.limits.lookahead}', flush=True)
        self.scheduler.start()

    def _raise_failure(self) -> None:
        if self.failure is not None:
            raise DataServiceError(f'SDS scheduler failed: {self.failure}') from self.failure

    def _download_done(self, path: str, future: Future[tuple[Path, bool]]) -> None:
        with self.cond:
            cycle, _ = self.in_flight.pop(path)
            try:
                local, hit = future.result()
            except (DatasetTransientError, CancelledError) as error:
                self.cache.unpin(path)
                if not self.stop.is_set():
                    if isinstance(error, (CancelledError, CacheBusy)):
                        self.delayed.append((monotonic() + 1.0, cycle, path))
                    else:
                        tries = self._path_transient_retries.get(path, 0) + 1
                        self._path_transient_retries[path] = tries
                        if tries <= 6:
                            wait = min(16.0, float(2 ** (tries - 1)))
                            self.delayed.append((monotonic() + wait, cycle, path))
                        else:
                            print(f'SDS skipping persistently unreachable shard after {tries} failures (cycle {cycle}): {path}: {error}', flush=True)
                            self._path_transient_retries.pop(path, None)
                            if cycle == self.cycle:
                                if self.journal is not None:
                                    self.journal.write(f'{cycle}\t{path}\n')
                                    self.journal.flush()
                                self.completed.add(path)
                                self.remaining = max(0, self.remaining - 1)
                                self.new_acks += 1
                            else:
                                self.next_count = max(0, self.next_count - 1)
            except DatasetAuthenticationError as error:
                self.cache.unpin(path)
                if not self.stop.is_set():
                    self._auth_streak += 1
                    path_tries = self._path_auth_retries.get(path, 0) + 1
                    self._path_auth_retries[path] = path_tries
                    if self._auth_streak <= 8 and path_tries <= 4:
                        wait = min(30.0, 2.0 * max(self._auth_streak, path_tries))
                        print(f'SDS transient auth/403 on {path} (streak={self._auth_streak}/8, path={path_tries}/4); retry in {wait:.0f}s: {error}', flush=True)
                        self.delayed.append((monotonic() + wait, cycle, path))
                    else:
                        self.failure = DataServiceError(f'Cannot prepare {path}: {error}')
            except Exception as error:
                self.cache.unpin(path)
                if not self.stop.is_set():
                    self.failure = DataServiceError(f'Cannot prepare {path}: {error}')
            else:
                self._auth_streak = 0
                self._path_auth_retries.pop(path, None)
                self._path_transient_retries.pop(path, None)
                self._put_ready(cycle, path, local, hit)
            self.cond.notify_all()

    def _put_ready(self, cycle: int, path: str, local: Path, hit: bool) -> None:
        ready = self.ready if cycle == self.cycle else self.next_ready
        ready.append((cycle, path, local))
        self.ready_paths.add(path)
        self.cache_hits += int(hit)
        self.downloads += int(not hit)

    def _has_delayed_current(self) -> bool:
        return any(cycle == self.cycle for _, cycle, _ in self.delayed)

    def _fill_window(self, paths: deque[str], cycle: int) -> None:
        deferred: list[str] = []
        for _ in range(min(len(paths), self.limits.lookahead)):
            if self.stop.is_set() or self.failure is not None or len(self.ready_paths) + len(self.in_flight) >= self.limits.lookahead:
                break
            path = paths.popleft()
            if path in self.ready_paths or path in self.in_flight or path in self.leased_paths:
                deferred.append(path)
                continue
            self.cache.pin(path)
            hit = self.cache.try_hit(path)
            if hit is not None:
                self._put_ready(cycle, path, hit, True)
            elif len(self.in_flight) < self.limits.downloads:
                future = self.executor.submit(self.cache.fetch, path, frozenset(), None, self.stop.is_set)
                self.in_flight[path] = (cycle, future)
                future.add_done_callback(partial(self._download_done, path))
            else:
                self.cache.unpin(path)
                deferred.append(path)
        # Unscheduled cold shards keep their original priority when a slot opens.
        paths.extendleft(reversed(deferred))

    def _schedule_lookahead(self) -> float:
        now = monotonic()
        while self.delayed and self.delayed[0][0] <= now:
            _, cycle, path = self.delayed.popleft()
            (self.pending if cycle == self.cycle else self.next_pending).append(path)
        self._fill_window(self.pending, self.cycle)
        # Leave room for a current-cycle retry instead of filling it with next-cycle work.
        if not self.pending and not self._has_delayed_current():
            self._fill_window(self.next_pending, self.cycle + 1)
        self.cond.notify_all()
        return min(0.5, max(0.0, self.delayed[0][0] - monotonic())) if self.delayed else 0.5

    def _maintain(self) -> None:
        try:
            self._schedule()
        except Exception as error:
            # Wake all RPC waiters and report the background failure to the server.
            with self.cond:
                self.failure = error
                self.cond.notify_all()

    def _schedule(self) -> None:
        while not self.stop.is_set():
            compact: tuple[int, set[str]] | None = None
            rollover = False
            with self.cond:
                if self.failure is not None:
                    return
                if self.repeat and not self.pending and not self.next_count:
                    paths = cycle_paths(self.groups, self.seed, self.cycle + 1)
                    self.next_pending.extend(paths)
                    self.next_count = len(paths)
                rollover = (self.repeat and not self.pending and not self.ready and not self._has_delayed_current()
                            and all(cycle != self.cycle for cycle, _ in self.in_flight.values()))
                if rollover:
                    compact = (self.cycle + 1, set())
                elif self.new_acks >= ACK_COMPACT_INTERVAL:
                    compact = (self.cycle, self.completed.copy())
                    if self.journal is None:
                        raise DataServiceError('ACK journal is not open')
                    self.journal.close()
                    self.journal_path.replace(self.rotated)
                    self.journal = self.journal_path.open('w', encoding='utf-8', newline='\n')
                    self.new_acks = 0
                if compact is None:
                    self.cond.wait(timeout=self._schedule_lookahead())
                    continue
            # JSON serialization and fsync never run under the RPC lock.
            write_queue(self.queue, *compact)
            if rollover:
                with self.cond:
                    if self.journal is None:
                        raise DataServiceError('ACK journal is not open')
                    self.journal.close()
                    self.journal = self.journal_path.open('w', encoding='utf-8', newline='\n')
                    self.cycle, self.completed = compact
                    self.pending, self.next_pending = self.next_pending, deque()
                    self.ready, self.next_ready = self.next_ready, deque()
                    self.remaining, self.next_count = self.next_count, 0
                    self.new_acks = 0
                    self._schedule_lookahead()
            else:
                self.rotated.unlink(missing_ok=True)

    def wait_until_ready(self, stop: threading.Event) -> bool:
        with self.cond:
            while not stop.is_set():
                self._raise_failure()
                needed = min(self.limits.workers, self.remaining)
                if len(self.ready) >= needed and (needed or not self.repeat):
                    return True
                self.cond.wait(timeout=0.5)
        return False

    def done(self) -> bool:
        with self.cond:
            self._raise_failure()
            return not self.repeat and self.remaining == 0

    def lease(self, worker_id: int, wait_seconds: float) -> ShardLeaseDescriptor | None:
        if type(worker_id) is not int or not 0 <= worker_id < self.limits.workers:
            raise DataServiceError('worker ID outside service topology')
        deadline = monotonic() + wait_seconds
        with self.cond:
            while not self.stop.is_set():
                self._raise_failure()
                existing = self.worker_leases.get(worker_id)
                if existing is not None:
                    return self.outstanding[existing]
                if self.ready:
                    cycle, path, local = self.ready.popleft()
                    self.ready_paths.remove(path)
                    self.leased_paths.add(path)
                    self.revision += 1
                    lease_id = f'{self.identity.session_id}:{self.revision}'
                    descriptor = ShardLeaseDescriptor(lease_id, worker_id, cycle, self.revision,
                                                      self.cache.records[path], local)
                    self.outstanding[lease_id] = descriptor
                    self.worker_leases[worker_id] = lease_id
                    self.cond.notify_all()
                    return descriptor
                left = deadline - monotonic()
                if left <= 0 or (self.remaining == 0 and not self.repeat):
                    break
                self.cond.wait(timeout=min(0.5, left))
        return None

    def acknowledge(self, lease_id: str, worker_id: int, state_revision: int) -> None:
        with self.cond:
            self._raise_failure()
            descriptor = self.outstanding.get(lease_id)
            if descriptor is None:
                retired = self.retired.get(lease_id)
                if retired is not None and retired[1:] == (worker_id, state_revision):
                    return
                raise DataServiceError('Unknown lease for ACK')
            if (descriptor.worker_id, descriptor.state_revision) != (worker_id, state_revision):
                raise DataServiceError('ACK worker or revision does not match active lease')
            path = descriptor.record.path
            if descriptor.cycle_index == self.cycle:
                if self.journal is None:
                    raise DataServiceError('ACK journal is not open')
                self.journal.write(f'{descriptor.cycle_index}\t{path}\n')
                self.journal.flush()
                self.completed.add(path)
                self.remaining -= 1
                self.new_acks += 1
            del self.outstanding[lease_id], self.worker_leases[worker_id]
            self.leased_paths.remove(path)
            self.cache.unpin(path)
            self.retired[lease_id] = (path, worker_id, state_revision)
            if len(self.retired) > 16384:
                self.retired.popitem(last=False)
            self.cond.notify_all()

    def request_stop(self) -> None:
        self.stop.set()
        with self.cond:
            self.cond.notify_all()

    def close(self) -> None:
        self.request_stop()
        if self.scheduler.ident is not None:
            self.scheduler.join()
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self.journal is not None:
            self.journal.close()
            write_queue(self.queue, self.cycle, self.completed)
            self.rotated.unlink(missing_ok=True)
            self.journal_path.write_text('', encoding='utf-8')
        print(f'SDS stopped: cache_hits={self.cache_hits} downloads={self.downloads}', flush=True)


class FastRpcServer:
    def __init__(self, service: FastSupplyService, socket_path: Path, request_timeout_seconds: float) -> None:
        self.service, self.socket_path, self.timeout = service, socket_path, request_timeout_seconds

    def _dispatch(self, request: Mapping[str, object]) -> dict[str, object]:
        service = self.service
        op = request.get('op')
        if op == 'health':
            if set(request) != {'op', 'protocol_version', 'worker_count'}:
                raise DataServiceProtocolError('health request fields are invalid')
            if request['protocol_version'] != SERVICE_PROTOCOL_VERSION or request['worker_count'] != service.identity.worker_count:
                raise DataServiceError('client protocol or worker topology differs from service')
            return {'ok': True, 'done': service.done(), 'protocol_version': SERVICE_PROTOCOL_VERSION,
                    'session_identity': service.identity.as_dict()}
        if op not in ('lease', 'ack'):
            raise DataServiceProtocolError('service operation is invalid')
        keys = {'op', 'session_id', 'worker_id'}
        if op == 'ack':
            keys.update(('lease_id', 'state_revision'))
        if set(request) != keys:
            raise DataServiceProtocolError(f'{op} request fields are invalid')
        if request['session_id'] != service.identity.session_id:
            raise DataServiceError('data service session changed')
        worker = request['worker_id']
        if type(worker) is not int:
            raise DataServiceProtocolError('worker_id must be an integer')
        if op == 'lease':
            # A null lease is retryable; bound waiting RPCs so they cannot hold the pool indefinitely.
            descriptor = service.lease(worker, min(0.5, self.timeout / 2))
            return {'ok': True, 'done': service.done() if descriptor is None else False,
                    'lease': descriptor.as_dict() if descriptor is not None else None}
        lease_id, revision = request['lease_id'], request['state_revision']
        if not isinstance(lease_id, str) or type(revision) is not int:
            raise DataServiceProtocolError('Invalid ACK id or revision')
        service.acknowledge(lease_id, worker, revision)
        return {'ok': True}

    def _handle(self, connection: socket.socket, slots: threading.BoundedSemaphore) -> None:
        try:
            self._respond(connection)
        finally:
            slots.release()

    def _respond(self, connection: socket.socket) -> None:
        with connection:
            connection.settimeout(min(self.timeout, 5.0))
            try:
                with connection.makefile('rb') as reader:
                    frame = reader.readline(MAX_SERVICE_FRAME_BYTES + 1)
                if not frame:
                    return
                try:
                    response = self._dispatch(parse_frame(frame))
                except (DataServiceError, DataServiceProtocolError, TypeError, ValueError) as error:
                    response = {'ok': False, 'error': str(error), 'error_type': type(error).__name__}
                connection.sendall(canonical_json_bytes(response))
            except (TimeoutError, ConnectionError):
                return

    def _remove_stale_socket(self) -> None:
        path = self.socket_path
        if not path.exists() and not path.is_symlink():
            return
        if not stat.S_ISSOCK(path.lstat().st_mode):
            raise DataServiceError(f'SDS socket path is not a socket: {path}')
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1.0)
            try:
                probe.connect(str(path))
            except (ConnectionRefusedError, FileNotFoundError):
                path.unlink(missing_ok=True)
                return
            except OSError as error:
                raise DataServiceError(f'Cannot verify stale SDS socket {path}: {error}') from error
        raise DataServiceError(f'SDS socket already in use: {path}')

    def serve(self, stop: threading.Event, ready_callback: Callable[[], None]) -> None:
        path = self.socket_path
        inode: tuple[int, int] | None = None
        try:
            self._remove_stale_socket()
            self.service.start()
            if not self.service.wait_until_ready(stop):
                return
            workers = max(32, self.service.limits.workers * 2)
            slots = threading.BoundedSemaphore(workers)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener, ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix='sds-rpc'
            ) as rpc:
                listener.bind(str(path))
                info = path.lstat()
                inode = (info.st_dev, info.st_ino)
                path.chmod(0o600)
                listener.listen(workers)
                listener.settimeout(0.5)
                try:
                    ready_callback()
                    while not stop.is_set():
                        with self.service.cond:
                            self.service._raise_failure()
                        if not slots.acquire(timeout=0.5):
                            continue
                        try:
                            connection, _ = listener.accept()
                        except TimeoutError:
                            slots.release()
                            continue
                        rpc.submit(self._handle, connection, slots)
                finally:
                    self.service.request_stop()
        finally:
            try:
                if inode is not None and path.exists():
                    info = path.lstat()
                    if (info.st_dev, info.st_ino) == inode:
                        path.unlink()
            finally:
                self.service.close()


def lock_owner(path: Path) -> BinaryIO:
    owner = os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), 'a+b')
    try:
        fcntl.flock(owner.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        owner.close()
        raise DataServiceError(f'Cannot acquire SDS ownership lock {path}: {error}') from error
    return owner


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
    parser.add_argument('--lookahead', type=int, default=512)
    parser.add_argument('--streams-per-shard', type=int, default=3)
    parser.add_argument('--cache-soft-gib', type=int, default=580)
    parser.add_argument('--cache-hard-gib', type=int, default=660)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not (1 <= args.workers <= args.lookahead and args.download_concurrency > 0 and args.streams_per_shard > 0):
        parser.error('require positive workers/concurrency/streams and lookahead >= global workers')
    if not 0 < args.cache_soft_gib < args.cache_hard_gib or args.seed < 0:
        parser.error('require 0 < --cache-soft-gib < --cache-hard-gib and nonnegative seed')
    root = args.project_root.resolve()
    socket_path = (root / args.socket).absolute()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = socket_path.with_name(f'{socket_path.name}.owner.lock')
    cache_root = (root / args.cache_dir).absolute()
    if cache_root.is_symlink():
        parser.error('SDS cache directory must not be a symlink')
    cache_root = cache_root.resolve()
    cache_root.parent.mkdir(parents=True, exist_ok=True)
    cache_lock = cache_root.with_name(f'.{cache_root.name}.owner.lock')
    with lock_owner(lock_path), lock_owner(cache_lock):
        manifest, origins = catalog(root / args.inventory_root)
        records = {s.path: s for s in manifest.shards}
        policy = DataTransportConfig(streams_per_shard=args.streams_per_shard)
        transport = None if args.cache_only else ModelScopeDatasetTransport.from_token_environment('MODELSCOPE_API_TOKEN', policy)
        quota = CacheQuota(args.cache_soft_gib * 2**30, args.cache_hard_gib * 2**30)
        cache = FastShardCache(cache_root, manifest, records, ModelScopeRouter(origins, transport, policy),
                               quota, [root / path for path in args.import_cache])
        eligible = frozenset(cache.lru) if args.cache_only else None
        if eligible is not None and ({p.split('/', 1)[0] for p in eligible} != SOURCES.keys() or
                                     len(eligible) < args.workers or cache.cached_bytes + cache.partial_bytes + cache.other_bytes > quota.high_bytes):
            parser.error('cache-only requires all four sources, enough cached shards for all workers, and a cache within quota')
        queue = socket_path.with_name(f'{socket_path.name}.queue.json')
        limits = SupplyLimits(args.download_concurrency, args.lookahead, args.workers)
        service = FastSupplyService(cache, queue, limits, args.seed, True, eligible)
        server = FastRpcServer(service, socket_path, 300.0)
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stop.set())
        print(f'SDS cached={len(cache.lru)} cache_only={args.cache_only} '
              f'quota={args.cache_soft_gib}/{args.cache_hard_gib} GiB streams_per_shard={args.streams_per_shard}', flush=True)
        server.serve(stop, lambda: print(f'Ready: {socket_path}', flush=True))


if __name__ == '__main__':
    main()
