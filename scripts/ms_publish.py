"""Incrementally publish complete training artifacts to a private ModelScope model repo."""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
import stat
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep, time
from typing import Literal, Protocol, TypedDict

from sakura_hdm.config import load_train_config

STEP = re.compile(r'step-([0-9]+)\Z')
FILES = {'checkpoints': ('trainable.safetensors', 'trainer.pt'), 'samples': ('grid.png',)}
Kind = Literal['checkpoints', 'samples']
Inventory = dict[str, dict[str, int]]


class RepoInfo(Protocol):
    @property
    def visibility(self) -> object: ...

    @property
    def private(self) -> bool | None: ...


class RemoteFile(Protocol):
    @property
    def path(self) -> str: ...

    @property
    def size(self) -> int: ...


class Hub(Protocol):
    def repo_exists(self, repo_id: str, repo_type: str) -> bool: ...
    def create_repo(self, repo_id: str, repo_type: str, *, visibility: str, description: str) -> RepoInfo: ...
    def get_repo(self, repo_id: str, repo_type: str) -> RepoInfo: ...
    def list_repo_files(self, repo_id: str, repo_type: str, *, recursive: bool) -> Sequence[RemoteFile]: ...
    def upload_folder(self, repo_id: str, repo_type: str, folder_path: Path, *, path_in_repo: str,
                      commit_message: str, max_workers: int, use_cache: bool, disable_tqdm: bool,
                      tracker_path: Path) -> object: ...
    def upload_file(self, repo_id: str, repo_type: str, path_or_fileobj: bytes,
                    path_in_repo: str, *, disable_tqdm: bool) -> object: ...
    def delete_files(self, repo_id: str, repo_type: str, file_paths: list[str], *, commit_message: str) -> object: ...


class Published(TypedDict):
    repo_id: str
    repo_prefix: str
    checkpoints: Inventory
    samples: Inventory
    telemetry_size: int
    telemetry_at: float


@dataclass(frozen=True)
class Options:
    output: Path
    config: Path
    state_dir: Path
    repo_id: str
    prefix: str
    telemetry_seconds: float
    workers: int
    keep: int
    milestone: int


class PublishError(RuntimeError):
    pass


class PrivateRepoRequired(PublishError):
    pass


class LocalArtifactGone(PublishError):
    pass


def require_private(api: Hub, repo_id: str) -> None:
    info = api.get_repo(repo_id, 'model')
    visibility = str(info.visibility).lower()
    if info.private is False or visibility in ('public', '5', 'internal', '3'):
        raise PrivateRepoRequired('Refusing to publish to a non-private ModelScope repo')
    if info.private is not True and visibility not in ('private', '1'):
        raise PrivateRepoRequired('Could not verify ModelScope repo privacy')


def ensure_repo(api: Hub, repo_id: str) -> None:
    if not api.repo_exists(repo_id, 'model'):
        api.create_repo(repo_id, 'model', visibility='private',
                        description='Sakura-HDM training checkpoints and preview samples')
    require_private(api, repo_id)


@contextmanager
def locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == 'nt':
        import msvcrt
    else:
        import fcntl
    # Keep the inode stable across restarts, so two waiters cannot lock different files.
    with path.open('a+b') as handle:
        deadline = monotonic() + 30
        while True:
            try:
                if os.name == 'nt':
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as error:
                if monotonic() >= deadline:
                    raise PublishError('Could not acquire publisher lock within 30 seconds') from error
                sleep(0.25)
        yield


def step_number(name: str) -> int:
    match = STEP.fullmatch(name)
    if match is None:
        raise ValueError('Invalid step directory name')
    return int(match[1])


def newest(names: Sequence[str]) -> list[str]:
    return sorted(names, key=lambda name: (step_number(name), name), reverse=True)


def retained(names: Sequence[str], keep: int, milestone: int) -> set[str]:
    return set(newest(names)[:keep]) | {n for n in names if milestone and step_number(n) % milestone == 0}


def file_size(path: Path) -> int:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return 0
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


def scan(root: Path, kind: Kind) -> Inventory:
    parent = root / kind
    found: Inventory = {}
    if parent.is_symlink() or not parent.is_dir():
        return found
    for entry in parent.iterdir():
        if not STEP.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        sizes = {name: file_size(entry / name) for name in FILES[kind]}
        if all(sizes.values()):
            found[entry.name] = sizes
    return found


def load_inventory(value: object, kind: Kind) -> Inventory:
    if not isinstance(value, dict):
        raise PublishError('Invalid publisher inventory')
    clean: Inventory = {}
    for name, sizes in value.items():
        if (not isinstance(name, str) or not STEP.fullmatch(name) or not isinstance(sizes, dict)
                or sizes.keys() != set(FILES[kind])):
            raise PublishError('Invalid publisher inventory entry')
        if any(type(size) is not int or size <= 0 for size in sizes.values()):
            raise PublishError('Invalid publisher file size')
        clean[name] = {key: sizes[key] for key in FILES[kind]}
    return clean


def load_state(path: Path, opt: Options) -> Published:
    if not path.exists():
        return {'repo_id': opt.repo_id, 'repo_prefix': opt.prefix, 'checkpoints': {}, 'samples': {},
                'telemetry_size': 0, 'telemetry_at': 0.0}
    data: object = json.loads(path.read_bytes())
    if (not isinstance(data, dict) or data.get('repo_id') != opt.repo_id or data.get('repo_prefix') != opt.prefix
            or type(data.get('telemetry_size')) is not int or type(data.get('telemetry_at')) not in (int, float)):
        raise PublishError('Publisher state has a different destination or is invalid')
    return {'repo_id': opt.repo_id, 'repo_prefix': opt.prefix,
            'checkpoints': load_inventory(data.get('checkpoints'), 'checkpoints'),
            'samples': load_inventory(data.get('samples'), 'samples'),
            'telemetry_size': data['telemetry_size'], 'telemetry_at': float(data['telemetry_at'])}


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def save_state(path: Path, state: Published) -> None:
    temporary = path.with_suffix('.new')
    temporary.write_bytes(json_bytes(state))
    temporary.replace(path)


def remote_inventory(sizes: dict[str, int], prefix: str, kind: Kind) -> Inventory:
    start = f'{prefix}/{kind}/'
    found: Inventory = {}
    for path, size in sizes.items():
        if path.startswith(start) and size > 0:
            step, _, name = path[len(start):].partition('/')
            if STEP.fullmatch(step) and name in FILES[kind]:
                found.setdefault(step, {})[name] = size
    return {step: files for step, files in found.items() if files.keys() == set(FILES[kind])}


class Publisher:
    def __init__(self, api: Hub, opt: Options) -> None:
        self.api, self.opt = api, opt
        self.path = opt.state_dir / 'published.json'
        self.state = load_state(self.path, opt)
        self.tracker = opt.state_dir / 'tracker'
        self.tracker.mkdir(parents=True, exist_ok=True)
        self.remote: dict[str, int] | None = None

    def _list(self) -> dict[str, int]:
        return {f.path: f.size for f in self.api.list_repo_files(self.opt.repo_id, 'model', recursive=True)}

    def _reconcile(self, sizes: dict[str, int], local_checkpoints: Inventory, local_samples: Inventory) -> None:
        for kind, local in (('checkpoints', local_checkpoints), ('samples', local_samples)):
            found = remote_inventory(sizes, self.opt.prefix, kind)
            known = self.state[kind]
            verified = {step: files for step, files in found.items()
                        if files == local.get(step, known.get(step, files))}
            if verified != known:
                self.state[kind] = verified
                self.state['telemetry_at'] = 0.0
                save_state(self.path, self.state)

    def _upload(self, kind: Kind, step: str, sizes: dict[str, int]) -> None:
        opt = self.opt
        target = f'{opt.prefix}/{kind}/{step}'
        source = opt.output / kind / step
        # Pin only this artifact's immutable files: training can prune the original mid-upload.
        with TemporaryDirectory(prefix='.upload-', dir=opt.state_dir) as pin:
            folder = Path(pin)
            try:
                for name, size in sizes.items():
                    os.link(source / name, folder / name, follow_symlinks=False)
                    if file_size(folder / name) != size:
                        raise LocalArtifactGone('Artifact changed before upload')
            except FileNotFoundError as error:
                raise LocalArtifactGone('Training pruned the artifact before upload') from error
            require_private(self.api, opt.repo_id)
            tracker = self.tracker / (step if kind == 'checkpoints' else f'sample-{step}')
            self.api.upload_folder(opt.repo_id, 'model', folder, path_in_repo=target,
                                   commit_message=f'Publish {opt.prefix} {kind} {step}', max_workers=opt.workers,
                                   use_cache=True, disable_tqdm=True, tracker_path=tracker)
            remote = self._list()
            if any(remote.get(f'{target}/{name}') != size for name, size in sizes.items()):
                tracker.unlink(missing_ok=True)
                self.remote = None
                raise PublishError(f'Remote size verification failed for {kind}/{step}')
        self.remote = remote
        self.state[kind][step] = sizes
        self.state['telemetry_at'] = 0.0
        save_state(self.path, self.state)
        print(f'Verified {kind}/{step} ({sum(sizes.values())} bytes)', flush=True)

    def _prune(self) -> None:
        if self.remote is None:
            return
        opt = self.opt
        verified = self.state['checkpoints']
        stale = verified.keys() - retained(list(verified), opt.keep, opt.milestone)
        if not stale:
            return
        start = f'{opt.prefix}/checkpoints/'
        paths = sorted(p for p in self.remote if p.startswith(start) and p[len(start):].partition('/')[0] in stale)
        require_private(self.api, opt.repo_id)
        self.api.delete_files(opt.repo_id, 'model', paths, commit_message=f'Prune stale checkpoints in {opt.prefix}')
        for p in paths:
            self.remote.pop(p, None)
        for step in stale:
            verified.pop(step)
            tracker = self.tracker / step
            if tracker.is_dir() and not tracker.is_symlink():
                shutil.rmtree(tracker)
            else:
                tracker.unlink(missing_ok=True)
        self.state['telemetry_at'] = 0.0
        save_state(self.path, self.state)
        print(f'Pruned {len(stale)} verified remote checkpoint(s)', flush=True)

    def _telemetry(self, now: float) -> None:
        opt = self.opt
        metrics = opt.output / 'metrics.jsonl'
        size = file_size(metrics)
        at = self.state['telemetry_at']
        if at and (size == self.state['telemetry_size'] or now - at < opt.telemetry_seconds):
            return
        require_private(self.api, opt.repo_id)
        self.api.upload_file(opt.repo_id, 'model', opt.config.read_bytes(), f'{opt.prefix}/config.yaml', disable_tqdm=True)
        sent_size = 0
        if size:
            with metrics.open('rb') as f:
                snapshot = f.read(size)
            if not snapshot.endswith(b'\n'):
                snapshot = snapshot[:snapshot.rfind(b'\n') + 1]
            if snapshot:
                self.api.upload_file(opt.repo_id, 'model', snapshot, f'{opt.prefix}/metrics.jsonl', disable_tqdm=True)
                sent_size = len(snapshot)
        checkpoints, samples = newest(list(self.state['checkpoints'])), newest(list(self.state['samples']))
        pointer = {'repo_prefix': opt.prefix, 'latest_step': step_number(checkpoints[0]) if checkpoints else None,
                   'latest_checkpoint': f'{opt.prefix}/checkpoints/{checkpoints[0]}' if checkpoints else None,
                   'verified_checkpoints': checkpoints, 'verified_samples': samples,
                   'updated_at': datetime.fromtimestamp(now, timezone.utc).isoformat()}
        self.api.upload_file(opt.repo_id, 'model', json_bytes(pointer), f'{opt.prefix}/latest.json', disable_tqdm=True)
        self.state['telemetry_at'] = now
        self.state['telemetry_size'] = sent_size
        save_state(self.path, self.state)
        print(f'Published latest.json (step {pointer["latest_step"]})', flush=True)

    def cycle(self, stop: Event, prioritize_live: bool) -> None:
        opt = self.opt
        checkpoints, samples = scan(opt.output, 'checkpoints'), scan(opt.output, 'samples')
        if self.remote is None:
            require_private(self.api, opt.repo_id)
            self.remote = self._list()
            self._reconcile(self.remote, checkpoints, samples)
        target = retained(list(checkpoints.keys() | self.state['checkpoints'].keys()), opt.keep, opt.milestone)
        todo = [step for step in newest(list(checkpoints.keys() & target))
                if checkpoints[step] != self.state['checkpoints'].get(step)]
        images = [step for step in newest(list(samples)) if samples[step] != self.state['samples'].get(step)]
        # Publish the newest checkpoint and the previews before backfilling older checkpoints.
        jobs: list[tuple[Kind, str, dict[str, int]]] = [
            *[('checkpoints', step, checkpoints[step]) for step in todo[:1]],
            *[('samples', step, samples[step]) for step in images],
            *[('checkpoints', step, checkpoints[step]) for step in todo[1:]],
        ]
        first_pass = len(todo[:1]) + len(images)
        for index, (kind, step, sizes) in enumerate(jobs):
            if stop.is_set():
                return
            if prioritize_live and index >= first_pass and any(
                step_number(name) > step_number(todo[0]) for name in scan(opt.output, 'checkpoints')
            ):
                break
            try:
                self._upload(kind, step, sizes)
            except LocalArtifactGone:
                continue
            if index + 1 == first_pass and index + 1 < len(jobs):
                self._prune()
                self._telemetry(time())
        self._prune()
        self._telemetry(time())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('once', 'loop'))
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--repo-prefix')
    parser.add_argument('--state-dir', type=Path, default=Path('tmp/ms-publish-state'))
    parser.add_argument('--token-env', default='MODELSCOPE_PUBLISH_TOKEN')
    parser.add_argument('--poll-seconds', type=int, default=15)
    parser.add_argument('--telemetry-seconds', type=int, default=300)
    parser.add_argument('--upload-workers', type=int, default=8)
    parser.add_argument('--keep-remote-checkpoints', type=int)
    parser.add_argument('--keep-every-steps', type=int, default=0)
    args = parser.parse_args()
    root = args.project_root.resolve()
    path = root / args.config
    config = load_train_config(path)
    out = root / config.paths.output_dir
    prefix = out.name if args.repo_prefix is None else args.repo_prefix
    keep = config.runtime.keep_last_checkpoints if args.keep_remote_checkpoints is None else args.keep_remote_checkpoints
    if (not re.fullmatch(r'[\w.-]+/[\w.-]+', args.repo_id) or not prefix
            or any(part in ('', '.', '..') or not re.fullmatch(r'[\w.-]+', part) for part in prefix.split('/'))):
        parser.error('Invalid repo ID or repo prefix')
    if min(args.poll_seconds, args.telemetry_seconds, args.upload_workers, keep) <= 0 or args.keep_every_steps < 0:
        parser.error('Intervals, workers and retention must be positive; milestone interval may be zero')
    token = os.environ.get(args.token_env, os.environ.get('MODELSCOPE_API_TOKEN', '')).strip()
    if not token:
        parser.error('Missing ModelScope publish token in the environment')

    # SDK exception strings and diagnostic logs may include signed URLs or credentials.
    logging.disable(logging.CRITICAL)
    from modelscope_hub import HubApi

    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    opt = Options(out, path, root / args.state_dir, args.repo_id, prefix, args.telemetry_seconds,
                  args.upload_workers, keep, args.keep_every_steps)
    with locked(opt.state_dir / 'publisher.lock'):
        api: Hub = HubApi(token=token)
        publisher = Publisher(api, opt)
        ready = False
        while not stop.is_set():
            try:
                if not ready:
                    ensure_repo(api, opt.repo_id)
                    ready = True
                    print(f'Private ModelScope repo verified: {opt.repo_id}/{opt.prefix}', flush=True)
                publisher.cycle(stop, args.mode == 'loop')
            except PrivateRepoRequired:
                print('Publisher stopped: target repo was not verified private', flush=True)
                return 1
            except Exception as error:
                publisher.remote = None
                print(f'Publish cycle failed ({type(error).__name__}); no SDK error details logged', flush=True)
                if args.mode == 'once':
                    return 1
            if args.mode == 'once':
                break
            stop.wait(args.poll_seconds)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
