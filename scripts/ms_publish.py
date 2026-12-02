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
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import stat
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep, time
from typing import Literal, Protocol, TypedDict
from urllib.parse import unquote, urlsplit

from sakura_hdm.config import load_train_config

STEP = re.compile(r'step-([0-9]+)\Z')
FILES = {'checkpoints': ('trainable.safetensors', 'trainer.pt'), 'samples': ('grid.png',)}
CREDENTIAL = re.compile(rb'(?i)ms-[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}|gh[oprsu]_[a-z0-9]{20,}|https?://[^\s/@:]+:[^\s/@]+@|(?:api[_-]?key|(?:access|auth|publish|api)[_-]?token|password)\s*["\x27]?\s*[:=]\s*["\x27][a-z0-9_./+=-]{12,}["\x27]')
Stamp = tuple[int, int]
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
    telemetry: dict[str, Stamp]
    swanlab: Stamp | None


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
    sds_socket: Path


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


def allowed_path(path: PurePosixPath) -> bool:
    return all(not (part in ('.git', '__pycache__', '.netrc', '.npmrc', '.pypirc', 'credentials', 'secrets', 'id_rsa', 'id_ed25519', 'hosts.yml')
                       or '.env' in part or part.endswith(('.sock', '.lock', '.pid', '.pyc', '.pem', '.key', '.p12')))
               for part in (word.lower() for word in path.parts))


def secret_values(env: dict[str, str]) -> tuple[bytes, ...]:
    values: set[str] = set()
    for key, value in env.items():
        if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
            proxy = urlsplit(value)
            if proxy.password:
                values.update((proxy.password, unquote(proxy.password)))
        if re.search(r'(TOKEN|PASSWORD|SECRET|API_KEY)$', key, re.I) and len(value) >= 8:
            values.add(value)
    return tuple(value.encode() for value in sorted(values) if len(value) >= 8)


def check_payload(data: bytes, secrets: tuple[bytes, ...]) -> None:
    if CREDENTIAL.search(data) or any(value in data for value in secrets):
        raise PublishError('Credential-like content found; refusing to upload')


def stamp(path: Path) -> Stamp | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return (info.st_size, info.st_mtime_ns) if stat.S_ISREG(info.st_mode) else None


def swan_files(folder: Path) -> dict[Path, Stamp]:
    found: dict[Path, Stamp] = {}
    if not folder.is_dir() or folder.is_symlink():
        return found
    for root, dirs, files in os.walk(folder):
        parent = Path(root)
        dirs[:] = [d for d in dirs if allowed_path(PurePosixPath(d)) and not (parent / d).is_symlink()]
        for file in files:
            path = parent / file
            version = stamp(path) if allowed_path(PurePosixPath(file)) else None
            if version is not None and version[0] > 0:
                found[path.relative_to(folder)] = version
    return found


def load_stamp(value: object) -> Stamp:
    if not isinstance(value, list) or len(value) != 2 or any(type(v) is not int or v < 0 for v in value):
        raise PublishError('Invalid publisher telemetry signature')
    return value[0], value[1]


def load_state(path: Path, opt: Options) -> Published:
    if not path.exists():
        return {'repo_id': opt.repo_id, 'repo_prefix': opt.prefix, 'checkpoints': {}, 'samples': {},
                'telemetry_size': 0, 'telemetry_at': 0.0, 'telemetry': {}, 'swanlab': None}
    data: object = json.loads(path.read_bytes())
    if (not isinstance(data, dict) or data.get('repo_id') != opt.repo_id or data.get('repo_prefix') != opt.prefix
            or type(data.get('telemetry_size')) is not int or type(data.get('telemetry_at')) not in (int, float)):
        raise PublishError('Publisher state has a different destination or is invalid')
    telemetry = data.get('telemetry', {})
    swanlab = data.get('swanlab')
    if not isinstance(telemetry, dict) or any(not isinstance(f, str) for f in telemetry):
        raise PublishError('Invalid publisher telemetry state')
    return {'repo_id': opt.repo_id, 'repo_prefix': opt.prefix,
            'telemetry': {f: load_stamp(v) for f, v in telemetry.items()},
            'swanlab': None if swanlab is None else load_stamp(swanlab),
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
        self.secrets = secret_values(dict(os.environ))
        self.remote_swanlab: set[str] = set()

    def _list(self) -> dict[str, int]:
        # ModelScope also lists directory entries, which delete_files cannot remove.
        return {f.path: f.size for f in self.api.list_repo_files(self.opt.repo_id, 'model', recursive=True) if f.size > 0}

    def _reconcile(self, sizes: dict[str, int], local_checkpoints: Inventory, local_samples: Inventory) -> None:
        prefix = self.opt.prefix
        telemetry = self.state['telemetry']
        missing = {name for name in telemetry if f'{prefix}/{name}' not in sizes}
        for name in missing:
            telemetry.pop(name)
        swan_prefix = f'{prefix}/swanlab/'
        self.remote_swanlab = {name.removeprefix(swan_prefix) for name, size in sizes.items()
                               if name.startswith(swan_prefix) and size > 0}
        if missing or f'{prefix}/latest.json' not in sizes or not telemetry:
            self.state['telemetry_at'] = 0.0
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
        paths = sorted(p for p in self.remote if p.startswith(start)
                       and (parts := p[len(start):].split('/', 1))[0] in stale and len(parts) == 2)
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

    def _put_bytes(self, remote: str, data: bytes) -> None:
        check_payload(data, self.secrets)
        self.api.upload_file(self.opt.repo_id, 'model', data, f'{self.opt.prefix}/{remote}', disable_tqdm=True)

    def _swanlab(self, folder: Path, versions: dict[Path, Stamp]) -> None:
        # Stage only allowlisted regular files. Immutable bytes and original mtimes keep SDK caching useful.
        with TemporaryDirectory(prefix='.swanlab-', dir=self.opt.state_dir) as staged:
            for rel, version in versions.items():
                if stamp(folder / rel) != version:
                    raise LocalArtifactGone('SwanLab file changed while making snapshot')
                with (folder / rel).open('rb') as handle:
                    data = handle.read(version[0])
                if len(data) != version[0]:
                    raise LocalArtifactGone('SwanLab file shrank during snapshot')
                check_payload(data, self.secrets)
                copy = Path(staged) / rel
                copy.parent.mkdir(parents=True, exist_ok=True)
                copy.write_bytes(data)
                os.utime(copy, ns=(version[1], version[1]))
            self.api.upload_folder(self.opt.repo_id, 'model', Path(staged), path_in_repo=f'{self.opt.prefix}/swanlab',
                                   commit_message=f'Sync {self.opt.prefix} SwanLab', max_workers=self.opt.workers,
                                   use_cache=True, disable_tqdm=True, tracker_path=self.tracker / 'swanlab')
            listed = self._list()
            if any(listed.get(f'{self.opt.prefix}/swanlab/{p.as_posix()}') != v[0] for p, v in versions.items()):
                (self.tracker / 'swanlab').unlink(missing_ok=True)
                raise PublishError('SwanLab remote size verification failed')
            self.remote_swanlab = {p.as_posix() for p in versions}

    def _telemetry(self, now: float) -> None:
        opt = self.opt
        previous = self.state['telemetry']
        at = self.state['telemetry_at']
        if at and now - at < opt.telemetry_seconds:
            return
        queue = opt.sds_socket.with_name(opt.sds_socket.name + '.queue.json')
        ack = opt.sds_socket.with_name(opt.sds_socket.name + '.queue.ack.log')
        sources = {'config.yaml': opt.config, 'metrics.jsonl': opt.output / 'metrics.jsonl',
                   'train.log': opt.output / 'train.log', f'sds-state/{queue.name}': queue, f'sds-state/{ack.name}': ack}
        versions = {name: v for name, path in sources.items() if (v := stamp(path)) is not None}
        folder = opt.output / 'swanlab'
        files = swan_files(folder)
        swanlab = (sum(v[0] for v in files.values()), max(v[1] for v in files.values())) if files else None
        swan_changed = swanlab != self.state['swanlab'] or any(p.as_posix() not in self.remote_swanlab for p in files)
        if at and {name: v for name, v in versions.items() if v[0]} == previous and not swan_changed:
            return
        # The queue is atomically replaced; bracket the ACK read to avoid pairing it with a rotating snapshot.
        rotated = ack.with_suffix('.compact')
        queue_key = f'sds-state/{queue.name}'
        queue_version = versions.get(queue_key)
        payloads: dict[str, bytes] = {}
        for name, version in versions.items():
            if version == previous.get(name) and not (name in ('config.yaml', 'metrics.jsonl') and not at):
                continue
            with sources[name].open('rb') as handle:
                data = handle.read(version[0])
            if len(data) != version[0]:
                raise LocalArtifactGone('Telemetry source shrank during snapshot')
            if name == 'metrics.jsonl' or sources[name] == ack:
                data = data[:data.rfind(b'\n') + 1]
            if data:
                payloads[name] = data
        if stamp(queue) != queue_version or rotated.exists():
            raise LocalArtifactGone('SDS queue is rotating; retry telemetry on the next cycle')
        require_private(self.api, opt.repo_id)
        for name, data in payloads.items():
            self._put_bytes(name, data)
        if files and swan_changed:
            self._swanlab(folder, files)
        synced = dict(previous)
        synced.update({name: versions[name] for name in payloads})
        ack_key = f'sds-state/{ack.name}'
        if (ack_key in versions and not versions[ack_key][0]
                and (ack_key in previous or (self.remote is not None and f'{opt.prefix}/{ack_key}' in self.remote))):
            # Do not retain an old journal across rotation. Absence and an empty journal replay identically.
            self.api.delete_files(opt.repo_id, 'model', [f'{opt.prefix}/{ack_key}'],
                                  commit_message=f'Reset {opt.prefix} ACK journal')
            synced.pop(ack_key, None)
            if self.remote is not None:
                self.remote.pop(f'{opt.prefix}/{ack_key}', None)
        checkpoints, samples = newest(list(self.state['checkpoints'])), newest(list(self.state['samples']))
        pointer = {'repo_prefix': opt.prefix, 'latest_step': step_number(checkpoints[0]) if checkpoints else None,
                   'latest_checkpoint': f'{opt.prefix}/checkpoints/{checkpoints[0]}' if checkpoints else None,
                   'verified_checkpoints': checkpoints, 'verified_samples': samples,
                   'sds_state_files': sorted(name.removeprefix('sds-state/') for name in synced if name.startswith('sds-state/')),
                   'has_swanlab': bool(files or self.state['swanlab']),
                   'updated_at': datetime.fromtimestamp(now, timezone.utc).isoformat()}
        self._put_bytes('latest.json', json_bytes(pointer))
        self.state['telemetry_at'] = now
        self.state['telemetry_size'] = len(payloads['metrics.jsonl']) if 'metrics.jsonl' in payloads else self.state['telemetry_size']
        self.state['telemetry'] = synced
        self.state['swanlab'] = swanlab or self.state['swanlab']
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
        for step in todo:
            if stop.is_set():
                return
            # Preview generation follows checkpoint saving; allow it to finish
            # before fixing the checkpoint's single-commit bundle.
            try:
                if any(time() - (opt.output / 'checkpoints' / step / name).stat().st_mtime < 120
                       for name in FILES['checkpoints']):
                    continue
            except FileNotFoundError:
                continue
            if prioritize_live and step != todo[0] and any(
                step_number(name) > step_number(todo[0]) for name in scan(opt.output, 'checkpoints')
            ):
                break
            # One folder upload means one repository commit for this checkpoint,
            # including previews already available at or before its step.
            pending = [name for name in newest(list(samples))
                       if step_number(name) <= step_number(step)
                       and samples[name] != self.state['samples'].get(name)][:250]
            try:
                with TemporaryDirectory(prefix='.bundle-', dir=opt.state_dir) as pin:
                    folder = Path(pin)
                    inventory = [('checkpoints', step, checkpoints[step]),
                                 *[('samples', name, samples[name]) for name in pending]]
                    for kind, name, sizes in inventory:
                        for filename, size in sizes.items():
                            source = opt.output / kind / name / filename
                            dest = folder / kind / name / filename
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            try:
                                os.link(source, dest, follow_symlinks=False)
                            except FileNotFoundError as error:
                                raise LocalArtifactGone('Training pruned the artifact before upload') from error
                            if file_size(dest) != size:
                                raise LocalArtifactGone('Artifact changed before upload')
                    config = opt.config.read_bytes()
                    check_payload(config, self.secrets)
                    (folder / 'config.yaml').write_bytes(config)
                    next_checkpoints = dict(self.state['checkpoints'])
                    next_checkpoints[step] = checkpoints[step]
                    next_samples = dict(self.state['samples'])
                    next_samples.update({name: samples[name] for name in pending})
                    latest = newest(list(next_checkpoints))[0]
                    pointer = {'repo_prefix': opt.prefix, 'latest_step': step_number(latest),
                               'latest_checkpoint': f'{opt.prefix}/checkpoints/{latest}',
                               'verified_checkpoints': newest(list(next_checkpoints)),
                               'verified_samples': newest(list(next_samples)),
                               'updated_at': datetime.now(timezone.utc).isoformat()}
                    (folder / 'latest.json').write_bytes(json_bytes(pointer))
                    require_private(self.api, opt.repo_id)
                    self.api.upload_folder(opt.repo_id, 'model', folder, path_in_repo=opt.prefix,
                                           commit_message=f'Publish {opt.prefix} checkpoint {step}',
                                           max_workers=opt.workers, use_cache=True, disable_tqdm=True,
                                           tracker_path=self.tracker / f'bundle-{step}')
                    remote = self._list()
                    if any(remote.get(f'{opt.prefix}/{kind}/{name}/{filename}') != size
                           for kind, name, sizes in inventory for filename, size in sizes.items()):
                        self.remote = None
                        raise PublishError(f'Remote size verification failed for checkpoint {step}')
                    self.remote = remote
                    self.state['checkpoints'] = next_checkpoints
                    self.state['samples'] = next_samples
                    save_state(self.path, self.state)
                    print(f'Published checkpoint bundle {step} ({len(pending)} samples)', flush=True)
            except LocalArtifactGone:
                continue


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('once', 'loop'))
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--repo-id', required=True)
    parser.add_argument('--sds-socket', type=Path)
    parser.add_argument('--output-dir', type=Path)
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
    out = root / (args.output_dir or config.paths.output_dir)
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
                  args.upload_workers, keep, args.keep_every_steps, root / (args.sds_socket or config.paths.sds_socket))
    with locked(opt.state_dir / 'publisher.lock'):
        api: Hub = HubApi(token=token)
        publisher = Publisher(api, opt)
        ready = False
        backoff = args.poll_seconds
        while not stop.is_set():
            try:
                if not ready:
                    ensure_repo(api, opt.repo_id)
                    ready = True
                    print(f'Private ModelScope repo verified: {opt.repo_id}/{opt.prefix}', flush=True)
                publisher.cycle(stop, args.mode == 'loop')
                backoff = args.poll_seconds
            except PrivateRepoRequired:
                print('Publisher stopped: target repo was not verified private', flush=True)
                return 1
            except Exception as error:
                publisher.remote = None
                status = getattr(error, 'status_code', None)
                # The SDK aggregates upload and commit failures as StorageError,
                # so an underlying HTTP 429 may not survive as status_code.
                backoff = max(300, min(1800, backoff * 2))
                status_label = f', HTTP {status}' if type(status) is int and 400 <= status <= 599 else ''
                print(f'Publish cycle failed ({type(error).__name__}{status_label}); retry interval {backoff}s', flush=True)
                if args.mode == 'once':
                    return 1
            if args.mode == 'once':
                break
            stop.wait(backoff)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
